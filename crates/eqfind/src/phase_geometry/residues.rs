//! Transport a phase through its poles instead of unwrapping it globally.
//! On short chords, differences of acos measure unsigned phase increments.
//! For a simple periodic pole the log speed contains -2 log|cos Q| even
//! when the observed response has no spectral line at the clock rate.

use super::{Atom, Expr, Mat, PI, all_finite, dot, finish, max_abs, median, solve, spectrum, wrap};

const N: usize = 80;
type Poly = [f64; 3];

fn basis(t: f64) -> Poly {
    [1., t, t * t]
}

#[derive(Clone, Copy)]
struct Chord {
    a: f64,
    b: f64,
    turn: f64,
    span: f64,
}

impl Chord {
    fn speed(self) -> f64 {
        self.turn / (self.b - self.a)
    }
}

fn locate(chords: &[Chord; N], tilted: bool, mut attempt: impl FnMut(Poly) -> Option<Expr>) -> Option<Expr> {
    let t = chords.map(|h| (h.a + h.b) * 0.5);
    let mut z = chords.map(|h| h.speed().ln());
    // Remove the smooth power-law trend of the residue and clock speed.
    let mut r = t.map(|t| (t.abs() + 0.05).ln());
    for v in [&mut z, &mut r] {
        let mean = v.iter().sum::<f64>() / N as f64;
        for u in v {
            *u -= mean;
        }
    }
    let power = (dot(&z, &r) / dot(&r, &r)).clamp(0., 2.);
    for (v, h) in z.iter_mut().zip(r) {
        *v -= power * h;
    }
    let threshold = 0.125 * dot(&z, &z) / N as f64;
    let wave = spectrum::strongest_real::<257>(0.5, 6, t.into_iter().zip(z))?;
    let chirp = spectrum::strongest_real::<769>(1., 5, t.into_iter().map(|t| t * t).zip(z))?;
    let mut peaks = [(wave, 1), (chirp, 2)];
    if chirp.strength > wave.strength {
        peaks.swap(0, 1);
    }
    for (peak, j) in peaks {
        if peak.strength.powi(2) > threshold {
            let mut q = [(PI + peak.phase) * 0.5, 0., 0.];
            q[j] = peak.rate * 0.5;
            if let Some(law) = attempt(q) {
                return Some(law);
            }
        }
    }
    if !tilted {
        return None;
    }
    // Demodulate linear drift before measuring the quadratic frequency.
    let mut best = threshold;
    let mut clock = None;
    for j in 1..=16 {
        let f = f64::from(j);
        let peak = spectrum::strongest::<161>(
            1.25,
            3,
            t.into_iter().zip(z).map(|(x, y)| {
                let (s, c) = (f * x).sin_cos();
                (x * x, y * c, -y * s)
            }),
        )?;
        if peak.strength.powi(2) > best {
            best = peak.strength.powi(2);
            clock = Some([(PI + peak.phase) * 0.5, f * 0.5, peak.rate * 0.5]);
        }
    }
    attempt(clock?)
}

// Multiply the difference P(b) tan Q(b) - P(a) tan Q(a) by cos Q(a) cos Q(b).
// This gives a pair of finite parallel planes in the coefficients of P.
fn residue(chords: &[Chord; N], q: Poly, scale: &[f64; N]) -> Option<Poly> {
    let planes: [_; N] = std::array::from_fn(|i| {
        let h = chords[i];
        let (a, b) = (basis(h.a), basis(h.b));
        let (s, c) = dot(&a, &q).sin_cos();
        let (u, v) = dot(&b, &q).sin_cos();
        let r: Poly = std::array::from_fn(|j| (b[j] * u * c - a[j] * s * v) / scale[i]);
        (r, (h.turn * c * v).abs() / scale[i])
    });
    let cross = |a: Poly, b: Poly| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut score = 0.5 * N as f64;
    let mut best = None;
    // Only the relative sheet signs of the three chords matter.
    for g in planes.chunks_exact(3) {
        let [(a, x), (b, y), (c, z)] = [g[0], g[1], g[2]];
        let [u, v, w] = [cross(b, c), cross(c, a), cross(a, b)];
        let d = dot(&a, &u);
        if !d.is_normal() {
            continue;
        }
        for s in [y, -y] {
            for t in [z, -z] {
                let p: Poly = std::array::from_fn(|i| (x * u[i] + s * v[i] + t * w[i]) / d);
                let votes = planes.iter().map(|(r, h)| 1. / (1. + (4. * (dot(&p, r).abs() - h)).powi(2))).sum::<f64>();
                if votes > score {
                    score = votes;
                    best = Some(p);
                }
            }
        }
    }
    best
}

fn transport(chords: &[Chord; N], mut q: Poly) -> Option<(Poly, Poly)> {
    let floor = 0.04 * median(&chords.map(Chord::speed));
    let scale = chords.map(|h| h.turn + floor * (h.b - h.a));
    let mut p = residue(chords, q, &scale)?;
    let order = if q[2] == 0. { 2 } else { 3 };
    let mut jac = Mat::zeros(N, 3 + order);
    let mut rhs = [0.; N];
    let mut tau = 0.3;
    for _ in 0..10 {
        for (i, h) in chords.iter().enumerate() {
            let (a, b) = (basis(h.a), basis(h.b));
            let (s, c) = dot(&a, &q).sin_cos();
            let (u, v) = dot(&b, &q).sin_cos();
            let (pa, pb) = (dot(&a, &p), dot(&b, &p));
            let d = pb * u * c - pa * s * v;
            let y = h.turn.copysign(d * c * v);
            let r = y * c * v - d;
            let w = 1. / (r * r + (scale[i] * tau).powi(2)).sqrt();
            rhs[i] = w * r;
            let ga = pa * c * v + pb * s * u - y * s * v;
            let gb = pb * c * v + pa * s * u + y * c * u;
            for j in 0..3 {
                jac[(i, j)] = w * (b[j] * u * c - a[j] * s * v);
                if j < order {
                    jac[(i, j + 3)] = w * (b[j] * gb - a[j] * ga);
                }
            }
        }
        let step = solve(&mut jac, &rhs)?;
        for (v, h) in p.iter_mut().chain(&mut q).zip(step) {
            *v += h;
        }
        tau *= 0.52;
    }
    Some((p, q))
}

#[derive(Clone, Copy)]
struct Direction {
    axis: Atom,
    side: Option<(usize, f64)>,
}

// Nearby angles vote for a common level-set direction. Several windings
// vote incoherently; a repeated transverse shift produces a narrow mode.
fn oblique(x: &Mat, phi: &[f64]) -> Option<Direction> {
    let mut order: Vec<_> = (0..x.rows()).collect();
    order.sort_unstable_by(|&a, &b| phi[a].total_cmp(&phi[b]));
    let size = x.col_norms();
    let pairs = |i: usize, j: usize| {
        let unit = size[i] / size[j];
        let ids = &order;
        (1..=4).flat_map(move |h| ids.iter().zip(&ids[h..])).map(move |(&a, &b)| {
            let dv = x[(b, j)] - x[(a, j)];
            let slope = (x[(a, i)] - x[(b, i)]) / (unit * dv);
            (slope, dv.abs() / (1. + ((phi[a] - phi[b]) / 0.025).powi(2)))
        })
    };
    let mut best = 0.042;
    let mut peak = None;
    for i in 0..x.cols() {
        for j in 0..x.cols() {
            if i == j {
                continue;
            }
            let mut votes = [0.; 200];
            let mut sum = 0.;
            for (slope, weight) in pairs(i, j) {
                if (-0.5..0.5).contains(&slope) {
                    let bin = ((100. + 200. * slope) as usize).min(199);
                    votes[bin] += weight;
                    sum += weight;
                }
            }
            for (k, v) in votes.windows(3).enumerate() {
                let score = v[1] + 0.5 * (v[0] + v[2]);
                if score > best * sum && !(98..=99).contains(&k) {
                    let slope = (k as f64 - 98.5 + 0.5 * (v[2] - v[0]) / score) / 200.;
                    peak = Some((i, j, slope));
                    best = score / sum;
                }
            }
        }
    }
    let (i, j, mut slope) = peak?;
    for _ in 0..3 {
        let (mut a, mut b) = (0., 0.);
        for (r, weight) in pairs(i, j) {
            if (r - slope).abs() < 0.03 {
                let w = weight / (1. + ((r - slope) / 0.003).powi(2));
                a += r * w;
                b += w;
            }
        }
        slope = a / b;
    }
    Some(Direction { axis: Atom::Axis(i), side: Some((j, slope * size[i] / size[j])) })
}

impl Direction {
    fn recover(self, x: &Mat, y: &[f64], unit: f64, t: &[f64], mut p: Poly, mut q: Poly) -> Option<Expr> {
        let mut shear = self.side.map_or(0., |(_, s)| s * q[1] / unit);
        let side = |i| self.side.map_or(0., |(j, _)| x[(i, j)]);
        let n = y.len();
        let mut h = Mat::zeros(n, 3);
        let mut rhs = vec![0.; n];
        // Profile out the unknown phase origin, response center and gain.
        for (i, &z) in t.iter().enumerate() {
            let a = basis(z);
            let (s, c) = (dot(&a, &q) + shear * side(i)).sin_cos();
            let (u, v) = (dot(&a, &p) * s / c).sin_cos();
            let w = c * c / z.abs().max(1.).powi(4);
            h.row_mut(i).copy_from_slice(&[w, w * v, w * u]);
            rhs[i] = y[i] * w;
        }
        let r = solve(&mut h, &rhs)?;
        let (mut center, mut gain, mut offset) = (r[0], r[1].hypot(r[2]), (-r[2]).atan2(r[1]));
        let mut jac = Mat::zeros(n, 9 + usize::from(self.side.is_some()));
        for it in 0..20 {
            let mut good = 0;
            for (i, &z) in t.iter().enumerate() {
                let a = basis(z);
                let (s, c) = (dot(&a, &q) + shear * side(i)).sin_cos();
                let u = dot(&a, &p);
                let (v, w) = (offset + u * s / c).sin_cos();
                let err = y[i] - center - gain * w;
                good += usize::from(err.abs() < gain.abs() * 0.1);
                // cos² cancels the phase Jacobian's double poles. Restrict
                // leverage in reciprocal coordinates, not the final check.
                let weight = 1. / ((1. + (err / (0.35 * gain)).powi(2)).sqrt() * z.abs().max(1.).powi(4));
                let b = c * c * weight;
                let d = -gain * v * weight;
                rhs[i] = err * b;
                let row = jac.row_mut(i);
                row[0] = b;
                row[1] = b * w;
                row[2] = d * c * c;
                for j in 0..3 {
                    row[3 + j] = d * s * c * a[j];
                    row[6 + j] = d * u * a[j];
                }
                if self.side.is_some() {
                    row[9] = d * u * side(i);
                }
            }
            if it >= 3 && good * 3 < n {
                return None;
            }
            if max_abs(&rhs) < 1e-14 * gain.abs() {
                break;
            }
            let step = solve(&mut jac, &rhs)?;
            center += step[0];
            gain += step[1];
            offset += step[2];
            for (v, h) in p.iter_mut().chain(&mut q).zip(&step[3..]) {
                *v += h;
            }
            if self.side.is_some() {
                shear += step[9];
            }
        }
        q[0] = wrap(q[0]);
        let cot = (q[0].abs() - 0.5 * PI).abs() < 1e-13;
        if cot {
            q[0] = 0.;
        }
        if center.abs() < 1e-13 * gain.abs() {
            center = 0.;
        }
        if (offset.abs() - PI).abs() < 1e-13 {
            offset = 0.;
            gain = -gain;
        }
        if offset.abs() < 1e-13 {
            offset = 0.;
        }
        finish(x, y, gain.abs(), |number| {
            let poly = |coeffs: Poly| {
                Expr::sum(
                    coeffs
                        .into_iter()
                        .enumerate()
                        .filter(|(_, c)| c.abs() > 1e-13)
                        .map(|(i, c)| number(c / unit.powi(i as i32)) * self.axis.expr().powi(i as i64)),
                )
            };
            let mut arg = poly(q);
            if let Some((j, _)) = self.side {
                arg = arg + number(shear) * Expr::sym(j);
            }
            let pole = if cot { -poly(p) / arg.tan() } else { poly(p) * arg.tan() };
            number(center) + number(gain) * (number(offset) + pole).cos()
        })
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 2 * N || n != y.len() || d > 8 {
        return None;
    }
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = y.iter().sum::<f64>() / n as f64;
    if !(hi - lo).is_normal() || y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() < 0.045 * n as f64 * (hi - lo).powi(2) {
        return None;
    }
    let phi: Vec<_> = y.iter().map(|v| (2. * ((v - lo) / (hi - lo)) - 1.).clamp(-1., 1.).acos()).collect();
    let mut order: Vec<_> = (0..n).collect();
    let mut t = vec![0.; n];
    let mut edges = Vec::with_capacity(n);
    let axes = (0..d)
        .map(Atom::Axis)
        .chain((0..d).map(Atom::Inverse))
        .chain((0..d).flat_map(|j| (0..j).map(move |k| Atom::Product(k, j))))
        .chain((0..d).flat_map(|j| (0..d).filter(move |&k| k != j).map(move |k| Atom::Ratio(k, j))));
    let tilted = std::iter::once_with(|| (d >= 2).then(|| oblique(x, &phi)).flatten()).flatten();
    for dir in axes.map(|axis| Direction { axis, side: None }).chain(tilted) {
        for (u, row) in t.iter_mut().zip(x.row_iter()) {
            *u = dir.axis.value(row) + dir.side.map_or(0., |(j, s)| s * row[j]);
        }
        if !all_finite(&t) {
            continue;
        }
        order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        // For heavy tails, measure shortness in the compactified coordinate
        // atan(t / scale) so dense central samples don't monopolize the vote.
        let reach = t[order[n / 7]].abs().max(t[order[n - 1 - n / 7]].abs());
        let heavy = t[order[0]].abs().max(t[order[n - 1]].abs()) > 4. * reach;
        let radius = if heavy { reach } else { f64::INFINITY };
        edges.clear();
        for pair in order.windows(2) {
            let (i, j) = (pair[0], pair[1]);
            let (a, b) = (t[i], t[j]);
            let turn = (phi[j] - phi[i]).abs();
            if turn > 0. && b > a && b.abs().max(a.abs()) < 3. * radius {
                let span = (b - a) / (1. + (2.5 * a / radius).powi(2));
                edges.push(Chord { a, b, turn, span });
            }
        }
        if edges.len() < N {
            continue;
        }
        edges.select_nth_unstable_by(N - 1, |a, b| a.span.total_cmp(&b.span));
        let short = &mut edges[..N];
        short.select_nth_unstable_by(N / 2, |a, b| a.span.total_cmp(&b.span));
        let smooth = short[..N / 2].iter().filter(|h| h.turn < 0.25).count();
        if smooth < N / 4 {
            continue;
        }
        short.sort_unstable_by(|a, b| a.span.total_cmp(&b.span));
        let unit = short.iter().map(|h| h.a.abs().max(h.b.abs())).fold(0., f64::max);
        if !unit.is_normal() {
            continue;
        }
        for h in &mut *short {
            h.a /= unit;
            h.b /= unit;
        }
        for (v, row) in t.iter_mut().zip(x.row_iter()) {
            *v = dir.axis.value(row) / unit;
        }
        let chords = short.first_chunk::<N>()?;
        if let Some(law) = locate(chords, smooth >= 2 * N / 5 && !heavy, |q| {
            let (p, q) = transport(chords, q)?;
            dir.recover(x, y, unit, &t, p, q)
        }) {
            return Some(law);
        }
    }
    None
}
