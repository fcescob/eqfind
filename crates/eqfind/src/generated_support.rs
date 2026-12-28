use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::LazyLock;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, max_abs, norm};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npz::Npz;

use crate::blocks::Network;

struct Decoder {
    net: Network<36, 72>,
    rates: Vec<f64>,
    powers: Vec<f64>,
    knots: Vec<f64>,
}

static MODEL: LazyLock<Decoder> = LazyLock::new(|| {
    let npz = Npz::from_bytes(include_bytes!("../support.npz")).expect("embedded support decoder");
    Decoder { net: Network::load(&npz, "shape"), rates: npz.f64("rates").unwrap().1, powers: npz.f64("powers").unwrap().1, knots: npz.f64("knots").unwrap().1 }
});

impl Decoder {
    fn decode(&self, profile: &[f64; 36], learned: bool) -> (f64, f64) {
        if learned {
            let mut s = 0.;
            let mut h = 0.;
            for (i, p) in self.net.probabilities(profile).into_iter().enumerate() {
                s += p * self.rates[i % 9];
                h += p * self.knots[i / 9];
            }
            (s, h)
        } else {
            let i = (0..36).min_by(|&i, &j| profile[i].total_cmp(&profile[j])).unwrap();
            (self.rates[i % 9], self.powers[i / 9])
        }
    }
}

struct Axis {
    mid: f64,
    span: f64,
    t: Vec<f64>,
}

impl Axis {
    fn new(v: &[f64]) -> Self {
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = hi - lo;
        let mid = lo + span * 0.5;
        let t = v.iter().map(|x| (x - mid) / span).collect();
        Self { mid, span, t }
    }
}

struct Peak {
    score: f64,
    axes: [usize; 2],
    slopes: [f64; 2],
    offset: f64,
}

fn peaks(axes: &[Axis], n: usize) -> Vec<Peak> {
    const PAIR: usize = 15;
    let mut peaks = Vec::new();
    let mut banks: Vec<Vec<(Vec<f64>, Vec<f64>)>> = Vec::new();
    let mut record = |i, j, k: usize, l: i32, c: f64, s: f64| {
        let score = c * c + s * s;
        if score > (0.42 * n as f64).powi(2) {
            peaks.push(Peak { score, axes: [i, j], slopes: [k as f64 * 0.5, l as f64 * 0.5], offset: -s.atan2(c) / TAU });
        }
    };
    for (i, axis) in axes.iter().enumerate() {
        let mut bank = Vec::with_capacity(PAIR);
        if axis.span > 0. {
            let (sin, cos): (Vec<_>, Vec<_>) = axis.t.iter().map(|v| (v * TAU * 0.5).sin_cos()).unzip();
            let (mut s, mut c) = (sin.clone(), cos.clone());
            for k in 1..=32 {
                if k > 1 {
                    record(i, i, k, 0, c.iter().sum(), s.iter().sum());
                }
                if k <= PAIR {
                    for (j, other) in banks.iter().enumerate() {
                        for (l, (a, b)) in other.iter().enumerate() {
                            if k + l < 2 {
                                continue;
                            }
                            let l = l as i32 + 1;
                            let (ca, cb, sa, sb) = (dot(&c, a), dot(&c, b), dot(&s, a), dot(&s, b));
                            record(i, j, k, l, ca - sb, sa + cb);
                            record(i, j, k, -l, ca + sb, sa - cb);
                        }
                    }
                    bank.push((c.clone(), s.clone()));
                }
                for r in 0..n {
                    (s[r], c[r]) = (s[r] * cos[r] + c[r] * sin[r], c[r] * cos[r] - s[r] * sin[r]);
                }
            }
        }
        banks.push(bank);
    }
    peaks.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    peaks
}

fn interior(peak: &Peak, axes: &[Axis]) -> Option<[f64; 3]> {
    let [i, j] = peak.axes;
    let [a, b] = peak.slopes;
    let points: Vec<_> = axes[i]
        .t
        .iter()
        .zip(&axes[j].t)
        .map(|(&t, &u)| {
            let u = if i == j { 0. } else { u };
            [t, u, (a * t + b * u + peak.offset).round()]
        })
        .collect();
    if points.iter().all(|p| p[2] == points[0][2]) {
        return None;
    }
    let mut polygon = vec![[a - 0.5, b - 0.5], [a + 0.5, b - 0.5], [a + 0.5, b + 0.5], [a - 0.5, b + 0.5]];
    let mut next = Vec::new();
    let mut width = 0.5;
    let mut best = None;
    for _ in 0..32 {
        let m = polygon.len() as f64;
        let [a, b] = [0, 1].map(|j| polygon.iter().map(|p| p[j]).sum::<f64>() / m);
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut left, mut right) = (points[0], points[0]);
        for &p in &points {
            let v = a * p[0] + b * p[1] - p[2];
            if v < low {
                (low, left) = (v, p);
            }
            if v > high {
                (high, right) = (v, p);
            }
        }
        if high - low < width {
            width = high - low;
            best = Some([a * TAU, if i == j { 0. } else { b * TAU }, -(high + low) * TAU * 0.5]);
        }
        let distance = |p: [f64; 2]| p[0] * (right[0] - left[0]) + p[1] * (right[1] - left[1]) - (right[2] - left[2]) - width + 1e-7;
        let mut prev = *polygon.last().unwrap();
        let mut d = distance(prev);
        for &p in &polygon {
            let e = distance(p);
            if (d < 0.) != (e < 0.) {
                next.push([0, 1].map(|k| prev[k] + (p[k] - prev[k]) * d / (d - e)));
            }
            if e < 0. {
                next.push(p);
            }
            (prev, d) = (p, e);
        }
        if next.is_empty() {
            break;
        }
        std::mem::swap(&mut polygon, &mut next);
        next.clear();
    }
    best.filter(|_| width > 0.2)
}

#[derive(Clone, Copy)]
enum Link {
    Plain,
    Log,
    Sqrt,
    Reciprocal,
    Exp,
}

impl Link {
    fn inverse(self, z: f64, scale: f64) -> f64 {
        match self {
            Self::Plain => z,
            Self::Log => (scale * z).exp(),
            Self::Sqrt => z * z,
            Self::Reciprocal => z.recip(),
            Self::Exp => z.ln(),
        }
    }

    fn apply(self, z: Expr, scale: f64) -> Expr {
        match self {
            Self::Plain => z,
            Self::Log => z.log() / constant(scale),
            Self::Sqrt => z.sqrt(),
            Self::Reciprocal => Expr::one() / z,
            Self::Exp => z.exp(),
        }
    }
}

fn reject(v: &mut [f64], basis: &[Vec<f64>]) {
    for q in basis {
        axpy(-dot(v, q), q, v);
    }
}

fn unit(v: &mut [f64]) -> bool {
    let n = norm(v);
    if !(n > 0. && n.is_finite()) {
        return false;
    }
    v.iter_mut().for_each(|t| *t /= n);
    true
}

struct Reading {
    link: Link,
    carrier: (usize, i8),
    scale: f64,
    target: Vec<f64>,
    profile: [f64; 36],
    score: f64,
}

struct Strip<'a> {
    cols: &'a Columns,
    y: &'a [f64],
    axes: &'a [Axis],
    ids: [usize; 2],
    phase: [f64; 3],
    weight: Vec<f64>,
    words: Vec<(usize, usize)>,
    monomials: Vec<Vec<f64>>,
    base: Vec<Vec<f64>>,
    amplitude: Vec<usize>,
}

impl<'a> Strip<'a> {
    fn new(cols: &'a Columns, y: &'a [f64], axes: &'a [Axis], ids: [usize; 2], phase: [f64; 3]) -> Self {
        let [i, j] = ids;
        let weight: Vec<_> = axes[i].t.iter().zip(&axes[j].t).map(|(t, u)| (phase[0] * t + phase[1] * u + phase[2]).cos()).collect();
        let mut words = Vec::new();
        let mut monomials = Vec::new();
        let mut base = Vec::new();
        let mut amplitude = Vec::new();
        let d = axes.len();
        let value = |a: usize, r| if a == d { 1. } else { cols.col(a)[r] };
        for a in (0..=d).rev() {
            for b in a..=d {
                let m: Vec<_> = (0..y.len()).map(|r| value(a, r) * value(b, r)).collect();
                let mut q: Vec<_> = m.iter().zip(&weight).map(|(v, w)| v * w).collect();
                let n = norm(&q);
                reject(&mut q, &base);
                if norm(&q) <= 1e-10 * n || !unit(&mut q) {
                    continue;
                }
                if a != i && b != i && (b == d || d <= 5) {
                    amplitude.push(words.len());
                }
                words.push((a, b));
                monomials.push(m);
                base.push(q);
            }
        }
        Self { cols, y, axes, ids, phase, weight, words, monomials, base, amplitude }
    }

    fn multiplier(&self, (j, halves): (usize, i8), r: usize) -> f64 {
        let m = self.monomials[j][r];
        match halves {
            -2 => m.recip(),
            1 => m.sqrt(),
            _ => m,
        }
    }

    fn readings(&self) -> Vec<Reading> {
        let mut out = Vec::new();
        let d = self.axes.len();
        let direct = (0..self.words.len()).map(|j| (j, 2));
        let axes = self.words.iter().enumerate().filter(|&(_, &(a, b))| a != d && b == d);
        let inverse = axes.clone().map(|(j, _)| (j, -2));
        let roots = axes.filter(|(j, _)| self.monomials[*j].iter().all(|v| *v > 0.)).map(|(j, _)| (j, 1));
        let mut z = vec![0.; self.y.len()];
        for carrier @ (j, _) in direct.chain(inverse).chain(roots) {
            for (r, v) in z.iter_mut().enumerate() {
                *v = self.y[r] * self.multiplier(carrier, r);
            }
            let positive = z.iter().all(|v| *v >= 0.);
            let scale = (18. / max_abs(&z)).min(1.);
            for (link, scale) in [
                (Link::Plain, 1.),
                (Link::Log, scale),
                (Link::Log, -scale),
                (Link::Log, 0.5 * scale),
                (Link::Sqrt, 1.),
                (Link::Reciprocal, 1.),
                (Link::Exp, 1.),
            ] {
                if self.words[j].1 != d && !matches!(link, Link::Log) {
                    continue;
                }
                if !positive && matches!(link, Link::Sqrt | Link::Exp) {
                    continue;
                }
                let mut target: Vec<_> = z.iter().zip(&self.weight).map(|(&v, w)| w * link.inverse(v, scale)).collect();
                let size = norm(&target);
                reject(&mut target, &self.base);
                if norm(&target) > 1e-11 * size && unit(&mut target) {
                    out.push(Reading { link, carrier, scale, target, profile: [0.; 36], score: 1. });
                }
            }
        }
        out
    }

    fn profiles(&self) -> Vec<Reading> {
        let mut readings = self.readings();
        let d = self.axes.len();
        let t = &self.axes[self.ids[0]].t;
        let mut basis = vec![vec![0.; t.len()]; d];
        let mut probe = vec![0.; t.len()];
        for (k, &h) in MODEL.powers.iter().enumerate() {
            let w: Vec<_> = self.weight.iter().map(|v| v.powf(1. + h)).collect();
            for (l, &s) in MODEL.rates.iter().enumerate() {
                for r in 0..t.len() {
                    probe[r] = w[r] * (s * t[r]).exp();
                }
                let mut rank = 0;
                for &j in &self.amplitude {
                    if self.words[j].1 != d {
                        continue;
                    }
                    let (prev, next) = basis.split_at_mut(rank);
                    let q = &mut next[0];
                    for r in 0..t.len() {
                        q[r] = probe[r] * self.monomials[j][r];
                    }
                    reject(q, &self.base);
                    reject(q, prev);
                    rank += usize::from(unit(q));
                }
                for reading in &mut readings {
                    let captured: f64 = basis[..rank].iter().map(|q| dot(q, &reading.target).powi(2)).sum();
                    let error = (1. - captured).max(0.).sqrt();
                    reading.profile[k * 9 + l] = error;
                    reading.score = reading.score.min(error);
                }
            }
        }
        readings.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
        readings
    }

    fn centered(&self, readings: &[Reading]) -> Option<Expr> {
        let [i, j] = self.ids;
        if i != j {
            return None;
        }
        let axis = &self.axes[i];
        let mut lo: f64 = 0.;
        let mut hi = f64::INFINITY;
        let origin = ((self.phase[2] - self.phase[0] * axis.mid / axis.span) / TAU).round();
        for (&x, &t) in self.cols.col(i).iter().zip(&axis.t) {
            if x == 0. {
                continue;
            }
            let k = (((self.phase[0] * t + self.phase[2]) / TAU).round() - origin).abs();
            lo = lo.max(TAU * (k - 0.25) / x.abs());
            hi = hi.min(TAU * (k + 0.25) / x.abs());
        }
        if !(lo < hi && hi.is_finite()) {
            return None;
        }
        let rate = [1., 10., 100., 1000., 10000.].into_iter().map(|s| ((lo + hi) * 0.5 * s).round() / s).find(|a| *a > lo && *a < hi)?;
        let phase = rate * axis.span;
        let offset = rate * axis.mid;
        let cosine: Vec<_> = self.cols.col(i).iter().map(|x| (rate * x).cos()).collect();
        if cosine.iter().any(|c| *c <= 0.) {
            return None;
        }
        for h in [-0.5, 0.5, -1., 1.] {
            for s in [axis.span, -axis.span, 0.] {
                let wave: Vec<_> = (0..self.y.len()).map(|r| self.weight[r] * cosine[r].powf(h) * (s * axis.t[r]).exp()).collect();
                let mut basis = Vec::new();
                for &j in &self.amplitude {
                    let mut v: Vec<_> = wave.iter().zip(&self.monomials[j]).map(|(x, m)| x * m).collect();
                    reject(&mut v, &self.base);
                    reject(&mut v, &basis);
                    if unit(&mut v) {
                        basis.push(v);
                    }
                }
                for r in readings {
                    if basis.iter().map(|b| dot(b, &r.target).powi(2)).sum::<f64>() > 1. - 1e-10
                        && let Some(law) = self.materialize(r, [phase, 0., offset, s, h, r.scale, 0.])
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn fit(&self, reading: &Reading, learned: bool) -> Option<Expr> {
        let [i, j] = self.ids;
        let (t, u) = (&self.axes[i].t, &self.axes[j].t);
        let (s, h) = MODEL.decode(&reading.profile, learned);
        let mut params = [self.phase[0], self.phase[1], self.phase[2], s, h, reading.scale, 0.];
        let n = t.len();
        let q = self.amplitude.len();
        let mut design = Mat::zeros(n, q);
        let mut col = vec![0.; n];
        let mut rhs = vec![0.; n];
        let mut phase = vec![0.; n];
        let mut log_cos = vec![0.; n];
        let mut wave = vec![0.; n];
        let mut active = vec![0, 2, 3, 4];
        if i != j {
            active.push(1);
        }
        if matches!(reading.link, Link::Log) {
            active.push(5);
            if self.words[reading.carrier.0].0 != self.axes.len() {
                active.push(6);
            }
        }
        let mut jac = Mat::zeros(n, q + active.len());
        let mut best = f64::INFINITY;
        let mut center = params;
        for it in 0..20 {
            let [a, b, c, s, h, scale, offset] = params;
            let shifted = |r: usize| (self.y[r] - offset) * self.multiplier(reading.carrier, r);
            for r in 0..n {
                phase[r] = a * t[r] + b * u[r] + c;
                log_cos[r] = phase[r].cos().ln();
                wave[r] = self.weight[r] * (s * t[r] + h * log_cos[r]).exp();
                rhs[r] = self.weight[r] * reading.link.inverse(shifted(r), scale);
            }
            reject(&mut rhs, &self.base);
            let size = norm(&rhs);
            if !unit(&mut rhs) || !wave.iter().all(|v| v.is_finite()) {
                return None;
            }
            for (k, &id) in self.amplitude.iter().enumerate() {
                for r in 0..n {
                    col[r] = self.monomials[id][r] * wave[r];
                }
                reject(&mut col, &self.base);
                design.set_col(k, &col);
                jac.set_col(k, &col);
            }
            let coeffs = lstsq_gelsy(&design, &rhs, Some(1e-12)).ok()?.x;
            let mut residual = design.matvec(&coeffs);
            for r in 0..n {
                residual[r] = rhs[r] - residual[r];
            }
            let loss = norm(&residual);
            if loss < 1e-14 || (loss < 5e-13 && loss >= best) {
                return self.materialize(reading, params);
            }
            if (it >= 5 && loss > 0.12) || (it >= 10 && loss > 0.01) {
                return None;
            }
            if loss >= best {
                params = std::array::from_fn(|k| 0.5 * (params[k] + center[k]));
                continue;
            }
            best = loss;
            center = params;
            for r in 0..n {
                wave[r] *= self.amplitude.iter().zip(&coeffs).map(|(&id, w)| w * self.monomials[id][r]).sum::<f64>();
            }
            for (k, &id) in active.iter().enumerate() {
                for r in 0..n {
                    col[r] = match id {
                        0..=2 => -h * phase[r].tan() * wave[r] * [t[r], u[r], 1.][id],
                        3 => t[r] * wave[r],
                        4 => log_cos[r] * wave[r],
                        _ => {
                            let z = shifted(r);
                            let slope = if id == 5 { z } else { -scale * self.multiplier(reading.carrier, r) };
                            -self.weight[r] * slope * (scale * z).exp() / size
                        }
                    };
                }
                reject(&mut col, &self.base);
                if id >= 5 {
                    axpy(-dot(&col, &rhs), &rhs, &mut col);
                }
                jac.set_col(q + k, &col);
            }
            let step = lstsq_gelsy(&jac, &residual, Some(1e-12)).ok()?.x;
            let mut delta = [0.; 7];
            for (k, &id) in active.iter().enumerate() {
                delta[id] = step[q + k];
            }
            let mut fraction = 1f64.min(4. / delta[3].abs()).min(1. / delta[4].abs()).min(0.7 * scale.abs() / delta[5].abs());
            for r in 0..n {
                let shift = delta[0] * t[r] + delta[1] * u[r] + delta[2];
                let angle = phase[r] - TAU * (phase[r] / TAU).round();
                let room = FRAC_PI_2 - shift.signum() * angle;
                fraction = fraction.min(0.9 * room / shift.abs());
            }
            params = std::array::from_fn(|k| params[k] + fraction * delta[k]);
        }
        None
    }

    fn materialize(&self, reading: &Reading, params: [f64; 7]) -> Option<Expr> {
        let [i, j] = self.ids;
        let [a, b, c, s, h, scale, offset] = params;
        let offset = if offset.abs() < 1e-11 { 0. } else { offset };
        let scale = if (scale.abs() - 1.).abs() < 1e-11 { scale.signum() } else { scale };
        let (x, y) = (&self.axes[i], &self.axes[j]);
        let (a, b, s) = (a / x.span, b / y.span, s / x.span);
        let c = c - a * x.mid - b * y.mid;
        let c = c - TAU * (c / TAU).round();
        let arg = constant(a) * Expr::sym(i) + constant(b) * Expr::sym(j);
        let wave = if c.abs() < 1e-13 {
            arg.cos()
        } else if (c + FRAC_PI_2).abs() < 1e-13 {
            arg.sin()
        } else if (c - FRAC_PI_2).abs() < 1e-13 {
            -arg.sin()
        } else {
            (arg + constant(c)).cos()
        };
        let slope = if s.abs() * x.span < 1e-12 { Expr::one() } else { (constant(s) * Expr::sym(i)).exp() };
        let feature = if (h + 0.5).abs() < 1e-13 {
            slope / wave.sqrt()
        } else if (h - 0.5).abs() < 1e-13 {
            slope * wave.sqrt()
        } else {
            slope * (constant(h) * wave.log()).exp()
        };
        let f = predict(&feature, self.cols)?;
        let mut rhs: Vec<_> = self.y.iter().enumerate().map(|(r, v)| reading.link.inverse((v - offset) * self.multiplier(reading.carrier, r), scale)).collect();
        let p = self.words.len();
        let mut design =
            Mat::from_fn(f.len(), p + self.amplitude.len(), |r, k| if k < p { self.monomials[k][r] } else { self.monomials[self.amplitude[k - p]][r] * f[r] });
        if matches!(reading.link, Link::Log) {
            for (r, v) in rhs.iter_mut().enumerate() {
                for x in design.row_mut(r) {
                    *x /= *v;
                }
                *v = 1.;
            }
        }
        let sizes = design.col_norms();
        for r in 0..design.rows() {
            for (v, w) in design.row_mut(r).iter_mut().zip(&sizes) {
                *v /= w;
            }
        }
        let fit = lstsq_gelsy(&design, &rhs, Some(1e-12)).ok()?.x;
        let cutoff = max_abs(&fit) * 1e-9;
        let ids: Vec<_> = (0..fit.len()).filter(|&j| fit[j].abs() > cutoff).collect();
        if !ids.iter().any(|&k| k >= p) || ids.len() > 24 {
            return None;
        }
        let coeff = lstsq_gelsy(&design.select_cols(&ids), &rhs, Some(1e-12)).ok()?.x;
        let mut background = Vec::new();
        let mut amplitude = Vec::new();
        let term = |j| if j == self.axes.len() { Expr::one() } else { Expr::sym(j) };
        for (&k, v) in ids.iter().zip(coeff) {
            let (a, b) = self.words[if k < p { k } else { self.amplitude[k - p] }];
            let c = v / sizes[k];
            let rounded = (c * 1e6).round() / 1e6;
            let c = if (rounded - c).abs() < 1e-12 * c.abs() { rounded } else { c };
            let value = constant(c) * term(a) * term(b);
            if k < p {
                background.push(value);
            } else {
                amplitude.push(value);
            }
        }
        let expr = reading.link.apply(Expr::sum(background) + Expr::sum(amplitude) * feature, scale);
        let (j, halves) = reading.carrier;
        let (a, b) = self.words[j];
        let carrier = term(a) * term(b);
        let expr = match halves {
            -2 => expr * carrier,
            1 => expr / carrier.sqrt(),
            _ => expr / carrier,
        };
        let expr = if offset == 0. { expr } else { expr + constant(offset) };
        let pred = predict(&expr, self.cols)?;
        (fvu(&pred, self.y)? <= 1e-22 && pred.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12)).then_some(expr)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64], full: bool, learned: bool) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || y.len() < 64 {
        return None;
    }
    let cols = Columns::new(x);
    let axes: Vec<_> = (0..x.cols()).map(|j| Axis::new(cols.col(j))).collect();
    let peaks = peaks(&axes, y.len());
    let (peak, phase) = peaks.iter().take(12).find_map(|p| Some((p, interior(p, &axes)?)))?;
    let [i, j] = peak.axes;
    for reverse in [false, true] {
        let mut ids = [i, j];
        let mut phase = phase;
        if reverse {
            if i == j {
                break;
            }
            ids.swap(0, 1);
            phase.swap(0, 1);
        }
        let strip = Strip::new(&cols, y, &axes, ids, phase);
        let readings = strip.profiles();
        if let Some(law) = strip.centered(&readings) {
            return Some(law);
        }
        for reading in readings.iter().take(if full { 5 } else { 2 }) {
            if reading.score < 0.8
                && let Some(expr) = strip.fit(reading, learned)
            {
                return Some(expr);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn observations(seed: u64, oblique: bool) -> (Mat, Vec<f64>) {
        let mut rows = Vec::new();
        let mut y = Vec::new();
        for row in Generator::new(seed).uniform_vec(-1.5, 1.5, 3 * 512).as_chunks::<3>().0 {
            let (t, u, v) = (row[0], row[1], row[2] + 2.);
            let phase = if oblique { 4.71 * t - 2.26 * u + 0.32 } else { 5.38 * t };
            if phase.cos() <= 0. {
                continue;
            }
            rows.extend([t, u, v]);
            let p = 2.1 + u * u + 0.2 * v * t;
            let q = 1.2 + 0.28 * u;
            y.push(if oblique { p + q * (0.73 * t).exp() * phase.cos().powf(-0.41) } else { 0.16 + 1.07 * (p + q * t.exp() / phase.cos().sqrt()).ln() / v });
            if y.len() == 112 {
                break;
            }
        }
        (Mat::from_vec(y.len(), 3, rows), y)
    }

    #[test]
    fn winding_numbers_are_relative_to_the_physical_origin() {
        let draw = |seed| {
            let mut rows = Vec::new();
            let mut values = Vec::new();
            for p in Generator::new(seed).uniform_vec(-4., 14., 2048).as_chunks::<2>().0 {
                let (t, u) = (p[0], p[1].abs() + 0.3);
                let gate = (2. * t).cos();
                if gate > 0. {
                    rows.extend([u, t]);
                    values.push((1.27 + u * t.exp() / gate.sqrt()).ln() / u.sqrt());
                    if values.len() == 128 {
                        break;
                    }
                }
            }
            (Mat::from_vec(values.len(), 2, rows), values)
        };
        let (x, y) = draw(1139);
        let (test, truth) = draw(1366);
        let law = propose(&x, &y, true, true).expect("positive branch and square-root units");
        assert!(fvu(&Columns::new(&test).eval(&law), &truth).unwrap() < 1e-22);
    }

    #[test]
    fn masked_coordinate_transfers_and_a_contradiction_vetoes_it() {
        for oblique in [false, true] {
            let (x, mut y) = observations(145, oblique);
            let (test, truth) = observations(763, oblique);
            let model = propose(&x, &y, true, true).expect("masked coordinate");
            let pred = predict(&model, &Columns::new(&test)).unwrap();
            assert!(fvu(&pred, &truth).unwrap() <= 1e-22, "{model}");
            assert!(pred.iter().zip(truth).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12));
            y[17] += 0.002;
            assert!(propose(&x, &y, true, true).is_none());
        }
    }
}
