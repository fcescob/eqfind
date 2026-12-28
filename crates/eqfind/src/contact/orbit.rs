//! A few readings on the slow end of a one-sided clock can fix its rate
//! even when the fast end is far beyond the sampling frequency. Project
//! log angular distance on pairs of coordinates. The center and outer
//! amplitude are fitted on the original readings, never on the envelope.
use super::*;
use crate::phase_geometry::fit;
use eqfind_core::linalg::max_abs;

const K: usize = 6;
type Trace = [f64; K];

fn regress(u: Trace, v: Trace, z: Trace) -> Option<([f64; 3], Trace)> {
    let center = |q: Trace| q.iter().sum::<f64>() / K as f64;
    let (a, b, c) = (center(u), center(v), center(z));
    let (mut aa, mut ab, mut bb, mut az, mut bz) = (0., 0., 0., 0., 0.);
    for i in 0..K {
        let (x, y, t) = (u[i] - a, v[i] - b, z[i] - c);
        aa += x * x;
        ab += x * y;
        bb += y * y;
        az += x * t;
        bz += y * t;
    }
    let det = aa * bb - ab * ab;
    if !(det > 1e-12 * aa * bb) {
        return None;
    }
    let left = (az * bb - bz * ab) / det;
    let right = (bz * aa - az * ab) / det;
    let offset = c - left * a - right * b;
    let error = std::array::from_fn(|i| z[i] - (left * u[i] + right * v[i] + offset));
    Some(([left, right, offset], error))
}

// For an even carrier the largest reading is a lower bound, not a phase
// origin. Project the height derivative through the same two coordinates
// before moving that bound. Logarithms turn the angular scale into a bias.
fn estimate(u: Trace, v: Trace, mut z: Trace, even: bool) -> Option<[f64; 3]> {
    let gap = if even { z.map(|l| 2. * (0.5 * l.exp()).sin().powi(2)) } else { [0.; K] };
    let mut extra = 0.;
    for _ in 0..8 {
        let ([a, b, c], e) = regress(u, v, z)?;
        let loss = max_abs(&e);
        if loss < 1e-4 {
            return Some([a, b, c.exp()]);
        }
        if !even || loss > 0.25 {
            break;
        }
        let slope = z.map(|l| {
            let t = l.exp();
            1. / (t * t.tan() * (1. + extra))
        });
        let (_, d) = regress(u, v, slope)?;
        let dot = eqfind_core::linalg::dot;
        let step = -dot(&d, &e) / dot(&d, &d);
        if !step.is_finite() || !(0. ..=0.01).contains(&(extra + step)) {
            break;
        }
        extra += step;
        z = gap.map(|g| (2. * ((g + extra) / (2. * (1. + extra))).sqrt().asin()).ln());
    }
    None
}

struct Ridge<'a> {
    x: &'a Mat,
    y: &'a [f64],
    a: Atom,
    b: Atom,
    f: Fun,
}

impl Ridge<'_> {
    fn refine(&self, start: [f64; 4]) -> Option<Expr> {
        let [a, b, g, amplitude] = start;
        let mut rows = Vec::with_capacity(self.y.len());
        let mut extent = 0f64;
        for (i, r) in self.x.row_iter().enumerate() {
            let (s, t) = (self.a.at(r), self.b.at(r));
            let phase = g * (a * s + b * t).exp();
            if !phase.is_finite() {
                return None;
            }
            extent = extent.max(phase);
            if (1e-7..=16.).contains(&phase) {
                if (self.f.apply(phase) - self.y[i] / amplitude).abs() > 0.05 {
                    return None;
                }
                rows.push((i, s, t));
            }
        }
        if rows.len() < 24 {
            return None;
        }
        let [a, b, g, h] = fit(rows.len(), 10, start, |j, [a, b, g, h]| {
            let (i, s, t) = rows[j];
            let phase = g * (a * s + b * t).exp();
            let (sin, cos) = phase.sin_cos();
            let (u, d) = if self.f == Fun::Sin { (sin, cos) } else { (cos, -sin) };
            let w = 1. / phase.max(1.);
            let df = w * h * phase * d;
            (w * (self.y[i] - h * u), [s * df, t * df, df / g, w * u])
        })?;
        if ![a, b, g, h].iter().all(|v| v.is_finite()) || g <= 0. {
            return None;
        }
        if extent > 1e4
            && let (Atom::Ratio(i, k), Atom::Ratio(j, l)) = (self.a, self.b)
            && k == l
            && let Some(expr) = clock_gauge::refine(self.x, self.y, [i, j, k], self.f, [a, b, g, h])
        {
            return Some(expr);
        }
        let cols = Columns::new(self.x);
        let mut loss = 1e-16;
        let mut best = None;
        let width = if extent > 1e4 { 5 } else { 1 };
        let mut pred = vec![0.; self.y.len()];
        // A shared divisor permits several equivalent placements of the
        // scale. Choose one global evaluation order on all support rows.
        let mut offer = |p: Expr| {
            let arg = function(Fun::Exp, p);
            let Some(clock) = predict(&arg, &cols) else {
                return;
            };
            'gain: for &r in &nearby(g)[..width] {
                for ((t, &v), &y) in pred.iter_mut().zip(&clock).zip(self.y) {
                    *t = h * self.f.apply(r * v);
                    if (y != 0. && t.signum() != y.signum()) || (*t - y).abs() > 1e-7 * (h.abs() + y.abs()) {
                        continue 'gain;
                    }
                }
                if let Some(err) = fvu(&pred, self.y)
                    && err < loss
                {
                    loss = err;
                    best = Some(scale(h, function(self.f, scale(r, arg.clone()))));
                }
            }
        };
        for &u in &nearby(coefficient(a))[..width] {
            for &v in &nearby(coefficient(b))[..width] {
                offer(add(scale(u, self.a.expr()), scale(v, self.b.expr())));
                if matches!(self.a, Atom::Ratio(..) | Atom::Product(..)) || matches!(self.b, Atom::Ratio(..) | Atom::Product(..)) {
                    let scaled = |g, t: Atom| match t {
                        Atom::Ratio(i, k) => div(scale(g, axis(i)), axis(k)),
                        Atom::Product(i, j, 1) => mul(scale(g, axis(i)), axis(j)),
                        _ => scale(g, t.expr()),
                    };
                    offer(add(scaled(u, self.a), scaled(v, self.b)));
                }
                if let (Atom::Ratio(i, k), Atom::Ratio(j, l)) = (self.a, self.b)
                    && k == l
                {
                    offer(div(add(scale(u, axis(i)), scale(v, axis(j))), axis(k)));
                    for (left, right, r, s) in [(i, j, u, v), (j, i, v, u)] {
                        if r == 0. || !(s / r).is_finite() {
                            continue;
                        }
                        let top = add(axis(left), scale(s / r, axis(right)));
                        offer(div(scale(r, top.clone()), axis(k)));
                        offer(scale(r, div(top, axis(k))));
                    }
                }
            }
        }
        best
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=6).contains(&x.cols()) || y.len() < 64 || y.len() != x.rows() {
        return None;
    }
    let peak = max_abs(y);
    if !peak.is_normal() {
        return None;
    }
    let mut order = vec![0; y.len()];
    let cols = Columns::new(x);
    let mut atoms = Atom::dictionary(x.cols());
    atoms.remove(0);
    atoms.extend(Atom::primitives(&cols).into_iter().filter(|a| !matches!(a, Atom::Axis(_))));
    atoms.extend((0..x.cols()).map(Atom::Inverse));
    for (f, sign) in [(Fun::Sin, 1.), (Fun::Cos, 1.), (Fun::Cos, -1.)] {
        let height = if (1. - peak).abs() < 0.0001 { 1. } else { peak };
        let angle = |j: usize| {
            let v = (sign * y[j] / height).clamp(-1., 1.);
            if f == Fun::Sin { v.abs().asin() } else { v.acos() }
        };
        let mut n = 0;
        for i in 0..y.len() {
            let v = sign * y[i] / height;
            let near = if f == Fun::Sin { v.abs() < 0.25 && v != 0. } else { v > 0.97 && v < 1. - 1e-11 };
            if near {
                order[n] = i;
                n += 1;
            }
        }
        if n < K {
            continue;
        }
        let rows = &mut order[..n];
        rows.sort_unstable_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()));
        if f == Fun::Cos {
            rows.reverse();
        }
        if angle(rows[0]) > 0.015 {
            continue;
        }
        let h = if f == Fun::Sin { height.copysign(y[rows[0]]) } else { sign * height };
        for start in [0, 1, 3, n.saturating_sub(K)] {
            if start + K > n || (start > 0 && angle(rows[start]) > 0.1) {
                continue;
            }
            let pivot: [usize; K] = std::array::from_fn(|i| rows[start + i]);
            if f == Fun::Sin && pivot.iter().any(|&i| y[i].signum() != h.signum()) {
                continue;
            }
            let z = pivot.map(|i| angle(i).ln());
            if z[K - 1] - z[0] < 0.15 {
                continue;
            }
            let bank: Vec<_> = atoms.iter().map(|&a| (a, pivot.map(|i| a.at(x.row(i))))).collect();
            for (i, &(a, u)) in bank.iter().enumerate() {
                for &(b, v) in &bank[..i] {
                    if let Some([p, q, r]) = estimate(u, v, z, f == Fun::Cos)
                        && let Some(law) = (Ridge { x, y, a, b, f }).refine([p, q, r, h])
                    {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}
