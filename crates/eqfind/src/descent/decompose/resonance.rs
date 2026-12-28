use super::*;
use std::f64::consts::{FRAC_PI_2, TAU};

fn apply(x: Expr, sine: bool) -> Expr {
    if sine { x.sin() } else { x.cos() }
}
fn branches(y: f64, sine: bool) -> [f64; 2] {
    let offset = if sine { FRAC_PI_2 } else { 0. };
    let angle = y.clamp(-1., 1.).acos();
    [offset - angle, offset + angle]
}

struct Phase<'a> {
    z: &'a [f64],
    bias: &'a [f64],
    gain: &'a [f64],
    drive: &'a [f64],
    outer: bool,
    inner: Option<bool>,
}
impl Phase<'_> {
    fn refine(&self, mut c: f64) -> Option<f64> {
        if !(1e-8..16.).contains(&c.abs()) {
            return None;
        }
        for _ in 0..4 {
            let (mut num, mut den) = (0., 0.);
            for i in 0..self.z.len() {
                let a = c * self.drive[i];
                let (v, d) = match self.inner {
                    Some(true) => a.sin_cos(),
                    Some(false) => (a.cos(), -a.sin()),
                    None => (a, 1.),
                };
                let (sn, cs) = (self.bias[i] + self.gain[i] * v).sin_cos();
                let (y, j) = if self.outer { (sn, cs) } else { (cs, -sn) };
                let r = self.z[i] - y;
                if r.abs() > 1e-5 {
                    return None;
                }
                let slope = j * self.gain[i] * d * self.drive[i];
                num += r * slope;
                den += slope * slope;
            }
            if !(den > 1e-14) {
                return None;
            }
            c += num / den;
        }
        c.is_finite().then_some(c)
    }

    fn anchor(&self) -> Option<usize> {
        (0..self.z.len())
            .filter(|&i| self.z[i].abs() < 0.99 && self.gain[i].abs() > 1e-4 && self.drive[i].abs() > 0.01)
            .min_by(|&i, &j| (self.drive[i].abs() - 0.45).abs().total_cmp(&(self.drive[j].abs() - 0.45).abs()))
    }

    fn root(&self, i: usize) -> Option<f64> {
        let g = self.gain[i];
        let d = self.drive[i];
        let radius = if self.inner.is_some() { g.abs() } else { (8. * g * d).abs() };
        for angle in branches(self.z[i], self.outer) {
            let t = angle - self.bias[i];
            let delta = t - TAU * (t / TAU).round();
            let turns = ((radius / TAU + 0.5).floor() as i32).min(8);
            for k in -turns..=turns {
                let v = (delta + k as f64 * TAU) / g;
                if let Some(inner) = self.inner {
                    if v.abs() > 1. + 1e-9 {
                        continue;
                    }
                    for theta in branches(v, inner) {
                        for l in -2..=2 {
                            if let Some(c) = self.refine((theta + l as f64 * TAU) / d) {
                                return Some(c);
                            }
                        }
                    }
                } else if let Some(c) = self.refine(v / d) {
                    return Some(c);
                }
            }
        }
        None
    }
}

pub(super) fn simple(s: &Solver, z: &[f64]) -> Option<Expr> {
    let axes = &s.axes;
    let cols = &s.cols;
    let one = vec![1.; z.len()];
    let mut drives = Vec::new();
    for (i, u) in axes.iter().enumerate() {
        for v in &axes[..=i] {
            let p = u * v;
            let values = cols.eval(&p);
            drives.push((p, values));
        }
    }
    let trial = |base: &Expr, gain: &Expr, drive: &Expr, mut t: Phase| {
        let i = t.anchor()?;
        for outer in [true, false] {
            t.outer = outer;
            if let Some(c) = t.root(i) {
                let q = rational(c) * drive;
                let angle = if let Some(k) = t.inner { apply(q, k) } else { q };
                let law = apply(base + gain * angle, outer);
                if accepts(cols, z, &law) {
                    return Some(law);
                }
            }
        }
        None
    };
    let direct = |base: Expr, drive: &Expr, values: &[f64]| {
        let phase = Phase { z, bias: &cols.eval(&base), gain: &one, drive: values, outer: true, inner: None };
        trial(&base, &Expr::one(), drive, phase)
    };
    for (i, u) in axes.iter().enumerate() {
        for (j, v) in axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for sign in [1i64, -1] {
                let base = u * (u + sign * v);
                if let Some(law) = direct(base, u, cols.col(i)) {
                    return Some(law);
                }
                let root = u.powi(2) + sign * v;
                let values = cols.eval(&root);
                if values.iter().all(|t| *t >= 0.) {
                    let values: Vec<_> = values.iter().map(|t| t.sqrt()).collect();
                    for w in axes {
                        if let Some(law) = direct(v + w, &root.sqrt(), &values) {
                            return Some(law);
                        }
                    }
                }
            }
            if axes.len() <= 5 {
                let base = u * v;
                let offset = cols.eval(&base);
                for (p, values) in &drives {
                    for inner in [true, false] {
                        let t = Phase { z, bias: &offset, gain: cols.col(i), drive: values, outer: true, inner: Some(inner) };
                        if let Some(law) = trial(&base, u, p, t) {
                            return Some(law);
                        }
                    }
                }
                let a = u - v.powi(2);
                if let Some(law) = direct(a, &u.sin(), &cols.eval(&u.sin())) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn folded_root(s: &Solver, z: &[f64], u: usize, v: usize, gate: &Expr) -> Option<Expr> {
    let (a, b) = (s.cols.col(u), s.cols.col(v));
    let mut rows: Vec<_> = (0..z.len()).filter(|&i| z[i].abs() < 0.99999).collect();
    if rows.len() < 8 {
        return None;
    }
    rows.sort_unstable_by_key(|&i| (a[i].abs() * (a[i] * a[i] + b[i] * b[i])).to_bits());
    let rows: [usize; 4] = rows[..4].try_into().unwrap();
    let mat = Mat::from_fn(4, 3, |i, j| {
        let r = rows[i];
        match j {
            0 => 1.,
            1 => a[r].powi(3),
            _ => a[r] * b[r] * b[r],
        }
    });
    let q = directions(&mat, 3..4).into_vec();
    let axes = &s.axes;
    let mut terms = Vec::with_capacity(2 * axes.len().pow(2) + 1);
    for (i, x) in axes.iter().enumerate() {
        for (j, y) in axes.iter().enumerate() {
            let values = rows.map(|r| s.x[(r, i)] * s.x[(r, j)].exp());
            if values.iter().all(|v| v.abs() < 1e6) {
                terms.push((values, Some((x, y, 1i64))));
                terms.push((values.map(|v| -v), Some((x, y, -1))));
            }
        }
    }
    terms.push(([0.; 4], None));
    let angles = rows.map(|r| z[r].clamp(-1., 1.).acos());
    const MASK: usize = (1 << 14) - 1;
    let mut buckets = [0u16; MASK + 1];
    let mut tag = 0;
    for c in [-2i64, -1, 1, 2] {
        for sign in [1i64, -1] {
            let shift = gate + c * &axes[u] + sign * &axes[v];
            let program = eqfind_core::Program::new(&shift);
            let base = rows.map(|r| program.at(s.x.row(r), &[]));
            for (extra, e) in &terms {
                for sine in [true, false] {
                    let offset = if sine { FRAC_PI_2 } else { 0. };
                    let choices: [[f64; 6]; 4] = std::array::from_fn(|i| {
                        let pair = [offset - angles[i], offset + angles[i]].map(|a| {
                            let v = a - base[i] - extra[i];
                            v - TAU * (v / TAU).floor()
                        });
                        std::array::from_fn(|k| (pair[k % 2] + TAU * (k / 2) as f64).powi(2))
                    });
                    // Join the two halves of the null projection before testing all 6^4 lifts.
                    // q is unit and each lift is below (3 TAU)^2. In millionths the tolerance
                    // is 0.02; truncating four terms leaves an integer residual of at most 4.
                    // The nine possible sums span two width-8 cells. Hash collisions only add
                    // work: the original floating-point test and branch order decide each fit.
                    let proj: [[i32; 6]; 4] = std::array::from_fn(|i| choices[i].map(|v| (q[i] * v * 1e6) as i32));
                    tag += 1;
                    for w in proj[2] {
                        for t in proj[3] {
                            let cell = ((-4 - w - t) >> 3) as usize & MASK;
                            buckets[cell] = tag;
                            buckets[(cell + 1) & MASK] = tag;
                        }
                    }
                    for (i, x) in choices[0].into_iter().enumerate() {
                        for (j, y) in choices[1].into_iter().enumerate() {
                            if buckets[((proj[0][i] + proj[1][j]) >> 3) as usize & MASK] != tag {
                                continue;
                            }
                            let sum = x * q[0] + y * q[1];
                            for w in choices[2] {
                                let sum = sum + w * q[2];
                                for t in choices[3] {
                                    if !((sum + t * q[3]).abs() <= 2e-8) {
                                        continue;
                                    }
                                    let Ok(fit) = lstsq_gelsy(&mat, &[x, y, w, t], Some(1e-12)) else {
                                        continue;
                                    };
                                    let k = fit.x[2].abs().sqrt();
                                    if !(0.01..32.).contains(&k) {
                                        continue;
                                    }
                                    let root = Expr::sum(
                                        [Expr::one(), axes[u].powi(3), &axes[u] * axes[v].powi(2)]
                                            .into_iter()
                                            .zip(fit.x)
                                            .map(|(h, c)| rational(c / (k * k)) * h),
                                    );
                                    let e = e.map_or_else(Expr::zero, |(x, y, sign)| sign * &(x * y.exp()));
                                    let law = apply(&shift + e + rational(k) * root.sqrt(), sine);
                                    if s.cols.eval(&law).iter().zip(z).all(|(p, y)| (p - y).abs() < 1e-9) {
                                        return Some(law);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn masked(s: &Solver, z: &[f64]) -> Option<Expr> {
    if s.axes.len() > 5 || ptp(z) < 1.5 {
        return None;
    }
    for (i, u) in s.axes.iter().enumerate() {
        if s.cols.col(i).iter().any(|t| *t <= 0.) {
            continue;
        }
        for (j, v) in s.axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for sign in [1i64, -1] {
                let h = (u + sign * v) * u.log();
                if !s.cols.eval(&h).iter().all(|t| *t > 0.) {
                    continue;
                }
                for k in 0..s.axes.len() {
                    if k == i || k == j {
                        continue;
                    }
                    if let Some(law) = folded_root(s, z, i, k, &h.log()) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn linear_phase(s: &Solver, z: &[f64]) -> Option<Expr> {
    let one = vec![1.; z.len()];
    for (i, u) in s.axes.iter().enumerate() {
        for (j, v) in s.axes.iter().enumerate() {
            if i == j {
                continue;
            }
            let mut t = Phase { z, bias: s.cols.col(i), gain: &one, drive: s.cols.col(j), outer: true, inner: None };
            let Some(anchor) = t.anchor() else { continue };
            for sine in [true, false] {
                t.outer = sine;
                if let Some(c) = t.root(anchor) {
                    let law = apply(u + rational(c) * v, sine);
                    if accepts(&s.cols, z, &law) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn exponential(s: &Solver, z: &[f64]) -> Option<Expr> {
    if ptp(z) < 1.5 {
        return None;
    }
    let axes = &s.axes;
    for (i, u) in axes.iter().enumerate() {
        for sign in [1i64, -1] {
            let exp: Vec<_> = s.cols.col(i).iter().map(|t| (sign as f64 * t).exp()).collect();
            for (j, a) in axes.iter().enumerate() {
                for (k, b) in axes[..=j].iter().enumerate() {
                    for (l, c) in axes[..=k].iter().enumerate() {
                        for sine in [false, true] {
                            if !(0..z.len()).all(|r| {
                                let arg = s.x[(r, j)] * s.x[(r, k)] * s.x[(r, l)] * exp[r];
                                let y = if sine { arg.sin() } else { arg.cos() };
                                (y - z[r]).abs() < 1e-7
                            }) {
                                continue;
                            }
                            let law = apply(a * b * c * (sign * u).exp(), sine);
                            if accepts(&s.cols, z, &law) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn coupled(s: &Solver, z: &[f64]) -> Option<Expr> {
    if ptp(z) < 1.5 {
        return None;
    }
    let mut products = Vec::new();
    for (i, u) in s.axes.iter().enumerate() {
        for v in &s.axes[..=i] {
            products.push(u * v);
        }
    }
    for (i, u) in s.axes.iter().enumerate() {
        for (j, v) in s.axes.iter().enumerate() {
            if i == j || s.cols.col(j).contains(&0.) {
                continue;
            }
            let g = s.cols.eval(&(u / v));
            let Some(anchor) =
                (0..z.len()).filter(|&i| z[i].abs() < 0.98 && (0.01..1.).contains(&g[i].abs())).min_by_key(|&i| (g[i].abs() - 0.3).abs().to_bits())
            else {
                continue;
            };
            let rows = [anchor, (anchor + 5) % z.len(), (anchor + 12) % z.len(), (anchor + 27) % z.len()];
            let h: Vec<_> = products.iter().map(|p| rows.map(|r| p.eval_at(s.x.row(r)))).collect();
            let angles = rows.map(|r| z[r].clamp(-1., 1.).acos());
            for (k, a) in h.iter().enumerate() {
                for (l, b) in h[..=k].iter().enumerate() {
                    for (t, w) in s.axes.iter().enumerate() {
                        let base = |r: usize| a[r] + b[r] + s.x[(rows[r], t)];
                        for offset in [0., FRAC_PI_2] {
                            for dir in [1., -1.] {
                                let delta = offset + dir * angles[0] - base(0);
                                let center = delta - TAU * (delta / TAU).round();
                                for n in -1..=1 {
                                    let rate = (center + n as f64 * TAU) / g[anchor];
                                    if rate.abs() > 8.
                                        || !(1..4).all(|r| {
                                            let p = base(r) + rate * g[rows[r]] - offset;
                                            ((p - TAU * (p / TAU).round()).abs() - angles[r]).abs() < 1e-6
                                        })
                                    {
                                        continue;
                                    }
                                    let law = apply(&products[k] + &products[l] + w + rational(rate) * u / v, offset != 0.);
                                    if accepts(&s.cols, z, &law) {
                                        return Some(law);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn logarithmic(s: &Solver, z: &[f64]) -> Option<Expr> {
    for (i, u) in s.axes.iter().enumerate() {
        for (j, v) in s.axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for (k, w) in s.axes.iter().enumerate() {
                let h = |t: usize| s.x[(t, i)].powi(2) * s.x[(t, j)] + s.x[(t, k)];
                if !(0..z.len()).all(|t| h(t) > 0.) {
                    continue;
                }
                for (l, x) in s.axes.iter().enumerate() {
                    for sine in [true, false] {
                        if !(0..z.len()).all(|t| {
                            let arg = s.x[(t, l)] / h(t).ln();
                            let y = if sine { arg.sin() } else { arg.cos() };
                            (y - z[t]).abs() < 1e-7
                        }) {
                            continue;
                        }
                        let law = apply(x / (u.powi(2) * v + w).log(), sine);
                        if accepts(&s.cols, z, &law) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}
