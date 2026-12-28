use super::sparse_composition::Slab;
use super::{Columns, Expr, Mat, PI, all_finite, finish, fvu, max_abs, solve};
use eqfind_core::Node;
use std::f64::consts::FRAC_PI_2;

mod lattice;
mod ridge;

const SHORT: usize = 16;

struct Sheet<'a> {
    x: &'a Mat,
    y: &'a [f64],
    slab: Slab,
}

#[derive(Clone, Copy)]
struct Wave {
    bias: f64,
    trend: f64,
    gain: f64,
    shift: f64,
}

impl Wave {
    fn expr(self, axis: Option<usize>, phase: Expr, number: fn(f64) -> Expr) -> Expr {
        let quarter = (self.shift / FRAC_PI_2).round();
        let mut angle = phase;
        let offset = self.shift - quarter * FRAC_PI_2;
        if offset.abs() > 1e-11 {
            angle = angle + number(offset);
        }
        let quadrant = quarter.rem_euclid(4.) as u8;
        let gain = if quadrant < 2 { self.gain } else { -self.gain };
        let mut law = number(gain) * if quadrant.is_multiple_of(2) { angle.sin() } else { angle.cos() };
        if let Some(axis) = axis {
            law = law + number(self.trend) * Expr::sym(axis);
        }
        if self.bias.abs() > 1e-12 * gain.abs() {
            law = law + number(self.bias);
        }
        law
    }
}

fn lift(angle: f64, k: i32) -> f64 {
    PI * k as f64 + if k % 2 == 0 { angle } else { -angle }
}

impl Sheet<'_> {
    fn refine<const N: usize>(
        &self,
        rows: &[usize],
        shift: f64,
        mut p: [f64; N],
        phase: impl Fn(usize, [f64; N]) -> (f64, [f64; N]),
    ) -> Option<(Wave, [f64; N])> {
        let [bias, trend, gain] = self.slab.trend;
        let mut wave = Wave { bias, trend, gain, shift };
        let axis = self.slab.axis;
        let width = N + 3 + usize::from(axis.is_some());
        for (n, steps) in [(rows.len(), 7), (self.y.len(), 4)] {
            let mut j = Mat::zeros(n, width);
            let mut errors = vec![0.; n];
            for pass in 0..steps {
                let mut worst = 0_f64;
                for (k, e) in errors.iter_mut().enumerate() {
                    let i = if n == self.y.len() { k } else { rows[k] };
                    let (arg, grad) = phase(i, p);
                    let (s, c) = (arg + wave.shift).sin_cos();
                    let u = axis.map_or(0., |a| self.x[(i, a)]);
                    let err = self.y[i] - (wave.bias + wave.trend * u + wave.gain * s);
                    worst = worst.max(err.abs());
                    let w = if n == self.y.len() { 1. / (1. + arg.abs()) } else { 1. };
                    *e = w * err;
                    let d = wave.gain * c * w;
                    let r = j.row_mut(k);
                    r[..N].copy_from_slice(&grad.map(|g| d * g));
                    r[N..N + 3].copy_from_slice(&[d, w, w * s]);
                    if axis.is_some() {
                        r[N + 3] = w * u;
                    }
                }
                if worst > gain * if pass < 3 { 0.3 } else { 1e-5 } {
                    return None;
                }
                let delta = solve(&mut j, &errors)?;
                for (v, d) in p.iter_mut().zip(&delta) {
                    *v += d;
                }
                wave.shift += delta[N];
                wave.bias += delta[N + 1];
                wave.gain += delta[N + 2];
                if axis.is_some() {
                    wave.trend += delta[N + 3];
                }
            }
        }
        Some((wave, p))
    }

    fn ray(&self, power: Power, basis: &[f64], order: &[usize]) -> Option<Expr> {
        let rows = &order[..SHORT];
        let ends = &rows[..6];
        let lo = *ends.iter().min_by(|&&i, &&j| basis[i].total_cmp(&basis[j]))?;
        let hi = *ends.iter().max_by(|&&i, &&j| basis[i].total_cmp(&basis[j]))?;
        let span = basis[hi] - basis[lo];
        if !span.is_normal() {
            return None;
        }
        let a = self.slab.z[lo].asin();
        let b = self.slab.z[hi].asin();
        let mut checks = ends.iter().copied().filter(|&i| i != lo && i != hi);
        let checks: [_; 4] = std::array::from_fn(|_| {
            let i = checks.next().unwrap();
            ((basis[i] - basis[lo]) / span, self.slab.z[i])
        });
        for k in 0..=512_i32 {
            let j = if k % 2 == 0 { k / 2 } else { -(k + 1) / 2 };
            let turn = lift(b, j) - a;
            if !checks.iter().all(|&(f, z)| ((a + turn * f).sin() - z).abs() < 0.012) {
                continue;
            }
            let g = turn / span;
            let shift = a - g * basis[lo];
            if let Some((wave, [rate])) = self.refine(rows, shift, [g], |i, [r]| (r * basis[i], [basis[i]]))
                && let Some(law) = power.emit(self, wave, rate)
            {
                return Some(law);
            }
        }
        None
    }

    fn rays(&self, rows: &mut [usize]) -> Option<Expr> {
        let d = self.x.cols();
        let mut basis = vec![0.; self.y.len()];
        for i in 0..d {
            for j in i..d {
                for &(m, n) in &[(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (1, 2), (2, 1), (1, 3), (3, 1)] {
                    if i == j && (m != n || m == 1) {
                        continue;
                    }
                    let power = Power { i, j, m, n: if i == j { 0 } else { n } };
                    for (t, r) in basis.iter_mut().zip(self.x.row_iter()) {
                        let (u, v) = power.values(r);
                        *t = u * v;
                    }
                    if !all_finite(&basis) {
                        continue;
                    }
                    let cmp = |&a: &usize, &b: &usize| basis[a].abs().total_cmp(&basis[b].abs());
                    rows.select_nth_unstable_by(SHORT - 1, cmp);
                    rows[..SHORT].sort_unstable_by(cmp);
                    if let Some(law) = self.ray(power, &basis, rows) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Power {
    i: usize,
    j: usize,
    m: i32,
    n: i32,
}

impl Power {
    fn values(self, row: &[f64]) -> (f64, f64) {
        (row[self.i].powf(self.m as f64), row[self.j].powf(self.n as f64))
    }

    fn ordinary(self, rate: f64, num: fn(f64) -> Expr) -> Expr {
        num(rate) * Expr::sym(self.i).powi(self.m as i64) * Expr::sym(self.j).powi(self.n as i64)
    }

    fn emit(self, sheet: &Sheet<'_>, wave: Wave, rate: f64) -> Option<Expr> {
        let gain = sheet.slab.trend[2];
        let law = finish(sheet.x, sheet.y, gain, |num| wave.expr(sheet.slab.axis, self.ordinary(rate, num), num));
        if let Some(e) = &law
            && fvu(&Columns::new(sheet.x).eval(e), sheet.y).is_some_and(|v| v < 1e-24)
        {
            return law;
        }
        let mut best = f64::INFINITY;
        let mut choice = None;
        let mut g = rate;
        for _ in 0..6 {
            g = g.next_down();
        }
        for _ in 0..13 {
            for flip in [false, true] {
                let mut loss = 0.;
                for (r, &y) in sheet.x.row_iter().zip(sheet.y) {
                    let (s, t) = self.values(r);
                    let theta = if flip { g * t * s } else { g * s * t };
                    let trend = wave.bias + sheet.slab.axis.map_or(0., |a| wave.trend * r[a]);
                    let e = (y - trend - wave.gain * (theta + wave.shift).sin()) / gain;
                    loss += e.abs().min(1e-6);
                    if loss >= best {
                        break;
                    }
                }
                if loss < best {
                    choice = Some((g, flip));
                    best = loss;
                }
            }
            g = g.next_up();
        }
        let (g, flip) = choice?;
        let pow = |j, p| match p {
            0 => Expr::one(),
            1 => Expr::sym(j),
            _ => Expr::raw(Node::Pow(Expr::sym(j), Expr::float(p as f64))),
        };
        let mul = |a, b| Expr::raw(Node::Mul(Box::new([a, b])));
        let (s, t) = (pow(self.i, self.m), pow(self.j, self.n));
        let (u, v) = if flip { (t, s) } else { (s, t) };
        let phase = mul(mul(Expr::float(g), u), v);
        finish(sheet.x, sheet.y, gain, |num| wave.expr(sheet.slab.axis, phase.clone(), num)).or(law)
    }
}

fn search(x: &Mat, y: &[f64], loading: Option<usize>) -> Option<Expr> {
    let slab = if loading.is_some() {
        let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let gain = (hi - lo) / 2.;
        let bias = lo + gain;
        if !gain.is_normal() || bias.abs() > 0.6 * gain {
            return None;
        }
        let z: Vec<_> = y.iter().map(|v| (v - bias) / gain).collect();
        let mut faces = [0; 2];
        for &v in &z {
            if v.abs() > 0.94 {
                faces[usize::from(v > 0.)] += 1;
            }
        }
        if faces.into_iter().any(|count| count * 18 < z.len()) {
            return None;
        }
        Slab { axis: None, trend: [bias, 0., gain], z }
    } else {
        Slab::new(x, y)?
    };
    let mut rows: Vec<_> = (0..y.len()).filter(|&i| slab.z[i].powi(2) < 1. - 1. / 64.).collect();
    if rows.len() < SHORT || !max_abs(&slab.z).is_finite() {
        return None;
    }
    let sheet = Sheet { x, y, slab };
    sheet.rays(&mut rows).or_else(|| lattice::recover(&sheet, &rows, loading)).or_else(|| ridge::recover(&sheet, &rows))
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=6).contains(&x.cols()) || y.len() < 80 || x.rows() != y.len() {
        return None;
    }
    if let Some(law) = search(x, y, None) {
        return Some(law);
    }
    let mut normalized = Vec::with_capacity(y.len());
    for j in 0..x.cols() {
        let rows: Vec<_> = if x.col_iter(j).any(|v| v == 0.) { (0..x.rows()).filter(|&i| x[(i, j)] != 0.).collect() } else { Vec::new() };
        let sparse = !rows.is_empty();
        for divide in [true, false] {
            if sparse && !divide {
                continue;
            }
            normalized.clear();
            normalized.extend(y.iter().zip(x.col_iter(j)).filter_map(|(&t, v)| {
                if v == 0. && t == 0. {
                    None
                } else if divide {
                    Some(t / v)
                } else {
                    Some(t * v)
                }
            }));
            if normalized.len() < 80 || !all_finite(&normalized) {
                continue;
            }
            let subset = sparse.then(|| x.select_rows(&rows));
            if let Some(law) = search(subset.as_ref().unwrap_or(x), &normalized, Some(j)) {
                let factor = Expr::sym(j).powi(if divide { 1 } else { -1 });
                if let Some(out) = finish(x, y, max_abs(y), |_| &factor * &law) {
                    return Some(out);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests;
