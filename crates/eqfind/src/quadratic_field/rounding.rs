use super::{Panel, product};
use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, lstsq, median, ptp};
use eqfind_core::{Columns, Expr, Mat};

#[derive(Clone, Copy)]
struct Axis {
    i: usize,
    k: i32,
}

impl Axis {
    fn value(self, row: &[f64]) -> f64 {
        row[self.i].powi(self.k)
    }
    fn expr(self) -> Expr {
        Expr::sym(self.i).powi(self.k.into())
    }
}

fn ulp(a: f64) -> f64 {
    a.next_up() - a
}

pub(crate) struct Numerical {
    pub(crate) expr: Expr,
    a: Axis,
    b: Axis,
    power: i32,
    gain: f64,
}

impl Numerical {
    pub(crate) fn agrees(&self, x: &Mat, y: &[f64]) -> bool {
        let Some(pred) = predict(&self.expr, &Columns::new(x)) else { return false };
        let mut shifted = 0;
        for ((row, &p), &v) in x.row_iter().zip(&pred).zip(y) {
            let unit = self.gain * ulp(self.a.value(row)) / self.b.value(row);
            let k = v.powi(self.power) / unit;
            let d = p.powi(self.power) / unit;
            let tol = 32. * f64::EPSILON * k.abs();
            if (v == 0.) != (p == 0.)
                || (v != 0. && p.signum() != v.signum())
                || !k.is_finite()
                || tol > 0.01
                || (k - k.round()).abs() > tol
                || (k - d).abs() > 1. + 2. * tol
            {
                return false;
            }
            shifted += usize::from((k - d).abs() > 2. * tol);
        }
        shifted * 20 <= y.len() && fvu(&pred, y).is_some_and(|s| s < 1e-8)
    }
}

pub(crate) fn pitch(z: &mut [f64]) -> Option<f64> {
    if !all_finite(z) {
        return None;
    }
    z.sort_unstable_by(f64::total_cmp);
    let mut gain = z[0];
    if gain <= 0. {
        return None;
    }
    let mut divisor = 1.;
    for &v in &z[1..] {
        let ratio = v / gain;
        if (ratio - ratio.round()).abs() <= 32. * f64::EPSILON * ratio {
            continue;
        }
        let q = limit_denominator(ratio, 1 << 20)?;
        if (q.to_f64() - ratio).abs() > 16. * f64::EPSILON * ratio {
            return None;
        }
        divisor *= q.denom() as f64;
        gain = z[0] / divisor;
        if divisor > (1 << 22) as f64 {
            return None;
        }
    }
    for v in z.iter_mut() {
        let n = *v / gain;
        if n > 1e12 || (n - n.round()).abs() > 32. * f64::EPSILON * n {
            return None;
        }
        *v /= n.round();
    }
    Some(median(z))
}

fn interval(root: f64, base: f64, term: f64) -> Option<(f64, f64)> {
    let mut lo = root * root;
    if !lo.is_normal() || lo.sqrt() != root || !term.is_normal() {
        return None;
    }
    let mut hi = lo;
    while lo.next_down().sqrt() == root {
        lo = lo.next_down();
    }
    while hi.next_up().sqrt() == root {
        hi = hi.next_up();
    }
    let left = (lo - base - (lo - lo.next_down()) * 0.5) / term;
    let right = (hi - base + ulp(hi) * 0.5) / term;
    Some((left.min(right), left.max(right)))
}

fn consensus(bounds: &mut [(f64, i32)]) -> Option<f64> {
    bounds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut live, mut most, mut center) = (0, 0, 0.);
    for w in bounds.windows(2) {
        live += w[0].1;
        if live > most && w[0].0 < w[1].0 {
            most = live;
            center = (w[0].0 + w[1].0) / 2.;
        }
    }
    (most as usize * 40 >= 19 * bounds.len() && center.is_normal()).then_some(center)
}

fn recover(x: &Mat, y: &[f64], power: i32, powers: &[i32]) -> Option<Numerical> {
    let m = product(powers);
    let vals = predict(&m, &Columns::new(x))?;
    let ratios: Vec<_> = y.iter().zip(&vals).map(|(v, t)| v.powi(power) / t).collect();
    if !(1e-10..0.1).contains(&(ptp(&ratios) / median(&ratios).abs())) {
        return None;
    }
    let mut z = vec![0.; y.len()];
    let mut bounds = Vec::with_capacity(2 * y.len());
    for i in 0..x.cols() {
        for k in 1..=4 {
            let a = Axis { i, k };
            let steps: Vec<_> = x.row_iter().map(|row| ulp(a.value(row))).collect();
            if x.row_iter().any(|row| a.value(row) <= 0.) {
                continue;
            }
            let denominators = (0..x.cols()).flat_map(|j| [-2, -1, 1, 2].map(|l| Axis { i: j, k: l }));
            for b in std::iter::once(Axis { i, k: 0 }).chain(denominators) {
                for (j, row) in x.row_iter().enumerate() {
                    z[j] = (y[j].powi(power) * b.value(row) / steps[j]).abs();
                }
                let Some(gain) = pitch(&mut z) else { continue };
                for real_power in [false, true] {
                    let mut build = || {
                        bounds.clear();
                        for (j, row) in x.row_iter().enumerate() {
                            let v = a.value(row);
                            let u = b.value(row);
                            let n = (y[j].powi(power) * u / (gain * steps[j])).round();
                            let root = v + n * steps[j];
                            let base = if real_power { row[i].powf((2 * k) as f64) } else { row[i].powi(2 * k) };
                            let (lo, hi) = interval(root, base, v * u * vals[j])?;
                            bounds.extend([(lo, 1), (hi, -1)]);
                        }
                        let c = consensus(&mut bounds)?;
                        let base = if real_power { Expr::sym(i).pow(&Expr::float((2 * k) as f64)) } else { Expr::sym(i).powi((2 * k).into()) };
                        let root = (base + Expr::float(c) * a.expr() * b.expr() * &m).sqrt();
                        let ratio = (root - a.expr()) / b.expr();
                        let expr = if power == 1 { Expr::float(gain) * ratio } else { Expr::float(y[0].signum() * gain.sqrt()) * ratio.sqrt() };
                        let candidate = Numerical { expr, a, b, power, gain };
                        candidate.agrees(x, y).then_some(candidate)
                    };
                    if let Some(model) = build() {
                        return Some(model);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn fit(panel: &Panel) -> Option<Numerical> {
    let fit = lstsq(&panel.log_x, &panel.log_y, None).ok()?;
    if fit.residual_ss? > 1e-5 * panel.y.len() as f64 {
        return None;
    }
    for p in 1..=panel.powers {
        let powers: Vec<_> = fit.x[..panel.x.cols()].iter().map(|v| (v * p as f64).round() as i32).collect();
        if !powers.iter().all(|v| (-8..=8).contains(v)) {
            continue;
        }
        if let Some(mut model) = recover(panel.x, panel.y, p, &powers) {
            if let Some(ids) = panel.axes {
                model.a.i = ids[model.a.i];
                model.b.i = ids[model.b.i];
                model.expr = panel.restore(model.expr);
            }
            return Some(model);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_late_odd_count_breaks_a_coarser_lattice() {
        let mut data = [12., 22., 14., 8., 80., 18., 30., 905., 44., 110.].map(|v| v * 1.27163);
        assert!((super::pitch(&mut data).unwrap() - 1.27163).abs() < 1e-14);
    }
}
