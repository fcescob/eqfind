use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::lstsq_gelsy;
use eqfind_core::{Columns, Expr, Fun, Mat, Node};

use super::quotient::{clocks, monomial};
use crate::quadratic_field::pitch;

pub(crate) struct Grid {
    clock: Expr,
    unit: Expr,
    power: i32,
    rate: f64,
}

fn rate(t: &[f64], counts: impl Iterator<Item = f64>) -> Option<f64> {
    let (mut lo, mut hi) = (0_f64, f64::INFINITY);
    let (mut low, mut high) = (f64::INFINITY, 0_f64);
    for (&x, z) in t.iter().zip(counts) {
        let n = z.round();
        if !(1. ..=1e12).contains(&n) || (z - n).abs() > 128. * f64::EPSILON * n || !x.is_normal() {
            return None;
        }
        lo = lo.max((n - 0.5) / x.abs());
        hi = hi.min((n + 0.5) / x.abs());
        if lo >= hi {
            return None;
        }
        low = low.min(n);
        high = high.max(n);
    }
    let mid = lo + 0.5 * (hi - lo);
    (low < high && mid.is_normal()).then_some(mid)
}

impl Grid {
    pub(crate) fn checked(self, x: &Mat, y: &[f64]) -> Option<Expr> {
        let cols = Columns::new(x);
        let ticks = predict(&self.clock, &cols)?;
        let unit = predict(&self.unit, &cols)?;
        let counts = y.iter().zip(&unit).map(|(z, u)| (z / u).powi(self.power));
        rate(&ticks, counts)?;
        let rounded = Expr::raw(Node::Fun(Fun::Floor, Expr::float(self.rate) * self.clock + Expr::half()));
        let expr = self.unit * rounded.powi(self.power.into());
        let p = predict(&expr, &cols)?;
        let mut shifted = 0;
        for ((&a, &b), u) in p.iter().zip(y).zip(unit) {
            let distance = ((a / u).powi(self.power).round() - (b / u).powi(self.power).round()).abs();
            if !(distance <= 1.) {
                return None;
            }
            shifted += usize::from(distance > 0.);
        }
        (20 * shifted <= y.len() && fvu(&p, y)? < 1e-8).then_some(expr)
    }
}

pub(crate) fn fit(x: &Mat, y: &[f64]) -> Option<Grid> {
    let (n, d) = x.shape();
    if n < 6 * (d + 1) || y.contains(&0.) || x.as_slice().contains(&0.) {
        return None;
    }
    let logs = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { x[(i, j)].abs().ln() });
    let target: Vec<_> = y.iter().map(|z| z.abs().ln()).collect();
    let fit = lstsq_gelsy(&logs, &target, Some(1e-11)).ok()?;
    if fit.rank != d + 1 || fit.x[..d].iter().any(|a| a.abs() > 8. || (a - a.round()).abs() > 0.1) {
        return None;
    }
    let base = monomial(&fit.x[..d].iter().map(|a| a.round() as i32).collect::<Vec<_>>());
    let mut residual = predict(&base, &Columns::new(x))?;
    let sign = (y[0] / residual[0]).signum();
    let (mut lo, mut hi) = (f64::INFINITY, 0_f64);
    for (r, &v) in residual.iter_mut().zip(y) {
        *r = sign * v / *r;
        if !(*r > 0.) {
            return None;
        }
        lo = lo.min(*r);
        hi = hi.max(*r);
    }
    if !(hi > lo * (1. + 1e-10) && hi <= 3. * lo) {
        return None;
    }
    let mut grid = vec![0.; n];
    clocks(x, |t, powers, _, _| {
        for power in [1, -1] {
            let levels = || t.iter().zip(&residual).map(|(a, r)| a.abs() * r.powi(power));
            for (v, value) in grid.iter_mut().zip(levels()) {
                *v = value;
            }
            let Some(step) = pitch(&mut grid) else { continue };
            let Some(rate) = rate(t, levels().map(|z| z / step)) else { continue };
            let clock = monomial(powers).abs();
            let unit = Expr::float(sign) * &base * (Expr::float(step) / &clock).powi(power.into());
            return Some(Grid { clock, unit, power, rate });
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn direct_and_reciprocal_integer_measurements_must_share_one_clock() {
        let x = Mat::from_vec(192, 3, Generator::new(171).uniform_vec(0.35, 3., 576));
        for power in [1, -1] {
            let y: Vec<_> = x.row_iter().map(|row| -0.003 * row[2].powi(2) * (37.21 * row[0] / row[1]).round().powi(power)).collect();
            let law = fit(&x, &y).unwrap().checked(&x, &y).unwrap();
            for a in [0.87, 2.4, 4.12] {
                let expected = -0.012 * (37.21_f64 * a).round().powi(power);
                assert!((law.eval_at(&[a, 1., 2.]) / expected - 1.).abs() < 1e-10);
            }
            let mut corrupted = y.clone();
            corrupted[17] *= 1.00001;
            assert!(fit(&x, &y).unwrap().checked(&x, &corrupted).is_none());
        }
    }
}
