use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, dot, lstsq_gelsy, median, norm, ptp};
use eqfind_core::{Columns, Expr, Mat, Num, Rat};

pub(super) struct Variation {
    pub(super) expr: Expr,
    leading: Expr,
}

impl Variation {
    pub(super) fn agrees(&self, x: &Mat, y: &[f64]) -> bool {
        let cols = Columns::new(x);
        let Some(p) = predict(&self.expr, &cols) else { return false };
        let Some(b) = predict(&self.leading, &cols) else { return false };
        let mut err = 0.;
        let mut signal = 0.;
        for ((target, a), m) in y.iter().zip(&p).zip(&b) {
            let rel = (target - a) / m;
            if !(rel.abs() < 1e-7 && a.signum() == target.signum()) {
                return false;
            }
            err += rel * rel;
            signal += ((target - m) / m).powi(2);
        }
        signal.is_finite() && err < 1e-4 * signal && fvu(&p, y).is_some_and(|s| s < 1e-16)
    }
}

struct Response<'a> {
    x: &'a Mat,
    logs: &'a Mat,
    y: &'a [f64],
    residual: Vec<f64>,
    leading: Expr,
}

impl Response<'_> {
    fn contrast(&self, i: usize, j: usize) -> Option<Variation> {
        let diff: Vec<_> = self.x.row_iter().map(|r| r[i] - r[j]).collect();
        let mut ids: Vec<_> = (0..self.x.rows()).filter(|&k| diff[k] != 0. && self.residual[k] != 0.).collect();
        if ids.len() < self.y.len() * 3 / 4 {
            return None;
        }
        let cut = ids.len() / 2;
        ids.select_nth_unstable_by(cut, |&a, &b| self.residual[b].abs().total_cmp(&self.residual[a].abs()));
        ids.truncate(cut);
        let target: Vec<_> = ids.iter().map(|&k| (self.residual[k] / diff[k]).abs().ln()).collect();
        if !all_finite(&target) {
            return None;
        }
        let design = self.logs.select_rows(&ids);
        let fit = lstsq_gelsy(&design, &target, Some(1e-11)).ok()?;
        if fit.rank != self.logs.cols() {
            return None;
        }
        let d = self.x.cols();
        let mut powers: Vec<_> = fit.x[..d].iter().map(|v| v.round().clamp(-8., 8.) as i32).collect();
        let mut best = None;
        let mut cost = norm(&self.residual) * 0.01;
        let mut values = vec![0.; self.x.rows()];
        let mut check = |p: &[i32]| {
            for ((v, r), delta) in values.iter_mut().zip(self.x.row_iter()).zip(&diff) {
                *v = r.iter().zip(p).filter(|(_, k)| **k != 0).fold(*delta, |a, (x, k)| a * x.powi(*k));
            }
            let scale = dot(&values, &self.residual) / dot(&values, &values);
            let loss = values.iter().zip(&self.residual).map(|(a, b)| (a * scale - b).powi(2)).sum::<f64>().sqrt();
            let charge = p.iter().map(|k| f64::from(k.abs()).ln_1p()).sum::<f64>();
            let penalized = loss * (2. * charge / self.y.len() as f64).exp();
            if penalized < cost {
                cost = penalized;
                best = Some((scale, p.to_vec()));
            }
        };
        check(&powers);
        for k in 0..d {
            if ptp(&self.logs.col(k)) < 0.02 {
                let prev = powers[k];
                for e in -4..=4 {
                    powers[k] = e;
                    check(&powers);
                }
                powers[k] = prev;
            }
        }
        let (scale, p) = best?;
        let m = Expr::product(p.iter().enumerate().filter(|(_, a)| **a != 0).map(|(i, &a)| Expr::sym(i).powi(a.into())));
        let law = &self.leading * (Expr::one() + Expr::float(scale) * m * (Expr::sym(i) - Expr::sym(j)));
        let candidate = Variation { expr: law, leading: self.leading.clone() };
        candidate.agrees(self.x, self.y).then_some(candidate)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Variation> {
    let (n, d) = x.shape();
    if n < 64 || d < 2 || x.as_slice().iter().any(|&v| v <= 0.) || y.iter().any(|&v| v.signum() != y[0].signum() || v == 0.) {
        return None;
    }
    let logs = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { x[(i, j)].ln() });
    let target: Vec<_> = y.iter().map(|v| v.abs().ln()).collect();
    let fit = lstsq_gelsy(&logs, &target, Some(1e-11)).ok()?;
    if fit.rank != d + 1 || logs.row_iter().zip(&target).any(|(r, t)| (dot(r, &fit.x) - t).abs() > 1e-4) {
        return None;
    }
    let powers: Vec<_> =
        fit.x[..d].iter().map(|&v| limit_denominator(v, 12).filter(|q| v.abs() <= 12. && (q.to_f64() - v).abs() < 0.005)).collect::<Option<_>>()?;
    let base = Expr::product(powers.iter().enumerate().filter(|(_, p)| !p.is_zero()).map(|(i, &p)| Expr::sym(i).pow(&Expr::num(Num::Rat(p)))));
    let cols = Columns::new(x);
    let mut residual = predict(&base, &cols)?;
    for (r, t) in residual.iter_mut().zip(y) {
        *r = t / *r;
    }
    let center = median(&residual);
    let c = limit_denominator(center, 64)?;
    let gain = c.to_f64();
    if gain == 0. || (center - gain).abs() > 1e-4 * gain.abs() {
        return None;
    }
    for r in &mut residual {
        *r = (*r - gain) / gain;
    }
    if !(1e-10..1e-3).contains(&(norm(&residual) / (n as f64).sqrt())) {
        return None;
    }
    let data = Response { x, logs: &logs, y, residual, leading: Expr::num(Num::Rat(c)) * base };
    for (i, &p) in powers.iter().enumerate() {
        if p == Rat::ZERO {
            continue;
        }
        for (j, &q) in powers[..i].iter().enumerate() {
            if p == -q
                && let Some(law) = data.contrast(i, j)
            {
                return Some(law);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_small_antisymmetric_term_must_explain_the_residual_not_only_the_leader() {
        let draw = |s| Mat::from_vec(128, 5, Generator::new(s).uniform_vec(0.7, 2.4, 640));
        let fit = draw(916);
        let truth = |r: &[f64]| -16. * r[2] * (r[4] / r[1]).powf(3. / 5.) * (1. + 8.31e-8 * r[3].powi(2) * (r[1] - r[4]) / r[0]);
        let y: Vec<_> = fit.row_iter().map(truth).collect();
        let law = propose(&fit, &y).unwrap();
        let test = draw(816);
        let target: Vec<_> = test.row_iter().map(truth).collect();
        assert!(law.agrees(&test, &target));
        assert!(fvu(&values(&law.expr, &test), &target).unwrap() < 1e-28);
        assert!(!law.agrees(&test, &values(&law.leading, &test)));
    }
}
