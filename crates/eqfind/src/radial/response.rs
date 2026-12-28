use super::*;

const FLOOR: f64 = 64. * f64::EPSILON;

impl Logs {
    pub(super) fn near_power(&self, panel: &Panel) -> Option<Expr> {
        let fit = solve(&self.x, &self.y)?;
        let powers: Vec<_> = fit.iter().zip(&self.scale).map(|(b, s)| power(b / s)).collect::<Option<_>>()?;
        let m = panel.carrier(&powers);
        let mut ratio = predict(&m, &panel.cols)?;
        for (r, y) in ratio.iter_mut().zip(panel.y) {
            *r = y / *r;
        }
        if !all_finite(&ratio) {
            return None;
        }
        let gain = median(&ratio);
        if !gain.is_normal() {
            return None;
        }
        let residual: Vec<_> = ratio.iter().map(|r| (r - gain) / gain).collect();
        let peak = max_abs(&residual);
        if peak <= FLOOR {
            let law = number(gain) * m;
            return panel.accepts(&law).then_some(law);
        }
        if peak >= 0.125 {
            return None;
        }
        if peak <= 1e-3
            && let Some(law) = Self::split(panel, &powers, &m, &ratio, &residual)
        {
            return Some(law);
        }
        self.remainder(panel, &m, gain)
    }

    fn split(panel: &Panel, powers: &[i64], m: &Expr, ratio: &[f64], residual: &[f64]) -> Option<Expr> {
        let active: Vec<_> = powers.iter().enumerate().filter(|(_, p)| **p != 0).collect();
        let mut head = vec![0; powers.len()];
        for mask in 1..(1 << active.len()) - 1 {
            for (j, &(k, &p)) in active.iter().enumerate() {
                head[k] = if mask & (1 << j) != 0 { p } else { 0 };
            }
            let n = panel.carrier(&head);
            if let Some(law) = shifted(panel, &n, m, ratio, residual) {
                return Some(law);
            }
        }
        None
    }

    fn remainder(&self, panel: &Panel, m: &Expr, gain: f64) -> Option<Expr> {
        let q = limit_denominator(gain, 16)?;
        if q.is_zero() || (gain - q.to_f64()).abs() > 0.01 * gain.abs() {
            return None;
        }
        let base = Expr::num(Num::Rat(q)) * m;
        let mut r = predict(&base, &panel.cols)?;
        for (z, y) in r.iter_mut().zip(panel.y) {
            *z = y - *z;
        }
        let mut target: Vec<_> = r.iter().map(|z| z.abs().ln()).collect();
        if !all_finite(&target) {
            return None;
        }
        let mu = mean(&target);
        for t in &mut target {
            *t -= mu;
        }
        let d = self.x.cols();
        let mut a = Mat::from_fn(r.len(), d + 1, |i, j| if j < d { self.x[(i, j)] } else { 0. });
        for i in 0..d {
            for j in 0..i {
                for degree in 1..=4 {
                    for sign in [-1, 1] {
                        for k in 0..r.len() {
                            a[(k, d)] = (panel.cols.col(i)[k].powi(degree) + sign as f64 * panel.cols.col(j)[k].powi(degree)).abs().ln();
                        }
                        let center = a.col_iter(d).sum::<f64>() / r.len() as f64;
                        if !center.is_finite() {
                            continue;
                        }
                        for k in 0..r.len() {
                            a[(k, d)] -= center;
                        }
                        let Some(fit) = solve(&a, &target) else { continue };
                        let b = fit[d].round();
                        if b == 0. || b.abs() > 8. || (b - fit[d]).abs() > 1e-5 || a.row_iter().zip(&target).any(|(row, y)| (dot(row, &fit) - y).abs() > 1e-6) {
                            continue;
                        }
                        let Some(p) = fit.iter().zip(&self.scale).map(|(z, s)| power(z / s)).collect::<Option<Vec<_>>>() else { continue };
                        let z = Expr::sym(i).powi(degree.into()) + Expr::int(sign) * Expr::sym(j).powi(degree.into());
                        let shape = panel.carrier(&p) * z.powi(b as i64);
                        let Some(v) = predict(&shape, &panel.cols) else { continue };
                        let c = median(&v.iter().zip(&r).map(|(t, y)| y / t).collect::<Vec<_>>());
                        if c.is_normal() {
                            let law = &base + eqfind_core::constants::constant(c) * shape;
                            if panel.accepts(&law) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

fn shifted(panel: &Panel, head: &Expr, carrier: &Expr, ratio: &[f64], residual: &[f64]) -> Option<Expr> {
    let n = predict(head, &panel.cols)?;
    let mut u: Vec<_> = n.iter().map(|t| t.recip()).collect();
    let mut v: Vec<_> = panel.y.iter().zip(&u).map(|(y, t)| y * t).collect();
    let normalize = |a: &mut [f64]| {
        let m = mean(a);
        for x in &mut *a {
            *x -= m;
        }
        let s = norm(a) / (a.len() as f64).sqrt();
        if !s.is_normal() {
            return None;
        }
        for x in a {
            *x /= s;
        }
        Some((m, s))
    };
    let (mu, su) = normalize(&mut u)?;
    let (mv, sv) = normalize(&mut v)?;
    let rho = dot(&u, &v) / n.len() as f64;
    let sine = (1. - rho * rho).max(0.).sqrt();
    if sine < f64::EPSILON.sqrt() {
        return None;
    }
    let design = Mat::from_cols(&[u, v, vec![1.; n.len()]]);
    let (fit, err) = trimmed(&design, residual)?;
    if fit[0].abs().min(fit[1].abs()) * sine <= FLOOR.max(8. * err) || err > FLOOR {
        return None;
    }
    let (a, c) = (fit[0] / su, -fit[1] / sv);
    let g = 1. + fit[2] - a * mu + c * mv;
    let snap = |x: f64, spread: f64| limit_denominator(x, 32).map(|q| q.to_f64()).filter(|q| *q != 0. && (q - x).abs() * spread < FLOOR).unwrap_or(x);
    let (a, c) = (snap(a / g, su), snap(c / g, sv));
    let scale: Vec<_> = ratio.iter().zip(panel.y).zip(&n).map(|((r, y), t)| r / (1. + (a - c * y) / t)).collect();
    if !all_finite(&scale) {
        return None;
    }
    let gain = median(&scale);
    if !gain.is_normal() || !a.is_finite() || !(gain * c).is_finite() {
        return None;
    }
    let tail = carrier / head;
    let law = number(gain) * (head + number(a)) * &tail / (Expr::one() + number(c * gain) * tail);
    panel.accepts(&law).then_some(law)
}
