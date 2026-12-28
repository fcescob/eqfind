use super::super::spectrum::strongest_real;
use super::super::{finish, solve, with_trend};
use super::{Expr, Mat, Trend, axpy, max_abs, median, ptp};
use std::f64::consts::FRAC_PI_2;

struct Carrier<'a> {
    x: &'a Mat,
    y: &'a [f64],
    t: usize,
    u: usize,
}

impl Carrier<'_> {
    fn fit(&self, size: f64) -> Option<Expr> {
        let (n, d) = self.x.shape();
        let (t, u) = (self.t, self.u);
        let m = d + 1;
        let mut h = Mat::zeros(n, m + 1);
        let mut rhs = vec![0.; n];
        for (i, row) in self.x.row_iter().enumerate() {
            let w = row[t] * row[u];
            let a = h.row_mut(i);
            for (p, v) in a.iter_mut().zip(row) {
                *p = w * v;
            }
            a[d] = w;
            a[m] = row[u];
            rhs[i] = w * self.y[i];
        }
        let (base, _) = Trend::locate(&h, &rhs)?;
        let mut beta = base.beta;
        beta.pop();
        let gain = beta[m];
        if !gain.is_normal() {
            return None;
        }
        let mut latent = Vec::with_capacity(n);
        let mut span = Vec::with_capacity(n);
        for (row, &y) in self.x.row_iter().zip(self.y) {
            let r = row[t] * (y - beta[d] - super::dot(&beta[..d], row));
            latent.push(row[u] * (gain / r - 1.));
            span.push(row[t]);
        }
        let amp = median(&latent.iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !amp.is_normal() || !ptp(&span).is_normal() {
            return None;
        }
        let line = strongest_real::<257>(FRAC_PI_2 / ptp(&span), 1, span.iter().zip(&latent).map(|(&s, v)| (s, (v / amp).clamp(-2., 2.))))?;
        if line.strength < 0.37 {
            return None;
        }
        let (s, c) = line.phase.sin_cos();
        beta.extend([2. * amp * line.strength * c, -2. * amp * line.strength * s, line.rate]);
        let mut jac = Mat::zeros(n, m + 4);
        for _ in 0..12 {
            for (i, row) in self.x.row_iter().enumerate() {
                let (s, c) = (beta[m + 3] * row[t]).sin_cos();
                let r = row[t] * (self.y[i] - beta[d] - super::dot(&beta[..d], row));
                let z = row[u] + beta[m + 1] * c + beta[m + 2] * s;
                let w = row[u].hypot(r / gain).recip();
                rhs[i] = w * (beta[m] * row[u] - r * z);
                let a = jac.row_mut(i);
                let b = -row[t] * z * w;
                for (p, v) in a.iter_mut().zip(row) {
                    *p = v * b;
                }
                a[d..].copy_from_slice(&[b, -w * row[u], w * r * c, w * r * s, w * r * row[t] * (beta[m + 2] * c - beta[m + 1] * s)]);
            }
            let step = solve(&mut jac, &rhs)?;
            axpy(1., &step, &mut beta);
            if max_abs(&step) < 1e-14 * max_abs(&beta) {
                break;
            }
        }
        finish(self.x, self.y, size, |num| {
            let p = num(beta[m + 3]) * Expr::sym(t);
            let scale = max_abs(&beta[m + 1..m + 3]);
            let weight = |v: f64| if v.abs() < 1e-12 * scale { Expr::zero() } else { num(v) };
            let g = weight(beta[m + 1]) * p.cos() + weight(beta[m + 2]) * p.sin();
            let z = num(beta[m]) * Expr::sym(u) / (Expr::sym(t) * (Expr::sym(u) + g));
            with_trend(z, self.x, &beta[..m], size, num)
        })
    }
}

pub(super) fn propose(x: &Mat, y: &[f64], trend: &Trend, residual: &[f64]) -> Option<Expr> {
    if !(2..=4).contains(&x.cols()) {
        return None;
    }
    let size = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if trend.gain > 0.15 * size {
        return None;
    }
    for t in 0..x.cols() {
        let count = x.col_iter(t).zip(residual).filter(|(v, r)| v * **r > 0.).count();
        if count.min(y.len() - count) * 5 > y.len() * 2 {
            continue;
        }
        for u in 0..x.cols() {
            if u != t
                && let Some(law) = (Carrier { x, y, t, u }).fit(size)
            {
                return Some(law);
            }
        }
    }
    None
}
