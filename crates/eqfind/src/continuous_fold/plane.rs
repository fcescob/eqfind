use std::f64::consts::PI;

use eqfind_core::linalg::{axpy, dot, ptp, solve_pos};
use eqfind_core::{Expr, Mat};

use super::{Panel, regress};

struct Profile {
    basis: Mat,
    beta: Vec<f64>,
    err: Vec<f64>,
    loss: f64,
}

impl Panel<'_> {
    fn directions(&self) -> Option<Vec<f64>> {
        let d = self.x.cols();
        let n = self.x.rows();
        let m = self.design.cols();
        let order = m * (d + 3) / 3;
        if d < 2 || n < 2 * order {
            return None;
        }
        let mut jet = Mat::zeros(n, order);
        for (i, row) in self.design.row_iter().enumerate() {
            let dest = jet.row_mut(i);
            dest[..m].copy_from_slice(row);
            let mut k = m;
            for j in 1..=d {
                for h in 1..=j {
                    for l in 1..=h {
                        dest[k] = row[j] * row[h] * row[l];
                        k += 1;
                    }
                }
            }
        }
        let c = regress(&jet, &self.signal)?;
        let loss: f64 = jet.row_iter().zip(&self.signal).map(|(r, y)| (dot(r, &c) - y).powi(2)).sum();
        if loss > 0.1 * n as f64 || loss < 1e-22 * n as f64 {
            return None;
        }
        let h = |i: usize, j: usize| {
            let a = i.max(j);
            c[1 + d + a * (a + 1) / 2 + i.min(j)] / if i == j { 1. } else { 2. }
        };
        let t = |i: usize, j: usize| {
            let a = i.max(j);
            c[m + a * (a + 1) * (a + 2) / 6 + i * (i + 1) / 2 + i.min(j)] / if i == j { 1. } else { 3. }
        };
        let mut best = 0.01;
        let mut axes = None;
        for i in 0..d {
            for j in 0..d {
                let score = (t(i, i) * h(j, j)).abs();
                if i != j && score > best {
                    best = score;
                    axes = Some((i, j));
                }
            }
        }
        let (i, j) = axes?;
        let rate = PI / ptp(&self.affine.col(i + 1));
        let slope = 3. * t(j, j) / h(j, j);
        let speed = slope.signum() * slope.abs().clamp(0.25, 1.5);
        let mut fields = vec![0.; 2 * (m - 1)];
        for k in 0..d {
            fields[k] = rate * (t(i, k) / t(i, i)).clamp(-1., 1.);
            fields[m - 1 + k] = speed * (h(j, k) / h(j, j)).clamp(-1., 1.);
        }
        Some(fields)
    }

    fn profile(&self, fields: &[f64]) -> Option<Profile> {
        let k = self.affine.cols();
        let (u, v) = fields.split_at(fields.len() / 2);
        let mut basis = Mat::zeros(self.x.rows(), k + 3);
        for (i, r) in self.design.row_iter().enumerate() {
            let row = basis.row_mut(i);
            row[..k].copy_from_slice(&r[..k]);
            (row[k], row[k + 1]) = dot(u, &r[1..]).sin_cos();
            row[k + 2] = dot(v, &r[1..]).exp();
        }
        let mut beta = regress(&basis, &self.signal)?;
        let mut err = self.signal.clone();
        axpy(-1., &basis.matvec(&beta), &mut err);
        let mut loss = dot(&err, &err);
        if loss < 1e-14 {
            let correction = regress(&basis, &err)?;
            axpy(1., &correction, &mut beta);
            axpy(-1., &basis.matvec(&correction), &mut err);
            loss = dot(&err, &err);
        }
        Some(Profile { basis, beta, err, loss })
    }

    fn plane_law(&self, fields: &[f64], b: &[f64]) -> Option<Expr> {
        let k = self.affine.cols();
        let gain = b[k].hypot(b[k + 1]);
        if gain.min(b[k + 2].abs()) < 1e-10 {
            return None;
        }
        let mut trend = self.trend.clone();
        axpy(self.size, &b[..k], &mut trend);
        let mut poly = Vec::with_capacity(self.design.cols());
        let (u, v) = fields.split_at(fields.len() / 2);
        poly.push(b[k + 1].atan2(b[k]));
        poly.extend_from_slice(u);
        let wave = self.polynomial(&poly).sin();
        poly[0] = 0.;
        poly[1..].copy_from_slice(v);
        let exp = self.polynomial(&poly).exp();
        self.checked(self.polynomial(&trend) + Expr::float(gain * self.size) * wave + Expr::float(b[k + 2] * self.size) * exp)
    }

    pub(super) fn plane(&self) -> Option<Expr> {
        let mut fields = self.directions()?;
        let mut fit = self.profile(&fields)?;
        let k = self.affine.cols();
        let linear = k + 3;
        let m = self.design.cols() - 1;
        let mut jac = Mat::zeros(self.x.rows(), linear + 2 * m);
        let mut trial = vec![0.; fields.len()];
        let mut damping = 1e-3;
        for _ in 0..30 {
            if fit.loss < 1e-29 * self.x.rows() as f64 {
                return self.plane_law(&fields, &fit.beta);
            }
            for (i, r) in fit.basis.row_iter().enumerate() {
                let du = fit.beta[k] * r[k + 1] - fit.beta[k + 1] * r[k];
                let dv = fit.beta[k + 2] * r[k + 2];
                let row = jac.row_mut(i);
                row[..linear].copy_from_slice(r);
                for (j, &x) in self.design.row(i)[1..].iter().enumerate() {
                    row[linear + j] = du * x;
                    row[linear + m + j] = dv * x;
                }
            }
            let mut gram = jac.gram();
            let rhs = jac.tmatvec(&fit.err);
            let diag: Vec<_> = (linear..jac.cols()).map(|i| gram[(i, i)]).collect();
            loop {
                for (j, &v) in diag.iter().enumerate() {
                    gram[(linear + j, linear + j)] = v * (1. + damping);
                }
                let delta = solve_pos(&gram, &rhs).ok()?;
                for ((t, f), dx) in trial.iter_mut().zip(&fields).zip(&delta[linear..]) {
                    *t = f + dx;
                }
                if let Some(next) = self.profile(&trial)
                    && next.loss < fit.loss
                {
                    if next.loss >= 0.99999 * fit.loss && fit.loss > 1e-12 {
                        return None;
                    }
                    std::mem::swap(&mut fields, &mut trial);
                    fit = next;
                    damping = (0.3 * damping).max(1e-13);
                    break;
                }
                damping *= 10.;
                if damping > 1e4 {
                    return None;
                }
            }
        }
        None
    }
}
