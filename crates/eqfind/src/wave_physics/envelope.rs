use eqfind_core::linalg::{lstsq_gelsy, qr};

use crate::descent::screen::{SLACK, remainders};

use super::{Expr, Mat, Panel, all_finite, axpy, coefficient, dot, norm};

struct Rotation {
    rates: Vec<(usize, f64)>,
    basis: Mat,
    q: Mat,
    divisor: usize,
    loss: f64,
}

fn project(q: &Mat, z: &mut [f64]) {
    for row in q.row_iter() {
        axpy(-dot(row, z), row, z);
    }
}

fn design(p: &Panel<'_>, rates: &[(usize, f64)]) -> Mat {
    let m = p.axes.len() + 1;
    let mut basis = Mat::zeros(p.y.len(), 2 * m);
    for i in 0..p.y.len() {
        let angle = rates.iter().map(|&(j, k)| k * p.axes[j].values[i]).sum::<f64>();
        let (s, c) = angle.sin_cos();
        let (left, right) = basis.row_mut(i).split_at_mut(m);
        left[0] = c;
        right[0] = s;
        for (j, x) in p.axes.iter().enumerate() {
            left[j + 1] = x.values[i] * c;
            right[j + 1] = x.values[i] * s;
        }
    }
    basis
}

fn rotation(p: &Panel<'_>) -> Option<Rotation> {
    let n = p.y.len();
    let m = p.axes.len() + 1;
    if n < 8 * m {
        return None;
    }
    let mut targets = Mat::from_fn(m, n, |j, i| if j == 0 { p.y[i] } else { p.y[i] * p.axes[j - 1].values[i] });
    for row in targets.as_mut_slice().chunks_exact_mut(n) {
        let scale = norm(row);
        if scale.is_normal() {
            for t in row {
                *t /= scale;
            }
        } else {
            row.fill(0.);
        }
    }
    let mut best = None;
    let mut loss = 0.36;
    let mut try_angle = |rates: &[(usize, f64)]| {
        let basis = design(p, rates);
        if remainders(&basis, &targets).is_some_and(|rest| rest.iter().all(|e| *e > loss + 2. * SLACK)) {
            return;
        }
        let q = qr(&basis).0.t();
        let mut pick = None;
        for (j, z) in targets.row_iter().enumerate() {
            let e = 1. - q.row_iter().map(|r| dot(r, z).powi(2)).sum::<f64>();
            if e < loss {
                loss = e;
                pick = Some(j);
            }
        }
        if let Some(divisor) = pick {
            best = Some(Rotation { rates: rates.to_vec(), basis, q, divisor, loss });
        }
    };
    for j in 0..p.axes.len() {
        try_angle(&[(j, 1.)]);
        for i in 0..j {
            for sign in [1., -1.] {
                try_angle(&[(i, 1.), (j, sign)]);
            }
        }
    }
    best
}

fn profile(initial: &Rotation, p: &Panel<'_>, w: &[f64], shape: Option<(&[f64], bool)>) -> Option<(Rotation, f64, Vec<f64>)> {
    let mut rates = initial.rates.clone();
    let mut s = 0.;
    let n = w.len();
    let m = p.axes.len() + 1;
    let dim = 2 * m + rates.len();
    let mut z = w.to_vec();
    let mut r = vec![0.; n];
    let mut jac = Mat::zeros(n, dim + usize::from(shape.is_some()));
    let mut previous = f64::INFINITY;
    for it in 0..16 {
        let basis = design(p, &rates);
        if let Some((g, reciprocal)) = shape {
            for i in 0..n {
                let a = 1. + s * g[i];
                let v = a.sqrt();
                z[i] = if reciprocal { w[i] * v } else { w[i] / v };
                jac[(i, dim)] = if reciprocal { -0.5 } else { 0.5 } * z[i] * g[i] / a;
            }
        }
        let c = lstsq_gelsy(&basis, &z, Some(1e-12)).ok()?.x;
        for (i, t) in r.iter_mut().enumerate() {
            let row = basis.row(i);
            *t = z[i] - dot(row, &c);
            let slope = dot(&row[..m], &c[m..]) - dot(&row[m..], &c[..m]);
            jac.row_mut(i)[..2 * m].copy_from_slice(row);
            for (j, &(axis, _)) in rates.iter().enumerate() {
                jac[(i, 2 * m + j)] = slope * p.axes[axis].values[i];
            }
        }
        let loss = dot(&r, &r) / dot(&z, &z);
        if loss < 1e-25 || shape.is_none() && (it == 6 || loss >= previous * (1. - 1e-7)) {
            let q = qr(&basis).0.t();
            return Some((Rotation { rates, basis, q, loss, divisor: initial.divisor }, s, z));
        }
        if !loss.is_finite() || (it >= 5 && loss >= previous && loss > 1e-14) {
            return None;
        }
        previous = loss;
        let step = lstsq_gelsy(&jac, &r, Some(1e-12)).ok()?.x;
        if !all_finite(&step) {
            return None;
        }
        let ds = step.get(dim).copied().unwrap_or(0.);
        let alpha = if (s + ds).abs() < 1. { 1. } else { 0.9 * (ds.signum() - s) / ds };
        for ((_, k), v) in rates.iter_mut().zip(&step[2 * m..]) {
            *k += alpha * v;
        }
        s += alpha * ds;
    }
    None
}

impl Rotation {
    fn decode(&self, p: &Panel<'_>, z: &[f64], scale: f64, envelope: impl Fn(bool) -> Expr) -> Option<Expr> {
        let initial = lstsq_gelsy(&self.basis, z, Some(1e-12)).ok()?;
        let sizes = self.basis.col_norms();
        let cutoff = 1e-9 * norm(z);
        let active: Vec<_> = (0..sizes.len()).filter(|&j| initial.x[j].abs() * sizes[j] > cutoff).collect();
        if active.is_empty() {
            return None;
        }
        let fit = lstsq_gelsy(&self.basis.select_cols(&active), z, Some(1e-12)).ok()?;
        if fit.rank != active.len() || !all_finite(&fit.x) {
            return None;
        }
        let m = self.basis.cols() / 2;
        for snap in [true, false] {
            let sums = [0, 1].map(|mode| {
                Expr::sum(active.iter().zip(&fit.x).filter_map(|(&j, v)| {
                    if j / m != mode {
                        return None;
                    }
                    let a = coefficient(v * scale, snap);
                    Some(if j % m == 0 { a } else { a * Expr::sym(j % m - 1) })
                }))
            });
            let [a, b] = sums;
            let angle = Expr::sum(self.rates.iter().map(|&(j, k)| coefficient(k, snap) * Expr::sym(j)));
            let mut expr = envelope(snap) * (a * angle.cos() + b * angle.sin());
            if self.divisor != 0 {
                expr = expr / Expr::sym(self.divisor - 1);
            }
            if p.accepts(&expr) {
                return Some(expr);
            }
        }
        None
    }
}

pub(super) fn recover(p: &Panel<'_>) -> Option<Expr> {
    let mode = rotation(p)?;
    let mut w = p.y.to_vec();
    if mode.divisor > 0 {
        for (t, x) in w.iter_mut().zip(&p.axes[mode.divisor - 1].values) {
            *t *= x;
        }
    }
    let mode = if mode.loss > 1e-12 { profile(&mode, p, &w, None).filter(|(fit, _, _)| fit.loss < mode.loss).map_or(mode, |(fit, _, _)| fit) } else { mode };
    if mode.loss < 1e-12
        && let Some(law) = mode.decode(p, &w, 1., |_| Expr::one())
    {
        return Some(law);
    }
    let mut residual = w.clone();
    project(&mode.q, &mut residual);
    let energy = dot(&residual, &residual);
    let mut g = vec![0.; w.len()];
    let mut tangent = g.clone();
    for (i, u) in p.axes.iter().enumerate() {
        for j in 0..=p.axes.len() {
            if i == j {
                continue;
            }
            let v = p.axes.get(j);
            for power in [1, 2] {
                let mut low = f64::INFINITY;
                let mut high = f64::NEG_INFINITY;
                for (k, r) in g.iter_mut().enumerate() {
                    let t = u.values[k] / v.map_or(1., |d| d.values[k]);
                    *r = if power == 1 { t } else { t * t };
                    low = low.min(*r);
                    high = high.max(*r);
                }
                let half = (high - low) / 2.;
                let center = (high + low) / 2.;
                if !(half > 0. && half.is_finite() && center.is_finite()) {
                    continue;
                }
                for k in 0..w.len() {
                    g[k] = (g[k] - center) / half;
                    tangent[k] = g[k] * (w[k] - residual[k]);
                }
                project(&mode.q, &mut tangent);
                if !(dot(&tangent, &residual).powi(2) > 0.36 * energy * dot(&tangent, &tangent)) {
                    continue;
                }
                for reciprocal in [false, true] {
                    let Some((fit, s, z)) = profile(&mode, p, &w, Some((&g, reciprocal))) else { continue };
                    let a = 1. - center * s / half;
                    let b = s / half;
                    if !a.is_normal() || !b.is_finite() {
                        continue;
                    }
                    let mut arg = u.expr.clone();
                    if let Some(den) = v {
                        arg = arg / &den.expr;
                    }
                    let variation = arg.powi(power);
                    let scale = a.abs().sqrt();
                    let factor = |snap| {
                        let radicand = Expr::int(a.signum() as i128) + coefficient(b / a.abs(), snap) * &variation;
                        if reciprocal { radicand.powr(-1, 2) } else { radicand.sqrt() }
                    };
                    if let Some(law) = fit.decode(p, &z, if reciprocal { scale.recip() } else { scale }, factor) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wave_physics::prepare;
    use eqfind_core::Columns;
    use eqfind_core::expr::parse;
    use eqfind_core::linalg::max_abs;
    use eqfind_npyrand::Generator;

    #[test]
    fn both_quadratures_can_change_sign_inside_an_unknown_scale() {
        let draw = |seed| Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(-2.2, 2.2, 640));
        let x = draw(506);
        let fresh = Columns::new(&draw(507));
        for text in [
            "sqrt(1-0.18*x0**2)*(2*cos(x1+x2)-x3*sin(x1+x2))/x4",
            "(1.63*x3*sin(x2)+x0*cos(x2))/sqrt(1+0.29*x4**2)",
            "sqrt(1+0.16*x4**2)*(x2*sin(0.82*x0-1.19*x3)-1.44*x1*cos(0.82*x0-1.19*x3))",
        ] {
            let law = parse(text).unwrap();
            let mut y = Columns::new(&x).eval(&law);
            let found = recover(&prepare(&x, &y).unwrap().0).unwrap();
            let delta = fresh.eval(&(&found - &law));
            assert!(max_abs(&delta) < 1e-10, "{found}");
            y[17] = -y[17];
            assert!(recover(&prepare(&x, &y).unwrap().0).is_none());
        }
    }
}
