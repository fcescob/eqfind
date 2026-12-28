use super::{Expr, Mat, Primitive, constant, dot, max_abs, norm, relation, replay, solve, sum};
use eqfind_core::linalg::{axpy, qr};

// A leading power is linear in log coordinates. After removing it, fit a
// second power with an unknown additive floor. Estimating the floor jointly
// matters when the smaller term is below a percent of the first one.
pub(super) fn powers(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len().min(96);
    if !y[..n].iter().all(|t| t.is_normal()) {
        return None;
    }
    let axes: Vec<_> = (0..x.cols()).filter(|&j| x.col_iter(j).take(n).all(|t| t.is_normal()) && x.col_iter(j).take(n).any(|t| t != x[(0, j)])).collect();
    let d = axes.len();
    if d == 0 || 2 * d + 6 > n {
        return None;
    }
    let logs = Mat::from_fn(n, d + 1, |r, j| if j == d { 1. } else { x[(r, axes[j])].abs().ln() });
    let mut z: Vec<_> = y[..n].iter().map(|t| t.abs().ln()).collect();
    let mut slopes = solve(&mut logs.clone(), &z)?;
    for t in &mut slopes[..d] {
        let b = (*t * 2.).round() * 0.5;
        if (*t - b).abs() > 0.15 || b.abs() > 12. {
            return None;
        }
        *t = b;
    }
    let factor = |p: &[f64]| {
        axes.iter().zip(p).fold(Expr::one(), |e, (&j, &k)| {
            let a = Expr::sym(j);
            let b = (k * 2.).round() * 0.5;
            let v = if (b - k).abs() < 1e-8 && b.fract() == 0. { a.powi(b as i64) } else { a.abs().pow(&constant(if (b - k).abs() < 1e-8 { b } else { k })) };
            e * v
        })
    };
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (r, t) in z.iter_mut().enumerate() {
        *t = y[r] / axes.iter().zip(&slopes).map(|(&j, &p)| if p.fract() == 0. { x[(r, j)].powi(p as i32) } else { x[(r, j)].abs().powf(p) }).product::<f64>();
        lo = lo.min(*t);
        hi = hi.max(*t);
        if !t.is_normal() || hi - lo > 0.25 * hi.abs().max(lo.abs()) {
            return None;
        }
    }
    if hi - lo <= 1e-12 * lo.abs() {
        return replay(x, y, constant((lo + hi) * 0.5) * factor(&slopes));
    }
    let mut residual = vec![0.; n];
    let mut jac = Mat::zeros(n, d + 2);
    for sign in [1., -1.] {
        let mut offset = if sign > 0. { lo - 0.1 * (hi - lo) } else { hi + 0.1 * (hi - lo) };
        for (v, t) in residual.iter_mut().zip(&z) {
            *v = (t - offset).abs().ln();
        }
        let mut p = solve(&mut logs.clone(), &residual)?;
        for _ in 0..15 {
            for (r, v) in residual.iter_mut().enumerate() {
                let m = sign * dot(logs.row(r), &p).exp();
                let row = jac.row_mut(r);
                for (u, &t) in row.iter_mut().zip(logs.row(r)) {
                    *u = m * t;
                }
                row[d + 1] = 1.;
                *v = (z[r] - offset) - m;
            }
            if max_abs(&residual) < 1e-13 * lo.abs() {
                let q = factor(&p);
                let mut a = Mat::from_fn(n, 2, |r, j| if j == 0 { 1. } else { q.eval_at(x.row(r)) });
                if let Some(c) = solve(&mut a, &z)
                    && let Some(e) = replay(x, y, factor(&slopes) * (constant(c[0]) + constant(c[1]) * q))
                {
                    return Some(e);
                }
                break;
            }
            let Some(delta) = solve(&mut jac, &residual) else { break };
            offset += delta[d + 1];
            for (a, b) in p.iter_mut().zip(delta) {
                *a += b;
            }
        }
    }
    None
}

// Orthogonal least squares scores the *new* direction after removing the
// current span. Plain correlation misses small factors highly aligned with
// the leading product on a distant interval.
fn best(columns: &Mat, residual: &[f64], orth: &Mat) -> Option<(usize, f64)> {
    let mut score = 0.;
    let mut choice = None;
    for (i, col) in columns.row_iter().enumerate() {
        // The residual is orthogonal already. Only the squared norm needs
        // a Schur-complement correction; no projected columns are stored.
        let energy = dot(col, col);
        let ss = energy - orth.row_iter().map(|q| dot(q, col).powi(2)).sum::<f64>();
        if ss <= 1e-14 * energy {
            continue;
        }
        let gain = dot(residual, col).powi(2) / ss;
        if gain > score {
            score = gain;
            choice = Some((i, gain));
        }
    }
    choice
}

fn project(a: &Mat, y: &[f64], residual: &mut [f64]) -> Mat {
    let q = qr(a).0.t();
    residual.copy_from_slice(y);
    for row in q.row_iter() {
        axpy(-dot(row, residual), row, residual);
    }
    q
}

pub(super) fn products(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len().min(96);
    let d = x.cols();
    let mut pairs = Vec::new();
    for i in 0..=d {
        for j in 0..=i {
            pairs.push((i, j));
        }
    }
    let value = |r: usize, j: usize| if j == d { 1. } else { x[(r, j)] };
    let expr = |j| if j == d { Expr::one() } else { Expr::sym(j) };
    let lead = Mat::from_fn(pairs.len(), n, |j, r| value(r, pairs[j].0) * value(r, pairs[j].1));
    let mut residual = y[..n].to_vec();
    let size = norm(&residual);
    let mut orth = Mat::zeros(0, n);
    let mut support = Vec::new();
    for _ in 0..4 {
        let (p, gain) = best(&lead, &residual, &orth)?;
        if gain < 0.6 * dot(&residual, &residual) {
            break;
        }
        support.push(p);
        let design = Mat::from_fn(n, support.len(), |r, j| lead[(support[j], r)]);
        orth = project(&design, &y[..n], &mut residual);
        if norm(&residual) < 1e-10 * size {
            break;
        }
    }
    if support.is_empty() || norm(&residual) > 0.08 * size {
        return None;
    }
    let leading = |j: usize| {
        let (u, v) = pairs[support[j]];
        expr(u) * expr(v)
    };
    if norm(&residual) < 1e-10 * size {
        let design = Mat::from_fn(n, support.len(), |r, j| lead[(support[j], r)]);
        return replay(x, y, sum(&relation(&design, &y[..n])?, leading));
    }
    let mut carriers = vec![];
    for i in 0..d {
        for op in Primitive::PROFILE {
            carriers.push((op, i, d, 1));
        }
        for j in 0..i {
            for op in [Primitive::Sin, Primitive::Cos] {
                for sign in [-1, 1] {
                    carriers.push((op, i, j, sign));
                }
            }
        }
    }
    let data = Mat::from_fn(carriers.len(), n, |j, r| {
        let (op, i, k, sign) = carriers[j];
        op.eval(x[(r, i)] + if k == d { 0. } else { f64::from(sign) * x[(r, k)] })
    });
    let mut weighted = Mat::zeros(carriers.len() * 2, n);
    let depth = support.len();
    for axis in 0..d {
        if !x.col_iter(axis).take(n).all(|v| v.abs() > 1.) {
            continue;
        }
        let correction = |j: usize, r: usize| data[(j / 2, r)] / x[(r, axis)].powi(1 + (j % 2) as i32);
        for j in 0..weighted.rows() {
            for r in 0..n {
                weighted[(j, r)] = correction(j, r) * (y[r] - residual[r]);
            }
        }
        let mut active = Vec::new();
        let mut error = residual.clone();
        let mut directions = orth.clone();
        // Each selected modulation opens its whole block of interactions.
        // Refitting that block avoids assuming that the product is rank one.
        for _ in 0..4 {
            let Some((j, score)) = best(&weighted, &error, &directions) else {
                break;
            };
            if score < 0.3 * dot(&error, &error) {
                break;
            }
            active.push(j);
            let a = Mat::from_fn(n, depth * (active.len() + 1), |r, p| {
                let t = lead[(support[p % depth], r)];
                if p < depth { t } else { t * correction(active[p / depth - 1], r) }
            });
            directions = project(&a, &y[..n], &mut error);
            if norm(&error) > 1e-10 * size {
                continue;
            }
            let Some(beta) = relation(&a, &y[..n]) else { break };
            let law = sum(&beta, |p| {
                let q = leading(p % depth);
                if p < depth {
                    return q;
                }
                let w = active[p / depth - 1];
                let (op, i, j, sign) = carriers[w / 2];
                let arg = if j == d { expr(i) } else { expr(i) + Expr::int(i128::from(sign)) * expr(j) };
                q * op.expr(&arg) / expr(axis).powi(1 + (w % 2) as i64)
            });
            if let Some(e) = replay(x, y, law) {
                return Some(e);
            }
        }
    }
    None
}
