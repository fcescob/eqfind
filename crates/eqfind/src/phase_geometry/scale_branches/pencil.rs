use super::{Expr, Mat, Primitive, constant, dot, dual_norm, max_abs, median, norm, relation, replay, sum};
use eqfind_core::linalg::qr_pivot_r;

// A and y*A span the two sides of a rational function. Equilibrate both
// dimensions before extracting a null vector; a pole can otherwise mask a
// small coefficient on every row but one. Refit the independent support only.
fn quotient(y: &[f64], basis: &Mat, recover: impl Fn(&[f64], &[f64]) -> Option<Expr>) -> Option<Expr> {
    let (m, n) = basis.shape();
    if n < 2 * m + 6 {
        return None;
    }
    let size = median(&y[..n].iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !size.is_normal() {
        return None;
    }
    let mut a = Mat::zeros(n, 2 * m);
    for (r, row) in a.as_mut_slice().chunks_exact_mut(2 * m).enumerate() {
        let weight = 1. / (size + y[r].abs());
        for j in 0..m {
            row[j] = basis[(j, r)] * weight;
            row[m + j] = row[j] * y[r];
        }
    }
    let scales = a.col_norms();
    if scales.iter().any(|t| !t.is_normal()) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(2 * m) {
        for (t, s) in row.iter_mut().zip(&scales) {
            *t /= s;
        }
        let w = norm(row);
        for t in row {
            *t /= w;
        }
    }
    let (r, perm) = qr_pivot_r(&a);
    let rank = (1..2 * m).find(|&j| r[(j, j)].abs() < 1e-12)?;
    let mut work = vec![0.; rank];
    let mut c = vec![0.; rank];
    for k in rank..2 * m {
        for j in (0..rank).rev() {
            c[j] = (-r[(j, k)] - dot(&r.row(j)[j + 1..rank], &c[j + 1..])) / r[(j, j)];
        }
        let floor = 1e-9 * max_abs(&c);
        let keep: Vec<_> = (0..rank).filter(|&j| c[j].abs() > floor.max(4. * r[(rank, rank)].abs() * dual_norm(&r, j, &mut work))).map(|j| perm[j]).collect();
        let pivot = perm[k];
        if keep.iter().all(|&j| j / m == pivot / m) {
            continue;
        }
        let rhs: Vec<_> = a.col_iter(pivot).map(|t| -t).collect();
        let Some(fit) = relation(&a.select_cols(&keep), &rhs) else { continue };
        let mut coeff = vec![0.; 2 * m];
        coeff[pivot] = 1.;
        for (j, b) in keep.into_iter().zip(fit) {
            coeff[j] = b * scales[pivot] / scales[j];
        }
        if let Some(e) = recover(&coeff[..m], &coeff[m..]) {
            return Some(e);
        }
    }
    None
}

// Divide two lifted polynomials by the same linear form when possible.
// The coefficients of u*w and v*w, for every other variable w, must be
// collinear. Their common direction fixes the divisor u+rho*v. Synthetic
// division of the quadratic part leaves only a scalar remainder. This avoids
// evaluating a squared exponential when the reduced quotient is still finite.
fn divide(data: &Mat, lift: &[(usize, usize)], [u, v]: [usize; 2], sides: [&[f64]; 2], term: impl Fn(usize) -> Expr) -> Option<Expr> {
    let one = lift[0].0;
    let mut rows = Mat::zeros(4, one + 1);
    for (p, side) in sides.iter().enumerate() {
        for (&(a, b), &c) in lift[1..].iter().zip(&side[1..]) {
            rows[(2 * p + usize::from(a == v), b)] = c;
        }
    }
    let mut xx = 0.;
    let mut xy = 0.;
    for p in [0, 2] {
        for j in 0..=one {
            if j == u || j == v {
                continue;
            }
            // Weight by observed contribution, not the physical units of w.
            let weight = if j == one { data.cols() as f64 } else { dot(data.row(j), data.row(j)) };
            xx += weight * rows[(p, j)].powi(2);
            xy += weight * rows[(p, j)] * rows[(p + 1, j)];
        }
    }
    let rho = xy / xx;
    if !rho.is_normal() {
        return None;
    }
    let divisor = term(u) + constant(rho) * term(v);
    let mut reduced = [Expr::zero(), Expr::zero()];
    for (p, law) in reduced.iter_mut().enumerate() {
        let pair = 2 * p;
        let size = max_abs(rows.row(pair));
        let cross = rows[(pair, v)] - rho * rows[(pair, u)];
        rows[(pair, v)] = if rows[(pair + 1, v)] == 0. { 0. } else { cross };
        for j in 0..=one {
            if j != u && (rows[(pair + 1, j)] - rho * rows[(pair, j)]).abs() > 1e-9 * size * (1. + rho.abs()) {
                return None;
            }
        }
        *law = sum(rows.row(pair), &term) + constant(sides[p][0]) / &divisor;
    }
    let [a, b] = reduced;
    Some(-a / b)
}

// Screen for a smooth bivariate envelope before opening its product
// dictionary. Work in log magnitude to limit leverage from the largest rows.
pub(super) fn surface(x: &Mat, y: &[f64], axis: usize, other: usize) -> Option<Expr> {
    let n = y.len().min(64);
    let logs: Vec<_> = y[..n].iter().map(|t| t.abs().ln()).collect();
    if !logs.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mean = logs.iter().sum::<f64>() / n as f64;
    let mut h = Mat::from_fn(n, 5, |r, j| match j {
        0 => 1.,
        1 => x[(r, axis)],
        2 => x[(r, other)],
        3 => x[(r, axis)].abs().ln(),
        _ => x[(r, other)].abs().ln(),
    });
    let sizes = h.col_norms();
    let mut c = super::solve(&mut h, &logs)?;
    let slope = c[3] + c[1] * x.col_iter(axis).take(n).sum::<f64>() / n as f64;
    for (t, s) in c.iter_mut().zip(sizes) {
        *t *= s;
    }
    let error = h.row_iter().zip(&logs).map(|(row, t)| (dot(row, &c) - t).powi(2)).sum::<f64>();
    let energy = logs.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    // A pole crossing can change the sign and destroy the smooth envelope;
    // the equilibrated pencil below is still well conditioned at the pole.
    if error > 0.25 * energy && y.iter().all(|v| v.signum() == y[0].signum()) {
        return None;
    }
    if (0.5..4.5).contains(&slope.abs())
        && let Some(e) = laurent(x, y, axis, other, slope)
    {
        return Some(e);
    }
    quadratic(x, y, axis, other)
}

// Match the leading and constant orders in a local Laurent expansion. The
// measured elasticity selects the orientation and the spacing of the orders.
fn laurent(x: &Mat, y: &[f64], axis: usize, other: usize, slope: f64) -> Option<Expr> {
    let n = y.len().min(64);
    let degree = slope.abs().round() as i32;
    let mut rhs = Vec::with_capacity(n);
    let width = Primitive::PROFILE.len() + 1;
    let mut basis = Mat::zeros(n, 2 * width + 2);
    for (r, row) in basis.as_mut_slice().chunks_exact_mut(2 * width + 2).enumerate() {
        let u = x[(r, axis)];
        let t = x[(r, other)];
        let z = if slope < 0. { 1. / y[r] } else { y[r] };
        rhs.push(z);
        row[0] = 1.;
        for (j, op) in Primitive::PROFILE.iter().enumerate() {
            row[j + 1] = op.eval(t);
        }
        let order = u.powi(degree);
        for j in 0..width {
            row[j + width] = row[j] * order;
        }
        row[2 * width] = z / u;
        row[2 * width + 1] = z / u.powi(2);
    }
    let beta = relation(&basis, &rhs)?;
    let a = Expr::sym(axis);
    let b = Expr::sym(other);
    let p = sum(&beta[..2 * width], |j| {
        let coeff = if j % width == 0 { Expr::one() } else { Primitive::PROFILE[j % width - 1].expr(&b) };
        if j < width { coeff } else { coeff * a.powi(i64::from(degree)) }
    });
    let q = Expr::one() - sum(&beta[2 * width..], |j| a.powi(-1 - j as i64));
    replay(x, y, if slope < 0. { q / p } else { p / q })
}

// Resolve a moving pole by lifting pairs of large coordinates against all
// smaller ones. Only the degree of the lift is fixed. The null vector selects
// both the pole coordinates and the numerator, including mixed products.
fn quadratic(x: &Mat, y: &[f64], axis: usize, other: usize) -> Option<Expr> {
    let n = y.len().min(96);
    if !x.col_iter(axis).take(n).all(|v| v.abs() > 1.) {
        return None;
    }
    let mut terms = Vec::new();
    let mut large = Vec::new();
    let mut small = Vec::new();
    for j in [other, axis] {
        for op in Primitive::CHART {
            if axis == j && op == Primitive::Raw {
                continue;
            }
            let mut scaled = 0.;
            let mut raw = 0.;
            let mut peak = f64::NEG_INFINITY;
            for r in 0..n {
                let t = op.eval(x[(r, j)]).abs();
                raw += t;
                peak = peak.max(t);
                scaled += t / x[(r, axis)].abs();
            }
            scaled /= n as f64;
            raw /= n as f64;
            if !scaled.is_normal() || scaled > 1e3 {
                continue;
            }
            if scaled > 0.08 && raw > 8. {
                // A balanced, slowly varying ratio is already represented by
                // the Laurent chart. Open the quadratic lift only for scales
                // with a pronounced tail not concentrated on one sample.
                if peak < 3. * raw || peak > 0.25 * raw * n as f64 {
                    continue;
                }
                large.push(terms.len());
                terms.push((op, j, true));
            } else {
                small.push(terms.len());
                terms.push((op, j, true));
                if j == other && (0.08..8.).contains(&raw) {
                    large.push(terms.len());
                    terms.push((op, j, false));
                }
            }
        }
    }
    if large.len() < 2 || !large.iter().any(|&j| terms[j].2) {
        return None;
    }
    let data = Mat::from_fn(terms.len(), n, |j, r| {
        let (op, axis2, scaled) = terms[j];
        let t = op.eval(x[(r, axis2)]);
        if scaled { t / x[(r, axis)] } else { t }
    });
    let value = |j: usize| {
        let (op, axis2, scaled) = terms[j];
        let e = op.expr(&Expr::sym(axis2));
        if scaled { e / Expr::sym(axis) } else { e }
    };
    for (k, &i) in large.iter().enumerate() {
        for &j in &large[..k] {
            if !terms[i].2 && !terms[j].2 {
                continue;
            }
            // A projective constant, the linear coordinates and all their
            // products with one of the proposed dominant coordinates.
            let one = terms.len();
            let mut lift = vec![(one, one)];
            for u in [i, j] {
                for v in [one, i, j].into_iter().chain(small.iter().copied()) {
                    if u != j || v != i {
                        lift.push((u, v));
                    }
                }
            }
            let at = |j: usize, r| if j == one { 1. } else { data[(j, r)] };
            let factor = |j| if j == one { Expr::one() } else { value(j) };
            let basis = Mat::from_fn(lift.len(), n, |p, r| at(lift[p].0, r) * at(lift[p].1, r));
            let term = |p: usize| factor(lift[p].0) * factor(lift[p].1);
            if let Some(e) = quotient(y, &basis, |a, b| {
                divide(&data, &lift, [i, j], [a, b], factor).and_then(|e| replay(x, y, e)).or_else(|| replay(x, y, -sum(a, term) / sum(b, term)))
            }) {
                return Some(e);
            }
        }
    }
    None
}
