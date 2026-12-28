use eqfind_certify::replay;
use eqfind_core::iter::combinations;
use eqfind_core::linalg::{max_abs, norm, ptp, qr, qr_pivot_r, solve_triangular, svd};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use crate::moments::{Module, Screen};
use crate::observables::{monomials, words};
use crate::spectrum::{err, expression_error};
use crate::support::{Tensor3, col_max_abs, col_ptp, comb, max_nan, min_nan};

fn matrices(coeff: &Mat) -> Tensor3 {
    let (n, q) = coeff.shape();
    let mut m = Tensor3::zeros(n, q, q);
    for row in 0..n {
        for j in 0..q.saturating_sub(1) {
            *m.at_mut(row, j + 1, j) = 1.;
        }
        for i in 0..q {
            *m.at_mut(row, i, q - 1) = -coeff[(row, i)];
        }
    }
    m
}

fn power(t: f64, i: usize) -> f64 {
    match i {
        0 => 1.,
        1 => t,
        2 => t * t,
        _ => t.powf(i as f64),
    }
}

fn design(h: &Mat, target: &[f64], widths: &[usize]) -> Option<(Mat, Vec<f64>)> {
    let size: usize = widths.iter().sum();
    let n = h.rows();
    let mut z = Mat::zeros(n, size);
    for (r, row) in z.as_mut_slice().chunks_exact_mut(size.max(1)).enumerate() {
        let source = h.row(r);
        let mut at = 0;
        for (i, &m) in widths.iter().enumerate() {
            let weight = power(target[r], i);
            row[at..at + m].iter_mut().zip(&source[..m]).for_each(|(o, v)| *o = v * weight);
            at += m;
        }
        let peak = max_nan(row.iter().map(|v| v.abs()));
        let unit = if peak.is_nan() { peak } else { peak.max(1e-50) };
        row.iter_mut().for_each(|v| *v /= unit);
    }
    let scale = z.col_norms();
    if !scale.iter().all(|s| *s > 1e-60) {
        return None;
    }
    for row in z.as_mut_slice().chunks_exact_mut(size.max(1)) {
        row.iter_mut().zip(&scale).for_each(|(v, s)| *v /= s);
    }
    Some((z, scale))
}

pub fn flag(h: &Mat, target: &[f64], widths: &[usize]) -> Option<Mat> {
    relation(h, target, widths, None)
}

fn relation(h: &Mat, target: &[f64], widths: &[usize], compressed: Option<Mat>) -> Option<Mat> {
    let size: usize = widths.iter().sum();
    if size + 12 > h.rows() || size < 2 {
        return None;
    }
    let mut module = None;
    let (r, piv) = match compressed {
        Some(factor) => qr_pivot_r(&factor),
        None => {
            let built = design(h, target, widths)?;
            let factored = qr_pivot_r(&built.0);
            module = Some(built);
            factored
        }
    };
    let last = r[(size - 1, size - 1)].abs();
    let previous = r[(size - 2, size - 2)].abs();
    let floor = if 100. * last > 1e-9 { 100. * last } else { 1e-9 };
    if last > 3e-10 || previous < floor {
        return None;
    }
    let (z, scale) = match module {
        Some(built) => built,
        None => design(h, target, widths)?,
    };
    let mut w = vec![0.; size];
    w[piv[size - 1]] = 1.;
    let leading = Mat::from_fn(size - 1, size - 1, |i, j| r[(i, j)]);
    let rhs: Vec<f64> = (0..size - 1).map(|i| -r[(i, size - 1)]).collect();
    let solved = solve_triangular(&leading, &rhs, false, false).ok()?;
    for (value, &column) in solved.iter().zip(&piv[..size - 1]) {
        w[column] = *value;
    }
    let peak = max_nan(w.iter().map(|v| v.abs()));
    let active: Vec<usize> = (0..size).filter(|&i| w[i].abs() > 1e-8 * peak).collect();
    let top = widths[widths.len() - 1];
    if active.is_empty() || active.len() > 96 || active[active.len() - 1] < size - top {
        return None;
    }
    let support = z.select_cols(&active);
    let decomposition = svd(&support).ok()?;
    let s = &decomposition.s;
    let count = s.len();
    if s[count - 1] > 3e-10 * s[0] || count < 2 || s[count - 2] < 1e-9 * s[0] {
        return None;
    }
    let mut direction = decomposition.vt.row(count - 1).to_vec();
    let triangle = qr(&support).1;
    let refined = solve_triangular(&triangle, &direction, false, true).and_then(|u| solve_triangular(&triangle, &u, false, false));
    if let Ok(refined) = refined {
        let length = norm(&refined);
        if length.is_finite() && length > 0. {
            direction = refined.iter().map(|v| v / length).collect();
        }
    }
    w.fill(0.);
    for (value, &column) in direction.iter().zip(&active) {
        w[column] = value / scale[column];
    }
    let unit = max_nan(w[size - top..].iter().map(|v| v.abs()));
    w.iter_mut().for_each(|v| *v /= unit);
    let mut coeff = Mat::zeros(widths.len(), h.cols());
    let mut at = 0;
    for (i, &m) in widths.iter().enumerate() {
        coeff.row_mut(i)[..m].copy_from_slice(&w[at..at + m]);
        at += m;
    }
    Some(coeff)
}

fn sheet(v: &[f64], x: &Mat, symbols: &[Expr]) -> Option<Expr> {
    let peak = max_nan(v.iter().map(|a| a.abs()));
    let live: Vec<usize> = (0..v.len()).filter(|&i| v[i].abs() > peak * 1e-9).collect();
    if live.is_empty() {
        return None;
    }
    let sign = |a: f64| {
        if a > 0. {
            1.
        } else if a < 0. {
            -1.
        } else {
            a
        }
    };
    let signs: Vec<f64> = live.iter().map(|&i| sign(v[i])).collect();
    if signs.iter().all(|s| *s == signs[0]) {
        return Some(Expr::int(signs[0] as i128));
    }
    let matches = |u: &dyn Fn(usize) -> f64| -> Option<f64> {
        let first = sign(u(live[0])) * signs[0];
        (first != 0. && live.iter().zip(&signs).all(|(&i, s)| sign(u(i)) * s == first)).then_some(first)
    };
    let signed = |z: f64, e: Expr| Expr::int(z as i128) * e.sign();
    for (i, s) in symbols.iter().enumerate() {
        if let Some(z) = matches(&|r| x[(r, i)]) {
            return Some(signed(z, s.clone()));
        }
    }
    for pair in combinations(symbols.len(), 2) {
        let (i, j) = (pair[0], pair[1]);
        let (a, b) = (&symbols[i], &symbols[j]);
        if let Some(z) = matches(&|r| x[(r, i)] * x[(r, j)]) {
            return Some(signed(z, a * b));
        }
        if let Some(z) = matches(&|r| x[(r, i)] + x[(r, j)]) {
            return Some(signed(z, a + b));
        }
        if let Some(z) = matches(&|r| x[(r, i)] - x[(r, j)]) {
            return Some(signed(z, a - b));
        }
    }
    None
}

fn tower(coeff: &Mat, x: &Mat, target: &[f64], basis: &Mat) -> Option<(Expr, Option<Expr>)> {
    let g = basis.matmul(&coeff.t());
    let n = g.rows();
    let q = g.cols() - 1;
    let leading: Vec<f64> = g.col_iter(q).map(f64::abs).collect();
    if min_nan(leading.iter().copied()) <= 1e-10 * max_nan(leading.iter().copied()) {
        return None;
    }
    let g = Mat::from_fn(n, q, |i, j| g[(i, j)] / g[(i, q)]);
    let m = matrices(&g);
    let trace = |a: &Mat| (0..q).map(|i| a[(i, i)]).sum::<f64>();
    let shifted = |a: &Mat, c: f64| Mat::from_fn(q, q, |i, j| a[(i, j)] - if i == j { c } else { 0. });
    let mut center = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    let (mut worst, mut largest) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut nan = false;
    for row in 0..n {
        let companion = m.slab(row);
        let c = trace(&companion) / q as f64;
        let centered = shifted(&companion, c);
        let square = centered.matmul(&centered);
        let second = trace(&square) / q as f64;
        center.push(c);
        b.push(second);
        if q == 4 {
            let u = shifted(&square, second);
            let u2 = u.matmul(&u);
            let delta = trace(&u2) / q as f64;
            for (at, value) in u2.as_slice().iter().enumerate() {
                let gap = (value - if at / q == at % q { delta } else { 0. }).abs();
                nan |= gap.is_nan() || value.is_nan();
                worst = worst.max(gap);
                largest = largest.max(value.abs());
            }
        }
    }
    let at_least_one = |v: f64| if v > 1. { v } else { 1. };
    if q == 3 && max_nan(b.iter().map(|v| v.abs())) > 2e-7 * at_least_one(max_nan(g.as_slice().iter().map(|v| v.abs()))) {
        return None;
    }
    if q == 4 {
        let (worst, largest) = if nan { (f64::NAN, f64::NAN) } else { (worst, largest) };
        if worst > 2e-7 * at_least_one(largest) {
            return None;
        }
    }
    let symbols = Expr::inputs(x.cols());
    let v: Vec<f64> = target.iter().zip(&center).map(|(t, c)| t - c).collect();
    let sign = if q == 3 { Expr::one() } else { sheet(&v, x, &symbols)? };
    let second = if q == 4 {
        let inner: Vec<f64> = v.iter().zip(&b).map(|(a, c)| a * a - c).collect();
        Some(sheet(&inner, x, &symbols)?)
    } else {
        None
    };
    Some((sign, second))
}

fn expression(coeff: &Mat, terms: &[Vec<usize>], scale: &[f64], signs: &(Expr, Option<Expr>), target_scale: f64) -> Expr {
    let q = coeff.rows() - 1;
    let order = q as i64;
    let scaled: Vec<Expr> = scale.iter().enumerate().map(|(j, s)| Expr::float(1. / s) * Expr::sym(j)).collect();
    let poly =
        |c: &[f64]| Expr::sum((0..c.len()).filter(|&i| c[i] != 0.).map(|i| Expr::float(c[i]) * Expr::product(terms[i].iter().map(|&j| scaled[j].clone()))));
    let den = poly(coeff.row(q));
    let cs: Vec<Expr> = (0..q).map(|i| poly(coeff.row(i)) / &den).collect();
    let a = -&cs[q - 1] / order;
    let b = (order - 1) * &a * &a - 2 * &cs[q - 2] / order;
    let z = match q {
        2 => &signs.0 * b.sqrt(),
        3 => {
            let h = -(&cs[0] + &a * &cs[1] + &a * &a * &cs[2] + a.powi(3));
            h.sign() * h.abs().powr(1, 3)
        }
        _ => {
            let at = &cs[0] + &a * &cs[1] + &a * &a * &cs[2] + a.powi(3) * &cs[3] + a.powi(4);
            let delta = &b * &b - at;
            let inner = signs.1.as_ref().expect("a quartic tower has two sheets") * delta.sqrt();
            &signs.0 * (&b + &inner).sqrt()
        }
    };
    Expr::float(target_scale) * (a + z)
}

fn shapes(d: usize, size: usize, limit: usize) -> Vec<(usize, Vec<usize>)> {
    let mut out = Vec::new();
    let mut push = |order: usize, shape: Vec<usize>| {
        if shape.iter().sum::<usize>() + 12 <= size {
            out.push((order, shape));
        }
    };
    for q in 2..=limit {
        if q >= 3 {
            for order in 1..5 {
                for leading in [0, 1] {
                    let mut shape = vec![0; q + 1];
                    shape[0] = comb(d + order, d);
                    shape[q] = comb(d + leading, d);
                    if q == 4 {
                        shape[2] = comb(d + order.div_ceil(2), d);
                    }
                    push(order, shape);
                }
            }
        }
        for order in q..=6.min(q + 2) {
            push(order, (0..=q).map(|j| comb(d + order - j, d)).collect());
        }
        for order in [1, 2, 3] {
            push(order, vec![comb(d + order, d); q + 1]);
        }
    }
    out
}

pub(crate) fn recover(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if y.len() != n || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    if n < 96 || !(1..=10).contains(&d) || ptp(y) == 0. {
        return None;
    }
    let rows = Generator::new(90731).permutation(n);
    let (fit, audit) = rows.split_at(448.min(7 * n / 8));
    let xf = x.select_rows(fit);
    let t: Vec<f64> = fit.iter().map(|&i| y[i]).collect();
    let scale = col_max_abs(&xf);
    let unit = max_abs(&t);
    if unit == 0. || scale.contains(&0.) || col_ptp(&xf).contains(&0.) {
        return None;
    }
    let target: Vec<f64> = t.iter().map(|v| v / unit).collect();
    let shapes = shapes(d, t.len(), 4);
    let degree = shapes.iter().map(|(order, _)| *order).max()?;
    let terms = words(d, degree);
    let scaled = Mat::from_fn(xf.rows(), d, |i, j| xf[(i, j)] / scale[j]);
    let h = monomials(&scaled, degree);
    let screen = Screen::new(&scaled, &h, &target, shapes.iter().map(|(_, s)| s.as_slice()));
    let columns = Columns::new(x);
    let attempt = |index: usize| {
        let Module::Open(compressed) = screen.module(index) else { return Step::Next };
        let Some(coeff) = relation(&h, &target, &shapes[index].1, compressed) else { return Step::Next };
        let Some(signs) = tower(&coeff, &xf, &target, &h) else { return Step::Next };
        let expr = expression(&coeff, &terms, &scale, &signs, unit);
        if expr.is_constant() || expr.has_special() {
            return Step::Next;
        }
        let defect = expression_error(&expr, &xf, &t);
        if !defect.is_finite() || defect > 1e-8 {
            return Step::Next;
        }
        if err(&columns.eval(&expr), y) > 1e-8 {
            return Step::Done(None);
        }
        let withheld: Vec<f64> = audit.iter().map(|&i| y[i]).collect();
        let high = replay(&expr, &x.select_rows(audit), &withheld, Some(40));
        if !high.is_finite() || high > 1e-8 {
            return Step::Done(None);
        }
        Step::Done(Some(expr))
    };
    match (0..shapes.len()).into_par_iter().map(attempt).find_first(|s| matches!(s, Step::Done(_))) {
        Some(Step::Done(result)) => result,
        _ => None,
    }
}

enum Step {
    Next,
    Done(Option<Expr>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companion_matrices_multiply_by_the_root() {
        let coeff = Mat::from_rows(&[[6., -5.]]);
        let m = matrices(&coeff);
        assert_eq!(m.slab(0), Mat::from_rows(&[[0., -6.], [1., 5.]]));
        let image = m.slab(0).tmatvec(&[1., 2.]);
        assert_eq!(image, [2., 4.]);
    }

    #[test]
    fn shapes_respect_the_measurement_count() {
        let all = shapes(6, 448, 4);
        assert_eq!(all.len(), 31);
        assert_eq!(all[0], (2, vec![28, 7, 1]));
        assert!(all.iter().all(|(_, s)| s.iter().sum::<usize>() + 12 <= 448));
        assert!(all.contains(&(3, vec![84; 5])));
        assert!(shapes(10, 448, 4).iter().all(|(_, s)| s.len() >= 3));
    }
}
