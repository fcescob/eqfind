use eqfind_certify::replay;
use eqfind_core::iter::combinations;
use eqfind_core::linalg::{lstsq_mat, max_abs, mean, norm, pinv, qr_pivot};
use eqfind_core::{Columns, Expr, Mat};

use crate::completion::complete;
use crate::observables::{ObservableAlgebra, monomials, recover, words};
use crate::space_decode::decode;

pub fn cuts(d: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let small = if d < 4 { 1 } else { 2 };
    let mut out = Vec::new();
    if d == 0 {
        return out;
    }
    for k in small..=d.saturating_sub(small) {
        for rest in combinations(d - 1, k - 1) {
            let left: Vec<usize> = std::iter::once(0).chain(rest.iter().map(|i| i + 1)).collect();
            let right = (0..d).filter(|i| !left.contains(i)).collect();
            out.push((left, right));
        }
    }
    out
}

pub fn evaluate(expr: &Expr, x: &Mat) -> Vec<f64> {
    Columns::new(x).eval(expr)
}

pub fn err(pred: &[f64], y: &[f64]) -> f64 {
    if !pred.iter().all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    let unit = max_abs(y);
    let spread = if unit != 0. {
        let scaled: Vec<f64> = y.iter().map(|v| v / unit).collect();
        let center = mean(&scaled);
        norm(&scaled.iter().map(|v| v - center).collect::<Vec<_>>())
    } else {
        0.
    };
    if spread != 0. { norm(&pred.iter().zip(y).map(|(p, v)| (p - v) / unit).collect::<Vec<_>>()) / spread } else { f64::INFINITY }
}

pub(crate) fn expression_error(expr: &Expr, x: &Mat, y: &[f64]) -> f64 {
    if expr.has_special() {
        return f64::INFINITY;
    }
    err(&evaluate(expr, x), y)
}

pub(crate) fn readout(axes: &[Vec<usize>; 2], settings: &[Mat; 2], algebras: [&ObservableAlgebra; 2], matrix: &Mat, tol: f64) -> Option<Expr> {
    let mut transforms: Vec<Mat> = Vec::new();
    let mut fields: Vec<Vec<Expr>> = Vec::new();
    for side in 0..2 {
        let alg = algebras[side];
        let result = decode(&settings[side], &alg.values(), tol)?;
        let binding: Vec<Expr> = axes[side].iter().map(|&i| Expr::sym(i)).collect();
        let coords: Vec<Expr> = result.coordinates.iter().map(|t| t.substitute_inputs(&binding)).collect();
        let mut h = monomials(&result.values, alg.degree);
        let width = alg.basis.cols();
        let mut keep: Vec<usize> = (0..h.cols()).collect();
        if h.cols() != width {
            keep = qr_pivot(&h).2;
            keep.truncate(width);
            h = h.select_cols(&keep);
        }
        let solution = lstsq_mat(&h, &alg.basis, Some(1e-11)).ok()?;
        if solution.rank != solution.x.rows() || err(h.matmul(&solution.x).as_slice(), alg.basis.as_slice()) > tol * 10. {
            return None;
        }
        transforms.push(solution.x);
        let terms = words(alg.dimension(), alg.degree);
        fields.push(keep.iter().map(|&i| Expr::product(terms[i].iter().map(|&j| coords[j].clone()))).collect());
    }
    let coeff = transforms[0].matmul(matrix).matmul(&transforms[1].t());
    let (a, b) = (&fields[0], &fields[1]);
    let mut terms = Vec::new();
    for i in 0..coeff.rows() {
        for j in 0..coeff.cols() {
            let c = coeff[(i, j)];
            if c != 0. {
                terms.push(Expr::float(c) * &a[i] * &b[j]);
            }
        }
    }
    Some(Expr::sum(terms))
}

fn factor(y: &Mat, axes: &[Vec<usize>; 2], settings: &[Mat; 2], tables: Option<(Mat, Mat)>, tol: f64) -> Option<Expr> {
    let filled = complete(y, tol, 16)?;
    let (first_table, second_table) = tables.unwrap_or_else(|| (filled.clone(), filled.t()));
    let first = recover(&first_table, tol)?;
    let second = recover(&second_table, tol)?;
    let left = pinv(&first.basis, None).ok()?;
    let right = pinv(&second.basis, None).ok()?;
    let coupling = left.matmul(&filled).matmul(&right.t());
    let paired = first.basis.matmul(&coupling).matmul(&second.basis.t());
    if err(paired.as_slice(), filled.as_slice()) > 20. * tol {
        return None;
    }
    readout(axes, settings, [&first, &second], &coupling, (10. * tol).max(1e-7))
}

pub(crate) fn verified(expr: &Expr, x: &Mat, y: &[f64]) -> bool {
    expression_error(expr, x, y) <= 1e-7 && replay(expr, x, y, Some(32)) <= 1e-7
}

fn unique_rows(x: &Mat, side: &[usize]) -> (Mat, Vec<usize>) {
    let rows = x.select_cols(side);
    let mut order: Vec<usize> = (0..rows.rows()).collect();
    order.sort_by(|&a, &b| {
        rows.row(a).iter().zip(rows.row(b)).map(|(u, v)| u.partial_cmp(v).expect("finite settings")).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut distinct: Vec<usize> = Vec::new();
    let mut inverse = vec![0; rows.rows()];
    for &i in &order {
        if distinct.last().is_none_or(|&last| rows.row(last) != rows.row(i)) {
            distinct.push(i);
        }
        inverse[i] = distinct.len() - 1;
    }
    (rows.select_rows(&distinct), inverse)
}

pub(crate) fn from_rows(x: &Mat, y: &[f64], tolerance: f64) -> Option<Expr> {
    let (n, d) = x.shape();
    if y.len() != n || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    if n < 100 || !(2..=10).contains(&d) {
        return None;
    }
    for j in 0..d {
        let mut column = x.col(j);
        column.sort_by(|a, b| a.partial_cmp(b).expect("finite settings"));
        column.dedup();
        if column.len() > n / 3 {
            return None;
        }
    }
    for (left, right) in cuts(d) {
        let (first, first_index) = unique_rows(x, &left);
        let (second, second_index) = unique_rows(x, &right);
        let (a, b) = (first.rows(), second.rows());
        if a.min(b) < 20 || 3 * (a + b - 3) >= n || a * b > 100 * n {
            continue;
        }
        let mut table = Mat::filled(a, b, f64::NAN);
        for i in 0..n {
            table[(first_index[i], second_index[i])] = y[i];
        }
        if (0..n).any(|i| table[(first_index[i], second_index[i])] != y[i]) {
            continue;
        }
        let full_a: Vec<usize> = (0..a).filter(|&i| table.row(i).iter().all(|v| v.is_finite())).collect();
        let full_b: Vec<usize> = (0..b).filter(|&j| table.col_iter(j).all(|v| v.is_finite())).collect();
        let strips = (!full_a.is_empty() && !full_b.is_empty()).then(|| (table.select_cols(&full_b), table.select_rows(&full_a).t()));
        let axes = [left, right];
        let settings = [first, second];
        if let Some(expression) = factor(&table, &axes, &settings, strips, tolerance)
            && verified(&expression, x, y)
        {
            return Some(expression);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_follow_the_search_order() {
        assert_eq!(cuts(2), [(vec![0], vec![1])]);
        assert_eq!(cuts(3), [(vec![0], vec![1, 2]), (vec![0, 1], vec![2]), (vec![0, 2], vec![1])]);
        let four = cuts(4);
        assert_eq!(four, [(vec![0, 1], vec![2, 3]), (vec![0, 2], vec![1, 3]), (vec![0, 3], vec![1, 2])]);
        assert_eq!(cuts(6).len(), 25);
        assert!(cuts(1).is_empty());
    }

    #[test]
    fn relative_error_matches_the_definition() {
        let y = [1., 2., 4.];
        assert_eq!(err(&y, &y), 0.);
        assert_eq!(err(&[1., f64::NAN, 4.], &y), f64::INFINITY);
        assert_eq!(err(&[0.; 3], &[0.; 3]), f64::INFINITY);
        assert_eq!(err(&[2.; 3], &[2.; 3]), f64::INFINITY);
        let pred = [1., 2., 5.];
        let spread = ((0.25f64 - 7. / 12.).powi(2) + (0.5f64 - 7. / 12.).powi(2) + (1f64 - 7. / 12.).powi(2)).sqrt();
        assert!((err(&pred, &y) - 0.25 / spread).abs() < 1e-15);
    }
}
