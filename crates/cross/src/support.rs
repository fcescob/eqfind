use std::cmp::Ordering;

use eqfind_core::Mat;
use eqfind_core::linalg::pairwise_sum;

pub(crate) struct Unique {
    pub first: Vec<usize>,
    pub inverse: Vec<usize>,
}

pub(crate) fn unique_rows(x: &Mat) -> Unique {
    let n = x.rows();
    let compare = |a: &usize, b: &usize| {
        x.row(*a).iter().zip(x.row(*b)).map(|(u, v)| u.partial_cmp(v).unwrap_or(Ordering::Equal)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(compare);
    let mut first = Vec::new();
    let mut inverse = vec![0; n];
    for (rank, &row) in order.iter().enumerate() {
        if rank == 0 || compare(&order[rank - 1], &row).is_ne() {
            first.push(row);
        }
        inverse[row] = first.len() - 1;
    }
    Unique { first, inverse }
}

pub(crate) fn consistent(unique: &Unique, y: &[f64]) -> bool {
    unique.inverse.iter().zip(y).all(|(&u, v)| y[unique.first[u]] == *v)
}

pub(crate) fn lesser(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

pub(crate) fn greater(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

pub(crate) fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

pub(crate) fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

pub(crate) fn least(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, minimum)
}

pub(crate) fn greatest(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, maximum)
}

pub(crate) fn column_means(m: &Mat) -> Vec<f64> {
    let mut out = vec![0.; m.cols()];
    for row in m.row_iter() {
        out.iter_mut().zip(row).for_each(|(s, v)| *s += v);
    }
    out.iter_mut().for_each(|s| *s /= m.rows() as f64);
    out
}

pub(crate) fn column_spreads(m: &Mat) -> Vec<f64> {
    let center = column_means(m);
    let mut out = vec![0.; m.cols()];
    for row in m.row_iter() {
        for ((s, v), c) in out.iter_mut().zip(row).zip(&center) {
            *s += (v - c) * (v - c);
        }
    }
    out.iter_mut().for_each(|s| *s = (*s / m.rows() as f64).sqrt());
    out
}

pub(crate) fn column_means_pairwise(m: &Mat) -> Vec<f64> {
    let mut column = vec![0.; m.rows()];
    (0..m.cols())
        .map(|j| {
            column.iter_mut().zip(m.col_iter(j)).for_each(|(c, v)| *c = v);
            pairwise_sum(&column) / m.rows() as f64
        })
        .collect()
}

pub(crate) fn row_norms(m: &Mat) -> Vec<f64> {
    let mut squares = vec![0.; m.cols()];
    m.row_iter()
        .map(|row| {
            squares.iter_mut().zip(row).for_each(|(s, v)| *s = v * v);
            pairwise_sum(&squares).sqrt()
        })
        .collect()
}

pub(crate) fn column_norms(m: &Mat) -> Vec<f64> {
    let mut out = vec![0.; m.cols()];
    for row in m.row_iter() {
        out.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
    }
    out.iter_mut().for_each(|s| *s = s.sqrt());
    out
}

pub(crate) fn peak(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x.abs() > v[best].abs() {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_rows_keep_their_first_occurrence() {
        let x = Mat::from_rows(&[[2., 1.], [0., 5.], [2., 1.], [-0., 5.], [0., -1.]]);
        let unique = unique_rows(&x);
        assert_eq!(unique.first, [4, 1, 0]);
        assert_eq!(unique.inverse, [2, 1, 2, 1, 0]);
        assert!(consistent(&unique, &[3., 4., 3., 4., 9.]));
        assert!(!consistent(&unique, &[3., 4., 3.5, 4., 9.]));
    }

    #[test]
    fn extrema_handle_nan_consistently() {
        assert!(lesser(f64::NAN, 1.).is_nan() && lesser(1., f64::NAN) == 1.);
        assert!(greater(f64::NAN, 1.).is_nan() && greater(1., f64::NAN) == 1.);
        assert!(least(&[1., f64::NAN, 0.]).is_nan() && greatest(&[1., f64::NAN, 0.]).is_nan());
        assert_eq!(peak(&[1., -3., 3.]), 1);
    }
}
