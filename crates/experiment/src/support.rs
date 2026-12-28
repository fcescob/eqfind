use eqfind_core::Expr;
use eqfind_core::linalg::{Complex64, Mat, QrFactor, eigvals, lstsq_gelsy, max_abs, pairwise_sum, ptp};

use crate::Failure;

pub(crate) fn number(v: f64) -> Result<Expr, Failure> {
    let n = (v * 100.).round_ties_even();
    if !n.is_finite() {
        return Err(Failure::Coefficient);
    }
    if n != 0. && (n / 100. - v).abs() < 3e-11 * v.abs() && n.abs() < 1e38 {
        return Ok(Expr::rat(n as i128, 100));
    }
    Ok(Expr::float(v))
}

pub(crate) fn linear<'a>(terms: impl IntoIterator<Item = &'a Expr>, beta: &[f64]) -> Result<Expr, Failure> {
    let mut parts = Vec::new();
    for (e, &a) in terms.into_iter().zip(beta) {
        if a != 0. {
            parts.push(number(a)? * e);
        }
    }
    Ok(Expr::sum(parts))
}

pub(crate) fn valid(t: &[f64]) -> bool {
    let size = max_abs(t);
    1e-70 < size && size < 1e65 && ptp(t) > size * 1e-13
}

pub(crate) fn key(t: &[f64]) -> Option<Vec<i64>> {
    let v = &t[..t.len().min(24)];
    let scale = max_abs(v);
    if scale == 0. {
        return None;
    }
    let unit = 1e9 / scale;
    Some(v.iter().map(|x| (x * unit).round_ties_even() as i64).collect())
}

pub(crate) fn slice_min(v: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.min(x);
    }
    m
}

pub(crate) fn slice_max(v: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.max(x);
    }
    m
}

pub(crate) fn max_first(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Rows,
    Columns,
}

pub(crate) fn running_sum(v: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.;
    for x in v {
        sum += x;
    }
    sum
}

fn floor_scale(norm: f64) -> f64 {
    if norm.is_nan() { norm } else { norm.max(1e-90) }
}

pub(crate) fn scale_column(v: &[f64]) -> f64 {
    floor_scale(pairwise_sum(&v.iter().map(|x| x * x).collect::<Vec<_>>()).sqrt())
}

pub(crate) fn scale(a: &Mat, layout: Layout) -> Vec<f64> {
    if layout == Layout::Columns || a.cols() == 1 {
        (0..a.cols()).map(|j| scale_column(&a.col(j))).collect()
    } else {
        a.col_norms().into_iter().map(floor_scale).collect()
    }
}

pub(crate) fn divided(a: &Mat, d: &[f64]) -> Mat {
    let mut out = a.clone();
    divide(&mut out, d);
    out
}

pub(crate) fn divide(a: &mut Mat, d: &[f64]) {
    let cols = a.cols();
    if cols == 0 {
        return;
    }
    for row in a.as_mut_slice().chunks_exact_mut(cols) {
        for (v, s) in row.iter_mut().zip(d) {
            *v /= s;
        }
    }
}

pub(crate) fn ls(a: &Mat, b: &[f64]) -> Result<Vec<f64>, Failure> {
    Ok(lstsq_gelsy(a, b, Some(2e-12))?.x)
}

pub(crate) struct Span {
    factor: QrFactor,
    rank: usize,
}

pub(crate) fn span(a: &Mat) -> Span {
    let factor = QrFactor::pivoted(a);
    let r = factor.r();
    let rank = (0..r.rows().min(r.cols())).filter(|&i| r[(i, i)].abs() > 1e-10).count();
    Span { factor, rank }
}

impl Span {
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    pub(crate) fn reject(&self, b: &Mat) -> Mat {
        let mut out = b.clone();
        self.factor.apply_qt_mat(&mut out);
        for row in 0..self.rank {
            out.row_mut(row).fill(0.);
        }
        self.factor.apply_q_mat(&mut out);
        out
    }
}

pub(crate) fn sparse(a: &Mat, layout: Layout, b: &[f64], tol: f64) -> Result<Option<Vec<f64>>, Failure> {
    let sizes = scale(a, layout);
    let unit = divided(a, &sizes);
    let mut beta = ls(&unit, b)?;
    let cutoff = tol * eqfind_core::linalg::norm(b);
    let keep: Vec<usize> = (0..beta.len()).filter(|&j| beta[j].abs() > cutoff).collect();
    if keep.is_empty() {
        return Ok(None);
    }
    let active = ls(&unit.select_cols(&keep), b)?;
    beta.fill(0.);
    for (&j, v) in keep.iter().zip(active) {
        beta[j] = v;
    }
    for (v, s) in beta.iter_mut().zip(&sizes) {
        *v /= s;
    }
    Ok(Some(beta))
}

pub(crate) fn miss(a: &Mat, x: &[f64], b: &[f64]) -> f64 {
    let fit = a.matvec(x);
    eqfind_core::linalg::norm(&fit.iter().zip(b).map(|(p, q)| p - q).collect::<Vec<_>>())
}

pub(crate) fn round2(c: f64) -> f64 {
    format!("{c:.2}").parse().unwrap_or(c)
}

#[inline]
fn less(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

fn heapsort(v: &[f64], a: &mut [usize]) {
    let mut n = a.len();
    let sift = |a: &mut [usize], start: usize, n: usize, tmp: usize| {
        let (mut i, mut j) = (start, start << 1);
        while j <= n {
            if j < n && less(v[a[j - 1]], v[a[j]]) {
                j += 1;
            }
            if less(v[tmp], v[a[j - 1]]) {
                a[i - 1] = a[j - 1];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        a[i - 1] = tmp;
    };
    for l in (1..=n >> 1).rev() {
        let tmp = a[l - 1];
        sift(a, l, n, tmp);
    }
    while n > 1 {
        let tmp = a[n - 1];
        a[n - 1] = a[0];
        n -= 1;
        sift(a, 1, n, tmp);
    }
}

pub(crate) fn argsort(v: &[f64]) -> Vec<usize> {
    const SMALL: usize = 15;
    let num = v.len();
    let mut t: Vec<usize> = (0..num).collect();
    if num < 2 {
        return t;
    }
    let mut stack: Vec<(usize, usize, i32)> = Vec::with_capacity(64);
    let (mut pl, mut pr) = (0, num - 1);
    let mut depth = (usize::BITS - 1 - num.leading_zeros()) as i32 * 2;
    loop {
        if depth < 0 {
            heapsort(v, &mut t[pl..=pr]);
        } else {
            while pr - pl > SMALL {
                let pm = pl + ((pr - pl) >> 1);
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                if less(v[t[pr]], v[t[pm]]) {
                    t.swap(pr, pm);
                }
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                let pivot = v[t[pm]];
                let (mut pi, mut pj) = (pl, pr - 1);
                t.swap(pm, pj);
                loop {
                    loop {
                        pi += 1;
                        if !less(v[t[pi]], pivot) {
                            break;
                        }
                    }
                    loop {
                        pj -= 1;
                        if !less(pivot, v[t[pj]]) {
                            break;
                        }
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi, pj);
                }
                t.swap(pi, pr - 1);
                depth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, depth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, depth));
                    pl = pi + 1;
                }
            }
            for pi in pl + 1..=pr {
                let moved = t[pi];
                let value = v[moved];
                let mut pj = pi;
                while pj > pl && less(value, v[t[pj - 1]]) {
                    t[pj] = t[pj - 1];
                    pj -= 1;
                }
                t[pj] = moved;
            }
        }
        match stack.pop() {
            Some((l, r, d)) => (pl, pr, depth) = (l, r, d),
            None => return t,
        }
    }
}

pub(crate) fn chebvander(x: f64, out: &mut [f64]) {
    out[0] = x * 0. + 1.;
    if out.len() > 1 {
        let twice = 2. * x;
        out[1] = x;
        for i in 2..out.len() {
            out[i] = out[i - 1] * twice - out[i - 2];
        }
    }
}

fn trim(mut c: Vec<f64>) -> Vec<f64> {
    while c.len() > 1 && c[c.len() - 1] == 0. {
        c.pop();
    }
    c
}

fn combine(a: Vec<f64>, b: Vec<f64>, subtract: bool) -> Vec<f64> {
    let (a, b) = (trim(a), trim(b));
    let mut out = vec![0.; a.len().max(b.len())];
    for (i, o) in out.iter_mut().enumerate() {
        let q = b.get(i).map(|&q| if subtract { -q } else { q });
        *o = match (a.get(i), q) {
            (Some(p), Some(q)) => p + q,
            (Some(p), None) => *p,
            (None, q) => q.unwrap_or(0.),
        };
    }
    trim(out)
}

fn times_x(c: Vec<f64>) -> Vec<f64> {
    let c = trim(c);
    if c.len() == 1 && c[0] == 0. {
        return c;
    }
    let mut out = Vec::with_capacity(c.len() + 1);
    out.push(c[0] * 0.);
    out.extend_from_slice(&c);
    out
}

pub(crate) fn cheb2poly(c: &[f64]) -> Vec<f64> {
    let c = trim(c.to_vec());
    let n = c.len();
    if n < 3 {
        return c;
    }
    let mut c0 = vec![c[n - 2]];
    let mut c1 = vec![c[n - 1]];
    for i in (2..n).rev() {
        let previous = c0;
        c0 = combine(vec![c[i - 2]], c1.clone(), true);
        c1 = combine(previous, times_x(c1).into_iter().map(|v| v * 2.).collect(), false);
    }
    combine(c0, times_x(c1), false)
}

pub(crate) fn chebroots(c: &[f64]) -> Result<Vec<Complex64>, Failure> {
    let c = trim(c.to_vec());
    if c.len() < 2 {
        return Ok(Vec::new());
    }
    if c.len() == 2 {
        return Ok(vec![Complex64::new(-c[0] / c[1], 0.)]);
    }
    let n = c.len() - 1;
    let half = 0.5_f64.sqrt();
    let mut companion = Mat::zeros(n, n);
    for i in 0..n - 1 {
        let link = if i == 0 { half } else { 0.5 };
        companion[(i, i + 1)] = link;
        companion[(i + 1, i)] = link;
    }
    for i in 0..n {
        let weight = if i == 0 { 1. } else { half };
        companion[(i, n - 1)] -= (c[i] / c[n]) * (weight / half) * 0.5;
    }
    let rotated = Mat::from_fn(n, n, |i, j| companion[(n - 1 - i, n - 1 - j)]);
    Ok(eigvals(&rotated)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_snap_to_hundredths_only_when_they_are_one() {
        assert_eq!(number(0.25).unwrap(), Expr::rat(1, 4));
        assert_eq!(number(-3.0000000000000004).unwrap(), Expr::int(-3));
        assert_eq!(number(1.23 * (1. + 1e-10)).unwrap(), Expr::float(1.23 * (1. + 1e-10)));
        assert_eq!(number(0.004).unwrap(), Expr::float(0.004));
        assert!(number(f64::NAN).is_err());
        assert!(number(f64::INFINITY).is_err());
    }

    #[test]
    fn rounding_to_two_decimals() {
        assert_eq!(round2(2.675), 2.67);
        assert_eq!(round2(0.125), 0.12);
        assert_eq!(round2(-1.005), -1.0);
        assert_eq!(round2(0.045), 0.04);
    }

    #[test]
    fn chebyshev_series_convert_to_power_basis() {
        assert_eq!(cheb2poly(&[1., 2., 3., 4., 5.]), vec![3., -10., -34., 16., 40.]);
        assert_eq!(cheb2poly(&[0.5, 0., -0.25, 0., 0.]), vec![0.75, 0., -0.5]);
        assert_eq!(cheb2poly(&[2., 3.]), vec![2., 3.]);
        assert_eq!(cheb2poly(&[0., 0., 0.]), vec![0.]);
    }

    #[test]
    fn chebyshev_roots_are_those_of_the_series() {
        let mut roots: Vec<f64> = chebroots(&[-0.5, 0., 1.]).unwrap().iter().map(|r| r.re).collect();
        roots.sort_by(f64::total_cmp);
        assert!((roots[0] + 0.75_f64.sqrt()).abs() < 1e-14 && (roots[1] - 0.75_f64.sqrt()).abs() < 1e-14);
        assert_eq!(chebroots(&[1., 2.]).unwrap(), vec![Complex64::new(-0.5, 0.)]);
        assert!(chebroots(&[3., 0., 0.]).unwrap().is_empty());
    }
}
