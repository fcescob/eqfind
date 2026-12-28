use eqfind_core::Mat;
pub use eqfind_core::linalg::argsort_quick as argsort;
use eqfind_core::linalg::{LinAlgError, dot, lstsq_mat, qr_pivot, qr_r, svd, svdvals};
use eqfind_optimize::LsqLinearError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Abort;

impl From<LinAlgError> for Abort {
    fn from(_: LinAlgError) -> Abort {
        Abort
    }
}

impl From<LsqLinearError> for Abort {
    fn from(_: LsqLinearError) -> Abort {
        Abort
    }
}

pub type Fallible<T> = Result<T, Abort>;

#[inline]
pub fn max2(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[inline]
pub fn lt(a: f64, b: f64) -> bool {
    a < b
}

#[inline]
pub fn min2(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
pub fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

pub fn min_abs(x: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        m = m.min(v.abs());
    }
    m
}

pub fn min(x: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        m = m.min(v);
    }
    m
}

pub fn max(x: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        m = m.max(v);
    }
    m
}

pub fn argsort_desc(v: &[f64]) -> Vec<usize> {
    let negated: Vec<f64> = v.iter().map(|x| -x).collect();
    argsort(&negated)
}

pub fn sort_by_key<T>(items: &mut [T], key: impl Fn(&T) -> f64) {
    items.sort_by(|a, b| cmp_f64(key(a), key(b)));
}

pub fn cmp_f64(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

pub fn argmin_by<T>(items: &[T], key: impl Fn(&T) -> f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, item) in items.iter().enumerate() {
        let k = key(item);
        if best.is_none_or(|(_, current)| k < current) {
            best = Some((i, k));
        }
    }
    best.map(|(i, _)| i)
}

pub fn chebvander(x: &[f64], degree: usize) -> Mat {
    let n = x.len();
    let mut v = Mat::zeros(degree + 1, n);
    v.row_mut(0).fill(1.);
    if degree > 0 {
        v.row_mut(1).copy_from_slice(x);
        for j in 2..=degree {
            for i in 0..n {
                v[(j, i)] = v[(j - 1, i)] * (2. * x[i]) - v[(j - 2, i)];
            }
        }
    }
    v
}

pub fn chebder(c: &Mat) -> Mat {
    let (rows, cols) = c.shape();
    if rows <= 1 {
        return Mat::zeros(rows.min(1), cols);
    }
    let mut c = c.clone();
    let n = rows - 1;
    let mut der = Mat::zeros(n, cols);
    for j in (3..=n).rev() {
        for k in 0..cols {
            der[(j - 1, k)] = (2 * j) as f64 * c[(j, k)];
            c[(j - 2, k)] += (j as f64 * c[(j, k)]) / (j - 2) as f64;
        }
    }
    for k in 0..cols {
        if n > 1 {
            der[(1, k)] = 4. * c[(2, k)];
        }
        der[(0, k)] = c[(1, k)];
    }
    der
}

pub fn quantile(x: &[f64], q: f64) -> f64 {
    if x.is_empty() || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len() as f64;
    let virtual_index = n * q + (1. - q) - 1.;
    let previous = virtual_index.floor().clamp(0., n - 1.);
    let gamma = virtual_index - previous;
    let (lo, hi) = (previous as usize, (previous as usize + 1).min(s.len() - 1));
    let (a, b) = (s[lo], s[hi]);
    let diff = b - a;
    if gamma >= 0.5 { b - diff * (1. - gamma) } else { a + diff * gamma }
}

pub fn least_squares(columns: &[&[f64]], b: &[f64], rcond: Option<f64>) -> Fallible<Vec<f64>> {
    const SMALL: usize = 10;
    let (m, k) = (b.len(), columns.len());
    if k > SMALL || m < k {
        let design = Mat::from_cols(columns);
        return Ok(eqfind_core::linalg::lstsq(&design, b, rcond)?.x);
    }
    if !columns.iter().all(|c| c.iter().all(|v| v.is_finite())) {
        return Err(Abort);
    }
    let mut a: Vec<Vec<f64>> = columns.iter().map(|c| c.to_vec()).collect();
    let mut rhs = b.to_vec();
    for j in 0..k {
        let (head, tail) = a.split_at_mut(j + 1);
        let v = &mut head[j][j..];
        let below = norm(&v[1..]);
        if below == 0. {
            continue;
        }
        let alpha = v[0];
        let beta = -alpha.hypot(below).copysign(alpha);
        let tau = (beta - alpha) / beta;
        let scale = 1. / (alpha - beta);
        v[1..].iter_mut().for_each(|t| *t *= scale);
        v[0] = 1.;
        for other in tail.iter_mut().map(|c| &mut c[j..]).chain(std::iter::once(&mut rhs[j..])) {
            let along = tau * dot(v, other);
            other.iter_mut().zip(v.iter()).for_each(|(o, t)| *o -= along * t);
        }
        v[0] = beta;
    }
    let mut g = [[0f64; SMALL]; SMALL];
    let mut v = [[0f64; SMALL]; SMALL];
    for j in 0..k {
        g[j][..=j].copy_from_slice(&a[j][..=j]);
        v[j][j] = 1.;
    }
    let inner = |x: &[f64; SMALL], y: &[f64; SMALL]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..k {
            for q in p + 1..k {
                let (alpha, beta, gamma) = (inner(&g[p], &g[p]), inner(&g[q], &g[q]), inner(&g[p], &g[q]));
                if gamma == 0. || gamma.abs() <= 1e-16 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2. * gamma);
                let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.));
                let c = 1. / t.hypot(1.);
                let s = c * t;
                for i in 0..k {
                    let (x, y) = (g[p][i], g[q][i]);
                    g[p][i] = c * x - s * y;
                    g[q][i] = s * x + c * y;
                    let (x, y) = (v[p][i], v[q][i]);
                    v[p][i] = c * x - s * y;
                    v[q][i] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let squares: Vec<f64> = (0..k).map(|i| inner(&g[i], &g[i])).collect();
    let largest = squares.iter().fold(0f64, |m, s| m.max(*s)).sqrt();
    let cutoff = rcond.unwrap_or(f64::EPSILON * m.max(k) as f64) * largest;
    let mut x = vec![0.; k];
    for i in 0..k {
        if squares[i].sqrt() > cutoff {
            let along = g[i][..k].iter().zip(&rhs).map(|(p, q)| p * q).sum::<f64>() / squares[i];
            x.iter_mut().zip(&v[i]).for_each(|(o, t)| *o += along * t);
        }
    }
    Ok(x)
}

pub fn smallest_singular(a: &Mat) -> Fallible<(f64, Vec<f64>)> {
    let dec = svd(&qr_r(a))?;
    let last = dec.s.len() - 1;
    Ok((dec.s[last], dec.vt.row(last).to_vec()))
}

pub fn smallest_singular_bound(r: &Mat, size: usize) -> f64 {
    if (0..size).any(|i| r[(i, i)] == 0. || !r[(i, i)].is_finite()) {
        return 0.;
    }
    let mut inverse = Mat::zeros(size, size);
    for j in 0..size {
        inverse[(j, j)] = 1. / r[(j, j)];
        for i in (0..j).rev() {
            let s = dot(&r.row(i)[i + 1..=j], &(i + 1..=j).map(|t| inverse[(t, j)]).collect::<Vec<_>>());
            inverse[(i, j)] = -s / r[(i, i)];
        }
    }
    let norm = inverse.norm();
    if norm.is_finite() { 1. / norm } else { 0. }
}

pub fn reject(space: &Mat, response: &Mat, rcond: f64) -> Fallible<Mat> {
    let (n, k) = space.shape();
    let mut out = response.clone();
    if k == 0 {
        return Ok(out);
    }
    let (q, r, _) = qr_pivot(space);
    let trailing = |rank: usize| (rank..k).flat_map(|i| r.row(i)[i..].iter()).fold(0f64, |m, v| m.max(v.abs()));
    let (low, high) = (r[(0, 0)].abs(), r.norm());
    let mut rank = (0..k).take_while(|&i| r[(i, i)].abs() > 1e-11 * low).count();
    let kept = smallest_singular_bound(&r, rank);
    let mut clean = rank > 0 && kept >= 1e-6 * high && kept > rcond * high && trailing(rank) * (k - rank) as f64 <= rcond.min(1e-13) * low;
    if !clean {
        let s = svdvals(&r)?;
        rank = s.iter().filter(|v| **v > rcond * s[0]).count();
        clean = rank == k || (rank > 0 && trailing(rank) <= 1e-13 * s[0] && s[rank - 1] >= 1e-6 * s[0]);
    }
    let back = if clean {
        let range = if rank == k { q } else { Mat::from_fn(n, rank, |i, j| q[(i, j)]) };
        range.matmul(&range.t_matmul(response))
    } else {
        space.matmul(&lstsq_mat(space, response, Some(rcond))?.x)
    };
    out.as_mut_slice().iter_mut().zip(back.as_slice()).for_each(|(o, b)| *o -= b);
    Ok(out)
}

pub fn midranks(y: &[f64]) -> Vec<f64> {
    let mut ordered = y.to_vec();
    ordered.sort_by(f64::total_cmp);
    let n = y.len() as f64;
    y.iter()
        .map(|&v| {
            let left = ordered.partition_point(|&o| o < v);
            let right = ordered.partition_point(|&o| o <= v);
            (left + right) as f64 / n - 1.
        })
        .collect()
}

pub fn floored_mod(x: f64, y: f64) -> f64 {
    let m = x % y;
    if m != 0. && (m < 0.) != (y < 0.) { m + y } else { m }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argsort_orders_and_breaks_ties_deterministically() {
        let v = [3., 1., 2., 1., f64::NAN, 0.];
        assert_eq!(argsort(&v), [5, 1, 3, 2, 0, 4]);
        let mut big: Vec<f64> = (0..40).map(|i| ((i * 7) % 5) as f64).collect();
        big[11] = f64::NAN;
        let order = argsort(&big);
        for w in order.windows(2) {
            assert!(cmp_f64(big[w[0]], big[w[1]]).is_le());
        }
        let inf = f64::INFINITY;
        let mut ties = vec![inf, 3., inf, 1., inf, 2., inf, inf, 0.5];
        ties.extend([inf; 20]);
        ties.extend([7.; 3]);
        ties.extend([inf; 5]);
        assert_eq!(
            argsort_desc(&ties),
            [0, 34, 33, 32, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 35, 17, 18, 15, 2, 4, 16, 7, 9, 6, 11, 12, 13, 14, 10, 36, 29, 30, 31, 1, 5, 3, 8]
        );
        let short = [1., 0., 2., 0., 1., 2., 0., 1., 1., 2., 0., 0., 2., 1., 0., 2., 1.];
        assert_eq!(argsort(&short), [1, 14, 3, 11, 6, 10, 0, 13, 8, 7, 4, 16, 9, 5, 12, 2, 15]);
        let cyclic: Vec<f64> = (0..100).map(|i| ((i * 7) % 5) as f64).collect();
        assert_eq!(
            argsort(&cyclic),
            [
                0, 60, 70, 55, 50, 45, 75, 40, 35, 80, 30, 25, 85, 20, 15, 65, 95, 90, 5, 10, 3, 98, 43, 78, 38, 73, 53, 8, 93, 33, 48, 28, 58, 23, 68, 13, 88,
                18, 63, 83, 71, 56, 96, 1, 61, 51, 16, 81, 46, 6, 76, 41, 36, 66, 31, 21, 26, 11, 86, 91, 89, 84, 74, 79, 69, 94, 49, 29, 4, 9, 14, 19, 24, 64,
                34, 39, 99, 54, 44, 59, 97, 2, 62, 7, 92, 12, 57, 17, 77, 87, 22, 72, 27, 52, 82, 32, 47, 37, 42, 67
            ]
        );
    }

    #[test]
    fn chebyshev_derivative_differentiates_coefficients() {
        let c = Mat::from_cols(&[[1., 2., 3., 4., 5.]]);
        assert_eq!(chebder(&c).col(0), [14., 52., 24., 40.]);
    }

    #[test]
    fn quantile_interpolates_linearly() {
        assert_eq!(quantile(&[4., 1., 3., 2.], 0.75), 3.25);
        assert_eq!(quantile(&[1., 2., 3., 4., 5.], 0.75), 4.);
    }

    #[test]
    fn small_least_squares_matches_the_lapack_driver() {
        let n = 40;
        let t: Vec<f64> = (0..n).map(|i| i as f64 / 7. - 2.).collect();
        let columns = [t.iter().map(|v| v.sin()).collect::<Vec<_>>(), t.iter().map(|v| v * v).collect(), vec![1.; n]];
        let b: Vec<f64> = t.iter().map(|v| v.exp() - 3. * v).collect();
        let check = |columns: &[&[f64]], rcond: Option<f64>| {
            let ours = least_squares(columns, &b, rcond).unwrap();
            let theirs = eqfind_core::linalg::lstsq(&Mat::from_cols(columns), &b, rcond).unwrap().x;
            for (p, q) in ours.iter().zip(&theirs) {
                assert!((p - q).abs() <= 1e-11 * (1. + q.abs()), "{ours:?} vs {theirs:?}");
            }
        };
        check(&[&columns[0], &columns[1], &columns[2]], Some(1e-10));
        check(&[&columns[2]], None);
        check(&[&columns[2], &columns[0]], None);
        let zero = vec![0.; n];
        check(&[&columns[0], &columns[0], &columns[2]], Some(1e-10));
        check(&[&columns[1], &zero, &columns[0]], Some(1e-10));
        assert!(least_squares(&[&[1., f64::NAN][..]], &[1., 2.], None).is_err());
    }

    #[test]
    fn rejection_matches_the_truncated_least_squares_residual() {
        let n = 30;
        let t: Vec<f64> = (0..n).map(|i| i as f64 / 9. - 1.5).collect();
        let columns: Vec<Vec<f64>> =
            vec![vec![1.; n], t.clone(), t.iter().map(|v| v * v).collect(), t.iter().map(|v| 2. * v - 1.).collect(), t.iter().map(|v| v.cos()).collect()];
        let response = Mat::from_cols(&[t.iter().map(|v| v.exp()).collect::<Vec<_>>(), t.iter().map(|v| v.sin()).collect()]);
        for width in [3, 5] {
            let space = Mat::from_cols(&columns[..width]);
            let ours = reject(&space, &response, 1e-9).unwrap();
            let fitted = space.matmul(&lstsq_mat(&space, &response, Some(1e-9)).unwrap().x);
            for (i, (o, f)) in ours.as_slice().iter().zip(fitted.as_slice()).enumerate() {
                assert!((o - (response.as_slice()[i] - f)).abs() < 1e-11, "width {width}");
            }
        }
        let tall = Mat::from_cols(&columns[..3]);
        let (smallest, vector) = smallest_singular(&tall).unwrap();
        let dec = svd(&tall).unwrap();
        assert!((smallest - dec.s[2]).abs() < 1e-12);
        let along: f64 = vector.iter().zip(dec.vt.row(2)).map(|(a, b)| a * b).sum();
        assert!((along.abs() - 1.).abs() < 1e-10);
    }

    #[test]
    fn modulo_follows_the_divisor() {
        assert_eq!(floored_mod(-1., 3.), 2.);
        assert_eq!(floored_mod(4., 3.), 1.);
    }
}
