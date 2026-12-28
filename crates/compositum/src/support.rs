use eqfind_core::Mat;
pub(crate) use eqfind_core::linalg::argsort_quick as argsort;
use eqfind_core::linalg::{LinAlgError, qr_r, svd};

pub(crate) fn right_singular(a: &Mat) -> Result<(Vec<f64>, Mat), LinAlgError> {
    let decomposition = if a.rows() > a.cols() { svd(&qr_r(a))? } else { svd(a)? };
    Ok((decomposition.s, decomposition.vt))
}

pub(crate) fn sample_positions(n: usize, count: usize) -> Vec<usize> {
    let stop = (n - 1) as f64;
    let step = stop / (count - 1) as f64;
    (0..count).map(|i| if i + 1 == count { stop } else { (i as f64 * step).floor() } as usize).collect()
}

pub(crate) fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil().max(0.) as usize;
    let delta = (start + step) - start;
    (0..len).map(|i| start + i as f64 * delta).collect()
}

pub(crate) fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    let virtual_index = n as f64 * q + (1. - q) - 1.;
    if virtual_index >= (n - 1) as f64 {
        return s[n - 1];
    }
    if virtual_index < 0. {
        return s[0];
    }
    let previous = virtual_index.floor();
    let gamma = virtual_index - previous;
    let (a, b) = (s[previous as usize], s[previous as usize + 1]);
    let diff = b - a;
    if gamma >= 0.5 { b - diff * (1. - gamma) } else { a + diff * gamma }
}

#[inline]
pub(crate) fn max_left(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[inline]
pub(crate) fn min_left(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
pub(crate) fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

#[inline]
pub(crate) fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

pub(crate) fn min_max(v: impl IntoIterator<Item = f64>) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for x in v {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        lo = lo.min(x);
        hi = hi.max(x);
    }
    (lo, hi)
}

#[inline]
pub(crate) fn nan_to_num(x: f64) -> f64 {
    if x.is_nan() { 0. } else { x.clamp(f64::MIN, f64::MAX) }
}

#[inline]
pub(crate) fn sign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        x
    }
}

pub(crate) fn column_means(a: &Mat) -> Vec<f64> {
    let mut out = vec![0.; a.cols()];
    for row in a.row_iter() {
        for (o, x) in out.iter_mut().zip(row) {
            *o += x;
        }
    }
    let n = a.rows() as f64;
    out.iter_mut().for_each(|o| *o /= n);
    out
}

pub(crate) fn pairwise_norm(v: &[f64]) -> f64 {
    fn sum(v: &[f64]) -> f64 {
        let n = v.len();
        if n < 8 {
            return v.iter().fold(None, |acc: Option<f64>, x| Some(acc.map_or(x * x, |acc| acc + x * x))).unwrap_or(0.);
        }
        if n <= 128 {
            let mut r = [0f64; 8];
            let (chunks, tail) = v.as_chunks::<8>();
            for (at, chunk) in chunks.iter().enumerate() {
                for k in 0..8 {
                    let square = chunk[k] * chunk[k];
                    r[k] = if at == 0 { square } else { r[k] + square };
                }
            }
            let mut total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            for x in tail {
                total += x * x;
            }
            return total;
        }
        let mut half = n / 2;
        half -= half % 8;
        sum(&v[..half]) + sum(&v[half..])
    }
    sum(v).sqrt()
}

#[inline]
pub(crate) fn chebvander(x: f64, out: &mut [f64]) {
    out[0] = x * 0. + 1.;
    if out.len() > 1 {
        let x2 = 2. * x;
        out[1] = x;
        for i in 2..out.len() {
            out[i] = out[i - 1] * x2 - out[i - 2];
        }
    }
}

pub(crate) fn chebder(c: &[f64]) -> Vec<f64> {
    if c.len() <= 1 {
        return vec![0.];
    }
    let mut c = c.to_vec();
    let n = c.len() - 1;
    let mut der = vec![0.; n];
    for j in (3..=n).rev() {
        der[j - 1] = (2 * j) as f64 * c[j];
        c[j - 2] += (j as f64 * c[j]) / (j - 2) as f64;
    }
    if n > 1 {
        der[1] = 4. * c[2];
    }
    der[0] = c[1];
    der
}

pub(crate) fn chebval(x: f64, c: &[f64]) -> f64 {
    let (c0, c1) = match c.len() {
        1 => (c[0], 0.),
        2 => (c[0], c[1]),
        n => {
            let x2 = 2. * x;
            let (mut c0, mut c1) = (c[n - 2], c[n - 1]);
            for i in 3..=n {
                let tmp = c0;
                c0 = c[n - i] - c1;
                c1 = tmp + c1 * x2;
            }
            (c0, c1)
        }
    };
    c0 + c1 * x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn introsort_tie_order_is_deterministic() {
        assert_eq!(argsort(&[0.; 17]), [0, 14, 13, 12, 11, 10, 9, 15, 8, 6, 5, 4, 3, 2, 1, 7, 16]);
        let v: Vec<f64> = (0..20).map(|i| ((i + 1) % 2) as f64).collect();
        assert_eq!(argsort(&v), [9, 17, 15, 13, 11, 7, 19, 5, 3, 1, 8, 18, 10, 4, 12, 14, 2, 16, 6, 0]);
        assert_eq!(argsort(&[2., f64::NAN, 1.]), [2, 0, 1]);
    }

    #[test]
    fn row_norms_match_pairwise_summation() {
        for n in [1usize, 7, 8, 48, 127, 128, 129, 384, 1000] {
            let v: Vec<f64> = (0..n).map(|i| ((i * 37 % 101) as f64 - 50.3) * 1e-3).collect();
            let squares: Vec<f64> = v.iter().map(|x| x * x).collect();
            assert_eq!(pairwise_norm(&v), eqfind_core::linalg::pairwise_sum(&squares).sqrt(), "length {n}");
        }
    }

    #[test]
    fn grids_and_quantiles_match_expected_values() {
        assert_eq!(sample_positions(384, 48)[..4], [0, 8, 16, 24]);
        assert_eq!(sample_positions(384, 48)[47], 383);
        let ks = arange(0.5, 18., 0.65);
        assert_eq!(ks.len(), 27);
        assert!((ks[26] - 17.4).abs() < 1e-12);
        assert!((quantile(&[4., 1., 3., 2.], 0.05) - 1.15).abs() < 1e-15);
    }

    #[test]
    fn chebyshev_series_match_expected_values() {
        assert_eq!(chebder(&[1., 2., 3., 4.]), [14., 12., 24.]);
        let mut row = [0.; 4];
        chebvander(0.5, &mut row);
        assert_eq!(row, [1., 0.5, -0.5, -1.]);
        assert_eq!(chebval(0.5, &[1., 2., 3., 4.]), 1. + 1. - 1.5 - 4.);
    }
}
