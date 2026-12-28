use eqfind_core::Mat;
use eqfind_core::linalg::{LinAlgError, SYSTEM_BLAS, Svd, cho_factor, dot, pairwise_sum, svd, svd_full, svdvals};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tensor3 {
    dims: [usize; 3],
    data: Vec<f64>,
}

impl Tensor3 {
    pub(crate) fn zeros(d0: usize, d1: usize, d2: usize) -> Tensor3 {
        Tensor3 { dims: [d0, d1, d2], data: vec![0.; d0 * d1 * d2] }
    }

    pub(crate) fn dims(&self) -> [usize; 3] {
        self.dims
    }

    pub(crate) fn len(&self) -> usize {
        self.dims[0]
    }

    #[inline]
    pub(crate) fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.data[(i * self.dims[1] + j) * self.dims[2] + k]
    }

    #[inline]
    pub(crate) fn at_mut(&mut self, i: usize, j: usize, k: usize) -> &mut f64 {
        &mut self.data[(i * self.dims[1] + j) * self.dims[2] + k]
    }

    #[inline]
    pub(crate) fn fibre(&self, i: usize, j: usize) -> &[f64] {
        let start = (i * self.dims[1] + j) * self.dims[2];
        &self.data[start..start + self.dims[2]]
    }

    #[inline]
    pub(crate) fn fibre_mut(&mut self, i: usize, j: usize) -> &mut [f64] {
        let start = (i * self.dims[1] + j) * self.dims[2];
        &mut self.data[start..start + self.dims[2]]
    }

    pub(crate) fn slab(&self, i: usize) -> Mat {
        let size = self.dims[1] * self.dims[2];
        Mat::from_vec(self.dims[1], self.dims[2], self.data[i * size..(i + 1) * size].to_vec())
    }
}

pub(crate) fn frexp(x: f64) -> (f64, i32) {
    if x == 0. || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let (m, e) = frexp(x * f64::from_bits(0x4350_0000_0000_0000));
        return (m, e - 54);
    }
    (f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52)), biased - 1022)
}

pub(crate) fn ldexp(x: f64, e: i64) -> f64 {
    if x == 0. || !x.is_finite() {
        return x;
    }
    let mut x = x;
    let mut e = e.clamp(-4400, 4400);
    while e > 1000 {
        x *= f64::from_bits(((1000 + 1023) as u64) << 52);
        e -= 1000;
    }
    while e < -1000 {
        x *= f64::from_bits(((1023 - 1000) as u64) << 52);
        e += 1000;
    }
    x * f64::from_bits(((e + 1023) as u64) << 52)
}

pub(crate) fn triu_indices(m: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut a, mut b) = (Vec::with_capacity(m * (m + 1) / 2), Vec::with_capacity(m * (m + 1) / 2));
    for i in 0..m {
        for j in i..m {
            a.push(i);
            b.push(j);
        }
    }
    (a, b)
}

pub(crate) fn comb(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut value: u128 = 1;
    for i in 0..k {
        value = value * (n - i) as u128 / (i as u128 + 1);
        if value > usize::MAX as u128 {
            return usize::MAX;
        }
    }
    value as usize
}

pub(crate) fn max_nan(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        best = best.max(v);
    }
    best
}

pub(crate) fn min_nan(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut best = f64::INFINITY;
    for v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        best = best.min(v);
    }
    best
}

pub(crate) fn greater(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

pub(crate) fn greater_seq(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = values.into_iter();
    let mut best = it.next().expect("max() of an empty sequence");
    for v in it {
        if v > best {
            best = v;
        }
    }
    best
}

pub(crate) fn col_means(a: &Mat) -> Vec<f64> {
    let mut out = vec![0.; a.cols()];
    for r in a.row_iter() {
        for (o, &x) in out.iter_mut().zip(r) {
            *o += x;
        }
    }
    let n = a.rows() as f64;
    out.iter_mut().for_each(|x| *x /= n);
    out
}

pub(crate) fn col_max_abs(a: &Mat) -> Vec<f64> {
    let mut out = vec![0f64; a.cols()];
    for r in a.row_iter() {
        for (o, &x) in out.iter_mut().zip(r) {
            if x.is_nan() || o.is_nan() {
                *o = f64::NAN;
            } else if x.abs() > *o {
                *o = x.abs();
            }
        }
    }
    out
}

pub(crate) fn col_ptp(a: &Mat) -> Vec<f64> {
    let (mut lo, mut hi) = (vec![f64::INFINITY; a.cols()], vec![f64::NEG_INFINITY; a.cols()]);
    let mut nan = vec![false; a.cols()];
    for r in a.row_iter() {
        for (j, &x) in r.iter().enumerate() {
            nan[j] |= x.is_nan();
            lo[j] = lo[j].min(x);
            hi[j] = hi[j].max(x);
        }
    }
    (0..a.cols()).map(|j| if nan[j] { f64::NAN } else { hi[j] - lo[j] }).collect()
}

pub(crate) fn frobenius(a: &Mat) -> f64 {
    dot(a.as_slice(), a.as_slice()).sqrt()
}

pub(crate) fn spectral_norm(a: &Mat) -> Result<f64, LinAlgError> {
    if a.rows() == 0 || a.cols() == 0 {
        return Ok(0.);
    }
    Ok(svdvals(a)?[0])
}

pub(crate) fn row_square_sums(a: &Mat) -> Vec<f64> {
    let mut scratch = vec![0.; a.cols()];
    a.row_iter()
        .map(|r| {
            scratch.iter_mut().zip(r).for_each(|(s, &x)| *s = x * x);
            pairwise_sum(&scratch)
        })
        .collect()
}

pub(crate) fn sub_mat(a: &Mat, b: &Mat) -> Mat {
    debug_assert_eq!(a.shape(), b.shape());
    Mat::from_vec(a.rows(), a.cols(), a.as_slice().iter().zip(b.as_slice()).map(|(x, y)| x - y).collect())
}

pub(crate) fn project_out(a: &Mat, q: &Mat) -> Mat {
    if q.cols() == 0 || a.cols() == 0 {
        return a.clone();
    }
    sub_mat(a, &q.matmul(&q.t_matmul(a)))
}

pub(crate) fn project_out_vec(v: &[f64], q: &Mat) -> Vec<f64> {
    if q.cols() == 0 {
        return v.to_vec();
    }
    let c = q.tmatvec(v);
    let fitted = q.matvec(&c);
    v.iter().zip(&fitted).map(|(a, b)| a - b).collect()
}

pub(crate) fn svd_frame(a: &Mat) -> Option<Svd> {
    if a.rows() < a.cols() { svd_full(a).ok() } else { svd(a).ok() }
}

pub(crate) fn col_range(a: &Mat, start: usize, end: usize) -> Mat {
    let mut data = Vec::with_capacity(a.rows() * (end - start));
    for r in a.row_iter() {
        data.extend_from_slice(&r[start..end]);
    }
    Mat::from_vec(a.rows(), end - start, data)
}

pub(crate) fn submatrix(a: &Mat, rows: &[usize], cols: &[usize]) -> Mat {
    let mut data = Vec::with_capacity(rows.len() * cols.len());
    for &i in rows {
        let r = a.row(i);
        data.extend(cols.iter().map(|&j| r[j]));
    }
    Mat::from_vec(rows.len(), cols.len(), data)
}

#[inline]
fn less(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

fn heapsort(v: &[f64], tosort: &mut [usize]) {
    let n = tosort.len();
    let get = |a: &[usize], i: usize| a[i - 1];
    let mut l = n >> 1;
    while l > 0 {
        let tmp = get(tosort, l);
        let (mut i, mut j) = (l, l << 1);
        while j <= n {
            if j < n && less(v[get(tosort, j)], v[get(tosort, j + 1)]) {
                j += 1;
            }
            if less(v[tmp], v[get(tosort, j)]) {
                tosort[i - 1] = get(tosort, j);
                i = j;
                j += j;
            } else {
                break;
            }
        }
        tosort[i - 1] = tmp;
        l -= 1;
    }
    let mut n = n;
    while n > 1 {
        let tmp = get(tosort, n);
        tosort[n - 1] = get(tosort, 1);
        n -= 1;
        let (mut i, mut j) = (1, 2);
        while j <= n {
            if j < n && less(v[get(tosort, j)], v[get(tosort, j + 1)]) {
                j += 1;
            }
            if less(v[tmp], v[get(tosort, j)]) {
                tosort[i - 1] = get(tosort, j);
                i = j;
                j += j;
            } else {
                break;
            }
        }
        tosort[i - 1] = tmp;
    }
}

pub(crate) fn argsort_quick(v: &[f64]) -> Vec<usize> {
    const SMALL: isize = 16;
    let num = v.len();
    let mut t: Vec<usize> = (0..num).collect();
    if num < 2 {
        return t;
    }
    let mut stack: Vec<(isize, isize, i32)> = Vec::new();
    let (mut pl, mut pr) = (0isize, num as isize - 1);
    let mut depth = (usize::BITS - 1 - num.leading_zeros()) as i32 * 2;
    loop {
        if depth < 0 {
            heapsort(v, &mut t[pl as usize..=pr as usize]);
        } else {
            while pr - pl > SMALL {
                let pm = pl + ((pr - pl) >> 1);
                if less(v[t[pm as usize]], v[t[pl as usize]]) {
                    t.swap(pm as usize, pl as usize);
                }
                if less(v[t[pr as usize]], v[t[pm as usize]]) {
                    t.swap(pr as usize, pm as usize);
                }
                if less(v[t[pm as usize]], v[t[pl as usize]]) {
                    t.swap(pm as usize, pl as usize);
                }
                let vp = v[t[pm as usize]];
                let (mut pi, mut pj) = (pl, pr - 1);
                t.swap(pm as usize, pj as usize);
                loop {
                    loop {
                        pi += 1;
                        if !less(v[t[pi as usize]], vp) {
                            break;
                        }
                    }
                    loop {
                        pj -= 1;
                        if !less(vp, v[t[pj as usize]]) {
                            break;
                        }
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi as usize, pj as usize);
                }
                t.swap(pi as usize, (pr - 1) as usize);
                depth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, depth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, depth));
                    pl = pi + 1;
                }
            }
            let mut pi = pl + 1;
            while pi <= pr {
                let vi = t[pi as usize];
                let vp = v[vi];
                let mut pj = pi;
                while pj > pl && less(vp, v[t[(pj - 1) as usize]]) {
                    t[pj as usize] = t[(pj - 1) as usize];
                    pj -= 1;
                }
                t[pj as usize] = vi;
                pi += 1;
            }
        }
        match stack.pop() {
            Some((l, r, d)) => {
                pl = l;
                pr = r;
                depth = d;
            }
            None => return t,
        }
    }
}

pub(crate) fn argsort_descending(v: &[f64]) -> Vec<usize> {
    argsort_quick(&v.iter().map(|x| -x).collect::<Vec<_>>())
}

pub(crate) fn positive_prefix(g: &mut [f64], n: usize) -> usize {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::cholesky::llt::factor::{LltError, LltParams, cholesky_in_place, cholesky_in_place_scratch};
    debug_assert_eq!(g.len(), n * n);
    if n == 0 {
        return 0;
    }
    let params = faer::Spec::<LltParams, f64>::default();
    let mut buffer = MemBuffer::new(cholesky_in_place_scratch::<f64>(n, faer::Par::Seq, params));
    let outcome = cholesky_in_place(faer::MatMut::from_column_major_slice_mut(g, n, n), Default::default(), faer::Par::Seq, MemStack::new(&mut buffer), params);
    match outcome {
        Ok(_) => n,
        Err(LltError::NonPositivePivot { index }) => index,
    }
}

pub(crate) fn positive_definite(mut g: Mat) -> bool {
    let n = g.rows();
    if SYSTEM_BLAS { cho_factor(&g, false).is_ok() } else { positive_prefix(g.as_mut_slice(), n) == n }
}

pub(crate) fn triangular_inverse(r: &Mat) -> Option<Mat> {
    let n = r.rows();
    if (0..n).any(|i| r[(i, i)] == 0. || !r[(i, i)].is_finite()) {
        return None;
    }
    let mut inverse = Mat::zeros(n, n);
    faer::linalg::triangular_inverse::invert_lower_triangular(
        faer::MatMut::from_column_major_slice_mut(inverse.as_mut_slice(), n, n),
        faer::MatRef::from_column_major_slice(r.as_slice(), n, n),
        faer::Par::Seq,
    );
    Some(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_exponents_round_trip() {
        for &x in &[1., 0.75, -3.5, 1e-310, 5e300, f64::MIN_POSITIVE, 123456.789] {
            let (m, e) = frexp(x);
            assert!((0.5..1.).contains(&m.abs()), "{x}: {m}");
            assert_eq!(ldexp(m, e as i64), x);
        }
        assert_eq!(frexp(0.), (0., 0));
        assert_eq!(ldexp(1., 2000), f64::INFINITY);
        assert_eq!(ldexp(1., -2000), 0.);
        assert_eq!(ldexp(3., -1), 1.5);
    }

    #[test]
    fn binomials_and_triangles() {
        assert_eq!(comb(6, 2), 15);
        assert_eq!(comb(45, 15), 344_867_425_584);
        assert_eq!(comb(3, 5), 0);
        assert_eq!(triu_indices(3), (vec![0, 0, 0, 1, 1, 2], vec![0, 1, 2, 1, 2, 2]));
    }

    #[test]
    fn triangular_inverse_inverts_every_leading_block() {
        let r = Mat::from_rows(&[[2., 1., -3., 0.5], [0., 4., 1., 2.], [0., 0., -0.5, 1.], [0., 0., 0., 8.]]);
        let inverse = triangular_inverse(&r).unwrap();
        for size in 1..=4 {
            for i in 0..size {
                for j in 0..size {
                    let entry: f64 = (0..size).map(|k| r[(i, k)] * inverse[(k, j)]).sum();
                    assert!((entry - f64::from(i == j)).abs() < 1e-14, "block {size} at ({i}, {j}): {entry}");
                }
            }
        }
        assert!(triangular_inverse(&Mat::from_rows(&[[1., 2.], [0., 0.]])).is_none());
    }

    #[test]
    fn positive_prefix_stops_at_the_first_dependent_column() {
        let a = Mat::from_rows(&[[1., 0., 1.], [0., 1., 1.], [1., 1., 2.], [2., -1., 1.]]);
        let mut g = a.gram().into_vec();
        g.iter_mut().step_by(4).for_each(|d| *d -= 1e-9);
        assert_eq!(positive_prefix(&mut g, 3), 2);
        let b = Mat::from_rows(&[[1., 0., 0.], [0., 1., 0.], [1., 1., 1.], [2., -1., 0.5]]);
        let mut g = b.gram().into_vec();
        assert_eq!(positive_prefix(&mut g, 3), 3);
        assert_eq!(positive_prefix(&mut [f64::NAN], 1), 0);
    }

    #[test]
    fn argsort_quick_orders_values() {
        let keys: Vec<f64> = (0..40).map(|i| ((i * 7) % 5) as f64).collect();
        let order = argsort_quick(&keys);
        let mut sorted: Vec<f64> = order.iter().map(|&i| keys[i]).collect();
        assert!(sorted.windows(2).all(|w| w[0] <= w[1]));
        sorted.dedup();
        assert_eq!(sorted, [0., 1., 2., 3., 4.]);
        assert_eq!(order.len(), 40);
    }

    #[test]
    fn nan_handling_differs_between_max_variants() {
        assert!(max_nan([1., f64::NAN, 3.]).is_nan());
        assert_eq!(greater_seq([1., f64::NAN, 3.]), 3.);
        assert!(greater(f64::NAN, 2.).is_nan());
        assert_eq!(greater(2., f64::NAN), 2.);
    }
}
