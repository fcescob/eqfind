use eqfind_core::Mat;
use eqfind_core::linalg::{LinAlgError, axpy, dot, gemm_views, gram_lower, svd};
use faer::{Accum, MatMut, MatRef};

const BLOCKED: usize = 4096;

pub(crate) fn product(a: &Mat, b: &Mat, out: &mut Mat) {
    let (n, k, m) = (a.rows(), a.cols(), b.cols());
    debug_assert!(b.rows() == k && out.shape() == (n, m));
    if n * k * m >= BLOCKED {
        gemm_views(
            MatMut::from_column_major_slice_mut(out.as_mut_slice(), m, n),
            Accum::Replace,
            MatRef::from_column_major_slice(b.as_slice(), m, k),
            MatRef::from_column_major_slice(a.as_slice(), k, n),
            1.,
        );
        return;
    }
    out.as_mut_slice().fill(0.);
    for (ra, ro) in a.as_slice().chunks_exact(k).zip(out.as_mut_slice().chunks_exact_mut(m)) {
        for (&x, rb) in ra.iter().zip(b.as_slice().chunks_exact(m)) {
            axpy(x, rb, ro);
        }
    }
}

pub(crate) fn transposed_product(a: &Mat, b: &Mat, out: &mut Mat) {
    let (n, k, m) = (a.rows(), a.cols(), b.cols());
    debug_assert!(b.rows() == n && out.shape() == (k, m));
    if n * k * m >= BLOCKED {
        gemm_views(
            MatMut::from_column_major_slice_mut(out.as_mut_slice(), m, k),
            Accum::Replace,
            MatRef::from_column_major_slice(b.as_slice(), m, n),
            MatRef::from_column_major_slice(a.as_slice(), k, n).transpose(),
            1.,
        );
        return;
    }
    out.as_mut_slice().fill(0.);
    for (ra, rb) in a.as_slice().chunks_exact(k).zip(b.as_slice().chunks_exact(m)) {
        for (&x, ro) in ra.iter().zip(out.as_mut_slice().chunks_exact_mut(m)) {
            axpy(x, rb, ro);
        }
    }
}

pub(crate) fn gram(b: &Mat, out: &mut [f64]) {
    let (n, m) = b.shape();
    debug_assert_eq!(out.len(), m * m);
    if n * m * m >= 2 * BLOCKED {
        gram_lower(MatMut::from_column_major_slice_mut(out, m, m), MatRef::from_row_major_slice(b.as_slice(), n, m));
        for i in 1..m {
            for j in 0..i {
                out[i * m + j] = out[j * m + i];
            }
        }
        return;
    }
    out.fill(0.);
    for row in b.as_slice().chunks_exact(m.max(1)) {
        for (i, &x) in row.iter().enumerate() {
            axpy(x, &row[..=i], &mut out[i * m..i * m + i + 1]);
        }
    }
    for i in 1..m {
        for j in 0..i {
            out[j * m + i] = out[i * m + j];
        }
    }
}

pub(crate) fn least_eigenvalue(a: &mut [f64], m: usize, diagonal: &mut [f64], off: &mut [f64]) -> f64 {
    debug_assert!(m >= 1 && a.len() == m * m && diagonal.len() >= m && off.len() >= m);
    for k in (1..m).rev() {
        let (above, row) = a.split_at_mut(k * m);
        diagonal[k] = row[k];
        let (x, alpha) = row[..k].split_at_mut(k - 1);
        let alpha = &mut alpha[0];
        let below = dot(x, x).sqrt();
        if below == 0. {
            off[k] = *alpha;
            continue;
        }
        let beta = -alpha.hypot(below).copysign(*alpha);
        let tau = (beta - *alpha) / beta;
        let scale = 1. / (*alpha - beta);
        x.iter_mut().for_each(|v| *v *= scale);
        *alpha = 1.;
        off[k] = beta;
        let v = &row[..k];
        let p = &mut off[..k];
        p.fill(0.);
        for (i, r) in above.chunks_exact(m).enumerate() {
            let r = &r[..=i];
            p[i] += dot(&r[..i], &v[..i]) + r[i] * v[i];
            axpy(v[i], &r[..i], &mut p[..i]);
        }
        let half = 0.5 * tau * tau * dot(p, v);
        for (p, &v) in p.iter_mut().zip(v) {
            *p = tau * *p - half * v;
        }
        for (i, r) in above.chunks_exact_mut(m).enumerate() {
            let r = &mut r[..=i];
            axpy(-v[i], &p[..=i], r);
            axpy(-p[i], &v[..=i], r);
        }
    }
    diagonal[0] = a[0];
    off[0] = 0.;
    least_of_tridiagonal(&diagonal[..m], &off[..m])
}

fn least_of_tridiagonal(diagonal: &[f64], off: &[f64]) -> f64 {
    let m = diagonal.len();
    let mut low = f64::INFINITY;
    let mut size = 0f64;
    for k in 0..m {
        let radius = if k > 0 { off[k].abs() } else { 0. } + if k + 1 < m { off[k + 1].abs() } else { 0. };
        low = low.min(diagonal[k] - radius);
        size = size.max(diagonal[k].abs() + radius);
    }
    let mut high = diagonal.iter().copied().fold(f64::INFINITY, f64::min);
    if low >= high || !(low.is_finite() && high.is_finite()) {
        return high;
    }
    let tiny = f64::MIN_POSITIVE.max(size * size * f64::MIN_POSITIVE);
    let any_below = |x: f64| {
        let mut q = diagonal[0] - x;
        if q < 0. {
            return true;
        }
        for k in 1..m {
            let pivot = if q == 0. { tiny } else { q };
            q = diagonal[k] - x - off[k] * off[k] / pivot;
            if q < 0. {
                return true;
            }
        }
        false
    };
    let floor = size * f64::EPSILON * 0.125;
    while high - low > floor {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if any_below(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    0.5 * (low + high)
}

struct Householder {
    rows: usize,
    cols: usize,
    a: Vec<f64>,
    tau: Vec<f64>,
}

impl Householder {
    fn new(b: &[f64], cols: usize) -> Householder {
        let rows = b.len() / cols;
        debug_assert!(rows >= cols);
        let mut a = vec![0.; rows * cols];
        for (i, row) in b.chunks_exact(cols).enumerate() {
            for (j, &value) in row.iter().enumerate() {
                a[j * rows + i] = value;
            }
        }
        let mut tau = vec![0.; cols];
        for k in 0..cols {
            let (head, rest) = a.split_at_mut((k + 1) * rows);
            let (alpha, tail) = head[k * rows + k..].split_first_mut().expect("a tall matrix");
            let below = dot(tail, tail).sqrt();
            if below == 0. {
                continue;
            }
            let beta = -alpha.hypot(below).copysign(*alpha);
            tau[k] = (beta - *alpha) / beta;
            let scale = 1. / (*alpha - beta);
            tail.iter_mut().for_each(|v| *v *= scale);
            *alpha = beta;
            for column in rest.chunks_exact_mut(rows) {
                let (first, others) = column[k..].split_first_mut().expect("a tall matrix");
                let along = tau[k] * (*first + dot(tail, others));
                *first -= along;
                axpy(-along, tail, others);
            }
        }
        Householder { rows, cols, a, tau }
    }

    fn column(&self, k: usize) -> &[f64] {
        &self.a[k * self.rows..(k + 1) * self.rows]
    }

    fn reflect(&self, k: usize, x: &mut [f64]) {
        if self.tau[k] == 0. {
            return;
        }
        let tail = &self.column(k)[k + 1..];
        let (first, others) = x[k..].split_first_mut().expect("a vector of full length");
        let along = self.tau[k] * (*first + dot(tail, others));
        *first -= along;
        axpy(-along, tail, others);
    }

    fn apply_qt(&self, x: &mut [f64]) {
        for k in 0..self.cols {
            self.reflect(k, x);
        }
    }

    fn apply_q(&self, x: &mut [f64]) {
        for k in (0..self.cols).rev() {
            self.reflect(k, x);
        }
    }

    fn r_column(&self, k: usize) -> &[f64] {
        &self.column(k)[..=k]
    }

    fn r(&self) -> Mat {
        Mat::from_fn(self.cols, self.cols, |i, j| if i <= j { self.a[j * self.rows + i] } else { 0. })
    }

    fn solve_transposed(&self, y: &mut [f64]) {
        for k in 0..self.cols {
            let column = self.r_column(k);
            y[k] = (y[k] - dot(&column[..k], &y[..k])) / column[k];
        }
    }

    fn solve(&self, y: &mut [f64]) {
        for k in (0..self.cols).rev() {
            let column = self.r_column(k);
            y[k] /= column[k];
            let pivot = y[k];
            axpy(-pivot, &column[..k], &mut y[..k]);
        }
    }

    fn least_triplet(&self) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let m = self.cols;
        if (0..m).any(|k| self.r_column(k)[k] == 0.) {
            return None;
        }
        let size = (0..m).map(|k| dot(self.r_column(k), self.r_column(k))).sum::<f64>().sqrt();
        let mut y = vec![0.; m];
        for k in 0..m {
            let column = self.r_column(k);
            let partial = dot(&column[..k], &y[..k]);
            y[k] = (if partial > 0. { -1. } else { 1. } - partial) / column[k];
        }
        let normalize = |x: &mut [f64]| {
            let length = dot(x, x).sqrt();
            x.iter_mut().for_each(|v| *v /= length);
            length
        };
        normalize(&mut y);
        self.solve(&mut y);
        normalize(&mut y);
        let mut v = y;
        let mut u = vec![0.; m];
        let mut w = vec![0.; m];
        let mut previous = f64::INFINITY;
        for step in 0..48 {
            u.copy_from_slice(&v);
            self.solve_transposed(&mut u);
            let s = 1. / normalize(&mut u);
            w.copy_from_slice(&u);
            self.solve(&mut w);
            normalize(&mut w);
            if !(s.is_finite() && w.iter().all(|x| x.is_finite())) {
                return None;
            }
            let change = w.iter().zip(&v).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
            v.copy_from_slice(&w);
            let contraction = (change / previous).min(1.);
            let attainable = f64::EPSILON * (1. + size * contraction.sqrt() / s);
            if step > 0 && change <= 16. * attainable && (contraction >= 0.25 || change <= 2. * f64::EPSILON) {
                u.copy_from_slice(&v);
                self.solve_transposed(&mut u);
                let s = 1. / normalize(&mut u);
                return (s.is_finite() && u.iter().all(|x| x.is_finite())).then_some((s, u, v));
            }
            previous = change;
        }
        None
    }
}

pub(crate) struct Kernel {
    qr: Householder,
    pub least: f64,
    pub right: Vec<f64>,
    left: Vec<f64>,
}

impl Kernel {
    pub fn new(b: &Mat) -> Result<Kernel, LinAlgError> {
        if !b.is_finite() {
            return Err(LinAlgError::NotConverged);
        }
        let m = b.cols();
        let qr = Householder::new(b.as_slice(), m);
        let (least, left, right) = match qr.least_triplet() {
            Some(triplet) => triplet,
            None => {
                let factors = svd(&qr.r())?;
                (factors.s[m - 1], factors.u.col(m - 1), factors.vt.row(m - 1).to_vec())
            }
        };
        Ok(Kernel { qr, least, right, left })
    }

    pub fn last_left(&self) -> Vec<f64> {
        let mut u = vec![0.; self.qr.rows];
        u[..self.left.len()].copy_from_slice(&self.left);
        self.qr.apply_q(&mut u);
        u
    }

    pub fn remove_others(&self, x: &mut [f64]) {
        let m = self.left.len();
        self.qr.apply_qt(x);
        let along = dot(&self.left, &x[..m]);
        for (x, u) in x[..m].iter_mut().zip(&self.left) {
            *x = along * u;
        }
        self.qr.apply_q(x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::linalg::eigvalsh;
    use eqfind_npyrand::Generator;

    fn random(rng: &mut Generator, n: usize, m: usize) -> Mat {
        Mat::from_vec(n, m, rng.standard_normal_vec(n * m))
    }

    #[test]
    fn least_eigenvalue_agrees_with_the_full_decomposition() {
        let mut rng = Generator::new(7);
        for m in [1usize, 2, 3, 7, 20, 57] {
            for deficient in [false, true] {
                let rows = if deficient { m.saturating_sub(1).max(1) } else { 3 * m };
                let g = random(&mut rng, rows, m).gram();
                let expected = eigvalsh(&g).unwrap()[0];
                let mut a = g.as_slice().to_vec();
                let (mut d, mut e) = (vec![0.; m], vec![0.; m]);
                let got = least_eigenvalue(&mut a, m, &mut d, &mut e);
                let size = eigvalsh(&g).unwrap()[m - 1].abs();
                assert!((got - expected).abs() <= 64. * f64::EPSILON * size, "m={m} deficient={deficient}: {got} against {expected}");
            }
        }
    }

    #[test]
    fn products_agree_with_the_allocating_ones() {
        let mut rng = Generator::new(8);
        for (n, m) in [(5usize, 3usize), (40, 6), (359, 30)] {
            let a = random(&mut rng, n, m);
            let b = random(&mut rng, n, m);
            let square = random(&mut rng, m, m);
            let close = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(x, y)| (x - y).abs() <= 1e-12 * (1. + y.abs()));
            let mut out = Mat::zeros(m, m);
            transposed_product(&a, &b, &mut out);
            assert!(close(out.as_slice(), a.t_matmul(&b).as_slice()), "{n}x{m}: transposed product");
            let mut out = Mat::zeros(n, m);
            product(&a, &square, &mut out);
            assert!(close(out.as_slice(), a.matmul(&square).as_slice()), "{n}x{m}: product");
            let mut out = vec![0.; m * m];
            gram(&a, &mut out);
            assert!(close(&out, a.gram().as_slice()), "{n}x{m}: gram");
        }
    }

    #[test]
    fn kernel_agrees_with_the_singular_value_decomposition() {
        let mut rng = Generator::new(9);
        for (n, m) in [(12usize, 2usize), (60, 7), (359, 40)] {
            for least in [0.3, 1e-6, 1e-13, 0.9999] {
                let base = svd(&random(&mut rng, n, m)).unwrap();
                let spectrum: Vec<f64> = (0..m).map(|k| if k + 1 == m { least } else { (m - 1 - k) as f64 }).collect();
                let b = Mat::from_fn(n, m, |i, j| (0..m).map(|k| base.u[(i, k)] * spectrum[k] * base.vt[(k, j)]).sum());
                let kernel = Kernel::new(&b).unwrap();
                let size = spectrum[0];
                assert!((kernel.least - least).abs() <= 1e-13 * size, "{n}x{m} {least}: {}", kernel.least);
                let gap = spectrum[m - 2] - least;
                let floor = 1e-13 * size / gap;
                let sign = if dot(&kernel.right, base.vt.row(m - 1)) < 0. { -1. } else { 1. };
                for (x, y) in kernel.right.iter().zip(base.vt.row(m - 1)) {
                    assert!((x - sign * y).abs() <= floor, "{n}x{m} {least}: right {x} against {y}");
                }
                let left = kernel.last_left();
                for (i, x) in left.iter().enumerate() {
                    assert!((x - sign * base.u[(i, m - 1)]).abs() <= floor + 1e-13 * size / least, "{n}x{m} {least}: left");
                }
                let image = b.matvec(&kernel.right);
                for (x, y) in image.iter().zip(&left) {
                    assert!((x - kernel.least * y).abs() <= 1e-13 * size, "{n}x{m} {least}: b v = s u");
                }
                let x = rng.standard_normal_vec(n);
                let mut projected = x.clone();
                kernel.remove_others(&mut projected);
                let mut expected = x.clone();
                for k in 0..m - 1 {
                    let along: f64 = (0..n).map(|i| base.u[(i, k)] * x[i]).sum();
                    for i in 0..n {
                        expected[i] -= along * base.u[(i, k)];
                    }
                }
                for (a, b) in projected.iter().zip(&expected) {
                    assert!((a - b).abs() <= 1e-12 + floor, "{n}x{m} {least}: projector {a} against {b}");
                }
            }
        }
    }

    #[test]
    fn kernel_survives_exact_rank_deficiency_and_rejects_nan() {
        let mut b = Mat::from_fn(9, 3, |i, j| ((i + 1) * (j + 2)) as f64 + if j == 2 { (i * i) as f64 } else { 0. });
        for i in 0..9 {
            b[(i, 1)] = 2. * b[(i, 0)];
        }
        let kernel = Kernel::new(&b).unwrap();
        assert!(kernel.least.abs() < 1e-12);
        let image = b.matvec(&kernel.right);
        assert!(image.iter().all(|x| x.abs() < 1e-10));
        b[(4, 1)] = f64::NAN;
        assert!(Kernel::new(&b).is_err());
    }
}
