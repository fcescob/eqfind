use eqfind_core::linalg;

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

const LANES: usize = 8;

#[derive(Clone, Copy)]
struct Sum([f64; LANES]);

impl Sum {
    const ZERO: Sum = Sum([0.; LANES]);

    #[inline(always)]
    fn add(&mut self, x: &[f64; LANES], y: &[f64; LANES]) {
        for l in 0..LANES {
            self.0[l] = fma(x[l], y[l], self.0[l]);
        }
    }

    #[inline(always)]
    fn total(self) -> f64 {
        let a = self.0;
        ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
    }
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let b = &b[..a.len()];
    let ((xs, x_tail), (ys, y_tail)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let (pairs, single) = (xs.as_chunks::<2>(), ys.as_chunks::<2>());
    let (mut s0, mut s1) = (Sum::ZERO, Sum::ZERO);
    for (x, y) in pairs.0.iter().zip(single.0) {
        s0.add(&x[0], &y[0]);
        s1.add(&x[1], &y[1]);
    }
    for (x, y) in pairs.1.iter().zip(single.1) {
        s0.add(x, y);
    }
    let mut tail = 0.;
    for (x, y) in x_tail.iter().zip(y_tail) {
        tail = fma(*x, *y, tail);
    }
    (s0.total() + s1.total()) + tail
}

#[inline]
pub(crate) fn dot4(q: [&[f64]; 4], v: &[f64]) -> [f64; 4] {
    let n = v.len();
    let (xs, x_tail) = v.as_chunks::<LANES>();
    let (a, a_tail) = q[0][..n].as_chunks::<LANES>();
    let (b, b_tail) = q[1][..n].as_chunks::<LANES>();
    let (c, c_tail) = q[2][..n].as_chunks::<LANES>();
    let (d, d_tail) = q[3][..n].as_chunks::<LANES>();
    let (mut s0, mut s1, mut s2, mut s3) = (Sum::ZERO, Sum::ZERO, Sum::ZERO, Sum::ZERO);
    for ((((x, a), b), c), d) in xs.iter().zip(a).zip(b).zip(c).zip(d) {
        s0.add(x, a);
        s1.add(x, b);
        s2.add(x, c);
        s3.add(x, d);
    }
    let mut out = [s0.total(), s1.total(), s2.total(), s3.total()];
    for ((((x, a), b), c), d) in x_tail.iter().zip(a_tail).zip(b_tail).zip(c_tail).zip(d_tail) {
        out[0] = fma(*x, *a, out[0]);
        out[1] = fma(*x, *b, out[1]);
        out[2] = fma(*x, *c, out[2]);
        out[3] = fma(*x, *d, out[3]);
    }
    out
}

#[inline]
pub(crate) fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y = fma(alpha, x, *y);
    }
}

#[inline]
pub(crate) fn axpy4(alpha: [f64; 4], x: [&[f64]; 4], y: &mut [f64]) {
    let n = y.len();
    let x = [&x[0][..n], &x[1][..n], &x[2][..n], &x[3][..n]];
    for (i, y) in y.iter_mut().enumerate() {
        *y = fma(alpha[3], x[3][i], fma(alpha[2], x[2][i], fma(alpha[1], x[1][i], fma(alpha[0], x[0][i], *y))));
    }
}

#[inline]
pub(crate) fn axpy_to4(alpha: [f64; 4], x: &[f64], y: [&mut [f64]; 4]) {
    let n = x.len();
    let [y0, y1, y2, y3] = y;
    let (y0, y1, y2, y3) = (&mut y0[..n], &mut y1[..n], &mut y2[..n], &mut y3[..n]);
    for i in 0..n {
        let x = x[i];
        y0[i] = fma(alpha[0], x, y0[i]);
        y1[i] = fma(alpha[1], x, y1[i]);
        y2[i] = fma(alpha[2], x, y2[i]);
        y3[i] = fma(alpha[3], x, y3[i]);
    }
}

#[inline]
pub(crate) fn norm(v: &[f64]) -> f64 {
    let s = dot(v, v);
    if s.is_finite() && s > 1e-280 { s.sqrt() } else { linalg::norm(v) }
}

pub(crate) fn dots(q: &[f64], v: &[f64], out: &mut [f64]) {
    let n = v.len();
    let (quads, singles) = out[..q.len() / n].as_chunks_mut::<4>();
    let mut columns = q.chunks_exact(n);
    for out in quads {
        let mut next = || columns.next().expect("four more vectors");
        *out = dot4([next(), next(), next(), next()], v);
    }
    for (out, column) in singles.iter_mut().zip(columns) {
        *out = dot(column, v);
    }
}

pub(crate) fn subtract(q: &[f64], c: &[f64], v: &mut [f64]) {
    let n = v.len();
    let (quads, singles) = c[..q.len() / n].as_chunks::<4>();
    let mut columns = q.chunks_exact(n);
    for c in quads {
        let mut next = || columns.next().expect("four more vectors");
        axpy4([-c[0], -c[1], -c[2], -c[3]], [next(), next(), next(), next()], v);
    }
    for (c, column) in singles.iter().zip(columns) {
        axpy(-c, column, v);
    }
}

pub(crate) fn project_out(q: &[f64], v: &mut [f64], coefficients: &mut [f64]) {
    dots(q, v, coefficients);
    subtract(q, coefficients, v);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize, seed: f64) -> Vec<f64> {
        (0..n).map(|i| ((i as f64 + 1.) * seed).sin()).collect()
    }

    #[test]
    fn fused_kernels_agree_with_plain_loops() {
        for n in [1, 3, 4, 7, 16, 21] {
            let v = wave(n, 0.37);
            let q: Vec<Vec<f64>> = (0..4).map(|k| wave(n, 0.11 * (k as f64 + 2.))).collect();
            let columns = [q[0].as_slice(), &q[1], &q[2], &q[3]];
            let plain = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let got = dot4(columns, &v);
            for k in 0..4 {
                assert!((got[k] - plain(&q[k], &v)).abs() < 1e-13);
                assert!((dot(&q[k], &v) - plain(&q[k], &v)).abs() < 1e-13);
            }
            let alpha = [0.5, -1.25, 2., 0.125];
            let mut y = v.clone();
            axpy4(alpha, columns, &mut y);
            for i in 0..n {
                let want = v[i] + (0..4).map(|k| alpha[k] * q[k][i]).sum::<f64>();
                assert!((y[i] - want).abs() < 1e-13);
            }
            let mut targets = q.clone();
            let [a, b, c, d] = &mut targets[..] else { unreachable!() };
            axpy_to4(alpha, &v, [a, b, c, d]);
            for k in 0..4 {
                for i in 0..n {
                    assert!((targets[k][i] - (q[k][i] + alpha[k] * v[i])).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn projection_removes_the_span() {
        let n = 12;
        let mut q = vec![0.; 5 * n];
        for k in 0..5 {
            q[k * n + 2 * k] = 0.6;
            q[k * n + 2 * k + 1] = 0.8;
        }
        let mut v = wave(n, 0.9);
        let original = v.clone();
        let mut coefficients = vec![0.; 5];
        project_out(&q, &mut v, &mut coefficients);
        for k in 0..5 {
            assert!(dot(&q[k * n..(k + 1) * n], &v).abs() < 1e-14);
            assert!((coefficients[k] - dot(&q[k * n..(k + 1) * n], &original)).abs() < 1e-14);
        }
        assert_eq!(v[10], original[10]);
    }
}
