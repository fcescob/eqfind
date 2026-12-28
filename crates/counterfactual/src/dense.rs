use eqfind_core::Mat;
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::LltParams;
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Accum, MatMut, MatRef, Par, Spec};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn factor_panel(u: &mut [f64], stride: usize, start: usize, end: usize) -> Option<()> {
    // Finish four pivot rows together, then stream the trailing triangle once.
    // Preserve the pivot order and the single rounding of each rank-one update.
    for k in (start..end).step_by(4) {
        let next = (k + 4).min(end);
        for p in k..next {
            let (done, rest) = u.split_at_mut((p + 1) * stride);
            let row = &mut done[p * stride + p..p * stride + end];
            let diag = row[0];
            if !(diag > 0. && diag.is_finite()) {
                return None;
            }
            let inv = diag.sqrt().recip();
            row.iter_mut().for_each(|v| *v *= inv);
            for (i, dst) in (p + 1..next).zip(rest.chunks_exact_mut(stride)) {
                let tail = &row[i - p..];
                let scale = -tail[0];
                for (v, &a) in dst[i..end].iter_mut().zip(tail) {
                    *v = scale.mul_add(a, *v);
                }
            }
        }
        if next == end {
            break;
        }
        let (done, rest) = u.split_at_mut(next * stride);
        let panel = [k, k + 1, k + 2, k + 3].map(|p| &done[p * stride + next..p * stride + end]);
        for (i, dst) in rest.chunks_exact_mut(stride).take(end - next).enumerate() {
            let out = &mut dst[next + i..end];
            let [a, b, c, d] = panel.map(|row| &row[i..i + out.len()]);
            let (sa, sb, sc, sd) = (-a[0], -b[0], -c[0], -d[0]);
            for j in 0..out.len() {
                out[j] = sd.mul_add(d[j], sc.mul_add(c[j], sb.mul_add(b[j], sa.mul_add(a[j], out[j]))));
            }
        }
    }
    Some(())
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn factor_block(u: &mut [f64], stride: usize, start: usize, end: usize, params: &LltParams) -> Option<()> {
    use faer::linalg::matmul::triangular::{self, BlockStructure};

    let n = end - start;
    if n <= params.recursion_threshold {
        return factor_panel(u, stride, start, end);
    }
    let split = (n.next_power_of_two() / 2).min(params.block_size);
    let mid = start + split;
    factor_block(u, stride, start, mid, params)?;
    let sub = MatMut::from_column_major_slice_mut(u, stride, stride).submatrix_mut(start, start, n, n);
    let (a, spare, mut b, mut c) = sub.split_at_mut(split, split);
    solve_lower_triangular_in_place(a.as_ref(), b.as_mut().transpose_mut(), Par::Seq);

    // faer halves triangular products down to 16-wide tiles. Its tiny GEMMs
    // (up to 4096 terms) are unfused, so keep that path if any tile needs it.
    let tail = n - split;
    let leaf = tail / tail.div_ceil(16).next_power_of_two();
    if eqfind_core::linalg::SYSTEM_BLAS && leaf * leaf * split > 4096 {
        // A separate product keeps the rounding before subtraction. Use the
        // unused upper triangle as workspace; only its diagonal overlaps.
        let mut diag = spare.row_mut(0);
        for i in 0..tail {
            diag[i] = c[(i, i)];
        }
        eqfind_core::linalg::gram_lower(c.as_mut().transpose_mut(), b.as_ref().transpose());
        for i in 0..tail {
            c[(i, i)] = diag[i] - c[(i, i)];
            for j in i + 1..tail {
                c[(j, i)] -= c[(i, j)];
            }
        }
    } else {
        let rect = BlockStructure::Rectangular;
        triangular::matmul(c, BlockStructure::TriangularLower, Accum::Add, b.as_ref(), rect, b.as_ref().transpose(), rect, -1., Par::Seq);
    }
    factor_block(u, stride, mid, end, params)
}

#[derive(Clone)]
pub(crate) struct Factor {
    u: Mat,
}

impl Factor {
    pub(crate) fn new(mut u: Mat) -> Option<Factor> {
        let n = u.rows();
        debug_assert_eq!(n, u.cols());
        if n > 0 {
            let params = Spec::<LltParams, f64>::default();
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            factor_block(u.as_mut_slice(), n, 0, n, &params)?;
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            {
                let mut buffer = MemBuffer::new(cholesky_in_place_scratch::<f64>(n, Par::Seq, params));
                let view = MatMut::from_column_major_slice_mut(u.as_mut_slice(), n, n);
                cholesky_in_place(view, Default::default(), Par::Seq, MemStack::new(&mut buffer), params).ok()?;
            }
        }
        Some(Factor { u })
    }

    fn lower(&self) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(self.u.as_slice(), self.u.rows(), self.u.cols())
    }

    pub(crate) fn solve(&self, x: &mut [f64]) {
        let n = self.u.rows();
        debug_assert_eq!(x.len(), n);
        let lower = self.lower();
        solve_lower_triangular_in_place(lower, MatMut::from_column_major_slice_mut(x, n, 1), Par::Seq);
        solve_upper_triangular_in_place(lower.transpose(), MatMut::from_column_major_slice_mut(x, n, 1), Par::Seq);
    }

    pub(crate) fn solve_rows(&self, b: &mut [f64], cols: usize) {
        let n = self.u.rows();
        debug_assert_eq!(b.len(), n * cols);
        if cols > 0 {
            let lower = self.lower();
            solve_lower_triangular_in_place(lower, MatMut::from_row_major_slice_mut(b, n, cols), Par::Seq);
            solve_upper_triangular_in_place(lower.transpose(), MatMut::from_row_major_slice_mut(b, n, cols), Par::Seq);
        }
    }

    pub(crate) fn forward_rows(&self, b: &mut [f64], cols: usize) {
        let n = self.u.rows();
        debug_assert_eq!(b.len(), n * cols);
        if cols > 0 {
            solve_lower_triangular_in_place(self.lower(), MatMut::from_row_major_slice_mut(b, n, cols), Par::Seq);
        }
    }
}

fn product(dst: MatMut<'_, f64>, lhs: MatRef<'_, f64>, rhs: MatRef<'_, f64>) {
    // The NEON and system kernels accumulate these panels in the same FMA order.
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
        eqfind_core::linalg::gemm_views(dst, Accum::Replace, lhs, rhs, 1.);
    } else {
        faer::linalg::matmul::matmul(dst, Accum::Replace, lhs, rhs, 1., Par::Seq);
    }
}

pub(crate) fn rows_product(a: &Mat, b: &Mat) -> Mat {
    let (ra, n) = a.shape();
    let rb = b.rows();
    debug_assert_eq!(n, b.cols());
    let mut out = Mat::zeros(ra, rb);
    if ra > 0 && rb > 0 && n > 0 {
        product(
            MatMut::from_row_major_slice_mut(out.as_mut_slice(), ra, rb),
            MatRef::from_row_major_slice(a.as_slice(), ra, n),
            MatRef::from_row_major_slice(b.as_slice(), rb, n).transpose(),
        );
    }
    out
}

pub(crate) fn columns_product(x: &Mat, split: usize, out: &mut Mat) {
    let (n, t) = x.shape();
    debug_assert_eq!(out.shape(), (t, t));
    if n == 0 || split == 0 || split == t {
        return;
    }
    let view = MatRef::from_row_major_slice(x.as_slice(), n, t);
    product(
        MatMut::from_row_major_slice_mut(out.as_mut_slice(), t, t).submatrix_mut(0, split, split, t - split),
        view.subcols(0, split).transpose(),
        view.subcols(split, t - split),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn profile_factors_match_backend_across_panel_boundary() {
        let params = Spec::<LltParams, f64>::default();
        let limit = params.recursion_threshold;
        for n in [6, 36, limit, limit + 1, limit + 33, 100, 2 * limit, 2 * limit + 1, 400] {
            let x = Mat::from_fn(n + 11, n, |i, j| ((3 * i + 17 * j + i * j) as f64).sin());
            let mut gram = x.gram();
            for i in 0..n {
                gram[(i, i)] += 0.01;
            }
            let got = Factor::new(gram.clone()).unwrap();
            let mut expected = gram.into_vec();
            let mut buffer = MemBuffer::new(cholesky_in_place_scratch::<f64>(n, Par::Seq, params));
            let view = MatMut::from_column_major_slice_mut(&mut expected, n, n);
            cholesky_in_place(view, Default::default(), Par::Seq, MemStack::new(&mut buffer), params).unwrap();
            for i in 0..n {
                let row = i * n + i..(i + 1) * n;
                assert_eq!(got.u.row(i)[i..], expected[row]);
            }
        }
    }

    #[test]
    fn products_match_the_plain_ones() {
        let a = Mat::from_fn(3, 6, |i, j| (i as f64 + 1.) * (j as f64 - 2.5));
        let b = Mat::from_fn(4, 6, |i, j| ((i + 2 * j) % 5) as f64 - 1.);
        assert_eq!(rows_product(&a, &b), a.matmul(&b.t()));
        let x = Mat::from_fn(6, 5, |i, j| ((2 * i + 3 * j) % 7) as f64 - 3.);
        let mut out = Mat::zeros(5, 5);
        columns_product(&x, 2, &mut out);
        let full = x.t().matmul(&x);
        for i in 0..5 {
            for j in 0..5 {
                let want = if i < 2 && j >= 2 { full[(i, j)] } else { 0. };
                assert_eq!(out[(i, j)], want);
            }
        }
    }

    fn gram() -> Mat {
        let a = Mat::from_fn(7, 5, |i, j| (((3 * i + 5 * j) % 7) as f64 - 3.) / 2.);
        let mut g = a.gram();
        for i in 0..5 {
            g[(i, i)] += 1.;
        }
        g
    }

    #[test]
    fn solves_the_normal_equations() {
        let g = gram();
        let factor = Factor::new(g.clone()).expect("positive definite");
        let b = [1., -2., 0.5, 3., -1.];
        let mut x = b;
        factor.solve(&mut x);
        for (r, want) in g.matvec(&x).iter().zip(&b) {
            assert!((r - want).abs() < 1e-12, "{r} vs {want}");
        }
    }

    #[test]
    fn solves_several_right_hand_sides() {
        let g = gram();
        let factor = Factor::new(g.clone()).expect("positive definite");
        let b = Mat::from_fn(5, 3, |i, j| (i as f64 - 1.5) * (j as f64 + 0.5) + if i == j { 2. } else { 0. });
        let mut x = b.clone();
        factor.solve_rows(x.as_mut_slice(), 3);
        let back = g.matmul(&x);
        for (r, want) in back.as_slice().iter().zip(b.as_slice()) {
            assert!((r - want).abs() < 1e-12, "{r} vs {want}");
        }
    }

    #[test]
    fn forward_solve_gives_the_quadratic_form() {
        let g = gram();
        let factor = Factor::new(g.clone()).expect("positive definite");
        let b = Mat::from_fn(5, 3, |i, j| (i as f64 - 2.) * (j as f64 + 1.) + if i == j { 1. } else { 0. });
        let mut y = b.clone();
        factor.forward_rows(y.as_mut_slice(), 3);
        let form = y.gram();
        for j in 0..3 {
            let mut x = b.col(j);
            factor.solve(&mut x);
            for k in 0..3 {
                let want: f64 = b.col(k).iter().zip(&x).map(|(u, v)| u * v).sum();
                assert!((form[(k, j)] - want).abs() < 1e-11, "{} vs {want}", form[(k, j)]);
            }
        }
    }

    #[test]
    fn rejects_an_indefinite_matrix() {
        let mut g = gram();
        g[(2, 2)] = -1.;
        assert!(Factor::new(g).is_none());
        let mut g = gram();
        g[(0, 0)] = f64::NAN;
        assert!(Factor::new(g).is_none());
    }
}
