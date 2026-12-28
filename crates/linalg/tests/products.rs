use eqfind_linalg::{Mat, dot, gemm_views, gram_lower};
use faer::{Accum, MatMut, MatRef};

fn lcg_matrix(rows: usize, cols: usize, seed: u64) -> Mat {
    let mut state = seed;
    Mat::from_fn(rows, cols, |_, _| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    })
}

fn naive_matmul(a: &Mat, b: &Mat) -> Mat {
    Mat::from_fn(a.rows(), b.cols(), |i, j| (0..a.cols()).map(|k| a[(i, k)] * b[(k, j)]).sum())
}

fn dev(got: &Mat, want: &Mat) -> f64 {
    assert_eq!(got.shape(), want.shape());
    let scale = want.as_slice().iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
    got.as_slice().iter().zip(want.as_slice()).fold(0., |m: f64, (g, w)| m.max((g - w).abs() / scale))
}

const SHAPES: [(usize, usize, usize); 12] =
    [(1, 1, 1), (2, 3, 4), (3, 4, 3), (4, 4, 4), (5, 7, 6), (48, 4, 4), (1, 40, 1), (40, 1, 40), (37, 36, 35), (64, 3, 50), (130, 20, 5), (9, 150, 11)];

#[test]
fn products_agree_with_the_triple_loop() {
    for (case, &(m, k, n)) in SHAPES.iter().enumerate() {
        let a = lcg_matrix(m, k, 100 + case as u64);
        let b = lcg_matrix(k, n, 200 + case as u64);
        let label = format!("{m}x{k} * {k}x{n}");
        assert!(dev(&a.matmul(&b), &naive_matmul(&a, &b)) < 1e-13, "matmul {label}");
        let c = lcg_matrix(m, n, 300 + case as u64);
        assert!(dev(&a.t_matmul(&c), &naive_matmul(&a.t(), &c)) < 1e-13, "t_matmul {label}");
        let g = a.gram();
        assert!(dev(&g, &naive_matmul(&a.t(), &a)) < 1e-13, "gram {label}");
        assert_eq!(g, g.t(), "gram {label} must be exactly symmetric");
        let v = lcg_matrix(k, 1, 400 + case as u64).into_vec();
        let av = Mat::from_vec(m, 1, a.matvec(&v));
        assert!(dev(&av, &naive_matmul(&a, &Mat::from_vec(k, 1, v))) < 1e-13, "matvec {label}");
        let w = lcg_matrix(m, 1, 500 + case as u64).into_vec();
        let atw = Mat::from_vec(k, 1, a.tmatvec(&w));
        assert!(dev(&atw, &naive_matmul(&a.t(), &Mat::from_vec(m, 1, w.clone()))) < 1e-13, "tmatvec {label}");
        assert_eq!(a.col_dots(&w), a.tmatvec(&w), "col_dots {label}");
    }
}

#[test]
fn view_products_respect_storage_order_and_surroundings() {
    for &(m, k, n) in &[(3, 4, 5), (40, 30, 35), (1, 60, 200), (150, 2, 90)] {
        let pad = |rows: usize, cols: usize, seed: u64| (lcg_matrix(rows + 4, cols + 2, seed), rows, cols);
        let (a, b, c) = (pad(m, k, 1), pad(k, n, 2), pad(m, n, 3));
        let inner = |(x, rows, cols): &(Mat, usize, usize)| Mat::from_fn(*rows, *cols, |i, j| x[(i + 2, j + 1)]);
        let plain = naive_matmul(&inner(&a), &inner(&b));
        for case in 0..16 {
            let stored = |x: &Mat, by_rows: bool| if by_rows { x.clone() } else { x.t() };
            fn view(x: &Mat, by_rows: bool) -> MatRef<'_, f64> {
                let whole = MatRef::from_row_major_slice(x.as_slice(), x.rows(), x.cols());
                let whole = if by_rows { whole } else { whole.transpose() };
                let (rows, cols) = (whole.nrows(), whole.ncols());
                whole.submatrix(2, 1, rows - 4, cols - 2)
            }
            let (rows_a, rows_b, rows_c, add) = (case & 1 > 0, case & 2 > 0, case & 4 > 0, case & 8 > 0);
            let (sa, sb, mut sc) = (stored(&a.0, rows_a), stored(&b.0, rows_b), stored(&c.0, rows_c));
            let (stride_rows, stride_cols) = sc.shape();
            let whole = MatMut::from_row_major_slice_mut(sc.as_mut_slice(), stride_rows, stride_cols);
            let whole = if rows_c { whole } else { whole.transpose_mut() };
            let accum = if add { Accum::Add } else { Accum::Replace };
            gemm_views(whole.submatrix_mut(2, 1, m, n), accum, view(&sa, rows_a), view(&sb, rows_b), -0.5);
            let got = if rows_c { sc } else { sc.t() };
            for i in 0..m + 4 {
                for j in 0..n + 2 {
                    let old = c.0[(i, j)];
                    let inside = (2..m + 2).contains(&i) && (1..n + 1).contains(&j);
                    let want = if inside { -0.5 * plain[(i - 2, j - 1)] + if add { old } else { 0. } } else { old };
                    assert!((got[(i, j)] - want).abs() <= if inside { 1e-12 } else { 0. }, "{m}x{k}x{n} case {case} at ({i}, {j})");
                }
            }
        }
        for by_rows in [false, true] {
            let x = inner(&b);
            let (stored, gram) = (if by_rows { x.clone() } else { x.t() }, naive_matmul(&x.t(), &x));
            let whole = MatRef::from_row_major_slice(stored.as_slice(), stored.rows(), stored.cols());
            for lower in [false, true] {
                let mut out = Mat::filled(n, n, 7.);
                let dst = MatMut::from_row_major_slice_mut(out.as_mut_slice(), n, n);
                gram_lower(if lower { dst } else { dst.transpose_mut() }, if by_rows { whole } else { whole.transpose() });
                let entry = |i: usize, j: usize| if lower { out[(i, j)] } else { out[(j, i)] };
                for i in 0..n {
                    assert!((0..=i).all(|j| (entry(i, j) - gram[(i, j)]).abs() <= 1e-12));
                    assert!((i + 1..n).all(|j| entry(i, j) == 7.));
                }
            }
        }
    }
}

#[test]
fn empty_operands_give_zero_matrices() {
    assert_eq!(Mat::zeros(0, 3).matmul(&Mat::zeros(3, 2)), Mat::zeros(0, 2));
    assert_eq!(Mat::zeros(3, 0).matmul(&Mat::zeros(0, 2)), Mat::zeros(3, 2));
    assert_eq!(Mat::zeros(3, 2).matmul(&Mat::zeros(2, 0)), Mat::zeros(3, 0));
    assert_eq!(Mat::zeros(0, 3).gram(), Mat::zeros(3, 3));
    assert_eq!(Mat::zeros(3, 0).gram(), Mat::zeros(0, 0));
    assert_eq!(Mat::zeros(0, 3).t_matmul(&Mat::zeros(0, 2)), Mat::zeros(3, 2));
    assert_eq!(Mat::zeros(0, 3).tmatvec(&[]), vec![0.; 3]);
    assert_eq!(Mat::zeros(3, 0).tmatvec(&[1., 2., 3.]), Vec::<f64>::new());
    assert_eq!(Mat::zeros(2, 0).matvec(&[]), vec![0., 0.]);
}

#[test]
fn dot_matches_the_plain_sum_at_every_length() {
    for len in (0..=40).chain([63, 64, 65, 512, 1000]) {
        let a = lcg_matrix(1, len, 7 + len as u64).into_vec();
        let b = lcg_matrix(1, len, 9000 + len as u64).into_vec();
        let want: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let scale: f64 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
        assert!((dot(&a, &b) - want).abs() <= 4. * f64::EPSILON * scale, "dot of length {len}");
    }
}

#[test]
fn exact_zeros_never_meet_non_finite_values() {
    for &(m, k, n) in &[(2, 2, 2), (3, 5, 2), (20, 10, 20), (64, 33, 40)] {
        let mut a = lcg_matrix(m, k, 1);
        let mut b = lcg_matrix(k, n, 2);
        let dead = k / 2;
        for i in 0..m {
            a[(i, dead)] = 0.;
        }
        let mut clean_b = b.clone();
        for j in 0..n {
            b[(dead, j)] = if j % 2 == 0 { f64::NAN } else { f64::INFINITY };
            clean_b[(dead, j)] = 0.;
        }
        let got = a.matmul(&b);
        assert!(got.is_finite(), "matmul {m}x{k}x{n} let a zero touch a NaN");
        assert!(dev(&got, &naive_matmul(&a, &clean_b)) < 1e-13, "matmul {m}x{k}x{n}");
        let got = a.t().t_matmul(&b);
        assert!(got.is_finite() && dev(&got, &naive_matmul(&a, &clean_b)) < 1e-13, "t_matmul {m}x{k}x{n}");
    }
    for rows in [3, 9, 64] {
        let mut a = lcg_matrix(rows, 5, 3);
        let mut w = lcg_matrix(rows, 1, 4).into_vec();
        a[(rows / 2, 1)] = f64::INFINITY;
        a[(rows / 2, 3)] = f64::NAN;
        w[rows / 2] = 0.;
        let got = a.tmatvec(&w);
        a.row_mut(rows / 2).fill(0.);
        let want = a.tmatvec(&w);
        assert!(got.iter().all(|v| v.is_finite()), "tmatvec with {rows} rows");
        for (g, x) in got.iter().zip(&want) {
            assert!((g - x).abs() <= 1e-13, "tmatvec with {rows} rows");
        }
    }
    let mut b = lcg_matrix(10, 20, 5);
    b[(3, 4)] = f64::NAN;
    assert!(lcg_matrix(20, 10, 6).matmul(&b).as_slice().iter().any(|v| v.is_nan()));
}
