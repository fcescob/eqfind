use super::*;

fn sample(d: usize) -> Mat {
    let mut state = 0x499bc04_c1f27580b_u64;
    Mat::from_fn(160, d, |_, _| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64) * (4. / (1_u64 << 53) as f64) - 2.
    })
}

fn check(x: Mat, order: &[usize], f: impl Fn(&[f64]) -> f64) {
    let y: Vec<_> = x.row_iter().map(f).collect();
    let permuted = x.select_cols(order);
    for design in [&x, &permuted] {
        let e = propose(&design.slice_rows(0, 128), &y[..128]).unwrap();
        let pred = predict(&e, &Columns::new(design)).unwrap();
        assert!(allclose(&pred[128..], &y[128..], 1e-10, 1e-12), "{e}");
    }
}

#[test]
fn signed_shifted_reciprocal_on_a_partial_carrier() {
    let mut x = sample(5);
    x[(5, 2)] = 0.;
    check(x, &[3, 0, 4, 2, 1], |x| {
        let q = 3.27 + 0.25 * x[1].powi(4) + 0.7 * (x[0] * x[3]).powi(2) - 0.11 * x[2].powi(2);
        x[2] * x[4] / (0.438 - q.sqrt())
    });
}

#[test]
fn changed_angular_support_and_output_offset() {
    check(sample(6), &[1, 5, 0, 3, 2, 4], |x| {
        let q = 1.95 + 0.237 * x[0].cos().powi(2) - 0.6 * (x[2].cos() * x[3].cos()).powi(2) + 0.8 * x[0].cos() * x[3].cos() * x[5].cos();
        0.75 - 1.31 * x[1] * x[4] * q.sqrt()
    });
}

#[test]
fn discovers_four_vector_correlation_determinant() {
    let mut x = sample(6);
    for v in x.as_mut_slice() {
        *v = std::f64::consts::FRAC_PI_2 + 0.14 * *v;
    }
    let edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    check(x, &[4, 1, 2, 5, 3, 0], |x| {
        let mut g = Mat::from_fn(4, 4, |i, j| if i == j { 1. } else { 0. });
        for (&v, &(i, j)) in x.iter().zip(&edges) {
            g[(i, j)] = v.cos();
            g[(j, i)] = v.cos();
        }
        2.3 * eqfind_core::linalg::det(&g).unwrap().sqrt()
    });
}

#[test]
fn independently_weighted_distances_in_three_dimensions() {
    check(sample(6), &[2, 1, 4, 0, 3, 5], |x| {
        let a = norm(&x[..3]);
        let b = norm(&x[3..]);
        let gap = (0..3).map(|j| (x[j] - x[j + 3]).powi(2)).sum::<f64>().sqrt();
        (1.3 * x[0] + (x[4] - 0.37 * x[1]) * a - 2.17 * b + (0.4 * x[2] + 2.) * gap) / (2.9 + 0.421 * a + 1.6 * gap)
    });
}

#[test]
fn overlapping_norms_with_a_shared_coordinate() {
    check(sample(4), &[1, 0, 3, 2], |x| {
        let a = x[3].hypot(x[0]);
        let b = x[3].hypot(x[1]);
        let c = x[1].hypot(x[2]);
        ((x[2] + 1.4) * a - 0.8 * b) / (1.3 + 0.75 * c)
    });
}

#[test]
fn a_shifted_norm_keeps_the_carrier_sign() {
    check(sample(3), &[2, 0, 1], |x| 0.53 + x[0] * (1.45 + 0.39 * x[1].powi(2) + 2.71 * x[2].powi(4)).sqrt());
}

#[test]
fn refuses_inconsistent_square_root_branches() {
    let x = sample(4);
    let mut y: Vec<_> = x.row_iter().map(|r| r[1] * r[2] / (2. + r[0].powi(4) + 0.35 * r[3].powi(2)).sqrt()).collect();
    y[127] *= -1.;
    assert!(propose(&x, &y).is_none());
}
