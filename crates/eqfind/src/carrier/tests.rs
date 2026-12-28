use super::*;
use eqfind_core::values;
use eqfind_npyrand::Generator;

fn hidden(x: &[f64]) -> f64 {
    let h = 1. + 0.73 * (11.31 * x[4] - 0.29).cos();
    let den = x[0] + 0.19 * x[2] - 0.21;
    let v = x[5] - 0.027 * x[1] + 0.013;
    23.7 - 0.017 / (x[3] + 0.031) + h * (2. + 0.024 * x[6] + (0.13 + 0.07 * x[2]) / den - 0.0000039 / v)
}

#[test]
fn a_small_missing_pole_can_dominate_after_transfer() {
    let mut rng = Generator::new(145716);
    let x = Mat::from_vec(409, 7, rng.uniform_vec(-1., 1., 409 * 7));
    let y: Vec<_> = x.row_iter().map(hidden).collect();
    let law = propose(&x, &y).unwrap();
    let mut test = Mat::from_vec(80, 7, rng.uniform_vec(-0.9, 1.3, 560));
    for r in test.as_mut_slice().as_chunks_mut::<7>().0 {
        r[5] = 0.027 * r[1] - 0.013 + 1.5e-5;
    }
    let truth: Vec<_> = test.row_iter().map(hidden).collect();
    assert!(fvu(&values(&law, &test), &truth).unwrap() < 1e-12, "{law}");
}

#[test]
fn an_isolated_peak_does_not_authorize_an_inverse_field() {
    let mut rng = Generator::new(3827);
    let x = Mat::from_vec(311, 5, rng.uniform_vec(-1., 1., 311 * 5));
    let mut y: Vec<_> = x.row_iter().map(|r| (9.13 * r[3]).sin() + r[1] * r[2]).collect();
    y[51] = -84.;
    assert!(propose(&x, &y).is_none());
}
