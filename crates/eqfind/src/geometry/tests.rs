use super::*;
use eqfind_npyrand::Generator;

#[test]
fn unobserved_coordinates_of_a_projective_flow() {
    let input = |a: f64| (a + 0.17 * a * a) * 1e-18;
    let x = Mat::from_fn(81, 1, |i, _| input(i as f64 / 40. - 1.));
    for hyperbolic in [true, false] {
        let truth = |t: f64| {
            let z = if hyperbolic { (1.43e18 * t).exp() } else { (0.53e18 * t).tan() };
            (1.2 - 0.38 * z) / (1.55 + 0.67 * z)
        };
        let y: Vec<_> = x.col_iter(0).map(truth).collect();
        let law = propose(&x, &y).unwrap();
        for p in [-1.25, -0.33, 0.02, 0.88, 1.39] {
            let t = input(p);
            assert!((law.eval_at(&[t]) - truth(t)).abs() < 1e-9, "{law}");
        }
    }
}

#[test]
fn hidden_signed_product_with_an_irrelevant_coordinate_and_extreme_units() {
    let mut x = Mat::from_vec(128, 5, Generator::new(72).uniform_vec(0.3, 2.1, 128 * 5));
    for i in 0..x.rows() {
        x[(i, 1)] *= 1e-21;
        if i % 2 == 0 {
            x[(i, 2)] *= -1.;
        }
    }
    let truth = |p: &[f64]| p[3] * (2.31e21 * p[1] * p[2] / p[4]).exp_m1();
    let y: Vec<_> = x.row_iter().map(truth).collect();
    let expr = propose(&x, &y).unwrap();
    for z in [-2., 0.17, 3.2] {
        let point = [10., 1.47e-21, z, -0.11, 0.78];
        assert!((expr.eval_at(&point) / truth(&point) - 1.).abs() < 1e-9, "{expr}");
    }
}

#[test]
fn small_reciprocal_arc_with_a_shared_prefactor() {
    let mut x = Mat::from_vec(128, 3, Generator::new(27).uniform_vec(0.08, 3., 384));
    for i in 0..x.rows() {
        x[(i, 1)] *= 100.;
    }
    let truth = |p: &[f64]| 3.71e-42 * p[0].powi(3) / (0.026 * p[0] / p[1]).exp_m1();
    let y: Vec<_> = x.row_iter().map(truth).collect();
    let expr = propose(&x, &y).unwrap();
    for point in [[0.008, 310., -0.1], [6.8, 3., 1.]] {
        assert!((expr.eval_at(&point) / truth(&point) - 1.).abs() < 1e-9, "{expr}");
    }
}

#[test]
fn an_isolated_peak_cannot_hide_a_contradictory_row() {
    let x = Mat::from_fn(40, 1, |i, _| if i == 0 { 180. } else { i as f64 / 80. });
    let mut y: Vec<_> = x.col_iter(0).map(f64::exp).collect();
    y[7] *= 2.;
    assert!(!resolved(&Expr::sym(0).exp(), &x, &y));
}

#[test]
fn interval_witness_uses_physical_units() {
    let u = [3., 7., 8., 10., 12., 15., 18., 20.];
    let y = u.map(|t| 1e-35 * (t + 3.) / (t - 1.));
    let law = bounded(&u, &y.map(|v| v - 1e-39), &y.map(|v| v + 1e-39), 1).unwrap();
    for (t, v) in u.into_iter().zip(y) {
        assert!((law.eval_at(&[t]) - v).abs() <= 1.0001e-39);
    }
    assert!(bounded(&u, &y, &y, 4).is_none());
    assert!(bounded(&u, &y, &y[1..], 1).is_none());
}
