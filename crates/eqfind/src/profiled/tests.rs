use super::*;
use eqfind_core::Columns;
use eqfind_core::linalg::lstsq;

#[test]
fn vanishing_column_does_not_attain_the_limit_at_its_pole() {
    let terms = Mat::from_rows(&[[-1., 1., 0.], [1., -2., 1.]]);
    let fit = fit_power(&terms, &Mat::zeros(2, 0), &[1., 0.]).unwrap();
    let d = fit.parameter - 1.;
    let c = fit.coefficients[0];
    assert!(d != 0. && d.is_finite() && fit.rank == 1);
    assert!((c * d - 1.).abs() < 1e-6 && (c * d * d).abs() < 1e-5);
    assert!(fit.residual_ss < 1e-10);
}

#[test]
fn orthogonal_target_has_zero_gain_not_a_spurious_root() {
    let terms = Mat::from_rows(&[[1., 0.], [0., 1.], [0., 0.], [0., 0.]]);
    let fit = fit_power(&terms, &Mat::zeros(4, 0), &[0., 0., 3., -4.]).unwrap();
    assert_eq!(fit.coefficients, [0.]);
    assert_eq!(fit.residual_ss, 25.);
}

#[test]
fn profiles_redundant_nuisance_terms_and_unbalanced_units() {
    let terms = Mat::from_rows(&[[1e-70, 0., 0.], [0., 1e-70, 0.], [0., 0., 1e-70], [0., 0., 0.]]);
    let fixed = Mat::from_rows(&[[0., 0.], [0., 0.], [0., 0.], [1e55, -3e55]]);
    let fit = fit_power(&terms, &fixed, &[2., -3., 4.5, 5.]).unwrap();
    assert!((fit.parameter + 1.5).abs() < 1e-12 && fit.rank == 2);
    assert!((fit.coefficients[0] * 1e-70 - 2.).abs() < 1e-12 && fit.residual_ss < 1e-24);
}

#[test]
fn schur_profile_matches_direct_least_squares_with_irreducible_error() {
    let terms: Vec<_> = (0..=2).map(|k| Mat::from_fn(6, 2, |i, j| if i == 2 * k + j && i != 5 { 1. } else { 0. })).collect();
    let t = -2.375;
    let y = [1., -2., t, -2. * t, t * t, 0.2];
    let fit = fit_design(&terms, &y).unwrap();
    assert!((fit.parameter - t).abs() < 1e-10);
    assert!((fit.residual_ss - 0.04).abs() < 1e-13);
    let a = Mat::from_fn(6, 2, |i, j| terms[0][(i, j)] + fit.parameter * (terms[1][(i, j)] + fit.parameter * terms[2][(i, j)]));
    let direct = lstsq(&a, &y, None).unwrap();
    assert!((direct.residual_ss.unwrap() - fit.residual_ss).abs() < 1e-13);
    for (got, expected) in fit.coefficients.iter().zip(direct.x) {
        assert!((got - expected).abs() < 1e-12);
    }
}

#[test]
fn generic_rank_defect_and_infinity_keep_the_fixed_column() {
    let terms = [Mat::from_rows(&[[1., 2., 0.], [0., 0., 0.], [0., 0., 1.]]), Mat::from_rows(&[[0., 0., 0.], [1., 2., 0.], [0., 0., 0.]])];
    let finite = fit_design(&terms, &[1., -0.45, 3.]).unwrap();
    assert_eq!(finite.rank, 2);
    assert!((finite.parameter + 0.45).abs() < 1e-12 && finite.residual_ss < 1e-24);
    let end = fit_design(&terms, &[0., 1., 3.]).unwrap();
    assert_eq!(end.parameter, f64::INFINITY);
    assert!((end.coefficients[2] - 3.).abs() < 1e-12 && end.residual_ss < 1e-24);
}

fn recovered(law: fn(&[f64]) -> f64) {
    let table = |start: usize, n| {
        Mat::from_fn(n, 3, |i, j| {
            let t = (i + start) as f64;
            match j {
                0 => 2.3 * (0.713 * t).cos(),
                1 => (1.873 * t + 0.3).sin(),
                _ => (2.711 * t + 0.7).cos(),
            }
        })
    };
    let x = table(0, 40);
    let y: Vec<_> = x.row_iter().map(law).collect();
    let expr = propose(&x, &y).unwrap();
    let fresh = table(55, 19);
    for (row, value) in fresh.row_iter().zip(Columns::new(&fresh).eval(&expr)) {
        assert!((law(row) - value).abs() < 1e-10);
    }
}

#[test]
fn transformed_direction_with_separate_linear_trend() {
    recovered(|x| 1.25 * (x[0].sin() - 0.625 * x[1]).powi(3) + 0.35 * x[2] + 0.5);
}

#[test]
fn two_free_powers_share_one_direction() {
    recovered(|x| {
        let u = x[0] - 1.6 * x[1];
        0.75 * u.powi(2) - 0.31 * u.powi(3) + 2.
    });
}

#[test]
fn recovers_a_shift_with_an_offset_on_a_short_panel() {
    let x = Mat::from_fn(16, 1, |i, _| (i as f64 - 7.) / 5.);
    let law = |v: f64| 1.75 * (v + 0.375).powi(4) - 0.5 * v + 0.3;
    let y: Vec<_> = x.col_iter(0).map(law).collect();
    let expr = propose(&x, &y).unwrap();
    assert!((expr.eval_at(&[-1.85]) - law(-1.85)).abs() < 1e-10);
}

#[test]
fn a_disagreement_outside_the_lift_vetoes_emission() {
    let x = Mat::from_fn(63, 2, |i, j| ((i * (j + 1)) as f64 * 0.373).sin());
    let mut y: Vec<_> = x.row_iter().map(|r| (r[0] + 0.3 * r[1]).powi(2)).collect();
    y[1] += 1e-3;
    assert!(propose(&x, &y).is_none());
}
