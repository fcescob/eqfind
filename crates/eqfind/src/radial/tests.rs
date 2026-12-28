use super::*;
use eqfind_core::values;
use eqfind_npyrand::Generator;

fn draw(seed: u64, support: &[(f64, f64)]) -> Mat {
    let mut rng = Generator::new(seed);
    Mat::from_cols(&support.iter().map(|&(a, b)| rng.uniform_vec(a, b, 128)).collect::<Vec<_>>())
}

fn extrapolate(x: &Mat, test: &Mat, f: impl Fn(&[f64]) -> f64) {
    let y: Vec<_> = x.row_iter().map(&f).collect();
    let law = propose(x, &y).expect("missing profile");
    for (p, t) in values(&law, test).iter().zip(test.row_iter().map(&f)) {
        assert!((p - t).abs() <= 2e-10 * (1. + t.abs()), "{law}: predicted {p}, expected {t}");
    }
}

#[test]
fn free_poles_with_mixed_signs_and_a_nearly_fixed_axis() {
    let train = draw(361, &[(-1.3, 1.8), (2., 8.), (0.25, 1.25), (-3., -0.6), (1.64, 1.640004)]);
    let test = draw(181, &[(-2.2, 3.8), (-7., 11.), (0.15, 1.8), (-5., -0.1), (1.3, 2.1)]);
    let f = |x: &[f64]| {
        let t = (x[2] / x[4]).powi(2);
        -4.37 * x[0] * (-x[3]).powf(2. / 3.) * x[2].sqrt() * (1. - 0.367581 * t).cbrt() / (1. + 1.87123 * t).powf(1.25)
    };
    extrapolate(&train, &test, f);
    extrapolate(&train.select_cols(&[4, 2, 3, 0]), &test.select_cols(&[4, 2, 3, 0]), |x| f(&[x[3], 0., x[1], x[2], x[0]]));
    let wrong: Vec<_> = train.row_iter().enumerate().map(|(i, x)| if i % 2 == 0 { f(x) } else { -f(x) }).collect();
    assert!(propose(&train, &wrong).is_none());
}

#[test]
fn small_inverse_term_is_visible_near_resonance() {
    let train = draw(444, &[(0.84, 1.09), (0.94, 1.06), (1.1, 1.7), (0.9, 1.6)]);
    let test = draw(712, &[(0.96, 1.05), (0.71, 1.21), (7.5, 12.), (0.4, 1.9)]);
    extrapolate(&train, &test, |x| {
        let (u, v) = (x[0] * x[0], x[1] * x[1]);
        -8.37 * x[3] * u * u / ((v - 1.11274356 * u).powi(2) + 6.71e-11 * u * x[2] * x[2])
    });
}

#[test]
fn shift_and_gain_are_independent() {
    let train = draw(49, &[(0.7, 1.4), (-2., 2.), (1.23, 1.2302)]);
    let test = draw(292, &[(0.2, 2.), (-3., 3.), (0.6, 2.4)]);
    extrapolate(&train, &test, |x| 1.231e5 - 4.563e6 / (2.5 + x[0] - 0.75 * x[2] + 0.125 * x[0] * x[2]).sqrt());
}

#[test]
fn additive_product_behind_a_common_pole() {
    let train = draw(115, &[(0.94, 1.04), (0.62, 0.79), (0.97, 1.04), (1.1, 1.3)]);
    let test = draw(993, &[(0.22, 1.73), (0.13, 1.54), (0.49, 2.1), (0.4, 1.9)]);
    extrapolate(&train, &test, |x| {
        let t = x[1];
        -2.31 * x[3].powi(2) * (0.75 + 1.7 * t - 0.33 * t * t + (0.34 + 0.95 * t + 1.13 * t * t) * x[0] * x[2]) / (1. + 0.891 * t)
    });
}

#[test]
fn cancellation_of_unrelated_laurent_monomials() {
    let train = draw(401, &[(0.91, 1.12); 5]);
    let test = draw(903, &[(0.31, 2.72); 5]);
    extrapolate(&train, &test, |x| 3.71 * x[2].powf(0.25) * x[4].powf(1.5) / x[1].powf(1.5) - 4.13 * x[3].sqrt() / (x[2] * x[2]));
}

#[test]
fn shared_scale_survives_an_almost_invisible_inverse_term() {
    let train = draw(721, &[(1.4e7, 2.1e7), (0.9, 1.3), (140., 280.)]);
    let test = draw(821, &[(6., 9.), (0.3, 1.7), (140., 280.)]);
    extrapolate(&train, &test, |x| {
        let z = -3.6217e-6 * x[2].powi(2);
        3.8 * x[1] * (1. + z).powf(1.25) / (1. + 1. / (z * x[0].powi(2)))
    });
}

#[test]
fn zero_rows_are_held_for_the_signed_check() {
    let mut train = draw(147, &[(0., 0.), (-1., 1.)]);
    let test = draw(831, &[(-1., 1.), (-1.35, 1.35)]);
    train[(1, 1)] = 0.;
    let f = |x: &[f64]| x[1] * (1. + 0.41767 * x[1].powi(2)).powf(-0.75);
    extrapolate(&train, &test, f);
    let mut y: Vec<_> = train.row_iter().map(f).collect();
    y[1] = 0.12;
    assert!(propose(&train, &y).is_none());
}

#[test]
fn high_power_secant_retains_the_sign_across_a_moving_zero() {
    let training = draw(112, &[(0.31, 4.7), (1.2, 2.1), (0.37, 3.8), (1.1, 2.1)]);
    let test = draw(801, &[(0.23, 5.1), (0.9, 3.3), (0.25, 4.3), (0.2, 3.1)]);
    extrapolate(&training, &test, |r| {
        let t = r[2] / r[0];
        r[1].sqrt() * (1.125 * t.powi(5) - 0.65 / t.powi(3)) / (r[3] * r[0])
    });
}

#[test]
fn rounding_does_not_license_a_high_power_of_a_nuisance() {
    let train = draw(271, &[(2e-6, 8e-6), (0.92, 0.96), (1e-21, 1.07e-21), (1.2e-17, 1.8e-17)]);
    let test = draw(413, &[(1e-6, 1.1e-5), (0.3, 2.8), (1e-24, 2e-23), (1e-24, 1e-22)]);
    extrapolate(&train, &test, |r| 2.719 * r[0].sqrt() / (r[1] * r[2].sqrt()));
}

#[test]
fn a_shift_and_pole_can_both_be_tiny_but_resolved() {
    let train = draw(713, &[(5e7, 8e7), (220., 490.), (0.2, 0.62), (42., 89.)]);
    let test = draw(232, &[(0.2, 3.1), (2e5, 6e5), (0.1, 0.74), (250., 340.)]);
    extrapolate(&train, &test, |x| {
        let v = 2.5717e-17 * (x[1] * x[3]).powi(2);
        (x[0] - 1.5) * v / (1. + 0.25 * v)
    });
}

#[test]
fn the_order_of_a_small_resonance_comes_from_the_residual() {
    let train = draw(371, &[(3.7, 4.5), (1.2, 2.2), (0.9, 2.5), (0.7, 1.6)]);
    let test = draw(581, &[(2.4, 3.2), (1.6, 2.37), (0.5, 2.6), (0.5, 2.)]);
    extrapolate(&train.slice_rows(0, 39), &test, |x| {
        1.5 * x[0] * x[3] / x[1] - x[1] * x[3] / (2. * std::f64::consts::PI * x[2] * (x[0].powi(2) - x[1].powi(2)).powi(2))
    });
}
