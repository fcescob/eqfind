use super::*;
use eqfind_core::check::agrees;
use eqfind_npyrand::Generator;

fn sample(seed: u64, d: usize, lo: f64, hi: f64) -> Mat {
    Mat::from_vec(128, d, Generator::new(seed).uniform_vec(lo, hi, 128 * d))
}

fn transfer(train: &Mat, test: &Mat, law: impl Fn(&[f64]) -> f64, tol: f64) {
    let y: Vec<_> = train.row_iter().map(&law).collect();
    let got = propose(train, &y).expect("no field recovered");
    let target: Vec<_> = test.row_iter().map(law).collect();
    assert!(agrees(&got, &Columns::new(test), &target, tol, 0.), "{got}");
}

#[test]
fn sparse_angular_rational_extrapolates_from_a_short_arc() {
    let draw = |seed, shifted: bool| {
        let mut x = sample(seed, 4, 0.1, 1.);
        for i in 0..x.rows() {
            if !shifted {
                x[(i, 0)] = 0.;
            }
            x[(i, 3)] = if shifted { 2. + 8. * x[(i, 3)] } else { 4. + 0.8 * x[(i, 3)] };
            x[(i, 1)] = if shifted { 1.9 * x[(i, 1)] } else { 1.7 + 1e-6 * x[(i, 1)] };
        }
        x
    };
    transfer(
        &draw(17, false),
        &draw(31, true),
        |x| {
            let a = x[3];
            let b = x[1];
            let t = b / a;
            let s = (a * a - b * b).sqrt() / a;
            -3.17129 * a.powi(2) * s * (1. - t * t / 3. + s * t / 2.) / (t + 0.5 * t.powi(3) + 2. * t.powi(5))
        },
        1e-11,
    );
}

#[test]
fn both_channels_in_the_denominator_and_a_negative_outer_branch() {
    let law = |x: &[f64]| {
        let t = x[0] / x[2];
        let s = (1. + t * t).sqrt();
        -(2.48173 * x[2] * s * (1. + 0.75000021 * t) / (1. + 0.38427 * s * t)).sqrt()
    };
    let mut x = sample(261, 3, 0.35, 1.6);
    for i in 0..x.rows() {
        x[(i, 2)] *= 1.8;
    }
    transfer(&x, &sample(52, 3, 0.17, 3.8), law, 1e-9);
    let mut y: Vec<_> = x.row_iter().map(law).collect();
    y[51] *= -1.;
    assert!(propose(&x, &y).is_none());
}

#[test]
fn weak_laurent_factor_is_learned_before_the_field_quotient() {
    let law = |x: &[f64]| {
        let a = x[4];
        let r = a.hypot(x[0]);
        let t = a / r;
        let m = 1.71e-5 * x[1] * x[3].powi(2) / x[5];
        -(6.72391 * r.powi(3) / (a * a) * (1. + m * (1.3 * t - 0.8)) / (1. + m * (0.2 / t + 0.4 * t + 0.9))).sqrt()
    };
    transfer(&sample(582, 7, 0.74, 1.62), &sample(270, 7, 0.21, 6.5), law, 1e-10);
}

#[test]
fn unknown_binomial_uses_the_finite_conjugate_at_small_scale() {
    let law = |x: &[f64]| {
        let m = x[1].powi(2) * x[4] / x[2].powi(2);
        let q = x[5] * x[3].powi(3) / x[0].powi(2);
        -(4.61723 * m / (1. + (1. + 0.00017261 * q).sqrt())).sqrt()
    };
    transfer(&sample(53, 6, 0.62, 1.8), &sample(81, 6, 0.05, 3.2), law, 1e-10);
}

#[test]
fn quantized_differences_are_numerical_only_and_reject_off_grid_labels() {
    let law = |x: &[f64]| {
        let a = x[2].powi(3);
        let b = x[0].powi(2);
        let m = x[4] * x[3].powi(2);
        let delta = (x[2].powf(6.) + 2.39173e-10 * a * b * m).sqrt() - a;
        -319.731 * (delta / b).sqrt()
    };
    let mut x = sample(45, 5, 0.72, 1.62);
    for i in 0..x.rows() {
        x[(i, 1)] = 4.;
    }
    let y: Vec<_> = x.row_iter().map(law).collect();
    assert!(propose(&x, &y).is_none());
    let fit = numerical(&x, &y).unwrap();
    let moved = sample(78, 5, 0.54, 1.85);
    let mut z: Vec<_> = moved.row_iter().map(law).collect();
    assert!(fit.agrees(&moved, &z), "{}", fit.expr);
    z[97] *= -1.;
    assert!(!fit.agrees(&moved, &z));
    z[97] *= -1.0000000001;
    assert!(!fit.agrees(&moved, &z));
}

#[test]
fn a_weak_linear_term_is_not_a_square_root_in_the_tail() {
    let law = |x: &[f64]| x[0] * (0.75 - 0.00000004 * x[1].powi(2) / x[2]);
    let fit = sample(512, 4, 0.6, 1.2);
    let mut test = sample(419, 4, 0.5, 1.5);
    for i in 0..test.rows() {
        test[(i, 1)] *= 2000.;
    }
    transfer(&fit, &test, law, 1e-7);
}
