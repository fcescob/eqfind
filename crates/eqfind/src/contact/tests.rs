use super::*;
use eqfind_core::values;
use eqfind_npyrand::Generator;

fn draw(seed: u64, ranges: &[(f64, f64)]) -> Mat {
    let mut random = Generator::new(seed);
    Mat::from_cols(&ranges.iter().map(|&(a, b)| random.uniform_vec(a, b, 360)).collect::<Vec<_>>())
}

fn transfer(ranges: &[(f64, f64)], law: impl Fn(&[f64]) -> f64) {
    let x = draw(195, ranges);
    let y: Vec<_> = x.row_iter().map(&law).collect();
    let expr = propose(&x, &y).expect("no principal-contact recovery");
    let test = draw(724, ranges);
    let mut other: Vec<_> = test.row_iter().map(&law).collect();
    assert!(agrees(&expr, &test, &other), "{expr}");
    assert!(fvu(&values(&expr, &test), &other).unwrap() < 1e-18, "{expr}");
    other[1] += 0.003;
    assert!(!agrees(&expr, &test, &other));
}

#[test]
fn folded_phase_with_free_signed_gain_and_no_growth_or_logarithm() {
    let mut random = Generator::new(1094);
    let indices = random.choice(6, 3, false);
    let [a, b, c, h, g]: [f64; 5] = random.uniform_vec(0.7, 2.4, 5).try_into().unwrap();
    transfer(&[(-4., 4.); 6], |x| {
        let [u, v, w] = std::array::from_fn(|j| x[indices[j]]);
        h - g * (a * u.sin() + b * v.cos() - c * w).sin().powi(2)
    });
}

#[test]
fn quadratic_clock_does_not_need_a_dummy_axis() {
    let mut random = Generator::new(6702);
    let [a, b, c, h, g]: [f64; 5] = random.uniform_vec(0.65, 2.4, 5).try_into().unwrap();
    transfer(&[(-4., 4.)], |x| h + g * (a * x[0] * x[0] + b * x[0] + c).sin().powi(2));
}

#[test]
fn learned_angular_coordinates_transfer_with_inactive_axes() {
    let mut random = Generator::new(3901);
    let axes = random.choice(6, 6, false);
    let [a, b, c, g]: [f64; 4] = random.uniform_vec(0.8, 2.3, 4).try_into().unwrap();
    let mut ranges = [(-4., 4.); 6];
    for &i in &axes[1..3] {
        ranges[i] = (0.3, 4.);
    }
    let coordinates = |x: &[f64]| std::array::from_fn::<_, 6, _>(|j| x[axes[j]]);
    transfer(&ranges, |x| {
        let [u, v, w, t, _, p] = coordinates(x);
        v.sqrt() * (2. * p + (u * (a * v * w * (t * u).sin() + b * w.ln() + c)).cos() / w)
    });
    transfer(&ranges, |x| {
        let [u, v, w, _, z, p] = coordinates(x);
        let den = a * v * v + c * z * z + g;
        z * (w - u + ((p + b * u * w.sin()) / den).sin())
    });
    transfer(&ranges, |x| {
        let [u, _, w, _, z, p] = coordinates(x);
        (u * (a * w.ln() + b * z * (p.sin() + c))).exp().cos()
    });
}

#[test]
fn offset_hidden_by_a_signed_reciprocal_amplitude() {
    transfer(&[(-3., 3.), (0.1, 4.), (0.2, 5.), (-5., 5.), (-8., 8.)], |x| {
        let t = x[0] * (x[1] * x[2] * (x[0] * x[4]).exp() + x[1].ln() - x[3] + 2.84);
        x[1].sqrt() * (-3. * x[3] + t.cos() / x[2])
    });
}

#[test]
fn two_rates_remain_identifiable_after_squaring() {
    transfer(&[(-5., 5.), (0.1, 3.), (-6., 6.), (-4., 4.), (-6., 6.)], |x| {
        let t = 1.27 * x[3] * x[1].ln() / x[4] + x[0] + 5.813 * (x[4] * x[4]).exp() / x[3];
        x[0] - x[2] + (x[2] + t.cos().powi(2)) * x[3].cos()
    });
}

#[test]
fn disjoint_arcs_identify_the_phase_between_them() {
    let mut x = draw(12, &[(0.2, 0.95), (0.5, 1.5), (-8., 8.), (-8., 8.)]);
    for i in (1..x.rows()).step_by(2) {
        x[(i, 0)] += 2.;
    }
    let wave = |r: &[f64]| {
        let phase = 0.819 * r[0] + 0.276 * r[1] * r[1].cos();
        r[2] - r[0] + (r[2] + phase.cos().powi(2)) * r[3].sin()
    };
    let y: Vec<_> = x.row_iter().map(wave).collect();
    let law = propose(&x, &y).unwrap();
    let gap = draw(83, &[(0.95, 2.2), (0.5, 1.5), (-8., 8.), (-8., 8.)]);
    let truth: Vec<_> = gap.row_iter().map(wave).collect();
    assert!(fvu(&values(&law, &gap), &truth).unwrap() < 1e-18, "{law}");
}

#[test]
fn pole_with_three_independent_denominator_coefficients() {
    transfer(&[(-8., 8.), (-8., 8.), (-9., 5.2), (-8., 8.), (-8., 8.)], |x| {
        let den = 3.128 * x[1].powi(2) * x[2] + 8.9 * x[2].powf(3.) - 5.73 * x[2].powi(2);
        x[4] * (x[0] - x[1] + 2. + ((x[0] + x[1] * x[2].exp().exp()) / den).sin())
    });
}

#[test]
fn plateau_signs_identify_separated_binomials() {
    transfer(&[(-3., 3.), (-3., 3.), (-3., 3.), (-3., 3.), (-3., 3.)], |x| {
        let t = 2.481 * (x[1] * (x[2] * x[0] - x[4]) * (x[2] * x[2] * x[3] + x[0])).exp();
        x[4] * x[4] - t.cos()
    });
}

#[test]
fn a_last_bit_in_the_exponential_is_not_an_arbitrary_outlier() {
    let x = Mat::from_fn(160, 1, |i, _| 30. + i as f64 / 500.);
    let law = axis(0).exp().cos();
    let mut y = values(&law, &x);
    y[0] = x[(0, 0)].exp().next_up().cos();
    assert!(agrees(&law, &x, &y));
    y[0] += 1e-6;
    assert!(!agrees(&law, &x, &y));
}

#[test]
fn tangent_amplification_only_licenses_exact_machine_replay() {
    let x = Mat::from_fn(160, 1, |i, _| std::f64::consts::FRAC_PI_2 - (i + 1) as f64 * 1e-5);
    let law = axis(0).tan().sin();
    let mut y = values(&law, &x);
    assert!(resolved(&law, &x, &y));
    y[42] = y[42].next_up();
    assert!(!resolved(&law, &x, &y));
    let smooth = axis(0).cos();
    assert!(!resolved(&smooth, &x, &values(&smooth, &x)));
}

#[test]
fn tangent_with_underresolved_argument_still_checks_every_signed_row() {
    let x = draw(530, &[(10., 25.)]);
    let law = axis(0).sin() + axis(0).exp().tan().tan();
    let mut y = values(&law, &x);
    y[0] = y[0].next_up();
    assert!(resolved(&law, &x, &y));
    y[37] = -y[37];
    assert!(!resolved(&law, &x, &y));
}

#[test]
fn an_affine_clock_separates_inner_and_outer_gains() {
    transfer(&[(-9., 9.), (-9., 9.), (-9., 9.)], |x| 0.79 + 2.35 * (1.64 * (1.32 * x[2] - 1.74 * x[0]).exp()).tan());
}

#[test]
fn exponential_turns_with_a_nonconstant_baseline() {
    transfer(&[(-8., 8.)], |x| 0.7 - 1.31 * x[0] + 1.47 * (0.53 * (-1.13 * x[0]).exp()).tan());
    transfer(&[(-3., 3.), (-8., 8.), (-7., 7.)], |x| -2.4 * x[1] + 1.71 * (0.65 * (1.22 * x[1]).exp()).tan());
}

#[test]
fn a_single_reduction_program_must_fit_the_whole_column() {
    let x = draw(3771, &[(-58., 58.)]);
    let raw = axis(0).exp().tan();
    let reduced = compensate::lattice(axis(0));
    let exp = values(&reduced, &x);
    assert!(x.col_iter(0).zip(&exp).all(|(v, t)| (v.exp() - t).abs() <= 3. * f64::EPSILON * v.exp()));
    let mut y: Vec<_> = exp.iter().map(|t| t.tan()).collect();
    y[0] += 0.01;
    assert!(stabilize(&raw, &x, &y).is_none());
}

#[test]
fn rounding_an_integer_power_does_not_change_the_symbolic_degree() {
    let law = (axis(0).powi(3) + axis(1)).sin();
    let compiled = rounded_powers(&law).unwrap();
    let x = draw(404, &[(-900., 900.), (-1., 1.)]);
    for (row, v) in x.row_iter().zip(values(&compiled, &x)) {
        let expected = (row[0].powf(std::hint::black_box(3.)) + row[1]).sin();
        assert!((v - expected).abs() < 2e-14);
    }
    assert!(!law.has_float());
}

#[test]
fn a_near_pole_requires_roundoff_agreement_on_the_regular_rows() {
    let mut x = draw(1027, &[(3., 5.)]);
    x[(177, 0)] = std::f64::consts::E + 1e-10;
    let law = axis(0).log().log().recip();
    let mut y = values(&law, &x);
    assert!(resolved(&law, &x, &y));
    y[202] += 1e-11;
    assert!(!resolved(&law, &x, &y));
}

#[test]
fn a_quiet_arc_can_fix_a_clock_with_two_growth_rates() {
    let x = draw(354, &[(-6., 6.), (-6., 6.), (0.5, 1.9)]);
    let signal = |u: &[f64]| 1.34 * (0.83 * (1.13 * u[0] - 0.97 * u[1]).exp()).sin();
    let y: Vec<_> = x.row_iter().map(signal).collect();
    let law = orbit::propose(&x, &y).unwrap();
    let fresh = draw(393, &[(-6.3, 6.3), (-6.3, 6.3), (0.1, 3.)]);
    let truth: Vec<_> = fresh.row_iter().map(signal).collect();
    assert!(fvu(&values(&law, &fresh), &truth).unwrap() < 1e-16, "{law}");
}

#[test]
fn a_regular_clock_fixes_the_order_before_the_fast_arc() {
    let mut rng = Generator::new(4432);
    let mut draw = |lo, hi| {
        let x = Mat::from_cols(&[rng.uniform_vec(lo, hi, 380), rng.uniform_vec(0.82, 1.31, 380), rng.uniform_vec(lo, hi, 380)]);
        let y = x.row_iter().map(|r| 1.27 * (1.91 * ((r[0] + 0.72 * r[2]) / (1.31 * r[1])).exp()).sin()).collect::<Vec<_>>();
        (x, y)
    };
    let (x, y) = draw(-9., 11.);
    let law = orbit::propose(&x, &y).unwrap();
    let (future, actual) = draw(45., 80.);
    assert!(fvu(&values(&law, &future), &actual).unwrap() < 1e-18, "{law}");
}

#[test]
fn a_portable_clock_keeps_its_phase_past_the_integer_precision_limit() {
    let x = draw(102, &[(80., 110.)]);
    let e = axis(0).exp().cos();
    let y = values(&compensate::exponential(axis(0)).cos(), &x);
    let compiled = stabilize(&e, &x, &y).unwrap();
    // Reference: round exp to nearest at binary64 after 65-digit evaluation.
    for (x, wave) in [(192.34193823983037, 0.6204395799729064), (396.015247, 0.21079350977393746), (641.2178, -0.9700173751772264)] {
        assert!((compiled.eval_at(&[x]) - wave).abs() < 1e-14);
    }
}
