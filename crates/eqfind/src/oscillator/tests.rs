use super::*;
use eqfind_core::expr::parse;
use eqfind_npyrand::Generator;

fn sample(d: usize, seed: u64, span: f64) -> Mat {
    Mat::from_vec(400, d, Generator::new(seed).uniform_vec(-span, span, 400 * d))
}

fn check(d: usize, law: &str, positive: bool) {
    let draw = |seed, span| {
        let mut x = sample(d, seed, span);
        if positive {
            for i in 0..x.rows() {
                x[(i, 1)] = 0.1 + x[(i, 1)].abs();
            }
        }
        x
    };
    let exact = parse(law).unwrap();
    let table = draw(1165, 9.);
    let values = Columns::new(&table).eval(&exact);
    let model = propose(&table, &values).unwrap_or_else(|| panic!("lost {law}"));
    let test = Columns::new(&draw(94621, 12.));
    let loss = fvu(&test.eval(&model), &test.eval(&exact)).unwrap();
    assert!(loss < 1e-14, "{law} -> {model} with FVU {loss}");
}

#[test]
fn signed_modulation_at_widely_separated_phases() {
    check(3, "1.24-2.95*x2*sin(12.87*x0*x1-8.172*x2)", false);
}

#[test]
fn variable_decay_rate_and_an_affine_nuisance_axis() {
    check(2, "(x0-1.6)*x1**2*exp(-0.74*x1)*(sin(1.37*x1)+0.4*cos(4.11*x1))", true);
}

#[test]
fn near_pole_rows_do_not_set_the_initial_denominator() {
    check(3, "2.35*cos(1.61*x0+1.4*sin(2.7*x2)/cos(3.75*x1))", false);
}

#[test]
fn nested_turns_replay_beyond_the_anchor_window() {
    check(2, "sin(1.4*x0*tan(17.23*x1**3.0-1.92*x0))", false);
}

#[test]
fn nested_cosine_preserves_negative_envelope_contacts() {
    check(2, "-2.73*cos(2.4*x1*tan(6.51*x0**2.0+2.86*x1))", false);
}

#[test]
fn strongly_wrapped_outer_turns_extrapolate_in_both_axes() {
    check(2, "sin(10.6*x0*tan(3.42*x1-1.25*x0))", false);
}

#[test]
fn coincident_anchor_rows_are_not_independent_equations() {
    let x = Mat::from_fn(192, 2, |i, _| {
        if i % 3 == 0 {
            0.
        } else if i % 3 == 1 {
            -1.
        } else {
            1.
        }
    });
    let y: Vec<_> = (0..x.rows()).map(|i| (i as f64).sin()).collect();
    assert!(propose(&x, &y).is_none());
}

fn noisy_case(d: usize, law: &str, positive_axis: bool, limit: f64) {
    let mut x = sample(d, 15411, 7.);
    let mut test = sample(d, 71316, 7.);
    if positive_axis {
        for t in [&mut x, &mut test] {
            for i in 0..t.rows() {
                t[(i, 0)] = 0.1 + t[(i, 0)].abs();
            }
        }
    }
    let truth = parse(law).unwrap();
    let mut y = Columns::new(&x).eval(&truth);
    let mut rng = Generator::new(5101);
    let sd = 0.03 * eqfind_core::linalg::std(&y);
    for v in &mut y {
        *v += sd * rng.standard_normal();
    }
    let e = denoise(&x, &y).unwrap_or_else(|| panic!("no noisy proposal for {law}"));
    let cols = Columns::new(&test);
    let loss = fvu(&cols.eval(&e), &cols.eval(&truth)).unwrap();
    assert!(loss < limit, "{law} -> {e}, test FVU {loss}");
}

#[test]
fn noisy_product_phase_keeps_the_sign_of_the_carrier() {
    noisy_case(3, "-1.6+3.4*x2*sin(9.42*x0*x1+7.61*x2)", false, 0.001);
}

#[test]
fn a_vanishing_amplitude_does_not_amplify_measurement_noise() {
    noisy_case(2, "(x1+0.97)*x0**2*exp(-0.74*x0)*(sin(1.37*x0)+0.4*cos(4.11*x0))", true, 0.003);
}

#[test]
fn noisy_singular_modulation_can_extrapolate_without_real_poles() {
    noisy_case(3, "2.47*cos(2.06*x2+1.66*sin(1.6*x0)/cos(1.83*x1))", false, 0.05);
}

#[test]
fn finite_variance_at_a_tangent_pole_damps_unresolved_quadratures() {
    let table = sample(2, 8012, 3.);
    let phase = Expr::sym(0) + Expr::float(1.7) * Expr::sym(1);
    let mut y = Columns::new(&table).eval(&phase.sin());
    for (i, t) in y.iter_mut().enumerate() {
        *t += 0.05 * (i as f64).cos();
    }
    let panel = Panel { cols: Columns::new(&table), y: &y, peak: 1., noisy: true };
    let law = diffusion::estimate(&panel, 1., phase.clone(), true, &[Expr::sym(0), Expr::sym(1)]).unwrap();
    assert!((law.eval_at(&[0.1, 0.65]) - phase.eval_at(&[0.1, 0.65]).sin()).abs() < 1e-4);
    assert!(law.eval_at(&[1e6, 0.65]).abs() < 1e-8);
}

#[test]
fn weak_modulation_reappears_after_subtracting_a_dominant_carrier() {
    noisy_case(3, "1.7*cos(2.84*x1+0.12+0.46*sin(2.39*x0)/cos(3.12*x2))", false, 0.06);
}

#[test]
fn nested_phase_noise_preserves_the_low_exposure_solution() {
    noisy_case(2, "2.28*sin(2.6*x1*tan(3.12*x0-1.44*x1))", false, 0.05);
}
