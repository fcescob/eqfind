use super::*;
use eqfind_core::expr::parse;
use eqfind_npyrand::Generator;

fn continuation(law: &str, train: &[(f64, f64)], future: &[(f64, f64)]) {
    let draw = |seed, n, support: &[(f64, f64)]| {
        let d = support.len();
        let mut x = Mat::from_vec(n, d, Generator::new(seed).uniform_vec(0., 1., d * n));
        for (row, v) in x.as_mut_slice().chunks_exact_mut(d).enumerate() {
            for (j, &(a, b)) in support.iter().enumerate() {
                v[j] = a + (b - a) * v[j];
                if row == 0 {
                    v[j] = a;
                }
            }
        }
        x
    };
    let exact = parse(law).unwrap();
    let x = draw(195, 292, train);
    let mut y = Columns::new(&x).eval(&exact);
    let formula = propose(&x, &y).unwrap_or_else(|| panic!("lost {law}"));
    let test = Columns::new(&draw(394, 173, future));
    let validation = fvu(&test.eval(&formula), &test.eval(&exact)).expect("lost the real branch");
    assert!(validation < 1e-17, "{law} continued as {formula}, FVU {validation}");
    y[253] += max_abs(&y) * 0.01;
    assert!(propose(&x, &y).is_none(), "accepted a corrupted continuation of {law}");
}

#[test]
fn projection_keeps_exact_weights_of_weak_terms() {
    continuation("-2*sqrt(x1)*log(x1)+log(x1)**2/4+2*log(x1)/x1", &[(-5., 8.), (300., 390.)], &[(-9., 4.), (1.05, 3.)]);
    continuation("x1*log(x0)+1.62+(x2-1.11)/log(x0)", &[(83., 125.), (-8., 9.), (-17., 14.)], &[(1.2, 15.), (-11., 3.), (2., 20.)]);
}

#[test]
fn narrow_log_series_cannot_supersede_a_resolved_radical() {
    continuation("x0+sqrt(x2)-2*x1", &[(1., 580.), (19., 930.), (620., 655.)], &[(-3., 8.), (-4., 2.), (0.1, 14.)]);
}

#[test]
fn signed_carriers_persist_across_zeros() {
    continuation("-2.37*x1*sin(x0/x1)*sin(log(x1))/((x1+x0)*log(x0))", &[(18., 22.), (114., 221.)], &[(1.3, 36.), (1.1, 10.)]);
    continuation("(x1+x2+x2/x0**(3/2)-1)/(x2*sqrt(x0)-x1)", &[(65., 140.), (5., 30.), (7., 15.)], &[(1., 18.), (-7., 9.), (0.5, 4.)]);
}

#[test]
fn lift_finds_ramification_not_a_polynomial_tangent() {
    continuation("2.5+x0*(x1+x0)**(3/2)-2*log(x0)*sqrt(x0+x1)+x1/log(x0)", &[(23., 51.), (220., 370.)], &[(1.5, 6.), (-1., 15.)]);
    continuation(
        "((1.7*x2+0.9)*(x0+2.35)+(x2-2*x0+0.6)*sqrt((x0+2.35)/x2)/x1)/(x2*x0)",
        &[(24., 67.), (51., 124.), (37., 55.)],
        &[(1.2, 11.), (0.3, 5.), (1.3, 7.)],
    );
}

#[test]
fn log_loads_and_a_single_periodic_divisor() {
    continuation("x1-x0*sqrt(x1)+log(2+sin(x0)+x0*sqrt(x1))", &[(0.2, 0.9), (0.5, 1.3)], &[(0.8, 2.4), (0.3, 4.)]);
    continuation("1.37*x0*x1*sqrt(x0+x1)/cos(x0)", &[(12.9, 12.901), (32., 38.)], &[(1.8, 4.), (1., 3.)]);
}

#[test]
fn shared_translation_is_not_an_independent_phase_fit() {
    continuation("1.38*x1*log(x1+3.725)-3.72*sqrt(log(x0)-sin(x0))/(x1+3.725)", &[(12., 27.), (65., 101.)], &[(4., 48.), (-2.9, 12.)]);
}

#[test]
fn a_tail_can_continue_but_a_rounded_plateau_cannot() {
    continuation("(x0-1+2*log(log(x0))/log(x0))*exp(-x0)", &[(430., 780.)], &[(2., 71.)]);
    let x = Mat::from_fn(160, 1, |i, _| -900. - i as f64);
    let y: Vec<_> = x.as_slice().iter().map(|t| t.exp()).collect();
    assert!(y.iter().all(|v| *v == 0.));
    assert!(propose(&x, &y).is_none());
}
