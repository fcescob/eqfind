use super::*;
use eqfind_core::expr::parse;
use eqfind_npyrand::Generator;

fn draw(seed: u64, n: usize, d: usize, low: f64) -> Mat {
    Mat::from_vec(n, d, Generator::new(seed).uniform_vec(low, 2., n * d))
}

fn recover(law: &str, order: &[usize], low: f64) {
    let x = draw(721, 39, order.len(), low);
    let fresh = draw(432, 64, order.len(), low);
    let truth = parse(law).unwrap();
    let y = Columns::new(&x).eval(&truth);
    let target = Columns::new(&fresh).eval(&truth);
    for (fit, test) in [(x.select_cols(order), fresh.select_cols(order)), (x, fresh)] {
        let expr = propose(&fit, &y).unwrap_or_else(|| panic!("missed {law}"));
        let pred = Columns::new(&test).eval(&expr);
        assert!(fvu(&pred, &target).is_some_and(|v| v < 1e-20), "{expr}");
    }
}

#[test]
fn signed_square_and_shifted_product() {
    for law in [
        "-1.375*(1.91*x2*sqrt(x0)-0.66*x1*sqrt(x3)+0.4*x1-1.11)**2+0.79+0.41*x3",
        "-0.893+(2.113*x1*exp(x0)-1.765)*(1.12*log(x3)-0.81*x2+0.18)",
        "-0.58*x2*x3+(1.23*sqrt(x0)-0.6*x2+0.138)*(1.12*log(x1)+0.4*x3)+0.17*x0",
    ] {
        recover(law, &[2, 0, 3, 1], 0.25);
    }
}

#[test]
fn nested_shift_and_relative_scale_are_independent() {
    recover("log(4.6-0.31*x2+1.3*x0-1.12*log(1.9*x1+exp(x3)-0.24))", &[3, 1, 0, 2], 0.25);
}

#[test]
fn negative_root_with_sign_changing_carrier() {
    recover("1.71-0.371*x1*x4-sqrt(x3**2*(0.7*(x0*x2)**2+(1.9*x4*x2+0.41*x1)**2+0.411))", &[2, 4, 3, 0, 1], -2.);
}

#[test]
fn a_branch_change_on_an_unused_row_vetoes_the_lift() {
    let x = draw(187, 39, 4, -2.);
    let mut y: Vec<_> = x.row_iter().map(|r| r[0] * r[1] + r[2].hypot(r[1] * r[3] - 3. * r[0])).collect();
    let law = propose(&x, &y).expect("a single positive branch");
    let fresh = draw(500, 60, 4, -2.);
    let pred = Columns::new(&fresh).eval(&law);
    for (r, p) in fresh.row_iter().zip(pred) {
        assert!((p - r[0] * r[1] - r[2].hypot(r[1] * r[3] - 3. * r[0])).abs() < 1e-10);
    }
    let last = x.row(38);
    y[38] = 2. * last[0] * last[1] - y[38];
    assert!(propose(&x, &y).is_none());
}

#[test]
fn translated_quotient_lifts_share_the_polynomial_nuisance() {
    recover("7/5 + ((x3 + 5/3 - 2*x2/x3)**2 - 3/2)/(x0 + 1/4)", &[3, 0, 1, 2], 0.45);
    recover("-(x1*x2**2 + (3*x3-1/4)/(x1+2/3) + 1)**(1/4)", &[1, 3, 2, 0], 0.35);
}

#[test]
fn cubic_quotients_remove_a_pole_before_identifying_a_short_numerator() {
    let panel = draw(395, 409, 7, 0.0001);
    let remote = draw(983, 100, 7, 0.31);
    for text in [
        "2.75-sqrt(x2*x4*x5+x1+0.25)/(x0*x3**3)",
        "(x0-1/3)*((x2+0.75)/(x3+3*x4)+(x1-2*x5)/(x6*x2**2))",
        "cos(x4)*exp(-x3)/sqrt(7/3+x2*x0*x6+2*x1)",
        "sin(x1)/(x0+2*x6+sqrt(1.3+x0*x3*x4+x5**2))",
    ] {
        let truth = parse(text).unwrap();
        let y = Columns::new(&panel).eval(&truth);
        let found = sections(&panel, &y).unwrap_or_else(|| panic!("no section for {text}"));
        let test = Columns::new(&remote);
        assert!(fvu(&test.eval(&found), &test.eval(&truth)).is_some_and(|s| s < 1e-21), "{found}");
    }
}
