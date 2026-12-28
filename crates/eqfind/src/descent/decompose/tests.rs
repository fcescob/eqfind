use super::*;
use crate::dispatch::Pilot;
use eqfind_core::expr::parse;
use eqfind_npyrand::Generator;

fn sample(d: usize, law: &Expr, seed: u64) -> (Mat, Vec<f64>) {
    let mut rows = Vec::new();
    let mut y = Vec::new();
    for r in Generator::new(seed).uniform_vec(-6., 6., d * 8192).chunks_exact(d) {
        let t = law.eval_at(r);
        if t.is_finite() && t.abs() < 1e6 {
            rows.extend(r);
            y.push(t);
            if y.len() == 192 {
                break;
            }
        }
    }
    assert_eq!(y.len(), 192);
    (Mat::from_vec(192, d, rows), y)
}

fn transfer(d: usize, text: &str) {
    let law = parse(text).unwrap();
    let (x, y) = sample(d, &law, 1438);
    let (fresh, truth) = sample(d, &law, 9785);
    for full in [false, true] {
        let result = Pilot::new(&x, &y).decomposed(full).unwrap_or_else(|| panic!("missed {text} in full={full}"));
        let printed = parse(&result.expression.to_string()).unwrap();
        assert!(accepts(&Columns::new(&fresh), &truth, &printed), "{}", result.expression);
    }
}

#[test]
fn two_latent_factors_survive_the_outer_root() {
    transfer(5, "x0+2*x2+sqrt(sin(x3*(x3+x4-1.42))+x2/(x3*x0**2*sqrt(x1)*sin(x4**2)))");
    transfer(3, "x2*sin(0.73*x2/sqrt(0.52*x2**2-x2*sqrt(x1-0.31*x2*x0**2)*(x2+x1**2+1)**4/x0))");
}

#[test]
fn algebraic_sign_recovery_and_branch_point() {
    transfer(5, "x2*(0.814*x4**2*x0+1.23*x4*x0-x2+0.93*x3**2-1.31*sin(x1)+2.21*cos(x1))**2");
    transfer(4, "sqrt(x0)*x1+x2+cos(x3)*(1.12*x0-0.36*x1*sqrt(x0-0.64))");
}

#[test]
fn a_second_wave_and_a_free_offset_are_not_noise() {
    transfer(5, "x1+(x2+sin(0.37*(x1-x0)-0.58)*cos(x3))*cos(x0+1.64*x4)");
    transfer(4, "x0*x2+0.61*x1+1.34*x3*sin(x1*x2)-0.531*cos(2/x0)");
}

#[test]
fn a_folded_radical_survives_the_phase_projection() {
    transfer(4, "cos(log((x1+x2)*log(x1))-x1+x3+x0*exp(x2)+0.4*sqrt(3+2*x1**3+x1*x3**2))");
}

#[test]
fn a_short_arc_must_predict_a_different_interval() {
    let mut x = Mat::from_vec(192, 2, Generator::new(782).uniform_vec(0.7, 4.2, 384));
    x.set_col(1, &Generator::new(559).uniform_vec(0.69, 0.82, 192));
    let law = parse("x0*sin(x1)*(4.3+2.6*cos(x1)**2)/(1+cos(x1)**2)**2").unwrap();
    let y = Columns::new(&x).eval(&law);
    let model = crate::dispatch::attempt(&x, &y, false).unwrap();
    let (test, truth) = sample(2, &law, 872);
    assert!(accepts(&Columns::new(&test), &truth, &model.expression));
}

#[test]
fn a_contradiction_outside_the_support_vetoes_a_folded_law() {
    let law = parse("cos(x1*(x2+cos(1.47*x0*x3)))").unwrap();
    let (x, mut y) = sample(4, &law, 814);
    let (fit, _) = crate::blocks::sample(&x, &y);
    let outside = (0..x.rows()).find(|&i| !fit.row_iter().any(|r| r == x.row(i))).unwrap();
    assert!(Pilot::new(&x, &y).decomposed(true).is_some());
    y[outside] += 0.01;
    assert!(Pilot::new(&x, &y).decomposed(true).is_none());
}
