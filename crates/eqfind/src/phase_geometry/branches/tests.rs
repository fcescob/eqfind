use super::*;
use eqfind_core::{Columns, check::fvu, expr::parse};
use eqfind_npyrand::Generator;

fn sample(seed: u64, width: f64, n: usize) -> Mat {
    let mut x = Mat::from_vec(n, 4, Generator::new(seed).uniform_vec(-width, width, n * 4));
    for i in 0..n {
        x[(i, 2)] = 0.6 + x[(i, 2)].abs();
    }
    x
}

#[test]
fn unobserved_root_frequency_and_singular_shift_survive_a_wider_range() {
    let x = sample(4231, 6., 448);
    let cols = Columns::new(&x);
    let test = Columns::new(&sample(45234, 11., 309));
    for text in [
        "-1.42*x0+0.7+2.07*x1*cos(sqrt(62.1*log(x2)+37.11))",
        "x3-0.7*log(Abs(x1+0.492))+2.6*x0+0.2",
        "-x1*sqrt(8+0.3*x3-1.58*sin(2.7*x0))",
        "1.8*x0-1.05*x3+0.53*tan(5.42*x1+1.1*x2+0.77)/x3",
        "1.42*x2-0.71*tan(2.73*x3+0.13+1.28/(x3+0.726))",
        "1.3*x3+0.87*log(x2+2.382*x0**4)+0.23",
        "(x0+(x3-x1)*log(0.37*x2+0.2))**2",
        "sqrt(1.13+0.9*exp(0.19*x0))",
        "sin(x1*(0.183*x2-0.64*x0+0.79*x3))",
        "4.23*x1+0.53*x1/(x3*(x1-0.31*cos(1.46*x3)))",
    ] {
        let truth = parse(text).unwrap();
        let y = cols.eval(&truth);
        let law = propose(&x, &y).or_else(|| affine_cauchy::propose(&x, &y)).unwrap_or_else(|| panic!("missed {text}"));
        let observed = test.eval(&truth);
        let pred = test.eval(&law);
        assert!(fvu(&pred, &observed).is_some_and(|e| e < 1e-18), "{text} -> {law}");
    }
}

#[test]
fn sign_information_is_not_recreated_by_squaring() {
    let pool = sample(619, 9., 1400);
    let g = parse("sqrt(1.7*tan(3.21*x0*x1-1.47*x1))").unwrap();
    let v = Columns::new(&pool).eval(&g);
    let good: Vec<_> = (0..v.len()).filter(|&i| v[i].is_finite()).take(500).collect();
    let x = Mat::from_fn(good.len(), 4, |i, j| pool[(good[i], j)]);
    let mut y: Vec<_> = good.iter().map(|&i| -v[i]).collect();
    let expr = propose(&x, &y).unwrap();
    assert!(fvu(&Columns::new(&x).eval(&expr), &y).unwrap() < 1e-18);
    y[42] *= -1.;
    assert!(propose(&x, &y).is_none());
}

#[test]
fn radical_boundary_is_identified_without_observing_a_zero() {
    let sample_valid = |seed, width| {
        let x = sample(seed, width, 900);
        let valid: Vec<_> = (0..x.rows()).filter(|&i| x[(i, 3)] * (0.814 - x[(i, 0)]) > 0.).collect();
        x.select_rows(&valid)
    };
    let train = sample_valid(6264, 4.);
    let test = Columns::new(&sample_valid(7112, 10.));
    let truth = parse("x0*x2+0.79*x3+0.33+(1.6*x1-0.8)*sqrt(x3*(0.814-x0))").unwrap();
    let y = Columns::new(&train).eval(&truth);
    let law = propose(&train, &y).unwrap();
    assert!(fvu(&test.eval(&law), &test.eval(&truth)).unwrap() < 1e-21, "{law}");
}

#[test]
fn steep_exponential_preserves_the_small_tail() {
    let x = sample(124, 41., 360);
    let truth = parse("2.72-3.1*exp(-0.67*x3)").unwrap();
    let mut y = Columns::new(&x).eval(&truth);
    let fitted = propose(&x, &y).unwrap();
    let fresh = Columns::new(&sample(641, 46., 151));
    for (p, t) in fresh.eval(&fitted).iter().zip(fresh.eval(&truth)) {
        assert!((p - t).abs() <= 1e-11 * (1. + t.abs()));
    }
    let small = y.iter().position(|v| v.abs() < 3.).unwrap();
    y[small] += 0.01;
    assert!(propose(&x, &y).is_none());
}

#[test]
fn log_argument_and_rational_context_are_fitted_together() {
    let sample_valid = |seed, width| {
        let x = sample(seed, width, 850);
        let valid: Vec<_> = (0..x.rows()).filter(|&i| x[(i, 0)] + 1.8 * x[(i, 3)] > 0.).collect();
        x.select_rows(&valid)
    };
    let train = sample_valid(983, 6.);
    let test = Columns::new(&sample_valid(537, 12.));
    let truth = parse("(0.14*x1-1.42+0.74*log(x0+1.8*x3))/(x3*(x3+0.155))").unwrap();
    let y = Columns::new(&train).eval(&truth);
    let law = propose(&train, &y).unwrap();
    assert!(fvu(&test.eval(&law), &test.eval(&truth)).unwrap() < 1e-19, "{law}");
}
