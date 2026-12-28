use super::*;
use eqfind_core::expr::parse;
use eqfind_npyrand::Generator;

fn transfer(law: &str, widths: &[f64]) {
    let draw = |seed, scale: f64| {
        let d = widths.len();
        let mut v = Generator::new(seed).uniform_vec(-scale, scale, d * 384);
        for (u, w) in v.iter_mut().zip(widths.iter().cycle()) {
            *u *= w;
        }
        Mat::from_vec(384, d, v)
    };
    let truth = parse(law).unwrap();
    let x = draw(29037, 1.);
    let mut y = Columns::new(&x).eval(&truth);
    let inferred = propose(&x, &y).unwrap_or_else(|| panic!("lost {law}"));
    let test = Columns::new(&draw(69023, 1.56));
    let error = fvu(&test.eval(&inferred), &test.eval(&truth)).unwrap();
    assert!(error < 1e-14, "{inferred}: FVU {error}");
    y[182] += 0.173;
    assert!(propose(&x, &y).is_none());
}

#[test]
fn nonlinear_direction_with_new_scales_and_shift() {
    transfer("-1.6*sin(x3*(0.47-1.63*(x1+0.59*x0)**2)+0.4)", &[6., 6., 7., 8.]);
    transfer("0.15+1.6*cos(0.27+x1*(0.18+0.097*(x2-270*x0)**2))", &[0.054, 7., 21.]);
}

#[test]
fn monomial_rays_with_a_sloping_readout() {
    transfer("1.71+0.82*x0-1.4*cos(2.612*x3**4*x1**4)", &[6., 3., 1., 5.]);
    transfer("-0.8*x2+3.1*sin(6.34*x0*x1**3+0.63)", &[3., 4., 7.]);
}

#[test]
fn loaded_mixed_powers_and_zero_contacts() {
    let truth = parse("1.37*x1*cos(0.23+x3*(1.38*x5-0.77*x0+0.93*x4**4))").unwrap();
    let mut x = Mat::from_vec(400, 6, Generator::new(973).uniform_vec(-5., 5., 2400));
    for i in [0, 144, 399] {
        x[(i, 1)] = 0.;
    }
    let mut y = Columns::new(&x).eval(&truth);
    let law = propose(&x, &y).unwrap();
    let test = Columns::new(&Mat::from_vec(100, 6, Generator::new(172).uniform_vec(-9., 9., 600)));
    assert!(fvu(&test.eval(&law), &test.eval(&truth)).unwrap() < 1e-17, "{law}");
    y[399] += 0.1;
    assert!(propose(&x, &y).is_none());
}

#[test]
fn intersect_independent_curves() {
    transfer("0.87*sin(2.84*x2**3-3.1*x0**2-0.74)", &[5., 5., 5.]);
    transfer("1.7*cos(2.3*(x1-0.83)**2-1.6*(x2+0.48)**2)", &[6., 6., 6.]);
}
