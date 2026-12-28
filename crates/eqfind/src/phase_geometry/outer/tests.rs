use super::*;
use eqfind_core::{Columns, check::fvu, expr::parse};
use eqfind_npyrand::Generator;

fn sample(seed: u64, radius: f64) -> Mat {
    let mut x = Mat::from_vec(400, 4, Generator::new(seed).uniform_vec(-radius, radius, 1600));
    for i in 0..400 {
        x[(i, 3)] /= radius;
    }
    x
}

#[test]
fn a_shared_child_survives_unknown_outer_operations() {
    let train = sample(17514, 6.);
    let cols = Columns::new(&train);
    let new = Columns::new(&sample(27311, 9.));
    for target in [
        "(1.7*x0-0.8*x2+0.5+0.16*asin(x3**3))/x1",
        "x1/(1.7*x0-0.8*x2+0.5+0.16*asin(x3**3))",
        "exp(0.7*x2+0.5+0.16*asin(x3**3))",
        "x1/(x2*(3.52*x1-1.6*sin(3.21*x0+2.17*x2)))",
        "x2+0.74*x1-2.67*tan(1.07*x0/x2+0.14)",
        "0.78*tan(1.29*x2-2.4*x0)/(x1-0.19)",
        "x1/(x0-0.1*x1+0.73*cos(tan(x2/x0)+0.4))",
    ] {
        let law = parse(target).unwrap();
        let y = cols.eval(&law);
        let model = propose(&train, &y).unwrap_or_else(|| panic!("no law for {target}"));
        let error = fvu(&new.eval(&model), &new.eval(&law)).unwrap();
        assert!(error < 1e-18, "{target} -> {model}, {error}");
    }
}

#[test]
fn joint_fractional_parent_does_not_require_a_known_denominator() {
    let train = sample(2107, 4.);
    let truth = parse("x2**4/(1.2+x2**4)+0.4*x0**4/(0.7+x0**4)").unwrap();
    let y = Columns::new(&train).eval(&truth);
    let law = propose(&train, &y).unwrap();
    let other = Columns::new(&sample(451, 7.));
    assert!(fvu(&other.eval(&law), &other.eval(&truth)).unwrap() < 1e-18, "{law}");
}

#[test]
fn curved_descendants_recover_the_small_correction_on_wider_inputs() {
    let train = sample(36443, 6.);
    let new = Columns::new(&sample(932, 12.));
    for text in ["1.15*x1**2-2.73*cos(2.07*sin(2.91*x0))", "3.4*sin(1.71*sin(1.52*x0*x1/x2**2))", "2.87*x0-1.42*x2+(x0+2.7*x1)*sin(2.46*x2)"] {
        let truth = parse(text).unwrap();
        let y = Columns::new(&train).eval(&truth);
        let fit = propose(&train, &y).unwrap_or_else(|| panic!("no fit for {text}"));
        let err = fvu(&new.eval(&fit), &new.eval(&truth)).unwrap();
        assert!(err < 1e-18, "{text} -> {fit}: {err}");
    }
}

#[test]
fn both_sides_of_the_unknown_context_can_share_the_same_child() {
    let train = sample(8445, 4.);
    let new = Columns::new(&sample(831, 8.));
    for text in [
        "(3+x1-2.1*x2+(x0+1.2)*sin(tan(x1*x2)))/(1+x1+0.9*sin(tan(x1*x2)))",
        "(x0+0.5*x2*asin(x3**3))/(1+0.4*x1-1.2*asin(x3**3))",
        "exp((x1+0.7*cos(x0)+x2*sin(x0))/(8.43+0.75*x3*cos(x0)))",
    ] {
        let truth = parse(text).unwrap();
        let mut y = Columns::new(&train).eval(&truth);
        let fit = propose(&train, &y).unwrap_or_else(|| panic!("missing {text}"));
        let err = fvu(&new.eval(&fit), &new.eval(&truth)).unwrap();
        assert!(err < 1e-18, "{text} -> {fit}: {err}");
        y[307] *= -1.;
        assert!(propose(&train, &y).is_none());
    }
}

#[test]
fn log_of_a_sum_recovers_the_inner_pole_rate() {
    let x = sample(1504, 8.);
    let fun = |u: f64| 0.38 * u + 0.44 * (1.9 * u).tan();
    let valid = |x: Mat| {
        let keep: Vec<_> = (0..x.rows()).filter(|&i| fun(x[(i, 1)]) > 0.).collect();
        x.select_rows(&keep)
    };
    let train = valid(x);
    let truth = parse("1.9*x2+3.1*log(0.38*x1+0.44*tan(1.9*x1))+4.35").unwrap();
    let y = Columns::new(&train).eval(&truth);
    let fit = propose(&train, &y).unwrap();
    let new = Columns::new(&valid(sample(716, 11.)));
    assert!(fvu(&new.eval(&fit), &new.eval(&truth)).unwrap() < 1e-18, "{fit}");
}

#[test]
fn an_extreme_reading_does_not_hide_an_error_on_an_ordinary_row() {
    let mut x = sample(19809, 4.);
    let law = parse("exp((0.3*x0*x1*tan(x2)+x0-x3)/(x1*(x3+2)))").unwrap();
    for i in 0..x.rows() {
        x[(i, 2)] *= 0.29;
        x[(i, 1)] = 0.1 + x[(i, 1)].abs();
    }
    x.row_mut(0).copy_from_slice(&[4., 0.0025, 0.2, 0.7]);
    x.row_mut(1).copy_from_slice(&[-4., 0.001, 0.1, 0.4]);
    let cols = Columns::new(&x);
    let mut y = cols.eval(&law);
    assert!(y[0] > 1e150 && y[1] == 0.);
    let fit = propose(&x, &y).unwrap();
    let pred = cols.eval(&fit);
    assert!(pred.iter().zip(&y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs()));
    y[101] *= 0.999;
    assert!(propose(&x, &y).is_none());
}

#[test]
fn clock_and_context_are_unknown_on_both_sides_of_the_fraction() {
    let train = sample(17433, 7.);
    let new = Columns::new(&sample(501, 12.));
    for text in ["2.7+1.84*sin(4.82*x2+0.21)/(x0*x1)", "0.61-1.42*tan(2.12*x0)/(x2*(x1-0.18*x2))"] {
        let truth = parse(text).unwrap();
        let mut y = Columns::new(&train).eval(&truth);
        let law = moving::recover(&train, &y).unwrap_or_else(|| panic!("lost {text}"));
        assert!(fvu(&new.eval(&law), &new.eval(&truth)).unwrap() < 1e-16, "{law}");
        y[331] += 0.02;
        assert!(moving::recover(&train, &y).is_none());
    }
}

#[test]
fn two_free_logarithmic_edges_and_a_bypass() {
    let draw = |seed, r| {
        let x = sample(seed, r);
        let rows: Vec<_> = (0..x.rows()).filter(|&i| !(-1.32..=0.56).contains(&x[(i, 2)])).collect();
        x.select_rows(&rows)
    };
    let x = draw(27, 7.);
    let truth = parse("0.54*x1-1.24*sin(3.21*log((x2+1.32)*(x2-0.56))+0.52)").unwrap();
    let y = Columns::new(&x).eval(&truth);
    let law = mellin::recover(&Panel::new(&x), &y).unwrap();
    let new = Columns::new(&draw(238, 12.));
    assert!(fvu(&new.eval(&law), &new.eval(&truth)).unwrap() < 1e-19, "{law}");
}

#[test]
fn pair_behind_a_fold_transfers_across_sign_changes() {
    let x = sample(2043, 1.);
    let truth = parse("cos(2.17*exp(sin(x2))-1.4*x0*x1/cos(x3)-0.25)").unwrap();
    let mut y = Columns::new(&x).eval(&truth);
    let panel = Panel::new(&x);
    let law = chords::recover(&panel, &y).unwrap();
    let new = Columns::new(&sample(1819, 1.3));
    assert!(fvu(&new.eval(&law), &new.eval(&truth)).unwrap() < 1e-20, "{law}");
    y[352] *= -1.;
    assert!(chords::recover(&panel, &y).is_none());
}

#[test]
fn an_inactive_exponential_selects_neither_the_gain_nor_the_sign() {
    let x = sample(721, 6.);
    let truth = parse("x2*(0.374-2.25*exp(1.7*x0*x1+0.32*x0**3*x2*x3))").unwrap();
    let mut y = Columns::new(&x).eval(&truth);
    let law = activation::displaced(&x, &y).unwrap();
    let new = Columns::new(&sample(49, 6.3));
    assert!(new.eval(&law).iter().zip(new.eval(&truth)).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs()));
    let ordinary = y.iter().position(|v| v.abs() < 1.).unwrap();
    y[ordinary] += 0.01;
    assert!(activation::displaced(&x, &y).is_none());
}

#[test]
fn log_gain_and_competing_child_are_recovered_together() {
    let x = sample(12473, 9.);
    let truth = parse("2.06*log(exp(5.2*x2-2.8*x0+0.37)+0.4*log(Abs(x1))+7.1)").unwrap();
    let y = Columns::new(&x).eval(&truth);
    let law = activation::ramp(&x, &y).unwrap();
    let new = Columns::new(&sample(1363, 12.));
    assert!(fvu(&new.eval(&law), &new.eval(&truth)).unwrap() < 1e-20, "{law}");
}
