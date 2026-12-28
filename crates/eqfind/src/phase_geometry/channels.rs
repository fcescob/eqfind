use super::{Atom, Expr, Mat, PI, all_finite, axpy, dot, finish, fit, lstsq_gelsy, max_abs, median, norm, solve, with_trend};

mod envelope;
mod exponential;
mod loaded;
mod logarithm;
mod meromorphic;
mod pencil;
mod power_sum;
mod sidebands;
mod vanishing;

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    size: f64,
}

impl Data<'_> {
    fn finish(&self, build: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        finish(self.x, self.y, self.size, build)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=6).contains(&x.cols()) || x.rows() != y.len() || x.rows() < 96 {
        return None;
    }
    let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !size.is_normal() {
        return None;
    }
    let data = Data { x, y, size };
    exponential::recover(&data)
        .or_else(|| logarithm::recover(&data))
        .or_else(|| meromorphic::recover(&data))
        .or_else(|| exponential::folded(&data))
        .or_else(|| envelope::recover(&data))
        .or_else(|| loaded::recover(&data))
        .or_else(|| pencil::recover(&data))
        .or_else(|| sidebands::recover(&data))
        .or_else(|| vanishing::recover(&data))
        .or_else(|| power_sum::recover(&data))
}

pub(super) fn unwrapped(x: &Mat, y: &[f64], gain: f64, hits: &[(usize, f64)]) -> Option<Expr> {
    let data = Data { x, y, size: median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()) };
    power_sum::unwrapped(&data, gain, hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(f: fn(&Data<'_>) -> Option<Expr>, law: &str) {
        let draw = |seed, r: f64| Mat::from_vec(400, 4, Generator::new(seed).uniform_vec(-r, r, 1600));
        let x = draw(1837, 7.);
        let truth = parse(law).unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        let model = f(&Data { x: &x, y: &y, size }).unwrap_or_else(|| panic!("lost {law}"));
        let test = Columns::new(&draw(9671, 11.));
        let err = fvu(&test.eval(&model), &test.eval(&truth)).unwrap();
        assert!(err < 1e-16, "{model}, error {err}");
        y[391] += 0.31;
        assert!(f(&Data { x: &x, y: &y, size }).is_none());
    }

    #[test]
    fn separate_denominator_and_numerator_clocks() {
        transfer(pencil::recover, "(1.3*sin(3.41*x2)+0.4)/(0.87+cos(1.82*x3))");
        transfer(pencil::recover, "(1.1+cos(2.07*x0-0.24))*(2.2*sin(3.21*x2)+0.48)");
    }

    #[test]
    fn three_independent_rates_move_together() {
        transfer(pencil::recover, "1.43*sin(2.77*x3)+1.08*cos(4.1*x0+0.29)-1.81*sin(1.47*x1)-0.25");
    }

    #[test]
    fn envelope_and_modulator_have_different_scales() {
        transfer(envelope::recover, "x0/(2.1*x1+0.78*cos(1.39*x3/cos(2.7*x1)))");
        transfer(envelope::recover, "-1.6*x2+2.32*x0*cos(3.55*x3-4.11*sin(2.4*x3))");
    }

    #[test]
    fn exposure_in_a_moving_denominator() {
        transfer(exponential::recover, "x1/(2.2*x2-0.71*x0*exp(4.2*x3)-1.2)");
    }

    #[test]
    fn a_power_in_the_numerator_changes_the_visible_growth_rate() {
        transfer(exponential::recover, "x3**2/(2.1*x3-1.6*x2*exp(3.84*x1))");
    }

    #[test]
    fn poles_expose_a_hidden_polynomial_or_an_exponential() {
        transfer(meromorphic::recover, "x2/(x3*(0.8*x2**2+1.18*tan(2.83*x1-0.18)))");
        transfer(meromorphic::recover, "1.2+x0/(0.85*exp(3.65*x1)+0.91*tan(2.47*x1+0.12))");
    }

    #[test]
    fn recover_the_logarithmic_center_in_reciprocal_units() {
        transfer(logarithm::recover, "x0*x2/(1.73*log(Abs(log(Abs(x0))+11.2))-3.17)");
    }

    #[test]
    fn a_wave_can_be_its_own_amplitude_coordinate() {
        transfer(loaded::recover, "x3*(2.3*x0*sin(1.47*x0+0.38)-1.2*cos(3.21*x2-0.47))/x0");
        transfer(loaded::recover, "(3.45*cos(2.62*x3)+1.2*sin(1.42*x3-0.27))/x0+0.12");
    }

    #[test]
    fn a_denominator_can_load_its_own_wave() {
        transfer(pencil::recover, "(2.6+x3*sin(2.23*x1+0.3)+0.7*cos(2.17*x2-0.18))/(1.+1.2*sin(2.23*x1+0.3)+x2*cos(2.17*x2-0.18))");
        transfer(pencil::recover, "1.21*sin(1.59*x0*x2+0.24)/(1.31+cos(2.12*x0)-2.4*x1)");
    }

    #[test]
    fn reflected_harmonics_recover_a_hidden_coordinate() {
        transfer(sidebands::recover, "1.6*cos(2.1*sin(1.87*x0-0.24)-1.9*cos(1.43*x2+0.21)-0.47)");
        transfer(sidebands::recover, "1.7*sin(1.59*x2+2.11*cos(1.75*x1+0.22)-0.12)-2.48*x0");
    }

    #[test]
    fn remove_the_log_scale_before_recovering_two_phases() {
        transfer(sidebands::recover, "-2.31*log(Abs(sin(1.91*x1+0.28)-1.73*cos(1.47*x3-0.5)))+3.1*x0");
    }

    #[test]
    fn independent_clocks_meet_near_a_high_order_zero() {
        transfer(vanishing::recover, "1.7*tan((2.47*x2-0.18*x0**4)*sin(2.62*x3))");
    }

    #[test]
    fn a_powered_sum_has_both_small_contacts_and_long_turns() {
        transfer(power_sum::recover, "cos(3.21*(x0-0.72*x1+0.39/x1)**3.0)");
    }

    #[test]
    fn an_almost_invisible_power_determines_the_other_branch() {
        let draw = |seed, r| Mat::from_vec(400, 4, Generator::new(seed).uniform_vec(0.01, r, 1600));
        let x = draw(7122, 1.);
        let y0 = parse("cos(0.82*exp(1.7*x2)/(x3+x0)-1.21*x1**9)").unwrap();
        let y = Columns::new(&x).eval(&y0);
        let law = exponential::folded(&Data { x: &x, y: &y, size: 1. }).unwrap();
        let fresh = Columns::new(&draw(575, 1.3));
        assert!(fvu(&fresh.eval(&law), &fresh.eval(&y0)).unwrap() < 1e-18, "{law}");
    }
}
