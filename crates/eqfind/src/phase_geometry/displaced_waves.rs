use super::{Columns, Expr, Mat, PI, all_finite, constant, dot, fvu, max_abs, median, norm, predict as evaluate, solve, spectrum, wrap};

mod arcs;
mod carriers;
mod turns;

struct Curve {
    x: Mat,
    y: Vec<f64>,
    scale: f64,
    reversals: usize,
}

impl Curve {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        if x.cols() != 1 || x.rows() != y.len() || y.len() < 80 || !all_finite(y) || !all_finite(x.as_slice()) {
            return None;
        }
        let mut order: Vec<_> = (0..y.len()).collect();
        order.sort_unstable_by(|&i, &j| x[(i, 0)].total_cmp(&x[(j, 0)]));
        let x = Mat::from_fn(y.len(), 1, |i, _| x[(order[i], 0)]);
        let y: Vec<_> = order.iter().map(|&i| y[i]).collect();
        let scale = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let reversals = y.windows(3).filter(|w| (w[1] - w[0]) * (w[2] - w[1]) < 0.).count();
        (reversals >= 2 && (1e-60..=1e60).contains(&scale) && x[(0, 0)] < x[(y.len() - 1, 0)]).then_some(Self { x, y, scale, reversals })
    }

    fn t(&self) -> &[f64] {
        self.x.as_slice()
    }

    fn replay(&self, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        let cols = Columns::new(&self.x);
        for number in [short as fn(f64) -> Expr, clean, Expr::float] {
            let expr = law(number);
            let Some(v) = evaluate(&expr, &cols) else { continue };
            if fvu(&v, &self.y).is_some_and(|e| e <= 1e-22) && v.iter().zip(&self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * self.scale.min(1.))
            {
                return Some(expr);
            }
        }
        None
    }
}

fn clean(t: f64) -> Expr {
    if t.abs() < 1e-12 { Expr::zero() } else { constant(t) }
}

fn short(t: f64) -> Expr {
    let mut m = 1.;
    for _ in 0..=8 {
        let q = (t * m).round() / m;
        if (q - t).abs() < 1e-9 {
            return constant(q);
        }
        m *= 10.;
    }
    constant(t)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let curve = Curve::new(x, y)?;
    arcs::identify(&curve).or_else(|| carriers::identify(&curve))
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    turns::identify(&Curve::new(x, y)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(law: &str, lo: f64, hi: f64, long: bool) {
        let truth = parse(law).unwrap();
        let draw = |seed, n, upper| Mat::from_vec(n, 1, Generator::new(seed).uniform_vec(lo, upper, n));
        let x = draw(731, if long { 306 } else { 390 }, hi);
        let mut y = Columns::new(&x).eval(&truth);
        let search = if long { predict } else { propose };
        let expr = search(&x, &y).unwrap_or_else(|| panic!("missed {law}"));
        let future = Columns::new(&draw(714, 103, hi + 0.13 * (hi - lo)));
        let err = fvu(&future.eval(&expr), &future.eval(&truth)).unwrap();
        assert!(err < if long { 1e-13 } else { 1e-18 }, "{expr}, FVU {err}");
        y[110] += 0.17 * y[110].abs().max(0.01);
        assert!(search(&x, &y).is_none(), "accepted corruption of {law}");
    }

    #[test]
    fn projective_and_reflected_clocks() {
        transfer("tan(tan(0.73*x0-0.42))", -4.6, 4.2, false);
        transfer("tan((1.37*x0-0.44)/(x0-2.37))**2", -1.2, 4.1, false);
        transfer("x0*tan(Abs(0.84*x0**3-1.2*x0+0.09))", -3.2, 3.8, false);
        transfer("sin(tan(1.71*x0**(5/2)+0.23))", 0.16, 3.75, false);
        transfer("1.83*cos(1/tan(0.61*x0**(7/2)))", 0.3, 3.5, false);
    }

    #[test]
    fn affine_tangent_and_unknown_log_frequency() {
        transfer("0.38-1.21*x0+1.6*tan(0.3-0.74*x0**(3/2)-1.21*x0**2)", 0.05, 4.1, false);
        transfer("0.08*x0**2-0.4*x0+2.7*cos(4.41*log(x0)-0.37)", 0.014, 6.3, false);
        transfer("sqrt(x0)*(1.7+0.5/x0-0.9*cos(x0*(x0-2.19)))", 41., 153., false);
    }

    #[test]
    fn mixed_clock_loadings_and_real_jumps() {
        transfer("-0.63*sqrt(x0)+1.2*atan(1/sin(x0))/x0", 0.15, 8.5, false);
        transfer("sin(x0)*cos(log(x0))*(0.6*cos(x0)-1.37*sin(log(x0)))", 4., 152., false);
        transfer("-1.3*sin(x0)*cos(log(log(x0))/log(x0))*log(x0)**2/x0", 8., 87., false);
    }

    #[test]
    fn long_turn_predictions_are_challenged_separately() {
        transfer("sin((x0*(0.82*x0-1.3))**5)", -4.1, 4.4, true);
        transfer("1.41*sin((0.07+x0*(0.39*x0-0.64))**3)", -4.1, 4.4, true);
        transfer("2.7*x0**2-1.4*x0+0.021+(0.005-1.73*x0)*sin(x0*(15723.83*x0-0.76)+0.3)", -2.5, 2.4, true);
    }
}
