use super::{Columns, Expr, Mat, constant, dot, dual_norm, fit, fvu, max_abs, median, norm, solve, wrap};
use eqfind_core::linalg::QrFactor;

mod envelopes;
mod pencil;
mod products;
mod waves;

#[derive(Clone, Copy, PartialEq)]
enum Primitive {
    Raw,
    Root,
    Log,
    Inverse,
    Sin,
    Cos,
    Exp,
}

impl Primitive {
    const PROFILE: [Self; 6] = [Self::Raw, Self::Root, Self::Log, Self::Inverse, Self::Sin, Self::Cos];
    const CHART: [Self; 6] = [Self::Raw, Self::Root, Self::Log, Self::Sin, Self::Cos, Self::Exp];

    fn eval(self, t: f64) -> f64 {
        match self {
            Self::Raw => t,
            Self::Root => t.abs().sqrt(),
            Self::Log => t.abs().ln(),
            Self::Inverse => 1. / t,
            Self::Sin => t.sin(),
            Self::Cos => t.cos(),
            Self::Exp => t.exp(),
        }
    }

    fn expr(self, t: &Expr) -> Expr {
        match self {
            Self::Raw => t.clone(),
            Self::Root => t.abs().sqrt(),
            Self::Log => t.abs().log(),
            Self::Inverse => t.powi(-1),
            Self::Sin => t.sin(),
            Self::Cos => t.cos(),
            Self::Exp => t.exp(),
        }
    }
}

fn replay(x: &Mat, y: &[f64], law: Expr) -> Option<Expr> {
    nominate(x, y, law, None)
}

fn nominate(x: &Mat, y: &[f64], law: Expr, phase: Option<&Expr>) -> Option<Expr> {
    let p = super::predict(&law, &Columns::new(x))?;
    let accurate = fvu(&p, y)? <= 1e-22;
    if !accurate && phase.is_none() {
        return None;
    }
    let floor = 1e-12 * median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
    let mut exceptions = 0;
    for (r, (&v, &t)) in p.iter().zip(y).enumerate() {
        let tol = 1e-10 * t.abs() + floor;
        if (v - t).abs() <= tol {
            continue;
        }
        exceptions += 1;
        let phase = phase?;
        if 100 * exceptions > y.len() {
            return None;
        }
        let row = x.row(r);
        let a = phase.eval_at(row);
        if ![a.next_down(), a.next_up()].into_iter().any(|u| u.is_finite() && (law.subs(phase, &Expr::float(u)).eval_at(row) - t).abs() <= tol) {
            return None;
        }
    }
    (accurate || exceptions != 0).then_some(law)
}

// The trailing coordinates of Qᵀy give the projection error. Most panels
// fail here, without forming R, normalizing columns or solving for weights.
fn relation(a: &Mat, y: &[f64]) -> Option<Vec<f64>> {
    let d = a.cols();
    if d >= y.len() || !a.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let factor = QrFactor::new(a);
    let mut c = y.to_vec();
    factor.apply_qt(&mut c);
    let error = norm(&c[d..]);
    let size = norm(y);
    if error > 1e-10 * size {
        return None;
    }
    let floor = 8. * error.max(4. * f64::EPSILON * size);
    let scale = a.col_norms();
    let mut r = factor.r();
    c.truncate(d);
    for i in (0..d).rev() {
        for (v, s) in r.row_mut(i)[i..].iter_mut().zip(&scale[i..]) {
            *v /= s;
        }
        if r[(i, i)].abs() < 1e-11 || !r[(i, i)].is_normal() {
            return None;
        }
        c[i] = (c[i] - dot(&r.row(i)[i + 1..], &c[i + 1..])) / r[(i, i)];
    }
    let mut work = vec![0.; c.len()];
    let keep: Vec<_> = (0..c.len()).filter(|&j| c[j].abs() > (1e-10 * size).max(floor * dual_norm(&r, j, &mut work))).collect();
    if keep.is_empty() {
        return None;
    }
    if keep.len() != c.len() {
        let beta = solve(&mut a.select_cols(&keep), y)?;
        c.fill(0.);
        for (j, b) in keep.into_iter().zip(beta) {
            c[j] = b;
        }
        return Some(c);
    }
    for (v, s) in c.iter_mut().zip(scale) {
        *v /= s;
    }
    Some(c)
}

fn sum(c: &[f64], term: impl Fn(usize) -> Expr) -> Expr {
    c.iter().enumerate().filter(|(_, v)| **v != 0.).fold(Expr::zero(), |law, (j, &v)| law + constant(v) * term(j))
}

fn germ(x: &Mat, y: &[f64], axis: usize, portable: bool) -> Option<Expr> {
    let mut order: Vec<_> = (0..y.len()).collect();
    order.sort_unstable_by(|&i, &j| x[(i, axis)].total_cmp(&x[(j, axis)]));
    for reciprocal in [false, true] {
        let phase = |i: usize| if reciprocal { (1. / y[i]).atan() } else { y[i].atan() };
        let at = (0..order.len()).min_by(|&i, &j| phase(order[i]).abs().total_cmp(&phase(order[j]).abs()))?;
        if phase(order[at]).abs() > 1e-3 {
            continue;
        }
        for dir in [1_isize, -1] {
            let point = |k| order[at.wrapping_add_signed(dir * k)];
            if at.wrapping_add_signed(7 * dir) >= order.len() || phase(point(7)).abs() > 0.5 {
                continue;
            }
            for degree in 2..=12 {
                let root = |k| phase(point(k)).abs().powf(1. / f64::from(degree));
                let x0 = |k| x[(point(k), axis)];
                let slope = (root(7) - root(1)) / (x0(7) - x0(1));
                let center = x0(1) - root(1) / slope;
                if !(2..7).all(|k| ((x0(k) - center) * slope - root(k)).abs() < 1e-8 * root(k)) {
                    continue;
                }
                let gain = phase(point(7)).signum() * slope.powi(degree);
                let Some([gain, center]) = fit(y.len(), 3, [gain, center], |i, [g, h]| {
                    let t = x[(i, axis)] - h;
                    let v = t.powi(degree);
                    (wrap(phase(i) - g * v), [v, -g * f64::from(degree) * t.powi(degree - 1)])
                }) else {
                    continue;
                };
                let center = if center.abs() < 1e-11 * (x0(7) - x0(1)).abs() { 0. } else { center };
                let base = Expr::sym(axis) - constant(center);
                for (idx, power) in [base.powi(i64::from(degree)), base.pow(&Expr::float(f64::from(degree)))].into_iter().enumerate() {
                    let phase = (portable && idx == 1 && (3..=10).contains(&degree)).then_some(&power);
                    let p = constant(gain) * &power;
                    for arg in [p.clone(), p.expand()] {
                        let wave = arg.tan();
                        let law = if reciprocal { wave.powi(-1) } else { wave };
                        if let Some(e) = nominate(x, y, law, phase) {
                            return Some(e);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = 3 * y.len() / 4;
    if x.cols() != 1 || n < 24 || !y[..n].iter().any(|v| v.abs() < 1e-10 || v.abs() > 1e3) {
        return None;
    }
    germ(&Mat::from_vec(n, 1, x.as_slice()[..n].to_vec()), &y[..n], 0, false)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 32 || x.cols() == 0 {
        return None;
    }
    let peak = max_abs(y);
    if y.iter().all(|&v| v >= 0.)
        && (y.contains(&0.) || y.iter().filter(|&&v| v == 1.).count() >= 4)
        && y.iter().any(|&v| v > 1e-8 && (v - 1.).abs() > 0.01)
        && let Some(e) = envelopes::nested(x, y)
    {
        return Some(e);
    }
    let extreme = !(1e-12..=1e12).contains(&peak);
    let wide = y.iter().any(|v| v.abs() < 1e-6 * peak);
    if extreme || wide {
        let law = envelopes::exponential(x, y);
        if law.is_some() || extreme && (wide || peak == 0.) {
            return law;
        }
        if extreme {
            // A change of measurement units alone can produce extreme
            // labels. Fit in relative units and replay in the original ones.
            let z: Vec<_> = y.iter().map(|t| t / peak).collect();
            return replay(x, y, Expr::float(peak) * propose(x, &z)?);
        }
    }
    if x.cols() >= 2
        && let Some(e) = waves::projections(x, y, peak)
    {
        return Some(e);
    }
    if (peak > 1e3 || y.iter().any(|v| v.abs() < 1e-10)) && (x.cols() == 1 || peak > 1. && y.iter().any(|v| v.abs() < 1e-6)) {
        for axis in 0..x.cols() {
            if let Some(e) = germ(x, y, axis, true) {
                return Some(e);
            }
        }
    }
    if x.cols() > 10 || max_abs(x.as_slice()) < 64. {
        return None;
    }
    for i in 0..x.cols() {
        if let Some(e) = waves::clocks(x, y, i, peak) {
            return Some(e);
        }
    }
    if let Some(e) = products::powers(x, y) {
        return Some(e);
    }
    if x.cols() >= 2
        && let Some(e) = products::products(x, y)
    {
        return Some(e);
    }
    for i in 0..x.cols() {
        if !x.col_iter(i).any(|v| v.abs() >= 64.) {
            continue;
        }
        for j in 0..x.cols() {
            if i == j {
                continue;
            }
            if let Some(e) = pencil::surface(x, y, i, j) {
                return Some(e);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn sample(seed: u64, d: usize, transform: impl Fn(usize, f64) -> f64) -> Mat {
        let mut data = Generator::new(seed).uniform_vec(0., 1., 384 * d);
        for (i, v) in data.iter_mut().enumerate() {
            *v = transform(i % d, *v);
        }
        Mat::from_vec(384, d, data)
    }

    #[test]
    fn shared_factor_survives_a_squaring_overflow() {
        let mut rng = Generator::new(8142);
        let axes = rng.choice(4, 4, false);
        let gain = rng.uniform_vec(0.35, 1.4, 6);
        let draw = |seed, start| {
            sample(seed, 4, |j, t| {
                if j == axes[0] {
                    start + 7. * t
                } else if j == axes[1] {
                    60. + 180. * t
                } else {
                    t
                }
            })
        };
        let response = |x: &Mat| {
            x.row_iter()
                .map(|row| {
                    let t = row[axes[0]];
                    let s = row[axes[1]];
                    let z = t.exp() / s;
                    (gain[0] * z + gain[1] * t.sin() / s + gain[2] / (z + gain[3] * t.sqrt())) / (1. + gain[4] * s.cos() / s + gain[5] * t.cos() / s)
                })
                .collect::<Vec<_>>()
        };
        let x = draw(810, 1.);
        let mut y = response(&x);
        let model = propose(&x, &y).unwrap();
        let distant = draw(156, 375.);
        assert!(replay(&distant, &response(&distant), model).is_some());
        y[255] *= 1.003;
        assert!(propose(&x, &y).is_none());
    }

    fn transfer(d: usize, transform: impl Fn(usize, f64) -> f64, text: &str) {
        let train = sample(775, d, &transform);
        let test = sample(157, d, transform);
        let truth = parse(text).unwrap();
        let y = Columns::new(&train).eval(&truth);
        let law = propose(&train, &y).unwrap_or_else(|| panic!("lost {text}"));
        let expected = Columns::new(&test).eval(&truth);
        assert!(replay(&test, &expected, law.clone()).is_some(), "{law}");
    }

    #[test]
    fn overflow_divisor_preserves_the_zero_branch() {
        let draw = |seed| sample(seed, 3, |j, t| if j == 1 { 240. + 270. * t } else { 60. + 430. * t });
        let response = |x: &Mat| x.row_iter().map(|r| r[2] * (0.75 * r[2] - r[0].ln()) / (2. * r[1]).exp()).collect::<Vec<_>>();
        let train = draw(205);
        let mut y = response(&train);
        let law = propose(&train, &y).unwrap();
        let test = draw(220);
        assert!(replay(&test, &response(&test), law).is_some());
        let at = y.iter().position(|v| *v == 0.).unwrap();
        y[at] = 1e-306;
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn a_product_in_the_divisor_overflows_before_its_reciprocal_disappears() {
        let draw = |seed| {
            sample(seed, 3, |j, t| match j {
                0 => 40. + 100. * t,
                1 => 310. + 480. * t,
                _ => 560. + 280. * t,
            })
        };
        for divide in [true, false] {
            let target =
                |x: &Mat| x.row_iter().map(|r| if divide { 0.64 * r[0] / (r[1].exp() * r[2]) } else { 0.64 * r[0] * (-r[1]).exp() / r[2] }).collect::<Vec<_>>();
            let x = draw(81051);
            let model = crate::dispatch::attempt(&x, &target(&x), false).unwrap().expression;
            let fresh = draw(81117);
            let predicted = Columns::new(&fresh).eval(&model);
            assert!(
                predicted.iter().zip(target(&fresh)).all(|(&p, y)| (p == 0.) == (y == 0.) && (p - y).abs() <= 1e-11 * y.abs() + 8. * f64::from_bits(1)),
                "{model}"
            );
        }
    }

    #[test]
    fn saturated_powers_need_an_identifiable_interior() {
        let transform = |j, t: f64| match j {
            0 => 0.2 + 5.8 * t,
            1 => 3. * t,
            _ => (t - 0.5).signum() * (0.15 + 11. * (t - 0.5).abs()),
        };
        transfer(3, transform, "exp(0.034*exp(-1.25*x2*x0*log(x0+1.5))/x2)");
        let x = sample(717, 3, transform);
        let y: Vec<_> = x.col_iter(2).map(|t| if t < 0. { 0. } else { 1. }).collect();
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn angular_germ_unwraps_distant_turns_without_a_suffix() {
        let draw = |seed| sample(seed, 1, |_, t| 4. * t - 2.);
        let train = draw(311);
        let truth = parse("tan(1.5*(x0+0.25)**7)").unwrap();
        let mut y = Columns::new(&train).eval(&truth);
        let law = propose(&train, &y).unwrap();
        let n = 3 * y.len() / 4;
        y[n..].fill(-1.);
        let prefix = predict(&train, &y).unwrap();
        let test = draw(144);
        let expected = Columns::new(&test).eval(&truth);
        for law in [law, prefix] {
            assert!(replay(&test, &expected, law).is_some());
        }
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn transformed_axes_and_logarithmic_divisors_transfer() {
        transfer(
            2,
            |j, t| if j == 0 { 1.2 + 7. * t } else { 45. + 300. * t },
            "(1.75*exp(x0)-3*cos(x0)+2*x1/(exp(x0)/x1+0.5*log(x0)))/(x1-1.5*log(x1)+2*sin(x0)-cos(x0))",
        );
        transfer(2, |j, t| if j == 0 { 80. * t } else { -20. + 7. * t }, "exp(2.813*x1)*(2.2*sqrt(-x1)+0.4*sin(x1)-0.25*cos(x1))");
        transfer(2, |_, t| 160. + 240. * t, "2*x1*cos(exp(x1))-0.75*sin(exp(x1))+log(x1)");
        transfer(2, |_, t| 380. + 470. * t, "2*x1**2-x1*sqrt(x1)+4*x1*cos(sqrt(x1))+0.5*sin(sqrt(x1))**2");
    }

    #[test]
    fn distant_log_trend_is_not_a_polynomially_modulated_wave() {
        let x = sample(43, 1, |_, t| 800. + 160. * t);
        let law = parse("2*x0-log(x0)-2.4").unwrap();
        let y = Columns::new(&x).eval(&law);
        let model = crate::dispatch::attempt(&x, &y, false).unwrap();
        let test = sample(39, 1, |_, t| 3. + 14. * t);
        assert!(replay(&test, &Columns::new(&test).eval(&law), model.expression).is_some());
    }

    #[test]
    fn weak_transverse_terms_survive_the_leading_product() {
        transfer(
            3,
            |j, t| match j {
                0 => -440. - 320. * t,
                1 => 110. + 220. * t,
                _ => 40. * t - 20.,
            },
            "(x2+0.5*x1/x0)*(2*x0+3*cos(x1+x2)-sqrt(x1)/x0)",
        );
        transfer(
            3,
            |j, t| match j {
                0 => 35. + 40. * t,
                1 => 1. + 9. * t,
                _ => 750. + 130. * t,
            },
            "x1**2/x2*(3+1.5*x1/(x2*sqrt(x0)))",
        );
    }

    #[test]
    fn fractional_elasticities_resolve_weighted_angular_projections() {
        transfer(
            6,
            |j, t| match j {
                0 => 0.005 + 6. * t * t,
                2 | 5 => 0.1 + 17. * t,
                _ => 0.01 + 5. * t,
            },
            "x4**2/(x0**3*(x3*cos(x2+x5)**2+1.2*x1*cos(x5)**2))",
        );
    }

    #[test]
    fn only_a_sparse_witnessed_phase_error_can_be_nominated() {
        let x = sample(851, 2, |_, t| -100. - 80. * t);
        let truth = parse("cos(exp(-x1))+log(Abs(sin(x1)))-cos(x1)").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let neighbor = |r| {
            let t = -x[(r, 1)];
            t.exp().next_up().cos() + t.sin().abs().ln() - t.cos()
        };
        y[4] = neighbor(4);
        let law = propose(&x, &y).unwrap();
        let test = sample(805, 2, |_, t| -140. - 50. * t);
        assert!(replay(&test, &Columns::new(&test).eval(&truth), law).is_some());
        y[4] += 0.01;
        assert!(propose(&x, &y).is_none());
        for r in [4, 101, 175, 253] {
            y[r] = neighbor(r);
        }
        assert!(propose(&x, &y).is_none());
    }
}
