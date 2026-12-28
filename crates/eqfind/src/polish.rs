use eqfind_core::constants::coefficient;
use eqfind_core::linalg::max_abs;
use eqfind_core::{Columns, Expr, Fun, Mat, Node, Num};
use rustc_hash::FxHashMap;

pub(super) mod linked;
mod structure;

pub(super) use structure::quartic;

// Algebraically equal exponential profiles can have different zero sets in
// binary64. A denominator can overflow before either reciprocal underflows.
// Require the order to explain every zero, not just a small global residual.
pub(super) fn censored(expr: &Expr, x: &Mat, y: &[f64]) -> Option<Expr> {
    if !y.contains(&0.) {
        return None;
    }
    let factors = expr.mul_args();
    let (i, phase) = factors.iter().enumerate().find_map(|(i, f)| match f.node() {
        Node::Fun(Fun::Exp, u) => Some((i, u)),
        _ => None,
    })?;
    let cols = Columns::new(x);
    let matches = |v: &[f64]| v.iter().zip(y).all(|(&p, &t)| (p == 0.) == (t == 0.));
    if matches(&cols.eval(expr)) {
        return None;
    }
    let exponential = (-phase).exp();
    let profile = Expr::product(factors[..i].iter().chain(&factors[i + 1..]).cloned());
    let (num, den) = profile.numer_denom();
    let orders = std::iter::once((profile, exponential.clone())).chain((!den.is_one()).then(|| (num, den * exponential)));
    // Two placements may predict exactly the same zero mask. Let the
    // rounding of the nonzero readings distinguish those orders as well.
    let mut best = None;
    let mut most = 0;
    let mut offer = |e: Expr, pred: &[f64]| {
        if !matches(pred) || !pred.iter().zip(y).all(|(&p, &t)| (p - t).abs() <= 1e-10 * t.abs() + 8. * f64::from_bits(1)) {
            return false;
        }
        let hits = pred.iter().zip(y).filter(|(p, t)| *p == *t).count();
        if best.is_none() || hits > most {
            best = Some(e);
            most = hits;
        }
        hits == y.len()
    };
    for (n, d) in orders {
        let divisor = Expr::raw(Node::Pow(d.clone(), Expr::int(-1)));
        let quotient = |v: Expr| Expr::raw(Node::Mul(Box::new([v, divisor.clone()])));
        let law = quotient(n.clone());
        let pred = cols.eval(&law);
        if !matches(&pred) {
            continue;
        }
        if offer(law, &pred) {
            break;
        }
        // Re-estimate a free amplitude on unsaturated readings without
        // cancelling or moving a factor through the overflowing product.
        let (c, shape) = n.coeff_rest();
        if c.is_float() {
            let gains: Vec<_> = cols
                .eval(&d)
                .into_iter()
                .zip(cols.eval(&shape))
                .zip(y)
                .filter(|((s, h), v)| v.is_normal() && h.is_normal() && s.is_normal())
                .map(|((s, h), &v)| v * s / h)
                .filter(|g| g.is_normal())
                .collect();
            if gains.len() >= 8 {
                let candidate = quotient(eqfind_core::constants::constant(eqfind_core::linalg::median(&gains)) * shape);
                let fit = cols.eval(&candidate);
                if offer(candidate, &fit) {
                    break;
                }
            }
        }
    }
    best
}

pub(super) fn structural(expr: &Expr) -> Option<Expr> {
    (expr.count_ops() <= 96).then(|| structure::propose(expr)).flatten()
}

const NEGLIGIBLE: f64 = 1e-9;
const INDISTINGUISHABLE: f64 = 1e-13;

pub(crate) fn prune(expr: &Expr, x: &Mat, y: &[f64]) -> Expr {
    prune_to(expr, &Columns::new(x), INDISTINGUISHABLE * max_abs(y))
}

fn prune_to(expr: &Expr, cols: &Columns, tolerance: f64) -> Expr {
    let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
    let reference = cols.eval(expr);
    if !finite(&reference) {
        return expr.clone();
    }
    let mut current = expr.clone();
    'again: loop {
        for sum in current.preorder().into_iter().filter(Expr::is_add) {
            let total = cols.eval(&sum);
            if !finite(&total) {
                continue;
            }
            let ceiling = NEGLIGIBLE * max_abs(&total);
            let terms = sum.add_args();
            for skip in 0..terms.len() {
                let values = cols.eval(&terms[skip]);
                if !(finite(&values) && max_abs(&values) <= ceiling) {
                    continue;
                }
                let rest = Expr::sum(terms.iter().enumerate().filter(|(i, _)| *i != skip).map(|(_, t)| t.clone()));
                let candidate = current.xreplace(&FxHashMap::from_iter([(sum.clone(), rest)]));
                let moved = cols.eval(&candidate);
                if finite(&moved) && moved.iter().zip(&reference).all(|(a, b)| (a - b).abs() <= tolerance) {
                    current = candidate;
                    continue 'again;
                }
            }
        }
        return current;
    }
}

// Inverse charts use magnitudes to propose a branch. Where both signs
// have been measured the fold is real evidence. On just one side prefer
// the simpler signed continuation. This is inference, not an identity
// for arbitrary user expressions.
fn orient(t: &Expr, cols: &Columns) -> Option<Expr> {
    let values = cols.eval(t);
    if values.iter().all(|&x| x >= 0.) {
        Some(t.clone())
    } else if values.iter().all(|&x| x <= 0.) {
        Some(-t)
    } else {
        None
    }
}

fn unfold_square(base: &Expr, power: &Expr, cols: &Columns) -> Option<Expr> {
    let p = power.as_rat()?;
    if p.denom() != 2 || p.numer().unsigned_abs() != 1 {
        return None;
    }
    let Node::Fun(Fun::Abs, radicand) = base.node() else {
        return None;
    };
    let factors = radicand.mul_args();
    for (i, t) in factors.iter().enumerate() {
        if let Node::Pow(u, exponent) = t.node()
            && let Some(n) = exponent.as_int()
            && n % 2 == 0
            && let Some(root) = orient(&u.powi(n / 2), cols)
        {
            let rest = Expr::product(factors.iter().enumerate().filter(|(j, _)| i != *j).map(|(_, x)| x.clone()));
            return Some(root.powi(p.numer() as i64) * rest.abs().pow(power));
        }
    }
    None
}

pub(super) fn continuation(expr: &Expr, x: &Mat) -> Expr {
    let cols = std::cell::OnceCell::new();
    let columns = || cols.get_or_init(|| Columns::new(x));
    let mut result = expr.clone();
    if expr.any(&|e| matches!(e.node(), Node::Fun(Fun::Abs, _))) {
        result = expr.transform(&|e| match e.node() {
            Node::Fun(Fun::Abs, t) => orient(t, columns()),
            // Do not strip the domain guards of logarithms or fractional
            // powers. A perfect square can leave the radical separately.
            Node::Fun(..) => Some(e.clone()),
            Node::Pow(base, p) if p.as_int().is_none() => Some(unfold_square(base, p, columns()).unwrap_or_else(|| e.clone())),
            _ => None,
        });
        // A single observed side does not decide the other side. If
        // unfolding merely trades a magnitude for a negation, retain
        // the original branch rather than breaking the tie by sign.
        if result != *expr && result.count_ops() >= expr.count_ops() {
            result = expr.clone();
        }
    }
    // Collect nested Laurent denominators before cancelling their common
    // factors. A chart using 1/x need not have an actual pole at x=0.
    if result.is_mul() && result.any(&|e| matches!(e.node(),Node::Pow(b,p) if b.is_add() && p.as_int()==Some(-1))) {
        let (num, den) = result.numer_denom();
        let reduced = num / den;
        if reduced.count_ops() < result.count_ops() {
            result = reduced;
        }
    }
    // Remove terms invisible even at the intermediate sum. Rebuilding
    // the parent symbolically can reorder a large phase before reduction.
    for sum in result.preorder().into_iter().filter(Expr::is_add) {
        let rest = prune_to(&sum, columns(), 0.);
        if rest != sum {
            result = crate::contact::substitute(&result, &sum, &rest);
        }
    }
    result
}

fn scale(sum: &Expr) -> Option<f64> {
    let coefficients: Vec<Num> = sum.add_args().iter().map(|term| term.coeff_rest().0).collect();
    if !coefficients.iter().any(|c| c.is_float()) {
        return None;
    }
    let lead = coefficients.iter().map(|c| c.to_f64().abs()).fold(0., f64::max);
    (lead.is_finite() && lead > 0. && lead != 1.).then_some(lead)
}

fn power_gauge(node: &Expr) -> Option<Expr> {
    let Node::Pow(base, exponent) = node.node() else { return None };
    let power = exponent.as_num()?.to_f64();
    let lead = scale(base).filter(|_| base.is_add())?;
    let outside = lead.powf(power);
    if !(outside.is_finite() && outside > 0.) {
        return None;
    }
    let inside = Expr::sum(base.add_args().iter().map(|term| {
        let (coefficient, rest) = term.coeff_rest();
        let ratio = coefficient.to_f64() / lead;
        if ratio == 1. {
            rest
        } else if ratio == -1. {
            -rest
        } else {
            Expr::float(ratio) * rest
        }
    }));
    Some(Expr::float(outside) * inside.pow(exponent))
}

fn log_gauge(node: &Expr) -> Option<Expr> {
    let terms = node.add_args();
    let Num::Float(constant) = terms.first()?.as_num()? else { return None };
    let mut logs = terms.iter().enumerate().filter_map(|(at, term)| {
        let (k, rest) = term.coeff_rest();
        match rest.node() {
            Node::Fun(Fun::Log, argument) => Some((at, k, argument.clone())),
            _ => None,
        }
    });
    let (at, k, argument) = logs.next()?;
    if logs.next().is_some() {
        return None;
    }
    let factor = coefficient((constant / k.to_f64()).exp())?;
    let merged = Expr::num(k) * (factor * argument).log();
    Some(Expr::sum(terms.iter().enumerate().skip(1).map(|(i, term)| if i == at { merged.clone() } else { term.clone() })))
}

pub(crate) fn gauge(expr: &Expr) -> Expr {
    let mut current = expr.clone();
    for _ in 0..64 {
        let found = current.preorder().into_iter().find_map(|node| power_gauge(&node).or_else(|| log_gauge(&node)).map(|new| (node, new)));
        let Some((old, new)) = found else { break };
        let next = current.xreplace(&FxHashMap::from_iter([(old, new)]));
        if next == current {
            break;
        }
        current = next;
    }
    current
}

#[cfg(test)]
mod tests {
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    use super::*;

    fn table(law: &str, d: usize) -> (Mat, Vec<f64>) {
        let x = Mat::from_vec(64, d, Generator::new(11).uniform_vec(0.4, 1.6, 64 * d));
        let y = Columns::new(&x).eval(&parse(law).unwrap());
        (x, y)
    }

    #[test]
    fn a_laurent_chart_can_have_a_regular_value_at_the_origin() {
        let (x, _) = table("x0", 1);
        let e = continuation(&parse("2/(x0*(3+1/x0))").unwrap(), &x);
        assert_eq!(e.eval_at(&[0.]), 2.);
        assert!(!e.eval_at(&[-1. / 3.]).is_finite());
    }

    #[test]
    fn a_square_inside_a_root_keeps_observed_sign_crossings() {
        let expr = parse("sqrt(Abs((x0-x1)**2/(2+x1)))").unwrap();
        let (mut x, _) = table("x0+x1", 2);
        let folded = continuation(&expr, &x);
        let point = [-2., 2.];
        assert_eq!(folded.eval_at(&point), 2.);
        for i in 0..x.rows() {
            x[(i, 0)] += 3.;
        }
        assert_eq!(continuation(&expr, &x).eval_at(&point), -2.);
        let log = parse("log(Abs(x0))").unwrap();
        assert_eq!(continuation(&log, &x).eval_at(&point), 2f64.ln());
    }

    #[test]
    fn a_one_sided_magnitude_needs_a_strictly_simpler_alternative() {
        let x = Mat::from_fn(80, 2, |i, j| if j == 0 { -2. - i as f64 / 80. } else { 2. + (31 * i % 81) as f64 });
        let e = parse("Abs(x0)/sqrt(x1)").unwrap();
        assert_eq!(continuation(&e, &x).eval_at(&[3., 4.]), 1.5);
        // With the opposite outside sign there is a genuinely shorter
        // signed function, not an additional negation.
        assert_eq!(continuation(&-e, &x).eval_at(&[3., 4.]), 1.5);
    }

    #[test]
    fn prune_only_an_unobserved_term_without_regrouping_the_carrier() {
        let mut x = Mat::from_fn(81, 2, |r, j| if j == 0 { -120. - r as f64 } else { 1.5 + r as f64 / 8. });
        let e = parse("cos(x0 - x1**2 + exp(x0))").unwrap();
        let law = continuation(&e, &x);
        assert_eq!(law.eval_at(&[2., 3.]), (-7f64).cos());
        x[(75, 0)] = -12.;
        let visible = continuation(&e, &x);
        assert_eq!(visible.eval_at(&[2., 3.]), e.eval_at(&[2., 3.]));
    }

    #[test]
    fn rounding_terms_go_and_the_law_stays() {
        let law = "-sin(0.6666666666666671*x0**2 + 0.3333333333333333*x0*x2 - 0.33333333333333337*x1*x2 - 1.5707963267948961)";
        let noisy = "-sin(0.6666666666666671*x0**2 + 0.3333333333333333*x0*x2 - 0.33333333333333337*x1*x2 - 1.5707963267948961 \
                     + 1.113025514895946e-16*exp(-1.209048971277044*x1/(x0 - 0.351906135271276)) \
                     - 3.0490751963350243e-17*log(1.0031851433563639*x2 - 0.004276642036186593)/(x0 - 0.018005598201340043)**2)";
        let (x, y) = table(law, 3);
        assert_eq!(prune(&parse(noisy).unwrap(), &x, &y), parse(law).unwrap());
    }

    #[test]
    fn a_small_term_the_readings_see_stays() {
        for law in ["x0*x1 + 1e-10*x2", "exp(x0 + 1e-10*x1)", "x0/(x1 + 1e-10*x2**2)"] {
            let (x, y) = table(law, 3);
            let expr = parse(law).unwrap();
            assert_eq!(prune(&expr, &x, &y), expr, "{law}");
        }
    }

    #[test]
    fn a_formula_undefined_on_the_table_is_left_alone() {
        let (x, y) = table("x0 + x1", 2);
        let expr = parse("log(x0 - 5) + 1e-20*x1").unwrap();
        assert_eq!(prune(&expr, &x, &y), expr);
    }

    #[test]
    fn the_scale_of_a_sum_moves_outside_its_power() {
        let (x, _) = table("x0", 4);
        let cols = Columns::new(&x);
        for law in [
            "2.6561990168216587*x2*sqrt(0.3189049753584231*x0*x3 + 0.318904975358423*x1) + 0.5",
            "1.25/(0.5*x0 - 4.0*x1**2 + 2.0)**2",
            "(0.3*x0 + 0.6*x1)**0.75*exp(x2)",
            "sqrt(0.25*x0 + 0.5)/(3.0*x1 + 1.5*x2)**1.5",
            "log(-0.6666666666666666*x2 + x3 + 0.6666666666666657*log(x0 + exp(x1) + 0.5) + 1.5) + 0.4054651081081643",
            "x0 - 2*log(x1 + 0.5*x2) + 1.3862943611198906",
        ] {
            let before = parse(law).unwrap();
            let after = gauge(&before);
            assert_ne!(after, before, "{law}");
            for (a, b) in cols.eval(&after).iter().zip(cols.eval(&before)) {
                assert!((a - b).abs() <= 1e-13 * (1. + b.abs()), "{law}: {after}");
            }
            assert_eq!(gauge(&after), after, "{law}: {after}");
        }
        let (outside, inside) = gauge(&parse("2.6561990168216587*sqrt(0.3189049753584231*x0 + 0.3189049753584231*x1)").unwrap()).coeff_rest();
        assert_eq!(inside, parse("sqrt(x0 + x1)").unwrap());
        assert!((outside.to_f64() - 1.5).abs() < 1e-14, "{outside:?}");
    }

    #[test]
    fn sums_without_a_fitted_scale_are_left_alone() {
        for law in [
            "sqrt(x0 + 2*x1)",
            "(x0 - x1/3)**2",
            "1.5*sqrt(x0 + x1)",
            "sqrt(x0)*x1**2.5",
            "(1.0*x0 + 0.5*x1)**3",
            "log(x0) + 1/2",
            "log(x0) + log(x1) + 0.5",
            "log(x0) + 0.7",
        ] {
            let expr = parse(law).unwrap();
            assert_eq!(gauge(&expr), expr, "{law}");
        }
    }
}
