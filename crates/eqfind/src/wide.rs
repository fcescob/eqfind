use eqfind_core::check::{RECOVERED, fvu, predict};
use eqfind_core::linalg::ptp;
use eqfind_core::{Columns, Expr, Formula, Mat};
use eqfind_parsimony::score;

use crate::{Fit, FitError, Options, blackbox, dispatch, fit_traced, robust, shortest, sparse_products};

pub(super) const NARROW: usize = 10;

pub(super) fn fit(x: &Mat, y: &[f64], options: &Options) -> Result<Fit, FitError> {
    let (n, d) = x.shape();
    if n < 24 || y.len() != n || d > blackbox::MAX_INPUTS {
        return Err(FitError::Shape);
    }
    if !x.is_finite() || y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFinite);
    }
    let answer = |formula| Ok(Fit { formula, extensions: Vec::new() });
    if ptp(y) == 0. {
        return answer(narrowed(x, y, &[0], options)?);
    }
    if let Some(law) = dispatch::wide(x, y) {
        return answer(law);
    }
    let short = shortest::find(x, y, options.frontier, options.schedule);
    if short.as_ref().is_some_and(|law| law.settled) {
        return answer(short.expect("a settled law").formula);
    }
    let few = short.as_ref().map(|law| law.formula.expression.inputs_used());
    let many = Some(sparse_products::influence(x, y));
    let mut rivals: Vec<Formula> = short.into_iter().map(|law| law.formula).collect();
    let mut tried: Vec<Vec<usize>> = Vec::new();
    for mut inputs in [few, many].into_iter().flatten() {
        inputs.truncate(NARROW);
        inputs.sort_unstable();
        if inputs.is_empty() || tried.contains(&inputs) {
            continue;
        }
        let law = narrowed(x, y, &inputs, options)?;
        if predict(&law.expression, &Columns::new(x)).and_then(|p| fvu(&p, y)).is_some_and(|loss| loss <= RECOVERED) {
            return answer(law);
        }
        rivals.push(law);
        tried.push(inputs);
    }
    rivals.push(robust::predictor(x, y, options.frontier));
    let nats = |law: &Formula| score(&law.expression, x, y).map_or(f64::INFINITY, |s| s.score);
    answer(rivals.into_iter().min_by(|a, b| nats(a).total_cmp(&nats(b))).expect("at least the predictor"))
}

fn narrowed(x: &Mat, y: &[f64], inputs: &[usize], options: &Options) -> Result<Formula, FitError> {
    let mut law = fit_traced(&x.select_cols(inputs), y, options)?.formula;
    let names: Vec<Expr> = inputs.iter().map(|&i| Expr::sym(i)).collect();
    let widen = |e: &Expr| e.substitute_inputs(&names);
    law.expression = widen(&law.expression);
    law.numerical_source = law.numerical_source.as_ref().map(widen);
    law.posterior.iter_mut().for_each(|h| h.expression = widen(&h.expression));
    law.dimension = x.cols();
    Ok(law)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_core::linalg::std;
    use eqfind_npyrand::Generator;

    fn table(law: &str, n: usize, d: usize, noise: f64) -> (Mat, Vec<f64>, Expr) {
        let mut rng = Generator::new(71);
        let law = parse(law).unwrap();
        let x = Mat::from_vec(n, d, rng.uniform_vec(1., 3., n * d));
        let mut y = Columns::new(&x).eval(&law);
        let sd = noise * std(&y);
        y.iter_mut().for_each(|v| *v += rng.normal(0., sd));
        (x, y, law)
    }

    fn agrees(found: &Expr, law: &Expr, d: usize) {
        let x = Columns::new(&Mat::from_vec(50, d, Generator::new(5).uniform_vec(1.1, 2.9, 50 * d)));
        assert!(x.eval(found).iter().zip(x.eval(law)).all(|(a, b)| (a - b).abs() < 1e-7 * b.abs().max(1.)), "{found}");
    }

    #[test]
    fn a_law_of_a_few_inputs_is_found_among_many() {
        let (x, y, law) = table("x3*x11/sqrt(1 - x7**2/(x16 + 9))", 300, 18, 0.);
        agrees(&fit(&x, &y, &Options::default()).unwrap().formula.expression, &law, 18);
    }

    #[test]
    fn a_noisy_law_is_found_among_many_inputs() {
        let (x, y, law) = table("x2*exp(-x5) + x9/2", 200, 12, 0.01);
        let found = fit(&x, &y, &Options::default()).unwrap().formula;
        assert_eq!(found.dimension, 12);
        agrees(&found.expression, &law, 12);
    }

    #[test]
    fn more_inputs_than_any_search_takes_are_refused() {
        let x = Mat::from_fn(40, blackbox::MAX_INPUTS + 1, |i, j| ((i * 31 + j * 17) % 53) as f64);
        assert!(matches!(fit(&x, &x.col(0), &Options::default()), Err(FitError::Shape)));
    }
}
