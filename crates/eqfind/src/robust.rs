mod audit;
mod consensus;
mod exposures;
mod kernel;
mod mix;
mod rays;
mod rectangles;
mod refit;
mod support;
mod volume;
mod well;

pub(crate) use audit::multiplier;
pub use audit::{Audit, assess};
pub use consensus::{Consensus, consensus};
use eqfind_core::check::predict;
use eqfind_core::linalg::{max_abs, ptp, std};
use eqfind_core::{Columns, Expr, Formula, Kind, Mat};
use eqfind_npyrand::Generator;

use crate::{FitError, Options, blackbox, reduction};

pub fn student_critical(df: usize, alpha: f64) -> Option<f64> {
    Some(audit::multiplier(1, df, alpha)? * (df as f64).sqrt())
}

pub(super) fn stress(x: &Mat) -> Vec<(f64, f64)> {
    (0..x.cols())
        .map(|j| {
            let (lo, hi) = x.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
            let margin = 0.1 * (hi - lo);
            let left = if lo > 0. { (lo - margin).max(0.5 * lo) } else { lo - margin };
            let right = if hi < 0. { (hi + margin).min(0.5 * hi) } else { hi + margin };
            (left.max(-f64::MAX), right.min(f64::MAX))
        })
        .collect()
}

pub fn challenge(baseline: &Expr, challengers: &[Expr], x: &Mat, y: &[f64], alpha: f64, min_mse_gain: f64) -> Option<(Expr, Audit)> {
    if y.len() != x.rows() || y.is_empty() || !x.is_finite() || !(min_mse_gain >= 0. && min_mse_gain.is_finite()) {
        return None;
    }
    let cols = Columns::new(x);
    let evaluate = |e: &Expr| if e.inputs_used().iter().any(|&i| i >= x.cols()) { None } else { predict(e, &cols) };
    let b = evaluate(baseline)?;
    let mut differences = Mat::zeros(y.len(), challengers.len());
    for (j, expr) in challengers.iter().enumerate() {
        let c = evaluate(expr)?;
        for (i, (a, b)) in c.iter().zip(&b).enumerate() {
            differences[(i, j)] = a - b;
        }
    }
    let residual: Vec<_> = y.iter().zip(b).map(|(a, b)| a - b).collect();
    let audit = assess(&residual, &differences, alpha)?;
    if audit.stop(min_mse_gain) || audit.guaranteed_gain <= min_mse_gain {
        return None;
    }
    let chosen = if let Some(j) = audit.standalone {
        challengers[j].clone()
    } else {
        let base_weight = 1. - audit.weights.iter().sum::<f64>();
        let correction = challengers.iter().zip(&audit.weights).filter(|(_, w)| **w != 0.).map(|(e, &w)| Expr::float(w) * e.clone());
        Expr::float(base_weight) * baseline.clone() + Expr::sum(correction)
    };
    evaluate(&chosen)?;
    Some((chosen, audit))
}

fn screened(x: &Mat, y: &[f64]) -> Option<Formula> {
    let (law, method) = match support::select(x, y)? {
        support::Selection::Supported(e) => (e, "robust:supported"),
        support::Selection::Isolated { center, .. } => (Expr::float(center), "robust:isolated"),
    };
    let mut formula = Formula::new(law, x.cols(), method, y.len());
    formula.kind = Kind::Approximate;
    Some(formula)
}

pub(super) fn revise(base: &Expr, x: &Mat, y: &[f64]) -> Option<Formula> {
    if !(32..=128).contains(&y.len()) || x.cols() > 6 || base.count_ops() > 128 {
        return None;
    }
    let cols = Columns::new(x);
    let loss = eqfind_core::check::fvu(&predict(base, &cols)?, y)?;
    if loss <= eqfind_core::check::RECOVERED {
        return None;
    }
    let (law, method) = match support::select(x, y)? {
        support::Selection::Supported(law) => {
            if volume::cost(&law, &cols, y)? >= volume::cost(base, &cols, y)? {
                return None;
            }
            (law, "profile:supported")
        }
        support::Selection::Isolated { center, remaining } => {
            if loss < 0.25 * remaining {
                return None;
            }
            (Expr::float(center), "profile:isolated")
        }
    };
    let mut model = Formula::new(law, x.cols(), method, y.len());
    model.kind = Kind::Approximate;
    Some(model)
}

pub(super) fn predictor(x: &Mat, y: &[f64], full: bool) -> Formula {
    let mut model = if full { mix::stacked(x, y, None).0 } else { blackbox::train_cv(x, y, None) };
    model.numerical_source = Some(model.expression.clone());
    model
}

pub fn fit_with(x: &Mat, y: &[f64], options: &Options) -> Result<Formula, FitError> {
    blackbox::validate(x, y)?;
    if !options.frontier || y.len() < 16 || ptp(y) == 0. {
        return Ok(blackbox::train_cv(x, y, None));
    }
    let baseline = || Ok(mix::stacked(x, y, None).0);
    if x.cols() > crate::wide::NARROW
        && let Some(law) = crate::dispatch::wide(x, y)
    {
        return Ok(law);
    }
    if y.len() < 32 {
        return baseline();
    }
    if let Some(law) = crate::shortest::find(x, y, true, options.schedule).filter(|law| law.settled) {
        return Ok(law.formula);
    }
    if x.cols() > crate::wide::NARROW {
        return baseline();
    }
    let indices = Generator::new(7823).permutation(y.len());
    let (check, build) = indices.split_at(y.len() / 4);
    let train = x.select_rows(build);
    let target: Vec<_> = build.iter().map(|&i| y[i]).collect();
    let spread = std(&target);
    if !(spread > 0. && spread.is_finite()) || max_abs(&target) > 1e60 || max_abs(&target) < 1e-60 {
        return baseline();
    }

    let mut archive = Vec::new();
    let mut recipes: Vec<(Expert, Expr)> = Vec::new();
    let mut budget_error = spread;
    if let Some((candidate, rmse)) = kernel::fit(&train, &target)
        && rmse < spread
    {
        budget_error = budget_error.min(rmse);
        recipes.push((refit::tensor, candidate.clone()));
        archive.push(candidate);
    }
    let bounds = stress(x);
    let region = eqfind_certify::input_box(&bounds);
    let mut add = |law: Expr, recipe: Option<Expert>| {
        if eqfind_certify::enclose(&law, &region, 24).is_some() && !archive.contains(&law) {
            if let Some(proposal) = recipe {
                recipes.push((proposal, law.clone()));
            }
            archive.push(law);
        }
    };
    for proposal in single() {
        if let Some(law) = proposal(&train, &target) {
            add(law, Some(proposal));
        }
    }
    if let Some((law, rival)) = crate::pole_profile::nominees(&train, &target) {
        add(law, Some(crate::pole_profile::propose));
        if let Some(rival) = rival {
            add(rival, None);
        }
    }
    let noise_budget = if target.len() < 48 { spread / 3. } else { spread / (target.len() as f64).sqrt() };
    let cap = archive.is_empty().then_some(noise_budget);
    let Some(first) = blackbox::contest(&train, &target, None, cap) else {
        return screened(x, y).map_or_else(baseline, Ok);
    };
    budget_error = budget_error.min(first.estimated_rmse.unwrap_or(spread));
    let resolved = || {
        let cols = Columns::new(&train);
        let mut first: Option<Vec<f64>> = None;
        let width = spread / (target.len() as f64).sqrt();
        let all = std::cell::OnceCell::new();
        for e in &archive {
            if e.count_ops() * 2 > target.len()
                || !predict(e, &cols).and_then(|v| eqfind_core::check::fvu(&v, &target)).is_some_and(|s| s * (target.len() as f64) < 0.1)
            {
                continue;
            }
            let Some(v) = predict(e, all.get_or_init(|| Columns::new(x))) else {
                return false;
            };
            if let Some(a) = &first {
                if a.iter().zip(v).any(|(u, t)| (u - t).abs() > width) {
                    return false;
                }
            } else {
                first = Some(v);
            }
        }
        first.is_some()
    };
    if budget_error < noise_budget && !resolved() {
        let mut effort = options.clone();
        effort.frontier = target.len() >= 48;
        if let Ok(model) = crate::fit_with(&train, &target, &effort) {
            let mut add = |e: &Expr| {
                let proposed = reduction::candidates(e, &train, &target, &bounds);
                if let Some(candidate) = proposed.into_iter().find(|c| !archive.contains(c)) {
                    archive.push(candidate);
                }
            };
            add(&model.expression);
            for h in model.posterior.iter().take(2) {
                add(&h.expression);
            }
        }
    }
    if archive.is_empty() {
        return screened(x, y).map_or_else(baseline, Ok);
    }
    let audit = x.select_rows(check);
    let observed: Vec<_> = check.iter().map(|&i| y[i]).collect();
    let winner = mix::audited(&first.expression, &archive, &audit, &observed, Some((&train, &target)));
    if !matches!(winner, Some((_, mix::Choice::Whole)))
        && let Some(model) = screened(x, y)
    {
        return Ok(model);
    }
    if !matches!(winner, Some((_, mix::Choice::Whole)))
        && let Some(candidate) = refit::compete(x, y, &indices, &recipes)
    {
        let (model, leading) = mix::stacked(x, y, Some(candidate));
        if winner.is_none() || leading {
            return Ok(model);
        }
    }
    let Some((expr, choice)) = winner else { return baseline() };
    let method = match choice {
        mix::Choice::Whole => "robust:challenger",
        mix::Choice::Mixture => "robust:shrink",
    };
    if predict(&expr, &Columns::new(x)).is_none() {
        return baseline();
    }
    let mut formula = Formula::new(expr, x.cols(), method, y.len());
    formula.kind = Kind::Approximate;
    Ok(formula)
}

type Expert = fn(&Mat, &[f64]) -> Option<Expr>;

pub(super) fn experts() -> impl Iterator<Item = Expert> {
    single().into_iter().chain([crate::pole_profile::propose as Expert])
}

fn single() -> [Expert; 11] {
    [
        crate::shape_expert::propose,
        crate::factor_denoise::propose,
        rectangles::propose,
        crate::spectral_denoise::propose,
        crate::phase_geometry::modulated::denoise,
        crate::oscillator::denoise,
        crate::square_profiles::propose,
        rays::propose,
        well::propose,
        exposures::propose,
        crate::geometry::denoise,
    ]
}

pub fn prediction_text(expr: &Expr) -> Option<String> {
    if !expr.has_float() {
        let text = expr.to_string();
        return (text.len() <= 250_000).then_some(text);
    }
    eqfind_core::Program::new(expr).numeric_text(250_000)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn challenge_preserves_a_winner_and_rejects_an_undefined_challenger() {
        let x = Mat::from_fn(24, 1, |i, _| i as f64 - 10.);
        let y = x.col(0);
        let base = Expr::zero();
        let correct = parse("x0").unwrap();
        let (winner, proof) = challenge(&base, std::slice::from_ref(&correct), &x, &y, 0.05, 0.).unwrap();
        assert_eq!(winner, correct);
        assert!(proof.guaranteed_gain > 1.);
        assert!(challenge(&base, &[parse("1/x0").unwrap()], &x, &y, 0.05, 0.).is_none());
        assert!(challenge(&base, &[correct], &x, &y, 0.05, 1e8).is_none());
    }
}
