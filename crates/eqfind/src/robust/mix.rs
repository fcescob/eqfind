use super::consensus::{distances, maximize};
use super::multiplier;
use crate::{blackbox, smooth_expert};
use eqfind_core::check::predict;
use eqfind_core::linalg::{dot, max_abs, norm};
use eqfind_core::{Columns, Expr, Formula, Kind, Mat, Node};

fn combine<'a>(laws: impl Iterator<Item = &'a Expr>, weights: &[f64]) -> Option<Expr> {
    let mut terms = Vec::new();
    for (law, &w) in laws.zip(weights) {
        if w > 0. {
            terms.push(Expr::raw(Node::Mul([Expr::float(w), law.clone()].into())));
        }
    }
    let expr = Expr::raw(Node::Add(terms.into_boxed_slice()));
    super::prediction_text(&expr).map(|_| expr)
}

fn sparse(d: &Mat, scores: &[f64], best: usize, price: f64) -> Vec<f64> {
    let m = scores.len();
    let mut weights = vec![0.; m];
    weights[best] = 1.;
    let mut value = scores[best];
    let mut ids = Vec::with_capacity(m);
    let mut terms = Vec::with_capacity(m);
    let mut w = vec![0.; m];
    for mask in 1usize..1 << m {
        if mask.count_ones() < 2 {
            continue;
        }
        ids.clear();
        ids.extend((0..m).filter(|i| mask & (1 << i) != 0));
        let k = ids.len();
        let face = Mat::from_fn(k, k, |i, j| d[(ids[i], ids[j])]);
        terms.clear();
        terms.extend(ids.iter().map(|&j| scores[j]));
        w[..k].fill(0.);
        w[0] = 1.;
        let gain = maximize(&face, &terms, &mut w[..k]) - price * (k - 1) as f64;
        if gain > value {
            weights.fill(0.);
            for (&j, &s) in ids.iter().zip(&w) {
                weights[j] = s;
            }
            value = gain;
        }
    }
    weights
}

pub(super) fn stacked(x: &Mat, y: &[f64], analytic: Option<(Expr, Vec<f64>)>) -> (Formula, bool) {
    let n = y.len();
    let mut pred = Vec::new();
    let base = blackbox::train_cv(x, y, Some(&mut pred));
    let mut models = vec![base];
    let mut errors = vec![pred];
    let mut search = [3. * (blackbox::CV_CHOICES as f64).ln(), 0.];
    if let Some((law, out)) = smooth_expert::fit(x, y) {
        models.push(Formula::new(law, x.cols(), "robust:smooth", n));
        errors.push(out);
        search[1] = 4. * (smooth_expert::cv_choices(x.cols()) as f64).ln();
    }
    if n >= 96
        && let Some((law, out)) = crate::local_expert::fit(x, y)
    {
        models.push(Formula::new(law, x.cols(), "robust:local", n));
        errors.push(out);
    }
    let evidence_index = models.len();
    if let Some((law, out)) = blackbox::evidence::fit(x, y) {
        models.push(Formula::new(law, x.cols(), "robust:evidence", n));
        errors.push(out);
    }
    let analytic_index = models.len();
    if let Some((law, out)) = analytic {
        models.push(Formula::new(law, x.cols(), "robust:cross-fit", n));
        errors.push(out);
    }
    if models.len() == 1 {
        return (models.remove(0), false);
    }
    let unit = max_abs(y);
    let mut scores = Vec::with_capacity(models.len());
    for series in &mut errors {
        for (z, t) in series.iter_mut().zip(y) {
            *z = *z / unit - t / unit;
        }
        scores.push(-dot(series, series));
    }
    let top = |scores: &[f64]| (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a))).unwrap();
    let first = top(&scores);
    let unit_price = -2. * scores[first] / n as f64;
    if evidence_index < analytic_index && analytic_index == models.len() {
        for (s, mass) in scores.iter_mut().zip(search) {
            *s -= unit_price * mass;
        }
    }
    let best = top(&scores);
    let weights = sparse(&distances(&errors), &scores, best, unit_price);
    let mut leading = first == analytic_index;
    let (mut model, loss) = if weights[best] < 1.
        && let Some(law) = combine(models.iter().map(|m| &m.expression), &weights)
    {
        leading &= weights.get(analytic_index).is_some_and(|w| *w > 0.);
        let loss = (0..n).map(|i| errors.iter().zip(&weights).map(|(e, w)| w * e[i]).sum::<f64>().powi(2)).sum();
        (Formula::new(law, x.cols(), "robust:stack", n), loss)
    } else {
        (models.swap_remove(best), dot(&errors[best], &errors[best]))
    };
    model.kind = Kind::Approximate;
    let rmse = unit * (loss / n as f64).sqrt();
    model.estimated_rmse = rmse.is_finite().then_some(rmse);
    (model, leading)
}

fn gains(residual: &[f64], directions: &[Vec<f64>], alpha: f64) -> Option<Vec<f64>> {
    let df = residual.len().checked_sub(1)?;
    let k = multiplier(1, df, 2. * alpha / (directions.len() - 1) as f64)?;
    let mut lower = vec![0.];
    let mut perp = vec![0.; residual.len()];
    for d in &directions[1..] {
        let size = norm(d);
        if size == 0. {
            lower.push(0.);
            continue;
        }
        let along = dot(d, residual) / size;
        for ((p, r), v) in perp.iter_mut().zip(residual).zip(d) {
            *p = r - along * (v / size);
        }
        let bound = (2. * (along - k * norm(&perp)) - size) * size;
        if !bound.is_finite() {
            return None;
        }
        lower.push(bound);
    }
    Some(lower)
}

#[derive(PartialEq)]
pub(super) enum Choice {
    Whole,
    Mixture,
}

pub(super) fn audited(baseline: &Expr, archive: &[Expr], x: &Mat, y: &[f64], build: Option<(&Mat, &[f64])>) -> Option<(Expr, Choice)> {
    let cols = Columns::new(x);
    let b = predict(baseline, &cols)?;
    let r: Vec<_> = y.iter().zip(&b).map(|(a, b)| a - b).collect();
    let mut laws = vec![baseline];
    let mut directions = vec![vec![0.; y.len()]];
    for law in archive {
        let Some(mut z) = predict(law, &cols) else { continue };
        for (v, c) in z.iter_mut().zip(&b) {
            *v -= c;
        }
        if !directions.contains(&z) {
            directions.push(z);
            laws.push(law);
        }
    }
    if laws.len() == 1 {
        return None;
    }
    let lower = gains(&r, &directions, 0.05)?;
    let best = (0..laws.len()).max_by(|&i, &j| lower[i].total_cmp(&lower[j]))?;
    if lower[best] > 0. {
        let mut chosen = best;
        if let Some((train, target)) = build
            && target.len() <= 128
            && lower.iter().filter(|v| **v > 0.).count() > 1
            && {
                let center = eqfind_core::linalg::mean(target);
                let mut peak: f64 = 0.;
                let mut sum = 0.;
                for t in target {
                    let energy = (t - center).powi(2);
                    peak = peak.max(energy);
                    sum += energy;
                }
                peak > 0.25 * sum
            }
        {
            let loss = |i: usize| r.iter().zip(&directions[i]).map(|(u, v)| (u - v).powi(2)).sum::<f64>();
            let limit = loss(best) * (1. + 2. * (laws.len() as f64).ln() / y.len() as f64);
            let fitted = Columns::new(train);
            let mut cost = f64::INFINITY;
            for (j, law) in laws.iter().enumerate() {
                if lower[j] <= 0. || law.count_ops() > 128 || loss(j) > limit {
                    continue;
                }
                if let Some(score) = super::volume::cost(law, &fitted, target)
                    && score < cost
                {
                    chosen = j;
                    cost = score;
                }
            }
        }
        return Some((laws[chosen].clone(), Choice::Whole));
    }
    let mut weights = vec![0.; laws.len()];
    weights[0] = 1.;
    let gain = maximize(&distances(&directions), &lower, &mut weights);
    if !(gain > 64. * f64::EPSILON * dot(&r, &r)) {
        return None;
    }
    Some((combine(laws.into_iter(), &weights)?, Choice::Mixture))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn a_weak_extra_weight_does_not_discard_a_useful_pair() {
        let errors = vec![vec![1., 1., 0.], vec![1., -1., 0.], vec![0.99, 0., 1.]];
        let scores = errors.iter().map(|e| -dot(e, e)).collect::<Vec<_>>();
        let weights = sparse(&distances(&errors), &scores, 2, 0.02);
        assert_eq!(weights[2], 0.);
        let combined = weights[0] - weights[1];
        assert!(combined.abs() < 1e-10 && weights[0] > 0.);
    }

    #[test]
    fn no_reversal_or_extrapolation_even_for_a_perfect_signed_fit() {
        let x = Mat::from_fn(29, 1, |i, _| i as f64 - 14.);
        let y = x.col(0);
        let a = Expr::zero();
        assert!(audited(&a, &[parse("-x0").unwrap()], &x, &y, None).is_none());
        let far = parse("3*x0").unwrap();
        let (p, _) = audited(&a, &[far.clone(), far], &x, &y, None).unwrap();
        assert!((p.eval_at(&[0.6]) - 0.6).abs() < 1e-12);
    }

    #[test]
    fn oppositely_biased_candidates_can_win_only_as_a_mixture() {
        let x = Mat::from_fn(80, 1, |i, _| i as f64 - 39.5);
        let y = vec![2.; 80];
        let (p, _) = audited(&Expr::zero(), &[parse("2+x0/8").unwrap(), parse("2-x0/8").unwrap()], &x, &y, None).unwrap();
        assert!((p.eval_at(&[150.]) - p.eval_at(&[-150.])).abs() < 1e-8);
        assert!((0.2..=2.).contains(&p.eval_at(&[0.])));
    }
}
