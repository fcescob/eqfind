use eqfind_core::Mat;
use eqfind_core::linalg::{argmax, lstsq_gelsy};
use eqfind_lift::support::argsort;

use crate::qr::Cols;
use crate::support::{column_norm, column_norm_pairwise, combine, maximum, norm};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Fit {
    pub support: Vec<usize>,
    pub q: Vec<f64>,
    pub delta: Vec<f64>,
    pub gain: f64,
}

fn solve(columns: &[Vec<f64>], rhs: &[f64], pairwise: bool) -> Option<Vec<f64>> {
    let n = rhs.len();
    let mut squares = Vec::new();
    let scale: Vec<f64> = columns
        .iter()
        .map(|c| {
            let length = if pairwise { column_norm_pairwise(c, &mut squares) } else { column_norm(c) };
            if length == 0. { 1. } else { length }
        })
        .collect();
    let design = Mat::from_fn(n, columns.len(), |t, j| columns[j][t] / scale[j]);
    let solution = lstsq_gelsy(&design, rhs, Some(1e-13)).ok()?.x;
    Some(solution.iter().zip(&scale).map(|(x, s)| x / s).collect())
}

fn times(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

pub(crate) fn refit(raw: &Cols, weights: &[f64], residual: &[f64], h: &[&[f64]], w: &[f64], numerator: &[f64], null: bool) -> Option<Fit> {
    let n = residual.len();
    let keys: Vec<f64> = weights.iter().map(|v| -v.abs()).collect();
    let order = argsort(&keys);
    let impact: Vec<f64> = order.iter().map(|&i| weights[i].abs()).collect();
    let peak = *impact.first()?;
    if peak == 0. || !peak.is_finite() {
        return None;
    }
    let gaps: Vec<f64> = (0..impact.len().min(12)).map(|i| impact[i] / maximum(impact.get(i + 1).copied().unwrap_or(0.), peak * 1e-15)).collect();
    let count = 1 + argmax(&gaps);
    let support = order[..count].to_vec();
    let terms: Vec<&[f64]> = support.iter().map(|&j| raw.col(j)).collect();
    let weighted_residual = times(w, residual);
    let mut q: Vec<f64> = if null {
        support.iter().map(|&j| weights[j]).collect()
    } else {
        let mut design = Vec::with_capacity(count * (1 + h.len()));
        for v in std::iter::once(residual).chain(h.iter().copied()) {
            let weighted = times(w, v);
            design.extend(terms.iter().map(|term| times(&weighted, term)));
        }
        let mut solution = solve(&design, &times(w, numerator), count > 1 || h.is_empty())?;
        solution.truncate(count);
        solution
    };
    let height = q.iter().fold(0f64, |m, v| maximum(m, v.abs()));
    if !height.is_finite() || height == 0. {
        return None;
    }
    q.iter_mut().for_each(|v| *v /= height);
    let mut denominator = vec![0.; n];
    combine(terms.iter().copied(), &q, &mut denominator);
    let quotient: Vec<f64> = numerator.iter().zip(&denominator).map(|(a, b)| a / b).collect();
    if !quotient.iter().all(|v| v.is_finite()) {
        return None;
    }
    let design: Vec<Vec<f64>> = h.iter().map(|v| times(w, v)).chain(std::iter::once(times(w, &quotient))).collect();
    let fit = solve(&design, &weighted_residual, h.is_empty())?;
    let (mut delta, gain) = (fit[..h.len()].to_vec(), fit[h.len()]);
    if gain == 0. || !gain.is_finite() {
        return None;
    }
    let size = norm(&weighted_residual);
    let (mut branch, mut error, mut background) = (vec![0.; n], vec![0.; n], vec![0.; n]);
    for step in 0..4 {
        combine(h.iter().copied(), &delta, &mut background);
        for t in 0..n {
            branch[t] = gain * numerator[t] / denominator[t];
            error[t] = residual[t] - background[t] - branch[t];
        }
        if !error.iter().all(|v| v.is_finite()) {
            return None;
        }
        if norm(&times(w, &error)) < 1e-11 * size || step == 3 {
            break;
        }
        let mut jacobian: Vec<Vec<f64>> = h.iter().map(|v| (0..n).map(|t| w[t] * (denominator[t] * v[t])).collect()).collect();
        jacobian.extend(terms.iter().map(|term| (0..n).map(|t| w[t] * (-branch[t] * term[t])).collect()));
        let rhs: Vec<f64> = (0..n).map(|t| w[t] * denominator[t] * error[t]).collect();
        let update = solve(&jacobian, &rhs, h.is_empty() && count == 1)?;
        delta.iter_mut().zip(&update).for_each(|(d, u)| *d += u);
        q.iter_mut().zip(&update[h.len()..]).for_each(|(v, u)| *v += u);
        combine(terms.iter().copied(), &q, &mut denominator);
    }
    (norm(&times(w, &error)) <= 1e-6 * size + 1e-14 && norm(&times(w, &branch)) > 1e-5 * size).then_some(Fit { support, q, delta, gain })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(n: usize) -> (Cols, Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..n).map(|t| 0.5 + 0.037 * t as f64).collect();
        let y: Vec<f64> = (0..n).map(|t| 1.5 + (0.61 * t as f64).sin()).collect();
        let mut raw = Cols::zeros(n, 4);
        for t in 0..n {
            for (j, v) in [1., x[t], y[t], x[t] * y[t]].into_iter().enumerate() {
                raw.col_mut(j)[t] = v;
            }
        }
        for col in raw.columns_mut() {
            let length = norm(col);
            col.iter_mut().for_each(|v| *v /= length);
        }
        (raw, x, y)
    }

    #[test]
    fn recovers_a_sparse_denominator_under_a_background() {
        let n = 60;
        let (raw, x, y) = table(n);
        let lengths: Vec<f64> = {
            let (_, x, y) = table(n);
            let cols = [vec![1.; n], x.clone(), y.clone(), x.iter().zip(&y).map(|(a, b)| a * b).collect()];
            cols.iter().map(|c| norm(c)).collect()
        };
        let numerator: Vec<f64> = x.iter().map(|v| v.exp() / 10.).collect();
        let background: Vec<f64> = y.iter().map(|v| v.cos()).collect();
        let residual: Vec<f64> = (0..n).map(|t| 0.02 * background[t] + 3. * numerator[t] / (1. + 2. * x[t] * y[t])).collect();
        let w = vec![1.; n];
        let weights = [lengths[0], 1e-7, -2e-7, 2. * lengths[3]];
        let fit = refit(&raw, &weights, &residual, &[&background], &w, &numerator, false).expect("the law is exact");
        assert_eq!(fit.support, [3, 0]);
        let ratio = (fit.q[0] / lengths[3]) / (fit.q[1] / lengths[0]);
        assert!((ratio - 2.).abs() < 1e-9, "{ratio}");
        assert!((fit.delta[0] - 0.02).abs() < 1e-9);
        assert!((fit.gain / (fit.q[1] / lengths[0]) - 3.).abs() < 1e-8);
        let exact = [lengths[0], 0., 0., 2. * lengths[3]];
        let fit = refit(&raw, &exact, &residual, &[&background], &w, &numerator, true).expect("the law is exact");
        assert_eq!(fit.support, [3, 0]);
    }

    #[test]
    fn rejects_products_that_do_not_explain_the_residual() {
        let n = 60;
        let (raw, x, y) = table(n);
        let numerator: Vec<f64> = x.iter().map(|v| v.exp()).collect();
        let residual: Vec<f64> = (0..n).map(|t| (3. * y[t]).sin() + x[t]).collect();
        let w = vec![1.; n];
        assert_eq!(refit(&raw, &[1., 0.3, 0., 0.], &residual, &[], &w, &numerator, false), None);
        assert_eq!(refit(&raw, &[0., 0., 0., 0.], &residual, &[], &w, &numerator, false), None);
        assert_eq!(refit(&raw, &[f64::NAN; 4], &residual, &[], &w, &numerator, true), None);
    }
}
