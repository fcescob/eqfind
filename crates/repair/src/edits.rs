use eqfind_core::linalg::{argpartition, argsort, mean, pairwise_sum, variance};
use eqfind_leaf::sort;

use crate::basis::Op;
use crate::hole::{Hole, Mode};
use crate::numeric::{linspace_indices, row_product};
use crate::policy::{Advice, CHOICES, POINTS, policy};
use crate::space::Donor;

const PAIRS: usize = 6144;
const INNER: usize = POINTS - 2;

struct Batch {
    hole: Vec<usize>,
    donor: Vec<usize>,
    x: Vec<f64>,
    target: Vec<f64>,
    delta: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Proposal {
    pub(crate) hole: usize,
    pub(crate) donor: usize,
    pub(crate) op: Op,
    pub(crate) guess: f64,
    pub(crate) delta: f64,
}

fn align(nuisance: &[f64; POINTS], order: &[u32], frac: &[f64; INNER], target: &mut [f64]) -> f64 {
    let d: [f64; POINTS] = std::array::from_fn(|i| nuisance[order[i] as usize]);
    let error = |v: &[f64]| -> [f64; INNER] { std::array::from_fn(|i| (v[i + 1] - v[i]) - frac[i] * (v[i + 2] - v[i])) };
    let (a, b) = (error(&d), error(target));
    let (aa, ab, bb) = (row_product(&a, &a), row_product(&a, &b), row_product(&b, &b));
    let keep = ab * ab > 0.8 * aa * bb && aa > 1e-3 * POINTS as f64 * variance(&d);
    if !keep {
        return 0.;
    }
    let delta = ab / aa;
    for (t, &d) in target.iter_mut().zip(&d) {
        *t -= delta * d;
    }
    delta
}

fn batch(holes: &[Hole], donors: &[Donor]) -> Option<Batch> {
    if donors.is_empty() || holes.is_empty() {
        return None;
    }
    let sample = linspace_indices(holes[0].target.len(), POINTS);
    let pick = |v: &[f64]| -> [f64; POINTS] { std::array::from_fn(|i| v[sample[i]]) };
    let t: Vec<[f64; POINTS]> = holes.iter().map(|h| pick(&h.target)).collect();
    let mut order = Vec::with_capacity(donors.len());
    let mut x = Vec::with_capacity(donors.len());
    for donor in donors {
        let row = pick(&donor.values);
        let sorted = sort::argsort(&row);
        let (low, high) = (row[sorted[0] as usize], row[sorted[POINTS - 1] as usize]);
        let span = high - low;
        let span = if span >= 1e-100 || span.is_nan() { span } else { 1e-100 };
        let scaled: [f64; POINTS] = std::array::from_fn(|i| 2. * (row[sorted[i] as usize] - low) / span - 1.);
        let frac = std::array::from_fn(|i| {
            let wide = scaled[i + 2] - scaled[i];
            (scaled[i + 1] - scaled[i]) / if wide >= 1e-12 || wide.is_nan() { wide } else { 1e-12 }
        });
        order.push(sorted);
        x.push((scaled, frac));
    }
    let (rows, cols) = (t.len(), donors.len());
    let pairs = if rows * cols > PAIRS {
        let mut score = Vec::with_capacity(rows * cols);
        score.resize(cols, f64::NEG_INFINITY);
        for target in &t[1..] {
            let center = mean(target);
            let mut z: [f64; POINTS] = std::array::from_fn(|i| target[i] - center);
            let squares: [f64; POINTS] = std::array::from_fn(|i| z[i] * z[i]);
            let length = pairwise_sum(&squares).sqrt();
            let length = if length >= 1e-100 || length.is_nan() { length } else { 1e-100 };
            z.iter_mut().for_each(|v| *v /= length);
            for order in &order {
                let smooth = order.windows(2).fold(0., |sum, pair| sum + z[pair[0] as usize] * z[pair[1] as usize]);
                score.push(-smooth);
            }
        }
        let mut pairs = argpartition(&score, PAIRS - 1);
        pairs.truncate(PAIRS);
        pairs
    } else {
        (0..rows * cols).collect()
    };
    let nuisance: Vec<Option<[f64; POINTS]>> = holes
        .iter()
        .map(|h| match (h.mode, h.old.as_deref()) {
            (Mode::Plus, Some(old)) => Some(pick(old)),
            (Mode::Times, Some(old)) if old.iter().all(|v| *v != 0.) => Some(std::array::from_fn(|i| 1. / old[sample[i]])),
            _ => None,
        })
        .collect();
    let count = pairs.len();
    let mut out = Batch {
        hole: Vec::with_capacity(count),
        donor: Vec::with_capacity(count),
        x: Vec::with_capacity(count * POINTS),
        target: Vec::with_capacity(count * POINTS),
        delta: Vec::with_capacity(count),
    };
    for pair in pairs {
        let (row, col) = (pair / cols, pair % cols);
        let at = out.target.len();
        out.target.extend(order[col].iter().map(|&i| t[row][i as usize]));
        let (scaled, frac) = &x[col];
        out.delta.push(nuisance[row].as_ref().map_or(0., |n| align(n, &order[col], frac, &mut out.target[at..])));
        out.x.extend_from_slice(scaled);
        out.hole.push(row);
        out.donor.push(col);
    }
    Some(out)
}

fn select(batch: &Batch, advice: &Advice, budget: usize) -> Vec<Proposal> {
    let negated: Vec<f64> = advice.scores.iter().map(|s| f64::from(-s)).collect();
    let count = negated.len().min(budget);
    if count == 0 {
        return Vec::new();
    }
    let mut top = argpartition(&negated, count - 1);
    top.truncate(count);
    let chosen: Vec<f64> = top.iter().map(|&i| negated[i]).collect();
    argsort(&chosen)
        .into_iter()
        .map(|i| {
            let (pair, choice) = (top[i] / CHOICES, top[i] % CHOICES);
            Proposal {
                hole: batch.hole[pair],
                donor: batch.donor[pair],
                op: Op::ALL[choice],
                guess: f64::from(advice.starts[top[i]]),
                delta: batch.delta[pair],
            }
        })
        .collect()
}

pub(crate) fn edits(holes: &[Hole], donors: &[Donor], budget: usize) -> Vec<Proposal> {
    match batch(holes, donors) {
        Some(batch) => select(&batch, &policy(&batch.x, &batch.target), budget),
        None => Vec::new(),
    }
}
