use std::sync::LazyLock;

use eqfind_attention::{Model, forward};
use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{dot, mean, pairwise_sum, solve_mat};
use eqfind_leaf::sort::argsort;

use crate::algebra::Move;
use crate::evidence::WIDTH;
use crate::policy::{log_softmax, rank, readout};

const PLANNER: &[u8] = include_bytes!("../algebra_planner.npz");

static MODEL: LazyLock<Model> = LazyLock::new(|| Model::from_bytes(PLANNER).expect("embedded planner"));

const SHORTLIST: usize = 16;
const ROWS: usize = 192;
const FEATURES: usize = 23 + WIDTH;

fn total(values: &[f64], pairwise: bool) -> f64 {
    if pairwise { pairwise_sum(values) } else { values.iter().skip(1).fold(values[0], |s, v| s + v) }
}

fn scaled(values: &mut [f64], split: usize, pairwise: bool, scratch: &mut Vec<f64>) {
    let peak = values[..split].iter().fold(0f64, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v.abs()) });
    let peak = if peak.is_nan() { peak } else { peak.max(1e-50) };
    values.iter_mut().for_each(|v| *v /= peak);
    let center = total(&values[..split], pairwise) / split as f64;
    values.iter_mut().for_each(|v| *v -= center);
    let middle = total(&values[..split], pairwise) / split as f64;
    scratch.clear();
    scratch.extend(values[..split].iter().map(|v| (v - middle) * (v - middle)));
    let spread = (total(scratch, pairwise) / split as f64).sqrt();
    let spread = if spread.is_nan() { spread } else { spread.max(1e-10) };
    values.iter_mut().for_each(|v| *v = if (*v / spread).is_nan() { f64::NAN } else { (*v / spread).clamp(-30., 30.) });
}

fn polynomial(z: &[Vec<f64>], target: &[Vec<f64>; 2], split: usize, degree: usize) -> [f64; 8] {
    let (n, c) = (target[0].len(), z.len());
    let terms: Vec<Vec<usize>> = (2..=degree).flat_map(|k| combinations_with_replacement(c, k)).collect();
    let width = 1 + c + terms.len();
    let mut a = Mat::zeros(n, width);
    for r in 0..n {
        let row = a.row_mut(r);
        row[0] = 1.;
        for (j, column) in z.iter().enumerate() {
            row[1 + j] = column[r];
        }
        for (k, w) in terms.iter().enumerate() {
            row[1 + c + k] = w[2..].iter().fold(row[1 + w[0]] * row[1 + w[1]], |p, &j| p * row[1 + j]);
        }
    }
    let train = a.slice_rows(0, split);
    let mut gram = train.gram();
    for k in 0..width {
        gram[(k, k)] += 1e-6 * split as f64;
    }
    let rhs = train.t_matmul(&Mat::from_fn(split, 2, |r, t| target[t][r]));
    let beta = solve_mat(&gram, &rhs).unwrap_or_else(|_| Mat::filled(width, 2, f64::NAN));
    let fitted = a.matmul(&beta);
    let mut out = [0.; 8];
    for t in 0..2 {
        let gap = |r: usize| fitted[(r, t)] - target[t][r];
        let held = (n - split) as f64;
        out[t] = ((split..n).fold(0., |s, r| s + gap(r).abs()) / held).ln_1p();
        out[2 + t] = ((split..n).fold(0., |s, r| s + gap(r) * gap(r)) / held + 1e-15).ln();
        out[4 + t] = ((0..split).fold(0., |s, r| s + gap(r) * gap(r)) / split as f64 + 1e-15).ln();
        let largest = (0..width).fold(0f64, |m, k| if m.is_nan() || beta[(k, t)].is_nan() { f64::NAN } else { m.max(beta[(k, t)].abs()) });
        out[6 + t] = (largest + 1e-12).ln();
    }
    out
}

fn closure(x: &Mat, y: &[f64], split: usize) -> [f64; 2] {
    if x.cols() > 2 {
        return [0., 0.];
    }
    let n = y.len();
    let mut a = readout(x);
    let middle = mean(&y[..split]);
    let t: Vec<f64> = y.iter().map(|v| v - middle).collect();
    let mut best: Option<(f64, usize, f64)> = None;
    let mut squares = vec![0.; split];
    for index in 0..a.rows() {
        let row = a.row_mut(index);
        let center = mean(&row[..split]);
        row.iter_mut().for_each(|v| *v -= center);
        let gain = dot(&row[..split], &t[..split]) / pairwise_sum(&row[..split].iter().map(|v| v * v).collect::<Vec<_>>());
        for ((o, v), target) in squares.iter_mut().zip(&row[..split]).zip(&t) {
            let gap = v * gain - target;
            *o = gap * gap;
        }
        let error = pairwise_sum(&squares) / split as f64;
        let error = if error.is_finite() { error } else { f64::INFINITY };
        if best.is_none_or(|b| error < b.0) {
            best = Some((error, index, gain));
        }
    }
    let (error, index, gain) = best.expect("a readout has terminals");
    let held: Vec<f64> = (split..n).map(|r| (a[(index, r)] * gain - t[r]).powi(2)).collect();
    let test = pairwise_sum(&held) / held.len() as f64;
    [(error + 1e-24).ln(), (test + 1e-24).ln()]
}

struct Candidates {
    moves: Vec<Move>,
    tokens: Vec<f32>,
}

fn candidates(x: &Mat, y: &[f64], learned: bool, width: usize) -> Candidates {
    let ranking = rank(x, y, learned, width);
    let n = x.rows().min(ROWS);
    let split = 3 * n / 4;
    let head = if n == x.rows() { x.clone() } else { x.slice_rows(0, n) };
    let mut keep = Vec::new();
    let mut children = Vec::new();
    for choice in &ranking.choices {
        if let Some((table, demand)) = choice.rewrite.transform(&head, &y[..n]) {
            keep.push(*choice);
            children.push((table, demand.unwrap_or_else(|| y[..n].to_vec())));
        }
    }
    let count = keep.len();
    let mut tokens = vec![0f32; count * FEATURES];
    if count == 0 {
        return Candidates { moves: Vec::new(), tokens };
    }
    let top = keep.iter().fold(f64::NEG_INFINITY, |m, c| if m.is_nan() || c.score.is_nan() { f64::NAN } else { m.max(c.score) });
    let mut scratch = Vec::new();
    for (row, ((table, demand), choice)) in children.iter().zip(&keep).enumerate() {
        let c = table.cols();
        let z: Vec<Vec<f64>> = (0..c)
            .map(|j| {
                let mut column = table.col(j);
                scaled(&mut column, split, c == 1, &mut scratch);
                column
            })
            .collect();
        let mut ys = demand.clone();
        scaled(&mut ys, split, true, &mut scratch);
        let mut warped: Vec<f64> = ys.iter().map(|v| (2. * v).asinh()).collect();
        scaled(&mut warped, split, true, &mut scratch);
        let end = closure(table, &ys, split);
        let target = [ys, warped];
        let quad = polynomial(&z, &target, split, 2);
        let cubic = if c <= 5 { polynomial(&z, &target, split, 3) } else { quad };
        let own = [choice.rewrite.i, choice.rewrite.j as isize];
        let mut supports = [0f64; 3];
        for other in &keep {
            let theirs = [other.rewrite.i, other.rewrite.j as isize];
            supports[own.iter().filter(|a| theirs.contains(a)).count()] += 1.;
        }
        let token = &mut tokens[row * FEATURES..][..FEATURES];
        let narrow = |v: f64| -> f32 { if v.is_nan() { 0. } else { v.clamp(-75., 75.) as f32 } };
        let leading = [choice.score, choice.score - top, end[0], end[1]].into_iter().chain(quad).chain(cubic).chain(supports);
        for (o, v) in token.iter_mut().zip(leading) {
            *o = narrow(v);
        }
        // Geometric ranking reads only the leading features.
        if learned {
            let local = ranking.evidence.token(choice.pair, choice.rewrite.k);
            for (o, v) in token[23..].iter_mut().zip(local) {
                *o = narrow(f64::from(*v));
            }
        }
    }
    Candidates { moves: keep.iter().map(|c| c.rewrite).collect(), tokens }
}

pub(crate) fn plan(x: &Mat, y: &[f64], learned: bool, width: usize) -> Vec<(Move, f64)> {
    let Candidates { moves, tokens } = candidates(x, y, learned, SHORTLIST.max(width));
    if moves.is_empty() {
        return Vec::new();
    }
    let rows = || tokens.as_chunks::<FEATURES>().0.iter();
    let raw: Vec<f32> = if learned {
        let out = forward(&tokens, 1, &MODEL);
        let heads = MODEL.outputs();
        rows().zip(out.chunks_exact(heads)).map(|(h, o)| o[0] + 0.25 * h[0]).collect()
    } else {
        rows().map(|h| h[0] - 0.35 * h[6] - 0.35 * h[14]).collect()
    };
    let mut scores: Vec<f64> = raw.iter().zip(rows()).map(|(s, h)| f64::from(*s) + if h[3] < -32. { 30. } else { 0. }).collect();
    log_softmax(&mut scores);
    let negated: Vec<f64> = scores.iter().map(|s| -s).collect();
    argsort(&negated).into_iter().take(width).map(|j| (moves[j as usize], scores[j as usize])).collect()
}
