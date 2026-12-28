use std::sync::LazyLock;

use eqfind_attention::{Model, forward};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{dot, mean, pairwise_sum, ptp, variance};
use eqfind_core::{Expr, Mat, Num};

use crate::algebra::{Arguments, Function, K, Move, OPS, apply_expr, unary, unary_expr};
use crate::evidence::{Evidence, evidence};

const WEIGHTS: &[u8] = include_bytes!("../algebra_compiler.npz");

static MODEL: LazyLock<Model> = LazyLock::new(|| Model::from_bytes(WEIGHTS).expect("embedded rewrite policy"));

fn sum_f32(v: &[f32]) -> f32 {
    let n = v.len();
    if n < 8 {
        return v.iter().skip(1).fold(v.first().copied().unwrap_or(0.), |s, x| s + x);
    }
    if n <= 128 {
        let mut r = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]];
        let mut i = 8;
        while i + 8 <= n {
            for k in 0..8 {
                r[k] += v[i + k];
            }
            i += 8;
        }
        let mut total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for x in &v[i..] {
            total += x;
        }
        return total;
    }
    let half = (n / 2) & !7;
    sum_f32(&v[..half]) + sum_f32(&v[half..])
}

fn log_softmax_f32(x: &mut [f32]) {
    let top = x.iter().fold(f32::NEG_INFINITY, |m, &v| if v.is_nan() || m.is_nan() { f32::NAN } else { m.max(v) });
    let top = if top.is_finite() { top } else { 0. };
    let shifted: Vec<f32> = x.iter().map(|v| (v - top).exp()).collect();
    let total = sum_f32(&shifted).ln();
    x.iter_mut().for_each(|v| *v = (*v - top) - total);
}

pub(crate) fn log_softmax(x: &mut [f64]) {
    let top = x.iter().fold(f64::NEG_INFINITY, |m, &v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) });
    let top = if top.is_finite() { top } else { 0. };
    let shifted: Vec<f64> = x.iter().map(|v| (v - top).exp()).collect();
    let total = pairwise_sum(&shifted).ln();
    x.iter_mut().for_each(|v| *v = (*v - top) - total);
}

#[inline]
fn log_expit_f32(x: f32) -> f32 {
    if x < 0. { x - x.exp().ln_1p() } else { -(-x).exp().ln_1p() }
}

#[inline]
fn logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let gap = x - y;
    if gap > 0. {
        x + (-gap).exp().ln_1p()
    } else if gap <= 0. {
        y + gap.exp().ln_1p()
    } else {
        gap
    }
}

fn learned_scores(raw: &[f32], valid: &[bool], temperature: f32, rollout: f32) -> Vec<f32> {
    let mut scores = vec![0f32; valid.len()];
    let mut row = [0f32; K + 1];
    let mut null = [0f32; K];
    let rows = scores.as_chunks_mut::<K>().0.iter_mut().zip(raw.as_chunks::<{ K * 4 }>().0);
    for (p, (out, heads)) in rows.enumerate() {
        for k in 0..K {
            row[k] = if valid[p * K + k] { heads[4 * k] } else { -1e4 };
            null[k] = heads[4 * k + 1];
        }
        row[K] = sum_f32(&null) / K as f32;
        row.iter_mut().for_each(|v| *v /= temperature);
        log_softmax_f32(&mut row);
        for k in 0..K {
            out[k] = row[k] + rollout * log_expit_f32(heads[4 * k + 3]);
        }
    }
    scores
}

fn geometric_scores(cost: &[f64]) -> Vec<f64> {
    let mut scores: Vec<f64> = cost.iter().map(|c| -(1e-8 + c).ln()).collect();
    for row in scores.as_chunks_mut::<K>().0 {
        let total = row.iter().skip(1).fold(row[0], |s, &v| logaddexp(s, v));
        row.iter_mut().for_each(|v| *v -= total);
    }
    scores
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Choice {
    pub(crate) rewrite: Move,
    pub(crate) score: f64,
    pub(crate) pair: usize,
}

pub(crate) struct Ranking {
    pub(crate) choices: Vec<Choice>,
    pub(crate) evidence: Evidence,
}

pub(crate) fn rank(x: &Mat, y: &[f64], learned: bool, width: usize) -> Ranking {
    let evidence = evidence(x, y, learned);
    let count = evidence.pairs.len();
    let mut scores: Vec<f64> = if learned {
        let raw = forward(&evidence.tokens, count, &MODEL);
        let temperature = MODEL.scalar("temperature").expect("policy temperature");
        let rollout = MODEL.scalar("rollout").expect("policy rollout weight");
        learned_scores(&raw, &evidence.valid, temperature, rollout).into_iter().map(f64::from).collect()
    } else {
        geometric_scores(&evidence.cost)
    };
    for (score, &ok) in scores.iter_mut().zip(&evidence.valid) {
        if !ok {
            *score = f64::NEG_INFINITY;
        }
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| match (scores[a].is_nan(), scores[b].is_nan()) {
        (false, false) => scores[b].partial_cmp(&scores[a]).unwrap(),
        (a_nan, b_nan) => a_nan.cmp(&b_nan),
    });
    let mut choices = Vec::with_capacity(width);
    let mut seen: Vec<(usize, usize, usize)> = Vec::new();
    for t in order {
        let (p, k) = (t / K, t % K);
        if !evidence.valid[t] {
            break;
        }
        let (i, j) = evidence.pairs[p];
        let (op, f) = OPS[k];
        if i >= 0 && f == Function::Id && matches!(op, crate::algebra::Binary::Add | crate::algebra::Binary::Mul) {
            let key = ((i as usize).min(j), (i as usize).max(j), k);
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
        }
        choices.push(Choice { rewrite: Move { i, j, k }, score: scores[t], pair: p });
        if choices.len() == width {
            break;
        }
    }
    Ranking { choices, evidence }
}

const LINKS: [Function; 8] = [Function::Square, Function::Cube, Function::Root, Function::Sin, Function::Cos, Function::Exp, Function::Logabs, Function::Tanh];

pub(crate) fn readout(x: &Mat) -> Mat {
    let n = x.rows();
    if x.cols() == 1 {
        let mut out = Mat::zeros(1 + LINKS.len(), n);
        for (k, f) in std::iter::once(Function::Id).chain(LINKS).enumerate() {
            for (o, v) in out.row_mut(k).iter_mut().zip(x.col_iter(0)) {
                *o = unary(f, v);
            }
        }
        return out;
    }
    let (u, v): (Vec<f64>, Vec<f64>) = (x.col(0), x.col(1));
    let mut out = Mat::zeros(2 * K + 5 * LINKS.len(), n);
    for (side, (left, right)) in [(&u, &v), (&v, &u)].into_iter().enumerate() {
        let arguments = Arguments::new(right);
        for (k, &(op, f)) in OPS.iter().enumerate() {
            let term = &arguments.terms[f as usize];
            for ((o, &a), &b) in out.row_mut(side * K + k).iter_mut().zip(left.iter()).zip(term) {
                *o = crate::algebra::combine(op, a, b);
            }
        }
    }
    let arguments: [Vec<f64>; 5] = [
        u.iter().zip(&v).map(|(a, b)| a + b).collect(),
        u.iter().zip(&v).map(|(a, b)| a - b).collect(),
        u.iter().zip(&v).map(|(a, b)| a * b).collect(),
        u.iter().zip(&v).map(|(a, b)| a / b).collect(),
        u.iter().zip(&v).map(|(a, b)| b / a).collect(),
    ];
    for (l, f) in LINKS.into_iter().enumerate() {
        for (a, argument) in arguments.iter().enumerate() {
            for (o, &t) in out.row_mut(2 * K + 5 * l + a).iter_mut().zip(argument) {
                *o = unary(f, t);
            }
        }
    }
    out
}

fn formula(index: usize, symbols: &[Expr]) -> Expr {
    if symbols.len() == 1 {
        let f = if index == 0 { Function::Id } else { LINKS[index - 1] };
        return unary_expr(f, &symbols[0]);
    }
    let (a, b) = (&symbols[0], &symbols[1]);
    if index < 2 * K {
        let (a, b) = if index >= K { (b, a) } else { (a, b) };
        return apply_expr(index % K, a, b);
    }
    let (link, j) = ((index - 2 * K) / 5, (index - 2 * K) % 5);
    let argument = match j {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a / b,
        _ => b / a,
    };
    unary_expr(LINKS[link], &argument)
}

struct Affine {
    index: usize,
    slope: f64,
    bias: f64,
    error: f64,
}

fn affine_fit(x: &Mat, y: &[f64]) -> Option<Affine> {
    if x.cols() > 2 || ptp(y) == 0. || ptp(y).is_nan() {
        return None;
    }
    let n = y.len();
    let a = readout(x);
    let middle = mean(y);
    let t: Vec<f64> = y.iter().map(|v| v - middle).collect();
    let mut best: Option<Affine> = None;
    let mut p = vec![0.; n];
    let mut squares = vec![0.; n];
    for index in 0..a.rows() {
        let row = a.row(index);
        let center = mean(row);
        for (o, v) in p.iter_mut().zip(row) {
            *o = v - center;
        }
        let slope = dot(&p, &t) / dot(&p, &p);
        for ((o, v), target) in squares.iter_mut().zip(&p).zip(&t) {
            let gap = slope * v - target;
            *o = gap * gap;
        }
        let error = pairwise_sum(&squares) / n as f64;
        if error.is_finite() && best.as_ref().is_none_or(|b| error < b.error) {
            best = Some(Affine { index, slope, bias: middle - slope * center, error });
        }
    }
    best
}

fn number(x: f64) -> Expr {
    match limit_denominator(x, 128) {
        Some(q) if (q.to_f64() - x).abs() < 1e-12 * x.abs().max(1.) => Expr::num(Num::Rat(q)),
        _ => Expr::float(x),
    }
}

pub(crate) fn affine(x: &Mat, y: &[f64]) -> Option<Expr> {
    let fit = affine_fit(x, y)?;
    if fit.error > 1e-15 * variance(y) {
        return None;
    }
    Some(number(fit.slope) * formula(fit.index, &Expr::inputs(x.cols())) + number(fit.bias))
}
