use std::sync::LazyLock;

use eqfind_attention::{Model, forward};
use eqfind_core::linalg::{all_finite, max_abs, ptp};
use eqfind_core::{Expr, Mat};
use eqfind_lift::InvalidTable;

use crate::actions::{self, ACTIONS, COUNT, Op, WIDTH, atom, heuristic, residual, symbolic};
use crate::support::{descending, pairwise_sum32};

const CHECKPOINT: &[u8] = include_bytes!("../algebra_action.npz");

static MODEL: LazyLock<Model> = LazyLock::new(|| Model::from_bytes(CHECKPOINT).expect("embedded algebra_action.npz is a valid checkpoint"));
static TEMPERATURE: LazyLock<f32> = LazyLock::new(|| MODEL.scalar("temperature").expect("embedded algebra_action.npz carries its temperature"));

const ROWS: usize = 288;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    column: usize,
    action: usize,
    score: f64,
}

impl Step {
    fn compose(&self, result: &Expr, symbol: &Expr) -> Expr {
        let (op, k) = ACTIONS[self.action];
        let f = symbolic(k, symbol);
        match op {
            Op::Add => result + &f,
            Op::Sub => result - &f,
            Op::Mul => result * &f,
            Op::Div | Op::Keep => result / &f,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Logits {
    values: Vec<f32>,
    finite: Vec<bool>,
    varies: Vec<bool>,
}

fn logits(x: &Mat, y: &[f64], learned: bool) -> Option<Logits> {
    let d = x.cols();
    if x.rows() < 32 || d < 2 || y.len() != x.rows() || ptp(y) == 0. {
        return None;
    }
    let n = x.rows().min(ROWS);
    let mut columns = vec![0.; n * d];
    for (j, column) in columns.chunks_exact_mut(n).enumerate() {
        for (v, x) in column.iter_mut().zip(x.col_iter(j)) {
            *v = x;
        }
    }
    let columns: Vec<&[f64]> = columns.chunks_exact(n).collect();
    let (tokens, finite) = actions::table(&columns, &y[..n]);
    let finite = finite.concat();
    let mut values: Vec<f32> = if learned {
        let temperature = *TEMPERATURE;
        forward(&tokens, d, &MODEL).iter().step_by(MODEL.outputs()).map(|&v| v / temperature).collect()
    } else {
        tokens.as_chunks::<WIDTH>().0.iter().map(|token| 12. * heuristic(token)).collect()
    };
    for (v, &fine) in values.iter_mut().zip(&finite) {
        if !fine {
            *v = f32::NEG_INFINITY;
        }
    }
    Some(Logits { values, finite, varies: columns.iter().map(|c| ptp(c) != 0.).collect() })
}

fn log_softmax(row: &mut [f32]) {
    let mut top = row[0];
    for &v in &row[1..] {
        if v > top || v.is_nan() {
            top = v;
        }
    }
    if !top.is_finite() {
        top = 0.;
    }
    let mut mass = [0f32; COUNT];
    for (v, m) in row.iter_mut().zip(&mut mass) {
        *v -= top;
        *m = v.exp();
    }
    let total = pairwise_sum32(&mass).ln();
    for v in row.iter_mut() {
        *v -= total;
    }
}

fn rank(x: &Mat, y: &[f64], learned: bool) -> Vec<Step> {
    let Some(mut logits) = logits(x, y, learned) else { return Vec::new() };
    let mut steps = Vec::new();
    let rows = logits.values.as_chunks_mut::<COUNT>().0.iter_mut().zip(logits.finite.as_chunks::<COUNT>().0).zip(&logits.varies);
    for (column, ((row, finite), &varies)) in rows.enumerate() {
        log_softmax(row);
        if varies {
            steps.extend((1..COUNT).filter(|&a| finite[a]).map(|action| Step { column, action, score: row[action] as f64 }));
        }
    }
    steps.sort_by(|a, b| descending(a.score, b.score));
    steps
}

fn next(x: &Mat, y: &[f64], step: &Step) -> Option<(Mat, Vec<f64>)> {
    let (op, k) = ACTIONS[step.action];
    let z: Vec<f64> = y.iter().zip(x.col_iter(step.column)).map(|(&y, v)| residual(y, atom(k, v), op)).collect();
    if !all_finite(&z) || ptp(&z) == 0. || max_abs(&z) > 1e55 {
        return None;
    }
    let rest: Vec<usize> = (0..x.cols()).filter(|&j| j != step.column).collect();
    Some((x.select_cols(&rest), z))
}

fn finish(x: &Mat, y: &[f64], deep: bool) -> Result<Option<Expr>, InvalidTable> {
    if let Some(expr) = eqfind_recursive::fit(x, y) {
        return Ok(Some(expr));
    }
    if let Some(expr) = eqfind_lift::fit(x, y)? {
        return Ok(Some(expr));
    }
    if deep {
        let prior = eqfind_policy::predict(x, y);
        return Ok(eqfind_holes::propose(x, y, &prior).into_iter().next());
    }
    Ok(None)
}

pub fn propose(x: &Mat, y: &[f64], learned: bool, width: usize, sink: &mut dyn FnMut(Expr) -> bool) -> Result<bool, InvalidTable> {
    let d = x.cols();
    if y.len() < 96 || !(2..=9).contains(&d) {
        return Ok(false);
    }
    let names = Expr::inputs(d);
    let without = |symbols: &[Expr], column: usize| -> Vec<Expr> { symbols.iter().enumerate().filter(|&(j, _)| j != column).map(|(_, v)| v.clone()).collect() };
    let mut roots = rank(x, y, learned);
    roots.truncate(width);
    for (i, root) in roots.iter().enumerate() {
        let Some((table, t)) = next(x, y, root) else { continue };
        let args = without(&names, root.column);
        let child = rank(&table, &t, learned).into_iter().next();
        let branch = child.as_ref().and_then(|step| next(&table, &t, step));
        let deep = i == 0;
        let small = branch.is_some() && child.is_some_and(|step| step.score >= -1.);
        if let Some(found) = finish(&table, &t, deep && !small)? {
            let expr = found.substitute_inputs(&args);
            if sink(root.compose(&expr, &names[root.column])) {
                return Ok(true);
            }
        }
        if let (Some(child), Some((table, t))) = (child, branch) {
            let other = without(&args, child.column);
            if let Some(found) = finish(&table, &t, deep && small)? {
                let inner = found.substitute_inputs(&other);
                let expr = child.compose(&inner, &args[child.column]);
                if sink(root.compose(&expr, &names[root.column])) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}
