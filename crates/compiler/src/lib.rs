mod algebra;
mod evidence;
mod induce;
mod planner;
mod policy;
mod program;
mod refine;

use eqfind_core::linalg::{all_finite, ptp, std};
use eqfind_core::{Columns, Expr, Mat, check};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use algebra::{Binary, Move, OPS, apply_expr, unary_expr};
use induce::{Proposal, induce};
pub use program::Program;
use program::{Instruction, Kind};

const BEAM: usize = 5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct InvalidTable;

impl std::fmt::Display for InvalidTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("expected a finite table with 1..10 inputs and one response")
    }
}

impl std::error::Error for InvalidTable {}

#[derive(Clone)]
struct State {
    x: Mat,
    y: Vec<f64>,
    names: Vec<Expr>,
    steps: Vec<Instruction>,
    score: f64,
}

impl State {
    fn advance(&self, rewrite: Move, score: f64) -> Option<State> {
        let (x, demand) = rewrite.transform(&self.x, &self.y)?;
        let mut names = self.names.clone();
        let (op, f) = rewrite.operation();
        let (kind, term) = if rewrite.i < 0 {
            (Kind::Demand, unary_expr(f, &names[rewrite.j]))
        } else {
            let i = rewrite.i as usize;
            names[i] = apply_expr(rewrite.k, &names[i], &names[rewrite.j]);
            (Kind::Merge, names[i].clone())
        };
        names.remove(rewrite.j);
        let mut steps = self.steps.clone();
        steps.push(Instruction {
            kind,
            operands: vec![rewrite.i, rewrite.j as isize],
            operation: format!("{}{}", op.symbol(), f.name()),
            term,
            rewrite: Some(rewrite),
        });
        Some(State { x, y: demand.unwrap_or_else(|| self.y.clone()), names, steps, score })
    }

    fn introduce(&self, chart: &Proposal) -> State {
        let (i, j) = chart.axes;
        let mut names = self.names.clone();
        names[i] = chart.expression.substitute_inputs(&self.names);
        let term = names[i].clone();
        names.remove(j);
        let keep: Vec<usize> = (0..self.x.cols()).filter(|&c| c != j).collect();
        let mut x = self.x.select_cols(&keep);
        x.set_col(i, &chart.values);
        let mut steps = self.steps.clone();
        steps.push(Instruction { kind: Kind::Induce, operands: vec![i as isize, j as isize], operation: "estimated".to_owned(), term, rewrite: None });
        State { x, y: self.y.clone(), names, steps, score: self.score - 1. - chart.defect }
    }

    fn lift(&self, expr: &Expr) -> Expr {
        let mut result = expr.substitute_inputs(&self.names);
        for step in self.steps.iter().rev() {
            if step.kind == Kind::Demand {
                let op = OPS[step.rewrite.expect("a demand step is a rewrite").k].0;
                result = match op {
                    Binary::Add => result - &step.term,
                    Binary::Sub => result + &step.term,
                    Binary::Mul => result / &step.term,
                    Binary::Div => result * &step.term,
                };
            }
        }
        result
    }

    fn equivalent(&self, other: &State) -> bool {
        let subset = |a: &[Expr], b: &[Expr]| a.iter().all(|name| b.contains(name));
        let stack = |s: &State| -> Vec<(String, Expr)> {
            s.steps.iter().filter(|step| step.kind == Kind::Demand).map(|step| (step.operation.clone(), step.term.clone())).collect()
        };
        subset(&self.names, &other.names) && subset(&other.names, &self.names) && stack(self) == stack(other)
    }
}

fn error(expr: &Expr, cols: &Columns, y: &[f64]) -> f64 {
    if expr.free_symbols().is_empty() {
        return f64::INFINITY;
    }
    let Some(pred) = check::predict(expr, cols) else { return f64::INFINITY };
    let worst = pred.iter().zip(y).fold(0f64, |m, (p, t)| m.max((p - t).abs()));
    let spread = std(y);
    worst / if spread > 1e-100 { spread } else { 1e-100 }
}

fn regular(steps: &[Instruction], x: &Mat, y: &[f64]) -> bool {
    let original = Columns::new(x);
    let mut x = x.clone();
    let mut y = y.to_vec();
    for step in steps {
        match step.rewrite {
            None => {
                let Some(v) = check::predict(&step.term, &original) else { return false };
                let (i, j) = (step.operands[0] as usize, step.operands[1] as usize);
                let keep: Vec<usize> = (0..x.cols()).filter(|&c| c != j).collect();
                x = x.select_cols(&keep);
                x.set_col(i, &v);
            }
            Some(rewrite) => {
                let Some((table, demand)) = rewrite.transform(&x, &y) else { return false };
                x = table;
                if let Some(demand) = demand {
                    y = demand;
                }
            }
        }
    }
    true
}

fn frontier(states: &[State], learned: bool) -> Vec<State> {
    let plans: Vec<Vec<(Move, f64)>> = states.par_iter().map(|state| planner::plan(&state.x, &state.y, learned, 2 * BEAM)).collect();
    let mut proposed: Vec<(f64, usize, Move)> = Vec::new();
    for (at, (state, plan)) in states.iter().zip(plans).enumerate() {
        for (rewrite, score) in plan {
            proposed.push((state.score + score, at, rewrite));
        }
    }
    proposed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut selected: Vec<State> = Vec::new();
    for (score, at, rewrite) in proposed {
        let Some(node) = states[at].advance(rewrite, score) else { continue };
        if selected.iter().any(|seen| seen.equivalent(&node)) {
            continue;
        }
        selected.push(node);
        if selected.len() == BEAM {
            break;
        }
    }
    selected
}

struct Found {
    steps: Vec<Instruction>,
    expression: Expr,
    method: &'static str,
}

fn search(x: &Mat, y: &[f64], learned: bool, levels: usize) -> Option<Found> {
    let cols = Columns::new(x);
    let accept = |node: &State, leaf: Expr, method: &'static str| -> Option<(Expr, &'static str)> {
        let expression = node.lift(&leaf);
        (error(&expression, &cols, y) <= 1e-8).then_some((expression, method))
    };
    let local = |node: &State| {
        let affine = || policy::affine(&node.x, &node.y).and_then(|leaf| accept(node, leaf, "affine"));
        let leaf = || eqfind_leaf::finish(&node.x, &node.y).and_then(|leaf| accept(node, leaf, "leaf"));
        (node.x.cols() <= 2).then(affine).flatten().or_else(|| (node.x.cols() <= 4).then(leaf).flatten())
    };
    let extended = |node: &State| {
        let lifted = || eqfind_lift::fit(&node.x, &node.y).ok().flatten().and_then(|leaf| accept(node, leaf, "lift"));
        (node.x.cols() <= 5).then(lifted).flatten()
    };
    let found = |node: &State, (expression, method): (Expr, &'static str)| Found { steps: node.steps.clone(), expression, method };
    let mut states = vec![State { x: x.clone(), y: y.to_vec(), names: Expr::inputs(x.cols()), steps: Vec::new(), score: 0. }];
    let mut expensive: Vec<State> = Vec::new();
    for _ in 0..levels {
        let best = &states[0];
        let (mut next, charts) = rayon::join(|| frontier(&states, learned), || if best.x.cols() >= 3 { induce(&best.x, &best.y, 1) } else { Vec::new() });
        if let Some(chart) = charts.first() {
            next.push(best.introduce(chart));
        }
        if next.is_empty() {
            break;
        }
        let readouts: Vec<_> = next.par_iter().map(local).collect();
        if let Some((at, readout)) = readouts.into_iter().enumerate().find_map(|(at, readout)| Some((at, readout?))) {
            return Some(found(&next[at], readout));
        }
        if let Some(chart) = charts.first()
            && let Some((register, leaf)) = refine::polish(&best.x, &best.y, chart)
        {
            let node = best.introduce(&register);
            if let Some(readout) = accept(&node, leaf, "joint") {
                return Some(found(&node, readout));
            }
        }
        if (2..=5).contains(&next[0].x.cols()) {
            expensive.push(next[0].clone());
        }
        let readouts: Vec<_> = next[..next.len().min(2)].par_iter().map(extended).collect();
        if let Some((at, readout)) = readouts.into_iter().enumerate().find_map(|(at, readout)| Some((at, readout?))) {
            return Some(found(&next[at], readout));
        }
        states = next;
    }
    let mut node: Option<&State> = None;
    for state in &expensive {
        if node.is_none_or(|n| state.x.cols().abs_diff(3) < n.x.cols().abs_diff(3)) {
            node = Some(state);
        }
    }
    let node = node?;
    let prior = eqfind_policy::predict(&node.x, &node.y);
    let meet = eqfind_holes::propose(&node.x, &node.y, &prior).into_iter().find_map(|leaf| accept(node, leaf, "meet"))?;
    Some(found(node, meet))
}

pub fn learn(x: &Mat, y: &[f64], learned: bool) -> Result<Option<Program>, InvalidTable> {
    let (n, d) = x.shape();
    if !(1..=10).contains(&d) || y.len() != n || !x.is_finite() || !all_finite(y) {
        return Err(InvalidTable);
    }
    let levels = d - 1;
    if levels == 0 || n < 96 || ptp(y) == 0. || (0..d).any(|c| ptp(&x.col(c)) == 0.) {
        return Ok(None);
    }
    let rows = Generator::new(90731).permutation(n);
    let (fit, audit) = rows.split_at(448.min(7 * n / 8));
    let pick = |rows: &[usize]| -> (Mat, Vec<f64>) { (x.select_rows(rows), rows.iter().map(|&r| y[r]).collect()) };
    let (panel_x, panel_y) = pick(fit);
    if ptp(&panel_y) == 0. {
        return Ok(None);
    }
    let Some(found) = search(&panel_x, &panel_y, learned, levels) else { return Ok(None) };
    if !regular(&found.steps, x, y) {
        return Ok(None);
    }
    let error = error(&found.expression, &Columns::new(x), y);
    if error > 1e-8 || !error.is_finite() {
        return Ok(None);
    }
    let (audit_x, audit_y) = pick(audit);
    let high = eqfind_certify::replay(&found.expression, &audit_x, &audit_y, Some(40));
    if !high.is_finite() || high > 1e-8 {
        return Ok(None);
    }
    Ok(Some(Program { expression: found.expression, method: found.method.to_owned() }))
}
