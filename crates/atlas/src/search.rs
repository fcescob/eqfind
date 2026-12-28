use std::sync::Arc;

use eqfind_certify::replay;
use eqfind_core::iter::combinations;
use eqfind_core::linalg::{ptp, std};
use eqfind_core::{Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use crate::calibrate::tune;
use crate::closure::close;
use crate::forge::invent;
use crate::policy::{Bank, rank, rank_bank};
use crate::support::max;
use crate::terms::{Binding, Vocabulary};
use crate::{fanout, module};

const BEAM: usize = 5;
const GROWTH: usize = 3;

#[derive(Clone, PartialEq, Debug)]
pub struct Program {
    pub expression: Expr,
    pub method: String,
}

fn table(x: &Mat, tape: &[Binding]) -> Option<Vec<Vec<f64>>> {
    let mut columns = x.columns();
    for binding in tape {
        let refs: Vec<&[f64]> = columns.iter().map(|c| &c[..]).collect();
        columns.push(binding.value(&refs)?);
    }
    Some(columns)
}

fn evaluate(expr: &Expr, columns: &[&[f64]], rows: usize) -> Option<Vec<f64>> {
    if expr.has_special() {
        return None;
    }
    Some(expr.eval_cols(columns, rows))
}

#[derive(Clone)]
struct State {
    data: Vec<Arc<Vec<f64>>>,
    live: Vec<usize>,
    tape: Vec<Binding>,
    score: f64,
}

impl State {
    fn table(&self) -> Vec<&[f64]> {
        self.live.iter().map(|&i| &self.data[i][..]).collect()
    }

    fn extend(&self, candidate: &Binding, score: f64) -> Option<State> {
        let operands: Vec<usize> = candidate.operands.iter().map(|&k| self.live[k]).collect();
        let binding = Binding { operands, ..candidate.clone() };
        if self.tape.contains(&binding) {
            return None;
        }
        let columns: Vec<&[f64]> = self.data.iter().map(|c| &c[..]).collect();
        let v = binding.value(&columns)?;
        if ptp(&v) == 0. || max(&v.iter().map(|x| x.abs()).collect::<Vec<_>>()) > 1e45 {
            return None;
        }
        let mut live = self.live.clone();
        live.push(self.data.len());
        let mut data = self.data.clone();
        data.push(Arc::new(v));
        let mut tape = self.tape.clone();
        tape.push(binding);
        Some(State { data, live, tape, score: self.score + score })
    }
}

type Answer = (Vec<(Binding, f64)>, Vec<Binding>);

fn frontier(front: &[State], y: &[f64], learned: bool, forge: bool) -> Vec<State> {
    let (width, limit) = (BEAM * 2, BEAM.min(2));
    let shared = (front.len() > 1).then(|| {
        let first = &front[0];
        let prefix = first.data.iter().enumerate().take_while(|&(i, x)| front[1..].iter().all(|s| Arc::ptr_eq(x, &s.data[i]))).count();
        Bank::new(&first.table(), y, Vocabulary::Macros, prefix)
    });
    let answers: Vec<Answer> = front
        .par_iter()
        .map(|state| {
            let table = state.table();
            if let Some(bank) = &shared {
                let choices = rank_bank(&table, y, learned, Some(table.len() - 1), width, bank.clone());
                return (choices, Vec::new());
            }
            let newest = (!state.tape.is_empty()).then(|| state.live.len() - 1);
            let choices = rank(&table, y, learned, Vocabulary::Macros, newest, width);
            let invented = if forge { invent(&table, y, Vocabulary::Macros, limit) } else { Vec::new() };
            (choices, invented)
        })
        .collect();
    let mut proposals: Vec<(f64, usize, Binding, f64)> = Vec::new();
    for (parent, (state, (choices, invented))) in front.iter().zip(answers).enumerate() {
        for binding in invented {
            proposals.push((state.score, parent, binding, 0.));
        }
        for (binding, score) in choices {
            proposals.push((state.score + score, parent, binding, score));
        }
    }
    let mut order: Vec<usize> = (0..proposals.len()).collect();
    order.sort_by(|&a, &b| (-proposals[a].0).partial_cmp(&(-proposals[b].0)).unwrap_or(std::cmp::Ordering::Equal));
    let mut result: Vec<State> = Vec::new();
    for k in order {
        let (_, parent, binding, score) = &proposals[k];
        let Some(child) = front[*parent].extend(binding, *score) else { continue };
        if result.iter().any(|s| s.tape == child.tape && s.live == child.live) {
            continue;
        }
        result.push(child);
        if result.len() == BEAM {
            break;
        }
    }
    result
}

struct Assembly {
    bindings: Vec<Binding>,
    residual: Expr,
    expr: Expr,
}

fn assemble(tape: &[Binding], leaf: &Expr, d: usize) -> Option<Assembly> {
    let count = d + tape.len();
    let mut required = vec![false; count];
    for i in leaf.inputs_used() {
        if i < count {
            required[i] = true;
        }
    }
    if !required[count - 1] {
        return None;
    }
    for k in (0..tape.len()).rev() {
        if required[d + k] {
            for &i in &tape[k].operands {
                required[i] = true;
            }
        }
    }
    let old = Expr::inputs(count);
    let mut ids: Vec<Option<usize>> = (0..count).map(|i| (i < d).then_some(i)).collect();
    let mut names: Vec<Expr> = old[..d].to_vec();
    let mut bindings = Vec::new();
    for (k, b) in tape.iter().enumerate() {
        if !required[d + k] {
            continue;
        }
        let mapping: Vec<usize> = b.operands.iter().map(|&i| ids[i]).collect::<Option<_>>()?;
        let binding = Binding { operands: mapping, ..b.clone() };
        ids[d + k] = Some(names.len());
        let term = binding.expression(&names);
        if term.is_constant() || term.has_special() {
            return None;
        }
        bindings.push(binding);
        names.push(term);
    }
    let renumbered: Vec<Expr> = (0..count).map(|i| old[ids[i].unwrap_or(i)].clone()).collect();
    let residual = leaf.substitute_inputs(&renumbered);
    let expr = residual.substitute_inputs(&names);
    if expr.is_constant() || expr.has_special() {
        return None;
    }
    Some(Assembly { bindings, residual, expr })
}

fn relative(pred: Option<Vec<f64>>, y: &[f64]) -> f64 {
    let Some(pred) = pred else { return f64::INFINITY };
    if !pred.iter().all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    let unit = max(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let scale = if unit != 0. { std(&y.iter().map(|v| v / unit).collect::<Vec<_>>()) } else { 0. };
    if scale == 0. {
        return f64::INFINITY;
    }
    max(&pred.iter().zip(y).map(|(p, y)| ((p - y) / unit).abs()).collect::<Vec<_>>()) / scale
}

fn readers(state: &State, y: &[f64], d: usize, sink: &mut dyn FnMut(&'static str, Expr) -> bool) -> bool {
    let columns = state.table();
    let k = columns.len() - 1;
    let z = Mat::from_fn(y.len(), k + 1, |i, j| columns[j][i]);
    if let Some(result) = close(&columns, y)
        && sink("closure", result)
    {
        return true;
    }
    if let Some(result) = module::finish(&z, y, &[k])
        && sink("module", result)
    {
        return true;
    }
    if let Some(result) = fanout::finish(&z, y, k as isize)
        && sink("fork", result)
    {
        return true;
    }
    if k < 4 {
        return match eqfind_leaf::finish(&z, y) {
            Some(result) => sink("leaf", result),
            None => false,
        };
    }
    let mut covers: Vec<Vec<bool>> = (0..d).map(|i| (0..d).map(|j| i == j).collect()).collect();
    for binding in &state.tape {
        let mut cover = vec![false; d];
        for &i in &binding.operands {
            cover.iter_mut().zip(&covers[i]).for_each(|(c, &o)| *c |= o);
        }
        covers.push(cover);
    }
    let selections = combinations(k, 3).into_iter().filter_map(|mut ids| {
        ids.push(k);
        (0..d).all(|axis| ids.iter().any(|&j| covers[state.live[j]][axis])).then_some(ids)
    });
    let names = Expr::inputs(k + 1);
    for ids in selections.take(2) {
        let panel = Mat::from_fn(y.len(), 4, |i, j| columns[ids[j]][i]);
        if let Some(result) = eqfind_leaf::finish(&panel, y) {
            let renamed: Vec<Expr> = ids.iter().map(|&j| names[j].clone()).collect();
            if sink("project", result.substitute_inputs(&renamed)) {
                return true;
            }
        }
    }
    false
}

fn continuations(state: &State, y: &[f64], d: usize, sink: &mut dyn FnMut(&[Binding], &'static str, Expr) -> bool) -> bool {
    if readers(state, y, d, &mut |method, result| sink(&state.tape, method, result)) {
        return true;
    }
    let before: Vec<&[f64]> = state.data[..state.data.len() - 1].iter().map(|c| &c[..]).collect();
    let (newest, earlier) = state.tape.split_last().expect("a state of the front has a letter");
    let live = &state.live[..state.live.len() - 1];
    if let Some((updated, result)) = tune(&before, live, newest, y) {
        let mut tape = earlier.to_vec();
        tape.push(updated);
        return sink(&tape, "calibrated", result);
    }
    false
}

struct Found {
    assembly: Assembly,
    method: &'static str,
}

fn search(x: &Mat, y: &[f64], learned: bool) -> Option<Found> {
    let (n, d) = x.shape();
    let inputs = x.columns();
    let input_refs: Vec<&[f64]> = inputs.iter().map(|c| &c[..]).collect();
    let mut states = vec![State { data: inputs.iter().cloned().map(Arc::new).collect(), live: (0..d).collect(), tape: Vec::new(), score: 0. }];
    for level in 0..GROWTH {
        states = frontier(&states, y, learned, level == 0);
        if states.is_empty() {
            break;
        }
        let found = states.par_iter().find_map_first(|state| {
            let names = Expr::inputs(state.data.len());
            let global: Vec<Expr> = state.live.iter().map(|&i| names[i].clone()).collect();
            let mut found = None;
            continuations(state, y, d, &mut |tape, method, result| {
                let leaf = result.substitute_inputs(&global);
                let Some(assembly) = assemble(tape, &leaf, d) else { return false };
                if relative(evaluate(&assembly.expr, &input_refs, n), y) <= 1e-8 {
                    found = Some(Found { assembly, method });
                    return true;
                }
                false
            });
            found
        });
        if found.is_some() {
            return found;
        }
    }
    None
}

pub fn learn(x: &Mat, y: &[f64], learned: bool) -> Option<Program> {
    let (n, d) = x.shape();
    if !(1..=10).contains(&d) || y.len() != n || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    if n < 112 || ptp(y) == 0. {
        return None;
    }
    let rows = Generator::new(90731).permutation(n);
    let cut = 448.min(7 * n / 8);
    let (fit, audit) = rows.split_at(cut);
    let y_fit: Vec<f64> = fit.iter().map(|&i| y[i]).collect();
    if ptp(&y_fit) == 0. {
        return None;
    }
    let Found { assembly, method } = search(&x.select_rows(fit), &y_fit, learned)?;
    let Assembly { bindings, residual, expr } = assembly;
    let columns = table(x, &bindings)?;
    let refs: Vec<&[f64]> = columns.iter().map(|c| &c[..]).collect();
    let reader = relative(evaluate(&residual, &refs, n), y);
    let expanded = relative(evaluate(&expr, &refs[..d], n), y);
    let error = if expanded > reader { expanded } else { reader };
    if !error.is_finite() || error > 1e-8 {
        return None;
    }
    let y_audit: Vec<f64> = audit.iter().map(|&i| y[i]).collect();
    let high = replay(&expr, &x.select_rows(audit), &y_audit, Some(40));
    if !high.is_finite() || high > 1e-8 {
        return None;
    }
    Some(Program { expression: expr, method: format!("atlas:{method}") })
}
