#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod context;
mod island;
mod population;
mod seeds;
mod support;
mod workspace;

use std::fmt;

use eqfind_core::{Expr, Mat};
use eqfind_evolve::formula::{decode_program, encode};
use eqfind_evolve::libcxx::{self, Mt19937_64};
use eqfind_evolve::{Data, Model, Op, Sums, Tree};
use rayon::prelude::*;

use context::{Candidate, Context, conditioned, contexts, simplify};
use island::Island;
use population::Population;
use seeds::decode_seeds;
use support::sum;
use workspace::Workspaces;

const RESULTS: usize = 8;

const SAMPLE: usize = 144;
const SPRINT_SAMPLE: usize = 88;
const ROUNDS: usize = 46;
const FINALISTS: usize = 24;

struct Answer {
    gain: f64,
    bias: f64,
    program: Vec<(Op, f64)>,
    loss: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefineError {
    Shape,
    NonFinite,
    Effort,
}

impl fmt::Display for RefineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            RefineError::Shape => "Expected X[n,d] and y[n] with n > 0",
            RefineError::NonFinite => "Expected finite observations",
            RefineError::Effort => "effort must be an integer from 1 to 4",
        })
    }
}

impl std::error::Error for RefineError {}

#[derive(Clone, Copy)]
struct Schedule {
    passes: u32,
    contexts: u32,
}

fn react(x: &[f64], y: &[f64], inputs: usize, seeds: &[Tree], seed: u64, schedule: Schedule, scale: f64) -> Vec<Answer> {
    let n = y.len();
    assert_eq!(x.len(), n * inputs, "expected {n} rows of {inputs} inputs");
    if n == 0 {
        return Vec::new();
    }
    rayon::scope(|_| search(x, y, inputs, seeds, seed, schedule, scale))
}

fn search(x: &[f64], y: &[f64], d: usize, seeds: &[Tree], seed: u64, schedule: Schedule, scale: f64) -> Vec<Answer> {
    let n = y.len();
    let mut rng = Mt19937_64::new(seed);
    let imported = decode_seeds(seeds, d);
    let columns: Vec<Vec<f64>> = (0..d).map(|j| (0..n).map(|i| x[i * d + j]).collect()).collect();
    let offset = sum(y) / n as f64;
    let target: Vec<f64> = y.iter().map(|&value| value - offset).collect();
    let full = Workspaces::new(&target, &columns);
    if !(full.target_square() > 0.0) {
        return Vec::new();
    }
    let mut archive = Population::new();
    let mut models: Vec<Model> = imported.iter().map(|tree| Model::new(*tree)).collect();
    full.refine(&mut models, 30);
    for model in &models {
        archive.offer(&model.tree, model.fit);
    }
    let mut row: Vec<usize> = (0..n).collect();
    let m = n.min(SAMPLE);
    for pass in 0..schedule.passes {
        if !(archive.champion.fit.loss > 1e-23) {
            break;
        }
        if pass % 3 == 1 {
            let limit = m.max(9 * n / 10);
            libcxx::partial_sort_scalar_by(&mut row, limit, |&a, &b| y[a].abs() < y[b].abs());
            libcxx::shuffle(&mut row[..limit], &mut rng);
        } else {
            libcxx::shuffle(&mut row, &mut rng);
            if pass % 3 == 0 {
                let (low, high) = libcxx::minmax_element_by(y, |a, b| a < b).expect("the table has rows");
                for (slot, extreme) in [low, high].into_iter().enumerate() {
                    let at = row.iter().position(|&r| r == extreme).expect("every row is listed once");
                    row.swap(slot, at);
                }
            }
        }
        let sample = &row[..m];
        let mut part: Vec<f64> = sample.iter().map(|&r| y[r]).collect();
        let cols: Vec<Vec<f64>> = columns.iter().map(|column| sample.iter().map(|&r| column[r]).collect()).collect();
        let mean = sum(&part) / m as f64;
        for value in &mut part {
            *value -= mean;
        }
        let subset = Workspaces::new(&part, &cols);
        if !(subset.target_square() > 0.0) {
            continue;
        }
        let mut source = imported.clone();
        source.extend(archive.frontier(18).iter().map(|model| model.tree));
        let mut island = Island::new(&subset, mean, scale, &mut rng);
        island.run(&source, ROUNDS);
        models.clear();
        models.extend(island.population().bins().iter().flat_map(|bin| bin.items().iter().take(4)));
        full.refine(&mut models, 32);
        for model in &models {
            archive.offer(&model.tree, model.fit);
        }
    }

    let mut finalists: Vec<Model> = archive.bins().iter().flat_map(|bin| bin.items().iter().copied()).collect();
    libcxx::sort_by(&mut finalists, |a, b| a.rank(0.005) < b.rank(0.005));
    finalists.truncate(FINALISTS);
    finalists.par_iter_mut().with_max_len(1).for_each_init(
        || full.take(),
        |workspace, model| {
            workspace.data.prune(model);
            workspace.data.refine(model, 60);
        },
    );
    let mut answers: Vec<Candidate> = Vec::with_capacity(finalists.len());
    for model in &mut finalists {
        model.fit.bias += offset;
        answers.push(Candidate { context: Context::default(), model: *model, loss: model.fit.loss, extra: Vec::new() });
    }
    if schedule.contexts != 0 && archive.champion.fit.loss > 1e-21 {
        let covers = contexts(&mut full.take().data, y, scale, &archive);
        let mut solved = false;
        'passes: for _ in 0..schedule.contexts {
            for &cover in &covers {
                let start = answers.len();
                conditioned(&full, y, scale, cover, &mut rng, &mut answers);
                for answer in &answers[start..] {
                    solved |= answer.loss < 1e-22;
                }
                if solved {
                    break 'passes;
                }
            }
        }
    }
    finish(answers, &mut full.take().data, y, scale)
}

fn finish(mut answers: Vec<Candidate>, data: &mut Data, y: &[f64], scale: f64) -> Vec<Answer> {
    let mut scratch = vec![0.0; y.len()];
    for answer in &mut answers {
        simplify(answer, data, y, scale, &mut scratch);
    }
    libcxx::sort_by(&mut answers, |a, b| a.score() < b.score());

    let mut found: Vec<Answer> = Vec::with_capacity(RESULTS);
    for answer in &answers {
        let loss = answer.loss;
        let mut duplicate = false;
        for previous in &found {
            duplicate |= (previous.loss - loss).abs() <= loss.mul_add(1e-7, 1e-24);
        }
        if duplicate {
            continue;
        }
        found.push(emit(answer, scale));
        if found.len() == RESULTS {
            break;
        }
    }
    found
}

fn sprint_search(x: &Mat, y: &[f64], seeds: &[Tree], seed: u64, scale: f64) -> Vec<Answer> {
    let (n, d) = x.shape();
    let mut rng = Mt19937_64::new(seed);
    let offset = sum(y) / n as f64;
    let target: Vec<_> = y.iter().map(|v| v - offset).collect();
    let columns: Vec<Vec<_>> = (0..d).map(|j| x.as_slice().chunks_exact(d).map(|row| row[j]).collect()).collect();
    let mut full = Data::new(&target, &columns);
    let imported = decode_seeds(seeds, d);
    let mut models = Vec::with_capacity(imported.len() + 2 * population::LEVELS);
    for tree in &imported {
        let fit = full.eval_fit(tree, Sums::Fused);
        if Population::admits(&fit) {
            models.push(Model { tree: *tree, fit });
        }
    }

    // Keep poles from monopolizing the proposal objective. An extreme may
    // also be the only signal; keep it if the interior is constant.
    let m = n.min(SPRINT_SAMPLE);
    let keep = m.max(n - n / 20);
    let mut rows: Vec<_> = (0..n).collect();
    rows.select_nth_unstable_by(keep - 1, |&i, &j| target[i].abs().total_cmp(&target[j].abs()));
    libcxx::shuffle(&mut rows[..keep], &mut rng);
    rows.truncate(m);
    if rows.iter().all(|&i| y[i] == y[rows[0]])
        && let Some(i) = y.iter().position(|&v| v != y[rows[0]])
    {
        rows[0] = i;
    }
    let mut part: Vec<_> = rows.iter().map(|&i| y[i]).collect();
    let mean = sum(&part) / m as f64;
    for v in &mut part {
        *v -= mean;
    }
    let sample: Vec<Vec<_>> = columns.iter().map(|column| rows.iter().map(|&i| column[i]).collect()).collect();
    let subset = Workspaces::new(&part, &sample);
    let (mut population, bank) = Island::new(&subset, mean, scale, &mut rng).sprint(&imported);

    // Re-rank across sizes before polishing: invalid domains and fits to
    // sample outliers must not displace models that explain all the rows.
    for bin in population.bins() {
        for item in bin.items().iter().take(2) {
            let fit = full.eval_fit(&item.tree, Sums::Fused);
            if Population::admits(&fit) {
                models.push(Model { tree: item.tree, fit });
            }
        }
    }
    models.sort_unstable_by(|a, b| a.rank(0.02).total_cmp(&b.rank(0.02)));
    let mut answers = Vec::with_capacity(12);
    for mut model in models.into_iter().take(12) {
        full.refine(&mut model, 25);
        if Population::admits(&model.fit) {
            model.fit.bias += offset;
            answers.push(Candidate { context: Context::default(), model, loss: model.fit.loss, extra: Vec::new() });
        }
    }
    island::recombine(&mut full, &population, &bank, offset, &mut rng, &mut answers);
    if !answers.iter().any(|a| a.loss < 1e-12)
        && let Some(mut model) = island::tangent::complete(&mut subset.take().data, &mut population, &bank, &mut full)
    {
        model.fit.bias += offset;
        answers.push(Candidate { context: Context::default(), model, loss: model.fit.loss, extra: Vec::new() });
    }
    finish(answers, &mut full, y, scale)
}

fn extend(program: &mut Vec<(Op, f64)>, tree: &Tree) {
    program.extend(tree.genes().iter().map(|gene| (gene.op, gene.k)));
}

fn emit(answer: &Candidate, scale: f64) -> Answer {
    let Candidate { context: c, model, loss, extra } = answer;
    let fit = model.fit;
    let mut program = Vec::new();
    if c.base.is_empty() && extra.is_empty() {
        extend(&mut program, &model.tree);
        return Answer { gain: fit.gain, bias: fit.bias, program, loss: *loss };
    }
    if !c.base.is_empty() {
        extend(&mut program, &c.base);
        if c.multiplier != 1.0 {
            program.push((Op::Gain, c.multiplier));
        }
    }
    extend(&mut program, &model.tree);
    if fit.gain != 1.0 {
        program.push((Op::Gain, fit.gain));
    }
    if fit.bias != 0.0 {
        program.push((Op::Shift, fit.bias));
    }
    for (tree, k) in extra {
        if *k == 0.0 {
            continue;
        }
        extend(&mut program, tree);
        program.push((Op::Add, *k));
    }
    if c.base.is_empty() {
        return Answer { gain: 1.0, bias: 0.0, program, loss: *loss };
    }
    if c.map != Op::Var {
        program.push((c.map, 1.0));
    }
    if c.after != 0.0 {
        program.push((Op::Shift, c.after));
    }
    program.push((c.combine, 1.0));
    Answer { gain: 1.0 / scale, bias: 0.0, program, loss: *loss }
}

fn number(x: f64) -> Expr {
    if x.fract() == 0.0 && x.abs() <= 1e6 { Expr::int(x as i128) } else { Expr::float(x) }
}

pub fn refine(x: &Mat, y: &[f64], seeds: &[Expr], seed: u64, effort: u32) -> Result<Vec<Expr>, RefineError> {
    solve(x, y, seeds, seed, Plan::Refine(effort))
}

/// Search one compact population and refit its leading expressions on all rows.
pub fn sprint(x: &Mat, y: &[f64], seeds: &[Expr], seed: u64) -> Result<Vec<Expr>, RefineError> {
    solve(x, y, seeds, seed, Plan::Sprint)
}

/// Continue a compact population on one extremes-inclusive sample and
/// one interior sample. Refit across both strata without opening further
/// searches in transformed coordinates.
pub fn follow(x: &Mat, y: &[f64], seeds: &[Expr], seed: u64) -> Result<Vec<Expr>, RefineError> {
    solve(x, y, seeds, seed, Plan::Follow)
}

enum Plan {
    Sprint,
    Follow,
    Refine(u32),
}

fn solve(x: &Mat, y: &[f64], seeds: &[Expr], seed: u64, plan: Plan) -> Result<Vec<Expr>, RefineError> {
    let (n, d) = x.shape();
    if n == 0 || y.len() != n {
        return Err(RefineError::Shape);
    }
    if !y.iter().all(|v| v.is_finite()) || !x.is_finite() {
        return Err(RefineError::NonFinite);
    }
    if let Plan::Refine(k) = plan
        && !(1..=4).contains(&k)
    {
        return Err(RefineError::Effort);
    }
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if lo == hi {
        return Ok(vec![number(lo)]);
    }
    if d == 0 {
        return Ok(vec![number(eqfind_core::linalg::mean(y))]);
    }
    let scale = lo.abs().max(hi.abs());
    let programs = encode(seeds, d);
    let scaled: Vec<f64> = y.iter().map(|&value| value / scale).collect();
    let answers = match plan {
        Plan::Sprint => sprint_search(x, &scaled, &programs, seed, scale),
        Plan::Follow => react(x.as_slice(), &scaled, d, &programs, seed, Schedule { passes: 2, contexts: 0 }, scale),
        Plan::Refine(k) => react(x.as_slice(), &scaled, d, &programs, seed, Schedule { passes: 3 * k, contexts: k }, scale),
    };
    Ok(answers.iter().filter_map(|answer| decode_program(answer.program.iter().copied(), answer.gain, answer.bias, 0.0, scale)).collect())
}

#[test]
fn sprint_retains_signal_confined_to_an_extreme_row() {
    let x = Mat::from_fn(160, 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
    let mut y = vec![3.0; 160];
    y[0] = -4.0;
    let models = sprint(&x, &y, &[], 23).unwrap();
    let predicted = eqfind_core::values(&models[0], &x);
    assert!(predicted.iter().zip(y).all(|(&estimate, truth)| (estimate - truth).abs() < 1e-12));
}
