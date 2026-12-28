use eqfind_core::linalg::{max_abs, ptp};
use eqfind_core::{Expr, Formula, Mat};
use eqfind_native::Program;
use eqfind_native::fit::LIMIT;
use eqfind_native::fragments::{Forest, View};
use eqfind_npyrand::Generator;
use rustc_hash::FxHashSet;

use crate::Error;
use crate::resolve::{Continuation, continuation, finalize, resolve};
use crate::solvers::{native, project, quotient, refine};
use crate::support::varies;
use crate::tournament::Tournament;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    draws: usize,
    views: usize,
    effort: u32,
    seed: u64,
    depth: usize,
    revisit: usize,
}

impl Policy {
    const DRAWS: usize = 2048;

    pub(crate) fn effort(&self) -> u32 {
        self.effort
    }

    pub(crate) fn seed(&self) -> u64 {
        self.seed
    }
}

impl Default for Policy {
    fn default() -> Policy {
        Policy { draws: Policy::DRAWS, views: 2, effort: 3, seed: 7119, depth: 3, revisit: 768 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Request {
    pub draws: usize,
    pub seed: u64,
    pub temperature: f64,
    pub elementary: bool,
}

pub trait Proposer: Sync {
    fn propose(&self, x: &Mat, y: &[f64], request: &Request) -> Result<Vec<Program>, String>;
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Sketch {
    pub(crate) raw: Vec<Program>,
    pub(crate) lifted: Vec<Program>,
    pub(crate) views: Vec<(View, Vec<Program>)>,
}

#[derive(Clone, Debug)]
pub struct Extended {
    pub formula: Formula,
}

pub fn pursue(x: &Mat, y: &[f64], seeds: &[Expr]) -> Vec<Expr> {
    let unit = max_abs(y);
    if unit == 0. || !varies(x) {
        return Vec::new();
    }
    if !(unit < 1e-60 || unit > 1e60) {
        return project(x, y, seeds).unwrap_or_default();
    }
    let scaled: Vec<f64> = y.iter().map(|v| v / unit).collect();
    let expressions = project(x, &scaled, seeds).unwrap_or_default();
    expressions.into_iter().map(|p| Expr::float(unit) * p).collect()
}

fn preliminary(x: &Mat, y: &[f64], prior: &Formula) -> (Option<Formula>, Vec<Expr>) {
    if ptp(y) == 0. || y.len() < 48 || !varies(x) {
        return (Some(prior.clone()), Vec::new());
    }
    let mut contest = Tournament::new(x, y, prior);
    if contest.solved() {
        return (Some(prior.clone()), Vec::new());
    }
    let sparse = pursue(x, y, &[]);
    contest.offer("frontier:pursuit", sparse.iter().cloned());
    let winner = contest.solved().then(|| contest.into_best().model);
    (winner, sparse)
}

fn prepare(x: &Mat, y: &[f64], prior: &Formula, sketch: &Sketch, policy: &Policy, sparse: &[Expr]) -> Result<(Formula, Option<Continuation>), Error> {
    let mut contest = Tournament::new(x, y, prior);
    contest.offer("frontier:pursuit", sparse.iter().cloned());
    if !sketch.raw.is_empty() {
        contest.offer("frontier:prior", native(x, y, &sketch.raw, policy.seed, LIMIT)?);
    }
    if !contest.solved() && !sketch.lifted.is_empty() {
        contest.offer("frontier:transport", native(x, y, &sketch.lifted, policy.seed + 1, LIMIT)?);
    }
    if !contest.solved() && !sketch.raw.is_empty() {
        contest.offer_from("frontier:quotient", |sink| quotient(x, y, &sketch.raw[..sketch.raw.len().min(1024)], sink))?;
    }
    if !contest.solved() && !sketch.raw.is_empty() {
        contest.offer("frontier:augmented", pursue(x, y, &contest.leaders(prior, 10)));
    }
    if !contest.solved() {
        contest.offer("frontier:reactor", refine(x, y, &contest.leaders(prior, 20), policy.seed, policy.effort)?);
    }
    let symbols = Expr::inputs(x.cols());
    for (i, (path, programs)) in sketch.views.iter().enumerate() {
        if contest.solved() {
            break;
        }
        let seed = policy.seed + i as u64;
        let u = x.select_cols(&path.axes);
        let seeds = native(&u, &path.y, programs, seed, 8)?;
        let sparse_child = pursue(&u, &path.y, &[]);
        contest.try_offer(&format!("frontier:inner{i}"), sparse_child.iter().map(|c| path.compose(c, &symbols)))?;
        if contest.solved() {
            break;
        }
        let children = refine(&u, &path.y, &seeds, seed, 1)?;
        contest.try_offer(&format!("frontier:child{i}"), children.iter().map(|c| path.compose(c, &symbols)))?;
    }
    let leaders = (!contest.solved()).then(|| contest.leaders(prior, 20));
    let formula = contest.into_best().model;
    let work = match leaders {
        Some(leaders) => Some(continuation(x, y, sketch, leaders, policy.depth)?),
        None => None,
    };
    Ok((formula, work))
}

fn merge(raw: &mut Vec<Program>, more: Vec<Program>) {
    let mut seen: FxHashSet<Program> = raw.iter().cloned().collect();
    for program in more {
        if seen.insert(program.clone()) {
            raw.push(program);
        }
    }
}

fn sketch(x: &Mat, y: &[f64], policy: &Policy, proposer: Option<&dyn Proposer>) -> Result<Sketch, Error> {
    let Some(proposer) = proposer.filter(|_| policy.draws != 0) else {
        return Ok(Sketch::default());
    };
    let ask = |x: &Mat, y: &[f64], draws: usize, seed: u64, temperature: f64, elementary: bool| {
        proposer.propose(x, y, &Request { draws, seed, temperature, elementary }).map_err(Error::Proposer)
    };
    let mut rng = Generator::new(policy.seed);
    let mut seed = || rng.integers(0, 1 << 32) as u64;
    let sub = if policy.views != 0 { 512.min(policy.draws / (2 * policy.views)) } else { 0 };
    let initial = policy.draws - sub * policy.views;
    let reduced = initial / 2;
    let mut raw = ask(x, y, initial - reduced, policy.seed, 1., false)?;
    if reduced != 0 {
        merge(&mut raw, ask(x, y, reduced, policy.seed + 1, 1., true)?);
    }
    let paths = if sub != 0 && !raw.is_empty() { Forest::new(x, y, &raw[..raw.len().min(1024)]).views(policy.views) } else { Vec::new() };
    let mut lifted: Vec<Program> = Vec::new();
    let mut seen: FxHashSet<Program> = FxHashSet::default();
    let mut views = Vec::with_capacity(paths.len());
    let found = paths.len();
    for (i, path) in paths.into_iter().enumerate() {
        let inner = ask(&x.select_cols(&path.axes), &path.y, sub, seed(), 1., i == 0)?;
        for program in inner.iter().filter_map(|program| path.lift(program).ok()) {
            if seen.insert(program.clone()) {
                lifted.push(program);
            }
        }
        views.push((path, inner));
    }
    let extra = sub * (policy.views - found);
    if extra != 0 {
        merge(&mut raw, ask(x, y, extra, seed(), 1.08, false)?);
    }
    Ok(Sketch { raw, lifted, views })
}

fn reencode(x: &Mat, work: &Continuation, policy: &Policy, proposer: Option<&dyn Proposer>) -> Result<Vec<Vec<Program>>, Error> {
    let budget = policy.revisit.min(policy.draws);
    let Some(proposer) = proposer.filter(|_| budget != 0 && !work.plan.goals.is_empty()) else {
        return Ok(Vec::new());
    };
    let panels = work.plan.goals.len().min(3).min(budget);
    let mut programs = Vec::with_capacity(panels);
    for (i, goal) in work.plan.goals[..panels].iter().enumerate() {
        let draws = budget / panels + usize::from(i < budget % panels);
        let request = Request { draws, seed: policy.seed + 101 + i as u64, temperature: 1., elementary: true };
        programs.push(proposer.propose(&x.select_cols(&goal.axes), &goal.target, &request).map_err(Error::Proposer)?);
    }
    Ok(programs)
}

pub fn extend_with(x: &Mat, y: &[f64], prior: &Formula, policy: &Policy, proposer: Option<&dyn Proposer>) -> Result<Extended, Error> {
    let (winner, sparse) = preliminary(x, y, prior);
    let (formula, resolved, support_fvu) = match winner {
        Some(formula) => (formula, false, None),
        None => {
            let sketch = sketch(x, y, policy, proposer)?;
            let (first, work) = prepare(x, y, prior, &sketch, policy, &sparse)?;
            match work {
                Some(work) => {
                    let proposals = reencode(x, &work, policy, proposer)?;
                    let (formula, support_fvu) = resolve(x, y, first, work, policy, &proposals)?;
                    (formula, true, support_fvu)
                }
                None => (first, false, None),
            }
        }
    };
    let formula = finalize(x, y, formula, resolved && support_fvu.is_none_or(|loss| loss > 1e-14))?;
    Ok(Extended { formula })
}
