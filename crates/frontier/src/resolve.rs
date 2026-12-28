use std::borrow::Cow;

use eqfind_core::check::predict;
use eqfind_core::{Columns, Expr, Formula, Kind, Mat};
use eqfind_native::Program;
use eqfind_phase::PhaseError;

use crate::Error;
use crate::branch::recover;
use crate::demand::Demand;
use crate::frontier::{Policy, Sketch, pursue};
use crate::intervene::{Plan, WIDTH, plan};
use crate::ordered::{Task, ordered};
use crate::solvers::{native, phase, refine, repair, scale_sum, similarity, singular, solve_inner};
use crate::support::{amax, amin, sign};
use crate::tournament::Tournament;

#[derive(Clone, Debug)]
pub(crate) struct Continuation {
    pub(crate) plan: Plan,
    leaders: Vec<Expr>,
    programs: Vec<Program>,
}

pub(crate) fn continuation(x: &Mat, y: &[f64], sketch: &Sketch, leaders: Vec<Expr>, depth: usize) -> Result<Continuation, Error> {
    let plan = plan(x, y, &leaders, &sketch.raw, &sketch.views, depth, WIDTH)?;
    let programs = sketch.raw[..sketch.raw.len().min(512)].to_vec();
    Ok(Continuation { plan, leaders, programs })
}

fn panel<'a>(x: &'a Mat, goal: &Demand) -> Cow<'a, Mat> {
    if goal.axes.len() == x.cols() { Cow::Borrowed(x) } else { Cow::Owned(x.select_cols(&goal.axes)) }
}

type Proposals = Result<Vec<Expr>, Error>;

fn settled(outcome: Option<Result<(), Error>>) -> Result<bool, Error> {
    outcome.transpose().map(|solved| solved.is_some())
}

fn root(contest: &mut Tournament, x: &Mat, y: &[f64], work: &Continuation) -> Result<(), Error> {
    const STAGES: [&str; 5] = ["recursive:scale-sum", "recursive:similarity", "recursive:singular", "recursive:phase", "recursive:repair"];
    let leaders = &work.leaders;
    contest.offer("recursive:projection", work.plan.exact.iter().cloned());
    if contest.solved() {
        return Ok(());
    }
    let tasks: Vec<Task<Proposals>> = vec![
        Box::new(|| Ok(scale_sum(x, y)?)),
        Box::new(|| Ok(similarity(x, y, leaders)?)),
        Box::new(|| Ok(singular(x, y, leaders, true)?)),
        Box::new(|| Ok(phase(x, y, leaders)?)),
        Box::new(|| Ok(repair(x, y, leaders, &work.programs, eqfind_repair::LIMIT)?)),
    ];
    settled(ordered(tasks, |stage, proposals| match proposals {
        Ok(proposals) => {
            contest.offer(STAGES[stage], proposals);
            contest.solved().then_some(Ok(()))
        }
        Err(e) => Some(Err(e)),
    }))?;
    Ok(())
}

#[derive(Clone, Copy)]
enum Step {
    Projection(usize),
    Singular(usize),
    Repair(usize),
}

fn children(contest: &mut Tournament, x: &Mat, work: &Continuation, policy: &Policy, proposals: &[Vec<Program>]) -> Result<(), Error> {
    let goals = &work.plan.goals;
    let symbols = Expr::inputs(x.cols());
    let panels: Vec<Cow<Mat>> = goals.iter().map(|goal| panel(x, goal)).collect();
    let mut fits: Vec<Vec<Expr>> = vec![Vec::new(); goals.len()];
    let offer = |contest: &mut Tournament, i: usize, name: &str, answers: &[Expr]| {
        contest.offer(&format!("recursive:{name}:{i}"), answers.iter().map(|a| goals[i].lift(a, &symbols)));
        contest.solved()
    };
    for (i, (goal, programs)) in goals.iter().zip(proposals).enumerate() {
        if programs.is_empty() {
            continue;
        }
        fits[i] = native(&panels[i], &goal.target, programs, policy.seed() + i as u64, 10)?;
        if offer(contest, i, "neural", &fits[i]) {
            return Ok(());
        }
    }
    let periodic: Vec<usize> = (0..goals.len()).filter(|&i| goals[i].periodic()).collect();
    let tasks: Vec<Task<Proposals>> = periodic
        .iter()
        .map(|&i| {
            let (panels, fits) = (&panels, &fits);
            Box::new(move || Ok(solve_inner(&panels[i], &goals[i].target, &fits[i])?)) as Task<Proposals>
        })
        .collect();
    let solved = settled(ordered(tasks, |k, answers| match answers {
        Ok(answers) => offer(contest, periodic[k], "phase", &answers).then_some(Ok(())),
        Err(e) => Some(Err(e)),
    }))?;
    if solved {
        return Ok(());
    }
    let mut steps: Vec<Step> = Vec::new();
    let mut tasks: Vec<Task<Proposals>> = Vec::new();
    for (i, goal) in goals.iter().enumerate().take(3 + policy.effort() as usize) {
        let (u, t, seeds): (&Mat, &[f64], &[Expr]) = (&panels[i], &goal.target, &fits[i]);
        steps.push(Step::Projection(i));
        tasks.push(Box::new(move || Ok(pursue(u, t, &[]))));
        if i < 2 || goal.route.ends_with(&["cone", "sqrt"]) {
            steps.push(Step::Singular(i));
            tasks.push(Box::new(move || Ok(singular(u, t, seeds, false)?)));
        }
        if i < proposals.len() && !seeds.is_empty() {
            let programs = &proposals[i];
            steps.push(Step::Repair(i));
            tasks.push(Box::new(move || Ok(repair(u, t, seeds, programs, 5)?)));
        }
    }
    let mut sparse: Vec<Vec<Expr>> = vec![Vec::new(); goals.len()];
    let mut revised: Vec<Vec<Expr>> = vec![Vec::new(); goals.len()];
    let solved = settled(ordered(tasks, |k, answers| {
        let answers = match answers {
            Ok(answers) => answers,
            Err(e) => return Some(Err(e)),
        };
        let solved = match steps[k] {
            Step::Projection(i) => offer(contest, i, "projection", &answers),
            Step::Singular(i) => offer(contest, i, "singular", &answers),
            Step::Repair(i) => offer(contest, i, "repair", &answers),
        };
        match steps[k] {
            Step::Projection(i) => sparse[i] = answers,
            Step::Repair(i) => revised[i] = answers,
            Step::Singular(_) => {}
        }
        solved.then_some(Ok(()))
    }))?;
    if solved {
        return Ok(());
    }
    for ((fit, revised), sparse) in fits.iter_mut().zip(revised).zip(sparse) {
        fit.extend(revised);
        fit.extend(sparse);
    }
    let witnessed: Vec<usize> = (0..goals.len()).filter(|&i| goals[i].route.ends_with(&["cone", "sqrt"])).collect();
    let mut order: Vec<usize> = Vec::with_capacity(goals.len());
    if !goals.is_empty() {
        for i in std::iter::once(0).chain(witnessed.first().copied()).chain(1..goals.len()) {
            if !order.contains(&i) {
                order.push(i);
            }
        }
    }
    order.truncate(policy.effort() as usize);
    let tasks: Vec<Task<Proposals>> = order
        .iter()
        .map(|&i| {
            let seeds: &[Expr] = if i == 0 || witnessed.contains(&i) { &[] } else { &fits[i] };
            let (u, t): (&Mat, &[f64]) = (&panels[i], &goals[i].target);
            Box::new(move || Ok(refine(u, t, seeds, policy.seed(), 1)?)) as Task<Proposals>
        })
        .collect();
    settled(ordered(tasks, |k, answers| match answers {
        Ok(answers) => offer(contest, order[k], "local", &answers).then_some(Ok(())),
        Err(e) => Some(Err(e)),
    }))?;
    Ok(())
}

pub(crate) fn resolve(
    x: &Mat,
    y: &[f64],
    first: Formula,
    work: Continuation,
    policy: &Policy,
    proposals: &[Vec<Program>],
) -> Result<(Formula, Option<f64>), Error> {
    let mut contest = Tournament::new(x, y, &first);
    let incumbent = contest.best().clone();
    root(&mut contest, x, y, &work)?;
    if !contest.solved() {
        children(&mut contest, x, &work, policy, proposals)?;
    }
    let solved = contest.solved();
    let mut winner = contest.into_best();
    if !solved && (winner.score.loss > 0.75 * incumbent.score.loss || winner.score.balanced > 4. * incumbent.score.balanced) {
        winner = incumbent;
    }
    Ok((winner.model, Some(winner.score.loss).filter(|loss| loss.is_finite())))
}

fn approximate(expression: Expr, method: &str, x: &Mat, y: &[f64]) -> Formula {
    let mut model = Formula::new(expression, x.cols(), method, y.len());
    model.kind = Kind::Approximate;
    model
}

pub(crate) fn finalize(x: &Mat, y: &[f64], formula: Formula, branch_eligible: bool) -> Result<Formula, Error> {
    if branch_eligible && let Some(answer) = recover(x, y)? {
        return Ok(approximate(answer, "recursive:branch", x, y));
    }
    let (n, d) = x.shape();
    let magnitude: Vec<f64> = y.iter().map(|v| v.abs()).collect();
    if n < 96
        || amin(&magnitude) == 0.
        || amax(&magnitude) < 1e6 * amin(&magnitude)
        || y.iter().any(|v| sign(*v) != sign(y[0]))
        || x.as_slice().contains(&0.)
        || x.row_iter().any(|row| row.iter().zip(x.row(0)).any(|(v, first)| sign(*v) != sign(*first)))
    {
        return Ok(formula);
    }
    let mut stress = Mat::zeros(2, d);
    for j in 0..d {
        let column: Vec<f64> = x.col_iter(j).map(f64::abs).collect();
        let (lo, hi) = (amin(&column), amax(&column));
        let side = sign(x[(0, j)]);
        stress[(0, j)] = side * (lo * 0.125);
        stress[(1, j)] = side * (hi + 0.02 * (hi - lo));
    }
    let probes = Columns::new(&stress);
    let side = sign(y[0]);
    let safe = |expr: &Expr| stress.is_finite() && predict(expr, &probes).is_some_and(|p| p.iter().all(|v| sign(*v) == side));
    if safe(&formula.expression) {
        return Ok(formula);
    }
    let solvers: [&dyn Fn() -> Result<Vec<Expr>, PhaseError>; 2] = [&|| similarity(x, y, &[]), &|| scale_sum(x, y)];
    for solver in solvers {
        for expr in solver()? {
            let model = approximate(expr, "recursive:domain", x, y);
            let score = Tournament::new(x, y, &model).best().score;
            if score.loss < 1e-9 && score.balanced < 1e-9 && safe(&model.expression) {
                return Ok(model);
            }
        }
    }
    Ok(formula)
}
