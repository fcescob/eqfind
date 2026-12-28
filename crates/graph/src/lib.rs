use std::sync::Arc;

use eqfind_anova::{anova, envelope, evidence::logsum};
use eqfind_core::linalg::{argpartition, max_abs, mean, median, ptp, std};
use eqfind_core::schedule::{Pending, Schedule, Speculation};
use eqfind_core::{Columns, Expr, Hypothesis, Mat, Node, Num, Program};
use eqfind_evolve::formula::evolve;
use eqfind_npyrand::Generator;
use eqfind_refine::refine;
use rustc_hash::FxHashSet;

const REFINE_EVALUATIONS: usize = 60;

#[derive(Clone, Debug)]
pub struct Outcome {
    pub expression: Expr,
    pub method: String,
    pub error: f64,
    pub posterior: Vec<Hypothesis>,
}

pub type Error = anova::Error;

struct Candidate {
    expr: Expr,
    method: String,
    rms: f64,
    charge: f64,
    program: Program,
}

impl Candidate {
    fn family(&self) -> &str {
        self.method.split('+').next().unwrap_or(&self.method)
    }
}

pub fn charge(expr: &Expr) -> f64 {
    let cost: usize = expr
        .subexpressions()
        .iter()
        .map(|t| match t.node() {
            Node::Num(Num::Float(_)) => 2,
            Node::Add(args) | Node::Mul(args) => args.len() - 1,
            Node::Pow(..) | Node::Fun(..) => 1,
            _ => 0,
        })
        .sum();
    let cost = cost as f64;
    0.25 * cost.sqrt() * (1. + cost).ln()
}

fn rms(pred: &[f64], y: &[f64]) -> f64 {
    if pred.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let scale = (y.len() as f64).sqrt();
    let mut terms = pred.iter().zip(y).map(|(p, t)| (p - t) / scale);
    let Some(first) = terms.next() else { return 0. };
    terms.fold(first, f64::hypot)
}

fn compile(expr: Expr, cols: &Columns, y: &[f64], method: &str) -> Option<Candidate> {
    if expr.has_special() {
        return None;
    }
    let program = Program::new(&expr);
    let rms = rms(&cols.run(&program, &[]), y);
    rms.is_finite().then(|| Candidate { charge: charge(&expr), expr, method: method.to_owned(), rms, program })
}

struct Pool<'a> {
    cols: Columns,
    x: &'a Mat,
    y: &'a [f64],
    spread: f64,
    seen: FxHashSet<Expr>,
    items: Vec<Candidate>,
}

impl Pool<'_> {
    fn offer(&mut self, expr: Expr, method: &str) {
        if self.seen.contains(&expr) {
            return;
        }
        if let Some(item) = compile(expr.clone(), &self.cols, self.y, method) {
            self.seen.insert(expr);
            self.items.push(item);
        }
    }

    fn leaders(&self) -> Vec<usize> {
        let n = self.y.len() as f64;
        let score = |c: &Candidate| n * c.rms.max(self.spread * 1e-12).ln() + c.charge;
        let mut order: Vec<usize> = (0..self.items.len()).collect();
        order.sort_by(|&a, &b| score(&self.items[a]).total_cmp(&score(&self.items[b])));
        order
    }

    fn solved(&self) -> bool {
        self.items.iter().any(|c| c.rms < self.spread * 1e-11)
    }

    fn optimize(&mut self, picks: &[usize]) {
        for &i in picks {
            let item = &self.items[i];
            if item.rms < self.spread && item.charge < 10. {
                let method = format!("{}+fit", item.method);
                if let Some(fitted) = refine(&item.expr, self.x, self.y, REFINE_EVALUATIONS) {
                    self.offer(fitted, &method);
                }
                if self.solved() {
                    break;
                }
            }
        }
    }

    fn leaders_of(&self, method: &str, limit: usize) -> Vec<usize> {
        self.leaders().into_iter().filter(|&i| self.items[i].method == method).take(limit).collect()
    }

    fn seeds(&self, limit: usize) -> Vec<Expr> {
        self.leaders().into_iter().filter(|&i| self.items[i].rms < self.spread).take(limit).map(|i| self.items[i].expr.clone()).collect()
    }
}

type Undo = Box<dyn Fn(Expr) -> Expr>;

fn island(x: &Mat, y: &[f64], seeds: &[Expr]) -> Vec<Expr> {
    let magnitude: Vec<f64> = y.iter().map(|v| v.abs()).collect();
    let peak = max_abs(y);
    let (low, high) = (y.iter().copied().fold(f64::INFINITY, f64::min), y.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (panel, target, undo): (Mat, Vec<f64>, Undo) = if low >= 0. || high <= 0. {
        let sign = Expr::int(if low >= 0. { 1 } else { -1 });
        if magnitude.iter().copied().fold(f64::INFINITY, f64::min) > 0. && median(&magnitude) < 0.05 * peak {
            (x.clone(), magnitude.iter().map(|v| v.ln()).collect(), Box::new(move |v| &sign * v.exp()))
        } else {
            (x.clone(), y.iter().map(|v| v * v).collect(), Box::new(move |v| &sign * v.sqrt()))
        }
    } else if peak <= 1. {
        (x.clone(), y.iter().map(|v| v.asin()).collect(), Box::new(|v| v.sin()))
    } else if peak <= 10. {
        (x.clone(), y.iter().map(|v| v.exp()).collect(), Box::new(|v| v.log()))
    } else {
        let size = y.len() - (y.len() / 20).max(1);
        let centre = median(y);
        let distance: Vec<f64> = y.iter().map(|v| (v - centre).abs()).collect();
        let kept = &argpartition(&distance, size)[..size];
        (x.select_rows(kept), kept.iter().map(|&i| y[i]).collect(), Box::new(|v| v))
    };
    if ptp(&target) == 0. || target.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    evolve(&panel, &target, seeds, 9927).into_iter().take(4).map(undo).collect()
}

struct Shared {
    speculation: Speculation,
    table: Arc<(Mat, Vec<f64>)>,
}

struct Ahead<T>(Option<Pending<T>>);

impl<T: Send + 'static> Ahead<T> {
    fn start(shared: Option<&Shared>, run: impl FnOnce(&Mat, &[f64]) -> T + Send + 'static) -> Ahead<T> {
        Ahead(shared.map(|shared| {
            let table = Arc::clone(&shared.table);
            shared.speculation.spawn(move || run(&table.0, &table.1))
        }))
    }

    fn get(self, run: impl FnOnce() -> T) -> T {
        match self.0 {
            Some(pending) => pending.wait(),
            None => run(),
        }
    }
}

fn shortlist(x: &Mat, y: &[f64], schedule: Schedule) -> Result<Vec<Candidate>, Error> {
    let spread = std(y);
    let mut pool = Pool { cols: Columns::new(x), x, y, spread, seen: FxHashSet::default(), items: Vec::new() };
    let shared = (schedule == Schedule::Concurrent).then(|| Shared { speculation: Speculation::new(), table: Arc::new((x.clone(), y.to_vec())) });
    let shared = shared.as_ref();
    let fallback = Ahead::start(shared, anova::fit);
    if spread > 0. && (0..x.cols()).any(|j| ptp(&x.col(j)) != 0.) {
        let envelopes = Ahead::start(shared, envelope::propose);
        let latents = Ahead::start(shared, eqfind_latent::latent::propose);
        eqfind_beam::propose(x, y, &mut |e| {
            pool.offer(e, "beam");
            false
        });
        if !pool.solved() {
            for e in envelopes.get(|| envelope::propose(x, y)) {
                pool.offer(e, "envelope");
            }
        }
        if !pool.solved() {
            for e in latents.get(|| eqfind_latent::latent::propose(x, y)) {
                pool.offer(e, "latent");
            }
        }
        if !pool.solved() {
            let top: Vec<usize> = pool.leaders().into_iter().take(3).collect();
            pool.optimize(&top);
        }
        if !pool.solved() {
            let seeds = pool.seeds(6);
            let transformed = {
                let seeds = seeds.clone();
                Ahead::start(shared, move |x, y| island(x, y, &seeds))
            };
            for e in evolve(x, y, &seeds, 1709) {
                pool.offer(e, "evolution");
            }
            if !pool.solved() {
                let picks = pool.leaders_of("evolution", 3);
                pool.optimize(&picks);
            }
            if !pool.solved() {
                for e in transformed.get(|| island(x, y, &seeds)) {
                    pool.offer(e, "transformed");
                }
                if !pool.solved() {
                    let picks = pool.leaders_of("transformed", 1);
                    pool.optimize(&picks);
                }
            }
            if !pool.solved() && !pool.items.is_empty() {
                let parent = &pool.items[pool.leaders()[0]];
                if parent.rms < 0.8 * spread {
                    let parent_expr = parent.expr.clone();
                    let fitted = pool.cols.run(&parent.program, &[]);
                    let residual: Vec<f64> = y.iter().zip(&fitted).map(|(t, p)| t - p).collect();
                    for part in evolve(x, &residual, &seeds, 3253).into_iter().take(3) {
                        pool.offer(&parent_expr + part, "residual");
                    }
                    if !pool.solved() {
                        let picks = pool.leaders_of("residual", 1);
                        pool.optimize(&picks);
                    }
                }
            }
            if !pool.solved() {
                let graphs = pool.seeds(8);
                eqfind_beam::recombine(x, y, &graphs, &mut |e| {
                    pool.offer(e, "recombined");
                    false
                });
                if !pool.solved() {
                    let picks = pool.leaders_of("recombined", 1);
                    pool.optimize(&picks);
                }
            }
        }
    }
    pool.offer(fallback.get(|| anova::fit(x, y))?, "anova");
    pool.offer(Expr::float(mean(y)), "constant");
    Ok(pool.items)
}

fn posterior(candidates: Vec<Candidate>, x: &Mat, y: &[f64], floor: f64) -> Vec<(Candidate, f64)> {
    let cols = Columns::new(x);
    let n = y.len() as f64;
    let members = |family: &str| candidates.iter().filter(|c| c.family() == family).count() as f64;
    let weights: Vec<f64> = candidates
        .iter()
        .map(|c| {
            let error = rms(&cols.run(&c.program, &[]), y);
            let prior_scale = floor.max(c.rms);
            let scale = (3f64.sqrt() * prior_scale).hypot(n.sqrt() * floor.max(error)) / (n + 3.).sqrt();
            let log_prior = -members(c.family()).ln() - c.charge;
            log_prior + 3. * prior_scale.ln() - (n + 3.) * scale.ln()
        })
        .collect();
    let normalizer = logsum(&weights);
    let mut ranked: Vec<(f64, Candidate)> = weights.into_iter().zip(candidates).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked.into_iter().map(|(w, c)| (c, (w - normalizer).exp())).collect()
}

fn folds(rows: usize) -> (Vec<usize>, usize, usize) {
    let n = rows.min(512);
    (Generator::new(814).choice(rows, n, false), n / 8, n / 5)
}

pub fn search(x: &Mat, y: &[f64]) -> Result<Outcome, Error> {
    search_with(x, y, Schedule::Sequential)
}

pub fn search_with(x: &Mat, y: &[f64], schedule: Schedule) -> Result<Outcome, Error> {
    let (order, audit, confirm) = folds(y.len());
    let (audit, rest) = order.split_at(audit);
    let (confirm, train) = rest.split_at(confirm);
    let rows = |picks: &[usize]| (x.select_rows(picks), picks.iter().map(|&i| y[i]).collect::<Vec<f64>>());
    let (train_x, train_y) = rows(train);
    let (audit_x, audit_y) = rows(audit);
    let (confirm_x, confirm_y) = rows(confirm);
    let audit_cols = Columns::new(&audit_x);
    let candidates: Vec<Candidate> =
        shortlist(&train_x, &train_y, schedule)?.into_iter().filter(|c| audit_cols.run(&c.program, &[]).iter().all(|v| v.is_finite())).collect();
    let floor = (1e-11 * std(&train_y)).max(16. * f64::EPSILON * max_abs(&train_y)).max(1e-120);
    let ranked = posterior(candidates, &confirm_x, &confirm_y, floor);
    let shortlist: Vec<Hypothesis> = ranked.iter().map(|(c, p)| Hypothesis { expression: c.expr.clone(), method: c.method.clone(), probability: *p }).collect();
    let winner = &ranked[0].0;
    let estimate = floor.max(rms(&audit_cols.run(&winner.program, &[]), &audit_y));
    let method = winner.method.clone();
    if method == "anova" {
        let (expression, error) = anova::approximate(x, y)?;
        return Ok(Outcome { expression, method, error, posterior: shortlist });
    }
    if method == "constant" {
        return Ok(Outcome { expression: Expr::float(mean(y)), method, error: estimate, posterior: shortlist });
    }
    if winner.rms > floor && winner.charge < 10. {
        let (all_x, all_y) = rows(&order);
        if let Some(expression) = refine(&winner.expr, &all_x, &all_y, REFINE_EVALUATIONS) {
            return Ok(Outcome { expression, method, error: estimate, posterior: shortlist });
        }
    }
    Ok(Outcome { expression: winner.expr.clone(), method, error: estimate, posterior: shortlist })
}
