use std::cell::Cell;

use eqfind_core::check::predict;
use eqfind_core::linalg::{max_abs, ptp, std};
use eqfind_core::{Columns, Expr, Mat, Node};
use eqfind_npyrand::Generator;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::bank::Bank;
use crate::cost;
use crate::fit::{Code, Data, PARAMS, Square, Work, factor, fit, loss, solve};
use crate::law::{Fun, Sum, Term};
use crate::moves::{FREE, turned};
use crate::pool::{LEVELS, Pool};
use crate::residue::is_noise;
use crate::scan::{Grid, Grids};
use crate::seed::Logarithm;
use crate::snap::{Reading, misfit, promise, read, written};
use crate::view::{Carrier, View};

#[derive(Clone, Copy, Debug)]
pub struct Effort {
    pub functions: usize,
    pub most: usize,
    pub pairs: usize,
    pub inner: usize,
    pub rounds: usize,
    pub glance: usize,
    pub width: usize,
    pub proposals: usize,
    pub patience: usize,
    pub rows: usize,
    pub threads: usize,
}

impl Effort {
    pub fn brief() -> Effort {
        Effort { most: 12_000, rounds: 2, ..Effort::default() }
    }
}

impl Default for Effort {
    fn default() -> Effort {
        Effort {
            functions: 4_000,
            most: 24_000,
            pairs: 3_000,
            inner: 3_000,
            rounds: 10,
            glance: 3,
            width: 10,
            proposals: 25,
            patience: 2,
            rows: 96,
            threads: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Law {
    pub expression: Expr,
    pub score: f64,
    pub cost: f64,
    pub mse: f64,
    pub floats: bool,
}

#[derive(Clone, Debug)]
pub struct Found {
    pub laws: Vec<Law>,
    pub null: f64,
    pub exact: bool,
    pub sure: bool,
}

const LONGEST: f64 = 90.;
const NODES: usize = 40;
const HOPELESS: f64 = 75.;
const LONG: f64 = 34.;
const MARGIN: f64 = 8.;
const LEAD: f64 = 3.;
const NOISIEST: f64 = 0.03;
const SAVING: f64 = 4.;
const PLAIN: f64 = 8.;
const SCANNED: usize = 96;
const FINALISTS: usize = 24;

struct Tools {
    bank: Bank,
    grids: Grids,
}

impl Tools {
    fn new(scan: &Data, inputs: &[usize], effort: &Effort, scale: f64) -> Tools {
        let (rows, d, threads) = (scan.rows(), inputs.len(), effort.threads);
        let single: Vec<(usize, Vec<f32>)> = inputs.iter().map(|&j| (j, scan.cols[j].iter().map(|&v| v as f32).collect())).collect();
        let functions = (effort.functions * (d + 1)).min(effort.most);
        let mut bank = Bank::new(&single, d, functions, functions / 3);
        let entries = 0..bank.len() as u32;
        let wide: Vec<(usize, &[f64])> = inputs.iter().map(|&j| (j, scan.cols[j].as_slice())).collect();
        let profiles = bank.profile(&wide, d);
        let grids = {
            let plain = entries.clone().filter(|&i| !bank.sum[i as usize]).collect();
            let nonzero = |i: &u32| bank.row(*i as usize).iter().all(|v| *v != 0.);
            Grids {
                plain: Grid::new(&bank, rows, plain, scale, threads, |v| v),
                mixed: Grid::new(&bank, rows, entries.clone().take(effort.inner).collect(), scale, threads, |v| v),
                logs: Grid::new(&bank, rows, entries.clone().filter(nonzero).take(functions / 2).collect(), scale, threads, |v| v.abs().ln()),
                profiles: Grid::new(&bank, rows, profiles.collect(), scale, threads, |v| v),
            }
        };
        Tools { bank, grids }
    }
}

pub(crate) struct Search {
    pub d: usize,
    pub inputs: Vec<usize>,
    pub data: Data,
    pub scan: Data,
    pub pool: Pool,
    tried: FxHashSet<u64>,
    places: FxHashSet<(i64, i64, i64)>,
    pub asked: FxHashSet<u64>,
    turned: FxHashSet<u64>,
    pub positive: Vec<usize>,
    work: Work,
    pub threads: usize,
    exact: bool,
    patient: bool,
}

pub(crate) const OPEN: f64 = 2.5;

pub(crate) fn regress(n: usize, p: usize, column: impl Fn(usize, usize) -> f64, target: &[f64], weight: &[f64]) -> Option<Vec<f64>> {
    if p > PARAMS {
        return None;
    }
    let mut a = Square::zeros(p);
    let mut b = vec![0.; p];
    for i in 0..n {
        let w = weight[i] * weight[i];
        for j in 0..p {
            let v = w * column(j, i);
            b[j] += v * target[i];
            for (k, a) in a[j].iter_mut().enumerate().take(j + 1) {
                *a += v * column(k, i);
            }
        }
    }
    for i in 0..p {
        a[i][i] = a[i][i] * (1. + 1e-11) + 1e-300;
    }
    solve(&factor(a)?, &mut b);
    b.iter().all(|v| v.is_finite()).then_some(b)
}

impl Search {
    fn new(data: Data, scan: Data, inputs: Vec<usize>, threads: usize) -> Search {
        Search {
            d: inputs.len(),
            pool: Pool::new(&data),
            positive: inputs.iter().copied().filter(|&j| data.cols[j].iter().all(|v| *v > 0.)).collect(),
            inputs,
            data,
            scan,
            tried: FxHashSet::default(),
            places: FxHashSet::default(),
            asked: FxHashSet::default(),
            turned: FxHashSet::default(),
            work: Work::default(),
            threads,
            exact: false,
            patient: false,
        }
    }

    fn null(&self) -> f64 {
        let n = self.data.rows() as f64;
        misfit(n * self.data.spread.powi(2), &self.data) + cost::PLUS + cost::digits(self.data.mean, self.data.spread / n.sqrt())
    }

    fn certain(&mut self) -> Option<(u64, bool)> {
        let best = self.pool.best()?;
        let (print, cost, score) = (best.print, best.cost, best.scores[0]);
        let rows = self.data.rows();
        let rivals = self.pool.entries.iter().filter(|e| e.print != print && e.scores[0] > score + 0.01);
        let alone = rivals.map(|e| (e.scores[0] - score, e.cost <= cost + 1.)).all(|(lead, short)| lead >= if short { MARGIN } else { LEAD });
        if best.floats || cost > LONG || best.rss > NOISIEST * rows as f64 * self.data.spread.powi(2) || self.null() - score < SAVING * cost || !alone {
            return None;
        }
        let code = Code::new(&best.law, self.d, false);
        loss(&code, &self.data, &mut self.work)?;
        let readings = self.data.y.iter().zip(&self.data.weight);
        let residual: Vec<f64> = readings.zip(code.prediction(rows, &self.work)).map(|((y, w), p)| w * (y - p)).collect();
        let cols: Vec<&[f64]> = self.inputs.iter().map(|&j| self.data.cols[j].as_slice()).collect();
        is_noise(&cols, &residual).then_some((print, self.null() - score >= PLAIN * cost))
    }

    fn closed(&self) -> bool {
        let whole = self.data.rows() as f64 * self.data.spread.powi(2);
        self.pool.best().is_some_and(|e| e.rss <= 1e-20 * whole)
    }

    fn begin(&mut self, tools: &Tools, effort: &Effort) {
        let line = Sum { terms: self.inputs.iter().map(|&j| (1., Term::Var(j))).collect(), offset: FREE };
        let waves = self.waves(&Sum::constant(self.data.mean), &mut Work::default());
        self.consider(std::iter::once(line).chain(waves).map(|law| (law, false)).collect());
        if !self.seed_sums(&tools.bank, &[&tools.grids.plain], effort, View::all(&self.scan)) {
            self.seed_products(&tools.bank, &tools.grids, effort);
        }
    }

    fn broaden(&mut self, tools: &Tools, effort: &Effort) {
        let grids = [&tools.grids.plain, &tools.grids.profiles];
        let views = self.carriers().iter().flat_map(|c| View::divided(&self.scan, c)).collect();
        let plain = View::all(&self.scan).into_iter().take(1).collect();
        if self.seed_sums(&tools.bank, &grids, effort, plain) || self.seed_sums(&tools.bank, &grids, effort, views) {
            return;
        }
        let laws = self.reduced(effort);
        self.consider(laws.into_iter().map(|law| (law, false)).collect());
    }

    fn develop(&mut self, tools: &Tools, effort: &Effort, mut reserve: bool) {
        let least = usize::from(reserve);
        let null = self.null();
        let (mut round, mut quiet, mut before) = (0, 0, None);
        while round < effort.rounds && !self.exact {
            let sure = if round < least { None } else { self.certain() };
            if sure.is_some_and(|(print, plain)| plain || before == Some(print)) || self.closed() {
                break;
            }
            if sure.is_none() && reserve {
                reserve = false;
                self.broaden(tools, effort);
                continue;
            }
            round += 1;
            before = sure.map(|(print, _)| print);
            let width = if sure.is_some() { effort.width.min(5) } else { effort.width };
            let start = self.pool.best().map_or(f64::INFINITY, |e| e.scores[0]);
            if !self.round(&tools.bank, &tools.grids, &Effort { width, ..*effort }) {
                break;
            }
            let end = self.pool.best().map_or(f64::INFINITY, |e| e.scores[0]);
            quiet = if end < start - 1e-6 { 0 } else { quiet + 1 };
            if quiet >= effort.patience && end < null - 20. {
                break;
            }
            if round >= 3 && !self.patient && self.pool.best().is_some_and(|e| e.floats && e.cost > HOPELESS) {
                break;
            }
        }
    }

    fn reduced(&self, effort: &Effort) -> Vec<Sum> {
        let clean = Logarithm::new(self).whole_powers();
        let rest: Vec<usize> = self.inputs.iter().copied().filter(|j| clean.iter().all(|(i, _, _)| i != j)).collect();
        if clean.is_empty() || rest.is_empty() {
            return Vec::new();
        }
        let powers: Vec<(usize, f64)> = clean.iter().map(|&(j, p, _)| (j, p)).collect();
        let divided = |data: &Data| {
            let carrier = Carrier::new(powers.clone(), &data.cols)?;
            let y = data.y.iter().zip(&carrier.values).map(|(y, c)| y / c).collect();
            let weight = data.weight.iter().zip(&carrier.values).map(|(w, c)| (w * c).abs()).collect();
            Some(Data::new(data.cols.clone(), y, weight))
        };
        let (Some(data), Some(scan)) = (divided(&self.data), divided(&self.scan)) else { return Vec::new() };
        if !data.spread.is_normal() {
            return Vec::new();
        }
        let scale = data.rows() as f64 / scan.rows() as f64;
        let tools = Tools::new(&scan, &rest, effort, scale);
        let mut part = Search::new(data, scan, rest, self.threads);
        part.begin(&tools, effort);
        part.develop(&tools, &Effort { rounds: effort.rounds.min(3), ..*effort }, false);
        let carried = |law: &Sum| {
            let powers = powers.iter().map(|&(j, p)| (Term::Var(j), p));
            Term::Prod(powers.chain([(Term::Sum(law.clone()), 1.)]).collect()).into()
        };
        part.leaders(FINALISTS).iter().map(carried).collect()
    }

    fn leaders(&self, count: usize) -> Vec<Sum> {
        self.pool.leading(count).into_iter().map(|i| self.pool.entries[i].law.clone()).collect()
    }

    fn found(&self, sure: bool) -> Found {
        let n = self.data.rows() as f64;
        let entries = self.pool.leading(usize::MAX).into_iter().map(|i| &self.pool.entries[i]);
        let laws = entries.map(|e| Law { expression: e.law.expr(), score: e.scores[0], cost: e.cost, mse: e.rss / n, floats: e.floats }).collect();
        Found { laws, null: self.null(), exact: self.exact, sure }
    }

    pub(crate) fn each<T: Send, R: Send>(&mut self, items: Vec<T>, f: impl Fn(&Search, T, &mut Work) -> R + Sync) -> Vec<R> {
        if self.threads > 1 && items.len() > 1 {
            let search: &Search = self;
            return items.into_par_iter().with_max_len(1).map_init(Work::default, |work, item| f(search, item, work)).collect();
        }
        let mut work = std::mem::take(&mut self.work);
        let out = items.into_iter().map(|item| f(self, item, &mut work)).collect();
        self.work = work;
        out
    }

    pub(crate) fn consider(&mut self, laws: Vec<(Sum, bool)>) {
        self.consider_until(laws, |_, _| false);
    }

    fn consider_until(&mut self, laws: Vec<(Sum, bool)>, mut enough: impl FnMut(&mut Search, usize) -> bool) -> bool {
        if self.exact {
            return true;
        }
        let at_once = if self.threads > 1 { laws.len() } else { 1 };
        let (mut laws, mut count) = (laws.into_iter(), 0);
        while laws.len() > 0 {
            let batch = laws.by_ref().take(at_once).collect();
            for steps in self.each(batch, |search, (law, powers), work| search.attempt(law, powers, work)) {
                self.admit(steps);
                count += 1;
                if self.exact || enough(self, count) {
                    return true;
                }
            }
        }
        false
    }

    fn attempt(&self, law: Sum, mut powers: bool, work: &mut Work) -> Vec<Step> {
        let mut law = law.canonical();
        let mut steps = Vec::new();
        for _ in 0..3 {
            let key = law.key() ^ u64::from(powers);
            if law.terms.is_empty() || self.tried.contains(&key) {
                break;
            }
            steps.push(Step::Fresh(key));
            let mut code = Code::new(&law, self.d, powers);
            if !powers && code.cost > LONGEST || code.nodes() > NODES {
                break;
            }
            let least = if powers { 0. } else { 0.6 * code.cost };
            let first = Cell::new(None);
            let hopeless = |rss: f64| {
                first.set(first.get().or(Some(rss)));
                !self.pool.open(rss, least)
            };
            let fitted = fit(&mut code, &self.data, work, 16, 1e-5, hopeless);
            steps.extend(first.get().map(|rss| Step::Open(rss, least)));
            let Some(fitted) = fitted else { break };
            steps.push(Step::Open(fitted.rss, least));
            if !self.pool.open(fitted.rss, least) {
                break;
            }
            let loss = (fitted.rss.max(self.data.floor).ln() * 1e4).round() as i64;
            let place = ((code.cost * 1e3).round() as i64, loss, code.phases());
            steps.push(Step::Place(place));
            if self.places.contains(&place) {
                break;
            }
            let Some((rss, cost)) = promise(&mut code, &fitted, &self.data) else { break };
            steps.push(Step::Open(rss, cost));
            if !self.pool.open(rss, cost) {
                break;
            }
            let original_cost = code.cost;
            let Some(reading) = read(&law, code, fitted, &self.data, work) else { break };
            let next = reading.law.clone();
            steps.push(Step::Offer(reading));
            if !(powers || next.cost(self.d) < original_cost - 1e-9) {
                break;
            }
            (law, powers) = (next, false);
        }
        steps
    }

    fn admit(&mut self, steps: Vec<Step>) {
        for step in steps {
            let on = match step {
                Step::Fresh(key) => self.tried.insert(key),
                Step::Open(rss, cost) => self.pool.open(rss, cost),
                Step::Place(place) => self.places.insert(place),
                Step::Offer(reading) => {
                    self.exact |= reading.rss <= self.data.floor && !reading.floats;
                    self.pool.insert(reading);
                    true
                }
            };
            if !on {
                return;
            }
        }
    }

    pub(crate) fn choose(&mut self, width: usize) -> Vec<(Sum, f64, usize)> {
        self.pool.settle();
        let mut chosen = Vec::new();
        for level in 0..LEVELS {
            for i in self.pool.next(level, width) {
                let entry = &mut self.pool.entries[i];
                entry.expanded = true;
                chosen.push((entry.law.clone(), entry.cost, level));
            }
        }
        chosen
    }

    pub(crate) fn expected(&self, residual: impl Fn(usize) -> f64, cost: f64) -> f64 {
        let n = self.scan.rows();
        let rss: f64 = (0..n).map(|i| residual(i).powi(2)).sum();
        self.pool.misfit(0, rss * self.data.rows() as f64 / n as f64) + cost
    }

    pub(crate) fn sift(&mut self, mut laws: Vec<(f64, Sum)>, powers: bool) -> bool {
        const WHILE: usize = 80;
        laws.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (total, mut before) = (laws.len(), None);
        let laws = laws.into_iter().map(|(_, law)| (law, powers)).collect();
        self.consider_until(laws, |search, count| {
            if count % WHILE != 0 && count != total {
                return false;
            }
            let sure = search.certain().filter(|(_, plain)| *plain);
            let lasting = sure.is_some() && sure == before;
            before = sure;
            lasting
        })
    }

    pub(crate) fn turn(&mut self) {
        for _ in 0..2 {
            let leaders = self.leaders(12).into_iter().filter(|law| self.turned.insert(law.key()));
            let laws = leaders.flat_map(|law| turned(&law)).map(|law| (law, false)).collect();
            self.consider(laws);
        }
    }
}

enum Step {
    Fresh(u64),
    Open(f64, f64),
    Place((i64, i64, i64)),
    Offer(Reading),
}

pub struct Searcher {
    tools: Tools,
    search: Search,
    start: (Pool, FxHashSet<u64>, FxHashSet<(i64, i64, i64)>),
    all: Data,
    effort: Effort,
}

impl Searcher {
    pub fn new(x: &Mat, y: &[f64], effort: &Effort) -> Option<Searcher> {
        let (n, d) = x.shape();
        if n < 16 || n != y.len() || d == 0 || !x.is_finite() || y.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let spread = std(y);
        if !(spread.is_normal() && (1e-30..1e30).contains(&spread)) {
            return None;
        }
        let cols = x.columns();
        let active: Vec<usize> = (0..d).filter(|&j| ptp(&cols[j]) > 0.).collect();
        if active.is_empty() {
            return None;
        }
        let order = if n > effort.rows { Generator::new(7823).permutation(n) } else { (0..n).collect() };
        let sample = |rows: usize| {
            let pick = |v: &[f64]| order.iter().take(rows).map(|&i| v[i]).collect::<Vec<f64>>();
            Data::new(cols.iter().map(|c| pick(c)).collect(), pick(y), vec![1.; rows.min(n)])
        };
        let (data, scan) = (sample(effort.rows), sample(effort.rows.min(SCANNED)));
        let tools = Tools::new(&scan, &active, effort, data.rows() as f64 / scan.rows() as f64);
        let mut search = Search::new(data, scan, active, effort.threads);
        search.begin(&tools, effort);
        let start = (search.pool.clone(), search.tried.clone(), search.places.clone());
        Some(Searcher { tools, search, start, all: Data::new(cols, y.to_vec(), vec![1.; n]), effort: *effort })
    }

    pub fn at_once(&mut self) -> Option<Found> {
        let plain = self.search.exact || self.search.certain().is_some_and(|(_, plain)| plain);
        plain.then(|| self.finish(&[]))
    }

    pub fn look(&mut self) -> Found {
        self.search.develop(&self.tools, &Effort { width: self.effort.glance, ..self.effort }, false);
        self.finish(&[])
    }

    pub fn dig(&mut self, width: usize, seeds: &[Expr]) -> Found {
        let seen: Vec<Sum> = self.search.leaders(FINALISTS);
        let search = &mut self.search;
        (search.pool, search.tried, search.places) = self.start.clone();
        search.asked.clear();
        search.turned.clear();
        search.exact = false;
        search.consider(seeds.iter().filter_map(Sum::parse).map(|law| (law, false)).collect());
        search.patient = !seeds.is_empty();
        search.develop(&self.tools, &Effort { width, ..self.effort }, true);
        self.finish(&seen)
    }

    fn finish(&mut self, others: &[Sum]) -> Found {
        if self.all.rows() == self.search.data.rows() {
            let sure = self.search.exact || self.search.certain().is_some();
            self.search.consider(others.iter().map(|law| (law.clone(), false)).collect());
            return self.search.found(sure);
        }
        let mut last = Search::new(self.all.clone(), self.search.scan.clone(), self.search.inputs.clone(), self.effort.threads);
        let laws = self.search.leaders(FINALISTS).into_iter().chain(others.iter().cloned());
        last.consider(laws.map(|law| (law, false)).collect());
        last.turn();
        let sure = last.exact || last.certain().is_some();
        last.found(sure)
    }
}

pub fn score(expr: &Expr, x: &Mat, y: &[f64]) -> Option<Law> {
    let n = y.len();
    let d = (0..x.cols()).filter(|&j| ptp(&x.col(j)) > 0.).count().max(1);
    let pred = predict(expr, &Columns::new(x))?;
    let rss: f64 = pred.iter().zip(y).map(|(p, y)| (y - p) * (y - p)).sum();
    let floor = n as f64 * (1e-13 * max_abs(y)).powi(2);
    let float = 1. + 0.5 * (n as f64).ln();
    let cost = match Sum::parse(expr) {
        Some(law) => written(&Code::new(&law, d, false), float),
        None => foreign(expr, d, float),
    };
    let score = 0.5 * n as f64 * rss.max(floor).ln() + cost;
    score.is_finite().then(|| Law { expression: expr.clone(), score, cost, mse: rss / n as f64, floats: expr.has_float() })
}

fn foreign(expr: &Expr, d: usize, float: f64) -> f64 {
    let inner = || expr.children().map(|e| foreign(e, d, float)).sum::<f64>();
    match expr.node() {
        _ if expr.is_constant() => cost::constant(expr.to_f64().abs()).unwrap_or(float),
        Node::Sym(_) => cost::variable(d),
        Node::Add(args) => inner() + (args.len() - 1) as f64 * cost::PLUS,
        Node::Mul(args) => inner() + (args.len() - 1) as f64 * cost::TIMES,
        Node::Pow(base, p) if p.is_constant() => foreign(base, d, float) + cost::power(p.to_f64()),
        _ => inner() + cost::function(Fun::Tanh),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn a_formula_outside_the_vocabulary_is_charged_like_one_inside() {
        let x = Mat::from_fn(40, 2, |i, j| 0.3 + ((i * (7 + 12 * j)) % 41) as f64 / 30.);
        let y = Columns::new(&x).eval(&parse("2*x0*sin(x1)").unwrap());
        let cost = |text: &str| score(&parse(text).unwrap(), &x, &y).unwrap().cost;
        let known = cost("2*x0*sin(x1)");
        assert!((cost("2*x0*sinh(x1)") - known).abs() < 3., "{} {known}", cost("2*x0*sinh(x1)"));
        assert!(cost("2.083172*x0*sinh(1.733162*x1) + 0.123458*x0") > known + 8.);
        assert!(score(&parse("log(x0 - 5)").unwrap(), &x, &y).is_none());
    }

    fn noisy(law: &str, n: usize, d: usize, noise: f64) -> (Mat, Vec<f64>) {
        let mut rng = Generator::new(12);
        let x = Mat::from_vec(n, d, rng.uniform_vec(1., 5., n * d));
        let mut y = Columns::new(&x).eval(&parse(law).unwrap());
        let sd = noise * std(&y);
        y.iter_mut().for_each(|v| *v += rng.normal(0., sd));
        (x, y)
    }

    #[test]
    fn a_pure_factor_does_not_hide_the_rest_of_a_law() {
        for law in ["x3*sqrt(x0**2 + x1**2 + x2**2)", "x0/(x1*sqrt(x2**2 - 2*x2*x4*cos(x3) + x4**2 + 9))"] {
            let (x, y) = noisy(law, 200, 5, 0.01);
            let mut searcher = Searcher::new(&x, &y, &Effort::default()).unwrap();
            let mut found = searcher.look();
            if !found.sure {
                found = searcher.dig(Effort::default().width, &[]);
            }
            let (p, t) = (Columns::new(&x).eval(&found.laws[0].expression), Columns::new(&x).eval(&parse(law).unwrap()));
            assert!(p.iter().zip(&t).all(|(p, t)| (p - t).abs() < 1e-3 * t.abs()), "{law}: {}", found.laws[0].expression);
        }
    }

    #[test]
    fn any_number_of_threads_finds_the_same_laws() {
        for law in ["x0*sin(x1) + x2**2/3", "x3*sqrt(x0**2 + x1**2 + x2**2)"] {
            let (x, y) = noisy(law, 120, 4, 0.05);
            let laws = |threads: usize| {
                let mut searcher = Searcher::new(&x, &y, &Effort { threads, ..Effort::default() }).unwrap();
                let found = [searcher.look(), searcher.dig(4, &[])];
                found.map(|f| f.laws.iter().map(|l| (l.expression.to_string(), l.score)).collect::<Vec<_>>())
            };
            let alone = laws(1);
            assert!(alone.iter().all(|laws| laws.len() > 9));
            for threads in [2, 5] {
                assert_eq!(laws(threads), alone, "{law} on {threads} threads");
            }
        }
    }

    #[test]
    fn nothing_is_beyond_doubt_in_readings_without_a_law() {
        let x = Mat::from_vec(80, 3, Generator::new(3).uniform_vec(1., 5., 240));
        let y = Generator::new(4).standard_normal_vec(80);
        assert!(!Searcher::new(&x, &y, &Effort::default()).unwrap().look().sure);
    }
}
