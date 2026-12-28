use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use eqfind_core::linalg::{max_abs, mean, ptp, std as deviation, variance};
use eqfind_core::{Expr, Mat};

use crate::chart::{Chart, Path, Step, envelopes, extended, links, prefixes, replay_error, replay_expr};
use crate::library::{Library, Term, terms};
use crate::stages::{Space, exchange, folds, interactions, laurent, mixed_roots, periodic, rational};
use crate::support::{PursuitError, argsort, flatnonzero, max, min, norm};

struct Candidate {
    err: f64,
    path: Path,
    terms: Vec<Term>,
}

struct Ledger<'a> {
    lib: &'a Library,
    y: &'a [f64],
    var: f64,
    best: Vec<Candidate>,
}

impl Ledger<'_> {
    fn accept(&mut self, path: Path, terms: Vec<Term>) -> Result<bool, PursuitError> {
        let err = replay_error(self.lib, &path, &terms, self.y)? / self.var;
        if err.is_finite() && (terms.len() <= 20 || err < 1e-10) {
            self.best.push(Candidate { err, path, terms });
            return Ok(err < 1e-23);
        }
        Ok(false)
    }
}

struct Ordered<V> {
    slots: HashMap<Path, usize>,
    values: Vec<V>,
}

impl<V> Ordered<V> {
    fn new() -> Self {
        Ordered { slots: HashMap::new(), values: Vec::new() }
    }

    fn insert(&mut self, key: Path, value: V) {
        match self.slots.get(&key) {
            Some(&at) => self.values[at] = value,
            None => {
                self.slots.insert(key, self.values.len());
                self.values.push(value);
            }
        }
    }
}

fn search(lib: &Library, y: &[f64]) -> Result<Vec<Candidate>, PursuitError> {
    let n = y.len();
    let first = Rc::new(Chart { z: y.to_vec(), path: Vec::new() });
    let mut ledger = Ledger { lib, y, var: variance(y), best: Vec::new() };
    let mut seen: HashSet<Path> = HashSet::new();
    let mut frontier = vec![first.clone()];
    let spaces: Vec<Space> = [lib.carriers, lib.cubic].into_iter().filter(|&k| k < n / 3).map(|k| Space::new(lib, k)).collect();
    let mut jobs: Vec<(Rc<Chart>, Vec<usize>)> = Vec::new();
    let mut phases: Ordered<Rc<Chart>> = Ordered::new();
    let mut products: Vec<Rc<Chart>> = Vec::new();
    let mut sweeps = [lib.sweep(8, None), lib.sweep(4, Some(lib.cubic))];
    for level in 0..3 {
        let mut bases: Vec<Rc<Chart>> = Vec::new();
        let mut nodes: Vec<Rc<Chart>> = Vec::new();
        products.extend(frontier.iter().take(8).cloned());
        let mut found = Vec::new();
        for root in &frontier {
            found.clear();
            envelopes(lib, root, &mut found);
            for env in found.drain(..) {
                let env = Rc::new(env);
                if max_abs(&env.z) < 1e70 && ptp(&env.z) > 0. {
                    bases.push(env.clone());
                    let (lo, hi, spread) = (min(&env.z), max(&env.z), deviation(&env.z));
                    if -1.12 < lo && lo < -0.8 && 0.8 < hi && hi < 1.12 && 0.35 < spread && spread < 0.85 {
                        phases.insert(env.path.clone(), env.clone());
                    }
                }
                let mut linked = Vec::new();
                links(&env, &mut |path| !seen.insert(path.to_vec()), &mut linked);
                for c in linked {
                    let top = max_abs(&c.z);
                    if 1e-100 < top && top < 1e100 && deviation(&c.z) > 1e-10 * top {
                        nodes.push(Rc::new(c));
                    }
                }
            }
        }
        if nodes.is_empty() {
            break;
        }
        let mut centered = Mat::from_rows(&nodes.iter().map(|c| c.z.as_slice()).collect::<Vec<_>>());
        let means: Vec<_> = centered.row_iter().map(mean).collect();
        for (t, &middle) in means.iter().enumerate() {
            centered.row_mut(t).iter_mut().for_each(|v| *v -= middle);
        }
        for space in &spaces {
            let (loss, gate) = space.defect(&centered);
            for j in flatnonzero(&loss, |v| v < 1e-4) {
                let c = &nodes[j];
                if ledger.accept(c.path.clone(), space.fit(&c.z, gate[j])?)? {
                    return Ok(ledger.best);
                }
            }
        }
        if level < 2 {
            let mut sink = |path: Path, terms: Vec<Term>| ledger.accept(path, terms);
            let positive: Vec<&Chart> = bases.iter().filter(|c| min(&c.z) * max(&c.z) >= 0.).take(6).map(|c| &**c).collect();
            if folds(lib, &positive, &mut sink)? {
                return Ok(ledger.best);
            }
            for c in bases.iter().take(9) {
                if rational(lib, &spaces, c, &mut sink)? {
                    return Ok(ledger.best);
                }
            }
            if let Some(space) = spaces.first() {
                let leading: Vec<&Chart> = bases.iter().take(20).map(|c| &**c).collect();
                if space.calibrated(&leading, &mut sink)? {
                    return Ok(ledger.best);
                }
            }
        }
        let mut nexts: Ordered<(f64, Rc<Chart>)> = Ordered::new();
        let [wide, cubic] = &mut sweeps;
        for (index, (sweep, panel, mu)) in [(wide, centered.clone(), means.clone()), (cubic, centered, means)].into_iter().enumerate() {
            sweep.target(panel, mu);
            for (k, prefix) in sweep.enumerate() {
                for &j in argsort(&prefix.loss).iter().take(12) {
                    if ledger.accept(nodes[j].path.clone(), terms(&prefix.ix[j], &prefix.coef[j], prefix.off[j]))? {
                        return Ok(ledger.best);
                    }
                }
                if k == 3 && index == 0 && level < 2 {
                    for (j, c) in nodes.iter().enumerate() {
                        if jobs.len() >= if level == 0 { 6 } else { 14 } {
                            break;
                        }
                        if !matches!(c.path.last(), None | Some(Step::Add(_) | Step::Mul(_))) {
                            continue;
                        }
                        let mut ids = vec![0usize];
                        let extra = if c.path.is_empty() { 1..1 + lib.s.len() } else { 0..0 };
                        for i in prefix.ix[j].iter().copied().chain(extra) {
                            if !ids.contains(&i) {
                                ids.push(i);
                            }
                        }
                        if max_abs(&c.z) < 1e70 {
                            jobs.push((c.clone(), ids));
                        }
                    }
                }
                if k < 5 && level < 2 {
                    for j in flatnonzero(&prefix.loss, |v| v < 0.3) {
                        let c = &nodes[j];
                        for short in prefixes(&prefix.ix[j], &prefix.coef[j]) {
                            let res: Vec<f64> = c.z.iter().zip(lib.linear(&short)).map(|(a, b)| a - b).collect();
                            let ratio = norm(&res) / norm(&c.z);
                            if 1e-9 < ratio && ratio < 0.7 {
                                let path = extended(&c.path, Step::Add(short));
                                let rank = ratio * (1 + c.path.len() + k) as f64;
                                nexts.insert(path.clone(), (rank, Rc::new(Chart { z: res, path })));
                            }
                        }
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..nexts.values.len()).collect();
        order.sort_by(|&a, &b| nexts.values[a].0.total_cmp(&nexts.values[b].0));
        frontier = order.into_iter().take(16).map(|i| nexts.values[i].1.clone()).collect();
    }
    drop(sweeps);
    let mut sink = |path: Path, terms: Vec<Term>| ledger.accept(path, terms);
    let tried: Vec<&Chart> = products.iter().map(|c| &**c).collect();
    if laurent(lib, &tried, &mut sink)? {
        return Ok(ledger.best);
    }
    let mut waves: Vec<&Rc<Chart>> = phases.values.iter().collect();
    waves.sort_by_cached_key(|a| (max_abs(&a.z) - 1.).abs().to_bits());
    for env in waves.into_iter().take(2) {
        if periodic(lib, env, &mut sink)? {
            return Ok(ledger.best);
        }
    }
    if lib.s.len() <= 4 && exchange(lib, &first, &mut sink)? {
        return Ok(ledger.best);
    }
    if let (Some(low), Some(high)) = (spaces.first(), spaces.last()) {
        if interactions(lib, low, &tried[..tried.len().min(4)], &mut sink)? {
            return Ok(ledger.best);
        }
        let bypassed: Vec<(&Chart, Vec<usize>)> = jobs.iter().map(|(c, ids)| (&**c, ids.clone())).collect();
        if mixed_roots(lib, high, &bypassed, &mut sink)? {
            return Ok(ledger.best);
        }
    }
    Ok(ledger.best)
}

fn coefficients<'a>(path: &'a [Step], fit: &'a [Term]) -> impl Iterator<Item = f64> + 'a {
    let inner = path.iter().flat_map(|step| match step {
        Step::Add(t) | Step::Den(t) => t.iter().map(|term| term.1).collect::<Vec<f64>>(),
        Step::Product(_, _, b) => vec![*b],
        _ => Vec::new(),
    });
    fit.iter().map(|term| term.1).chain(inner)
}

pub fn propose(x: &Mat, y: &[f64], seeds: &[Expr]) -> Result<Vec<Expr>, PursuitError> {
    if y.is_empty() {
        return Ok(Vec::new());
    }
    let lib = Library::new(x, seeds);
    if lib.extras.is_empty() || ptp(y) == 0. {
        return Ok(Vec::new());
    }
    let mut candidates = search(&lib, y)?;
    candidates.sort_by(|a, b| a.err.total_cmp(&b.err));
    let mut out: Vec<Expr> = Vec::new();
    for candidate in &candidates {
        for a in coefficients(&candidate.path, &candidate.terms) {
            if a.is_infinite() {
                return Err(PursuitError::Arithmetic("an infinite coefficient is not a number"));
            }
            if a.is_nan() {
                return Err(PursuitError::Value("a NaN coefficient is not a number"));
            }
        }
        let expr = replay_expr(&lib, &candidate.path, &candidate.terms);
        if !out.contains(&expr) {
            out.push(expr);
            if candidate.err < 1e-18 || out.len() == 5 {
                break;
            }
        }
    }
    Ok(out)
}
