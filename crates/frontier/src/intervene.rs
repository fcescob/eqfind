use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use eqfind_core::linalg::{argmin, axpy, std};
use eqfind_core::{Expr, Mat};
use eqfind_native::Program;
use eqfind_native::fragments::{Forest, View};
use eqfind_native::preimage::{Options, Signature, contexts, signature};
use eqfind_pursuit::{Library, terms};

use crate::Error;
use crate::demand::{Demand, HOLE, by_score, charts, diverse, grade, simple_coefficients, valid};
use crate::support::{all_nonzero, amax, amin, bypasses, norm, norm_pairwise, py_max, py_min, varies};

impl Demand {
    fn then(&self, view: &View, symbols: &[Expr]) -> Result<Demand, Error> {
        let local = Expr::inputs(self.axes.len());
        let frame = view.compose(&HOLE, &local)?;
        let mut route = self.route.clone();
        route.push("vote");
        Ok(Demand {
            target: view.y.as_slice().into(),
            frame: self.lift(&frame, symbols),
            route,
            axes: view.axes.iter().map(|&i| self.axes[i]).collect(),
            score: self.score + (view.votes as f64).ln_1p(),
        })
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Plan {
    pub(crate) goals: Vec<Demand>,
    pub(crate) exact: Vec<Expr>,
}

struct Ordered<K, V> {
    index: HashMap<K, usize>,
    items: Vec<V>,
}

impl<K: Eq + Hash, V> Ordered<K, V> {
    fn new() -> Self {
        Ordered { index: HashMap::new(), items: Vec::new() }
    }

    fn upgrade(&mut self, key: K, value: V, replaces: impl Fn(&V, &V) -> bool) {
        match self.index.get(&key) {
            Some(&at) => {
                if replaces(&self.items[at], &value) {
                    self.items[at] = value;
                }
            }
            None => {
                self.index.insert(key, self.items.len());
                self.items.push(value);
            }
        }
    }
}

fn cones(lib: &Library, parents: &[Demand]) -> Vec<Demand> {
    let d = lib.s.len();
    let n = lib.bank.cols();
    let pairs = bypasses(d);
    let atoms: Vec<Vec<f64>> = pairs.iter().map(|&(i, j, a, b)| lib.bank.row(i).iter().zip(lib.bank.row(j)).map(|(u, v)| a * u + b * v).collect()).collect();
    let mut found: Ordered<Option<Signature>, Demand> = Ordered::new();
    let mut r = vec![0.; n];
    let mut scratch = Vec::with_capacity(n);
    let mut sizes = Vec::with_capacity(pairs.len());
    let mut coherent = Vec::with_capacity(pairs.len());
    for parent in parents {
        for chart in charts(parent) {
            let t = &chart.target;
            if !valid(t) {
                continue;
            }
            let scale = norm(t);
            sizes.clear();
            coherent.clear();
            for (m, atom) in atoms.iter().enumerate() {
                for ((r, t), a) in r.iter_mut().zip(t.iter()).zip(atom) {
                    *r = t - a;
                }
                let sign = i32::from(amin(&r) > 0.) - i32::from(amax(&r) < 0.);
                if sign != 0 {
                    sizes.push(norm_pairwise(&r, &mut scratch) / scale);
                    coherent.push((m, sign));
                }
            }
            if coherent.is_empty() {
                continue;
            }
            let k = argmin(&sizes);
            if sizes[k] > 0.85 || sizes[k] < 1e-10 {
                continue;
            }
            let (m, sign) = coherent[k];
            let (i, j, a, b) = pairs[m];
            let mut bypass = lib.linear_expr(&[(j, b)]);
            if i != 0 {
                bypass = bypass + Expr::int(a as i128) * &lib.s[i - 1];
            }
            let score = chart.score - 0.6 * sizes[k].ln();
            let side = f64::from(sign);
            let residual: Vec<f64> = t.iter().zip(&atoms[m]).map(|(t, a)| side * (t - a)).collect();
            let h = chart.child(residual, &(bypass + Expr::int(i128::from(sign)) * &*HOLE), "cone", score);
            if !valid(&h.target) {
                continue;
            }
            found.upgrade(signature(&h.target), h, |old, new| old.score < new.score);
        }
    }
    let mut out = found.items;
    by_score(&mut out);
    out.truncate(3);
    out
}

fn expand(lib: &Library, nodes: &[Demand], seen: &HashSet<Option<Signature>>, solved: &mut Vec<Expr>, width: usize) -> Vec<Demand> {
    let mut options: Vec<Demand> = Vec::new();
    let mut checked: HashSet<Signature> = HashSet::new();
    for node in nodes {
        for chart in charts(node) {
            if !valid(&chart.target) {
                continue;
            }
            if let Some(key) = signature(&chart.target)
                && checked.insert(key)
            {
                options.push(chart);
            }
        }
    }
    if options.is_empty() {
        return Vec::new();
    }
    let n = options[0].target.len();
    let targets = Mat::from_rows(&options.iter().map(|c| &c.target[..]).collect::<Vec<_>>());
    let spread: Vec<f64> = options.iter().map(|c| std(&c.target)).collect();
    let mut candidates: Ordered<Signature, Demand> = Ordered::new();
    let mut offer = |child: Demand| {
        if !valid(&child.target) {
            return;
        }
        let Some(key) = signature(&child.target) else { return };
        if seen.contains(&Some(key.clone())) {
            return;
        }
        candidates.upgrade(key, child, |old, new| old.score < new.score);
    };
    let mut best = vec![1.; options.len()];
    let mut correction = vec![0.; n];
    for (j, prefix) in lib.pursuit(&targets, 7, None).enumerate() {
        for (i, c) in options.iter().enumerate() {
            let loss = prefix.loss[i];
            if !(loss < 0.38) {
                continue;
            }
            let (ids, coef) = (&prefix.ix[i], &prefix.coef[i]);
            if loss < 1e-18 {
                let h = lib.linear_expr(&terms(ids, coef, prefix.off[i]));
                solved.push(c.frame.subs(&HOLE, &h));
            }
            if loss >= best[i] * 0.98 {
                continue;
            }
            best[i] = loss;
            if j > 4 {
                continue;
            }
            for (slot, snap) in simple_coefficients(coef).iter().enumerate() {
                let live: Vec<usize> = (0..snap.len()).filter(|&l| snap[l] != 0.).collect();
                if live.last() != Some(&j) {
                    continue;
                }
                let kept: Vec<usize> = live.iter().map(|&l| ids[l]).collect();
                let vals: Vec<f64> = live.iter().map(|&l| snap[l]).collect();
                correction.fill(0.);
                for (&id, &v) in kept.iter().zip(&vals) {
                    axpy(v, lib.bank.row(id), &mut correction);
                }
                let remainder: Vec<f64> = c.target.iter().zip(&correction).map(|(t, h)| t - h).collect();
                let ratio = std(&remainder) / spread[i];
                if !(1e-10 < ratio && ratio < 0.8) {
                    continue;
                }
                let strength = py_min(3., -ratio.ln()) - 0.17 * kept.len() as f64 - 0.55 * slot as f64;
                let score = 0.65 * c.score + strength + grade(&remainder);
                let expr = lib.linear_expr(&terms(&kept, &vals, 0.));
                offer(c.child(remainder, &(&*HOLE + &expr), "subtract", score));
                if all_nonzero(&correction) && kept.len() <= 2 {
                    let t: Vec<f64> = c.target.iter().zip(&correction).map(|(t, h)| t / h).collect();
                    if valid(&t) && (amin(&t) > 0. || amax(&t) < 0.) {
                        let score = score - 0.65 + grade(&t);
                        offer(c.child(t, &(&*HOLE * &expr), "divide", score));
                    }
                }
            }
        }
    }
    for (i, c) in options.iter().enumerate() {
        if !c.route.is_empty() && best[i] < 0.24 {
            let gain = py_min(3., -0.3 * py_max(1e-13, best[i]).ln());
            offer(c.rescored(c.score + gain + grade(&c.target)));
        }
    }
    let mut order = candidates.items;
    by_score(&mut order);
    diverse(order, width)
}

pub(crate) const WIDTH: usize = 6;

pub(crate) fn plan(
    x: &Mat,
    y: &[f64],
    seeds: &[Expr],
    programs: &[Program],
    views: &[(View, Vec<Program>)],
    depth: usize,
    width: usize,
) -> Result<Plan, Error> {
    if !valid(y) || y.len() < 64 || !varies(x) {
        return Ok(Plan::default());
    }
    let lib = Library::new(x, &[]);
    if lib.extras.is_empty() {
        return Ok(Plan::default());
    }
    let whole: Vec<usize> = (0..x.cols()).collect();
    let symbols = &lib.s;
    let root = Demand { target: y.into(), frame: HOLE.clone(), route: Vec::new(), axes: whole.clone(), score: 0. };
    let mut induced: Vec<Demand> = Vec::new();
    for (view, inner) in views {
        let child = root.then(view, symbols)?;
        if !valid(&child.target) {
            continue;
        }
        induced.push(child.clone());
        let forest = Forest::new(&x.select_cols(&child.axes), &child.target, &inner[..inner.len().min(384)]);
        for v in &forest.views(3) {
            let g = child.then(v, symbols)?;
            if valid(&g.target) {
                induced.push(g);
            }
        }
    }
    let evidence: Vec<Demand> = contexts(x, y, programs, seeds, Options::default())
        .into_iter()
        .map(|chain| Demand {
            target: chain.target.as_slice().into(),
            frame: chain.lift(&HOLE),
            route: chain.steps.iter().map(|s| s.op.name()).collect(),
            axes: whole.clone(),
            score: 1. + 0.66 * py_max(0., chain.strength).ln_1p() + 0.4 * chain.steps.len() as f64,
        })
        .collect();
    let mut parents: Vec<Demand> = Vec::with_capacity(5 + induced.len());
    parents.push(root);
    parents.extend(evidence.iter().take(4).cloned());
    parents.extend(induced.iter().map(|g| Demand { axes: whole.clone(), score: py_min(4., g.score / 2.), ..g.clone() }));
    let cone = cones(&lib, &parents[..parents.len().min(4)]);
    parents.extend(cone.iter().cloned());
    let mut seen: HashSet<Option<Signature>> = parents.iter().map(|t| signature(&t.target)).collect();
    let mut discovered: Vec<Demand> = Vec::new();
    let mut exact: Vec<Expr> = Vec::new();
    for _ in 0..depth {
        parents = expand(&lib, &parents, &seen, &mut exact, width);
        if parents.is_empty() {
            break;
        }
        seen.extend(parents.iter().map(|c| signature(&c.target)));
        discovered.extend(parents.iter().cloned());
    }
    let mut learned: Vec<Demand> = induced.into_iter().filter(|g| g.route.len() > 1).collect();
    by_score(&mut learned);
    let mut expanded = discovered;
    by_score(&mut expanded);
    let squared: Vec<Demand> =
        cone.iter().take(1).flat_map(charts).filter(|c| matches!(c.route.last(), Some(&("sqrt" | "invroot"))) && valid(&c.target)).collect();
    let mut evidence = evidence.into_iter();
    let mut expanded = expanded.into_iter();
    let mut learned = learned.into_iter();
    let mut choices: Vec<Demand> = Vec::new();
    choices.extend(evidence.by_ref().take(1));
    choices.extend(expanded.by_ref().take(2));
    choices.extend(learned.by_ref().take(1));
    choices.extend(squared);
    choices.extend(cone.into_iter().take(1));
    choices.extend(evidence.by_ref().take(2));
    choices.extend(expanded);
    choices.extend(learned);
    Ok(Plan { goals: diverse(choices, 2 * width), exact })
}
