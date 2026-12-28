use std::collections::HashSet;

use eqfind_evolve::{Data, Model, NODES, Op, PARAMS, Sums, Tree, apply};

use super::{EXACT, WIDTH, release, spectrum, stamp};
use crate::population::{LEVELS, Population, species};
use crate::seeds::compact;
use crate::support::{cost, dot_fused, sum, valid};

const TRIALS: usize = WIDTH * WIDTH;

// Score a replacement d in the context of a fitted tree z = f(u). With
// w = df/du, refitting both affine maps gives the linearized regression
// y ~ 1 + (z - w*u) + w + w*d. This is exact under an affine path from
// the edit to the root (including products with an unchanged branch).
// For an additive correction use z instead of z - w*u and omit w.
fn moments(x: &[f64], a: &[f64], b: &[f64], c: &[f64], w: &[f64]) -> [f64; 5] {
    let mut m = [[0.; 4]; 5];
    let blocks = x.as_chunks::<4>().0.iter().zip(a.as_chunks::<4>().0).zip(b.as_chunks::<4>().0).zip(c.as_chunks::<4>().0).zip(w.as_chunks::<4>().0);
    for ((((x, a), b), c), w) in blocks {
        for i in 0..4 {
            let d = x[i] * w[i];
            m[0][i] += d;
            m[1][i] += d * d;
            m[2][i] += d * a[i];
            m[3][i] += d * b[i];
            m[4][i] += d * c[i];
        }
    }
    let mut v = m.map(|r| sum(&r));
    for i in x.len() / 4 * 4..x.len() {
        let d = x[i] * w[i];
        v[0] += d;
        v[1] += d * d;
        v[2] += d * a[i];
        v[3] += d * b[i];
        v[4] += d * c[i];
    }
    v
}

// Cache variable transforms once. Initialize free shifts and rates in
// input units; these are starting points, not fixed coefficients.
struct Library {
    values: Vec<f64>,
    atoms: Vec<Tree>,
    groups: Vec<(f64, std::ops::Range<usize>)>,
}

fn links() -> impl Iterator<Item = Op> {
    Op::ALL.into_iter().filter(|op| op.arity() == 1 && !op.is_parameter())
}

impl Library {
    fn compile(data: &mut Data, vars: &[Tree]) -> Self {
        let n = data.rows();
        let columns = data.columns();
        let mut values = vec![];
        let mut atoms = vec![];
        let mut groups = Vec::with_capacity(vars.len());
        for &x in vars {
            let start = atoms.len();
            let mut add = |tree: Tree| {
                data.eval(&tree);
                let z = data.value(tree.len() - 1);
                let mean = sum(z) / n as f64;
                let ss = dot_fused(z, z);
                if ss.is_finite() && ss > (1.0 + 1e-11) * n as f64 * mean * mean {
                    atoms.push(tree);
                    values.extend_from_slice(z);
                }
            };
            let id = x.genes()[0].k;
            let vals = &columns[id as usize][..n];
            let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let span = hi - lo;
            let mean = sum(vals) / n as f64;
            add(x);
            for op in links() {
                add(x.unary(op, 1.));
            }
            if lo > 0. {
                add(x.unary(Op::Power, 1.));
            }
            for h in [0.05, 0.5] {
                let positive = x.unary(Op::Shift, span * h - lo);
                for op in [Op::Log, Op::Root, Op::Inv] {
                    add(positive.unary(op, 1.));
                }
            }
            let centered = x.unary(Op::Shift, -mean);
            for op in [Op::Abs, Op::Square, Op::Cube] {
                add(centered.unary(op, 1.));
            }
            for k in [-2., 2.] {
                add(x.unary(Op::Gain, k / span).unary(Op::Exp, 1.));
            }
            for op in [Op::Sin, Op::Cos, Op::Tanh] {
                add(centered.unary(Op::Gain, 4. / span).unary(op, 1.));
            }
            groups.push((id, start..atoms.len()));
        }
        Self { values, atoms, groups }
    }
}

struct Search {
    library: Library,
    edits: Vec<Tree>,
    order: Vec<(f64, usize)>,
    seen: HashSet<u64>,
    work: Vec<f64>,
    price: [f64; LEVELS],
}

impl Search {
    fn consider(&mut self, model: &Model, at: usize, insert: bool, data: &Data) {
        let t = &model.tree;
        let branch = t.branch(at);
        let (p, l) = if insert { (t.params() + 1, t.len() + 1) } else { (t.params() - branch.params(), t.len() - branch.len()) };
        if p > PARAMS || l >= NODES {
            return;
        }
        let n = data.rows();
        let inv = 1.0 / n as f64;
        let target = data.target();
        let w = data.adjoint(at);
        let u = data.value(at);
        let z = data.value(t.len() - 1);
        let (a, rest) = self.work.split_at_mut(n);
        let (b, rest) = rest.split_at_mut(n);
        let (c, tmp) = rest.split_at_mut(n);
        if insert {
            a.copy_from_slice(z)
        } else {
            for i in 0..n {
                a[i] = z[i] - u[i] * w[i];
            }
        }
        // Orthogonalize once per cut. a is the fixed part of the tree,
        // b the remaining sensitivity to a shift, c the unexplained target.
        let am = sum(a) * inv;
        let wm = sum(w) * inv;
        for i in 0..n {
            a[i] -= am;
            b[i] = w[i] - wm;
        }
        let aa = dot_fused(a, a);
        let ia = if aa > 1e-14 * model.fit.variance { 1. / aa } else { 0. };
        let aw = dot_fused(a, b) * ia;
        let ay = dot_fused(a, target) * ia;
        for i in 0..n {
            b[i] -= aw * a[i];
            c[i] = target[i] - ay * a[i];
        }
        let bb = dot_fused(b, b);
        let ib = if !insert && bb > 1e-12 * dot_fused(w, w) { 1. / bb } else { 0. };
        let by = dot_fused(b, c) * ib;
        for i in 0..n {
            c[i] -= by * b[i]
        }
        let yy = data.target_square();
        let cc = dot_fused(c, c);
        // Keep one proposal per root operator, so a cluster of nearly
        // collinear transforms cannot monopolize the nonlinear fits.
        let mut best = [f64::INFINITY; Op::ALL.len()];
        let mut candidates = [Tree::new(); Op::ALL.len()];
        let mut test = |tree: &Tree, x: &[f64]| {
            if p + tree.params() > PARAMS || l + tree.len() > NODES {
                return;
            }
            let id = tree.genes()[tree.len() - 1].op as usize;
            let [s, dd, da, db, dc] = moments(x, a, b, c, w);
            let ss = dd - s * s * inv - da * da * ia - db * db * ib;
            if !(ss > 1e-12 * dd) {
                return;
            }
            let k = dc / ss;
            let loss = (cc - k * dc).max(0.0) / yy;
            let score = loss * (1.0 + 0.07 * cost(tree) as f64);
            // A new summand should pay for itself immediately. A different
            // nonlinearity can need a refit before its scale is right.
            if !(score < best[id] && loss < model.fit.loss * if insert { 0.6 } else { 500. }) {
                return;
            }
            let h = by - k * db * ib;
            let f = if ia > 0. { ay - da * k * ia - h * aw } else { model.fit.gain };
            let (gain, shift) = (k / f, h / f);
            if !gain.is_finite() || !shift.is_finite() {
                return;
            }
            let piece = if insert {
                branch.binary(tree, Op::Add, gain)
            } else {
                let mut piece = if ia == 0. && ib == 0. || (1. - gain).abs() < 0.05 { *tree } else { tree.unary(Op::Gain, gain) };
                if h.abs() > 0.02 * (dd / n as f64).sqrt() * k.abs() {
                    piece = piece.unary(Op::Shift, shift)
                }
                piece
            };
            let replace = t.replace(at, &piece);
            if !replace.is_empty()
                && let Some(new) = compact(&replace)
                && valid(&new)
                && *t != new
            {
                best[id] = score;
                candidates[id] = new;
            }
        };
        for (id, group) in &self.library.groups {
            if !insert && !branch.genes().iter().any(|q| q.op == Op::Var && q.k == *id) {
                continue;
            }
            for j in group.clone() {
                test(&self.library.atoms[j], &self.library.values[j * n..][..n]);
            }
        }
        // Reuse multivariate expressions built by the population as
        // arguments too. Changing an entire path can remove several nodes.
        if !insert {
            for j in at + 1 - branch.len()..=at {
                let part = &t.genes()[j];
                if part.op == Op::Var {
                    continue;
                }
                let arm = t.branch(j);
                let x = data.value(j);
                if j != at {
                    test(&arm, x);
                }
                if arm.len() + l >= NODES || !part.op.is_binary() && j != at {
                    continue;
                }
                if arm.params() + p < PARAMS && x.iter().all(|&v| v > 0.) {
                    test(&arm.unary(Op::Power, 1.), x);
                }
                for op in links() {
                    if op == Op::Log && x.iter().any(|&v| v <= 0.) {
                        continue;
                    }
                    apply(tmp, op, 1., x, x);
                    test(&arm.unary(op, 1.), tmp);
                }
            }
        }
        for (loss, tree) in best.into_iter().zip(candidates) {
            if loss.is_finite() && self.seen.insert(stamp(&tree, 0)) {
                self.order.push(((loss + model.fit.loss * 0.1) * self.price[cost(&tree)], self.edits.len()));
                self.edits.push(tree);
            }
        }
    }

    fn expand(&mut self, model: &Model, data: &mut Data) {
        data.eval(&model.tree);
        data.reverse(&model.tree);
        for (at, g) in model.tree.genes().iter().enumerate() {
            self.consider(model, at, false, data);
            if at + 1 == model.tree.len() || g.op.is_binary() {
                self.consider(model, at, true, data);
            }
        }
    }
}

// A residual can reveal a frequency hidden by earlier terms. Refit the
// parent and wave jointly; only a substantial gain earns a new starting
// point for the branch search.
fn harmonics(seeds: &mut Vec<Model>, data: &mut Data, vars: &[Tree], best: f64) {
    let n = data.rows();
    let mut response = vec![0.; n.next_multiple_of(spectrum::LANES)];
    let columns = data.columns();
    let inputs = vars
        .iter()
        .map(|t| {
            let x = &columns[t.genes()[0].k as usize][..n];
            let mean = sum(x) / n as f64;
            (t, mean, x.iter().map(|&v| v - mean).collect::<Vec<_>>())
        })
        .collect::<Vec<_>>();
    let mut waves = Vec::new();
    for m in seeds.iter() {
        if m.tree.params() + 3 > PARAMS || m.tree.len() + 5 > NODES || m.fit.loss > 0.6 {
            continue;
        }
        data.eval(&m.tree);
        for ((r, &z), &y) in response.iter_mut().zip(data.value(m.tree.len() - 1)).zip(data.target()) {
            *r = y - m.fit.bias - m.fit.gain * z;
        }
        let yy = dot_fused(&response, &response);
        for (v, mean, x) in &inputs {
            let Some(branch) = spectrum::profile(v, x, *mean, &response, 0.2 * yy) else { continue };
            data.eval(&branch);
            let d = data.value(branch.len() - 1);
            let norm = dot_fused(d, d);
            let variance = norm - sum(d).powi(2) / n as f64;
            if !(variance > 1e-12 * norm) {
                continue;
            }
            let k = dot_fused(d, &response) / variance;
            let mut candidate = Model::new(m.tree.binary(&branch, Op::Add, k / m.fit.gain));
            data.refine(&mut candidate, 32);
            if candidate.fit.loss < best {
                waves.push(candidate);
            }
        }
    }
    if !waves.is_empty() {
        seeds.extend(waves);
        seeds.sort_unstable_by(|a, b| cost(&a.tree).cmp(&cost(&b.tree)).then_with(|| a.fit.loss.total_cmp(&b.fit.loss)));
        let mut loss = f64::INFINITY;
        seeds.retain(|m| {
            if m.fit.loss < loss {
                loss = m.fit.loss;
                true
            } else {
                false
            }
        });
    }
}

// After changing a link, its neighbours may need a new free parameter,
// or an old wrapper may now be redundant. Refit plausible deletions.
fn adjust(data: &mut Data, found: &mut Population) {
    for m in &found.frontier(16) {
        release(data, m, found);
        for (at, g) in m.tree.genes().iter().enumerate() {
            if g.op.arity() != 1 {
                continue;
            }
            let simple = m.tree.replace(at, &m.tree.branch(at - 1));
            let fit = data.eval_fit(&simple, Sums::Fused);
            if fit.loss < 6. * m.fit.loss {
                let mut model = Model::new(simple);
                data.refine(&mut model, 12);
                found.offer(&model.tree, model.fit);
            }
        }
    }
}

// Keep this search separate from the seeded trajectory. It needs a good
// local fit but not one already at numerical precision. Only exact sample
// solutions compete in the caller's all-row reranking and polish.
pub(super) fn solve(pop: &Population, data: &mut Data, vars: &[Tree]) -> Option<Model> {
    if !(1e-13..0.1).contains(&pop.champion.fit.loss) {
        return None;
    }
    let mut seeds = pop.frontier(LEVELS);
    harmonics(&mut seeds, data, vars, pop.champion.fit.loss * 0.5);
    let mut best = *seeds.last()?;
    if best.fit.loss < EXACT {
        return Some(best);
    }
    if best.fit.loss > 0.01 {
        return None;
    }
    let mut search = Search {
        library: Library::compile(data, vars),
        edits: Vec::new(),
        order: Vec::new(),
        seen: HashSet::new(),
        work: vec![0.; 4 * data.rows()],
        price: std::array::from_fn(|level| (level as f64 * 0.36).exp()),
    };
    let mut seen = HashSet::with_capacity(TRIALS);
    let mut limit = 2;
    for pass in 0..5 {
        if pass >= limit {
            break;
        }
        let before = best.fit.loss;
        for m in seeds.iter().filter(|m| m.fit.loss < 0.04) {
            search.expand(m, data);
        }
        search.order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut found = Population::new();
        seen.clear();
        let distinct = search.order.iter().map(|&(_, i)| &search.edits[i]).filter(|t| seen.insert(species(t)));
        for tree in distinct.take(TRIALS) {
            let mut m = Model::new(*tree);
            data.refine(&mut m, 10);
            found.offer(&m.tree, m.fit);
            if m.fit.loss < EXACT {
                return Some(m);
            }
        }
        adjust(data, &mut found);
        // Continue through a plateau only after a large drop. Spend the
        // long nonlinear fit on a single promising topology, not the beam.
        if found.champion.fit.loss < best.fit.loss {
            best = found.champion;
            if best.fit.loss < EXACT {
                return Some(best);
            }
            if best.fit.loss < 0.5 * before {
                limit = pass + 2;
            }
            if best.fit.loss < 0.1 * before {
                data.refine(&mut best, 240);
                if best.fit.loss < EXACT {
                    return Some(best);
                }
                found.offer(&best.tree, best.fit);
                if best.fit.loss < before * 0.05 {
                    limit = pass + 3;
                }
            }
        }
        seeds = found.frontier(16);
        search.edits.clear();
        search.order.clear();
    }
    None
}
