//! Rank local program edits in the complement of the entire fitted
//! tangent space. An edit that can be reproduced by moving constants
//! already in the tree carries no information. For a useful direction
//! backsolve the displacement of those constants as well as the new one.
use super::{Bank, Data, HashSet, LANES, Model, NODES, Op, PARAMS, Population, Ranking, Sums, Tree, cost, species, valid};
use crate::seeds::compact;
use std::array::from_fn;
const EXACT: f64 = 1e-22;
const ROWS: usize = crate::SPRINT_SAMPLE;
const WIDTH: usize = PARAMS + 2;
type Trace = [f64; ROWS];
type Weights = [f64; WIDTH];
fn dot(x: &Trace, y: &Trace) -> f64 {
    let mut lanes = [0.; 4];
    const { assert!(ROWS.is_multiple_of(4)) };
    for (p, q) in x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
        for i in 0..4 {
            lanes[i] = p[i].mul_add(q[i], lanes[i])
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}
fn axpy(v: &mut Trace, c: f64, u: &Trace) {
    for (p, &x) in v.iter_mut().zip(u) {
        *p = c.mul_add(x, *p)
    }
}
#[derive(Copy, Clone, Default)]
struct Delta {
    product: bool,
    at: usize,
    atom: usize,
    weights: Weights,
    k: f64,
}
fn assemble(t: &Tree, u: &Tree, d: Delta, h: &Tree, step: f64, den: bool) -> Option<Tree> {
    if !step.is_finite() || step == 0. {
        return None;
    }
    // u(1+kh) and u/(1-kh) have the same tangent. A gain pulled
    // out by compact is absorbed into the existing affine readout.
    let v = if d.product {
        let z = h.unary(Op::Shift, if den { -1. / step } else { 1. / step });
        u.binary(&z, if den { Op::Div } else { Op::Mul }, 1.).unary(Op::Gain, if den { -1. / step } else { step })
    } else {
        u.binary(h, Op::Add, step)
    };
    let law = t.replace(d.at, &v);
    if law.is_empty() {
        return None;
    }
    compact(&law).filter(|v| valid(v))
}
struct Space {
    dim: usize,
    q: [Trace; WIDTH],
    r: [Weights; WIDTH],
    rhs: Weights,
    id: [usize; WIDTH],
    error: Trace,
}
impl Space {
    fn append(&mut self, mut x: Trace, id: usize) {
        let d = self.dim;
        let n = dot(&x, &x);
        if !n.is_normal() {
            return;
        }
        let r = &mut self.r[d];
        for (j, q) in self.q[..d].iter().enumerate() {
            r[j] = dot(&x, q);
            axpy(&mut x, -r[j], q)
        }
        let ss = dot(&x, &x);
        if !(ss > 1e-16 * n) {
            return;
        }
        r[d] = ss.sqrt();
        let k = 1. / r[d];
        let q = x.map(|t| t * k);
        let a = dot(&self.error, &q);
        axpy(&mut self.error, -a, &q);
        self.q[d] = q;
        self.rhs[d] = a;
        self.id[d] = id;
        self.dim += 1
    }
    fn build(data: &Data, t: &Tree) -> Option<Self> {
        let mut a = Self { dim: 0, q: [[0.; ROWS]; WIDTH], r: [[0.; WIDTH]; WIDTH], rhs: [0.; WIDTH], id: [0; WIDTH], error: data.target().try_into().ok()? };
        a.append([1.; ROWS], NODES);
        a.append(data.value(t.len() - 1).try_into().ok()?, NODES);
        if a.dim != 2 {
            return None;
        }
        for (j, g) in t.genes().iter().enumerate() {
            if g.op.is_parameter() {
                let w = data.adjoint(j);
                let v = data.value(j - 1);
                let x = data.value(j);
                let u = from_fn(|i| {
                    w[i] * match g.op {
                        Op::Shift => 1.,
                        Op::Gain | Op::Add => v[i],
                        Op::Power => x[i] * v[i].ln(),
                        _ => unreachable!(),
                    }
                });
                a.append(u, j)
            }
        }
        Some(a)
    }
    // R d = Q^T (y - b z), where z is the proposed extra column.
    fn predict(&self, mut c: Weights, b: f64) -> Weights {
        for (v, t) in c.iter_mut().zip(self.rhs) {
            *v = t - b * (*v)
        }
        for i in (0..self.dim).rev() {
            let r = &self.r[i];
            c[i] /= r[i];
            for j in 0..i {
                c[j] -= c[i] * r[j]
            }
        }
        c
    }
    fn try_tree(&self, p: &Tree, bank: &Bank, d: Delta, den: bool) -> Option<Tree> {
        let gain = d.weights[1];
        if !gain.is_normal() {
            return None;
        }
        let step = d.k / gain;
        let mut changes = [0.; NODES];
        for j in 2..self.dim {
            changes[self.id[j]] = d.weights[j] / gain
        }
        let t = Tree::from_postfix(p.genes().iter().enumerate().map(|(i, g)| (g.op, g.k + changes[i]))).ok()?;
        let u = t.branch(d.at);
        assemble(&t, &u, d, &bank.atom(d.atom).tree, step, den)
    }
    fn search(&self, w: &Trace, product: bool, m: &Tree, bank: &Bank, at: usize, ranked: &mut Ranking<Delta>) {
        let rem = (NODES - m.len() - 1).saturating_sub(2 * usize::from(product));
        if rem == 0 {
            return;
        }
        let room = PARAMS - m.params() - 1;
        // The adjoint w maps each donor to output space. Apply w to
        // the residual and basis once, then stream packed donor panels.
        let mut a = [[0.; ROWS]; WIDTH];
        for (q, b) in self.q[..self.dim].iter().zip(&mut a) {
            *b = from_fn(|i| q[i] * w[i])
        }
        let residual = from_fn::<_, ROWS, _>(|i| self.error[i] * w[i]);
        let sq = w.map(|v| v * v);
        let total = dot(&self.error, &self.error);
        for (start, cols, values) in bank.panels(rem) {
            let mut corr = [0f64; LANES];
            let mut len = [0f64; LANES];
            let mut xx = [[0f64; LANES]; WIDTH];
            for i in 0..ROWS {
                let row = &values[i];
                for k in 0..LANES {
                    corr[k] = residual[i].mul_add(row[k], corr[k]);
                    len[k] = (sq[i] * row[k]).mul_add(row[k], len[k])
                }
            }
            for j in 0..self.dim {
                let x = &mut xx[j];
                for (row, &c) in values.iter().zip(&a[j]) {
                    for k in 0..LANES {
                        x[k] = c.mul_add(row[k], x[k])
                    }
                }
            }
            for (k, col) in cols.iter().enumerate() {
                if col.nodes > rem || col.params > room {
                    continue;
                }
                // Squared norm after removing the fitted directions.
                let left = xx[..self.dim].iter().fold(len[k], |s, q| s - q[k] * q[k]);
                let numerator = corr[k] * corr[k];
                if !(left > 1e-12 * len[k] && numerator > 0.04 * left * total) {
                    continue;
                }
                let b = corr[k] / left;
                let score = ((total - b * corr[k]).max(0.) / total + 1e-14) * (1. + 0.035 * col.nodes as f64);
                ranked.offer(
                    score,
                    || ((product as u64) << 61) + ((at as u64) << 32) + (start + k) as u64,
                    || Delta { product, at, atom: start + k, k: b, weights: self.predict(from_fn(|j| xx[j][k]), b) },
                );
            }
        }
    }
}
fn direction(data: &mut Data, m: &Model, bank: &Bank, pop: &mut Population) {
    let t = &m.tree;

    data.eval(t);
    data.reverse(t);
    let Some(space) = Space::build(data, t) else { return };
    let mut ranked = Ranking::new();
    let mut checked = [[0.; ROWS]; NODES * 2];
    let mut norms = [0.; NODES * 2];
    let mut seen = 0;
    for (at, g) in t.genes().iter().enumerate().rev() {
        if g.op == Op::Shift {
            continue;
        }
        let w: &Trace = data.adjoint(at).try_into().unwrap();
        for product in [false, true] {
            let z = if product { from_fn(|i| w[i] * data.value(at)[i]) } else { *w };
            let n = dot(&z, &z);
            if !n.is_normal() || checked[..seen].iter().zip(&norms).any(|(v, s)| dot(v, &z).powi(2) >= (1. - 1e-10) * n * s) {
                continue;
            }
            norms[seen] = n;
            checked[seen] = z;
            seen += 1;
            space.search(&z, product, t, bank, at, &mut ranked)
        }
    }
    for &delta in ranked.items().iter().take(6) {
        for den in [false, true].into_iter().take(if delta.product { 2 } else { 1 }) {
            let Some(tree) = space.try_tree(t, bank, delta, den) else { continue };
            let mut m = Model::new(tree);
            data.refine(&mut m, 16);
            pop.offer(&m.tree, m.fit);
            if pop.champion.fit.loss < EXACT {
                return;
            }
        }
    }
}
// Run only after preserving the original shortlist. Refinement on the
// complete table is necessary: the small pilot may omit extreme rows.
pub(crate) fn complete(data: &mut Data, pop: &mut Population, bank: &Bank, full: &mut Data) -> Option<Model> {
    if data.rows() != ROWS || pop.champion.fit.loss < EXACT || pop.champion.fit.loss > 0.3 {
        return None;
    }
    let mut seen = HashSet::new();
    let before = pop.champion.fit.loss;
    for pass in 0..16 {
        let prior = [0.0, 0.08, 0.2, 0.38][pass % 4];
        let score = |m: &Model| m.fit.loss.ln() + prior * cost(&m.tree) as f64;
        let winner = pop
            .bins()
            .iter()
            .flat_map(|b| b.items().iter().take(3))
            .filter(|m| m.tree.len() + 2 <= NODES && m.tree.params() < PARAMS && !seen.contains(&species(&m.tree)))
            .min_by(|a, b| score(a).total_cmp(&score(b)))
            .copied();
        let Some(m) = winner else { break };
        seen.insert(species(&m.tree));
        direction(data, &m, bank, pop);
        if pop.champion.fit.loss < EXACT {
            break;
        }
    }
    if pop.champion.fit.loss >= before {
        return None;
    }
    let mut trial = Vec::new();
    for bin in pop.bins() {
        for item in bin.items().iter().take(2) {
            if item.fit.loss >= before {
                continue;
            }
            let fit = full.eval_fit(&item.tree, Sums::Fused);
            if Population::admits(&fit) {
                trial.push(Model { tree: item.tree, fit })
            }
        }
    }
    trial.sort_unstable_by(|a, b| a.rank(0.02).total_cmp(&b.rank(0.02)));
    for mut model in trial.into_iter().take(5) {
        full.refine(&mut model, 25);
        if model.fit.loss < 1e-12 {
            return Some(model);
        }
    }
    None
}
