mod conditional;

use std::collections::HashSet;

use eqfind_evolve::libcxx::Mt19937_64;
use eqfind_evolve::{Data, Model, NODES, Op, PARAMS, Sums, Tree};

use super::{
    Bank, Breeder, Extremes, Island, Lot, PURSUITS, Shared, Slots, TERMS, Table, Ticket, Workspace, lift, neighbourhood, neighbours, peel, pick, project,
    pursuit, spectrum, splice, stamp,
};
use crate::population::{LEVELS, Population, Ranking, species};
use crate::seeds::compact;
use crate::support::{cost, lhs, sum, valid};

const WIDTH: usize = 12;
const PER_LEVEL: usize = 4;
const CROSSOVERS: usize = 24;
const SPLICES: usize = 5;
const PEEL: usize = TERMS * PURSUITS.len();
const ORDER: usize = 3;
const EXACT: f64 = 1e-23;

struct Choices {
    models: Vec<Model>,
    tickets: Vec<Ticket>,
    stamps: Vec<u64>,
    seen: Table<()>,
    tuned: HashSet<u64>,
    levels: Vec<Ranking<usize>>,
    picks: Vec<(f64, usize)>,
    extremes: Option<Extremes>,
}

impl Choices {
    fn new(vars: usize, extremes: Option<Extremes>) -> Self {
        let count = NODES * neighbours(vars) + CROSSOVERS + 2 * SPLICES + PEEL;
        let count = count.max(NODES * 4 * ORDER);
        Self {
            models: vec![Model::default(); count],
            tickets: vec![Ticket::Void; count],
            stamps: vec![0; count],
            seen: Table::new(1 << 14),
            tuned: HashSet::new(),
            levels: vec![Ranking::new(); LEVELS],
            picks: Vec::with_capacity(PER_LEVEL * LEVELS),
            extremes,
        }
    }

    fn slots(&mut self, start: usize, len: usize) -> Slots<'_> {
        let end = start + len;
        self.tickets[start..end].fill(Ticket::Void);
        Slots { models: &mut self.models[start..end], tickets: &mut self.tickets[start..end], stamps: &mut self.stamps[start..end] }
    }

    fn push(&mut self, slot: &mut usize, tree: Tree) {
        if valid(&tree) {
            self.models[*slot].tree = tree;
            self.tickets[*slot] = Ticket::Open(Sums::Fused, 0.0);
            *slot += 1;
        }
    }

    fn promote(&mut self, workspace: &mut Workspace, pop: &mut Population, rng: &mut Mt19937_64, count: usize) {
        let Workspace { data, probe, .. } = workspace;
        for (i, &ticket) in self.tickets[..count].iter().enumerate() {
            match ticket {
                Ticket::Void => continue,
                Ticket::Fitted => (),
                Ticket::Open(_, _) => {
                    let tree = &self.models[i].tree;
                    let key = stamp(tree, 1);
                    if self.seen.find(key).is_some() {
                        continue;
                    }
                    self.seen.insert(key, ());
                    // Only the first PER_LEVEL survive, and offering a new
                    // tree can only tighten their cutoff. Screen on extreme
                    // rows but always rank survivors on the original sample.
                    if let Some(extremes) = &self.extremes
                        && let Some(&cut) = self.levels[cost(tree)].items().get(PER_LEVEL - 1)
                        && extremes.excludes(probe, tree, self.models[cut].fit.loss)
                    {
                        continue;
                    }
                    self.models[i].fit = data.eval_fit(tree, Sums::Fused);
                }
            }
            let m = &self.models[i];
            if Population::admits(&m.fit) {
                self.levels[cost(&m.tree)].offer(m.fit.loss, || species(&m.tree), || i);
            }
        }
        // Rank a proposal by the geometric mean of absolute loss and
        // improvement relative to other programs of the same size. This
        // keeps short edits competitive with long interpolants.
        self.picks.clear();
        for (level, choices) in self.levels.iter_mut().enumerate() {
            let baseline = pop.bin(level).items().first().map_or(1.0, |m| m.fit.loss.sqrt());
            for (j, &i) in choices.items().iter().take(PER_LEVEL).enumerate() {
                let m = &self.models[i];
                pop.offer(&m.tree, m.fit);
                if !self.tuned.contains(&stamp(&m.tree, 2)) {
                    self.picks.push((m.fit.loss * (1.0 + 0.12 * j as f64) / baseline, i));
                }
            }
            *choices = Ranking::new();
        }
        self.picks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for (j, &(_, i)) in self.picks.iter().take(WIDTH).enumerate() {
            let mut m = self.models[i];
            self.tuned.insert(stamp(&m.tree, 2));
            if m.tree.params() > 0 {
                data.refine(&mut m, if j < 4 { 12 } else { 6 });
                pop.offer(&m.tree, m.fit);
            }
            if j < WIDTH / 2 {
                let tree = lift(rng, &m.tree);
                if tree.len() != m.tree.len() {
                    let mut lifted = Model::new(tree);
                    data.refine(&mut lifted, 10);
                    pop.offer(&lifted.tree, lifted.fit);
                }
            }
        }
    }
}

// Release a shift, gain or exponent at its identity. Project its derivative
// off the existing intercept and root first: only orthogonal motion can
// improve a variable-projection fit. Rank by predicted reduction in SSE.
fn release(data: &mut Data, m: &Model, pop: &mut Population) {
    let t = &m.tree;
    if t.params() == PARAMS || t.len() == NODES {
        return;
    }
    data.eval(t);
    data.reverse(t);
    let mut ranked = Ranking::new();
    let n = data.rows() as f64;
    let z = data.value(t.len() - 1);
    let f = m.fit;
    let mean = sum(z) / n;
    let rr = data.target_square() * f.loss;
    let mut offer = |at: usize, op: Op| {
        let u = data.value(at);
        let w = data.adjoint(at);
        let (mut sum, mut ss, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0);
        for (i, &y) in data.target().iter().enumerate() {
            let v = match op {
                Op::Shift => w[i],
                Op::Gain => w[i] * u[i],
                _ => w[i] * u[i] * u[i].ln(),
            };
            sum += v;
            ss += v * v;
            dot += v * y;
            cross += v * (z[i] - mean);
        }
        let sq = ss - sum * sum / n - cross * cross / f.variance;
        let rem = dot - f.gain * cross;
        if !(sq > 1e-10 * ss && rem * rem > 1e-6 * rr * sq) {
            return;
        }
        let gain = f.gain - rem * cross / (f.variance * sq);
        let c = rem / (gain * sq);
        if c.is_finite() {
            let step = if op == Op::Shift { c } else { 1.0 + c };
            ranked.offer(rr - rem * rem / sq, || (at as u64) << 8 | u64::from(op.code()), || (at, op.code(), step));
        }
    };
    for (i, g) in t.genes().iter().enumerate() {
        if g.op != Op::Var {
            let prev = t.genes()[i - 1].op;
            if !matches!(g.op, Op::Shift | Op::Gain | Op::Add | Op::Exp) && prev != Op::Shift {
                offer(i - 1, Op::Shift);
            }
            if matches!(g.op, Op::Exp | Op::Sin | Op::Cos | Op::Tanh) && prev != Op::Gain {
                offer(i - 1, Op::Gain);
            }
            if matches!(g.op, Op::Mul | Op::Div) {
                offer(lhs(t, i), Op::Shift);
            }
        }
        if !matches!(g.op, Op::Power | Op::Gain) && data.value(i).iter().all(|&x| x > 0.0) {
            offer(i, Op::Power);
        }
    }
    for &(at, code, step) in ranked.items().iter().take(3) {
        let op = Op::from_code(code).expect("ranked operator");
        let mut candidate = Model::new(t.replace(at, &t.branch(at).unary(op, step)));
        data.refine(&mut candidate, 14);
        pop.offer(&candidate.tree, candidate.fit);
    }
}

// Backsolve for each child with its sibling fixed. The inverse of a periodic
// op stays on the branch containing the current argument. An invalid goal
// only invalidates that projection, not the rest of the tree.
fn invert(data: &Data, t: &Tree, pos: usize, latent: &mut [f64]) {
    let g = t.genes()[pos];
    if g.op == Op::Var {
        return;
    }
    let n = data.rows();
    let (before, tail) = latent.split_at_mut(pos * n);
    let desired = &tail[..n];
    let (before, b) = before.split_at_mut((pos - 1) * n);
    let v = data.value(pos - 1);
    if g.op.is_binary() {
        let left = lhs(t, pos);
        let u = data.value(left);
        let a = &mut before[left * n..][..n];
        for (i, &y) in desired.iter().enumerate() {
            (a[i], b[i]) = match g.op {
                Op::Add => (y - g.k * v[i], (y - u[i]) / g.k),
                Op::Mul => (y / v[i], y / u[i]),
                _ => (y * v[i], u[i] / y),
            };
        }
    } else {
        let z = data.value(pos);
        for (i, &y) in desired.iter().enumerate() {
            b[i] = match g.op {
                Op::Gain => y / g.k,
                Op::Shift => y - g.k,
                Op::Inv => 1.0 / y,
                Op::Root => y * y,
                Op::Square => y.max(0.0).sqrt().copysign(v[i]),
                Op::Cube => y.cbrt(),
                Op::Abs => y.copysign(v[i]),
                Op::Log => y.exp(),
                Op::Exp => y.ln(),
                Op::Tanh => y.atanh(),
                Op::Power => y.powf(1.0 / g.k),
                Op::Sin => v[i] + (y.clamp(-1.0, 1.0).asin() - z[i].asin()) * v[i].cos().signum(),
                Op::Cos => v[i] + (y.clamp(-1.0, 1.0).acos() - z[i].acos()) * v[i].sin().signum(),
                _ => unreachable!(),
            };
        }
    }
}

fn repair(data: &mut Data, m: &Model, bank: &Bank, pool: &mut Choices, scratch: &mut [f64]) -> usize {
    let t = &m.tree;
    let root = t.len() - 1;
    let n = data.rows();
    data.eval(t);
    let (latent, work) = scratch.split_at_mut(n * t.len());
    for (r, &y) in latent[root * n..].iter_mut().zip(data.target()) {
        *r = (y - m.fit.bias) / m.fit.gain;
    }
    let mut count = 0;
    for (pos, g) in t.genes().iter().enumerate().rev() {
        invert(data, t, pos, latent);
        if pos == root || matches!(g.op, Op::Shift | Op::Gain) {
            continue;
        }
        let goal = &latent[n * pos..][..n];
        let original = t.branch(pos);
        for residual in [false, true] {
            if residual {
                if t.len() + 2 > NODES || t.params() == PARAMS {
                    continue;
                }
                for ((w, &z), &u) in work.iter_mut().zip(goal).zip(data.value(pos)) {
                    *w = z - u;
                }
            } else {
                work[..n].copy_from_slice(goal);
            }
            project::<ORDER>(bank, work, 2, |size, basis, coeff, shift, _, _| {
                let mut a = bank.atom(basis[0]).tree;
                for j in 1..size {
                    a = a.binary(&bank.atom(basis[j]).tree, Op::Add, coeff[j] / coeff[0]);
                }
                let sub = if residual { original.binary(&a, Op::Add, coeff[0]) } else { a.unary(Op::Gain, coeff[0]) };
                for branch in [sub, sub.unary(Op::Shift, shift)] {
                    let merged = t.replace(pos, &branch);
                    if !merged.is_empty()
                        && let Some(tree) = compact(&merged)
                    {
                        pool.push(&mut count, tree);
                    }
                }
                true
            });
        }
    }
    count
}

// Expand each distinct topology/sign pattern once. Cycling the slope of the
// log-loss/size tradeoff visits different regions of the Pareto frontier.
fn next(pop: &Population, expanded: &mut HashSet<u64>, pressure: f64, rank_penalty: f64) -> Option<Model> {
    let price: [f64; LEVELS + PARAMS] = std::array::from_fn(|i| (i as f64 * pressure).exp());
    let mut leader = None;
    let mut best = f64::INFINITY;
    for (level, bin) in pop.bins().iter().enumerate() {
        for (j, m) in bin.items().iter().enumerate() {
            let score = m.fit.loss * (1.0 + rank_penalty * j as f64) * price[level + m.tree.params()];
            if score < best && !expanded.contains(&species(&m.tree)) {
                leader = Some(*m);
                best = score;
            }
        }
    }
    if let Some(m) = leader {
        expanded.insert(species(&m.tree));
    }
    leader
}

impl Island<'_, '_> {
    pub(crate) fn sprint(mut self, imported: &[Tree]) -> (Population, Bank) {
        self.library(imported, |_| true);
        let Self { workspaces, offset, scale, rng, vars, mut bank, mut pop, .. } = self;
        if pop.occupied().is_empty() || vars.is_empty() || pop.champion.fit.loss < EXACT {
            return (pop, bank);
        }
        let mut ws = workspaces.take();
        spectrum::seed(&mut ws.data, &bank, &mut pop);
        if pop.champion.fit.loss < EXACT {
            return (pop, bank);
        }
        bank.prepare_unit(workspaces.target());
        bank.prepare_projections();
        let mut pool = Choices::new(vars.len(), Extremes::new(workspaces));
        for (op, slots) in PURSUITS.into_iter().zip(pool.slots(0, PEEL).chunks(TERMS)) {
            pursuit(&bank, &mut ws, None, workspaces.target(), op, Lot::new(slots));
        }
        pool.promote(&mut ws, &mut pop, rng, PEEL);

        let mut expanded = HashSet::new();
        let mut residual = vec![0.0; workspaces.rows()];
        for pass in 0..72 {
            // A new population on a weak direction need not keep breeding
            // if it still explains less than half the variance after the
            // first pressure cycles. Preserve the final full-table contest.
            if pop.champion.fit.loss < EXACT || (pass == 12 && imported.is_empty() && pop.champion.fit.loss > 0.5) {
                return (pop, bank);
            }
            let pressure = 0.215 * [0.4, 2.8, 1.0, 1.6, 0.05][pass % 5];
            let Some(m) = next(&pop, &mut expanded, pressure, 0.1) else { break };
            release(&mut ws.data, &m, &mut pop);
            let mut count = neighbourhood(&m.tree, &vars, &mut pool.models, &mut pool.tickets);
            let shared = Shared { workspaces, pop: &pop, bank: &bank, vars: &vars, offset, scale, extremes: None, known: None };
            let mut breeder = Breeder::new(rng, shared);
            for _ in 0..CROSSOVERS {
                let parent = breeder.parent();
                let mut tree = Tree::new();
                breeder.mutation(parent).build(&pop, &bank, &vars, &mut tree);
                pool.push(&mut count, tree);
            }
            drop(breeder);
            let root = m.tree.len() - 1;
            for i in 0..SPLICES.min(m.tree.len() * 3 - 1) {
                let (at, mode) = if i < 2 { (root, i + 1) } else { (pick(rng, root), pick(rng, 3)) };
                splice(&bank, &mut ws, &m, at, mode, Lot::new(pool.slots(count, 2)));
                count += 2;
            }
            peel(shared, m, pass % 3 == 1, &mut residual, pool.slots(count, PEEL));
            pool.promote(&mut ws, &mut pop, rng, count + PEEL);
        }

        // Local inverse targets can distinguish almost collinear atoms. At
        // this stage, let accuracy rather than the bank's size penalty choose.
        for (c, atom) in bank.columns.iter_mut().zip(&bank.atoms) {
            c.denominator = atom.ss;
        }
        expanded.clear();
        residual.resize((NODES + 1 + ORDER) * workspaces.rows(), 0.0);
        for pass in 0..20 {
            if pop.champion.fit.loss < EXACT {
                break;
            }
            let pressure = [0.06, 0.18, 0.02, 0.10][pass % 4];
            let Some(m) = next(&pop, &mut expanded, pressure, 0.0) else { break };
            let count = repair(&mut ws.data, &m, &bank, &mut pool, &mut residual);
            pool.promote(&mut ws, &mut pop, rng, count);
        }

        if let Some(model) = conditional::solve(&pop, &mut ws.data, &vars) {
            pop.offer(&model.tree, model.fit);
        }
        (pop, bank)
    }
}
