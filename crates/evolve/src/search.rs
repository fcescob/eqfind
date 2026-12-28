use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

use rustc_hash::FxHashMap;

use crate::contract::{Mirror, Products, Sample, Workspace, contract, mixed};
use crate::data::{Data, Feature, Fit, Model, Sums, inner_product, sin_cos, unary};
use crate::libcxx::{self, Mt19937_64};
use crate::refine::{Job, LANES, fit_lanes, refine_jobs};
use crate::tree::{NODES, Op, PARAMS, Tree};

fn select(pool: &[Model], count: usize) -> Vec<Model> {
    if pool.iter().any(|model| model.fit.loss.is_nan()) {
        return select_sorted(pool, count);
    }
    let mut best: Vec<Model> = Vec::new();
    let k = pool.len().min(count * 10);
    let mut keys = Vec::with_capacity(pool.len());
    for (penalty, limit) in [(0.003, count / 2), (0.08, 3 * count / 4), (0.02, count)] {
        keys.extend(pool.iter().enumerate().map(|(index, model)| Reverse((model.rank(penalty).to_bits(), index))));
        let mut heap = BinaryHeap::from(keys);
        for _ in 0..k {
            if best.len() >= limit {
                break;
            }
            let Some(Reverse((_, index))) = heap.pop() else {
                break;
            };
            choose(&mut best, &pool[index]);
        }
        keys = heap.into_vec();
        keys.clear();
    }
    best
}

fn select_sorted(pool: &[Model], count: usize) -> Vec<Model> {
    let mut best: Vec<Model> = Vec::new();
    let mut order: Vec<usize> = (0..pool.len()).collect();
    let mut ranks = vec![0.0; pool.len()];
    let k = order.len().min(count * 10);
    for (penalty, limit) in [(0.003, count / 2), (0.08, 3 * count / 4), (0.02, count)] {
        for (rank, model) in ranks.iter_mut().zip(pool) {
            *rank = model.rank(penalty);
        }
        libcxx::partial_sort_scalar_by(&mut order, k, |&a, &b| {
            let (x, y) = (ranks[a], ranks[b]);
            if x == y { a < b } else { x < y }
        });
        for &index in &order[..k] {
            if best.len() >= limit {
                break;
            }
            choose(&mut best, &pool[index]);
        }
    }
    best
}

fn choose(best: &mut Vec<Model>, a: &Model) {
    let duplicate = best.iter().any(|b| (a.fit.loss - b.fit.loss).abs() < 1e-8f64.mul_add(a.fit.loss, 1e-26) && a.tree.params() == b.tree.params());
    if !duplicate {
        best.push(*a);
    }
}

pub(crate) struct Pool {
    models: Vec<Model>,
    pub(crate) cutoff: f64,
    ranked: Vec<(f64, u32)>,
    kept: Vec<Model>,
}

impl Pool {
    const CAPACITY: usize = 4096;
    const KEPT: usize = 1024;

    fn new() -> Self {
        Self { models: Vec::new(), cutoff: 2.0, ranked: Vec::new(), kept: Vec::new() }
    }

    fn clear(&mut self) {
        self.models.clear();
        self.cutoff = 2.0;
    }

    fn score(&mut self, t: &Tree, loss: f64) {
        self.score_lazily(t.len(), t.params(), loss, || *t);
    }

    pub(crate) fn score_lazily(&mut self, len: usize, params: usize, loss: f64, build: impl FnOnce() -> Tree) {
        if len == 0 || params > PARAMS || !(0.0..=1.0).contains(&loss) {
            return;
        }
        if loss * 0.02f64.mul_add(len as f64 + 1.5 * params as f64, 1.0) >= self.cutoff {
            return;
        }
        let tree = build();
        debug_assert!(tree.len() == len && tree.params() == params);
        self.models.push(Model { tree, fit: Fit::with_loss(loss) });
        if self.models.len() == Self::CAPACITY {
            self.ranked.clear();
            let ranks = self.models.iter().map(|model| model.rank(0.02));
            self.ranked.extend(ranks.zip(0..));
            libcxx::nth_element_by(&mut self.ranked, Self::KEPT, |a, b| a.0 < b.0);
            self.cutoff = self.ranked[Self::KEPT].0;
            self.kept.clear();
            let kept = self.ranked[..Self::KEPT].iter();
            self.kept.extend(kept.map(|&(_, index)| self.models[index as usize]));
            std::mem::swap(&mut self.models, &mut self.kept);
        }
    }
}

const ATOM_OPS: [Op; 10] = [Op::Square, Op::Cube, Op::Inv, Op::Root, Op::Log, Op::Exp, Op::Sin, Op::Cos, Op::Tanh, Op::Abs];
const PAIR_OPS: [Op; 9] = [Op::Inv, Op::Square, Op::Abs, Op::Exp, Op::Sin, Op::Cos, Op::Tanh, Op::Log, Op::Root];
const INNER_OPS: [Op; 7] = [Op::Sin, Op::Cos, Op::Root, Op::Log, Op::Exp, Op::Inv, Op::Square];
const ROOT_SWAPS: [Op; 10] = [Op::Inv, Op::Root, Op::Square, Op::Exp, Op::Sin, Op::Cos, Op::Tanh, Op::Log, Op::Abs, Op::Cube];
const WRAPS: [Op; 14] =
    [Op::Shift, Op::Shift, Op::Gain, Op::Root, Op::Sin, Op::Cos, Op::Exp, Op::Log, Op::Inv, Op::Power, Op::Square, Op::Abs, Op::Cube, Op::Tanh];
const BINARY_OPS: [Op; 3] = [Op::Add, Op::Mul, Op::Div];

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    len: u8,
    ops: [u8; NODES],
    bits: [u64; NODES],
}

impl Key {
    fn of(tree: &Tree) -> Self {
        let mut key = Key { len: tree.len() as u8, ops: [0; NODES], bits: [0; NODES] };
        for (j, gene) in tree.genes().iter().enumerate() {
            key.ops[j] = gene.op.code();
            key.bits[j] = gene.k.to_bits();
        }
        key
    }
}

struct Round<'s> {
    refined: &'s mut FxHashMap<Key, Model>,
    positive: &'s [bool],
    slots: Vec<[Option<Model>; 3]>,
}

type Refine = Job<(usize, usize, Key)>;

impl Round<'_> {
    fn submit(&mut self, queue: &mut VecDeque<Refine>, slot: usize, kind: usize, tree: Tree) {
        let key = Key::of(&tree);
        match self.refined.get(&key) {
            Some(&model) => self.settle(queue, slot, kind, model),
            None => queue.push_back(Job { tag: (slot, kind, key), model: Model::new(tree), iterations: 14, gate: None }),
        }
    }

    fn settle(&mut self, queue: &mut VecDeque<Refine>, slot: usize, kind: usize, model: Model) {
        self.slots[slot][kind] = Some(model);
        if kind != 0 || model.fit.loss < 1e-24 {
            return;
        }
        for powers in [false, true] {
            let lifted = lift(self.positive, &model.tree, powers);
            if lifted.params() != model.tree.params() {
                self.submit(queue, slot, 1 + usize::from(powers), lifted);
            }
        }
    }
}

fn lift(positive: &[bool], t: &Tree, powers: bool) -> Tree {
    let mut a = Tree::new();
    let mut extra = PARAMS.saturating_sub(t.params()).min(NODES - t.len());
    let genes = t.genes();
    for (i, gene) in genes.iter().enumerate() {
        if powers {
            a.put(gene.op, gene.k);
            if extra != 0 && gene.op == Op::Var && genes.get(i + 1).is_none_or(|next| next.op != Op::Power) && positive[gene.k as usize] {
                a.put(Op::Power, 1.0);
                extra -= 1;
            }
            continue;
        }
        let previous = if i == 0 { Op::Var } else { genes[i - 1].op };
        if matches!(gene.op, Op::Sin | Op::Cos | Op::Exp | Op::Tanh) {
            if extra != 0 && previous != Op::Gain {
                a.put(Op::Gain, 1.0);
                extra -= 1;
            }
            if extra != 0 && previous != Op::Shift && gene.op != Op::Exp {
                a.put(Op::Shift, 0.0);
                extra -= 1;
            }
        } else if extra != 0 && previous != Op::Shift && matches!(gene.op, Op::Inv | Op::Div | Op::Root | Op::Log) {
            a.put(Op::Shift, 0.0);
            extra -= 1;
        }
        a.put(gene.op, gene.k);
    }
    a
}

#[derive(Default)]
struct Staged {
    trees: [Tree; LANES],
    columns: Vec<f64>,
    len: usize,
}

pub(crate) struct Search<'a> {
    data: Data<'a>,
    rng: Mt19937_64,
    vars: Vec<Tree>,
    bank: Vec<Feature>,
    pool: Pool,
    variable_bits: Vec<u32>,
    niches: BTreeMap<u32, Model>,
    positive: Vec<bool>,
    mirror: Mirror,
    work: Workspace,
    staged: Staged,
    spare: Vec<Data<'a>>,
    refined: FxHashMap<Key, Model>,
}

impl<'a> Search<'a> {
    pub(crate) fn new(data: Data<'a>, rng: Mt19937_64, vars: Vec<Tree>) -> Self {
        let spare = (1..LANES).map(|_| Data::new(data.target(), data.columns())).collect();
        let positive = data.columns().iter().map(|column| libcxx::min_element_by(column, |a, b| a < b).is_some_and(|i| column[i] > 0.0)).collect();
        Self {
            data,
            rng,
            vars,
            bank: Vec::new(),
            pool: Pool::new(),
            variable_bits: Vec::new(),
            niches: BTreeMap::new(),
            positive,
            mirror: Mirror::default(),
            work: Workspace::default(),
            staged: Staged::default(),
            spare,
            refined: FxHashMap::default(),
        }
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.rng.next_u64() % n as u64) as usize
    }

    fn offer(&mut self, t: &Tree) -> f64 {
        if t.is_empty() || t.params() > PARAMS {
            return 2.0;
        }
        let loss = self.data.eval_fit(t, Sums::Blocked).loss;
        self.record(t, loss);
        loss
    }

    fn record(&mut self, t: &Tree, loss: f64) {
        self.pool.score(t, loss);
        if !self.variable_bits.is_empty() && loss < 1.0 && t.len() > 2 {
            let genes = t.genes();
            let mask = genes.iter().filter(|gene| gene.op == Op::Var).fold(0, |mask, gene| mask | self.variable_bits[gene.k as usize]);
            let class = 2 * mask + u32::from(t.len() > 4);
            let key = class * (Op::Div as u32 + 1) + genes[genes.len() - 1].op as u32;
            let candidate = Model { tree: *t, fit: Fit::with_loss(loss) };
            let niche = self.niches.entry(key).or_default();
            if candidate.rank(0.01) < niche.rank(0.01) {
                *niche = candidate;
            }
        }
    }

    fn stage(&mut self, tree: Tree, at: usize, emit: impl FnOnce(&mut [f64], &[f64])) {
        let m = self.data.rows();
        let staged = &mut self.staged;
        emit(&mut staged.columns[staged.len * m..][..m], self.data.value(at));
        staged.trees[staged.len] = tree;
        staged.len += 1;
        if staged.len == LANES {
            self.settle();
        }
    }

    fn offer_inner(&mut self, t: &Tree, all: bool) {
        debug_assert!(!t.is_empty() && t.params() < PARAMS && t.len() + 2 <= NODES);
        self.data.eval(t);
        let at = t.len() - 1;
        let negative = self.data.value(at).iter().any(|&v| v < 0.0);
        if all {
            self.stage(*t, at, <[f64]>::copy_from_slice);
        }
        let ops = if all { &INNER_OPS[..] } else { &INNER_OPS[..6] };
        for &op in ops {
            if negative && matches!(op, Op::Root | Op::Log) {
                continue;
            }
            self.stage(t.unary(op, 1.0), at, |z, v| unary(z, v, op, 1.0));
        }
        if all {
            let tree = t.unary(Op::Gain, -1.0).unary(Op::Exp, 1.0);
            self.stage(tree, at, |z, v| {
                for (out, &x) in z.iter_mut().zip(v) {
                    *out = (-x).exp();
                }
            });
        }
    }

    fn settle(&mut self) {
        let m = self.data.rows();
        let count = std::mem::take(&mut self.staged.len);
        let column = |k: usize| &self.staged.columns[k * m..][..m];
        let mut losses = [2.0; LANES];
        if count == LANES {
            let (y, yy) = (self.data.target(), self.data.target_square());
            let columns = [column(0), column(1), column(2), column(3)];
            losses = fit_lanes(y, yy, columns, [Sums::Blocked; LANES]).map(|fit| fit.loss);
        } else {
            for (k, loss) in losses.iter_mut().enumerate().take(count) {
                *loss = self.data.fit(column(k), Sums::Blocked).loss;
            }
        }
        for (k, loss) in losses.into_iter().enumerate().take(count) {
            let tree = self.staged.trees[k];
            self.record(&tree, loss);
        }
    }

    fn store(&mut self, t: &Tree, sums: Sums) {
        if t.is_empty() {
            return;
        }
        let fit = self.data.eval_fit(t, sums);
        if !(fit.loss <= 1.0) {
            return;
        }
        let z = self.data.value(t.len() - 1);
        if self.bank.iter().any(|b| b.values == z) {
            return;
        }
        self.bank.push(self.data.capture(t, &fit, sums));
    }

    fn spectrum(&mut self, t: &Tree, signal: &[f64]) {
        let Some(f) = self.data.feature(t, Sums::Blocked) else {
            return;
        };
        let n = self.data.rows() as f64;
        let step = 0.35 * (n / f.ss).sqrt();
        let (mut best, mut rate, mut phase) = (0.0, 0.0, 0.0);
        for j in 1..=(if t.len() == 1 { 96 } else { 36 }) {
            let frequency = f64::from(j) * step;
            let (mut s, mut c, mut ss, mut cc, mut sc, mut sy, mut cy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for (&x, &y) in f.values.iter().zip(signal) {
                let (u, v) = sin_cos(frequency * x);
                s += u;
                c += v;
                ss = u.mul_add(u, ss);
                cc = v.mul_add(v, cc);
                sc = u.mul_add(v, sc);
                sy = u.mul_add(y, sy);
                cy = v.mul_add(y, cy);
            }
            ss -= s * s / n;
            cc -= c * c / n;
            sc -= s * c / n;
            let det = ss.mul_add(cc, -(sc * sc));
            if !(det > 1e-10 * ss * cc) {
                continue;
            }
            let a = sy.mul_add(cc, -(cy * sc));
            let b = cy.mul_add(ss, -(sy * sc));
            let explained = a.mul_add(sy, b * cy) / det;
            if explained > best {
                best = explained;
                rate = frequency;
                phase = if a < 0.0 { (-b).atan2(-a) } else { b.atan2(a) };
            }
        }
        if rate != 0.0 {
            let tree = t.unary(Op::Gain, rate).unary(Op::Shift, phase).unary(Op::Sin, 1.0);
            if tree.is_empty() {
                return;
            }
            let mut model = Model::new(tree);
            self.data.refine(&mut model, 10);
            self.offer(&model.tree);
            self.store(&model.tree, Sums::Blocked);
        }
    }

    fn offer_store(&mut self, t: &Tree, sums: Sums) {
        self.offer(t);
        self.store(t, sums);
    }

    pub(crate) fn atoms(&mut self, imported: &[Tree]) {
        let y = self.data.target();
        let rows = self.data.rows() as f64;
        self.variable_bits = vec![0; self.data.columns().len()];
        for (j, var) in self.vars.iter().enumerate() {
            self.variable_bits[var.genes()[0].k as usize] = 1 << j;
        }
        for t in imported {
            self.offer_store(t, Sums::Blocked);
        }
        for i in 0..self.vars.len() {
            let a = self.vars[i];
            self.store(&a, Sums::Blocked);
            self.offer(&a);
            self.spectrum(&a, y);
            for op in ATOM_OPS {
                self.offer_store(&a.unary(op, 1.0), Sums::Fused);
            }
            for k in [-2.0, -1.0, -0.5, 0.5, 2.0] {
                let scaled = a.unary(Op::Gain, k);
                for op in [Op::Sin, Op::Cos, Op::Exp] {
                    if k < 0.0 && op != Op::Exp {
                        continue;
                    }
                    self.offer_store(&scaled.unary(op, 1.0), Sums::Fused);
                }
                self.offer_store(&a.unary(Op::Shift, k).unary(Op::Inv, 1.0), Sums::Fused);
            }
            self.store(&a.unary(Op::Power, 1.5), Sums::Blocked);
            self.offer(&a.unary(Op::Square, 1.0).unary(Op::Inv, 1.0));
        }
        let mut residual = vec![0.0; y.len()];
        for i in 0..self.vars.len() {
            let a = self.vars[i];
            let mut dominant = None;
            let mut explained = 0.25 * self.data.target_square();
            for (index, b) in self.bank.iter().enumerate() {
                let genes = b.tree.genes();
                if genes.len() > 3 || genes[0].k == a.genes()[0].k || genes[genes.len() - 1].op.is_binary() {
                    continue;
                }
                if b.dot * b.dot > explained * b.ss {
                    dominant = Some(index);
                    explained = b.dot * b.dot / b.ss;
                }
            }
            if let Some(index) = dominant {
                let b = &self.bank[index];
                for ((r, &y), &v) in residual.iter_mut().zip(y).zip(&b.values) {
                    *r = y - (v - b.mean) * b.dot / b.ss;
                }
                self.spectrum(&a, &residual);
            }
        }
        let mut pairwise = Vec::new();
        for i in 0..self.vars.len() {
            for j in 0..i {
                let (a, b) = (self.vars[i], self.vars[j]);
                let (aa, bb) = (a.unary(Op::Square, 1.0), b.unary(Op::Square, 1.0));
                for t in [
                    a.binary(&b, Op::Mul, 1.0),
                    a.binary(&b, Op::Div, 1.0),
                    b.binary(&a, Op::Div, 1.0),
                    a.binary(&b, Op::Add, 1.0),
                    a.binary(&b, Op::Add, -1.0),
                    aa.binary(&bb, Op::Add, 1.0),
                    aa.binary(&bb, Op::Add, -1.0),
                ] {
                    self.offer_store(&t, Sums::Fused);
                    if t.len() == 3 {
                        self.spectrum(&t, y);
                    }
                    for op in PAIR_OPS {
                        let component = t.unary(op, 1.0);
                        let loss = self.offer(&component);
                        if loss <= 1.0 && matches!(op, Op::Exp | Op::Sin | Op::Cos | Op::Log | Op::Root) {
                            pairwise.push(Model { tree: component, fit: Fit::with_loss(loss) });
                        }
                    }
                    let negative = t.unary(Op::Gain, -1.0).unary(Op::Exp, 1.0);
                    let loss = self.offer(&negative);
                    if loss <= 1.0 {
                        pairwise.push(Model { tree: negative, fit: Fit::with_loss(loss) });
                    }
                    for op in [Op::Sin, Op::Cos] {
                        self.offer(&t.unary(Op::Gain, 2.0).unary(op, 1.0));
                    }
                }
            }
        }
        let simple = select(&self.pool.models, 12);
        let initial = self.bank.len();
        self.staged.columns.resize(LANES * y.len(), 0.0);
        for i in 0..self.vars.len() {
            let a = self.vars[i];
            let column = self.data.feature(&a, Sums::Blocked);
            for j in 0..initial {
                let other = &self.bank[j];
                let b = other.tree;
                if b.len() > 3 || (b.len() == 1 && a.genes()[0].k == b.genes()[0].k) {
                    continue;
                }
                if let Some(column) = &column {
                    let dot = inner_product(&column.values, &other.values, 8);
                    let cross = (-(rows * column.mean)).mul_add(other.mean, dot);
                    let u = column.dot.mul_add(other.ss, -(other.dot * cross));
                    let v = other.dot.mul_add(column.ss, -(column.dot * cross));
                    if u != 0.0 && (v / u).is_finite() {
                        let t = a.binary(&b, Op::Add, v / u);
                        self.offer_inner(&t, false);
                    }
                }
                for t in [a.binary(&b, Op::Add, 1.0), a.binary(&b, Op::Add, -1.0), a.binary(&b, Op::Mul, 1.0)] {
                    self.offer_inner(&t, true);
                }
            }
        }
        self.settle();
        self.variable_bits.clear();
        let branches: Vec<Model> = std::mem::take(&mut self.niches).into_values().collect();
        for model in select(&pairwise, 224) {
            self.store(&model.tree, Sums::Blocked);
        }
        for model in select(&branches, 200) {
            self.store(&model.tree, Sums::Blocked);
        }
        let leaders = select(&self.pool.models, 36);
        for model in &leaders {
            self.store(&model.tree, Sums::Blocked);
        }
        let sample = Sample { y, yy: self.data.target_square() };
        self.mirror.rebuild(&self.bank, &sample);
        for (i, a) in self.bank.iter().enumerate() {
            let rational = |j: usize| a.tree.len() + self.bank[j].tree.len() <= 10;
            let (pool, work) = (&mut self.pool, &mut self.work);
            let banked = (&self.bank[..], &self.mirror);
            contract(pool, work, &sample, a, banked, 0..i, rational);
        }
        let pairs = select(&self.pool.models, 160);
        self.pool.clear();
        let mut variables = Vec::with_capacity(self.vars.len());
        for x in &self.vars {
            let column = &self.data.columns()[x.genes()[0].k as usize][..y.len()];
            let mut xg = Products::default();
            xg.rebuild(&self.mirror, column, y);
            variables.push((x, column, xg));
        }
        let mut fg = Products::default();
        for model in simple.iter().chain(leaders.iter().take(12)) {
            let Some(f) = self.data.feature(&model.tree, Sums::Blocked) else {
                continue;
            };
            if f.tree.len() + 4 > NODES || f.tree.params() >= PARAMS {
                continue;
            }
            fg.rebuild(&self.mirror, &f.values, y);
            for &(x, column, ref xg) in &variables {
                let product = f.tree.binary(x, Op::Mul, 1.0);
                let Some(fx) = self.data.feature(&product, Sums::Blocked) else {
                    continue;
                };
                let (pool, work) = (&mut self.pool, &mut self.work);
                mixed(pool, work, &sample, (&f, &fx, &fg), (x, column, xg), &self.bank, &self.mirror);
            }
        }
        self.pool.models = select(&self.pool.models, 72);
        self.pool.models.extend(pairs);
    }

    fn graft(&mut self, parent: &Model, at: usize) {
        let t = &parent.tree;
        self.data.eval(t);
        self.data.reverse(t);
        let z = self.data.value(t.len() - 1);
        let w = self.data.adjoint(at);
        let y = self.data.target();
        let rows = self.data.rows() as f64;
        let Fit { gain, bias, variance, .. } = parent.fit;
        let mean = -bias / gain;
        let (mut best, mut k) = (0.0, 0.0);
        let mut winner = None;
        for a in &self.bank {
            if a.tree.len() + t.len() >= NODES || a.tree.params() + t.params() >= PARAMS {
                continue;
            }
            let (mut total, mut ss, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0);
            for (((&w, &v), &y), &z) in w.iter().zip(&a.values).zip(y).zip(z) {
                let dir = w * v;
                total += dir;
                ss = dir.mul_add(dir, ss);
                dot = dir.mul_add(y, dot);
                cross = dir.mul_add(z - mean, cross);
            }
            ss -= total * total / rows + cross * cross / variance;
            dot = (-cross).mul_add(gain, dot);
            if !(ss > 0.0 && dot * dot > best * ss) {
                continue;
            }
            let u = dot / ss;
            let v = gain - u * cross / variance;
            if v != 0.0 && (u / v).is_finite() {
                k = u / v;
                best = dot * u;
                winner = Some(&a.tree);
            }
        }
        if let Some(atom) = winner {
            let grafted = t.replace(at, &t.branch(at).binary(atom, Op::Add, k));
            self.offer(&grafted);
        }
    }

    fn sign(&mut self) -> f64 {
        if self.pick(2) != 0 { 1.0 } else { -1.0 }
    }

    fn mutate(&mut self, t: &Tree, parents: &[Model]) -> Tree {
        let at = self.pick(t.len());
        let mut a = t.branch(at);
        if self.pick(4) == 0 && a.len() > 1 {
            let last = a.len() - 1;
            let root = a.genes()[last];
            if self.pick(3) == 0 {
                a = a.branch(last - 1);
            } else if root.op.is_parameter() && self.pick(2) != 0 {
                let step = (self.pick(201) as f64 - 100.0) * 0.01;
                *a.constant_mut(last) = step.mul_add(1.0 + root.k.abs(), root.k);
            } else {
                let op = if root.op.is_binary() { BINARY_OPS[self.pick(3)] } else { ROOT_SWAPS[self.pick(10)] };
                a.pop();
                let k = self.sign();
                a.put(op, k);
            }
        } else if self.pick(3) == 0 {
            let op = WRAPS[self.pick(14)];
            let k = self.sign();
            if matches!(op, Op::Exp | Op::Sin | Op::Cos | Op::Tanh) && self.pick(2) != 0 {
                a = a.unary(Op::Gain, k);
            }
            a = a.unary(op, if op == Op::Power { 1.5 } else { k });
        } else {
            let which = self.pick(5);
            let b = if which < 2 {
                let index = self.pick(self.vars.len());
                self.vars[index]
            } else if which == 2 {
                if self.bank.is_empty() {
                    Tree::new()
                } else {
                    let index = self.pick(self.bank.len());
                    self.bank[index].tree
                }
            } else {
                let other = &parents[self.pick(parents.len())].tree;
                other.branch(self.pick(other.len()))
            };
            a = match self.pick(7) {
                0 | 1 => b,
                2 => a.binary(&b, Op::Div, 1.0),
                3 => b.binary(&a, Op::Div, 1.0),
                4 => a.binary(&b, Op::Mul, 1.0),
                _ => {
                    let k = self.sign();
                    a.binary(&b, Op::Add, k)
                }
            };
        }
        t.replace(at, &a)
    }

    fn refine(&mut self, finalists: &[Model], parents: &mut Vec<Model>) {
        let mut round = Round { refined: &mut self.refined, positive: &self.positive, slots: vec![[None; 3]; finalists.len()] };
        let mut queue = VecDeque::new();
        for (slot, model) in finalists.iter().enumerate() {
            round.submit(&mut queue, slot, 0, model.tree);
        }
        let mut lanes: Vec<&mut Data> = std::iter::once(&mut self.data).chain(&mut self.spare).collect();
        refine_jobs(&mut lanes, &mut queue, |(slot, kind, key), outcome, queue| {
            if let Some(model) = outcome {
                round.refined.insert(key, model);
                round.settle(queue, slot, kind, model);
            }
        });
        let fitted = round.slots.into_iter().flatten().flatten();
        parents.extend(fitted.filter(|model| model.fit.loss < 1.0));
    }

    pub(crate) fn breed(&mut self) -> Vec<Model> {
        let mut parents: Vec<Model> = Vec::new();
        for round in 0..18 {
            let finalists = if round == 0 { std::mem::take(&mut self.pool.models) } else { select(&self.pool.models, 64) };
            self.pool.clear();
            self.refine(&finalists, &mut parents);
            parents = select(&parents, 32);
            if parents.first().is_none_or(|best| best.fit.loss < 1e-24) || round == 17 {
                break;
            }
            for j in 0..12 {
                let model = if j < 5 && j < parents.len() { parents[j] } else { parents[self.pick(parents.len())] };
                if let Some(a) = self.data.feature(&model.tree, Sums::Fused) {
                    let sample = Sample { y: self.data.target(), yy: self.data.target_square() };
                    let (pool, work) = (&mut self.pool, &mut self.work);
                    let banked = (&self.bank[..], &self.mirror);
                    contract(pool, work, &sample, &a, banked, 0..self.bank.len(), |_| j < 4);
                }
                if model.tree.len() > 1 {
                    let at = self.pick(model.tree.len() - 1);
                    self.graft(&model, at);
                }
                for i in 0..self.vars.len() {
                    let b = self.vars[i];
                    self.offer(&model.tree.binary(&b, Op::Div, 1.0));
                    self.offer(&b.binary(&model.tree, Op::Div, 1.0));
                }
            }
            for _ in 0..650 {
                let parent = parents[self.pick(parents.len())].tree;
                let mutant = self.mutate(&parent, &parents);
                self.offer(&mutant);
            }
        }
        parents
    }
}
