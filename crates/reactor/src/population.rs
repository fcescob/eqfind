use eqfind_evolve::{Fit, Model, NODES, Op, PARAMS, Tree};

use crate::support::cost;

pub(crate) const LEVELS: usize = NODES + PARAMS + 1;

pub(crate) fn species(t: &Tree) -> u64 {
    let mut k: u64 = 1;
    for gene in t.genes() {
        let code = if gene.op == Op::Var { i64::from(Op::Div.code()) + 1 + i64::from(gene.k as i32) } else { i64::from(gene.op.code()) };
        k = k.wrapping_mul(131).wrapping_add(code as u64);
        if gene.op.is_parameter() {
            k = k.wrapping_mul(131).wrapping_add(u64::from(gene.k < 0.0));
        }
    }
    k
}

pub(crate) const CAPACITY: usize = 9;

#[derive(Clone)]
pub(crate) struct Ranking<T> {
    n: usize,
    items: [T; CAPACITY],
    losses: [f64; CAPACITY],
    keys: [u64; CAPACITY],
}

pub(crate) type Bin = Ranking<Model>;

impl<T: Copy + Default> Ranking<T> {
    pub(crate) fn new() -> Self {
        Self { n: 0, items: [T::default(); CAPACITY], losses: [0.0; CAPACITY], keys: [0; CAPACITY] }
    }

    pub(crate) fn items(&self) -> &[T] {
        &self.items[..self.n]
    }

    pub(crate) fn cutoff(&self) -> Option<f64> {
        (self.n == CAPACITY).then(|| self.losses[CAPACITY - 1])
    }

    pub(crate) fn offer(&mut self, loss: f64, key: impl FnOnce() -> u64, item: impl FnOnce() -> T) -> bool {
        let n = self.n;
        if self.cutoff().is_some_and(|worst| loss >= worst) {
            return false;
        }
        let key = key();
        let mut position = 0;
        let mut end = n;
        for j in 0..n {
            let other = self.losses[j];
            if key == self.keys[j] || (loss - other).abs() <= other.mul_add(1e-8, 1e-28) {
                if loss >= other {
                    return false;
                }
                end = j;
                break;
            }
            position += usize::from(loss >= other);
        }
        if end == CAPACITY {
            end -= 1;
        } else if end == n {
            self.n += 1;
        }
        self.items.copy_within(position..end, position + 1);
        self.losses.copy_within(position..end, position + 1);
        self.keys.copy_within(position..end, position + 1);
        self.items[position] = item();
        self.losses[position] = loss;
        self.keys[position] = key;
        true
    }
}

pub(crate) struct Population {
    bins: Vec<Bin>,
    occupied: Vec<usize>,
    pub(crate) champion: Model,
}

impl Population {
    pub(crate) fn new() -> Self {
        Self { bins: vec![Bin::new(); LEVELS], occupied: Vec::new(), champion: Model::default() }
    }

    pub(crate) fn bins(&self) -> &[Bin] {
        &self.bins
    }

    pub(crate) fn bin(&self, level: usize) -> &Bin {
        &self.bins[level]
    }

    pub(crate) fn occupied(&self) -> &[usize] {
        &self.occupied
    }

    pub(crate) fn admits(fit: &Fit) -> bool {
        fit.loss < 1.0 && fit.loss >= 0.0
    }

    pub(crate) fn offer(&mut self, tree: &Tree, fit: Fit) -> bool {
        if !Self::admits(&fit) {
            return false;
        }
        let level = cost(tree);
        if self.bins[level].n == 0 {
            self.occupied.push(level);
        }
        if fit.loss < self.champion.fit.loss {
            self.champion = Model { tree: *tree, fit };
        }
        self.bins[level].offer(fit.loss, || species(tree), || Model { tree: *tree, fit })
    }

    pub(crate) fn frontier(&self, limit: usize) -> Vec<Model> {
        let mut found = Vec::with_capacity(LEVELS);
        let mut best = 2.0;
        for bin in &self.bins {
            if bin.n > 0 && bin.items[0].fit.loss < best {
                found.push(bin.items[0]);
                best = bin.items[0].fit.loss;
            }
        }
        if found.len() > limit {
            found.drain(..found.len() - limit);
        }
        found
    }
}
