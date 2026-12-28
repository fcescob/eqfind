use eqfind_evolve::{Gene, NODES, Op, Tree, apply};

use crate::support::sum;
use crate::workspace::Workspaces;

const ROWS: usize = 16;
type Column = [f64; ROWS];
const SAFE_SQUARE: std::ops::RangeInclusive<f64> = 1e-240..=1e240;

pub(crate) type Marks = [u64; NODES];

fn mix(a: u64, b: u64) -> u64 {
    let z = u128::from(a) * u128::from(b);
    z as u64 ^ (z >> 64) as u64
}

fn word(gene: &Gene) -> u64 {
    gene.k.to_bits() ^ u64::from(gene.op.code() + 1).wrapping_mul(0xe703_7ed1_a0b4_28db)
}

pub(super) fn stamp(t: &Tree, number: u64) -> u64 {
    t.genes().iter().fold(number, |last, gene| mix(last ^ 0x8ebc_6af0_9c88_c6e3, word(gene) ^ 0xa076_1d64_78bd_642f))
}

#[inline(always)]
pub(super) fn mark(t: &Tree, marks: &mut Marks) -> u64 {
    let mut last = 0;
    let genes = t.genes();
    for (j, gene) in genes.iter().enumerate() {
        let (mut a, mut b) = (0, if gene.op == Op::Var { 0 } else { last });
        if gene.op.is_binary() {
            a = marks[j - 1 - genes[j - 1].span as usize];
            let symmetric = (gene.op == Op::Mul) | ((gene.op == Op::Add) & (gene.k == 1.0));
            if (a > b) & symmetric {
                (a, b) = (b, a);
            }
        }
        last = mix(word(gene) ^ b ^ 0xa076_1d64_78bd_642f, a ^ 0x8ebc_6af0_9c88_c6e3);
        marks[j] = last;
    }
    last
}

fn transcendental(op: Op) -> bool {
    matches!(op, Op::Power | Op::Log | Op::Exp | Op::Sin | Op::Cos | Op::Tanh)
}

#[derive(Clone, Copy, Default)]
struct Moments {
    total: f64,
    squares: f64,
    dot: f64,
}

impl Moments {
    #[inline]
    fn add(&mut self, origin: f64, z: &[f64], y: &[f64]) {
        let mut sums = [[0.0; 4]; 3];
        for (z, y) in z.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
            for k in 0..4 {
                let d = z[k] - origin;
                sums[0][k] += d;
                sums[1][k] = d.mul_add(d, sums[1][k]);
                sums[2][k] = d.mul_add(y[k], sums[2][k]);
            }
        }
        let [total, squares, dot] = sums.map(|[a, b, c, d]| (a + b) + (c + d));
        self.total += total;
        self.squares += squares;
        self.dot += dot;
    }
}

#[derive(Clone, Copy)]
struct Share {
    rows: f64,
    total: f64,
    ceiling: f64,
}

impl Share {
    #[inline]
    fn unexplained(&self, moments: &Moments) -> f64 {
        let Moments { total, squares, dot } = *moments;
        let ss = (-total / self.rows).mul_add(total, squares);
        if !SAFE_SQUARE.contains(&ss) {
            return 0.0;
        }
        let dot = (-total / self.rows).mul_add(self.total, dot);
        self.ceiling - dot * dot / ss
    }
}

pub(super) struct Extremes {
    order: Vec<u32>,
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    head: Vec<Column>,
    shares: Vec<Share>,
}

impl Extremes {
    pub(super) fn new(full: &Workspaces) -> Option<Self> {
        let yy = full.target_square();
        let n = full.rows();
        if n < 2 * ROWS || !SAFE_SQUARE.contains(&yy) {
            return None;
        }
        let target = full.target();
        let mut sorted: Vec<u32> = (0..n as u32).collect();
        sorted.sort_unstable_by(|&a, &b| target[a as usize].total_cmp(&target[b as usize]).then(a.cmp(&b)));
        let order: Vec<u32> = (0..n).map(|i| sorted[if i % 2 == 0 { i / 2 } else { n - 1 - i / 2 }]).collect();
        let norm = yy.sqrt();
        let y: Vec<f64> = order.iter().map(|&i| target[i as usize] / norm).collect();
        let x: Vec<Vec<f64>> = full.columns().iter().map(|column| order.iter().map(|&i| column[i as usize]).collect()).collect();
        let share = |rows: usize| {
            let margin = 128.0 * f64::EPSILON * (n + rows * rows) as f64;
            let total = sum(&y[..rows]);
            let energy = y[..rows].iter().map(|v| v * v).sum::<f64>() - total * total / rows as f64;
            Share { rows: rows as f64, total, ceiling: energy - margin }
        };
        let shares = std::iter::once(ROWS).chain(Trials::stages(n)).map(share).collect();
        let head = x.iter().map(|column| *column.first_chunk().expect("a sample has more rows than its head")).collect();
        Some(Self { order, y, x, head, shares })
    }

    // The explained term is nonnegative. When no partial fit can reject,
    // use Data's original row order and skip both hashing and scattering.
    pub(super) fn can_reject(&self, cutoff: f64) -> bool {
        self.shares[1..].iter().any(|share| share.ceiling > cutoff)
    }

    pub(super) fn excludes(&self, probe: &mut Probe, tree: &Tree, cutoff: f64) -> bool {
        if cutoff >= self.shares[0].ceiling {
            return false;
        }
        let mut marks = [0; NODES];
        mark(tree, &mut marks);
        self.bound(probe, tree, &marks).is_none_or(|bound| bound > cutoff)
    }

    pub(super) fn bound(&self, probe: &mut Probe, tree: &Tree, marks: &Marks) -> Option<f64> {
        let z = probe.eval(tree, marks, &self.head);
        if !z.iter().fold(true, |all, v| all & v.is_finite()) {
            return None;
        }
        let mut moments = Moments::default();
        moments.add(z[0], z, &self.y[..ROWS]);
        Some(self.shares[0].unexplained(&moments))
    }
}

#[derive(Default)]
pub(crate) struct Probe {
    held: Marks,
    values: [Column; NODES],
    keys: Vec<u64>,
    columns: Vec<Column>,
}

impl Probe {
    const CACHE: usize = 1024;

    fn cached(&self, mark: u64) -> Option<&Column> {
        let place = mark as usize % Self::CACHE;
        if self.keys.get(place) == Some(&mark) { Some(&self.columns[place]) } else { None }
    }

    fn eval(&mut self, t: &Tree, marks: &Marks, x: &[Column]) -> &Column {
        if self.keys.is_empty() {
            self.keys.resize(Self::CACHE, 0);
            self.columns.resize(Self::CACHE, [0.0; ROWS]);
        }
        let genes = t.genes();
        for (j, gene) in genes.iter().enumerate() {
            if self.held[j] == marks[j] {
                continue;
            }
            self.held[j] = marks[j];
            let (lower, upper) = self.values.split_at_mut(j);
            let z = &mut upper[0];
            if gene.op == Op::Var {
                *z = x[gene.k as usize];
                continue;
            }
            let b = &lower[j - 1];
            let a = if gene.op.is_binary() { &lower[j - 1 - genes[j - 1].span as usize] } else { b };
            if transcendental(gene.op) {
                let place = marks[j] as usize % Self::CACHE;
                let mark = &mut self.keys[place];
                let column = &mut self.columns[place];
                if *mark != marks[j] {
                    apply(column, gene.op, gene.k, a, b);
                    *mark = marks[j];
                }
                *z = *column;
            } else {
                apply(z, gene.op, gene.k, a, b);
            }
        }
        &self.values[genes.len() - 1]
    }
}

#[derive(Default)]
struct Wave {
    mark: u64,
    rows: usize,
}

#[derive(Default)]
struct Waves {
    keys: Vec<Wave>,
    values: Vec<f64>,
}

#[derive(Default)]
pub(crate) struct Trials {
    held: Marks,
    rows: [usize; NODES],
    values: Vec<f64>,
    cache: Waves,
}

impl Trials {
    const CACHE: usize = 1 << 19;

    fn stages(n: usize) -> impl Iterator<Item = usize> {
        [n / 3, 2 * n / 3].into_iter().map(|rows| rows & !7).filter(|&rows| rows > ROWS)
    }

    fn eval(&mut self, t: &Tree, marks: &Marks, probe: &Probe, x: &[Vec<f64>], n: usize, to: usize) {
        let genes = t.genes();
        for (j, gene) in genes.iter().enumerate() {
            if self.held[j] != marks[j] {
                (self.held[j], self.rows[j]) = (marks[j], 0);
            }
            let missing = self.rows[j]..to;
            if gene.op == Op::Var || missing.is_empty() {
                continue;
            }
            self.rows[j] = to;
            let (lower, upper) = self.values.split_at_mut(j * n);
            let read = |i: usize| -> &[f64] { if genes[i].op == Op::Var { &x[genes[i].k as usize] } else { &lower[i * n..][..n] } };
            let b = read(j - 1);
            let a = if gene.op.is_binary() { read(j - 1 - genes[j - 1].span as usize) } else { b };
            let z = &mut upper[..n];
            if transcendental(gene.op) {
                let place = marks[j] as usize & (self.cache.keys.len() - 1);
                let wave = &mut self.cache.keys[place];
                let values = &mut self.cache.values[place * n..][..n];
                if wave.mark != marks[j] {
                    (wave.mark, wave.rows) = (marks[j], 0);
                    if let Some(head) = probe.cached(wave.mark) {
                        values[..ROWS].copy_from_slice(head);
                        wave.rows = ROWS;
                    }
                }
                if wave.rows < to {
                    let rows = wave.rows..to;
                    apply(&mut values[rows.clone()], gene.op, gene.k, &a[rows.clone()], &b[rows]);
                    wave.rows = to;
                }
                z[missing.clone()].copy_from_slice(&values[missing]);
            } else {
                apply(&mut z[missing.clone()], gene.op, gene.k, &a[missing.clone()], &b[missing]);
            }
        }
    }

    pub(super) fn run(&mut self, extremes: &Extremes, tree: &Tree, marks: &Marks, probe: &Probe, cutoff: f64, out: &mut [f64]) -> Option<f64> {
        let n = extremes.y.len();
        if self.values.len() != NODES * n {
            self.values.resize(NODES * n, 0.0);
            let slots = (Self::CACHE / (8 * n)).clamp(1, 1024).next_power_of_two();
            self.cache.keys.resize_with(slots, Wave::default);
            self.cache.values = vec![0.0; slots * n];
        }
        let root = tree.len() - 1;
        let mut moments = Moments::default();
        let mut from = 0;
        let judged = &extremes.shares[1..];
        for (to, share) in Self::stages(n).zip(judged) {
            self.eval(tree, marks, probe, &extremes.x, n, to);
            let z = self.column(tree, root, &extremes.x, n);
            moments.add(z[0], &z[from..to], &extremes.y[from..to]);
            let bound = share.unexplained(&moments);
            if bound > cutoff {
                return Some(bound);
            }
            from = to;
        }
        self.eval(tree, marks, probe, &extremes.x, n, n);
        let z = self.column(tree, root, &extremes.x, n);
        for (&row, &v) in extremes.order.iter().zip(z) {
            out[row as usize] = v;
        }
        None
    }

    fn column<'v>(&'v self, t: &Tree, j: usize, x: &'v [Vec<f64>], n: usize) -> &'v [f64] {
        let gene = t.genes()[j];
        if gene.op == Op::Var { &x[gene.k as usize] } else { &self.values[j * n..][..n] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_evolve::{Data, Sums};

    fn target() -> Vec<f64> {
        (0..127).map(|i| (i as f64 - 63.0) / 64.0).collect()
    }

    fn marks(tree: &Tree) -> Marks {
        let mut marks = [0; NODES];
        mark(tree, &mut marks);
        marks
    }

    fn bound(rows: &Extremes, tree: &Tree) -> Option<f64> {
        rows.bound(&mut Probe::default(), tree, &marks(tree))
    }

    #[test]
    fn bounds_are_tight_but_never_exceed_the_fit_when_all_error_is_on_the_extremes() {
        let mut y = vec![0.0; 64];
        y[..8].fill(-1.0);
        y[56..].fill(1.0);
        let mut z = y.clone();
        z.swap(0, 63);
        let x = [z.iter().map(|v| 1e12 + v).collect()];
        let full = Workspaces::new(&y, &x);
        let rows = Extremes::new(&full).unwrap();
        let tree = Tree::var(0);
        let bound = bound(&rows, &tree).unwrap();
        for sums in [Sums::Fused, Sums::Blocked] {
            let loss = full.take().data.eval_fit(&tree, sums).loss;
            assert_eq!(loss, 7.0 / 16.0);
            assert!(bound < loss.next_down() && bound > loss - 1e-8);
        }
    }

    #[test]
    fn bounds_are_in_units_of_the_whole_target() {
        let y = target();
        let x = [y.iter().map(|v| v * v).collect(), y.clone(), y.iter().map(|v| 1e12 + v).collect()];
        let full = Workspaces::new(&y, &x);
        let rows = Extremes::new(&full).unwrap();
        let square = bound(&rows, &Tree::var(0)).unwrap();
        assert!(square > 0.1 && square < 0.5);
        let mut data = Data::new(&y, &x);
        for sums in [Sums::Fused, Sums::Blocked] {
            for tree in [Tree::var(0), Tree::var(1), Tree::var(2), Tree::var(1).unary(Op::Sin, 1.0), Tree::var(1).unary(Op::Cube, 1.0)] {
                let fit = data.eval_fit(&tree, sums);
                assert!(bound(&rows, &tree).unwrap() <= fit.loss, "{tree:?} {fit:?}");
            }
        }
    }

    #[test]
    fn exceptional_arithmetic_bounds_nothing() {
        let y = target();
        let mut poles = y.clone();
        poles[0] = 0.0;
        let x = [poles, y.iter().map(|v| 1e-160 * v * v).collect(), y.iter().map(|v| 1e308 * v).collect(), vec![1.0; y.len()]];
        let full = Workspaces::new(&y, &x);
        let rows = Extremes::new(&full).unwrap();
        for column in 1..x.len() {
            assert!(bound(&rows, &Tree::var(column)).unwrap() <= 0.0);
        }
        let inv = Tree::var(0).unary(Op::Inv, 1.0);
        assert_eq!(bound(&rows, &inv), None);
        assert_eq!(bound(&rows, &Tree::var(0).unary(Op::Root, 1.0)), None);
        let recovered = inv.unary(Op::Inv, 1.0);
        assert!(bound(&rows, &recovered).unwrap() <= full.take().data.eval_fit(&recovered, Sums::Fused).loss);
        for scale in [1e-160, 1e308, f64::NAN] {
            let y: Vec<_> = y.iter().map(|v| v * scale).collect();
            assert!(Extremes::new(&Workspaces::new(&y, &x)).is_none());
        }
    }

    #[test]
    fn trials_stop_at_a_bound_or_give_the_full_evaluation() {
        let y: Vec<f64> = (0..131).map(|i| ((i * 37 % 131) as f64 / 131.0).sin() - 0.45).collect();
        let x = [y.iter().map(|v| v + 0.7).collect::<Vec<f64>>(), (0..131).map(|i| 0.3 - (i as f64 / 50.0).powi(2)).collect()];
        let rows = Extremes::new(&Workspaces::new(&y, &x)).unwrap();
        let mut data = Data::new(&y, &x);
        let (a, b) = (Tree::var(0), Tree::var(1));
        let shifted = |k: f64| a.unary(Op::Shift, k).unary(Op::Sin, 1.0);
        let trees = [
            shifted(-0.0).binary(&b, Op::Mul, 1.0),
            b.binary(&shifted(-0.0), Op::Mul, 1.0),
            shifted(0.5).binary(&b, Op::Mul, 1.0),
            shifted(0.5).binary(&b, Op::Add, 2.0),
            b.binary(&shifted(0.5), Op::Add, 2.0),
            shifted(0.5),
            b,
            b.unary(Op::Power, 1.5),
        ];
        let (mut trials, mut probe, mut out) = (Trials::default(), Probe::default(), vec![0.0; y.len()]);
        for cutoff in [0.0, 1e-3, 0.4, f64::INFINITY] {
            for tree in &trees {
                let marks = marks(tree);
                let fit = data.eval_fit(tree, Sums::Fused);
                assert_eq!(rows.bound(&mut probe, tree, &marks), bound(&rows, tree));
                match trials.run(&rows, tree, &marks, &probe, cutoff, &mut out) {
                    Some(bound) => assert!(bound > cutoff && bound <= fit.loss),
                    None => assert!(out.iter().zip(data.value(tree.len() - 1)).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan())),
                }
            }
        }
    }

    #[test]
    fn marks_tell_apart_what_differs_in_value() {
        let (a, b) = (Tree::var(0), Tree::var(1));
        let root = |t: Tree| mark(&t, &mut [0; NODES]);
        assert_eq!(root(a.binary(&b, Op::Mul, 1.0)), root(b.binary(&a, Op::Mul, 1.0)));
        assert_eq!(root(a.binary(&b, Op::Add, 1.0)), root(b.binary(&a, Op::Add, 1.0)));
        assert_ne!(root(a.binary(&b, Op::Add, 2.0)), root(b.binary(&a, Op::Add, 2.0)));
        assert_ne!(root(a.binary(&b, Op::Div, 1.0)), root(b.binary(&a, Op::Div, 1.0)));
        assert_ne!(root(a.unary(Op::Shift, 0.0)), root(a.unary(Op::Shift, -0.0)));
        let (one, other) = (a.binary(&b, Op::Mul, 1.0), b.binary(&a, Op::Mul, 1.0));
        assert_ne!(stamp(&one, 6), stamp(&other, 6));
        assert_ne!(stamp(&one, 6), stamp(&one, 13));
    }
}
