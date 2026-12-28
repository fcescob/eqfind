mod blend;
mod screen;
mod spectrum;
mod sprint;
pub(crate) mod tangent;

use std::collections::HashSet;

use eqfind_evolve::libcxx::{self, Mt19937_64};
use eqfind_evolve::{Data, Fit, Gene, Model, NODES, Op, PARAMS, Sums, Tree, refine_together};
use rayon::prelude::*;

use crate::population::{CAPACITY, LEVELS, Population, Ranking, species};
use crate::support::{cost, dot_blocked, dot_fused, head, lhs, map_constants, min_value, sum, trim, valid};
use crate::workspace::{Lease, Workspace, Workspaces};
pub(crate) use blend::recombine;
use screen::{Extremes, mark, stamp};
pub(crate) use screen::{Probe, Trials};

const VARIABLES: usize = 12;
const OFFSPRING: usize = 2300;
const SPLICES: usize = 22;
const PEELS: usize = 4;
const PURSUITS: [Op; 4] = [Op::Var, Op::Root, Op::Inv, Op::Cube];
const TERMS: usize = 4;
const PER_SPLICE: usize = 2;
const GRAIN: usize = 1 << 16;
const SCREEN_ROWS: usize = 256;

fn chunk(rows: usize) -> usize {
    (GRAIN / (8 * rows)).clamp(16, 512)
}

pub(crate) struct Atom {
    pub(crate) tree: Tree,
    pub(crate) mean: f64,
    pub(crate) ss: f64,
}

const LANES: usize = 8;
type Row = [f64; LANES];

struct Column {
    nodes: usize,
    params: usize,
    denominator: f64,
}

pub(crate) struct Bank {
    rows: usize,
    input_minima: Vec<f64>,
    atoms: Vec<Atom>,
    columns: Vec<Column>,
    values: Vec<f64>,
    unit: Vec<[Row; 3]>,
    normalized: Vec<[f32; LANES]>,
    norms: Vec<Row>,
    screenable: Vec<bool>,
    ends: [usize; NODES + 1],
}

impl Bank {
    fn new(rows: usize) -> Self {
        Self {
            rows,
            input_minima: Vec::new(),
            atoms: Vec::new(),
            columns: Vec::new(),
            values: Vec::new(),
            unit: Vec::new(),
            normalized: Vec::new(),
            norms: Vec::new(),
            screenable: Vec::new(),
            ends: [0; NODES + 1],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.atoms.len()
    }

    pub(crate) fn atom(&self, index: usize) -> &Atom {
        &self.atoms[index]
    }

    pub(crate) fn values(&self, index: usize) -> impl Iterator<Item = f64> {
        let start = index / LANES * self.rows;
        self.values.as_chunks::<LANES>().0[start..start + self.rows].iter().map(move |row| row[index % LANES])
    }

    fn panels(&self, max_nodes: usize) -> impl Iterator<Item = (usize, &[Column], &[Row])> {
        let values = self.values.as_chunks::<LANES>().0;
        let columns = &self.columns[..self.ends[max_nodes]];
        columns.chunks(LANES).zip(values.chunks_exact(self.rows)).enumerate().map(|(i, (columns, rows))| (i * LANES, columns, rows))
    }

    // At a root (or below additive nodes), the adjoint can be identically
    // one. Then only the fourth moment of a splice depends on the parent.
    fn prepare_unit(&mut self, y: &[f64]) {
        self.unit = self.panels(NODES).map(|(_, _, panel)| unit_moments(panel, y)).collect();
    }

    // Pursuits and weighted splices scan the same dictionary many times.
    // Scale before narrowing, including for columns outside the f32 range.
    fn prepare_projections(&mut self) {
        const { assert!(SCREEN_ROWS as f64 * (f32::EPSILON as f64) < 0.01) };
        if self.rows > SCREEN_ROWS {
            return;
        }
        self.norms = self.unit.iter().map(|u| u[1].map(projection_norm)).collect();
        self.screenable = self.norms.iter().map(|norms| norms.iter().all(|v| SpliceScreen::RANGE.contains(v))).collect();
        // Zero-pad only the screening panels. Both screeners can then
        // use complete, independent accumulation chains without a tail.
        let stride = self.rows.next_multiple_of(4);
        self.normalized.reserve(stride * self.norms.len());
        for (panel, norms) in self.values.as_chunks::<LANES>().0.chunks_exact(self.rows).zip(&self.norms) {
            let inv = norms.map(|v| 1.0 / v);
            self.normalized.extend(panel.iter().map(|x| std::array::from_fn(|i| (x[i] * inv[i]) as f32)));
            self.normalized.resize(self.normalized.len() + stride - self.rows, [0.0; LANES]);
        }
    }

    fn screen_panel(&self, index: usize) -> &[[f32; LANES]] {
        let stride = self.rows.next_multiple_of(4);
        &self.normalized[index * stride..][..stride]
    }

    fn room(&mut self, count: usize) -> &mut [f64] {
        let start = self.values.len();
        let padded = (self.atoms.len() + count).next_multiple_of(LANES);
        self.values.reserve(padded * self.rows - start);
        self.values.resize(start + count * self.rows, 0.0);
        &mut self.values[start..]
    }

    fn settle(&mut self, slots: impl Iterator<Item = Option<Atom>>) {
        let rows = self.rows;
        let first = self.atoms.len();
        for (slot, atom) in slots.enumerate() {
            let Some(atom) = atom else { continue };
            let (from, to) = (first + slot, self.atoms.len());
            if from != to {
                self.values.copy_within(from * rows..(from + 1) * rows, to * rows);
            }
            self.atoms.push(atom);
        }
        self.values.truncate(self.atoms.len() * rows);
    }

    fn pack(&mut self, keep: impl Fn(&Atom) -> bool) {
        let rows = self.rows;
        let mut kept = 0;
        for index in 0..self.atoms.len() {
            if keep(&self.atoms[index]) {
                if kept != index {
                    self.atoms.swap(kept, index);
                    self.values.copy_within(index * rows..(index + 1) * rows, kept * rows);
                }
                kept += 1;
            }
        }
        self.atoms.truncate(kept);
        self.columns = self
            .atoms
            .iter()
            .map(|atom| Column { nodes: atom.tree.len(), params: atom.tree.params(), denominator: atom.ss * (cost(&atom.tree) as f64).mul_add(0.02, 1.0) })
            .collect();
        // A short replacement need not scan the tail of larger programs.
        // Keep dictionary order, including any short imported trees at the end.
        for (i, c) in self.columns.iter().enumerate() {
            self.ends[c.nodes] = i + 1;
        }
        for j in 1..=NODES {
            self.ends[j] = self.ends[j].max(self.ends[j - 1]);
        }
        self.values.resize(kept.next_multiple_of(LANES) * rows, 0.0);
        if kept == 0 {
            return;
        }
        let mut panel = vec![[0.0; LANES]; rows];
        for block in self.values.chunks_exact_mut(LANES * rows) {
            for (lane, column) in block.chunks_exact(rows).enumerate() {
                for (row, &value) in panel.iter_mut().zip(column) {
                    row[lane] = value;
                }
            }
            block.copy_from_slice(panel.as_flattened());
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Ticket {
    Void,
    Open(Sums, f64),
    Fitted,
}

impl Ticket {
    fn fitted(fit: &Fit) -> Self {
        if Population::admits(fit) { Ticket::Fitted } else { Ticket::Void }
    }
}

struct Table<T> {
    keys: Vec<u64>,
    entries: Vec<T>,
}

impl<T: Copy + Default> Table<T> {
    fn new(size: usize) -> Self {
        Self { keys: vec![0; size], entries: vec![T::default(); size] }
    }

    fn find(&self, key: u64) -> Option<&T> {
        let place = key as usize & (self.keys.len() - 1);
        (self.keys[place] == key).then(|| &self.entries[place])
    }

    fn insert(&mut self, key: u64, value: T) {
        let place = key as usize & (self.keys.len() - 1);
        self.keys[place] = key;
        self.entries[place] = value;
    }
}

#[derive(Clone, Copy)]
struct Known {
    ticket: Ticket,
    fit: Fit,
}

impl Default for Known {
    fn default() -> Self {
        Self { ticket: Ticket::Void, fit: Fit::default() }
    }
}

struct Slots<'s> {
    models: &'s mut [Model],
    tickets: &'s mut [Ticket],
    stamps: &'s mut [u64],
}

impl<'s> Slots<'s> {
    fn split_at(self, mid: usize) -> (Self, Self) {
        let (models, more) = self.models.split_at_mut(mid);
        let (tickets, rest) = self.tickets.split_at_mut(mid);
        let (stamps, others) = self.stamps.split_at_mut(mid);
        (Slots { models, tickets, stamps }, Slots { models: more, tickets: rest, stamps: others })
    }

    fn chunks(self, size: usize) -> impl Iterator<Item = Slots<'s>> {
        let runs = self.models.chunks_mut(size).zip(self.tickets.chunks_mut(size)).zip(self.stamps.chunks_mut(size));
        runs.map(|((models, tickets), stamps)| Slots { models, tickets, stamps })
    }
}

struct Lot<'s> {
    slots: Slots<'s>,
    used: usize,
}

impl<'s> Lot<'s> {
    fn new(slots: Slots<'s>) -> Self {
        Self { slots, used: 0 }
    }

    fn offer(&mut self, data: &mut Data, tree: &Tree, sums: Sums) {
        if !valid(tree) {
            return;
        }
        let fit = data.eval_fit(tree, sums);
        self.slots.models[self.used] = Model { tree: *tree, fit };
        self.slots.tickets[self.used] = Ticket::fitted(&fit);
        self.used += 1;
    }
}

fn measure(data: &mut Data, tree: &Tree, slot: &mut [f64]) -> (Fit, f64) {
    let fit = data.eval_fit(tree, Sums::Blocked);
    if !(fit.loss <= 1.0) {
        return (fit, 0.0);
    }
    let z = data.value(tree.len() - 1);
    slot.copy_from_slice(z);
    (fit, sum(z) / z.len() as f64)
}

fn list(seen: &mut HashSet<u64>, listed: &mut Vec<Tree>, tree: &Tree) {
    if valid(tree) && seen.insert(species(tree)) {
        listed.push(*tree);
    }
}

fn projection_norm(square: f64) -> f64 {
    // An unreliable scale must force an exact scan, never a rejection.
    if square.is_normal() { square.sqrt() } else { f64::NAN }
}

// For two unit vectors, Cauchy-Schwarz bounds the sum of absolute
// products by one. Allow 4*n eps for both casts, the multiply/reduction
// and the much smaller f64 errors. Only discard a panel if every upper
// bound loses. Contenders, ties and nonfinite estimates use products().
fn competitive(panel: &[[f32; LANES]], residual: &[f32], scale: f64, norms: &Row, columns: &[Column], best: f64) -> bool {
    let mut dots = [[0.0_f32; LANES]; 4];
    for (rows, r) in panel.as_chunks::<4>().0.iter().zip(residual.as_chunks::<4>().0) {
        for i in 0..4 {
            for lane in 0..LANES {
                dots[i][lane] = r[i].mul_add(rows[i][lane], dots[i][lane]);
            }
        }
    }
    let margin = 4.0 * panel.len() as f64 * f32::EPSILON as f64;
    let upper: Row = std::array::from_fn(|i| {
        let dot = (dots[0][i] + dots[1][i]) + (dots[2][i] + dots[3][i]);
        let u = (f64::from(dot).abs() + margin) * scale * norms[i];
        u * u
    });
    columns.iter().enumerate().any(|(i, c)| !(upper[i] <= best * c.denominator))
}

fn products(panel: &[Row], residual: &[f64]) -> Row {
    let split = head(residual.len());
    let mut dots = [0.0; LANES];
    // Unroll across rows, not partial sums: each lane must retain the
    // scalar accumulation order, including the fused tail below.
    for (rows, r) in panel[..split].as_chunks::<4>().0.iter().zip(residual.as_chunks::<4>().0) {
        for i in 0..4 {
            for lane in 0..LANES {
                dots[lane] += r[i] * rows[i][lane];
            }
        }
    }
    for (row, &r) in panel[split..].iter().zip(&residual[split..]) {
        for lane in 0..LANES {
            dots[lane] = r.mul_add(row[lane], dots[lane]);
        }
    }
    dots
}

pub(crate) fn project<const TERMS: usize>(
    bank: &Bank,
    r: &mut [f64],
    max_nodes: usize,
    visit: impl FnMut(usize, &[usize; TERMS], &[f64; TERMS], f64, &[f64; TERMS], &[f64]) -> bool,
) {
    let mut normalized = [0.0_f32; SCREEN_ROWS];
    let choose = |_: usize, previous: &[f64], v: &mut [f64]| {
        let mut best = 0.0;
        let mut chosen = None;
        let residual = &previous[..bank.rows];
        let screen = !bank.normalized.is_empty();
        let scale = if screen {
            let norm = projection_norm(dot_fused(residual, residual));
            let inv = 1.0 / norm;
            for (dst, &x) in normalized.iter_mut().zip(residual) {
                *dst = (x * inv) as f32;
            }
            norm
        } else {
            0.0
        };
        for (start, columns, panel) in bank.panels(max_nodes) {
            if !columns.iter().any(|c| c.nodes <= max_nodes) {
                continue;
            }
            if screen {
                let i = start / LANES;
                if !competitive(bank.screen_panel(i), &normalized, scale, &bank.norms[i], columns, best) {
                    continue;
                }
            }
            let dots = products(panel, residual);
            for (lane, c) in columns.iter().enumerate() {
                let dot = dots[lane];
                if c.nodes <= max_nodes && dot * dot > best * c.denominator {
                    best = dot * dot / c.denominator;
                    chosen = Some(start + lane);
                }
            }
        }
        let chosen = chosen?;
        let atom = bank.atom(chosen);
        for (v, value) in v.iter_mut().zip(bank.values(chosen)) {
            *v = value - atom.mean;
        }
        Some((chosen, atom.mean, atom.ss))
    };
    fit_basis(bank.rows, r, choose, visit);
}

// Incremental QR, shared by fixed-dictionary pursuit and the adaptive
// recombination pass. The selector supplies a centered column and its
// original mean and squared norm.
fn fit_basis<const TERMS: usize>(
    n: usize,
    r: &mut [f64],
    mut choose: impl FnMut(usize, &[f64], &mut [f64]) -> Option<(usize, f64, f64)>,
    mut visit: impl FnMut(usize, &[usize; TERMS], &[f64; TERMS], f64, &[f64; TERMS], &[f64]) -> bool,
) {
    let mut means = [0.0; TERMS];
    let mut mean = sum(&r[..n]);
    if !mean.is_finite() {
        return;
    }
    mean /= n as f64;
    for value in &mut r[..n] {
        *value -= mean;
    }
    let mut change = [[0.0; TERMS]; TERMS];
    let mut coeff = [0.0; TERMS];
    let mut basis = [0; TERMS];
    for j in 0..TERMS {
        let (earlier, rest) = r.split_at_mut(n * (j + 1));
        let v = &mut rest[..n];
        let Some((id, center, norm)) = choose(j, earlier, v) else { break };
        basis[j] = id;
        means[j] = center;
        change[j][j] = 1.0;
        for h in 0..j {
            let u = &earlier[n * (h + 1)..n * (h + 2)];
            let proj = dot_blocked(v, u);
            for (v, &u) in v.iter_mut().zip(u) {
                *v = (-proj).mul_add(u, *v);
            }
            for l in 0..=h {
                change[j][l] = (-proj).mul_add(change[h][l], change[j][l]);
            }
        }
        let ss = dot_fused(v, v);
        if !(ss > 1e-12 * norm) {
            break;
        }
        let inv = 1.0 / ss.sqrt();
        for value in v.iter_mut() {
            *value *= inv;
        }
        let residual = &mut earlier[..n];
        let beta = dot_blocked(residual, v);
        for (r, &v) in residual.iter_mut().zip(v.iter()) {
            *r = (-beta).mul_add(v, *r);
        }
        for h in 0..=j {
            change[j][h] *= inv;
            coeff[h] = beta.mul_add(change[j][h], coeff[h]);
        }
        if coeff[0] == 0.0 {
            break;
        }
        let mut shift = mean;
        for h in 0..=j {
            shift = (-coeff[h]).mul_add(means[h], shift);
        }
        if !visit(j + 1, &basis, &coeff, shift, &change[j], r) {
            break;
        }
    }
}

#[inline]
fn pick(rng: &mut Mt19937_64, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

fn lift(rng: &mut Mt19937_64, t: &Tree) -> Tree {
    let mut a = Tree::new();
    let mut extra = (PARAMS - t.params()).min(NODES - t.len());
    let put = |a: &mut Tree, op: Op, k: f64| {
        a.push(op, k).expect("a lifted program has room for the constants it frees");
    };
    for j in 0..t.len() {
        let gene = t.genes()[j];
        let prev = if j > 0 { t.genes()[j - 1].op } else { Op::Var };
        if extra > 0 && matches!(gene.op, Op::Sin | Op::Cos | Op::Exp | Op::Tanh) {
            if prev != Op::Gain {
                put(&mut a, Op::Gain, 1.0);
                extra -= 1;
            }
            if extra > 0 && gene.op != Op::Exp && prev != Op::Shift && pick(rng, 3) == 0 {
                put(&mut a, Op::Shift, 0.0);
                extra -= 1;
            }
        } else if extra > 0 && prev != Op::Shift && matches!(gene.op, Op::Root | Op::Log | Op::Inv | Op::Div | Op::Square | Op::Cube) && pick(rng, 2) != 0 {
            put(&mut a, Op::Shift, 0.0);
            extra -= 1;
        }
        put(&mut a, gene.op, gene.k);
    }
    a
}

type Member = (usize, usize);

#[derive(Clone, Copy)]
enum Donor {
    Nothing,
    Input(usize),
    Atom(usize),
    Branch(Member, usize),
}

#[derive(Clone, Copy)]
enum Edit {
    Graft(Donor),
    Operand { right: bool },
    Recombine { swap: bool, joint: Op, k: f64 },
    Operand1,
    Map { whole: bool, inner: Option<(Op, f64)>, op: Op },
    Constant(f64),
    Affine { op: Op, k: f64 },
    Join { donor: Donor, swap: bool, op: Op, k: f64 },
}

#[derive(Clone, Copy)]
struct Recipe {
    parent: Member,
    at: usize,
    edit: Edit,
}

impl Recipe {
    const NONE: Recipe = Recipe { parent: (0, 0), at: 0, edit: Edit::Graft(Donor::Nothing) };

    fn build(&self, pop: &Population, bank: &Bank, vars: &[Tree], out: &mut Tree) {
        let member = |at: Member| &pop.bin(at.0).items()[at.1].tree;
        let donated = |donor: Donor| match donor {
            Donor::Nothing => None,
            Donor::Input(index) => Some((&vars[index], 0)),
            Donor::Atom(index) => Some((&bank.atom(index).tree, bank.atom(index).tree.len() - 1)),
            Donor::Branch(from, at) => Some((member(from), at)),
        };
        let size = |t: &Tree, at: usize| t.genes()[at].span as usize;
        let t = member(self.parent);
        let at = self.at;
        match self.edit {
            Edit::Graft(donor) => match donated(donor) {
                Some((from, root)) => out.rewrite(t, at, size(from, root), |out| out.graft(from, root)),
                None => out.clear(),
            },
            Edit::Operand { right } => {
                let root = if right { at - 1 } else { lhs(t, at) };
                out.rewrite(t, at, size(t, root), |out| out.graft(t, root));
            }
            Edit::Recombine { swap, joint, k } => {
                let (left, right) = (lhs(t, at), at - 1);
                let (first, second) = if swap { (right, left) } else { (left, right) };
                out.rewrite(t, at, size(t, at), |out| {
                    out.graft(t, first);
                    out.graft(t, second);
                    out.put(joint, k);
                });
            }
            Edit::Operand1 => out.rewrite(t, at, size(t, at - 1), |out| out.graft(t, at - 1)),
            Edit::Map { whole, inner, op } => {
                let root = if whole { at } else { at - 1 };
                out.rewrite(t, at, size(t, root) + usize::from(inner.is_some()) + 1, |out| {
                    out.graft(t, root);
                    if let Some((wrap, k)) = inner {
                        out.put(wrap, k);
                    }
                    out.put(op, if op == Op::Power { 1.5 } else { 1.0 });
                });
            }
            Edit::Constant(k) => {
                let op = t.genes()[at].op;
                out.rewrite(t, at, size(t, at), |out| {
                    if op.is_binary() {
                        out.graft(t, lhs(t, at));
                    }
                    out.graft(t, at - 1);
                    out.put(op, k);
                });
            }
            Edit::Affine { op, k } => out.rewrite(t, at, size(t, at) + 1, |out| {
                out.graft(t, at);
                out.put(op, k);
            }),
            Edit::Join { donor, swap, op, k } => match donated(donor) {
                Some((from, root)) => out.rewrite(t, at, size(t, at) + size(from, root) + 1, |out| {
                    if swap {
                        out.graft(from, root);
                        out.graft(t, at);
                    } else {
                        out.graft(t, at);
                        out.graft(from, root);
                    }
                    out.put(op, k);
                }),
                None => out.clear(),
            },
        }
        while matches!(out.genes().last(), Some(Gene { op: Op::Gain | Op::Shift, .. })) {
            out.pop();
        }
    }
}

#[derive(Clone, Copy)]
struct Shape {
    ranks: [f64; 2],
    len: usize,
    ops: [Op; NODES],
}

impl Default for Shape {
    fn default() -> Self {
        Self { ranks: [0.0; 2], len: 0, ops: [Op::Var; NODES] }
    }
}

struct Breeder<'s, 'a> {
    rng: &'s mut Mt19937_64,
    pop: &'s Population,
    bank: &'s Bank,
    vars: &'s [Tree],
    shapes: Vec<Shape>,
    counts: [usize; LEVELS],
    workspace: Lease<'s, 'a>,
}

impl<'s, 'a> Breeder<'s, 'a> {
    const PRESSURES: [f64; 2] = [0.015, 0.08];

    fn new(rng: &'s mut Mt19937_64, shared: Shared<'s, 'a>) -> Self {
        let Shared { workspaces, pop, bank, vars, .. } = shared;
        let mut shapes = vec![Shape::default(); LEVELS * CAPACITY];
        let mut counts = [0; LEVELS];
        for &level in pop.occupied() {
            let members = pop.bin(level).items();
            counts[level] = members.len();
            for (shape, model) in shapes[level * CAPACITY..].iter_mut().zip(members) {
                shape.ranks = Self::PRESSURES.map(|pressure| model.rank(pressure));
                shape.len = model.tree.len();
                shape.ops.iter_mut().zip(model.tree.genes()).for_each(|(op, gene)| *op = gene.op);
            }
        }
        Self { rng, pop, bank, vars, shapes, counts, workspace: workspaces.take() }
    }

    fn shape(&self, (level, rank): Member) -> &Shape {
        &self.shapes[level * CAPACITY + rank]
    }

    #[inline]
    fn pick(&mut self, n: usize) -> usize {
        pick(self.rng, n)
    }

    fn sign(&mut self) -> f64 {
        if self.pick(2) != 0 { 1.0 } else { -1.0 }
    }

    #[inline(always)]
    fn random_parent(&mut self) -> Member {
        let levels = self.pop.occupied().len();
        let chosen = self.pick(levels);
        let level = self.pop.occupied()[chosen];
        let n = self.counts[level];
        let (a, b) = (self.pick(n), self.pick(n));
        (level, a.min(b))
    }

    fn member(&self, at: Member) -> &'s Model {
        &self.pop.bin(at.0).items()[at.1]
    }

    fn parent(&mut self) -> Member {
        let count = 1 + self.pick(5);
        let mut best = self.random_parent();
        let pressure = if self.pick(3) != 0 { 0 } else { 1 };
        let rank = |breeder: &Self, at: Member| breeder.shape(at).ranks[pressure];
        for _ in 1..count {
            let other = self.random_parent();
            if rank(self, other) < rank(self, best) {
                best = other;
            }
        }
        best
    }

    fn map(&mut self, t: &Tree, root: usize, whole: bool, op: Op) -> Edit {
        let mut inner = None;
        if matches!(op, Op::Root | Op::Log | Op::Power) {
            let input = t.genes()[root];
            let lo = if input.op == Op::Var {
                self.bank.input_minima[input.k as usize]
            } else {
                let argument = t.branch(root);
                let data = &mut self.workspace.data;
                data.eval(&argument);
                min_value(data.value(argument.len() - 1))
            };
            if lo <= 0.0 {
                inner = Some(if self.pick(2) != 0 { (Op::Abs, 1.0) } else { (Op::Shift, 1.0 - lo) });
            }
        }
        if matches!(op, Op::Exp | Op::Sin | Op::Cos) && self.pick(3) == 0 {
            let sign = self.sign();
            let rate = if self.pick(2) != 0 { 0.5 } else { 2.0 };
            inner = Some((Op::Gain, sign * rate));
        }
        Edit::Map { whole, inner, op }
    }

    fn function(&mut self) -> Op {
        const OPS: [Op; 17] = [
            Op::Square,
            Op::Cube,
            Op::Square,
            Op::Root,
            Op::Inv,
            Op::Inv,
            Op::Log,
            Op::Exp,
            Op::Sin,
            Op::Cos,
            Op::Abs,
            Op::Power,
            Op::Root,
            Op::Exp,
            Op::Sin,
            Op::Cos,
            Op::Tanh,
        ];
        OPS[self.pick(OPS.len())]
    }

    fn donor(&mut self) -> Donor {
        match self.pick(5) {
            0 | 1 => Donor::Input(self.pick(self.vars.len())),
            2 => {
                let Some(last) = self.bank.len().checked_sub(1) else {
                    self.rng.next_u64();
                    return Donor::Nothing;
                };
                Donor::Atom(self.pick(last + 1))
            }
            _ => {
                let member = self.random_parent();
                let n = self.shape(member).len;
                Donor::Branch(member, self.pick(n))
            }
        }
    }

    fn mutation(&mut self, parent: Member) -> Recipe {
        let t = &self.member(parent).tree;
        let len = self.shape(parent).len;
        let at = self.pick(len);
        let op = self.shape(parent).ops[at];
        let mode = self.pick(18);
        let edit = if mode < 4 {
            Edit::Graft(self.donor())
        } else if mode < 8 && op != Op::Var {
            if op.is_binary() {
                let swap = self.pick(2) != 0;
                if mode == 4 {
                    Edit::Operand { right: swap }
                } else {
                    let joint = [Op::Add, Op::Mul, Op::Div][self.pick(3)];
                    let k = self.sign();
                    Edit::Recombine { swap, joint, k }
                }
            } else if mode == 4 || mode == 5 {
                Edit::Operand1
            } else {
                let function = self.function();
                self.map(t, at - 1, false, function)
            }
        } else if mode < 10 && op.is_parameter() {
            let k = t.genes()[at].k;
            Edit::Constant(match self.pick(4) {
                0 => self.sign(),
                1 => k.round(),
                2 => -k,
                _ => {
                    let step = (k.abs() + 0.01) * 0.01;
                    let ticks = self.pick(101) as f64 - 50.0;
                    step.mul_add(ticks, k)
                }
            })
        } else if mode < 12 {
            let function = self.function();
            self.map(t, at, true, function)
        } else if mode == 12 {
            let op = if self.pick(2) != 0 { Op::Shift } else { Op::Gain };
            let sign = self.sign();
            let size = if self.pick(3) != 0 { 1.0 } else { 0.5 };
            Edit::Affine { op, k: sign * size }
        } else {
            let donor = self.donor();
            let swap = self.pick(2) != 0;
            const OPS: [Op; 5] = [Op::Add, Op::Add, Op::Mul, Op::Mul, Op::Div];
            let k = self.sign();
            Edit::Join { donor, swap, op: OPS[mode - 13], k }
        };
        Recipe { parent, at, edit }
    }
}

#[derive(Clone, Copy)]
struct Shared<'s, 'a> {
    workspaces: &'s Workspaces<'a>,
    pop: &'s Population,
    bank: &'s Bank,
    vars: &'s [Tree],
    offset: f64,
    scale: f64,
    extremes: Option<&'s Extremes>,
    known: Option<&'s Table<Known>>,
}

impl Shared<'_, '_> {
    fn assess(&self, probe: &mut Probe, model: &mut Model, stamp: &mut u64, sums: Sums) -> Ticket {
        *stamp = 0;
        if !valid(&model.tree) {
            return Ticket::Void;
        }
        let mut marks = [0; NODES];
        let last = mark(&model.tree, &mut marks);
        if let Some(table) = self.known {
            *stamp = last ^ sums as u64;
            if let Some(known) = table.find(*stamp) {
                model.fit = known.fit;
                return known.ticket;
            }
        }
        match self.extremes {
            Some(extremes) => extremes.bound(probe, &model.tree, &marks).map_or(Ticket::Void, |bound| Ticket::Open(sums, bound)),
            None => Ticket::Open(sums, 0.0),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Splice {
    model: Model,
    at: usize,
    mode: usize,
}

fn splices(shared: Shared, planned: &[Splice], slots: Slots) {
    let mut workspace = shared.workspaces.take();
    for (Splice { model, at, mode }, slots) in planned.iter().zip(slots.chunks(PER_SPLICE)) {
        splice(shared.bank, &mut workspace, model, *at, *mode, Lot::new(slots));
    }
}

fn hatch(shared: Shared, recipes: &[Recipe], slots: Slots) {
    let mut workspace = shared.workspaces.take();
    let Slots { models, tickets, stamps } = slots;
    for (((recipe, model), ticket), stamp) in recipes.iter().zip(models).zip(tickets).zip(stamps) {
        recipe.build(shared.pop, shared.bank, shared.vars, &mut model.tree);
        *ticket = shared.assess(&mut workspace.probe, model, stamp, Sums::Fused);
    }
}

fn neighbours(vars: usize) -> usize {
    vars.max(10) + 8 + 4 * vars
}

fn neighbourhood(t: &Tree, vars: &[Tree], models: &mut [Model], tickets: &mut [Ticket]) -> usize {
    const ALTERNATIVES: [Op; 9] = [Op::Root, Op::Log, Op::Exp, Op::Sin, Op::Cos, Op::Abs, Op::Square, Op::Cube, Op::Inv];
    const WRAPPERS: [Op; 8] = [Op::Square, Op::Root, Op::Inv, Op::Log, Op::Exp, Op::Sin, Op::Cos, Op::Abs];
    let mut count = 0;
    let genes = t.genes();
    for j in 0..t.len() {
        let mut test = |a: &Tree, sums: Sums| {
            let tree = &mut models[count].tree;
            tree.rewrite(t, j, a.len(), |out| out.graft(a, a.len() - 1));
            while matches!(tree.genes().last(), Some(Gene { op: Op::Gain | Op::Shift, .. })) {
                tree.pop();
            }
            if valid(tree) {
                tickets[count] = Ticket::Open(sums, 0.0);
                count += 1;
            }
        };
        let op = genes[j].op;
        if op == Op::Var {
            for x in vars {
                test(x, Sums::Fused);
            }
        } else {
            let b = t.branch(j - 1);
            test(&b, Sums::Blocked);
            if op.is_binary() {
                let a = t.branch(lhs(t, j));
                test(&a, Sums::Blocked);
                test(&a.binary(&b, Op::Add, 1.0), Sums::Blocked);
                test(&a.binary(&b, Op::Add, -1.0), Sums::Blocked);
                test(&a.binary(&b, Op::Mul, 1.0), Sums::Blocked);
                test(&a.binary(&b, Op::Div, 1.0), Sums::Blocked);
                test(&b.binary(&a, Op::Div, 1.0), Sums::Blocked);
            } else {
                for f in ALTERNATIVES {
                    if f != op {
                        test(&b.unary(f, 1.0), Sums::Fused);
                    }
                }
            }
        }
        if t.len() == NODES {
            continue;
        }
        let u = t.branch(j);
        for f in WRAPPERS {
            test(&u.unary(f, 1.0), Sums::Fused);
        }
        if t.len() + 2 <= NODES && (u.len() < 4 || j == t.len() - 1) {
            for x in vars {
                test(&u.binary(x, Op::Mul, 1.0), Sums::Fused);
                test(&u.binary(x, Op::Div, 1.0), Sums::Fused);
                test(&u.binary(x, Op::Add, 1.0), Sums::Fused);
                test(&u.binary(x, Op::Add, -1.0), Sums::Fused);
            }
        }
    }
    count
}

fn same_tree(a: &Tree, b: &Tree) -> bool {
    a.len() == b.len() && a.genes().iter().zip(b.genes()).all(|(a, b)| a.op == b.op && a.k.to_bits() == b.k.to_bits())
}

fn reuse(previous: &mut Tree, t: &Tree) -> bool {
    if same_tree(previous, t) {
        return true;
    }
    *previous = *t;
    false
}

fn explore(shared: Shared, t: &Tree, slots: Slots) {
    let Slots { models, tickets, stamps } = slots;
    let count = neighbourhood(t, shared.vars, models, tickets);
    tickets[count..].fill(Ticket::Void);
    stamps[count..].fill(0);
    let chunk = chunk(shared.workspaces.rows());
    let chunks = models[..count].par_chunks_mut(chunk).zip(tickets[..count].par_chunks_mut(chunk)).zip(stamps[..count].par_chunks_mut(chunk));
    chunks.for_each(|((models, tickets), stamps)| {
        let mut workspace = shared.workspaces.take();
        for ((model, ticket), stamp) in models.iter_mut().zip(tickets).zip(stamps) {
            if let Ticket::Open(sums, _) = *ticket {
                *ticket = shared.assess(&mut workspace.probe, model, stamp, sums);
            }
        }
    });
}

struct Entrant {
    slot: u32,
    open: Option<Sums>,
    fit: Fit,
    species: Option<u64>,
}

struct Level {
    first: u32,
    kept: Ranking<u32>,
}

#[derive(Default)]
struct Pending {
    level: usize,
    entrants: Vec<Entrant>,
    settled: Option<Level>,
    open: Vec<u32>,
    late: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Arena<'s, 'a> {
    workspaces: &'s Workspaces<'a>,
    models: &'s [Model],
    extremes: Option<&'s Extremes>,
}

#[derive(Default)]
struct Lanes {
    picks: [u32; 4],
    count: usize,
}

impl Lanes {
    fn take(&mut self, arena: Arena, workspace: &mut Workspace, entrants: &mut [Entrant], at: u32, cutoff: f64) -> bool {
        let entrant = &mut entrants[at as usize];
        let tree = &arena.models[entrant.slot as usize].tree;
        let rows = arena.workspaces.rows();
        let Workspace { data, work, probe, trials, .. } = workspace;
        let column = &mut work[self.count * rows..][..rows];
        if let Some(extremes) = arena.extremes.filter(|extremes| extremes.can_reject(cutoff)) {
            let mut marks = [0; NODES];
            mark(tree, &mut marks);
            if let Some(bound) = trials.run(extremes, tree, &marks, probe, cutoff, column) {
                entrant.fit.loss = bound;
                return false;
            }
        } else {
            data.eval(tree);
            column.copy_from_slice(data.value(tree.len() - 1));
        }
        self.picks[self.count] = at;
        self.count += 1;
        true
    }

    fn fit(&mut self, arena: Arena, workspace: &Workspace, entrants: &mut [Entrant]) -> impl Iterator<Item = u32> + use<> {
        let rows = arena.workspaces.rows();
        let count = std::mem::take(&mut self.count);
        let picks = self.picks;
        let lane = |lane: usize| if lane < count { lane } else { 0 };
        let column = |k: usize| &workspace.work[lane(k) * rows..][..rows];
        let sums = |k: usize| entrants[picks[lane(k)] as usize].open.unwrap_or(Sums::Fused);
        let fits = if count == 1 {
            [workspace.data.fit(column(0), sums(0)); 4]
        } else {
            workspace.data.fit_four([column(0), column(1), column(2), column(3)], [sums(0), sums(1), sums(2), sums(3)])
        };
        for (&at, fit) in picks[..count].iter().zip(fits) {
            let entrant = &mut entrants[at as usize];
            (entrant.open, entrant.fit) = (None, fit);
        }
        picks.into_iter().take(count)
    }
}

fn settle(arena: Arena, pending: &mut Pending) -> Option<Level> {
    let Pending { entrants, open, late, .. } = pending;
    let mut workspace = arena.workspaces.take();
    let workspace = &mut *workspace;
    let mut lanes = Lanes::default();
    let first = (0..entrants.len()).find(|&at| {
        if entrants[at].open.is_some() {
            lanes.take(arena, workspace, entrants, at as u32, f64::INFINITY);
            lanes.fit(arena, workspace, entrants).for_each(drop);
        }
        Population::admits(&entrants[at].fit)
    })?;
    let first = entrants[first].slot;
    let enter = |ranking: &mut Ranking<u32>, entrant: &mut Entrant| {
        let Entrant { slot, open, fit, species: known } = entrant;
        if open.is_none() && Population::admits(fit) {
            ranking.offer(fit.loss, || *known.get_or_insert_with(|| species(&arena.models[*slot as usize].tree)), || *slot);
        }
    };
    let replay = |entrants: &mut [Entrant]| {
        let mut kept = Ranking::new();
        entrants.iter_mut().for_each(|entrant| enter(&mut kept, entrant));
        kept
    };
    let cutoff = |kept: &Ranking<u32>| kept.cutoff().unwrap_or(f64::INFINITY);
    let by_bound = |open: &mut Vec<u32>, entrants: &[Entrant]| {
        open.sort_unstable_by(|&a, &b| entrants[b as usize].fit.loss.total_cmp(&entrants[a as usize].fit.loss).then(b.cmp(&a)));
    };
    let mut kept = replay(entrants);
    open.clear();
    late.clear();
    let limit = cutoff(&kept);
    for (at, entrant) in entrants.iter().enumerate() {
        if entrant.open.is_some() {
            // A replay can loosen the cutoff. Keep these for that case, but
            // don't sort them until they could actually reach a lane.
            if entrant.fit.loss > limit {
                late.push(at as u32);
            } else {
                open.push(at as u32);
            }
        }
    }
    by_bound(open, entrants);
    loop {
        let mut fitted = false;
        loop {
            let limit = cutoff(&kept);
            while lanes.count < 4
                && let Some(at) = open.pop_if(|at| entrants[*at as usize].fit.loss <= limit)
            {
                if !lanes.take(arena, workspace, entrants, at, limit) {
                    late.push(at);
                }
            }
            if lanes.count == 0 {
                break;
            }
            for at in lanes.fit(arena, workspace, entrants) {
                enter(&mut kept, &mut entrants[at as usize]);
            }
            fitted = true;
        }
        if !fitted {
            return Some(Level { first, kept });
        }
        kept = replay(entrants);
        let limit = cutoff(&kept);
        let again = late.extract_if(.., |at| entrants[*at as usize].fit.loss <= limit);
        let before = open.len();
        open.extend(again);
        if open.len() != before {
            by_bound(open, entrants);
        }
    }
}

fn unit_moments(panel: &[Row], y: &[f64]) -> [Row; 3] {
    let mut sd = [0.0; LANES];
    let mut dd = [0.0; LANES];
    let mut dy = [0.0; LANES];
    for (row, &y) in panel.iter().zip(y) {
        for lane in 0..LANES {
            let d = row[lane];
            sd[lane] += d;
            dd[lane] = d.mul_add(d, dd[lane]);
            dy[lane] = d.mul_add(y, dy[lane]);
        }
    }
    [sd, dd, dy]
}

fn moments(panel: &[Row], w: &[f64], y: &[f64], f: &[f64]) -> [Row; 4] {
    let mut sd = [0.0; LANES];
    let mut dd = [0.0; LANES];
    let mut dy = [0.0; LANES];
    let mut df = [0.0; LANES];
    for (((row, &w), &y), &f) in panel.iter().zip(w).zip(y).zip(f) {
        for lane in 0..LANES {
            let d = row[lane] * w;
            sd[lane] += d;
            dd[lane] = d.mul_add(d, dd[lane]);
            dy[lane] = d.mul_add(y, dy[lane]);
            df[lane] = d.mul_add(f, df[lane]);
        }
    }
    [sd, dd, dy, df]
}

// Bound a whole panel before computing its four full-precision moments.
// Normalize the atom, target and fitted column to unit length and the
// weights to unit maximum. Scaling an atom cancels from dot²/ss; scaling
// the target divides the score by yy.
struct SpliceScreen {
    rows: [[f32; 3]; SCREEN_ROWS],
    constant: bool,
    residual_norm: f32,
    yy: f64,
}

impl SpliceScreen {
    // Keep even the unscaled products (including df²) away from overflow.
    const RANGE: std::ops::RangeInclusive<f64> = 1e-32..=1e32;

    fn new(w: &[f64], y: &[f64], f: &[f64], yy: f64, ff: f64, yf: f64) -> Option<Self> {
        let weight = w.iter().fold(0.0_f64, |hi, w| hi.max(w.abs()));
        let (target, norm) = (yy.sqrt(), ff.sqrt());
        if ![weight, target, norm].iter().all(|v| Self::RANGE.contains(v)) {
            return None;
        }
        let mut rows = [[0.0; 3]; SCREEN_ROWS];
        let (iw, iy, iff) = (1.0 / weight, 1.0 / target, 1.0 / norm);
        // The numerator after scaling is d·r, where d is the weighted
        // atom and r = y/√yy - (yf/√yy/√ff) f/√ff. Form r in f64 so
        // the f32 dot error scales with the residual, not the target.
        let correlation = yf / target / norm;
        let mut square = 0.0;
        for (((row, &w), &y), &f) in rows.iter_mut().zip(w).zip(y).zip(f) {
            let fit = f * iff;
            let residual = (-correlation).mul_add(fit, y * iy);
            square = residual.mul_add(residual, square);
            *row = [(w * iw) as f32, residual as f32, fit as f32];
        }
        let constant = w.iter().all(|&x| x == w[0]);
        Some(Self { rows, constant, residual_norm: square.sqrt().max(1.0 / 1024.0) as f32, yy })
    }

    // Alternate rows across two independent accumulators. The longest
    // reduction path is no deeper than a sequential sum. Keep this loop
    // separate from the cutoff comparisons for vectorization across atoms.
    #[inline(never)]
    fn paired(atoms: &[[[f32; LANES]; 2]], targets: &[[[f32; 3]; 2]]) -> [[f32; LANES]; 4] {
        let mut sd = [[0.0; LANES]; 2];
        let mut dd = sd;
        let mut dr = sd;
        let mut df = sd;
        for (pair, weights) in atoms.iter().zip(targets) {
            for j in 0..2 {
                let [w, r, f] = weights[j];
                for i in 0..LANES {
                    let d = pair[j][i] * w;
                    sd[j][i] += d;
                    dd[j][i] = d.mul_add(d, dd[j][i]);
                    dr[j][i] = d.mul_add(r, dr[j][i]);
                    df[j][i] = d.mul_add(f, df[j][i]);
                }
            }
        }
        let join = |[a, b]: [[f32; LANES]; 2]| std::array::from_fn(|i| a[i] + b[i]);
        [join(sd), join(dd), join(dr), join(df)]
    }

    // A common nonzero weight cancels. Its sign affects none of the
    // squared terms, and the column already has unit norm.
    #[inline(never)]
    fn constant(&self, bank: &Bank, panel: usize) -> [[f32; LANES]; 4] {
        let mut dr = [[0.0; LANES]; 4];
        let mut df = dr;
        for (atoms, query) in bank.screen_panel(panel).as_chunks::<4>().0.iter().zip(self.rows.as_chunks::<4>().0) {
            for j in 0..4 {
                let [_, r, f] = query[j];
                for i in 0..LANES {
                    dr[j][i] = atoms[j][i].mul_add(r, dr[j][i]);
                    df[j][i] = atoms[j][i].mul_add(f, df[j][i]);
                }
            }
        }
        let join = |[a, b, c, d]: [[f32; LANES]; 4]| std::array::from_fn(|i| (a[i] + b[i]) + (c[i] + d[i]));
        let sd = std::array::from_fn(|i| (bank.unit[panel][0][i] / bank.norms[panel][i]) as f32);
        [sd, [1.0; LANES], join(dr), join(df)]
    }

    fn competitive(&self, bank: &Bank, panel: usize, limit: f32) -> bool {
        if !bank.screenable[panel] {
            return true;
        }
        let [sd, dd, dr, df] = if self.constant {
            self.constant(bank, panel)
        } else {
            Self::paired(bank.screen_panel(panel).as_chunks::<2>().0, self.rows.as_chunks::<2>().0)
        };
        // With m = 4*n eps32, Cauchy-Schwarz bounds the f32 errors in
        // df and sd/√n by m√dd, in dd by m*dd, and in dr by m√dd‖r‖.
        // Allow 8m*dd for the two squared terms and subtraction, and
        // double the dr margin. The 1/1024 floor leaves > 1e5 n eps64
        // for the original f64 reductions and forming r even at r = 0.
        // Requiring dd > 1e-18 keeps the squared margin normal in f32.
        // Cancellation, ties and invalid moments require the exact scan.
        let margin = 4.0 * bank.rows as f32 * f32::EPSILON;
        let inv = 1.0 / bank.rows as f32;
        let mut loses = true;
        for i in 0..LANES {
            let lower = dd[i] * (1.0 - 8.0 * margin) - sd[i] * sd[i] * inv - df[i] * df[i];
            let upper = dr[i].abs() + 2.0 * margin * self.residual_norm * dd[i].sqrt();
            loses &= (dd[i] > 1e-18) & (upper * upper < limit * lower);
        }
        !loses
    }
}

fn splice(bank: &Bank, workspace: &mut Workspace, m: &Model, at: usize, mode: usize, mut found: Lot) {
    let t = &m.tree;
    if mode != 0 {
        let gain = usize::from(mode == 2 && at + 1 != t.len());
        if t.len() + 1 + mode + gain > NODES || t.params() == PARAMS {
            return;
        }
    }
    let Workspace { data, work, weight, .. } = workspace;
    data.eval(t);
    let root = at + 1 == t.len();
    if !root {
        data.reverse(t);
    }
    let n = data.rows();
    let y = data.target();
    let z = data.value(t.len() - 1);
    let u = data.value(at);
    let f = &mut work[..n];
    let w: Option<&[f64]> = if root {
        // The root edits add a column or multiply it by the output.
        f.copy_from_slice(z);
        (mode == 2).then_some(z)
    } else {
        let adjoint = data.adjoint(at);
        if mode == 0 {
            for (((f, &z), &u), &w) in f.iter_mut().zip(z).zip(u).zip(adjoint) {
                *f = (-u).mul_add(w, z);
            }
        } else {
            f.copy_from_slice(z);
        }
        if mode == 2 {
            for ((weight, &w), &u) in weight.iter_mut().zip(adjoint).zip(u) {
                *weight = w * u;
            }
            Some(&weight[..n])
        } else {
            Some(adjoint)
        }
    };
    let rows = n as f64;
    let level = sum(f) / rows;
    let (mut ff, mut yf) = (0.0, 0.0);
    for (f, &y) in f.iter_mut().zip(y) {
        *f -= level;
        ff = f.mul_add(*f, ff);
        yf = y.mul_add(*f, yf);
    }
    if !(ff > 1e-20 * m.fit.variance) {
        return;
    }
    let f = &*f;
    let branch = t.branch(at);
    let (mut best, mut k) = (0.0, 0.0);
    let mut selected = None;
    let (max_nodes, max_params) =
        if mode == 0 { (NODES + branch.len() - t.len(), PARAMS + branch.params() - t.params()) } else { (NODES - t.len() - mode, PARAMS - t.params() - 1) };
    let fits = |c: &Column| c.nodes <= max_nodes && c.params <= max_params;
    let weighted = w.filter(|w| w.iter().any(|&value| value != 1.0));
    let screen = if bank.normalized.is_empty() {
        None
    } else {
        const UNIT: [f64; SCREEN_ROWS] = [1.0; SCREEN_ROWS];
        SpliceScreen::new(weighted.unwrap_or(&UNIT[..n]), y, f, data.target_square(), ff, yf)
    };
    let mut limit = 0.0;
    for (start, columns, panel) in bank.panels(max_nodes) {
        if !columns.iter().any(fits) || screen.as_ref().is_some_and(|s| !s.competitive(bank, start / LANES, limit)) {
            continue;
        }
        let [sd, dd, dy, df] = if let Some(w) = weighted {
            moments(panel, w, y, f)
        } else {
            let [sd, dd, dy] = bank.unit[start / LANES];
            let mut df = [0.0; LANES];
            for (row, &f) in panel.iter().zip(f) {
                for lane in 0..LANES {
                    df[lane] = row[lane].mul_add(f, df[lane]);
                }
            }
            [sd, dd, dy, df]
        };
        for (lane, c) in columns.iter().enumerate() {
            if !fits(c) {
                continue;
            }
            let (sd, dd, dy, df) = (sd[lane], dd[lane], dy[lane], df[lane]);
            let ss = dd - sd * sd / rows - df * df / ff;
            let dot = dy - df * yf / ff;
            if !(ss > dd * 1e-12 && dot * dot > best * ss) {
                continue;
            }
            let slope = dot / ss;
            let base = (-df).mul_add(slope, yf) / ff;
            if base != 0.0 && (slope / base).is_finite() {
                best = slope * dot;
                if let Some(s) = &screen {
                    limit = (best / s.yy) as f32;
                }
                selected = Some(start + lane);
                k = slope / base;
            }
        }
    }
    let Some(selected) = selected else { return };
    if k == 0.0 {
        return;
    }
    let mut b = bank.atom(selected).tree;
    match mode {
        1 => b = branch.binary(&b, Op::Add, k),
        2 => {
            b = branch.binary(&b.unary(Op::Shift, 1.0 / k), Op::Mul, 1.0);
            if at != t.len() - 1 {
                b = b.unary(Op::Gain, k);
            }
        }
        _ => {
            found.offer(data, &trim(t.replace(at, &b)), Sums::Blocked);
            b = b.unary(Op::Gain, k);
        }
    }
    found.offer(data, &trim(t.replace(at, &b)), Sums::Blocked);
}

fn pursuit(bank: &Bank, workspace: &mut Workspace, m: Option<&Model>, residual: &[f64], op: Op, mut found: Lot) {
    let (max_nodes, max_params) = match m {
        Some(m) => (NODES - m.tree.len() - 1, PARAMS - m.tree.params() - 1),
        None => (NODES, PARAMS),
    };
    let wrap = usize::from(op != Op::Var);
    if max_nodes < 1 + 2 * wrap || max_params < wrap {
        return;
    }
    let Workspace { data, work, .. } = workspace;
    let n = data.rows();
    for (r, &y) in work[..n].iter_mut().zip(residual) {
        *r = match op {
            Op::Root => y * y,
            Op::Inv => 1.0 / y,
            Op::Cube => y.cbrt(),
            _ => y,
        };
    }
    project::<TERMS>(bank, work, max_nodes, |size, basis, coeff, shift, _, _| {
        let mut a = bank.atom(basis[0]).tree;
        for h in 1..size {
            a = a.binary(&bank.atom(basis[h]).tree, Op::Add, coeff[h] / coeff[0]);
        }
        if !valid(&a) || a.len() + 2 * wrap > max_nodes || a.params() + wrap > max_params {
            return false;
        }
        let more = a.len() + 2 * wrap + 2 <= max_nodes && a.params() + wrap < max_params;
        if op != Op::Var {
            a = a.unary(Op::Shift, shift / coeff[0]);
            if op == Op::Root && coeff[0] < 0.0 {
                a = a.unary(Op::Gain, -1.0);
            }
            if !valid(&a) {
                return false;
            }
            if op == Op::Root {
                data.eval(&a);
                let lo = min_value(data.value(a.len() - 1));
                if lo < 0.0 {
                    a = a.unary(Op::Shift, 1e-5 - lo);
                }
            }
            a = a.unary(op, 1.0);
        }
        if !valid(&a) {
            return false;
        }
        let Some(m) = m else {
            found.offer(data, &a, Sums::Blocked);
            return more;
        };
        let fit = data.eval_fit(&a, Sums::Fused);
        if !(fit.loss <= 1.0) {
            return more;
        }
        let z = data.value(a.len() - 1);
        let avg = sum(z) / n as f64;
        let (mut total, mut dot) = (0.0, 0.0);
        for (&r, &z) in residual.iter().zip(z) {
            total += r;
            dot = r.mul_add(z, dot);
        }
        let k = (-avg).mul_add(total, dot) / (fit.variance * m.fit.gain);
        found.offer(data, &m.tree.binary(&a, Op::Add, k), Sums::Blocked);
        more
    });
}

fn peel(shared: Shared, mut m: Model, snap: bool, residual: &mut [f64], slots: Slots) {
    if m.tree.params() == PARAMS || m.tree.len() + 2 > NODES || m.fit.gain == 0.0 {
        return;
    }
    if snap {
        m.tree = map_constants(&m.tree, |k| if (k - k.round()).abs() < 0.1 { k.round() } else { k });
        let gain = m.fit.gain * shared.scale;
        if (gain - gain.round()).abs() < 0.1 && gain.round() != 0.0 {
            m.fit.gain = gain.round() / shared.scale;
        }
    }
    let Shared { workspaces, bank, .. } = shared;
    let mut workspace = workspaces.take();
    let data = &mut workspace.data;
    data.eval(&m.tree);
    let f = data.value(m.tree.len() - 1);
    let y = data.target();
    let gain = m.fit.gain;
    if snap {
        let offset = shared.offset;
        for ((r, &y), &f) in residual.iter_mut().zip(y).zip(f) {
            *r = (-gain).mul_add(f, y) + offset;
        }
    } else {
        let bias = m.fit.bias;
        for ((r, &y), &f) in residual.iter_mut().zip(y).zip(f) {
            *r = (-gain).mul_add(f, y) - bias;
        }
    }
    let (m, residual) = (&m, &*residual);
    let lots = PURSUITS.into_iter().zip(slots.chunks(TERMS));
    if TERMS / 2 * bank.len() * workspaces.rows() < GRAIN {
        for (op, slots) in lots {
            pursuit(bank, &mut workspace, Some(m), residual, op, Lot::new(slots));
        }
        return;
    }
    drop(workspace);
    rayon::scope(|scope| {
        for (op, slots) in lots {
            scope.spawn(move |_| pursuit(bank, &mut workspaces.take(), Some(m), residual, op, Lot::new(slots)));
        }
    });
}

#[derive(Clone, Default)]
struct Harvest {
    source: Model,
    offers: Vec<Model>,
}

impl Harvest {
    fn replay(&self, m: &Model, slots: &mut Slots) -> bool {
        if self.source.fit.gain.to_bits() != m.fit.gain.to_bits()
            || self.source.fit.bias.to_bits() != m.fit.bias.to_bits()
            || !same_tree(&self.source.tree, &m.tree)
        {
            return false;
        }
        let count = self.offers.len();
        slots.models[..count].copy_from_slice(&self.offers);
        slots.tickets[..count].fill(Ticket::Fitted);
        true
    }

    fn remember(&mut self, m: &Model, models: &[Model], tickets: &[Ticket]) {
        self.source = *m;
        self.offers.clear();
        for (&ticket, model) in tickets.iter().zip(models) {
            if ticket == Ticket::Fitted {
                self.offers.push(*model);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Polish {
    model: Model,
    iterations: usize,
}

impl Polish {
    fn refines(&self) -> bool {
        self.iterations != 0 && self.model.tree.params() != 0 && self.model.fit.loss > 1e-27
    }
}

const TOGETHER: usize = 4;

fn refine(workspaces: &Workspaces, jobs: &mut [(u64, &mut Polish)]) {
    let mut leases: Vec<Lease> = (0..jobs.len().min(TOGETHER)).map(|_| workspaces.take()).collect();
    let mut lanes: Vec<&mut Data> = leases.iter_mut().map(|lease| &mut lease.data).collect();
    let mut models: Vec<(&mut Model, usize)> = jobs.iter_mut().map(|(_, polish)| (&mut polish.model, polish.iterations)).collect();
    refine_together(&mut lanes, &mut models);
}

struct Rounds {
    models: Vec<Model>,
    tickets: Vec<Ticket>,
    stamps: Vec<u64>,
    hood: usize,
    memory: Option<Memory>,
    chunk: usize,
    splicing: usize,
    recipes: Vec<Recipe>,
    splices: Vec<Splice>,
    residuals: Vec<f64>,
    pending: [Pending; LEVELS],
    levels: Vec<Level>,
    survivors: Vec<Polish>,
}

struct Memory {
    previous: [Tree; 2],
    harvests: Vec<[Harvest; 2]>,
    known: Table<Known>,
    refined: Table<Model>,
}

impl Memory {
    fn new() -> Self {
        Self { previous: [Tree::new(); 2], harvests: vec![Default::default(); LEVELS], known: Table::new(1 << 15), refined: Table::new(1 << 12) }
    }
}

impl Rounds {
    const PEELED: usize = PEELS * PURSUITS.len() * TERMS;
    const SPLICED: usize = SPLICES * PER_SPLICE;

    fn new(rows: usize, vars: usize, atoms: usize, remember: bool) -> Self {
        let hood = NODES * neighbours(vars);
        let slots = 2 * hood + Self::PEELED + Self::SPLICED + OFFSPRING;
        Self {
            models: vec![Model::default(); slots],
            tickets: vec![Ticket::Void; slots],
            stamps: vec![0; slots],
            hood,
            memory: remember.then(Memory::new),
            chunk: chunk(rows),
            splicing: GRAIN.div_ceil((rows * atoms).max(1)).clamp(1, SPLICES),
            recipes: vec![Recipe::NONE; OFFSPRING],
            splices: vec![Splice::default(); SPLICES],
            residuals: vec![0.0; PEELS * rows],
            pending: std::array::from_fn(|level| Pending { level, ..Pending::default() }),
            levels: Vec::new(),
            survivors: Vec::new(),
        }
    }

    fn slots(&mut self) -> Slots<'_> {
        Slots { models: &mut self.models, tickets: &mut self.tickets, stamps: &mut self.stamps }
    }

    fn settle(&mut self, workspaces: &Workspaces, extremes: Option<&Extremes>, count: usize) {
        let Self { models, tickets, pending, levels, .. } = self;
        for (slot, (ticket, model)) in tickets[..count].iter().zip(&*models).enumerate() {
            let slot = slot as u32;
            let entrant = match *ticket {
                Ticket::Void => continue,
                Ticket::Open(sums, loss) => Entrant { slot, open: Some(sums), fit: Fit { loss, ..Fit::default() }, species: None },
                Ticket::Fitted => Entrant { slot, open: None, fit: model.fit, species: None },
            };
            pending[cost(&model.tree)].entrants.push(entrant);
        }
        let arena = Arena { workspaces, models, extremes };
        let run = |group: &mut Pending| group.settled = settle(arena, group);
        if rayon::current_num_threads() == 1 {
            pending.iter_mut().filter(|group| !group.entrants.is_empty()).for_each(run);
        } else {
            // Start the busiest levels first. Only the queue changes order:
            // replay still sees slot order, and promotion uses the first admitted slot.
            let mut queue = pending.each_mut();
            queue.sort_unstable_by_key(|group| std::cmp::Reverse(group.level * group.entrants.len()));
            rayon::scope_fifo(|scope| {
                for group in queue.into_iter().filter(|group| !group.entrants.is_empty()) {
                    scope.spawn_fifo(move |_| run(group));
                }
            });
        }
        levels.clear();
        levels.extend(pending.iter_mut().filter_map(|group| group.settled.take()));
        levels.sort_unstable_by_key(|level| level.first);
        for Entrant { slot, open, fit, .. } in pending.iter_mut().flat_map(|group| group.entrants.drain(..)) {
            let slot = slot as usize;
            if let Some(sums) = open {
                tickets[slot] = Ticket::Open(sums, fit.loss);
            } else {
                models[slot].fit = fit;
                tickets[slot] = Ticket::fitted(&fit);
            }
        }
    }
}

pub(crate) struct Island<'d, 'a> {
    workspaces: &'d Workspaces<'a>,
    offset: f64,
    scale: f64,
    rng: &'d mut Mt19937_64,
    vars: Vec<Tree>,
    bank: Bank,
    seen: HashSet<u64>,
    pop: Population,
}

impl<'d, 'a> Island<'d, 'a> {
    pub(crate) fn new(workspaces: &'d Workspaces<'a>, offset: f64, scale: f64, rng: &'d mut Mt19937_64) -> Self {
        let bank = Bank::new(workspaces.rows());
        Self { workspaces, offset, scale, rng, vars: Vec::new(), bank, seen: HashSet::new(), pop: Population::new() }
    }

    pub(crate) fn into_bank(self) -> Bank {
        self.bank
    }

    pub(crate) fn population(&self) -> &Population {
        &self.pop
    }

    fn atoms(&mut self, listed: &[Tree]) {
        let workspaces = self.workspaces;
        let rows = workspaces.rows();
        let mut measured = vec![(Fit::default(), 0.0); listed.len()];
        let room = self.bank.room(listed.len());
        let chunk = chunk(rows);
        listed.par_chunks(chunk).zip(room.par_chunks_mut(chunk * rows)).zip(measured.par_chunks_mut(chunk)).for_each(|((trees, room), measured)| {
            let mut workspace = workspaces.take();
            for ((tree, slot), measured) in trees.iter().zip(room.chunks_exact_mut(rows)).zip(measured) {
                *measured = measure(&mut workspace.data, tree, slot);
            }
        });
        let pop = &mut self.pop;
        self.bank.settle(listed.iter().zip(&measured).map(|(tree, &(fit, mean))| {
            if !(fit.loss <= 1.0) {
                return None;
            }
            pop.offer(tree, fit);
            Some(Atom { tree: *tree, mean, ss: fit.variance })
        }));
    }

    pub(crate) fn library(&mut self, imported: &[Tree], keep: impl Fn(&Atom) -> bool) {
        let workspaces = self.workspaces;
        {
            let workspace = workspaces.take();
            for (j, column) in workspaces.columns().iter().enumerate() {
                if workspace.data.fit(column, Sums::Fused).loss <= 1.0 {
                    self.vars.push(Tree::var(j));
                }
            }
        }
        if self.vars.len() > VARIABLES {
            libcxx::shuffle(&mut self.vars, self.rng);
            self.vars.truncate(VARIABLES);
        }
        let mut listed = Vec::new();
        let seen = &mut self.seen;
        for a in &self.vars {
            list(seen, &mut listed, a);
            for op in [Op::Square, Op::Cube, Op::Inv, Op::Exp, Op::Sin, Op::Cos, Op::Root, Op::Log, Op::Abs, Op::Tanh] {
                list(seen, &mut listed, &a.unary(op, 1.0));
            }
            for op in [Op::Root, Op::Log] {
                list(seen, &mut listed, &a.unary(Op::Abs, 1.0).unary(op, 1.0));
            }
            for op in [Op::Square, Op::Inv] {
                list(seen, &mut listed, &a.unary(Op::Square, 1.0).unary(op, 1.0));
            }
            list(seen, &mut listed, &a.unary(Op::Gain, -1.0).unary(Op::Exp, 1.0));
        }
        self.atoms(&listed);
        listed.clear();
        let seen = &mut self.seen;
        let single = self.bank.len();
        for (i, a) in self.vars.iter().enumerate() {
            for j in 0..single {
                let b = self.bank.atom(j).tree;
                if b.len() == 1 && b.genes()[0].k == a.genes()[0].k {
                    continue;
                }
                let u = a.binary(&b, Op::Mul, 1.0);
                let v = a.binary(&b, Op::Div, 1.0);
                list(seen, &mut listed, &u);
                if v.len() == 3 || v.genes()[v.len() - 2].op == Op::Square {
                    list(seen, &mut listed, &v);
                }
            }
            for b in &self.vars[..i] {
                for t in
                    [a.binary(b, Op::Mul, 1.0), a.binary(b, Op::Add, 1.0), a.binary(b, Op::Add, -1.0), a.binary(b, Op::Div, 1.0), b.binary(a, Op::Div, 1.0)]
                {
                    list(seen, &mut listed, &t);
                    for op in [Op::Sin, Op::Cos, Op::Square, Op::Abs, Op::Inv] {
                        list(seen, &mut listed, &t.unary(op, 1.0));
                    }
                }
                let product = a.binary(b, Op::Mul, 1.0);
                for c in &self.vars {
                    list(seen, &mut listed, &product.binary(c, Op::Div, 1.0));
                    if c.genes()[0].k <= b.genes()[0].k {
                        list(seen, &mut listed, &product.binary(c, Op::Mul, 1.0));
                    }
                }
            }
        }
        self.atoms(&listed);

        let rows = workspaces.rows();
        // Domain checks on leaf edits reuse the same input across generations.
        self.bank.input_minima = workspaces.columns().iter().map(|column| min_value(&column[..rows])).collect();
        let fresh: Vec<bool> = imported.iter().map(|tree| valid(tree) && self.seen.insert(species(tree))).collect();
        let mut entered = vec![((Fit::default(), 0.0), Model::default()); imported.len()];
        let room = self.bank.room(imported.len());
        imported.par_iter().zip(&fresh).zip(room.par_chunks_mut(rows)).zip(&mut entered).with_max_len(1).for_each_init(
            || workspaces.take(),
            |workspace, (((tree, &fresh), slot), (measured, model))| {
                if fresh {
                    *measured = measure(&mut workspace.data, tree, slot);
                }
                *model = Model::new(*tree);
                workspace.data.refine(model, 22);
            },
        );
        let pop = &mut self.pop;
        self.bank.settle(imported.iter().zip(&entered).map(|(tree, &((fit, mean), model))| {
            let atom = (fit.loss <= 1.0).then(|| {
                pop.offer(tree, fit);
                Atom { tree: *tree, mean, ss: fit.variance }
            });
            pop.offer(&model.tree, model.fit);
            atom
        }));
        self.bank.pack(keep);
    }

    fn promote(&mut self, rounds: &mut Rounds) {
        let Rounds { models, levels, memory, survivors, .. } = rounds;
        survivors.clear();
        for level in levels.iter() {
            for (i, &slot) in level.kept.items().iter().enumerate() {
                let m = models[slot as usize];
                if i < 2 || pick(self.rng, 7) == 0 {
                    survivors.push(Polish { model: m, iterations: if i != 0 { 6 } else { 13 } });
                    if i == 0 && m.tree.params() < PARAMS {
                        let a = lift(self.rng, &m.tree);
                        if a.len() != m.tree.len() {
                            survivors.push(Polish { model: Model::new(a), iterations: 10 });
                        }
                    }
                } else {
                    survivors.push(Polish { model: m, iterations: 0 });
                }
            }
        }
        let mut refined = memory.as_mut().map(|memory| &mut memory.refined);
        let mut jobs: Vec<(u64, &mut Polish)> = Vec::with_capacity(survivors.len());
        for polish in survivors.iter_mut().filter(|polish| polish.refines()) {
            let stamp = stamp(&polish.model.tree, polish.iterations as u64);
            match refined.as_ref().and_then(|table| table.find(stamp)) {
                Some(&model) => polish.model = model,
                None => jobs.push((stamp, polish)),
            }
        }
        let workspaces = self.workspaces;
        if rayon::current_num_threads() == 1 {
            refine(workspaces, &mut jobs);
        } else {
            jobs.sort_unstable_by_key(|(_, p)| std::cmp::Reverse(p.iterations * p.model.tree.len()));
            rayon::scope_fifo(|scope| {
                for jobs in jobs.chunks_mut(TOGETHER) {
                    scope.spawn_fifo(move |_| refine(workspaces, jobs));
                }
            });
        }
        if let Some(table) = &mut refined {
            jobs.iter().for_each(|(stamp, polish)| table.insert(*stamp, polish.model));
        }
        for polish in survivors.iter() {
            self.pop.offer(&polish.model.tree, polish.model.fit);
        }
    }

    fn breed(&mut self, rounds: &mut Rounds, extremes: Option<&Extremes>) {
        let workspaces = self.workspaces;
        let Self { offset, scale, rng, vars, bank, pop, .. } = self;
        let (bank, pop, vars): (&Bank, &Population, &[Tree]) = (bank, pop, vars);
        let count = rounds.models.len();
        let Rounds { models, tickets, stamps, hood, memory, chunk, splicing, recipes, splices: planned, residuals, .. } = rounds;
        let (mut previous, harvests, known) = match memory {
            Some(Memory { previous, harvests, known, .. }) => (Some(previous), Some(&harvests[..]), Some(&*known)),
            None => (None, None, None),
        };
        let shared = Shared { workspaces, pop, bank, vars, offset: *offset, scale: *scale, extremes, known };
        let leaders = pop.frontier(12);
        let last = leaders.len() - 1;
        let mut remember = [None; PEELS];
        let mut repeated = [None; PEELS];
        let fixed = count - OFFSPRING;
        tickets[2 * *hood..fixed].fill(Ticket::Void);
        let mut fresh = [true; 2];
        let slots = Slots { models, tickets, stamps };
        let (first, slots) = slots.split_at(*hood);
        let (second, slots) = slots.split_at(*hood);
        let (peeled, slots) = slots.split_at(Rounds::PEELED);
        let (spliced, brood) = slots.split_at(Rounds::SPLICED);
        rayon::scope_fifo(|scope| {
            let mut breeder = Breeder::new(rng, shared);
            let picked = [last, breeder.pick(leaders.len())];
            for ((k, slots), index) in [first, second].into_iter().enumerate().zip(picked) {
                let leader = &leaders[index].tree;
                fresh[k] = !previous.as_mut().is_some_and(|previous| reuse(&mut previous[k], leader));
                if fresh[k] {
                    scope.spawn_fifo(move |_| explore(shared, leader, slots));
                }
            }
            for (k, (residual, mut slots)) in residuals.chunks_mut(workspaces.rows()).zip(peeled.chunks(PURSUITS.len() * TERMS)).enumerate() {
                let index = if k != 0 { breeder.pick(leaders.len()) } else { last };
                let m = leaders[index];
                if !harvests.is_some_and(|harvests| harvests[cost(&m.tree)][k % 2].replay(&m, &mut slots)) {
                    // Snap and ordinary residuals are different requests, but
                    // drawing a leader twice in the same mode is not.
                    if let Some(first) = (0..k).find(|&j| j % 2 == k % 2 && remember[j] == Some(index)) {
                        repeated[k] = Some(first);
                        continue;
                    }
                    remember[k] = Some(index);
                    scope.spawn_fifo(move |_| peel(shared, m, k % 2 == 1, residual, slots));
                }
            }
            let mut k = 0;
            for (planned, slots) in planned.chunks_mut(*splicing).zip(spliced.chunks(*splicing * PER_SPLICE)) {
                for plan in planned.iter_mut() {
                    let model = if k < 4 {
                        leaders[last]
                    } else {
                        let parent = breeder.parent();
                        *breeder.member(parent)
                    };
                    let root = model.tree.len() - 1;
                    let at = if k == 0 { root } else { breeder.pick(model.tree.len()) };
                    let mode = if at == root { 1 + breeder.pick(2) } else { breeder.pick(3) };
                    *plan = Splice { model, at, mode };
                    k += 1;
                }
                scope.spawn_fifo(move |_| splices(shared, planned, slots));
            }
            for (recipes, slots) in recipes.chunks_mut(*chunk).zip(brood.chunks(*chunk)) {
                for recipe in recipes.iter_mut() {
                    let parent = breeder.parent();
                    *recipe = breeder.mutation(parent);
                }
                let recipes = &*recipes;
                scope.spawn_fifo(move |_| hatch(shared, recipes, slots));
            }
        });
        let (start, run) = (2 * *hood, PURSUITS.len() * TERMS);
        for (k, first) in repeated.into_iter().enumerate() {
            if let Some(first) = first {
                let from = start + first * run;
                let to = start + k * run;
                models.copy_within(from..from + run, to);
                tickets.copy_within(from..from + run, to);
            }
        }
        rounds.settle(workspaces, extremes, count);
        let Rounds { models, tickets, stamps, hood, memory: Some(memory), .. } = rounds else { return };
        for (k, index) in remember.into_iter().enumerate() {
            if let Some(index) = index {
                let m = &leaders[index];
                let slots = start + k * run..start + (k + 1) * run;
                memory.harvests[cost(&m.tree)][k % 2].remember(m, &models[slots.clone()], &tickets[slots]);
            }
        }
        let explored = [0..*hood, *hood..start].into_iter().zip(fresh).filter_map(|(slots, fresh)| fresh.then_some(slots));
        for slot in explored.chain(std::iter::once(fixed..count)).flatten() {
            if stamps[slot] != 0 {
                let ticket = tickets[slot];
                let fit = if ticket == Ticket::Fitted { models[slot].fit } else { Fit::default() };
                memory.known.insert(stamps[slot], Known { ticket, fit });
            }
        }
    }

    pub(crate) fn run(&mut self, imported: &[Tree], rounds: usize) {
        self.evolve(imported, rounds, true);
    }

    fn evolve(&mut self, imported: &[Tree], rounds: usize, accelerate: bool) {
        self.library(imported, |_| true);
        if self.pop.occupied().is_empty() || self.vars.is_empty() {
            return;
        }
        let workspaces = self.workspaces;
        self.bank.prepare_unit(workspaces.target());
        if accelerate {
            self.bank.prepare_projections();
        }
        let mut buffers = Rounds::new(workspaces.rows(), self.vars.len(), self.bank.len(), accelerate);
        let bank = &self.bank;
        let count = PURSUITS.len() * TERMS;
        let (slots, _) = buffers.slots().split_at(count);
        rayon::scope(|scope| {
            for (op, slots) in PURSUITS.into_iter().zip(slots.chunks(TERMS)) {
                scope.spawn(move |_| pursuit(bank, &mut workspaces.take(), None, workspaces.target(), op, Lot::new(slots)));
            }
        });
        buffers.settle(workspaces, None, count);
        self.promote(&mut buffers);
        let extremes = if accelerate { Extremes::new(workspaces) } else { None };
        for _ in 0..rounds {
            if self.pop.champion.fit.loss < 1e-24 {
                break;
            }
            self.breed(&mut buffers, extremes.as_ref());
            self.promote(&mut buffers);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_reductions_preserve_the_scalar_rounding_and_fused_tail() {
        let panel: [Row; 19] = std::array::from_fn(|i| std::array::from_fn(|j| ((17 * i + 31 * j) % 41) as f64 / 23.0 - 0.8));
        let w = panel.map(|row| row[0]);
        let y = panel.map(|row| row[1]);
        let f = panel.map(|row| row[2]);
        let dots = products(&panel, &y);
        let [sd, dd, dy, df] = moments(&panel, &w, &y, &f);
        let [s, q, p] = unit_moments(&panel, &y);
        for lane in 0..LANES {
            let column = panel.map(|row| row[lane]);
            let d: [f64; 19] = std::array::from_fn(|i| column[i] * w[i]);
            let reference = [dot_blocked(&y, &column), sum(&d), dot_fused(&d, &d), dot_fused(&d, &y), dot_fused(&d, &f)];
            let packed = [dots[lane], sd[lane], dd[lane], dy[lane], df[lane]];
            assert_eq!(packed.map(f64::to_bits), reference.map(f64::to_bits));
            let unit = [sum(&column), dot_fused(&column, &column), dot_fused(&column, &y)];
            assert_eq!([s[lane], q[lane], p[lane]].map(f64::to_bits), unit.map(f64::to_bits));
        }
    }

    #[test]
    fn pursuit_resolves_single_precision_ties_across_panels() {
        let mut target = [0.0; 19];
        target[..4].copy_from_slice(&[1.0, -1.0, 1.0, -1.0]);
        for scale in [1.0, 1e100, 1e-100] {
            let mut bank = Bank::new(target.len());
            let mut atoms = Vec::new();
            for (i, z) in bank.room(LANES + 1).chunks_exact_mut(target.len()).enumerate() {
                // Only the last column lacks an orthogonal perturbation
                // too small to distinguish in the single-precision score.
                let d = if i == LANES { 0.0 } else { 2.0_f64.powi(-25) };
                z[..4].copy_from_slice(&[1.0 + d, -1.0 + d, 1.0 - d, -1.0 - d].map(|x| x * scale));
                atoms.push(Some(Atom { tree: Tree::var(i), mean: 0.0, ss: dot_fused(z, z) }));
            }
            bank.settle(atoms.into_iter());
            bank.pack(|_| true);
            bank.prepare_unit(&target);
            bank.prepare_projections();
            let mut work = [0.0; 38];
            work[..target.len()].copy_from_slice(&target);
            let mut selected = None;
            project::<1>(&bank, &mut work, 1, |_, basis, _, _, _, _| {
                selected = Some(basis[0]);
                false
            });
            assert_eq!(selected, Some(LANES));
        }
    }

    #[test]
    fn pursuit_ignores_oversize_atoms_and_padding_after_filtering() {
        let mut bank = Bank::new(4);
        let count = LANES + 4;
        let target = [1.0, -1.0, 1.0, -1.0];
        let mut atoms = Vec::new();
        for (i, values) in bank.room(count).as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut tree = Tree::var(i);
            if i == 1 {
                tree = tree.unary(Op::Cube, 1.0);
            }
            values.copy_from_slice(if i == 1 || i == count - 1 {
                &target
            } else if i == LANES + 1 {
                &[1.0, -1.0, 0.0, 0.0]
            } else {
                &[1.0, 1.0, -1.0, -1.0]
            });
            atoms.push(Some(Atom { tree, mean: 0.0, ss: dot_fused(values, values) }));
        }
        bank.settle(atoms.into_iter());
        bank.pack(|atom| {
            let i = atom.tree.genes()[0].k as usize;
            i != 0 && i != count - 1
        });
        let mut work = [0.0; 8];
        work[..4].copy_from_slice(&target);
        let mut selected = None;
        project::<1>(&bank, &mut work, 1, |_, basis, _, _, _, _| {
            selected = Some(bank.atom(basis[0]).tree);
            false
        });
        assert_eq!(selected, Some(Tree::var(LANES + 1)));
    }

    fn evolve(threads: usize, accelerate: bool) -> (Population, u64) {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let a: Vec<_> = (0..127).map(|i| (i as f64 - 63.0) / 64.0).collect();
            let b: Vec<_> = (0..127).map(|i| (i * 43 % 127) as f64 / 128.0).collect();
            let mut y: Vec<_> = a.iter().zip(&b).map(|(&x, &z)| (1.7 * x).sin() + 0.3 * z * z + 0.005 * (z * 19.0).cos()).collect();
            let mean = sum(&y) / y.len() as f64;
            for value in &mut y {
                *value -= mean;
            }
            let x = [a, b];
            let workspaces = Workspaces::new(&y, &x);
            let mut rng = Mt19937_64::new(391);
            let mut island = Island::new(&workspaces, mean, 1.0, &mut rng);
            island.evolve(&[], 3, accelerate);
            (island.pop, rng.next_u64())
        })
    }

    #[test]
    fn ordered_survivors_and_next_draw_match_exhaustive_search() {
        let (reference, draw) = evolve(1, false);
        let compare = |a: &Model, b: &Model| {
            assert_eq!(a.tree, b.tree);
            for (a, b) in a.tree.genes().iter().zip(b.tree.genes()) {
                assert_eq!(a.k.to_bits(), b.k.to_bits());
            }
            let bits = |f: Fit| [f.loss, f.gain, f.bias, f.variance].map(f64::to_bits);
            assert_eq!(bits(a.fit), bits(b.fit));
        };
        for threads in [1, 3] {
            let (screened, next) = evolve(threads, true);
            assert_eq!(draw, next);
            assert_eq!(reference.occupied(), screened.occupied());
            compare(&reference.champion, &screened.champion);
            for (a, b) in reference.bins().iter().zip(screened.bins()) {
                assert_eq!(a.items().len(), b.items().len());
                for (a, b) in a.items().iter().zip(b.items()) {
                    compare(a, b);
                }
            }
        }
    }

    #[test]
    fn mapped_pursuit_keeps_the_winner_even_when_only_the_runner_up_fits() {
        let x = [vec![1.0, 3.0, 2.0, 4.0], vec![1.0, 2.0, 3.0, 4.0]];
        let residual: Vec<_> = x[1].iter().map(|&v| 1.0 / (v * v)).collect();
        let mean = sum(&residual) / 4.0;
        let y: Vec<_> = residual.iter().map(|v| v - mean).collect();
        let workspaces = Workspaces::new(&y, &x);
        let mut workspace = workspaces.take();
        let mut bank = Bank::new(4);
        let trees = [Tree::var(0), Tree::var(1).unary(Op::Square, 1.0)];
        let mut room = bank.room(2).as_chunks_mut::<4>().0.iter_mut();
        let atoms = trees.map(|tree| {
            let (fit, mean) = measure(&mut workspace.data, &tree, room.next().unwrap());
            Some(Atom { tree, mean, ss: fit.variance })
        });
        bank.settle(atoms.into_iter());
        bank.pack(|_| true);

        for free in [4, 5] {
            let mut m = Model::new(Tree::var(0));
            while m.tree.len() < NODES - free {
                m.tree = m.tree.unary(Op::Abs, 1.0);
            }
            m.fit.gain = 1.0;
            let mut models = [Model::default(); TERMS];
            let mut tickets = [Ticket::Void; TERMS];
            let mut stamps = [0; TERMS];
            let lot = Lot::new(Slots { models: &mut models, tickets: &mut tickets, stamps: &mut stamps });
            pursuit(&bank, &mut workspace, Some(&m), &residual, Op::Inv, lot);
            assert_eq!(tickets.iter().filter(|&&t| t == Ticket::Fitted).count(), usize::from(free == 5));
            if free == 5 {
                assert_eq!(models[0].tree.len(), NODES);
            }
        }
    }

    #[test]
    fn cached_parent_must_preserve_signed_zero() {
        let mut previous = Tree::var(0).unary(Op::Gain, 0.0).unary(Op::Inv, 1.0);
        let changed = Tree::var(0).unary(Op::Gain, -0.0).unary(Op::Inv, 1.0);
        assert!(!reuse(&mut previous, &changed));
        assert!(reuse(&mut previous, &changed));
    }
}
