use std::hash::Hasher;
use std::ops::Range;

use rustc_hash::FxHasher;

use crate::refine::{LANES, Refinement, fit_lanes, prune};
use crate::simd::{F2, M2};
use crate::tree::{NODES, Op, PARAMS, Tree};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sums {
    Blocked,
    Fused,
}

impl Sums {
    fn head(self, rows: usize) -> usize {
        match self {
            Sums::Blocked => whole_blocks(rows, 4),
            Sums::Fused => 0,
        }
    }
}

#[inline]
pub(crate) fn whole_blocks(rows: usize, block: usize) -> usize {
    rows - rows % block
}

#[inline]
pub(crate) fn phases(rows: usize, head: usize) -> [(Range<usize>, bool); 2] {
    [(0..head, false), (head..rows, true)]
}

#[inline(always)]
pub(crate) fn add_product(fused: bool, a: f64, b: f64, sum: f64) -> f64 {
    if fused { a.mul_add(b, sum) } else { sum + a * b }
}

#[inline]
pub(crate) fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[inline(never)]
pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
    x.sin_cos()
}

#[inline]
fn sum(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |total, &value| total + value)
}

#[inline]
pub(crate) fn inner_product(a: &[f64], b: &[f64], block: usize) -> f64 {
    let rows = a.len().min(b.len());
    let mut total = 0.0;
    for (range, fused) in phases(rows, whole_blocks(rows, block)) {
        for (&a, &b) in a[range.clone()].iter().zip(&b[range]) {
            total = add_product(fused, a, b, total);
        }
    }
    total
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub loss: f64,
    pub gain: f64,
    pub bias: f64,
    pub variance: f64,
}

impl Default for Fit {
    fn default() -> Self {
        Self::with_loss(2.0)
    }
}

impl Fit {
    pub(crate) const fn with_loss(loss: f64) -> Self {
        Self { loss, gain: 0.0, bias: 0.0, variance: 0.0 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Model {
    pub tree: Tree,
    pub fit: Fit,
}

impl Model {
    pub fn new(tree: Tree) -> Self {
        Self { tree, fit: Fit::default() }
    }

    pub fn rank(&self, penalty: f64) -> f64 {
        std_max(self.fit.loss, 1e-24) * penalty.mul_add(complexity(&self.tree), 1.0)
    }
}

#[inline]
pub(crate) fn complexity(tree: &Tree) -> f64 {
    tree.len() as f64 + 1.5 * tree.params() as f64
}

#[derive(Clone, Debug)]
pub(crate) struct Feature {
    pub(crate) tree: Tree,
    pub(crate) values: Vec<f64>,
    pub(crate) mean: f64,
    pub(crate) ss: f64,
    pub(crate) dot: f64,
    pub(crate) yyz: f64,
    pub(crate) yzz: f64,
}

pub struct Data<'a> {
    m: usize,
    y: &'a [f64],
    yy: f64,
    values: Vec<f64>,
    deriv: Vec<f64>,
    x: &'a [Vec<f64>],
    held: Held,
    transforms: Vec<Transform>,
    scratch: Scratch,
}

struct Held {
    len: usize,
    ops: [Op; NODES],
    bits: [u64; NODES],
}

impl Held {
    const EMPTY: Self = Self { len: 0, ops: [Op::Var; NODES], bits: [0; NODES] };

    fn gene(&self, j: usize) -> (Op, f64) {
        (self.ops[j], f64::from_bits(self.bits[j]))
    }
}

#[inline(always)]
fn operand<'v>(values: &'v [f64], x: &'v [Vec<f64>], m: usize, (op, k): (Op, f64), j: usize) -> &'v [f64] {
    if op == Op::Var { &x[k as usize][..m] } else { &values[j * m..(j + 1) * m] }
}

struct Transform {
    key: Held,
    values: Vec<f64>,
}

impl Transform {
    fn apply(cache: &mut Vec<Self>, held: &Held, range: Range<usize>, input: &[f64], out: &mut [f64], fill: impl FnOnce(&mut [f64])) {
        if cache.is_empty() {
            let slots = (1024 * 1024 / size_of_val(out)).min(1024);
            if slots == 0 {
                return fill(out);
            }
            cache.resize_with(slots, || Self { key: Held::EMPTY, values: Vec::new() });
        }
        let j = range.end - 1;
        let mut hash = FxHasher::default();
        hash.write_u64(input[0].to_bits());
        hash.write_u64(held.bits[j]);
        hash.write_u8(held.ops[j].code());
        let slot = hash.finish() as usize % cache.len();
        let Self { key, values } = &mut cache[slot];
        let ops = &held.ops[range.clone()];
        let bits = &held.bits[range];
        if key.len == ops.len() && key.ops[..key.len] == *ops && key.bits[..key.len] == *bits {
            out.copy_from_slice(values);
            return;
        }
        fill(out);
        key.len = ops.len();
        key.ops[..key.len].copy_from_slice(ops);
        key.bits[..key.len].copy_from_slice(bits);
        values.clear();
        values.extend_from_slice(out);
    }
}

#[derive(Default)]
struct Scratch {
    jac: Vec<[f64; 2]>,
    power: Vec<f64>,
    logs: Vec<Vec<f64>>,
}

impl<'a> Data<'a> {
    pub fn new(y: &'a [f64], x: &'a [Vec<f64>]) -> Self {
        let m = y.len();
        assert!(x.iter().all(|column| column.len() >= m), "every input column needs a value per target row");
        Self {
            m,
            y,
            yy: inner_product(y, y, 4),
            values: vec![0.0; NODES * m],
            deriv: vec![0.0; NODES * m],
            x,
            held: Held::EMPTY,
            transforms: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    pub fn rows(&self) -> usize {
        self.m
    }

    pub fn target(&self) -> &'a [f64] {
        self.y
    }

    pub fn target_square(&self) -> f64 {
        self.yy
    }

    pub fn columns(&self) -> &'a [Vec<f64>] {
        self.x
    }

    pub fn value(&self, j: usize) -> &[f64] {
        operand(&self.values, self.x, self.m, self.held.gene(j), j)
    }

    pub fn adjoint(&self, j: usize) -> &[f64] {
        &self.deriv[j * self.m..(j + 1) * self.m]
    }

    pub fn eval(&mut self, t: &Tree) {
        // The first slots cache compound bases for one refinement. Variable
        // logs after them stay valid across trees on the same data.
        self.scratch.logs.iter_mut().take(PARAMS).for_each(Vec::clear);
        self.evaluate(t, true);
    }

    pub(crate) fn evaluate(&mut self, t: &Tree, cache: bool) {
        let m = self.m;
        let genes = t.genes();
        let mut changed_end = 0;
        for (j, gene) in genes.iter().enumerate() {
            let k = gene.k;
            if j >= self.held.len || self.held.ops[j] != gene.op || self.held.bits[j] != k.to_bits() {
                self.held.ops[j] = gene.op;
                self.held.bits[j] = k.to_bits();
                changed_end = j + 1;
            } else if changed_end <= j + 1 - gene.span as usize {
                continue;
            }
            if gene.op == Op::Var {
                continue;
            }
            let (lower, upper) = self.values.split_at_mut(j * m);
            let z = &mut upper[..m];
            let read = |j: usize| operand(lower, self.x, m, (genes[j].op, genes[j].k), j);
            let b = read(j - 1);
            let a = if gene.op.is_binary() { read(j - 1 - genes[j - 1].span as usize) } else { b };
            match gene.op {
                Op::Power | Op::Log | Op::Exp | Op::Sin | Op::Cos | Op::Tanh if cache && m >= 32 => {
                    let range = j + 1 - gene.span as usize..j + 1;
                    Transform::apply(&mut self.transforms, &self.held, range, b, z, |z| unary(z, b, gene.op, k));
                }
                op => apply(z, op, k, a, b),
            }
        }
        self.held.len = genes.len();
    }

    pub fn reverse(&mut self, t: &Tree) {
        self.backprop(t, &[true; NODES]);
    }

    pub(crate) fn backprop(&mut self, t: &Tree, active: &[bool; NODES]) {
        let m = self.m;
        let genes = t.genes();
        let n = genes.len();
        self.deriv[(n - 1) * m..n * m].fill(1.0);
        for j in (1..n).rev() {
            let gene = genes[j];
            if !active[j] || gene.op == Op::Var {
                continue;
            }
            let k = gene.k;
            let (lower, upper) = self.deriv.split_at_mut(j * m);
            let w = &upper[..m];
            let read = |j: usize| operand(&self.values, self.x, m, (genes[j].op, genes[j].k), j);
            let z = read(j);
            let u = read(j - 1);
            if gene.op.is_binary() {
                let left = j - 1 - genes[j - 1].span as usize;
                let (lower, b) = lower.split_at_mut((j - 1) * m);
                if active[left] {
                    let a = &mut lower[left * m..(left + 1) * m];
                    match gene.op {
                        Op::Add => a.copy_from_slice(w),
                        Op::Mul => map2(a, w, u, |w, u| w * u),
                        _ => map2(a, w, u, |w, u| w / u),
                    }
                }
                if active[j - 1] {
                    match gene.op {
                        Op::Add => map(b, w, |w| w * k),
                        Op::Mul => map2(b, w, read(left), |w, v| w * v),
                        _ => map3(b, w, z, u, |w, z, u| w * (-z / u)),
                    }
                }
                continue;
            }
            if !active[j - 1] {
                continue;
            }
            let b = &mut lower[(j - 1) * m..];
            match gene.op {
                Op::Shift => b.copy_from_slice(w),
                Op::Gain => map(b, w, |w| w * k),
                Op::Power => map3(b, w, z, u, |w, z, u| w * (k * z / u)),
                Op::Square => map2(b, w, u, |w, u| w * (2.0 * u)),
                Op::Cube => map2(b, w, u, |w, u| w * (3.0 * u * u)),
                Op::Inv => map2(b, w, z, |w, z| w * (-z * z)),
                Op::Root => map2(b, w, z, |w, z| w * (0.5 / z)),
                Op::Log => map2(b, w, u, |w, u| w * (1.0 / u)),
                Op::Exp => map2(b, w, z, |w, z| w * z),
                Op::Sin => map2(b, w, u, |w, u| w * u.cos()),
                Op::Cos => map2(b, w, u, |w, u| w * -u.sin()),
                Op::Tanh => map2(b, w, z, |w, z| w * (-z).mul_add(z, 1.0)),
                Op::Abs => map2(b, w, u, |w, u| w * f64::from(i32::from(u > 0.0) - i32::from(u < 0.0))),
                Op::Var | Op::Add | Op::Mul | Op::Div => {}
            }
        }
    }

    pub fn fit(&self, z: &[f64], sums: Sums) -> Fit {
        let m = self.m;
        let z = &z[..m];
        let y = self.y;
        let rows = m as f64;
        let mean = sum(z) / rows;
        if !mean.is_finite() {
            return Fit::default();
        }
        let (mut ss, mut dot) = (0.0, 0.0);
        for (range, fused) in phases(m, sums.head(m)) {
            for (&z, &y) in z[range.clone()].iter().zip(&y[range]) {
                let u = z - mean;
                ss = add_product(fused, u, u, ss);
                dot = add_product(fused, u, y, dot);
            }
        }
        if !(ss > 1e-28 * rows * mean * mean && ss.is_finite()) {
            return Fit::default();
        }
        let gain = dot / ss;
        let mut loss = 1.0 - gain * dot / self.yy;
        if loss < 1e-5 {
            loss = 0.0;
            for (range, fused) in phases(m, whole_blocks(m, 8)) {
                for (&z, &y) in z[range.clone()].iter().zip(&y[range]) {
                    let r = (-gain).mul_add(z - mean, y);
                    loss = add_product(fused, r, r, loss);
                }
            }
            loss /= self.yy;
        }
        Fit { loss, gain, bias: -mean * gain, variance: ss }
    }

    pub fn fit_four(&self, z: [&[f64]; LANES], sums: [Sums; LANES]) -> [Fit; LANES] {
        fit_lanes(self.y, self.yy, z, sums)
    }

    pub fn eval_fit(&mut self, t: &Tree, sums: Sums) -> Fit {
        self.eval(t);
        self.fit(self.value(t.len() - 1), sums)
    }

    pub(crate) fn feature(&mut self, t: &Tree, sums: Sums) -> Option<Feature> {
        if t.is_empty() {
            return None;
        }
        let fit = self.eval_fit(t, sums);
        if !(fit.loss <= 1.0) {
            return None;
        }
        Some(self.capture(t, &fit, sums))
    }

    pub(crate) fn capture(&self, t: &Tree, fit: &Fit, sums: Sums) -> Feature {
        let m = self.m;
        let z = self.value(t.len() - 1);
        let (mut yyz, mut yzz) = (0.0, 0.0);
        for (range, fused) in phases(m, sums.head(m)) {
            for (&y, &z) in self.y[range.clone()].iter().zip(&z[range]) {
                let yz = y * z;
                yyz = add_product(fused, y, yz, yyz);
                yzz = add_product(fused, z, yz, yzz);
            }
        }
        Feature { tree: *t, values: z.to_vec(), mean: sum(z) / self.m as f64, ss: fit.variance, dot: fit.variance * fit.gain, yyz, yzz }
    }

    pub fn refine(&mut self, model: &mut Model, iterations: usize) {
        let mut run = Refinement::start(self, *model, iterations, None);
        while let Some(sums) = run.pending() {
            let fit = self.fit(self.value(run.root()), sums);
            run.resume(self, fit);
        }
        if let Some(refined) = run.outcome() {
            *model = refined;
        }
    }

    pub(crate) fn normal_equations(&mut self, model: &Model, ix: &[usize], normal: &mut [[f64; PARAMS + 1]; PARAMS], scale: &mut [f64; PARAMS]) -> bool {
        match ix.len() {
            1 => self.assemble::<1, 1>(model, ix, normal, scale),
            2 => self.assemble::<2, 1>(model, ix, normal, scale),
            3 => self.assemble::<3, 2>(model, ix, normal, scale),
            4 => self.assemble::<4, 2>(model, ix, normal, scale),
            5 => self.assemble::<5, 3>(model, ix, normal, scale),
            6 => self.assemble::<6, 3>(model, ix, normal, scale),
            _ => self.assemble::<7, 4>(model, ix, normal, scale),
        }
    }

    fn assemble<const P: usize, const H: usize>(
        &mut self,
        model: &Model,
        ix: &[usize],
        normal: &mut [[f64; PARAMS + 1]; PARAMS],
        scale: &mut [f64; PARAMS],
    ) -> bool {
        const { assert!(H == P.div_ceil(2)) };
        let m = self.m;
        let rows = m as f64;
        let head = whole_blocks(m, 8);
        let genes = model.tree.genes();
        let root = genes.len() - 1;
        let Fit { gain, bias, variance, .. } = model.fit;
        let mean = -bias / gain;

        let Scratch { jac, power, logs } = &mut self.scratch;
        if jac.is_empty() {
            jac.resize(PARAMS.div_ceil(2) * m, [0.0; 2]);
        }
        let (values, x) = (&self.values[..], self.x);
        let read = |j: usize| operand(values, x, m, (genes[j].op, genes[j].k), j);
        let z = read(root);
        for (c, &j) in ix[..P].iter().enumerate() {
            if genes[j].op != Op::Power {
                continue;
            }
            if power.len() != PARAMS * m {
                power.resize(PARAMS * m, 0.0);
            }
            let out = &mut power[c * m..(c + 1) * m];
            let (u, v) = (read(j - 1), read(j));
            // In postfix order the base is fixed if the preceding parameter
            // lies outside its span. Only the exponent changes on trial steps.
            if c == 0 || ix[c - 1] < j - genes[j - 1].span as usize {
                let column = if genes[j - 1].op == Op::Var { PARAMS + genes[j - 1].k as usize } else { c };
                if logs.len() <= column {
                    logs.resize(column + 1, Vec::new());
                }
                if logs[column].is_empty() {
                    logs[column].extend(u.iter().map(|u| u.ln()));
                }
                map2(out, v, &logs[column], |v, log| v * log);
            } else {
                map2(out, v, u, |v, u| v * u.ln());
            }
        }
        let (jac, _) = jac[..H * m].as_chunks_mut::<H>();

        let mut shift = [[false; 2]; H];
        let columns: [_; P] = std::array::from_fn(|c| {
            let j = ix[c];
            let w = &self.deriv[j * m..(j + 1) * m];
            let a = match genes[j].op {
                Op::Shift => {
                    shift[c / 2][c % 2] = true;
                    None
                }
                Op::Power => Some(&power[c * m..(c + 1) * m]),
                _ => Some(read(j - 1)),
            };
            (w, a)
        });
        let split = if shift.iter().flatten().any(|&v| v) { head } else { 0 };
        let shift = shift.map(M2::new);
        let mut unfused = [F2::zero(); H];
        let (mut total, mut dot) = ([F2::zero(); H], [F2::zero(); H]);
        // Pack whole rows while accumulating their projection. Only shifts
        // need the unfused dot product, and only before the scalar tail.
        for (range, fused) in phases(m, split) {
            for i in range {
                let column = |c: usize| {
                    if c >= P {
                        return 0.0;
                    }
                    let (w, a) = columns[c];
                    let value = gain * w[i];
                    a.map_or(value, |a| value * a[i])
                };
                let h = F2::splat(z[i] - mean);
                for k in 0..H {
                    let pair = [column(2 * k), column(2 * k + 1)];
                    jac[i][k] = pair;
                    let value = F2::load(&pair);
                    total[k] = total[k] + value;
                    dot[k] = value.mul_add(h, dot[k]);
                    if !fused {
                        unfused[k] = unfused[k] + value * h;
                    }
                }
            }
            if !fused {
                for k in 0..H {
                    dot[k] = F2::select(shift[k], unfused[k], dot[k]);
                }
            }
        }
        let offset = total.map(|total| total / F2::splat(rows));
        let slope = dot.map(|dot| dot / F2::splat(variance));

        // Accumulate the diagonal with the lower triangle. The last pair
        // can have a spare lane; no product or reduction mixes the lanes.
        let mut cross = [[F2::zero(); H]; P];
        let mut rhs = [F2::zero(); H];
        for (range, fused) in phases(m, head) {
            let add = |a: F2, b: F2, sum| if fused { a.mul_add(b, sum) } else { sum + a * b };
            for ((row, &z), &y) in jac[range.clone()].iter().zip(&z[range.clone()]).zip(&self.y[range]) {
                let h = z - mean;
                let t = F2::splat((-gain).mul_add(h, y));
                let h = F2::splat(h);
                let pairs: [F2; H] = std::array::from_fn(|k| F2::load(&row[k]) - slope[k].mul_add(h, offset[k]));
                for k in 0..H {
                    rhs[k] = add(pairs[k], t, rhs[k]);
                }
                for c in 0..P {
                    let column = F2::splat(pairs[c / 2].array()[c % 2]);
                    for k in 0..=c / 2 {
                        cross[c][k] = add(column, pairs[k], cross[c][k]);
                    }
                }
            }
        }
        let cross = cross.map(|row| row.map(F2::array));
        let ss: [f64; P] = std::array::from_fn(|c| cross[c][c / 2][c % 2]);
        let rhs: [f64; P] = std::array::from_fn(|c| rhs[c / 2].array()[c % 2]);
        if !(0..P).all(|c| ss[c].is_finite() && rhs[c].is_finite()) {
            return false;
        }

        for c in 0..P {
            scale[c] = 1.0 / (ss[c] + 1e-28).sqrt();
            for a in 0..c {
                let entry = cross[c][a / 2][a % 2] * scale[c] * scale[a];
                normal[c][a] = entry;
                normal[a][c] = entry;
            }
            normal[c][c] = ss[c] * scale[c] * scale[c];
            normal[c][P] = rhs[c] * scale[c];
        }
        true
    }

    pub fn prune(&mut self, model: &mut Model) {
        prune(&mut [self], model);
    }
}

#[inline(always)]
pub fn apply(z: &mut [f64], op: Op, k: f64, a: &[f64], b: &[f64]) {
    match op {
        Op::Var => z.copy_from_slice(b),
        Op::Add => map2(z, a, b, |a, b| k.mul_add(b, a)),
        Op::Mul => map2(z, a, b, |a, b| a * b),
        Op::Div => map2(z, a, b, |a, b| a / b),
        _ => unary(z, b, op, k),
    }
}

#[inline]
pub(crate) fn unary(z: &mut [f64], b: &[f64], op: Op, k: f64) {
    match op {
        Op::Shift => map(z, b, |b| b + k),
        Op::Gain => map(z, b, |b| b * k),
        Op::Square => map(z, b, |b| b * b),
        Op::Cube => map(z, b, |b| b * b * b),
        Op::Inv => map(z, b, |b| 1.0 / b),
        Op::Root => map(z, b, f64::sqrt),
        Op::Power => map(z, b, |b| if b > 0.0 { b.powf(k) } else { f64::NAN }),
        Op::Log => map(z, b, f64::ln),
        Op::Exp => map(z, b, f64::exp),
        Op::Sin => map(z, b, f64::sin),
        Op::Cos => map(z, b, f64::cos),
        Op::Tanh => map(z, b, f64::tanh),
        Op::Abs => map(z, b, f64::abs),
        _ => unreachable!(),
    }
}

#[inline(always)]
fn map(out: &mut [f64], a: &[f64], f: impl Fn(f64) -> f64) {
    for (out, &a) in out.iter_mut().zip(a) {
        *out = f(a);
    }
}

#[inline(always)]
fn map2(out: &mut [f64], a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) {
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *out = f(a, b);
    }
}

#[inline(always)]
fn map3(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64], f: impl Fn(f64, f64, f64) -> f64) {
    for (((out, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
        *out = f(a, b, c);
    }
}

#[test]
fn transformed_branches_distinguish_signed_zero_after_a_shared_first_row() {
    let mut x = [vec![-0.0; 64]];
    x[0][0] = 1.0;
    let mut data = Data::new(&[0.0; 64], &x);
    for shift in [-0.0_f64, 0.0, -0.0] {
        let tree = Tree::var(0).unary(Op::Shift, shift).unary(Op::Sin, 1.0);
        data.eval(&tree);
        assert_eq!(data.value(2)[1].to_bits(), shift.to_bits());
    }
}

#[test]
fn singular_derivatives_do_not_poison_the_next_odd_width_fit() {
    let x = [(0..19).map(|i| i as f64 / 12.0).collect::<Vec<_>>()];
    let mut y: Vec<_> = x[0].iter().map(|x| (1.3 * x).sin()).collect();
    let mean = sum(&y) / y.len() as f64;
    y.iter_mut().for_each(|y| *y -= mean);
    let mut data = Data::new(&y, &x);
    // The square root is finite at zero, but its shift derivative is infinite.
    let singular = Tree::var(0).unary(Op::Gain, 1.0).unary(Op::Shift, 0.0).unary(Op::Root, 1.0);
    data.refine(&mut Model::new(singular), 1);
    let mut model = Model::new(Tree::var(0).unary(Op::Gain, 0.9).unary(Op::Sin, 1.0));
    let mut fresh = model;
    let initial = data.eval_fit(&model.tree, Sums::Blocked);
    Data::new(&y, &x).refine(&mut fresh, 6);
    data.refine(&mut model, 6);
    assert!(model.fit.loss < initial.loss);
    assert_eq!(model.fit, fresh.fit);
    assert_eq!(model.tree, fresh.tree);
}

#[test]
fn power_gradients_reset_when_a_workspace_changes_base() {
    let x = [(1..=31).map(|i| i as f64 / 20.0).collect::<Vec<_>>()];
    let mut y: Vec<_> = x[0].iter().map(|x| x.powf(3.75)).collect();
    let mean = sum(&y) / y.len() as f64;
    y.iter_mut().for_each(|y| *y -= mean);
    let model = |op| Model::new(Tree::var(0).unary(op, 1.0).unary(Op::Power, 1.0));
    let mut data = Data::new(&y, &x);
    data.refine(&mut model(Op::Square), 1);
    let mut reused = model(Op::Cube);
    let mut fresh = reused;
    data.refine(&mut reused, 1);
    Data::new(&y, &x).refine(&mut fresh, 1);
    assert_eq!(reused.tree, fresh.tree);
    assert_eq!(reused.fit, fresh.fit);
}
