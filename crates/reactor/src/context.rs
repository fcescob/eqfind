use eqfind_evolve::libcxx::{self, Mt19937_64};
use eqfind_evolve::{Data, Fit, Model, Op, Tree};
use rayon::prelude::*;

use crate::island::{Island, project};
use crate::population::{LEVELS, Population};
use crate::support::{cost, dot_blocked, head, map_constants, squares_blocked, std_max, std_min, sum};
use crate::workspace::Workspaces;

const VARIABLES: usize = 12;
const TERMS: usize = 12;
const SAMPLE: usize = 192;

#[derive(Clone, Copy)]
pub(crate) struct Context {
    pub(crate) base: Tree,
    pub(crate) combine: Op,
    pub(crate) map: Op,
    pub(crate) multiplier: f64,
    pub(crate) after: f64,
}

impl Default for Context {
    fn default() -> Self {
        Self { base: Tree::new(), combine: Op::Add, map: Op::Var, multiplier: 1.0, after: 0.0 }
    }
}

impl Context {
    fn transform(&self, z: f64) -> f64 {
        match self.map {
            Op::Root => z.sqrt(),
            Op::Exp => z.exp(),
            Op::Cos => z.cos(),
            Op::Square => z * z,
            _ => z,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Candidate {
    pub(crate) context: Context,
    pub(crate) model: Model,
    pub(crate) loss: f64,
    pub(crate) extra: Vec<(Tree, f64)>,
}

impl Candidate {
    pub(crate) fn score(&self) -> f64 {
        let mut size = cost(&self.model.tree) + cost(&self.context.base);
        for (tree, _) in &self.extra {
            size += 1 + cost(tree);
        }
        std_max(self.loss, 1e-24) * (size as f64).mul_add(0.004, 1.0)
    }
}

pub(crate) fn contexts(full: &mut Data, y: &[f64], scale: f64, archive: &Population) -> Vec<Context> {
    let rows = full.rows() as f64;
    let yy = full.target_square();
    let mut add = Context::default();
    let mut mul = Context::default();
    let mut additive = 0.3;
    let mut spread = f64::INFINITY;
    for model in archive.frontier(LEVELS) {
        if cost(&model.tree) > 10 || model.fit.loss > additive {
            continue;
        }
        let gain = model.fit.gain * scale;
        let k = gain.round();
        if k == 0.0 || (k - gain).abs() > 0.2 {
            continue;
        }
        let t = map_constants(&model.tree, |c| if (c - c.round()).abs() < 0.2 { c.round() } else { c });
        full.eval(&t);
        let z = full.value(t.len() - 1);
        let (mut ss, mut lo, mut hi) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
        for (&y, &z) in y.iter().zip(z) {
            let r = y.mul_add(scale, -(k * z));
            let unit = r / scale;
            ss = unit.mul_add(unit, ss);
            lo = std_min(lo, r);
            hi = std_max(hi, r);
        }
        let loss = ss / yy;
        if !(loss < additive) {
            continue;
        }
        let inverse = if lo > 0.0 {
            if lo < hi * 1e-5 { Op::Exp } else { Op::Root }
        } else if lo >= -1.0 - 1e-12 && hi <= 1.0 + 1e-12 {
            Op::Cos
        } else {
            continue;
        };
        additive = loss;
        add = Context { base: t, combine: Op::Add, map: inverse, multiplier: k, after: 0.0 };
    }
    let mut consider = |full: &mut Data, t: Tree, fused: bool| {
        full.eval(&t);
        let z = full.value(t.len() - 1);
        let k = if y[0] * z[0] < 0.0 { -1.0 } else { 1.0 };
        let (mut total, mut ss) = (0.0, 0.0);
        for (&y, &z) in y.iter().zip(z) {
            let ratio = y / (k * z);
            if !(ratio > 0.0 && ratio.is_finite()) {
                return;
            }
            let a = ratio.ln();
            total += a;
            ss = a.mul_add(a, ss);
        }
        let dispersion = (ss - total * total / rows) / rows;
        let size = cost(&t) as f64;
        let price = if fused { size.mul_add(0.07, dispersion) } else { dispersion + 0.07 * size };
        if price < spread {
            mul = Context { base: t, combine: Op::Mul, map: Op::Var, multiplier: k, after: 0.0 };
            spread = price;
        }
    };
    let d = full.columns().len().min(VARIABLES);
    for i in 0..d {
        let a = Tree::var(i);
        consider(full, a, false);
        consider(full, a.unary(Op::Inv, 1.0), false);
        consider(full, a.unary(Op::Cube, 1.0), false);
        for j in 0..d {
            if j == i {
                continue;
            }
            let b = Tree::var(j);
            consider(full, a.binary(&b, Op::Mul, 1.0), false);
            consider(full, a.binary(&b, Op::Div, 1.0), false);
            consider(full, a.binary(&b.unary(Op::Square, 1.0), Op::Mul, 1.0), true);
        }
    }
    let mut found = Vec::new();
    if !add.base.is_empty() {
        found.push(add);
        add.map = Op::Var;
        found.push(add);
    }
    if !mul.base.is_empty() {
        found.push(mul);
        mul.map = Op::Exp;
        found.push(mul);
    }
    found
}

fn rejected(tree: &Tree) -> bool {
    if tree.len() > 4 {
        return true;
    }
    for gene in tree.genes() {
        if matches!(gene.op, Op::Var | Op::Square | Op::Cube | Op::Mul) {
            continue;
        }
        if tree.len() == 2 && matches!(gene.op, Op::Sin | Op::Cos | Op::Abs | Op::Tanh) {
            continue;
        }
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn unfold(full: &Workspaces, y: &[f64], scale: f64, mut c: Context, base: &[f64], ratio: &[f64], rng: &mut Mt19937_64, answers: &mut Vec<Candidate>) {
    let n = full.rows();
    let rows = n as f64;
    let yy = full.target_square();
    let columns = full.columns();
    let bank = {
        let mut fit = Island::new(full, 0.0, scale, rng);
        fit.library(&[], |atom| !rejected(&atom.tree));
        fit.into_bank()
    };
    let mut goal = vec![0.0; n];
    let mut work = vec![0.0; (TERMS + 1) * n];
    let mean = sum(ratio) / rows;
    for ((work, goal), &ratio) in work.iter_mut().zip(&mut goal).zip(ratio) {
        *work = ratio * ratio;
        *goal = ratio - mean;
    }
    let mut linear = [0.0; TERMS];
    let additive = c.combine == Op::Add;
    let split = head(n);
    c.map = Op::Root;
    let mut root = Candidate { context: c, model: Model::default(), loss: 1.0, extra: Vec::new() };
    project::<TERMS>(&bank, &mut work, 4, |size, basis, coeff, mut shift, row, work| {
        let residual = &work[..n];
        let q = &work[size * n..(size + 1) * n];
        let proj = dot_blocked(q, &goal);
        for j in 0..size {
            linear[j] = proj.mul_add(row[j], linear[j]);
        }
        let (mut ss, mut dot) = (0.0, 0.0);
        for i in 0..split {
            let g = (-proj).mul_add(q[i], goal[i]);
            goal[i] = g;
            ss += g * g;
            dot += g * residual[i];
        }
        for i in split..n {
            let g = (-proj).mul_add(q[i], goal[i]);
            goal[i] = g;
            ss = g.mul_add(g, ss);
            dot = g.mul_add(residual[i], dot);
        }
        if !(ss > 0.0) {
            return false;
        }
        let b = dot / (ss * 2.0);
        let twice = b * 2.0;
        let loss = squares_blocked(n, |i| {
            let f = ratio[i] - b;
            let inner = twice.mul_add(goal[i], f.mul_add(f, -residual[i]));
            let child = b + inner.sqrt();
            let pred = if additive { base[i] + child } else { base[i] * child };
            y[i] - pred / scale
        }) / yy;
        if loss < root.loss {
            root.loss = loss;
            root.context.after = b;
            root.extra.clear();
            shift = b.mul_add(mean.mul_add(-2.0, b), shift);
            for j in 0..size {
                let atom = bank.atom(basis[j]);
                shift = (twice * linear[j]).mul_add(atom.mean, shift);
                let k = (-twice).mul_add(linear[j], coeff[j]);
                if j == 0 {
                    root.model = Model { tree: atom.tree, fit: Fit { loss, gain: k, bias: 0.0, variance: 0.0 } };
                } else {
                    root.extra.push((atom.tree, k));
                }
            }
            root.model.fit.bias = shift;
        }
        !(loss <= 1e-23)
    });
    if root.loss < 1.0 {
        let solved = root.loss < 1e-23;
        answers.push(root);
        if solved {
            return;
        }
    }
    if c.combine != Op::Mul {
        return;
    }

    let mut factor = base;
    let mut multiplier = 1.0;
    if c.base.len() > 1 {
        let a = c.base.branch(0);
        let z = &columns[a.genes()[0].k as usize][..n];
        let mut same_sign = true;
        for (&z, &y) in z.iter().zip(y) {
            same_sign &= c.multiplier * z * y > 0.0;
        }
        if same_sign {
            c.base = a;
            factor = z;
            multiplier = c.multiplier;
        }
    }
    for ((goal, &y), &factor) in goal.iter_mut().zip(y).zip(factor) {
        *goal = (y * scale / (multiplier * factor)).sqrt();
    }
    let mut best = 0.0;
    let mut start = None;
    for index in 0..bank.len() {
        let atom = bank.atom(index);
        let mut values = bank.values(index);
        let mut dot = 0.0;
        for (&goal, value) in goal[..split].iter().zip(&mut values) {
            dot += value.abs() * goal;
        }
        for (&goal, value) in goal[split..].iter().zip(values) {
            dot = value.abs().mul_add(goal, dot);
        }
        let score = dot * dot / (atom.mean * rows).mul_add(atom.mean, atom.ss);
        if score > best {
            start = Some(index);
            best = score;
        }
    }
    let Some(start) = start else { return };
    for (goal, value) in goal.iter_mut().zip(bank.values(start)) {
        *goal = goal.copysign(value);
    }
    c.map = Op::Square;
    let mut winner = Candidate { context: c, model: Model::default(), loss: 1.0, extra: Vec::new() };
    for _ in 0..10 {
        work[..n].copy_from_slice(&goal);
        project::<TERMS>(&bank, &mut work, 4, |size, basis, coeff, shift, _, work| {
            let loss = squares_blocked(n, |i| {
                let f = goal[i] - work[i];
                y[i] - f * (f * (multiplier * factor[i])) / scale
            }) / yy;
            if loss < winner.loss {
                winner.loss = loss;
                winner.model = Model { tree: bank.atom(basis[0]).tree, fit: Fit { loss, gain: coeff[0], bias: shift, variance: 0.0 } };
                winner.extra.clear();
                for j in 1..size {
                    winner.extra.push((bank.atom(basis[j]).tree, coeff[j]));
                }
            }
            loss > 1e-24
        });
        let mut changes = 0;
        for (goal, &fitted) in goal.iter_mut().zip(&work[..n]) {
            if *goal * (*goal - fitted) < 0.0 {
                *goal = -*goal;
                changes += 1;
            }
        }
        if changes == 0 || winner.loss <= 1e-24 {
            break;
        }
    }
    if winner.loss < 1.0 {
        answers.push(winner);
    }
}

pub(crate) fn conditioned(full: &Workspaces, y: &[f64], scale: f64, c: Context, rng: &mut Mt19937_64, answers: &mut Vec<Candidate>) {
    let n = full.rows();
    let yy = full.target_square();
    let columns = full.columns();
    let additive = c.combine == Op::Add;
    let mut workspace = full.take();
    workspace.data.eval(&c.base);
    let z = workspace.data.value(c.base.len() - 1);
    let mut base = vec![0.0; n];
    let mut latent = vec![0.0; n];
    let mut amplitude = 0.0;
    for (((base, latent), &z), &y) in base.iter_mut().zip(&mut latent).zip(z).zip(y) {
        *base = c.multiplier * z;
        let mut v = if additive { y.mul_add(scale, -*base) } else { y * scale / *base };
        match c.map {
            Op::Root => v *= v,
            Op::Exp => v = v.ln(),
            Op::Cos => v = v.clamp(-1.0, 1.0).acos(),
            _ => {}
        }
        *latent = v;
        amplitude = std_max(amplitude, v.abs());
    }
    drop(workspace);
    if !(amplitude > 0.0 && amplitude.is_finite()) {
        return;
    }
    if c.map == Op::Var {
        unfold(full, y, scale, c, &base, &latent, rng, answers);
        if answers.last().is_some_and(|answer| answer.loss < 1e-22) {
            return;
        }
    }
    for v in &mut latent {
        *v /= amplitude;
    }
    let center = sum(&latent) / n as f64;
    for v in &mut latent {
        *v -= center;
    }
    let truth = Workspaces::new(&latent, columns);
    if !(truth.target_square() > 0.0) {
        return;
    }
    let m = n.min(SAMPLE);
    let mut row: Vec<usize> = (0..n).collect();
    libcxx::shuffle(&mut row, rng);
    let row = &row[..m];
    let mut part: Vec<f64> = row.iter().map(|&r| latent[r]).collect();
    let cols: Vec<Vec<f64>> = columns.iter().map(|column| row.iter().map(|&r| column[r]).collect()).collect();
    let mean = sum(&part) / m as f64;
    for v in &mut part {
        *v -= mean;
    }
    let sample = Workspaces::new(&part, &cols);
    if !(sample.target_square() > 0.0) {
        return;
    }
    let mut island = Island::new(&sample, mean + center, amplitude, rng);
    island.run(&[], 38);
    let children: Vec<Model> = island.population().bins().iter().flat_map(|bin| bin.items().iter().take(3).copied()).collect();
    let recomposed: Vec<Option<Candidate>> = children
        .par_iter()
        .with_max_len(1)
        .map_init(
            || truth.take(),
            |workspace, &(mut model)| {
                let truth = &mut workspace.data;
                truth.refine(&mut model, 35);
                if !(model.fit.loss < 1.0) {
                    return None;
                }
                model.fit.gain *= amplitude;
                model.fit.bias = (model.fit.bias + center) * amplitude;
                truth.eval(&model.tree);
                let child = truth.value(model.tree.len() - 1);
                let Fit { gain, bias, .. } = model.fit;
                let mut loss = 0.0;
                for ((&child, &base), &y) in child.iter().zip(&base).zip(y) {
                    let value = c.transform(gain.mul_add(child, bias));
                    let pred = if additive { base + value } else { base * value };
                    let err = y - pred / scale;
                    loss = err.mul_add(err, loss);
                }
                (loss < yy).then(|| Candidate { context: c, model, loss: loss / yy, extra: Vec::new() })
            },
        )
        .collect();
    answers.extend(recomposed.into_iter().flatten());
}

fn snap(x: f64) -> f64 {
    let k = (x * 100.0).round() / 100.0;
    if (k - x).abs() < 1e-10 { k } else { x }
}

pub(crate) fn simplify(original: &mut Candidate, full: &mut Data, y: &[f64], scale: f64, v: &mut [f64]) {
    if original.loss > 1e-18 {
        return;
    }
    let mut a = original.clone();
    a.model.tree = map_constants(&a.model.tree, snap);
    let c = &mut a.context;
    let units = if c.base.is_empty() { scale } else { 1.0 };
    a.model.fit.gain = snap(a.model.fit.gain * units) / units;
    a.model.fit.bias = snap(a.model.fit.bias * units) / units;
    c.after = snap(c.after);
    let n = full.rows();
    let Fit { gain, bias, .. } = a.model.fit;
    full.eval(&a.model.tree);
    for (v, &z) in v.iter_mut().zip(full.value(a.model.tree.len() - 1)) {
        *v = gain.mul_add(z, bias);
    }
    for (tree, k) in &mut a.extra {
        *k = snap(*k * units) / units;
        full.eval(tree);
        for (v, &z) in v.iter_mut().zip(full.value(tree.len() - 1)) {
            *v = k.mul_add(z, *v);
        }
    }
    if !c.base.is_empty() {
        let additive = c.combine == Op::Add;
        full.eval(&c.base);
        for (v, &z) in v.iter_mut().zip(full.value(c.base.len() - 1)) {
            let b = c.multiplier * z;
            let f = c.transform(*v) + c.after;
            *v = (if additive { b + f } else { b * f }) / scale;
        }
    }
    let error = squares_blocked(n, |i| v[i] - y[i]);
    let yy = full.target_square();
    if error <= yy * std_max(1e-25, 1.05 * a.loss) {
        a.loss = error / yy;
        *original = a;
    }
}
