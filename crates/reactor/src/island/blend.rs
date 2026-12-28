use std::collections::HashSet;

use eqfind_evolve::libcxx::Mt19937_64;
use eqfind_evolve::{Data, Model, NODES, Op, PARAMS, Tree};

use super::{Bank, fit_basis, lift, spectrum, stamp};
use crate::context::{Candidate, Context};
use crate::population::Population;
use crate::support::{cost, dot_fused, sum, valid};

const TERMS: usize = 8;

struct Term {
    tree: Tree,
    mean: f64,
    norm: f64,
    free: f64,
}

// A direction's value is the error removed after refitting the other
// coefficients, not just its correlation with the residual. Accumulate in
// independent lanes across observations; QR itself uses the original sums.
fn dot(z: &[f64], mean: f64, v: &[f64]) -> f64 {
    let (a, tail) = z.as_chunks::<8>();
    let (b, rest) = v.as_chunks::<8>();
    let mut dots = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            dots[i] += (a[i] - mean) * b[i];
        }
    }
    tail.iter().zip(rest).fold(sum(&dots), |s, (&a, &b)| (a - mean).mul_add(b, s))
}

// A frequency or exponent tuned for a whole model can be quite wrong for
// a residual. Add its projections back before fitting the isolated branch,
// then compare directions after removing the same subspace again.
fn retune(term: &mut Term, data: &mut Data, previous: &[f64], values: &mut [f64], rng: &mut Mt19937_64) {
    let n = values.len();
    let mut tree = lift(rng, &term.tree);
    if tree.params() == 0 && tree.len() < NODES && values.iter().all(|&x| x + term.mean > 0.0) {
        tree = tree.unary(Op::Power, 1.0);
    }
    let (r, basis) = previous.split_at(n);
    let corr = dot_fused(values, r);
    let mut goal = vec![0.0; n.next_multiple_of(spectrum::LANES)];
    goal[..n].copy_from_slice(r);
    for q in basis.chunks_exact(n) {
        let c = corr / term.free * dot_fused(values, q);
        for (u, &v) in goal.iter_mut().zip(q) {
            *u = c.mul_add(v, *u);
        }
    }
    let wave = spectrum::profile(&term.tree, values, term.mean, &goal, 0.9 * corr * corr / term.free);
    if tree.params() == 0 && wave.is_none() {
        return;
    }
    let mut work = Data::new(&goal[..n], data.columns());
    let mut trial = Model::new(tree);
    work.refine(&mut trial, 20);
    if let Some(tree) = wave {
        let mut harmonic = Model::new(tree);
        work.refine(&mut harmonic, 14);
        if harmonic.fit.loss < trial.fit.loss {
            trial = harmonic;
        }
    }
    if !Population::admits(&trial.fit) {
        return;
    }
    work.eval(&trial.tree);
    let z = work.value(trial.tree.len() - 1);
    let mean = sum(z) / n as f64;
    let norm = trial.fit.variance;
    let free = basis.chunks_exact(n).fold(norm, |s, q| s - dot(z, mean, q).powi(2));
    if free > 1e-8 * norm && dot(z, mean, r).powi(2) / free > corr * corr / term.free {
        for (v, &x) in values.iter_mut().zip(z) {
            *v = x - mean;
        }
        *term = Term { tree: trial.tree, mean, norm, free };
    }
}

pub(crate) fn recombine(data: &mut Data, pop: &Population, bank: &Bank, offset: f64, rng: &mut Mt19937_64, answers: &mut Vec<Candidate>) {
    let Some(top) = answers.iter().min_by(|a, b| a.score().total_cmp(&b.score())) else { return };
    if top.loss < 1e-22 {
        return;
    }
    let n = data.rows();
    let yy = data.target_square();
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    let mut add = |tree: Tree| {
        if seen.insert(stamp(&tree, 0)) {
            terms.push(Term { tree, mean: 0.0, norm: 0.0, free: 0.0 });
        }
    };
    // Anchor to the all-row incumbent. Give each complexity level a
    // comparable donor budget, preserving distinct short building blocks.
    add(top.model.tree);
    let elites = pop.bins().iter().enumerate().flat_map(|(level, bin)| bin.items().iter().take(((NODES + PARAMS) / level.max(1)).max(3)));
    for m in answers.iter().map(|a| &a.model).chain(elites) {
        add(m.tree);
        for (i, g) in m.tree.genes().iter().enumerate() {
            if g.span <= 10 && !matches!(g.op, Op::Shift | Op::Gain) {
                add(m.tree.branch(i));
            }
        }
    }
    for atom in &bank.atoms {
        if cost(&atom.tree) <= 4 {
            add(atom.tree);
        }
    }
    let mut work = vec![0.0; (TERMS + 1) * n];
    work[..n].copy_from_slice(data.target());
    let mut room = 2 * (NODES + PARAMS);
    // The first pass measures every donor. Reuse those columns in later
    // projections; retuned donors leave the pool. Cap storage on large tables.
    let cached = terms.len().min((4 << 20) / size_of_val(data.target()));
    let mut cache = Vec::with_capacity(n * cached);
    let choose = |j: usize, prev: &[f64], values: &mut [f64]| {
        let mut best = 0.0;
        let mut picked = None;
        for (i, a) in terms.iter_mut().enumerate() {
            if a.tree.len() >= room || (j > 0 && !(a.free > 0.0)) {
                continue;
            }
            let z = if j > 0 && i < cached {
                &cache[i * n..][..n]
            } else {
                data.eval(&a.tree);
                let z = data.value(a.tree.len() - 1);
                if i < cached {
                    cache.extend_from_slice(z);
                }
                z
            };
            if j == 0 {
                a.mean = sum(z) / n as f64;
                a.norm = z.iter().map(|x| (x - a.mean).powi(2)).sum();
                a.free = a.norm;
                if !(a.norm > 1e-28 * n as f64 * a.mean * a.mean && a.norm.is_finite()) {
                    a.free = 0.0;
                    continue;
                }
            } else {
                a.free -= dot(z, a.mean, &prev[j * n..]).powi(2);
                if !(a.free > 1e-8 * a.norm) {
                    a.free = 0.0;
                    continue;
                }
            }
            if j == 0 && i != 0 {
                continue;
            }
            let price = 1.0 + 0.02 * cost(&a.tree) as f64;
            let score = dot(z, a.mean, &prev[..n]).powi(2) / (a.free * price);
            if score > best {
                best = score;
                picked = Some(i);
            }
        }
        let i = picked?;
        let a = &mut terms[i];
        let z = if i < cached {
            &cache[i * n..][..n]
        } else {
            data.eval(&a.tree);
            data.value(a.tree.len() - 1)
        };
        for (v, &z) in values.iter_mut().zip(z) {
            *v = z - a.mean;
        }
        if j != 0 {
            retune(a, data, prev, values, rng);
        }
        a.free = 0.0;
        room = room.saturating_sub(a.tree.len() + 1);
        Some((i, a.mean, a.norm))
    };

    // Leave-one-out residuals for the linear projection penalize corrections
    // that rely on a single high-leverage observation. Keep just one child.
    let mut leverage = vec![1.0 / n as f64; n];
    let mut risk = f64::INFINITY;
    let mut child = None;
    fit_basis::<TERMS>(n, &mut work, choose, |size, basis, coeff, shift, _, w| {
        let mut cv = 0.0;
        let mut concentration = 0.0;
        for ((h, &q), &r) in leverage.iter_mut().zip(&w[size * n..]).zip(w) {
            *h += q * q;
            concentration += (q * q).powi(2);
            cv += (r / (1.0 - *h).max(1e-6)).powi(2);
        }
        // A correction supported by fewer than two effective observations
        // has no out-of-sample evidence, even if its raw residual vanishes.
        if size > 1 && concentration > 0.5 {
            return false;
        }
        let loss = dot_fused(&w[..n], &w[..n]) / yy;
        if size == 1 {
            risk = cv.min(top.loss * yy);
        } else if cv < risk && loss < top.loss {
            risk = cv;
            child = Some((size, *basis, *coeff, shift + offset, loss));
        }
        loss > 1e-24
    });
    let Some((size, ids, coeff, bias, loss)) = child else { return };
    let tree = |i: usize| &terms[ids[i]].tree;
    let mut joined = *tree(0);
    for i in 1..size {
        joined = joined.binary(tree(i), Op::Add, coeff[i] / coeff[0]);
    }
    if valid(&joined) {
        let mut model = Model::new(joined);
        data.refine(&mut model, 25);
        if model.fit.loss < loss {
            model.fit.bias += offset;
            answers.push(Candidate { context: Context::default(), model, loss: model.fit.loss, extra: Vec::new() });
            return;
        }
    }
    // Test the actual uncentered sum: cancellations in real units can make
    // it less accurate than the projected residual suggests.
    let prediction = &mut work[..n];
    prediction.fill(bias);
    for (i, &weight) in coeff[..size].iter().enumerate() {
        data.eval(tree(i));
        for (z, &v) in prediction.iter_mut().zip(data.value(tree(i).len() - 1)) {
            *z = weight.mul_add(v, *z);
        }
    }
    let loss = prediction.iter().zip(data.target()).map(|(&z, &y)| (z - (y + offset)).powi(2)).sum::<f64>() / yy;
    if !(loss < top.loss) {
        return;
    }
    let mut model = Model::new(*tree(0));
    model.fit.gain = coeff[0];
    model.fit.bias = bias;
    let extra = (1..size).map(|i| (*tree(i), coeff[i])).collect();
    answers.push(Candidate { context: Context::default(), model, loss, extra });
}

#[test]
fn disjoint_interactions_survive_the_tree_limit_and_output_scaling() {
    use eqfind_core::{Mat, values};
    use eqfind_evolve::Sums;
    use eqfind_evolve::formula::decode_program;

    // Seven orthogonal products require 27 instructions when summed.
    let columns: Vec<Vec<f64>> = (0..7).map(|j| (0..128).map(|i| if i & (1 << j) == 0 { 1.0 } else { -1.0 }).collect()).collect();
    let mut y = vec![0.0; 128];
    let mut terms = Vec::new();
    for j in 0..7 {
        let k = (j + 1) % 7;
        terms.push(Tree::var(j).binary(&Tree::var(k), Op::Mul, 1.0));
        for (i, v) in y.iter_mut().enumerate() {
            *v += (j + 1) as f64 * columns[j][i] * columns[k][i];
        }
    }
    let mut data = Data::new(&y, &columns);
    let mut pop = Population::new();
    for tree in terms {
        pop.offer(&tree, data.eval_fit(&tree, Sums::Fused));
    }
    let model = pop.champion;
    let mut answers = vec![Candidate { context: Context::default(), model, loss: model.fit.loss, extra: Vec::new() }];
    recombine(&mut data, &pop, &Bank::new(y.len()), 3.0, &mut Mt19937_64::new(73), &mut answers);
    let scale = 1024.0;
    let answer = crate::emit(answers.iter().min_by(|a, b| a.score().total_cmp(&b.score())).unwrap(), scale);
    let expr = decode_program(answer.program, answer.gain, answer.bias, 0.0, scale).unwrap();
    let result = values(&expr, &Mat::from_cols(&columns));
    assert!(result.iter().zip(&y).all(|(&z, &v)| (z - scale * (v + 3.0)).abs() < 1e-8));
}
