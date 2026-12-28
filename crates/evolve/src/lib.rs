#![forbid(unsafe_code)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod contract;
mod data;
pub mod formula;
pub mod libcxx;
mod refine;
mod search;
mod simd;
mod tree;

pub use data::{Data, Fit, Model, Sums, apply};
pub use refine::refine_together;
pub use tree::{Gene, NODES, Op, PARAMS, Tree, TreeError};

use data::std_max;
use libcxx::Mt19937_64;
use search::Search;

const RESULTS: usize = 8;

const SAMPLE: usize = 128;
const SEEDS: usize = 96;
const VARIABLES: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) tree: Tree,
    pub(crate) gain: f64,
    pub(crate) bias: f64,
    loss: f64,
}

pub(crate) fn discover(x: &[f64], y: &[f64], inputs: usize, seeds: &[Tree], seed: u64) -> Vec<Candidate> {
    let n = y.len();
    let d = inputs;

    let mut rng = Mt19937_64::new(seed);
    let mut row: Vec<usize> = (0..n).collect();
    libcxx::shuffle(&mut row, &mut rng);
    if let Some((low, high)) = libcxx::minmax_element_by(y, |a, b| a < b) {
        for (slot, extreme) in [low, high].into_iter().enumerate().take(n) {
            if let Some(at) = row.iter().position(|&r| r == extreme) {
                row.swap(slot, at);
            }
        }
    }
    let m = n.min(SAMPLE);
    let mut cols = vec![vec![0.0; n]; d];
    let mut target = vec![0.0; n];
    for (i, &r) in row.iter().enumerate() {
        target[i] = y[r];
        for (j, column) in cols.iter_mut().enumerate() {
            column[i] = x[r * d + j];
        }
    }
    let offset = target.iter().fold(0.0, |total, &value| total + value) / n as f64;
    for value in &mut target {
        *value -= offset;
    }
    let center = target[..m].iter().fold(0.0, |total, &value| total + value) / m as f64;
    let train: Vec<f64> = target[..m].iter().map(|&value| value - center).collect();

    let sample = Data::new(&train, &cols);
    if !(sample.target_square() > 0.0) {
        return Vec::new();
    }
    let mut vars: Vec<Tree> = Vec::new();
    for j in 0..d {
        if vars.iter().any(|v| cols[j] == cols[v.genes()[0].k as usize]) {
            continue;
        }
        if sample.fit(&cols[j], Sums::Fused).loss <= 1.0 {
            vars.push(Tree::var(j));
        }
    }
    if vars.is_empty() {
        return Vec::new();
    }
    if vars.len() > VARIABLES {
        libcxx::shuffle(&mut vars, &mut rng.clone());
        vars.truncate(VARIABLES);
    }
    let imported: Vec<Tree> = seeds.iter().filter(|tree| !tree.is_empty() && tree.params() <= PARAMS).take(SEEDS).copied().collect();

    let mut search = Search::new(sample, rng, vars);
    search.atoms(&imported);
    let parents = search.breed();

    let mut full = Data::new(&target, &cols);
    let mut matches: Vec<Model> = Vec::new();
    for mut model in parents {
        full.refine(&mut model, 24);
        if model.fit.loss < 1.0 && (matches.len() < RESULTS || model.fit.loss < 1e-24) {
            full.prune(&mut model);
        }
        if model.fit.loss < 1e-24 {
            for j in 0..model.tree.len() {
                let gene = model.tree.genes()[j];
                if !gene.op.is_parameter() {
                    continue;
                }
                let old = gene.k;
                let simple = (2.0 * old).round() / 2.0;
                if simple == old || (simple - old).abs() > 1e-10 {
                    continue;
                }
                *model.tree.constant_mut(j) = simple;
                let fit = full.eval_fit(&model.tree, Sums::Fused);
                if fit.loss < std_max(1e-28, model.fit.loss * 1.1) {
                    model.fit = fit;
                } else {
                    *model.tree.constant_mut(j) = old;
                }
            }
        }
        if model.fit.loss < 1.0 {
            matches.push(model);
        }
    }
    libcxx::sort_by(&mut matches, |a, b| a.rank(0.01) < b.rank(0.01));

    let mut found: Vec<Candidate> = Vec::with_capacity(RESULTS);
    for model in &matches {
        let loss = model.fit.loss;
        let mut duplicate = false;
        for previous in &found {
            duplicate |= (loss - previous.loss).abs() < 1e-7f64.mul_add(loss, 1e-24);
        }
        if duplicate {
            continue;
        }
        found.push(Candidate { tree: model.tree, gain: model.fit.gain, bias: model.fit.bias + offset, loss });
        if found.len() == RESULTS {
            break;
        }
    }
    found
}
