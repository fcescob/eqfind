mod features;
mod model;
mod numeric;
mod support;

use std::sync::LazyLock;

use eqfind_core::Mat;
use eqfind_core::linalg;

pub use features::{Error, RANKS, Tokens, cut_tokens, cuts};
pub use model::{Model, ModelError, forward};

use numeric::{argsort32, pairwise_sum32, softmax32};

static CUT: LazyLock<Model> =
    LazyLock::new(|| Model::from_bytes(include_bytes!("../algebra_cut.npz")).expect("embedded algebra_cut.npz is a valid checkpoint"));

fn cut_logits(logits: &[f32], d: usize) -> Vec<f32> {
    let pairs = cuts(d);
    let rows = 2 * pairs.len();
    let width = logits.len().checked_div(rows).unwrap_or(0);
    assert!(rows > 0 && width >= 5 && logits.len() == rows * width, "logits do not match the cuts of {d} inputs");
    let mut joint = Vec::with_capacity(4 * pairs.len() + 1);
    for ((a, b), pair) in pairs.iter().zip(logits.chunks_exact(2 * width)) {
        let (first, second) = pair.split_at(width);
        for (slot, &(r, s)) in RANKS.iter().enumerate() {
            let mirrored = [0, 2, 1, 3][slot];
            let value = (first[slot] + second[mirrored]) * 0.5;
            joint.push(if r < a.len() && s < b.len() { value } else { -1e4 });
        }
    }
    let count = rows as f32;
    let none: Vec<f32> = logits.chunks_exact(width).map(|row| row[4]).collect();
    joint.push(pairwise_sum32(&none) / count);
    joint
}

#[derive(Debug, Clone, PartialEq)]
pub struct Proposal {
    pub axes: (Vec<usize>, Vec<usize>),
    pub dimensions: (usize, usize),
    pub mass: f64,
}

fn tempered(values: &[f32], temperature: f32) -> Vec<f32> {
    let mut p: Vec<f32> = values.iter().map(|&v| v / temperature).collect();
    softmax32(&mut p);
    p
}

fn descending(p: &[f32]) -> Vec<usize> {
    let negated: Vec<f32> = p.iter().map(|&v| -v).collect();
    argsort32(&negated)
}

pub fn structure(x: &Mat, y: &[f64]) -> Result<Vec<Proposal>, Error> {
    let (n, d) = x.shape();
    if !(4..=8).contains(&d) || n < 32 || y.len() != n || !x.is_finite() || !linalg::all_finite(y) {
        return Err(Error::Input("expected >=32 finite rows with 4..8 inputs and a scalar output"));
    }
    let model = &*CUT;
    let tokens = cut_tokens(x, y)?;
    let joint = cut_logits(&forward(&tokens.data, 1, model), d);
    let p = tempered(&joint, model.scalar("temperature").expect("embedded checkpoint carries its temperature"));
    let pairs = cuts(d);
    let cut_mass = &p[..p.len() - 1];
    let mut proposals = Vec::new();
    for j in descending(cut_mass) {
        let (axes, dimensions) = (&pairs[j / 4], RANKS[j % 4]);
        if dimensions.0 < axes.0.len() && dimensions.1 < axes.1.len() {
            proposals.push(Proposal { axes: axes.clone(), dimensions, mass: cut_mass[j] as f64 });
        }
    }
    Ok(proposals)
}
