use std::cell::RefCell;
use std::fmt;

use eqfind_npz::{Npz, NpzError};
use rayon::prelude::*;

use crate::numeric::{exp32_ulp, fmadd32, pairwise_sum32};

#[derive(Debug)]
pub enum ModelError {
    Npz(NpzError),
    Layout(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Npz(e) => write!(f, "checkpoint archive: {e}"),
            ModelError::Layout(what) => write!(f, "checkpoint layout: {what}"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ModelError::Npz(e) => Some(e),
            ModelError::Layout(_) => None,
        }
    }
}

impl From<NpzError> for ModelError {
    fn from(e: NpzError) -> Self {
        ModelError::Npz(e)
    }
}

const LANES: usize = 16;

const ROWS: usize = 4;

fn slabs(outputs: usize) -> usize {
    outputs.div_ceil(LANES)
}

fn pack(inputs: usize, outputs: usize, packed: &mut [f32], weight: impl Fn(usize, usize) -> f32) {
    for (s, slab) in packed.chunks_exact_mut(inputs * LANES).enumerate() {
        for (i, lanes) in slab.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
            for (l, w) in lanes.iter_mut().enumerate() {
                let o = s * LANES + l;
                *w = if o < outputs { weight(i, o) } else { 0. };
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Shape {
    rows: usize,
    inputs: usize,
    stride: usize,
    outputs: usize,
    out_stride: usize,
}

#[inline(always)]
fn block<const R: usize>(first: usize, shape: Shape, x: &[f32], slab: &[f32], offset: usize, bias: Option<&[f32]>, out: &mut [f32]) {
    let Shape { inputs, stride, outputs, out_stride, .. } = shape;
    let rows: [&[f32]; R] = std::array::from_fn(|r| &x[(first + r) * stride..][..inputs]);
    let weights = &slab.as_chunks::<LANES>().0[..inputs];
    let mut acc = [[0f32; LANES]; R];
    for i in 0..inputs {
        let w = &weights[i];
        for r in 0..R {
            let v = rows[r][i];
            for l in 0..LANES {
                acc[r][l] = fmadd32(v, w[l], acc[r][l]);
            }
        }
    }
    let take = LANES.min(outputs - offset);
    for (r, acc) in acc.iter().enumerate() {
        let dst = &mut out[(first + r) * out_stride + offset..][..take];
        match bias {
            Some(bias) => {
                for ((d, &a), &b) in dst.iter_mut().zip(acc).zip(&bias[offset..offset + take]) {
                    *d = a + b;
                }
            }
            None => dst.copy_from_slice(&acc[..take]),
        }
    }
}

fn product(shape: Shape, x: &[f32], packed: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    for (s, slab) in packed.chunks_exact(shape.inputs * LANES).enumerate() {
        let offset = s * LANES;
        let mut first = 0;
        while shape.rows - first >= ROWS {
            block::<ROWS>(first, shape, x, slab, offset, bias, out);
            first += ROWS;
        }
        match shape.rows - first {
            3 => block::<3>(first, shape, x, slab, offset, bias, out),
            2 => block::<2>(first, shape, x, slab, offset, bias, out),
            1 => block::<1>(first, shape, x, slab, offset, bias, out),
            _ => {}
        }
    }
}

struct Linear {
    inputs: usize,
    outputs: usize,
    packed: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    fn apply(&self, rows: usize, x: &[f32], out: &mut [f32]) {
        let shape = Shape { rows, inputs: self.inputs, stride: self.inputs, outputs: self.outputs, out_stride: self.outputs };
        product(shape, x, &self.packed, Some(&self.bias), out);
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let width = self.weight.len();
        let count = width as f32;
        for (row, dst) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            let mean = pairwise_sum32(row) / count;
            for (d, &v) in dst.iter_mut().zip(row) {
                let a = v - mean;
                *d = a * a;
            }
            let spread = (pairwise_sum32(dst) / count + 1e-5).sqrt();
            for (((d, &v), &w), &b) in dst.iter_mut().zip(row).zip(&self.weight).zip(&self.bias) {
                *d = (v - mean) / spread * w + b;
            }
        }
    }
}

struct Block {
    n1: Norm,
    qkv: Linear,
    out: Linear,
    n2: Norm,
    up: Linear,
    down: Linear,
}

pub struct Model {
    center: Vec<f32>,
    scale: Vec<f32>,
    embed: Linear,
    blocks: Vec<Block>,
    last: Norm,
    readout: Linear,
    heads: usize,
    temper: f32,
    scalars: Vec<(String, f32)>,
}

fn floats(archive: &Npz<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>), ModelError> {
    let array = archive.array(name)?;
    if !array.dtype.ends_with("f4") {
        return Err(ModelError::Layout(format!("{name} has dtype {}, float32 expected", array.dtype)));
    }
    let (shape, values) = array.into_f64()?;
    Ok((shape, values.into_iter().map(|x| x as f32).collect()))
}

fn vector(archive: &Npz<'_>, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
    let (shape, values) = floats(archive, name)?;
    if shape != [len] {
        return Err(ModelError::Layout(format!("{name} has shape {shape:?}, expected [{len}]")));
    }
    Ok(values)
}

fn count(archive: &Npz<'_>, name: &str) -> Result<usize, ModelError> {
    let (shape, values) = archive.i64(name)?;
    match (shape.is_empty(), values.first()) {
        (true, Some(&v)) if v > 0 => Ok(v as usize),
        _ => Err(ModelError::Layout(format!("{name} must be a positive integer scalar"))),
    }
}

fn linear(archive: &Npz<'_>, key: &str, inputs: Option<usize>, outputs: Option<usize>) -> Result<Linear, ModelError> {
    let name = format!("{key}.weight");
    let (shape, weight) = floats(archive, &name)?;
    let fits = |want: Option<usize>, got: usize| want.is_none_or(|w| w == got);
    if shape.len() != 2 || !fits(outputs, shape[0]) || !fits(inputs, shape[1]) || shape[0] == 0 || shape[1] == 0 {
        return Err(ModelError::Layout(format!("{name} has shape {shape:?}")));
    }
    let (outputs, inputs) = (shape[0], shape[1]);
    let mut packed = vec![0.; slabs(outputs) * inputs * LANES];
    pack(inputs, outputs, &mut packed, |i, o| weight[o * inputs + i]);
    Ok(Linear { inputs, outputs, packed, bias: vector(archive, &format!("{key}.bias"), outputs)? })
}

fn norm(archive: &Npz<'_>, key: &str, width: usize) -> Result<Norm, ModelError> {
    Ok(Norm { weight: vector(archive, &format!("{key}.weight"), width)?, bias: vector(archive, &format!("{key}.bias"), width)? })
}

impl Model {
    pub fn from_bytes(npz: &[u8]) -> Result<Model, ModelError> {
        Model::from_npz(&Npz::from_bytes(npz)?)
    }

    fn from_npz(archive: &Npz<'_>) -> Result<Model, ModelError> {
        let heads = count(archive, "heads")?;
        let layers = count(archive, "layers")?;
        let embed = linear(archive, "embed", None, None)?;
        let width = embed.outputs;
        if width % heads != 0 {
            return Err(ModelError::Layout(format!("width {width} is not a multiple of {heads} heads")));
        }
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let key = |part: &str| format!("blocks.{i}.{part}");
            let up = linear(archive, &key("up"), Some(width), None)?;
            blocks.push(Block {
                n1: norm(archive, &key("n1"), width)?,
                qkv: linear(archive, &key("qkv"), Some(width), Some(3 * width))?,
                out: linear(archive, &key("out"), Some(width), Some(width))?,
                n2: norm(archive, &key("n2"), width)?,
                down: linear(archive, &key("down"), Some(up.outputs), Some(width))?,
                up,
            });
        }
        let mut scalars = Vec::new();
        for name in archive.names() {
            let array = archive.array(name)?;
            if array.shape.is_empty() && array.dtype.ends_with("f4") {
                scalars.push((name.to_owned(), array.into_f64()?.1[0] as f32));
            }
        }
        Ok(Model {
            center: vector(archive, "center", embed.inputs)?,
            scale: vector(archive, "scale", embed.inputs)?,
            last: norm(archive, "final", width)?,
            readout: linear(archive, "readout", Some(width), None)?,
            temper: ((width / heads) as f64).powf(-0.5) as f32,
            embed,
            blocks,
            heads,
            scalars,
        })
    }

    fn inputs(&self) -> usize {
        self.embed.inputs
    }

    pub fn outputs(&self) -> usize {
        self.readout.outputs
    }

    fn width(&self) -> usize {
        self.embed.outputs
    }

    pub fn scalar(&self, key: &str) -> Option<f32> {
        self.scalars.iter().find(|(name, _)| name == key).map(|&(_, value)| value)
    }
}

struct Scratch<'a> {
    tokens: usize,
    standardized: &'a mut [f32],
    hidden: &'a mut [f32],
    normed: &'a mut [f32],
    qkv: &'a mut [f32],
    mixed: &'a mut [f32],
    wide: &'a mut [f32],
    update: &'a mut [f32],
    keys: &'a mut [f32],
    values: &'a mut [f32],
    scores: &'a mut [f32],
}

thread_local! {
    static ARENA: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

impl Model {
    fn with_scratch<T>(&self, tokens: usize, body: impl FnOnce(&mut Scratch<'_>) -> T) -> T {
        let width = self.width();
        let head = width / self.heads;
        let wide = self.blocks.iter().map(|b| b.up.outputs).max().unwrap_or(0);
        let total = tokens * (self.inputs() + 7 * width + wide + tokens) + (slabs(tokens) * head + slabs(head) * tokens) * LANES;
        ARENA.with_borrow_mut(|arena| {
            if arena.len() < total {
                arena.resize(total, 0.);
            }
            let mut rest = arena.as_mut_slice();
            let mut carve = |size: usize| {
                let (part, tail) = std::mem::take(&mut rest).split_at_mut(size);
                rest = tail;
                part
            };
            let mut scratch = Scratch {
                tokens,
                standardized: carve(tokens * self.inputs()),
                hidden: carve(tokens * width),
                normed: carve(tokens * width),
                qkv: carve(tokens * 3 * width),
                mixed: carve(tokens * width),
                wide: carve(tokens * wide),
                update: carve(tokens * width),
                keys: carve(slabs(tokens) * head * LANES),
                values: carve(slabs(head) * tokens * LANES),
                scores: carve(tokens * tokens),
            };
            body(&mut scratch)
        })
    }
}

fn attend(model: &Model, s: &mut Scratch<'_>) {
    let width = model.width();
    let head = width / model.heads;
    let tokens = s.tokens;
    let row = 3 * width;
    for h in 0..model.heads {
        let qkv = &*s.qkv;
        pack(head, tokens, s.keys, |c, j| qkv[j * row + width + h * head + c]);
        pack(tokens, head, s.values, |j, c| qkv[j * row + 2 * width + h * head + c]);
        let shape = Shape { rows: tokens, inputs: head, stride: row, outputs: tokens, out_stride: tokens };
        product(shape, &qkv[h * head..], s.keys, None, s.scores);
        for scores in s.scores.chunks_exact_mut(tokens) {
            attention(scores, model.temper);
        }
        let shape = Shape { rows: tokens, inputs: tokens, stride: tokens, outputs: head, out_stride: width };
        product(shape, s.scores, s.values, None, &mut s.mixed[h * head..]);
    }
}

fn attention(scores: &mut [f32], temper: f32) {
    let mut peaks = [f32::NEG_INFINITY; LANES];
    let (blocks, rest) = scores.as_chunks_mut::<LANES>();
    for block in blocks.iter_mut() {
        for (v, peak) in block.iter_mut().zip(&mut peaks) {
            *v *= temper;
            *peak = peak.max(*v);
        }
    }
    for (v, peak) in rest.iter_mut().zip(&mut peaks) {
        *v *= temper;
        *peak = peak.max(*v);
    }
    let peak = peaks.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    for v in scores.iter_mut() {
        *v = exp32_ulp(*v - peak);
    }
    let total = pairwise_sum32(scores);
    for v in scores.iter_mut() {
        *v /= total;
    }
}

fn sequence(model: &Model, tokens: &[f32], out: &mut [f32], s: &mut Scratch<'_>) {
    let count = s.tokens;
    for (row, dst) in tokens.chunks_exact(model.inputs()).zip(s.standardized.chunks_exact_mut(model.inputs())) {
        for (((d, &x), &c), &k) in dst.iter_mut().zip(row).zip(&model.center).zip(&model.scale) {
            *d = ((x - c) * k).clamp(-7., 7.);
        }
    }
    model.embed.apply(count, s.standardized, s.hidden);
    for block in &model.blocks {
        block.n1.apply(s.hidden, s.normed);
        block.qkv.apply(count, s.normed, s.qkv);
        attend(model, s);
        block.out.apply(count, s.mixed, s.update);
        for (h, &u) in s.hidden.iter_mut().zip(s.update.iter()) {
            *h += u;
        }
        block.n2.apply(s.hidden, s.normed);
        let wide = &mut s.wide[..count * block.up.outputs];
        block.up.apply(count, s.normed, wide);
        for a in wide.iter_mut() {
            *a /= 1. + exp32_ulp(-*a);
        }
        block.down.apply(count, wide, s.update);
        for (h, &u) in s.hidden.iter_mut().zip(s.update.iter()) {
            *h += u;
        }
    }
    model.last.apply(s.hidden, s.normed);
    model.readout.apply(count, s.normed, out);
}

const PARALLEL_TOKENS: usize = 256;

pub fn forward(tokens: &[f32], batch: usize, model: &Model) -> Vec<f32> {
    let features = model.inputs();
    if batch == 0 || tokens.is_empty() {
        assert!(tokens.is_empty(), "tokens without a batch");
        return Vec::new();
    }
    assert!(tokens.len().is_multiple_of(batch * features), "tokens do not fill {batch} sequences of width {features}");
    let count = tokens.len() / (batch * features);
    let outputs = model.outputs();
    let mut out = vec![0.; batch * count * outputs];
    if batch > 1 && batch * count >= PARALLEL_TOKENS {
        out.par_chunks_exact_mut(count * outputs)
            .zip(tokens.par_chunks_exact(count * features))
            .for_each(|(dst, src)| model.with_scratch(count, |scratch| sequence(model, src, dst, scratch)));
    } else {
        model.with_scratch(count, |scratch| {
            for (dst, src) in out.chunks_exact_mut(count * outputs).zip(tokens.chunks_exact(count * features)) {
                sequence(model, src, dst, scratch);
            }
        });
    }
    out
}
