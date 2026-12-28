use crate::LoadError;
use crate::kernel::{Linear, Rows, RowsMut};
use crate::math;
use crate::safetensors::Tensors;
use rayon::prelude::*;
use std::sync::Arc;

const WIDTH: usize = 640;
const HEADS: usize = 10;
const HEAD: usize = 64;
const HIDDEN: usize = 1920;
const LAYERS: usize = 10;
pub(crate) const VOCABULARY: usize = 337;
const MEMORY: usize = 128;
pub(crate) const COLUMNS: usize = 18;
pub(crate) const POSITIONS: usize = 256;
const SCALE: f32 = 0.125;
const TILE: usize = if crate::kernel::SYSTEM { 64 } else { 32 };
const ENTRY: usize = LAYERS * 2 * WIDTH;

struct Source<'a, 'b> {
    tensors: &'a Tensors<'b>,
}

impl Source<'_, '_> {
    fn vector(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, LoadError> {
        Ok(self.tensors.get(name, shape)?.to_vec())
    }

    fn linear(&self, name: &str, outputs: usize, inputs: usize) -> Result<Linear, LoadError> {
        let weight = self.tensors.get(&format!("{name}.weight"), &[outputs, inputs])?;
        let bias = format!("{name}.bias");
        let bias = if self.tensors.contains(&bias) { Some(self.vector(&bias, &[outputs])?) } else { None };
        Ok(Linear::pack_with(|j, k| weight.get(j * inputs + k), bias.as_deref(), outputs, inputs))
    }

    fn stacked(&self, names: &[String], outputs: usize, inputs: usize) -> Result<Linear, LoadError> {
        let mut weights = Vec::new();
        let mut bias = Vec::new();
        for name in names {
            weights.push(self.tensors.get(&format!("{name}.weight"), &[outputs, inputs])?);
            bias.extend(self.vector(&format!("{name}.bias"), &[outputs])?);
        }
        Ok(Linear::pack_with(|j, k| weights[j / outputs].get((j % outputs) * inputs + k), Some(&bias), outputs * names.len(), inputs))
    }
}

struct SetBlock {
    norm_q: Vec<f32>,
    norm_kv: Vec<f32>,
    norm_ffn: Vec<f32>,
    q: Option<Linear>,
    kv: Linear,
    fused: bool,
    o: Linear,
    w1: Linear,
    w2: Linear,
}

impl SetBlock {
    fn load(source: &Source, name: &str) -> Result<Self, LoadError> {
        let gamma = |part: &str| source.vector(&format!("{name}.{part}.gamma"), &[1, 1, WIDTH]);
        let attention = format!("{name}.attention.w_");
        let fused = source.tensors.contains(&format!("{attention}qkv.weight"));
        let q = format!("{attention}q");
        Ok(Self {
            norm_q: gamma("norm_q")?,
            norm_kv: gamma("norm_kv")?,
            norm_ffn: gamma("norm_ffn")?,
            q: if source.tensors.contains(&format!("{q}.weight")) { Some(source.linear(&q, WIDTH, WIDTH)?) } else { None },
            kv: if fused {
                source.linear(&format!("{attention}qkv"), 3 * WIDTH, WIDTH)?
            } else {
                source.linear(&format!("{attention}kv"), 2 * WIDTH, WIDTH)?
            },
            fused,
            o: source.linear(&format!("{attention}o"), WIDTH, WIDTH)?,
            w1: source.linear(&format!("{name}.ffn.w1"), HIDDEN, WIDTH)?,
            w2: source.linear(&format!("{name}.ffn.w2"), WIDTH, HIDDEN)?,
        })
    }

    fn apply(&self, x: &mut [f32], y: Option<&[f32]>) {
        let mut q = vec![0f32; x.len()];
        math::set_norm(x, &self.norm_q, &mut q);
        let (q, k, v) = match y {
            None => {
                debug_assert!(self.fused);
                let qkv = affine(&self.kv, &q);
                let part =
                    |i: usize| -> Vec<f32> { qkv.as_chunks::<{ 3 * WIDTH }>().0.iter().flat_map(|row| &row[i * WIDTH..(i + 1) * WIDTH]).copied().collect() };
                (part(0), part(1), part(2))
            }
            Some(y) => {
                let q = match &self.q {
                    Some(projection) => affine(projection, &q),
                    None => q,
                };
                let mut normed = vec![0f32; y.len()];
                math::set_norm(y, &self.norm_kv, &mut normed);
                let kv = affine(&self.kv, &normed);
                let part =
                    |i: usize| -> Vec<f32> { kv.as_chunks::<{ 2 * WIDTH }>().0.iter().flat_map(|row| &row[i * WIDTH..(i + 1) * WIDTH]).copied().collect() };
                (q, part(0), part(1))
            }
        };
        let attended = Memory::new(&k, &v).attend(q);
        math::add(&affine(&self.o, &attended), x);
        let mut normed = vec![0f32; x.len()];
        math::set_norm(x, &self.norm_ffn, &mut normed);
        let mut hidden = affine(&self.w1, &normed);
        hidden.par_chunks_mut(TILE * HIDDEN).for_each(math::gelu);
        math::add(&affine(&self.w2, &hidden), x);
    }
}

fn affine(layer: &Linear, x: &[f32]) -> Vec<f32> {
    let (inputs, outputs) = (layer.inputs(), layer.outputs());
    let mut out = vec![0f32; x.len() / inputs * outputs];
    out.par_chunks_mut(TILE * outputs).zip(x.par_chunks(TILE * inputs)).for_each(|(out, x)| {
        let count = x.len() / inputs;
        layer.rows(Rows::dense(x, inputs), &mut RowsMut::dense(out, outputs), count);
    });
    out
}

struct Memory {
    keys: Vec<Linear>,
    values: Vec<Linear>,
    tokens: usize,
}

impl Memory {
    fn new(k: &[f32], v: &[f32]) -> Self {
        let tokens = k.len() / WIDTH;
        let keys = (0..HEADS).map(|h| Linear::pack_with(|t, d| k[t * WIDTH + h * HEAD + d], None, tokens, HEAD)).collect();
        let values = (0..HEADS).map(|h| Linear::pack_with(|d, t| v[t * WIDTH + h * HEAD + d], None, HEAD, tokens)).collect();
        Self { keys, values, tokens }
    }

    fn attend_rows(&self, q: &[f32], out: &mut [f32], scores: &mut [f32], count: usize) {
        for h in 0..HEADS {
            let head = Rows { data: q, stride: WIDTH, offset: h * HEAD };
            self.keys[h].rows(head, &mut RowsMut::dense(scores, self.tokens), count);
            for row in scores[..count * self.tokens].chunks_exact_mut(self.tokens) {
                math::softmax(row);
            }
            let mut head = RowsMut { data: out, stride: WIDTH, offset: h * HEAD };
            self.values[h].rows(Rows::dense(scores, self.tokens), &mut head, count);
        }
    }

    fn attend(&self, mut q: Vec<f32>) -> Vec<f32> {
        math::scale(SCALE, &mut q);
        let mut out = vec![0f32; q.len()];
        out.par_chunks_mut(TILE * WIDTH)
            .zip(q.par_chunks(TILE * WIDTH))
            .for_each_init(|| vec![0f32; TILE * self.tokens], |scores, (out, q)| self.attend_rows(q, out, scores, q.len() / WIDTH));
        out
    }
}

struct Isab {
    inducing: Vec<f32>,
    cross: SetBlock,
    own: SetBlock,
}

struct Encoder {
    embedding: Linear,
    isabs: Vec<Isab>,
    seeds: Vec<f32>,
    pooling: SetBlock,
    sabs: Vec<SetBlock>,
    output_norm: Vec<f32>,
    output: Linear,
}

impl Encoder {
    fn load(source: &Source) -> Result<Self, LoadError> {
        let isabs = (0..5)
            .map(|i| {
                let base = format!("encoder.isabs.{i}");
                Ok(Isab {
                    inducing: source.vector(&format!("{base}.inducing_points"), &[1, MEMORY, WIDTH])?,
                    cross: SetBlock::load(source, &format!("{base}.mab_cross"))?,
                    own: SetBlock::load(source, &format!("{base}.mab_self"))?,
                })
            })
            .collect::<Result<_, LoadError>>()?;
        Ok(Self {
            embedding: source.linear("encoder.embedding", WIDTH, COLUMNS * 64)?,
            isabs,
            seeds: source.vector("encoder.pma.seed_vectors", &[1, MEMORY, WIDTH])?,
            pooling: SetBlock::load(source, "encoder.pma.mab")?,
            sabs: (0..5).map(|i| SetBlock::load(source, &format!("encoder.sabs.{i}.mab"))).collect::<Result<_, _>>()?,
            output_norm: source.vector("encoder.output_norm.gamma", &[1, 1, WIDTH])?,
            output: source.linear("encoder.output", WIDTH, WIDTH)?,
        })
    }

    fn encode(&self, bits: &[f32]) -> Vec<f32> {
        let mut z = affine(&self.embedding, bits);
        for isab in &self.isabs {
            let mut h = isab.inducing.clone();
            isab.cross.apply(&mut h, Some(&z));
            isab.own.apply(&mut z, Some(&h));
        }
        let mut pooled = self.seeds.clone();
        self.pooling.apply(&mut pooled, Some(&z));
        for sab in &self.sabs {
            sab.apply(&mut pooled, None);
        }
        let mut normed = vec![0f32; pooled.len()];
        math::set_norm(&pooled, &self.output_norm, &mut normed);
        affine(&self.output, &normed)
    }
}

fn push_bits(value: f64, out: &mut Vec<f32>) {
    let bits = value.to_bits();
    out.extend((0..64).rev().map(|i| if bits >> i & 1 == 1 { 1f32 } else { -1. }));
}

struct DecoderLayer {
    self_norm: Vec<f32>,
    qkv: Linear,
    self_o: Linear,
    cross_norm: Vec<f32>,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_o: Linear,
    ffn_norm: Vec<f32>,
    w1: Linear,
    w2: Linear,
}

struct Decoder {
    tokens: Vec<f32>,
    kv_norm: Vec<f32>,
    layers: Vec<DecoderLayer>,
    output_norm: Vec<f32>,
    head: [Linear; 2],
    rotary: Vec<[f32; 2]>,
}

impl Decoder {
    fn load(source: &Source) -> Result<Self, LoadError> {
        let mut nan = Vec::with_capacity(64);
        push_bits(f64::NAN, &mut nan);
        let mut channel = vec![0f32; WIDTH];
        source.linear("numeric_embedding", WIDTH, 64)?.rows(Rows::dense(&nan, 64), &mut RowsMut::dense(&mut channel, WIDTH), 1);
        let mut tokens = source.vector("decoder.tok_embeddings.weight", &[VOCABULARY, WIDTH])?;
        for row in tokens.as_chunks_mut::<WIDTH>().0 {
            math::add(&channel, row);
        }
        let layers = (0..LAYERS)
            .map(|i| {
                let base = format!("decoder.layers.{i}");
                let norm = |part: &str| source.vector(&format!("{base}.{part}.weight"), &[WIDTH]);
                let cross = |part: &str| source.linear(&format!("{base}.cross_attention.w_{part}"), WIDTH, WIDTH);
                Ok(DecoderLayer {
                    self_norm: norm("self_attn_norm")?,
                    qkv: source.stacked(&["q", "k", "v"].map(|c| format!("{base}.self_attention.w_{c}")), WIDTH, WIDTH)?,
                    self_o: source.linear(&format!("{base}.self_attention.w_o"), WIDTH, WIDTH)?,
                    cross_norm: norm("cross_attn_norm")?,
                    cross_q: cross("q")?,
                    cross_k: cross("k")?,
                    cross_v: cross("v")?,
                    cross_o: cross("o")?,
                    ffn_norm: norm("ffn_norm")?,
                    w1: source.linear(&format!("{base}.ffn.w1"), HIDDEN, WIDTH)?,
                    w2: source.linear(&format!("{base}.ffn.w2"), WIDTH, HIDDEN)?,
                })
            })
            .collect::<Result<_, LoadError>>()?;
        Ok(Self {
            tokens,
            kv_norm: source.vector("decoder.cross_attn_kv_norm.weight", &[WIDTH])?,
            layers,
            output_norm: source.vector("decoder.output_norm.weight", &[WIDTH])?,
            head: [source.linear("next_token_head.0", WIDTH, WIDTH)?, source.linear("next_token_head.3", VOCABULARY, WIDTH)?],
            rotary: rotary(),
        })
    }
}

fn rotary() -> Vec<[f32; 2]> {
    let base = 10000f32.log2();
    let mut table = Vec::with_capacity(POSITIONS * HEAD / 2);
    for pos in 0..POSITIONS {
        for i in 0..HEAD / 2 {
            let frequency = (-(i as f32 / (HEAD / 2) as f32) * base).exp2();
            let theta = f64::from(pos as f32 * frequency);
            table.push([theta.cos() as f32, theta.sin() as f32]);
        }
    }
    table
}

fn rotate(head: &mut [f32], angles: &[[f32; 2]]) {
    let (first, second) = head.split_at_mut(HEAD / 2);
    for ((a, b), &[cos, sin]) in first.iter_mut().zip(second).zip(angles) {
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}

pub(crate) struct Cross {
    layers: Vec<Memory>,
}

#[derive(Clone, Default)]
pub(crate) struct Track {
    pub token: u16,
    pub cache: Vec<Arc<[f32]>>,
}

pub(crate) struct Scratch {
    z: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    wide: Vec<f32>,
    scores: Vec<f32>,
    weights: Vec<f32>,
    logits: Vec<f32>,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            z: vec![0.; TILE * WIDTH],
            a: vec![0.; TILE * WIDTH],
            b: vec![0.; TILE * WIDTH],
            wide: vec![0.; TILE * 3 * WIDTH],
            scores: vec![0.; TILE * MEMORY],
            weights: vec![0.; HEADS * POSITIONS],
            logits: vec![0.; TILE * VOCABULARY],
        }
    }
}

pub(crate) struct Network {
    encoder: Encoder,
    decoder: Decoder,
}

impl Network {
    pub fn load(tensors: &Tensors) -> Result<Self, LoadError> {
        let source = Source { tensors };
        let (encoder, decoder) = rayon::join(|| Encoder::load(&source), || Decoder::load(&source));
        Ok(Self { encoder: encoder?, decoder: decoder? })
    }

    pub const TILE: usize = TILE;

    pub fn memory<'a>(&self, rows: usize, row: impl Fn(usize) -> (&'a [f64], f64)) -> Cross {
        let mut bits = Vec::with_capacity(rows * COLUMNS * 64);
        for i in 0..rows {
            let (inputs, response) = row(i);
            for j in 0..COLUMNS - 1 {
                push_bits(inputs.get(j).copied().unwrap_or(0.), &mut bits);
            }
            push_bits(response, &mut bits);
        }
        let memory = self.encoder.encode(&bits);
        let decoder = &self.decoder;
        let mut normed = vec![0f32; memory.len()];
        for (out, row) in normed.as_chunks_mut::<WIDTH>().0.iter_mut().zip(memory.as_chunks::<WIDTH>().0) {
            math::rms_norm(row, &decoder.kv_norm, 1e-6, out);
        }
        let layers = decoder.layers.par_iter().map(|layer| Memory::new(&affine(&layer.cross_k, &normed), &affine(&layer.cross_v, &normed))).collect();
        Cross { layers }
    }

    pub fn step(&self, cross: &Cross, pos: usize, tracks: &mut [Track], scratch: &mut Scratch, mut emit: impl FnMut(usize, &[f32])) {
        let decoder = &self.decoder;
        let count = tracks.len();
        assert!(count <= TILE && pos < POSITIONS, "a tile holds {TILE} sequences of at most {POSITIONS} positions");
        let Scratch { z, a, b, wide, scores, weights, logits } = scratch;
        for (z, track) in first(z, count, WIDTH).zip(tracks.iter_mut()) {
            let at = usize::from(track.token) * WIDTH;
            z.copy_from_slice(&decoder.tokens[at..at + WIDTH]);
            assert_eq!(track.cache.len(), pos, "a track is fed one position after another");
            track.cache.push(std::iter::repeat_n(0f32, ENTRY).collect());
        }
        let angles = &decoder.rotary[pos * (HEAD / 2)..(pos + 1) * (HEAD / 2)];
        let normalise = |z: &[f32], weight: &[f32], out: &mut [f32]| {
            for (out, z) in out[..count * WIDTH].as_chunks_mut::<WIDTH>().0.iter_mut().zip(z.as_chunks::<WIDTH>().0) {
                math::rms_norm(z, weight, 1e-6, out);
            }
        };
        for (index, (layer, memory)) in decoder.layers.iter().zip(&cross.layers).enumerate() {
            normalise(z, &layer.self_norm, a);
            layer.qkv.rows(Rows::dense(a, WIDTH), &mut RowsMut::dense(wide, 3 * WIDTH), count);
            for ((qkv, out), track) in first(wide, count, 3 * WIDTH).zip(first(b, count, WIDTH)).zip(tracks.iter_mut()) {
                let (qk, v) = qkv.split_at_mut(2 * WIDTH);
                for head in qk.as_chunks_mut::<HEAD>().0 {
                    rotate(head, angles);
                }
                let (q, k) = qk.split_at_mut(WIDTH);
                let entry = Arc::get_mut(&mut track.cache[pos]).expect("the entry of this step has one owner until the step ends");
                entry[index * 2 * WIDTH..][..WIDTH].copy_from_slice(k);
                entry[index * 2 * WIDTH + WIDTH..][..WIDTH].copy_from_slice(v);
                math::scale(SCALE, q);
                attend_cached(q, &track.cache, index, &mut weights[..HEADS * (pos + 1)], out);
            }
            layer.self_o.rows(Rows::dense(b, WIDTH), &mut RowsMut::dense(a, WIDTH), count);
            math::add(&a[..count * WIDTH], &mut z[..count * WIDTH]);
            normalise(z, &layer.cross_norm, a);
            layer.cross_q.rows(Rows::dense(a, WIDTH), &mut RowsMut::dense(b, WIDTH), count);
            math::scale(SCALE, &mut b[..count * WIDTH]);
            memory.attend_rows(b, a, scores, count);
            layer.cross_o.rows(Rows::dense(a, WIDTH), &mut RowsMut::dense(b, WIDTH), count);
            math::add(&b[..count * WIDTH], &mut z[..count * WIDTH]);
            normalise(z, &layer.ffn_norm, a);
            layer.w1.rows(Rows::dense(a, WIDTH), &mut RowsMut::dense(wide, HIDDEN), count);
            math::gelu(&mut wide[..count * HIDDEN]);
            layer.w2.rows(Rows::dense(wide, HIDDEN), &mut RowsMut::dense(b, WIDTH), count);
            math::add(&b[..count * WIDTH], &mut z[..count * WIDTH]);
        }
        normalise(z, &decoder.output_norm, a);
        decoder.head[0].rows(Rows::dense(a, WIDTH), &mut RowsMut::dense(b, WIDTH), count);
        math::gelu(&mut b[..count * WIDTH]);
        decoder.head[1].rows(Rows::dense(b, WIDTH), &mut RowsMut::dense(logits, VOCABULARY), count);
        for (i, logits) in first(logits, count, VOCABULARY).enumerate() {
            emit(i, logits);
        }
    }
}

fn first(data: &mut [f32], count: usize, width: usize) -> std::slice::ChunksExactMut<'_, f32> {
    data[..count * width].chunks_exact_mut(width)
}

fn attend_cached(q: &[f32], cache: &[Arc<[f32]>], layer: usize, weights: &mut [f32], out: &mut [f32]) {
    let positions = cache.len();
    let entry = |p: usize| -> &[f32] { &cache[p][layer * 2 * WIDTH..(layer + 1) * 2 * WIDTH] };
    for start in (0..positions).step_by(4) {
        let at = [start, start + 1, start + 2, start + 3].map(|p| p.min(positions - 1));
        let keys = [entry(at[0]), entry(at[1]), entry(at[2]), entry(at[3])];
        for h in 0..HEADS {
            let head = h * HEAD..(h + 1) * HEAD;
            let scores = math::dot4([&keys[0][head.clone()], &keys[1][head.clone()], &keys[2][head.clone()], &keys[3][head.clone()]], &q[head]);
            for (&p, score) in at.iter().zip(scores).take(positions - start) {
                weights[h * positions + p] = score;
            }
        }
    }
    for row in weights.chunks_exact_mut(positions) {
        math::softmax(row);
    }
    out.fill(0.);
    let (out, _) = out.as_chunks_mut::<HEAD>();
    for p in 0..positions {
        let (values, _) = entry(p)[WIDTH..].as_chunks::<HEAD>();
        for (h, (out, value)) in out.iter_mut().zip(values).enumerate() {
            math::axpy(weights[h * positions + p], value, out);
        }
    }
}
