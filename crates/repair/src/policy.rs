use std::sync::LazyLock;

use eqfind_npz::Npz;
use rayon::prelude::*;

use crate::numeric::{asinh, clip, fmadd32};

const ACTIONS: [&str; 16] = ["reject", "linear", "square", "cube", "abs", "inv", "inv2", "sqrt", "rsqrt", "log", "exp", "atan", "tanh", "wave", "tan", "power"];
pub(crate) const POINTS: usize = 64;
const FEATURES: usize = 101;
pub(crate) const CHOICES: usize = ACTIONS.len() - 1;

#[inline(always)]
fn sum(v: &[f64]) -> f64 {
    debug_assert!((8..=128).contains(&v.len()));
    let (blocks, tail) = v.as_chunks::<8>();
    let mut r = blocks[0];
    for block in &blocks[1..] {
        for l in 0..8 {
            r[l] += block[l];
        }
    }
    let mut total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for &x in tail {
        total += x;
    }
    total
}

#[inline(always)]
fn at_least(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[inline(always)]
fn peak(v: &[f64]) -> f64 {
    let bits = v.iter().map(|x| x.abs().to_bits()).max().unwrap_or(0);
    let top = f64::from_bits(bits);
    if top.is_nan() { f64::NAN } else { top }
}

#[inline(never)]
fn magnitudes(t: &[f64], scratch: &mut [f64; POINTS]) -> [f64; 4] {
    let n = t.len();
    let a = &mut scratch[..n];
    for (a, &v) in a.iter_mut().zip(t) {
        *a = (v.abs() + 1e-12).log10();
    }
    let flat = a.iter().map(|&v| u32::from(v < -7.)).sum::<u32>();
    let negative = t.iter().map(|&v| u32::from(v < 0.)).sum::<u32>();
    let count = n as f64;
    let mean = sum(a) / count;
    for a in a.iter_mut() {
        let d = *a - mean;
        *a = d * d;
    }
    [f64::from(flat) / count, mean, (sum(a) / count).sqrt(), f64::from(negative) / count]
}

fn features(x: &[f64], y: &[f64], out: &mut [f32]) {
    const N: usize = POINTS;
    assert!(x.len() == N && y.len() == N && out.len() == FEATURES);
    let mut scratch = [0f64; N];
    let center = sum(y) / N as f64;
    let mut z = [0f64; N];
    for (z, &v) in z.iter_mut().zip(y) {
        *z = v - center;
    }
    let unit = at_least(peak(&z), 1e-100);
    z.iter_mut().for_each(|v| *v /= unit);
    let flip = if z[N - 1] < z[0] { -1. } else { 1. };
    z.iter_mut().for_each(|v| *v *= flip);

    let mut dz = [0f64; N - 1];
    let mut dx = [0f64; N - 1];
    let mut slope = [0f64; N - 1];
    for i in 0..N - 1 {
        dz[i] = z[i + 1] - z[i];
        dx[i] = at_least(x[i + 1] - x[i], 1e-10);
        slope[i] = dz[i] / dx[i];
    }
    let mut bend = [0f64; N - 2];
    for i in 0..N - 2 {
        bend[i] = (slope[i + 1] - slope[i]) / (dx[i + 1] + dx[i]);
    }
    let mut third = [0f64; N - 3];
    for i in 0..N - 3 {
        third[i] = (bend[i + 1] - bend[i]) / at_least(x[i + 3] - x[i], 1e-10);
    }

    for (s, v) in scratch.iter_mut().zip(&z) {
        *s = v * v;
    }
    let energy = sum(&scratch) / N as f64;
    for (s, v) in scratch.iter_mut().zip(&dz) {
        *s = v * v;
    }
    let rough = sum(&scratch[..N - 1]) / (N - 1) as f64 / at_least(energy, 1e-12);
    for ((s, v), x) in scratch.iter_mut().zip(&z).zip(x) {
        *s = x * v;
    }
    let moment = sum(&scratch) / N as f64;
    let turns = dz.windows(2).map(|p| u32::from(p[1] * p[0] < 0.)).sum::<u32>();
    let mut falls = 0u32;
    for i in 0..N - 1 {
        scratch[i] = dz[i].abs();
        falls += u32::from(dz[i] < 0.);
    }
    let travel = sum(&scratch[..N - 1]) / 10.;
    let mut stats = [0f64; 21];
    stats[..9].copy_from_slice(&[
        rough,
        f64::from(turns) / (N - 2) as f64,
        f64::from(falls) / (N - 1) as f64,
        energy,
        moment,
        travel,
        peak(&dz),
        peak(&slope).ln_1p(),
        peak(&bend).ln_1p(),
    ]);
    stats[9..13].copy_from_slice(&magnitudes(&slope, &mut scratch));
    stats[13..17].copy_from_slice(&magnitudes(&bend, &mut scratch));
    stats[17..21].copy_from_slice(&magnitudes(&third, &mut scratch));

    let (head, tail) = out.split_at_mut(stats.len());
    for (o, s) in head.iter_mut().zip(&stats) {
        *o = *s as f32;
    }
    const SHOWN: usize = N / 4;
    let (shown_x, tail) = tail.split_at_mut(SHOWN);
    let (shown_z, tail) = tail.split_at_mut(SHOWN);
    let (shown_slope, tail) = tail.split_at_mut(SHOWN);
    let (shown_bend, shown_shape) = tail.split_at_mut(SHOWN);
    for j in 0..SHOWN {
        let i = 4 * j;
        shown_x[j] = x[i] as f32;
        shown_z[j] = z[i] as f32;
        shown_slope[j] = asinh(slope[i]) as f32;
        shown_bend[j] = asinh(bend[i]) as f32;
        let shape = 1.5 * slope[i + 1] * third[i] / (1e-12 + bend[i] * bend[i]);
        shown_shape[j] = clip(shape, -4., 4.) as f32;
    }
}

const HIDDEN: usize = 128;
const DEEPER: usize = 96;
const OUTPUTS: usize = 1 + 2 * CHOICES;
const PADDED: usize = OUTPUTS + 1;

struct Layer<const N: usize> {
    weight: Vec<[f32; N]>,
    bias: [f32; N],
    outputs: usize,
}

struct Weights {
    mean: Vec<f32>,
    scale: Vec<f32>,
    first: Layer<HIDDEN>,
    second: Layer<DEEPER>,
    third: Layer<PADDED>,
}

fn layer<const N: usize>(inputs: usize, outputs: usize, (shape, weight): (Vec<usize>, Vec<f32>), (_, bias): (Vec<usize>, Vec<f32>)) -> Layer<N> {
    assert!(shape == [inputs, outputs] && bias.len() == outputs && weight.iter().all(|w| w.is_finite()), "incompatible repair policy");
    let padded = |row: &[f32]| -> [f32; N] { std::array::from_fn(|j| row.get(j).copied().unwrap_or(0.)) };
    Layer { weight: weight.chunks_exact(outputs).map(padded).collect(), bias: padded(&bias), outputs }
}

static WEIGHTS: LazyLock<Weights> = LazyLock::new(|| {
    let archive = Npz::from_bytes(include_bytes!("../data/repair_policy.npz")).expect("the embedded policy is a readable archive");
    let (_, actions) = archive.strings("actions").expect("the policy lists its actions");
    assert!(actions == ACTIONS, "incompatible repair policy");
    let read = |key: &str| -> (Vec<usize>, Vec<f32>) {
        let (shape, values) = archive.f64(key).unwrap_or_else(|_| panic!("the policy holds `{key}`"));
        (shape, values.into_iter().map(|v| v as f32).collect())
    };
    let (mean, scale) = (read("mean").1, read("scale").1);
    assert!(mean.len() == FEATURES && scale.len() == FEATURES, "incompatible repair policy");
    Weights {
        mean,
        scale,
        first: layer(FEATURES, HIDDEN, read("w1"), read("b1")),
        second: layer(HIDDEN, DEEPER, read("w2"), read("b2")),
        third: layer(DEEPER, OUTPUTS, read("w3"), read("b3")),
    }
});

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kernel {
    Chain,
    Lanes(usize),
}

fn kernel(depth: usize, rows: usize, row: usize, outputs: usize, output: usize) -> Kernel {
    const SINGLE: [Kernel; 3] = [Kernel::Lanes(4), Kernel::Lanes(8), Kernel::Chain];
    if rows == 1 {
        SINGLE[depth]
    } else if rows < 8 && row >= rows - rows % 4 && output >= outputs - outputs % 4 {
        Kernel::Lanes(2)
    } else {
        Kernel::Chain
    }
}

impl<const N: usize> Layer<N> {
    fn laned(&self, x: &[f32], output: usize, lanes: usize) -> f32 {
        let mut sums = [0f32; 8];
        for (k, (&v, weights)) in x.iter().zip(&self.weight).enumerate() {
            let sum = &mut sums[k % lanes];
            *sum = fmadd32(v, weights[output], *sum);
        }
        let mut width = lanes;
        while width > 1 {
            width /= 2;
            for l in 0..width {
                sums[l] += sums[l + width];
            }
        }
        sums[0]
    }

    fn chained(&self, x: &[f32]) -> [f32; N] {
        const WIDTH: usize = 4;
        let mut live = [0u16; HIDDEN];
        let mut count = 0;
        for (k, v) in x.iter().enumerate().take(HIDDEN) {
            live[count] = k as u16;
            count += usize::from(*v != 0.);
        }
        let mut sums = [0f32; N];
        let (passes, rest) = live[..count].as_chunks::<WIDTH>();
        for pass in passes {
            let values = pass.map(|k| x[usize::from(k)]);
            let weights = pass.map(|k| &self.weight[usize::from(k)]);
            for (j, sum) in sums.iter_mut().enumerate() {
                let mut s = *sum;
                for i in 0..WIDTH {
                    s = fmadd32(values[i], weights[i][j], s);
                }
                *sum = s;
            }
        }
        for &k in rest {
            let k = usize::from(k);
            for (sum, &w) in sums.iter_mut().zip(&self.weight[k]) {
                *sum = fmadd32(x[k], w, *sum);
            }
        }
        sums
    }

    fn apply(&self, depth: usize, x: &[f32], rows: usize, row: usize) -> [f32; N] {
        let mut out = if kernel(depth, rows, row, self.outputs, 0) == Kernel::Chain { self.chained(x) } else { [0.; N] };
        if rows < 8 {
            for (output, d) in out.iter_mut().enumerate().take(self.outputs) {
                if let Kernel::Lanes(lanes) = kernel(depth, rows, row, self.outputs, output) {
                    *d = self.laned(x, output, lanes);
                }
            }
        }
        for (d, &b) in out.iter_mut().zip(&self.bias) {
            *d += b;
        }
        out
    }
}

#[inline]
fn rectify(v: f32) -> f32 {
    if 0. >= v { 0. } else { v }
}

pub(crate) struct Advice {
    pub(crate) scores: Vec<f32>,
    pub(crate) starts: Vec<f32>,
}

const PARALLEL: usize = 256;

pub(crate) fn policy(x: &[f64], y: &[f64]) -> Advice {
    let model = &*WEIGHTS;
    let rows = x.len() / POINTS;
    debug_assert!(x.len() == rows * POINTS && y.len() == x.len());
    let mut advice = Advice { scores: vec![0.; rows * CHOICES], starts: vec![0.; rows * CHOICES] };
    let pair = |row: usize, x: &[f64], y: &[f64], scores: &mut [f32], starts: &mut [f32]| {
        let mut input = [0f32; FEATURES];
        features(x, y, &mut input);
        for ((v, m), s) in input.iter_mut().zip(&model.mean).zip(&model.scale) {
            *v = (*v - m) / s;
        }
        let hidden = model.first.apply(0, &input, rows, row).map(rectify);
        let deeper = model.second.apply(1, &hidden, rows, row).map(rectify);
        let out = model.third.apply(2, &deeper, rows, row);
        for (score, logit) in scores.iter_mut().zip(&out[1..=CHOICES]) {
            *score = logit - out[0];
        }
        starts.copy_from_slice(&out[1 + CHOICES..OUTPUTS]);
    };
    if rows >= PARALLEL {
        (x.par_chunks_exact(POINTS), y.par_chunks_exact(POINTS), advice.scores.par_chunks_exact_mut(CHOICES), advice.starts.par_chunks_exact_mut(CHOICES))
            .into_par_iter()
            .enumerate()
            .with_min_len(32)
            .for_each(|(row, (x, y, scores, starts))| pair(row, x, y, scores, starts));
    } else {
        let traces = x.as_chunks::<POINTS>().0.iter().zip(y.as_chunks::<POINTS>().0);
        let outputs = advice.scores.as_chunks_mut::<CHOICES>().0.iter_mut().zip(advice.starts.as_chunks_mut::<CHOICES>().0);
        for (row, ((x, y), (scores, starts))) in traces.zip(outputs).enumerate() {
            pair(row, x, y, scores, starts);
        }
    }
    advice
}
