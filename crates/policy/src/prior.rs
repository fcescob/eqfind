use std::sync::LazyLock;

use eqfind_core::linalg::{axpy, pairwise_sum, solve_mat};
use eqfind_core::{Mat, Prior};
use eqfind_npz::Npz;

const WEIGHTS: &[u8] = include_bytes!("../reduction_prior.npz");

struct Model {
    center: Vec<f64>,
    scale: Vec<f64>,
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: Vec<f64>,
    temperature: f64,
}

static MODEL: LazyLock<Model> = LazyLock::new(|| {
    let archive = Npz::from_bytes(WEIGHTS).expect("embedded weights are an npz archive");
    let read = |name: &str, shape: &[usize]| {
        let (found, values) = archive.f64(name).expect("embedded weights hold numeric arrays");
        assert_eq!(found, shape, "shape of embedded weight {name}");
        values
    };
    let (hidden, outputs) = (64, Prior::OPS.len());
    Model {
        center: read("center", &[FEATURES]),
        scale: read("scale", &[FEATURES]),
        w1: read("w1", &[FEATURES, hidden]),
        b1: read("b1", &[hidden]),
        w2: read("w2", &[hidden, outputs]),
        b2: read("b2", &[outputs]),
        temperature: read("temperature", &[])[0],
    }
});

impl Model {
    fn logits(&self, features: &[f64]) -> [f64; 8] {
        let mut hidden = vec![0.; self.b1.len()];
        for ((&f, (&c, &s)), row) in features.iter().zip(self.center.iter().zip(&self.scale)).zip(self.w1.chunks_exact(hidden.len())) {
            axpy(((f - c) * s).clamp(-6., 6.), row, &mut hidden);
        }
        let mut out = [0.; 8];
        for ((h, bias), row) in hidden.iter().zip(&self.b1).zip(self.w2.as_chunks::<8>().0) {
            axpy((h + bias).tanh(), row, &mut out);
        }
        out.iter_mut().zip(&self.b2).for_each(|(v, bias)| *v += bias);
        out
    }
}

const FUSED: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));
const TINY: f64 = f64::MIN_POSITIVE;
const OUTPUTS: usize = 10;
const BLOCKS: usize = 8;
const QUANTILES: [f64; 7] = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99];
const FEATURES: usize = 150;

#[inline]
fn hi(a: f64, b: f64) -> f64 {
    if b > a || b.is_nan() { b } else { a }
}

#[inline]
fn lo(a: f64, b: f64) -> f64 {
    if b < a || b.is_nan() { b } else { a }
}

fn max_of(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, hi)
}

fn min_of(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::INFINITY, lo)
}

#[inline]
fn sign(v: f64) -> f64 {
    if v > 0. {
        1.
    } else if v < 0. {
        -1.
    } else {
        v
    }
}

#[inline]
fn logabs(v: f64) -> f64 {
    hi(TINY, v.abs()).ln()
}

#[inline]
fn inverse(magnitude: f64, v: f64) -> f64 {
    if v != 0. { magnitude / v } else { 0. }
}

fn unit(m: &mut [f64], cols: usize) {
    if cols == 0 {
        return;
    }
    let rows = (m.len() / cols) as f64;
    let mut scale = vec![0f64; cols];
    for row in m.chunks_exact(cols) {
        scale.iter_mut().zip(row).for_each(|(p, v)| *p = p.max(v.abs()));
    }
    scale.iter_mut().for_each(|p| *p = p.max(TINY));
    let mut mean = vec![0.; cols];
    for row in m.chunks_exact_mut(cols) {
        for ((v, s), total) in row.iter_mut().zip(&scale).zip(&mut mean) {
            *v /= s;
            *total += *v;
        }
    }
    mean.iter_mut().for_each(|total| *total /= rows);
    let norm = &mut scale;
    norm.fill(0.);
    for row in m.chunks_exact_mut(cols) {
        for ((v, mean), energy) in row.iter_mut().zip(&mean).zip(norm.iter_mut()) {
            *v -= mean;
            *energy = if FUSED { v.mul_add(*v, *energy) } else { *energy + *v * *v };
        }
    }
    for energy in norm.iter_mut() {
        let length = energy.sqrt();
        *energy = if length > 1e-12 { length } else { 1. };
    }
    for row in m.chunks_exact_mut(cols) {
        row.iter_mut().zip(norm.iter()).for_each(|(v, length)| *v /= length);
    }
}

#[derive(Clone, Copy)]
struct Leading<'a> {
    data: &'a [f64],
    width: usize,
    cols: usize,
}

impl<'a> Leading<'a> {
    fn new(data: &'a [f64], width: usize, cols: usize) -> Self {
        Leading { data, width, cols }
    }

    fn all(data: &'a [f64], width: usize) -> Self {
        Leading { data, width, cols: width }
    }
}

fn block<const C: usize, const K: usize>(a: Leading, c0: usize, b: Leading, k0: usize, out: &mut [f64]) {
    let mut sums = [[0f64; K]; C];
    for (left, right) in a.data.chunks_exact(a.width).zip(b.data.chunks_exact(b.width)) {
        let left: &[f64; C] = left[c0..c0 + C].try_into().unwrap();
        let right: &[f64; K] = right[k0..k0 + K].try_into().unwrap();
        for (row, &factor) in sums.iter_mut().zip(left) {
            for (sum, &v) in row.iter_mut().zip(right) {
                *sum += factor * v;
            }
        }
    }
    for (c, row) in sums.iter().enumerate() {
        out[(c0 + c) * b.cols + k0..][..K].copy_from_slice(row);
    }
}

fn strip<const K: usize>(a: Leading, b: Leading, k0: usize, out: &mut [f64]) {
    let mut c0 = 0;
    while a.cols - c0 >= 4 {
        block::<4, K>(a, c0, b, k0, out);
        c0 += 4;
    }
    if a.cols - c0 >= 2 {
        block::<2, K>(a, c0, b, k0, out);
        c0 += 2;
    }
    if a.cols - c0 == 1 {
        block::<1, K>(a, c0, b, k0, out);
    }
}

fn cross_products(a: Leading, b: Leading) -> Vec<f64> {
    let mut out = vec![0.; a.cols * b.cols];
    if out.is_empty() {
        return out;
    }
    let mut k0 = 0;
    while b.cols - k0 >= 8 {
        strip::<8>(a, b, k0, &mut out);
        k0 += 8;
    }
    if b.cols - k0 >= 4 {
        strip::<4>(a, b, k0, &mut out);
        k0 += 4;
    }
    if b.cols - k0 >= 2 {
        strip::<2>(a, b, k0, &mut out);
        k0 += 2;
    }
    if b.cols - k0 == 1 {
        strip::<1>(a, b, k0, &mut out);
    }
    out
}

fn column(m: &[f64], width: usize, j: usize) -> impl Iterator<Item = f64> + '_ {
    m.iter().skip(j).step_by(width).copied()
}

fn quantiles(values: impl Iterator<Item = f64>, sorted: &mut Vec<f64>) -> [f64; 7] {
    sorted.clear();
    sorted.extend(values);
    if sorted.iter().any(|v| v.is_nan()) {
        return [f64::NAN; 7];
    }
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let last = sorted.len() - 1;
    let count = sorted.len() as f64;
    QUANTILES.map(|q| {
        let at = count * q + (1. - q) - 1.;
        let (below, above, gamma) = if at >= count - 1. { (last, last, at + 1.) } else { (at as usize, at as usize + 1, at - at.floor()) };
        let (a, b) = (sorted[below], sorted[above]);
        let diff = b - a;
        if gamma >= 0.5 { b - diff * (1. - gamma) } else { a + diff * gamma }
    })
}

fn summaries(x: &Mat, y: &[f64]) -> Vec<f64> {
    let (n, d) = x.shape();
    let count = n as f64;
    let mut out = Vec::with_capacity(FEATURES);

    let (mut peaks, mut tops, mut leasts) = (vec![0.; d], vec![f64::NEG_INFINITY; d], vec![f64::INFINITY; d]);
    for row in x.row_iter() {
        for (j, &v) in row.iter().enumerate() {
            peaks[j] = hi(peaks[j], v.abs());
            tops[j] = hi(tops[j], v);
            leasts[j] = lo(leasts[j], if v == 0. { f64::INFINITY } else { v.abs() });
        }
    }
    let mut scaled = x.as_slice().to_vec();
    for row in scaled.chunks_exact_mut(d) {
        row.iter_mut().zip(&peaks).for_each(|(v, &p)| *v /= hi(TINY, p));
    }
    let y_peak = y.iter().fold(0., |m, v| hi(m, v.abs()));
    let t: Vec<f64> = y.iter().map(|v| v / hi(TINY, y_peak)).collect();

    let share = |hits: usize| hits as f64 / count;
    out.extend([
        count.ln(),
        d as f64,
        share(y.iter().filter(|&&v| v < 0.).count()),
        share(y.iter().filter(|&&v| v == 0.).count()),
        share(y.iter().filter(|&&v| v.abs() <= 1.).count()),
        share(y.iter().filter(|&&v| v > 1.).count()),
    ]);

    let mut sorted = Vec::with_capacity(n);
    let q: Vec<[f64; 7]> = (0..d).map(|j| quantiles(column(&scaled, d, j), &mut sorted)).collect();
    let q_signed = quantiles(t.iter().copied(), &mut sorted);
    let q_magnitude = quantiles(t.iter().map(|v| v.abs()), &mut sorted);
    let mut across = vec![0.; d];
    out.extend((0..7).map(|k| min_of(q.iter().map(|column| column[k]))));
    for k in 0..7 {
        across.iter_mut().zip(&q).for_each(|(slot, column)| *slot = column[k]);
        out.push(pairwise_sum(&across) / d as f64);
    }
    out.extend((0..7).map(|k| max_of(q.iter().map(|column| column[k]))));
    out.extend((0..7).flat_map(|k| [q_signed[k], q_magnitude[k]]));
    out.extend(q_magnitude.map(|v| (logabs(v) + logabs(y_peak)).clamp(-40., 40.)));
    let negative: Vec<f64> = (0..d).map(|j| share(column(&scaled, d, j).filter(|&v| v < 0.).count())).collect();
    let magnitude: Vec<f64> = peaks.iter().map(|&p| logabs(p).clamp(-40., 40.)).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / d as f64;
    out.extend([
        min_of(negative.iter().copied()),
        min_of(magnitude.iter().copied()),
        mean(&negative),
        mean(&magnitude),
        max_of(negative.iter().copied()),
        max_of(magnitude.iter().copied()),
    ]);

    let y_max = max_of(y.iter().copied());
    let y_least = min_of(y.iter().map(|&v| if v == 0. { f64::INFINITY } else { v.abs() }));
    let mut response = vec![0.; n * OUTPUTS];
    for ((row, &v), &s) in response.as_chunks_mut::<OUTPUTS>().0.iter_mut().zip(y).zip(&t) {
        *row = [s, logabs(v), (v - y_max).exp(), s * s, inverse(y_least, v), sign(s) * s.abs().sqrt(), s.cbrt(), v.clamp(-1., 1.).asin(), s.abs(), sign(s)];
    }
    unit(&mut response, OUTPUTS);

    let wide = BLOCKS * d;
    let mut reciprocal = vec![0.; n * d];
    let mut basis = vec![0.; n * wide];
    for (((row, raw), unit_row), reciprocal_row) in
        basis.chunks_exact_mut(wide).zip(x.row_iter()).zip(scaled.chunks_exact(d)).zip(reciprocal.chunks_exact_mut(d))
    {
        for j in 0..d {
            let (v, s) = (raw[j], unit_row[j]);
            let r = inverse(leasts[j], v);
            reciprocal_row[j] = r;
            let block: [f64; BLOCKS] = [s, s * s, r, logabs(v), v.sin(), v.cos(), sign(s) * s.abs().sqrt(), (v - tops[j]).exp()];
            for (b, value) in block.into_iter().enumerate() {
                row[b * d + j] = value;
            }
        }
    }
    unit(&mut basis, wide);

    let corr = cross_products(Leading::all(&basis, wide), Leading::all(&response, OUTPUTS));
    let linear = &corr[..d * OUTPUTS];
    let by_output = |k: usize| linear.iter().skip(k).step_by(OUTPUTS).copied();
    out.extend((0..OUTPUTS).map(|k| min_of(by_output(k))));
    out.extend((0..OUTPUTS).map(|k| max_of(by_output(k))));
    out.extend((0..OUTPUTS).map(|k| by_output(k).fold(0., |total, v| total + v * v)));
    out.extend((0..OUTPUTS).map(|k| max_of(corr.iter().skip(k).step_by(OUTPUTS).map(|v| v.abs()))));
    out.extend(corr.chunks_exact(d * OUTPUTS).map(|block| max_of(block.iter().step_by(OUTPUTS).map(|v| v.abs()))));
    let log_to_log = || corr[3 * d * OUTPUTS..4 * d * OUTPUTS].iter().skip(1).step_by(OUTPUTS).copied();
    out.extend([min_of(log_to_log()), max_of(log_to_log())]);

    let additive = 2 * d;
    let pairs = d * (d - 1) / 2;
    let mut interactions = vec![0.; n * pairs];
    if pairs > 0 {
        for (products, row) in interactions.chunks_exact_mut(pairs).zip(basis.chunks_exact(wide)) {
            let mut slot = products.iter_mut();
            for i in 0..d {
                for j in i + 1..d {
                    *slot.next().unwrap() = row[i] * row[j];
                }
            }
        }
        unit(&mut interactions, pairs);
    }
    let mut gram = Mat::from_vec(additive, additive, cross_products(Leading::new(&basis, wide, additive), Leading::new(&basis, wide, additive)));
    for a in 0..additive {
        gram[(a, a)] += 1e-7;
    }
    let against_pairs = cross_products(Leading::new(&basis, wide, additive), Leading::all(&interactions, pairs));
    let width = OUTPUTS + pairs;
    let mut moments = Mat::zeros(additive, width);
    for a in 0..additive {
        moments.row_mut(a)[..OUTPUTS].copy_from_slice(&corr[a * OUTPUTS..(a + 1) * OUTPUTS]);
        moments.row_mut(a)[OUTPUTS..].copy_from_slice(&against_pairs[a * pairs..(a + 1) * pairs]);
    }
    let fit = solve_mat(&gram, &moments).expect("the ridge keeps the Gram matrix nonsingular");
    let mut fitted = vec![0.; width];
    let mut residual = [0.; OUTPUTS];
    for (i, (probes, target)) in basis.chunks_exact(wide).zip(response.as_chunks_mut::<OUTPUTS>().0).enumerate() {
        fitted.fill(0.);
        for (a, &probe) in probes[..additive].iter().enumerate() {
            axpy(probe, fit.row(a), &mut fitted);
        }
        for ((v, f), total) in target.iter_mut().zip(&fitted).zip(&mut residual) {
            *v -= f;
            *total += *v * *v;
        }
        interactions[i * pairs..(i + 1) * pairs].iter_mut().zip(&fitted[OUTPUTS..]).for_each(|(v, f)| *v -= f);
    }
    out.extend(residual);
    out.extend(residual.map(|v| (v + 1e-12).ln()));
    if pairs > 0 {
        unit(&mut interactions, pairs);
        let cross = cross_products(Leading::all(&interactions, pairs), Leading::all(&response, OUTPUTS));
        out.extend((0..OUTPUTS).map(|k| max_of(cross.iter().skip(k).step_by(OUTPUTS).map(|v| v.abs()))));
        out.extend((0..OUTPUTS).map(|k| cross.iter().skip(k).step_by(OUTPUTS).fold(0., |total, v| total + v * v)));
    } else {
        out.extend([0.; 2 * OUTPUTS]);
    }

    let mut reduced = vec![0.; n * additive];
    for (((row, factors), inverses), &s) in reduced.chunks_exact_mut(additive).zip(scaled.chunks_exact(d)).zip(reciprocal.chunks_exact(d)).zip(&t) {
        let (times, over) = row.split_at_mut(d);
        times.iter_mut().zip(factors).for_each(|(v, f)| *v = f * s);
        over.iter_mut().zip(inverses).for_each(|(v, f)| *v = f * s);
    }
    unit(&mut reduced, additive);
    let fits = cross_products(Leading::all(&basis, wide), Leading::all(&reduced, additive));
    let mut pivot = vec![f64::NEG_INFINITY; additive];
    let mut other = vec![0.; additive];
    for (c, row) in fits.chunks_exact(additive).enumerate() {
        let j = c % d;
        for (m, fit) in row.iter().enumerate() {
            let best = if m % d == j { &mut pivot[m] } else { &mut other[m] };
            *best = hi(*best, fit.abs());
        }
    }
    let (pivot, other) = (pivot.chunks_exact(d), other.chunks_exact(d));
    out.extend(pivot.clone().map(|p| min_of(p.iter().copied())));
    out.extend(other.clone().map(|o| max_of(o.iter().copied())));
    out.extend(other.zip(pivot).map(|(o, p)| max_of(o.iter().zip(p).map(|(o, p)| o - p))));
    debug_assert_eq!(out.len(), FEATURES);
    out
}

pub fn predict(x: &Mat, y: &[f64]) -> Prior {
    let model = &*MODEL;
    let mut logits = model.logits(&summaries(x, y));
    logits.iter_mut().for_each(|v| *v /= model.temperature);
    let top = max_of(logits);
    let p = logits.map(|v| (v - top).exp());
    let total = pairwise_sum(&p);
    let [add, mul, div, sqrt, log, exp, trig, power] = p.map(|v| v / total);
    Prior { add, mul, div, sqrt, log, exp, trig, power }
}
