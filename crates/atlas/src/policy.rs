use std::collections::HashSet;

use eqfind_core::Mat;
use eqfind_core::linalg::{dot, lstsq, max_abs, mean, norm, pairwise_sum, pinv, ptp};
use eqfind_leaf::numpy::tanh;

use crate::screen::screen;
use crate::support::{argpartition, argsort_into, argsort_stable, clip, maximum, rint, sign, solve_small};
use crate::terms::{self, Binding, DESCRIPTORS, Vocabulary};
use crate::weights::weights;

const SHORT: usize = 40;

const FEATURES: usize = 28 + QUICK + 14 + DESCRIPTORS + 1;

pub(crate) fn scale_row(row: &mut [f64], n: usize) {
    let scale = maximum(max_abs(&row[..n]), f64::MIN_POSITIVE);
    row.iter_mut().for_each(|v| *v /= scale);
    let center = pairwise_sum(&row[..n]) / n as f64;
    row.iter_mut().for_each(|v| *v -= center);
    let again = pairwise_sum(&row[..n]) / n as f64;
    let spread = maximum((pairwise_squares(&row[..n], again) / n as f64).sqrt(), 1e-13);
    row.iter_mut().for_each(|v| *v = clip(*v / spread, -30., 30.));
}

fn pairwise_squares(v: &[f64], center: f64) -> f64 {
    let n = v.len();
    let term = |x: f64| (x - center) * (x - center);
    if n < 8 {
        let mut acc = if n == 0 { return 0. } else { term(v[0]) };
        for &x in &v[1..] {
            acc += term(x);
        }
        return acc;
    }
    if n <= 128 {
        let mut r = [term(v[0]), term(v[1]), term(v[2]), term(v[3]), term(v[4]), term(v[5]), term(v[6]), term(v[7])];
        let mut i = 8;
        while i + 8 <= n {
            for k in 0..8 {
                r[k] += term(v[i + k]);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += term(v[i]);
            i += 1;
        }
        return res;
    }
    let mut half = n / 2;
    half -= half % 8;
    pairwise_squares(&v[..half], center) + pairwise_squares(&v[half..], center)
}

fn scale_column(column: &[f64], n: usize) -> Vec<f64> {
    let scale = maximum(max_abs(&column[..n]), f64::MIN_POSITIVE);
    let mut t: Vec<f64> = column.iter().map(|v| v / scale).collect();
    let sequential = |v: &[f64]| v.iter().fold(0., |s, x| s + x);
    let center = sequential(&t[..n]) / n as f64;
    t.iter_mut().for_each(|v| *v -= center);
    let again = sequential(&t[..n]) / n as f64;
    let variance = t[..n].iter().fold(0., |s, v| s + (v - again) * (v - again)) / n as f64;
    let spread = maximum(variance.sqrt(), 1e-13);
    t.iter_mut().for_each(|v| *v = clip(*v / spread, -30., 30.));
    t
}

pub(crate) fn scale_table(x: &[&[f64]], m: usize, n: usize) -> Vec<Vec<f64>> {
    if let [only] = x {
        let mut t = only[..m].to_vec();
        scale_row(&mut t, n);
        return vec![t];
    }
    x.iter().map(|c| scale_column(&c[..m], n)).collect()
}

pub(crate) struct Nuisance {
    pub(crate) b: Mat,
    pub(crate) head: Mat,
    pub(crate) inv: Mat,
}

impl Nuisance {
    pub(crate) fn of(b: Mat, n: usize, rcond: f64) -> Option<Nuisance> {
        let head = b.slice_rows(0, n);
        let inv = pinv(&head, Some(rcond)).ok()?;
        Some(Nuisance { b, head, inv })
    }

    pub(crate) fn residual(&self, t: &[f64]) -> Vec<f64> {
        let n = self.head.rows();
        let fitted = self.b.matvec(&self.inv.matvec(&t[..n]));
        t.iter().zip(&fitted).map(|(a, f)| a - f).collect()
    }
}

pub(crate) fn nuisance(x: &[Vec<f64>], n: usize) -> Option<Nuisance> {
    let d = x.len();
    let m = x.first().map_or(0, |c| c.len());
    let quadratic = 3 * (d + 1) * (d + 2) <= 4 * n;
    let p = 1 + d + if quadratic { d * (d + 1) / 2 } else { 0 };
    let mut b = Mat::zeros(m, p);
    for i in 0..m {
        let row = b.row_mut(i);
        row[0] = 1.;
        for (j, column) in x.iter().enumerate() {
            row[1 + j] = column[i];
        }
        if quadratic {
            let mut at = 1 + d;
            for j in 0..d {
                for k in j..d {
                    row[at] = x[j][i] * x[k][i];
                    at += 1;
                }
            }
        }
    }
    Nuisance::of(b, n, 1e-8)
}

const QUICK: usize = 10;

fn quick(w: &Mat, x: &[Vec<f64>], target: &[f64], n: usize, old: &Nuisance) -> Option<Mat> {
    let d = x.len();
    let count = w.rows();
    let t = &target[..n];
    let r = &old.residual(t)[..n];
    let xn = Mat::from_fn(n, d, |i, j| x[j][i]);
    let beta = lstsq(&xn, t, Some(1e-8)).ok()?.x;
    let fitted = xn.matvec(&beta);
    let raw: Vec<f64> = t.iter().zip(&fitted).map(|(a, f)| a - f).collect();
    let mut residuals = Mat::zeros(n, 3);
    for (k, v) in [&raw[..], r, t].into_iter().enumerate() {
        let size = maximum(norm(v), 1e-10);
        for (i, a) in v.iter().enumerate() {
            residuals[(i, k)] = a / size;
        }
    }
    let probe = Mat::from_fn(n, 3 + 2 * d, |i, j| match j {
        j if j < 3 => residuals[(i, j)],
        j if j < 3 + d => x[j - 3][i] * residuals[(i, 0)],
        j => x[j - 3 - d][i] * residuals[(i, 1)],
    });
    let c = w.matmul(&probe);
    let root = (n as f64).sqrt();
    let centered = w.map(|v| v * v - 1.);
    let sq = centered.matmul(&residuals);
    let linear = Mat::from_fn(n, d + 1, |i, j| old.b[(i, j)]);
    let mut fresh = w.matmul(&linear).matmul(&pinv(&linear, Some(1e-8)).ok()?);
    for i in 0..count {
        let dst = fresh.row_mut(i);
        for (dst, &a) in dst.iter_mut().zip(w.row(i)) {
            *dst = a - *dst;
        }
        let size = maximum(norm(dst), 1e-9);
        dst.iter_mut().for_each(|v| *v /= size);
    }
    let directions = Mat::from_fn(n, 1 + d, |i, j| if j == 0 { residuals[(i, 1)] } else { x[j - 1][i] * residuals[(i, 1)] });
    let exposed = fresh.matmul(&directions);
    let mut out = Mat::zeros(count, QUICK);
    for i in 0..count {
        let (ci, dst) = (c.row(i), out.row_mut(i));
        let scaled = |v: f64| v.abs() / root;
        dst[0] = scaled(ci[0]);
        dst[1] = scaled(ci[1]);
        dst[2] = scaled(ci[2]);
        dst[3] = ci[3..3 + d].iter().map(|&v| scaled(v)).fold(f64::NEG_INFINITY, maximum);
        dst[4] = ci[3 + d..].iter().map(|&v| scaled(v)).fold(f64::NEG_INFINITY, maximum);
        let size = maximum(pairwise_squares(centered.row(i), 0.).sqrt(), 1e-9);
        for k in 0..3 {
            dst[5 + k] = sq[(i, k)].abs() / size;
        }
        let e = exposed.row(i);
        dst[8] = e[0].abs();
        dst[9] = e[1..].iter().map(|v| v.abs()).fold(f64::NEG_INFINITY, maximum);
    }
    Some(out)
}

struct Quotient<'a, const TARGETS: usize> {
    n: usize,
    x: &'a [Vec<f64>],
    old: &'a Nuisance,
    residual: [Vec<f64>; TARGETS],
    norm: [f64; TARGETS],
}

impl<'a, const TARGETS: usize> Quotient<'a, TARGETS> {
    fn new(x: &'a [Vec<f64>], targets: [&[f64]; TARGETS], n: usize, old: &'a Nuisance) -> Self {
        let residual = targets.map(|target| old.residual(target));
        let size = |r: &Vec<f64>| maximum(r[..n].iter().fold(0., |s, v| s + v * v) / n as f64, 1e-15);
        let norm = residual.each_ref().map(size);
        Quotient { n, x, old, residual, norm }
    }

    fn row(&self, z: &[f64], out: &mut [f64]) {
        let (n, m) = (self.n, z.len());
        let mut core: Vec<Vec<f64>> = vec![z.to_vec(), z.iter().map(|v| v * v).collect()];
        for column in self.x {
            core.push(z.iter().zip(column).map(|(a, b)| a * b).collect());
        }
        let linked: Vec<Vec<f64>> = vec![
            z.iter().map(|v| v.sin()).collect(),
            z.iter().map(|v| v.cos()).collect(),
            z.iter().map(|&v| tanh(v)).collect(),
            z.iter().map(|v| v.atan()).collect(),
            z.iter().map(|v| (1. + v * v).sqrt()).collect(),
            z.iter().map(|v| 1. / (1. + v * v)).collect(),
        ];
        for (block, space) in [core, linked].into_iter().enumerate() {
            let k = space.len();
            let mut r: Vec<Vec<f64>> = Vec::with_capacity(k);
            let mut size = Vec::with_capacity(k);
            for c in &space {
                let mut col = self.old.residual(c);
                let s = (col[..n].iter().fold(0., |s, v| s + v * v) / n as f64).sqrt();
                let scale = maximum(s, 1e-7);
                col.iter_mut().for_each(|v| *v /= scale);
                size.push(s);
                r.push(col);
            }
            let mut gram = vec![0.; k * k];
            for i in 0..k {
                for j in i..k {
                    let value = dot(&r[i][..n], &r[j][..n]);
                    gram[i * k + j] = value;
                    gram[j * k + i] = value;
                }
                gram[i * k + i] += n as f64 * 2e-7;
            }
            let at = block * 14;
            let mut beta = Vec::with_capacity(k);
            let mut diff = vec![0.; m];
            let mut system = Vec::with_capacity(gram.len());
            for (t, target) in self.residual.iter().enumerate() {
                beta.clear();
                beta.extend(r.iter().map(|c| dot(&c[..n], &target[..n])));
                system.clone_from(&gram);
                if !solve_small(&mut system, &mut beta, k) {
                    beta.fill(f64::NAN);
                }
                diff.fill(0.);
                for (c, &b) in r.iter().zip(&beta) {
                    for (dst, &v) in diff.iter_mut().zip(c) {
                        *dst += v * b;
                    }
                }
                for (dst, &v) in diff.iter_mut().zip(target) {
                    *dst -= v;
                }
                let inside = diff[..n].iter().fold(0., |s, v| s + v * v) / n as f64 / self.norm[t];
                let outside = diff[n..].iter().fold(0., |s, v| s + v * v) / (m - n) as f64 / self.norm[t];
                out[at + t] = (inside + 1e-16).ln();
                out[at + 3 + t] = (outside + 1e-16).ln();
                if TARGETS == 1 {
                    continue;
                }
                let absolute = diff[n..].iter().fold(0., |s, v| s + v.abs()) / (m - n) as f64;
                out[at + 6 + t] = (absolute + 1e-10).ln();
                let peak = beta.iter().fold(f64::NEG_INFINITY, |s, v| maximum(s, v.abs()));
                out[at + 9 + t] = (peak + 1e-10).ln();
            }
            if TARGETS > 1 {
                out[at + 12] = (mean(&size) + 1e-10).ln();
                out[at + 13] = (size[0] + 1e-10).ln();
            }
        }
    }
}

fn signature(w: &[f64]) -> Vec<i64> {
    let mut peak = 0;
    for (i, v) in w.iter().enumerate() {
        if v.abs() > w[peak].abs() {
            peak = i;
        }
    }
    let s = sign(w[peak]);
    w.iter().map(|v| rint(v * s * 1e6) as i64).collect()
}

#[derive(Clone)]
pub(crate) struct Bank {
    layout: std::sync::Arc<terms::Layout>,
    slots: usize,
    valid: Vec<bool>,
    z: Mat,
}

impl Bank {
    pub(crate) fn new(x: &[&[f64]], y: &[f64], vocab: Vocabulary, slots: usize) -> Bank {
        let layout = terms::layout(x.len(), vocab);
        let count = layout.bindings.len();
        let mut bank = Bank { layout, slots: 0, valid: vec![false; count], z: Mat::zeros(count, y.len().min(160)) };
        bank.extend(x, slots);
        bank
    }

    fn extend(&mut self, x: &[&[f64]], slots: usize) {
        let m = self.z.cols();
        let n = 3 * m / 4;
        let head: Vec<&[f64]> = x.iter().map(|c| &c[..m]).collect();
        terms::visit(&head, &self.layout, self.slots..slots, |k, row| {
            if max_abs(row) < 1e45 && ptp(&row[..n]) > 0. {
                self.valid[k] = true;
                let dst = self.z.row_mut(k);
                dst.copy_from_slice(row);
                scale_row(dst, n);
            }
        });
        self.slots = slots;
    }
}

struct Sketch {
    layout: std::sync::Arc<crate::terms::Layout>,
    ids: Vec<usize>,
    z: Mat,
    xs: Vec<Vec<f64>>,
    t: Vec<f64>,
    old: Nuisance,
    quick: Mat,
    gain: Vec<f64>,
    m: usize,
    n: usize,
}

impl Sketch {
    #[cfg(test)]
    fn new(x: &[&[f64]], y: &[f64], vocab: Vocabulary) -> Option<Sketch> {
        Self::from_bank(x, y, Bank::new(x, y, vocab, x.len()))
    }

    fn from_bank(x: &[&[f64]], y: &[f64], Bank { layout, valid, z, .. }: Bank) -> Option<Sketch> {
        let m = y.len().min(160);
        let n = 3 * m / 4;
        let d = x.len();
        let ids: Vec<usize> = (0..valid.len()).filter(|&k| valid[k]).collect();
        if ids.is_empty() {
            return None;
        }
        let mut w = Mat::zeros(ids.len(), n);
        for (i, &k) in ids.iter().enumerate() {
            w.row_mut(i).copy_from_slice(&z.row(k)[..n]);
        }
        let xs = scale_table(x, m, n);
        let mut t = y[..m].to_vec();
        scale_row(&mut t, n);
        let old = nuisance(&xs, n)?;
        let quick = quick(&w, &xs, &t, n, &old)?;
        let gain = screen(&w, d, &t[..n], &old.head, &old.inv);
        Some(Sketch { layout, ids, z, xs, t, old, quick, gain, m, n })
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn binding(&self, candidate: usize) -> &Binding {
        &self.layout.bindings[self.ids[candidate]]
    }

    fn select(&self, count: usize, newest: Option<usize>) -> Vec<usize> {
        let candidates = self.len();
        let top = candidates.min(3 * count);
        let mut rr = vec![0.; candidates];
        for j in 0..QUICK {
            let negated: Vec<f64> = self.quick.col_iter(j).map(|v| -v).collect();
            let mut order = argpartition(&negated, top - 1);
            order.truncate(top);
            argsort_into(&negated, &mut order);
            let weight = if j >= 8 { 2. } else { 1. };
            for (rank, &i) in order.iter().enumerate() {
                rr[i] += weight / (3 + rank) as f64;
            }
        }
        let negated: Vec<f64> = self.gain.iter().map(|v| -v).collect();
        for &i in argsort_stable(&negated).iter().take((count / 3).max(1)) {
            if self.gain[i] > 1. {
                rr[i] += 2.;
            }
        }
        if let Some(newest) = newest {
            let mut eligible: Vec<usize> = (0..candidates).filter(|&i| self.binding(i).operands.contains(&newest)).collect();
            let negated: Vec<f64> = rr.iter().map(|v| -v).collect();
            argsort_into(&negated, &mut eligible);
            for &i in eligible.iter().take(count / 2) {
                rr[i] += 5.;
            }
        }
        for (score, &g) in rr.iter_mut().zip(&self.gain) {
            if g > 24. {
                *score += 10.;
            }
        }
        let negated: Vec<f64> = rr.iter().map(|v| -v).collect();
        let order = argsort_stable(&negated);
        let width = self.m.min(10);
        let mut signatures: HashSet<Vec<i64>> = self.xs.iter().map(|c| signature(&c[..width])).collect();
        let mut pick = Vec::new();
        for &i in &order {
            if !signatures.insert(signature(&self.z.row(self.ids[i])[..width])) {
                continue;
            }
            pick.push(i);
            if pick.len() == count {
                break;
            }
        }
        pick
    }

    fn features(&self, pick: &[usize], newest: Option<usize>) -> Vec<f32> {
        let (m, n, d) = (self.m, self.n, self.xs.len());
        let mut second: Vec<f64> = self.t.iter().map(|v| (3. * v).asinh()).collect();
        scale_row(&mut second, n);
        let mut third: Vec<f64> = self.t.iter().map(|v| v * v).collect();
        scale_row(&mut third, n);
        let t = &self.t;
        let quotient = Quotient::new(&self.xs, [t, &second, &third], n, &self.old);
        let mut features = vec![0f32; pick.len() * FEATURES];
        let mut row = vec![0f64; FEATURES];
        let mut scratch = vec![0f64; m];
        for (slot, &i) in pick.iter().enumerate() {
            let binding = self.binding(i);
            let z = self.z.row(self.ids[i]);
            quotient.row(z, &mut row[..28]);
            row[28..28 + QUICK].copy_from_slice(self.quick.row(i));
            let mut at = 28 + QUICK;
            let mut average = |f: &dyn Fn(usize) -> f64| {
                for (k, dst) in scratch.iter_mut().enumerate() {
                    *dst = f(k);
                }
                mean(&scratch)
            };
            for parent in [binding.operands[0], binding.operands[binding.operands.len() - 1]] {
                let axis = &self.xs[parent];
                row[at] = average(&|k| axis[k] * t[k]).abs();
                row[at + 1] = average(&|k| z[k] * axis[k]).abs();
                row[at + 2] = average(&|k| (z[k] * z[k] - 1.) * axis[k]).abs();
                row[at + 3] = average(&|k| z[k] * axis[k] * t[k]).abs();
                at += 4;
            }
            row[at] = z.iter().fold(f64::NEG_INFINITY, |s, v| maximum(s, v.abs()));
            row[at + 1] = average(&|k| z[k].powf(3.));
            row[at + 2] = average(&|k| z[k].powf(4.));
            row[at + 3] = d as f64;
            row[at + 4] = (n as f64).ln();
            row[at + 5] = if newest.is_some_and(|k| binding.operands.contains(&k)) { 1. } else { 0. };
            at += 6;
            let desc = &self.layout.features[self.ids[i] * DESCRIPTORS..(self.ids[i] + 1) * DESCRIPTORS];
            for (dst, &v) in row[at..at + DESCRIPTORS].iter_mut().zip(desc) {
                *dst = v as f64;
            }
            row[at + DESCRIPTORS] = self.gain[i];
            for (dst, &v) in features[slot * FEATURES..(slot + 1) * FEATURES].iter_mut().zip(&row) {
                *dst = feature(v);
            }
        }
        features
    }

    fn geometric(&self, pick: &[usize]) -> Vec<f32> {
        let quotient = Quotient::new(&self.xs, [&self.t[..]], self.n, &self.old);
        let mut row = [0.; 28];
        pick.iter()
            .map(|&i| {
                quotient.row(self.z.row(self.ids[i]), &mut row);
                geometric_score(feature(row[0]), feature(row[3]), feature(row[14]), feature(row[17]))
            })
            .collect()
    }
}

fn feature(v: f64) -> f32 {
    let clipped = clip(v, -60., 60.) as f32;
    if clipped.is_nan() { 0. } else { clipped }
}

fn geometric_score(fit: f32, direct: f32, linked_fit: f32, linked: f32) -> f32 {
    let a = direct + 0.1f32 * (direct - fit).abs();
    let b = linked + 0.1f32 * (linked - linked_fit).abs();
    -(if a.is_nan() || b.is_nan() { f32::NAN } else { a.min(b) })
}

#[cfg(test)]
struct Shortlist {
    moves: Vec<Binding>,
    features: Vec<f32>,
}

#[cfg(test)]
fn shortlist(x: &[&[f64]], y: &[f64], vocab: Vocabulary, count: usize, newest: Option<usize>) -> Option<Shortlist> {
    let sketch = Sketch::new(x, y, vocab)?;
    let pick = sketch.select(count, newest);
    let moves = pick.iter().map(|&i| sketch.binding(i).clone()).collect();
    Some(Shortlist { moves, features: sketch.features(&pick, newest) })
}

fn scores(features: &[f32], learned: bool) -> Vec<f32> {
    let rows = features.len() / FEATURES;
    if learned {
        let model = weights();
        let logits = eqfind_attention::forward(features, 1, model);
        let width = model.outputs();
        return (0..rows).map(|i| logits[i * width] + 0.35f32 * logits[i * width + 1]).collect();
    }
    (0..rows)
        .map(|i| {
            let f = &features[i * FEATURES..(i + 1) * FEATURES];
            geometric_score(f[0], f[3], f[14], f[17])
        })
        .collect()
}

fn pairwise_sum_f32(v: &[f32]) -> f32 {
    let n = v.len();
    if n < 8 {
        let mut acc = if n == 0 { return 0. } else { v[0] };
        for &x in &v[1..] {
            acc += x;
        }
        return acc;
    }
    if n <= 128 {
        let mut r = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]];
        let mut i = 8;
        while i + 8 <= n {
            for k in 0..8 {
                r[k] += v[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += v[i];
            i += 1;
        }
        return res;
    }
    let mut half = n / 2;
    half -= half % 8;
    pairwise_sum_f32(&v[..half]) + pairwise_sum_f32(&v[half..])
}

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let mut peak = f32::NEG_INFINITY;
    for &v in x {
        if v.is_nan() {
            peak = f32::NAN;
            break;
        }
        peak = peak.max(v);
    }
    if !peak.is_finite() {
        peak = 0.;
    }
    let shifted: Vec<f32> = x.iter().map(|v| v - peak).collect();
    let total = pairwise_sum_f32(&shifted.iter().map(|v| v.exp()).collect::<Vec<_>>());
    let log_total = total.ln();
    shifted.iter().map(|v| v - log_total).collect()
}

pub(crate) fn rank(x: &[&[f64]], y: &[f64], learned: bool, vocab: Vocabulary, newest: Option<usize>, width: usize) -> Vec<(Binding, f64)> {
    rank_bank(x, y, learned, newest, width, Bank::new(x, y, vocab, x.len()))
}

pub(crate) fn rank_bank(x: &[&[f64]], y: &[f64], learned: bool, newest: Option<usize>, width: usize, mut bank: Bank) -> Vec<(Binding, f64)> {
    if bank.slots < x.len() {
        bank.extend(x, x.len());
    }
    let Some(sketch) = Sketch::from_bank(x, y, bank) else { return Vec::new() };
    let pick = sketch.select(SHORT, newest);
    if pick.is_empty() {
        return Vec::new();
    }
    let logits = if learned { scores(&sketch.features(&pick, newest), true) } else { sketch.geometric(&pick) };
    let s = log_softmax(&logits);
    best(&s, width).into_iter().map(|i| (sketch.binding(pick[i]).clone(), s[i] as f64)).collect()
}

fn best(s: &[f32], width: usize) -> Vec<usize> {
    let negated: Vec<f64> = s.iter().map(|&v| -(v as f64)).collect();
    let mut order: Vec<usize> = (0..s.len()).collect();
    argsort_into(&negated, &mut order);
    order.truncate(width);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_prefix_preserves_geometric_rank_across_domain_changes() {
        let x = Mat::from_fn(113, 4, |i, j| {
            let v = ((i + 1) as f64 * (j + 2) as f64).sin();
            if j == 2 { v + 1.5 } else { v }
        });
        let cols = x.columns();
        let y: Vec<f64> = cols[0].iter().zip(&cols[1]).map(|(a, b)| (a - b).cos() + b).collect();
        let vocab = Vocabulary::Fixed;
        let mut panel = [&cols[0][..], &cols[1][..], &cols[2][..]];
        let common = Bank::new(&panel, &y, vocab, 2);
        for suffix in &cols[2..] {
            panel[2] = suffix;
            let full = shortlist(&panel, &y, vocab, SHORT, Some(2)).unwrap();
            let logits = log_softmax(&scores(&full.features, false));
            let expected: Vec<_> = best(&logits, 7).into_iter().map(|i| (full.moves[i].clone(), logits[i] as f64)).collect();
            assert_eq!(rank_bank(&panel, &y, false, Some(2), 7, common.clone()), expected);
        }
    }
}
