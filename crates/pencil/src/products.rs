use std::ops::Range;
use std::sync::OnceLock;

use eqfind_core::Mat;
use eqfind_core::linalg::matmul_f32;
use rayon::prelude::*;

use crate::support::{fused, norm};

const GATES: usize = 96;
const ROWS: usize = 4;
const CHUNK: usize = 256;
const PARALLEL_WORK: usize = 1 << 23;
const BATCH: usize = 4;
const MARGIN: f64 = 10.;
const PROBE: usize = 64;
const DENSE: f64 = 1. / 16.;

fn rounding(n: usize) -> f64 {
    (n + 4) as f64 / (1u64 << 24) as f64
}

#[inline(always)]
fn beyond<T: PartialOrd>(value: T, bound: T) -> bool {
    value > bound
}

fn dot3(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    let mut acc = [0f64; 8];
    let ((xs, x_tail), (ys, y_tail), (zs, z_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>(), c.as_chunks::<8>());
    for ((x, y), z) in xs.iter().zip(ys).zip(zs) {
        for l in 0..8 {
            acc[l] = fused(x[l] * y[l], z[l], acc[l]);
        }
    }
    let mut tail = 0.;
    for ((x, y), z) in x_tail.iter().zip(y_tail).zip(z_tail) {
        tail = fused(x * y, *z, tail);
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

fn contractions_batch(rows: [&[f64]; BATCH], a: [&[f64]; BATCH], b: [&[f64]; BATCH], n: usize) -> ([f64; BATCH], [f64; BATCH]) {
    let [r0, r1, r2, r3] = rows.map(|v| &v[..n]);
    let [a0, a1, a2, a3] = a.map(|v| &v[..n]);
    let [b0, b1, b2, b3] = b.map(|v| &v[..n]);
    let (mut x0, mut x1, mut x2, mut x3) = (0., 0., 0., 0.);
    let (mut y0, mut y1, mut y2, mut y3) = (0., 0., 0., 0.);
    for t in 0..n {
        x0 = fused(r0[t], a0[t], x0);
        y0 = fused(r0[t], b0[t], y0);
        x1 = fused(r1[t], a1[t], x1);
        y1 = fused(r1[t], b1[t], y1);
        x2 = fused(r2[t], a2[t], x2);
        y2 = fused(r2[t], b2[t], y2);
        x3 = fused(r3[t], a3[t], x3);
        y3 = fused(r3[t], b3[t], y3);
    }
    ([x0, x1, x2, x3], [y0, y1, y2, y3])
}

type Passed = (u32, u32, f64);

struct Lifted {
    gates: Vec<usize>,
    first: Vec<f64>,
    signal: Vec<f64>,
    single: Vec<f32>,
    reach: Vec<f32>,
    roundoff: Vec<f64>,
    wide: Option<Mat>,
}

struct Block {
    rows: Range<usize>,
    packed: OnceLock<Mat>,
}

pub(crate) struct Bank {
    cols: usize,
    index: Vec<u32>,
    single: Vec<f32>,
    norms: Vec<f64>,
    lengths: Vec<f32>,
    blocks: Vec<Block>,
}

impl Bank {
    pub fn new(bank: &Mat) -> Bank {
        let cols = bank.cols();
        let (mut index, mut single, mut norms, mut lengths) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, row) in bank.row_iter().enumerate() {
            if row.iter().all(|v| *v == 0.) {
                continue;
            }
            let length = norm(row) * (1. + 1e-9);
            index.push(i as u32);
            single.extend(row.iter().map(|&v| v as f32));
            norms.push(length);
            lengths.push((length * (1. + 1e-6)) as f32);
        }
        let blocks = (0..index.len()).step_by(CHUNK).map(|i| Block { rows: i..index.len().min(i + CHUNK), packed: OnceLock::new() }).collect();
        Bank { cols, index, single, norms, lengths, blocks }
    }

    fn lift(&self, bank: &Mat, gates: Range<usize>, first: &[f64], signal: &[f64]) -> Lifted {
        let n = self.cols;
        let gates: Vec<usize> = gates.filter(|&g| self.index.binary_search(&(g as u32)).is_ok()).collect();
        let count = gates.len();
        let (mut lifted, mut seen) = (Vec::with_capacity(count * n), Vec::with_capacity(count * n));
        let mut single = vec![0f32; count * n];
        let mut reach = Vec::with_capacity(count);
        let mut roundoff = Vec::with_capacity(count);
        for (j, &gate) in gates.iter().enumerate() {
            let row = bank.row(gate);
            lifted.extend(row.iter().zip(first).map(|(g, f)| g * f));
            seen.extend(row.iter().zip(signal).map(|(g, s)| g * s));
            let annihilated = &lifted[j * n..];
            let visible = MARGIN * norm(&seen[j * n..]);
            let length = norm(annihilated);
            reach.push(if annihilated.iter().all(|v| v.abs() < 1e37) {
                ((rounding(n) * length + visible + 1e-36) * (1. + 1e-6)) as f32
            } else {
                f32::INFINITY
            });
            // Bound the difference between the two GEMM dots and their
            // ordered replays. Each order has at most 2n roundings per
            // dot; Cauchy bounds the absolute products by the two norms.
            roundoff.push(4. * n as f64 * f64::EPSILON * (length + visible) + 1e-36);
            for (row, v) in single.chunks_exact_mut(count).zip(annihilated) {
                row[j] = *v as f32;
            }
        }
        let mut lifted = Lifted { gates, first: lifted, signal: seen, single, reach, roundoff, wide: None };
        if count > 0 && self.nearly_cancelling(&lifted) {
            lifted.wide = Some(self.paired(&lifted));
        }
        lifted
    }

    // If cancellation makes the single-precision filter too permissive,
    // screen both contractions together instead of replaying every pair.
    fn paired(&self, lifted: &Lifted) -> Mat {
        Mat::from_fn(self.cols, 2 * lifted.gates.len(), |t, j| {
            let index = (j / 2) * self.cols + t;
            if j % 2 == 0 { lifted.first[index] } else { lifted.signal[index] }
        })
    }

    fn open(&self, kept: Range<usize>, lifted: &Lifted, found: &mut Vec<(u32, u32)>) {
        let (n, count) = (self.cols, lifted.gates.len());
        let contracted = matmul_f32(&self.single[kept.start * n..kept.end * n], kept.len(), n, &lifted.single, count);
        for (local, values) in kept.zip(contracted.chunks_exact(count)) {
            let length = self.lengths[local];
            let open = |value: &f32, reach: &f32| !beyond(value.abs(), length * reach);
            if values.iter().zip(&lifted.reach).fold(false, |any, (v, r)| any | open(v, r)) {
                let gates = values.iter().zip(&lifted.reach).enumerate().filter(|(_, (v, r))| open(v, r));
                found.extend(gates.map(|(j, _)| (local as u32, j as u32)));
            }
        }
    }

    fn nearly_cancelling(&self, lifted: &Lifted) -> bool {
        let kept = self.index.len();
        let quads = (kept / (8 * ROWS)).clamp(1, PROBE / ROWS);
        let mut found = Vec::new();
        let mut rows = 0;
        for start in (0..kept).step_by((kept / quads).max(ROWS)) {
            let end = kept.min(start + ROWS);
            self.open(start..end, lifted, &mut found);
            rows += end - start;
        }
        found.len() as f64 > DENSE * (rows * lifted.gates.len()) as f64
    }

    fn screen(&self, bank: &Mat, part: &Block, lifted: &Lifted) -> Vec<Passed> {
        let kept = part.rows.clone();
        let n = self.cols;
        let mut passed = Vec::new();
        let row = |local: usize| bank.row(self.index[local] as usize);
        let mut found = Vec::new();
        if let Some(weights) = &lifted.wide {
            let packed = part.packed.get_or_init(|| {
                let mut data = Vec::with_capacity(kept.len() * n);
                for i in kept.clone() {
                    data.extend_from_slice(row(i));
                }
                Mat::from_vec(kept.len(), n, data)
            });
            let contracts = packed.matmul(weights);
            for (i, products) in kept.zip(contracts.row_iter()) {
                let open = |ab: &[f64], cap: &f64| !beyond(ab[0].abs(), ab[1].abs() + self.norms[i] * cap);
                let gates = products.chunks_exact(2).zip(&lifted.roundoff);
                if gates.clone().fold(false, |any, (ab, cap)| any | open(ab, cap)) {
                    found.extend(gates.enumerate().filter(|(_, (ab, cap))| open(ab, cap)).map(|(j, _)| (i as u32, j as u32)));
                }
            }
        } else {
            self.open(kept, lifted, &mut found);
        }
        // Both filters emit in row-major order. Neither filter decides
        // acceptance: keep the original ordered arithmetic for survivors.
        for batch in found.chunks(BATCH) {
            let pair = |k: usize| batch[k.min(batch.len() - 1)];
            let span = |k: usize| pair(k).1 as usize * n..(pair(k).1 as usize + 1) * n;
            let (annihilated, seen) = contractions_batch(
                std::array::from_fn(|k| row(pair(k).0 as usize)),
                std::array::from_fn(|k| &lifted.first[span(k)]),
                std::array::from_fn(|k| &lifted.signal[span(k)]),
                n,
            );
            for (k, &(i, j)) in batch.iter().enumerate() {
                if annihilated[k].abs() < seen[k].abs() {
                    passed.push((i, j, seen[k].abs()));
                }
            }
        }
        passed
    }

    pub fn products(
        &self,
        bank: &Mat,
        groups: &[(usize, usize)],
        first: &[f64],
        second: &[f64],
        signal: &[f64],
        sink: &mut dyn FnMut(usize, usize) -> bool,
    ) -> bool {
        let n = self.cols;
        let kept = self.index.len();
        let threads = rayon::current_num_threads().max(1);
        for &(lo, hi) in groups {
            for offset in (lo..hi).step_by(GATES) {
                let lifted = self.lift(bank, offset..hi.min(offset + GATES), first, signal);
                if lifted.gates.is_empty() {
                    continue;
                }
                let parallel = threads > 1 && kept * n * lifted.gates.len() >= PARALLEL_WORK;
                for wave in self.blocks.chunks(if parallel { threads } else { 1 }) {
                    let passed: Vec<Vec<Passed>> = if parallel && wave.len() > 1 {
                        wave.par_iter().map(|chunk| self.screen(bank, chunk, &lifted)).collect()
                    } else {
                        wave.iter().map(|chunk| self.screen(bank, chunk, &lifted)).collect()
                    };
                    for (i, j, seen) in passed.into_iter().flatten() {
                        let (i, j) = (self.index[i as usize] as usize, lifted.gates[j as usize]);
                        if dot3(bank.row(i), bank.row(j), second).abs() < seen && sink(i, j) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::dot;

    fn contractions(row: &[f64], a: &[f64], b: &[f64]) -> (f64, f64) {
        let (mut x, mut y) = (0., 0.);
        for ((r, a), b) in row.iter().zip(a).zip(b) {
            x = fused(*r, *a, x);
            y = fused(*r, *b, y);
        }
        (x, y)
    }

    fn direct(bank: &Mat, groups: &[(usize, usize)], first: &[f64], second: &[f64], signal: &[f64]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for &(lo, hi) in groups {
            for offset in (lo..hi).step_by(GATES) {
                let gates = offset..hi.min(offset + GATES);
                for i in 0..bank.rows() {
                    for j in gates.clone() {
                        let lifted: Vec<f64> = bank.row(j).iter().zip(first).map(|(a, b)| a * b).collect();
                        let seen: Vec<f64> = bank.row(j).iter().zip(signal).map(|(a, b)| a * b).collect();
                        let (annihilated, reach) = contractions(bank.row(i), &lifted, &seen);
                        if annihilated.abs() < reach.abs() && dot3(bank.row(i), bank.row(j), second).abs() < reach.abs() {
                            out.push((i, j));
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn screen_yields_exactly_the_direct_pairs_in_order() {
        let (rows, n) = (333, 61);
        let mut seed = 0xA0761D6478BD642Fu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.
        };
        let mut bank = Mat::from_fn(rows, n, |_, _| next());
        bank.row_mut(0).fill(1.);
        bank.row_mut(17).fill(0.);
        bank.row_mut(129).fill(0.);
        let u: Vec<f64> = (0..n).map(|_| next()).collect();
        let mut v: Vec<f64> = (0..n).map(|_| next()).collect();
        let along = dot(&u, &v) / dot(&u, &u);
        v.iter_mut().zip(&u).for_each(|(x, b)| *x -= along * b);
        let quotient: Vec<f64> = u.iter().zip(bank.row(5)).map(|(a, b)| 0.5 * a / b).collect();
        bank.row_mut(200).copy_from_slice(&quotient);
        let quotient: Vec<f64> = v.iter().zip(bank.row(120)).map(|(a, b)| 0.25 * a / b).collect();
        bank.row_mut(301).copy_from_slice(&quotient);
        let orthogonal = |p: &mut Vec<f64>| {
            for _ in 0..2 {
                for basis in [&u, &v] {
                    let c = dot(basis, p) / dot(basis, basis);
                    p.iter_mut().zip(basis).for_each(|(x, b)| *x -= c * b);
                }
            }
        };
        let mut first: Vec<f64> = (0..n).map(|_| next()).collect();
        let mut second: Vec<f64> = (0..n).map(|_| next()).collect();
        orthogonal(&mut first);
        orthogonal(&mut second);
        let signal: Vec<f64> = u.iter().zip(&v).map(|(a, b)| 1e-6 * (a + 0.3 * b)).collect();
        let groups = [(0, 130), (150, 333)];
        let expected = direct(&bank, &groups, &first, &second, &signal);
        assert!(expected.contains(&(200, 5)) && expected.contains(&(5, 200)) && expected.contains(&(120, 301)));
        let screen = Bank::new(&bank);
        let mut found = Vec::new();
        assert!(!screen.products(&bank, &groups, &first, &second, &signal, &mut |i, j| {
            found.push((i, j));
            false
        }));
        assert_eq!(found, expected);
        for offset in [0, 150] {
            let mut lifted = screen.lift(&bank, offset..offset + 96, &first, &signal);
            assert!(lifted.wide.is_none(), "far from the span, single precision decides");
            let apply = |l: &Lifted| screen.blocks.iter().flat_map(|b| screen.screen(&bank, b, l)).collect::<Vec<_>>();
            let sparse = apply(&lifted);
            lifted.wide = Some(screen.paired(&lifted));
            let dense = apply(&lifted);
            assert!(!sparse.is_empty());
            assert_eq!(sparse.len(), dense.len());
            for (a, b) in sparse.iter().zip(&dense) {
                assert_eq!((a.0, a.1, a.2.to_bits()), (b.0, b.1, b.2.to_bits()));
            }
        }
        let mut seen = 0;
        assert!(screen.products(&bank, &groups, &first, &second, &signal, &mut |_, _| {
            seen += 1;
            seen == 2
        }));
        assert_eq!(seen, 2);
    }

    #[test]
    fn a_block_whose_products_nearly_cancel_is_formed_in_double_precision() {
        let (rows, n) = (200, 53);
        let base: Vec<f64> = (0..n).map(|t| 1. + 0.5 * ((t * t) as f64 * 0.73).sin()).collect();
        let bank = Mat::from_fn(rows, n, |i, t| if i == 0 { 1. } else { base[t] * (0.2 + 0.004 * i as f64) });
        let mut first: Vec<f64> = (0..n).map(|t| (t as f64 * 1.3).cos()).collect();
        let squares: Vec<f64> = base.iter().map(|v| v * v).collect();
        for direction in [&base, &squares] {
            let along = dot(direction, &first) / dot(direction, direction);
            first.iter_mut().zip(direction).for_each(|(x, b)| *x -= along * b);
        }
        let jitter: Vec<f64> = (0..n).map(|t| 1e-6 * (t as f64 * 0.37).sin()).collect();
        first.iter_mut().zip(&jitter).for_each(|(x, e)| *x += e);
        let second = first.clone();
        let signal: Vec<f64> = jitter.iter().map(|e| 3. * e).collect();
        let screen = Bank::new(&bank);
        assert!(screen.lift(&bank, 0..96, &first, &signal).wide.is_some());
        let expected = direct(&bank, &[(0, rows)], &first, &second, &signal);
        let mut found = Vec::new();
        screen.products(&bank, &[(0, rows)], &first, &second, &signal, &mut |i, j| {
            found.push((i, j));
            false
        });
        assert!(!expected.is_empty() && expected.len() < rows * rows);
        assert_eq!(found, expected);
    }

    #[test]
    fn batched_chains_equal_single_chains() {
        let n = 37;
        let wave = |k: usize| -> Vec<f64> { (0..n).map(|t| ((k * 31 + t * 7) as f64 * 0.137).sin()).collect() };
        let vectors: Vec<Vec<f64>> = (0..3 * BATCH).map(wave).collect();
        let pick = |base: usize| -> [&[f64]; BATCH] { std::array::from_fn(|k| &vectors[base + k][..]) };
        let (x, y) = contractions_batch(pick(0), pick(BATCH), pick(2 * BATCH), n);
        for k in 0..BATCH {
            assert_eq!((x[k], y[k]), contractions(&vectors[k], &vectors[BATCH + k], &vectors[2 * BATCH + k]));
        }
    }

    #[test]
    fn single_precision_contractions_stay_within_their_error_bound() {
        let n = 448;
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.
        };
        let (count, gates) = (5, 96);
        let rows: Vec<Vec<f64>> = (0..count).map(|_| (0..n).map(|_| next()).collect()).collect();
        let gates: Vec<Vec<f64>> = (0..gates).map(|j| (0..n).map(|_| next() * 10f64.powi(j % 16 - 8)).collect()).collect();
        let left: Vec<f32> = rows.iter().flatten().map(|&v| v as f32).collect();
        let right: Vec<f32> = (0..n).flat_map(|t| gates.iter().map(move |gate| gate[t] as f32)).collect();
        let out = matmul_f32(&left, count, n, &right, gates.len());
        for (row, out) in rows.iter().zip(out.chunks_exact(gates.len())) {
            for (gate, &out) in gates.iter().zip(out) {
                let exact = dot(row, gate);
                assert!((f64::from(out) - exact).abs() <= rounding(n) * norm(row) * norm(gate), "{out} against {exact}");
            }
        }
    }
}
