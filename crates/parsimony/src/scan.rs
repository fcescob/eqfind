use std::ops::Range;

use eqfind_core::linalg::matmul_f32;
use rayon::prelude::*;

use crate::bank::Bank;
use crate::fit::dot;

const BLOCK: usize = 1024;
const ROWS: usize = 256;
const LANES: usize = 16;

struct Block {
    first: usize,
    len: usize,
    values: Vec<f32>,
    squares: Vec<f32>,
    price: Vec<f32>,
}

pub(crate) struct Grid {
    n: usize,
    blocks: Vec<Block>,
    pub ids: Vec<u32>,
    threads: usize,
}

pub(crate) fn spread<T: Sync, R: Send>(threads: usize, items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    if threads > 1 && items.len() > 1 { items.par_iter().with_max_len(1).map(&f).collect() } else { items.iter().map(f).collect() }
}

fn gather<P: Sync, B: Sync, T: Send>(threads: usize, parts: &[P], best: &mut B, find: impl Fn(&P, &B) -> Vec<T> + Sync, add: impl Fn(&mut B, T)) {
    let at_once = if threads > 1 { parts.len().max(1) } else { 1 };
    for parts in parts.chunks(at_once) {
        let found = spread(threads, parts, |part| find(part, best));
        found.into_iter().flatten().for_each(|item| add(best, item));
    }
}

// Transpose a few output rows at a time: a full column can otherwise evict
// its own cache lines before the next column touches them.
fn transpose<'a>(n: usize, len: usize, row: impl Fn(usize) -> &'a [f32], view: impl Fn(f32) -> f32) -> Vec<f32> {
    const TILE: usize = 8;
    let mut values = vec![0.; n * len];
    for start in (0..n).step_by(TILE) {
        let output = &mut values[start * len..(start + TILE).min(n) * len];
        for j in 0..len {
            for (dst, &v) in output.chunks_exact_mut(len).zip(&row(j)[start..]) {
                dst[j] = view(v);
            }
        }
    }
    values
}

impl Grid {
    pub fn new(bank: &Bank, n: usize, ids: Vec<u32>, scale: f64, threads: usize, view: impl Fn(f32) -> f32 + Sync) -> Grid {
        let rate = 2. / (n as f64 * scale);
        let block = |&(b, chunk): &(usize, &[u32])| {
            let len = chunk.len();
            let values = transpose(n, len, |j| bank.row(chunk[j] as usize), &view);
            let squares = values.iter().map(|v| v * v).collect();
            let price = chunk.iter().map(|&id| (rate * f64::from(bank.cost[id as usize])).exp() as f32).collect();
            Block { first: b * BLOCK, len, values, squares, price }
        };
        let blocks = spread(threads, &ids.chunks(BLOCK).enumerate().collect::<Vec<_>>(), block);
        Grid { n, blocks, ids, threads }
    }
}

pub(crate) struct Grids {
    pub plain: Grid,
    pub mixed: Grid,
    pub logs: Grid,
    pub profiles: Grid,
}

pub(crate) struct Question {
    residual: Vec<f64>,
    weight: Vec<f64>,
    basis: Vec<Vec<f64>>,
    peak: f64,
    pub rss: f64,
    pub reach: usize,
}

pub(crate) fn reject(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for q in basis {
            let c = dot(v, q);
            for (x, y) in v.iter_mut().zip(q) {
                *x -= c * y;
            }
        }
    }
}

pub(crate) fn extend(basis: &mut Vec<Vec<f64>>, mut v: Vec<f64>) {
    let before = dot(&v, &v);
    reject(&mut v, basis);
    let after = dot(&v, &v);
    if after > 1e-10 * before && after.is_normal() {
        let unit = after.sqrt().recip();
        v.iter_mut().for_each(|x| *x *= unit);
        basis.push(v);
    }
}

pub(crate) fn orthonormal(columns: impl IntoIterator<Item = Vec<f64>>) -> Vec<Vec<f64>> {
    let mut basis = Vec::new();
    columns.into_iter().for_each(|v| extend(&mut basis, v));
    basis
}

impl Question {
    pub fn new(mut residual: Vec<f64>, weight: &[f64], basis: Vec<Vec<f64>>, reach: usize) -> Option<Question> {
        reject(&mut residual, &basis);
        let rss = dot(&residual, &residual);
        let unit = rss.sqrt().recip();
        let peak = weight.iter().fold(0_f64, |m, w| m.max(w.abs()));
        if !(unit.is_finite() && peak.is_normal()) {
            return None;
        }
        residual.iter_mut().for_each(|r| *r *= unit);
        Some(Question { residual, weight: weight.iter().map(|w| w / peak).collect(), basis, peak, rss, reach })
    }

    pub fn answer(&self, values: &[f32]) -> (f64, f64) {
        let mut d: Vec<f64> = values.iter().zip(&self.weight).map(|(&v, w)| f64::from(v) * w).collect();
        reject(&mut d, &self.basis);
        let (num, den) = (dot(&d, &self.residual), dot(&d, &d));
        let size = self.rss.sqrt();
        if den > 0. { (num / den * size / self.peak, self.rss * (1. - num * num / den)) } else { (0., self.rss) }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Answer {
    pub at: u32,
    pub value: f32,
}

fn shown(key: u64) -> bool {
    let h = key.wrapping_mul(0xff51_afd7_ed55_8ccd);
    (h ^ (h >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53) >> 63 == 1
}

fn enter<T>(list: &mut Vec<T>, item: T, top: usize, value: impl Fn(&T) -> f32) {
    let at = list.partition_point(|other| value(other) <= value(&item));
    if at < top {
        list.truncate(top - 1);
        list.insert(at, item);
    }
}

// Related edits often have identical projected columns, in particular
// the shared prefix of their orthonormal bases. Intern the rounded rows
// within a tile. A fingerprint collision can only evict a reusable row:
// equality on the entire row is required before sharing its product.
#[derive(Default)]
struct Packed {
    values: Vec<f32>,
    seen: rustc_hash::FxHashMap<u64, usize>,
}

impl Packed {
    fn add(&mut self, n: usize, values: impl Iterator<Item = f32>) -> usize {
        let at = self.values.len();
        self.values.extend(values);
        let row = &self.values[at..];
        let key = [0, n / 4, 2 * n / 3, n - 1].into_iter().fold(0_u64, |h, i| h.wrapping_mul(0x9e3779b97f4a7c15) ^ u64::from(row[i].to_bits()));
        let id = self.seen.entry(key).or_insert(at / n);
        if *id != at / n && row == &self.values[*id * n..(*id + 1) * n] {
            self.values.truncate(at);
            return *id;
        }
        *id = at / n;
        *id
    }

    fn finish(&mut self) -> Vec<f32> {
        self.seen.clear();
        std::mem::take(&mut self.values)
    }
}

struct Batch {
    left: Vec<f32>,
    squares: Vec<f32>,
    rows: Vec<usize>,
    queries: Vec<(usize, Range<usize>, usize)>,
    reach: usize,
}

fn batches(n: usize, questions: &[Question], order: &[usize]) -> Vec<Batch> {
    let mut groups = Vec::new();
    let mut left = Packed::default();
    let mut squares = Packed::default();
    // Never mix reach limits: a block beyond the limit is not visible
    // to the question even if its rows can share another product.
    for mut block in order.chunk_by(|&a, &b| questions[a].reach == questions[b].reach) {
        while !block.is_empty() {
            let reach = questions[block[0]].reach;
            let mut rows = Vec::with_capacity(ROWS);
            let mut queries = Vec::new();
            for &q in block {
                let question = &questions[q];
                let start = rows.len();
                for v in std::iter::once(&question.residual).chain(&question.basis) {
                    rows.push(left.add(n, v.iter().zip(&question.weight).map(|(a, w)| (a * w) as f32)));
                }
                let norm = squares.add(n, question.weight.iter().map(|w| (w * w) as f32));
                queries.push((q, start..rows.len(), norm));
                if left.values.len() >= ROWS * n {
                    break;
                }
            }
            block = &block[queries.len()..];
            groups.push(Batch { left: left.finish(), squares: squares.finish(), rows, queries, reach });
        }
    }
    groups
}

pub(crate) fn ask(grid: &Grid, questions: &[Question], top: usize) -> Vec<Vec<Answer>> {
    let n = grid.n;
    let mut best: Vec<Vec<Answer>> = questions.iter().map(|_| Vec::with_capacity(top)).collect();
    let mut order: Vec<usize> = (0..questions.len()).collect();
    order.sort_by_key(|&q| std::cmp::Reverse(questions[q].reach));
    let groups = batches(n, questions, &order);
    let parts: Vec<_> = grid.blocks.iter().flat_map(|b| groups.iter().take_while(|g| g.reach > b.first).map(move |g| (b, g))).collect();
    let scan = |(block, group): &(&Block, &Batch), best: &Vec<Vec<Answer>>| {
        let len = block.len;
        let products = matmul_f32(&group.left, group.left.len() / n, n, &block.values, len);
        let norms = matmul_f32(&group.squares, group.squares.len() / n, n, &block.squares, len);
        let mut found = Vec::new();
        let (mut gain, mut den, mut list) = (Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(top));
        let product = |i: usize| &products[i * len..(i + 1) * len];
        for &(q, ref ids, weight) in &group.queries {
            let norm = &norms[weight * len..(weight + 1) * len];
            let (&residual, spanned) = group.rows[ids.clone()].split_first().unwrap();
            let along = product(residual);
            den.clear();
            den.extend_from_slice(norm);
            for pair in spanned.chunks(2) {
                let a = product(pair[0]);
                if pair.len() == 1 {
                    den.iter_mut().zip(a).for_each(|(d, a)| *d -= a * a)
                } else {
                    den.iter_mut().zip(a).zip(product(pair[1])).for_each(|((d, a), b)| *d = *d - a * a - b * b)
                }
            }
            gain.clear();
            gain.extend(along.iter().zip(&den).zip(norm).zip(&block.price).map(|(((&c, &d), &s), &price)| {
                let value = (1. - c * c / d) * price;
                if d > 1e-4 * s { value } else { f32::INFINITY }
            }));
            let mut limit = best[q].get(top - 1).map_or(f32::INFINITY, |a| a.value);
            let salt = questions[q].rss.to_bits().wrapping_add(q as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            const RUN: usize = 32;
            for (r, run) in gain.chunks(RUN).enumerate() {
                if !run.iter().fold(false, |any, v| any | (*v < limit)) {
                    continue;
                }
                for (i, &value) in run.iter().enumerate() {
                    let at = block.first + r * RUN + i;
                    if value < limit && shown(at as u64 ^ salt) {
                        enter(&mut list, Answer { at: at as u32, value }, top, |a| a.value);
                        limit = list.get(top - 1).map_or(limit, |a| a.value);
                    }
                }
            }
            found.extend(list.drain(..).map(|a| (q, a)));
        }
        found
    };
    gather(grid.threads, &parts, &mut best, scan, |best, (q, answer)| enter(&mut best[q], answer, top, |a| a.value));
    best
}

pub(crate) fn pairs(
    rows: &[(u32, &[f32], f32)],
    goal: &[f64],
    weight: &[f64],
    basis: &[Vec<f64>],
    rate: f64,
    top: usize,
    threads: usize,
) -> Vec<(u32, u32, f32)> {
    let n = goal.len();
    let peak = weight.iter().fold(0_f64, |m, w| m.max(w.abs()));
    let mut goal = goal.to_vec();
    reject(&mut goal, basis);
    let size = dot(&goal, &goal).sqrt();
    if !(size.is_normal() && peak.is_normal()) {
        return Vec::new();
    }
    let single = |v: &[f64], by: f64| v.iter().map(|x| (x * by) as f32).collect::<Vec<f32>>();
    let (goal, weight) = (single(&goal, 1. / size), single(weight, 1. / peak));
    let basis: Vec<Vec<f32>> = basis.iter().map(|b| single(b, 1.)).collect();
    let mut z = Vec::with_capacity(rows.len() * n);
    let (mut ids, mut price, mut along) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
    for &(id, values, cost) in rows {
        let start = z.len();
        z.extend(values.iter().zip(&weight).map(|(v, w)| v * w));
        let row = &mut z[start..];
        let before = dot(row, row);
        for b in basis.iter().chain(if basis.len() > 1 { &basis[..] } else { &[] }) {
            let c = dot(row, b);
            row.iter_mut().zip(b).for_each(|(v, u)| *v -= c * u);
        }
        let after = dot(row, row);
        if !(after > 1e-6 * before && after.is_normal()) {
            z.truncate(start);
            continue;
        }
        let scale = after.sqrt().recip();
        row.iter_mut().for_each(|v| *v *= scale);
        along.push(dot(row, &goal));
        ids.push(id);
        price.push((rate * f64::from(cost)).exp() as f32);
    }
    let m = ids.len();
    const STRIP: usize = 128;
    // Every strip uses a suffix of the same matrix. Pack those suffixes
    // with contiguous copies instead of transposing overlapping rows.
    let transposed = transpose(n, m, |j| &z[j * n..(j + 1) * n], |v| v);
    let strip = |&first: &usize, best: &Vec<(u32, u32, f32)>| {
        let limit = best.get(top - 1).map_or(f32::INFINITY, |b| b.2);
        let (count, width) = (STRIP.min(m - first), m - first);
        let mut suffix = Vec::new();
        let right = if first == 0 {
            &transposed
        } else {
            suffix.reserve(width * n);
            for col in transposed.chunks_exact(m) {
                suffix.extend_from_slice(&col[first..]);
            }
            &suffix
        };
        let gram = matmul_f32(&z[first * n..(first + count) * n], count, n, right, width);
        let mut found: Vec<(u32, u32, f32)> = Vec::new();
        let mut value = vec![0_f32; width];
        for i in first..first + count {
            let g = &gram[(i - first) * width..(i - first + 1) * width];
            let (c, own) = (along[i], price[i]);
            let rest = 1. - c * c;
            let from = i + 1;
            let value = &mut value[from - first..];
            let mut low = [f32::INFINITY; LANES];
            let (v, vs) = value.as_chunks_mut::<LANES>();
            let ((gs, gt), (bs, bt), (ps, pt)) =
                (g[from - first..].as_chunks::<LANES>(), along[from..].as_chunks::<LANES>(), price[from..].as_chunks::<LANES>());
            let pair = |g: f32, b: f32, p: f32| {
                let det = 1. - g * g;
                let extra = b - c * g;
                let (with, without) = ((rest - extra * extra / det) * p, rest * p);
                if det > 1e-4 { with } else { without }
            };
            for (((v, g), b), p) in v.iter_mut().zip(gs).zip(bs).zip(ps) {
                for k in 0..LANES {
                    v[k] = pair(g[k], b[k], p[k]);
                    low[k] = if v[k] < low[k] { v[k] } else { low[k] };
                }
            }
            for (((v, &g), &b), &p) in vs.iter_mut().zip(gt).zip(bt).zip(pt) {
                *v = pair(g, b, p);
                low[0] = low[0].min(*v);
            }
            let low = low.into_iter().fold(f32::INFINITY, f32::min);
            let low = low * own;
            if low >= limit || !low.is_finite() {
                continue;
            }
            found.extend(value.iter().position(|v| *v * own <= low).map(|j| (ids[i], ids[from + j], low)));
        }
        found
    };
    let strips: Vec<usize> = (0..m).step_by(STRIP).collect();
    let mut best: Vec<(u32, u32, f32)> = Vec::with_capacity(top);
    gather(threads, &strips, &mut best, strip, |best, pair| enter(best, pair, top, |b| b.2));
    best
}
