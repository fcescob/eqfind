use std::ops::Range;

use eqfind_core::linalg::{mean, pairwise_sum, svd};
use eqfind_core::{Expr, Mat, Num, Rat, expr::limit_denominator};
use eqfind_npyrand::Generator;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::PROBES;
use crate::graph::{Graph, NONLINEAR};
use crate::support::{Column, Kernel, cheapest, dot, kernel, max_abs, median, round_to, scalar_power, stable_order, unique_bits, zero_sum_probes};

const PARALLEL: usize = 1 << 16;

#[inline(always)]
fn direction(u: f64, v: f64) -> f64 {
    let orientation = if v == 0. { 0. } else { 1f64.copysign(v) };
    u * orientation / (u.abs() + v.abs())
}

fn cross(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let u = (a - b) * (c - d);
    let v = (a - c) * (b - d);
    let r = direction(u, v);
    if r.is_nan() { 0. } else { r }
}

fn cross_rows(x: &Column, rows: [usize; 4]) -> f64 {
    cross(x[rows[0]], x[rows[1]], x[rows[2]], x[rows[3]])
}

fn projections<T: Send>(rows: usize, grain: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if rows >= 2 * grain && crate::support::parallel() { (0..rows).into_par_iter().with_min_len(grain).map(f).collect() } else { (0..rows).map(f).collect() }
}

pub fn projective(f: &[Column], z: &[Column]) -> (Vec<usize>, Vec<usize>) {
    let key = |x: &Column| {
        let u = cross(x[0], x[1], x[2], x[3]) + 0.72 * cross(x[4], x[5], x[6], x[7]) + 0.53 * cross(x[1], x[5], x[8], x[9]);
        ((u + 3.) * 5e7) as u32
    };
    let n = f.len();
    let keys = projections(n + z.len(), 4096, |p| if p < n { key(&f[n - 1 - p]) } else { key(&z[p - n]) });
    // Drop keys with no possible neighbor across the join before sorting.
    // Preserve all intermediate ties: for a crossing no more than one
    // tick wide, every intervening key is also near an opposite endpoint.
    const WORDS: usize = 1 << 15;
    let mut bits = vec![0u64; WORDS];
    let bucket = |x: u32| x as usize >> 6 & (WORDS - 1);
    let nearby = |bits: &[u64], x: u32| {
        let bit = x & 63;
        // Keep word boundaries unconditionally; the other endpoint may
        // be in a neighboring word. Hash collisions only add work.
        let mask = bits[bucket(x)] | 1 | (1 << 63);
        mask.rotate_right(bit.wrapping_sub(1)) & 7 != 0
    };
    for &k in &keys[n..] {
        bits[bucket(k)] |= 1 << (k & 63);
    }
    let mut ids = vec![0u32; keys.len()];
    let mut count = 0;
    for (i, &k) in keys[..n].iter().enumerate() {
        ids[count] = i as u32;
        count += usize::from(nearby(&bits, k));
    }
    bits.fill(0);
    for &i in &ids[..count] {
        let k = keys[i as usize];
        bits[bucket(k)] |= 1 << (k & 63);
    }
    for (j, &k) in keys[n..].iter().enumerate() {
        ids[count] = (n + j) as u32;
        count += usize::from(nearby(&bits, k));
    }
    ids.truncate(count);
    let order = stable_order(&keys, ids);
    let (mut left, mut rows) = (Vec::new(), Vec::new());
    for pair in order.windows(2) {
        let (a, b) = (pair[0] as usize, pair[1] as usize);
        if (a < n) == (b < n) || keys[b] - keys[a] > 1 {
            continue;
        }
        let (i, j) = (n - 1 - a.min(b), a.max(b) - n);
        if [[0, 4, 8, 3], [6, 2, 1, 9], [7, 5, 0, 2]].into_iter().all(|r| (cross_rows(&f[i], r) - cross_rows(&z[j], r)).abs() < 1e-6) {
            left.push(i);
            rows.push(j);
        }
    }
    (left, rows)
}

#[derive(Default)]
pub struct Meets {
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub rows: Vec<usize>,
    pub kinds: Vec<u8>,
}

fn supported(x: &Column) -> bool {
    let floor = 1e-8 * max_abs(x);
    x.iter().filter(|v| v.abs() > floor).count() >= 2
}

fn coplanar(mut x: Column, mut y: Column, mut target: Column) -> bool {
    let delta = |u: &Column| [u[1] - u[0], u[2] - u[0]];
    let (dx, dy, dz) = (delta(&x), delta(&y), delta(&target));
    let (cx, cy, cz) = (dy[0] * dz[1] - dy[1] * dz[0], dz[0] * dx[1] - dz[1] * dx[0], dx[0] * dy[1] - dx[1] * dy[0]);
    for k in 0..PROBES {
        x[k] *= cx;
        y[k] *= cy;
        target[k] *= cz;
    }
    let c = x[0] + y[0] + target[0];
    (0..PROBES).all(|k| {
        let scale = x[k].abs() + y[k].abs() + target[k].abs() + c.abs();
        (x[k] + y[k] + target[k] - c).abs() <= 1e-5 * scale
    })
}

pub fn pairs(f: &[Column], z: &[Column], cuts: &[usize], rng: &mut Generator) -> Meets {
    let w = zero_sum_probes(rng);
    let mut seen = FxHashSet::default();
    let mut ids = Vec::new();
    for (j, column) in f.iter().enumerate() {
        let ratio = dot(kernel(2, f.len(), 0, j, false), &w[0], column) / dot(kernel(2, f.len(), 1, j, false), &w[1], column);
        if seen.insert(unique_bits(round_to(ratio, 1e10))) && supported(column) {
            ids.push(j);
        }
    }
    let n = ids.len();
    let mut out = Meets::default();
    if n == 0 {
        return out;
    }
    let supported_cuts: Vec<usize> = (0..cuts.len()).filter(|&row| supported(&z[cuts[row]])).collect();
    let (demands, tests_rows) = (supported_cuts.len(), 6 * supported_cuts.len());
    let blocked = (0..n).take_while(|&c| kernel(tests_rows, n, 0, c, true) == Kernel::EvenOdd).count();
    let projection = |c: usize| if c < blocked { Kernel::EvenOdd } else { Kernel::Chain };
    // Interleave independent columns so four projections can accumulate
    // in registers without changing the order of FMAs within each dot.
    const LANES: usize = 8;
    let bank: Vec<[[f64; LANES]; PROBES]> = ids
        .chunks(LANES)
        .map(|indices| {
            let mut tile = [[0.; LANES]; PROBES];
            for (c, &id) in indices.iter().enumerate() {
                for k in 0..PROBES {
                    tile[k][c] = f[id][k];
                }
            }
            tile
        })
        .collect();
    struct Scratch {
        v: Vec<f64>,
        key: Vec<f64>,
        last: Vec<u32>,
        links: Vec<(u32, u32)>,
    }
    let scratch = || Scratch { v: vec![0.; 2 * n], key: vec![0.; 2 * n], last: vec![u32::MAX; 1 << 16], links: vec![(0, 0); 2 * n] };
    let meets = |s: &mut Scratch, position: usize| -> Vec<(usize, usize, u8)> {
        let Scratch { v, key, last, links } = s;
        let cut = cuts[supported_cuts[position]];
        let peak = max_abs(&z[cut]);
        let target = z[cut].map(|x| x / peak);
        let center = mean(&target);
        let centered = target.map(|x| x - center);
        let norm = pairwise_sum(&centered.map(|x| x * x));
        let tests: [Column; 3] = std::array::from_fn(|t| {
            let along = dot(kernel(3, demands, t, position, true), &w[t], &centered);
            std::array::from_fn(|k| w[t][k] - along * (centered[k] / norm))
        });
        let scaled: [Column; 3] = std::array::from_fn(|t| std::array::from_fn(|k| tests[t][k] * target[k]));
        for (block, tile) in bank.iter().enumerate() {
            let mut u0 = [0.; LANES];
            let mut u1 = [0.; LANES];
            let mut v0 = [0.; LANES];
            let mut v1 = [0.; LANES];
            for k in 0..PROBES {
                for j in 0..LANES {
                    let x = tile[k][j];
                    u0[j] = tests[0][k].mul_add(x, u0[j]);
                    u1[j] = scaled[0][k].mul_add(x, u1[j]);
                    v0[j] = tests[1][k].mul_add(x, v0[j]);
                    v1[j] = scaled[1][k].mul_add(x, v1[j]);
                }
            }
            let start = block * LANES;
            for j in 0..LANES.min(n - start) {
                let c = start + j;
                for (at, a, b) in [(c, u0[j], v0[j]), (n + c, u1[j], v1[j])] {
                    v[at] = b;
                    key[at] = direction(a, b);
                }
            }
        }
        for c in 0..blocked {
            for (at, bank) in [(c, &tests), (c + n, &scaled)] {
                let a = dot(Kernel::EvenOdd, &bank[0], &f[ids[c]]);
                let b = dot(Kernel::EvenOdd, &bank[1], &f[ids[c]]);
                v[at] = b;
                key[at] = direction(a, b);
            }
        }
        // Number entries across cuts: a previous cut's bin is empty for this
        // one. This avoids clearing all touched bins between projections.
        let width = key.len() as u32;
        let base = position as u32 * width;
        let mut count = 0;
        for (b, &value) in key.iter().enumerate() {
            let scaled = (value + 1.) * 32767.;
            let bin = scaled as u16;
            let a = std::mem::replace(&mut last[bin as usize], base + b as u32).wrapping_sub(base);
            // Compact occupied bins and possible left-edge crossings together.
            // A crossing spans at most 32767 * 2e-8 < 0.001 bins.
            links[count] = (a, b as u32);
            count += usize::from((a < width) | (scaled - (bin as f64) < 0.001));
        }
        let bin = |i: u32| ((key[i as usize] + 1.) * 32767.) as u16;
        let mut matched = 0;
        for k in 0..count {
            let (mut a, b) = links[k];
            if a >= width {
                // Only a bin's first entry can meet the previous bin's last.
                let Some(prev) = bin(b).checked_sub(1) else { continue };
                a = last[prev as usize].wrapping_sub(base);
            }
            if a < width && (key[a as usize] - key[b as usize]).abs() < 2e-8 {
                links[matched] = (a, b);
                matched += 1;
            }
        }
        let close = &mut links[..matched];
        close.sort_unstable_by_key(|&(a, _)| (bin(a), a));
        let third = |c: usize| dot(projection(c % n), if c < n { &tests[2] } else { &scaled[2] }, &f[ids[c % n]]);
        let mut found = Vec::new();
        for &(a, b) in close.iter() {
            let (a, b) = (a as usize, b as usize);
            if a % n == b % n {
                continue;
            }
            let (l, h) = (third(a) * v[b], third(b) * v[a]);
            let parallel = (l - h).abs() <= 1e-6 * (l.abs() + h.abs());
            if !parallel {
                continue;
            }
            let (a, b) = (a.min(b), a.max(b));
            let through = |c: usize| {
                let x = f[ids[c % n]];
                if c < n { x } else { std::array::from_fn(|k| x[k] * target[k]) }
            };
            if coplanar(through(a), through(b), target) {
                found.push((ids[a % n], ids[b % n], (a / n + b / n) as u8));
            }
        }
        found
    };
    let found: Vec<Vec<(usize, usize, u8)>> = if demands * n < PARALLEL || !crate::support::parallel() {
        let mut s = scratch();
        (0..demands).map(|position| meets(&mut s, position)).collect()
    } else {
        (0..demands).into_par_iter().with_min_len(8).map_init(scratch, meets).collect()
    };
    for (position, found) in found.into_iter().enumerate() {
        for (left, right, kind) in found {
            out.left.push(left);
            out.right.push(right);
            out.rows.push(supported_cuts[position]);
            out.kinds.push(kind);
        }
    }
    out
}

pub struct Split {
    pub left: usize,
    pub side: usize,
    pub row: usize,
    pub a: f64,
    pub b: f64,
    pub negative: bool,
    pub product: bool,
}

#[inline(always)]
fn address(p: f64, q: f64) -> i32 {
    let key = (1. + direction(p, q)) * ((1 << 19) - 1) as f64;
    if key.is_finite() { key as i32 } else { -1 }
}

pub fn splits(forward: &Graph, demands: &Graph, rng: &mut Generator, each: &mut dyn FnMut(Split) -> bool) -> bool {
    const BATCH: usize = 256;
    let (f, z) = (forward.values(), demands.values());
    let w = zero_sum_probes(rng);
    let mut table = vec![0i32; 1 << 20];
    let mut occupied = vec![0u64; 1 << 14];
    for product in [false, true] {
        let lift = |c: &Column| if product { c.map(|x| x.abs().ln()) } else { *c };
        let project = |total: usize, at: usize, column: &Column| -> [f64; 3] {
            let column = lift(column);
            std::array::from_fn(|t| dot(kernel(3, total, t, at, false), &w[t], &column))
        };
        let bank = projections(f.len(), 1024, |i| project(f.len(), i, &f[i]));
        occupied.fill(0);
        for (i, p) in bank.iter().enumerate().rev() {
            if p.iter().all(|b| b.is_finite()) {
                let slot = address(p[0], p[1]);
                if slot >= 0 {
                    table[slot as usize] = i as i32;
                    occupied[slot as usize >> 6] |= 1 << (slot & 63);
                }
            }
        }
        for depth in 0..4 {
            let start = demands.offset(depth);
            let stop = demands.offset(depth + 1).min(start + 310000 / forward.offset(4 - depth));
            let end = forward.offset(4 - depth).min(140000);
            let target = projections(stop - start, 1024, |j| project(z.len(), start + j, &z[start + j]));
            // Both signs read the same projections. Keep separate hit lists
            // so their replay order and single-hit power arithmetic agree.
            let scan = |rows: Range<usize>, columns: Range<usize>| {
                let mut hits = [Vec::new(), Vec::new()];
                let mut slots = [[0i32; BATCH]; 2];
                let mut live = [0u32; BATCH];
                let group = (BATCH / end).max(1);
                for from in rows.clone().step_by(group) {
                    let to = rows.end.min(from + group);
                    for first in columns.clone().step_by(BATCH) {
                        let sides = first..columns.end.min(first + BATCH);
                        let width = sides.len();
                        for (r, t) in target[from..to].iter().enumerate() {
                            let [minus, plus] = &mut slots;
                            let part = r * width..(r + 1) * width;
                            for ((a, b), x) in minus[part.clone()].iter_mut().zip(&mut plus[part]).zip(&bank[sides.clone()]) {
                                *a = address(t[0] - x[0], t[1] - x[1]);
                                *b = address(t[0] + x[0], t[1] + x[1]);
                            }
                        }
                        for ((slots, hits), sign) in slots.iter().zip(&mut hits).zip([1., -1.]) {
                            let mut count = 0;
                            for (at, &slot) in slots[..(to - from) * width].iter().enumerate() {
                                let word = occupied[(slot as u32 >> 6) as usize & (occupied.len() - 1)];
                                live[count] = at as u32;
                                count += (word >> (slot as u32 & 63) & 1) as usize;
                            }
                            for &at in &live[..count] {
                                let (row, side, slot) = (from + at as usize / width, first + at as usize % width, slots[at as usize]);
                                let t = &target[row];
                                let (target_mag, side_mag) = (t[0].abs() + t[1].abs(), bank[side][0].abs() + bank[side][1].abs());
                                if !(target_mag > 1e-8 * side_mag && side_mag > 1e-8 * target_mag) {
                                    continue;
                                }
                                let i = table[slot as usize] as usize;
                                let q = t[1] - sign * bank[side][1];
                                let u = (t[2] - sign * bank[side][2]) * bank[i][1];
                                let v = q * bank[i][2];
                                if i != side && (u - v).abs() < 1e-7 * (u.abs() + v.abs()) {
                                    hits.push((i, start + row, side, q / bank[i][1]));
                                }
                            }
                        }
                    }
                }
                hits
            };
            let kept = if target.len() * end < PARALLEL || !crate::support::parallel() {
                scan(0..target.len(), 0..end)
            } else {
                // Split long single rows too. Multiple stripes imply one row
                // per part, preserving row-major order across all workers.
                let width = PARALLEL / 8;
                let rows = (width / end).max(1);
                let stripes = end.div_ceil(width);
                let parts: Vec<_> = (0..target.len().div_ceil(rows) * stripes)
                    .into_par_iter()
                    .map(|part| {
                        let r = part / stripes * rows;
                        let c = part % stripes * width;
                        scan(r..target.len().min(r + rows), c..end.min(c + width))
                    })
                    .collect();
                let mut all = [Vec::new(), Vec::new()];
                for part in parts {
                    for (out, segment) in all.iter_mut().zip(part) {
                        out.extend(segment);
                    }
                }
                all
            };
            for (negative, kept) in [false, true].into_iter().zip(kept) {
                let sign = if negative { -1. } else { 1. };
                let mut emitted = 0;
                let single = kept.len() == 1;
                for &(i, j, side, mut a) in &kept {
                    let (x, s, y) = (&f[i], &f[side], &z[j]);
                    let (b, pred): (f64, Column);
                    if product {
                        if (a - a.round_ties_even()).abs() < 1e-8 {
                            a = a.round_ties_even();
                        }
                        let base: Column =
                            std::array::from_fn(|k| if single { scalar_power(x[k], a) } else { x[k].powf(a) } * if negative { 1. / s[k] } else { s[k] });
                        b = median(std::array::from_fn(|k| y[k] / base[k]));
                        pred = base.map(|v| b * v);
                    } else {
                        let base: Column = std::array::from_fn(|k| a * x[k] + sign * s[k]);
                        let offset = median(std::array::from_fn(|k| y[k] - base[k]));
                        b = if offset.abs() < 1e-11 * max_abs(&base) { 0. } else { offset };
                        pred = base.map(|v| b + v);
                    }
                    if (0..PROBES).all(|k| (pred[k] - y[k]).abs() <= 1e-7 * y[k].abs()) {
                        if each(Split { left: i, side, row: j, a, b, negative, product }) {
                            return true;
                        }
                        emitted += 1;
                        if emitted == 8 {
                            break;
                        }
                    }
                }
            }
        }
    }
    false
}

pub fn pair_cuts(demands: &Graph, width: usize) -> Vec<usize> {
    let (second, third, end) = (demands.offset(2), demands.offset(3), demands.offset(4));
    let shallow = (second..third).filter(|&t| (demands.edge(t) as usize) < NONLINEAR);
    let deep = (third..end).filter(|&t| matches!(demands.edge(t), 0 | 1 | 4 | 5 | 6) && demands.child(t).and_then(|parent| demands.child(parent)) == Some(0));
    let ranked: Vec<usize> = shallow.chain(deep).collect();
    let cost: Vec<f64> = ranked.iter().map(|&t| demands.cost(t)).collect();
    let mut ids: Vec<usize> = (0..second).collect();
    ids.extend(cheapest(&cost, cost.len()).into_iter().map(|t| ranked[t]));
    ids.truncate(second.max(950000 / width));
    ids
}

pub fn fit(f: &Column, g: &Column, z: &Column, kind: u8) -> Option<[f64; 4]> {
    let mut m = Mat::from_fn(PROBES, 4, |k, c| match c {
        0 if kind == 2 => f[k] * z[k],
        0 => f[k],
        1 if kind != 0 => g[k] * z[k],
        1 => g[k],
        2 => 1.,
        _ => -z[k],
    });
    let scale: [f64; 4] = std::array::from_fn(|c| m.col_iter(c).fold(0f64, |a, x| if a.is_nan() || x.is_nan() { f64::NAN } else { a.max(x.abs()) }));
    if !scale.iter().all(|s| s.is_finite() && *s > 0.) {
        return None;
    }
    for k in 0..PROBES {
        for (x, s) in m.row_mut(k).iter_mut().zip(&scale) {
            *x /= s;
        }
    }
    let decomposition = svd(&m).ok()?;
    let s = &decomposition.s;
    if s[2] < 1e-11 || s[3] > 1e-7 * s[2] {
        return None;
    }
    let mut v: [f64; 4] = std::array::from_fn(|c| decomposition.vt[(3, c)]);
    for (x, s) in v.iter_mut().zip(&scale) {
        if x.abs() < 2e-11 {
            *x = 0.;
        }
        *x /= s;
    }
    let pivot = if v[3] != 0. {
        v[3]
    } else if v[1] != 0. {
        v[1]
    } else {
        v[0]
    };
    if pivot == 0. || (kind == 0 && v[3] == 0.) {
        return None;
    }
    let params = v.map(|x| x / pivot);
    params.iter().all(|x| x.is_finite()).then_some(params)
}

pub fn combine(f: &[f64], g: &[f64], kind: u8, [a, b, c, d]: [f64; 4]) -> Option<Vec<f64>> {
    let finite = |x: f64| x.is_finite().then_some(x);
    f.iter()
        .zip(g)
        .map(|(&f, &g)| {
            let (af, bg) = (finite(a * f)?, finite(b * g)?);
            match kind {
                0 => finite(finite(finite(af + bg)? + c)? / d),
                1 => finite(finite(af + c)? / finite(d - bg)?),
                _ => finite(c / finite(finite(d - af)? - bg)?),
            }
        })
        .collect()
}

pub fn combine_symbolic(f: &Expr, g: &Expr, kind: u8, params: [f64; 4]) -> Expr {
    let [a, b, c, d] = params.map(number);
    match kind {
        0 => (a * f + b * g + c) / d,
        1 => (a * f + c) / (d - b * g),
        _ => c / (d - a * f - b * g),
    }
}

fn fraction(x: f64) -> Option<Rat> {
    limit_denominator(x, 10000).filter(|q| (q.to_f64() - x).abs() <= 2e-11 * x.abs())
}

pub fn is_float(x: f64) -> bool {
    x != 0. && fraction(x).is_none()
}

pub fn number(x: f64) -> Expr {
    if x == 0. {
        return Expr::zero();
    }
    match fraction(x) {
        Some(q) => Expr::num(Num::Rat(q)),
        None => Expr::float(x),
    }
}
