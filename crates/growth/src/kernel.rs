use eqfind_native::libm::sin_cos;
use eqfind_repair::numeric::{cos, sin};
use rayon::prelude::*;

pub(crate) const N: usize = 8;
const SIZE: usize = 1 << 19;
const TOL: f64 = 2e-8;
const LEAF: u8 = 0;
const GAIN: u8 = 1;
const ADD: u8 = 2;
const MUL: u8 = 3;
const DIV: u8 = 4;
const OVER: u8 = 5;
const SQ: u8 = 6;
const CB: u8 = 7;
const ROOT: u8 = 8;
const LOG: u8 = 9;
const EXP: u8 = 10;
const SIN: u8 = 11;
const COS: u8 = 12;
const TANH: u8 = 13;

fn apply(op: u8, a: f64, b: f64) -> f64 {
    match op {
        ADD => a + b,
        MUL => a * b,
        DIV => a / b,
        OVER => b / a,
        SQ => a * a,
        CB => a * a * a,
        ROOT => a.abs().sqrt(),
        LOG => a.abs().ln(),
        EXP => a.exp(),
        SIN => sin(a),
        COS => cos(a),
        TANH => a.tanh(),
        _ => unreachable!("not an operation of the atlas"),
    }
}

#[derive(Copy, Clone, Default)]
struct Node {
    value: [f64; 2],
    op: u8,
    i: i32,
    j: i32,
    next: i32,
}

#[derive(Copy, Clone, Default)]
struct Edge {
    op: u8,
    sibling: i32,
}

struct Atlas<'a> {
    input: &'a [f64],
    nodes: Vec<Node>,
    heads: Vec<i32>,
    ratio: Vec<f64>,
    end: [i32; 4],
    rows: Vec<[f64; N]>,
    sieve: Sieve,
    siblings: Siblings,
}

struct Sieve(Vec<u64>);

impl Sieve {
    const BITS: u32 = 25;
    const REACH: f64 = 1.02 * TOL;

    fn spot(r: f64) -> u32 {
        let t = r.to_bits() >> 29;
        (t as u32 ^ (t >> 16) as u32).wrapping_mul(0x9e37_79b1) >> (32 - Self::BITS)
    }

    fn mark(&mut self, r: f64) {
        for end in [r * (1. - Self::REACH), r * (1. + Self::REACH)] {
            let k = Self::spot(end) as usize;
            self.0[k >> 6] |= 1 << (k & 63);
        }
    }

    #[inline]
    fn holds(&self, spot: u32) -> bool {
        self.0[spot as usize >> 6] >> (spot & 63) & 1 != 0
    }
}

const LANES: usize = 8;

fn members(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let at = (mask != 0).then_some(mask.trailing_zeros() as usize);
        mask &= mask.wrapping_sub(1);
        at
    })
}

#[derive(Default)]
struct Siblings {
    first: Vec<[f64; LANES]>,
    second: Vec<[f64; LANES]>,
    over: Vec<[f64; LANES]>,
    under: Vec<[f64; LANES]>,
}

impl Siblings {
    fn new(nodes: &[Node]) -> Siblings {
        let mut out = Siblings::default();
        for block in nodes[1..].chunks(LANES) {
            let value = |k: usize| block.get(k).map_or([1.; 2], |n| n.value);
            out.first.push(std::array::from_fn(|k| value(k)[0]));
            out.second.push(std::array::from_fn(|k| value(k)[1]));
            out.over.push(std::array::from_fn(|k| value(k)[0] / value(k)[1]));
            out.under.push(std::array::from_fn(|k| value(k)[1] / value(k)[0]));
        }
        out
    }
}

fn key(x: f64) -> usize {
    ((x.to_bits() >> 29).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 45) as usize
}

impl Atlas<'_> {
    fn add(&mut self, value: [f64; 2], op: u8, i: i32, j: i32) {
        let [a, b] = value;
        if !(1e-14..1e14).contains(&a.abs()) || !(1e-14..1e14).contains(&b.abs()) {
            return;
        }
        let h = key(a.abs());
        let mut p = self.heads[h];
        while p != 0 {
            let n = self.nodes[p as usize];
            if (n.value[0].abs() - a.abs()).abs() < 1e-12 * a.abs() && (n.value[1].abs() - b.abs()).abs() < 1e-12 * b.abs() {
                return;
            }
            p = n.next;
        }
        self.nodes.push(Node { value, op, i, j, next: self.heads[h] });
        self.heads[h] = self.nodes.len() as i32 - 1;
    }

    fn build(&mut self, width: usize) {
        for i in 0..width {
            self.add([self.input[N * i], self.input[N * i + 1]], LEAF, i as i32, 0);
        }
        self.end[0] = self.nodes.len() as i32;
        for cost in 1..=3 {
            let first = if cost == 1 { 1 } else { self.end[cost - 2] };
            let last = self.end[cost - 1];
            for i in first..last {
                let a = self.nodes[i as usize].value;
                let waves = a.map(sin_cos);
                for op in SQ..=TANH {
                    let value = match op {
                        SIN => waves.map(|(sine, _)| sine),
                        COS => waves.map(|(_, cosine)| cosine),
                        _ => a.map(|x| apply(op, x, 0.)),
                    };
                    self.add(value, op, i, 0);
                    if op == EXP {
                        self.add(a.map(|x| (-x).exp()), op, -i, 0);
                    }
                }
            }
            for lo in 0..=(cost - 1) / 2 {
                let hi = cost - 1 - lo;
                let p = if hi == 0 { 1 } else { self.end[hi - 1] };
                let q = if lo == 0 { 1 } else { self.end[lo - 1] };
                for i in p..self.end[hi] {
                    let [a, b] = self.nodes[i as usize].value;
                    for j in q..self.end[lo].min(i + 1) {
                        let [x, y] = self.nodes[j as usize].value;
                        self.add([a + x, b + y], ADD, i, j);
                        self.add([a - x, b - y], ADD, i, -j);
                        self.add([a * x, b * y], MUL, i, j);
                        self.add([a / x, b / y], DIV, i, j);
                        self.add([x / a, y / b], DIV, j, i);
                    }
                }
            }
            self.end[cost] = self.nodes.len() as i32;
        }
        self.ratio.resize(self.nodes.len(), 0.);
        self.heads.fill(0);
        for i in 1..self.nodes.len() {
            let [a, b] = self.nodes[i].value;
            let r = a / b;
            let h = key(r);
            let mut j = self.heads[h];
            while j != 0 {
                if (self.ratio[j as usize] - r).abs() < 1e-12 * r.abs() {
                    break;
                }
                j = self.nodes[j as usize].next;
            }
            if j == 0 {
                self.ratio[i] = r;
                self.nodes[i].next = self.heads[h];
                self.heads[h] = i as i32;
                self.sieve.mark(r);
            }
        }
        for i in 0..self.end[2] as usize {
            let values = std::array::from_fn(|row| self.operate(i, row));
            self.rows.push(values);
        }
        self.siblings = Siblings::new(&self.nodes[..self.end[2] as usize]);
    }

    fn operate(&self, at: usize, row: usize) -> f64 {
        let n = &self.nodes[at];
        if n.op == LEAF { self.input[n.i as usize * N + row] } else { apply(n.op, self.eval(n.i, row), if n.j == 0 { 0. } else { self.eval(n.j, row) }) }
    }

    #[inline]
    fn eval(&self, id: i32, row: usize) -> f64 {
        let at = id.unsigned_abs() as usize;
        let x = match self.rows.get(at) {
            Some(values) => values[row],
            None => self.operate(at, row),
        };
        if id < 0 { -x } else { x }
    }

    fn emit(&self, id: i32, words: &mut Vec<i32>) {
        let n = self.nodes[id.unsigned_abs() as usize];
        if n.op == LEAF {
            words.extend([i32::from(LEAF), n.i]);
        } else {
            self.emit(n.i, words);
            if n.j != 0 {
                self.emit(n.j, words);
            }
            words.push(i32::from(n.op));
        }
        if id < 0 {
            words.push(-1);
        }
    }
}

fn gain_words(gain: f64) -> [i32; 3] {
    let bits = gain.to_bits();
    [i32::from(GAIN), bits as i32, (bits >> 32) as i32]
}

struct Search<'a> {
    atlas: &'a Atlas<'a>,
    target: &'a [f64],
    path: [Edge; 3],
    words: Vec<i32>,
}

impl Search<'_> {
    fn check(&mut self, id: i32, gain: f64, depth: usize) -> bool {
        for row in 2..N {
            let mut v = gain * self.atlas.eval(id, row);
            for e in self.path[..depth].iter().rev() {
                v = apply(e.op, v, self.atlas.eval(e.sibling, row));
            }
            let t = self.target[row];
            if !((v - t).abs() <= 2e-7 * t.abs().max(1e-10)) {
                return false;
            }
        }
        self.atlas.emit(id, &mut self.words);
        self.words.extend(gain_words(gain));
        for e in self.path[..depth].iter().rev() {
            self.atlas.emit(e.sibling, &mut self.words);
            self.words.push(i32::from(e.op));
        }
        true
    }

    fn bucket(&mut self, h: usize, r: f64, a: f64, depth: usize) -> bool {
        let mut i = self.atlas.heads[h];
        while i != 0 {
            let Node { value, next, .. } = self.atlas.nodes[i as usize];
            if (self.atlas.ratio[i as usize] - r).abs() <= TOL * r.abs() && self.check(i, a / value[0], depth) {
                return true;
            }
            i = next;
        }
        false
    }

    #[inline]
    fn probe(&mut self, a: f64, b: f64, depth: usize) -> bool {
        let r = a / b;
        if !self.atlas.sieve.holds(Sieve::spot(r)) || !r.is_finite() || r == 0. {
            return false;
        }
        let lo = key(r * (1. - TOL));
        let hi = key(r * (1. + TOL));
        self.bucket(lo, r, a, depth) || (lo != hi && self.bucket(hi, r, a, depth))
    }

    fn step(&mut self, a: f64, b: f64, depth: usize, widths: &[usize]) -> bool {
        if self.probe(a, b, depth) {
            return true;
        }
        let Some((&width, rest)) = widths.split_first() else {
            return false;
        };
        let stop = self.atlas.end[width];
        let moderate = |v: f64| (1e-100..1e100).contains(&v.abs());
        if rest.is_empty() && moderate(a) && moderate(b) {
            return self.scan(a, b, depth, stop);
        }
        for i in 1..stop {
            for (edge, u, v) in self.edges(a, b, i) {
                self.path[depth] = edge;
                if self.step(u, v, depth + 1, rest) {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn edges(&self, a: f64, b: f64, i: i32) -> [(Edge, f64, f64); 5] {
        let [x, y] = self.atlas.nodes[i as usize].value;
        [(ADD, i, a - x, b - y), (ADD, -i, a + x, b + y), (MUL, i, a / x, b / y), (DIV, i, a * x, b * y), (OVER, i, x / a, y / b)]
            .map(|(op, sibling, u, v)| (Edge { op, sibling }, u, v))
    }

    fn scan(&mut self, a: f64, b: f64, depth: usize, stop: i32) -> bool {
        let atlas = self.atlas;
        let Siblings { first, second, over, under } = &atlas.siblings;
        let (ratio, inverse) = (a / b, b / a);
        let count = stop as usize - 1;
        for (block, ((x, y), (over, under))) in first.iter().zip(second).zip(over.iter().zip(under)).take(count.div_ceil(LANES)).enumerate() {
            let mut spots = [[0; LANES]; 5];
            for k in 0..LANES {
                spots[0][k] = Sieve::spot((a - x[k]) / (b - y[k]));
                spots[1][k] = Sieve::spot((a + x[k]) / (b + y[k]));
                spots[2][k] = Sieve::spot(ratio * under[k]);
                spots[3][k] = Sieve::spot(ratio * over[k]);
                spots[4][k] = Sieve::spot(inverse * over[k]);
            }
            let mut open = 0;
            for (way, spots) in spots.iter().enumerate() {
                for (k, &spot) in spots.iter().enumerate() {
                    open |= u64::from(atlas.sieve.holds(spot)) << (5 * k + way);
                }
            }
            for at in members(open) {
                let sibling = block * LANES + at / 5;
                if sibling < count {
                    let (edge, u, v) = self.edges(a, b, sibling as i32 + 1)[at % 5];
                    self.path[depth] = edge;
                    if self.probe(u, v, depth + 1) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
const BINS: usize = 1 << 25;
const NOWHERE: u32 = BINS as u32 - 1;

fn fold(x: f64) -> f64 {
    (x - (x / HALF_PI).round() * HALF_PI).abs()
}

fn slot(x: f64) -> usize {
    (fold(x) * 40_000_000.) as usize
}

#[derive(Clone, Copy, Default)]
struct Context {
    bin: u32,
    offset: i32,
    carrier: i32,
    weight: i16,
    op: u8,
}

#[derive(Default)]
struct Lifts {
    starts: Vec<u32>,
    contexts: Vec<Context>,
}

impl Lifts {
    const BLOCK: usize = 64;

    fn new(found: &[Context]) -> Lifts {
        let mut starts = vec![0u32; BINS / Self::BLOCK + 2];
        for ctx in found {
            starts[ctx.bin as usize / Self::BLOCK + 2] += 1;
        }
        for k in 2..starts.len() {
            starts[k] += starts[k - 1];
        }
        let mut contexts = vec![Context::default(); found.len()];
        for ctx in found.iter().rev() {
            let next = &mut starts[ctx.bin as usize / Self::BLOCK + 1];
            contexts[*next as usize] = *ctx;
            *next += 1;
        }
        starts.pop();
        for block in starts.windows(2) {
            let block = &mut contexts[block[0] as usize..block[1] as usize];
            if block.len() > 1 {
                block.sort_by_key(|ctx| ctx.bin);
            }
        }
        Lifts { starts, contexts }
    }

    #[inline]
    fn near(&self, bin: u32) -> impl Iterator<Item = Context> {
        let low = bin.saturating_sub(1);
        let block = low as usize / Self::BLOCK;
        let contexts = &self.contexts[self.starts[block] as usize..];
        let within = self.starts[block + 1] as usize - self.starts[block] as usize;
        let from = if within < 16 { contexts.iter().take_while(|ctx| ctx.bin < low).count() } else { contexts.partition_point(|ctx| ctx.bin < low) };
        contexts[from..].iter().take_while(move |ctx| ctx.bin <= bin + 1).copied()
    }
}

#[derive(Clone, Copy)]
struct Trial {
    op: u8,
    i: i32,
    j: i32,
    gain: f64,
}

const PROBES: usize = 16;

struct Winding<'a> {
    atlas: &'a Atlas<'a>,
    t: &'a [f64],
    bits: Vec<u64>,
    found: Vec<Context>,
    lifts: Lifts,
    words: Vec<i32>,
}

impl Winding<'_> {
    fn insert(&mut self, z: f64, ctx: Context) {
        if !(z.abs() < 1e9) {
            return;
        }
        let b = slot(z);
        for i in b.saturating_sub(1)..=b + 1 {
            self.bits[i >> 6] |= 1 << (i & 63);
        }
        self.found.push(Context { bin: b as u32, ..ctx });
    }

    fn build(&mut self) {
        let z = self.t[0];
        self.insert(z, Context::default());
        for i in 1..self.atlas.end[3] {
            let a = self.atlas.nodes[i as usize].value[0];
            if i < self.atlas.end[1] {
                for k in 1..=500i16 {
                    let x = (f64::from(k) / 100.) * a;
                    let ctx = Context { offset: i, weight: k, ..Context::default() };
                    self.insert(z - x, ctx);
                    self.insert(z + x, ctx);
                }
            }
            for sign in [1, -1] {
                self.insert(z + f64::from(sign) * a, Context { offset: -sign * i, ..Context::default() });
            }
        }
        for n in -8..=8 {
            let y = z + f64::from(n) * HALF_PI;
            for i in 1..self.atlas.end[2] {
                let a = self.atlas.nodes[i as usize].value[0];
                for (op, x) in [(MUL, y / a), (DIV, y * a), (OVER, a / y)] {
                    let ctx = Context { carrier: i, op, ..Context::default() };
                    self.insert(x, ctx);
                    if i < self.atlas.end[0] {
                        for j in 1..self.atlas.end[1] {
                            let b = self.atlas.nodes[j as usize].value[0];
                            self.insert(x - b, Context { offset: j, ..ctx });
                            self.insert(x + b, Context { offset: -j, ..ctx });
                        }
                    }
                }
            }
        }
        self.lifts = Lifts::new(&std::mem::take(&mut self.found));
    }

    #[inline]
    fn inner(&self, trial: Trial, value: f64, row: usize) -> f64 {
        let x = value * trial.gain;
        if trial.op == 0 {
            return x;
        }
        let b = if trial.j != 0 { self.atlas.eval(trial.j, row) } else { 0. };
        apply(trial.op, x, b)
    }

    #[inline]
    fn meets(&self, ctx: Context, mut x: f64, row: usize) -> bool {
        if ctx.offset != 0 {
            let c = if ctx.weight == 0 { 1. } else { f64::from(ctx.weight) / 100. };
            x += c * self.atlas.eval(ctx.offset, row);
        }
        if ctx.op != 0 {
            x = apply(ctx.op, x, self.atlas.eval(ctx.carrier, row));
        }
        (fold(x) - self.t[row]).abs() < 2e-6
    }

    fn emit(&mut self, ctx: Context, trial: Trial) {
        let Trial { op, i, j, gain } = trial;
        self.atlas.emit(i, &mut self.words);
        if gain != 1. {
            self.words.extend(gain_words(gain));
        }
        if j != 0 {
            self.atlas.emit(j, &mut self.words);
        }
        if op != 0 {
            self.words.push(i32::from(op));
        }
        if ctx.offset != 0 {
            self.atlas.emit(ctx.offset, &mut self.words);
            if ctx.weight != 0 {
                self.words.extend(gain_words(f64::from(ctx.weight) / 100.));
            }
            self.words.push(i32::from(ADD));
        }
        if ctx.op != 0 {
            self.atlas.emit(ctx.carrier, &mut self.words);
            self.words.push(i32::from(ctx.op));
        }
    }

    #[inline]
    fn bin(x: f64) -> u32 {
        if x.abs() >= 1e-10 && x.abs() < 1e9 { slot(x) as u32 } else { NOWHERE }
    }

    #[inline]
    fn bins(x: &[f64; PROBES]) -> [u32; PROBES] {
        x.map(Self::bin)
    }

    #[inline]
    fn wanted(&self, bin: u32) -> bool {
        self.bits[bin as usize >> 6] >> (bin & 63) & 1 != 0
    }

    fn meet(&mut self, bin: u32, trial: Trial, second: f64) -> bool {
        let x = self.inner(trial, second, 1);
        let fits = |ctx: Context| self.meets(ctx, x, 1) && (2..N).all(|row| self.meets(ctx, self.inner(trial, self.atlas.eval(trial.i, row), row), row));
        let found = self.lifts.near(bin).find_map(|ctx| {
            let turned = Context { offset: -ctx.offset, ..ctx };
            if fits(ctx) {
                Some(ctx)
            } else if ctx.offset != 0 && fits(turned) {
                Some(turned)
            } else {
                None
            }
        });
        if let Some(ctx) = found {
            self.emit(ctx, trial);
        }
        found.is_some()
    }

    fn solve(&mut self) {
        self.build();
        let atlas = self.atlas;
        let gains: [f64; 500] = std::array::from_fn(|k| f64::from(k as u32 + 1) / 100.);
        for i in 1..atlas.end[2] {
            let a = atlas.nodes[i as usize].value[0];
            if self.scaled(i, a, &gains) {
                return;
            }
        }
        let nodes = &atlas.nodes[atlas.end[2] as usize..atlas.end[3] as usize];
        for (block, nodes) in nodes.chunks(PROBES).enumerate() {
            let a: [f64; PROBES] = std::array::from_fn(|k| nodes.get(k).map_or(0., |n| n.value[0]));
            let waves = a.map(sin_cos);
            let bins: [[u32; PROBES]; 9] = std::array::from_fn(|way| {
                Self::bins(&match way {
                    0 => a,
                    6 => waves.map(|(sine, _)| sine),
                    7 => waves.map(|(_, cosine)| cosine),
                    _ => a.map(|a| apply(SQ + way as u8 - 1, a, 0.)),
                })
            });
            for k in 0..nodes.len() {
                let wanted: [bool; 9] = std::array::from_fn(|way| self.wanted(bins[way][k]));
                if wanted == [false; 9] {
                    continue;
                }
                let i = atlas.end[2] + (block * PROBES + k) as i32;
                let second = atlas.eval(i, 1);
                for (way, bins) in bins.iter().enumerate() {
                    let op = if way == 0 { 0 } else { SQ + way as u8 - 1 };
                    if wanted[way] && self.meet(bins[k], Trial { op, i, j: 0, gain: 1. }, second) {
                        return;
                    }
                }
            }
        }
    }

    fn scaled(&mut self, i: i32, a: f64, gains: &[f64; 500]) -> bool {
        let atlas = self.atlas;
        let second = atlas.eval(i, 1);
        let bin = Self::bin(a);
        if self.wanted(bin) && self.meet(bin, Trial { op: 0, i, j: 0, gain: 1. }, second) {
            return true;
        }
        let cheap = i < atlas.end[1];
        let inputs = if cheap { atlas.end[0] } else { 1 };
        let mut ways: Vec<(u8, i32)> = vec![(0, 0)];
        if cheap {
            ways.extend((EXP..=COS).map(|op| (op, 0)));
            for j in 1..inputs {
                ways.extend([(MUL, j), (DIV, j), (OVER, j), (ADD, j), (ADD, -j)]);
            }
        }
        let mut bins = vec![[0; PROBES]; ways.len()];
        for gains in gains.chunks(PROBES) {
            let x: [f64; PROBES] = std::array::from_fn(|k| gains.get(k).map_or(0., |c| c * a));
            for (bins, &(op, j)) in bins.iter_mut().zip(&ways) {
                let b = atlas.nodes[j.unsigned_abs() as usize].value[0];
                *bins = Self::bins(&match op {
                    0 => x,
                    MUL => x.map(|x| x * b),
                    DIV => x.map(|x| x / b),
                    OVER => x.map(|x| b / x),
                    ADD if j > 0 => x.map(|x| x + b),
                    ADD => x.map(|x| x - b),
                    _ => x.map(|x| apply(op, x, 0.)),
                });
            }
            for (k, &gain) in gains.iter().enumerate() {
                for (way, &(op, j)) in ways.iter().enumerate() {
                    let bin = bins[way][k];
                    if self.wanted(bin) && self.meet(bin, Trial { op, i, j, gain }, second) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

pub(crate) fn calibrate(input: &[f64], targets: &[f64], width: usize, count: usize, rich: usize, wave: usize, stride: usize) -> Vec<i32> {
    assert_eq!(input.len(), width * N, "{width} probe rows of {N} observations");
    assert_eq!(targets.len(), count * N, "{count} targets of {N} observations");
    let mut output = vec![0; count * stride];
    if !(2..=8).contains(&width) || !(1..=1024).contains(&count) || !(32..=128).contains(&stride) {
        return output;
    }
    let mut atlas = Atlas {
        input,
        nodes: vec![Node::default()],
        heads: vec![0; SIZE],
        ratio: Vec::new(),
        end: [0; 4],
        rows: Vec::new(),
        sieve: Sieve(vec![0; 1 << (Sieve::BITS - 6)]),
        siblings: Siblings::default(),
    };
    atlas.build(width);
    let atlas = &atlas;
    let targets = targets.as_chunks::<N>().0;
    let mut answer = |k: usize, words: &[i32]| {
        let off = k * stride;
        output[off] = words.len() as i32;
        output[off + 1..off + 1 + words.len()].copy_from_slice(words);
    };
    let windings = wave.min(count);
    for (k, t) in targets[..windings].iter().enumerate() {
        let mut w = Winding { atlas, t, bits: vec![0; BINS / 64], found: Vec::new(), lifts: Lifts::default(), words: Vec::new() };
        w.solve();
        if !w.words.is_empty() && w.words.len() < stride {
            answer(k, &w.words);
            return output;
        }
    }
    let programs: Vec<Vec<i32>> = targets[windings..]
        .par_iter()
        .enumerate()
        .map(|(at, t)| {
            let k = windings + at;
            let mut s = Search { atlas, target: t, path: [Edge::default(); 3], words: Vec::new() };
            let (a, b) = (t[0], t[1]);
            let hit = s.step(a, b, 0, &[2])
                || s.step(a, b, 0, &[0, 1])
                || s.step(a, b, 0, &[1, 0])
                || (k < rich && (s.step(a, b, 0, &[0, 0, 0]) || s.step(a, b, 0, &[1, 1]) || s.step(a, b, 0, &[2, 0])));
            if hit && s.words.len() < stride { s.words } else { Vec::new() }
        })
        .collect();
    for (at, words) in programs.iter().enumerate() {
        if !words.is_empty() {
            answer(windings + at, words);
        }
    }
    output
}
