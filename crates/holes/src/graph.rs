use std::ops::Range;

use eqfind_core::{Expr, Prior};
use eqfind_npyrand::Generator;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::support::{Column, dot, kernel, unique_bits};

pub const NONLINEAR: usize = 8;
const UNARY: usize = 13;
const EDGES: usize = 19;

const NONE: u32 = u32::MAX;
const UNARY_CODES: [u8; UNARY] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const RUN: usize = 2048;
const PARALLEL: usize = 8192;

fn sides_offset(forward: Option<&Graph>, own: &[usize], j: usize) -> usize {
    forward.map_or(own[j], |g| g.offset[j])
}

fn cube(x: f64) -> f64 {
    x.powf(3.)
}

fn inverse_root(y: f64) -> f64 {
    if y >= 0. { y * y } else { f64::NAN }
}

macro_rules! unary_edges {
    ($(#[$doc:meta])* $probes:ident: $($code:pat => $f:expr),+ $(,)?) => {
        $(#[$doc])*
        #[inline]
        fn $probes(code: u8, x: &Column) -> Column {
            match code {
                $($code => x.map($f)),+
            }
        }
    };
    ($(#[$doc:meta])* $probes:ident, $rows:ident: $($code:pat => $f:expr),+ $(,)?) => {
        unary_edges!($(#[$doc])* $probes: $($code => $f),+);

        fn $rows(code: u8) -> fn(f64) -> f64 {
            match code {
                $($code => $f),+
            }
        }
    };
}

macro_rules! binary_edges {
    ($(#[$doc:meta])* $probes:ident: $($code:pat => $f:expr),+ $(,)?) => {
        $(#[$doc])*
        #[inline]
        fn $probes(code: u8, x: &Column, s: &Column) -> Column {
            match code {
                $($code => std::array::from_fn(|k| ($f)(x[k], s[k]))),+
            }
        }
    };
    ($(#[$doc:meta])* $probes:ident, $rows:ident: $($code:pat => $f:expr),+ $(,)?) => {
        binary_edges!($(#[$doc])* $probes: $($code => $f),+);

        fn $rows(code: u8) -> fn(f64, f64) -> f64 {
            match code {
                $($code => $f),+
            }
        }
    };
}

unary_edges!(
    unary_probes, unary:
    0 => f64::sqrt,
    1 => |x: f64| x * x,
    2 => cube,
    3 => f64::ln,
    4 => f64::exp,
    5 => f64::sin,
    6 => f64::cos,
    7 => f64::cbrt,
    8 => |x: f64| x + 1.,
    9 => |x: f64| x - 1.,
    10 => |x: f64| 1. - x,
    11 => |x: f64| -x,
    _ => |x: f64| 1. / x,
);

unary_edges!(
    unary_inverse_probes:
    0 => inverse_root,
    1 => f64::sqrt,
    2 => f64::cbrt,
    3 => f64::exp,
    4 => f64::ln,
    5 => f64::asin,
    6 => f64::acos,
    7 => cube,
    8 => |x: f64| x - 1.,
    9 => |x: f64| x + 1.,
    10 => |x: f64| 1. - x,
    11 => |x: f64| -x,
    _ => |x: f64| 1. / x,
);

binary_edges!(
    binary_probes, binary:
    13 => |x: f64, s: f64| x + s,
    14 => |x: f64, s: f64| x - s,
    15 => |x: f64, s: f64| x * s,
    16 => |x: f64, s: f64| s - x,
    17 => |x: f64, s: f64| x / s,
    _ => |x: f64, s: f64| s / x,
);

binary_edges!(
    binary_inverse_probes:
    13 => |z: f64, s: f64| z - s,
    14 => |z: f64, s: f64| z + s,
    15 => |z: f64, s: f64| z / s,
    16 => |z: f64, s: f64| s - z,
    17 => |z: f64, s: f64| z * s,
    _ => |z: f64, s: f64| s / z,
);

fn symbolic_unary(code: u8, x: &Expr) -> Expr {
    match code {
        0 => x.sqrt(),
        1 => x.powi(2),
        2 => x.powi(3),
        3 => x.log(),
        4 => x.exp(),
        5 => x.sin(),
        6 => x.cos(),
        7 => x.sign() * x.abs().powr(1, 3),
        8 => x + 1,
        9 => x - 1,
        10 => 1 - x,
        11 => -x,
        _ => x.recip(),
    }
}

fn symbolic_binary(code: u8, x: &Expr, s: &Expr) -> Expr {
    match code {
        13 => x + s,
        14 => x - s,
        15 => x * s,
        16 => s - x,
        17 => x / s,
        _ => s / x,
    }
}

fn weights(p: &Prior) -> [f64; EDGES] {
    let family = [p.sqrt, p.power, p.power, p.log, p.exp, p.trig, p.trig, p.power, p.add, p.add, p.add, p.mul, p.div, p.add, p.add, p.mul, p.add, p.div, p.div];
    family.map(|f| 1. + 4. * f)
}

fn checked(mut values: Vec<f64>, f: impl Fn(f64) -> f64) -> Option<Vec<f64>> {
    for v in &mut values {
        *v = f(*v);
        if !v.is_finite() {
            return None;
        }
    }
    Some(values)
}

fn checked_with(mut values: Vec<f64>, side: &[f64], f: impl Fn(f64, f64) -> f64) -> Option<Vec<f64>> {
    for (v, &s) in values.iter_mut().zip(side) {
        *v = f(*v, s);
        if !v.is_finite() {
            return None;
        }
    }
    Some(values)
}

struct Found {
    picks: Vec<u32>,
    keys: Vec<u64>,
    values: Vec<Column>,
}

pub struct Graph {
    values: Vec<Column>,
    edge: Vec<u8>,
    child: Vec<u32>,
    side: Vec<u32>,
    root: Vec<u8>,
    offset: Vec<usize>,
    weights: [f64; EDGES],
    backward: bool,
}

struct Block {
    layer: usize,
    side: Option<usize>,
    count: usize,
    triangle: bool,
}

impl Graph {
    pub fn forward(inputs: Vec<Column>) -> Graph {
        Graph::new(inputs, &Prior::default(), false)
    }

    pub fn demands(response: Column, prior: &Prior) -> Graph {
        Graph::new(vec![response], prior, true)
    }

    fn new(values: Vec<Column>, prior: &Prior, backward: bool) -> Graph {
        let n = values.len();
        Graph {
            values,
            edge: vec![u8::MAX; n],
            child: vec![NONE; n],
            side: vec![NONE; n],
            root: vec![u8::MAX; n],
            offset: vec![0, n],
            weights: weights(prior),
            backward,
        }
    }

    pub fn values(&self) -> &[Column] {
        &self.values
    }

    pub fn offset(&self, k: usize) -> usize {
        self.offset[k]
    }

    fn layers(&self) -> usize {
        self.offset.len() - 1
    }

    fn width(&self, layer: usize) -> usize {
        self.offset[layer + 1] - self.offset[layer]
    }

    fn depth(&self, id: usize) -> usize {
        self.offset[1..].partition_point(|&o| o <= id)
    }

    pub fn cost(&self, id: usize) -> f64 {
        let depth = self.depth(id);
        if !self.backward || depth == 0 {
            return depth as f64;
        }
        depth as f64 - 0.1 * self.weights[self.root[id] as usize]
    }

    pub fn edge(&self, id: usize) -> u8 {
        self.edge[id]
    }

    pub fn child(&self, id: usize) -> Option<usize> {
        (self.child[id] != NONE).then_some(self.child[id] as usize)
    }

    pub fn grow(&mut self, forward: Option<&Graph>, last: bool, cap: usize, rng: &mut Generator) {
        debug_assert_eq!(self.backward, forward.is_some());
        let depth = self.layers();
        let backward = self.backward;
        let unary_codes = if last { NONLINEAR } else { UNARY };
        let binary_codes: &[u8] = if last { &[13, 14, 15, 17] } else { &[13, 14, 15, 16, 17, 18] };
        let mut blocks = vec![Block { layer: depth - 1, side: None, count: self.width(depth - 1), triangle: false }];
        for i in 0..depth {
            let j = depth - 1 - i;
            if !backward && i < j {
                continue;
            }
            let n = self.width(i);
            let m = forward.unwrap_or(self).width(j);
            let triangle = !backward && i == j;
            let count = if triangle { n * n.saturating_sub(1) / 2 } else { n * m };
            if count > 0 {
                blocks.push(Block { layer: i, side: Some(j), count, triangle });
            }
        }
        let pairs: usize = blocks[1..].iter().map(|b| b.count).sum();
        let total = unary_codes * blocks[0].count + binary_codes.len() * pairs;
        let fraction = (cap as f64 / total.max(1) as f64).min(1.);
        let picks: Vec<(Vec<u32>, Vec<u32>)> = blocks.iter().map(|b| self.sample(b, forward, fraction, rng)).collect();
        let candidates: usize = blocks.iter().zip(&picks).map(|(b, p)| p.0.len() * if b.side.is_some() { binary_codes.len() } else { unary_codes }).sum();

        let weights: Column = std::array::from_fn(|k| (k + 1) as f64);
        let fingerprint = kernel(1, candidates, 0, 0, picks.iter().any(|p| p.0.len() > 1));

        let mut runs = Vec::new();
        for (index, (block, (left, _))) in blocks.iter().zip(&picks).enumerate() {
            let codes: &[u8] = if block.side.is_some() { binary_codes } else { &UNARY_CODES[..unary_codes] };
            for &code in codes {
                runs.extend((0..left.len()).step_by(RUN).map(|start| (index, code, start..left.len().min(start + RUN))));
            }
        }
        let sides = forward.unwrap_or(self);
        let evaluate = |(index, code, range): &(usize, u8, Range<usize>), output: Option<&mut Vec<Column>>| {
            let (block, (left, right)) = (&blocks[*index], &picks[*index]);
            let base = self.offset[block.layer];
            let mut found = Found { picks: Vec::with_capacity(range.len()), keys: Vec::with_capacity(if last { 0 } else { range.len() }), values: Vec::new() };
            let values = output.unwrap_or(&mut found.values);
            values.reserve(range.len());
            let mut keep = |pick: usize, value: Column| {
                let (mut high, mut low) = (f64::NEG_INFINITY, f64::INFINITY);
                for &v in &value {
                    if !v.is_finite() {
                        return;
                    }
                    high = high.max(v);
                    low = low.min(v);
                }
                if high - low > 1e-13 * high.abs().max(low.abs()) {
                    if !last {
                        found.keys.push(unique_bits(dot(fingerprint, &weights, &value)));
                    }
                    found.picks.push(pick as u32);
                    values.push(value);
                }
            };
            match block.side {
                None => {
                    for pick in range.clone() {
                        let child = &self.values[base + left[pick] as usize];
                        keep(pick, if backward { unary_inverse_probes(*code, child) } else { unary_probes(*code, child) });
                    }
                }
                Some(j) => {
                    let side_base = sides.offset[j];
                    for pick in range.clone() {
                        let (child, side) = (&self.values[base + left[pick] as usize], &sides.values[side_base + right[pick] as usize]);
                        keep(pick, if backward { binary_inverse_probes(*code, child, side) } else { binary_probes(*code, child, side) });
                    }
                }
            }
            found
        };
        let parallel = candidates >= PARALLEL && crate::support::parallel();
        let found: Vec<Found> = if parallel {
            runs.par_iter().map(|run| evaluate(run, None)).collect()
        } else if last {
            // The terminal layer has no deduplication pass. Append in run
            // order rather than buffering and copying every probe twice.
            let mut values = Vec::with_capacity(self.values.len() + candidates);
            values.extend_from_slice(&self.values);
            let found = runs.iter().map(|run| evaluate(run, Some(&mut values))).collect();
            self.values = values;
            found
        } else {
            runs.iter().map(|run| evaluate(run, None)).collect()
        };

        let valid: usize = found.iter().map(|f| f.picks.len()).sum();
        if !last || parallel {
            self.values.reserve(valid);
        }
        self.edge.reserve(valid);
        self.child.reserve(valid);
        self.side.reserve(valid);
        self.root.reserve(valid);
        let mut seen: FxHashSet<u64> = FxHashSet::default();
        if !last {
            seen.reserve(valid);
        }
        for ((index, code, _), found) in runs.iter().zip(&found) {
            let (block, (left, right)) = (&blocks[*index], &picks[*index]);
            let base = self.offset[block.layer];
            let side_base = block.side.map(|j| sides_offset(forward, &self.offset, j));
            let inherit = backward && block.layer > 0;
            if last {
                if parallel {
                    self.values.extend_from_slice(&found.values);
                }
                self.edge.extend(std::iter::repeat_n(*code, found.picks.len()));
                self.child.extend(found.picks.iter().map(|&pick| (base + left[pick as usize] as usize) as u32));
                if let Some(from) = side_base {
                    self.side.extend(found.picks.iter().map(|&pick| (from + right[pick as usize] as usize) as u32));
                } else {
                    self.side.extend(std::iter::repeat_n(NONE, found.picks.len()));
                }
                if inherit {
                    for &pick in &found.picks {
                        self.root.push(self.root[base + left[pick as usize] as usize]);
                    }
                } else {
                    self.root.extend(std::iter::repeat_n(*code, found.picks.len()));
                }
                continue;
            }
            for (at, &pick) in found.picks.iter().enumerate() {
                if !seen.insert(found.keys[at]) {
                    continue;
                }
                let child = base + left[pick as usize] as usize;
                let root = if inherit { self.root[child] } else { *code };
                self.values.push(found.values[at]);
                self.edge.push(*code);
                self.child.push(child as u32);
                self.side.push(side_base.map_or(NONE, |from| (from + right[pick as usize] as usize) as u32));
                self.root.push(root);
            }
        }
        self.offset.push(self.values.len());
    }

    fn sample(&self, block: &Block, forward: Option<&Graph>, fraction: f64, rng: &mut Generator) -> (Vec<u32>, Vec<u32>) {
        let count = block.count;
        let take = (count as f64 * fraction) as usize;
        let m = block.side.map_or(1, |j| forward.unwrap_or(self).width(j));
        if block.triangle {
            let n = self.width(block.layer);
            let starts: Vec<usize> = (0..n).map(|l| l * (2 * n - l - 1) / 2).collect();
            let pair = |k: usize| {
                let l = starts.partition_point(|&s| s <= k) - 1;
                (l as u32, (k - starts[l] + l + 1) as u32)
            };
            return if fraction < 1. { rng.choice(count, take, false).into_iter().map(pair).unzip() } else { (0..count).map(pair).unzip() };
        }
        if fraction < 1. && self.backward && block.layer > 0 {
            let roots = &self.root[self.offset[block.layer]..self.offset[block.layer + 1]];
            let mut cdf = Vec::with_capacity(roots.len());
            let mut running = 0.;
            for &r in roots {
                running += self.weights[r as usize];
                cdf.push(running);
            }
            let shift = rng.random();
            let Some(&mass) = cdf.last() else { return (Vec::new(), Vec::new()) };
            let step = mass / take.max(1) as f64;
            let (mut left, mut right) = (Vec::with_capacity(take), Vec::with_capacity(take));
            let mut at = 0;
            for t in 0..take {
                let s = (t as f64 + shift) * step;
                while at < cdf.len() && cdf[at] < s {
                    at += 1;
                }
                let Some(&above) = cdf.get(at) else { break };
                let r = (m as f64 * (above - s) / self.weights[roots[at] as usize]) as i32;
                left.push(at as u32);
                right.push(r.rem_euclid(m as i32) as u32);
            }
            return (left, right);
        }
        if fraction < 1. {
            rng.choice(count, take, false).into_iter().map(|k| ((k / m) as u32, (k % m) as u32)).unzip()
        } else {
            (0..count).map(|k| ((k / m) as u32, (k % m) as u32)).unzip()
        }
    }

    pub fn evaluate(&self, id: usize, inputs: &[&[f64]]) -> Option<Vec<f64>> {
        if id < self.offset[1] {
            return Some(inputs[id].to_vec());
        }
        let code = self.edge[id];
        let child = self.evaluate(self.child[id] as usize, inputs)?;
        if self.side[id] == NONE {
            return checked(child, unary(code));
        }
        let side = self.evaluate(self.side[id] as usize, inputs)?;
        checked_with(child, &side, binary(code))
    }

    pub fn program(&self, id: usize, inputs: &[Expr]) -> Expr {
        if id < self.offset[1] {
            return inputs[id].clone();
        }
        let code = self.edge[id];
        let child = self.program(self.child[id] as usize, inputs);
        if self.side[id] == NONE {
            return symbolic_unary(code, &child);
        }
        symbolic_binary(code, &child, &self.program(self.side[id] as usize, inputs))
    }

    pub fn replay(&self, forward: &Graph, mut id: usize, mut hole: Vec<f64>, inputs: &[&[f64]]) -> Option<Vec<f64>> {
        while id >= self.offset[1] {
            let code = self.edge[id];
            hole = if self.side[id] == NONE {
                checked(hole, unary(code))?
            } else {
                let side = forward.evaluate(self.side[id] as usize, inputs)?;
                checked_with(hole, &side, binary(code))?
            };
            id = self.child[id] as usize;
        }
        Some(hole)
    }

    pub fn close(&self, forward: &Graph, mut id: usize, mut hole: Expr, inputs: &[Expr]) -> Expr {
        while id >= self.offset[1] {
            let code = self.edge[id];
            hole = if self.side[id] == NONE {
                symbolic_unary(code, &hole)
            } else {
                symbolic_binary(code, &hole, &forward.program(self.side[id] as usize, inputs))
            };
            id = self.child[id] as usize;
        }
        hole
    }
}
