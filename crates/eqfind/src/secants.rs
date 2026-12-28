//! Sparse identities on a short evaluation trace. If r = a*u + b*v, the
//! images of u and v in the quotient by r are on the same line. We index
//! those lines, not pairs of expressions. Loading the same dictionary by
//! the response makes this a search for quotients as well as sums.

mod circuits;
mod compose;
mod folds;
mod joins;
mod projection;
mod translation;
pub(super) mod winding;

use std::array::from_fn;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{lstsq_gelsy, max_abs};
use eqfind_core::{Columns, Expr, Mat};

const N: usize = 24;
const DEPTH: usize = 7;
const WIDTH: usize = 6;
type Trace = [f64; N];

#[inline(always)]
fn dot(u: &Trace, v: &Trace) -> f64 {
    let mut a = [0.; 4];
    for (x, y) in u.as_chunks::<4>().0.iter().zip(v.as_chunks::<4>().0) {
        for j in 0..4 {
            a[j] = x[j].mul_add(y[j], a[j]);
        }
    }
    (a[0] + a[1]) + (a[2] + a[3])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Link {
    Root,
    NegativeRoot,
    Log,
    Exp,
    Decay,
    Sin,
    Cos,
    Tan,
    Power(i8),
}
use Link::*;

impl Link {
    fn trace<const M: usize>(self, t: [f64; M]) -> [f64; M] {
        match self {
            Root => t.map(f64::sqrt),
            NegativeRoot => t.map(|x| (-x).sqrt()),
            Log => t.map(|x| x.abs().ln()),
            Exp => t.map(f64::exp),
            Decay => t.map(|x| (-x).exp()),
            Sin => t.map(f64::sin),
            Cos => t.map(f64::cos),
            Tan => t.map(f64::tan),
            Power(-1) => t.map(f64::recip),
            Power(2) => t.map(|x| x * x),
            Power(p) => t.map(|x| x.powi(p.into())),
        }
    }

    fn apply(self, t: Expr) -> Expr {
        match self {
            Root => t.sqrt(),
            NegativeRoot => (-t).sqrt(),
            Log => t.abs().log(),
            Exp => t.exp(),
            Decay => (-t).exp(),
            Sin => t.sin(),
            Cos => t.cos(),
            Tan => t.tan(),
            Power(p) => t.powi(p.into()),
        }
    }
}

#[derive(Clone, Copy)]
enum Op {
    One,
    Axis(u16),
    Map(Link, u16),
    Sum(u16, u16, bool),
    Product(u16, u16),
}

struct Bank {
    traces: Vec<Trace>,
    ops: Vec<Op>,
    costs: Vec<u8>,
    seen: Vec<u16>,
}

impl Bank {
    fn expr(&self, id: u16) -> Expr {
        match self.ops[id as usize] {
            Op::One => Expr::one(),
            Op::Axis(j) => Expr::sym(j as usize),
            Op::Map(link, i) => link.apply(self.expr(i)),
            Op::Sum(i, j, false) => self.expr(i) + self.expr(j),
            Op::Sum(i, j, true) => self.expr(i) - self.expr(j),
            Op::Product(i, j) => self.expr(i) * self.expr(j),
        }
    }

    fn len(&self) -> u16 {
        self.ops.len() as u16
    }

    fn push(&mut self, op: Op, t: Trace) -> Option<u16> {
        let n = self.len();
        // A very large argument can have a perfectly bounded child.
        // Apply the norm gate to regression columns, not intermediate nodes.
        if n == u16::MAX || !t.iter().fold(true, |ok, v| ok & v.is_finite()) || !t.iter().any(|&v| v != t[0]) {
            return None;
        }
        // Reserve two adjacent slots. A cache collision may repeat work,
        // but only an exact match of the entire trace can remove a term.
        let bits = t[0].to_bits() ^ t[3].to_bits().rotate_left(21) ^ t[N / 2].to_bits().rotate_left(45);
        let h = (bits.wrapping_mul(0x9e3779b97f4a7c15) >> 48) as usize;
        let first = self.seen[h];
        let second = self.seen[h ^ 1];
        for id in [first, second] {
            if id != 0 && self.traces[id as usize] == t {
                return Some(id);
            }
        }
        let slot = if first <= second { h } else { h ^ 1 };
        self.seen[slot] = n;
        let cost = match op {
            Op::One | Op::Axis(_) => 1,
            Op::Map(Power(p), a) if p.unsigned_abs() > 2 => self.costs[a as usize] + 2,
            Op::Map(_, a) => self.costs[a as usize] + 1,
            // Two links of the same expression share a node, not just
            // a value. In particular a ratio f(u)/u costs one copy of u.
            Op::Product(a, b) if matches!((self.ops[a as usize],self.ops[b as usize]), (Op::Map(_,u),Op::Map(_,v)) if u==v) => self.costs[a as usize] + 2,
            Op::Product(a, b) | Op::Sum(a, b, _) => self.costs[a as usize] + self.costs[b as usize] + 1,
        };
        self.costs.push(cost);
        self.traces.push(t);
        self.ops.push(op);
        Some(n)
    }

    fn map(&mut self, i: u16, op: Link) -> Option<u16> {
        self.push(Op::Map(op, i), op.trace(self.traces[i as usize]))
    }

    fn mul(&mut self, i: u16, j: u16) -> Option<u16> {
        let (a, b) = (&self.traces[i as usize], &self.traces[j as usize]);
        self.push(Op::Product(i, j), from_fn(|k| a[k] * b[k]))
    }

    fn new(x: &Mat, rows: [usize; N], focus: Option<usize>) -> Self {
        let d = if focus.is_some() { 1 } else { x.cols() };
        let cap = (d * (3000 + 520 * d * d)).min(u16::MAX as usize);
        let mut b = Bank { traces: Vec::with_capacity(cap), ops: Vec::with_capacity(cap), costs: Vec::with_capacity(cap), seen: vec![0; 1 << 16] };
        b.traces.push([1.; N]);
        b.ops.push(Op::One);
        b.costs.push(1);
        let mut axes = Vec::new();
        for j in 0..x.cols() {
            if focus.is_some_and(|k| k != j) {
                continue;
            }
            if let Some(id) = b.push(Op::Axis(j as u16), rows.map(|r| x[(r, j)]))
                && !axes.contains(&id)
            {
                axes.push(id);
            }
        }
        let mut atoms = axes.clone();
        for &i in &axes {
            let branch = if b.traces[i as usize].iter().all(|v| *v <= 0.) { NegativeRoot } else { Root };
            for f in [branch, Log, Sin, Cos, Tan, Exp, Power(2), Power(-2)] {
                atoms.extend(b.map(i, f));
            }
            // exp(-x) and 1/exp(x) differ by a rounding before phase
            // reduction. Preserve the signed clock when nesting a link.
            if let Some(t) = b.map(i, Decay) {
                for f in [Sin, Cos, Tan] {
                    b.map(t, f);
                }
            }
        }
        let mut simple = atoms.clone();
        for &i in &atoms {
            if let Some(j) = b.map(i, Power(-1))
                && !simple.contains(&j)
            {
                simple.push(j);
            }
        }
        for &i in &axes {
            for n in 3..=5 {
                b.map(i, Power(n));
                b.map(i, Power(-n));
            }
        }
        for &i in &atoms[axes.len()..] {
            let first = b.len();
            for f in [Root, Log, Sin, Cos, Exp, Decay, Power(2), Power(3)] {
                if let Some(j) = b.map(i, f) {
                    b.map(j, Power(-1));
                    if matches!(f, Sin | Cos | Log | Root | Exp) {
                        for outside in [Root, Sin, Cos, Log, Exp] {
                            b.map(j, outside);
                        }
                    }
                }
            }
            let end = b.len();
            for j in first..end {
                for k in first..j {
                    if b.costs[j as usize] + b.costs[k as usize] <= 6 {
                        b.mul(j, k);
                    }
                }
            }
        }
        if let [axis] = axes.as_slice() {
            // A univariate module over two generators, x and f(x). This
            // includes Laurent weights on a slowly varying coordinate.
            let powers = |b: &mut Self, i| {
                let mut ids = vec![0, i];
                for p in [-2, -1, 2] {
                    ids.extend(b.map(i, Power(p)));
                }
                ids
            };
            let xp = powers(&mut b, *axis);
            for &i in &atoms[1..] {
                let fp = powers(&mut b, i);
                let children: Vec<_> =
                    (1..b.len()).filter(|&j| matches!(b.ops[j as usize],Op::Map(Root | Log | Sin | Cos | Exp | Decay,h) if h == i)).collect();
                for &j in &xp {
                    for &k in &fp {
                        let t = if j == 0 {
                            k
                        } else if k == 0 {
                            j
                        } else if let Some(t) = b.mul(j, k) {
                            t
                        } else {
                            continue;
                        };
                        for &u in &children {
                            b.mul(t, u);
                        }
                    }
                }
            }
        }
        let unary = b.len();
        // Generate rational shifts before composing with another link.
        // Keeping the translated node makes the pole location reusable.
        for &i in &atoms {
            for minus in [true, false] {
                let t = b.traces[i as usize].map(|v| if minus { v - 1. } else { v + 1. });
                if let Some(s) = b.push(Op::Sum(i, 0, minus), t)
                    && let Some(r) = b.map(s, Power(-1))
                {
                    for &a in &simple {
                        if d == 1 || axes.contains(&i) && b.costs[a as usize] <= 3 {
                            b.mul(r, a);
                            b.mul(s, a);
                        }
                    }
                }
            }
        }
        for &i in &axes {
            for &j in std::iter::once(&0).chain(&atoms) {
                for minus in [false, true] {
                    if i == j || (!minus && j > 0 && j < i) {
                        continue;
                    }
                    let (a, z) = (&b.traces[i as usize], &b.traces[j as usize]);
                    let t = if minus { from_fn(|k| a[k] - z[k]) } else { from_fn(|k| a[k] + z[k]) };
                    if let Some(s) = b.push(Op::Sum(i, j, minus), t) {
                        if b.costs[s as usize] <= 3 {
                            for &k in std::iter::once(&0).chain(&axes) {
                                for neg in [false, true] {
                                    let t = from_fn(|h| b.traces[s as usize][h] + if neg { -b.traces[k as usize][h] } else { b.traces[k as usize][h] });
                                    if let Some(q) = b.push(Op::Sum(s, k, neg), t) {
                                        b.map(q, Power(-1));
                                    }
                                }
                            }
                        }
                        let inverse = b.map(s, Power(-1));
                        for f in [Root, Log, Sin, Cos, Exp] {
                            let Some(u) = b.map(s, f) else { continue };
                            if let Some(v) = inverse {
                                b.mul(u, v);
                            }
                        }
                    }
                }
            }
        }
        let mut pairs = Vec::new();
        let both = b.len();
        for (i, &a) in simple.iter().enumerate() {
            for (p, &c) in simple[..=i].iter().enumerate() {
                let Some(t) = b.mul(a, c) else { continue };
                if axes.contains(&a) || axes.contains(&c) || [a, c].iter().any(|&v| matches!(b.ops[v as usize], Op::Map(Power(-1), u) if axes.contains(&u))) {
                    pairs.push(t);
                }
                for &d in &simple[..=p] {
                    if b.costs[t as usize] + b.costs[d as usize] <= 7 {
                        b.mul(t, d);
                    }
                }
            }
        }
        for i in pairs {
            // A short product can reappear as a multiplier or as the
            // argument of a link. Keep a single node for both roles.
            let shared = matches!(b.ops[i as usize],Op::Product(j,k) if axes.contains(&j)&&axes.contains(&k));
            if shared {
                for block in unary..both {
                    if b.costs[block as usize] <= 3 && matches!(b.ops[block as usize], Op::Sum(..)) {
                        b.mul(i, block);
                    }
                }
            }
            for f in [Sin, Cos, Root, Log, Exp] {
                if let Some(p) = b.map(i, f) {
                    let inv = b.map(p, Power(-1));
                    if shared {
                        b.mul(i, p);
                        if let Some(inv) = inv {
                            for &k in &atoms {
                                if b.costs[k as usize] <= 2 {
                                    b.mul(k, inv);
                                }
                            }
                        }
                    }
                }
            }
        }
        for i in 1..both {
            if b.len() == u16::MAX {
                break;
            }
            if i < unary && b.costs[i as usize] <= 3 {
                for &j in &simple {
                    let Some(product) = b.mul(i, j) else { continue };
                    if axes.contains(&j) && matches!(b.ops[i as usize],Op::Map(Root|Sin|Cos|Log|Exp,u) if matches!(b.ops[u as usize],Op::Map(..))) {
                        for link in [Sin, Cos, Log, Root] {
                            b.map(product, link);
                        }
                    }
                }
            } else if b.costs[i as usize] <= 5 {
                for &j in &axes {
                    b.mul(i, j);
                }
            }
        }
        b.seen = Vec::new();
        b
    }
}

#[derive(Clone, Copy)]
struct Term {
    id: u16,
    loaded: bool,
}

#[derive(Clone, Copy, Default)]
struct Step {
    index: u32,
    coeff: i32,
}

#[derive(Clone, Copy)]
struct Path {
    steps: [Step; DEPTH],
    rem: Trace,
    loss: f64,
    price: f64,
    score: f64,
}

struct Basis {
    words: Vec<Term>,
    cols: Vec<Trace>,
    norms: Vec<f64>,
}

impl Basis {
    fn new(b: &Bank, y: Trace, weight: Trace) -> Self {
        // Include the response-loaded suffix up front. Growing by just
        // one column would otherwise copy the whole trace matrix.
        let n = b.traces.len() + b.costs.iter().skip(1).filter(|&&c| c <= 4).count();
        let mut s = Self { words: Vec::with_capacity(n), cols: Vec::with_capacity(n), norms: Vec::with_capacity(n) };
        for loaded in [false, true] {
            let scale = if loaded { from_fn(|k| y[k] * weight[k]) } else { weight };
            for (id, t) in b.traces.iter().enumerate().skip(loaded as usize) {
                if b.costs[id]
                    > (if loaded {
                        4
                    } else if b.traces.len() > 9000 {
                        8
                    } else {
                        u8::MAX
                    })
                {
                    continue;
                }
                let v = from_fn(|k| scale[k] * t[k]);
                let norm = dot(&v, &v);
                if !(1e-32..1e32).contains(&norm) {
                    continue;
                }
                s.words.push(Term { id: id as u16, loaded });
                s.cols.push(v);
                s.norms.push(norm);
            }
        }
        s
    }
}

struct Search<'a> {
    x: &'a Mat,
    y: &'a [f64],
    bank: Bank,
    basis: Basis,
    trials: usize,
    floor: f64,
    center: f64,
}

impl Search<'_> {
    fn accept(&self, expr: &Expr, cols: &Columns) -> bool {
        let Some(p) = predict(expr, cols) else { return false };
        fvu(&p, self.y).is_some_and(|s| s <= 1e-22)
            && p.iter().zip(self.y).all(|(v, t)| (v - t).abs() <= 1e-10 * t.abs() + self.floor)
            && (expr.floats().len() <= 3 || p.iter().zip(self.y).filter(|(v, t)| (*v - *t).abs() < 5e-14 * t.abs()).count() * 2 >= self.y.len())
            || p.iter().zip(self.y).filter(|(v, t)| (*v - *t).abs() > 1e-10 * t.abs() + self.floor).count() * 100 <= self.y.len()
                && crate::contact::sensitive(expr, self.x)
                && crate::contact::stabilize(expr, self.x, self.y).is_some()
    }

    fn finish(&mut self, prefix: &[Step], extra: &[(usize, f64)]) -> Option<Expr> {
        if self.trials == 0 {
            return None;
        }
        let mut num = Expr::zero();
        let mut den = Expr::one();
        for (i, c) in prefix.iter().map(|s| (s.index as usize, s.coeff as f64)).chain(extra.iter().copied()) {
            let t = self.basis.words[i];
            let gain = if (c - c.round()).abs() < 1e-6 * c.abs() { c.round() } else { c };
            let e = constant(gain) * self.bank.expr(t.id);
            if t.loaded {
                den = den - e;
            } else {
                num = num + e;
            }
        }
        if num.is_zero() || den.is_zero() {
            return None;
        }
        self.trials -= 1;
        let law = num / den;
        if self.accept(&law, &Columns::new(self.x)) {
            return Some(law);
        }
        if extra.is_empty() {
            return None;
        }
        let mut indices = [0; DEPTH];
        for (dst, i) in indices.iter_mut().zip(prefix.iter().map(|s| s.index as usize).chain(extra.iter().map(|e| e.0))) {
            *dst = i;
        }
        self.recover(&indices[..prefix.len() + extra.len()], &[], 0, projection::View::Direct)
    }

    fn close(&mut self, path: &Path, depth: usize, generation: u32, table: &mut [u64]) -> Option<Expr> {
        let target = &path.rem;
        let p = (0..N).max_by(|&i, &j| target[i].abs().total_cmp(&target[j].abs()))?;
        if target[p] == 0. {
            return None;
        }
        let a = (p + 3) % N;
        let b = (p + 7) % N;
        let c = (p + 11) % N;
        let ratio = [a, b, c].map(|i| target[i] / target[p]);
        let tol = 1e-20 * path.loss + 1e-27;
        // The signed ray coordinate needs 21 bits. Stamp the rest with the
        // beam position so each expansion starts with an empty index
        // without sweeping the backing array.
        let shift = 32 - table.len().ilog2();
        for i in 0..self.basis.cols.len() {
            let v = &self.basis.cols[i];
            let u = v[a] - ratio[0] * v[p];
            let w = v[b] - ratio[1] * v[p];
            let z = v[c] - ratio[2] * v[p];
            let scale = u.abs() + w.abs();
            if scale * scale < 1e-20 * self.basis.norms[i] {
                let gain = target[p] / v[p];
                if gain.is_finite()
                    && (0..N).all(|k| (target[k] - gain * v[k]).powi(2) <= tol)
                    && let Some(law) = self.finish(&path.steps[..depth], &[(i, gain)])
                {
                    return Some(law);
                }
                continue;
            }
            let slope = w.signum() / scale;
            let ray = (u * slope * 1e6) as i32 as u32;
            let key = (ray & ((1 << 21) - 1)) | (generation << 21);
            let hash = (ray.wrapping_mul(0x9e3779b9) >> shift) as usize;
            let prior = table[hash];
            if (prior >> 32) as u32 != key {
                table[hash] = (u64::from(key) << 32) | i as u64;
                continue;
            }
            let j = prior as u32 as usize;
            let s = &self.basis.cols[j];
            let at = if u.abs() > w.abs() { a } else { b };
            let h = if at == a { u } else { w };
            let g = s[at] - (if at == a { ratio[0] } else { ratio[1] }) * s[p];
            if (h * (s[c] - ratio[2] * s[p]) - z * g).abs() > 1e-8 * scale * g.abs() {
                continue;
            }
            if depth == 0 && self.basis.words[i].loaded && self.basis.words[j].loaded {
                continue;
            }
            let factor = target[p] / (s[p] * h - v[p] * g);
            let (l, r) = (-g * factor, h * factor);
            if !(l.is_finite() && r.is_finite()) || l * l * self.basis.norms[i] > 1e8 * path.loss || r * r * self.basis.norms[j] > 1e8 * path.loss {
                continue;
            }
            if (0..N).all(|k| (target[k] - (l * v[k] + r * s[k])).powi(2) <= tol)
                && let Some(law) = self.finish(&path.steps[..depth], &[(i, l), (j, r)])
            {
                return Some(law);
            }
        }
        None
    }

    fn pursue(&mut self, target: Trace, weight: Trace) -> Option<Expr> {
        let loss = dot(&target, &target);
        let initial = Path { steps: [Step::default(); DEPTH], rem: target, loss, price: 1., score: loss };
        let mut table = vec![0u64; (2 * self.basis.cols.len()).next_power_of_two()];
        let mut index = None;
        let mut heads = [(initial, 0); 1 + 2 * (DEPTH - 4)];
        let mut n_heads = 1;
        let mut beam = [initial; WIDTH];
        let mut count = 1;
        for depth in 0..=DEPTH - 2 {
            let mut next = [initial; WIDTH];
            let mut used = 0;
            for (rank, path) in beam[..count].iter().enumerate() {
                // Continue a sparse prefix only if the residual improvement
                // on the sketch can pay for its code length. Signed circuits
                // below still test cancellations with no good first step.
                if depth != 0 && (path.loss / loss).powi((N / 2) as i32) * path.price > 1. {
                    continue;
                }
                if (rank == 0 || depth == 1 || path.loss < 1e-4 * loss)
                    && let Some(law) = self.close(path, depth, (1 + depth * WIDTH + rank) as u32, &mut table)
                {
                    return Some(law);
                }
                if (1..=DEPTH - 4).contains(&depth) && rank < 2 && path.loss < 0.02 * loss {
                    heads[n_heads] = (*path, depth);
                    n_heads += 1;
                }
                if rank == 0 && depth < 4 && (depth == 0 || path.loss < 0.02 * loss) {
                    let index = index.get_or_insert_with(|| joins::Index::new(&self.bank));
                    let z = from_fn(|k| path.rem[k] / weight[k]);
                    if let Some(e) = self.joins(index, z, &path.steps[..depth]) {
                        return Some(e);
                    }
                }
                if depth == DEPTH - 2 || self.trials == 0 {
                    continue;
                }
                let mut limit = if used == WIDTH { next[WIDTH - 1].score } else { f64::INFINITY };
                for (i, (&norm, v)) in self.basis.norms.iter().zip(&self.basis.cols).enumerate() {
                    if self.basis.words[i].loaded {
                        break;
                    }
                    if norm > 4. * path.loss || norm < 1e-6 * path.loss {
                        continue;
                    }
                    let corr = dot(&path.rem, v);
                    if corr.abs() * 2. <= norm {
                        continue;
                    }
                    let k = (corr / norm).round().clamp(-4., 4.);
                    let price = path.price * (1 << self.bank.costs[self.basis.words[i].id as usize]) as f64 * k.abs();
                    if path.loss + k * (k * norm - 2. * corr) > limit / price + 1e-14 * path.loss {
                        continue;
                    }
                    let rem = from_fn(|j| path.rem[j] - k * v[j]);
                    let loss = dot(&rem, &rem);
                    let score = loss * price;
                    if score >= limit || loss >= path.loss {
                        continue;
                    }
                    let mut steps = path.steps;
                    let pos = steps[..depth].partition_point(|s| s.index < i as u32);
                    if pos < depth && steps[pos].index == i as u32 {
                        continue;
                    }
                    steps.copy_within(pos..depth, pos + 1);
                    steps[pos] = Step { index: i as u32, coeff: k as i32 };
                    if next[..used].iter().any(|p| p.steps[..=depth].iter().zip(steps).all(|(a, b)| a.index == b.index && a.coeff == b.coeff)) {
                        continue;
                    }
                    let slot = next[..used].partition_point(|p| p.score < score);
                    used = (used + 1).min(WIDTH);
                    next.copy_within(slot..used - 1, slot + 1);
                    next[slot] = Path { steps, rem, loss, price, score };
                    if used == WIDTH {
                        limit = next[WIDTH - 1].score;
                    }
                }
            }
            if used == 0 || self.trials == 0 {
                break;
            }
            for path in next.iter().take(used).filter(|p| p.loss < 1e-26) {
                if let Some(law) = self.finish(&path.steps[..=depth], &[]) {
                    return Some(law);
                }
            }
            beam = next;
            count = used;
        }
        drop(index);
        self.circuits(&heads[..n_heads]).or_else(|| self.project(target, weight, &mut table))
    }
}

// A one-dimensional trace may be embedded in a table with many unrelated
// axes. Test cubic interpolation on local stencils before spending a search
// on that coordinate alone. A smooth projection is not an acceptance test.
fn smooth_axis(x: &Mat, y: &[f64], order: &mut [usize]) -> Option<usize> {
    let mid = y[order[y.len() / 2]];
    let span = (y[order[y.len() * 3 / 4]] - mid).abs().max((y[order[y.len() / 4]] - mid).abs());
    if span == 0. {
        return None;
    }
    let mut best = None;
    let mut count = y.len() / 2;
    for j in 0..x.cols() {
        order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
        let hits = order
            .windows(5)
            .filter(|r| {
                let t = x[(r[2], j)];
                let mut error = 0.;
                for &a in &[r[0], r[1], r[3], r[4]] {
                    let mut v = y[a] - y[r[2]];
                    for &b in &[r[0], r[1], r[3], r[4]] {
                        if a != b {
                            v *= (t - x[(b, j)]) / (x[(a, j)] - x[(b, j)]);
                        }
                    }
                    error += v;
                }
                error.abs() < 2e-6 * span
            })
            .count();
        if hits > count {
            count = hits;
            best = Some(j);
        }
    }
    best
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=4).contains(&x.cols()) || y.len() < 48 || y.len() != x.rows() {
        return None;
    }
    let mut order: Vec<_> = (0..y.len()).collect();
    order.sort_unstable_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()));
    let center = y[order[y.len() / 2]].abs();
    if !(1e-70..1e70).contains(&center) || y.iter().all(|v| *v == y[0]) {
        return None;
    }
    let mut rows = from_fn(|i| order[(2 * i + 1) * y.len() / (2 * N)]);
    rows[N - 1] = order[y.len() - 1];
    let t = rows.map(|i| y[i]);
    let weight = t.map(|v| 1. / (v.abs() + center));
    let target = from_fn(|k| t[k] * weight[k]);
    let solve = |focus| {
        let bank = Bank::new(x, rows, focus);
        let basis = Basis::new(&bank, t, weight);
        let mut search = Search { x, y, bank, basis, trials: 16, floor: 1e-12 * center.min(1.), center };
        search.pursue(target, weight).or_else(|| {
            let j = focus.or_else(|| (x.cols() == 1).then_some(0))?;
            translation::propose(&search, j, rows)
        })
    };
    if x.cols() > 1
        && let Some(j) = smooth_axis(x, y, &mut order)
        && let Some(law) = solve(Some(j))
    {
        return Some(law);
    }
    solve(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(s: &str, ranges: [(f64, f64); 4]) {
        let draw = |seed| {
            let mut rows = Generator::new(seed).uniform_vec(0., 1., 4 * 173);
            for (i, t) in rows.iter_mut().enumerate() {
                let (lo, hi) = ranges[i % 4];
                *t = lo + *t * (hi - lo);
            }
            Mat::from_vec(173, 4, rows)
        };
        let truth = parse(s).unwrap();
        let train = draw(721);
        let mut y = Columns::new(&train).eval(&truth);
        let got = propose(&train, &y).unwrap_or_else(|| panic!("lost {s}"));
        let test = Columns::new(&draw(993));
        let error = fvu(&test.eval(&got), &test.eval(&truth)).unwrap();
        assert!(error <= 1e-22, "{got}: {error}");
        y[159] = -y[159];
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn translated_repeated_pole() {
        transfer("x2*(sqrt(x0)-cos(x2))/(3*x2-2*x0+4*sqrt(x0))**2", [(250., 410.), (-4., 7.), (-150., -15.), (5., 35.)]);
    }

    #[test]
    fn displaced_phase_and_signed_envelope() {
        transfer("sqrt(x3)/(cos(sqrt(x3)-x0)*(exp(sin(x2))-x1*sin(x2)/x0))", [(500., 730.), (58., 92.), (-90., 17.), (80., 180.)]);
    }

    #[test]
    fn a_folded_sum_has_to_predict_both_quadratures_off_stencil() {
        transfer("cos(x0*cos(x1)+x1*sin(x2))", [(11., 97.), (-120., 92.), (21., 124.), (-4., 5.)]);
    }

    #[test]
    fn weak_cross_term_of_reciprocal_trends() {
        transfer("(1/x2-1/x0-log(x3)/(x2*x0**2))*(1+1/(x0+x2-x3))", [(760., 920.), (1., 3.), (105., 155.), (140., 280.)]);
    }
}

#[cfg(test)]
mod narrow {
    use super::*;

    fn transfer(range: (f64, f64), beyond: (f64, f64), law: impl Fn(f64, f64) -> f64) {
        let panel = |(a, b): (f64, f64)| {
            let x = Mat::from_fn(163, 2, |i, j| {
                let u = (i * [37, 61][j] % 163) as f64 / 163.;
                if j == 0 { 4. + 13. * u } else { a + u * (b - a) }
            });
            let y = (0..x.rows()).map(|i| law(x[(i, 1)], x[(i, 0)])).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = panel(range);
        let e = propose(&x, &y).expect("short section");
        let (fresh, truth) = panel(beyond);
        let pred = predict(&e, &Columns::new(&fresh)).unwrap();
        assert!(fvu(&pred, &truth).unwrap() <= 1e-22, "{e}");
        y[77] += 0.1;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn shared_shift_and_reversed_axes() {
        transfer((191., 223.), (4., 23.), |x, _| {
            let shift = -1.2794;
            (shift + x.sin() - x.cos() - x.ln()) / (x + shift - x.cos())
        });
    }

    #[test]
    fn small_transverse_correction_survives_the_trend() {
        transfer((410., 863.), (2., 19.), |x, z| x.sqrt() + 1. / x - 1. / (z * x.sqrt()));
    }

    #[test]
    fn a_dominant_pole_does_not_hide_the_regular_part() {
        let pole = (5. * std::f64::consts::PI + 1e-9).powi(2);
        transfer((pole, pole + 18.), (4., 8.), |x, _| (x.sqrt() + x.ln() - x.cos() - 1. / x.sqrt().sin()) / x);
    }

    #[test]
    fn a_weak_wave_shares_the_trend_argument() {
        transfer((70., 220.), (3., 25.), |x, _| {
            let phase = (x + x.sqrt().cos()) / x.sqrt();
            phase * x.ln() - phase.cos()
        });
    }

    #[test]
    fn translated_circular_log_and_cofactor() {
        transfer((18.1, 18.5), (7.2, 7.6), |x, _| {
            let a = x + 0.073;
            a.sin().abs().ln() / (x - 1.78 - a.cos())
        });
    }

    #[test]
    fn a_single_gain_controls_the_head_and_both_tails() {
        transfer((330., 520.), (2., 12.), |x, _| {
            let g: f64 = 1.68372;
            let l = x.ln();
            g * l + (g.powi(3) * l.cos() - g.powi(-2) / x) / (x * l.powi(2))
        });
    }

    #[test]
    fn near_cancelling_terms_need_not_be_individual_descents() {
        transfer((-50.7, -49.9), (-13.6, -11.5), |x, _| {
            let c = x.cos();
            c.exp() + c - c.sqrt()
        });
    }
}
