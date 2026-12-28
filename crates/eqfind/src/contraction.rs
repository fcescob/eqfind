//! A change of latent coordinate by a linear fraction preserves the cross
//! ratio of *any* four readings.  Look for two agreeing cross ratios, one
//! computed on the input side, the other after eliminating operations from
//! the response side.  This contracts a whole unknown bilinear relation
//! `a + b u + c v + d u v = 0` in one step.  Neither the pole nor the
//! translation, sign or scale of either coordinate has to be enumerated.

use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::{Columns, Expr, Fun, Mat, Node, Num};
use std::array::from_fn;

type Trace = [f64; 5];

#[derive(Clone, Copy, PartialEq)]
enum Op {
    One,
    Input,
    Target,
    Plus,
    Minus,
    Reverse,
    Times,
    Divide,
    Over,
    Square,
    Root,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Tanh,
    Atanh,
}
use Op::*;

impl Op {
    fn sum(self) -> bool {
        matches!(self, Plus | Minus | Reverse)
    }

    fn product(self) -> bool {
        matches!(self, Times | Divide | Over)
    }

    fn inverse(self) -> Self {
        match self {
            Plus => Minus,
            Minus => Plus,
            Times => Divide,
            Divide => Times,
            Square => Root,
            Root => Square,
            Exp => Log,
            Log => Exp,
            Sin => Asin,
            Cos => Acos,
            Tan => Atan,
            Asin => Sin,
            Acos => Cos,
            Atan => Tan,
            Tanh => Atanh,
            Atanh => Tanh,
            _ => self,
        }
    }

    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Plus => a + b,
            Minus => a - b,
            Reverse => b - a,
            Times => a * b,
            Divide => a / b,
            Over => b / a,
            Square => a * a,
            Root => a.abs().sqrt(),
            Log => a.abs().ln(),
            Exp => a.exp(),
            Sin => a.sin(),
            Cos => a.cos(),
            Tan => a.tan(),
            Asin => a.asin(),
            Acos => a.acos(),
            Atan => a.atan(),
            Tanh => a.tanh(),
            Atanh => a.atanh(),
            _ => unreachable!(),
        }
    }

    fn expr(self, a: Expr, b: Expr) -> Expr {
        match self {
            Plus => a + b,
            Minus => a - b,
            Reverse => b - a,
            Times => a * b,
            Divide => a / b,
            Over => b / a,
            Square => a.powi(2),
            Root => a.abs().sqrt(),
            Log => a.abs().log(),
            Exp => a.exp(),
            Sin => a.sin(),
            Cos => a.cos(),
            Tan => a.tan(),
            Atan => Expr::raw(Node::Fun(Fun::Atan, a)),
            Tanh => Expr::raw(Node::Fun(Fun::Tanh, a)),
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Copy)]
struct Edge {
    op: Op,
    a: u16,
    b: u16,
}

#[derive(Clone, Copy)]
struct Term {
    edge: Edge,
    v: Trace,
}

struct Graph {
    terms: Vec<Term>,
    inputs: [usize; 5],
    targets: [usize; 5],
    rows: [usize; 5],
}

impl Graph {
    fn new(x: &Mat, y: &[f64], axes: &[usize], rows: [usize; 5], levels: usize) -> Self {
        let mut terms = Vec::new();
        let mut inputs = [0; 5];
        let mut targets = [0; 5];
        terms.push(Term { edge: Edge { op: One, a: 0, b: 0 }, v: [1.; 5] });
        for &j in axes {
            terms.push(Term { edge: Edge { op: Input, a: j as u16, b: 0 }, v: rows.map(|i| x[(i, j)]) });
        }
        inputs[1] = terms.len();
        let mut g = Self { terms, inputs, targets, rows };
        for depth in 1..levels {
            g.expand::<false, false>(depth, |graph, term| graph.terms.push(term));
            g.inputs[depth + 1] = g.terms.len();
        }
        targets[0] = g.terms.len();
        g.terms.push(Term { edge: Edge { op: Target, a: 0, b: 0 }, v: rows.map(|i| y[i]) });
        targets[1] = g.terms.len();
        g.targets = targets;
        for depth in 1..levels {
            g.expand::<true, false>(depth, |graph, term| graph.terms.push(term));
            if depth == 1 {
                g.recenter();
            }
            g.targets[depth + 1] = g.terms.len();
        }
        g
    }

    // When one short input coordinate explains almost the entire response,
    // expand around the measured remainder too. A small additive or
    // multiplicative correction is otherwise poorly resolved in a
    // projective fit. Reuse the selected subgraph at unit cost and stop
    // re-centering as soon as the norm ceases to contract.
    fn recenter(&mut self) {
        let mut current = self.targets[0];
        for _ in 0..3 {
            let v = self.terms[current].v;
            let mut best = 0.1 * v.iter().map(|t| t * t).sum::<f64>();
            let mut choice = None;
            for j in 0..self.inputs[3] {
                let z = self.terms[j].v;
                let op = if v[0] * z[0] < 0. { Plus } else { Minus };
                let r: Trace = from_fn(|i| op.apply(v[i], z[i]));
                let e = r.iter().map(|t| t * t).sum::<f64>();
                if e < best * (1. - 1e-8) {
                    choice = Some(Term { edge: Edge { op, a: current as u16, b: j as u16 }, v: r });
                    best = e;
                }
            }
            let Some(t) = choice else { return };
            if best == 0. {
                return;
            }
            let j = t.edge.b as usize;
            if current != self.targets[0] || j >= self.inputs[1] {
                let edge = Edge { op: Divide, ..t.edge };
                self.terms.push(Term { edge, v: from_fn(|i| v[i] / self.terms[j].v[i]) });
            }
            current = self.terms.len();
            self.terms.push(t);
        }
    }

    fn value(&self, edge: Edge, x: &[f64], y: f64) -> f64 {
        match edge.op {
            Input => x[edge.a as usize],
            Target => y,
            One => 1.,
            op => op.apply(self.value(self.terms[edge.a as usize].edge, x, y), self.value(self.terms[edge.b as usize].edge, x, y)),
        }
    }

    fn expression(&self, edge: Edge) -> Expr {
        match edge.op {
            Input => Expr::sym(edge.a as usize),
            One => Expr::one(),
            op => op.expr(self.expression(self.terms[edge.a as usize].edge), self.expression(self.terms[edge.b as usize].edge)),
        }
    }

    // A very large sibling (or a saturated inverse) can hide the entire
    // response to working precision. Such a coordinate has the cross
    // ratios of that sibling regardless of the law. Propagate its
    // logarithmic derivative to exclude these ill-conditioned cuts.
    fn visible(&self, mut term: Term) -> bool {
        let mut sensitivity = 1.;
        while term.edge.op != Target {
            let a = self.terms[term.edge.a as usize];
            let u = a.v[0];
            let v = term.v[0];
            sensitivity *= match term.edge.op {
                Plus | Minus | Reverse => u / v,
                Square => 2.,
                Root => 0.5,
                Log => 1. / v,
                Exp => u,
                Asin | Acos => u / (v * (1. - u * u).sqrt()),
                Atan => u / (v * (1. + u * u)),
                Tan => u * (1. + v * v) / v,
                Atanh => u / (v * (1. - u * u)),
                _ => 1.,
            };
            term = a;
        }
        sensitivity.abs() >= 1e-8
    }

    fn replay(&self, mut e: Edge, mut z: f64, x: &[f64]) -> f64 {
        while e.op != Target {
            z = e.op.inverse().apply(z, self.value(self.terms[e.b as usize].edge, x, 0.));
            e = self.terms[e.a as usize].edge;
        }
        z
    }

    fn restore(&self, mut e: Edge, mut z: Expr) -> Expr {
        while e.op != Target {
            z = e.op.inverse().expr(z, self.expression(self.terms[e.b as usize].edge));
            e = self.terms[e.a as usize].edge;
        }
        z
    }

    // Only the inner layers are retained. The final layer can drop
    // operations equivalent up to a change of projective coordinate:
    // e.g. t/u and u/t, t-u and u-t, and all translations by a constant.
    fn expand<const RESPONSE: bool, const LAST: bool>(&mut self, depth: usize, mut emit: impl FnMut(&mut Self, Term)) {
        let left = if RESPONSE { self.targets } else { self.inputs };
        let end = if RESPONSE { depth } else { depth.div_ceil(2) };
        for r in 0..end {
            let l = depth - 1 - r;
            for i in left[l].max(1)..left[l + 1] {
                let a = self.terms[i];
                let prev = a.edge.op;
                if r == 0 {
                    let links: &[Op] =
                        if RESPONSE { &[Square, Root, Log, Exp, Asin, Acos, Atan, Tan, Atanh] } else { &[Square, Root, Log, Exp, Sin, Cos, Tan] };
                    for &op in links {
                        if op.inverse() == prev
                            || RESPONSE && matches!(op, Log | Root | Square) && a.v.iter().any(|&v| v < 0.)
                            || RESPONSE && op == Tan && a.v.iter().any(|v| v.abs() >= std::f64::consts::FRAC_PI_2)
                            || op == Atanh && a.v.iter().any(|v| v.abs() >= 1.)
                        {
                            continue;
                        }
                        let v = a.v.map(|t| op.apply(t, 1.));
                        if v[0] != v[1] && v.iter().all(|t| t.is_finite()) {
                            let edge = Edge { op, a: i as u16, b: 0 };
                            emit(self, Term { edge, v });
                        }
                    }
                }
                let stop = if RESPONSE { self.inputs[r + 1] } else { self.inputs[r + 1].min(i) };
                for j in self.inputs[r].max(usize::from(LAST))..stop {
                    let b = self.terms[j];
                    if LAST && b.edge.op == Over && b.edge.b == 0 && RESPONSE && prev.sum() {
                        // Multiplication by a reciprocal was already
                        // covered by division one layer earlier.
                        continue;
                    }
                    let add = (1e-12..1e12).contains(&(a.v[0] / b.v[0]).abs());
                    for op in [Plus, Minus, Times, Divide, Over, Reverse] {
                        if op.sum() && !add || op == Reverse && !RESPONSE || LAST && matches!(op, Reverse | Over) || j == 0 && matches!(op, Times | Divide) {
                            continue;
                        }
                        if RESPONSE && (op.sum() && prev.sum() || op.product() && prev.product()) {
                            // Consecutive sums or products are represented
                            // by a single sibling of the eliminated edge.
                            continue;
                        }
                        if LAST && !RESPONSE {
                            let translated = |e: Edge| e.op.sum() && e.b == 0;
                            let reciprocal = |e: Edge| e.op == Over && e.b == 0;
                            if op.sum() && (translated(a.edge) || translated(b.edge)) || op.product() && (reciprocal(a.edge) || reciprocal(b.edge)) {
                                continue;
                            }
                        }
                        let v = from_fn(|k| op.apply(a.v[k], b.v[k]));
                        if v[0] != v[1] && v[0].is_finite() && v[1].is_finite() {
                            let edge = Edge { op, a: i as u16, b: j as u16 };
                            emit(self, Term { edge, v });
                        }
                    }
                }
            }
        }
    }

    // Let different short expressions set the local origin and scale.
    // This is the balanced part of the next layer: avoid constructing
    // all paths of that depth when the two siblings are independent.
    fn normalize(&self, grid: &mut Grid) {
        for i in self.targets[2]..self.targets[3] {
            let a = self.terms[i];
            if !matches!(a.edge.op, Plus | Minus) || a.edge.a as usize != self.targets[0] {
                continue;
            }
            for j in self.inputs[1]..self.inputs[2] {
                let b = self.terms[j];
                if b.edge.op == Over && b.edge.b == 0 {
                    continue;
                }
                for op in [Times, Divide] {
                    let edge = Edge { op, a: i as u16, b: j as u16 };
                    let v = from_fn(|k| op.apply(a.v[k], b.v[k]));
                    grid.insert(self, Term { edge, v });
                }
            }
        }
    }

    // Repeated coordinates cost one construction, even when two
    // nonlinear functions of the coordinate occur in the same factor.
    fn reuse(&self, grid: &mut Grid) {
        for i in self.inputs[2]..self.inputs[3] {
            let a = self.terms[i];
            if a.edge.op.sum() || a.edge.op.product() {
                continue;
            }
            let u = a.edge.a as usize;
            let others = (self.inputs[2]..i).rev().take_while(|&j| {
                let e = self.terms[j].edge;
                e.a as usize == u && !e.op.product() && !e.op.sum()
            });
            for j in std::iter::once(u).chain(others) {
                let b = self.terms[j];
                for op in [Plus, Minus, Times, Divide] {
                    let edge = Edge { op, a: i as u16, b: j as u16 };
                    grid.query(Term { edge, v: from_fn(|k| op.apply(a.v[k], b.v[k])) });
                }
            }
        }
    }
}

// Compact the real projective line onto [-1,1]. For each fourth point,
// the two products acquire exactly the same multiplier under a linear
// fraction. Near collisions of two readings carry little information.
#[inline]
fn signature([a, b, c, d, e]: Trace) -> Option<[f64; 2]> {
    let ratio = |t| {
        let p: f64 = (a - b) * (c - t);
        let q = (a - c) * (b - t);
        p * 1f64.copysign(q) / (p.abs() + q.abs())
    };
    let z = [ratio(d), ratio(e)];
    z.iter().all(|v| (1e-8..1. - 1e-8).contains(&v.abs()) && (*v - 0.5).abs() > 1e-8).then_some(z)
}

struct Entry {
    next: u32,
    ray: [f64; 2],
    edge: Edge,
    signs: Option<u8>,
}

struct Match {
    defect: f64,
    left: Edge,
    right: u32,
}

struct Grid {
    heads: Vec<u32>,
    entries: Vec<Entry>,
    shortlist: Vec<Match>,
}

impl Grid {
    fn new(n: usize) -> Self {
        Self { heads: vec![0; n], entries: Vec::with_capacity(n), shortlist: Vec::new() }
    }

    #[inline]
    fn bin(&self, z: [f64; 2]) -> usize {
        // Fold a fine lattice onto the bins. A contiguous grid can put
        // thousands of almost-linear coordinates in the same interval.
        // The folded coordinate adds at most 1.5 times the allowed
        // two-dimensional defect, less than one tick at this resolution.
        let tick = ((z[0] + 0.5 * z[1] + 1.5) * (1u64 << 34) as f64) as usize;
        tick & (self.heads.len() - 1)
    }

    #[inline]
    fn insert(&mut self, g: &Graph, t: Term) {
        if !g.visible(t) {
            return;
        }
        // A square or log-magnitude hides the signs of its argument.
        // Relative signs survive multiplication and division. Enumerate
        // only on short cuts: the first sign is a free global scale.
        let mut e = t.edge;
        if e.op.product() {
            e = g.terms[e.a as usize].edge;
        }
        let short =
            if t.edge.op.product() { e.a as usize == g.targets[0] } else { (e.a as usize) < g.targets[2] || e.op == Root && (e.a as usize) < g.targets[3] };
        if matches!(e.op, Root | Exp) && short {
            // Even the all-positive choice pertains only to these five
            // rows. The other rows may lie on the opposite sheet.
            for signs in 0..16 {
                let mut signed = t;
                for i in 1..5 {
                    if signs & (1 << (i - 1)) != 0 {
                        signed.v[i] = -signed.v[i];
                    }
                }
                self.add(signed, Some(signs));
            }
        } else {
            self.add(t, None);
        }
    }

    fn add(&mut self, t: Term, signs: Option<u8>) {
        if let Some(z) = signature(t.v) {
            let bucket = self.bin(z);
            // Keep the first representative of a projective class. For
            // example all nonzero scalar multiples, inversions and
            // translated versions give the same possible reconstructions.
            let mut id = self.heads[bucket];
            // Once a cell is crowded the witnesses no longer distinguish
            // the local charts reliably. Favor earlier, simpler generators.
            let mut count = 0;
            while id != 0 {
                count += 1;
                if count > 24 {
                    return;
                }
                let e = &self.entries[id as usize - 1];
                if (e.ray[0] - z[0]).abs() < 5e-14 && (e.ray[1] - z[1]).abs() < 5e-14 {
                    return;
                }
                id = e.next;
            }
            self.entries.push(Entry { next: self.heads[bucket], ray: z, edge: t.edge, signs });
            self.heads[bucket] = self.entries.len() as u32;
        }
    }

    fn query(&mut self, t: Term) {
        let Some(z) = signature(t.v) else { return };
        self.scan(t.edge, z, self.bin(z));
    }

    fn query_inner(&mut self, g: &Graph) {
        // A roundoff perturbation of a short generator can cross a cell
        // boundary, especially for a weak term below a steep outer map.
        let mask = self.heads.len() - 1;
        for &t in &g.terms[1..g.inputs[2]] {
            if let Some(z) = signature(t.v) {
                let i = self.bin(z);
                self.scan(t.edge, z, i);
                self.scan(t.edge, z, i.wrapping_sub(1) & mask);
                self.scan(t.edge, z, (i + 1) & mask);
            }
        }
        for &t in &g.terms[g.inputs[2]..g.targets[0]] {
            self.query(t);
        }
    }

    fn scan(&mut self, left: Edge, z: [f64; 2], bucket: usize) {
        let mut id = self.heads[bucket];
        while id != 0 {
            let entry = &self.entries[id as usize - 1];
            let distance = (entry.ray[0] - z[0]).abs().max((entry.ray[1] - z[1]).abs());
            let next = entry.next;
            if distance < 3e-11 {
                self.retain(left, id, distance);
            }
            id = next;
        }
    }

    fn retain(&mut self, left: Edge, right: u32, defect: f64) {
        // A very narrow input range turns many smooth functions into
        // nearly identical projective charts. Retain the nearest distinct
        // correspondences, not every pair of indistinguishable points.
        const KEEP: usize = 32;
        if self.shortlist.len() == KEEP && defect >= self.shortlist[KEEP - 1].defect {
            return;
        }
        if let Some(i) = self.shortlist.iter().position(|q| q.right == right) {
            if self.shortlist[i].defect <= defect.max(1e-12) {
                return;
            }
            self.shortlist.remove(i);
        } else if self.shortlist.len() == KEEP {
            self.shortlist.pop();
        }
        let i = self.shortlist.partition_point(|q| q.defect <= defect);
        self.shortlist.insert(i, Match { defect, left, right });
    }

    fn solve(&mut self, g: &Graph, x: &Mat, y: &[f64]) -> Option<Expr> {
        // The small projection identifies possible correspondences only.
        // Rank actual fits on all rows: roundoff in two cross-ratios can
        // otherwise prefer a folded inverse to a more accurate signed map.
        let mut best = None;
        let mut error = f64::INFINITY;
        for m in self.shortlist.drain(..) {
            let Some((law, loss)) = contract(g, m.left, &self.entries[m.right as usize - 1], x, y) else { continue };
            if loss < (16. * f64::EPSILON).powi(2) {
                return Some(law);
            }
            if loss < error {
                best = Some(law);
                error = loss;
            }
        }
        best
    }
}

fn coefficient(v: f64) -> Expr {
    if let Some(r) = limit_denominator(v, 1024)
        && (r.to_f64() - v).abs() <= 2e-11 * v.abs()
    {
        return Expr::num(Num::Rat(r));
    }
    Expr::float(v)
}

// Through a known point (u0,v0) the remaining equation is linear:
// dv = m du - k du dv. Scale each coordinate independently, orthogonalize
// the interaction against du and solve the triangular two-column system.
fn contract(g: &Graph, left: Edge, entry: &Entry, x: &Mat, y: &[f64]) -> Option<(Expr, f64)> {
    let right = entry.edge;
    let mut buffer = [[0.; 2]; 16];
    let pairs = if entry.signs.is_some() { &mut buffer[..5] } else { &mut buffer[..] };
    let mut sx = 0f64;
    let mut sy = 0f64;
    for (j, p) in pairs.iter_mut().enumerate() {
        let i = if entry.signs.is_some() { g.rows[j] } else { j };
        let u = g.value(left, x.row(i), y[i]);
        let mut v = g.value(right, x.row(i), y[i]);
        if j != 0 && entry.signs.is_some_and(|bits| bits & (1 << (j - 1)) != 0) {
            v = -v;
        }
        *p = [u, v];
        sx = sx.max(u.abs());
        sy = sy.max(v.abs());
    }
    // Scale-only maps are particularly important when elimination has
    // exposed a small difference of large readings. Estimate the gain at
    // the well-resolved end of the range before fitting any translations.
    for inverse in [false, true] {
        let u = |t: f64| if inverse { t.recip() } else { t };
        let mut uu = 0.;
        let mut uv = 0.;
        for &[s, t] in pairs.iter() {
            let z = u(s);
            uu += z * z;
            uv += z * t;
        }
        let mut gain = uv / uu;
        if gain.is_normal() && pairs.iter().all(|&[s, t]| (t - u(s) * gain).abs() <= 2e-11 * sy) {
            if entry.signs.is_none() {
                // Accumulate the correction, not the much larger fitted
                // values: cancellation in the inverse chart can otherwise
                // lose digits of an observable, but very small, gain.
                let mut denom = 0.;
                let mut residual = 0.;
                for (i, &t) in y.iter().enumerate() {
                    let row = x.row(i);
                    let z = u(g.value(left, row, t));
                    let w = g.value(right, row, t);
                    denom += z * z;
                    residual += z * (-gain).mul_add(z, w);
                }
                gain += residual / denom;
            }
            let params = if inverse { [gain, 0., 0., 1.] } else { [0., gain, 1., 0.] };
            if let Some(law) = verify(g, left, right, x, y, params) {
                return Some(law);
            }
        }
    }
    // Pivot away from the pole, where an error in the known ordinate
    // would be magnified in both columns of the fit.
    let &[u0, v0] = pairs.iter().min_by(|p, q| {
        let size = |p: &[f64; 2]| p[0].abs() / sx + p[1].abs() / sy;
        size(p).total_cmp(&size(q))
    })?;
    let a = u0 / sx;
    let b = v0 / sy;
    let mut xx = 0.;
    let mut xy = 0.;
    let mut xz = 0.;
    for p in pairs.iter_mut() {
        let u = p[0] / sx - a;
        let v = p[1] / sy - b;
        *p = [u, v];
        xx += u * u;
        xy += u * v;
        xz += u * u * v;
    }
    let line = xy / xx;
    let proj = xz / xx;
    let mut zz = 0.;
    let mut zy = 0.;
    let mut err = 0f64;
    for &[u, v] in pairs.iter() {
        let z = u * (v - proj);
        let r = v - line * u;
        zz += z * z;
        zy += z * r;
        err = err.max(r.abs());
    }
    let k = if err <= 2e-13 { 0. } else { -zy / zz };
    let m = line + k * proj;
    if !m.is_normal() || !pairs.iter().all(|&[u, v]| (v - m * u / (1. + k * u)).abs() < 2e-11 * (1. + v.abs())) {
        return None;
    }
    let mut coeff = [b * (1. - k * a) - a * m, m + b * k, 1. - k * a, k];
    for pair in coeff.chunks_exact_mut(2) {
        let scale = pair[0].abs().max(pair[1].abs());
        for v in pair {
            if v.abs() < 2e-12 * scale {
                *v = 0.;
            }
        }
    }
    let [a, b, c, d] = coeff;
    let pivot = if c.abs() >= d.abs() { c } else { d / sx };
    let params = [a * sy / pivot, b * (sy / sx) / pivot, c / pivot, d / sx / pivot];
    verify(g, left, right, x, y, params)
}

fn verify(g: &Graph, left: Edge, right: Edge, x: &Mat, y: &[f64], params: [f64; 4]) -> Option<(Expr, f64)> {
    if !params.iter().all(|v| v.is_finite()) {
        return None;
    }
    let [a, b, c, d] = params;
    let pure_scale = [a, b, c, d].iter().filter(|&&v| v != 0.).count() == 2;
    for (i, &v) in y.iter().enumerate().skip(16).take(8) {
        let row = x.row(i);
        let z = g.value(left, row, v);
        let p = g.replay(right, (a + b * z) / (c + d * z), row);
        if !p.is_finite() || (p - v).abs() > 2e-10 * v.abs() {
            return None;
        }
    }
    let u = g.expression(left);
    let cols = Columns::new(x);
    for snap in [true, false] {
        let [a, b, c, d] = params.map(|v| if snap { coefficient(v) } else { Expr::float(v) });
        let law = g.restore(right, (a + b * &u) / (c + d * &u));
        if let Some(p) = predict(&law, &cols)
            && let Some(loss) = fvu(&p, y)
            && loss <= if pure_scale { 1e-22 } else { 1e-24 }
            && p.iter().zip(y).all(|(&v, &t)| v == t || (v - t).abs() < 2e-11 * t.abs())
        {
            return Some((law, loss));
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(2..=4).contains(&d) || n < 48 || n != y.len() {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| y[a].total_cmp(&y[b]));
    if y[order[0]] == y[order[n - 1]] {
        return None;
    }
    let rows = [2, 6, 4, 1, 7].map(|j| order[n * j / 8]);
    let axes = [0, 1, 2, 3];
    if let Some(law) = search(x, y, &axes[..d], rows, 3) {
        return Some(law);
    }
    // A wide table may have a one-dimensional active chart. Give it a
    // larger depth only when neighboring secants agree in that coordinate.
    for j in 0..d {
        order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
        let count = order
            .windows(3)
            .filter(|r| {
                let a = (y[r[1]] - y[r[0]]) * (x[(r[2], j)] - x[(r[1], j)]);
                let b = (y[r[2]] - y[r[1]]) * (x[(r[1], j)] - x[(r[0], j)]);
                (a - b).abs() < 0.1 * (a.abs() + b.abs())
            })
            .count();
        if count * 4 > 3 * n
            && let Some(law) = search(x, y, &[j], rows, 4)
        {
            return Some(law);
        }
    }
    None
}

fn search(x: &Mat, y: &[f64], axes: &[usize], rows: [usize; 5], levels: usize) -> Option<Expr> {
    let mut g = Graph::new(x, y, axes, rows, levels);
    let mut grid = Grid::new(1 << (11 + axes.len() + 3 * (levels - 3)));
    for &t in &g.terms[g.targets[0]..] {
        grid.insert(&g, t);
    }
    grid.query_inner(&g);
    if let Some(law) = grid.solve(&g, x, y) {
        return Some(law);
    }
    g.expand::<true, true>(levels, |graph, t| grid.insert(graph, t));
    if levels == 3 {
        g.normalize(&mut grid);
    }
    grid.query_inner(&g);
    if let Some(law) = grid.solve(&g, x, y) {
        return Some(law);
    }
    g.reuse(&mut grid);
    g.expand::<false, true>(levels, |_, t| grid.query(t));
    grid.solve(&g, x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;

    fn sample(start: usize, n: usize, scale: f64) -> Mat {
        Mat::from_fn(n, 3, |i, j| {
            let phase = (i + start + 1) as f64 * ((j + 2) as f64).sqrt();
            scale * phase.sin() + 0.13
        })
    }

    #[test]
    fn log_magnitude_hides_signs_on_both_sides_of_a_pole() {
        let target = |x: &Mat| {
            x.row_iter()
                .map(|r| {
                    let u = r[2] * r[0];
                    (r[1] * (0.27198 + 1.793 * u) / (1. - 1.1672 * u)).abs().ln()
                })
                .collect::<Vec<_>>()
        };
        let train = sample(0, 159, 1.2);
        let law = propose(&train, &target(&train)).unwrap();
        let outside = sample(321, 73, 2.4);
        assert!(fvu(&values(&law, &outside), &target(&outside)).unwrap() < 1e-20);
    }

    #[test]
    fn independent_origin_and_scale_require_every_reading() {
        let target = |x: &Mat| {
            x.row_iter()
                .map(|r| {
                    let u = (r[1] + r[0]).cos();
                    r[2].sin() + r[0].abs().sqrt() * (0.7254 - 1.23871 * u) / (1.194 + 0.5948 * u)
                })
                .collect::<Vec<_>>()
        };
        let train = sample(23, 137, 1.7);
        let mut y = target(&train);
        let law = propose(&train, &y).unwrap();
        let outside = sample(602, 83, 3.8);
        assert!(fvu(&values(&law, &outside), &target(&outside)).unwrap() < 1e-20);
        *y.last_mut().unwrap() += 0.005;
        assert!(propose(&train, &y).is_none());
    }
}
