//! Cut an expression at an internal edge. Build short subgraphs from
//! the inputs and peel the rest backwards from the response. A ratio of
//! first differences is invariant under translation and scaling, so a
//! single lookup can infer two continuous parameters inside the graph.
//! Replay the original expression on disjoint rows, then the full panel.
use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::{Columns, Expr, Mat};
use std::array::from_fn;
use std::cell::OnceCell;

pub(super) mod correction;

const RADIUS: usize = 5;
const CACHE: usize = 4096;
type Stencil = [f64; 3];

fn diff(v: Stencil) -> f64 {
    v[0] - v[1]
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    One,
    Axis,
    Add,
    Sub,
    Mul,
    Div,
    Over,
    Square,
    Root,
    Log,
    Exp,
    Decay,
    Sin,
    Cos,
    Tan,
}
use Op::*;
const BINARY: [Op; 5] = [Add, Sub, Mul, Div, Over];

// Expose the five independent three-lane maps together. Both the forward
// shell and the shared-argument scan consume them in this order.
#[inline(always)]
fn arithmetic(a: Stencil, b: Stencil) -> [(Op, Stencil); 5] {
    [
        (Add, from_fn(|i| a[i] + b[i])),
        (Sub, from_fn(|i| a[i] - b[i])),
        (Mul, from_fn(|i| a[i] * b[i])),
        (Div, from_fn(|i| a[i] / b[i])),
        (Over, from_fn(|i| b[i] / a[i])),
    ]
}

impl Op {
    fn additive(self) -> bool {
        matches!(self, Add | Sub)
    }

    fn product(self) -> bool {
        matches!(self, Mul | Div | Over)
    }

    // Inverse pairs create apparent absolute-value branches that are not
    // identified by an arc on one side of zero.
    fn cancels(self, inner: Op) -> bool {
        matches!((self, inner), (Square, Root) | (Root, Square) | (Log, Exp | Decay) | (Exp | Decay, Log))
    }

    #[inline(always)]
    fn value(self, a: f64, b: f64) -> f64 {
        match self {
            One => 1.,
            Axis => a,
            Add => a + b,
            Sub => a - b,
            Mul => a * b,
            Div => a / b,
            Over => b / a,
            Square => a * a,
            Root => a.abs().sqrt(),
            Log => a.abs().ln(),
            Exp => a.exp(),
            Decay => (-a).exp(),
            Sin => a.sin(),
            Cos => a.cos(),
            Tan => a.tan(),
        }
    }

    // A branch found by subtracting quantities indistinguishable at
    // working precision has no reliable sign. In particular its apparent
    // zero can be magnified by a subsequent root or division.
    fn resolved(self, a: f64, b: f64) -> Option<f64> {
        let v = self.value(a, b);
        let scale = if self.additive() {
            a.abs()
        } else if self == Log {
            1.
        } else {
            0.
        };
        (v.is_finite() && v.abs() >= 4. * f64::EPSILON * scale).then_some(v)
    }

    fn expr(self, a: Expr, b: Expr) -> Expr {
        match self {
            One => Expr::one(),
            Axis => a,
            Add => a + b,
            Sub => a - b,
            Mul => a * b,
            Div => a / b,
            Over => b / a,
            Square => a.powi(2),
            Root => a.abs().sqrt(),
            Log => a.abs().log(),
            Exp => a.exp(),
            Decay => (-a).exp(),
            Sin => a.sin(),
            Cos => a.cos(),
            Tan => a.tan(),
        }
    }
}

// The cheaper operand fits in one byte. Its last code is a backreference
// to the argument of a unary node: f(u) op u pays for u only once.
#[derive(Clone, Copy)]
struct Edge {
    left: u16,
    right: u8,
    op: Op,
}
const ONE: Edge = Edge { left: 0, right: 0, op: One };
const ARGUMENT: u8 = u8::MAX;

#[derive(Clone, Copy)]
struct Term {
    edge: Edge,
    values: Stencil,
    height: u8,
}

#[derive(Clone, Copy)]
struct Bucket {
    keys: [u32; 4],
    edges: [Edge; 4],
}

fn hash(bits: u64) -> u32 {
    (bits.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as u32
}

fn key(v: Stencil) -> u32 {
    let ratio = (v[2] - v[0]) / diff(v);
    let word = ratio.to_bits().wrapping_add(1 << 28) >> 29;
    hash(word ^ (word >> 16)) | 1
}

struct Index {
    terms: Vec<Term>,
    start: [usize; RADIUS + 1],
    buckets: Vec<Bucket>,
    discard: Bucket,
}

impl Index {
    fn right(&self, edge: Edge) -> usize {
        if edge.right == ARGUMENT { self.terms[edge.left as usize].edge.left as usize } else { edge.right as usize }
    }

    fn expr(&self, edge: Edge) -> Expr {
        match edge.op {
            One => Expr::one(),
            Axis => Expr::sym(edge.right as usize),
            op => op.expr(self.expr(self.terms[edge.left as usize].edge), self.expr(self.terms[self.right(edge)].edge)),
        }
    }

    fn term(&self, id: usize, x: &[f64], memo: &[OnceCell<Option<f64>>]) -> Option<f64> {
        if id == 0 {
            return Some(1.);
        }
        let value = || self.resolved(self.terms[id].edge, x, memo);
        if let Some(slot) = memo.get(id) { *slot.get_or_init(value) } else { value() }
    }

    fn resolved(&self, edge: Edge, x: &[f64], memo: &[OnceCell<Option<f64>>]) -> Option<f64> {
        match edge.op {
            One => Some(1.),
            Axis => Some(x[edge.right as usize]),
            op => op.resolved(self.term(edge.left as usize, x, memo)?, self.term(self.right(edge), x, memo)?),
        }
    }

    fn pair(&self, edge: Edge) -> Stencil {
        let a = self.terms[edge.left as usize].values;
        if edge.op == Axis {
            return a;
        }
        let b = self.terms[self.right(edge)].values;
        from_fn(|i| edge.op.value(a[i], b[i]))
    }

    // The four xor probes visited the same bucket in different orders.
    // Keep its first four distinct keys packed, retaining the first edge
    // for each. Redirect duplicate and overflow stores without branching.
    #[inline(always)]
    fn index(&mut self, edge: Edge, v: Stencil) {
        let key = key(v);
        let mask = self.buckets.len() - 1;
        let bucket = &mut self.buckets[(key >> 3) as usize & mask];
        let [a, b, c, d] = bucket.keys;
        let insert = (d == 0) & (a != key) & (b != key) & (c != key);
        let i = (a != 0) as usize + (b != 0) as usize + (c != 0) as usize;
        let dest = if insert { bucket } else { &mut self.discard };
        dest.keys[i] = key;
        dest.edges[i] = edge;
    }

    #[inline(always)]
    fn lookup(&self, key: u32) -> Option<Edge> {
        let bucket = &self.buckets[(key >> 3) as usize & (self.buckets.len() - 1)];
        let [a, b, c, d] = bucket.keys.map(|k| k == key);
        if a | b | c | d {
            // At most one lane matches, so its two index bits are independent.
            Some(bucket.edges[(b | d) as usize + 2 * (c | d) as usize])
        } else {
            None
        }
    }

    #[inline(always)]
    fn insert<const LEAF: bool>(&mut self, seen: &mut [u32], edge: Edge, values: Stencil, height: u8) {
        if !diff(values).is_normal() {
            return;
        }
        if !LEAF {
            // Interior nodes still need their scale and level for composition.
            let h = hash(values[0].abs().to_bits().wrapping_add(1 << 20) >> 21);
            let mask = seen.len() - 1;
            let slot = &mut seen[h as usize & mask];
            if *slot == h || self.terms.len() > u16::MAX as usize {
                return;
            }
            *slot = h;
            self.terms.push(Term { edge, values, height });
        }
        self.index(edge, values);
    }

    #[inline(never)]
    fn pairs<const LEAF: bool>(&mut self, seen: &mut [u32], i: usize, j: usize, right: u8) {
        let a = self.terms[i];
        let b = self.terms[j];
        let height = a.height.max(b.height);
        for (op, v) in arithmetic(a.values, b.values) {
            self.insert::<LEAF>(seen, Edge { left: i as u16, right, op }, v, height);
        }
    }

    fn new<const R: usize>(axes: &[(usize, Stencil)]) -> Self {
        let capacity = if R == RADIUS {
            1 << 15
        } else if R == 4 {
            1 << (11 + axes.len())
        } else {
            1 << 8
        };
        // Cross-axis products fill the last shell much faster than
        // repeated maps of one axis. Keep the four-probe bound fixed.
        let count = capacity * if R == 4 && axes.len() >= 3 { 8 } else { 4 };
        let discard = Bucket { keys: [0; 4], edges: [ONE; 4] };
        let mut book = Self { terms: Vec::with_capacity(capacity * 2), start: [0; RADIUS + 1], buckets: vec![discard; count], discard };
        book.terms.push(Term { edge: ONE, values: [1.; 3], height: 0 });
        for &(axis, x) in axes {
            let edge = Edge { left: book.terms.len() as u16, right: axis as u8, op: Axis };
            book.terms.push(Term { edge, values: x, height: 0 });
            book.index(edge, x);
        }
        book.start[1] = book.terms.len();
        let mut seen = vec![0; capacity * 2];
        for cost in 1..R {
            book.level::<false>(&mut seen, cost);
        }
        book
    }

    // The last shell is by far the widest. It only contributes hash
    // keys, so keep its scale, height and child bookkeeping out of RAM.
    fn level<const LEAF: bool>(&mut self, seen: &mut [u32], cost: usize) {
        for r in 0..=(cost - 1) / 2 {
            let l = cost - 1 - r;
            for i in self.start[l].max(1)..self.start[l + 1] {
                let end = self.start[r + 1].min(ARGUMENT as usize);
                let a = self.terms[i];
                let left = i as u16;
                if r == 0 {
                    if !LEAF {
                        self.insert::<false>(seen, Edge { left, right: 0, op: Add }, a.values.map(|x| x + 1.), a.height);
                        self.insert::<false>(seen, Edge { left, right: 0, op: Sub }, a.values.map(|x| x - 1.), a.height);
                    }
                    self.insert::<LEAF>(seen, Edge { left, right: 0, op: Over }, a.values.map(|x| 1. / x), a.height);
                }
                for j in self.start[r].max(1)..end.min(i) {
                    self.pairs::<LEAF>(seen, i, j, j as u8);
                }
                if i < end {
                    self.insert::<LEAF>(seen, Edge { left, right: i as u8, op: Add }, a.values.map(|x| x + x), a.height);
                }
            }
        }
        // A third nested link is worthwhile only as a reusable component.
        let height_limit = if LEAF { 2 } else { 3 };
        for i in self.start[cost - 1].max(1)..self.start[cost] {
            let a = self.terms[i];
            if a.height < height_limit {
                let mut emit = |op, v| self.insert::<LEAF>(seen, Edge { left: i as u16, right: 0, op }, v, a.height + 1);
                let x = a.values;
                if !Square.cancels(a.edge.op) {
                    emit(Square, x.map(|v| v * v));
                }
                if !Root.cancels(a.edge.op) {
                    emit(Root, x.map(|v| v.abs().sqrt()));
                }
                if !Log.cancels(a.edge.op) {
                    emit(Log, x.map(|v| v.abs().ln()));
                }
                if !Exp.cancels(a.edge.op) {
                    emit(Exp, x.map(f64::exp));
                    emit(Decay, x.map(|v| (-v).exp()));
                }
                if LEAF {
                    // The quotient is only an address: the fit replays native tan.
                    let waves = x.map(f64::sin_cos);
                    emit(Sin, waves.map(|p| p.0));
                    emit(Cos, waves.map(|p| p.1));
                    emit(Tan, waves.map(|p| p.0 / p.1));
                } else {
                    emit(Sin, x.map(f64::sin));
                    emit(Cos, x.map(f64::cos));
                    emit(Tan, x.map(f64::tan));
                }
            }
            // A composition can read its innermost generator again
            // without paying to reconstruct that subtree.
            let op = a.edge.op;
            if cost >= 3 && !op.additive() && !op.product() {
                let mut j = i;
                while j >= self.start[2] {
                    j = self.terms[j].edge.left as usize;
                }
                self.pairs::<LEAF>(seen, i, j, j as u8);
            }
        }
        if LEAF {
            for i in self.start[cost - 1]..self.start[cost] {
                let a = self.terms[i];
                if a.edge.op.additive() || a.edge.op.product() {
                    continue;
                }
                let j = a.edge.left as usize;
                if j < self.start[2] {
                    continue;
                }
                self.pairs::<true>(seen, i, j, ARGUMENT);
            }
        } else {
            self.start[cost + 1] = self.terms.len();
        }
    }
}

#[derive(Clone, Copy)]
struct Step {
    op: Op,
    negative: bool,
    sibling: usize,
}
const START: Step = Step { op: One, negative: false, sibling: 0 };

// Many inverse paths hit the same nearly affine edge. Its representative
// never changes within an index, so share only the eligible map values.
#[derive(Clone, Copy)]
struct WeakLinks {
    key: u32,
    count: usize,
    deltas: [(Op, Stencil); 5],
}

impl WeakLinks {
    const EMPTY: Self = Self { key: 0, count: 0, deltas: [(One, [0.; 3]); 5] };

    fn update(&mut self, key: u32, v: Stencil) {
        self.key = key;
        self.count = 0;
        let a = [v[0], v[1]];
        for (map, [x, y]) in
            [(Exp, a.map(f64::exp)), (Decay, a.map(|x| (-x).exp())), (Log, a.map(|x| x.abs().ln())), (Sin, a.map(f64::sin)), (Cos, a.map(f64::cos))]
        {
            if (x - y).is_normal() && (x - y).abs() <= 1e-3 * diff(v).abs() {
                self.deltas[self.count] = (map, [x, y, map.value(v[2], 0.)]);
                self.count += 1;
            }
        }
    }
}

struct Search<'a> {
    x: &'a Mat,
    y: &'a [f64],
    book: Index,
    path: [Step; RADIUS],
    rows: [usize; 6],
    weak: Vec<WeakLinks>,
    memo: Vec<OnceCell<Option<f64>>>,
}

impl Search<'_> {
    // Reverse the join for shared arguments: index the few possible
    // outer steps, then stream u op f(u) from the interior of the graph.
    // Only the filter and the short probes occupy space, not another
    // full shell of activations.
    fn reuse(&mut self, y: Stencil) -> Option<Expr> {
        let mut probes = [(0u32, START, [0.; 3]); 256];
        let mut possible = [0u64; 64];
        for (j, m) in self.book.terms[..self.book.start[2]].iter().enumerate() {
            for op in BINARY {
                let z = from_fn(|i| match op {
                    Add => y[i] - m.values[i],
                    Sub => y[i] + m.values[i],
                    Mul => y[i] / m.values[i],
                    Div => y[i] * m.values[i],
                    Over => m.values[i] / y[i],
                    _ => unreachable!(),
                });
                if !diff(z).is_normal() {
                    continue;
                }
                let k = key(z);
                possible[(k >> 7) as usize & 63] |= 1u64 << ((k >> 1) & 63);
                let base = (k >> 1) as usize & 255;
                for i in [base, base ^ 1, base ^ 2, base ^ 3] {
                    if probes[i].0 == k {
                        break;
                    }
                    if probes[i].0 == 0 {
                        probes[i] = (k, Step { op, negative: false, sibling: j }, z);
                        break;
                    }
                }
            }
        }
        for t in &self.book.terms[self.book.start[3]..] {
            if !t.edge.op.additive() && !t.edge.op.product() {
                continue;
            }
            let v = t.values;
            for (map, u) in [
                (Exp, v.map(f64::exp)),
                (Decay, v.map(|x| (-x).exp())),
                (Log, v.map(|x| x.abs().ln())),
                (Cos, v.map(f64::cos)),
                (Sin, v.map(f64::sin)),
                (Root, v.map(|x| x.abs().sqrt())),
            ] {
                if !diff(u).is_normal() {
                    continue;
                }
                for (f, a) in arithmetic(v, u) {
                    let k = key(a);
                    if possible[(k >> 7) as usize & 63] & (1u64 << ((k >> 1) & 63)) == 0 {
                        continue;
                    }
                    let base = (k >> 1) as usize & 255;
                    for j in [base, base ^ 1, base ^ 2, base ^ 3] {
                        let (tag, s, z) = probes[j];
                        if tag == 0 {
                            break;
                        }
                        if k != tag {
                            continue;
                        }
                        self.path[0] = s;
                        if let Some(e) = self.reconstruct(1, t.edge, z, a, Some((map, f))) {
                            return Some(e);
                        }
                        break;
                    }
                }
            }
        }
        None
    }

    #[inline(never)]
    fn recover(&mut self, len: usize, key: u32, edge: Edge, residual: Stencil) -> Option<Expr> {
        let v = self.book.pair(edge);
        if let Some(e) = self.reconstruct(len, edge, residual, v, None) {
            return Some(e);
        }
        // A weak link can land in the same bucket as its own argument.
        // If the third point disproves affinity, test the small correction
        // directly, without allocating an extra shell of the graph.
        if !edge.op.additive() && !edge.op.product() {
            return None;
        }
        let gain = diff(residual) / diff(v);
        if !(1e-10..1e10).contains(&gain.abs()) || (residual[2] - residual[0] - gain * (v[2] - v[0])).abs() < 1e-12 * diff(residual).abs() {
            return None;
        }
        if self.weak.is_empty() {
            self.weak.resize(self.book.terms.len().next_power_of_two().min(CACHE), WeakLinks::EMPTY);
        }
        let i = (key >> 1) as usize & (self.weak.len() - 1);
        if self.weak[i].key != key {
            self.weak[i].update(key, v);
        }
        let w = &self.weak[i];
        for &(map, z) in &w.deltas[..w.count] {
            for f in [Add, Sub] {
                let a = from_fn(|i| f.value(v[i], z[i]));
                if let Some(e) = self.reconstruct(len, edge, residual, a, Some((map, f))) {
                    return Some(e);
                }
            }
        }
        None
    }

    #[inline(always)]
    fn reconstruct(&self, len: usize, edge: Edge, residual: Stencil, v: Stencil, correction: Option<(Op, Op)>) -> Option<Expr> {
        let ratio = diff(residual) / diff(v);
        if !(1e-12..=1e12).contains(&ratio.abs()) || len > 0 && self.path[len - 1].op.cancels(edge.op) {
            return None;
        }
        let gain = if (ratio - ratio.round()).abs() < 1e-10 * ratio.abs() { ratio.round() } else { ratio };
        let mut offset = residual[0] - gain * v[0];
        if (offset - offset.round()).abs() <= 1e-11 * offset.abs().max(residual[0].abs()) {
            offset = offset.round();
        }
        if (1..3).any(|i| (residual[i] - gain * v[i] - offset).abs() > 1e-11 * residual[i].abs().max((gain * v[i]).abs())) {
            return None;
        }
        self.replay(len, edge, residual, gain, offset, correction)
    }

    #[inline(never)]
    fn replay(&self, len: usize, edge: Edge, residual: Stencil, gain: f64, offset: f64, correction: Option<(Op, Op)>) -> Option<Expr> {
        let b = &self.book;
        let anchor = self.y[self.rows[0]];
        for &k in &self.rows[3..] {
            let x = self.x.row(k);
            // Most false joins fail on the first independent row. Share
            // its short subtrees, never values from a different row.
            let memo = if k == self.rows[3] { self.memo.as_slice() } else { &[] };
            let mut a = b.resolved(edge, x, memo)?;
            if let Some((map, f)) = correction {
                a = f.resolved(a, map.resolved(a, 0.)?)?;
            }
            let mut u = Add.resolved(gain * a, offset)?;
            for &step in self.path[..len].iter().rev() {
                u = step.op.resolved(u, b.term(step.sibling, x, memo)?)?;
                if step.negative {
                    u = -u;
                }
            }
            let t = self.y[k];
            // A fitted translation can lose relative precision at a zero.
            // Demand the full-panel relative tolerance there too.
            let tolerance = if k == self.rows[5] { 1e-11 * t.abs() } else { 5e-14 * t.abs().min(100. * (t - anchor).abs()) };
            if (t - u).abs() > tolerance {
                return None;
            }
        }
        let mut t = b.expr(edge);
        if let Some((map, f)) = correction {
            t = f.expr(t.clone(), map.expr(t, Expr::one()));
        }
        let mut law = constant(gain) * t;
        if offset != 0. {
            law = law + constant(offset);
        }
        for &step in self.path[..len].iter().rev() {
            law = step.op.expr(law, b.expr(b.terms[step.sibling].edge));
            if step.negative {
                law = -law;
            }
        }
        let pred = predict(&law, &Columns::new(self.x))?;
        // An extrapolated origin obtained by subtracting two much larger
        // numbers must predict the data to roundoff, not just locally.
        let limit = if offset.fract() == 0. {
            1e-22
        } else if residual.iter().all(|v| offset.abs() < 1e-4 * v.abs()) {
            1e-28
        } else {
            1e-25
        };
        if fvu(&pred, self.y)? > limit || !pred.iter().zip(self.y).all(|(&v, &t)| v == t || v.signum() == t.signum() && (v - t).abs() <= 1e-11 * t.abs()) {
            return None;
        }
        Some(law)
    }

    #[inline(always)]
    fn extend(&mut self, len: usize, next: usize, links: usize, step: Step, t: Stencil) -> Option<Expr> {
        if next == 0 {
            let key = key(t);
            let edge = self.book.lookup(key)?;
            self.path[len] = step;
            self.recover(len + 1, key, edge, t)
        } else {
            self.path[len] = step;
            self.visit(len + 1, next, t, step.op, links)
        }
    }

    // Normalize adjacent arithmetic operations into a single sibling.
    // Real inverse branches only propose charts; the original function
    // must still work on the entire panel, across turns and sign changes.
    fn visit(&mut self, len: usize, remaining: usize, r: Stencil, prev: Op, links: usize) -> Option<Expr> {
        let neg = r[0].is_sign_negative();
        // Charge an additional step for every branch already inverted.
        if len + remaining + links <= RADIUS {
            let a = r.map(f64::abs);
            for (op, negative) in [(Square, neg), (Root, neg), (Exp, neg), (Log, false), (Log, true), (Sin, false), (Cos, false), (Tan, false)] {
                if prev.cancels(op) {
                    continue;
                }
                let t = match op {
                    Square => a.map(f64::sqrt),
                    Root => a.map(|x| x * x),
                    Exp => a.map(f64::ln),
                    Log if !negative => r.map(f64::exp),
                    Log => r.map(|x| (-x).exp()),
                    Sin | Cos if a[0] > 1. || a[1] > 1. => continue,
                    Sin => r.map(f64::asin),
                    Cos => r.map(f64::acos),
                    Tan => r.map(f64::atan),
                    _ => unreachable!(),
                };
                if !diff(t).is_normal() {
                    continue;
                }
                let step = Step { op, negative, sibling: 0 };
                if let Some(law) = self.extend(len, remaining - 1, links + 1, step, t) {
                    return Some(law);
                }
            }
        }
        for cost in 0..remaining {
            let next = remaining - 1 - cost;
            for j in self.book.start[cost]..self.book.start[cost + 1] {
                let v = self.book.terms[j].values;
                let step = |op| Step { op, negative: false, sibling: j };
                // If the sibling swamps the change in the response,
                // the lookup would only rediscover that sibling.
                if !prev.additive()
                    && (j != 0 || next != 0)
                    && diff(v).abs() <= 1e6 * diff(r).abs()
                    && (1e-11 * r[0].abs()..=1e5 * r[0].abs()).contains(&v[0].abs())
                    && let Some(law) = self
                        .extend(len, next, links, step(Add), from_fn(|i| r[i] - v[i]))
                        .or_else(|| self.extend(len, next, links, step(Sub), from_fn(|i| r[i] + v[i])))
                {
                    return Some(law);
                }
                if !prev.product() {
                    if j != 0
                        && let Some(law) = self
                            .extend(len, next, links, step(Mul), from_fn(|i| r[i] / v[i]))
                            .or_else(|| self.extend(len, next, links, step(Div), from_fn(|i| r[i] * v[i])))
                    {
                        return Some(law);
                    }
                    if let Some(law) = self.extend(len, next, links, step(Over), from_fn(|i| v[i] / r[i])) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

// Screen for smoothness by comparing two local slopes without division.
fn axis(x: &Mat, y: &[f64], order: &mut [usize]) -> Option<usize> {
    let mut best = None;
    let mut score = order.len() / 3;
    for j in 0..x.cols() {
        order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
        let mut count = 0;
        for w in order.windows(3) {
            let a = y[w[1]] - y[w[0]];
            let b = y[w[2]] - y[w[1]];
            let left = a * (x[(w[2], j)] - x[(w[1], j)]);
            let right = b * (x[(w[1], j)] - x[(w[0], j)]);
            if (left - right).abs() < 0.2 * (left.abs() + right.abs()) {
                count += 1;
            }
        }
        if count > score {
            score = count;
            best = Some(j);
        }
    }
    best
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=12).contains(&x.cols()) || y.len() < 48 || x.rows() != y.len() {
        return None;
    }
    let mut order: Vec<_> = (0..y.len()).collect();
    let active = if x.cols() == 1 {
        order.sort_unstable_by(|&a, &b| x[(a, 0)].total_cmp(&x[(b, 0)]));
        Some(0)
    } else {
        axis(x, y, &mut order)
    };
    if let Some(j) = active {
        if j + 1 != x.cols() {
            order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
        }
        order.dedup_by_key(|i| x[(*i, j)].to_bits());
    } else {
        order.sort_unstable_by(|&a, &b| y[a].total_cmp(&y[b]));
    }
    if order.len() < 32 {
        return None;
    }
    let [a, b, left, right, center] = [4, 12, 1, 15, 8].map(|i| order[order.len() * i / 16]);
    let weakest = order.iter().copied().filter(|&i| y[i] != 0.).min_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()))?;
    let rows = [a, b, center, left, right, weakest];
    let anchors = |j| (j, [x[(a, j)], x[(b, j)], x[(center, j)]]);
    let target = [y[a], y[b], y[center]];
    let solve = |book: Index, radius| {
        let memo = vec![OnceCell::new(); book.terms.len().min(CACHE)];
        let mut search = Search { x, y, book, path: [START; RADIUS], rows, weak: Vec::new(), memo };
        // The last shell never replaces an existing key. A direct hit
        // on an interior node can therefore finish before building it.
        let key = key(target);
        let direct = search.book.lookup(key);
        if let Some(edge) = direct
            && let Some(law) = search.recover(0, key, edge, target)
        {
            return Some(law);
        }
        search.book.level::<true>(&mut [], radius);
        if direct.is_none()
            && let Some(edge) = search.book.lookup(key)
            && let Some(law) = search.recover(0, key, edge, target)
        {
            return Some(law);
        }
        (1..=radius).find_map(|cost| search.visit(0, cost, target, One, 0)).or_else(|| if radius == RADIUS { search.reuse(target) } else { None })
    };
    if let Some(j) = active {
        let only = [anchors(j)];
        if let Some(law) = solve(Index::new::<3>(&only), 3).or_else(|| solve(Index::new::<RADIUS>(&only), RADIUS)) {
            return Some(law);
        }
    }
    if !(2..=4).contains(&x.cols()) {
        return None;
    }
    let axes: Vec<_> = (0..x.cols()).map(anchors).collect();
    solve(Index::new::<4>(&axes), 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;

    #[test]
    fn reuse_preserves_the_sign_of_a_shared_activation() {
        let x = Mat::from_fn(160, 2, |i, j| if j == 0 { 3. + (i * 53 % 161) as f64 / 40. } else { (i * 17 % 160) as f64 });
        let f = |v: f64| {
            let u = v - v.ln().sin().cos();
            1.31 * v.sqrt() * u * u.exp()
        };
        let y = x.col_iter(0).map(f).collect::<Vec<_>>();
        let e = propose(&x, &y).unwrap();
        for t in [0.21, 0.64, 1.8, 8.5] {
            assert!((e.eval_at(&[t, 71.]) - f(t)).abs() <= 1e-10 * f(t).abs(), "{e}");
        }
    }

    #[test]
    fn translated_internal_edge_survives_a_range_change() {
        let data = |start: f64| {
            let mut x = Mat::zeros(96, 4);
            let mut y = Vec::new();
            for i in 0..96 {
                let u = start + (i * 37 % 96) as f64 / 192.;
                x[(i, 0)] = (i as f64).sin();
                x[(i, 1)] = i as f64;
                x[(i, 2)] = u;
                x[(i, 3)] = (i * i % 101) as f64;
                y.push((0.371 + u.sin() * u.sqrt()).exp() / (1. + u * u));
            }
            (x, y)
        };
        let (x, y) = data(0.25);
        let law = propose(&x, &y).unwrap();
        let (far, truth) = data(2.8);
        assert!(fvu(&values(&law, &far), &truth).unwrap() < 1e-24, "{law}");
    }

    #[test]
    fn a_reversed_tiny_reading_vetoes_an_otherwise_exact_fit() {
        let mut x = Mat::zeros(96, 1);
        for i in 0..96 {
            x[(i, 0)] = i as f64 / 96. + 1e-18;
        }
        let mut y: Vec<_> = x.col_iter(0).map(f64::sin).collect();
        y[0] = -y[0];
        if let Some(law) = propose(&x, &y) {
            panic!("accepted {law} despite the reversed sign");
        }
    }
}
