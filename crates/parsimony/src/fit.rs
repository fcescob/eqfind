use crate::law::{Fun, Sum, Term, power};
use crate::{cost, elementary};

pub(crate) const PARAMS: usize = 24;

#[derive(Clone)]
pub(crate) struct Data {
    pub cols: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub weight: Vec<f64>,
    pub floor: f64,
    pub mean: f64,
    pub spread: f64,
}

impl Data {
    pub fn new(cols: Vec<Vec<f64>>, y: Vec<f64>, weight: Vec<f64>) -> Data {
        let n = y.len() as f64;
        let size = y.iter().zip(&weight).fold(0_f64, |m, (y, w)| m.max((y * w).abs()));
        let mean = y.iter().zip(&weight).map(|(y, w)| w * w * y).sum::<f64>() / dot(&weight, &weight);
        let spread = (y.iter().zip(&weight).map(|(y, w)| (w * (y - mean)).powi(2)).sum::<f64>() / n).sqrt();
        Data { floor: n * (1e-13 * size).powi(2), mean, spread, cols, y, weight }
    }

    pub fn rows(&self) -> usize {
        self.y.len()
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Cached,
    Var(usize),
    Sum { start: usize, len: usize, offset: usize },
    Prod { start: usize, len: usize },
    Fun(Fun, usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Coefficient,
    Offset,
    Power,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Form {
    Plain,
    Root,
    Square,
    Exponential,
    Logarithm(usize),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Slot {
    pub form: Form,
    pub kind: Kind,
    pub free: bool,
    pub charged: f64,
    pub saving: f64,
    pub start: f64,
    pub end: usize,
    pub outer: bool,
}

pub(crate) struct Code {
    ops: Vec<Op>,
    args: Vec<(usize, usize)>,
    pub consts: Vec<f64>,
    pub slots: Vec<Slot>,
    pub cost: f64,
    live: Vec<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Open,
    Monic,
    Exponent,
}

fn form(t: &Term) -> Form {
    match t {
        Term::Fun(Fun::Exp, _) => Form::Exponential,
        Term::Prod(factors) => {
            if factors.iter().any(|(b, _)| matches!(b, Term::Fun(Fun::Exp, _))) {
                Form::Exponential
            } else if factors.iter().any(|(_, p)| (2. * p).fract() == 0. && p.fract() != 0.) {
                Form::Root
            } else if factors.iter().any(|(b, p)| p.abs() == 2. && matches!(b, Term::Sum(_))) {
                Form::Square
            } else {
                Form::Plain
            }
        }
        _ => Form::Plain,
    }
}

struct Compiler {
    code: Code,
    d: usize,
    powers: bool,
}

impl Compiler {
    fn slot(&mut self, value: f64, kind: Kind, free: bool, charged: f64, saving: f64) -> usize {
        self.code.consts.push(value);
        let id = self.code.consts.len() - 1;
        self.code.slots.push(Slot { form: Form::Plain, kind, free, charged, saving, start: value, end: id + 1, outer: false });
        id
    }

    fn node(&mut self, op: Op) -> usize {
        self.code.ops.push(op);
        self.code.ops.len() - 1
    }

    fn sum(&mut self, s: &Sum, place: Place, root: bool) -> usize {
        let mut parts = Vec::with_capacity(s.terms.len());
        let mut logarithm = Form::Plain;
        for (k, (c, t)) in s.terms.iter().enumerate() {
            let free = !(place == Place::Monic && k == 0);
            let id = self.slot(*c, Kind::Coefficient, free, 0., t.cost(self.d) + cost::PLUS);
            parts.push((self.term(t, Place::Open), id));
            self.code.slots[id].end = self.code.slots.len();
            self.code.slots[id].form = form(t);
            self.code.slots[id].outer = root;
            if matches!(t, Term::Fun(Fun::Log, _)) {
                logarithm = Form::Logarithm(id);
            }
        }
        let free = root || (s.offset != 0. && place != Place::Exponent);
        let offset = self.slot(s.offset, Kind::Offset, free, 0., 0.);
        self.code.slots[offset].form = logarithm;
        self.code.slots[offset].outer = root;
        let start = self.code.args.len();
        self.code.args.append(&mut parts);
        self.node(Op::Sum { start, len: s.terms.len(), offset })
    }

    fn term(&mut self, t: &Term, place: Place) -> usize {
        match t {
            Term::Var(i) => self.node(Op::Var(*i)),
            Term::Sum(s) => self.sum(s, place, false),
            Term::Prod(factors) => {
                let mut parts = Vec::with_capacity(factors.len());
                for (b, p) in factors {
                    let charged = cost::power(*p);
                    let id = self.slot(*p, Kind::Power, self.powers && p.fract() != 0., charged, b.cost(self.d) + cost::TIMES);
                    parts.push((self.term(b, Place::Monic), id));
                    self.code.slots[id].end = self.code.slots.len();
                }
                let start = self.code.args.len();
                self.code.args.append(&mut parts);
                self.node(Op::Prod { start, len: factors.len() })
            }
            Term::Fun(f, a) => {
                let place = match f {
                    Fun::Exp => Place::Exponent,
                    Fun::Log | Fun::Abs => Place::Monic,
                    _ => Place::Open,
                };
                let a = self.term(a, place);
                self.node(Op::Fun(*f, a))
            }
        }
    }
}

impl Code {
    pub fn new(law: &Sum, d: usize, powers: bool) -> Code {
        let code = Code { ops: Vec::new(), args: Vec::new(), consts: Vec::new(), slots: Vec::new(), cost: law.cost(d), live: Vec::new() };
        let mut compiler = Compiler { code, d, powers };
        compiler.sum(law, Place::Open, true);
        compiler.code.mark();
        compiler.code
    }

    pub fn nodes(&self) -> usize {
        self.ops.len()
    }

    // Rounding only fixes more slots. Subtrees fixed in the initial fit
    // can keep their values in the same Work through every trial refit.
    pub fn cache_fixed(&mut self) {
        for (op, &live) in self.ops.iter_mut().zip(&self.live) {
            if !live {
                *op = Op::Cached;
            }
        }
    }

    pub fn mark(&mut self) {
        self.live.clear();
        for op in &self.ops {
            let live = match *op {
                Op::Cached | Op::Var(_) => false,
                Op::Sum { start, len, offset } => {
                    self.slots[offset].free || self.args[start..start + len].iter().any(|&(j, c)| self.live[j] || self.slots[c].free)
                }
                Op::Prod { start, len } => self.args[start..start + len].iter().any(|&(j, c)| self.live[j] || self.slots[c].free),
                Op::Fun(_, j) => self.live[j],
            };
            self.live.push(live);
        }
    }

    fn linear(&self) -> bool {
        let Some(Op::Sum { start, len, .. }) = self.ops.last() else { return false };
        self.args[*start..start + len].iter().all(|&(j, _)| !self.live[j])
    }

    pub fn phases(&self) -> i64 {
        let inner = self.slots.iter().zip(&self.consts).filter(|(s, _)| s.kind == Kind::Offset && !s.outer);
        inner.fold(0, |h, (_, v)| h.wrapping_mul(1_000_003).wrapping_add((v * 10.).round() as i64))
    }

    fn free(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.slots.len()).filter(|&i| self.slots[i].free)
    }

    pub fn read(&self, law: &Sum) -> Sum {
        let mut at = 0;
        self.read_sum(law, &mut at)
    }

    fn read_sum(&self, s: &Sum, at: &mut usize) -> Sum {
        let mut out = Sum::default();
        for (_, t) in &s.terms {
            let c = self.consts[*at];
            *at += 1;
            let t = self.read_term(t, at);
            if c != 0. {
                out.terms.push((c, t));
            }
        }
        out.offset = self.consts[*at];
        *at += 1;
        out
    }

    fn read_term(&self, t: &Term, at: &mut usize) -> Term {
        match t {
            Term::Var(i) => Term::Var(*i),
            Term::Sum(s) => Term::Sum(self.read_sum(s, at)),
            Term::Prod(factors) => Term::Prod(
                factors
                    .iter()
                    .map(|(b, _)| {
                        let p = self.consts[*at];
                        *at += 1;
                        (self.read_term(b, at), p)
                    })
                    .collect(),
            ),
            Term::Fun(f, a) => Term::Fun(*f, Box::new(self.read_term(a, at))),
        }
    }

    pub fn forward(&self, cols: &[Vec<f64>], n: usize, all: bool, work: &mut Work) -> bool {
        self.evaluate(cols, n, all, work);
        self.prediction(n, work).iter().all(|v| v.is_finite())
    }

    fn evaluate(&self, cols: &[Vec<f64>], n: usize, all: bool, work: &mut Work) {
        if all {
            // Trial refits can freeze different bases for free exponents.
            work.powers.bases.clear();
            work.powers.logs.clear();
            work.vals.resize((self.ops.len() * n).max(work.vals.len()), 0.);
            work.adj.resize((self.ops.len() * n).max(work.adj.len()), 0.);
        }
        for (i, op) in self.ops.iter().enumerate() {
            if !(all || self.live[i]) {
                continue;
            }
            let (done, rest) = work.vals.split_at_mut(i * n);
            let out = &mut rest[..n];
            let node = |j: usize| &done[j * n..(j + 1) * n];
            match *op {
                Op::Cached => {}
                Op::Var(j) => out.copy_from_slice(&cols[j][..n]),
                Op::Sum { start, len, offset } => {
                    let offset = self.consts[offset];
                    let Some((&(j, c), rest)) = self.args[start..start + len].split_first() else {
                        out.fill(offset);
                        continue;
                    };
                    let c = self.consts[c];
                    for (o, v) in out.iter_mut().zip(node(j)) {
                        *o = offset + c * v;
                    }
                    for &(j, c) in rest {
                        let c = self.consts[c];
                        for (o, v) in out.iter_mut().zip(node(j)) {
                            *o += c * v;
                        }
                    }
                }
                Op::Prod { start, len } => {
                    let args = &self.args[start..start + len];
                    let fixed = |j: usize, p: usize| (!self.live[j] && self.slots[p].free).then_some(j);
                    let (j, p) = args[0];
                    raise(node(j), self.consts[p], &mut work.powers, || fixed(j, p), |r, v| out[r] = v);
                    for &(j, p) in &args[1..] {
                        raise(node(j), self.consts[p], &mut work.powers, || fixed(j, p), |r, v| out[r] *= v);
                    }
                }
                Op::Fun(f @ (Fun::Cos | Fun::Sin), j) => {
                    // Each child has one parent. Park the companion wave in
                    // its adjoint until the reverse pass scales it in place.
                    let companion = &mut work.adj[j * n..(j + 1) * n];
                    if f == Fun::Cos {
                        elementary::waves(node(j), companion, out);
                    } else {
                        elementary::waves(node(j), out, companion);
                    }
                }
                Op::Fun(f, j) => {
                    out.copy_from_slice(node(j));
                    f.apply_all(out);
                }
            }
        }
    }

    pub fn backward(&self, weight: &[f64], all: bool, work: &mut Work) {
        let (n, last) = (weight.len(), self.ops.len() - 1);
        work.adj[last * n..(last + 1) * n].copy_from_slice(weight);
        for i in (0..self.ops.len()).rev() {
            if !(all || self.live[i]) {
                continue;
            }
            let (below, rest) = work.adj.split_at_mut(i * n);
            let up = &rest[..n];
            let vals = |j: usize| &work.vals[j * n..(j + 1) * n];
            match self.ops[i] {
                Op::Cached | Op::Var(_) => {}
                Op::Sum { start, len, .. } => {
                    for &(j, c) in &self.args[start..start + len] {
                        if !(all || self.live[j]) {
                            continue;
                        }
                        let c = self.consts[c];
                        for (a, u) in below[j * n..(j + 1) * n].iter_mut().zip(up) {
                            *a = c * u;
                        }
                    }
                }
                Op::Prod { start, len } => {
                    let args = &self.args[start..start + len];
                    let total = vals(i);
                    for (k, &(j, p)) in args.iter().enumerate() {
                        if !(all || self.live[j]) {
                            continue;
                        }
                        let p = self.consts[p];
                        let base = vals(j);
                        let mut zero = false;
                        for (((a, u), t), b) in below[j * n..(j + 1) * n].iter_mut().zip(up).zip(total).zip(base) {
                            zero |= b.abs() < 1e-150;
                            *a = u * p * t / b;
                        }
                        if zero {
                            for r in 0..n {
                                let others: f64 =
                                    args.iter().enumerate().filter(|(m, _)| *m != k).map(|(_, &(m, q))| power(vals(m)[r], self.consts[q])).product();
                                below[j * n + r] = up[r] * others * if p == 1. { 1. } else { p * power(base[r], p - 1.) };
                            }
                        }
                    }
                }
                Op::Fun(f, j) => {
                    let (value, arg) = (vals(i), vals(j));
                    let down = &mut below[j * n..(j + 1) * n];
                    match f {
                        Fun::Sin | Fun::Cos => {
                            let sign = if f == Fun::Sin { 1. } else { -1. };
                            down.iter_mut().zip(up).for_each(|(a, u)| *a *= sign * u);
                        }
                        _ => down.iter_mut().zip(up).zip(value).zip(arg).for_each(|(((a, u), v), x)| *a = u * f.slope(*x, *v)),
                    }
                }
            }
        }
    }

    fn jacobian(&self, n: usize, vals: &[f64], adj: &[f64], powers: &Powers, ids: &mut Vec<usize>, jac: &mut Vec<f64>) {
        ids.clear();
        jac.clear();
        for (i, op) in self.ops.iter().enumerate() {
            if !self.live[i] {
                continue;
            }
            let up = &adj[i * n..(i + 1) * n];
            let vals = |j: usize| &vals[j * n..(j + 1) * n];
            match *op {
                Op::Sum { start, len, offset } => {
                    for &(j, c) in &self.args[start..start + len] {
                        if self.slots[c].free {
                            ids.push(c);
                            jac.extend(up.iter().zip(vals(j)).map(|(a, v)| a * v));
                        }
                    }
                    if self.slots[offset].free {
                        ids.push(offset);
                        jac.extend_from_slice(up);
                    }
                }
                Op::Prod { start, len } => {
                    let total = vals(i);
                    for &(j, p) in &self.args[start..start + len] {
                        if self.slots[p].free {
                            ids.push(p);
                            if let Some(range) = powers.column(j, n) {
                                jac.extend(powers.logs[range].iter().zip(up).zip(total).map(|((l, a), t)| l * (a * t)));
                            } else {
                                let start = jac.len();
                                jac.extend(vals(j).iter().map(|b| b.abs()));
                                elementary::ln(&mut jac[start..]);
                                jac[start..].iter_mut().zip(up).zip(total).for_each(|((l, a), t)| *l *= a * t);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn columns(&self, n: usize, work: &Work) -> Vec<(usize, Vec<f64>)> {
        let (mut ids, mut jac) = (Vec::new(), Vec::new());
        self.jacobian(n, &work.vals, &work.adj, &work.powers, &mut ids, &mut jac);
        ids.into_iter().zip(jac.chunks_exact(n).map(<[f64]>::to_vec)).collect()
    }

    pub fn prediction<'w>(&self, n: usize, work: &'w Work) -> &'w [f64] {
        &work.vals[(self.ops.len() - 1) * n..self.ops.len() * n]
    }

    pub fn value<'w>(&self, i: usize, n: usize, work: &'w Work) -> (&'w [f64], &'w [f64]) {
        (&work.vals[i * n..(i + 1) * n], &work.adj[i * n..(i + 1) * n])
    }
}

#[derive(Default)]
struct Powers {
    values: Vec<f64>,
    bases: Vec<usize>,
    logs: Vec<f64>,
}

impl Powers {
    fn column(&self, j: usize, n: usize) -> Option<std::ops::Range<usize>> {
        let at = self.bases.iter().position(|&i| i == j)?;
        Some(at * n..(at + 1) * n)
    }

    fn compute(&mut self, base: &[f64], p: f64, fixed: Option<usize>) -> &[f64] {
        self.values.clear();
        if let Some(range) = fixed.and_then(|j| self.column(j, base.len())) {
            self.values.extend(self.logs[range].iter().map(|v| v * p));
        } else {
            self.values.extend_from_slice(base);
            elementary::ln(&mut self.values);
            // Only positive bases share ln(base) with the exponent derivative ln(abs(base)).
            if let Some(j) = fixed
                && base.iter().fold(true, |all, &x| all & (x > 0.))
            {
                self.bases.push(j);
                self.logs.extend_from_slice(&self.values);
            }
            self.values.iter_mut().for_each(|v| *v *= p);
        }
        elementary::exp(&mut self.values);
        &self.values
    }
}

#[inline]
fn raise(base: &[f64], p: f64, powers: &mut Powers, fixed: impl FnOnce() -> Option<usize>, mut put: impl FnMut(usize, f64)) {
    macro_rules! each {
        (|$x:ident| $e:expr) => {
            for (r, &$x) in base.iter().enumerate() {
                put(r, $e);
            }
        };
    }
    if p == 1. {
        each!(|x| x);
    } else if p == -1. {
        each!(|x| 1. / x);
    } else if p == 2. {
        each!(|x| x * x);
    } else if p == 0.5 {
        each!(|x| x.sqrt());
    } else if p == -0.5 {
        each!(|x| 1. / x.sqrt());
    } else if p == -2. {
        each!(|x| 1. / (x * x));
    } else if p == 1.5 {
        each!(|x| x * x.sqrt());
    } else if p.fract() == 0. {
        each!(|x| x.powi(p as i32));
    } else if (4. * p).fract() == 0. {
        each!(|x| power(x, p));
    } else {
        powers.compute(base, p, fixed()).iter().enumerate().for_each(|(r, &v)| put(r, v));
    }
}

#[derive(Default)]
pub(crate) struct Work {
    vals: Vec<f64>,
    adj: Vec<f64>,
    powers: Powers,
    before: Vec<f64>,
    damped: Square,
    jac: Vec<f64>,
}

#[derive(Clone, Default)]
pub(crate) struct Square {
    p: usize,
    v: Vec<f64>,
}

impl Square {
    pub fn zeros(p: usize) -> Square {
        Square { p, v: vec![0.; p * p] }
    }
}

impl std::ops::Index<usize> for Square {
    type Output = [f64];

    fn index(&self, i: usize) -> &[f64] {
        &self.v[i * self.p..(i + 1) * self.p]
    }
}

impl std::ops::IndexMut<usize> for Square {
    fn index_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.v[i * self.p..(i + 1) * self.p]
    }
}

pub(crate) struct Fitted {
    pub rss: f64,
    pub ids: Vec<usize>,
    pub hessian: Square,
}

pub(crate) fn factor(mut l: Square) -> Option<Square> {
    factor_in_place(&mut l)?;
    Some(l)
}

fn factor_in_place(l: &mut Square) -> Option<()> {
    for i in 0..l.p {
        let (above, own) = l.v.split_at_mut(i * l.p);
        let own = &mut own[..=i];
        for j in 0..=i {
            let row = if j < i { &above[j * l.p..=j * l.p + j] } else { &*own };
            let known: f64 = own[..j].iter().zip(row).map(|(a, b)| a * b).sum();
            let left = own[j] - known;
            own[j] = if j < i {
                left / row[j]
            } else if left > 0. {
                left.sqrt()
            } else {
                return None;
            };
        }
    }
    Some(())
}

pub(crate) fn solve(l: &Square, b: &mut [f64]) {
    for i in 0..l.p {
        let (row, (done, rest)) = (&l[i], b.split_at_mut(i));
        let known: f64 = row.iter().zip(&*done).map(|(l, b)| l * b).sum();
        rest[0] = (rest[0] - known) / row[i];
    }
    for i in (0..l.p).rev() {
        let (row, (open, rest)) = (&l[i], b.split_at_mut(i));
        rest[0] /= row[i];
        open.iter_mut().zip(row).for_each(|(b, l)| *b -= l * rest[0]);
    }
}

const LANES: usize = 8;

pub(crate) fn dot<T: Copy + Default + std::ops::Add<Output = T> + std::ops::Mul<Output = T>>(a: &[T], b: &[T]) -> T {
    let mut lanes = [T::default(); LANES];
    let (x, xs) = a.as_chunks::<LANES>();
    let (y, ys) = b.as_chunks::<LANES>();
    for (x, y) in x.iter().zip(y) {
        for i in 0..LANES {
            lanes[i] = lanes[i] + x[i] * y[i];
        }
    }
    let rest = xs.iter().zip(ys).fold(T::default(), |sum, (&x, &y)| sum + x * y);
    lanes.into_iter().fold(rest, |sum, lane| sum + lane)
}

pub(crate) fn loss(code: &Code, data: &Data, work: &mut Work) -> Option<f64> {
    residual(code, data, true, work)
}

fn residual(code: &Code, data: &Data, all: bool, work: &mut Work) -> Option<f64> {
    let n = data.rows();
    // A nonfinite prediction also makes the weighted residual nonfinite.
    code.evaluate(&data.cols, n, all, work);
    let (p, ps) = code.prediction(n, work).as_chunks::<LANES>();
    let (y, ys) = data.y.as_chunks::<LANES>();
    let (w, ws) = data.weight.as_chunks::<LANES>();
    let mut lanes = [0.; LANES];
    for ((p, y), w) in p.iter().zip(y).zip(w) {
        for i in 0..LANES {
            let r = w[i] * (y[i] - p[i]);
            lanes[i] += r * r;
        }
    }
    let rest: f64 = ps.iter().zip(ys).zip(ws).map(|((p, y), w)| (w * (y - p)).powi(2)).sum();
    let rss = lanes.iter().sum::<f64>() + rest;
    rss.is_finite().then_some(rss)
}

pub(crate) fn fit(code: &mut Code, data: &Data, work: &mut Work, steps: usize, tolerance: f64, hopeless: impl Fn(f64) -> bool) -> Option<Fitted> {
    let n = data.rows();
    let p = code.free().count();
    if p == 0 || p > PARAMS || p >= n {
        return None;
    }
    let mut rss = loss(code, data, work)?;
    let mut damping = 0.;
    let mut out = Fitted { rss, ids: Vec::with_capacity(p), hessian: Square::zeros(p) };
    let gradient = &mut [0.; PARAMS][..p];
    let delta = &mut [0.; PARAMS][..p];
    let linear = code.linear();
    for step in 0..=steps {
        code.backward(&data.weight, false, work);
        code.jacobian(n, &work.vals, &work.adj, &work.powers, &mut out.ids, &mut work.jac);
        let last = (code.nodes() - 1) * n;
        for ((a, p), y) in work.adj[last..last + n].iter_mut().zip(&work.vals[last..last + n]).zip(&data.y) {
            *a *= y - p;
        }
        for (i, a) in work.jac.chunks_exact(n).enumerate() {
            gradient[i] = dot(a, &work.adj[last..last + n]);
            for (j, b) in work.jac.chunks_exact(n).take(i + 1).enumerate() {
                let v = dot(a, b);
                out.hessian[i][j] = v;
                out.hessian[j][i] = v;
            }
        }
        out.rss = rss;
        if step == steps || rss <= data.floor || !gradient.iter().all(|g| g.is_finite()) {
            break;
        }
        work.before.clone_from(&code.consts);
        let mut gain = 0.;
        for _ in 0..7 {
            let damped = &mut work.damped;
            damped.p = p;
            damped.v.clone_from(&out.hessian.v);
            for i in 0..p {
                damped[i][i] += (damping + 1e-12) * out.hessian[i][i] + 1e-300;
            }
            if factor_in_place(damped).is_some() {
                delta.copy_from_slice(gradient);
                solve(damped, delta);
                for (&id, d) in out.ids.iter().zip(delta.iter()) {
                    code.consts[id] = work.before[id] + d;
                }
                if let Some(next) = residual(code, data, false, work)
                    && next < rss
                {
                    gain = 1. - next / rss;
                    rss = next;
                    damping = if damping < 1e-4 { 0. } else { damping * 0.1 };
                    break;
                }
                code.consts.copy_from_slice(&work.before);
            }
            damping = if damping == 0. { 1e-2 } else { damping * 10. };
        }
        if gain <= tolerance || linear {
            out.rss = rss;
            break;
        }
        if step >= 1 && gain < 0.3 && hopeless(rss * 0.7) {
            return None;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Data {
        let cols: Vec<Vec<f64>> = (0..2).map(|j| (0..40).map(|i| 0.4 + ((i * (7 + 12 * j)) % 41) as f64 / 30.).collect()).collect();
        Data { y: vec![0.; 40], weight: vec![1.; 40], cols, floor: 0., mean: 0., spread: 1. }
    }

    fn law(a: f64, b: f64, c: f64, k: f64, e: f64) -> Sum {
        let root = Term::Prod(vec![(Term::Sum(Sum { terms: vec![(1., Term::Var(0))], offset: b }), 0.5), (Term::Var(1), 1.)]);
        let arg = Term::Sum(Sum { terms: vec![(k, Term::Prod(vec![(Term::Var(0), 1.), (Term::Var(1), 1.)]))], offset: 0. });
        Sum { terms: vec![(a, root), (c, Term::Fun(Fun::Exp, Box::new(arg)))], offset: e }
    }

    #[test]
    fn all_constants_are_recovered_together() {
        let mut data = table();
        let truth = Code::new(&law(1.5, 0.7, -2., -0.5, 0.3), 2, false);
        let mut work = Work::default();
        assert!(truth.forward(&data.cols, 40, true, &mut work));
        data.y = truth.prediction(40, &work).to_vec();
        let mut code = Code::new(&law(1., 0.4, -1., -1., 0.1), 2, false);
        let fitted = fit(&mut code, &data, &mut work, 40, 1e-14, |_| false).unwrap();
        assert!(fitted.rss < 1e-20, "{}", fitted.rss);
        assert_eq!(code.free().count(), 5);
        for (a, b) in code.consts.iter().zip(&truth.consts) {
            assert!((a - b).abs() < 1e-7, "{a} {b}");
        }
    }

    #[test]
    fn the_adjoint_matches_a_finite_difference() {
        let data = table();
        let mut work = Work::default();
        let mut code = Code::new(&law(1.5, 0.7, -2., -0.5, 0.3), 2, true);
        let n = 40;
        assert_eq!(code.free().count(), 6);
        assert!(code.forward(&data.cols, n, true, &mut work));
        code.backward(&data.weight, true, &mut work);
        for (id, column) in code.columns(n, &work) {
            let old = code.consts[id];
            let mut at = |v: f64| {
                code.consts[id] = v;
                assert!(code.forward(&data.cols, n, true, &mut work));
                code.prediction(n, &work).to_vec()
            };
            let (up, down) = (at(old + 1e-6), at(old - 1e-6));
            at(old);
            for r in 0..n {
                assert!((column[r] - (up[r] - down[r]) / 2e-6).abs() < 1e-6, "constant {id} row {r}");
            }
        }
    }
}
