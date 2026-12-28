use std::f64::consts::TAU;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::lstsq;
use eqfind_core::{Columns, Expr, Mat};

fn wrap(x: f64) -> f64 {
    x - x.round_ties_even()
}

const QUADRATURES: [f64; 4] = [0., 0.25, 0.5, -0.25];

#[derive(Clone, Copy)]
enum Atom {
    Zero,
    One,
    Axis(usize),
    Product(usize, usize),
    Ratio(usize, usize),
    Power(usize, i32),
    Exp(usize, i32),
    Log(usize),
}

impl Atom {
    fn value(self, x: &[f64]) -> f64 {
        match self {
            Self::Zero => 0.,
            Self::One => 1.,
            Self::Axis(i) => x[i],
            Self::Product(i, j) => x[i] * x[j],
            Self::Ratio(i, j) => x[i] / x[j],
            Self::Power(i, p) => x[i].powi(p),
            Self::Exp(i, p) => (f64::from(p) * x[i]).exp(),
            Self::Log(i) => x[i].ln(),
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::Zero => Expr::zero(),
            Self::One => Expr::one(),
            Self::Axis(i) => x(i),
            Self::Product(i, j) => x(i) * x(j),
            Self::Ratio(i, j) => x(i) / x(j),
            Self::Power(i, p) => x(i).powi(p.into()),
            Self::Exp(i, p) => (i64::from(p) * &x(i)).exp(),
            Self::Log(i) => x(i).log(),
        }
    }
}

#[derive(Clone, Copy)]
enum Op {
    Add(i8),
    Multiply,
}

#[derive(Clone, Copy)]
struct Pair(Atom, Op, Atom);

impl Pair {
    fn value(self, x: &[f64]) -> f64 {
        let (a, b) = (self.0.value(x), self.2.value(x));
        match self.1 {
            Op::Add(sign) => a + f64::from(sign) * b,
            Op::Multiply => a * b,
        }
    }

    fn expr(self) -> Expr {
        match self.1 {
            Op::Add(sign) => self.0.expr() + i64::from(sign) * &self.2.expr(),
            Op::Multiply => self.0.expr() * self.2.expr(),
        }
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Sum(Pair, i64, Atom, Atom),
    Ratio(Atom, Pair, Atom),
    Pole(Pair, Atom, Pair, Pair, usize),
}

impl Phase {
    fn eval(self, x: &[f64], [v, s]: [f64; 2]) -> (f64, [f64; 2]) {
        match self {
            Self::Sum(pair, sign, c, w) => {
                let a = w.value(x);
                (pair.value(x) + sign as f64 * c.value(x) + v * a, [a, 0.])
            }
            Self::Ratio(n, pair, w) => {
                let a = w.value(x);
                let d = pair.value(x) + v * a;
                let h = n.value(x) / d;
                (h, [-h * a / d, 0.])
            }
            Self::Pole(offset, scale, a, b, t) => {
                let d = x[t] + s;
                let h = scale.value(x) * a.value(x) * b.value(x) / d;
                (offset.value(x) + v * h, [h, -v * h / d])
            }
        }
    }

    fn expr(self, [v, s]: [Expr; 2]) -> Expr {
        match self {
            Self::Sum(pair, sign, c, w) => pair.expr() + sign * &c.expr() + v * w.expr(),
            Self::Ratio(n, pair, w) => n.expr() / (pair.expr() + v * w.expr()),
            Self::Pole(offset, scale, a, b, t) => offset.expr() + v * scale.expr() * a.expr() * b.expr() / (Expr::sym(t) + s),
        }
    }
}

struct Panel<'a> {
    x: &'a Mat,
    z: &'a [f64],
    angle: Vec<f64>,
    rows: Vec<usize>,
}

impl Panel<'_> {
    fn finish(&self, phase: Phase, sine: bool, mut coeff: [f64; 2]) -> Option<Expr> {
        let mut sign = 0i64;
        for &i in self.rows.iter().take(6) {
            let h = phase.eval(self.x.row(i), coeff).0;
            let w = if sine { h.sin() } else { h.cos() };
            if sign == 0 {
                sign = if self.z[i] * w < 0. { -1 } else { 1 };
            }
            if !((self.z[i] - sign as f64 * w).abs() < 1e-3) {
                return None;
            }
        }
        let free = if matches!(phase, Phase::Pole(..)) { 2 } else { 1 };
        let mut jac = Mat::zeros(self.x.rows(), free);
        let mut err = vec![0.; self.x.rows()];
        for _ in 0..3 {
            for (i, e) in err.iter_mut().enumerate() {
                let (h, deriv) = phase.eval(self.x.row(i), coeff);
                let (s, c) = h.sin_cos();
                let (w, tangent) = if sine { (s, c) } else { (c, -s) };
                *e = sign as f64 * self.z[i] - w;
                if !(e.abs() < 0.1) {
                    return None;
                }
                for (d, a) in jac.row_mut(i).iter_mut().zip(deriv) {
                    *d = tangent * a;
                }
            }
            let fit = lstsq(&jac, &err, Some(1e-13)).ok()?;
            if fit.rank != free {
                return None;
            }
            for (a, delta) in coeff.iter_mut().zip(fit.x) {
                *a += delta;
            }
        }
        let cols = Columns::new(self.x);
        let replay = |numbers| {
            let h = phase.expr(numbers);
            let law = sign * &if sine { h.sin() } else { h.cos() };
            let pred = predict(&law, &cols)?;
            (pred.iter().zip(self.z).all(|(p, t)| (p - t).abs() <= 1e-10) && fvu(&pred, self.z)? <= 1e-22).then_some(law)
        };
        replay(coeff.map(constant)).or_else(|| replay(coeff.map(Expr::float)))
    }
}

const BINS: usize = 16384;
const FINE: usize = 1 << 18;
const EPS: f64 = 2e-8;

struct Entry {
    value: f64,
    a: u16,
    b: u16,
    op: Op,
    next: u16,
}

struct Index {
    head: [u16; BINS],
    occupied: [u32; FINE / 32],
    entries: Vec<Entry>,
}

impl Index {
    // Adding one puts the absolute wrapped phase on a uniform mantissa
    // grid over [0, 1/2]. Folding the endpoint onto zero only adds probes.
    fn slot(t: f64) -> (usize, u32) {
        let tick = ((1. + t).to_bits() >> (52 - (2 * FINE).ilog2())) as usize & (FINE - 1);
        (tick / 32, 1 << (tick % 32))
    }

    fn bin(t: f64) -> usize {
        (t * (2 * BINS - 1) as f64) as usize & (BINS - 1)
    }

    fn insert(&mut self, value: f64, a: usize, op: Op, b: usize) {
        let value = wrap(value);
        // The entire tolerance interval is narrower than one fine cell.
        // Mark both ends so even hits across a cell boundary reach lookup.
        for t in [value.abs() - EPS, value.abs() + EPS] {
            let (i, bit) = Self::slot(t);
            self.occupied[i] |= bit;
        }
        let bin = Self::bin(value.abs());
        let next = self.head[bin];
        self.head[bin] = self.entries.len() as u16;
        self.entries.push(Entry { value, a: a as u16, b: b as u16, op, next });
    }

    fn pairs(&mut self, values: &[f64], paired: usize) {
        self.head.fill(u16::MAX);
        self.occupied.fill(0);
        self.entries.clear();
        for (i, &v) in values.iter().enumerate().skip(1) {
            let end = if i < paired { i } else { 0 };
            for (j, &w) in values[..=end].iter().enumerate() {
                self.insert(v + w, i, Op::Add(1), j);
                if j != 0 && j != i {
                    self.insert(v - w, i, Op::Add(-1), j);
                }
            }
        }
    }

    fn lookup(&self, key: f64, mut visit: impl FnMut(&Entry, i64) -> Option<Expr>) -> Option<Expr> {
        let key = wrap(key);
        let (i, bit) = Self::slot(key.abs());
        if self.occupied[i] & bit == 0 {
            return None;
        }
        let mut bin = Self::bin(key.abs() - EPS);
        let last = Self::bin(key.abs() + EPS);
        loop {
            let mut k = self.head[bin];
            for _ in 0..16 {
                if k == u16::MAX {
                    break;
                }
                let e = &self.entries[k as usize];
                if (e.value.abs() - key.abs()).abs() <= EPS {
                    for sign in [1i64, -1] {
                        if wrap(key - sign as f64 * e.value).abs() <= EPS
                            && let Some(law) = visit(e, sign)
                        {
                            return Some(law);
                        }
                    }
                }
                k = e.next;
            }
            if bin == last {
                break;
            }
            bin = last;
        }
        None
    }
}

struct Dictionary {
    atoms: Vec<Atom>,
    values: Mat,
    numerators: usize,
    paired: usize,
    inverse: bool,
}

impl Dictionary {
    fn new(x: &Mat, inverse: bool) -> Self {
        use Atom::*;
        let d = x.cols();
        let mut atoms = vec![Zero, One];
        atoms.extend((0..d).map(Axis));
        for i in 0..d {
            atoms.extend((0..=i).map(|j| Product(i, j)));
        }
        let numerators = atoms.len();
        if inverse {
            for i in 0..d {
                atoms.extend((3..=6).map(|p| Power(i, p)));
            }
        } else {
            atoms.extend((0..d).filter(|&i| x.col_iter(i).all(|t| t > 0.)).map(Log));
        }
        let core = atoms.len();
        if !inverse {
            for i in 0..d {
                if x.col_iter(i).all(|t| t != 0.) {
                    atoms.push(Power(i, -1));
                    atoms.extend((0..d).filter(|&j| i != j).map(|j| Ratio(j, i)));
                }
                atoms.extend([Exp(i, 1), Exp(i, -1)]);
            }
        }
        let values = Mat::from_fn(x.rows(), atoms.len(), |i, j| atoms[j].value(x.row(i)));
        let paired = if d <= 5 { atoms.len() } else { core };
        Self { atoms, values, numerators, paired, inverse }
    }

    fn pair(&self, e: &Entry) -> Pair {
        Pair(self.atoms[e.a as usize], e.op, self.atoms[e.b as usize])
    }

    fn anchors(&self, panel: &Panel<'_>, w: usize) -> Option<[usize; 2]> {
        let mut low = (f64::INFINITY, 0);
        let mut next = low;
        for &i in &panel.rows {
            let a = self.values[(i, w)].abs();
            let score = a.max(if self.inverse { 4. / a } else { 0.01 / a });
            if score < low.0 {
                next = low;
                low = (score, i);
            } else if score < next.0 {
                next = (score, i);
            }
        }
        next.0.is_finite().then_some([low.1, next.1])
    }

    fn search(&self, panel: &Panel<'_>, index: &mut Index) -> Option<Expr> {
        let inverse = self.inverse;
        let n = self.atoms.len();
        let mut left = vec![0.; n];
        let mut projected = vec![0.; n];
        let mut products = Vec::new();
        for (i, atom) in self.atoms.iter().enumerate() {
            if matches!(atom, Atom::Exp(..) | Atom::Log(..)) {
                for (j, other) in self.atoms[..=i].iter().enumerate() {
                    if matches!(other, Atom::Axis(..) | Atom::Exp(..) | Atom::Log(..)) {
                        products.push((i, j));
                    }
                }
            }
        }
        for w in 1..n {
            let Some([i, j]) = self.anchors(panel, w) else { continue };
            let (a, b) = (self.values.row(i), self.values.row(j));
            let ratio = b[w] / a[w];
            for k in 0..n {
                left[k] = if inverse { a[k] } else { wrap(a[k] / TAU) };
                projected[k] = (if inverse { b[k] } else { b[k] / TAU }) - ratio * left[k];
            }
            index.pairs(&projected, self.paired);
            for &(r, s) in &products {
                index.insert(b[r] * b[s] / TAU - ratio * wrap(a[r] * a[s] / TAU), r, Op::Multiply, s);
            }
            for q in QUADRATURES {
                let sine = q.abs() == 0.25;
                let u = wrap(q + panel.angle[i]);
                for v in [wrap(q + panel.angle[j]), wrap(q - panel.angle[j])] {
                    if inverse {
                        let (s, t) = (1. / (TAU * u), 1. / (TAU * v));
                        for k in 1..self.numerators {
                            let key = b[k] * t - ratio * a[k] * s;
                            if let Some(law) = index.lookup(key, |e, sign| {
                                let pair = self.pair(e);
                                let c = (sign as f64 * a[k] * s - pair.value(panel.x.row(i))) / a[w];
                                panel.finish(Phase::Ratio(self.atoms[k], pair, self.atoms[w]), sine, [c, 0.])
                            }) {
                                return Some(law);
                            }
                        }
                    } else {
                        for k in 0..n {
                            for side in [1i64, -1] {
                                let lift = wrap(u - side as f64 * left[k]);
                                let target = v - side as f64 * b[k] / TAU;
                                for turn in -1..=1 {
                                    let h = lift + f64::from(turn);
                                    if let Some(law) = index.lookup(target - ratio * h, |e, sign| {
                                        let (r, s) = (e.a as usize, e.b as usize);
                                        let p = match e.op {
                                            Op::Add(side) => left[r] + f64::from(side) * left[s],
                                            Op::Multiply => wrap(a[r] * a[s] / TAU),
                                        };
                                        let c = TAU * (sign as f64 * h - p) / a[w];
                                        panel.finish(Phase::Sum(self.pair(e), sign * side, self.atoms[k], self.atoms[w]), sine, [c, 0.])
                                    }) {
                                        return Some(law);
                                    }
                                }
                                if k == 0 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

struct Factor {
    pair: Pair,
    mask: usize,
    cost: usize,
}

fn factors(d: usize) -> Vec<Factor> {
    use Atom::*;
    let mut out = Vec::new();
    let mut push = |a, sign, b, mask, cost| out.push(Factor { pair: Pair(a, Op::Add(sign), b), mask, cost });
    push(One, 1, Zero, 0, 0);
    for i in 0..d {
        let m = 1 << i;
        push(Axis(i), 1, Zero, m, 1);
        for j in 0..=i {
            push(Product(i, j), 1, Zero, m | 1 << j, 2);
        }
        for sign in [1, -1] {
            push(Axis(i), sign, One, m, 2);
            for j in 0..d {
                if j < i {
                    push(Axis(i), sign, Axis(j), m | 1 << j, 2);
                    push(Product(i, i), sign, Product(j, j), m | 1 << j, 4);
                }
                for k in 0..=j {
                    let cost = if j == k { 3 } else { 4 };
                    push(Axis(i), sign, Product(j, k), m | 1 << j | 1 << k, cost);
                }
            }
        }
    }
    out.sort_unstable_by_key(|f| f.cost);
    out
}

struct Interpolation {
    first: [f64; 8],
    second: [f64; 8],
    target: f64,
    sine: bool,
}

fn reciprocals(q: f64, angle: f64) -> [f64; 8] {
    let (a, b) = (wrap(q + angle), wrap(q - angle));
    let (s, t) = (1f64.copysign(a), 1f64.copysign(b));
    [a, b, a - s, b - t, a + s, b + t, a - 2. * s, b - 2. * t].map(f64::recip)
}

fn lift_class(n: f64, x: f64) -> usize {
    let scale = 1. + x.abs();
    usize::from(!(n.abs() < scale)) + usize::from(!(n.abs() < 3. * scale))
}

struct Coarse {
    first: [f32; 8],
    second: [f32; 8],
    target: f32,
}

struct PoleChart {
    offset: Pair,
    scale: Atom,
    t: usize,
    x: [f64; 3],
    angle: f64,
    lifts: [Interpolation; 4],
    coarse: [Coarse; 4],
}

impl PoleChart {
    fn new(panel: &Panel<'_>, rows: [usize; 3], offset: Pair, scale: Atom, t: usize) -> Self {
        let x = rows.map(|i| panel.x[(i, t)]);
        let u = rows.map(|i| offset.value(panel.x.row(i)) / TAU);
        let [a, b, angle] = rows.map(|i| panel.angle[i]);
        let lifts =
            QUADRATURES.map(|q| Interpolation { first: reciprocals(q - u[0], a), second: reciprocals(q - u[1], b), target: u[2] - q, sine: q.abs() == 0.25 });
        let l = (x[2] - x[1]) / (x[0] - x[1]);
        let coarse: [_; 4] = std::array::from_fn(|i| Coarse {
            first: lifts[i].first.map(|r| (l * r) as f32),
            second: lifts[i].second.map(|s| screen_factor(((1. - l) * s) as f32)),
            target: wrap(lifts[i].target) as f32,
        });
        Self { offset, scale, t, x, angle, lifts, coarse }
    }

    // Keep the two-sided roundoff test for a surviving quadrature. A pass at
    // any lift admits the entire quadrature for exact replay.
    fn admitted(&self, n: [f64; 3], l: f64, q: usize, k: usize, m: usize) -> bool {
        let chart = &self.lifts[q];
        let blur = |v: f32| {
            let g = 4. * f32::EPSILON * v.abs();
            g + 2.4 * g * g
        };
        let (u, v) = ((n[0] / n[2]) as f32, (n[1] / n[2]) as f32);
        chart.first[..k].iter().any(|&r| {
            let a = u * (l * r) as f32;
            chart.second[..m].iter().any(|&s| {
                let b = v * ((1. - l) * s) as f32;
                let p = 1. / (a + b);
                let t = p + self.coarse[q].target;
                let miss = ((t - t.round_ties_even()).abs() - self.angle as f32).abs();
                !(miss > fused(p * p, blur(a) + blur(b), 1e-7 + 2. * f32::EPSILON))
            })
        })
    }

    fn try_pair(&self, panel: &Panel<'_>, a: Pair, b: Pair, n: [f64; 3], quadrature: usize) -> Option<Expr> {
        let [x, y, z] = self.x;
        let l = (z - y) / (x - y);
        let k = 2 << lift_class(n[0], x);
        let m = 2 << lift_class(n[1], y);
        let chart = &self.lifts[quadrature];
        // Evaluate across the second anchor in lanes, then replay in lift order.
        let mut second = [0.; 8];
        for (t, &s) in second.iter_mut().zip(&chart.second[..m]) {
            *t = (1. - l) * (n[1] * s);
        }
        let mut hits = [0u64; 8];
        for (i, &r) in chart.first[..k].iter().enumerate() {
            let first = l * (n[0] * r);
            for (hit, &t) in hits.iter_mut().zip(&second[..m]) {
                let prediction = n[2] / (first + t);
                *hit |= u64::from((wrap(prediction + chart.target).abs() - self.angle).abs() < 1e-7) << i;
            }
        }
        if hits == [0; 8] || !self.admitted(n, l, quadrature, k, m) {
            return None;
        }
        for (i, &r) in chart.first[..k].iter().enumerate() {
            let h = n[0] * r;
            for (&hit, &s) in hits.iter().zip(&chart.second[..m]) {
                if hit & (1 << i) != 0 {
                    let g = n[1] * s;
                    let scale = (x - y) / (h - g);
                    let phase = Phase::Pole(self.offset, self.scale, a, b, self.t);
                    if let Some(law) = panel.finish(phase, chart.sine, [TAU * scale, h * scale - x]) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn sieve(&self, batch: &Batch, k: usize, m: usize, b: &mut [[f32; LANES]; 8]) -> [u8; LANES] {
        const FLOOR: f32 = 1e-7 + 67. * f32::EPSILON;
        let angle = self.angle as f32;
        let mut kept = [0; LANES];
        for (q, chart) in self.coarse.iter().enumerate() {
            for (b, &s) in b[..m].iter_mut().zip(&chart.second) {
                for i in 0..LANES {
                    b[i] = batch.second[i] * s;
                }
            }
            let mut clear = [u32::MAX; LANES];
            for &r in &chart.first[..k] {
                let a = batch.first.map(|x| x * r);
                // Bound the two-sided test using only a. With e = 4 eps, g = e|a|,
                // p = 1/(a+b), e|b| <= g + e/|p|. Hence the quadratic terms
                // contribute at most 7.2 g² p² + 4.8 e², and e|p| <= e(16 + p²/64).
                // Round up each coefficient so no candidate is lost.
                let blur = a.map(|v| {
                    let g = 4. * f32::EPSILON * v.abs();
                    fused(g, fused(8., g, 2.01), 0.063 * f32::EPSILON)
                });
                for b in &b[..m] {
                    for i in 0..LANES {
                        let p = 1. / (a[i] + b[i]);
                        let t = p + chart.target;
                        let miss = ((t - t.round_ties_even()).abs() - angle).abs();
                        clear[i] &= if miss > fused(p * p, blur[i], FLOOR) { u32::MAX } else { 0 };
                    }
                }
            }
            for (kept, clear) in kept.iter_mut().zip(clear) {
                *kept |= u8::from(clear == 0) << q;
            }
        }
        kept
    }
}

const LANES: usize = 16;

// If the omitted b² term could overflow, force a probe rather than reject.
fn screen_factor(v: f32) -> f32 {
    if v.abs() > 1e12 { f32::NAN } else { v }
}

#[inline(always)]
fn fused(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

struct Batch {
    first: [f32; LANES],
    second: [f32; LANES],
    pair: [(u16, u16); LANES],
    len: usize,
}

type Hit = (u16, u16, u8, u8);

struct Sieve {
    batches: [Batch; 9],
    scratch: [[f32; LANES]; 8],
    hits: Vec<(u16, u16, u16)>,
}

impl Sieve {
    fn new() -> Self {
        let batches = std::array::from_fn(|_| Batch { first: [0.; LANES], second: [0.; LANES], pair: [(0, 0); LANES], len: 0 });
        Self { batches, scratch: [[0.; LANES]; 8], hits: Vec::new() }
    }

    fn push(&mut self, charts: &[PoleChart], pair: (usize, usize), n: [f64; 3]) {
        let class = 3 * lift_class(n[0], charts[0].x[0]) + lift_class(n[1], charts[0].x[1]);
        let batch = &mut self.batches[class];
        let i = batch.len;
        batch.first[i] = (n[0] / n[2]) as f32;
        batch.second[i] = screen_factor((n[1] / n[2]) as f32);
        batch.pair[i] = (pair.0 as u16, pair.1 as u16);
        batch.len += 1;
        if batch.len == LANES {
            self.run(charts, class);
        }
    }

    fn run(&mut self, charts: &[PoleChart], class: usize) {
        let batch = &mut self.batches[class];
        // Keep all quadratures of a pair together through the order restoration.
        let mut masks = [0u16; LANES];
        for (c, chart) in charts.iter().enumerate() {
            let kept = chart.sieve(batch, 2 << (class / 3), 2 << (class % 3), &mut self.scratch);
            for (mask, bits) in masks.iter_mut().zip(kept) {
                *mask |= u16::from(bits) << (4 * c);
            }
        }
        if masks != [0; LANES] {
            for (&(i, j), kept) in batch.pair[..batch.len].iter().zip(masks) {
                if kept != 0 {
                    self.hits.push((i, j, kept));
                }
            }
        }
        batch.len = 0;
    }

    fn finish(&mut self, charts: &[PoleChart], test: impl Fn(Hit) -> Option<Expr>) -> Option<Expr> {
        for class in 0..self.batches.len() {
            if self.batches[class].len > 0 {
                self.run(charts, class);
            }
        }
        self.hits.sort_unstable_by_key(|&(i, j, _)| (u32::from(i) << 16) | u32::from(j));
        let law = self.hits.iter().find_map(|&(i, j, mut mask)| {
            while mask != 0 {
                let bit = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                if let Some(law) = test((i, j, bit / 4, bit % 4)) {
                    return Some(law);
                }
            }
            None
        });
        self.hits.clear();
        law
    }
}

fn coverings<'a>(d: usize, factors: impl Iterator<Item = &'a Factor>) -> Vec<Vec<usize>> {
    let mut covering = vec![Vec::new(); 1 << d];
    for (i, factor) in factors.enumerate() {
        let mut subset = factor.mask;
        loop {
            covering[subset].push(i);
            if subset == 0 {
                break;
            }
            subset = (subset - 1) & factor.mask;
        }
    }
    covering
}

fn poles(panel: &Panel<'_>) -> Option<Expr> {
    use Atom::*;
    let d = panel.x.cols();
    let factors = factors(d);
    let covering = coverings(d, factors.iter());
    let mut offsets = vec![(Zero, 0usize, 7)];
    for i in 0..d {
        offsets.push((Axis(i), 1 << i, d.max(7)));
        for j in 0..=i {
            offsets.push((Product(i, j), 1 << i | 1 << j, 4.max(d.saturating_sub(2))));
        }
    }
    let size = Mat::from_fn(panel.x.rows(), d, |i, j| panel.x[(i, j)].abs().ln_1p());
    let strength: Vec<f64> = (0..panel.x.rows()).map(|i| size.row(i).iter().sum()).collect();
    let mut values = vec![[0.; 3]; factors.len()];
    let mut sieve = Sieve::new();
    for (offset, mask, budget) in offsets {
        for t in 0..d {
            let missing = ((1 << d) - 1) & !(mask | 1 << t);
            if missing.count_ones() as usize > budget {
                continue;
            }
            let mut rows = [(f64::INFINITY, 0); 3];
            for &i in &panel.rows {
                let mut score = strength[i] - 2.5 * size[(i, t)];
                match offset {
                    Axis(j) => score -= size[(i, j)],
                    Product(j, k) => score -= size[(i, j)] + size[(i, k)],
                    _ => {}
                }
                if score < rows[2].0 {
                    rows[2] = (score, i);
                    if rows[2].0 < rows[1].0 {
                        rows.swap(1, 2);
                        if rows[1].0 < rows[0].0 {
                            rows.swap(0, 1);
                        }
                    }
                }
            }
            let rows = rows.map(|(_, i)| i);
            if panel.x[(rows[0], t)] == panel.x[(rows[1], t)] {
                continue;
            }
            let chart = [PoleChart::new(panel, rows, Pair(offset, Op::Add(1), Zero), One, t)];
            for (v, f) in values.iter_mut().zip(&factors) {
                *v = rows.map(|i| f.pair.value(panel.x.row(i)));
            }
            let numerator = |i: usize, j: usize| std::array::from_fn(|r| values[i][r] * values[j][r]);
            for (i, a) in factors.iter().enumerate() {
                let needed = missing & !a.mask;
                let support = needed.count_ones() as usize;
                if support > 3 || a.cost + support + usize::from(support == 3) > budget {
                    continue;
                }
                for &j in &covering[needed] {
                    if j > i {
                        break;
                    }
                    let b = &factors[j];
                    if a.cost + b.cost > budget {
                        break;
                    }
                    sieve.push(&chart, (i, j), numerator(i, j));
                }
            }
            let law = sieve.finish(&chart, |(i, j, _, q)| {
                let (i, j) = (usize::from(i), usize::from(j));
                chart[0].try_pair(panel, factors[i].pair, factors[j].pair, numerator(i, j), q.into())
            });
            if law.is_some() {
                return law;
            }
        }
    }
    separated(panel, &factors, &mut sieve)
}

fn separated(panel: &Panel<'_>, factors: &[Factor], sieve: &mut Sieve) -> Option<Expr> {
    use Atom::*;
    let d = panel.x.cols();
    if !(5..=8).contains(&d) {
        return None;
    }
    let all = (1usize << d) - 1;
    for i in 0..d {
        for j in 0..i {
            let bias = (1 << i) | (1 << j);
            for axis in 0..d {
                if bias & (1 << axis) != 0 {
                    continue;
                }
                let inner = all & !bias & !(1 << axis);
                let active: Vec<_> = factors.iter().filter(|a| a.mask & !inner == 0 && a.cost >= 2).collect();
                let covering = coverings(d, active.iter().copied());
                for t in 0..d {
                    if inner & (1 << t) == 0 {
                        continue;
                    }
                    let selected: Vec<_> = (0..d).filter(|&k| inner & (1 << k) != 0 && k != t).collect();
                    let mut rows = [(f64::INFINITY, 0); 3];
                    for &idx in &panel.rows {
                        let row = panel.x.row(idx);
                        let mut score = row[axis].abs() / (1. + row[t].abs());
                        for &k in &selected {
                            score *= 1. + row[k].abs();
                        }
                        if score < rows[2].0 {
                            rows[2] = (score, idx);
                            rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        }
                    }
                    let rows = rows.map(|r| r.1);
                    if panel.x[(rows[0], t)] == panel.x[(rows[1], t)] {
                        continue;
                    }
                    let charts = [Pair(Axis(i), Op::Multiply, Axis(j)), Pair(Power(i, 2), Op::Multiply, Axis(j)), Pair(Power(j, 2), Op::Multiply, Axis(i))]
                        .map(|h| PoleChart::new(panel, rows, h, Axis(axis), t));
                    let scale = rows.map(|r| panel.x[(r, axis)]);
                    let v: Vec<_> = active
                        .iter()
                        .map(|f| {
                            let value = rows.map(|r| f.pair.value(panel.x.row(r)));
                            let scaled: [f64; 3] = std::array::from_fn(|r| scale[r] * value[r]);
                            (value, scaled)
                        })
                        .collect();
                    let numerator = |l: usize, k: usize| -> [f64; 3] { std::array::from_fn(|r| v[l].1[r] * v[k].0[r]) };
                    let bounds = charts[0].x.map(|s| 28. * (1. + s.abs()));
                    for (l, a) in active.iter().enumerate() {
                        for &k in &covering[inner & !(1 << t) & !a.mask] {
                            if k > l || a.cost + active[k].cost > 8 {
                                break;
                            }
                            let n = numerator(l, k);
                            if n[0].abs() > bounds[0] || n[1].abs() > bounds[1] {
                                continue;
                            }
                            sieve.push(&charts, (l, k), n);
                        }
                    }
                    let law = sieve.finish(&charts, |(l, k, c, q)| {
                        let (l, k) = (usize::from(l), usize::from(k));
                        charts[usize::from(c)].try_pair(panel, active[l].pair, active[k].pair, numerator(l, k), q.into())
                    });
                    if law.is_some() {
                        return law;
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, z: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || x.rows() != z.len() || !z.iter().all(|v| v.abs() <= 1. + 1e-8) {
        return None;
    }
    let rows: Vec<_> = (0..x.rows()).filter(|&i| (1e-7..1. - 1e-8).contains(&z[i].abs())).collect();
    if rows.len() < 8 || rows.iter().all(|&i| z[i].abs() == z[rows[0]].abs()) {
        return None;
    }
    let angle = z.iter().map(|t| t.clamp(-1., 1.).acos() / TAU).collect();
    let panel = Panel { x, z, angle, rows };
    let mut index = Index { head: [u16::MAX; BINS], occupied: [0; FINE / 32], entries: Vec::new() };
    Dictionary::new(x, false).search(&panel, &mut index).or_else(|| Dictionary::new(x, true).search(&panel, &mut index)).or_else(|| poles(&panel))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64, d: usize, hi: f64) -> Mat {
        Mat::from_vec(112, d, Generator::new(seed).uniform_vec(0.39, hi, 112 * d))
    }

    #[test]
    fn sparse_and_shifted_phases_extrapolate() {
        for (d, text) in [
            (7, "sin(x3+1.21879341*(x6+x4*x2)*(x0+x5**2)/(x1+0.813259))"),
            (7, "cos(x0*x3**2-0.57832*x4*(x5-x1*x2)*(x2+x6**2)/(x1+1.137))"),
            (6, "-cos(x2-0.84731972*(x4-x2*x1)*(x5+x0**2)/(x3+1.17386217))"),
            (5, "-sin(x0*x4+1.319702*(x3+x1)*(x2-x0)/(x4+0.392584))"),
            (6, "-sin(x4/x3+x1*x5-x2**2+1.418731*x3/x0)"),
            (6, "cos(exp(-x5)-log(x2)+x0*x3-1.784219*exp(x4))"),
            (6, "-sin(exp(x1)*log(x5)-x3*x0+1.32976784*x4/x2)"),
            (6, "-cos(x1*x4/(x3**6+x0**4+0.735829*x2*x5))"),
            (5, "sin(x1-1.58317639*(x2**2+x4**2)*(x0-x1)/(x3+0.7061983))"),
        ] {
            let x = draw(173, d, 2.65);
            let truth = parse(text).unwrap();
            let mut z = Columns::new(&x).eval(&truth);
            let near_zero = (0..z.len()).min_by(|&i, &j| z[i].abs().total_cmp(&z[j].abs())).unwrap();
            z[near_zero] += 2e-13;
            let found = propose(&x, &z).unwrap_or_else(|| panic!("no wave: {text}"));
            let test = Columns::new(&draw(614, d, 4.1));
            assert!(fvu(&test.eval(&found), &test.eval(&truth)).unwrap() < 1e-21, "{text} -> {found}");
        }
    }

    #[test]
    fn single_precision_keeps_every_exact_prediction() {
        let mut rng = Generator::new(4711);
        let x = draw(81, 3, 3.);
        let z: Vec<_> = rng.uniform_vec(-0.99, 0.99, x.rows());
        let angle = z.iter().map(|t| t.acos() / TAU).collect();
        let panel = Panel { x: &x, z: &z, angle, rows: (0..x.rows()).collect() };
        let mut scratch = [[0.; LANES]; 8];
        for trial in 0..600 {
            let rows = [trial % 100, trial % 100 + 1, trial % 100 + 2];
            let mut chart = PoleChart::new(&panel, rows, Pair(Atom::Axis(0), Op::Add(1), Atom::Zero), Atom::One, 1);
            let n: [Vec<f64>; 3] = [2., 2., 5.].map(|decades| rng.uniform_vec(-decades, decades, LANES).into_iter().map(|e| 10f64.powf(e)).collect());
            let batch = Batch {
                first: std::array::from_fn(|i| (n[0][i] / n[2][i]) as f32),
                second: std::array::from_fn(|i| (n[1][i] / n[2][i]) as f32),
                pair: [(0, 0); LANES],
                len: LANES,
            };
            let (lane, q, r, s) = (trial % LANES, trial % 4, trial / 7 % 8, trial / 11 % 8);
            let l = (chart.x[2] - chart.x[1]) / (chart.x[0] - chart.x[1]);
            let lifts = &chart.lifts[q];
            let prediction = n[2][lane] / (l * (n[0][lane] * lifts.first[r]) + (1. - l) * (n[1][lane] * lifts.second[s]));
            chart.angle = wrap(prediction + lifts.target).abs() + 0.99e-7 * (trial % 3) as f64 - 0.99e-7;
            assert!(chart.sieve(&batch, 8, 8, &mut scratch)[lane] >> q & 1 != 0, "lost {prediction}");
        }
    }

    #[test]
    fn rows_omitted_from_inverse_charts_still_veto() {
        let x = draw(295, 4, 2.2);
        let truth = parse("sin(x1*x2-x0/x3+1.285173*x1)").unwrap();
        let mut z = Columns::new(&x).eval(&truth);
        z[111] = -z[111];
        assert!(propose(&x, &z).is_none());
        z[111] = 0.;
        assert!(propose(&x, &z).is_none());
        z[111] = 1. + 2e-8;
        assert!(propose(&x, &z).is_none());
    }
}
