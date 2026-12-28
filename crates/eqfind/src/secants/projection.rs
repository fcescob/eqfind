//! Annihilate a whole background instead of guessing it one term at a
//! time. Two remaining columns have proportional images. Projecting the
//! traces onto a few coordinates of the quotient suffices for screening;
//! fit and prune the surviving support on the full panel, not the sketch.

use super::{Columns, Expr, Link, Mat, N, Op, Search, Term, Trace, constant, dot, from_fn, lstsq_gelsy, predict};

const K: usize = 6;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum View {
    Direct,
    Reciprocal,
    Square(bool),
    Arc,
    InverseArc,
}

impl View {
    fn read(self, y: f64) -> f64 {
        match self {
            Self::Direct => y,
            Self::Reciprocal => y.recip(),
            Self::Square(_) => y * y,
            Self::Arc => y.asin(),
            Self::InverseArc => y.asin().recip(),
        }
    }

    fn restore(self, e: Expr) -> Expr {
        match self {
            Self::Direct => e,
            Self::Reciprocal => e.recip(),
            Self::Square(neg) => {
                if neg {
                    -e.sqrt()
                } else {
                    e.sqrt()
                }
            }
            Self::Arc => e.sin(),
            Self::InverseArc => e.recip().sin(),
        }
    }
}

fn subtract(v: &mut Trace, q: &Trace) {
    let c = dot(v, q);
    for (x, &a) in v.iter_mut().zip(q) {
        *x = (-c).mul_add(a, *x);
    }
}

fn outside(mut u: Trace, span: &[Trace]) -> Option<Trace> {
    let size = dot(&u, &u);
    for _ in 0..2 {
        for q in span {
            subtract(&mut u, q);
        }
    }
    let tail = dot(&u, &u);
    if !(tail > 1e-19 * size) {
        return None;
    }
    let scale = 1. / tail.sqrt();
    Some(u.map(|v| v * scale))
}

#[derive(Clone, Copy)]
struct Ray {
    image: [f64; K],
}

impl Ray {
    fn project(q: &[Trace; K], v: &Trace) -> Self {
        Self { image: contrasts(q, v) }
    }

    // Many columns hit the same ray. Project once in trace order instead
    // of revisiting scattered columns for each collision and virtual term.
    fn fill(q: &[Trace; K], cols: &[Trace], images: &mut Vec<Self>) {
        images.clear();
        images.extend(cols.iter().map(|v| Self::project(q, v)));
    }

    // Both recovery scans can exhaust their budget early. Project in dense
    // blocks and retain the prefix: every collision refers to an earlier ray.
    fn fill_through(q: &[Trace; K], cols: &[Trace], images: &mut Vec<Self>, i: usize) {
        if i == images.len() {
            images.extend(cols[i..].iter().take(512).map(|v| Self::project(q, v)));
        }
    }

    fn size(&self) -> f64 {
        self.norm() + self.image[0].powi(2)
    }

    fn norm(&self) -> f64 {
        self.image[1..].iter().map(|t| t * t).sum()
    }

    fn hash(&self) -> u32 {
        Self::key([self.image[1], self.image[2], self.image[3]])
    }

    fn key([a, b, c]: [f64; 3]) -> u32 {
        let rate = 65536. * c.signum() / (a.abs() + b.abs() + c.abs());
        let u = (rate * a).round() as i32 as u32;
        let v = (rate * b).round() as i32 as u32;
        u.wrapping_mul(0x9e3779b9) ^ v.wrapping_mul(0x85ebca6b)
    }

    fn meets(&self, other: Self) -> bool {
        let v = self.image;
        let u = other.image;
        let d = (1..K).map(|k| u[k] * v[k]).sum::<f64>() / self.norm();
        let size = (u[0] - d * v[0]).abs();
        size > 1e-9 * (u[0].abs() + (d * v[0]).abs()) && (1..K).all(|j| (u[j] - d * v[j]).abs() < 5e-8 * size)
    }
}

struct Frame {
    base: Vec<usize>,
    contrasts: [Trace; K],
}

impl Frame {
    fn new(search: &Search, target: Trace, background: impl Iterator<Item = usize>) -> Option<Self> {
        let mut span = Vec::with_capacity(N);
        let mut base = Vec::with_capacity(N - K);
        for i in background {
            if let Some(q) = outside(search.basis.cols[i], &span) {
                span.push(q);
                base.push(i);
                if base.len() == N - K {
                    break;
                }
            }
        }
        span.push(outside(target, &span)?);
        // Complete the orthonormal system with the best conditioned coordinate directions.
        for _ in 1..K {
            let mut energy = [0.; N];
            for q in &span {
                for (u, t) in energy.iter_mut().zip(q) {
                    *u += t * t;
                }
            }
            let pivot = (0..N).min_by(|&a, &b| energy[a].total_cmp(&energy[b]))?;
            let mut axis = [0.; N];
            axis[pivot] = 1.;
            span.push(outside(axis, &span)?);
        }
        let contrasts = from_fn(|j| span[base.len() + j]);
        Some(Self { base, contrasts })
    }
}

// Share each input lane across contrasts, retaining dot's four independent
// accumulators and reduction order so addresses and fit tests stay exact.
#[inline(always)]
fn contrasts<const C: usize>(q: &[Trace; C], v: &Trace) -> [f64; C] {
    let mut acc = [[0.; 4]; C];
    for i in 0..N / 4 {
        for k in 0..4 {
            for j in 0..C {
                acc[j][k] = q[j][4 * i + k].mul_add(v[4 * i + k], acc[j][k]);
            }
        }
    }
    acc.map(|s| (s[0] + s[1]) + (s[2] + s[3]))
}

fn signs(t: &Trace) -> u32 {
    t.iter().enumerate().fold(0, |b, (i, v)| b | (u32::from(v.is_sign_negative()) << i))
}

impl Search<'_> {
    // A repeated factor turns a nonlinear search over all pairs of
    // coefficients into a linear one after taking roots. The sign mask
    // rejects incompatible numerators without a single square root.
    pub(super) fn powers(&self, index: &super::joins::Index, y: Trace, weight: Trace) -> Option<Expr> {
        let basis = self.basis.words.iter().enumerate().filter_map(|(j, w)| {
            let op = self.bank.ops[w.id as usize];
            let keep = match op {
                Op::One | Op::Axis(_) => true,
                Op::Map(Link::Root | Link::NegativeRoot | Link::Log | Link::Power(-1), u) => matches!(self.bank.ops[u as usize], Op::Axis(_)),
                _ => false,
            };
            (keep && !w.loaded).then_some(j)
        });
        let frame = Frame::new(self, from_fn(|j| if j % 2 == 0 { 1. } else { -1. }), basis)?;
        let rows: Vec<_> =
            self.bank.ops.iter().enumerate().filter_map(|(i, op)| matches!(op, Op::One | Op::Axis(_)).then_some((i, signs(&self.bank.traces[i])))).collect();
        let signature = signs(&y);
        let mut budget = 8;
        for &word in &index.quick {
            let v: Trace = from_fn(|j| word.at(&self.bank, j));
            let change = signature ^ signs(&v);
            for &(i, mask) in &rows {
                let negative = match change ^ mask {
                    0 => false,
                    b if b == (1 << N) - 1 => true,
                    _ => continue,
                };
                let sign = if negative { -1. } else { 1. };
                for inverse in [true, false] {
                    let t = from_fn(|j| {
                        let f = sign * v[j] * self.bank.traces[i][j];
                        weight[j] * (if inverse { f / y[j] } else { f * y[j] }).sqrt()
                    });
                    let norm = dot(&t, &t);
                    if !norm.is_normal() || !frame.contrasts.iter().all(|q| dot(q, &t).powi(2) < 1e-21 * norm) {
                        continue;
                    }
                    let factor = constant(sign) * self.bank.expr(i as u16) * word.expr(&self.bank);
                    let cols = Columns::new(self.x);
                    let Some(mut z) = predict(&factor, &cols) else { continue };
                    for (t, y) in z.iter_mut().zip(self.y) {
                        *t = if inverse { *t / y } else { *t * y }.sqrt();
                    }
                    if !z.iter().all(|v| v.is_finite()) {
                        continue;
                    }
                    if let Some(law) = self
                        .decode(&cols, &frame.base, std::iter::empty(), Expr::one(), &z, |f| if inverse { &factor / f.powi(2) } else { f.powi(2) / &factor })
                    {
                        return Some(law);
                    }
                    budget -= 1;
                    if budget == 0 {
                        return None;
                    }
                }
            }
        }
        None
    }

    pub(super) fn recover(&self, base: &[usize], extra: &[Term], pivot: u16, view: View) -> Option<Expr> {
        let columns = Columns::new(self.x);
        let response = self.y.iter().copied().map(|t| view.read(t)).collect::<Vec<_>>();
        self.decode(&columns, base, extra.iter().map(|t| (self.bank.expr(t.id), t.loaded)), self.bank.expr(pivot), &response, |e| view.restore(e))
    }

    fn decode(
        &self,
        columns: &Columns,
        base: &[usize],
        extra: impl ExactSizeIterator<Item = (Expr, bool)>,
        anchor: Expr,
        response: &[f64],
        restore: impl Fn(Expr) -> Expr,
    ) -> Option<Expr> {
        let center = eqfind_core::linalg::median(&response.iter().map(|t| t.abs()).collect::<Vec<_>>());
        let weights = response.iter().map(|&y| (center + y.abs()).recip()).collect::<Vec<_>>();
        let mut terms = Vec::with_capacity(base.len() + extra.len());
        let mut data = Mat::zeros(self.y.len(), base.len() + extra.len());
        let basis = base.iter().map(|&i| {
            let term = self.basis.words[i];
            (self.bank.expr(term.id), term.loaded)
        });
        for (k, (e, loaded)) in basis.chain(extra).enumerate() {
            let mut v = predict(&e, columns)?;
            for ((x, &w), &t) in v.iter_mut().zip(&weights).zip(response) {
                *x *= if loaded { t * w } else { w };
            }
            let size = eqfind_core::linalg::norm(&v);
            if !size.is_normal() {
                return None;
            }
            for x in &mut v {
                *x /= size;
            }
            data.set_col(k, &v);
            terms.push((e, loaded, size));
        }
        let mut target = predict(&anchor, columns)?;
        for ((t, &y), w) in target.iter_mut().zip(response).zip(weights) {
            *t *= y * w;
        }
        if !target.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut support: Vec<_> = (0..terms.len()).collect();
        let mut matrix = std::borrow::Cow::Borrowed(&data);
        for _ in 0..3 {
            let fit = lstsq_gelsy(&matrix, &target, Some(1e-13)).ok()?;
            if fit.rank != support.len() || !fit.x.iter().all(|v| v.is_finite()) {
                return None;
            }
            let max = super::max_abs(&fit.x);
            let next: Vec<_> = support.iter().zip(&fit.x).filter_map(|(&k, &x)| (x.abs() >= 1e-9 * max).then_some(k)).collect();
            if next.is_empty() {
                return None;
            }
            if next.len() != support.len() {
                support = next;
                matrix = std::borrow::Cow::Owned(data.select_cols(&support));
                continue;
            }
            if support.len() > 10 {
                return None;
            }
            if support.len() >= 2
                && anchor.is_one()
                && terms.iter().all(|t| !t.1)
                && let Some(law) = self.shared_gain(columns, &terms, &fit.x, &support, &restore)
            {
                return Some(law);
            }
            for snap in [true, false] {
                let mut num = Expr::zero();
                let mut den = anchor.clone();
                for (&k, &c) in support.iter().zip(&fit.x) {
                    let (e, loaded, size) = &terms[k];
                    let v = c / size;
                    if !v.is_finite() {
                        return None;
                    }
                    let a = if snap && (v - v.round()).abs() < 1e-6 * v.abs() {
                        constant(v.round())
                    } else if snap {
                        constant(v)
                    } else {
                        Expr::float(v)
                    };
                    if *loaded {
                        den = den - a * e;
                    } else {
                        num = num + a * e;
                    }
                }
                if !num.is_zero() && !den.is_zero() {
                    let law = restore(num / den);
                    if self.accept(&law, columns) {
                        return Some(law);
                    }
                }
            }
            return None;
        }
        None
    }

    // Weak tail coefficients are poorly identified individually. Test
    // whether they are powers of the best observed gain, as happens when
    // the same constant occurs on several paths of the expression tree.
    fn shared_gain(&self, cols: &Columns, terms: &[(Expr, bool, f64)], beta: &[f64], support: &[usize], restore: impl Fn(Expr) -> Expr) -> Option<Expr> {
        let head = (0..beta.len()).max_by(|&i, &j| beta[i].abs().total_cmp(&beta[j].abs()))?;
        let gain = (beta[head] / terms[support[head]].2).abs();
        let log = gain.ln();
        if !log.is_finite() || log.abs() < 1e-4 {
            return None;
        }
        let mut sum = Expr::zero();
        for (&j, &v) in support.iter().zip(beta) {
            let c = v / terms[j].2;
            let p = (c.abs().ln() / log).round();
            if !(p.abs() <= 8.) {
                return None;
            }
            let tied = gain.powi(p as i32).copysign(c);
            if (tied - c).abs() > 0.01 * c.abs() || !tied.is_finite() {
                return None;
            }
            sum = sum + constant(tied) * &terms[j].0;
        }
        let law = restore(sum);
        self.accept(&law, cols).then_some(law)
    }

    fn fractions(&self, base: &[usize], views: &[View], y: Trace, table: &mut [u64], images: &mut Vec<Ray>) -> Option<Expr> {
        let mut span = Vec::with_capacity(N);
        for &i in base {
            span.push(outside(self.basis.cols[i], &span)?);
        }
        let mut q = [[0.; N]; K];
        for (i, dst) in q.iter_mut().enumerate() {
            // Walsh contrasts stay dense even if the responses are censored.
            *dst = outside(from_fn(|k| if (k & (i + 1)).count_ones() % 2 == 0 { 1. } else { -1. }), &span)?;
            span.push(*dst);
        }
        let shift = 32 - table.len().ilog2();
        let start = self.basis.words.partition_point(|t| !t.loaded);
        let cols = &self.basis.cols[..start];
        // All response transforms have the same numerator index. Preserve
        // the first spelling of a key and the last occupant of a bucket.
        table.fill(0);
        Ray::fill(&q, cols, images);
        for (i, a) in images.iter().enumerate() {
            if a.size() < 1e-18 * self.basis.norms[i] {
                continue;
            }
            let key = a.hash();
            let slot = &mut table[(key.wrapping_mul(0x9e3779b9) >> shift) as usize];
            if *slot == 0 || (*slot >> 32) as u32 != key {
                *slot = (u64::from(key) << 32) | (i as u64 + 1);
            }
        }
        let saved = (views.len() > 1).then(|| table.to_vec());
        for (pass, &view) in views.iter().enumerate() {
            let z = y.map(|v| view.read(v));
            if !z.iter().all(|v| v.is_finite()) {
                continue;
            }
            if pass != 0 {
                table.copy_from_slice(saved.as_ref()?);
            }
            let scaled: [Trace; K] = from_fn(|j| from_fn(|i| z[i] * q[j][i]));
            let center = view.read(self.center).powi(2);
            let mut budget = 5;
            images.clear();
            for i in 0..cols.len() {
                Ray::fill_through(&scaled, cols, images, i);
                let a = &images[i];
                let extra = if a.size() < 1e-18 * self.basis.norms[i] * center {
                    None
                } else {
                    let key = a.hash();
                    let slot = &mut table[(key.wrapping_mul(0x9e3779b9) >> shift) as usize];
                    if *slot == 0 || (*slot >> 32) as u32 != key {
                        *slot = (u64::from(key) << 32) | ((i + start) as u64 + 1);
                        continue;
                    }
                    let pos = *slot as u32 as usize - 1;
                    let loaded = pos >= start;
                    let j = if loaded { pos - start } else { pos };
                    let b = if loaded { images[j] } else { Ray::project(&q, &cols[j]) };
                    let norm = a.size();
                    let rate = a.image.iter().zip(b.image).map(|(x, y)| x * y).sum::<f64>() / norm;
                    if !a.image.iter().zip(b.image).all(|(x, y)| (rate * x - y).abs() <= 1e-8 * rate.abs() * norm.sqrt()) {
                        continue;
                    }
                    if loaded && (0..N).all(|k| (rate * cols[i][k] - cols[j][k]).abs() < 1e-9 * self.basis.norms[j].sqrt()) {
                        continue;
                    }
                    Some(Term { id: self.basis.words[j].id, loaded })
                };
                if let Some(law) = self.recover(base, extra.as_slice(), self.basis.words[i].id, view) {
                    return Some(law);
                }
                budget -= 1;
                if budget == 0 {
                    break;
                }
            }
        }
        None
    }

    // Multiplying every nonlinear child by every short carrier would
    // inflate the dictionary quadratically. Project a virtual column in
    // registers instead, using just the three lanes that address the index.
    // Only a collision needs the rest of the projection or an expression.
    fn modules(&self, frame: &Frame, weight: &Trace, target: &Trace, table: &[u64], images: &[Ray]) -> Option<Expr> {
        let b = &self.bank;
        let mut weights = Vec::new();
        let mut simple: Vec<(usize, (Link, bool), u16)> = Vec::new();
        let mut children = Vec::new();
        let mut shared = Vec::new();
        let mut nested = Vec::new();
        let mut sums = Vec::new();
        let mut mixed = Vec::new();
        let mut composed = Vec::new();
        let mut denominators = Vec::new();
        for (i, &op) in b.ops.iter().enumerate() {
            let basic = |id: u16| matches!(b.ops[id as usize], Op::Axis(_));
            let letter = match op {
                Op::Axis(_) => Some(((Link::Power(1), false), i as u16)),
                Op::Map(f, u) if basic(u) => Some(((f, false), u)),
                Op::Map(Link::Power(-1), u) => {
                    if let Op::Map(f, v) = b.ops[u as usize]
                        && basic(v)
                    {
                        Some(((f, true), v))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Op::Sum(a, c, _) = op
                && basic(a)
                && basic(c)
            {
                sums.push(i);
            }
            if let Op::Map(Link::Exp | Link::Log | Link::Root | Link::Sin | Link::Cos, u) = op
                && matches!(b.ops[u as usize],Op::Map(_,a)if basic(a))
            {
                composed.push(i);
            }
            if let Op::Map(Link::Power(-1), k) = op
                && matches!(b.ops[k as usize],Op::Map(_,h) if matches!(b.ops[h as usize],Op::Map(_,a) if basic(a)))
            {
                denominators.push(i);
            }
            if let Some((kind, axis)) = letter {
                weights.push((i, 0));
                for &(j, other, source) in &simple {
                    if other == kind {
                        weights.push((i, j));
                    }
                    if matches!((kind.0, other.0), (Link::Power(-1), Link::Log | Link::Root) | (Link::Log | Link::Root, Link::Power(-1))) {
                        mixed.push((i, j));
                    }
                    if source == axis && (kind.0 == Link::Power(-1) || other.0 == Link::Power(-1)) {
                        shared.push((i, j));
                    }
                }
                simple.push((i, kind, axis));
            } else if let Op::Map(Link::Log | Link::Sin | Link::Cos | Link::Root | Link::Exp, u) = op
                && b.costs[i] <= 7
            {
                match b.ops[u as usize] {
                    Op::Sum(..) | Op::Product(..) => children.push(i),
                    Op::Map(Link::Sin | Link::Cos | Link::Log | Link::Root, _) => nested.push(i),
                    _ => {}
                }
            }
        }
        let shift = 32 - table.len().ilog2();
        let mut budget = 8;
        let mut keys = Vec::with_capacity(children.len());
        // Clearing a denominator loads the product with the response.
        // A sum shared by both arms of a nested product instead acts on
        // the contrast itself. Neither needs a materialized feature bank.
        let twice = &composed;
        let products = weights
            .iter()
            .map(|&w| (w, 0, &children, false))
            .chain(shared.into_iter().map(|w| (w, 0, &nested, false)))
            .chain(weights.iter().map(|&w| (w, 0, &denominators, true)))
            .chain(mixed.into_iter().flat_map(|w| sums.iter().map(move |&z| (w, z, twice, false))));
        for ((i, j), sum, terms, loaded) in products {
            let scale = if loaded { target } else { weight };
            let w: Trace = from_fn(|r| b.traces[i][r] * b.traces[j][r] * b.traces[sum][r] * scale[r]);
            let [_, a, b1, c, ..] = &frame.contrasts;
            let masks = [a, b1, c].map(|u| from_fn(|r| u[r] * w[r]));
            // Keep the dense projection loop independent of random probes.
            keys.clear();
            keys.extend(terms.iter().map(|&k| Ray::key(contrasts(&masks, &b.traces[k]))));
            for (&k, &key) in terms.iter().zip(&keys) {
                let slot = table[(key.wrapping_mul(0x9e3779b9) >> shift) as usize];
                if slot == 0 || (slot >> 32) as u32 != key {
                    continue;
                }
                let pos = slot as u32 as usize - 1;
                let v = from_fn(|r| w[r] * b.traces[k][r]);
                let ray = Ray::project(&frame.contrasts, &v);
                if !ray.meets(images[pos]) {
                    continue;
                }
                let t = self.basis.words[pos];
                let e = b.expr(i as u16) * b.expr(j as u16) * b.expr(k as u16) * b.expr(sum as u16);
                let terms = [(e, loaded), (b.expr(t.id), t.loaded)];
                if let Some(law) = self.decode(&Columns::new(self.x), &frame.base, terms.into_iter(), Expr::one(), self.y, |e| e) {
                    return Some(law);
                }
                budget -= 1;
                if budget == 0 {
                    return None;
                }
            }
        }
        None
    }

    pub(super) fn project(&self, target: Trace, weight: Trace, table: &mut [u64]) -> Option<Expr> {
        let y = from_fn(|i| target[i] / weight[i]);
        let shift = 32 - table.len().ilog2();
        let mut strong = [(0.999f64, 0usize); 3];
        let energy = dot(&target, &target);
        for (i, w) in self.basis.words.iter().enumerate() {
            if self.bank.costs[w.id as usize] > 3 || w.loaded {
                continue;
            }
            // Treat roundoff-level ties as equal: otherwise an aliased
            // longer spelling can displace a primitive and obscure gains.
            let score =
                dot(&target, &self.basis.cols[i]).powi(2) / (energy * self.basis.norms[i]) - 32. * f64::EPSILON * f64::from(self.bank.costs[w.id as usize]);
            if score > strong[2].0 {
                let at = strong.partition_point(|p| p.0 > score);
                strong[at..].rotate_right(1);
                strong[at] = (score, i);
            }
        }
        let strong_end = 4 + strong.iter().filter(|v| v.0 > 0.999).count();
        let mut images = Vec::with_capacity(self.basis.cols.len());
        for pass in (4..strong_end).chain(0..4) {
            let base = self.basis.words.iter().enumerate().filter_map(|(j, w)| {
                if pass >= 4 {
                    return (j == strong[pass - 4].1).then_some(j);
                }
                let op = self.bank.ops[w.id as usize];
                let keep = match op {
                    Op::One | Op::Axis(_) => true,
                    Op::Map(link, i) if matches!(self.bank.ops[i as usize], Op::Axis(_)) => match pass {
                        0 => matches!(link, Link::Root | Link::NegativeRoot | Link::Log | Link::Power(-1 | 2)),
                        1 => matches!(link, Link::Sin | Link::Cos | Link::Log | Link::Root | Link::NegativeRoot | Link::Exp),
                        3 => matches!(link, Link::Sin | Link::Cos | Link::Power(-1)),
                        _ => !w.loaded && matches!(link, Link::Cos | Link::Sin | Link::Log),
                    },
                    _ => false,
                };
                (keep && (!w.loaded || pass == 2)).then_some(j)
            });
            let Some(frame) = Frame::new(self, target, base) else { continue };
            if pass == 1
                && let Some(law) = self.fractions(&frame.base, &[View::Direct], y, table, &mut images)
            {
                return Some(law);
            }
            if pass == 3 {
                let mut views = [View::Direct, View::Reciprocal, View::Square(y[0] < 0.), View::Arc, View::InverseArc];
                let mut n = 2;
                if y.iter().all(|u| u.signum() == y[0].signum()) {
                    n += 1;
                }
                if y.iter().all(|v| v.abs() <= 1.) {
                    views[n] = View::Arc;
                    views[n + 1] = View::InverseArc;
                    n += 2;
                }
                if let Some(law) = self.fractions(&frame.base, &views[..n], y, table, &mut images) {
                    return Some(law);
                }
            }
            table.fill(0);
            let mut budget = 5;
            images.clear();
            for i in 0..self.basis.cols.len() {
                Ray::fill_through(&frame.contrasts, &self.basis.cols, &mut images, i);
                let ray = &images[i];
                if ray.size() < 1e-20 * self.basis.norms[i] {
                    continue;
                }
                let result = if ray.norm() < 1e-16 * ray.image[0].powi(2) {
                    self.recover(&frame.base, &[self.basis.words[i]], 0, View::Direct)
                } else {
                    let key = ray.hash();
                    let slot = &mut table[(key.wrapping_mul(0x9e3779b9) >> shift) as usize];
                    if *slot == 0 || (*slot >> 32) as u32 != key {
                        *slot = (u64::from(key) << 32) | (i as u64 + 1);
                        continue;
                    }
                    let j = *slot as u32 as usize - 1;
                    if !ray.meets(images[j]) {
                        continue;
                    }
                    self.recover(&frame.base, &[self.basis.words[j], self.basis.words[i]], 0, View::Direct)
                };
                if result.is_some() {
                    return result;
                }
                budget -= 1;
                if budget == 0 {
                    break;
                }
            }
            if pass == 0
                && let Some(law) = self.modules(&frame, &weight, &target, table, &images)
            {
                return Some(law);
            }
        }
        None
    }
}
