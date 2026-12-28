//! Sparse products of scalar features. In homogeneous coordinates a term
//! on either side of a quotient is just another weighted product column.

use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, axpy, dot, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

const N: usize = 192;
const RANK: usize = 12;
const DEGREE: usize = 8;
type V = [f64; N];

fn mul(a: &V, b: &V) -> V {
    std::array::from_fn(|i| a[i] * b[i])
}

fn number(x: f64, snap: bool) -> Expr {
    if snap && let Some(q) = limit_denominator(x, 512) && (q.to_f64() - x).abs() <= 2e-12 * x.abs() {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(x)
    }
}

// Incremental thin QR. Removing a suffix only moves the two frontiers.
#[derive(Default)]
struct Span {
    q: Vec<V>,
    r: Vec<f64>,
}

impl Span {
    fn truncate(&mut self, n: usize) {
        self.q.truncate(n);
        self.r.truncate(n * (n + 1) / 2);
    }

    fn add(&mut self, mut a: V) -> Option<()> {
        let size = norm(&a);
        let start = self.r.len();
        for q in &self.q {
            let t = dot(q, &a);
            axpy(-t, q, &mut a);
            self.r.push(t);
        }
        let mut s = norm(&a);
        if s < 0.1 * size {
            for (q, b) in self.q.iter().zip(&mut self.r[start..]) {
                let t = dot(q, &a);
                axpy(-t, q, &mut a);
                *b += t;
            }
            s = norm(&a);
        }
        if !s.is_normal() || s < 2e-11 * size {
            self.r.truncate(start);
            return None;
        }
        let inv = s.recip();
        for t in &mut a {
            *t *= inv;
        }
        self.q.push(a);
        self.r.push(s);
        Some(())
    }

    fn residual(&self, mut a: V) -> V {
        for q in &self.q {
            axpy(-dot(&a, q), q, &mut a);
        }
        a
    }

    fn solve(&self, mut a: V) -> Vec<f64> {
        let mut c = Vec::with_capacity(self.q.len());
        for q in &self.q {
            let t = dot(&a, q);
            axpy(-t, q, &mut a);
            c.push(t);
        }
        for i in (0..self.q.len()).rev() {
            let r = &self.r[i * (i + 1) / 2..];
            c[i] /= r[i];
            axpy(-c[i], &r[..i], &mut c[..i]);
        }
        c
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Id,
    Recip,
    Sin,
    Cos,
    Exp,
    Log,
    LogAbs,
    Root,
}

struct Atom {
    axis: usize,
    op: Op,
    unit: f64,
    data: V,
}

impl Atom {
    fn expr(&self) -> Expr {
        let x = Expr::sym(self.axis);
        match self.op {
            Op::Id => x,
            Op::Recip => x.recip(),
            Op::Sin => x.sin(),
            Op::Cos => x.cos(),
            Op::Exp => x.exp(),
            Op::Log => x.log(),
            Op::LogAbs => x.abs().log(),
            Op::Root => x.sqrt(),
        }
    }
}

// Positions are factor slots, not axes. One input can occur repeatedly.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Term {
    ids: [u8; DEGREE],
    den: bool,
}

impl Term {
    fn with(mut self, slot: usize, id: usize) -> Self {
        self.ids[slot] = id as u8;
        self
    }

    fn factors(&self) -> impl Iterator<Item = usize> + '_ {
        self.ids.iter().copied().filter(|&i| i != 0).map(usize::from)
    }
}

struct Seed {
    term: Term,
    col: V,
    norm2: f64,
    left: f64,
}

struct Sample<'a> {
    x: &'a Mat,
    y: &'a [f64],
    rows: [usize; N],
    n: usize,
    size: f64,
    w: V,
    v: V,
    vv: f64,
    atoms: Vec<Atom>,
}

impl<'a> Sample<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        if !(2..=12).contains(&x.cols()) || x.rows() != y.len() || y.len() < 24 || !x.is_finite() || !all_finite(y) {
            return None;
        }
        let n = y.len().min(N);
        let rows = std::array::from_fn(|i| i.min(n - 1) * (y.len() - 1) / (n - 1));
        let target = rows.map(|i| y[i]);
        let size = norm(&target[..n]) / (n as f64).sqrt();
        if !size.is_normal() {
            return None;
        }
        // Bounded row leverage, even if a denominator nearly vanishes.
        let mut w = [0.; N];
        let mut v = [0.; N];
        for i in 0..n {
            let t = size.hypot(target[i]);
            w[i] = size / t;
            v[i] = target[i] / t;
        }
        let vv = dot(&v, &v);
        let mut atoms = Vec::with_capacity(1 + 7 * x.cols());
        atoms.push(Atom { axis: 0, op: Op::Id, unit: 1., data: [1.; N] });
        for axis in 0..x.cols() {
            let a = rows.map(|i| x[(i, axis)]);
            if a[..n].iter().all(|&t| t == a[0]) {
                continue;
            }
            // Scale each atom before forming products, not after. A change
            // of measurement units must not remove an axis from the search.
            let mut add = |op, mut data: V| {
                let unit = norm(&data[..n]) / (n as f64).sqrt();
                if unit.is_normal() {
                    let inv = unit.recip();
                    for t in &mut data {
                        *t *= inv;
                    }
                    atoms.push(Atom { axis, op, unit, data });
                }
            };
            add(Op::Id, a);
            add(Op::Recip, a.map(f64::recip));
            add(Op::Sin, a.map(f64::sin));
            add(Op::Cos, a.map(f64::cos));
            add(Op::Exp, a.map(f64::exp));
            if x.col_iter(axis).all(|t| t > 0.) {
                add(Op::Log, a.map(f64::ln));
                add(Op::Root, a.map(f64::sqrt));
            } else {
                add(Op::LogAbs, a.map(|t| t.abs().ln()));
            }
        }
        Some(Self { x, y, rows, n, size, w, v, vv, atoms })
    }

    fn verify(&self, expr: Expr) -> Option<Expr> {
        let v = predict(&expr, &Columns::new(self.x))?;
        let floor = 1e-12 * self.size.min(1.);
        (v.iter().zip(self.y).all(|(&p, &t)| {
            (p - t).abs() <= 5e-11 * t.abs() + floor && (t == 0. || (p != 0. && p.signum() == t.signum()))
        }) && fvu(&v, self.y)? < 1e-21).then_some(expr)
    }

    fn raw(&self, p: Term) -> V {
        let mut z = if p.den { self.v } else { self.w };
        for i in p.factors() {
            for (u, a) in z.iter_mut().zip(&self.atoms[i].data) {
                *u *= a;
            }
        }
        z
    }

    // Enforce a unit response moment of the denominator. Without this
    // gauge an almost constant factor is a spurious near-perfect pivot.
    fn column(&self, p: Term) -> V {
        let mut z = self.raw(p);
        if p.den {
            axpy(-dot(&z, &self.v) / self.vv, &self.v, &mut z);
        }
        z
    }

    // The fitted relation is sum(c_i * w * P_i) + sum(d_i * v * Q_i) = 0.
    // Remove inactive terms and refit in the original, uncentered frame.
    fn finish(&self, terms: &[Term], c: Vec<f64>, rhs: Term) -> Option<Expr> {
        let mut anchor = -1.;
        if rhs.den {
            for (&p, a) in terms.iter().zip(&c) {
                if p.den {
                    anchor -= a * dot(&self.raw(p), &self.v) / self.vv;
                }
            }
        }
        let mut active: Vec<_> = terms.iter().copied().zip(c).chain([(rhs, anchor)])
            .map(|(p, t)| (p, t.abs() * norm(&self.raw(p)))).collect();
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut span = Span::default();
        for &(p, impact) in &active[1..] {
            if impact <= 1e-12 * active[0].1 {
                break;
            }
            span.add(self.raw(p))?;
        }
        let coeff = span.solve(self.raw(active[0].0));
        active.truncate(coeff.len() + 1);
        for ((p, a), c) in active.iter_mut().zip(std::iter::once(-1.).chain(coeff)) {
            *a = p.factors().fold(c, |a, i| a / self.atoms[i].unit);
        }
        let scale = active.iter().find(|(p, _)| p.den)?.1;
        for (p, a) in &mut active {
            *a /= scale;
            if !p.den {
                *a *= -self.size;
            }
        }
        if active.iter().any(|(_, a)| !a.is_finite()) {
            return None;
        }
        for snap in [true, false] {
            let side = |den| Expr::sum(active.iter().filter(|(p, _)| p.den == den).map(|(p, a)| {
                number(*a, snap) * Expr::product(p.factors().map(|k| self.atoms[k].expr()))
            }));
            if let Some(e) = self.verify(side(false) / side(true)) {
                return Some(e);
            }
        }
        None
    }

    // Products of powers form a linear subspace in log magnitude. Signs
    // are not relaxed in the final check, including at the unsampled rows.
    fn powers(&self) -> Option<Expr> {
        // A zero of the product carries no finite log observation. Fit
        // on the other rows and require every zero in the forward check.
        let mut unit = [0.; N];
        let mut log = [0.; N];
        let mut count = 0;
        for (i, &row) in self.rows[..self.n].iter().enumerate() {
            if self.y[row] != 0. {
                unit[i] = 1.;
                log[i] = self.y[row].abs().ln();
                count += 1;
            }
        }
        let mut span = Span::default();
        span.add(unit)?;
        let mut ids = Vec::new();
        for a in &self.atoms[1..] {
            if matches!(a.op, Op::Recip | Op::Root) {
                continue;
            }
            let z = std::array::from_fn(|i| {
                if unit[i] == 0. {
                    0.
                } else if a.op == Op::Exp {
                    self.x[(self.rows[i], a.axis)]
                } else {
                    a.data[i].abs().ln()
                }
            });
            if all_finite(&z) && span.add(z).is_some() {
                ids.push(a);
                if ids.len() + 4 >= count {
                    return None;
                }
            }
        }
        if norm(&span.residual(log)) > 1e-9 {
            return None;
        }
        let c = span.solve(log);
        if !all_finite(&c) {
            return None;
        }
        let mut factors = Vec::new();
        for (a, &b) in ids.into_iter().zip(&c[1..]) {
            if b.abs() <= 1e-10 {
                continue;
            }
            if a.op == Op::Exp {
                factors.push((number(b, true) * Expr::sym(a.axis)).exp());
            } else if (b - b.round()).abs() < 1e-9 && b.abs() <= i32::MAX as f64 {
                factors.push(a.expr().powi(b.round() as i64));
            } else if a.data.iter().all(|&t| t > 0.) {
                factors.push(a.expr().pow(&number(b, true)));
            } else {
                return None;
            }
        }
        let factor = Expr::product(factors);
        let values = predict(&factor, &Columns::new(self.x))?;
        let mut ratios = [0.; N];
        for (a, &i) in ratios.iter_mut().zip(self.rows[..self.n].iter().filter(|&&i| self.y[i] != 0.)) {
            *a = self.y[i] / values[i];
        }
        let gain = median(&ratios[..count]);
        gain.is_finite().then(|| number(gain, true) * factor).and_then(|e| self.verify(e))
    }

    // Complete polynomial grades, stopping before a grade would exceed
    // the column budget. No axis obtains priority from its input order.
    fn monomials(&self) -> Vec<Term> {
        let vars: Vec<_> = (1..self.atoms.len()).filter(|&i| self.atoms[i].op == Op::Id).collect();
        let mut words = vec![Term::default()];
        let mut start = 0;
        for degree in 0..DEGREE {
            let end = words.len();
            let width = (end - start) * (vars.len() + degree) / (degree + 1);
            if end + width > 1024 {
                break;
            }
            for i in start..end {
                let p = words[i];
                for &id in &vars {
                    if degree == 0 || id >= p.ids[degree - 1] as usize {
                        words.push(p.with(degree, id));
                    }
                }
            }
            start = end;
        }
        words
    }

    fn pursue(&self, pool: &mut [Seed], implicit: bool) -> Option<Expr> {
        let mut support = Vec::with_capacity(RANK + 1);
        support.push(Term::default());
        let mut span = Span::default();
        span.add(self.w)?;
        let threshold = (2. * (pool.len() as f64).ln() / self.n as f64).min(0.4);
        let mut prefix = 0;
        for rank in 1..=RANK.min(self.n / 3) {
            let mut pivot = Pivot::new(&span, self);
            // A new rank requires just one extra squared projection unless
            // an earlier term was replaced by the conditional sweep.
            for s in &mut *pool {
                if prefix == 0 {
                    s.left = s.norm2;
                }
                for q in &span.q[prefix..] {
                    s.left -= dot(q, &s.col).powi(2);
                }
                pivot.score(s.term, &s.col, (s.norm2, s.left));
            }
            prefix = rank;
            // A sparse explanation should beat both the expected largest
            // noise correlation and an equal share of the remaining budget.
            if pivot.high <= pivot.energy * threshold.max(1. / (RANK + 2 - rank) as f64) {
                return None;
            }
            pivot.optimize(self, implicit);
            support.push(pivot.best);
            // Re-optimize each earlier product conditionally on all others.
            // Keep the QR prefix left of the omitted position intact.
            if rank > 1 && pivot.high < pivot.energy * (1. - 1e-10) {
                let mut keep = 1;
                for j in 1..support.len() {
                    span.truncate(keep);
                    for &p in support[keep..j].iter().chain(&support[j + 1..]) {
                        span.add(self.column(p))?;
                    }
                    keep = j;
                    let mut local = Pivot::new(&span, self);
                    local.best = support[j];
                    local.test(support[j], &self.column(support[j]));
                    local.optimize(self, implicit);
                    if j < rank && local.best != support[j] {
                        prefix = 0;
                    }
                    support[j] = local.best;
                }
            }
            span.add(self.column(*support.last()?))?;
            let err = norm(&span.residual(self.v));
            if err < 1e-10 * self.vv.sqrt() {
                return self.finish(&support, span.solve(self.v), Term { den: true, ..Term::default() });
            }
        }
        None
    }

    // A signed denominator may have zero response moment. Do not anchor it
    // to the constant in that case. Search for a sparse numerator in the
    // span of the entire response-weighted low-degree polynomial frame.
    fn complement(&self, words: &[Term]) -> Option<Expr> {
        let mut joint = Span::default();
        let mut support = Vec::new();
        let width = words.partition_point(|p| p.ids[2] == 0);
        if width * 2 >= self.n {
            return None;
        }
        for &word in &words[..width] {
            let p = Term { den: true, ..word };
            if joint.add(self.raw(p)).is_some() {
                support.push(p);
            }
        }
        let mut selected = Span::default();
        let mut pool = Vec::with_capacity(words.len());
        for &p in words {
            let a = self.raw(p);
            let len = dot(&a, &a);
            let left = len - joint.q.iter().map(|q| dot(q, &a).powi(2)).sum::<f64>();
            pool.push((a, len, len, left));
        }
        // Under isotropic noise the projected fraction is rank / rows.
        // Charge an additional log dictionary size for the search.
        let cost = joint.q.len() as f64 + (words.len() as f64).ln();
        for _ in 0..RANK {
            // Fraction left after projecting out the denominator, relative
            // to the part *not* explained by the other numerator terms.
            let (j, (a, _, own, left)) = pool.iter().enumerate().filter(|(_, (_, len, own, _))| *own > 1e-10 * len)
                .min_by(|(_, (_, _, x, r)), (_, (_, _, y, s))| (r / x).total_cmp(&(s / y)))?;
            if (own - left) * ((self.n - selected.q.len()) as f64) < own * cost {
                return None;
            }
            let p = words[j];
            if joint.add(*a).is_none() {
                return self.finish(&support, joint.solve(*a), p);
            }
            support.push(p);
            selected.add(*a)?;
            for (x, _, own, left) in &mut pool {
                *own -= dot(selected.q.last()?, x).powi(2);
                *left -= dot(joint.q.last()?, x).powi(2);
            }
        }
        None
    }
}

struct Pivot<'a> {
    span: &'a Span,
    residual: V,
    energy: f64,
    high: f64,
    best: Term,
}

impl<'a> Pivot<'a> {
    fn new(span: &'a Span, data: &Sample) -> Self {
        let residual = span.residual(data.v);
        Self { span, residual, energy: dot(&residual, &residual), high: 0., best: Term::default() }
    }

    fn test(&mut self, p: Term, z: &V) {
        let len = dot(z, z);
        let left = len - self.span.q.iter().map(|q| dot(q, z).powi(2)).sum::<f64>();
        self.score(p, z, (len, left));
    }

    fn score(&mut self, p: Term, z: &V, (len, left): (f64, f64)) {
        let corr = dot(&self.residual, z);
        if left > 1e-10 * len && corr * corr > self.high * left {
            let gain = corr * corr / left;
            let extra = p.factors().count().saturating_sub(1);
            let score = gain - (self.energy - gain).max(0.) * (3. / N as f64) * extra as f64;
            if score > self.high {
                self.high = score;
                self.best = p;
            }
        }
    }

    // Delete, replace or add a factor. Each score is the gain *after*
    // refitting every other component, including the opposite side.
    fn optimize(&mut self, data: &Sample, implicit: bool) {
        for _ in 0..DEGREE {
            if self.high >= self.energy * (1. - 1e-10) {
                break;
            }
            let old = self.best;
            let before = self.high;
            if implicit {
                let p = Term { den: !old.den, ..old };
                self.test(p, &data.column(p));
            }
            let mut empty = false;
            for (j, &id) in old.ids.iter().enumerate() {
                if id == 0 {
                    if empty {
                        continue;
                    }
                    empty = true;
                }
                let base = data.raw(old.with(j, 0));
                for (i, a) in data.atoms.iter().enumerate() {
                    if i == usize::from(id) {
                        continue;
                    }
                    let mut z = mul(&base, &a.data);
                    if old.den {
                        axpy(-dot(&z, &data.v) / data.vv, &data.v, &mut z);
                    }
                    self.test(old.with(j, i), &z);
                }
            }
            if self.high <= before * (1. + 2e-11) {
                self.best = old;
                break;
            }
        }
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let data = Sample::new(x, y)?;
    if let Some(e) = data.powers() {
        return Some(e);
    }
    let words = data.monomials();
    // Enumerate the full quadratic closure of the scalar vocabulary,
    // plus all cubic and quartic monomials that fit the grade budget.
    let m = data.atoms.len() - 1;
    let extra = &words[words.partition_point(|p| p.ids[2] == 0)..words.partition_point(|p| p.ids[4] == 0)];
    let mut pool = Vec::with_capacity(m * (m + 3) + 2 * extra.len());
    for den in [false, true] {
        let pairs = (1..=m).flat_map(|i| (0..=i).map(move |j| Term::default().with(0, i).with(1, j)));
        for seed in pairs.chain(extra.iter().copied()) {
            let term = Term { den, ..seed };
            let col = data.column(term);
            let norm2 = dot(&col, &col);
            pool.push(Seed { term, col, norm2, left: norm2 });
        }
        if let Some(e) = data.pursue(&mut pool, den) {
            return Some(e);
        }
    }
    drop(pool);
    data.complement(&words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn zeros_in_log_fit_and_inactive_axis() {
        let mut rng = Generator::new(167);
        let table = |rng: &mut Generator, n, bound| {
            let mut x = Mat::from_vec(n, 4, rng.uniform_vec(-bound, bound, n * 4));
            for i in 0..n {
                x[(i, 1)] = 0.;
                if i % 4 == 0 {
                    x[(i, 2)] = 0.;
                }
            }
            x
        };
        let law = |x: &Mat| x.row_iter().map(|r| 1.737 * r[2].sin() * r[0].powi(2) * (r[3] * 0.82).exp()).collect::<Vec<_>>();
        let x = table(&mut rng, 83, 1.2);
        let e = propose(&x, &law(&x)).unwrap();
        let test = table(&mut rng, 61, 2.8);
        let v = predict(&e, &Columns::new(&test)).unwrap();
        assert!(fvu(&v, &law(&test)).is_some_and(|s| s < 1e-21));
    }

    #[test]
    fn signed_product_preserves_orthants_and_rejects_bad_rows() {
        let mut rng = Generator::new(506);
        let table = |rng: &mut Generator, n, bound: f64| Mat::from_vec(n, 6, rng.uniform_vec(-bound, bound, n * 6));
        let law = |x: &Mat| {
            x.row_iter().map(|r| -0.8347 * r[5].cos().powi(2) * r[0].sin() * (0.735 * r[2]).exp() * r[1].powi(3) / (r[3] * r[4].powi(2))).collect::<Vec<_>>()
        };
        let x = table(&mut rng, 243, 1.8);
        let mut y = law(&x);
        let e = propose(&x, &y).unwrap();
        let test = table(&mut rng, 151, 3.9);
        let v = predict(&e, &Columns::new(&test)).unwrap();
        assert!(fvu(&v, &law(&test)).is_some_and(|s| s < 1e-21));
        let small = (N..y.len()).min_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        y[small] = -y[small];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_shared_factor_can_reuse_its_own_axis() {
        let mut rng = Generator::new(122);
        let law = |x: &Mat| x.row_iter().map(|r| 1.28 + r[0].sin() * (0.47 * r[2] - 1.2 * r[3] + r[0]) + 0.67 * r[4] - r[1]).collect::<Vec<_>>();
        let x = Mat::from_vec(209, 5, rng.uniform_vec(-2.2, 1.9, 209 * 5));
        let e = propose(&x, &law(&x)).unwrap();
        let test = Mat::from_vec(158, 5, rng.uniform_vec(-4., 4., 158 * 5));
        let v = predict(&e, &Columns::new(&test)).unwrap();
        assert!(fvu(&v, &law(&test)).is_some_and(|s| s < 1e-21));
    }

    #[test]
    fn signed_denominator_and_repeated_polynomial_factor() {
        let mut rng = Generator::new(286);
        let law = |x: &Mat| x.row_iter().map(|r| -1.237 * (r[5] * r[1] + r[4]).powi(3) / (r[0] - r[2] * r[3])).collect::<Vec<_>>();
        let x = Mat::from_vec(409, 6, rng.uniform_vec(-1.75, 2.4, 409 * 6));
        let e = propose(&x, &law(&x)).unwrap();
        let test = Mat::from_vec(185, 6, rng.uniform_vec(-4., 4., 185 * 6));
        let v = predict(&e, &Columns::new(&test)).unwrap();
        assert!(fvu(&v, &law(&test)).is_some_and(|s| s < 1e-21));
    }

    #[test]
    fn additive_and_mixed_terms_survive_denominator_clearing() {
        let mut rng = Generator::new(705);
        let law = |x: &Mat| {
            x.row_iter()
                .map(|r| {
                    let numerator = 0.79 + 0.12 * r[1] + 0.018 * (r[0] * r[4] - 0.92 * r[3] * r[2]) * (r[5] * r[1] + r[4]);
                    numerator / (1.63 + 0.16 * r[3] - 0.19 * r[2] * r[4] * r[0])
                })
                .collect::<Vec<_>>()
        };
        let x = Mat::from_vec(409, 6, rng.uniform_vec(-1.3, 1.7, 409 * 6));
        let e = propose(&x, &law(&x)).unwrap();
        let test = Mat::from_vec(187, 6, rng.uniform_vec(-3.2, 3.2, 187 * 6));
        let v = predict(&e, &Columns::new(&test)).unwrap();
        assert!(fvu(&v, &law(&test)).is_some_and(|s| s < 1e-21));
    }
}
