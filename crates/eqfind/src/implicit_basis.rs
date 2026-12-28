//! Sparse implicit regression over polynomial modules. A column is a product
//! of features, optionally multiplied by the response. A short dependence
//! between the two blocks gives a quotient, without choosing its denominator.

use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, mean, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

mod lifts;
pub(super) mod modules;

fn number(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 4096)
        && (q.to_f64() - x).abs() <= 2e-11 * x.abs()
    {
        return Expr::num(Num::Rat(q));
    }
    Expr::float(x)
}

fn verified(x: &Mat, y: &[f64], law: Expr) -> Option<Expr> {
    verified_at(x, y, law, 1e-18)
}

fn verified_at(x: &Mat, y: &[f64], law: Expr, limit: f64) -> Option<Expr> {
    let v = predict(&law, &Columns::new(x))?;
    if fvu(&v, y)? > limit {
        return None;
    }
    let floor = y.iter().fold(0f64, |m, t| m.max(t.abs())) * 1e-5;
    v.iter().zip(y).all(|(p, t)| (*t == 0. || p.signum() == t.signum()) && (p - t).abs() <= 2e-8 * (t.abs() + floor)).then_some(law)
}

#[derive(Clone, Copy)]
enum Atom {
    Unit,
    Axis(usize),
    Inverse(usize),
    Root(usize),
    RootOf(usize, eqfind_core::Fun),
    Log(usize),
    Exp(usize),
    Feature { axis: usize, f: eqfind_core::Fun, outer: Option<eqfind_core::Fun> },
    Difference { a: usize, b: usize, power: i32 },
    Radial { axis: usize, slope: f64, even: bool },
    Wave { a: usize, b: Option<(usize, bool)>, w: f64, cosine: bool },
}

impl Atom {
    fn expr(self) -> Expr {
        match self {
            Self::Unit => Expr::one(),
            Self::Axis(i) => Expr::sym(i),
            Self::Inverse(i) => Expr::sym(i).recip(),
            Self::Root(i) => Expr::sym(i).sqrt(),
            Self::RootOf(i, f) => Expr::raw(eqfind_core::Node::Fun(f, Expr::sym(i))).sqrt(),
            Self::Log(i) => Expr::sym(i).log(),
            Self::Exp(i) => Expr::sym(i).exp(),
            Self::Feature { axis, f, outer } => {
                let apply = |link, t: Expr| if link == eqfind_core::Fun::Log { t.abs().log() } else { Expr::raw(eqfind_core::Node::Fun(link, t)) };
                let v = apply(f, Expr::sym(axis));
                if let Some(g) = outer { apply(g, v) } else { v }
            }
            Self::Difference { a, b, power } => Expr::sym(a).powi(power.into()) - Expr::sym(b).powi(power.into()),
            Self::Radial { axis, slope, even } => {
                let z = Expr::sym(axis);
                let r = (Expr::one() + number(slope) * z.powi(2)).sqrt();
                if even { z.powi(2) / (&r * (Expr::one() + &r)) } else { z / r }
            }
            Self::Wave { a, b, w, cosine } => {
                let mut z = Expr::sym(a);
                if let Some((i, plus)) = b {
                    z = if plus { z + Expr::sym(i) } else { z - Expr::sym(i) };
                }
                z = number(w) * z;
                if cosine { z.cos() } else { z.sin() }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Term {
    ids: [u8; 6],
    degree: u8,
    response: bool,
}

const ONE: Term = Term { ids: [0; 6], degree: 0, response: false };
const Y: Term = Term { response: true, ..ONE };

impl Term {
    fn times(mut self, j: usize) -> Self {
        self.ids[self.degree as usize] = j as u8;
        self.degree += 1;
        self
    }

    fn powers(a: usize, p: usize, b: usize, q: usize) -> Self {
        let mut t = ONE;
        t.ids[..p].fill(a as u8);
        t.ids[p..p + q].fill(b as u8);
        t.degree = (p + q) as u8;
        t
    }

    fn other(mut self) -> Self {
        self.response = true;
        self
    }
}

// Search for a single latent gain behind several initially independent
// coefficients, e.g. after expanding powers or clearing a denominator.
// The rounded generator must account for *every* coefficient and the
// original samples; no choice is made from the size of one coefficient.
fn tied(beta: &[f64], error: impl Fn(&[f64]) -> f64) -> Option<[f64; 12]> {
    if beta.len() < 4 {
        return None;
    }
    if beta.iter().all(|&x| x.abs() < 9. && (x - x.round()).abs() < 2e-6) {
        let mut integers = [0.; 12];
        for (z, v) in integers.iter_mut().zip(beta) {
            *z = v.round();
        }
        return Some(integers);
    }
    let mut best = f64::INFINITY;
    let mut result = None;
    for &value in beta {
        let a = value.abs();
        if !(1e-5..1e5).contains(&a) || (a - a.round()).abs() < 1e-7 * a {
            continue;
        }
        // The inverse of a short rational need not have a small
        // denominator. Compare generators in the original equation,
        // before distributing any rounding error across its terms.
        let fixed = limit_denominator(a, 100_000).map(|p| p.to_f64());
        'candidate: for g in std::iter::once(a).chain(fixed) {
            if !(g > 0.) || (a - g).abs() > 1e-7 * a {
                continue;
            }
            let basis = [1., g, 1. / g, g * g, 1. / (g * g), g.powi(3), 1. / g.powi(3)];
            let mut proposed = [0.; 12];
            let mut used = 0u32;
            for (&c, out) in beta.iter().zip(&mut proposed) {
                let Some((j, v)) = basis.iter().enumerate().find_map(|(j, &u)| {
                    let k = (c / u).round();
                    (k.abs() <= 8. && (k * u - c).abs() < 2e-7 * c.abs()).then_some((j, k * u))
                }) else {
                    continue 'candidate;
                };
                used |= 1 << j;
                *out = v;
            }
            if (used >> 1).count_ones() >= 2 {
                let residual = error(&proposed[..beta.len()]);
                if residual < best {
                    best = residual;
                    result = Some(proposed);
                }
            }
        }
    }
    result
}

struct Bank<'a> {
    x: &'a Mat,
    y: &'a [f64],
    atoms: Vec<Atom>,
    data: Vec<f64>,
    max_fvu: f64,
}

impl<'a> Bank<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Self {
        let mut data = Vec::with_capacity((x.cols() * 3 + 1) * y.len());
        data.resize(y.len(), 1.);
        let mut atoms = vec![Atom::Unit];
        for i in 0..x.cols() {
            data.extend(x.col_iter(i));
            atoms.push(Atom::Axis(i));
        }
        Self { x, y, atoms, data, max_fvu: 1e-18 }
    }

    fn row(&self, id: usize) -> &[f64] {
        &self.data[id * self.y.len()..][..self.y.len()]
    }

    fn wave(&mut self, a: usize, b: Option<(usize, bool)>, w: f64, cosine: bool) -> usize {
        let id = self.atoms.len();
        self.atoms.push(Atom::Wave { a, b, w, cosine });
        self.data.extend(self.x.row_iter().map(|row| {
            let z = w * (row[a] + b.map_or(0., |(i, plus)| if plus { row[i] } else { -row[i] }));
            if cosine { z.cos() } else { z.sin() }
        }));
        id
    }

    fn rewind(&mut self, id: usize) {
        self.atoms.truncate(id);
        self.data.truncate(id * self.y.len());
    }

    fn column(&self, t: Term, square: bool, v: &mut [f64]) {
        let n = v.len();
        let mut ids = &t.ids[..t.degree as usize];
        if t.response {
            v.copy_from_slice(&self.y[..n]);
            if square {
                for z in &mut *v {
                    *z *= *z;
                }
            }
        } else if ids.is_empty() {
            v.fill(1.);
        } else {
            v.copy_from_slice(&self.row(ids[0] as usize)[..n]);
            ids = &ids[1..];
        }
        for &id in ids {
            for (p, x) in v.iter_mut().zip(self.row(id as usize)) {
                *p *= x;
            }
        }
    }

    // Refit only the surviving support, with pivoting and all rows. Remove
    // numerical leakage from the dense sketch before constructing any Expr.
    fn finish(&self, square: bool, terms: &[Term], weights: &[f64]) -> Option<Expr> {
        let peak = weights.iter().fold(0f64, |m, c| m.max(c.abs()));
        let floor = if terms.iter().any(|t| t.ids.iter().any(|&i| matches!(self.atoms[i as usize], Atom::Radial { .. }))) { 5e-7 } else { 1e-8 };
        // Ill-conditioned generators can leak into one another. Keep a
        // short support across several orders of magnitude, then let an
        // independent all-row refit decide whether a weak term is needed.
        let mut support = [ONE; 12];
        let mut previous = 0;
        // A weak intercept can sit below the dense sketch's resolution
        // yet still be needed by a precise small-support refit.
        let thresholds = [1e-5, floor, 1e-11];
        let levels = if self.max_fvu < 1e-22 { 3 } else { 2 };
        'threshold: for &relative in &thresholds[..levels] {
            let mut k = 0;
            let (mut retained, mut dropped) = (f64::INFINITY, 0f64);
            for (&t, c) in terms.iter().zip(weights) {
                if c.abs() > peak * relative {
                    if k == support.len() {
                        break 'threshold;
                    }
                    support[k] = t;
                    retained = retained.min(c.abs());
                    k += 1;
                } else {
                    dropped = dropped.max(c.abs());
                }
            }
            if relative > floor && retained < 16. * dropped {
                continue;
            }
            if k > previous
                && let Some(law) = self.refit(square, &support[..k])
            {
                return Some(law);
            }
            previous = k;
        }
        None
    }

    fn refit(&self, square: bool, support: &[Term]) -> Option<Expr> {
        if !support.iter().any(|t| t.response) || support.iter().all(|t| t.response) {
            return None;
        }
        let n = self.y.len();
        let mut cols = vec![0.; n * support.len()];
        let mut scale = Vec::with_capacity(support.len());
        for (c, &t) in cols.chunks_exact_mut(n).zip(support) {
            self.column(t, square, c);
            let s = norm(c);
            if !s.is_normal() {
                return None;
            }
            scale.push(s);
        }
        let k = support.len() - 1;
        let design = Mat::from_fn(n, k, |i, j| cols[j * n + i] / scale[j]);
        let mut err = vec![0.; n];
        for (z, t) in err.iter_mut().zip(&cols[k * n..]) {
            *z = t / scale[k];
        }
        let fit = lstsq_gelsy(&design, &err, Some(1e-10)).ok()?;
        if fit.rank != k {
            return None;
        }
        let mut beta = fit.x;
        beta.push(-1.);
        // Measure the defect in the original columns, not their rounded
        // unit vectors. Small scaling errors can move a pole substantially.
        err.fill(0.);
        for ((b, z), s) in beta.iter().zip(cols.chunks_exact(n)).zip(&scale) {
            let a = (b / s) * scale[k];
            for (p, &x) in err.iter_mut().zip(z) {
                *p = a.mul_add(x, *p);
            }
        }
        if norm(&err) > norm(&beta) * scale[k] * 1e-10 {
            return None;
        }
        if support.iter().filter(|t| t.response).nth(1).is_some() {
            let correction = lstsq_gelsy(&design, &err, Some(1e-10)).ok()?;
            for (b, z) in beta.iter_mut().zip(correction.x) {
                *b -= z / scale[k];
            }
        }
        let anchor = (0..=k).filter(|&j| support[j].response).max_by(|&j, &l| beta[j].abs().total_cmp(&beta[l].abs()))?;
        let divisor = beta[anchor] / scale[anchor];
        for (c, s) in beta.iter_mut().zip(&scale) {
            *c = (*c / s) / divisor;
            if !c.is_finite() {
                return None;
            }
        }
        let adjusted = if square { lifts::polish(self, support, &beta) } else { None };
        let compact = tied(&beta, |weights| {
            let mut err = [0.; 32];
            for (col, &w) in cols.chunks_exact(n).zip(weights) {
                for (e, v) in err.iter_mut().zip(col) {
                    *e += w * v;
                }
            }
            dot(&err, &err)
        });
        for (beta, tidy, shared) in
            compact.iter().map(|b| (&b[..support.len()], true, true)).chain([(beta.as_slice(), true, false), (beta.as_slice(), false, false)])
        {
            let atoms = if tidy { adjusted.as_deref().unwrap_or(&self.atoms) } else { &self.atoms };
            let side = |den: bool| {
                let mut factors = Vec::new();
                for (term, &b) in support.iter().zip(beta).filter(|(t, _)| t.response == den) {
                    let c = if den { b } else { -b };
                    let coefficient = if tidy
                        && let Some(q) = limit_denominator(c, 64)
                        && (q.to_f64() - c).abs() <= 5e-8 * c.abs()
                    {
                        Expr::num(Num::Rat(q))
                    } else if tidy {
                        number(c)
                    } else {
                        Expr::float(c)
                    };
                    factors.push((term.ids, coefficient));
                }
                // Pull out exact common factors. A rank-one binary quadratic
                // is cheaper and more stable as a square of a linear form.
                if tidy && let Some(e) = Self::binary_square(atoms, &factors) {
                    return e;
                }
                let mut common = Vec::new();
                for id in factors[0].0 {
                    if id != 0 && factors.iter().all(|(ids, _)| ids.contains(&id)) {
                        common.push(atoms[id as usize].expr());
                        for (ids, _) in &mut factors {
                            let slot = ids.iter_mut().find(|x| **x == id).unwrap();
                            *slot = 0;
                        }
                    }
                }
                Expr::product(common)
                    * Expr::sum(factors.into_iter().map(|(ids, b)| b * Expr::product(ids.into_iter().filter(|&j| j != 0).map(|id| atoms[id as usize].expr()))))
            };
            let mut law = side(false) / side(true);
            if square {
                law = law.sqrt();
                if self.y.iter().all(|v| *v <= 0.) {
                    law = -law;
                }
            }
            if let Some(e) = verified_at(self.x, self.y, law, if shared { 1e-25 } else { self.max_fvu }) {
                return Some(e);
            }
        }
        None
    }

    fn binary_square(atoms: &[Atom], terms: &[([u8; 6], Expr)]) -> Option<Expr> {
        if terms.len() != 3 || terms.iter().any(|(ids, _)| ids[1] == 0 || ids[2] != 0) {
            return None;
        }
        let (mixed, b) = terms.iter().find(|(ids, _)| ids[0] != ids[1])?;
        let a = &terms.iter().find(|(ids, _)| ids[0] == mixed[0] && ids[1] == mixed[0])?.1;
        let c = &terms.iter().find(|(ids, _)| ids[0] == mixed[1] && ids[1] == mixed[1])?.1;
        if b.powi(2) != Expr::int(4) * a * c {
            return None;
        }
        let x = atoms[mixed[0] as usize].expr();
        let y = atoms[mixed[1] as usize].expr();
        Some(a * (x + (b / (Expr::int(2) * a)) * y).powi(2))
    }
}

// Modified Gram-Schmidt on a short row sketch. Store R by column so we
// can undo a projection without a matrix inverse or normal equations.
struct Span {
    n: usize,
    q: Vec<f64>,
    r: Vec<f64>,
    terms: Vec<Term>,
    v: Vec<f64>,
    coeff: Vec<f64>,
    square: bool,
}

fn project(q: &[f64], v: &mut [f64], c: &mut [f64]) {
    for (u, a) in q.chunks_exact(v.len()).zip(c) {
        let w = dot(u, v);
        axpy(-w, u, v);
        *a += w;
    }
}

impl Span {
    fn new(n: usize, width: usize, square: bool) -> Self {
        Self {
            n,
            q: Vec::with_capacity(n * width),
            r: Vec::with_capacity(width * (width + 1) / 2),
            terms: Vec::with_capacity(width),
            v: vec![0.; n],
            // Width is a storage estimate. The rank, including extensions
            // tried after the initial block, is bounded by the row count.
            coeff: vec![0.; n + 1],
            square,
        }
    }

    fn truncate(&mut self, rank: usize) {
        self.q.truncate(self.n * rank);
        self.r.truncate(rank * (rank + 1) / 2);
        self.terms.truncate(rank);
    }

    fn residual(&mut self, bank: &Bank, t: Term) -> Option<f64> {
        let k = self.terms.len();
        bank.column(t, self.square, &mut self.v);
        let s = norm(&self.v);
        if !s.is_normal() {
            return None;
        }
        let inv = 1. / s;
        for x in &mut self.v {
            *x *= inv;
        }
        self.coeff[..k].fill(0.);
        project(&self.q, &mut self.v, &mut self.coeff[..k]);
        Some(s)
    }

    fn backsolve(&mut self) {
        let k = self.terms.len();
        for i in (0..k).rev() {
            let j = i * (i + 1) / 2;
            let c = self.coeff[i] / self.r[j + i];
            self.coeff[i] = c;
            axpy(-c, &self.r[j..j + i], &mut self.coeff[..i]);
        }
    }

    fn dependence(&mut self, bank: &Bank, t: Term) -> Option<Expr> {
        let k = self.terms.len();
        self.backsolve();
        self.terms.push(t);
        self.coeff[k] = -1.;
        let result = bank.finish(self.square, &self.terms, &self.coeff[..=k]);
        self.terms.pop();
        result
    }

    fn witness(&mut self) -> Vec<f64> {
        let mut u = vec![0.; self.n];
        u[self.n - 1] = 1.;
        project(&self.q, &mut u, &mut self.coeff);
        u
    }

    fn probe(&mut self, bank: &Bank, t: Term, witness: &[f64]) -> Option<Expr> {
        bank.column(t, self.square, &mut self.v);
        if dot(&self.v, witness).powi(2) > 1e-16 * dot(&self.v, &self.v) {
            return None;
        }
        self.residual(bank, t)?;
        if dot(&self.v, &self.v) < 1e-19 {
            return self.dependence(bank, t);
        }
        None
    }

    fn push(&mut self, bank: &Bank, t: Term) -> Option<Expr> {
        self.add(bank, t, true)
    }

    fn add(&mut self, bank: &Bank, t: Term, recover: bool) -> Option<Expr> {
        let k = self.terms.len();
        if k == self.n {
            return None;
        }
        self.residual(bank, t)?;
        project(&self.q, &mut self.v, &mut self.coeff[..k]);
        let pivot = norm(&self.v);
        if pivot < 1e-10 {
            return if recover { self.dependence(bank, t) } else { None };
        }
        for z in &mut self.v {
            *z /= pivot;
        }
        self.q.extend_from_slice(&self.v);
        self.r.extend_from_slice(&self.coeff[..k]);
        self.r.push(pivot);
        self.terms.push(t);
        debug_assert!(self.terms.len() < self.coeff.len());
        None
    }
}

fn polynomials(axes: &[usize], degree: usize) -> Vec<Term> {
    let mut list = vec![ONE];
    for (i, &a) in axes.iter().enumerate() {
        let first = ONE.times(a + 1);
        list.push(first);
        if degree >= 2 {
            for (j, &b) in axes[..=i].iter().enumerate() {
                let pair = first.times(b + 1);
                list.push(pair);
                if degree >= 3 {
                    list.extend(axes[..=j].iter().map(|&c| pair.times(c + 1)));
                }
            }
        }
    }
    list
}

// In a nearly constant ratio the denominator can have zero constant
// coefficient. Interleave both sides in increasing degree, letting the
// first dependence choose the pivot rather than fixing the intercept.
pub(super) fn correction(x: &Mat, ratio: &[f64]) -> Option<Expr> {
    let bank = Bank::new(x, ratio);
    let axes: Vec<_> = (0..x.cols()).collect();
    let mut terms = polynomials(&axes, 3);
    terms.sort_unstable_by_key(|t| t.degree);
    let width = 2 * terms.len();
    let mut qr = Span::new(x.rows().min(width + 24), width, false);
    for t in terms {
        if let Some(law) = qr.push(&bank, t).or_else(|| qr.push(&bank, t.other())) {
            return Some(law);
        }
    }
    None
}

// Zeros reveal a phase even when the marginal correlation vanishes. Keep
// the carrier on the numerator side instead of dividing through its nodes.
fn carriers(bank: &mut Bank) -> Option<Expr> {
    let (n, d) = bank.x.shape();
    let neg = bank.y.iter().filter(|v| **v < 0.).count();
    if neg.min(n - neg) < 3 {
        return None;
    }
    // Most carriers contradict the observed sign in the first few rows.
    const PREFIX: usize = 16;
    let mut sine = [[0.; PREFIX]; 12];
    let mut cosine = [[0.; PREFIX]; 12];
    for i in 0..d {
        for (k, &v) in bank.row(i + 1)[..PREFIX].iter().enumerate() {
            (sine[i][k], cosine[i][k]) = v.sin_cos();
        }
    }
    let mut budget = 3;
    for a in 0..d {
        for b in 0..a {
            for plus in [false, true] {
                for cos in [false, true] {
                    let mut pos = 0;
                    let mut neg = 0;
                    for (i, &y) in bank.y.iter().enumerate() {
                        let z = if i < PREFIX {
                            let s = if plus { sine[b][i] } else { -sine[b][i] };
                            if cos { cosine[a][i] * cosine[b][i] - sine[a][i] * s } else { sine[a][i] * cosine[b][i] + cosine[a][i] * s }
                        } else {
                            let row = bank.x.row(i);
                            let t = if plus { row[a] + row[b] } else { row[a] - row[b] };
                            if cos { t.cos() } else { t.sin() }
                        };
                        pos += usize::from(y * z > 0.);
                        neg += usize::from(y * z < 0.);
                        if pos.min(neg) > 0 {
                            break;
                        }
                    }
                    if pos.min(neg) > 0 || pos.max(neg) < n * 9 / 10 {
                        continue;
                    }
                    if budget == 0 {
                        return None;
                    }
                    budget -= 1;
                    let mut axes: Vec<_> = (0..d).filter(|&j| j != a && j != b).collect();
                    // Budget the base span first; keep all variables if it
                    // fits even when its entire harmonic extension does not.
                    let limit = (n - 12).min(160);
                    let fits = |p: usize| (p + 1) * (p + 2) * (p + 3) / 6 + 3 * (p + 1) + 4 <= limit;
                    if !fits(axes.len()) {
                        rank_axes(bank, &mut axes);
                        while !fits(axes.len()) {
                            axes.pop();
                        }
                    }
                    let poly = polynomials(&axes, 3);
                    let low = polynomials(&axes, 1);
                    let width = (2 * poly.len() + 3 * low.len() + 4).min(limit);
                    let base = bank.wave(a, Some((b, plus)), 1., cos);
                    let phase = bank.wave(a, Some((b, plus)), 1., !cos);
                    let mut qr = Span::new(n.min(width + 56), width, false);
                    for j in [a, b] {
                        for c in [false, true] {
                            let id = bank.wave(j, None, 1., c);
                            qr.add(bank, ONE.times(base).times(id), false);
                        }
                    }
                    for &t in &poly {
                        qr.add(bank, t.times(base), false);
                    }
                    for &t in &low {
                        let u = t.other();
                        for z in [u, u.times(phase), u.times(phase).times(phase)] {
                            if let Some(law) = qr.push(bank, z) {
                                return Some(law);
                            }
                        }
                    }
                    let witness = qr.witness();
                    for &t in &poly {
                        if let Some(law) = qr.probe(bank, t.times(base).times(phase), &witness) {
                            return Some(law);
                        }
                    }
                    // Test the quadrature block in the quotient by the
                    // fitted base. When short on rows, retain only the
                    // lowest orders and probe the rest independently.
                    let rank = qr.terms.len();
                    let budget = width.saturating_sub(rank);
                    let mut retained = 0;
                    for order in 0..=3 {
                        let shell = |t: &&Term| t.degree == order;
                        let size = poly.iter().filter(shell).count();
                        let keep = retained + size <= budget;
                        for &t in poly.iter().filter(shell) {
                            if let Some(law) = qr.push(bank, t.times(base).times(phase)) {
                                return Some(law);
                            }
                            if !keep {
                                qr.truncate(rank + retained);
                            }
                        }
                        retained = qr.terms.len() - rank;
                    }
                    bank.rewind(base);
                }
            }
        }
    }
    None
}

fn rank_axes(bank: &Bank, axes: &mut [usize]) {
    let mut scores = [0f64; 12];
    let y0 = mean(bank.y);
    let mut centers = [0.; 12];
    for (i, &j) in axes.iter().enumerate() {
        let x = bank.row(j + 1);
        centers[j] = mean(x);
        for &k in &axes[..=i] {
            let z = bank.row(k + 1);
            let (mut xy, mut xx, mut cy, mut cc) = (0., 0., 0., 0.);
            for ((&u, &w), &v) in x.iter().zip(z).zip(bank.y) {
                let a = u - centers[j];
                let pair = a * (w - centers[k]);
                if j == k {
                    xy += a * (v - y0);
                    xx += a * a;
                }
                cy += pair * (v - y0);
                cc += pair * pair;
            }
            let gain = cy.powi(2) / cc.max(f64::MIN_POSITIVE);
            scores[j] = scores[j].max(gain).max(xy.powi(2) / xx.max(f64::MIN_POSITIVE));
            scores[k] = scores[k].max(gain);
        }
    }
    axes.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]));
}

// Variable projection: after quotienting by the polynomial block a free
// phase is only a two-column fit, independent of the number of trend terms.
fn phase_loss(qr: &Span, x: &[f64], r: &[f64], amp: &[f64], w: f64, scratch: &mut [f64]) -> f64 {
    let (s, c) = scratch.split_at_mut(qr.n);
    for (((a, b), z), f) in s.iter_mut().zip(&mut *c).zip(x).zip(amp) {
        let (sn, cs) = (w * z).sin_cos();
        (*a, *b) = (f * sn, f * cs);
    }
    phase_residual(qr, r, s, c)
}

fn phase_residual(qr: &Span, r: &[f64], s: &mut [f64], c: &mut [f64]) -> f64 {
    for u in qr.q.chunks_exact(qr.n) {
        axpy(-dot(s, u), u, s);
        axpy(-dot(c, u), u, c);
    }
    let ss = dot(s, s);
    if ss < 1e-24 {
        return f64::INFINITY;
    }
    axpy(-dot(s, c) / ss, s, c);
    let cc = dot(c, c);
    if cc < 1e-24 {
        return f64::INFINITY;
    }
    let (a, b) = (dot(r, s) / ss, dot(r, c) / cc);
    for ((v, t), y) in s.iter_mut().zip(c).zip(r) {
        *v = y - a * *v - b * *t;
    }
    dot(s, s)
}

fn minimize(mut lo: f64, mut hi: f64, mut f: impl FnMut(f64) -> f64) -> (f64, f64) {
    let tau = (5f64.sqrt() - 1.) * 0.5;
    let mut a = hi - tau * (hi - lo);
    let mut b = lo + tau * (hi - lo);
    let mut x = f(a);
    let mut y = f(b);
    for _ in 0..52 {
        if x < y {
            (hi, b, y) = (b, a, x);
            a = hi - tau * (hi - lo);
            x = f(a);
        } else {
            (lo, a, x) = (a, b, y);
            b = lo + tau * (hi - lo);
            y = f(b);
        }
    }
    if x < y { (a, x) } else { (b, y) }
}

fn oscillation(bank: &mut Bank, qr: &mut Span) -> Option<Expr> {
    qr.residual(bank, Y)?;
    project(&qr.q, &mut qr.v, &mut qr.coeff[..qr.terms.len()]);
    let energy = dot(&qr.v, &qr.v);
    if energy < 1e-22 {
        return qr.dependence(bank, Y);
    }
    let r = qr.v.clone();
    let mut scratch = vec![0.; 2 * qr.n];
    let mut best = (0.25 * energy, 0, 0., 0.);
    // Contract with residual-weighted envelopes first. Only the strongest
    // non-constant envelope needs a second frequency minimization.
    let mut cross = (0.08 * energy, 0, 0., 0., ONE);
    let multipliers: Vec<_> = qr.terms.iter().copied().filter(|t| t.ids[0] != 0 && t.ids[2] == 0).collect();
    let mut effects = vec![0.; multipliers.len() * qr.n];
    for (&t, col) in multipliers.iter().zip(effects.chunks_exact_mut(qr.n)) {
        bank.column(t, false, col);
        let inv = norm(col).recip();
        for (z, b) in col.iter_mut().zip(&r) {
            *z *= b * inv;
        }
    }
    for j in 0..bank.x.cols() {
        let x = &bank.row(j + 1)[..qr.n];
        let (lo, hi) = x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &z| (l.min(z), h.max(z)));
        let step = 3. / (hi - lo);
        if !step.is_normal() {
            continue;
        }
        for k in 1..=8 {
            let w = k as f64 * step;
            let (s, c) = scratch.split_at_mut(qr.n);
            for ((a, b), z) in s.iter_mut().zip(&mut *c).zip(x) {
                (*a, *b) = (w * z).sin_cos();
            }
            for (&t, effect) in multipliers.iter().zip(effects.chunks_exact(qr.n)) {
                let score = dot(s, effect).powi(2) + dot(c, effect).powi(2);
                if score > cross.0 {
                    cross = (score, j, w, step, t);
                }
            }
            if k > 2 && dot(s, &r).powi(2) + dot(c, &r).powi(2) < 0.035 * energy * qr.n as f64 {
                continue;
            }
            let loss = phase_residual(qr, &r, s, c);
            if loss < best.0 {
                best = (loss, j, w, step);
            }
            if loss < energy * 0.01 {
                break;
            }
        }
    }
    let k = qr.terms.len();
    let base = bank.atoms.len();
    let mut amp = vec![0.; qr.n];
    for (j, w, step, t) in [(best.1, best.2, best.3, ONE), (cross.1, cross.2, cross.3, cross.4)] {
        if step == 0. {
            continue;
        }
        let x = bank.row(j + 1);
        bank.column(t, false, &mut amp);
        if t.ids[0] != 0 && phase_loss(qr, x, &r, &amp, w, &mut scratch) > 0.65 * energy {
            continue;
        }
        let (freq, loss) = minimize((w - 1.5 * step).max(0.05 * step), w + 1.5 * step, |u| phase_loss(qr, x, &r, &amp, u, &mut scratch));
        if loss > 1e-16 {
            continue;
        }
        let snapped = limit_denominator(freq, 512).map_or(freq, |q| q.to_f64());
        for f in [snapped, freq] {
            if (f - freq).abs() > 2e-7 * freq {
                continue;
            }
            for cos in [false, true] {
                let wave = bank.wave(j, None, f, cos);
                qr.push(bank, t.times(wave));
            }
            if let Some(law) = qr.push(bank, Y) {
                return Some(law);
            }
            qr.truncate(k);
            bank.rewind(base);
        }
    }
    None
}

// Screen using one vector of the left nullspace. This rejects unrelated
// extensions in O(n) per column instead of O(n * rank).
fn harmonic(bank: &mut Bank, axes: &[usize], square: bool) -> Option<Expr> {
    let poly = polynomials(axes, 2);
    let width = 2 * poly.len();
    let n = bank.y.len().min(width + 56);
    if n < width + 16 {
        return None;
    }
    let mut qr = Span::new(n, width, square);
    for &t in &poly {
        qr.push(bank, t);
    }
    for &t in &poly {
        if let Some(law) = qr.push(bank, t.other()) {
            return Some(law);
        }
    }
    let witness = qr.witness();
    for &j in axes {
        let x = bank.row(j + 1);
        if x[..n].iter().all(|v| (v - x[0]).abs() < 1e-5) {
            // Both harmonics are already spanned by the quadratic Taylor
            // jet to roundoff on this arc; there is no rank information.
            continue;
        }
        for w in [1., 2.] {
            for cos in [true, false] {
                let wave = bank.wave(j, None, w, cos);
                for &t in &poly {
                    for u in [t.times(wave), t.times(wave).other()] {
                        if let Some(law) = qr.probe(bank, u, &witness) {
                            return Some(law);
                        }
                    }
                }
                bank.rewind(wave);
            }
        }
    }
    None
}

// For each feature f we need the angle of (I-QQᵀ)(f*m) to the current
// residual for every monomial m. Four orthogonal test vectors in the
// quotient, perpendicular to the residual, let us shortlist these with dot
// products instead of a QR per hypothesis. Only exact projections select.
fn extend(bank: &mut Bank, qr: &mut Span, axes: &[usize]) -> Option<Expr> {
    let n = qr.n;
    let m = qr.terms.len();
    qr.residual(bank, Y)?;
    if dot(&qr.v, &qr.v) > 0.0001 {
        return None;
    }
    let start = bank.atoms.len();
    for &j in axes {
        for cos in [false, true] {
            bank.wave(j, None, 1., cos);
        }
        if bank.row(j + 1).iter().all(|z| *z > 0.) {
            bank.atoms.push(Atom::Root(j));
            bank.data.extend(bank.x.col_iter(j).map(f64::sqrt));
            bank.atoms.push(Atom::Log(j));
            bank.data.extend(bank.x.col_iter(j).map(f64::ln));
        }
        if !bank.row(j + 1).contains(&0.) {
            bank.atoms.push(Atom::Inverse(j));
            bank.data.extend(bank.x.col_iter(j).map(f64::recip));
        }
        if bank.row(j + 1).iter().all(|x| x.abs() < 150.) {
            bank.atoms.push(Atom::Exp(j));
            bank.data.extend(bank.x.col_iter(j).map(f64::exp));
        }
    }
    let mut basis = vec![0.; n * m];
    for (&t, col) in qr.terms.iter().zip(basis.chunks_exact_mut(n)) {
        bank.column(t, false, col);
        let s = norm(col);
        for x in col {
            *x /= s;
        }
    }
    let mut tests = vec![0.; 5 * n];
    let mut scratch = vec![0.; 5 * n];
    for _ in 0..5 {
        qr.residual(bank, Y)?;
        project(&qr.q, &mut qr.v, &mut qr.coeff);
        let size = norm(&qr.v);
        if size < 1e-11 {
            return qr.dependence(bank, Y);
        }
        for (u, r) in tests[..n].iter_mut().zip(&qr.v) {
            *u = *r / size;
        }
        for k in 0..4 {
            let (prefix, tail) = tests.split_at_mut((k + 1) * n);
            let v = &mut tail[..n];
            for (i, z) in v.iter_mut().enumerate() {
                *z = if i & (1 << k) == 0 { 1. } else { -1. };
            }
            project(&qr.q, v, &mut qr.coeff);
            project(prefix, v, &mut qr.coeff);
            let s = norm(v);
            if s < 1e-8 {
                return None;
            }
            for z in v {
                *z /= s;
            }
        }
        let mut shortlist = [(0., ONE); 10];
        for j in start..bank.atoms.len() {
            for (u, t) in scratch.chunks_exact_mut(n).zip(tests.chunks_exact(n)) {
                for ((v, x), b) in u.iter_mut().zip(bank.row(j)).zip(t) {
                    *v = x * b;
                }
            }
            let floor = 1e-21 * dot(&scratch[..n], &scratch[..n]);
            for (col, &t) in basis.chunks_exact(n).zip(&qr.terms[..m]) {
                let part = dot(col, &scratch[..n]).powi(2);
                let mut other = 0.;
                for q in scratch[n..].chunks_exact(n) {
                    other += dot(q, col).powi(2);
                    if part < other {
                        break;
                    }
                }
                if part > other && part > floor {
                    let score = part / (part + other);
                    let mut k = shortlist.len() - 1;
                    if score > shortlist[k].0 {
                        while k > 0 && score > shortlist[k - 1].0 {
                            shortlist[k] = shortlist[k - 1];
                            k -= 1;
                        }
                        shortlist[k] = (score, t.times(j));
                    }
                }
            }
        }
        let mut best = (0.75, ONE);
        for (score, t) in shortlist {
            if score == 0. || qr.residual(bank, t).is_none() {
                continue;
            }
            let ss = dot(&qr.v, &qr.v);
            let corr = dot(&qr.v, &tests[..n]).powi(2) / ss;
            if ss > 1e-20 && corr > best.0 {
                best = (corr, t);
            }
        }
        if best.0 <= 0.75 {
            return None;
        }
        qr.push(bank, best.1);
    }
    qr.push(bank, Y)
}

fn cubic_signal(bank: &Bank, axes: &[usize], r: &[f64]) -> bool {
    let n = r.len();
    let mut centered = Vec::with_capacity(n * axes.len());
    for &j in axes {
        let x = &bank.row(j + 1)[..n];
        let m = mean(x);
        centered.extend(x.iter().map(|z| z - m));
    }
    let mut term = vec![0.; n];
    let bound = 0.1 * dot(r, r);
    for (i, a) in centered.chunks_exact(n).enumerate() {
        for (j, b) in centered[..(i + 1) * n].chunks_exact(n).enumerate() {
            for c in centered[..(j + 1) * n].chunks_exact(n) {
                for k in 0..n {
                    term[k] = a[k] * b[k] * c[k];
                }
                if dot(r, &term).powi(2) > bound * dot(&term, &term) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(3..=12).contains(&d) || n < 48 {
        return None;
    }
    let mut bank = Bank::new(x, y);
    if let Some(law) = carriers(&mut bank) {
        return Some(law);
    }
    if let Some(law) = lifts::envelope(&bank) {
        return Some(law);
    }
    let mut axes: Vec<_> = (0..d).collect();
    rank_axes(&bank, &mut axes);
    axes.truncate(8);
    let poly = polynomials(&axes, 2);
    let rows = n.min(poly.len() + 96);
    let mut qr = Span::new(rows, 2 * poly.len(), false);
    for &t in &poly {
        qr.push(&bank, t);
    }
    qr.residual(&bank, Y)?;
    let var = 1. - qr.coeff[0].powi(2);
    let frac = dot(&qr.v, &qr.v) / var;
    if frac < 1e-20 {
        return qr.dependence(&bank, Y);
    }
    if frac >= 0.2
        && var > 0.
        && let Some(law) = oscillation(&mut bank, &mut qr)
    {
        return Some(law);
    }
    if frac >= 0.4 {
        // A pole can make the explicit trend look like noise even when
        // y times a short polynomial lies exactly in its span.
        if n >= 2 * poly.len() + 16 {
            for &t in &poly {
                if let Some(e) = qr.push(&bank, t.other()) {
                    return Some(e);
                }
            }
        }
        return None;
    }
    if !(0. ..0.4).contains(&frac) {
        return None;
    }
    if frac < 0.06
        && let Some(law) = lifts::differences(&mut bank)
    {
        return Some(law);
    }
    if frac < 0.25 && (y.iter().all(|v| *v > 0.) || y.iter().all(|v| *v < 0.)) {
        if let Some(law) = harmonic(&mut bank, &axes, true) {
            return Some(law);
        }
        if frac < 0.015
            && let Some(law) = lifts::radial(&mut bank, &axes)
        {
            return Some(law);
        }
    }
    let cubic = n >= 100 && (frac < 0.0001 || cubic_signal(&bank, &axes, &qr.v));
    if frac < 0.2
        && let Some(law) = oscillation(&mut bank, &mut qr)
    {
        return Some(law);
    }
    if cubic {
        let cubic = polynomials(&axes, 3);
        if cubic.len() + 32 <= n {
            let mut space = Span::new(n.min(cubic.len() + 96), cubic.len() + 6, false);
            for t in cubic {
                space.push(&bank, t);
            }
            if let Some(e) = oscillation(&mut bank, &mut space) {
                return Some(e);
            }
            let start = bank.atoms.len();
            if let Some(e) = extend(&mut bank, &mut space, &axes) {
                return Some(e);
            }
            bank.rewind(start);
        }
    }
    harmonic(&mut bank, &axes, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize, d: usize, mut state: u64, scale: f64) -> Mat {
        Mat::from_fn(n, d, |_, _| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            scale * (2. * (state >> 11) as f64 / (1u64 << 53) as f64 - 1.)
        })
    }

    fn extrapolate(x: &Mat, probe: &Mat, f: impl Fn(&[f64]) -> f64) {
        let y: Vec<_> = x.row_iter().map(&f).collect();
        let e = propose(x, &y).expect("no relation");
        let predicted = predict(&e, &Columns::new(probe)).unwrap();
        for (z, row) in predicted.iter().zip(probe.row_iter()) {
            let actual = f(row);
            assert!((actual - z).abs() <= 2e-8 * (actual.abs() + 1e-4), "{e}: {actual} vs {z}");
        }
    }

    #[test]
    fn unknown_frequency_product_envelope_on_permuted_axes() {
        let x = sample(350, 8, 41, 1.4);
        let probe = sample(97, 8, 17, 2.4);
        for [a, b, c, d, e] in [[7, 5, 2, 0, 3], [4, 1, 0, 7, 6]] {
            extrapolate(&x, &probe, |z| 3.125 * z[a] - 1.43 * z[b] * z[c] + z[c] * z[d] * (2.137 * z[e] + 0.28).sin());
        }
    }

    #[test]
    fn implicit_square_does_not_discard_rare_sign() {
        let x = sample(300, 6, 51, 1.);
        let f = |z: &[f64]| ((5.7 + 1.8 * z[3] + 0.43 * z[1] * z[5] * (2. * z[0]).sin()) / (2. + 0.62 * z[4])).sqrt();
        extrapolate(&x, &sample(55, 6, 34, 1.5), f);
        let mut y: Vec<_> = x.row_iter().map(f).collect();
        y[299] = -y[299];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn phase_nodes_and_crossed_cubic_terms() {
        let x = sample(312, 7, 113, 1.7);
        let f = |z: &[f64]| {
            let t = z[2] + z[6];
            t.sin() * (9. - 0.5 * z[1] * z[3] * z[4] + z[0] * z[1] * t.cos()) / (2.5 + 0.8 * z[4] * t.cos().powi(2))
        };
        extrapolate(&x, &sample(60, 7, 17, 2.2), f);
        extrapolate(&sample(112, 7, 227, 1.6), &sample(86, 7, 339, 2.), f);
    }

    #[test]
    fn coupled_phase_powers_with_independent_signs() {
        let inputs = |seed, span| {
            let x = sample(256, 6, seed, span);
            Mat::from_fn(256, 6, |i, j| if j == 4 { x[(i, j)] + 2.4 } else { x[(i, j)] })
        };
        extrapolate(&inputs(115, 2.1), &inputs(555, 2.25), |v| -0.75 * v[0] * (v[2] * v[3]).cos().powi(2) * (2. * v[1]).sin() / v[4].powi(3));
    }

    #[test]
    fn signed_binomial_with_continuous_ratio_and_nuisance_units() {
        let data = |seed, s| {
            let u = sample(256, 6, seed, s);
            Mat::from_fn(u.rows(), u.cols(), |i, j| match j {
                1 => 1. + 0.04 * u[(i, j)],
                3 => 1e7 * (1. + 0.02 * u[(i, j)]),
                5 => 1e-6 * (1. + 0.015 * u[(i, j)]),
                _ => u[(i, j)],
            })
        };
        extrapolate(&data(13, 2.), &data(71, 3.), |z| (z[0] * z[2] - 0.3167 * z[1]) * z[3].powi(3) * z[5].powi(4));
    }

    #[test]
    fn learned_radial_scale_not_a_fixed_coefficient_law() {
        let data = |seed, s| {
            let u = sample(275, 4, seed, s);
            Mat::from_fn(u.rows(), u.cols(), |i, j| if j % 2 == 0 { 1.2 + u[(i, j)] } else { u[(i, j)] })
        };
        extrapolate(&data(92, 0.4), &data(72, 0.55), |z| {
            let warp = |x: f64| {
                let r = (1. + 0.0071 * x * x).sqrt();
                (x / r, x * x / (r * (1. + r)))
            };
            let (a, u) = warp(z[2]);
            let (b, v) = warp(z[0]);
            ((4.7 + 0.25 * u * v + 1.14 * a * a) / (3.4 + 0.6 * b * b + 0.57 * a * b * z[3].sin())).sqrt()
        });
    }

    #[test]
    fn wave_can_dominate_the_trend() {
        extrapolate(&sample(360, 5, 751, 1.8), &sample(80, 5, 93, 2.8), |z| 0.047 * z[1] + z[4] * (4.031 * z[3] - 0.79).cos());
    }

    #[test]
    fn quotient_can_have_poles_hidden_by_irrelevant_axes() {
        let f = |z: &[f64]| (z[4] * z[1] - 0.9 * z[0] + 1.6) / (z[2] - 0.77 * z[5] + 0.08);
        extrapolate(&sample(315, 7, 45, 1.8), &sample(117, 7, 815, 2.8), f);
    }

    #[test]
    fn cross_only_signal_survives_eight_dummy_axes() {
        extrapolate(&sample(321, 12, 961, 2.), &sample(107, 12, 117, 3.), |z| 1.91 * z[11] * z[3] + 1.73 * z[8] * z[1] + 0.94);
    }
}
