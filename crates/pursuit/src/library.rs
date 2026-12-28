use eqfind_core::iter::combinations;
use std::borrow::Cow;

use eqfind_core::linalg::{axpy, dot, max_abs, mean, pairwise_sum};
use eqfind_core::{Columns, Expr, Mat};

use crate::support::{self, argmax_abs, max, min, norm_along};

pub type Term = (usize, f64);

fn number(a: f64) -> Expr {
    let nearest = a.round_ties_even();
    if (a - nearest).abs() < 2e-13 && a.abs() > 0.5 && nearest.abs() < 1e38 { Expr::int(nearest as i128) } else { Expr::float(a) }
}

pub fn terms(ix: &[usize], coef: &[f64], off: f64) -> Vec<Term> {
    std::iter::once((0, off)).chain(ix.iter().copied().zip(coef.iter().copied())).filter(|(_, a)| *a != 0.).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Join {
    Sum,
    Difference,
    Product,
    Squares,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guard {
    Plain,
    Negated,
    Absolute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outer {
    Sin,
    Cos,
    Reciprocal,
    Log,
    Sqrt,
}

#[derive(Clone, Debug)]
enum Leaf {
    Ready(Expr),
    Pair { i: usize, j: usize, join: Join, guard: Guard, outer: Outer },
}

struct Builder {
    n: usize,
    d: usize,
    carriers: usize,
    leaves: Vec<Leaf>,
    terms: Vec<Vec<usize>>,
    bank: Vec<f64>,
    extras: Vec<usize>,
    oscillators: Vec<usize>,
}

impl Builder {
    fn gate(&mut self, a: &[f64], leaf: Leaf, degree: usize, exclude: Option<usize>, harmonic: bool) {
        if !a.iter().all(|v| v.is_finite()) || max(a) == min(a) {
            return;
        }
        let j = self.leaves.len();
        self.leaves.push(leaf);
        self.extras.push(self.terms.len());
        if harmonic {
            self.oscillators.push(self.terms.len());
        }
        let stop = [1, 1 + self.d, self.carriers][degree];
        for i in 0..stop {
            if exclude.is_some_and(|e| self.terms[i].contains(&e)) {
                continue;
            }
            let mut term = self.terms[i].clone();
            term.push(j);
            self.terms.push(term);
            if i == 0 {
                self.bank.extend_from_slice(a);
            } else {
                let at = i * self.n;
                for (r, &v) in a.iter().enumerate() {
                    self.bank.push(self.bank[at + r] * v);
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Library {
    pub x: Mat,
    pub s: Vec<Expr>,
    leaves: Vec<Leaf>,
    terms: Vec<Vec<usize>>,
    pub bank: Mat,
    pub(crate) center: Vec<f64>,
    pub(crate) design: Mat,
    pub(crate) scale: Vec<f64>,
    pub carriers: usize,
    pub cubic: usize,
    pub extras: Vec<usize>,
    pub(crate) laurent: Vec<usize>,
    pub(crate) oscillators: Vec<usize>,
    pub(crate) mixed: Vec<usize>,
    pub unary_count: usize,
    pub(crate) signs: Mat,
    pub(crate) logv: Mat,
}

impl Library {
    pub fn new(x: &Mat, seeds: &[Expr]) -> Library {
        let (n, d) = x.shape();
        let s = Expr::inputs(d);
        let columns = Columns::new(x);
        let mut build = Builder {
            n,
            d,
            carriers: 0,
            leaves: s.iter().cloned().map(Leaf::Ready).collect(),
            terms: vec![Vec::new()],
            bank: vec![1.; n],
            extras: Vec::new(),
            oscillators: Vec::new(),
        };
        let mut cubic = 0;
        let mut start = 1;
        for k in 1..6 {
            let previous = start;
            start = build.terms.len();
            if k == 1 {
                for j in 0..d {
                    build.terms.push(vec![j]);
                    build.bank.extend_from_slice(columns.col(j));
                }
            } else {
                for i in previous..start {
                    for j in build.terms[i][k - 2]..d {
                        let mut term = build.terms[i].clone();
                        term.push(j);
                        build.terms.push(term);
                        let at = i * n;
                        for (r, &v) in columns.col(j).iter().enumerate() {
                            build.bank.push(build.bank[at + r] * v);
                        }
                    }
                }
            }
            if k == 2 {
                build.carriers = build.terms.len();
            }
            if k == 3 {
                cubic = build.terms.len();
            }
        }
        let carriers = build.carriers;
        let column = |f: &dyn Fn(f64) -> f64, v: &[f64]| v.iter().map(|&x| f(x)).collect::<Vec<f64>>();
        let ready = |e: Expr| Leaf::Ready(e);
        let mut laurent: Vec<usize> = (0..carriers).collect();
        for (i, t) in s.iter().enumerate() {
            let v = columns.col(i);
            let positive = min(v) >= 0.;
            let u = if positive { t.clone() } else { t.abs() };
            let first = build.terms.len();
            build.gate(&column(&|x| 1. / x, v), ready(1 / t), 2, Some(i), false);
            build.gate(&column(&|x| 1. / (x * x), v), ready(1 / t.powi(2)), 1, Some(i), false);
            build.gate(&column(&|x| x.abs().ln(), v), ready(u.log()), 1, None, false);
            build.gate(&column(&|x| x.abs().sqrt(), v), ready(u.sqrt()), 1, None, false);
            build.gate(&column(&|x| 1. / x.abs().sqrt(), v), ready(1 / u.sqrt()), 1, positive.then_some(i), false);
            laurent.extend((first..build.terms.len()).filter(|&j| build.terms[j].len() <= 2));
            build.gate(&column(&f64::sin, v), ready(t.sin()), 2, None, true);
            build.gate(&column(&f64::cos, v), ready(t.cos()), 2, None, true);
            build.gate(&column(&f64::exp, v), ready(t.exp()), 1, None, false);
            build.gate(&column(&|x| (-x).exp(), v), ready((-t).exp()), 1, None, false);
        }
        let unary_count = build.extras.len();
        for pair in combinations(d, 2) {
            let (i, j) = (pair[0], pair[1]);
            let (a, b) = (columns.col(i), columns.col(j));
            let joined = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).map(|(&p, &q)| f(p, q)).collect::<Vec<f64>>();
            for (v, join) in [(joined(&|p, q| p + q), Join::Sum), (joined(&|p, q| p - q), Join::Difference), (joined(&|p, q| p * q), Join::Product)] {
                let leaf = |outer| Leaf::Pair { i, j, join, guard: Guard::Plain, outer };
                build.gate(&column(&f64::sin, &v), leaf(Outer::Sin), 0, None, false);
                build.gate(&column(&f64::cos, &v), leaf(Outer::Cos), 0, None, false);
            }
            for (v, join) in [(joined(&|p, q| p + q), Join::Sum), (joined(&|p, q| p - q), Join::Difference), (joined(&|p, q| p * p + q * q), Join::Squares)] {
                build.gate(&column(&|x| 1. / x, &v), Leaf::Pair { i, j, join, guard: Guard::Plain, outer: Outer::Reciprocal }, 0, None, false);
                let guard = if min(&v) < 0. { if max(&v) < 0. { Guard::Negated } else { Guard::Absolute } } else { Guard::Plain };
                build.gate(&column(&|x| x.abs().ln(), &v), Leaf::Pair { i, j, join, guard, outer: Outer::Log }, 0, None, false);
                build.gate(&column(&|x| x.abs().sqrt(), &v), Leaf::Pair { i, j, join, guard, outer: Outer::Sqrt }, 0, None, false);
            }
        }
        for expr in seeds {
            if !expr.is_constant() {
                build.gate(&columns.eval(expr), ready(expr.clone()), 1, None, false);
            }
        }
        let Builder { leaves, terms, bank, extras, oscillators, .. } = build;
        let rows = terms.len();
        let bank = Mat::from_vec(rows, n, bank);
        let center: Vec<f64> = bank.row_iter().map(mean).collect();
        let mut design = bank.clone();
        let mut scale = Vec::with_capacity(rows);
        let mut good = Vec::with_capacity(rows);
        let mut squares = Vec::with_capacity(n);
        for (i, &middle) in center.iter().enumerate() {
            let row = design.row_mut(i);
            row.iter_mut().for_each(|v| *v -= middle);
            let length = norm_along(row, &mut squares);
            let peak = max_abs(bank.row(i));
            let usable = length > 1e-12 * peak && length.is_finite();
            if usable {
                row.iter_mut().for_each(|v| *v /= length);
            } else {
                row.fill(0.);
            }
            scale.push(if usable { length } else { 1. });
            good.push(usable);
        }
        let mixed = (extras.first().copied().unwrap_or(rows)..rows).filter(|&i| terms[i].len() <= 2 && good[i]).collect();
        let extras = extras.into_iter().filter(|&i| good[i]).collect();
        let mut signs = Mat::zeros(carriers - 1, n);
        let mut logv = Mat::zeros(carriers - 1, n);
        for i in 1..carriers {
            let v = bank.row(i);
            signs.row_mut(i - 1).iter_mut().zip(v).for_each(|(o, &x)| *o = support::sign(x));
            let row = logv.row_mut(i - 1);
            row.iter_mut().zip(v).for_each(|(o, &x)| *o = x.abs().ln());
            let middle = mean(row);
            row.iter_mut().for_each(|o| *o -= middle);
            let length = norm_along(row, &mut squares);
            row.iter_mut().for_each(|o| *o /= length);
        }
        Library { x: x.clone(), s, leaves, terms, bank, center, design, scale, carriers, cubic, extras, laurent, oscillators, mixed, unary_count, signs, logv }
    }

    pub(crate) fn rows(&self) -> usize {
        self.x.rows()
    }

    fn atom(&self, leaf: usize) -> Expr {
        match &self.leaves[leaf] {
            Leaf::Ready(e) => e.clone(),
            &Leaf::Pair { i, j, join, guard, outer } => {
                let (s, t) = (&self.s[i], &self.s[j]);
                let inner = match join {
                    Join::Sum => s + t,
                    Join::Difference => s - t,
                    Join::Product => s * t,
                    Join::Squares => s * s + t * t,
                };
                let inner = match guard {
                    Guard::Plain => inner,
                    Guard::Negated => -inner,
                    Guard::Absolute => inner.abs(),
                };
                match outer {
                    Outer::Sin => inner.sin(),
                    Outer::Cos => inner.cos(),
                    Outer::Reciprocal => 1 / inner,
                    Outer::Log => inner.log(),
                    Outer::Sqrt => inner.sqrt(),
                }
            }
        }
    }

    pub(crate) fn linear(&self, terms: &[Term]) -> Vec<f64> {
        let mut out = vec![0.; self.rows()];
        for &(i, a) in terms {
            out.iter_mut().zip(self.bank.row(i)).for_each(|(o, &v)| *o += a * v);
        }
        out
    }

    pub fn linear_expr(&self, terms: &[Term]) -> Expr {
        let mut total = Expr::zero();
        for &(i, a) in terms {
            let mut product = Expr::one();
            for &j in &self.terms[i] {
                product = product * self.atom(j);
            }
            total = total + number(a) * product;
        }
        total
    }

    pub fn pursuit<'a>(&'a self, z: &Mat, depth: usize, width: Option<usize>) -> Pursuit<'a> {
        let mu: Vec<_> = z.row_iter().map(mean).collect();
        let mut r = z.clone();
        for (i, &center) in mu.iter().enumerate() {
            r.row_mut(i).iter_mut().for_each(|v| *v -= center);
        }
        let mut pursuit = self.sweep(depth, width);
        pursuit.target(r, mu);
        pursuit
    }

    pub(crate) fn sweep(&self, depth: usize, width: Option<usize>) -> Pursuit<'_> {
        let head = match width {
            Some(w) if w < self.design.rows() => Cow::Owned(self.design.slice_rows(0, w)),
            _ => Cow::Borrowed(&self.design),
        };
        let rows = head.rows();
        Pursuit {
            lib: self,
            head,
            depth,
            k: 0,
            mu: Vec::new(),
            r: Mat::zeros(0, 0),
            ss: Vec::new(),
            ix: Vec::new(),
            q: Vec::new(),
            tri: Vec::new(),
            scores: Vec::new(),
            head_t: Mat::zeros(0, 0),
            finite_design: false,
            products: Mat::zeros(0, 0),
            slack: Vec::new(),
            mix: Vec::new(),
            reach: Vec::new(),
            gram: vec![None; rows],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prefix {
    pub loss: Vec<f64>,
    pub ix: Vec<Vec<usize>>,
    pub coef: Vec<Vec<f64>>,
    pub off: Vec<f64>,
}

pub struct Pursuit<'a> {
    lib: &'a Library,
    head: Cow<'a, Mat>,
    depth: usize,
    k: usize,
    mu: Vec<f64>,
    r: Mat,
    ss: Vec<f64>,
    ix: Vec<usize>,
    q: Vec<f64>,
    tri: Vec<f64>,
    scores: Vec<f64>,
    head_t: Mat,
    finite_design: bool,
    products: Mat,
    slack: Vec<f64>,
    mix: Vec<f64>,
    reach: Vec<f64>,
    gram: Vec<Option<Vec<f64>>>,
}

impl Pursuit<'_> {
    pub(crate) fn target(&mut self, centered: Mat, mu: Vec<f64>) {
        let (count, m) = centered.shape();
        let depth = self.depth;
        self.k = 0;
        self.mu = mu;
        self.ss.clear();
        self.ss.extend(centered.row_iter().map(|row| dot(row, row)));
        self.r = centered;
        self.ix.resize(count * depth, 0);
        self.q.resize(count * depth * m, 0.);
        self.tri.resize(count * depth * depth, 0.);
        self.scores.resize(count * depth, 0.);
        self.slack.resize(count, 0.);
        self.mix.resize(count * depth * depth, 0.);
        self.reach.resize(count * depth * depth, 0.);
    }

    const SHORTLIST: usize = 16;

    fn rounding(&self) -> f64 {
        4. * (self.r.cols() + 32) as f64 * f64::EPSILON
    }

    fn select(&mut self) -> Vec<usize> {
        let count = self.r.rows();
        if self.k > 0 {
            return (0..count).map(|t| self.pick(t)).collect();
        }
        if self.head_t.rows() == 0 {
            self.head_t = self.head.t();
            self.finite_design = self.head_t.is_finite();
        }
        self.products = if self.finite_design && self.r.is_finite() { self.r.matmul(&self.head_t) } else { support::matmul(&self.r, &self.head_t) };
        let unit = self.rounding();
        self.slack.iter_mut().zip(&self.ss).for_each(|(slack, ss)| *slack = unit * ss.sqrt());
        self.products.row_iter().map(argmax_abs).collect()
    }

    fn pick(&mut self, t: usize) -> usize {
        let residual = self.r.row(t);
        let estimates = self.products.row(t);
        let (blocks, tail) = estimates.as_chunks::<8>();
        let mut peaks = [0u64; 8];
        for block in blocks {
            for (p, value) in peaks.iter_mut().zip(block) {
                *p = (*p).max(value.abs().to_bits());
            }
        }
        let bits = tail.iter().map(|x| x.abs().to_bits()).chain(peaks).max().unwrap();
        let peak = f64::from_bits(bits);
        if peak.is_finite() && self.slack[t].is_finite() {
            let floor = peak - 2. * self.slack[t];
            let mut best: Option<(usize, f64)> = None;
            let mut tried = 0;
            for (i, &c) in estimates.iter().enumerate() {
                if c.abs() < floor {
                    continue;
                }
                tried += 1;
                if tried > Self::SHORTLIST {
                    best = None;
                    break;
                }
                let exact = dot(self.head.row(i), residual).abs();
                if best.is_none_or(|(_, held)| exact > held || (exact.is_nan() && !held.is_nan())) {
                    best = Some((i, exact));
                }
            }
            if let Some((i, _)) = best {
                if cfg!(feature = "audit") {
                    let all: Vec<f64> = self.head.row_iter().map(|row| dot(row, residual)).collect();
                    assert_eq!(i, argmax_abs(&all), "the estimates of target {t} excluded the row of the largest product");
                }
                return i;
            }
        }
        let exact = self.head.matvec(residual);
        self.slack[t] = self.rounding() * dot(residual, residual).sqrt();
        self.products.row_mut(t).copy_from_slice(&exact);
        argmax_abs(&exact)
    }
}

impl Iterator for Pursuit<'_> {
    type Item = Prefix;

    fn next(&mut self) -> Option<Prefix> {
        let (k, depth) = (self.k, self.depth);
        if k >= depth {
            return None;
        }
        let lib = self.lib;
        let (count, m) = self.r.shape();
        let chosen = self.select();
        let estimating = k + 1 < depth;
        if estimating {
            let mut fresh: Vec<usize> = chosen.iter().copied().filter(|&a| self.gram[a].is_none()).collect();
            fresh.sort_unstable();
            fresh.dedup();
            if !fresh.is_empty() {
                let selected = lib.design.select_rows(&fresh);
                let products = if self.finite_design { selected.matmul(&self.head_t) } else { support::matmul(&selected, &self.head_t) };
                for (row, &a) in products.row_iter().zip(&fresh) {
                    self.gram[a] = Some(row.to_vec());
                }
            }
        }
        let unit = self.rounding();
        let mut prefix =
            Prefix { loss: Vec::with_capacity(count), ix: Vec::with_capacity(count), coef: Vec::with_capacity(count), off: Vec::with_capacity(count) };
        let mut v = vec![0.; m];
        let mut shadow = vec![0.; m];
        let mut squares = Vec::with_capacity(m);
        let mut products = Vec::with_capacity(depth);
        for t in 0..count {
            self.ix[t * depth + k] = chosen[t];
            v.copy_from_slice(lib.design.row(chosen[t]));
            let q = &mut self.q[t * depth * m..(t + 1) * depth * m];
            let tri = &mut self.tri[t * depth * depth..(t + 1) * depth * depth];
            if k > 0 {
                shadow.fill(0.);
                for j in 0..k {
                    let basis = &q[j * m..(j + 1) * m];
                    let a = dot(basis, &v);
                    tri[j * depth + k] = a;
                    shadow.iter_mut().zip(basis).for_each(|(s, &b)| *s += b * a);
                }
                v.iter_mut().zip(&shadow).for_each(|(x, s)| *x -= s);
            }
            let mut length = norm_along(&v, &mut squares);
            let dependent = length < 1e-8;
            if dependent {
                v.fill(0.);
                length = 1.;
            }
            tri[k * depth + k] = length;
            v.iter_mut().for_each(|x| *x /= length);
            q[k * m..(k + 1) * m].copy_from_slice(&v);
            let r = self.r.row_mut(t);
            let score = dot(r, &v);
            self.scores[t * depth + k] = score;
            r.iter_mut().zip(&v).for_each(|(x, &b)| *x -= score * b);
            if estimating {
                let mix = &mut self.mix[t * depth * depth..(t + 1) * depth * depth];
                let reach = &mut self.reach[t * depth * depth..(t + 1) * depth * depth];
                for l in 0..=k {
                    let (mut weight, mut size) = (if l == k { -1. } else { 0. }, if l == k { 1. } else { 0. });
                    for j in l..k {
                        weight += tri[j * depth + k] * mix[l * depth + j];
                        size += tri[j * depth + k].abs() * reach[l * depth + j];
                    }
                    (mix[l * depth + k], reach[l * depth + k]) = if dependent { (0., 0.) } else { (-weight / length, size / length) };
                }
                let estimates = self.products.row_mut(t);
                let mut size = 0.;
                for l in 0..=k {
                    let along = self.gram[self.ix[t * depth + l]].as_deref().expect("the products of a selected row");
                    axpy(-score * mix[l * depth + k], along, estimates);
                    size += reach[l * depth + k];
                }
                self.slack[t] += unit * (score.abs() * (1. + 2. * size) + self.ss[t].sqrt());
            }
            let mut coef = self.scores[t * depth..t * depth + k + 1].to_vec();
            for col in (0..=k).rev() {
                coef[col] /= tri[col * depth + col];
                let pivot = coef[col];
                for row in 0..col {
                    coef[row] -= pivot * tri[row * depth + col];
                }
            }
            let sel = self.ix[t * depth..t * depth + k + 1].to_vec();
            coef.iter_mut().zip(&sel).for_each(|(c, &i)| *c /= lib.scale[i]);
            products.clear();
            products.extend(coef.iter().zip(&sel).map(|(c, &i)| lib.center[i] * c));
            prefix.off.push(self.mu[t] - pairwise_sum(&products));
            prefix.loss.push(dot(r, r) / self.ss[t]);
            prefix.ix.push(sel);
            prefix.coef.push(coef);
        }
        self.k += 1;
        Some(prefix)
    }
}
