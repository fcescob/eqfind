use std::hash::{Hash, Hasher};

use eqfind_core::linalg::{dot, mean, pairwise_sum};
use eqfind_core::{Expr, Mat};

use crate::library::{Library, Term, terms};
use crate::support::{PursuitError, argsort, max, maximum, min, norm, power, sign};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Wave {
    Exp,
    Sin,
    Cos,
}

#[derive(Clone, Debug)]
pub(crate) enum Step {
    Add(Vec<Term>),
    Mul(usize),
    Pow { sign: i64, p: i64, q: i64 },
    Log(i64),
    Den(Vec<Term>),
    Product(usize, usize, f64),
    Monomial(Vec<i64>),
    Scaled { sign: i64, power: i64, rate: f64 },
    Apply(Wave, i64),
}

fn key(x: f64) -> u64 {
    if x == 0. { 0 } else { x.to_bits() }
}

impl PartialEq for Step {
    fn eq(&self, other: &Step) -> bool {
        let same = |a: &[Term], b: &[Term]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.0 == y.0 && x.1 == y.1);
        match (self, other) {
            (Step::Add(a), Step::Add(b)) | (Step::Den(a), Step::Den(b)) => same(a, b),
            (Step::Mul(a), Step::Mul(b)) => a == b,
            (Step::Pow { sign: a, p: b, q: c }, Step::Pow { sign: x, p: y, q: z }) => (a, b, c) == (x, y, z),
            (Step::Log(a), Step::Log(b)) => a == b,
            (Step::Product(a, b, c), Step::Product(x, y, z)) => a == x && b == y && c == z,
            (Step::Monomial(a), Step::Monomial(b)) => a == b,
            (Step::Scaled { sign: a, power: b, rate: c }, Step::Scaled { sign: x, power: y, rate: z }) => a == x && b == y && c == z,
            (Step::Apply(a, b), Step::Apply(x, y)) => a == x && b == y,
            _ => false,
        }
    }
}

impl Eq for Step {}

impl Hash for Step {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Step::Add(t) | Step::Den(t) => t.iter().for_each(|(i, a)| (i, key(*a)).hash(state)),
            Step::Mul(i) => i.hash(state),
            Step::Pow { sign, p, q } => (sign, p, q).hash(state),
            Step::Log(b) => b.hash(state),
            Step::Product(i, j, b) => (i, j, key(*b)).hash(state),
            Step::Monomial(p) => p.hash(state),
            Step::Scaled { sign, power, rate } => (sign, power, key(*rate)).hash(state),
            Step::Apply(f, b) => (f, b).hash(state),
        }
    }
}

pub(crate) type Path = Vec<Step>;

pub(crate) fn extended(path: &[Step], step: Step) -> Path {
    let mut out = Vec::with_capacity(path.len() + 1);
    out.extend_from_slice(path);
    out.push(step);
    out
}

#[derive(Clone, Debug)]
pub(crate) struct Chart {
    pub(crate) z: Vec<f64>,
    pub(crate) path: Path,
}

enum Value {
    Zero(f64),
    Scalar(f64),
    Rows(Vec<f64>),
}

impl Value {
    fn map(self, f: impl Fn(f64) -> f64) -> Value {
        match self {
            Value::Zero(a) | Value::Scalar(a) => Value::Scalar(f(a)),
            Value::Rows(mut rows) => {
                rows.iter_mut().for_each(|a| *a = f(*a));
                Value::Rows(rows)
            }
        }
    }

    fn zip(self, other: &[f64], f: impl Fn(f64, f64) -> f64) -> Value {
        match self {
            Value::Zero(a) | Value::Scalar(a) => Value::Rows(other.iter().map(|&b| f(a, b)).collect()),
            Value::Rows(mut rows) => {
                rows.iter_mut().zip(other).for_each(|(a, &b)| *a = f(*a, b));
                Value::Rows(rows)
            }
        }
    }
}

fn monomial(x: &Mat, powers: &[i64]) -> Vec<f64> {
    x.row_iter().map(|row| row.iter().zip(powers).fold(1., |acc, (&v, &p)| acc * v.powf(p as f64 * 0.5))).collect()
}

pub(crate) fn replay_error(lib: &Library, path: &[Step], fit: &[Term], y: &[f64]) -> Result<f64, PursuitError> {
    let mut a = if fit.is_empty() { Value::Zero(0.) } else { Value::Rows(lib.linear(fit)) };
    for step in path.iter().rev() {
        if let Value::Zero(zero) = a {
            match step {
                Step::Add(b) if b.is_empty() => continue,
                &Step::Pow { sign, p, q } => {
                    let e = p as f64 / q as f64;
                    if e < 0. {
                        return Err(PursuitError::Arithmetic("zero to a negative power"));
                    }
                    a = Value::Zero(sign as f64 * zero.powf(e));
                    continue;
                }
                _ => {}
            }
        }
        a = match step {
            Step::Add(b) if b.is_empty() => a.map(|v| v + 0.),
            Step::Add(b) => a.zip(&lib.linear(b), |v, w| v + w),
            &Step::Mul(b) => a.zip(lib.bank.row(b), |v, w| v * (0. + w)),
            &Step::Pow { sign, p, q } => {
                let (s, e) = (sign as f64, p as f64 / q as f64);
                a.map(|v| s * power(v, e))
            }
            &Step::Log(b) => a.map(|v| b as f64 * v.ln()),
            Step::Den(b) => a.zip(&lib.linear(b), |v, w| v / w),
            &Step::Product(i, j, b) => {
                let gate: Vec<f64> = lib.bank.row(i).iter().zip(lib.bank.row(j)).map(|(&g, &m)| (0. + b * g) * (0. + m)).collect();
                a.zip(&gate, |v, w| v + w)
            }
            Step::Monomial(b) => a.zip(&monomial(&lib.x, b), |v, w| v * w),
            &Step::Scaled { sign, power: 0, rate } => {
                let (s, e) = (sign as f64, 1. / rate);
                a.map(|v| s * power(v, e))
            }
            &Step::Scaled { sign, power: root, rate } => {
                let (s, e) = (sign as f64, 1. / root as f64);
                a.map(|v| s * power(v.ln() / rate, e))
            }
            &Step::Apply(wave, b) => {
                let s = b as f64;
                match wave {
                    Wave::Exp => a.map(|v| s * v.exp()),
                    Wave::Sin => a.map(|v| s * v.sin()),
                    Wave::Cos => a.map(|v| s * v.cos()),
                }
            }
        };
    }
    let squares: Vec<f64> = match &a {
        Value::Zero(p) | Value::Scalar(p) => y.iter().map(|v| (v - p) * (v - p)).collect(),
        Value::Rows(rows) => y.iter().zip(rows).map(|(v, p)| (v - p) * (v - p)).collect(),
    };
    Ok(pairwise_sum(&squares) / squares.len() as f64)
}

pub(crate) fn replay_expr(lib: &Library, path: &[Step], fit: &[Term]) -> Expr {
    let mut a = lib.linear_expr(fit);
    for step in path.iter().rev() {
        a = match step {
            Step::Add(b) => a + lib.linear_expr(b),
            &Step::Mul(b) => a * lib.linear_expr(&[(b, 1.)]),
            &Step::Pow { sign, p, q } => sign * a.powr(p as i128, q as i128),
            &Step::Log(b) => b * a.log(),
            Step::Den(b) => a / lib.linear_expr(b),
            &Step::Product(i, j, b) => a + lib.linear_expr(&[(i, b)]) * lib.linear_expr(&[(j, 1.)]),
            Step::Monomial(b) => {
                let mut product = Expr::one();
                for (x, &p) in lib.s.iter().zip(b) {
                    if p != 0 {
                        product = product * x.powr(p as i128, 2);
                    }
                }
                a * product
            }
            &Step::Scaled { sign, power: 0, rate } => sign * a.pow(&Expr::float(1. / rate)),
            &Step::Scaled { sign, power: root, rate } => sign * (a.log() / Expr::float(rate)).powr(1, root as i128),
            &Step::Apply(wave, b) => {
                b * match wave {
                    Wave::Exp => a.exp(),
                    Wave::Sin => a.sin(),
                    Wave::Cos => a.cos(),
                }
            }
        };
    }
    a
}

pub(crate) fn links(c: &Chart, known: &mut dyn FnMut(&[Step]) -> bool, out: &mut Vec<Chart>) {
    let mut offer = |step: Option<Step>, f: &dyn Fn(f64) -> f64| {
        let path = match step {
            Some(step) => extended(&c.path, step),
            None => c.path.clone(),
        };
        if !known(&path) {
            out.push(Chart { z: c.z.iter().map(|&v| f(v)).collect(), path });
        }
    };
    offer(None, &|v| v);
    let (lo, hi) = (min(&c.z), max(&c.z));
    let same = lo >= 0. || hi <= 0.;
    let sign: i64 = if hi <= 0. { -1 } else { 1 };
    let s = sign as f64;
    if same {
        for (p, q) in [(1, 2), (1, 4), (2, 1), (3, 1), (-1, 2), (-1, 4)] {
            let e = q as f64 / p as f64;
            offer(Some(Step::Pow { sign, p, q }), &|v| power(s * v, e));
        }
        offer(Some(Step::Apply(Wave::Exp, sign)), &|v| (s * v).ln());
    } else {
        offer(Some(Step::Pow { sign: 1, p: 3, q: 1 }), &f64::cbrt);
    }
    offer(Some(Step::Pow { sign: 1, p: -1, q: 1 }), &|v| 1. / v);
    if lo > -80. && hi < 80. {
        for b in [1i64, -1] {
            offer(Some(Step::Log(b)), &|v| (b as f64 * v).exp());
        }
    }
    if lo >= -1. && hi <= 1. {
        offer(Some(Step::Apply(Wave::Sin, 1)), &f64::asin);
        offer(Some(Step::Apply(Wave::Cos, 1)), &f64::acos);
    }
}

pub(crate) fn envelopes(lib: &Library, c: &Chart, out: &mut Vec<Chart>) {
    out.push(c.clone());
    if c.z.iter().all(|v| *v == 0.) {
        return;
    }
    let n = c.z.len();
    let mut t: Vec<f64> = c.z.iter().map(|v| v.abs().ln()).collect();
    let middle = mean(&t);
    t.iter_mut().for_each(|v| *v -= middle);
    let length = norm(&t);
    let signs: Vec<f64> = c.z.iter().map(|&v| sign(v)).collect();
    let corr: Vec<f64> = lib.logv.row_iter().map(|row| dot(row, &t) / length).collect();
    let agree: Vec<f64> = lib.signs.row_iter().map(|row| dot(row, &signs).abs() / n as f64).collect();
    let evidence: Vec<f64> = corr.iter().zip(&agree).map(|(&a, &b)| maximum(a, b - 0.5)).collect();
    let negated: Vec<f64> = evidence.iter().map(|v| -v).collect();
    let balance = mean(&signs).abs();
    for &i in argsort(&negated).iter().take(4) {
        if evidence[i] > 0.25 && (corr[i] > 0.15 || (agree[i] > 0.98 && agree[i] > balance)) {
            let z = c.z.iter().zip(lib.bank.row(i + 1)).map(|(a, b)| a / b).collect();
            out.push(Chart { z, path: extended(&c.path, Step::Mul(i + 1)) });
        }
    }
}

pub(crate) fn prefixes(ix: &[usize], coef: &[f64]) -> Vec<Vec<Term>> {
    let nearest: Vec<f64> = coef.iter().map(|c| c.round_ties_even()).collect();
    let rounded: Vec<f64> = coef.iter().zip(&nearest).map(|(&c, &r)| if (c - r).abs() < 0.08 { r } else { (c * 100.).round_ties_even() / 100. }).collect();
    let mut out = Vec::with_capacity(2);
    if rounded.iter().all(|v| *v != 0.) {
        out.push(terms(ix, &rounded, 0.));
    }
    let magnitudes: Vec<f64> = coef.iter().map(|c| c.abs()).collect();
    let gaps: Vec<f64> = coef.iter().zip(&nearest).map(|(c, r)| (c - r).abs()).collect();
    if max(&magnitudes) < 10. && max(&gaps) < 0.25 && nearest.iter().all(|v| *v != 0.) {
        out.push(terms(ix, &nearest, 0.));
    }
    out
}

pub(crate) fn trim(lib: &Library, ids: &[usize], beta: &[f64], threshold: f64) -> Vec<Term> {
    let sizes: Vec<f64> = ids.iter().zip(beta).map(|(&i, b)| b.abs() * maximum(lib.scale[i], lib.center[i].abs())).collect();
    let cutoff = threshold * max(&sizes);
    ids.iter().zip(beta).zip(&sizes).filter(|(_, size)| **size > cutoff).map(|((&i, &b), _)| (i, b)).collect()
}
