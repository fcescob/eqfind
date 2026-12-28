//! Peel reversible arithmetic on the calibration table. Each lifted
//! observation represents a set of possible angles, not a phase label.
//! Test low-rank joins before fitting a conditional distribution over
//! the ambiguous sets. Only the original forward model can be accepted.
mod centering;
mod join;
mod operands;
mod orbit;
mod posterior;
mod powers;
use super::{Dictionary, Node, Op::*};
use crate::winding_rank::{decimal_cells, neighbours, ranged, short};
use centering::{centered, envelope};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{QrFactor, axpy, dot, lstsq_gelsy, mean, median, norm, std},
};
use join::Join;
use operands::Quotient;
use posterior::Field;
use std::array::from_fn;

#[derive(Clone, Copy)]
enum Side {
    Load,
    Over,
    Under,
    Add,
}
impl Side {
    fn lift(self, y: f64, v: f64) -> f64 {
        match self {
            Self::Load => y / v,
            Self::Over => y * v,
            Self::Under => v / y,
            Self::Add => y - v,
        }
    }
    fn emit(self, v: f64, r: f64) -> f64 {
        match self {
            Self::Load => v * r,
            Self::Over => r / v,
            Self::Under => v / r,
            Self::Add => r + v,
        }
    }
    fn apply(self, v: Expr, r: Expr) -> Expr {
        match self {
            Self::Load => v * r,
            Self::Over => r / v,
            Self::Under => v / r,
            Self::Add => r + v,
        }
    }
}
fn sparse(a: &Mat, y: &[f64]) -> Option<Vec<(usize, f64)>> {
    let size = norm(y);
    let mut m = a.clone();
    let len = a.col_norms();
    if len.iter().any(|v| !v.is_normal()) {
        return None;
    }
    let n = a.cols();
    for row in m.as_mut_slice().chunks_exact_mut(n) {
        for (t, s) in row.iter_mut().zip(&len) {
            *t /= s;
        }
    }
    let fit = lstsq_gelsy(&m, y, Some(3e-13)).ok()?;
    if m.row_iter().zip(y).any(|(x, t)| (dot(x, &fit.x) - t).abs() > 1e-8 * size) {
        return None;
    }
    let mut last = 0;
    for cutoff in [1e-7, 1e-9, 1e-11, 1e-13] {
        let ids: Vec<_> = fit.x.iter().enumerate().filter_map(|(j, &a)| (a.abs() > cutoff * size).then_some(j)).collect();
        if ids.len() == last {
            continue;
        }
        if ids.len() > 28 {
            break;
        }
        last = ids.len();
        let sub = Mat::from_fn(y.len(), ids.len(), |i, j| m[(i, ids[j])]);
        let coeff = lstsq_gelsy(&sub, y, Some(1e-13)).ok()?;
        if coeff.rank == ids.len() && sub.row_iter().zip(y).all(|(x, y)| (dot(x, &coeff.x) - y).abs() < 1e-12 * size) {
            return Some(ids.into_iter().zip(coeff.x).map(|(i, c)| (i, c / len[i])).collect());
        }
    }
    None
}
fn coeff(x: f64) -> Expr {
    if (x - x.round()).abs() < 1e-11 * x.abs() { Expr::float(x.round()) } else { Expr::float(x) }
}

enum Reading {
    Scalar(Side, f64),
    Operand(Side, Expr, Vec<f64>),
    Link(Fun),
    Power(i32),
}

impl Reading {
    fn lift(&self, y: f64, i: usize) -> f64 {
        match self {
            Self::Scalar(op, v) => op.lift(y, *v),
            Self::Operand(op, _, v) => op.lift(y, v[i]),
            Self::Link(f) => match f {
                Fun::Cos => y.acos(),
                Fun::Sin => y.asin(),
                Fun::Exp => y.ln(),
                Fun::Log => y.exp(),
                Fun::Tan => y.atan(),
                Fun::Atan => y.tan(),
                Fun::Tanh => y.atanh(),
                Fun::Sinh => y.asinh(),
                Fun::Asinh => y.sinh(),
                _ => unreachable!(),
            },
            Self::Power(k) => {
                if *k == 2 {
                    y.sqrt()
                } else {
                    y.cbrt()
                }
            }
        }
    }
    fn emit(&self, v: f64, i: usize) -> f64 {
        match self {
            Self::Scalar(op, a) => op.emit(*a, v),
            Self::Operand(op, _, a) => op.emit(a[i], v),
            Self::Link(f) => f.apply(v),
            Self::Power(k) => v.powi(*k),
        }
    }
    fn apply(&self, r: Expr) -> Expr {
        match self {
            Self::Scalar(op, v) => op.apply(coeff(*v), r),
            Self::Operand(op, e, _) => op.apply(e.clone(), r),
            Self::Link(f) => r.apply(*f),
            Self::Power(k) => r.powi(*k as i64),
        }
    }
}
// The stack records operation order. A bias outside a gain does
// not generally have the same predecessor set as one inside it.
pub(crate) struct Exposure {
    stack: Vec<Reading>,
    pub(crate) signal: Vec<f64>,
}
impl Exposure {
    fn new(y: &[f64], stack: Vec<Reading>) -> Self {
        let signal = y.iter().enumerate().map(|(i, &t)| stack.iter().fold(t, |u, link| link.lift(u, i))).collect();
        Self { stack, signal }
    }
    fn with(&mut self, layer: Reading, compute: impl FnOnce(&mut Self) -> Option<Expr>) -> Option<Expr> {
        let signal = self.signal.iter().enumerate().map(|(i, &t)| layer.lift(t, i)).collect();
        let source = std::mem::replace(&mut self.signal, signal);
        self.stack.push(layer);
        let out = compute(self);
        self.stack.pop();
        self.signal = source;
        out
    }
    fn reflection(&self) -> bool {
        self.stack
            .iter()
            .rev()
            .take_while(|q| matches!(q, Reading::Scalar(Side::Load, _) | Reading::Link(_) | Reading::Power(_)))
            .any(|q| matches!(q, Reading::Link(Fun::Cos) | Reading::Power(2)))
    }
    fn oriented(&self, i: usize, t: f64) -> f64 {
        if self.reflection() { self.signal[i].copysign(t) } else { self.signal[i] }
    }
    fn difference(&self, i: usize, t: f64) -> f64 {
        t - self.oriented(i, t)
    }
    fn play(&self, i: usize, t: f64) -> f64 {
        self.stack.iter().rev().fold(t, |v, link| link.emit(v, i))
    }
    pub(crate) fn apply(&self, rhs: Expr) -> Expr {
        self.stack.iter().rev().fold(rhs, |e, link| link.apply(e))
    }
    pub(crate) fn wave(&self, x: &Mat, y: &[f64]) -> Option<Expr> {
        crate::winding_rank::branches::through(x, &self.signal, |i, z| self.play(i, z) == y[i])
    }
    fn check(&self, x: &Mat, y: &[f64], rhs: Expr) -> Option<Expr> {
        let law = self.apply(rhs);
        let p = predict(&law, &Columns::new(x))?;
        let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        (fvu(&p, y)? < 1e-18 && p.iter().zip(y).all(|(&a, &b)| (a - b).abs() < 2e-8 * (scale + b.abs()))).then_some(law)
    }
}
use eqfind_core::Fun;
const ROWS: usize = 352;
type Trace = [f64; ROWS];
struct Cells {
    items: Vec<(f64, f64)>,
    ends: [usize; ROWS],
    unit: f64,
    fun: Fun,
    evidence: f64,
}
impl Cells {
    fn lift(p: &Exposure, raw: &[f64], fun: Fun, orient: f64) -> Option<Self> {
        let mut list = Vec::new();
        let mut items = Vec::new();
        let mut ends = [0; ROWS];
        let mut likelihood = [0.; 30];
        let mut covered = 0;
        // Saturation only makes an angle indeterminate; it does not
        // contradict any candidate in the unsaturated sample.
        let mut eligible = 0;
        for i in 0..ROWS {
            let y = raw[i];
            let v = p.signal[i] * orient;
            list.clear();
            if v.abs() < 0.997 {
                eligible += 1;
                for z in neighbours(v) {
                    if p.play(i, z * orient) != y {
                        continue;
                    }
                    angles(z, fun, 30, &mut list);
                }
            }
            list.sort_unstable_by(|a, b| a.abs().total_cmp(&b.abs()));
            list.dedup_by(|a, b| (*a - *b).abs() < 2e-14 * a.abs());
            if !list.is_empty() {
                covered += 1
            }
            for &t in &list {
                items.push((t, spacing(t)))
            }
            let start = if i == 0 { 0 } else { ends[i - 1] };
            ends[i] = items.len();
            if i == 47 && covered * 3 < eligible * 2 {
                return None;
            }
            if v.abs() < 0.997 {
                weigh(&mut likelihood, &items[start..], 0.001);
            }
        }

        if eligible < 64 || covered * 5 < eligible * 4 {
            return None;
        }
        let (k, &loss) = likelihood.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;

        if loss < -1.6 * eligible as f64 {
            return None;
        }
        Some(Self { items, ends, unit: (1u32 << k) as f64, fun, evidence: loss / eligible as f64 - symmetry(fun) })
    }
    fn row(&self, i: usize) -> &[(f64, f64)] {
        &self.items[if i == 0 { 0 } else { self.ends[i - 1] }..self.ends[i]]
    }
}

fn angles(t: f64, f: Fun, end: usize, out: &mut Vec<f64>) {
    let h = if f == Fun::Cos { t.acos() } else { t.asin() };
    if h.abs() < 1. && f.apply(h) == t {
        out.push(h)
    }
    ranged(t, f, out, 0..end)
}
// Each predecessor covers a parameter interval proportional to its
// spacing. A narrow, highly folded phase and a wide one cannot be
// compared by simply counting how many turns agree.
fn spacing(v: f64) -> f64 {
    2. * f64::from_bits(v.to_bits() & 0x7ff0000000000000)
}
fn weigh(grid: &mut [f64], cells: &[(f64, f64)], noise: f64) {
    for (k, v) in grid.iter_mut().enumerate() {
        let s = (1u32 << k) as f64;
        let mut total = noise;
        for &(t, w) in cells {
            if t.abs() <= 6. * s {
                total += w / s * (-0.5 * (t / s).powi(2)).exp()
            }
        }
        *v += total.ln()
    }
}
// Cosine folds the two signs into the same representative; sine has
// twice the measure at equal absolute phase width.
fn symmetry(f: Fun) -> f64 {
    if f == Fun::Sin { std::f64::consts::LN_2 } else { 0. }
}
fn solve(x: &Mat, y: &[f64], p: &mut Exposure, negative: bool) -> Option<Expr> {
    let peak = p.signal.iter().map(|t| t.abs()).fold(0., f64::max);
    if !(0.94..=1.000000000000001).contains(&peak) || p.signal.iter().all(|v| v.abs() > 0.5) {
        return None;
    }

    let (c, sign) = [(Fun::Cos, 1.), (Fun::Sin, 1.), (Fun::Cos, -1.)]
        .into_iter()
        .take(2 + usize::from(negative))
        .filter_map(|(f, s)| Some((Cells::lift(p, y, f, s)?, s)))
        .max_by(|a, b| a.0.evidence.total_cmp(&b.0.evidence))?;
    if sign < 0. { p.with(Scalar(Side::Load, -1.), |p| trace(x, y, p, c)) } else { trace(x, y, p, c) }
}
fn trace(x: &Mat, y: &[f64], p: &Exposure, c: Cells) -> Option<Expr> {
    if let Some(e) = Join::identify(x, y, p, &c) {
        return Some(e);
    }
    if x.cols() <= 1 || c.unit > 512. {
        return None;
    }
    Field::new(x, y, p, c).fit()
}

use Reading::{Link, Operand, Scalar};
fn chart(x: &Mat, y: &[f64], extra: Option<Reading>, scale: f64) -> Option<Expr> {
    let negative = extra.is_none();
    let mut chain = Vec::with_capacity(2);
    chain.extend(extra);
    if scale != 1. {
        chain.push(Scalar(Side::Load, scale))
    }
    let mut p = Exposure::new(y, chain);
    let mut lo = 0f64;
    let mut hi = 0f64;
    for (i, &z) in p.signal.iter().enumerate() {
        if !(z.abs() <= 1. + 5e-16) || !neighbours(z).iter().any(|&v| p.play(i, v) == y[i]) {
            return None;
        }
        lo = lo.max(-z);
        hi = hi.max(z)
    }
    if (x.cols() == 1 || p.stack.iter().any(|q| matches!(q, Link(_) | Reading::Power(_))))
        && (lo.max(hi) > 0.98)
        && p.signal.iter().any(|v| v.abs() < 0.45)
        && let Some(e) = Join::local(x, y, &p)
    {
        return Some(e);
    }
    solve(x, y, &mut p, negative)
}
fn gain(x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut low = 0f64;
    let mut hi = 0f64;
    for &z in y {
        low = low.max(-z);
        hi = hi.max(z)
    }
    let peak = hi.max(low);
    if peak > 1e30 || peak < 1e-30 || low.min(hi) < peak * 0.988 {
        return None;
    }
    let tol = peak * 120. / (y.len() as f64).powi(2);
    let a = decimal_cells(peak, peak + tol, |a| y.iter().all(|&t| t / a * a == t).then_some(a))?;
    chart(x, y, None, a)
}

pub(crate) fn propose(x: &Mat, y: &[f64], observed: Option<&mut Exposure>) -> Option<Expr> {
    if !(1..=8).contains(&x.cols()) || x.rows() < ROWS {
        return None;
    }
    if let Some(p) = observed {
        if let Some(e) = solve(x, y, p, false).or_else(|| centered(p, x, y, true)) {
            return Some(e);
        }
        if x.cols() > 1
            && let Some(e) = Quotient::new(x, y, p).solve().or_else(|| orbit::Orbit::new(x, y).fit(p))
        {
            return Some(e);
        }
    }
    if let Some(e) = gain(x, y) {
        return Some(e);
    }
    let peak = y.iter().map(|t| t.abs()).fold(0., f64::max);
    if (0.94..0.999).contains(&peak)
        && let Some(e) = chart(x, y, None, 1.)
    {
        return Some(e);
    }
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    for link in [Link(Fun::Sin), Link(Fun::Cos), Reading::Power(3), Reading::Power(2), Link(Fun::Tan), Link(Fun::Exp)] {
        let (a, b) = match link {
            Link(Fun::Sin) => (-1f64.sin(), 1f64.sin()),
            Link(Fun::Cos) => (1f64.cos(), 1.),
            Reading::Power(3) => (-1., 1.),
            Reading::Power(2) => (0., 1.),
            Link(Fun::Tan) => (-1f64.tan(), 1f64.tan()),
            _ => (1f64 / 1f64.exp(), 1f64.exp()),
        };
        if lo >= a
            && peak <= b
            && let Some(e) = chart(x, y, Some(link), 1.)
        {
            return Some(e);
        }
    }
    let mut p = Exposure::new(y, vec![]);
    if let Some(e) = centered(&mut p, x, y, true).or_else(|| envelope(&mut p, x, y)) {
        return Some(e);
    }
    if let Some(e) = p.with(Scalar(Side::Under, 1.), |p| centered(p, x, y, false)) {
        return Some(e);
    }
    orbit::Orbit::new(x, y).fit(&p)
}
