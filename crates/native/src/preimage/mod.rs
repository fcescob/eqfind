mod kernel;

use eqfind_core::linalg::{all_finite, argmax, max_abs, ptp};
use eqfind_core::{Expr, Fun, Mat};
use rustc_hash::FxHashSet;

use crate::fragments::{Forest, Symbolic};
use crate::libm::{atanh, np_tanh, pow, round11};
use crate::token::Token;
use kernel::{Bank, LEAF, preimages};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepOp {
    Add,
    Sub,
    Mul,
    Div,
    Over,
    Exp,
    Log,
    Sqrt,
    Square,
    Cube,
    Reciprocal,
    Tanh,
}

impl StepOp {
    pub fn name(self) -> &'static str {
        match self {
            StepOp::Add => "add",
            StepOp::Sub => "sub",
            StepOp::Mul => "mul",
            StepOp::Div => "div",
            StepOp::Over => "over",
            StepOp::Exp => "exp",
            StepOp::Log => "log",
            StepOp::Sqrt => "sqrt",
            StepOp::Square => "square",
            StepOp::Cube => "cube",
            StepOp::Reciprocal => "reciprocal",
            StepOp::Tanh => "tanh",
        }
    }

    #[inline]
    fn pull(self, t: f64) -> f64 {
        match self {
            StepOp::Exp => t.ln(),
            StepOp::Log => t.exp(),
            StepOp::Sqrt => t * t,
            StepOp::Square => t.sqrt(),
            StepOp::Cube => t.cbrt(),
            StepOp::Reciprocal => 1. / t,
            _ => atanh(t),
        }
    }

    #[inline]
    fn push(self, z: f64) -> f64 {
        match self {
            StepOp::Exp => z.exp(),
            StepOp::Log => z.ln(),
            StepOp::Sqrt => z.sqrt(),
            StepOp::Square => z * z,
            StepOp::Cube => pow(z, 3.),
            StepOp::Reciprocal => 1. / z,
            _ => np_tanh(z),
        }
    }

    #[inline]
    fn pull_with(self, t: f64, a: f64) -> f64 {
        match self {
            StepOp::Add => t - a,
            StepOp::Sub => t + a,
            StepOp::Mul => t / a,
            StepOp::Div => t * a,
            _ => a / t,
        }
    }

    #[inline]
    fn push_with(self, z: f64, a: f64) -> f64 {
        match self {
            StepOp::Add => z + a,
            StepOp::Sub => z - a,
            StepOp::Mul => z * a,
            StepOp::Div => z / a,
            _ => a / z,
        }
    }
}

const BINARY: [StepOp; 5] = [StepOp::Add, StepOp::Sub, StepOp::Mul, StepOp::Div, StepOp::Over];
const UNARY: [StepOp; 7] = [StepOp::Exp, StepOp::Log, StepOp::Sqrt, StepOp::Square, StepOp::Cube, StepOp::Reciprocal, StepOp::Tanh];

#[derive(Clone, Debug)]
pub struct Step {
    pub op: StepOp,
    atom: Option<Expr>,
    strength: i32,
}

impl Step {
    fn apply(&self, z: &Expr) -> Expr {
        let atom = || self.atom.clone().unwrap_or_else(Expr::zero);
        match self.op {
            StepOp::Add => z + atom(),
            StepOp::Sub => z - atom(),
            StepOp::Mul => z * atom(),
            StepOp::Div => z / atom(),
            StepOp::Over => atom() / z,
            StepOp::Square => z.powi(2),
            StepOp::Cube => z.powi(3),
            StepOp::Reciprocal => z.recip(),
            StepOp::Exp => z.apply(Fun::Exp),
            StepOp::Log => z.apply(Fun::Log),
            StepOp::Sqrt => z.sqrt(),
            StepOp::Tanh => z.apply(Fun::Tanh),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Context {
    pub target: Vec<f64>,
    live: Vec<bool>,
    pub steps: Vec<Step>,
    pub strength: f64,
}

impl Context {
    pub fn lift(&self, expr: &Expr) -> Expr {
        self.steps.iter().rev().fold(expr.clone(), |inner, step| step.apply(&inner))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub depth: usize,
    pub beam: usize,
    pub limit: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { depth: 6, beam: 2, limit: 8 }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Signature(Vec<u64>);

pub fn signature(z: &[f64]) -> Option<Signature> {
    let a = &z[..z.len().min(32)];
    let magnitude: Vec<f64> = a.iter().map(|v| v.abs()).collect();
    let pivot = *a.get(argmax(&magnitude))?;
    if pivot == 0. {
        return None;
    }
    Some(Signature(a.iter().map(|&v| round11(v / pivot).to_bits()).collect()))
}

fn signature_of_magnitude(z: &[f64]) -> Option<Signature> {
    let leading: Vec<f64> = z.iter().take(32).map(|v| v.abs()).collect();
    signature(&leading)
}

struct Dictionary {
    rows: usize,
    varying: Vec<f64>,
    terms: Vec<Expr>,
    factors: usize,
    literals: Vec<f64>,
}

impl Dictionary {
    fn boundary(&self) -> usize {
        self.terms.len()
    }

    fn column(&self, i: usize) -> Vec<f64> {
        match i.checked_sub(self.boundary()) {
            Some(literal) => vec![self.literals[literal]; self.rows],
            None => self.varying[self.rows * i..self.rows * (i + 1)].to_vec(),
        }
    }

    fn term(&self, i: usize) -> Expr {
        match i.checked_sub(self.boundary()) {
            Some(literal) => constant(self.literals[literal]),
            None => self.terms[i].clone(),
        }
    }
}

fn round2(a: f64) -> f64 {
    let scaled = a * 100.;
    if (a * 8.).fract() == 0. && scaled.fract() == 0.5 {
        return scaled.round_ties_even() / 100.;
    }
    format!("{a:.2}").parse().unwrap_or(a)
}

fn leading(a: &[f64]) -> Vec<u64> {
    a.iter().take(16).map(|v| v.to_bits()).collect()
}

#[derive(Default)]
struct Columns {
    varying: Vec<f64>,
    terms: Vec<Expr>,
    seen: FxHashSet<Vec<u64>>,
}

impl Columns {
    fn add(&mut self, a: &[f64], term: &dyn Fn() -> Expr) {
        if !all_finite(a) || ptp(a) == 0. {
            return;
        }
        if self.seen.insert(leading(a)) {
            self.varying.extend_from_slice(a);
            self.terms.push(term());
        }
    }
}

type Chart<'a> = (&'a dyn Fn(f64) -> f64, &'a dyn Fn() -> Expr);

fn dictionary(x: &Mat, programs: &[Vec<Token>], seeds: &[Expr]) -> Dictionary {
    let (n, d) = x.shape();
    let symbols = Expr::inputs(d);
    let inputs = x.columns();
    let mut bank = Columns::default();
    for (i, a) in inputs.iter().enumerate() {
        bank.add(a, &|| symbols[i].clone());
    }
    for (i, a) in inputs.iter().enumerate() {
        let s = &symbols[i];
        let charts: [Chart<'_>; 9] = [
            (&|u| u * u, &|| s * s),
            (&f64::sqrt, &|| s.sqrt()),
            (&f64::ln, &|| s.apply(Fun::Log)),
            (&f64::sin, &|| s.apply(Fun::Sin)),
            (&f64::cos, &|| s.apply(Fun::Cos)),
            (&f64::exp, &|| s.apply(Fun::Exp)),
            (&|u| 1. / u, &|| s.recip()),
            (&f64::abs, &|| s.abs()),
            (&|u| pow(u, 3.), &|| s.powi(3)),
        ];
        for (f, g) in charts {
            let v: Vec<f64> = a.iter().map(|&u| f(u)).collect();
            if all_finite(&v) {
                bank.add(&v, g);
            }
        }
    }
    let factors = bank.terms.len();
    for (i, j) in (0..d).flat_map(|i| (i + 1..d).map(move |j| (i, j))) {
        let (a, b) = (&inputs[i], &inputs[j]);
        let (si, sj) = (&symbols[i], &symbols[j]);
        let zip = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> { a.iter().zip(b).map(|(&u, &v)| f(u, v)).collect() };
        let pairs: [(Vec<f64>, Expr); 5] = [
            (zip(&|u, v| u * v), si * sj),
            (zip(&|u, v| u + v), si + sj),
            (zip(&|u, v| u - v), si - sj),
            (zip(&|u, v| u / v), si / sj),
            (zip(&|u, v| v / u), sj / si),
        ];
        for (v, h) in pairs {
            let lowest = if v.iter().any(|u| u.is_nan()) { f64::NAN } else { v.iter().copied().fold(f64::INFINITY, f64::min) };
            let charts: [(bool, Chart<'_>); 4] = [
                (true, (&f64::sqrt, &|| h.sqrt())),
                (true, (&f64::ln, &|| h.apply(Fun::Log))),
                (false, (&f64::sin, &|| h.apply(Fun::Sin))),
                (false, (&f64::cos, &|| h.apply(Fun::Cos))),
            ];
            let images: Vec<Option<Vec<f64>>> =
                charts.iter().map(|(positive, (f, _))| (!(*positive && lowest <= 0.)).then(|| v.iter().map(|&u| f(u)).collect())).collect();
            bank.add(&v, &|| h.clone());
            for (image, (_, (_, g))) in images.into_iter().zip(charts) {
                if let Some(image) = image {
                    bank.add(&image, g);
                }
            }
        }
    }
    if !programs.is_empty() {
        let forest = Forest::new(x, &vec![0.; n], &programs[..programs.len().min(512)]);
        let (atoms, values) = forest.atoms(144);
        let mut render = Symbolic::new(&symbols);
        for (atom, v) in atoms.iter().zip(&values) {
            if atom.len() > 20 || bank.seen.contains(&leading(v)) {
                continue;
            }
            let Ok(formula) = render.evaluate(atom) else {
                continue;
            };
            if !formula.has_special() {
                bank.add(v, &|| formula.clone());
            }
        }
    }
    let mut constants: Vec<f64> = vec![std::f64::consts::PI, std::f64::consts::E, 1. / std::f64::consts::PI, 2f64.sqrt(), 1. / 2f64.sqrt()];
    for expr in seeds.iter().take(10) {
        for v in expr.floats() {
            let a = v.abs();
            if 1e-6 < a && a < 1e6 {
                constants.push(a);
                constants.push(round2(a));
            }
        }
    }
    constants.extend((1..=1000).map(|i| f64::from(i) / 100.));
    constants.sort_by(f64::total_cmp);
    constants.dedup();
    constants.retain(|a| *a > 0.);
    Dictionary { rows: n, varying: bank.varying, terms: bank.terms, factors, literals: constants }
}

fn constant(v: f64) -> Expr {
    if v.fract() == 0. { Expr::int(v as i128) } else { Expr::float(v) }
}

fn child(node: &Context, step: Step, back: impl Fn(usize, f64) -> f64, forward: impl Fn(usize, f64) -> f64) -> Option<Context> {
    let y = &node.target;
    let z: Vec<f64> = y.iter().enumerate().map(|(k, &v)| back(k, v)).collect();
    if !all_finite(&z) || ptp(&z) == 0. {
        return None;
    }
    let peak = max_abs(&z);
    if !(1e-120 < peak && peak < 1e100) {
        return None;
    }
    let live: Vec<bool> =
        (0..y.len()).map(|k| node.live[k] && forward(k, z[k]) == y[k] && forward(k, z[k].next_down()) != y[k] && forward(k, z[k].next_up()) != y[k]).collect();
    let price = step.atom.as_ref().map_or(0, |atom| 2 * atom.count_ops() as i32 + 5 * atom.floats().len() as i32);
    let gain = step.strength - price;
    let mut steps = node.steps.clone();
    steps.push(step);
    Some(Context { target: z, live, steps, strength: node.strength + f64::from(gain) })
}

fn mismatches(op: StepOp, readings: &[f64], enough: usize) -> usize {
    let mut count = 0;
    for &t in readings {
        let z = op.pull(t);
        if op.push(z) != t && op.push(z.next_up()) != t && op.push(z.next_down()) != t {
            count += 1;
            if count == enough {
                break;
            }
        }
    }
    count
}

fn proposals(node: &Context, dictionary: &Dictionary) -> Vec<Option<Context>> {
    let total = node.target.len();
    let rows: Vec<usize> = (0..total).filter(|&k| node.live[k]).collect();
    let y: Vec<f64> = rows.iter().map(|&k| node.target[k]).collect();
    let n = y.len();
    let mut out = Vec::new();
    if n < 40 {
        return out;
    }
    let other: Vec<f64> = y.iter().map(|v| v.next_up()).collect();
    let threshold = 16.max(((n as f64).sqrt() * 0.65) as i32);
    for op in UNARY {
        let bad = mismatches(op, &y, 3);
        if bad > 2 {
            continue;
        }
        let score = mismatches(op, &other, usize::MAX) as i32 - 10 * bad as i32;
        if score >= threshold {
            let step = Step { op, atom: None, strength: score };
            out.push(child(node, step, |_, t| op.pull(t), |_, z| op.push(z)));
        }
    }
    let live: Vec<f64>;
    let varying: &[f64] = if n == total {
        &dictionary.varying
    } else {
        live = dictionary.varying.chunks_exact(total).flat_map(|column| rows.iter().map(|&k| column[k])).collect();
        &live
    };
    let bank = Bank { rows: n, varying, literals: &dictionary.literals };
    for hit in preimages(&y, &other, bank, dictionary.factors, threshold, 48) {
        let op = BINARY[hit.op as usize];
        let mut v = dictionary.column(hit.i);
        let mut atom = dictionary.term(hit.i);
        if hit.kind != LEAF {
            let combine: fn(f64, f64) -> f64 = match hit.kind {
                kernel::SUM => |u, w| u + w,
                kernel::DIFF => |u, w| u - w,
                kernel::PROD => |u, w| u * w,
                _ => |u, w| u / w,
            };
            for (u, w) in v.iter_mut().zip(dictionary.column(hit.j)) {
                *u = combine(*u, w);
            }
            let b = dictionary.term(hit.j);
            atom = match hit.kind {
                kernel::SUM => atom + b,
                kernel::DIFF => atom - b,
                kernel::PROD => atom * b,
                _ => atom / b,
            };
            if matches!(atom.as_int(), Some(-1..=1)) {
                continue;
            }
        }
        if atom.is_constant() && (hit.weight < 21 || node.steps.last().is_some_and(|last| last.atom.as_ref().is_some_and(Expr::is_constant))) {
            continue;
        }
        let step = Step { op, atom: Some(atom), strength: hit.weight };
        out.push(child(node, step, |k, t| op.pull_with(t, v[k]), |k, z| op.push_with(z, v[k])));
    }
    out
}

pub fn contexts(x: &Mat, y: &[f64], programs: &[Vec<Token>], seeds: &[Expr], options: Options) -> Vec<Context> {
    assert_eq!(x.rows(), y.len(), "one response per row of the table");
    let inputs = x.columns();
    if y.len() < 48 || ptp(y) == 0. || !inputs.iter().any(|column| ptp(column) != 0.) {
        return Vec::new();
    }
    let dictionary = dictionary(x, programs, seeds);
    let live: Vec<bool> = y.iter().map(|v| v.abs() > 1e-200 && v.abs() < 1e200).collect();
    let root = Context { target: y.to_vec(), live, steps: Vec::new(), strength: 0. };
    let terminal: FxHashSet<Option<Signature>> = inputs.iter().map(|column| signature_of_magnitude(column)).collect();
    let mut seen: FxHashSet<Option<Signature>> = FxHashSet::default();
    seen.insert(signature_of_magnitude(y));
    seen.insert(None);
    let mut result: Vec<Context> = Vec::new();
    let mut frontier: Vec<Option<usize>> = vec![None];
    let mut prefixes: Vec<usize> = Vec::new();
    for _ in 0..options.depth {
        let mut offers: Vec<Context> = Vec::new();
        for at in &frontier {
            let node = at.map_or(&root, |at| &result[at]);
            if !node.steps.is_empty() && terminal.contains(&signature_of_magnitude(&node.target)) {
                continue;
            }
            for offer in proposals(node, &dictionary).into_iter().flatten() {
                if !(offer.strength <= node.strength) {
                    offers.push(offer);
                }
            }
        }
        offers.sort_by(|a, b| (-a.strength).partial_cmp(&-b.strength).unwrap_or(std::cmp::Ordering::Equal));
        frontier = Vec::new();
        for offer in offers {
            let key = signature_of_magnitude(&offer.target);
            if !seen.insert(key) {
                continue;
            }
            result.push(offer);
            frontier.push(Some(result.len() - 1));
            if frontier.len() >= options.beam {
                break;
            }
        }
        let Some(Some(first)) = frontier.first() else {
            break;
        };
        prefixes.push(*first);
    }
    let by_strength = |order: &mut Vec<usize>| {
        order.sort_by(|&a, &b| (-result[a].strength).partial_cmp(&-result[b].strength).unwrap_or(std::cmp::Ordering::Equal));
    };
    let mut kept = prefixes;
    by_strength(&mut kept);
    kept.truncate(options.limit);
    let mut alternatives: Vec<usize> = (0..result.len()).filter(|at| !kept.contains(at)).collect();
    by_strength(&mut alternatives);
    alternatives.truncate(options.limit - kept.len());
    let mut chosen = kept;
    chosen.extend(alternatives);
    by_strength(&mut chosen);
    chosen.into_iter().map(|at| result[at].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_decimals_ties_to_even() {
        let cases = [
            (0.125, 0.12),
            (0.375, 0.38),
            (2.675, 2.67),
            (1.005, 1.0),
            (0.045, 0.04),
            (0.035, 0.04),
            (0.015, 0.01),
            (0.005, 0.01),
            (123456.785, 123456.79),
            (0.625, 0.62),
            (7.125, 7.12),
            (0.994999, 0.99),
            (0.995, 0.99),
            (0.9951, 1.0),
            (99999.995, 99999.99),
            (4.56789, 4.57),
            (1e-05, 0.0),
            (0.00499999, 0.0),
            (0.0050000001, 0.01),
            (1.115, 1.11),
            (1.125, 1.12),
            (1.135, 1.14),
            (5.5, 5.5),
            (0.875, 0.88),
            (31.625, 31.62),
            (1000.375, 1000.38),
            (2.3796462709189137, 2.38),
            (3.6995516654807927, 3.7),
            (0.6552885923981311, 0.66),
        ];
        for (a, rounded) in cases {
            assert_eq!(round2(a), rounded, "round({a}, 2)");
        }
    }

    #[test]
    fn signatures_ignore_scale_but_not_sign_or_shift() {
        let z: Vec<f64> = (0..40).map(|k| 0.3 + (k as f64 * 0.7).sin()).collect();
        let scaled: Vec<f64> = z.iter().map(|v| v * 0.125).collect();
        let shifted: Vec<f64> = z.iter().map(|v| v + 1.).collect();
        assert_eq!(signature(&z), signature(&scaled));
        assert_ne!(signature(&z), signature(&shifted));
        assert_eq!(signature(&z).unwrap().0.len(), 32);
        assert_eq!(signature(&[0., -0., 0.]), None);
        assert_eq!(signature(&[]), None);
        assert_eq!(signature(&[-2., 1., 2.]).unwrap().0, [1f64.to_bits(), (-0.5f64).to_bits(), (-1f64).to_bits()]);
    }
}
