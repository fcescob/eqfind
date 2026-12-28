mod clock_gauge;
mod compensate;
mod drift;
mod envelope;
mod exponential;
mod offset;
pub(super) mod orbit;
mod plateau;
mod polar;
pub(super) mod products;
mod strips;
#[cfg(test)]
mod tests;

use eqfind_core::check::{fvu, predict};
use eqfind_core::{Columns, Expr, Fun, Mat, Node};

fn add(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Add(Box::new([a, b])))
}

fn mul(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Mul(Box::new([a, b])))
}

fn div(a: Expr, b: Expr) -> Expr {
    mul(a, Expr::raw(Node::Pow(b, Expr::int(-1))))
}

fn function(f: Fun, a: Expr) -> Expr {
    Expr::raw(Node::Fun(f, a))
}

fn scale(c: f64, a: Expr) -> Expr {
    if c == 1. { a } else { mul(Expr::float(c), a) }
}

fn axis(i: usize) -> Expr {
    Expr::sym(i)
}

// Continued-fraction convergents are spaced on the order of 1/q². Accept
// a short rational only if its discrepancy is tiny on both that scale and
// the scale of the fit. Otherwise keep the full continuous estimate.
fn coefficient(v: f64) -> f64 {
    let mut t = v.abs();
    let (mut p0, mut p1, mut q0, mut q1) = (0., 1., 1., 0.);
    loop {
        let k = t.floor();
        let p = k * p1 + p0;
        let q = k * q1 + q0;
        if !(q <= 1e5) {
            return v;
        }
        let ratio = p / q;
        if (v.abs() - ratio).abs() < (1e-7 / (q * q)).min(2e-12) * v.abs().max(1.) {
            return ratio.copysign(v);
        }
        t = (t - k).recip();
        (p0, p1, q0, q1) = (p1, p, q1, q);
    }
}

fn nearby(v: f64) -> [f64; 5] {
    [v, v.next_down(), v.next_up(), v.next_down().next_down(), v.next_up().next_up()]
}

#[derive(Clone, Copy, PartialEq)]
enum Atom {
    Unit,
    Axis(usize),
    Product(usize, usize, u8),
    Ratio(usize, usize),
    Inverse(usize),
    Unary(Fun, usize),
    Root(usize),
}

impl Atom {
    fn at(self, x: &[f64]) -> f64 {
        match self {
            Self::Unit => 1.,
            Self::Axis(i) => x[i],
            Self::Inverse(i) => x[i].recip(),
            Self::Unary(f, i) => f.apply(x[i]),
            Self::Root(i) => x[i].sqrt(),
            Self::Ratio(i, j) => x[i] / x[j],
            Self::Product(i, j, p) => x[i].powi(p as i32) * x[j],
        }
    }
    fn expr(self) -> Expr {
        match self {
            Self::Unit => Expr::one(),
            Self::Axis(i) => axis(i),
            Self::Ratio(i, j) => div(axis(i), axis(j)),
            Self::Inverse(i) => Expr::raw(Node::Pow(axis(i), Expr::int(-1))),
            Self::Unary(f, i) => function(f, axis(i)),
            Self::Root(i) => axis(i).sqrt(),
            Self::Product(i, j, p) => {
                let a = match p {
                    1 => axis(i),
                    2 => axis(i).powi(2),
                    _ => Expr::raw(Node::Pow(axis(i), Expr::float(p as f64))),
                };
                mul(a, axis(j))
            }
        }
    }
    fn dictionary(d: usize) -> Vec<Self> {
        let mut atoms = vec![Self::Unit];
        for i in 0..d {
            atoms.push(Self::Axis(i));
            for j in 0..d {
                if i <= j {
                    atoms.push(Self::Product(i, j, 1));
                }
                if i != j {
                    atoms.push(Self::Ratio(i, j));
                }
            }
        }
        atoms
    }

    fn primitives(cols: &Columns) -> Vec<Self> {
        let mut atoms = Vec::new();
        for i in 0..cols.dimension() {
            atoms.extend([Self::Axis(i), Self::Unary(Fun::Sin, i), Self::Unary(Fun::Cos, i)]);
            if cols.col(i).iter().all(|&x| x > 0.) {
                atoms.extend([Self::Unary(Fun::Log, i), Self::Root(i)]);
            }
        }
        atoms
    }
}

#[derive(Clone, Copy)]
struct Kernel {
    arg: Atom,
    op: Option<Fun>,
}

impl Kernel {
    fn expr(self) -> Expr {
        let t = self.arg.expr();
        if let Some(f) = self.op { function(f, t) } else { t }
    }

    fn bank(cols: &Columns) -> Vec<Self> {
        let mut bank: Vec<_> = Atom::primitives(cols).into_iter().map(|arg| Self { arg, op: None }).collect();
        for i in 0..cols.dimension() {
            bank.push(Self { arg: Atom::Unary(Fun::Exp, i), op: None });
            // A second unary layer on unbounded coordinates covers both
            // rapidly varying phases and bounded nonlinear regressors.
            for arg in [Atom::Product(i, i, 1), Atom::Unary(Fun::Exp, i)] {
                for op in [Fun::Exp, Fun::Sin, Fun::Cos] {
                    bank.push(Self { arg, op: Some(op) });
                }
            }
        }
        bank
    }
}

// Keep multiplication and division order explicit. A one-ulp perturbation
// before the final reduction modulo pi can change the entire observation.
fn weighted(c: f64, m: Atom, arg: Expr) -> Expr {
    match m {
        Atom::Unit => scale(c, arg),
        Atom::Inverse(i) => div(scale(c, arg), axis(i)),
        Atom::Ratio(i, j) => div(mul(scale(c, axis(i)), arg), axis(j)),
        _ => mul(scale(c, m.expr()), arg),
    }
}

struct Wave {
    base: Expr,
    gain: Expr,
    z: Vec<f64>,
    squared: bool,
}

impl Wave {
    fn render(&self, phase: Expr, f: Fun, sign: f64) -> Expr {
        let w = function(f, phase);
        let w = if self.squared { w.powi(2) } else { w };
        let signal = if self.gain.is_one() { w } else { mul(self.gain.clone(), w) };
        let signal = scale(sign, signal);
        if self.base.is_zero() { signal } else { add(self.base.clone(), signal) }
    }
}

pub(super) fn substitute(e: &Expr, from: &Expr, value: &Expr) -> Expr {
    if e == from {
        return value.clone();
    }
    let sub = |a: &Expr| substitute(a, from, value);
    match e.node() {
        Node::Add(terms) => Expr::raw(Node::Add(terms.iter().map(sub).collect())),
        Node::Mul(terms) => Expr::raw(Node::Mul(terms.iter().map(sub).collect())),
        Node::Fun(f, a) => function(*f, sub(a)),
        Node::Pow(a, b) => Expr::raw(Node::Pow(sub(a), sub(b))),
        _ => e.clone(),
    }
}

fn short_power(term: &Expr) -> Option<(&Expr, u32)> {
    let Node::Pow(base, exponent) = term.node() else { return None };
    let eqfind_core::Num::Float(p) = exponent.as_num()? else { return None };
    ((3.0..=10.).contains(&p) && p.fract() == 0.).then_some((base, p as u32))
}

fn rounding_witness(expr: &Expr, row: &[f64], target: f64, tol: f64) -> bool {
    expr.preorder().iter().any(|term| {
        if !matches!(term.node(), Node::Fun(Fun::Exp | Fun::Log, _)) {
            return false;
        }
        let v = term.eval_at(row);
        [v.next_down(), v.next_up()]
            .into_iter()
            .any(|neighbor| neighbor.is_finite() && (substitute(expr, term, &Expr::float(neighbor)).eval_at(row) - target).abs() <= tol)
    })
}

pub(super) fn sensitive(expr: &Expr, x: &Mat) -> bool {
    let cols = Columns::new(x);
    expr.preorder().iter().any(|e| match e.node() {
        Node::Fun(Fun::Sin | Fun::Cos, arg) => cols.eval(arg).iter().any(|a| a.abs() * f64::EPSILON > 1e-9),
        _ => false,
    })
}

pub(super) fn resolved(expr: &Expr, x: &Mat, y: &[f64]) -> bool {
    let cols = Columns::new(x);
    let Some(pred) = predict(expr, &cols) else {
        return false;
    };
    let Some(error) = fvu(&pred, y) else {
        return false;
    };
    if error > 1e-16 {
        return false;
    }
    let floor = eqfind_core::linalg::median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
    let terms = expr.subexpressions();
    let mut conditioned = false;
    for (row, (&a, &b)) in x.row_iter().zip(pred.iter().zip(y)) {
        let err = (a - b).abs();
        if err <= 1e-10 * b.abs() + 1e-12 * floor {
            continue;
        }
        if err > 1e-7 * (b.abs() + floor) {
            return false;
        }
        if !terms.iter().any(|term| {
            if !matches!(term.node(), Node::Num(eqfind_core::Num::Float(_)) | Node::Fun(..) | Node::Pow(..)) {
                return false;
            }
            let v = term.eval_at(row);
            [v.next_up(), v.next_down()].into_iter().any(|r| {
                let next = substitute(expr, term, &Expr::float(r)).eval_at(row);
                next.is_finite() && err <= 16. * (a - next).abs()
            })
        }) {
            return false;
        }
        conditioned = true;
    }
    if conditioned || sensitive(expr, x) {
        return true;
    }
    // At a pole even a correctly rounded input can determine more of
    // the answer than a high-precision replay of the decimal spelling.
    // Require roundoff agreement everywhere and an actual one-ulp witness
    // before treating a parameter-free expression as a numerical program.
    if !expr.has_float()
        && error <= 1e-24
        && terms.iter().any(|e| matches!(e.node(),Node::Pow(_,n) if n.as_num().is_some_and(|p|p.to_f64()<0.)))
        && pred.iter().zip(y).all(|(&p, &t)| (p - t).abs() <= 64. * f64::EPSILON * t.abs())
    {
        let inputs = expr.inputs_used();
        let mut shifted = vec![0.; x.cols()];
        for (row, &p) in x.row_iter().zip(&pred) {
            shifted.copy_from_slice(row);
            for &j in &inputs {
                for a in [row[j].next_up(), row[j].next_down()] {
                    shifted[j] = a;
                    let v = expr.eval_at(&shifted);
                    if v.is_finite() && (v - p).abs() > 1e-8 * (p.abs() + floor) {
                        return true;
                    }
                }
                shifted[j] = row[j];
            }
        }
    }
    if error <= 1e-22
        && terms.iter().any(|term| {
            let Node::Fun(Fun::Tan, arg) = term.node() else { return false };
            arg.preorder().iter().any(|inner| {
                if !matches!(inner.node(), Node::Fun(Fun::Exp | Fun::Log, _)) {
                    return false;
                }
                x.row_iter().zip(&pred).any(|(row, &value)| {
                    let a = inner.eval_at(row);
                    [a.next_up(), a.next_down()].into_iter().any(|r| {
                        if !r.is_finite() {
                            return false;
                        }
                        let z = substitute(expr, inner, &Expr::float(r)).eval_at(row);
                        z.is_finite() && (z - value).abs() > 1e-9 * (value.abs() + floor)
                    })
                })
            })
        })
    {
        return true;
    }
    pred == y
        && terms.iter().any(|term| {
            let Node::Fun(Fun::Tan, arg) = term.node() else { return false };
            x.row_iter().zip(y).any(|(row, &target)| {
                let a = arg.eval_at(row);
                let t = a.tan();
                if a.abs() * (1. + t * t) * f64::EPSILON < 1e-12 {
                    return false;
                }
                [a.next_up(), a.next_down()].into_iter().any(|r| {
                    let z = substitute(expr, term, &Expr::float(r.tan())).eval_at(row);
                    z.is_finite() && (z - target).abs() > 1e-9 * (target.abs() + floor)
                })
            })
        })
}

pub(super) fn agrees(expr: &Expr, x: &Mat, y: &[f64]) -> bool {
    let cols = Columns::new(x);
    let Some(pred) = predict(expr, &cols) else { return false };
    let Some(error) = fvu(&pred, y) else { return false };
    if error > 1e-5 {
        return false;
    }
    let mut exceptional = 0;
    for (i, (&a, &b)) in pred.iter().zip(y).enumerate() {
        let tol = 2e-11 * (1. + b.abs());
        if (a - b).abs() <= tol {
            continue;
        }
        exceptional += 1;
        if exceptional * 100 > y.len() || !rounding_witness(expr, x.row(i), b, tol) {
            return false;
        }
    }
    true
}

pub(super) fn stabilize(expr: &Expr, x: &Mat, y: &[f64]) -> Option<Expr> {
    let cols = Columns::new(x);
    let faithful = |law: &Expr| predict(law, &cols).is_some_and(|p| p.iter().zip(y).all(|(p, y)| (p - y).abs() <= 2e-11 * (1. + y.abs())));
    if faithful(expr) {
        // Once the phase spacing reaches one radian, differing exp
        // implementations can disagree on a whole wave even when no
        // rounding boundary was crossed in the observations. Prefer a
        // portable reduction only if it preserves every fitted reading.
        if expr.any(&|e| matches!(e.node(), Node::Fun(Fun::Exp, _))) {
            for wave in expr.subexpressions() {
                let Node::Fun(Fun::Sin | Fun::Cos, phase) = wave.node() else { continue };
                if !cols.eval(phase).iter().any(|v| v.abs() * f64::EPSILON >= 1.) {
                    continue;
                }
                for term in phase.subexpressions() {
                    if let Node::Fun(Fun::Exp, arg) = term.node()
                        && arg.count_ops() <= 24
                        && !arg.any(&|e| matches!(e.node(), Node::Fun(Fun::Exp, _)))
                    {
                        let proposal = substitute(expr, &term, &compensate::exponential(arg.clone()));
                        if faithful(&proposal) && crate::robust::prediction_text(&proposal).is_some() {
                            return Some(proposal);
                        }
                    }
                }
            }
        }
        return None;
    }
    if let Some(program) = rounded_powers(expr)
        && faithful(&program)
    {
        return Some(program);
    }
    for t in expr.subexpressions() {
        if let Node::Fun(Fun::Exp, arg) = t.node() {
            for build in [compensate::exponential, compensate::lattice] {
                let proposal = substitute(expr, &t, &build(arg.clone()));
                if faithful(&proposal) && crate::robust::prediction_text(&proposal).is_some() {
                    return Some(proposal);
                }
            }
            // Composing two expanded reductions can exceed the printable
            // program size. For the inner exponential use a compact power
            // coordinate: x/k is exact for dyadic k, and the relative error
            // of the base enters the exponent multiplied by x/k, not x.
            for inner in arg.subexpressions() {
                let Node::Fun(Fun::Exp, x) = inner.node() else {
                    continue;
                };
                for k in [-256f64, 256.] {
                    let compact = Expr::raw(Node::Pow(Expr::float(k.exp()), scale(k.recip(), x.clone())));
                    let reduced = substitute(arg, &inner, &compact);
                    for build in [compensate::exponential, compensate::lattice] {
                        let proposal = substitute(expr, &t, &build(reduced.clone()));
                        if faithful(&proposal) && crate::robust::prediction_text(&proposal).is_some() {
                            return Some(proposal);
                        }
                    }
                }
            }
        }
    }
    let powers: Vec<_> = expr.subexpressions().into_iter().filter(|t| short_power(t).is_some_and(|(base, _)| base.preorder().len() <= 24)).collect();
    if powers.is_empty() {
        return None;
    }
    for build in [compensate::reduced_power, compensate::power] {
        let mut law = expr.clone();
        for t in &powers {
            let (base, p) = short_power(t)?;
            law = substitute(&law, t, &build(base.clone(), p));
        }
        if faithful(&law) && crate::robust::prediction_text(&law).is_some() {
            return Some(law);
        }
    }
    None
}

// Keep the integral degree in the symbolic law. In a numerical program an
// integral float dispatches to pow rather than a chain of multiplications.
// Those operations need not round alike before a pole or a phase reduction.
fn library_power(x: Expr, n: u32) -> Expr {
    Expr::raw(Node::Pow(x, Expr::float(n as f64)))
}

pub(super) fn rounded_powers(expr: &Expr) -> Option<Expr> {
    let mut out = expr.clone();
    let mut changed = false;
    for t in expr.subexpressions() {
        if let Node::Pow(base, n) = t.node()
            && let Some(p @ 3..=10) = n.as_int()
        {
            out = substitute(&out, &t, &library_power(base.clone(), p as u32));
            changed = true;
        }
    }
    changed.then_some(out)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.rows() < 64 || !(1..=9).contains(&x.cols()) {
        return None;
    }
    if let Some(law) = drift::propose(x, y) {
        return Some(law);
    }
    if x.cols() == 1 {
        return strips::affine(x, y, &Columns::new(x));
    }
    if let Some(law) = plateau::propose(x, y) {
        return Some(law);
    }
    let cols = Columns::new(x);
    let mut numerators = Vec::new();
    envelope::visit(x, y, &cols, |signal| {
        strips::propose(&signal, x, &cols)
            .or_else(|| exponential::propose(&signal, x, &cols))
            .or_else(|| polar::propose(&signal, x, &cols, &mut numerators))
            .or_else(|| offset::propose(&signal, x, &cols))
            .filter(|e| agrees(e, x, y))
    })
    .or_else(|| strips::affine(x, y, &cols))
}

// Project four tests out of the nuisance span. A two-term explanation
// must project to a pair of parallel vectors.
fn complement(matrix: &Mat) -> Option<Mat> {
    let rhs = Mat::from_fn(matrix.rows(), 4, |i, j| f64::from(i == j));
    let fit = eqfind_core::linalg::lstsq_gelsy_mat(matrix, &rhs, Some(1e-11)).ok()?;
    if fit.rank != matrix.cols() {
        return None;
    }
    Some(Mat::from_fn(matrix.rows(), 4, |i, j| rhs[(i, j)] - (0..matrix.cols()).map(|k| matrix[(i, k)] * fit.x[(k, j)]).sum::<f64>()))
}

fn project(dual: &Mat, samples: impl Iterator<Item = f64>) -> ([f64; 4], f64) {
    let mut v = [0.; 4];
    let mut size = 0.;
    for (t, q) in samples.zip(dual.row_iter()) {
        size += t.abs();
        for k in 0..4 {
            v[k] += t * q[k];
        }
    }
    (v, size)
}

struct Rays {
    head: [usize; 2048],
    entries: Vec<(usize, [f64; 4], usize)>,
}

impl Rays {
    fn new(n: usize) -> Self {
        Self { head: [usize::MAX; 2048], entries: Vec::with_capacity(n) }
    }

    fn clear(&mut self) {
        self.head.fill(usize::MAX);
        self.entries.clear();
    }

    // The absolute mean is sign-invariant and 1-Lipschitz in the max
    // norm. Only probe a neighboring bin within tolerance of a boundary.
    fn join(&mut self, i: usize, v: [f64; 4], mut test: impl FnMut(usize, [f64; 4]) -> Option<Expr>) -> Option<Expr> {
        let scale = (self.head.len() - 1) as f64 / 4.;
        let key = v.iter().sum::<f64>().abs() * scale;
        let margin = 4e-6 * scale;
        let bin = key as usize;
        for k in (key - margin) as usize..=(key + margin) as usize {
            let mut j = self.head[k];
            while j != usize::MAX {
                let (index, u, next) = self.entries[j];
                if ((0..4).all(|t| (v[t] - u[t]).abs() < 1e-6) || (0..4).all(|t| (v[t] + u[t]).abs() < 1e-6))
                    && let Some(law) = test(index, u)
                {
                    return Some(law);
                }
                j = next;
            }
        }
        self.entries.push((i, v, self.head[bin]));
        self.head[bin] = self.entries.len() - 1;
        None
    }
}
