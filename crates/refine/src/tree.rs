use eqfind_core::{Expr, Fun, Node, Num};

use crate::support::{Fpe, Value, evaluate, finite, power};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Val {
    Scalar(f64),
    Vector(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Add,
    Mul,
    Pow,
    Fun(Fun),
}

#[derive(Clone, Copy)]
struct Step {
    node: usize,
    op: Op,
    a: usize,
    b: Option<usize>,
}

struct Slot {
    value: Val,
    active: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Power,
    Product,
    Positive,
    Nonnegative,
    Pole,
    Reciprocal,
    Of(Fun),
}

#[derive(Clone, Copy)]
pub(crate) enum Term<'e> {
    One(&'e Expr),
    Product(&'e [Expr]),
}

pub(crate) fn split(e: &Expr) -> (Num, Term<'_>) {
    match e.node() {
        Node::Num(n) => (*n, Term::Product(&[])),
        Node::Mul(args) => match args[0].node() {
            Node::Num(c) if args.len() == 2 => (*c, Term::One(&args[1])),
            Node::Num(c) => (*c, Term::Product(&args[1..])),
            _ => (Num::ONE, Term::One(e)),
        },
        _ => (Num::ONE, Term::One(e)),
    }
}

pub(crate) enum Choices {
    List(Vec<Vec<f64>>),
    Frequencies { sine: bool, factors: Vec<Vec<f64>> },
}

pub(crate) struct Probe {
    pub params: Vec<usize>,
    pub choices: Choices,
}

pub(crate) struct Ratio {
    pub owner: usize,
    pub denominator: usize,
    pub basis: Vec<(usize, Option<usize>)>,
}

#[derive(Clone, Copy)]
enum Grad {
    Scalar(f64),
    Vector(usize),
}

pub(crate) struct Tape<'a> {
    columns: &'a [Vec<f64>],
    n: usize,
    nodes: Vec<Slot>,
    exprs: Vec<Option<Expr>>,
    values: Vec<f64>,
    inputs: Vec<Option<usize>>,
    slot: Vec<Option<usize>>,
    pub params: Vec<usize>,
    prior: Vec<Num>,
    pub priority: Vec<u8>,
    pub owners: Vec<usize>,
    steps: Vec<Step>,
    pub roots: Vec<usize>,
    pub probes: Vec<Probe>,
    pub ratios: Vec<Ratio>,
    grads: Vec<Grad>,
    adjoints: Vec<f64>,
    fresh: Vec<bool>,
    stale: bool,
    pub rounded: bool,
}

enum Arg<'s> {
    S(f64),
    V(&'s [f64]),
}

fn arg(values: &[f64], n: usize, v: Val) -> Arg<'_> {
    match v {
        Val::Scalar(x) => Arg::S(x),
        Val::Vector(at) => Arg::V(&values[at..at + n]),
    }
}

fn fill2(out: &mut [f64], a: Arg, b: Arg, f: impl Fn(f64, f64) -> f64) {
    match (a, b) {
        (Arg::V(x), Arg::V(y)) => {
            for ((o, &x), &y) in out.iter_mut().zip(x).zip(y) {
                *o = f(x, y);
            }
        }
        (Arg::V(x), Arg::S(y)) => {
            for (o, &x) in out.iter_mut().zip(x) {
                *o = f(x, y);
            }
        }
        (Arg::S(x), Arg::V(y)) => {
            for (o, &y) in out.iter_mut().zip(y) {
                *o = f(x, y);
            }
        }
        (Arg::S(x), Arg::S(y)) => out.fill(f(x, y)),
    }
}

fn fill1(out: &mut [f64], a: Arg, f: impl Fn(f64) -> f64) {
    match a {
        Arg::V(x) => {
            for (o, &x) in out.iter_mut().zip(x) {
                *o = f(x);
            }
        }
        Arg::S(x) => out.fill(f(x)),
    }
}

#[inline(always)]
fn derivative(op: Fun, x: f64, f: f64) -> f64 {
    let square = |v: f64| if (v * v).is_finite() { v * v } else { f64::NAN };
    match op {
        Fun::Sin => x.cos(),
        Fun::Cos => -x.sin(),
        Fun::Tan => 1. + f * f,
        Fun::Exp => f,
        Fun::Log => 1. / x,
        Fun::Tanh => 1. - f * f,
        Fun::Sinh => x.cosh(),
        Fun::Cosh => x.sinh(),
        Fun::Atan => 1. / (1. + square(x)),
        Fun::Asin => 1. / (1. - x * x).sqrt(),
        Fun::Acos => -1. / (1. - x * x).sqrt(),
        Fun::Asinh => 1. / (1. + square(x)).sqrt(),
        Fun::Acosh => 1. / (square(x) - 1.).sqrt(),
        Fun::Atanh => 1. / (1. - x * x),
        Fun::Abs => Fun::Sign.apply(x),
        Fun::Sign | Fun::Floor | Fun::Ceiling => 0.,
    }
}

#[derive(Clone, Copy)]
enum Src<'s> {
    S(f64),
    V(&'s [f64]),
}

#[inline]
fn zip3(out: &mut [f64], g: Src<'_>, a: Src<'_>, b: Src<'_>, f: impl Fn(f64, f64, f64) -> f64) {
    use std::iter::repeat as all;
    #[inline(always)]
    fn run(out: &mut [f64], g: impl Iterator<Item = f64>, a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>, f: &impl Fn(f64, f64, f64) -> f64) {
        for (o, ((g, a), b)) in out.iter_mut().zip(g.zip(a).zip(b)) {
            *o = f(g, a, b);
        }
    }
    let f = &f;
    match (g, a, b) {
        (Src::S(g), Src::S(a), Src::S(b)) => out.fill(f(g, a, b)),
        (Src::S(g), Src::S(a), Src::V(b)) => run(out, all(g), all(a), b.iter().copied(), f),
        (Src::S(g), Src::V(a), Src::S(b)) => run(out, all(g), a.iter().copied(), all(b), f),
        (Src::S(g), Src::V(a), Src::V(b)) => run(out, all(g), a.iter().copied(), b.iter().copied(), f),
        (Src::V(g), Src::S(a), Src::S(b)) => run(out, g.iter().copied(), all(a), all(b), f),
        (Src::V(g), Src::S(a), Src::V(b)) => run(out, g.iter().copied(), all(a), b.iter().copied(), f),
        (Src::V(g), Src::V(a), Src::S(b)) => run(out, g.iter().copied(), a.iter().copied(), all(b), f),
        (Src::V(g), Src::V(a), Src::V(b)) => run(out, g.iter().copied(), a.iter().copied(), b.iter().copied(), f),
    }
}

fn emit(adjoints: &mut Vec<f64>, used: &mut usize, n: usize, g: Grad, a: Src<'_>, b: Src<'_>, f: impl Fn(f64, f64, f64) -> f64) -> Result<Grad, Fpe> {
    if let (Grad::Scalar(g), Src::S(a), Src::S(b)) = (g, a, b) {
        let z = f(g, a, b);
        return if z.is_finite() { Ok(Grad::Scalar(z)) } else { Err(Fpe) };
    }
    let at = *used;
    *used += n;
    if adjoints.len() < *used {
        adjoints.resize(*used, 0.);
    }
    let (done, rest) = adjoints.split_at_mut(at);
    let out = &mut rest[..n];
    let g = match g {
        Grad::Scalar(g) => Src::S(g),
        Grad::Vector(from) => Src::V(&done[from..from + n]),
    };
    zip3(out, g, a, b, f);
    finite(out).map(|()| Grad::Vector(at))
}

impl<'a> Tape<'a> {
    pub(crate) fn new(columns: &'a [Vec<f64>], n: usize) -> Self {
        Tape {
            columns,
            n,
            nodes: Vec::new(),
            exprs: Vec::new(),
            values: Vec::new(),
            inputs: vec![None; columns.len()],
            slot: Vec::new(),
            params: Vec::new(),
            prior: Vec::new(),
            priority: Vec::new(),
            owners: Vec::new(),
            steps: Vec::new(),
            roots: Vec::new(),
            probes: Vec::new(),
            ratios: Vec::new(),
            grads: Vec::new(),
            adjoints: Vec::new(),
            fresh: Vec::new(),
            stale: true,
            rounded: false,
        }
    }

    fn column(&self, at: usize) -> &[f64] {
        &self.values[at..at + self.n]
    }

    pub(crate) fn read(&self, node: usize, out: &mut [f64]) {
        match self.nodes[node].value {
            Val::Scalar(x) => out.fill(x),
            Val::Vector(at) => out.copy_from_slice(self.column(at)),
        }
    }

    pub(crate) fn moves(&self, node: usize) -> bool {
        self.nodes[node].active
    }

    pub(crate) fn parameter_value(&self, index: usize) -> f64 {
        self.scalar(self.params[index])
    }

    fn scalar(&self, node: usize) -> f64 {
        match self.nodes[node].value {
            Val::Scalar(x) => x,
            Val::Vector(at) => self.values[at],
        }
    }

    fn push(&mut self, value: Val, active: bool, expr: Option<Expr>) -> usize {
        self.nodes.push(Slot { value, active });
        self.exprs.push(expr);
        self.slot.push(None);
        self.nodes.len() - 1
    }

    fn alloc(&mut self) -> usize {
        let at = self.values.len();
        self.values.resize(at + self.n, 0.);
        at
    }

    fn constant(&mut self, value: f64, expr: Expr) -> usize {
        self.push(Val::Scalar(value), false, Some(expr))
    }

    fn input(&mut self, index: usize) -> usize {
        if let Some(node) = self.inputs[index] {
            return node;
        }
        let at = self.alloc();
        self.values[at..].copy_from_slice(&self.columns[index]);
        let node = self.push(Val::Vector(at), false, Some(Expr::sym(index)));
        self.inputs[index] = Some(node);
        node
    }

    fn parameter(&mut self, value: Num, priority: u8) -> usize {
        let node = self.push(Val::Scalar(value.to_f64()), true, None);
        self.slot[node] = Some(self.params.len());
        self.priority.push(priority);
        self.owners.push(self.roots.len());
        self.params.push(node);
        self.prior.push(value);
        node
    }

    fn fold(&self, node: usize, start: f64, f: impl Fn(f64, f64) -> f64) -> f64 {
        match self.nodes[node].value {
            Val::Scalar(x) => x,
            Val::Vector(at) => self.column(at).iter().fold(start, |acc, &x| f(acc, x)),
        }
    }

    fn min(&self, node: usize) -> f64 {
        self.fold(node, f64::INFINITY, f64::min)
    }

    fn max(&self, node: usize) -> f64 {
        self.fold(node, f64::NEG_INFINITY, f64::max)
    }

    fn max_abs(&self, node: usize) -> f64 {
        match self.nodes[node].value {
            Val::Scalar(x) => x.abs(),
            Val::Vector(at) => self.column(at).iter().fold(0., |acc: f64, x| acc.max(x.abs())),
        }
    }

    fn compute(&mut self, step: Step) -> Result<(), Fpe> {
        let n = self.n;
        let a = self.nodes[step.a].value;
        let b = step.b.map(|b| self.nodes[b].value);
        let at = match self.nodes[step.node].value {
            Val::Scalar(_) => {
                let (x, y) = (self.scalar(step.a), step.b.map_or(0., |b| self.scalar(b)));
                let z = match step.op {
                    Op::Add => x + y,
                    Op::Mul => x * y,
                    Op::Pow => power(x, y),
                    Op::Fun(f) => f.apply(x),
                };
                self.nodes[step.node].value = Val::Scalar(z);
                return if z.is_finite() { Ok(()) } else { Err(Fpe) };
            }
            Val::Vector(at) => at,
        };
        let (done, rest) = self.values.split_at_mut(at);
        let out = &mut rest[..n];
        let a = arg(done, n, a);
        match (step.op, b.map(|b| arg(done, n, b))) {
            (Op::Add, Some(b)) => fill2(out, a, b, |x, y| x + y),
            (Op::Mul, Some(b)) => fill2(out, a, b, |x, y| x * y),
            (Op::Pow, Some(Arg::S(e))) => {
                if e == 2. {
                    fill1(out, a, |x| x * x)
                } else if e == 0.5 {
                    fill1(out, a, f64::sqrt)
                } else if e == -1. {
                    fill1(out, a, |x| 1. / x)
                } else {
                    fill1(out, a, |x| x.powf(e))
                }
            }
            (Op::Pow, Some(b)) => fill2(out, a, b, f64::powf),
            (Op::Fun(f), _) => fill1(out, a, |x| f.apply(x)),
            (_, None) => return Err(Fpe),
        }
        finite(out)
    }

    fn apply(&mut self, op: Op, a: usize, b: Option<usize>) -> Result<usize, Fpe> {
        let vector = |node: usize| matches!(self.nodes[node].value, Val::Vector(_));
        let value = if vector(a) || b.is_some_and(vector) { Val::Vector(self.alloc()) } else { Val::Scalar(0.) };
        let active = self.nodes[a].active || b.is_some_and(|b| self.nodes[b].active);
        let node = self.push(value, active, None);
        let step = Step { node, op, a, b };
        self.compute(step)?;
        self.steps.push(step);
        Ok(node)
    }

    fn rescale(&mut self, total: usize, source: usize, scale: f64) -> Result<(), Fpe> {
        let n = self.n;
        match (self.nodes[total].value, self.nodes[source].value) {
            (Val::Vector(at), Val::Vector(from)) if from < at => {
                let (done, rest) = self.values.split_at_mut(at);
                for (o, &x) in rest[..n].iter_mut().zip(&done[from..from + n]) {
                    *o = scale * x;
                }
                finite(&rest[..n])
            }
            (Val::Vector(at), Val::Vector(_)) => {
                for x in &mut self.values[at..at + n] {
                    *x *= scale;
                }
                finite(&self.values[at..at + n])
            }
            (_, source) => {
                let Val::Scalar(x) = source else { return Err(Fpe) };
                let z = scale * x;
                self.nodes[total].value = Val::Scalar(z);
                if z.is_finite() { Ok(()) } else { Err(Fpe) }
            }
        }
    }

    pub(crate) fn root(&mut self, term: Term<'_>) -> Result<(), Fpe> {
        let node = self.term(term, true)?;
        self.roots.push(node);
        Ok(())
    }

    fn factor(&mut self, e: &Expr) -> Result<usize, Fpe> {
        if e.is_add() || e.is_sym() { self.argument(e, Family::Product, false, true) } else { self.term(Term::One(e), false) }
    }

    fn product(&mut self, args: &[Expr]) -> Result<usize, Fpe> {
        let Some((first, rest)) = args.split_first() else { return Ok(self.constant(1., Expr::one())) };
        let mut product = self.factor(first)?;
        for e in rest {
            let part = self.factor(e)?;
            product = self.apply(Op::Mul, product, Some(part))?;
        }
        Ok(product)
    }

    fn term(&mut self, term: Term<'_>, free_offset: bool) -> Result<usize, Fpe> {
        let expr = match term {
            Term::Product(args) => return self.product(args),
            Term::One(expr) => expr,
        };
        match expr.node() {
            Node::Sym(s) => match s.input().filter(|&i| i < self.columns.len()) {
                Some(index) => Ok(self.input(index)),
                None => Err(Fpe),
            },
            Node::Mul(args) => self.product(args),
            Node::Pow(base, exponent) => {
                let (a, b);
                if exponent.is_constant() {
                    let p = exponent.to_f64();
                    let family = if p.fract() != 0. {
                        if p < 0. { Family::Positive } else { Family::Nonnegative }
                    } else if p == -1. {
                        Family::Reciprocal
                    } else if p < 0. {
                        Family::Pole
                    } else {
                        Family::Power
                    };
                    a = self.argument(base, family, false, true)?;
                    b = if exponent.is_float() && self.min(a) > 0. { self.parameter(Num::Float(p), 0) } else { self.constant(p, exponent.clone()) };
                } else {
                    a = self.argument(base, Family::Positive, true, true)?;
                    b = self.argument(exponent, Family::Power, true, true)?;
                }
                self.apply(Op::Pow, a, Some(b))
            }
            Node::Fun(op, inner) if !matches!(op, Fun::Sign | Fun::Floor | Fun::Ceiling) => {
                let scale = *op != Fun::Abs && !(*op == Fun::Log && free_offset);
                let a = self.argument(inner, Family::Of(*op), scale, *op != Fun::Exp)?;
                self.apply(Op::Fun(*op), a, None)
            }
            _ => {
                let value = match evaluate(expr, self.columns, self.n)? {
                    Value::Scalar(x) => Val::Scalar(x),
                    Value::Column(c) => {
                        let at = self.alloc();
                        self.values[at..].copy_from_slice(c);
                        Val::Vector(at)
                    }
                    Value::Vector(v) => {
                        let at = self.alloc();
                        self.values[at..].copy_from_slice(&v);
                        Val::Vector(at)
                    }
                };
                Ok(self.push(value, false, Some(expr.clone())))
            }
        }
    }

    fn argument(&mut self, expr: &Expr, family: Family, scale: bool, shift: bool) -> Result<usize, Fpe> {
        let (constant, pieces): (Num, &[Expr]) = match expr.node() {
            Node::Num(n) => return Ok(self.constant(n.to_f64(), expr.clone())),
            Node::Add(args) => match args[0].node() {
                Node::Num(n) => (*n, &args[1..]),
                _ => (Num::ZERO, args),
            },
            _ => (Num::ZERO, std::slice::from_ref(expr)),
        };
        let unit = |c: Num| c.to_f64().abs() == 1.;
        let mut fixed_offset =
            !scale && matches!(family, Family::Of(Fun::Log) | Family::Positive | Family::Nonnegative) && pieces.len() == 1 && constant.is_positive();
        let mut pivot = None;
        if !(scale || fixed_offset) {
            pivot = Some(pieces.iter().position(|t| unit(split(t).0)).unwrap_or(0));
        }
        let mut basis: Vec<(usize, Option<usize>)> = Vec::new();
        let mut total: Option<usize> = None;
        for (i, piece) in pieces.iter().enumerate() {
            let (c, rest) = split(piece);
            let factor = self.term(rest, shift)?;
            if fixed_offset && family == Family::Nonnegative && self.min(factor) == 0. {
                (fixed_offset, pivot) = (false, Some(i));
            }
            let term = if pivot != Some(i) {
                let multiplier = self.parameter(c, if unit(c) { 1 } else { 0 });
                basis.push((multiplier, Some(factor)));
                self.apply(Op::Mul, multiplier, Some(factor))?
            } else if !c.is_one() {
                let fixed = self.constant(c.to_f64(), Expr::num(c));
                self.apply(Op::Mul, fixed, Some(factor))?
            } else {
                factor
            };
            total = Some(match total {
                None => term,
                Some(sum) => self.apply(Op::Add, sum, Some(term))?,
            });
        }
        let Some(mut total) = total else { return Err(Fpe) };

        let offset = if fixed_offset {
            Some(self.constant(constant.to_f64(), Expr::num(constant)))
        } else if shift {
            let optional = matches!(family, Family::Power | Family::Product | Family::Of(Fun::Abs));
            Some(self.parameter(
                constant,
                if !constant.is_zero() {
                    0
                } else if optional {
                    2
                } else {
                    1
                },
            ))
        } else {
            None
        };
        if family == Family::Of(Fun::Exp) {
            let high = self.max(total);
            if high.abs() > 600. {
                let adjustment = 2. / self.max_abs(total);
                if !adjustment.is_finite() {
                    return Err(Fpe);
                }
                for &(knob, _) in &basis {
                    let moved = self.scalar(knob) * adjustment;
                    if !moved.is_finite() {
                        return Err(Fpe);
                    }
                    self.nodes[knob].value = Val::Scalar(moved);
                }
                self.rescale(total, total, adjustment)?;
            }
        }
        self.seed(family, total, &basis, offset)?;
        if let Some(offset) = offset {
            total = self.apply(Op::Add, total, Some(offset))?;
            if family == Family::Reciprocal {
                basis.push((offset, None));
                let knobs = basis.iter().filter_map(|&(knob, factor)| Some((self.slot[knob]?, factor))).collect();
                self.ratios.push(Ratio { owner: self.roots.len(), denominator: total, basis: knobs });
            }
        }
        Ok(total)
    }

    fn seed(&mut self, family: Family, total: usize, basis: &[(usize, Option<usize>)], offset: Option<usize>) -> Result<(), Fpe> {
        if matches!(family, Family::Power | Family::Product | Family::Of(Fun::Abs)) {
            return Ok(());
        }
        let slots = |tape: &Self, nodes: &[usize]| nodes.iter().filter_map(|&node| tape.slot[node]).collect::<Vec<_>>();
        if let Family::Of(op @ (Fun::Sin | Fun::Cos)) = family {
            if basis.len() <= 2
                && let Some(offset) = offset
            {
                let mut nodes: Vec<usize> = basis.iter().map(|b| b.0).collect();
                nodes.push(offset);
                let factors = basis
                    .iter()
                    .filter_map(|b| b.1)
                    .map(|factor| match self.nodes[factor].value {
                        Val::Scalar(x) => vec![x],
                        Val::Vector(at) => self.column(at).to_vec(),
                    })
                    .collect();
                self.probes.push(Probe { params: slots(self, &nodes), choices: Choices::Frequencies { sine: op == Fun::Sin, factors } });
            }
            return Ok(());
        }
        let single = if let [(multiplier, Some(factor))] = *basis { Some((multiplier, factor)) } else { None };
        let (lo, hi) = (self.min(total), self.max(total));
        let width = hi - lo;
        if width == 0. || !width.is_finite() {
            return Ok(());
        }
        let fixed = offset.filter(|&offset| !self.nodes[offset].active);
        if let Some(offset) = fixed {
            let Some((multiplier, factor)) = single else { return Err(Fpe) };
            let anchor = self.scalar(offset);
            let size = anchor * self.scalar(multiplier).abs() / lo.abs().max(hi.abs());
            let choices: Vec<Vec<f64>> = [0.5, -0.5, 2., -2.].iter().map(|k| vec![size * k]).collect();
            if lo + anchor <= 0. {
                self.nodes[multiplier].value = Val::Scalar(choices[0][0]);
                self.rescale(total, factor, choices[0][0])?;
            }
            self.probes.push(Probe { params: slots(self, &[multiplier]), choices: Choices::List(choices) });
        } else if matches!(family, Family::Positive | Family::Nonnegative | Family::Pole | Family::Reciprocal | Family::Of(Fun::Log)) {
            let Some(offset) = offset else { return Err(Fpe) };
            let shift = self.scalar(offset);
            let gaps = [0.25, 0.01, 2.];
            let mut above: Vec<f64> = gaps.iter().map(|gap| -lo + width * gap).collect();
            let invalid = match family {
                Family::Pole | Family::Reciprocal => {
                    above = gaps.iter().flat_map(|gap| [-lo + width * gap, -hi - width * gap]).collect();
                    match self.nodes[total].value {
                        Val::Scalar(x) => x + shift == 0.,
                        Val::Vector(at) => self.column(at).iter().any(|x| x + shift == 0.),
                    }
                }
                Family::Nonnegative => {
                    above.push(-lo);
                    lo + shift < 0.
                }
                _ => lo + shift <= 0.,
            };
            if invalid {
                self.nodes[offset].value = Val::Scalar(above.remove(0));
            }
            self.probes.push(Probe { params: slots(self, &[offset]), choices: Choices::List(above.into_iter().map(|b| vec![b]).collect()) });
        } else if let Some((multiplier, factor)) = single {
            let slope = self.scalar(multiplier);
            if slope == 0. {
                return Err(Fpe);
            }
            let unit = slope.abs() / width;
            let center = (lo + width * 0.5) / slope;
            match family {
                Family::Of(Fun::Exp) => {
                    let choices = [2., -2., 8., -8.].iter().map(|k| vec![unit * k]).collect();
                    self.probes.push(Probe { params: slots(self, &[multiplier]), choices: Choices::List(choices) });
                }
                Family::Of(op @ (Fun::Tanh | Fun::Atan | Fun::Asin | Fun::Acos | Fun::Atanh)) => {
                    let Some(offset) = offset else { return Err(Fpe) };
                    let choices = [1., 4., 12.].iter().map(|k| vec![unit * k, -center * unit * k]).collect();
                    self.probes.push(Probe { params: slots(self, &[multiplier, offset]), choices: Choices::List(choices) });
                    let shift = self.scalar(offset);
                    if op != Fun::Tanh && op != Fun::Atan && (lo + shift).abs().max((hi + shift).abs()) >= 1. {
                        self.nodes[multiplier].value = Val::Scalar(unit);
                        self.nodes[offset].value = Val::Scalar(-center * unit);
                        self.rescale(total, factor, unit)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn forward(&mut self, p: &[f64]) -> Result<(), Fpe> {
        let all = std::mem::replace(&mut self.stale, true);
        self.fresh.resize(self.nodes.len(), false);
        for (&node, &value) in self.params.iter().zip(p) {
            self.fresh[node] = all || self.scalar(node).to_bits() != value.to_bits();
            self.nodes[node].value = Val::Scalar(value);
        }
        for i in 0..self.steps.len() {
            let step = self.steps[i];
            if self.nodes[step.node].active {
                let moved = all || self.fresh[step.a] || step.b.is_some_and(|b| self.fresh[b]);
                self.fresh[step.node] = moved;
                if moved {
                    self.compute(step)?;
                }
            }
        }
        self.stale = false;
        Ok(())
    }

    pub(crate) fn backward(&mut self) -> Result<(), Fpe> {
        let Tape { n, nodes, values, steps, grads, adjoints, rounded, .. } = self;
        let (n, rounded) = (*n, *rounded);
        grads.clear();
        grads.resize(nodes.len(), Grad::Scalar(1.));
        let mut used = 0;
        let src = |v: Val| match v {
            Val::Scalar(x) => Src::S(x),
            Val::Vector(at) => Src::V(&values[at..at + n]),
        };
        let bound = |v: Val, start: f64, f: fn(f64, f64) -> f64| match v {
            Val::Scalar(x) => x,
            Val::Vector(at) => values[at..at + n].iter().fold(start, |acc, &x| f(acc, x)),
        };
        for &Step { node, op, a, b } in steps.iter().rev() {
            if !nodes[node].active {
                continue;
            }
            let g = grads[node];
            let (x, y) = (src(nodes[a].value), src(nodes[node].value));
            macro_rules! chain {
                ($($f:ident)*) => {
                    match op {
                        Op::Fun(f) => match f {
                            $(Fun::$f => emit(adjoints, &mut used, n, g, x, y, |g, x, y| g * derivative(Fun::$f, x, y))?,)*
                        },
                        _ => unreachable!("only functions take one operand"),
                    }
                };
            }
            match (op, b) {
                (Op::Add, Some(b)) => {
                    grads[a] = g;
                    grads[b] = g;
                }
                (Op::Mul, Some(b)) => {
                    let other = src(nodes[b].value);
                    if nodes[a].active {
                        grads[a] = emit(adjoints, &mut used, n, g, other, Src::S(0.), |g, o, _| g * o)?;
                    }
                    if nodes[b].active {
                        grads[b] = emit(adjoints, &mut used, n, g, x, Src::S(0.), |g, o, _| g * o)?;
                    }
                }
                (Op::Pow, Some(b)) => {
                    let exponent = nodes[b].value;
                    if nodes[a].active {
                        grads[a] = match exponent {
                            Val::Scalar(e) => {
                                let singular = !nodes[b].active && 0. < e && e < 1. && bound(nodes[a].value, f64::INFINITY, f64::min) == 0.;
                                let k = e - 1.;
                                let root = rounded && k == -0.5;
                                if singular {
                                    let step = f64::max(1e-300, bound(nodes[a].value, f64::NEG_INFINITY, f64::max) * 1e-8);
                                    emit(adjoints, &mut used, n, g, x, Src::S(0.), |g, x, _| g * e * power(if x == 0. { step } else { x }, k))?
                                } else {
                                    emit(adjoints, &mut used, n, g, x, Src::S(0.), |g, x, _| g * e * if root { 1. / x.sqrt() } else { power(x, k) })?
                                }
                            }
                            Val::Vector(_) => emit(adjoints, &mut used, n, g, x, src(exponent), |g, x, e| g * e * x.powf(e - 1.))?,
                        };
                    }
                    if nodes[b].active {
                        grads[b] = emit(adjoints, &mut used, n, g, y, x, |g, y, x| g * y * x.ln())?;
                    }
                }
                (Op::Fun(_), _) => grads[a] = chain!(Exp Log Sin Cos Tan Asin Acos Atan Sinh Cosh Tanh Asinh Acosh Atanh Abs Sign Floor Ceiling),
                _ => return Err(Fpe),
            }
        }
        Ok(())
    }

    pub(crate) fn gradient(&self, index: usize, out: &mut [f64]) {
        match self.grads[self.params[index]] {
            Grad::Scalar(g) => out.fill(g),
            Grad::Vector(at) => out.copy_from_slice(&self.adjoints[at..at + self.n]),
        }
    }

    pub(crate) fn expression(&mut self, p: &[f64], weights: &[f64], intercept: f64, snap: bool) -> Expr {
        let number = |x: f64, prior: Option<Num>| {
            if snap {
                if let Some(prior) = prior
                    && (x - prior.to_f64()).abs() <= 1e-11 * x.abs().max(1.)
                {
                    return Expr::num(prior);
                }
                if x == 0. || (0.5 <= x.abs() && x.abs() < 1e6 && (x - x.round_ties_even()).abs() < 1e-11) {
                    return Expr::int(x.round_ties_even() as i128);
                }
            }
            Expr::float(x)
        };
        for ((&node, &value), &prior) in self.params.iter().zip(p).zip(&self.prior) {
            self.exprs[node] = Some(number(value, Some(prior)));
        }
        for &Step { node, op, a, b } in &self.steps {
            let (Some(left), right) = (&self.exprs[a], b.and_then(|b| self.exprs[b].as_ref())) else { continue };
            let built = match (op, right) {
                (Op::Add, Some(right)) => left + right,
                (Op::Mul, Some(right)) => left * right,
                (Op::Pow, Some(right)) => left.pow(right),
                (Op::Fun(f), _) => left.apply(f),
                _ => continue,
            };
            self.exprs[node] = Some(built);
        }
        let terms = self.roots.iter().zip(weights).filter_map(|(&root, &w)| Some(number(w, None) * self.exprs[root].as_ref()?));
        Expr::sum(std::iter::once(number(intercept, None)).chain(terms))
    }
}
