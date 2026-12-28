use num_bigint::BigInt;
use rustc_hash::FxHashMap;

use eqfind_core::linalg::{argmax, argmin, max_abs, std};
use eqfind_core::{Expr, Fun, Mat, Node, Num, Rat};

use eqfind_mpmath::elefun;
use eqfind_mpmath::mpf::{self, Fallible, Fault, Mpf, Round};

const REPLAY_DIGITS: u32 = 70;

pub(crate) fn digits_to_bits(digits: u32) -> u64 {
    ((f64::from(digits) + 1.) * 3.3219280948873626).round_ties_even().max(1.) as u64
}

#[derive(Clone, Copy, Debug)]
enum Arg {
    Const(u32),
    Input(u32),
    Reg(u32),
}

#[derive(Clone, Debug)]
enum Step {
    Add(Arg, Arg),
    Mul(Arg, Arg),
    Div(Arg, Arg),
    Sqrt(Arg),
    PowInt(Arg, BigInt),
    Pow(Arg, Arg),
    Fun(Fun, Arg),
}

#[derive(Clone, Debug)]
struct Program {
    prec: u64,
    consts: Vec<Mpf>,
    steps: Vec<Step>,
    root: Arg,
}

struct Compiler {
    prec: u64,
    inputs: usize,
    consts: Vec<Mpf>,
    steps: Vec<Step>,
    seen: FxHashMap<Expr, Arg>,
}

fn reading(x: f64, prec: u64) -> Mpf {
    let exact = Mpf::from_f64(x);
    if prec >= 53 { exact } else { mpf::pos(&exact, prec, Round::Nearest) }
}

fn apply(f: Fun, x: &Mpf, prec: u64) -> Fallible<Mpf> {
    let rnd = Round::Nearest;
    match f {
        Fun::Exp => elefun::exp(x, prec, rnd),
        Fun::Log => elefun::log(x, prec, rnd),
        Fun::Sin => elefun::sin(x, prec, rnd),
        Fun::Cos => elefun::cos(x, prec, rnd),
        Fun::Tan => elefun::tan(x, prec, rnd),
        Fun::Asin => elefun::asin(x, prec, rnd),
        Fun::Acos => elefun::acos(x, prec, rnd),
        Fun::Atan => elefun::atan(x, prec, rnd),
        Fun::Sinh => elefun::sinh(x, prec, rnd),
        Fun::Cosh => elefun::cosh(x, prec, rnd),
        Fun::Tanh => elefun::tanh(x, prec, rnd),
        Fun::Asinh => elefun::asinh(x, prec, rnd),
        Fun::Acosh => elefun::acosh(x, prec, rnd),
        Fun::Atanh => elefun::atanh(x, prec, rnd),
        Fun::Abs => Ok(mpf::abs(x)),
        Fun::Sign => Ok(if x.is_zero() || x.is_nan() {
            x.clone()
        } else if mpf::gt(x, &Mpf::zero()) {
            Mpf::one()
        } else {
            Mpf::neg_one()
        }),
        Fun::Floor => Ok(mpf::floor(x, prec, rnd)),
        Fun::Ceiling => Ok(mpf::ceil(x, prec, rnd)),
    }
}

fn compute<'a>(step: &Step, prec: u64, get: impl Fn(Arg) -> &'a Mpf) -> Fallible<Mpf> {
    let rnd = Round::Nearest;
    match step {
        Step::Add(a, b) => mpf::add(get(*a), get(*b), prec, rnd),
        Step::Mul(a, b) => Ok(mpf::mul(get(*a), get(*b), prec, rnd)),
        Step::Div(a, b) => mpf::div(get(*a), get(*b), prec, rnd),
        Step::Sqrt(a) => mpf::sqrt(get(*a), prec, rnd),
        Step::PowInt(a, n) => mpf::pow_int(get(*a), n, prec, rnd),
        Step::Pow(a, b) => elefun::pow(get(*a), get(*b), prec, rnd),
        Step::Fun(f, a) => apply(*f, get(*a), prec),
    }
}

impl Compiler {
    fn constant(&mut self, value: Mpf) -> Arg {
        self.consts.push(value);
        Arg::Const(self.consts.len() as u32 - 1)
    }

    fn emit(&mut self, step: Step) -> Fallible<Arg> {
        let fixed = match &step {
            Step::Add(a, b) | Step::Mul(a, b) | Step::Div(a, b) | Step::Pow(a, b) => matches!((a, b), (Arg::Const(_), Arg::Const(_))),
            Step::Sqrt(a) | Step::PowInt(a, _) | Step::Fun(_, a) => matches!(a, Arg::Const(_)),
        };
        if fixed {
            let consts = &self.consts;
            let value = compute(&step, self.prec, |a| match a {
                Arg::Const(i) => &consts[i as usize],
                _ => unreachable!("a fixed step reads constants only"),
            })?;
            return Ok(self.constant(value));
        }
        self.steps.push(step);
        Ok(Arg::Reg(self.steps.len() as u32 - 1))
    }

    fn rational(&mut self, r: Rat) -> Fallible<Arg> {
        let p = Mpf::from_int(&BigInt::from(r.numer()));
        if r.is_integer() {
            return Ok(self.constant(p));
        }
        let (prec, rnd) = (self.prec, Round::Nearest);
        let q = Mpf::from_int(&BigInt::from(r.denom()));
        let value = mpf::div(&mpf::pos(&p, prec, rnd), &mpf::pos(&q, prec, rnd), prec, rnd)?;
        Ok(self.constant(value))
    }

    fn product(&mut self, parts: &[Arg]) -> Fallible<Arg> {
        let mut acc = parts[0];
        for p in &parts[1..] {
            acc = self.emit(Step::Mul(acc, *p))?;
        }
        Ok(acc)
    }

    fn rational_power(&mut self, base: Arg, e: Rat) -> Fallible<Arg> {
        if e == Rat::HALF {
            return self.emit(Step::Sqrt(base));
        }
        if e == -Rat::HALF {
            let root = self.emit(Step::Sqrt(base))?;
            let one = self.constant(Mpf::one());
            return self.emit(Step::Div(one, root));
        }
        if e == Rat::NEG_ONE {
            let one = self.constant(Mpf::one());
            return self.emit(Step::Div(one, base));
        }
        if e.is_integer() {
            return self.emit(Step::PowInt(base, BigInt::from(e.numer())));
        }
        let exponent = self.rational(e)?;
        self.emit(Step::Pow(base, exponent))
    }

    fn visit(&mut self, e: &Expr) -> Fallible<Arg> {
        if let Some(&a) = self.seen.get(e) {
            return Ok(a);
        }
        let out = match e.node() {
            Node::Num(Num::Rat(r)) => self.rational(*r)?,
            Node::Num(Num::Float(x)) => self.constant(reading(*x, self.prec)),
            Node::Sym(s) => match s.input().filter(|i| *i < self.inputs) {
                Some(i) => Arg::Input(i as u32),
                None => return Err(Fault::Range),
            },
            Node::Pi => self.constant(elefun::pi(self.prec, Round::Nearest)),
            Node::E => self.constant(elefun::e(self.prec, Round::Nearest)),
            Node::Special(_) => return Err(Fault::Range),
            Node::Add(args) => {
                let mut acc = self.visit(&args[0])?;
                for a in &args[1..] {
                    let term = self.visit(a)?;
                    acc = self.emit(Step::Add(acc, term))?;
                }
                acc
            }
            Node::Mul(args) => {
                let (mut top, mut bottom) = (Vec::new(), Vec::new());
                for a in args.iter() {
                    match a.node() {
                        Node::Pow(b, x) if x.as_rat().is_some_and(Rat::is_negative) => {
                            let base = self.visit(b)?;
                            let positive = -x.as_rat().expect("checked");
                            bottom.push(if positive.is_one() { base } else { self.rational_power(base, positive)? });
                        }
                        _ => top.push(self.visit(a)?),
                    }
                }
                if top.is_empty() {
                    top.push(self.constant(Mpf::one()));
                }
                let numerator = self.product(&top)?;
                if bottom.is_empty() {
                    numerator
                } else {
                    let denominator = self.product(&bottom)?;
                    self.emit(Step::Div(numerator, denominator))?
                }
            }
            Node::Pow(b, x) => {
                let base = self.visit(b)?;
                match x.as_rat() {
                    Some(r) => self.rational_power(base, r)?,
                    None => {
                        let exponent = self.visit(x)?;
                        self.emit(Step::Pow(base, exponent))?
                    }
                }
            }
            Node::Fun(f, a) => {
                let arg = self.visit(a)?;
                self.emit(Step::Fun(*f, arg))?
            }
        };
        self.seen.insert(e.clone(), out);
        Ok(out)
    }
}

impl Program {
    fn new(expr: &Expr, inputs: usize, prec: u64) -> Fallible<Program> {
        let mut c = Compiler { prec, inputs, consts: Vec::new(), steps: Vec::new(), seen: FxHashMap::default() };
        let root = c.visit(expr)?;
        Ok(Program { prec, consts: c.consts, steps: c.steps, root })
    }

    fn eval(&self, row: &[Mpf], scratch: &mut Vec<Mpf>) -> Fallible<Mpf> {
        scratch.clear();
        for step in &self.steps {
            let value = compute(step, self.prec, |a| self.get(a, row, scratch))?;
            scratch.push(value);
        }
        Ok(self.get(self.root, row, scratch).clone())
    }

    fn get<'a>(&'a self, a: Arg, row: &'a [Mpf], regs: &'a [Mpf]) -> &'a Mpf {
        match a {
            Arg::Const(i) => &self.consts[i as usize],
            Arg::Input(i) => &row[i as usize],
            Arg::Reg(i) => &regs[i as usize],
        }
    }
}

fn audit_rows(y: &[f64], limit: usize) -> Vec<usize> {
    let n = y.len();
    let magnitudes: Vec<f64> = y.iter().map(|v| v.abs()).collect();
    let mut rows = vec![argmin(y), argmax(y), argmin(&magnitudes)];
    let count = limit.saturating_sub(3).max(2);
    let step = (n - 1) as f64 / (count - 1) as f64;
    rows.extend((0..count - 1).map(|i| (i as f64 * step).floor() as usize));
    rows.push(n - 1);
    rows.sort_unstable();
    rows.dedup();
    rows
}

pub fn replay(expr: &Expr, x: &Mat, y: &[f64], limit: Option<usize>) -> f64 {
    let n = y.len();
    if n == 0 || x.rows() < n {
        return f64::INFINITY;
    }
    let prec = digits_to_bits(REPLAY_DIGITS);
    let rnd = Round::Nearest;
    let rows = match limit {
        Some(limit) if n > limit => audit_rows(y, limit),
        _ => (0..n).collect(),
    };
    let unit = max_abs(y);
    let spread = if unit != 0. {
        let scaled: Vec<f64> = y.iter().map(|v| v / unit).collect();
        mpf::mul(&reading(unit, prec), &Mpf::from_f64(std(&scaled)), prec, rnd)
    } else {
        Mpf::zero()
    };
    let Ok(program) = Program::new(expr, x.cols(), prec) else { return f64::INFINITY };
    let mut scratch = Vec::with_capacity(program.steps.len());
    let mut readings: Vec<Mpf> = Vec::with_capacity(x.cols());
    let mut errors = Vec::with_capacity(rows.len());
    for i in rows {
        readings.clear();
        readings.extend(x.row(i).iter().map(|v| reading(*v, prec)));
        let Ok(pred) = program.eval(&readings, &mut scratch) else { return f64::INFINITY };
        if !pred.is_finite() {
            return f64::INFINITY;
        }
        let Ok(error) = mpf::sub(&pred, &reading(y[i], prec), prec, rnd) else { return f64::INFINITY };
        errors.push(mpf::abs(&error));
    }
    if spread.is_zero() {
        return if errors.iter().any(|e| !e.is_zero()) { f64::INFINITY } else { 0. };
    }
    let two = BigInt::from(2);
    let root_mean_square = (|| {
        let squares = errors.iter().map(|e| mpf::pow_int(&mpf::div(e, &spread, prec, rnd)?, &two, prec, rnd)).collect::<Fallible<Vec<Mpf>>>()?;
        let total = mpf::sum(&squares, prec, rnd)?;
        mpf::sqrt(&mpf::div(&total, &Mpf::from_i64(errors.len() as i64), prec, rnd)?, prec, rnd)
    })();
    root_mean_square.map_or(f64::INFINITY, |v| v.to_f64(rnd))
}
