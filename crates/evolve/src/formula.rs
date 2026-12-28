use std::rc::Rc;

use crate::{NODES, Op, Tree, discover};
use eqfind_core::{Expr, Fun, Mat, Node, Num, Rat};
use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, ToPrimitive, Zero};
use rustc_hash::FxHashMap;

type Code = Rc<Vec<(Op, f64)>>;

fn number(x: f64) -> Expr {
    if x.fract() == 0. && x.abs() <= 1e6 { Expr::int(x as i128) } else { Expr::float(x) }
}

fn real_number(e: &Expr) -> Option<f64> {
    (e.is_constant() && !e.has_special()).then(|| e.to_f64()).filter(|v| !v.is_nan())
}

struct Encoder {
    inputs: usize,
    seen: FxHashMap<Expr, Option<Code>>,
    programs: Vec<Tree>,
}

impl Encoder {
    fn visit(&mut self, expr: &Expr) -> Option<Code> {
        if let Node::Sym(s) = expr.node() {
            return s.input().filter(|j| *j < self.inputs).map(|j| Rc::new(vec![(Op::Var, j as f64)]));
        }
        if let Some(known) = self.seen.get(expr) {
            return known.clone();
        }
        let code = self.encode(expr);
        if let Some(code) = &code
            && code.last().is_some_and(|(op, _)| *op != Op::Gain)
        {
            self.programs.push(Tree::from_postfix(code.iter().copied()).expect("encoded programs are single expressions within the node limit"));
        }
        self.seen.insert(expr.clone(), code.clone());
        code
    }

    fn encode(&mut self, expr: &Expr) -> Option<Code> {
        let code: Vec<(Op, f64)> = match expr.node() {
            Node::Sym(_) | Node::Num(_) | Node::Pi | Node::E | Node::Special(_) => return None,
            Node::Fun(f, arg) => {
                let child = self.visit(arg);
                let op = match f {
                    Fun::Log => Op::Log,
                    Fun::Exp => Op::Exp,
                    Fun::Sin => Op::Sin,
                    Fun::Cos => Op::Cos,
                    Fun::Tanh => Op::Tanh,
                    Fun::Abs => Op::Abs,
                    _ => return None,
                };
                let mut code = child?.to_vec();
                code.push((op, 1.));
                code
            }
            Node::Pow(base, exponent) => {
                let (child, _) = (self.visit(base), self.visit(exponent));
                let child = child?;
                let value = real_number(exponent)?;
                let op = match exponent.as_rat() {
                    Some(r) if r == Rat::int(2) => Op::Square,
                    Some(r) if r == Rat::int(3) => Op::Cube,
                    Some(r) if r == Rat::NEG_ONE => Op::Inv,
                    Some(r) if r == Rat::HALF => Op::Root,
                    _ => Op::Power,
                };
                let mut code = child.to_vec();
                code.push((op, value));
                code
            }
            Node::Add(args) | Node::Mul(args) => {
                let sum = expr.is_add();
                let children: Vec<Option<Code>> = args.iter().map(|a| self.visit(a)).collect();
                let mut code: Vec<(Op, f64)> = Vec::new();
                let mut constant = if sum { 0. } else { 1. };
                for (arg, branch) in args.iter().zip(children) {
                    if let Some(value) = real_number(arg) {
                        if sum {
                            constant += value;
                        } else {
                            constant *= value;
                        }
                    } else {
                        let branch = branch?;
                        if code.is_empty() {
                            code = branch.to_vec();
                        } else if sum && let Some(&(Op::Gain, gain)) = branch.last() {
                            code.extend_from_slice(&branch[..branch.len() - 1]);
                            code.push((Op::Add, gain));
                        } else {
                            code.extend_from_slice(&branch);
                            code.push((if sum { Op::Add } else { Op::Mul }, 1.));
                        }
                    }
                    if code.len() > NODES {
                        return None;
                    }
                }
                if code.is_empty() {
                    return None;
                }
                if sum && constant != 0. {
                    code.push((Op::Shift, constant));
                } else if !sum && constant != 1. {
                    code.push((Op::Gain, constant));
                }
                code
            }
        };
        (code.len() <= NODES).then(|| Rc::new(code))
    }
}

pub fn encode(seeds: &[Expr], inputs: usize) -> Vec<Tree> {
    let mut encoder = Encoder { inputs, seen: FxHashMap::default(), programs: Vec::new() };
    for seed in seeds {
        encoder.visit(seed);
    }
    encoder.programs
}

#[derive(Clone, Debug)]
struct Float60 {
    mantissa: BigInt,
    exponent: i64,
}

impl Float60 {
    const BITS: u64 = 60;

    fn round(mantissa: BigInt, exponent: i64, bits: u64) -> Float60 {
        let length = mantissa.bits();
        if length <= bits {
            return Float60 { mantissa, exponent };
        }
        let shift = length - bits;
        let magnitude = mantissa.magnitude();
        let mut kept = magnitude >> shift;
        let dropped = magnitude - (&kept << shift);
        let half = BigUint::one() << (shift - 1);
        if dropped > half || (dropped == half && kept.bit(0)) {
            kept += 1u32;
        }
        Float60 { mantissa: BigInt::from_biguint(mantissa.sign(), kept), exponent: exponent + shift as i64 }
    }

    fn exact(x: f64) -> Float60 {
        let bits = x.to_bits();
        let (biased, fraction) = (((bits >> 52) & 0x7ff) as i64, bits & ((1 << 52) - 1));
        let (magnitude, exponent) = if biased == 0 { (fraction, -1074) } else { (fraction | (1 << 52), biased - 1075) };
        let sign = if magnitude == 0 {
            Sign::NoSign
        } else if x < 0. {
            Sign::Minus
        } else {
            Sign::Plus
        };
        Float60 { mantissa: BigInt::from_biguint(sign, magnitude.into()), exponent }
    }

    fn rational(r: Rat) -> Float60 {
        let (p, q) = (BigInt::from(r.numer()), BigInt::from(r.denom()));
        if r.is_integer() {
            return Float60::round(p, 0, Self::BITS);
        }
        let scale = (Self::BITS + 4 + q.bits()).saturating_sub(p.bits());
        let (quotient, remainder) = (p.magnitude() << scale).div_rem(q.magnitude());
        let sticky = (quotient << 1u32) + u32::from(!remainder.is_zero());
        Float60::round(BigInt::from_biguint(p.sign(), sticky), -(scale as i64) - 1, Self::BITS)
    }

    fn add(&self, other: &Float60) -> Float60 {
        let exponent = self.exponent.min(other.exponent);
        let sum = (&self.mantissa << (self.exponent - exponent) as u64) + (&other.mantissa << (other.exponent - exponent) as u64);
        Float60::round(sum, exponent, Self::BITS)
    }

    fn mul(&self, other: &Float60) -> Float60 {
        Float60::round(&self.mantissa * &other.mantissa, self.exponent + other.exponent, Self::BITS)
    }

    fn to_f64(&self) -> f64 {
        let short = Float60::round(self.mantissa.clone(), self.exponent, 53);
        let value = short.mantissa.to_f64().expect("a 53-bit integer is a double");
        let first = short.exponent / 2;
        value * 2f64.powi(first as i32) * 2f64.powi((short.exponent - first) as i32)
    }
}

#[derive(Clone, Debug)]
enum Constant {
    Exact(Rat),
    Float(Float60),
}

impl Constant {
    fn of(x: f64) -> Constant {
        if x.fract() == 0. && x.abs() <= 1e6 { Constant::Exact(Rat::int(x as i128)) } else { Constant::Float(Float60::exact(x)) }
    }

    fn of_num(n: Num) -> Constant {
        match n {
            Num::Rat(r) => Constant::Exact(r),
            Num::Float(x) => Constant::Float(Float60::exact(x)),
        }
    }

    fn wide(&self) -> Float60 {
        match self {
            Constant::Exact(r) => Float60::rational(*r),
            Constant::Float(f) => f.clone(),
        }
    }

    fn add(&self, other: &Constant) -> Constant {
        if let (Constant::Exact(a), Constant::Exact(b)) = (self, other)
            && let Some(sum) = a.checked_add(*b)
        {
            return Constant::Exact(sum);
        }
        Constant::Float(self.wide().add(&other.wide()))
    }

    fn mul(&self, other: &Constant) -> Constant {
        if let (Constant::Exact(a), Constant::Exact(b)) = (self, other)
            && let Some(product) = a.checked_mul(*b)
        {
            return Constant::Exact(product);
        }
        Constant::Float(self.wide().mul(&other.wide()))
    }

    fn is_zero(&self) -> bool {
        match self {
            Constant::Exact(r) => r.is_zero(),
            Constant::Float(f) => f.mantissa.is_zero(),
        }
    }

    fn expr(&self) -> Expr {
        match self {
            Constant::Exact(r) => Expr::num(Num::Rat(*r)),
            Constant::Float(f) => Expr::float(f.to_f64()),
        }
    }
}

struct Value {
    rest: Expr,
    constant: Option<Constant>,
}

impl Value {
    fn split(e: Expr) -> Value {
        let (number, rest) = match e.node() {
            Node::Num(n) => (Some(*n), Expr::zero()),
            Node::Add(args) => match args[0].as_num() {
                Some(n) => (Some(n), Expr::sum(args[1..].iter().cloned())),
                None => (None, e),
            },
            _ => (None, e),
        };
        Value { rest, constant: number.map(Constant::of_num).filter(|c| !c.is_zero()) }
    }

    fn whole(&self) -> Expr {
        match &self.constant {
            Some(c) => &self.rest + c.expr(),
            None => self.rest.clone(),
        }
    }

    fn shift(self, c: &Constant) -> Value {
        let constant = match &self.constant {
            Some(own) => own.add(c),
            None => c.clone(),
        };
        Value { rest: self.rest, constant: Some(constant).filter(|c| !c.is_zero()) }
    }

    fn gain(self, k: &Constant) -> Value {
        if k.is_zero() {
            return Value { rest: Expr::zero(), constant: None };
        }
        Value { rest: k.expr() * self.rest, constant: self.constant.map(|c| c.mul(k)) }
    }

    fn plus(self, other: Value) -> Value {
        let merged = Value::split(self.rest + other.rest);
        let mut constant = merged.constant;
        for c in [self.constant, other.constant].into_iter().flatten() {
            constant = Some(match constant {
                Some(sum) => sum.add(&c),
                None => c,
            });
        }
        Value { rest: merged.rest, constant: constant.filter(|c| !c.is_zero()) }
    }
}

fn decode(tree: &Tree, gain: f64, bias: f64, mean: f64, scale: f64) -> Option<Expr> {
    decode_program(tree.genes().iter().map(|g| (g.op, g.k)), gain, bias, mean, scale)
}

pub fn decode_program(program: impl IntoIterator<Item = (Op, f64)>, gain: f64, bias: f64, mean: f64, scale: f64) -> Option<Expr> {
    let mut stack: Vec<Value> = Vec::new();
    for (op, value) in program {
        if op == Op::Var {
            stack.push(Value::split(Expr::sym(value as usize)));
            continue;
        }
        let b = stack.pop()?;
        let apply = |f: &dyn Fn(Expr) -> Expr| Value::split(f(b.whole()));
        let next = match op {
            Op::Var => unreachable!("handled above"),
            Op::Shift => b.shift(&Constant::of(value)),
            Op::Gain => b.gain(&Constant::of(value)),
            Op::Add => stack.pop()?.plus(b.gain(&Constant::of(value))),
            Op::Power => apply(&|e| e.pow(&number(value))),
            Op::Square => apply(&|e| e.powi(2)),
            Op::Cube => apply(&|e| e.powi(3)),
            Op::Inv => apply(&|e| e.recip()),
            Op::Root => apply(&|e| e.sqrt()),
            Op::Mul => Value::split(stack.pop()?.whole() * b.whole()),
            Op::Div => Value::split(stack.pop()?.whole() / b.whole()),
            Op::Log => apply(&|e| e.log()),
            Op::Exp => apply(&|e| e.exp()),
            Op::Sin => apply(&|e| e.sin()),
            Op::Cos => apply(&|e| e.cos()),
            Op::Tanh => apply(&|e| e.tanh()),
            Op::Abs => apply(&|e| e.abs()),
        };
        stack.push(next);
    }
    let (mut a, mut b) = (gain * scale, mean + bias * scale);
    if !(a.is_finite() && b.is_finite()) {
        return None;
    }
    if (a - a.round_ties_even()).abs() <= a.abs() * 2e-15 {
        a = a.round_ties_even();
    }
    if b.abs() <= scale * 2e-15 {
        b = 0.;
    }
    Some(stack.pop()?.gain(&Constant::of(a)).shift(&Constant::of(b)).whole())
}

pub fn evolve(x: &Mat, y: &[f64], seeds: &[Expr], seed: u64) -> Vec<Expr> {
    let (n, d) = x.shape();
    assert!(n > 0 && y.len() == n, "expected X[n,d] and y[n] with n > 0");
    let fold = |pick: fn(f64, f64) -> f64| y.iter().copied().fold(y[0], |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { pick(m, v) });
    let (lo, hi) = (fold(f64::min), fold(f64::max));
    let mean = lo / 2. + hi / 2.;
    let scale = (mean - lo).max(hi - mean);
    if scale == 0. {
        return vec![number(lo)];
    }
    if d == 0 {
        return vec![number(eqfind_core::linalg::mean(y))];
    }
    let centered: Vec<f64> = y.iter().map(|v| (v - mean) / scale).collect();
    let programs = encode(seeds, d);
    let found = discover(x.as_slice(), &centered, d, &programs, seed);
    found.iter().filter_map(|c| decode(&c.tree, c.gain, c.bias, mean, scale)).collect()
}
