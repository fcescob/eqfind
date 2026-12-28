use std::cell::RefCell;

use rustc_hash::FxHashMap;

use crate::expr::{Expr, Fun, Node, Special};
use crate::num::{Num, Rat};

mod numeric;
#[derive(Clone, Copy, Debug)]
enum Arg {
    Reg(u32),
    Var(u32),
    Const(f64),
    Param(u32),
}

impl Arg {
    fn scalar(self, ncols: usize, params: &[f64]) -> Option<f64> {
        match self {
            Arg::Const(c) => Some(c),
            Arg::Param(p) => Some(params[p as usize]),
            Arg::Var(v) if v as usize >= ncols => Some(f64::NAN),
            Arg::Var(_) | Arg::Reg(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Load(Arg),
    Add(Arg, Arg),
    Sub(Arg, Arg),
    Mul(Arg, Arg),
    Div(Arg, Arg),
    Square(Arg),
    Sqrt(Arg),
    Powi(Arg, i32),
    Pow(Arg, Arg),
    Fun(Fun, Arg),
}

const TILE: usize = 1 << 13;
const KEPT: usize = 1 << 17;

thread_local! {
    static REGISTERS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Debug)]
pub struct Program {
    ops: Vec<Op>,
    params: usize,
    inputs: usize,
}

struct Compiler {
    ops: Vec<Op>,
    seen: FxHashMap<Expr, Arg>,
    lifted: Option<Vec<f64>>,
    inputs: usize,
}

impl Compiler {
    fn emit(&mut self, op: Op) -> Arg {
        self.ops.push(op);
        Arg::Reg(self.ops.len() as u32 - 1)
    }

    fn number(&mut self, n: Num) -> Arg {
        match (n, &mut self.lifted) {
            (Num::Float(x), Some(values)) => {
                let at = values.iter().position(|v| v.to_bits() == x.to_bits()).unwrap_or_else(|| {
                    values.push(x);
                    values.len() - 1
                });
                Arg::Param(at as u32)
            }
            _ => Arg::Const(n.to_f64()),
        }
    }

    fn fold(&mut self, acc: Option<Arg>, next: Arg, op: fn(Arg, Arg) -> Op) -> Option<Arg> {
        Some(match acc {
            Some(acc) => self.emit(op(acc, next)),
            None => next,
        })
    }

    fn power(&mut self, b: &Expr, e: &Expr) -> Arg {
        let base = self.visit(b);
        if let Some(r) = e.as_rat() {
            if let Some(k) = e.as_int() {
                return match k {
                    2 => self.emit(Op::Square(base)),
                    -1 => self.emit(Op::Div(Arg::Const(1.), base)),
                    k if k.unsigned_abs() <= 64 => self.emit(Op::Powi(base, k as i32)),
                    k => self.emit(Op::Pow(base, Arg::Const(k as f64))),
                };
            }
            if r.denom() == 2 && r.numer().abs() == 1 {
                let root = self.emit(Op::Sqrt(base));
                return if r.numer() == 1 { root } else { self.emit(Op::Div(Arg::Const(1.), root)) };
            }
        }
        let exponent = self.visit(e);
        self.emit(Op::Pow(base, exponent))
    }

    fn visit(&mut self, e: &Expr) -> Arg {
        self.compile(e, false)
    }

    fn compile(&mut self, e: &Expr, root: bool) -> Arg {
        match e.node() {
            Node::Num(n) => return self.number(*n),
            Node::Sym(s) => {
                return match s.input() {
                    Some(i) => {
                        self.inputs = self.inputs.max(i + 1);
                        Arg::Var(i as u32)
                    }
                    None => Arg::Const(f64::NAN),
                };
            }
            Node::Pi => return Arg::Const(std::f64::consts::PI),
            Node::E => return Arg::Const(std::f64::consts::E),
            Node::Special(s) => {
                return Arg::Const(match s {
                    Special::Inf => f64::INFINITY,
                    Special::NegInf => f64::NEG_INFINITY,
                    Special::Nan | Special::Zoo | Special::I => f64::NAN,
                });
            }
            _ => {}
        }
        if let Some(&a) = self.seen.get(e) {
            return a;
        }
        let out = match e.node() {
            Node::Add(args) => {
                let (mut plus, mut first_minus, mut minus) = (None, None, Vec::new());
                for a in args.iter() {
                    let factors = a.mul_args();
                    if let Some(c) = factors[0].as_num().filter(|n| n.is_negative()) {
                        let term = match factors {
                            [_] if a.is_num() => self.number(-c),
                            [_, x] if c == Num::NEG_ONE => self.visit(x),
                            _ => self.visit(&-a),
                        };
                        if first_minus.is_none() {
                            first_minus = Some(term);
                        } else {
                            minus.push(term);
                        }
                    } else {
                        let term = self.visit(a);
                        plus = self.fold(plus, term, Op::Add);
                    }
                }
                let lead = plus.unwrap_or(Arg::Const(0.));
                first_minus.into_iter().chain(minus).fold(lead, |acc, m| self.emit(Op::Sub(acc, m)))
            }
            Node::Mul(args) => {
                let (mut top, mut bottom) = (None, None);
                for a in args.iter() {
                    match a.node() {
                        Node::Num(Num::Rat(r)) => {
                            if r.numer() != 1 {
                                top = self.fold(top, Arg::Const(r.numer() as f64), Op::Mul);
                            }
                            if r.denom() != 1 {
                                bottom = self.fold(bottom, Arg::Const(r.denom() as f64), Op::Mul);
                            }
                        }
                        Node::Pow(b, x) if x.as_num().is_some_and(Num::is_negative) => {
                            let factor = if x.as_rat() == Some(Rat::NEG_ONE) { self.visit(b) } else { self.visit(&Expr::raw(Node::Pow(b.clone(), -x))) };
                            bottom = self.fold(bottom, factor, Op::Mul);
                        }
                        _ => {
                            let factor = self.visit(a);
                            top = self.fold(top, factor, Op::Mul);
                        }
                    }
                }
                match (top, bottom) {
                    (Some(n), Some(d)) => self.emit(Op::Div(n, d)),
                    (Some(n), None) => n,
                    (None, Some(d)) => self.emit(Op::Div(Arg::Const(1.), d)),
                    (None, None) => Arg::Const(1.),
                }
            }
            Node::Pow(b, x) => self.power(b, x),
            Node::Fun(f, a) => {
                let arg = self.visit(a);
                self.emit(Op::Fun(*f, arg))
            }
            _ => unreachable!("leaves were returned above"),
        };
        // A root is never reused. Leaves and single-operation trees need no map.
        if !root {
            if self.seen.is_empty() {
                self.seen.reserve(24);
            }
            self.seen.insert(e.clone(), out);
        }
        out
    }
}

#[inline]
fn powi_lanes<const N: usize>(mut base: [f64; N], k: i32) -> [f64; N] {
    let mut acc = [1.; N];
    let mut n = k.unsigned_abs();
    while n > 0 {
        if n & 1 == 1 {
            for i in 0..N {
                acc[i] *= base[i];
            }
        }
        for x in &mut base {
            *x *= *x;
        }
        n >>= 1;
    }
    if k < 0 {
        for x in &mut acc {
            *x = 1. / *x;
        }
    }
    acc
}

#[inline]
fn powi(x: f64, k: i32) -> f64 {
    powi_lanes([x], k)[0]
}

const LANES: usize = 8;

fn powi_column(xs: &[f64], out: &mut [f64], k: i32) {
    // Share exponent tests across lanes, keeping the scalar multiplication order.
    let (src, tail) = xs.as_chunks::<LANES>();
    let (dst, rest) = out.as_chunks_mut::<LANES>();
    for (o, &x) in dst.iter_mut().zip(src) {
        *o = powi_lanes(x, k);
    }
    for (o, &x) in rest.iter_mut().zip(tail) {
        *o = powi(x, k);
    }
}

fn apply_column(f: Fun, xs: &[f64], out: &mut [f64]) {
    // Dispatch once per tile so cheap functions like abs and floor vectorize.
    macro_rules! dispatch {
        ($($fun:ident),*) => {
            match f {
                $(Fun::$fun => {
                    for (o, &x) in out.iter_mut().zip(xs) {
                        *o = Fun::$fun.apply(x);
                    }
                })*
            }
        };
    }
    dispatch!(Exp, Log, Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Tanh, Asinh, Acosh, Atanh, Abs, Sign, Floor, Ceiling);
}

impl Program {
    fn build(e: &Expr, lift: bool) -> (Program, Vec<f64>) {
        let mut c = Compiler { ops: Vec::with_capacity(24), seen: FxHashMap::default(), lifted: lift.then(Vec::new), inputs: 0 };
        let root = c.compile(e, true);
        if !matches!(root, Arg::Reg(r) if r as usize + 1 == c.ops.len()) {
            c.ops.push(Op::Load(root));
        }
        let values = c.lifted.unwrap_or_default();
        (Program { ops: c.ops, params: values.len(), inputs: c.inputs }, values)
    }

    pub fn new(e: &Expr) -> Program {
        Self::build(e, false).0
    }

    pub fn parametric(e: &Expr) -> (Program, Vec<f64>) {
        Self::build(e, true)
    }

    pub fn params(&self) -> usize {
        self.params
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn at(&self, x: &[f64], params: &[f64]) -> f64 {
        assert_eq!(params.len(), self.params, "parameter count");
        let (mut few, mut many) = ([0f64; 64], Vec::new());
        let reg: &mut [f64] = if self.ops.len() <= few.len() {
            &mut few
        } else {
            many.resize(self.ops.len(), 0.);
            &mut many
        };
        for (i, op) in self.ops.iter().enumerate() {
            let get = |a: Arg| match a {
                Arg::Reg(r) => reg[r as usize],
                Arg::Var(v) => x.get(v as usize).copied().unwrap_or(f64::NAN),
                Arg::Const(c) => c,
                Arg::Param(p) => params[p as usize],
            };
            let value = match *op {
                Op::Load(a) => get(a),
                Op::Add(a, b) => get(a) + get(b),
                Op::Sub(a, b) => get(a) - get(b),
                Op::Mul(a, b) => get(a) * get(b),
                Op::Div(a, b) => get(a) / get(b),
                Op::Square(a) => get(a) * get(a),
                Op::Sqrt(a) => get(a).sqrt(),
                Op::Powi(a, k) => powi(get(a), k),
                Op::Pow(a, b) => get(a).powf(get(b)),
                Op::Fun(f, a) => f.apply(get(a)),
            };
            reg[i] = value;
        }
        reg[self.ops.len() - 1]
    }

    pub fn run(&self, cols: &[&[f64]], n: usize, params: &[f64]) -> Vec<f64> {
        assert_eq!(params.len(), self.params, "parameter count");
        assert!(cols.iter().all(|c| c.len() == n), "column length");
        if n == 0 {
            return Vec::new();
        }
        if let [Op::Load(a)] = self.ops.as_slice() {
            if let Some(x) = a.scalar(cols.len(), params) {
                return vec![x; n];
            }
            if let Arg::Var(v) = *a {
                return cols[v as usize].to_vec();
            }
        }
        let count = self.ops.len();
        let mut result = vec![0.; n];
        if count == 1 {
            self.run_tile(cols, params, 0, &mut [], &mut result);
            return result;
        }
        // Keep full tiles aligned to whole groups; only the last can have a tail.
        let rows = ((TILE / count).max(64) / LANES * LANES).min(n);
        let need = (count - 1) * rows;
        let mut tiles = |reg: &mut [f64]| {
            for (i, tile) in result.chunks_mut(rows).enumerate() {
                self.run_tile(cols, params, i * rows, reg, tile);
            }
        };
        if need <= KEPT {
            REGISTERS.with_borrow_mut(|reg| {
                if reg.len() < need {
                    reg.resize(need, 0.);
                }
                tiles(reg);
            });
        } else {
            tiles(&mut vec![0.; need]);
        }
        result
    }

    fn run_tile(&self, cols: &[&[f64]], params: &[f64], start: usize, reg: &mut [f64], result: &mut [f64]) {
        let n = result.len();
        for (i, op) in self.ops.iter().enumerate() {
            let (done, rest) = reg.split_at_mut(i * n);
            let out = if i + 1 == self.ops.len() { &mut *result } else { &mut rest[..n] };
            let scalar = |a: Arg| a.scalar(cols.len(), params);
            let vector = |a: Arg| match a {
                Arg::Reg(r) => &done[r as usize * n..(r as usize + 1) * n],
                Arg::Var(v) => &cols[v as usize][start..start + n],
                _ => unreachable!("scalar operand read as a register"),
            };
            macro_rules! binary {
                ($a:expr, $b:expr, |$x:ident, $y:ident| $f:expr) => {
                    match (scalar($a), scalar($b)) {
                        (Some($x), Some($y)) => out.fill($f),
                        (Some($x), None) => {
                            for (o, &$y) in out.iter_mut().zip(vector($b)) {
                                *o = $f;
                            }
                        }
                        (None, Some($y)) => {
                            for (o, &$x) in out.iter_mut().zip(vector($a)) {
                                *o = $f;
                            }
                        }
                        (None, None) => {
                            for ((o, &$x), &$y) in out.iter_mut().zip(vector($a)).zip(vector($b)) {
                                *o = $f;
                            }
                        }
                    }
                };
            }
            macro_rules! unary {
                ($a:expr, |$x:ident| $f:expr) => {
                    match scalar($a) {
                        Some($x) => out.fill($f),
                        None => {
                            for (o, &$x) in out.iter_mut().zip(vector($a)) {
                                *o = $f;
                            }
                        }
                    }
                };
            }
            match *op {
                Op::Load(a) => unary!(a, |x| x),
                Op::Add(a, b) => binary!(a, b, |x, y| x + y),
                Op::Sub(a, b) => binary!(a, b, |x, y| x - y),
                Op::Mul(a, b) => binary!(a, b, |x, y| x * y),
                Op::Div(a, b) => binary!(a, b, |x, y| x / y),
                Op::Square(a) => unary!(a, |x| x * x),
                Op::Sqrt(a) => unary!(a, |x| x.sqrt()),
                Op::Powi(a, 3) => unary!(a, |x| powi(x, 3)),
                Op::Powi(a, 4) => unary!(a, |x| powi(x, 4)),
                Op::Powi(a, -2) => unary!(a, |x| powi(x, -2)),
                Op::Powi(a, -3) => unary!(a, |x| powi(x, -3)),
                Op::Powi(a, k) => match scalar(a) {
                    Some(x) => out.fill(powi(x, k)),
                    None => powi_column(vector(a), out, k),
                },
                Op::Pow(a, b) => binary!(a, b, |x, y| x.powf(y)),
                Op::Fun(f, a) => match scalar(a) {
                    Some(x) => out.fill(f.apply(x)),
                    None => apply_column(f, vector(a), out),
                },
            }
        }
    }
}

impl Expr {
    pub fn eval_at(&self, x: &[f64]) -> f64 {
        Program::new(self).at(x, &[])
    }

    pub fn eval_cols(&self, cols: &[&[f64]], n: usize) -> Vec<f64> {
        Program::new(self).run(cols, n, &[])
    }

    pub fn to_f64(&self) -> f64 {
        self.eval_at(&[])
    }
}
