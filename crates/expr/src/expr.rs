use std::cell::OnceCell;
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, RwLock};

use rustc_hash::FxHasher;

use crate::num::{Num, Rat};

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Sym(pub u32);

impl Sym {
    pub const NAMED: u32 = 1 << 20;

    pub fn input(self) -> Option<usize> {
        (self.0 < Self::NAMED).then_some(self.0 as usize)
    }

    pub fn name(self) -> String {
        match self.input() {
            Some(i) => format!("x{i}"),
            None => NAMES.read().unwrap()[(self.0 - Self::NAMED) as usize].clone(),
        }
    }

    pub fn named(name: &str) -> Sym {
        if let Some(digits) = name.strip_prefix('x')
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && (digits.len() == 1 || !digits.starts_with('0'))
            && let Ok(i) = digits.parse::<u32>()
            && i < Self::NAMED
        {
            return Sym(i);
        }
        let mut table = NAMES.write().unwrap();
        let at = table.iter().position(|n| n == name).unwrap_or_else(|| {
            table.push(name.to_owned());
            table.len() - 1
        });
        Sym(Self::NAMED + at as u32)
    }
}

static NAMES: RwLock<Vec<String>> = RwLock::new(Vec::new());

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Fun {
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Abs,
    Sign,
    Floor,
    Ceiling,
}

impl Fun {
    pub const ALL: [Fun; 18] = [
        Fun::Exp,
        Fun::Log,
        Fun::Sin,
        Fun::Cos,
        Fun::Tan,
        Fun::Asin,
        Fun::Acos,
        Fun::Atan,
        Fun::Sinh,
        Fun::Cosh,
        Fun::Tanh,
        Fun::Asinh,
        Fun::Acosh,
        Fun::Atanh,
        Fun::Abs,
        Fun::Sign,
        Fun::Floor,
        Fun::Ceiling,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Fun::Exp => "exp",
            Fun::Log => "log",
            Fun::Sin => "sin",
            Fun::Cos => "cos",
            Fun::Tan => "tan",
            Fun::Asin => "asin",
            Fun::Acos => "acos",
            Fun::Atan => "atan",
            Fun::Sinh => "sinh",
            Fun::Cosh => "cosh",
            Fun::Tanh => "tanh",
            Fun::Asinh => "asinh",
            Fun::Acosh => "acosh",
            Fun::Atanh => "atanh",
            Fun::Abs => "Abs",
            Fun::Sign => "sign",
            Fun::Floor => "floor",
            Fun::Ceiling => "ceiling",
        }
    }

    #[inline]
    pub fn apply(self, x: f64) -> f64 {
        match self {
            Fun::Exp => x.exp(),
            Fun::Log => x.ln(),
            Fun::Sin => x.sin(),
            Fun::Cos => x.cos(),
            Fun::Tan => x.tan(),
            Fun::Asin => x.asin(),
            Fun::Acos => x.acos(),
            Fun::Atan => x.atan(),
            Fun::Sinh => x.sinh(),
            Fun::Cosh => x.cosh(),
            Fun::Tanh => x.tanh(),
            Fun::Asinh => x.asinh(),
            Fun::Acosh => x.acosh(),
            Fun::Atanh => x.atanh(),
            Fun::Abs => x.abs(),
            Fun::Sign => {
                if x > 0. {
                    1.
                } else if x < 0. {
                    -1.
                } else {
                    x
                }
            }
            Fun::Floor => x.floor(),
            Fun::Ceiling => x.ceil(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Special {
    Nan,
    Inf,
    NegInf,
    Zoo,
    I,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Node {
    Num(Num),
    Sym(Sym),
    Pi,
    E,
    Special(Special),
    Add(Box<[Expr]>),
    Mul(Box<[Expr]>),
    Pow(Expr, Expr),
    Fun(Fun, Expr),
}

const HAS_FLOAT: u8 = 1;
const HAS_SPECIAL: u8 = 2;
const HAS_SYMBOL: u8 = 4;

struct Inner {
    hash: u64,
    flags: u8,
    truths: AtomicU32,
    falses: AtomicU32,
    unknown: AtomicU32,
    node: Node,
}

#[derive(Clone)]
pub struct Expr(Arc<Inner>);

const SMALL_NUMER: i128 = 8;
const SMALL_DENOM: i128 = 4;

thread_local! {
    static SMALL: [OnceCell<Expr>; ((2 * SMALL_NUMER + 1) * SMALL_DENOM) as usize] = const { [const { OnceCell::new() }; ((2 * SMALL_NUMER + 1) * SMALL_DENOM) as usize] };
}

impl Expr {
    pub fn raw(node: Node) -> Expr {
        Expr::make(node)
    }

    pub(crate) fn make(node: Node) -> Expr {
        let mut h = FxHasher::default();
        let mut flags = 0;
        match &node {
            Node::Num(n) => {
                0u8.hash(&mut h);
                n.hash(&mut h);
                if n.is_float() {
                    flags |= HAS_FLOAT;
                }
            }
            Node::Sym(s) => {
                1u8.hash(&mut h);
                flags |= HAS_SYMBOL;
                s.hash(&mut h);
            }
            Node::Pi => 2u8.hash(&mut h),
            Node::E => 3u8.hash(&mut h),
            Node::Special(s) => {
                4u8.hash(&mut h);
                s.hash(&mut h);
                flags |= HAS_SPECIAL;
            }
            Node::Add(args) | Node::Mul(args) => {
                (if matches!(node, Node::Add(_)) { 5u8 } else { 6u8 }).hash(&mut h);
                for a in args.iter() {
                    a.0.hash.hash(&mut h);
                    flags |= a.0.flags;
                }
            }
            Node::Pow(b, e) => {
                7u8.hash(&mut h);
                b.0.hash.hash(&mut h);
                e.0.hash.hash(&mut h);
                flags |= b.0.flags | e.0.flags;
            }
            Node::Fun(f, a) => {
                8u8.hash(&mut h);
                f.hash(&mut h);
                a.0.hash.hash(&mut h);
                flags |= a.0.flags;
            }
        }
        let (truths, falses, unknown) = crate::assume::initial_facts(&node);
        Expr(Arc::new(Inner {
            hash: h.finish(),
            flags,
            truths: AtomicU32::new(truths),
            falses: AtomicU32::new(falses),
            unknown: AtomicU32::new(unknown),
            node,
        }))
    }

    #[inline]
    pub(crate) fn facts(&self) -> (u32, u32, u32) {
        (self.0.truths.load(Relaxed), self.0.falses.load(Relaxed), self.0.unknown.load(Relaxed))
    }

    #[inline]
    pub(crate) fn learn(&self, truths: u32, falses: u32, unknown: u32) {
        if truths != 0 {
            self.0.truths.fetch_or(truths, Relaxed);
        }
        if falses != 0 {
            self.0.falses.fetch_or(falses, Relaxed);
        }
        if unknown != 0 {
            self.0.unknown.fetch_or(unknown, Relaxed);
        }
    }

    #[inline]
    pub fn node(&self) -> &Node {
        &self.0.node
    }

    pub fn num(n: Num) -> Expr {
        if let Num::Rat(r) = n
            && (-SMALL_NUMER..=SMALL_NUMER).contains(&r.numer())
            && r.denom() <= SMALL_DENOM
        {
            let slot = ((r.denom() - 1) * (2 * SMALL_NUMER + 1) + r.numer() + SMALL_NUMER) as usize;
            return SMALL.with(|table| table[slot].get_or_init(|| Expr::make(Node::Num(n))).clone());
        }
        Expr::make(Node::Num(n))
    }

    pub fn int(n: i128) -> Expr {
        Expr::num(Num::int(n))
    }

    pub fn rat(p: i128, q: i128) -> Expr {
        match Rat::new(p, q) {
            Some(r) => Expr::num(Num::Rat(r)),
            None => Expr::special(Special::Zoo),
        }
    }

    pub fn float(x: f64) -> Expr {
        match Num::float(x) {
            Some(n) => Expr::num(n),
            None if x.is_nan() => Expr::special(Special::Nan),
            None if x > 0. => Expr::special(Special::Inf),
            None => Expr::special(Special::NegInf),
        }
    }

    pub fn sym(i: usize) -> Expr {
        assert!((i as u32) < Sym::NAMED, "input index out of range");
        Expr::make(Node::Sym(Sym(i as u32)))
    }

    pub fn symbol(name: &str) -> Expr {
        Expr::make(Node::Sym(Sym::named(name)))
    }

    pub fn inputs(d: usize) -> Vec<Expr> {
        (0..d).map(Expr::sym).collect()
    }

    pub fn pi() -> Expr {
        Expr::make(Node::Pi)
    }

    pub fn e() -> Expr {
        Expr::make(Node::E)
    }

    pub fn special(s: Special) -> Expr {
        Expr::make(Node::Special(s))
    }

    pub fn nan() -> Expr {
        Expr::special(Special::Nan)
    }

    pub fn zero() -> Expr {
        Expr::int(0)
    }

    pub fn one() -> Expr {
        Expr::int(1)
    }

    pub fn half() -> Expr {
        Expr::num(Num::Rat(Rat::HALF))
    }

    pub fn as_num(&self) -> Option<Num> {
        match self.node() {
            Node::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_rat(&self) -> Option<Rat> {
        self.as_num().and_then(Num::as_rat)
    }

    pub fn as_int(&self) -> Option<i64> {
        self.as_num().and_then(Num::as_int)
    }

    pub fn as_sym(&self) -> Option<Sym> {
        match self.node() {
            Node::Sym(s) => Some(*s),
            _ => None,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.as_num().is_some_and(Num::is_zero)
    }

    pub fn is_one(&self) -> bool {
        self.as_num().is_some_and(Num::is_one)
    }

    pub fn is_num(&self) -> bool {
        matches!(self.node(), Node::Num(_))
    }

    pub fn is_float(&self) -> bool {
        matches!(self.node(), Node::Num(Num::Float(_)))
    }

    pub fn is_sym(&self) -> bool {
        matches!(self.node(), Node::Sym(_))
    }

    pub fn is_add(&self) -> bool {
        matches!(self.node(), Node::Add(_))
    }

    pub fn is_mul(&self) -> bool {
        matches!(self.node(), Node::Mul(_))
    }

    pub fn is_pow(&self) -> bool {
        matches!(self.node(), Node::Pow(..))
    }

    pub fn is_fun(&self) -> bool {
        matches!(self.node(), Node::Fun(..))
    }

    pub fn is_atom(&self) -> bool {
        matches!(self.node(), Node::Num(_) | Node::Sym(_) | Node::Pi | Node::E | Node::Special(_))
    }

    pub fn has_float(&self) -> bool {
        self.0.flags & HAS_FLOAT != 0
    }

    pub fn has_special(&self) -> bool {
        self.0.flags & HAS_SPECIAL != 0
    }

    pub fn has_symbols(&self) -> bool {
        self.0.flags & HAS_SYMBOL != 0
    }

    pub fn args(&self) -> &[Expr] {
        match self.node() {
            Node::Add(a) | Node::Mul(a) => a,
            Node::Pow(b, _) => std::slice::from_ref(b),
            Node::Fun(_, a) => std::slice::from_ref(a),
            _ => &[],
        }
    }

    pub fn children(&self) -> impl Iterator<Item = &Expr> {
        let (args, exp) = match self.node() {
            Node::Pow(_, e) => (self.args(), Some(e)),
            _ => (self.args(), None),
        };
        args.iter().chain(exp)
    }

    pub fn coeff_rest(&self) -> (Num, Expr) {
        match self.node() {
            Node::Num(n) => (*n, Expr::one()),
            Node::Mul(args) => match args[0].node() {
                Node::Num(c) if args.len() == 2 => (*c, args[1].clone()),
                Node::Num(c) => (*c, Expr::make(Node::Mul(args[1..].into()))),
                _ => (Num::ONE, self.clone()),
            },
            _ => (Num::ONE, self.clone()),
        }
    }

    pub(crate) fn ptr_eq(&self, other: &Expr) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn addr(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub fn structural_hash(&self) -> u64 {
        self.0.hash
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Expr) -> bool {
        self.ptr_eq(other) || (self.0.hash == other.0.hash && self.0.node == other.0.node)
    }
}

impl Eq for Expr {}

impl Hash for Expr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

fn rank(node: &Node) -> u8 {
    match node {
        Node::Num(_) => 0,
        Node::Special(_) => 1,
        Node::Pi => 2,
        Node::E => 3,
        Node::Sym(_) => 4,
        Node::Pow(..) => 5,
        Node::Fun(..) => 6,
        Node::Mul(_) => 7,
        Node::Add(_) => 8,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Listed(u8),
    Named(&'static str),
}

fn class(node: &Node) -> Class {
    use Class::{Listed, Named};
    match node {
        Node::Num(Num::Rat(r)) if r.is_zero() => Listed(0),
        Node::Num(Num::Rat(r)) if r.is_one() => Listed(1),
        Node::Num(Num::Rat(r)) if *r == Rat::HALF => Listed(2),
        Node::Num(Num::Rat(r)) if *r == Rat::NEG_ONE => Listed(5),
        Node::Num(Num::Rat(r)) if r.is_integer() => Listed(7),
        Node::Num(Num::Rat(_)) => Listed(8),
        Node::Num(Num::Float(_)) => Listed(9),
        Node::Special(Special::Inf) => Listed(3),
        Node::Special(Special::Nan) => Listed(4),
        Node::Special(Special::NegInf) => Listed(6),
        Node::Special(Special::I) => Listed(12),
        Node::Special(Special::Zoo) => Named("ComplexInfinity"),
        Node::E => Listed(10),
        Node::Pi => Listed(11),
        Node::Sym(_) => Listed(13),
        Node::Pow(..) => Listed(15),
        Node::Mul(_) => Listed(16),
        Node::Add(_) => Listed(17),
        Node::Fun(Fun::Abs, _) => Listed(20),
        Node::Fun(f, _) => Named(f.name()),
    }
}

fn mpf(x: f64) -> (u8, u64, i32, u32) {
    if x == 0. {
        return (0, 0, 0, 0);
    }
    let bits = x.to_bits();
    let (biased, fraction) = (((bits >> 52) & 0x7ff) as i32, bits & ((1 << 52) - 1));
    let (mantissa, exponent) = if biased == 0 { (fraction, -1074) } else { (fraction | (1 << 52), biased - 1075) };
    let shift = mantissa.trailing_zeros();
    let mantissa = mantissa >> shift;
    ((bits >> 63) as u8, mantissa, exponent + shift as i32, 64 - mantissa.leading_zeros())
}

pub(crate) fn cmp_names(a: Sym, b: Sym) -> Ordering {
    match (a.input(), b.input()) {
        (Some(i), Some(j)) => {
            let digits = |mut n: usize| {
                let mut buffer = [0u8; 20];
                let mut at = buffer.len();
                loop {
                    at -= 1;
                    buffer[at] = b'0' + (n % 10) as u8;
                    n /= 10;
                    if n == 0 {
                        break (buffer, at);
                    }
                }
            };
            let ((p, s), (q, t)) = (digits(i), digits(j));
            p[s..].cmp(&q[t..])
        }
        _ => a.name().cmp(&b.name()),
    }
}

pub fn sympy_cmp(a: &Expr, b: &Expr) -> Ordering {
    if a.ptr_eq(b) {
        return Ordering::Equal;
    }
    let by_class = class(a.node()).cmp(&class(b.node()));
    if by_class != Ordering::Equal {
        return by_class;
    }
    match (a.node(), b.node()) {
        (Node::Num(Num::Rat(x)), Node::Num(Num::Rat(y))) => x.numer().cmp(&y.numer()).then_with(|| x.denom().cmp(&y.denom())),
        (Node::Num(Num::Float(x)), Node::Num(Num::Float(y))) => mpf(*x).cmp(&mpf(*y)),
        (Node::Sym(x), Node::Sym(y)) => cmp_names(*x, *y),
        (Node::Pow(b1, e1), Node::Pow(b2, e2)) => sympy_cmp(b1, b2).then_with(|| sympy_cmp(e1, e2)),
        (Node::Fun(_, x), Node::Fun(_, y)) => sympy_cmp(x, y),
        (Node::Add(x), Node::Add(y)) | (Node::Mul(x), Node::Mul(y)) => {
            x.len().cmp(&y.len()).then_with(|| x.iter().zip(y.iter()).map(|(p, q)| sympy_cmp(p, q)).find(|c| *c != Ordering::Equal).unwrap_or(Ordering::Equal))
        }
        _ => Ordering::Equal,
    }
}

pub fn cmp(a: &Expr, b: &Expr) -> Ordering {
    if a.ptr_eq(b) {
        return Ordering::Equal;
    }
    match (a.node(), b.node()) {
        (Node::Num(x), Node::Num(y)) => x.cmp(y),
        (Node::Sym(x), Node::Sym(y)) => x.cmp(y),
        (Node::Special(x), Node::Special(y)) => x.cmp(y),
        (Node::Pow(b1, e1), Node::Pow(b2, e2)) => cmp(b1, b2).then_with(|| cmp(e1, e2)),
        (Node::Fun(f, x), Node::Fun(g, y)) => f.cmp(g).then_with(|| cmp(x, y)),
        (Node::Add(x), Node::Add(y)) | (Node::Mul(x), Node::Mul(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                let c = cmp(p, q);
                if c != Ordering::Equal {
                    return c;
                }
            }
            x.len().cmp(&y.len())
        }
        (x, y) => rank(x).cmp(&rank(y)),
    }
}
