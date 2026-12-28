use crate::build::{add_all, mul_all};
use crate::expr::{Expr, Node};
use crate::num::{Num, Rat};
use crate::power::pow;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Fact {
    ExtendedReal,
    ExtendedPositive,
    ExtendedNegative,
    ExtendedNonnegative,
    ExtendedNonpositive,
    Zero,
    Positive,
    Negative,
    Nonnegative,
    Nonpositive,
    Finite,
    Integer,
    Rational,
    Even,
    Odd,
    Imaginary,
    Nonzero,
    ExtendedNonzero,
    Real,
    Complex,
    Irrational,
    Noninteger,
    Infinite,
    Algebraic,
    Antihermitian,
    Commutative,
    Composite,
    Hermitian,
    Polar,
    Prime,
    Transcendental,
}

use Fact::*;

const FACTS: [Fact; 31] = [
    ExtendedReal,
    ExtendedPositive,
    ExtendedNegative,
    ExtendedNonnegative,
    ExtendedNonpositive,
    Zero,
    Positive,
    Negative,
    Nonnegative,
    Nonpositive,
    Finite,
    Integer,
    Rational,
    Even,
    Odd,
    Imaginary,
    Nonzero,
    ExtendedNonzero,
    Real,
    Complex,
    Irrational,
    Noninteger,
    Infinite,
    Algebraic,
    Antihermitian,
    Commutative,
    Composite,
    Hermitian,
    Polar,
    Prime,
    Transcendental,
];

const IMPLIED: [[(u32, u32); 2]; 31] = [
    [(0x0, 0x24377bfe), (0x2000000, 0x8000)],
    [(0x0, 0x24000040), (0x2020009, 0x82b4)],
    [(0x0, 0x80), (0x2020011, 0x2400816a)],
    [(0x0, 0x24000162), (0x2000001, 0x8084)],
    [(0x0, 0x2a4), (0x2000001, 0x24008042)],
    [(0x0, 0x0), (0xa8c3f19, 0x6473c0c6)],
    [(0x0, 0x24000000), (0xa0f050b, 0x4082b4)],
    [(0x0, 0x0), (0xa0f0615, 0x2440816a)],
    [(0x0, 0x24000060), (0xa0c0409, 0x408084)],
    [(0x0, 0xa0), (0xa0c0411, 0x24408042)],
    [(0x400000, 0x649dfbe0), (0x0, 0x400000)],
    [(0x0, 0x24006020), (0xa8c1401, 0x40708000)],
    [(0x0, 0x24006820), (0xa8c0401, 0x40508000)],
    [(0x0, 0x20), (0xa8c1c01, 0x4070c000)],
    [(0x0, 0x0), (0xa8f1c01, 0x4070a020)],
    [(0x0, 0x0), (0x3080400, 0x24777bff)],
    [(0x0, 0x240000c0), (0xa0e0401, 0x408020)],
    [(0x0, 0x240100c6), (0x2000001, 0x8020)],
    [(0x0, 0x24117be0), (0xa080401, 0x408000)],
    [(0x0, 0x6495fbe0), (0x2000400, 0x400000)],
    [(0x0, 0x0), (0xa2f0401, 0x2440f820)],
    [(0x0, 0x0), (0x2020001, 0x2400e820)],
    [(0x400, 0x0), (0x0, 0x649dffe0)],
    [(0x0, 0x24007820), (0x2080400, 0x40400000)],
    [(0x0, 0x8000), (0x0, 0x0)],
    [(0x0, 0x64bffbff), (0x0, 0x0)],
    [(0x0, 0x0), (0xa8f1d4b, 0x607082b4)],
    [(0x0, 0x24157be0), (0x0, 0x0)],
    [(0x0, 0x0), (0x0, 0x0)],
    [(0x0, 0x0), (0xa8f1d4b, 0x447082b4)],
    [(0x0, 0x0), (0x2080400, 0x24c07820)],
];

const BETA: [(u32, u32, u8, bool); 37] = [
    (0x2040, 0x20000000, 26, true),
    (0x40, 0x24000000, 13, false),
    (0x800, 0x4000, 13, true),
    (0x1, 0x22, 2, true),
    (0x20010, 0x0, 2, true),
    (0x1, 0x4, 3, true),
    (0x1, 0x2, 4, true),
    (0x1, 0x20, 17, true),
    (0x1, 0x24, 1, true),
    (0x20008, 0x0, 1, true),
    (0x0, 0x440000, 0, false),
    (0x0, 0x26, 0, false),
    (0x1, 0x40000, 22, true),
    (0x40000, 0x1000, 20, true),
    (0x40000, 0x60, 7, true),
    (0x10200, 0x0, 7, true),
    (0x404, 0x0, 7, true),
    (0x1, 0x800, 21, true),
    (0x40000, 0x80, 8, true),
    (0x408, 0x0, 8, true),
    (0x40000, 0x40, 9, true),
    (0x410, 0x0, 9, true),
    (0x20400, 0x0, 16, true),
    (0x800, 0x2000, 14, true),
    (0x2000, 0x24000000, 6, false),
    (0x40000, 0xa0, 6, true),
    (0x10100, 0x0, 6, true),
    (0x402, 0x0, 6, true),
    (0x2040, 0x4000000, 29, true),
    (0x0, 0xe0, 18, false),
    (0x1, 0x400000, 18, true),
    (0x401, 0x0, 18, true),
    (0x80000, 0x800000, 30, true),
    (0x1, 0x6, 5, true),
    (0x40000, 0xc0, 5, true),
    (0x18, 0x0, 5, true),
    (0x300, 0x0, 5, true),
];

const TRIGGERS: [[u64; 2]; 31] = [
    [0x0, 0x2c00211e8],
    [0x620104848, 0xea4e1000],
    [0x622040920, 0xe0735000],
    [0x201048c8, 0xee20e13c0],
    [0x220409a0, 0xee03250b8],
    [0x22004988, 0x0],
    [0x420104000, 0x110022003],
    [0x422040000, 0x100022000],
    [0x20104988, 0x1f0e7223c0],
    [0x22040988, 0x1f004fe0b8],
    [0x20988, 0xc8690400],
    [0x22024988, 0x60afd41ec],
    [0x22026988, 0x60a7f41e8],
    [0x22804988, 0x61b7d41e9],
    [0x4, 0xe3dc378],
    [0x0, 0x100000000],
    [0x420140000, 0x10e3fe378],
    [0x620140860, 0xe2425378],
    [0x21d88, 0x70a7f61e8],
    [0x21d88, 0x1c8690400],
    [0x0, 0x10e3dc378],
    [0x0, 0xe2405378],
    [0xc8690400, 0x20988],
    [0x122026988, 0xc8690400],
    [0x0, 0x0],
    [0x0, 0x0],
    [0x11000002, 0x800004],
    [0x21d88, 0x0],
    [0x0, 0x0],
    [0x1000003, 0x800004],
    [0x0, 0xea6b6d88],
];

const PREREQ: [u32; 31] = [
    0x2637fbfe, 0x260282fd, 0x260281fb, 0x260081e7, 0x260082e7, 0x6effffdf, 0x2e4f87bf, 0x2e4f877f, 0x2e4c84ed, 0x2e4c84f3, 0x64ddfbe0, 0x6efcf421, 0x6edcec21,
    0x4afcdc21, 0x4afcbc21, 0x277f7fff, 0x2e5ec4e1, 0x2631c0e7, 0x2e59ffe1, 0x66d5ffe0, 0x2e4cfc21, 0x2610e821, 0x649dffe0, 0x66487c20, 0x8000, 0x64bffbff,
    0x6aff9fff, 0x24157be0, 0x0, 0x4eff9fff, 0x26c87c20,
];

const fn masks(pattern: &[u8; 31]) -> (u32, u32) {
    let (mut truths, mut falses, mut i) = (0u32, 0u32, 0);
    while i < 31 {
        match pattern[i] {
            b'T' => truths |= 1 << i,
            b'F' => falses |= 1 << i,
            _ => {}
        }
        i += 1;
    }
    (truths, falses)
}

const SYMBOL: (u32, u32) = masks(b"TNNNNNNNNNTNNNNFNNTTNNFNNTNTNNN");
const CONSTANT: (u32, u32) = masks(b"TTFTFFTFTFTFFFFFTTTTTTFFNTFTNFT");
const FLOAT_ZERO: (u32, u32) = masks(b"TFFTTTFFTTTTNTFFFFTTNFFTNTFTNFF");
const FLOAT_POSITIVE: (u32, u32) = masks(b"TTFTFFTFTFTFNFFFTTTTNTFNNTFTNFN");
const FLOAT_NEGATIVE: (u32, u32) = masks(b"TFTFTFFTFTTFNFFFTTTTNTFNNTFTNFN");
const FLOAT_WHOLE_POSITIVE: (u32, u32) = masks(b"TTFTFFTFTFTNNNNFTTTTNNFNNTNTNNN");
const FLOAT_WHOLE_NEGATIVE: (u32, u32) = masks(b"TFTFTFFTFTTNNNNFTTTTNNFNNTNTNNN");
const RATIONAL_ZERO: (u32, u32) = masks(b"TFFTTTFFTTTTTTFFFFTTFFFTNTFTNFF");
const RATIONAL_POSITIVE: (u32, u32) = masks(b"TTFTFFTFTFTFTFFFTTTTFTFTNTFTNFF");
const RATIONAL_NEGATIVE: (u32, u32) = masks(b"TFTFTFFTFTTFTFFFTTTTFTFTNTFTNFF");
const INTEGER_POSITIVE: (u32, u32) = masks(b"TTFTFFTFTFTTTNNFTTTTFFFTNTNTNNF");
const INTEGER_NEGATIVE: (u32, u32) = masks(b"TFTFTFFTFTTTTNNFTTTTFFFTNTFTNFF");

fn is_prime(n: i128) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2i128;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += if d == 2 { 1 } else { 2 };
        if d > 3_000_000 {
            return false;
        }
    }
    true
}

pub(crate) fn initial_facts(node: &Node) -> (u32, u32, u32) {
    match node {
        Node::Num(Num::Rat(r)) if r.is_integer() && r.numer() > 1024 => (0, 0, 0),
        _ => match atom_facts(node) {
            Some((truths, falses)) => (truths, falses, !(truths | falses) & EVERY),
            None => (0, 0, 0),
        },
    }
}

const EVERY: u32 = 0x7fff_ffff;

fn atom_facts(node: &Node) -> Option<(u32, u32)> {
    let bit = |f: Fact| 1u32 << f as u32;
    Some(match node {
        Node::Sym(_) => SYMBOL,
        Node::Pi | Node::E => CONSTANT,
        Node::Num(Num::Float(x)) => {
            let whole = x.fract() == 0.;
            match (*x == 0., *x > 0., whole) {
                (true, ..) => FLOAT_ZERO,
                (_, true, false) => FLOAT_POSITIVE,
                (_, false, false) => FLOAT_NEGATIVE,
                (_, true, true) => FLOAT_WHOLE_POSITIVE,
                (_, false, true) => FLOAT_WHOLE_NEGATIVE,
            }
        }
        Node::Num(Num::Rat(r)) if r.is_zero() => RATIONAL_ZERO,
        Node::Num(Num::Rat(r)) if !r.is_integer() => {
            if r.is_positive() {
                RATIONAL_POSITIVE
            } else {
                RATIONAL_NEGATIVE
            }
        }
        Node::Num(Num::Rat(r)) => {
            let (mut truths, mut falses) = if r.is_positive() { INTEGER_POSITIVE } else { INTEGER_NEGATIVE };
            if r.numer() % 2 == 0 {
                truths |= bit(Even);
                falses |= bit(Odd);
            } else {
                truths |= bit(Odd);
                falses |= bit(Even);
            }
            if r.is_positive() {
                let prime = is_prime(r.numer());
                if prime {
                    truths |= bit(Prime);
                    falses |= bit(Composite);
                } else {
                    falses |= bit(Prime);
                    if r.numer() > 1 {
                        truths |= bit(Composite);
                    } else {
                        falses |= bit(Composite);
                    }
                }
            }
            (truths, falses)
        }
        _ => return None,
    })
}

fn tell(e: &Expr, fact: Fact, value: bool) {
    let (mut truths, mut falses, _) = e.facts();
    let mut queue = [(fact as u8, value); BETA.len()];
    let mut queued = 1;
    while queued > 0 {
        let mut triggered = 0u64;
        for &(k, v) in &queue[..queued] {
            let bit = 1u32 << k;
            if (truths | falses) & bit != 0 {
                continue;
            }
            if v {
                truths |= bit;
            } else {
                falses |= bit;
            }
            let (more_true, more_false) = IMPLIED[k as usize][usize::from(v)];
            truths |= more_true & !falses;
            falses |= more_false & !truths;
            triggered |= TRIGGERS[k as usize][usize::from(v)];
        }
        queued = 0;
        while triggered != 0 {
            let index = triggered.trailing_zeros() as usize;
            triggered &= triggered - 1;
            let (need_true, need_false, k, v) = BETA[index];
            if truths & need_true == need_true && falses & need_false == need_false {
                queue[queued] = (k, v);
                queued += 1;
            }
        }
    }
    e.learn(truths, falses, 0);
}

fn known(e: &Expr, fact: Fact) -> Option<Option<bool>> {
    let bit = 1u32 << fact as u32;
    let (truths, falses, unknown) = e.facts();
    if truths & bit != 0 {
        Some(Some(true))
    } else if falses & bit != 0 {
        Some(Some(false))
    } else if unknown & bit != 0 {
        Some(None)
    } else {
        None
    }
}

fn ask_slow(e: &Expr, fact: Fact) -> Option<bool> {
    if let Some((truths, falses)) = atom_facts(e.node()) {
        e.learn(truths, falses, !(truths | falses) & EVERY);
        return known(e, fact).flatten();
    }
    if matches!(e.node(), Node::Special(_)) {
        return None;
    }
    let mut queue = [0u8; 31];
    let (mut head, mut tail) = (0, 1);
    queue[0] = fact as u8;
    let mut queued = 1u32 << fact as u32;
    while head < tail {
        let current = FACTS[queue[head] as usize];
        head += 1;
        if known(e, current).is_none()
            && let Some(value) = handler(e, current)
        {
            tell(e, current, value);
        }
        if let Some(Some(value)) = known(e, fact) {
            return Some(value);
        }
        let mut more = PREREQ[current as usize] & !queued;
        queued |= more;
        while more != 0 {
            queue[tail] = more.trailing_zeros() as u8;
            tail += 1;
            more &= more - 1;
        }
    }
    e.learn(0, 0, queued);
    None
}

impl Expr {
    #[inline]
    pub fn ask(&self, fact: Fact) -> Option<bool> {
        match known(self, fact) {
            Some(answer) => answer,
            None => ask_slow(self, fact),
        }
    }

    pub fn is_positive(&self) -> bool {
        self.ask(ExtendedPositive) == Some(true)
    }

    pub fn is_nonnegative(&self) -> bool {
        self.ask(ExtendedNonnegative) == Some(true)
    }

    pub fn sign_of(&self) -> Sign {
        if self.ask(Zero) == Some(true) {
            Sign::Zero
        } else if self.ask(ExtendedPositive) == Some(true) {
            Sign::Positive
        } else if self.ask(ExtendedNegative) == Some(true) {
            Sign::Negative
        } else if self.ask(ExtendedNonnegative) == Some(true) {
            Sign::NonNegative
        } else {
            Sign::Unknown
        }
    }

    pub(crate) fn polar(&self) -> Option<bool> {
        match self.node() {
            Node::Mul(_) => Some(false),
            Node::Pow(b, _) => b.polar(),
            _ => None,
        }
    }

    pub(crate) fn numeric(&self) -> Option<f64> {
        if self.has_symbols() || self.has_special() {
            return None;
        }
        let v = self.to_f64();
        (v.is_finite() && v.abs() > 1e-12).then_some(v)
    }
}

pub(crate) fn imaginary_free(e: &Expr) -> bool {
    use crate::expr::Fun;
    if e.ask(ExtendedReal) == Some(true) {
        return true;
    }
    match e.node() {
        Node::Add(args) | Node::Mul(args) => args.iter().all(imaginary_free),
        Node::Pow(b, x) => match x.as_rat() {
            Some(r) if r.is_integer() => imaginary_free(b),
            Some(r) => imaginary_free(b) && (b.ask(Positive) == Some(true) || (r == Rat::HALF && b.ask(ExtendedNonnegative) == Some(true))),
            None => false,
        },
        Node::Fun(Fun::Exp | Fun::Sin | Fun::Cos | Fun::Tan | Fun::Sinh | Fun::Cosh | Fun::Tanh, a) => imaginary_free(a),
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sign {
    Positive,
    Negative,
    NonNegative,
    Zero,
    Unknown,
}

pub(crate) fn not(v: Option<bool>) -> Option<bool> {
    v.map(|b| !b)
}

pub(crate) fn fuzzy_and<I: IntoIterator<Item = Option<bool>>>(values: I) -> Option<bool> {
    let mut out = Some(true);
    for v in values {
        match v {
            Some(false) => return Some(false),
            None => out = None,
            Some(true) => {}
        }
    }
    out
}

pub(crate) fn fuzzy_or<I: IntoIterator<Item = Option<bool>>>(values: I) -> Option<bool> {
    not(fuzzy_and(values.into_iter().map(not)))
}

fn group<I: IntoIterator<Item = Option<bool>>>(values: I, quick_exit: bool) -> Option<bool> {
    let mut other = false;
    for v in values {
        match v {
            Some(true) => continue,
            None => return None,
            Some(false) => {
                if quick_exit && other {
                    return None;
                }
                other = true;
            }
        }
    }
    Some(!other)
}

pub(crate) fn numeric_sign(e: &Expr, positive: bool) -> Option<bool> {
    if e.has_symbols() || e.has_special() {
        return None;
    }
    let v = e.to_f64();
    if v.is_nan() {
        return Some(false);
    }
    if !v.is_finite() || v.abs() <= 1e-12 {
        return None;
    }
    Some(if positive { v > 0. } else { v < 0. })
}

fn handler(e: &Expr, fact: Fact) -> Option<bool> {
    match e.node() {
        Node::Add(args) => add_fact(e, args, fact),
        Node::Mul(args) => mul_fact(e, args, fact),
        Node::Pow(b, x) => pow_fact(e, b, x, fact),
        Node::Fun(f, a) => crate::facts::fun_fact(e, *f, a, fact),
        _ => None,
    }
}

fn add_fact(e: &Expr, args: &[Expr], fact: Fact) -> Option<bool> {
    match fact {
        Real | ExtendedReal | Complex | Finite | Integer | Rational | Algebraic | Hermitian | Antihermitian => group(args.iter().map(|a| a.ask(fact)), true),
        Commutative => Some(true),
        Infinite => {
            let mut saw = false;
            for a in args {
                match a.ask(Infinite) {
                    None => return None,
                    Some(true) if saw => return None,
                    Some(true) => saw = true,
                    Some(false) => {}
                }
            }
            Some(saw)
        }
        Zero => {
            let (mut nonzero, mut zeros, mut imaginary) = (Vec::new(), 0, 0);
            for a in args {
                if a.ask(ExtendedReal) == Some(true) {
                    match a.ask(Zero) {
                        Some(true) => zeros += 1,
                        Some(false) => nonzero.push(a.clone()),
                        None => return None,
                    }
                } else if a.ask(Imaginary) == Some(true) {
                    imaginary += 1;
                } else {
                    return None;
                }
            }
            if zeros == args.len() {
                return Some(true);
            }
            if nonzero.is_empty() || nonzero.len() == args.len() {
                return None;
            }
            match add_all(nonzero).ask(Zero) {
                Some(true) if imaginary == 0 => Some(true),
                Some(true) if imaginary == 1 => Some(false),
                Some(false) => Some(false),
                _ => None,
            }
        }
        ExtendedPositive | ExtendedNegative => {
            let positive = fact == ExtendedPositive;
            if !e.has_symbols() {
                return numeric_sign(e, positive);
            }
            let (same, weak_same, weak_other) = if positive {
                (ExtendedPositive, ExtendedNonnegative, ExtendedNonpositive)
            } else {
                (ExtendedNegative, ExtendedNonpositive, ExtendedNonnegative)
            };
            let (mut strict, mut weak, mut against, mut unknown, mut any) = (false, false, false, false, false);
            for a in args {
                if a.ask(Zero) == Some(true) {
                    continue;
                }
                any = true;
                let infinite = a.ask(Infinite);
                if a.ask(same) == Some(true) {
                    strict = true;
                } else if a.ask(weak_same) == Some(true) {
                    weak = true;
                } else if a.ask(weak_other) == Some(true) {
                    against = true;
                } else {
                    infinite?;
                    unknown = true;
                }
            }
            if !any {
                Some(false)
            } else if unknown {
                None
            } else if !against && strict {
                Some(true)
            } else if !strict && !weak {
                Some(false)
            } else {
                None
            }
        }
        Imaginary => {
            let (mut nonzero, mut imaginary) = (Vec::new(), 0);
            for a in args {
                if a.ask(ExtendedReal) == Some(true) {
                    match a.ask(Zero) {
                        Some(true) => {}
                        Some(false) => nonzero.push(a.clone()),
                        None => return None,
                    }
                } else if a.ask(Imaginary) == Some(true) {
                    imaginary += 1;
                } else {
                    return None;
                }
            }
            if nonzero.len() == args.len() {
                return None;
            }
            match add_all(nonzero).ask(Zero) {
                Some(true) if imaginary == 0 => Some(false),
                Some(true) if imaginary == 1 => Some(true),
                Some(false) => Some(false),
                _ => None,
            }
        }
        Irrational => {
            for (i, t) in args.iter().enumerate() {
                match t.ask(Irrational) {
                    Some(true) => {
                        let rest = args.iter().enumerate().all(|(j, x)| j == i || x.ask(Rational) == Some(true));
                        return rest.then_some(true);
                    }
                    None => return None,
                    Some(false) => {}
                }
            }
            Some(false)
        }
        Odd => {
            let rest: Vec<&Expr> = args.iter().filter(|f| f.ask(Even) != Some(true)).collect();
            let Some(first) = rest.first() else { return Some(false) };
            if first.ask(Odd) != Some(true) {
                return None;
            }
            match rest.len() {
                1 => Some(true),
                2 => rest[1].ask(Even),
                _ => Expr::raw(Node::Add(rest[1..].iter().map(|x| (*x).clone()).collect())).ask(Even),
            }
        }
        _ => None,
    }
}

fn zero_infinite(args: &[Expr]) -> Option<(Option<bool>, Option<bool>)> {
    let (mut zero, mut infinite) = (Some(false), Some(false));
    for a in args {
        if a.ask(Zero) == Some(true) {
            if infinite != Some(false) {
                return None;
            }
            zero = Some(true);
        } else if a.ask(Infinite) == Some(true) {
            if zero != Some(false) {
                return None;
            }
            infinite = Some(true);
        } else {
            if zero == Some(false) && a.ask(Zero).is_none() {
                if infinite != Some(false) {
                    return None;
                }
                zero = None;
            }
            if infinite == Some(false) && a.ask(Infinite).is_none() {
                if zero != Some(false) {
                    return None;
                }
                infinite = None;
            }
        }
    }
    Some((zero, infinite))
}

fn real_imag(args: &[Expr], mut real: bool) -> Option<bool> {
    let mut zero = Some(false);
    let mut other: Option<&Expr> = None;
    for t in args {
        let complex_or_infinite = match (t.ask(Complex), t.ask(Infinite)) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        };
        if complex_or_infinite == Some(false) && t.ask(ExtendedReal) == Some(false) {
            return Some(false);
        } else if t.ask(Imaginary) == Some(true) {
            real = !real;
        } else if t.ask(ExtendedReal) == Some(true) {
            if zero != Some(true) {
                let z = t.ask(Zero);
                if z != Some(true) && zero == Some(false) {
                    zero = z;
                } else if z == Some(true) {
                    return args.iter().all(|a| a.ask(Finite) == Some(true)).then_some(true);
                }
            }
        } else if t.ask(ExtendedReal) == Some(false) || t.ask(Imaginary) == Some(false) {
            if other.is_some() {
                return None;
            }
            other = Some(t);
        } else {
            return None;
        }
    }
    if let Some(t) = other {
        if t.ask(ExtendedReal) == Some(false) && real {
            return zero;
        }
        if t.ask(Imaginary) == Some(false) && !real {
            return zero;
        }
        None
    } else if zero == Some(false) || real {
        Some(real)
    } else {
        None
    }
}

fn mul_fact(e: &Expr, args: &[Expr], fact: Fact) -> Option<bool> {
    match fact {
        Commutative => Some(true),
        Polar => Some(false),
        Zero => match zero_infinite(args)? {
            (Some(false), _) => Some(false),
            (Some(true), Some(false)) => Some(true),
            _ => None,
        },
        Infinite => match zero_infinite(args)? {
            (Some(false), Some(true)) => Some(true),
            (_, Some(false)) => Some(false),
            _ => None,
        },
        Rational | Algebraic => match group(args.iter().map(|a| a.ask(fact)), true) {
            Some(true) => Some(true),
            Some(false) if args.iter().all(|a| a.ask(Zero) == Some(false)) => Some(false),
            _ => None,
        },
        Complex => {
            let all = group(args.iter().map(|a| a.ask(Complex)), false);
            if all == Some(false) && args.iter().any(|a| a.ask(Infinite) == Some(true)) {
                return if args.iter().any(|a| a.ask(Zero) != Some(false)) { None } else { Some(false) };
            }
            all
        }
        ExtendedReal => real_imag(args, true),
        Imaginary => {
            if args.iter().all(|a| a.ask(Zero) == Some(false) && a.ask(Finite) == Some(true)) {
                real_imag(args, false)
            } else {
                None
            }
        }
        ExtendedPositive | ExtendedNegative => {
            let mut sign = if fact == ExtendedPositive { 1 } else { -1 };
            let (mut weak, mut not_strict) = (false, false);
            for t in args {
                if t.ask(ExtendedPositive) == Some(true) {
                    continue;
                } else if t.ask(ExtendedNegative) == Some(true) {
                    sign = -sign;
                } else if t.ask(Zero) == Some(true) {
                    return args.iter().all(|a| a.ask(Finite) == Some(true)).then_some(false);
                } else if t.ask(ExtendedNonpositive) == Some(true) {
                    sign = -sign;
                    weak = true;
                } else if t.ask(ExtendedNonnegative) == Some(true) {
                    weak = true;
                } else if t.ask(Positive) == Some(false) {
                    sign = -sign;
                    if not_strict {
                        return None;
                    }
                    not_strict = true;
                } else if t.ask(Negative) == Some(false) {
                    if not_strict {
                        return None;
                    }
                    not_strict = true;
                } else {
                    return None;
                }
            }
            if sign == 1 && !weak && !not_strict {
                Some(true)
            } else if sign < 0 {
                Some(false)
            } else {
                None
            }
        }
        Irrational => {
            for (i, t) in args.iter().enumerate() {
                match t.ask(Irrational) {
                    Some(true) => {
                        let rest = args.iter().enumerate().all(|(j, x)| j == i || (x.ask(Rational) == Some(true) && x.ask(Zero) == Some(false)));
                        return rest.then_some(true);
                    }
                    None => return None,
                    Some(false) => {}
                }
            }
            args.iter().all(|x| x.ask(Real) == Some(true)).then_some(false)
        }
        Integer => mul_integer(e, args),
        Odd => {
            let integer = mul_integer(e, args);
            if integer != Some(true) {
                return integer;
            }
            let (mut r, mut previous): (Option<bool>, Option<&Expr>) = (Some(true), None);
            for t in args {
                if matches!(t.as_rat(), Some(q) if q.abs().is_one()) {
                    continue;
                }
                if t.ask(Even) == Some(true) {
                    return Some(false);
                }
                if r == Some(false) {
                } else if previous.is_some_and(|p| add_all([p.clone(), t.clone()]).ask(Odd) == Some(true)) {
                    r = Some(false);
                } else if t.ask(Even).is_none() {
                    r = None;
                }
                previous = Some(t);
            }
            r
        }
        _ => None,
    }
}

fn mul_integer(_e: &Expr, args: &[Expr]) -> Option<bool> {
    let rational = match group(args.iter().map(|a| a.ask(Rational)), true) {
        Some(true) => Some(true),
        Some(false) if args.iter().all(|a| a.ask(Zero) == Some(false)) => Some(false),
        _ => None,
    };
    if rational == Some(false) {
        return Some(false);
    }
    let (mut numerators, mut denominators): (Vec<Expr>, Vec<Expr>) = (Vec::new(), Vec::new());
    let mut unknown = false;
    for a in args {
        if a.ask(Integer) == Some(true) {
            if !matches!(a.as_rat(), Some(q) if q.abs().is_one()) {
                numerators.push(a.clone());
            }
        } else if let Some(q) = a.as_rat() {
            if q.numer().abs() != 1 {
                numerators.push(Expr::int(q.numer()));
            }
            if q.denom() != 1 {
                denominators.push(Expr::int(q.denom()));
            }
        } else if let Node::Pow(b, x) = a.node() {
            if b.ask(Integer) != Some(true) || x.ask(Integer) != Some(true) {
                unknown = true;
            }
            if x.ask(Negative) != Some(true) {
                return None;
            }
            denominators.push(pow(a, &Expr::int(-1)));
        } else {
            return None;
        }
    }
    if denominators.is_empty() && !unknown {
        return Some(true);
    }
    if numerators.is_empty() && !denominators.is_empty() && denominators.iter().all(|d| d.numeric().is_some_and(|v| v > 1.)) {
        return Some(false);
    }
    if unknown {
        return None;
    }
    let all_odd = numerators.iter().all(|n| n.ask(Odd) == Some(true));
    let any_even = |list: &[Expr]| list.iter().any(|n| n.ask(Even) == Some(true));
    if all_odd && any_even(&denominators) {
        return Some(false);
    }
    if any_even(&numerators) && denominators.len() == 1 && denominators[0].as_int() == Some(2) {
        return Some(true);
    }
    None
}

fn pow_fact(e: &Expr, b: &Expr, x: &Expr, fact: Fact) -> Option<bool> {
    let yes = |v: &Expr, f: Fact| v.ask(f) == Some(true);
    match fact {
        Polar => b.polar(),
        Even => (yes(x, Integer) && yes(x, Positive)).then(|| b.ask(Even)).flatten(),
        Odd => {
            if !yes(x, Integer) {
                None
            } else if yes(x, Positive) {
                b.ask(Odd)
            } else if (yes(x, Nonnegative) && yes(b, Odd)) || b.as_int() == Some(-1) {
                Some(true)
            } else {
                None
            }
        }
        Finite => pow_finite(b, x),
        Complex => {
            if yes(b, Complex) && yes(x, Complex) && pow_finite(b, x) == Some(true) {
                Some(true)
            } else {
                None
            }
        }
        ExtendedPositive => {
            if b == x {
                yes(b, ExtendedNonnegative).then_some(true)
            } else if yes(b, Positive) {
                yes(x, Real).then_some(true)
            } else if yes(b, ExtendedNegative) {
                if yes(x, Even) {
                    Some(true)
                } else if yes(x, Odd) {
                    Some(false)
                } else {
                    None
                }
            } else if yes(b, Zero) {
                if yes(x, ExtendedReal) { x.ask(Zero) } else { None }
            } else if yes(b, ExtendedNonpositive) {
                yes(x, Odd).then_some(false)
            } else {
                None
            }
        }
        ExtendedNegative => pow_extended_negative(b, x),
        Negative => match pow_extended_negative(b, x) {
            Some(true) => e.ask(Finite),
            other => other,
        },
        Zero => {
            if yes(b, Zero) {
                if yes(x, ExtendedPositive) {
                    Some(true)
                } else if yes(x, ExtendedNonpositive) {
                    Some(false)
                } else {
                    None
                }
            } else if b.ask(Zero) == Some(false) {
                if yes(b, Finite) && yes(x, Finite) {
                    Some(false)
                } else if yes(x, Negative) {
                    b.ask(Infinite)
                } else if yes(x, Nonnegative) {
                    Some(false)
                } else {
                    None
                }
            } else if yes(b, Finite) && yes(x, Negative) {
                Some(false)
            } else {
                None
            }
        }
        Integer => {
            if yes(b, Rational) && b.ask(Integer) == Some(false) && yes(x, Positive) {
                return Some(false);
            }
            if yes(b, Integer) && yes(x, Integer) && (b.as_int() == Some(-1) || yes(x, Nonnegative) || yes(x, Positive)) {
                return Some(true);
            }
            if yes(b, Integer) && yes(x, Negative) && (yes(x, Finite) || yes(x, Integer)) {
                let apart = |shift: i128| add_all([b.clone(), Expr::int(shift)]).ask(Zero) == Some(false);
                if apart(-1) && apart(1) {
                    return Some(false);
                }
            }
            if b.is_num() && x.is_num() {
                return Some(pow(b, x).as_rat().is_some_and(Rat::is_integer));
            }
            if yes(x, Negative) && yes(b, Positive) && yes(&add_all([b.clone(), Expr::int(-1)]), Positive) {
                return Some(false);
            }
            if yes(x, Negative) && yes(b, Negative) && yes(&add_all([b.clone(), Expr::int(1)]), Negative) {
                return Some(false);
            }
            None
        }
        ExtendedReal => {
            let (real_b, real_e) = (b.ask(ExtendedReal)?, x.ask(ExtendedReal)?);
            if real_b && real_e {
                if yes(b, ExtendedPositive)
                    || (yes(b, ExtendedNonnegative) && yes(x, ExtendedNonnegative))
                    || (yes(x, Integer) && yes(b, ExtendedNonzero))
                    || (yes(x, Integer) && yes(x, Nonnegative))
                {
                    return Some(true);
                }
                if yes(b, ExtendedNegative) && x.as_rat().is_some() {
                    return Some(false);
                }
            }
            if real_e && yes(x, ExtendedNegative) && b.ask(Zero) == Some(false) {
                return pow(b, &mul_all([Expr::int(-1), x.clone()])).ask(ExtendedReal);
            }
            if yes(b, Imaginary) && yes(x, Integer) {
                if yes(x, Even) {
                    return Some(true);
                } else if yes(x, Odd) {
                    return Some(false);
                }
            }
            if !real_b && real_e && matches!(x.as_rat(), Some(q) if q.numer() == 1) {
                return Some(false);
            }
            None
        }
        Imaginary => {
            if yes(b, Imaginary) && yes(x, Integer) {
                return x.ask(Odd);
            }
            if yes(b, ExtendedReal) && yes(x, ExtendedReal) {
                if yes(b, Positive) {
                    return Some(false);
                }
                let rational = x.ask(Rational);
                if rational != Some(true) {
                    return rational;
                }
                if yes(x, Integer) {
                    return Some(false);
                }
                let half = mul_all([Expr::int(2), x.clone()]).ask(Integer);
                return if half == Some(true) { b.ask(Negative) } else { half };
            }
            None
        }
        Algebraic => {
            let is_one = |v: &Expr| add_all([v.clone(), Expr::int(-1)]).ask(Zero);
            if yes(b, Zero) || is_one(b) == Some(true) {
                return Some(true);
            }
            if yes(x, Rational) {
                if b.ask(Algebraic) == Some(false) {
                    return x.ask(Zero);
                }
                if b.ask(Zero) == Some(false) {
                    if yes(x, Nonzero) {
                        return b.ask(Algebraic);
                    } else if yes(b, Algebraic) {
                        return Some(true);
                    }
                }
                if yes(x, Positive) {
                    return b.ask(Algebraic);
                }
                None
            } else if yes(b, Algebraic) && yes(x, Algebraic) {
                let apart = b.ask(Zero) == Some(false) && is_one(b) == Some(false);
                if apart || b.ask(Integer) == Some(false) || yes(b, Irrational) { x.ask(Rational) } else { None }
            } else {
                None
            }
        }
        Rational => {
            if yes(x, Integer) && yes(b, Rational) && !(yes(x, Negative) && yes(b, Zero)) && (x.ask(Negative) == Some(false) || b.ask(Zero) == Some(false)) {
                return Some(true);
            }
            let again = pow(b, x);
            let Node::Pow(b, x) = again.node() else { return again.ask(Rational) };
            if x.as_rat().is_some() && b.as_rat().is_some() {
                return Some(false);
            }
            if yes(x, Integer) {
                if yes(b, Rational) {
                    if b.ask(Zero) == Some(false) || yes(x, Nonnegative) || b == x {
                        return Some(true);
                    }
                } else if yes(b, Irrational) {
                    return x.ask(Zero);
                }
            }
            None
        }
        _ => None,
    }
}

fn pow_finite(b: &Expr, x: &Expr) -> Option<bool> {
    if x.ask(Negative) == Some(true) {
        if b.ask(Zero) == Some(true) {
            return Some(false);
        }
        if b.ask(Infinite) == Some(true) || b.ask(Nonzero) == Some(true) {
            return Some(true);
        }
    }
    let (c1, c2) = (b.ask(Finite)?, x.ask(Finite)?);
    if c1 && c2 && (x.ask(Nonnegative) == Some(true) || b.ask(Zero) == Some(false)) {
        return Some(true);
    }
    None
}

fn pow_extended_negative(b: &Expr, x: &Expr) -> Option<bool> {
    let yes = |v: &Expr, f: Fact| v.ask(f) == Some(true);
    if x.as_rat() == Some(Rat::HALF) && (yes(b, Complex) || yes(b, ExtendedReal)) {
        return Some(false);
    }
    if yes(b, ExtendedNegative) {
        if yes(x, Odd) && yes(b, Finite) {
            Some(true)
        } else if yes(x, Even) {
            Some(false)
        } else {
            None
        }
    } else if yes(b, ExtendedPositive) || yes(b, Zero) {
        yes(x, ExtendedReal).then_some(false)
    } else if yes(b, ExtendedNonnegative) {
        yes(x, ExtendedNonnegative).then_some(false)
    } else if yes(b, ExtendedNonpositive) || yes(b, ExtendedReal) {
        yes(x, Even).then_some(false)
    } else {
        None
    }
}
