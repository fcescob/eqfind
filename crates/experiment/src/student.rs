use std::cell::{OnceCell, RefCell};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use eqfind_core::expr::{ParseError, Special, parse};
use eqfind_core::{Expr, Fun, Node, Num, Rat};
use eqfind_mpmath::mpf::{self, Mpf, Round};
use num_bigint::{BigInt, BigUint};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    negative: bool,
    mantissa: BigUint,
    exponent: i64,
    bits: i64,
    precision: u64,
}

impl Key {
    fn new(value: &Mpf, precision: u64) -> Key {
        Key { negative: false, mantissa: value.mantissa(), exponent: value.exp_sat(), bits: value.bc(), precision }
    }

    fn of_double(x: f64) -> Key {
        Key::new(&Mpf::from_f64(x.abs()), 53)
    }

    fn signed(mut self, x: f64) -> Key {
        self.negative = x < 0.;
        self
    }
}

fn precision(dps: u64) -> u64 {
    (((dps + 1) as f64 * 3.3219280948873626).round_ties_even() as u64).max(1)
}

fn literal(whole: &str, fraction: &str, exponent: i64, dotted: bool) -> Option<(Mpf, u64)> {
    let digits = format!("{whole}{fraction}");
    let coefficient = BigInt::parse_bytes(digits.as_bytes(), 10)?;
    let exponent = exponent - fraction.len() as i64;
    let power = |n: u64| u32::try_from(n).ok().map(|n| BigInt::from(10).pow(n));
    let mut dps = digits.trim_start_matches('0').len().max(1) as u64;
    if exponent >= 0 {
        let integer = &coefficient * power(exponent as u64)?;
        if !dotted {
            dps = dps.max(integer.to_string().len() as u64);
        }
        let precision = precision(dps.max(15));
        return Some((mpf::pos(&Mpf::from_int(&integer), precision, Round::Nearest), precision));
    }
    let precision = precision(dps.max(15));
    let value = mpf::div(&Mpf::from_int(&coefficient), &Mpf::from_int(&power(exponent.unsigned_abs())?), precision, Round::Nearest).ok()?;
    Some((value, precision))
}

struct Literals {
    list: Vec<(f64, Mpf, u64)>,
    by_double: RefCell<HashMap<u64, Key>>,
    pairs: OnceCell<HashMap<u64, (u32, u32)>>,
}

impl Literals {
    fn scan(text: &str) -> (Literals, String) {
        let bytes = text.as_bytes();
        let mut list: Vec<(f64, Mpf, u64)> = Vec::new();
        let mut by_double = HashMap::new();
        let mut out = String::with_capacity(text.len());
        let (mut at, mut copied) = (0, 0);
        let run = |mut at: usize| {
            while at < bytes.len() && bytes[at].is_ascii_digit() {
                at += 1;
            }
            at
        };
        while at < bytes.len() {
            let c = bytes[at];
            if c.is_ascii_alphabetic() || c == b'_' {
                while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                    at += 1;
                }
                continue;
            }
            if !(c.is_ascii_digit() || (c == b'.' && bytes.get(at + 1).is_some_and(u8::is_ascii_digit))) {
                at += 1;
                continue;
            }
            let start = at;
            at = run(at);
            let whole = &text[start..at];
            let mut dotted = false;
            let mut fraction = "";
            if bytes.get(at) == Some(&b'.') {
                dotted = true;
                let end = run(at + 1);
                fraction = &text[at + 1..end];
                at = end;
            }
            let mut exponent = None;
            if matches!(bytes.get(at), Some(b'e' | b'E')) {
                let sign = usize::from(matches!(bytes.get(at + 1), Some(b'+' | b'-')));
                let end = run(at + 1 + sign);
                if end > at + 1 + sign {
                    exponent = text[at + 1..end].parse::<i64>().ok();
                    at = end;
                }
            }
            if !dotted && exponent.is_none() {
                continue;
            }
            if let Some(exponent) = Some(exponent.unwrap_or(0)).filter(|e| e.abs() < 1024)
                && let Some((value, precision)) = literal(whole, fraction, exponent, dotted)
            {
                let double = value.to_f64(Round::Nearest);
                if double.is_finite() {
                    out.push_str(&text[copied..start]);
                    out.push_str(&format!("{double:?}"));
                    copied = at;
                    if let Entry::Vacant(slot) = by_double.entry(double.to_bits()) {
                        slot.insert(Key::new(&value, precision));
                        list.push((double, value, precision));
                    }
                }
            }
        }
        out.push_str(&text[copied..]);
        (Literals { list, by_double: RefCell::new(by_double), pairs: OnceCell::new() }, out)
    }

    fn double(&self, x: f64) -> f64 {
        let bits = x.abs().to_bits();
        if self.by_double.borrow().contains_key(&bits) {
            return x;
        }
        let pairs = self.pairs.get_or_init(|| {
            let mut pairs = HashMap::new();
            for (i, (a, ..)) in self.list.iter().enumerate() {
                for (j, (b, ..)) in self.list.iter().enumerate().skip(i) {
                    pairs.entry((a * b).to_bits()).or_insert((i as u32, j as u32));
                }
            }
            pairs
        });
        let Some(&(i, j)) = pairs.get(&bits) else { return x };
        let ((_, p, m), (_, q, n)) = (&self.list[i as usize], &self.list[j as usize]);
        let precision = *m.max(n);
        let product = mpf::mul(p, q, precision, Round::Nearest);
        let double = product.to_f64(Round::Nearest);
        self.by_double.borrow_mut().entry(double.to_bits()).or_insert_with(|| Key::new(&product, precision));
        double.copysign(x)
    }

    fn key(&self, x: f64) -> Key {
        self.by_double.borrow().get(&x.abs().to_bits()).cloned().unwrap_or_else(|| Key::of_double(x)).signed(x)
    }

    fn compare(&self, a: &Expr, b: &Expr) -> Ordering {
        class(a.node()).cmp(&class(b.node())).then_with(|| match (a.node(), b.node()) {
            (Node::Num(Num::Rat(x)), Node::Num(Num::Rat(y))) => x.numer().cmp(&y.numer()).then_with(|| x.denom().cmp(&y.denom())),
            (Node::Num(Num::Float(x)), Node::Num(Num::Float(y))) => self.key(*x).cmp(&self.key(*y)),
            (Node::Sym(x), Node::Sym(y)) => x.name().cmp(&y.name()),
            (Node::Pow(b1, e1), Node::Pow(b2, e2)) => self.compare(b1, b2).then_with(|| self.compare(e1, e2)),
            (Node::Fun(_, x), Node::Fun(_, y)) => self.compare(x, y),
            (Node::Add(x), Node::Add(y)) | (Node::Mul(x), Node::Mul(y)) => x
                .len()
                .cmp(&y.len())
                .then_with(|| x.iter().zip(y.iter()).map(|(p, q)| self.compare(p, q)).find(|c| *c != Ordering::Equal).unwrap_or(Ordering::Equal)),
            _ => Ordering::Equal,
        })
    }

    fn form(&self, e: &Expr) -> Expr {
        if !e.has_float() {
            return e.clone();
        }
        match e.node() {
            Node::Num(Num::Float(x)) => {
                let double = self.double(*x);
                if double.to_bits() == x.to_bits() { e.clone() } else { Expr::float(double) }
            }
            Node::Add(args) | Node::Mul(args) => {
                let mut args: Vec<Expr> = args.iter().map(|a| self.form(a)).collect();
                args.sort_by(|a, b| self.compare(a, b));
                Expr::raw(if e.is_add() { Node::Add(args.into()) } else { Node::Mul(args.into()) })
            }
            Node::Pow(base, exponent) => Expr::raw(Node::Pow(self.form(base), self.form(exponent))),
            Node::Fun(f, a) => Expr::raw(Node::Fun(*f, self.form(a))),
            _ => e.clone(),
        }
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

pub(crate) struct Student {
    pub canonical: Expr,
    pub ordered: Expr,
}

impl Student {
    pub(crate) fn read(text: &str) -> Result<Student, ParseError> {
        let (literals, spelled) = Literals::scan(text);
        let canonical = parse(&spelled)?;
        let ordered = literals.form(&canonical);
        Ok(Student { canonical, ordered })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(e: &Expr) -> Vec<String> {
        e.args().iter().map(Expr::to_string).collect()
    }

    #[test]
    fn a_literal_has_the_precision_of_its_digits() {
        let key = |whole: &str, fraction: &str, exponent: i64, dotted: bool| {
            let (value, precision) = literal(whole, fraction, exponent, dotted).unwrap();
            Key::new(&value, precision)
        };
        assert_eq!(key("0", "1", 0, true), Key::of_double(0.1));
        let long = key("0", "10000000000000001", 0, true);
        assert_eq!(long.precision, 60);
        assert_ne!(long.mantissa, Key::of_double(0.1).mantissa);
        assert_eq!(key("0", "0028541081586989816", 0, true).precision, 60);
        assert_eq!(key("2", "226286968402223", -11, true).precision, 56);
        assert_eq!(key("1", "", 20, false).precision, precision(21));
        assert_eq!(key("1", "", -5, false).precision, 53);
    }

    #[test]
    fn terms_stand_in_the_order_of_their_wide_mantissas() {
        let student = Student::read(
            "4.3177676416711016/(x2 - x3)**2 + 5.755502617940184e-6*cos(x0 - x2) + 11.56891439462816/(x2**2 + x3**2) + 0.01361430741379013/(x0 + x3)",
        )
        .unwrap();
        assert_eq!(
            texts(&student.ordered),
            ["5.755502617940184e-6*cos(x0 - x2)", "11.56891439462816/(x2**2 + x3**2)", "0.01361430741379013/(x0 + x3)", "4.317767641671102/(x2 - x3)**2"]
        );
    }

    #[test]
    fn products_of_literals_are_floats_of_the_tree() {
        let student = Student::read("0.5*(1.2000000000000002*x0 + 3.4000000000000004*x1) + 2.5*x2").unwrap();
        assert_eq!(texts(&student.ordered), ["2.5*x2", "0.6000000000000001*x0", "1.7000000000000002*x1"]);
        let student = Student::read("1.1736851802587955*(1.5502210311239084*x0 + x1)").unwrap();
        assert_eq!(texts(&student.ordered), ["1.1736851802587955*x1", "1.8194714503556402*x0"]);
        assert_eq!(texts(&student.canonical).len(), 2);
        let student = Student::read("x0*(0.25*x1 + 1.7500000000000002) + 3.0000000000000004*sin(x2 - 0.30000000000000004) - 1.1*x3").unwrap();
        assert_eq!(texts(&student.ordered), ["3.0000000000000004*sin(x2 - 0.30000000000000004)", "-1.1*x3", "x0*(0.25*x1 + 1.7500000000000002)"]);
    }

    #[test]
    fn a_literal_is_spelled_as_the_double_of_its_wide_value() {
        let (literals, spelled) = Literals::scan("x0*0.10000000000000000555 + 1e-5 - 12e3");
        assert_eq!(spelled, "x0*0.1 + 1e-5 - 12000.0");
        assert_eq!(literals.list.iter().map(|l| l.2).collect::<Vec<_>>(), [70, 53, 53]);
        assert_eq!(literals.double(-0.1), -0.1);
        assert_eq!(Literals::scan("x12*3 + exp(x1e2) - 7").1, "x12*3 + exp(x1e2) - 7");
    }
}
