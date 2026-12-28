use std::borrow::Cow;
use std::cmp::Ordering;

use crate::build::{keep_coeff, neg, split_power};
use crate::expr::{Expr, Fun, Node, Special, cmp_names};
use crate::num::{Num, Rat};
use crate::power::pow;

enum Body<'a> {
    Number,
    Atom(Cow<'a, Expr>),
    Node(&'a Expr),
    Product(&'a [Expr]),
}

struct Parts<'a> {
    body: Body<'a>,
    exp: Option<Expr>,
    coeff: Num,
}

fn body(e: &Expr) -> Body<'_> {
    if e.is_atom() { Body::Atom(Cow::Borrowed(e)) } else { Body::Node(e) }
}

fn powered(e: &Expr, coeff: Num) -> Parts<'_> {
    match e.node() {
        Node::Pow(b, x) => match b.as_rat() {
            Some(r) if r.numer() == 1 && r.denom() != 1 => Parts { body: Body::Atom(Cow::Owned(Expr::int(r.denom()))), exp: Some(neg(x)), coeff },
            _ => Parts { body: body(b), exp: Some(x.clone()), coeff },
        },
        _ => Parts { body: body(e), exp: None, coeff },
    }
}

fn parts(e: &Expr) -> Parts<'_> {
    match e.node() {
        Node::Num(n) => Parts { body: Body::Number, exp: None, coeff: *n },
        Node::Mul(args) => match args[0].node() {
            Node::Num(c) if args.len() == 2 => powered(&args[1], *c),
            Node::Num(c) => Parts { body: Body::Product(&args[1..]), exp: None, coeff: *c },
            _ => Parts { body: Body::Node(e), exp: None, coeff: Num::ONE },
        },
        _ => powered(e, Num::ONE),
    }
}

fn class_key(b: &Body<'_>) -> (u8, u32, &'static str) {
    let e = match b {
        Body::Number => return (1, 0, "Number"),
        Body::Product(_) => return (3, 0, "Mul"),
        Body::Atom(e) => e.as_ref(),
        Body::Node(e) => e,
    };
    match e.node() {
        Node::Num(_) => (1, 0, "Number"),
        Node::Special(Special::I) => (2, 0, "ImaginaryUnit"),
        Node::Special(Special::Zoo) => (2, 0, "ComplexInfinity"),
        Node::Special(_) => (1, 0, "Number"),
        Node::Sym(_) => (2, 0, "Symbol"),
        Node::Pi => (2, 0, "Pi"),
        Node::E => (2, 0, "Exp1"),
        Node::Mul(_) => (3, 0, "Mul"),
        Node::Add(_) => (3, 1, "Add"),
        Node::Pow(..) => (3, 2, "Pow"),
        Node::Fun(f, _) => (
            4,
            match f {
                Fun::Exp => 10,
                Fun::Log => 11,
                Fun::Sin => 20,
                Fun::Cos => 21,
                Fun::Tan => 22,
                Fun::Sinh => 30,
                Fun::Cosh => 31,
                Fun::Tanh => 32,
                _ => 10000,
            },
            f.name(),
        ),
    }
}

fn number_text(n: Num) -> String {
    match n {
        Num::Rat(r) if r.is_integer() => r.numer().to_string(),
        Num::Rat(r) => format!("{}/{}", r.numer(), r.denom()),
        Num::Float(x) => {
            let scientific = format!("{x:.14e}");
            let (mantissa, exponent) = scientific.split_once('e').unwrap();
            let exponent: i32 = exponent.parse().unwrap();
            if !(-5..15).contains(&exponent) {
                return format!("{mantissa}e{exponent:+}");
            }
            let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
            let sign = if x < 0. { "-" } else { "" };
            if exponent >= 0 {
                let (whole, fraction) = digits.split_at(exponent as usize + 1);
                format!("{sign}{whole}.{fraction}")
            } else {
                format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize))
            }
        }
    }
}

fn atom_cmp(a: &Expr, b: &Expr) -> Ordering {
    match (a.node(), b.node()) {
        (Node::Sym(x), Node::Sym(y)) => cmp_names(*x, *y),
        (Node::Num(x), Node::Num(y)) => number_text(*x).cmp(&number_text(*y)),
        _ => Ordering::Equal,
    }
}

// Generating a compound comparison key orders its children. Nested
// products of sums can otherwise sort the same pair once to rank the
// generators and again to order their arguments, at every depth.
// Share results only for this traversal, never across solver calls.
type Comparisons = rustc_hash::FxHashMap<(Expr, Expr), Ordering>;

fn items(b: &Body<'_>, cmp: &mut Comparisons) -> Vec<Expr> {
    match b {
        Body::Number | Body::Atom(_) => Vec::new(),
        Body::Product(factors) => sorted_factors(factors, cmp),
        Body::Node(e) => match e.node() {
            Node::Add(_) => terms_with(e, cmp),
            Node::Mul(args) => sorted_factors(args, cmp),
            Node::Pow(base, x) => vec![base.clone(), x.clone()],
            Node::Fun(_, a) => vec![a.clone()],
            _ => Vec::new(),
        },
    }
}

fn lists_cmp(xs: &[Expr], ys: &[Expr], cmp: &mut Comparisons) -> Ordering {
    xs.len().cmp(&ys.len()).then_with(|| xs.iter().zip(ys).map(|(x, y)| key_cmp(x, y, cmp)).find(|c| *c != Ordering::Equal).unwrap_or(Ordering::Equal))
}

fn key_cmp(a: &Expr, b: &Expr, cmp: &mut Comparisons) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    let (pa, pb) = (parts(a), parts(b));
    class_key(&pa.body)
        .cmp(&class_key(&pb.body))
        .then_with(|| match (&pa.body, &pb.body) {
            (Body::Number, Body::Number) => Ordering::Equal,
            (Body::Number, _) => Ordering::Less,
            (_, Body::Number) => Ordering::Greater,
            (Body::Atom(x), Body::Atom(y)) => atom_cmp(x, y),
            (x, y) => {
                let pair = (a.clone(), b.clone());
                if let Some(&order) = cmp.get(&pair) {
                    return order;
                }
                let order = lists_cmp(&items(x, cmp), &items(y, cmp), cmp);
                cmp.insert(pair, order);
                order
            }
        })
        .then_with(|| match (&pa.exp, &pb.exp) {
            (None, None) => Ordering::Equal,
            (x, y) => {
                let one = Expr::one();
                key_cmp(x.as_ref().unwrap_or(&one), y.as_ref().unwrap_or(&one), cmp)
            }
        })
        .then_with(|| pa.coeff.cmp(&pb.coeff))
}

fn decompose_power(factor: &Expr) -> (Expr, i128) {
    let (base, exp) = split_power(factor);
    match exp.node() {
        Node::Num(Num::Rat(r)) => {
            let generator = if r.is_integer() { base } else { pow(&base, &Expr::rat(1, r.denom())) };
            (generator, r.numer())
        }
        Node::Num(Num::Float(_)) => (factor.clone(), 1),
        Node::Mul(args) => match args[0].node() {
            Node::Num(Num::Rat(c)) => {
                let tail = if args.len() == 2 { args[1].clone() } else { Expr::raw(Node::Mul(args[1..].into())) };
                if *c == Rat::NEG_ONE {
                    (pow(&base, &tail), -1)
                } else {
                    let tail = keep_coeff(Num::Rat(Rat::new(1, c.denom()).unwrap()), &tail);
                    (pow(&base, &tail), c.numer())
                }
            }
            Node::Num(Num::Float(x)) if *x < 0. => {
                let mut positive = args.to_vec();
                positive[0] = Expr::float(-*x);
                (pow(&base, &Expr::raw(Node::Mul(positive.into()))), -1)
            }
            _ => (factor.clone(), 1),
        },
        _ => (factor.clone(), 1),
    }
}

fn number_like(e: &Expr) -> bool {
    matches!(e.node(), Node::Num(_) | Node::Pi | Node::E)
}

pub(crate) fn ordered_terms(e: &Expr) -> Vec<Expr> {
    terms_with(e, &mut Comparisons::default())
}

fn terms_with(e: &Expr, cmp: &mut Comparisons) -> Vec<Expr> {
    let Node::Add(args) = e.node() else { return vec![e.clone()] };
    if args.len() == 2 {
        let (first, second) = if !number_like(&args[0]) && number_like(&args[1]) { (&args[1], &args[0]) } else { (&args[0], &args[1]) };
        if number_like(first)
            && let Node::Mul(factors) = second.node()
            && factors.len() == 2
            && factors[0].as_num().is_some_and(Num::is_negative)
            && first.is_positive()
        {
            return vec![first.clone(), second.clone()];
        }
    }
    let mut generators: Vec<Expr> = Vec::new();
    type Term = ((bool, f64), Vec<(usize, i128)>);
    let mut terms: Vec<Term> = Vec::with_capacity(args.len());
    for term in args.iter() {
        let (c, rest) = term.coeff_rest();
        let mut coeff = (false, c.to_f64());
        let mut powers: Vec<(usize, i128)> = Vec::new();
        if !rest.is_one() {
            for factor in rest.mul_args() {
                if !factor.has_symbols() {
                    let value = factor.to_f64();
                    if value.is_nan() {
                        coeff.0 = true;
                    } else {
                        coeff.1 *= value;
                    }
                    continue;
                }
                let (generator, power) = decompose_power(factor);
                let at = generators.iter().position(|g| *g == generator).unwrap_or_else(|| {
                    generators.push(generator);
                    generators.len() - 1
                });
                match powers.iter_mut().find(|(i, _)| *i == at) {
                    Some((_, p)) => *p = power,
                    None => powers.push((at, power)),
                }
            }
        }
        terms.push((coeff, powers));
    }
    let mut ranks: Vec<usize> = (0..generators.len()).collect();
    ranks.sort_by(|i, j| key_cmp(&generators[*i], &generators[*j], cmp));
    let mut position = vec![0usize; generators.len()];
    for (rank, generator) in ranks.iter().enumerate() {
        position[*generator] = rank;
    }
    let monomials: Vec<Vec<i128>> = terms
        .iter()
        .map(|(_, powers)| {
            let mut dense = vec![0i128; generators.len()];
            for (at, power) in powers {
                dense[position[*at]] = *power;
            }
            dense
        })
        .collect();
    let mut order: Vec<usize> = (0..args.len()).collect();
    order.sort_by(|i, j| monomials[*j].cmp(&monomials[*i]).then_with(|| terms[*i].0.partial_cmp(&terms[*j].0).unwrap_or(Ordering::Equal)));
    order.into_iter().map(|i| args[i].clone()).collect()
}

fn sorted_factors(args: &[Expr], cmp: &mut Comparisons) -> Vec<Expr> {
    let mut out = Vec::with_capacity(args.len() + 1);
    match args[0].as_num() {
        Some(c) if c.is_negative() && c != Num::NEG_ONE => {
            out.push(Expr::int(-1));
            out.push(Expr::num(-c));
            out.extend_from_slice(&args[1..]);
        }
        _ => out.extend_from_slice(args),
    }
    out.sort_by(|x, y| key_cmp(x, y, cmp));
    out
}

pub(crate) fn ordered_factors(e: &Expr) -> Vec<Expr> {
    match e.node() {
        Node::Mul(args) => sorted_factors(args, &mut Comparisons::default()),
        _ => vec![e.clone()],
    }
}

pub(crate) fn could_extract_minus_sign(e: &Expr) -> bool {
    match e.node() {
        Node::Num(n) => n.is_negative(),
        Node::Mul(args) => args[0].as_num().is_some_and(Num::is_negative),
        Node::Add(args) => {
            let negative = args.iter().filter(|a| could_extract_minus_sign(a)).count();
            match (2 * negative).cmp(&args.len()) {
                Ordering::Less => false,
                Ordering::Greater => true,
                Ordering::Equal => {
                    let flipped = neg(e);
                    match flipped.node() {
                        Node::Add(_) => lists_cmp(&ordered_terms(e), &ordered_terms(&flipped), &mut Comparisons::default()) == Ordering::Less,
                        _ => key_cmp(e, &flipped, &mut Comparisons::default()) == Ordering::Less,
                    }
                }
            }
        }
        _ => false,
    }
}

impl Expr {
    pub fn leading_negative(&self) -> bool {
        could_extract_minus_sign(self)
    }

    pub fn as_ordered_terms(&self) -> Vec<Expr> {
        ordered_terms(self)
    }

    pub fn as_ordered_factors(&self) -> Vec<Expr> {
        ordered_factors(self)
    }
}
