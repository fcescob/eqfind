use std::fmt::{self, Write};

use crate::build::{keep_coeff, split_power};
use crate::expr::{Expr, Fun, Node, Special};
use crate::num::{Num, Rat};
use crate::order::{ordered_factors, ordered_terms};

const ADD: u16 = 40;
const MUL: u16 = 50;
const POW: u16 = 60;
const FUNCTION: u16 = 70;
const ATOM: u16 = 1000;

fn float_text(x: f64) -> String {
    format!("{x:?}")
}

fn precedence(e: &Expr) -> u16 {
    match e.node() {
        Node::Add(_) => ADD,
        Node::Mul(_) => {
            if e.leading_negative() {
                ADD
            } else {
                MUL
            }
        }
        Node::Pow(..) => POW,
        Node::Fun(..) => FUNCTION,
        Node::Num(Num::Rat(r)) if r.is_negative() => ADD,
        Node::Num(Num::Rat(r)) if !r.is_integer() => MUL,
        Node::Num(Num::Float(x)) if *x < 0. => ADD,
        Node::Special(Special::NegInf) => ADD,
        _ => ATOM,
    }
}

fn wrapped(e: &Expr, level: u16, out: &mut String) {
    if precedence(e) <= level {
        out.push('(');
        write(e, out);
        out.push(')');
    } else {
        write(e, out);
    }
}

fn text(e: &Expr) -> String {
    let mut s = String::new();
    write(e, &mut s);
    s
}

fn write_add(e: &Expr, out: &mut String) {
    for (i, term) in ordered_terms(e).iter().enumerate() {
        let printed = text(term);
        let (negative, body) = match printed.strip_prefix('-') {
            Some(rest) if !term.is_add() => (true, rest),
            _ => (false, printed.as_str()),
        };
        match (i, negative) {
            (0, true) => out.push('-'),
            (0, false) => {}
            (_, true) => out.push_str(" - "),
            (_, false) => out.push_str(" + "),
        }
        if term.is_add() {
            out.push('(');
            out.push_str(body);
            out.push(')');
        } else {
            out.push_str(body);
        }
    }
}

fn below_the_bar(exponent: &Expr) -> bool {
    exponent.mul_args()[0].as_num().is_some_and(Num::is_negative)
}

fn flipped(exponent: &Expr) -> Expr {
    match exponent.node() {
        Node::Num(n) => Expr::num(-*n),
        Node::Mul(args) => {
            let mut rest = args.to_vec();
            if rest[0].as_rat() == Some(Rat::NEG_ONE) {
                rest.remove(0);
            } else {
                rest[0] = Expr::num(-rest[0].as_num().unwrap());
            }
            if rest.len() == 1 { rest.pop().unwrap() } else { Expr::raw(Node::Mul(rest.into())) }
        }
        _ => exponent.clone(),
    }
}

fn join(parts: &[String], out: &mut String) {
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            out.push('*');
        }
        out.push_str(p);
    }
}

fn quotient(top: &[String], bottom: &[String], out: &mut String) {
    join(top, out);
    match bottom.len() {
        0 => {}
        1 => {
            out.push('/');
            out.push_str(&bottom[0]);
        }
        _ => {
            out.push_str("/(");
            join(bottom, out);
            out.push(')');
        }
    }
}

fn write_unevaluated_mul(e: &Expr, args: &[Expr], out: &mut String) {
    let level = precedence(e);
    let (mut top, mut bottom): (Vec<Expr>, Vec<Expr>) = (Vec::new(), Vec::new());
    for a in args {
        match a.node() {
            Node::Pow(b, x) if below_the_bar(x) => {
                let positive = flipped(x);
                bottom.push(if positive.is_one() { b.clone() } else { Expr::raw(Node::Pow(b.clone(), positive)) });
            }
            _ => top.push(a.clone()),
        }
    }
    let piece = |list: &mut Vec<Expr>, lead: bool| {
        let mut parts: Vec<String> = Vec::with_capacity(list.len());
        if lead {
            parts.push(text(&list.remove(0)));
        }
        for a in list.iter() {
            let mut s = String::new();
            wrapped(a, level, &mut s);
            parts.push(s);
        }
        parts
    };
    let lead = !top.is_empty() && !top[0].is_add() && top[0].leading_negative();
    let mut top_text = piece(&mut top, lead);
    if top_text.is_empty() {
        top_text.push("1".into());
    }
    let lead = bottom.len() > 1 && bottom[0].leading_negative();
    let bottom_text = piece(&mut bottom, lead);
    quotient(&top_text, &bottom_text, out);
}

fn write_mul(e: &Expr, args: &[Expr], out: &mut String) {
    let unevaluated = args[0].is_one()
        || args[1..].iter().any(|a| match a.node() {
            Node::Num(_) => true,
            Node::Pow(b, x) => b.as_rat().is_some_and(Rat::is_integer) && x.as_rat().is_some_and(Rat::is_integer),
            _ => false,
        });
    if unevaluated {
        return write_unevaluated_mul(e, args, out);
    }
    let level = precedence(e);
    let (c, rest) = e.coeff_rest();
    let positive = if c.is_negative() {
        out.push('-');
        keep_coeff(-c, &rest)
    } else {
        e.clone()
    };
    let (mut top, mut bottom): (Vec<Expr>, Vec<Expr>) = (Vec::new(), Vec::new());
    let mut doubled: Vec<Expr> = Vec::new();
    for item in ordered_factors(&positive) {
        match item.node() {
            Node::Pow(b, x) if below_the_bar(x) => {
                if x.as_rat() == Some(Rat::NEG_ONE) {
                    if matches!(b.node(), Node::Mul(_) | Node::Pow(..)) {
                        doubled.push(b.clone());
                    }
                    bottom.push(b.clone());
                } else {
                    let (base, exponent) = split_power(&item);
                    bottom.push(Expr::raw(Node::Pow(base, flipped(&exponent))));
                }
            }
            Node::Num(Num::Rat(r)) => {
                if r.numer() != 1 {
                    top.push(Expr::int(r.numer()));
                }
                if r.denom() != 1 {
                    bottom.push(Expr::int(r.denom()));
                }
            }
            _ => top.push(item),
        }
    }
    if top.is_empty() {
        top.push(Expr::one());
    }
    let print = |list: &[Expr]| -> Vec<String> {
        list.iter()
            .map(|x| {
                let mut s = String::new();
                wrapped(x, level, &mut s);
                s
            })
            .collect()
    };
    let top_text = print(&top);
    let mut bottom_text = print(&bottom);
    for base in doubled {
        if let Some(at) = bottom.iter().position(|b| *b == base) {
            bottom_text[at] = format!("({})", bottom_text[at]);
        }
    }
    quotient(&top_text, &bottom_text, out);
}

fn write_pow(b: &Expr, x: &Expr, out: &mut String) {
    if let Some(r) = x.as_rat() {
        if r == Rat::HALF {
            out.push_str("sqrt(");
            write(b, out);
            out.push(')');
            return;
        }
        if r == -Rat::HALF {
            out.push_str("1/sqrt(");
            write(b, out);
            out.push(')');
            return;
        }
        if r == Rat::NEG_ONE {
            out.push_str("1/");
            wrapped(b, POW, out);
            return;
        }
    }
    wrapped(b, POW, out);
    out.push_str("**");
    wrapped(x, POW, out);
}

fn write(e: &Expr, out: &mut String) {
    match e.node() {
        Node::Num(Num::Rat(r)) if r.is_integer() => {
            let _ = write!(out, "{}", r.numer());
        }
        Node::Num(Num::Rat(r)) => {
            let _ = write!(out, "{}/{}", r.numer(), r.denom());
        }
        Node::Num(Num::Float(x)) => out.push_str(&float_text(*x)),
        Node::Sym(s) => out.push_str(&s.name()),
        Node::Pi => out.push_str("pi"),
        Node::E => out.push('E'),
        Node::Special(s) => out.push_str(match s {
            Special::Nan => "nan",
            Special::Inf => "oo",
            Special::NegInf => "-oo",
            Special::Zoo => "zoo",
            Special::I => "I",
        }),
        Node::Add(_) => write_add(e, out),
        Node::Mul(args) => write_mul(e, args, out),
        Node::Pow(b, x) => write_pow(b, x, out),
        Node::Fun(f, a) => {
            out.push_str(Fun::name(*f));
            out.push('(');
            write(a, out);
            out.push(')');
        }
    }
}

fn write_tree(e: &Expr, out: &mut String) {
    let list = |name: &str, args: &[&Expr], out: &mut String| {
        out.push_str(name);
        out.push('(');
        for a in args {
            write_tree(a, out);
            out.push_str(", ");
        }
        out.push_str("evaluate=False)");
    };
    match e.node() {
        Node::Num(Num::Rat(r)) if !r.is_integer() => {
            let _ = write!(out, "Rational({}, {})", r.numer(), r.denom());
        }
        Node::Add(args) => list("Add", &args.iter().collect::<Vec<_>>(), out),
        Node::Mul(args) => list("Mul", &args.iter().collect::<Vec<_>>(), out),
        Node::Pow(b, x) => list("Pow", &[b, x], out),
        Node::Fun(f, a) => list(f.name(), &[a], out),
        _ => write(e, out),
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = String::new();
        if f.alternate() {
            write_tree(self, &mut s);
        } else {
            write(self, &mut s);
        }
        f.write_str(&s)
    }
}
