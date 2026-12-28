use std::ops::{Add, Div, Mul, Neg, Sub};

use rustc_hash::FxHashMap;

use crate::assume::Fact;
use crate::expr::{Expr, Fun, Node, Special, sympy_cmp};
use crate::num::{Num, Rat, tidy};
use crate::power::pow;

pub(crate) fn overflow() -> Expr {
    Expr::special(Special::Nan)
}

fn special_of(seq: &[Expr], product: bool) -> Option<Special> {
    let mut seen: Option<Special> = None;
    let mut zero = false;
    for t in seq {
        match t.node() {
            Node::Special(s) => {
                seen = Some(match seen {
                    None => *s,
                    Some(old) if old == *s => old,
                    Some(_) => Special::Nan,
                })
            }
            _ if t.has_special() => seen = Some(Special::Nan),
            _ => zero |= t.is_zero(),
        }
    }
    seen.map(|s| if product && zero { Special::Nan } else { s })
}

fn split_coeff(t: &Expr) -> (Num, Expr) {
    match t.node() {
        Node::Mul(args) => match args[0].node() {
            Node::Num(c) if args.len() == 2 => (*c, args[1].clone()),
            Node::Num(c) => (*c, Expr::raw(Node::Mul(args[1..].into()))),
            _ => (Num::ONE, t.clone()),
        },
        _ => (Num::ONE, t.clone()),
    }
}

struct Terms {
    keys: Vec<Expr>,
    values: Vec<Num>,
    index: Option<FxHashMap<Expr, usize>>,
}

impl Terms {
    fn find(&mut self, key: &Expr) -> Option<usize> {
        if self.keys.len() > 12 {
            let keys = &self.keys;
            let index = self.index.get_or_insert_with(|| keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect());
            return index.get(key).copied();
        }
        self.keys.iter().position(|k| k == key)
    }

    fn push(&mut self, key: Expr, value: Num) {
        if let Some(index) = &mut self.index {
            index.insert(key.clone(), self.keys.len());
        }
        self.keys.push(key);
        self.values.push(value);
    }
}

pub fn add_all<I: IntoIterator<Item = Expr>>(terms: I) -> Expr {
    let mut seq: Vec<Expr> = terms.into_iter().filter(|t| !matches!(t.node(), Node::Num(Num::Rat(r)) if r.is_zero())).collect();
    match seq.len() {
        0 => return Expr::zero(),
        1 => return seq.pop().unwrap(),
        _ => {}
    }
    if let Some(s) = special_of(&seq, false) {
        return Expr::special(s);
    }
    if seq.len() == 2 {
        if seq[1].as_rat().is_some() {
            seq.swap(0, 1);
        }
        if seq[0].as_rat().is_some() && seq[1].is_mul() {
            return Expr::raw(Node::Add(seq.into()));
        }
    }
    let mut coeff = Num::ZERO;
    let mut terms = Terms { keys: Vec::with_capacity(seq.len()), values: Vec::with_capacity(seq.len()), index: None };
    let mut i = 0;
    while i < seq.len() {
        let o = seq[i].clone();
        i += 1;
        let (c, s) = match o.node() {
            Node::Num(n) => {
                match coeff.checked_add(*n) {
                    Some(v) => coeff = v,
                    None => return overflow(),
                }
                continue;
            }
            Node::Add(args) => {
                seq.extend(args.iter().cloned());
                continue;
            }
            Node::Mul(_) => split_coeff(&o),
            Node::Pow(b, e) if b.is_num() && e.as_rat().is_some_and(|r| r.is_integer() || r.is_negative()) => {
                let value = pow(b, e);
                if value.has_special() {
                    return value;
                }
                if value == o {
                    (Num::ONE, o)
                } else {
                    seq.push(value);
                    continue;
                }
            }
            _ => (Num::ONE, o),
        };
        match terms.find(&s) {
            Some(at) => match terms.values[at].checked_add(c) {
                Some(v) => terms.values[at] = v,
                None => return overflow(),
            },
            None => terms.push(s, c),
        }
    }
    let mut out: Vec<Expr> = Vec::with_capacity(terms.keys.len() + 1);
    for (s, c) in terms.keys.into_iter().zip(terms.values) {
        if c.is_zero() {
            continue;
        }
        if c.is_one() {
            out.push(s);
            continue;
        }
        out.push(match s.node() {
            Node::Mul(args) => {
                let mut with = Vec::with_capacity(args.len() + 1);
                with.push(Expr::num(c));
                with.extend_from_slice(args);
                Expr::raw(Node::Mul(with.into()))
            }
            Node::Add(_) => Expr::raw(Node::Mul([Expr::num(c), s].into())),
            _ => mul_all([Expr::num(c), s]),
        });
    }
    if out.iter().any(Expr::has_special) {
        return Expr::nan();
    }
    out.sort_by(sympy_cmp);
    if !matches!(coeff, Num::Rat(r) if r.is_zero()) {
        out.insert(0, Expr::num(coeff));
    }
    match out.len() {
        0 => Expr::zero(),
        1 => out.pop().unwrap(),
        _ => Expr::raw(Node::Add(out.into())),
    }
}

pub fn neg(a: &Expr) -> Expr {
    match a.node() {
        Node::Num(n) => Expr::num(-*n),
        Node::Special(s) => Expr::special(match s {
            Special::Inf => Special::NegInf,
            Special::NegInf => Special::Inf,
            other => *other,
        }),
        Node::Add(_) => mul_all([Expr::int(-1), a.clone()]),
        Node::Mul(args) => {
            let (c, rest): (Num, Vec<Expr>) = match args[0].node() {
                Node::Num(Num::Rat(r)) => (Num::Rat(-*r), args[1..].to_vec()),
                Node::Num(Num::Float(x)) if *x < 0. => {
                    let mut rest = args.to_vec();
                    rest[0] = Expr::float(-*x);
                    (Num::ONE, rest)
                }
                _ => (Num::NEG_ONE, args.to_vec()),
            };
            let mut rest = rest;
            if !c.is_one() {
                match rest[0].node() {
                    Node::Num(n) => {
                        rest[0] = match n.checked_mul(c) {
                            Some(v) => Expr::num(v),
                            None => return overflow(),
                        }
                    }
                    _ => rest.insert(0, Expr::num(c)),
                }
            }
            if rest.len() == 1 { rest.pop().unwrap() } else { Expr::raw(Node::Mul(rest.into())) }
        }
        _ => Expr::raw(Node::Mul([Expr::int(-1), a.clone()].into())),
    }
}

pub(crate) fn keep_coeff(coeff: Num, factors: &Expr) -> Expr {
    if factors.is_one() {
        return Expr::num(coeff);
    }
    if coeff.is_one() {
        return factors.clone();
    }
    if matches!(coeff, Num::Rat(r) if r == Rat::NEG_ONE) {
        return neg(factors);
    }
    match factors.node() {
        Node::Add(_) => Expr::raw(Node::Mul([Expr::num(coeff), factors.clone()].into())),
        Node::Mul(args) => {
            let mut margs = args.to_vec();
            match margs[0].node() {
                Node::Num(n) => match n.checked_mul(coeff) {
                    Some(v) if v.is_one() => {
                        margs.remove(0);
                    }
                    Some(v) => margs[0] = Expr::num(v),
                    None => return overflow(),
                },
                _ => margs.insert(0, Expr::num(coeff)),
            }
            if margs.len() == 1 { margs.pop().unwrap() } else { Expr::raw(Node::Mul(margs.into())) }
        }
        Node::Num(_) => mul_all([Expr::num(coeff), factors.clone()]),
        _ => {
            let m = mul_all([Expr::num(coeff), factors.clone()]);
            if m.is_num() { Expr::raw(Node::Mul([Expr::num(coeff), factors.clone()].into())) } else { m }
        }
    }
}

pub(crate) fn split_power(o: &Expr) -> (Expr, Expr) {
    match o.node() {
        Node::Pow(b, e) => match b.as_rat() {
            Some(r) if r.numer() == 1 && r.denom() != 1 => (Expr::int(r.denom()), neg(e)),
            _ => (b.clone(), e.clone()),
        },
        Node::Fun(Fun::Exp, a) => (Expr::e(), a.clone()),
        _ => (o.clone(), Expr::one()),
    }
}

type Exponents = Vec<(Expr, Num, bool)>;

fn gather(powers: Vec<(Expr, Expr)>) -> Result<Vec<(Expr, Expr)>, Expr> {
    if powers.len() == 1 {
        let (_, e) = &powers[0];
        if !matches!(e.node(), Node::Mul(args) if args.len() == 2 && args[0].is_num() && args[1].is_add()) {
            return Ok(powers);
        }
    }
    let mut groups: Vec<(Expr, Exponents)> = Vec::with_capacity(powers.len());
    for (b, e) in powers {
        let (c, t) = match e.node() {
            Node::Num(n) => (*n, Expr::one()),
            _ => split_coeff(&e),
        };
        let at = match groups.iter().position(|(base, _)| *base == b) {
            Some(at) => at,
            None => {
                groups.push((b, Vec::with_capacity(1)));
                groups.len() - 1
            }
        };
        let terms = &mut groups[at].1;
        match terms.iter_mut().find(|(term, ..)| *term == t) {
            Some((_, total, merged)) => {
                let first = if *merged { *total } else { Num::ZERO.checked_add(*total).ok_or_else(overflow)? };
                *total = first.checked_add(c).ok_or_else(overflow)?;
                *merged = true;
            }
            None => terms.push((t, c, false)),
        }
    }
    let mut out = Vec::with_capacity(groups.len());
    for (b, terms) in groups {
        for (t, c, _) in terms {
            let e = if t.is_one() {
                Expr::num(c)
            } else if c.is_one() {
                t
            } else {
                mul_all([Expr::num(c), t])
            };
            out.push((b.clone(), e));
        }
    }
    Ok(out)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

fn base_gcd(a: Num, b: Num) -> Option<Num> {
    match (a, b) {
        (Num::Rat(x), Num::Rat(y)) => {
            let bottom = x.denom().checked_mul(y.denom() / gcd(x.denom(), y.denom()))?;
            Some(Num::Rat(Rat::new(gcd(x.numer(), y.numer()), bottom)?))
        }
        _ => Some(Num::Float(1.)),
    }
}

fn num_div(a: Num, b: Num) -> Option<Num> {
    match (a, b) {
        (Num::Rat(x), Num::Rat(y)) => x.checked_div(y).map(Num::Rat),
        _ => Num::float(a.to_f64() / b.to_f64()),
    }
}

fn scale(coeff: &mut Num, base: Num, exponent: Rat) -> Result<(), Expr> {
    let value = pow(&Expr::num(base), &Expr::num(Num::Rat(exponent)));
    match value.node() {
        Node::Num(v) => {
            *coeff = coeff.checked_mul(*v).ok_or_else(overflow)?;
            Ok(())
        }
        _ => Err(if value.has_special() { value } else { overflow() }),
    }
}

fn proper(coeff: &mut Num, base: Num, e: Rat) -> Result<Rat, Expr> {
    if e.numer() > e.denom() {
        scale(coeff, base, Rat::int(e.numer().div_euclid(e.denom())))?;
        return Ok(Rat::new(e.numer().rem_euclid(e.denom()), e.denom()).unwrap());
    }
    Ok(e)
}

fn radicals(coeff: &mut Num, pnum_rat: Vec<(Num, Vec<Rat>)>, neg1e: Rat, c_part: &mut Vec<Expr>) -> Result<(), Expr> {
    let mut comb: Vec<(Rat, Num)> = Vec::new();
    for (b, list) in pnum_rat {
        let mut total = Rat::ZERO;
        for e in list {
            total = total.checked_add(e).ok_or_else(overflow)?;
        }
        match comb.iter_mut().find(|(e, _)| *e == total) {
            Some((_, base)) => *base = base.checked_mul(b).ok_or_else(overflow)?,
            None => comb.push((total, b)),
        }
    }
    let mut num_rat: Vec<(Num, Rat)> = Vec::new();
    for (e, b) in comb {
        if e.denom() == 1 {
            scale(coeff, b, e)?;
            continue;
        }
        let e = proper(coeff, b, e)?;
        num_rat.push((b, e));
    }
    let mut pnew: Vec<(Rat, Num)> = Vec::new();
    let mut i = 0;
    while i < num_rat.len() {
        let (mut bi, ei) = num_rat[i];
        if bi.is_one() {
            i += 1;
            continue;
        }
        let mut grow: Vec<(Num, Rat)> = Vec::new();
        for later in num_rat.iter_mut().skip(i + 1) {
            let (bj, ej) = *later;
            let g = base_gcd(bi, bj).ok_or_else(overflow)?;
            if !g.is_one() {
                let e = ei.checked_add(ej).ok_or_else(overflow)?;
                if e.denom() == 1 {
                    scale(coeff, g, e)?;
                } else {
                    let e = proper(coeff, g, e)?;
                    grow.push((g, e));
                }
                *later = (num_div(bj, g).ok_or_else(overflow)?, ej);
                bi = num_div(bi, g).ok_or_else(overflow)?;
                if bi.is_one() {
                    break;
                }
            }
        }
        if !bi.is_one() {
            let obj = pow(&Expr::num(bi), &Expr::num(Num::Rat(ei)));
            if obj.has_special() {
                return Err(obj);
            }
            for part in obj.mul_args() {
                match part.node() {
                    Node::Num(n) => *coeff = coeff.checked_mul(*n).ok_or_else(overflow)?,
                    Node::Pow(pb, pe) => {
                        let (Some(base), Some(e)) = (pb.as_num(), pe.as_rat()) else { return Err(overflow()) };
                        match pnew.iter_mut().find(|(x, _)| *x == e) {
                            Some((_, total)) => *total = total.checked_mul(base).ok_or_else(overflow)?,
                            None => pnew.push((e, base)),
                        }
                    }
                    _ => return Err(overflow()),
                }
            }
        }
        num_rat.extend(grow);
        i += 1;
    }
    if !neg1e.is_zero() {
        let (n, p, q) = (neg1e.numer().div_euclid(neg1e.denom()), neg1e.numer().rem_euclid(neg1e.denom()), neg1e.denom());
        if n % 2 != 0 {
            *coeff = -*coeff;
        }
        if q == 2 {
            return Err(Expr::special(Special::I));
        } else if p != 0 {
            let rest = Rat::new(p, q).unwrap();
            match pnew.iter_mut().find(|(e, b)| *e == rest && b.is_positive()) {
                Some((_, b)) => *b = -*b,
                None => c_part.push(Expr::raw(Node::Pow(Expr::int(-1), Expr::num(Num::Rat(rest))))),
            }
        }
    }
    for (e, b) in pnew {
        let p = pow(&Expr::num(b), &Expr::num(Num::Rat(e)));
        if p.has_special() {
            return Err(p);
        }
        c_part.push(p);
    }
    Ok(())
}

fn mul_flatten(mut seq: Vec<Expr>) -> Result<Vec<Expr>, Expr> {
    if seq.len() == 2 {
        if seq[1].as_rat().is_some() {
            seq.swap(0, 1);
        }
        if let Some(a) = seq[0].as_rat()
            && !a.is_zero()
        {
            let (r, b) = split_coeff(&seq[1]);
            if let Node::Add(terms) = b.node() {
                if !r.is_one() {
                    let ar = Num::Rat(a).checked_mul(r).ok_or_else(overflow)?;
                    return Ok(vec![if ar.is_one() { b } else { Expr::raw(Node::Mul([Expr::num(ar), b].into())) }]);
                }
                return Ok(vec![add_all(terms.iter().map(|t| keep_coeff(Num::Rat(a), t)))]);
            }
        }
    }
    let mut coeff = Num::ONE;
    let mut c_powers: Vec<(Expr, Expr)> = Vec::with_capacity(seq.len());
    let mut num_exp: Vec<(Expr, Expr)> = Vec::new();
    let mut neg1e = Rat::ZERO;
    let mut pnum_rat: Vec<(Num, Vec<Rat>)> = Vec::new();
    let mut i = 0;
    while i < seq.len() {
        let o = seq[i].clone();
        i += 1;
        match o.node() {
            Node::Mul(args) => seq.extend(args.iter().cloned()),
            Node::Num(n) => coeff = coeff.checked_mul(*n).ok_or_else(overflow)?,
            Node::Pow(..) => {
                let (b, e) = split_power(&o);
                if let Some(bn) = b.as_num() {
                    if let Some(er) = e.as_rat() {
                        if er.is_integer() {
                            match pow(&b, &e).node() {
                                Node::Num(v) => coeff = coeff.checked_mul(*v).ok_or_else(overflow)?,
                                _ => return Err(Expr::special(Special::Zoo)),
                            }
                            continue;
                        }
                        if er.is_negative() {
                            let value = pow(&b, &e);
                            if value.has_special() {
                                return Err(value);
                            }
                            if value == o {
                                c_powers.push((b, e));
                            } else {
                                seq.push(value);
                            }
                            continue;
                        }
                        let mut base = bn;
                        if base.is_negative() {
                            neg1e = neg1e.checked_add(er).ok_or_else(overflow)?;
                            base = -base;
                        }
                        if !base.is_one() {
                            match pnum_rat.iter_mut().find(|(k, _)| *k == base) {
                                Some((_, list)) => list.push(er),
                                None => pnum_rat.push((base, vec![er])),
                            }
                        }
                        continue;
                    } else if bn.is_positive() || e.ask(Fact::Integer) == Some(true) {
                        num_exp.push((b, e));
                        continue;
                    }
                }
                c_powers.push((b, e));
            }
            Node::Fun(Fun::Exp, a) => c_powers.push((Expr::e(), a.clone())),
            _ => c_powers.push((o, Expr::one())),
        }
    }
    let mut c_powers = gather(c_powers)?;
    let num_exp = if num_exp.is_empty() { num_exp } else { gather(num_exp)? };

    let mut c_part: Vec<Expr> = Vec::with_capacity(c_powers.len() + 1);
    for _ in 0..2 {
        let mut next: Vec<(Expr, Expr)> = Vec::with_capacity(c_powers.len());
        let mut changed = false;
        for (b, e) in c_powers.iter() {
            let (mut b, mut e) = (b.clone(), e.clone());
            let zero = match e.node() {
                Node::Num(n) => n.is_zero(),
                _ => e.ask(Fact::Zero) == Some(true),
            };
            if zero {
                continue;
            }
            let p = if e.is_one() {
                if let Some(n) = b.as_num() {
                    coeff = coeff.checked_mul(n).ok_or_else(overflow)?;
                    continue;
                }
                b.clone()
            } else {
                let p = pow(&b, &e);
                if p.has_special() {
                    return Err(p);
                }
                if p.is_pow() && !b.is_pow() {
                    let (nb, ne) = split_power(&p);
                    if nb != b {
                        changed = true;
                    }
                    (b, e) = (nb, ne);
                }
                p
            };
            c_part.push(p);
            next.push((b, e));
        }
        let distinct = || {
            let mut bases: Vec<&Expr> = Vec::with_capacity(next.len());
            for (b, _) in &next {
                if !bases.contains(&b) {
                    bases.push(b);
                }
            }
            bases.len()
        };
        if changed && distinct() != next.len() {
            c_part.clear();
            c_powers = gather(next)?;
        } else {
            break;
        }
    }

    if !num_exp.is_empty() {
        let mut by_exp: Vec<(Expr, Num)> = Vec::new();
        for (b, e) in num_exp {
            let bn = b.as_num().unwrap();
            match by_exp.iter_mut().find(|(x, _)| *x == e) {
                Some((_, total)) => *total = total.checked_mul(bn).ok_or_else(overflow)?,
                None => by_exp.push((e, bn)),
            }
        }
        for (e, b) in by_exp {
            if !e.is_zero() {
                c_part.push(pow(&Expr::num(b), &e));
            }
        }
    }
    if !pnum_rat.is_empty() || !neg1e.is_zero() {
        radicals(&mut coeff, pnum_rat, neg1e, &mut c_part)?;
    }

    if coeff.is_zero() {
        return Ok(vec![if c_part.is_empty() { Expr::num(coeff) } else { Expr::zero() }]);
    }
    if c_part.iter().any(Expr::is_num) {
        let mut kept = Vec::with_capacity(c_part.len());
        for p in c_part {
            match p.as_num() {
                Some(n) => coeff = coeff.checked_mul(n).ok_or_else(overflow)?,
                None => kept.push(p),
            }
        }
        c_part = kept;
        if coeff.is_zero() {
            return Ok(vec![Expr::zero()]);
        }
    }
    c_part.sort_by(sympy_cmp);
    if !coeff.is_one() {
        if c_part.len() == 1
            && let Node::Add(terms) = c_part[0].node()
        {
            let c = Expr::num(coeff);
            return Ok(vec![add_all(terms.iter().map(|f| mul_all([c.clone(), f.clone()])))]);
        }
        c_part.insert(0, Expr::num(coeff));
    }
    Ok(c_part)
}

pub fn mul_all<I: IntoIterator<Item = Expr>>(factors: I) -> Expr {
    let mut seq: Vec<Expr> = factors.into_iter().filter(|f| !f.is_one()).collect();
    match seq.len() {
        0 => return Expr::one(),
        1 => return seq.pop().unwrap(),
        _ => {}
    }
    if let Some(s) = special_of(&seq, true) {
        return Expr::special(s);
    }
    match mul_flatten(seq) {
        Err(special) => special,
        Ok(mut parts) => match parts.len() {
            0 => Expr::one(),
            1 => parts.pop().unwrap(),
            _ => Expr::raw(Node::Mul(parts.into())),
        },
    }
}

pub fn sub(a: &Expr, b: &Expr) -> Expr {
    add_all([a.clone(), neg(b)])
}

pub fn div(a: &Expr, b: &Expr) -> Expr {
    if let (Some(x), Some(y)) = (a.as_num(), b.as_num())
        && !y.is_zero()
    {
        match (x, y) {
            (Num::Float(x), _) => return tidy(x / y.to_f64()).map_or_else(overflow, Expr::num),
            (Num::Rat(_), Num::Float(y)) => return x.checked_mul(Num::Float(1. / y)).map_or_else(overflow, Expr::num),
            _ => {}
        }
    }
    let denominator = pow(b, &Expr::int(-1));
    if a.is_one() { denominator } else { mul_all([a.clone(), denominator]) }
}

impl Expr {
    pub fn scaled(&self, c: Num) -> Expr {
        mul_all([Expr::num(c), self.clone()])
    }

    pub fn sum<I: IntoIterator<Item = Expr>>(terms: I) -> Expr {
        add_all(terms)
    }

    pub fn product<I: IntoIterator<Item = Expr>>(factors: I) -> Expr {
        mul_all(factors)
    }
}

macro_rules! binary {
    ($trait:ident, $method:ident, |$a:ident, $b:ident| $body:expr) => {
        impl $trait<&Expr> for &Expr {
            type Output = Expr;
            fn $method(self, rhs: &Expr) -> Expr {
                let ($a, $b) = (self, rhs);
                $body
            }
        }
        impl $trait<Expr> for Expr {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                (&self).$method(&rhs)
            }
        }
        impl $trait<&Expr> for Expr {
            type Output = Expr;
            fn $method(self, rhs: &Expr) -> Expr {
                (&self).$method(rhs)
            }
        }
        impl $trait<Expr> for &Expr {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                self.$method(&rhs)
            }
        }
        impl $trait<i64> for &Expr {
            type Output = Expr;
            fn $method(self, rhs: i64) -> Expr {
                self.$method(&Expr::int(i128::from(rhs)))
            }
        }
        impl $trait<i64> for Expr {
            type Output = Expr;
            fn $method(self, rhs: i64) -> Expr {
                (&self).$method(&Expr::int(i128::from(rhs)))
            }
        }
        impl $trait<&Expr> for i64 {
            type Output = Expr;
            fn $method(self, rhs: &Expr) -> Expr {
                (&Expr::int(i128::from(self))).$method(rhs)
            }
        }
        impl $trait<Expr> for i64 {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                (&Expr::int(i128::from(self))).$method(&rhs)
            }
        }
    };
}

binary!(Add, add, |a, b| add_all([a.clone(), b.clone()]));
binary!(Sub, sub, |a, b| sub(a, b));
binary!(Mul, mul, |a, b| mul_all([a.clone(), b.clone()]));
binary!(Div, div, |a, b| div(a, b));

impl Neg for &Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        neg(self)
    }
}

impl Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        neg(&self)
    }
}
