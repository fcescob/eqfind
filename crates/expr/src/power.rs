use crate::assume::Fact;
use crate::build::{mul_all, neg, overflow};
use crate::expr::{Expr, Fun, Node, Special};
use crate::float;
use crate::funcs::fun;
use crate::num::{Num, Rat, exact_root, tidy};

fn int_pow(r: Rat, k: i128) -> Option<Num> {
    if r.is_zero() && k < 0 {
        return None;
    }
    match i64::try_from(k).ok().and_then(|k| r.checked_powi(k)) {
        Some(v) => Some(Num::Rat(v)),
        None => tidy(float::powi(r.to_f64(), k)),
    }
}

fn perfect_power(n: i128) -> Option<(i128, u32)> {
    if n < 4 {
        return None;
    }
    let bits = 128 - n.leading_zeros();
    (2..=bits).rev().find_map(|e| exact_root(n, e).filter(|r| *r > 1).map(|r| (r, e)))
}

fn factors(mut n: i128) -> Vec<(i128, i128)> {
    let divides = |p: i128, n: i128| match u64::try_from(n) {
        Ok(n) => n.is_multiple_of(p as u64),
        Err(_) => n % p == 0,
    };
    let mut out = Vec::new();
    let mut p = 2i128;
    while p * p <= n && p <= 1 << 15 {
        let mut k = 0;
        while divides(p, n) {
            n /= p;
            k += 1;
        }
        if k > 0 {
            out.push((p, k));
        }
        p += if p == 2 { 1 } else { 2 };
    }
    if n > 1 {
        out.push((n, 1));
    }
    out
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

fn rat(p: i128, q: i128) -> Expr {
    Expr::rat(p, q)
}

fn raw_pow(b: Expr, e: Expr) -> Expr {
    Expr::raw(Node::Pow(b, e))
}

fn neg_one_pow(e: Rat) -> Expr {
    if e.denom() == 2 {
        return Expr::special(Special::I);
    }
    let (i, r) = (e.numer().div_euclid(e.denom()), e.numer().rem_euclid(e.denom()));
    if i == 0 {
        return raw_pow(Expr::int(-1), Expr::num(Num::Rat(e)));
    }
    let sign = if i % 2 == 0 { 1 } else { -1 };
    mul_all([Expr::int(sign), raw_pow(Expr::int(-1), rat(r, e.denom()))])
}

fn integer_root(n: i128, e: Rat) -> Option<Expr> {
    if n == -1 {
        let out = neg_one_pow(e);
        return (!matches!(out.node(), Node::Pow(_, x) if x.as_rat() == Some(e))).then_some(out);
    }
    if n == 0 {
        return Some(if e.is_positive() { Expr::zero() } else { Expr::special(Special::Zoo) });
    }
    if n == 1 {
        return Some(Expr::one());
    }
    if e == Rat::HALF && n < 0 {
        return Some(Expr::special(Special::I));
    }
    if e.is_negative() {
        let ne = Expr::num(Num::Rat(-e));
        return Some(if n < 0 { mul_all([pow(&Expr::int(-1), &Expr::num(Num::Rat(e))), pow(&rat(1, -n), &ne)]) } else { pow(&rat(1, n), &ne) });
    }
    let (p, q) = (e.numer(), e.denom());
    let positive = n.abs();
    let root = u32::try_from(q).ok()?;
    if let Some(x) = exact_root(positive, root) {
        let whole = int_pow(Rat::int(x), p)?;
        let result = Expr::num(whole);
        return Some(if n < 0 { mul_all([result, pow(&Expr::int(-1), &Expr::num(Num::Rat(e)))]) } else { result });
    }
    let dict = match perfect_power(positive) {
        Some((b, k)) => vec![(b, i128::from(k))],
        None => factors(positive),
    };
    let mut out_int = Rat::ONE;
    let mut out_rad = Expr::one();
    let mut sqr: Vec<(i128, i128)> = Vec::new();
    for (prime, exponent) in dict {
        let exponent = exponent.checked_mul(p)?;
        let (div_e, div_m) = (exponent.div_euclid(q), exponent.rem_euclid(q));
        if div_e > 0 {
            out_int = out_int.checked_mul(int_pow(Rat::int(prime), div_e)?.as_rat()?)?;
        }
        if div_m > 0 {
            let g = gcd(div_m, q);
            if g != 1 {
                out_rad = mul_all([out_rad, pow(&Expr::int(prime), &rat(div_m / g, q / g))]);
            } else {
                sqr.push((prime, div_m));
            }
        }
    }
    let mut sqr_gcd = 0;
    for (_, ex) in &sqr {
        sqr_gcd = gcd(sqr_gcd, *ex);
        if sqr_gcd == 1 {
            break;
        }
    }
    let mut sqr_int = 1i128;
    for (k, v) in &sqr {
        sqr_int = sqr_int.checked_mul(k.checked_pow(u32::try_from(v / sqr_gcd).ok()?)?)?;
    }
    if sqr_int == positive && out_int.is_one() && out_rad.is_one() {
        return None;
    }
    let tail = if sqr.is_empty() { Expr::one() } else { pow(&Expr::int(sqr_int), &rat(sqr_gcd, q)) };
    let mut result = mul_all([mul_all([Expr::num(Num::Rat(out_int)), out_rad]), tail]);
    if n < 0 {
        result = mul_all([result, pow(&Expr::int(-1), &Expr::num(Num::Rat(e)))]);
    }
    Some(result)
}

fn rational_root(b: Rat, e: Rat) -> Expr {
    let exp = Expr::num(Num::Rat(e));
    if e.is_negative() {
        let ne = Expr::num(Num::Rat(-e));
        return if b.is_negative() {
            mul_all([pow(&Expr::int(-1), &exp), pow(&rat(b.denom(), -b.numer()), &ne)])
        } else {
            pow(&rat(b.denom(), b.numer()), &ne)
        };
    }
    let (p, q) = (b.numer(), b.denom());
    let whole = e.numer().div_euclid(e.denom());
    let (fraction, scale) = if whole != 0 {
        let whole = whole + 1;
        (rat(whole * e.denom() - e.numer(), e.denom()), int_pow(Rat::int(q), -whole))
    } else {
        (rat(e.denom() - e.numer(), e.denom()), int_pow(Rat::int(q), -1))
    };
    let Some(scale) = scale else { return overflow() };
    let denominator = pow(&Expr::int(q), &fraction);
    if p != 1 { mul_all([mul_all([pow(&Expr::int(p), &exp), denominator]), Expr::num(scale)]) } else { mul_all([denominator, Expr::num(scale)]) }
}

fn number_power(b: Num, e: Num) -> Option<Expr> {
    match (b, e) {
        (Num::Rat(br), Num::Rat(er)) => {
            if er.is_integer() {
                return Some(match int_pow(br, er.numer()) {
                    Some(v) => Expr::num(v),
                    None if br.is_zero() => Expr::special(Special::Zoo),
                    None => overflow(),
                });
            }
            if br.is_integer() { integer_root(br.numer(), er) } else { Some(rational_root(br, er)) }
        }
        _ => {
            let (x, y) = (b.to_f64(), e.to_f64());
            if x == 0. {
                return Some(if y > 0. {
                    Expr::num(b)
                } else if y < 0. {
                    Expr::special(Special::Zoo)
                } else {
                    Expr::one()
                });
            }
            if let (Num::Float(_), Num::Rat(er)) = (b, e)
                && x < 0.
                && er.numer() == 1
                && er.denom() % 2 == 1
            {
                let magnitude = float::powf(-x, y)?;
                return Some(mul_all([raw_pow(Expr::int(-1), Expr::num(e)), Expr::float(magnitude)]));
            }
            let v = match e {
                Num::Rat(r) if r.is_integer() => float::powi(x, r.numer()),
                _ => match float::powf(x, y) {
                    Some(v) => v,
                    None => return Some(Expr::special(Special::I)),
                },
            };
            if v.is_nan() {
                return Some(Expr::special(Special::I));
            }
            Some(match Num::float(v) {
                Some(n) => Expr::num(n),
                None => overflow(),
            })
        }
    }
}

fn half(e: &Expr) -> bool {
    e.as_rat().is_some_and(|r| r.denom() == 2)
}

fn power_of_power(b: &Expr, e: &Expr, other: &Expr) -> Option<Expr> {
    let yes = |v: &Expr, f: Fact| v.ask(f) == Some(true);
    let mut b = b.clone();
    let mut sign: Option<i128> = None;
    if yes(other, Fact::Integer) {
        sign = Some(1);
    } else if let Some(real) = e.ask(Fact::ExtendedReal) {
        if !real {
            return None;
        }
        if e.as_rat() == Some(Rat::NEG_ONE) {
            if half(other) {
                match b.ask(Fact::Negative) {
                    Some(true) => {
                        let inner = pow(&neg(&b), &mul_all([e.clone(), other.clone()]));
                        return Some(mul_all([pow(&Expr::int(-1), other), inner]));
                    }
                    Some(false) => return Some(pow(&b, &neg(other))),
                    None => {}
                }
            }
        } else if yes(e, Fact::Even) && yes(&b, Fact::ExtendedReal) {
            b = fun(Fun::Abs, &b);
        }
        let small = match e.as_num() {
            Some(n) => n.to_f64().abs() < 1.,
            None => e.numeric().is_some_and(|v| v.abs() < 1.),
        };
        if small || yes(&b, Fact::ExtendedNonnegative) {
            sign = Some(1);
        } else if half(other)
            && yes(&b, Fact::ExtendedNegative)
            && let (Some(en), Some(or)) = (e.as_num(), other.as_rat())
        {
            let k = (0.5 - en.to_f64() / 2.).floor() as i128;
            sign = Some(if (or.numer() * k) % 2 == 0 { 1 } else { -1 });
        }
    }
    let sign = sign?;
    let result = pow(&b, &mul_all([e.clone(), other.clone()]));
    Some(if sign == 1 { result } else { mul_all([Expr::int(-1), result]) })
}

pub(crate) fn expand_power_base(args: &[Expr], e: &Expr) -> Expr {
    let mut other: Vec<Expr> = Vec::new();
    let mut nonneg: Vec<Expr> = Vec::new();
    let mut negative: Vec<Expr> = Vec::new();
    let mut unknown: Vec<Expr> = Vec::new();
    for x in args {
        if x.ask(Fact::ExtendedReal) == Some(false) {
            other.push(x.clone());
            continue;
        }
        let sorted = match x.polar() {
            Some(true) => Some(true),
            Some(false) => None,
            None => x.ask(Fact::ExtendedNonnegative),
        };
        match sorted {
            Some(true) => nonneg.push(x.clone()),
            Some(false) => negative.push(x.clone()),
            None => unknown.push(x.clone()),
        }
    }
    other.extend(unknown);
    if negative.len() > 1 {
        let mut o = Expr::one();
        if other.is_empty() && negative[0].is_num() {
            o = negative.remove(0);
        }
        if negative.len() % 2 == 1 {
            o = neg(&o);
        }
        nonneg.extend(negative.iter().map(neg));
        if !o.is_one() {
            other.push(o);
        }
    } else if !negative.is_empty() && !other.is_empty() {
        if negative[0].is_num() && negative[0].as_rat() != Some(Rat::NEG_ONE) {
            other.push(Expr::int(-1));
            nonneg.push(neg(&negative[0]));
        } else {
            other.extend(negative);
        }
    } else {
        other.extend(negative);
    }
    let mut rv = Expr::one();
    if !nonneg.is_empty() {
        let mut held: Vec<Expr> = Vec::with_capacity(nonneg.len());
        if e.as_rat().is_some() {
            let mut numeric: Vec<Expr> = Vec::new();
            for x in nonneg {
                match x.node() {
                    Node::Pow(b, x_exp) if x_exp.as_rat().is_some() && !b.has_symbols() => numeric.push(pow(&pow(b, x_exp), e)),
                    _ => held.push(x),
                }
            }
            rv = mul_all(numeric);
        } else {
            held = nonneg;
        }
        rv = mul_all([rv, mul_all(held.into_iter().map(|x| raw_pow(x, e.clone())))]);
    }
    if !other.is_empty() {
        rv = mul_all([rv, raw_pow(mul_all(other), e.clone())]);
    }
    rv
}

fn eval_power(base: &Expr, exp: &Expr) -> Option<Expr> {
    match base.node() {
        Node::Num(b) => match exp.node() {
            Node::Num(e) => number_power(*b, *e),
            _ if b.is_zero() => {
                if exp.ask(Fact::ExtendedPositive) == Some(true) {
                    Some(base.clone())
                } else if exp.ask(Fact::ExtendedNegative) == Some(true) {
                    Some(Expr::special(Special::Zoo))
                } else if b.is_float() {
                    None
                } else if exp.ask(Fact::Zero) == Some(true) {
                    Some(Expr::one())
                } else if let Node::Mul(args) = exp.node()
                    && let Some(c) = args[0].as_num()
                {
                    if c.is_negative() {
                        Some(Expr::special(Special::Zoo))
                    } else {
                        let rest = if args.len() == 2 { args[1].clone() } else { Expr::raw(Node::Mul(args[1..].into())) };
                        Some(pow(base, &rest))
                    }
                } else {
                    None
                }
            }
            _ => None,
        },
        Node::E => Some(fun(Fun::Exp, exp)),
        Node::Mul(args) => {
            if exp.as_rat().is_some_and(Rat::is_integer) {
                let powers = mul_all(args.iter().map(|a| raw_pow(a.clone(), exp.clone())));
                return Some(mul_all([powers, raw_pow(Expr::one(), exp.clone())]));
            }
            if exp.is_num() { Some(expand_power_base(args, exp)) } else { None }
        }
        Node::Pow(b, e) => power_of_power(b, e, exp),
        Node::Fun(Fun::Exp, a) => power_of_power(&Expr::e(), a, exp),
        Node::Fun(Fun::Abs, a) => {
            if a.ask(Fact::ExtendedReal) == Some(true) && exp.ask(Fact::Integer) == Some(true) {
                if exp.ask(Fact::Even) == Some(true) {
                    return Some(pow(a, exp));
                }
                if let Some(n) = exp.as_rat().filter(|r| r.is_integer() && *r != Rat::NEG_ONE) {
                    return Some(mul_all([pow(a, &Expr::int(n.numer() - 1)), base.clone()]));
                }
            }
            None
        }
        Node::Fun(Fun::Sign, a) => {
            let even = exp.ask(Fact::Integer) == Some(true) && exp.ask(Fact::Even) == Some(true);
            (a.ask(Fact::Zero) == Some(false) && even).then(Expr::one)
        }
        _ => None,
    }
}

fn numeric_minus(base: &Expr) -> bool {
    match base.node() {
        Node::Num(n) => n.is_negative(),
        Node::Mul(args) => !base.has_symbols() && args[0].as_num().is_some_and(Num::is_negative),
        _ => false,
    }
}

pub fn pow(base: &Expr, exp: &Expr) -> Expr {
    if base.has_special() || exp.has_special() {
        return Expr::nan();
    }
    let mut base = base.clone();
    if let Node::Num(Num::Rat(r)) = exp.node() {
        if r.is_zero() {
            return Expr::one();
        }
        if r.is_one() {
            return base;
        }
        if *r == Rat::NEG_ONE && base.is_zero() {
            return Expr::special(Special::Zoo);
        }
        if r.is_integer() && numeric_minus(&base) {
            if r.numer() % 2 == 0 {
                base = neg(&base);
            } else {
                return neg(&pow(&neg(&base), exp));
            }
        }
    }
    if base.is_one() {
        return Expr::one();
    }
    if let Node::Mul(args) = exp.node()
        && !matches!(base.node(), Node::E)
    {
        let is_log =
            |a: &Expr| matches!(a.node(), Node::Pow(l, m) if m.as_rat() == Some(Rat::NEG_ONE) && matches!(l.node(), Node::Fun(Fun::Log, u) if *u == base));
        let below = args.iter().filter(|a| matches!(a.node(), Node::Pow(_, m) if m.as_num().is_some_and(Num::is_negative))).count();
        if below == 1 && args.iter().any(is_log) {
            return fun(Fun::Exp, &mul_all(args.iter().filter(|a| !is_log(a)).cloned()));
        }
    } else if let Node::Pow(l, m) = exp.node()
        && m.as_rat() == Some(Rat::NEG_ONE)
        && matches!(l.node(), Node::Fun(Fun::Log, u) if *u == base)
    {
        return Expr::e();
    }
    match eval_power(&base, exp) {
        Some(value) => value,
        None => raw_pow(base, exp.clone()),
    }
}

impl Expr {
    pub fn pow(&self, e: &Expr) -> Expr {
        pow(self, e)
    }

    pub fn powi(&self, n: i64) -> Expr {
        pow(self, &Expr::int(i128::from(n)))
    }

    pub fn powr(&self, p: i128, q: i128) -> Expr {
        pow(self, &Expr::rat(p, q))
    }

    pub fn sqrt(&self) -> Expr {
        self.powr(1, 2)
    }

    pub fn cbrt(&self) -> Expr {
        self.powr(1, 3)
    }

    pub fn recip(&self) -> Expr {
        self.powi(-1)
    }
}
