use rustc_hash::FxHashMap;

use crate::assume::Fact;
use crate::build::{add_all, div, mul_all, neg, sub};
use crate::expr::{Expr, Fun, Node, Special};
use crate::num::{Num, Rat, tidy};
use crate::power::pow;

fn half_pi() -> Expr {
    mul_all([Expr::half(), Expr::pi()])
}

fn times_pi(r: Rat) -> Expr {
    mul_all([Expr::num(Num::Rat(r)), Expr::pi()])
}

fn sqrt(e: &Expr) -> Expr {
    pow(e, &Expr::half())
}

fn square(e: &Expr) -> Expr {
    pow(e, &Expr::int(2))
}

fn one_plus(e: &Expr) -> Expr {
    add_all([Expr::one(), e.clone()])
}

fn one_minus(e: &Expr) -> Expr {
    sub(&Expr::one(), e)
}

fn comparable(e: &Expr) -> bool {
    e.ask(Fact::ExtendedReal) != Some(false) && e.numeric().is_some() || e.is_zero()
}

fn pi_coeff(arg: &Expr) -> Option<Expr> {
    match arg.node() {
        Node::Pi => Some(Expr::one()),
        Node::Num(n) if n.is_zero() => Some(Expr::zero()),
        Node::Mul(args) => {
            let at = args.iter().position(|a| matches!(a.node(), Node::Pi))?;
            let cx = mul_all(args.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, a)| a.clone()));
            let (mut c, x) = match cx.node() {
                Node::Num(n) => (*n, Expr::one()),
                Node::Mul(rest) if rest[0].is_num() => {
                    let tail = if rest.len() == 2 { rest[1].clone() } else { Expr::raw(Node::Mul(rest[1..].into())) };
                    (rest[0].as_num().unwrap(), tail)
                }
                _ => (Num::ONE, cx.clone()),
            };
            let mut cx = cx;
            if let Num::Float(v) = c {
                let f = v.abs() % 1.;
                let exact = if f != 0. {
                    let p = -f.log2().round();
                    let m = 2f64.powf(p);
                    let cm = v * m;
                    (cm.trunc() == cm && m.is_finite()).then(|| Rat::new(cm as i128, m as i128)).flatten()
                } else {
                    Some(Rat::int(v as i128))
                };
                if let Some(r) = exact {
                    c = Num::Rat(r);
                    cx = mul_all([Expr::num(c), x.clone()]);
                }
            }
            if x.ask(Fact::Integer) == Some(true) {
                let c2 = match c {
                    Num::Rat(r) => {
                        let two = Rat::int(2);
                        let k = r.checked_div(two)?.floor();
                        Num::Rat(r.checked_sub(Rat::int(2 * k))?)
                    }
                    Num::Float(v) => Num::Float(v.rem_euclid(2.)),
                };
                if c2.is_one() {
                    return Some(x);
                }
                if c2.is_zero() {
                    return Some(if x.ask(Fact::Even).is_some() { Expr::zero() } else { Expr::int(2) });
                }
                return Some(mul_all([Expr::num(c2), x]));
            }
            Some(cx)
        }
        _ => (arg.ask(Fact::Zero) == Some(true)).then(Expr::zero),
    }
}

fn peel_pi(args: &[Expr]) -> Option<(Expr, Rat)> {
    let mut coefficient = Rat::ZERO;
    let mut rest: Vec<Expr> = Vec::with_capacity(args.len());
    for a in args {
        let k = match a.node() {
            Node::Pi => Some(Rat::ONE),
            Node::Mul(m) if m.len() == 2 && matches!(m[1].node(), Node::Pi) => m[0].as_rat(),
            _ => None,
        };
        match k {
            Some(k) => coefficient = coefficient.checked_add(k)?,
            None => rest.push(a.clone()),
        }
    }
    if coefficient.is_zero() {
        return None;
    }
    let steps = coefficient.checked_mul(Rat::int(2))?.floor();
    let m2 = Rat::new(steps, 2)?;
    if m2.is_zero() {
        return None;
    }
    let m1 = coefficient.checked_sub(m2)?;
    rest.push(times_pi(m1));
    Some((add_all(rest), m2))
}

fn is_fun(e: &Expr, f: Fun) -> Option<&Expr> {
    match e.node() {
        Node::Fun(g, a) if *g == f => Some(a),
        _ => None,
    }
}

fn rational_mod(r: Rat, m: i128) -> Option<Rat> {
    let k = r.checked_div(Rat::int(m))?.floor();
    r.checked_sub(Rat::int(k.checked_mul(m)?))
}

fn exp_eval(arg: &Expr) -> Option<Expr> {
    match arg.node() {
        Node::Num(n) if n.is_zero() => return Some(Expr::one()),
        Node::Num(n) if n.is_one() => return Some(Expr::e()),
        Node::Num(_) => return None,
        Node::Fun(Fun::Log, u) => return Some(u.clone()),
        Node::Mul(args) => {
            let mut coefficients: Vec<Expr> = Vec::with_capacity(args.len());
            let mut log_term: Option<&Expr> = None;
            for (i, term) in args.iter().enumerate() {
                if i == 0 && term.is_num() {
                    coefficients.push(term.clone());
                } else if let Some(u) = is_fun(term, Fun::Log) {
                    if log_term.is_some() {
                        return None;
                    }
                    log_term = Some(u);
                } else if comparable(term) {
                    coefficients.push(term.clone());
                } else {
                    return None;
                }
            }
            return log_term.map(|u| pow(u, &mul_all(coefficients)));
        }
        Node::Add(args) => {
            let mut out: Vec<Expr> = Vec::new();
            let mut add: Vec<Expr> = Vec::with_capacity(args.len());
            let mut changed = false;
            for a in args.iter() {
                if a.is_one() {
                    add.push(a.clone());
                    continue;
                }
                let new = fun(Fun::Exp, a);
                match is_fun(&new, Fun::Exp) {
                    Some(inner) if inner != a => {
                        add.push(inner.clone());
                        changed = true;
                    }
                    Some(_) => add.push(a.clone()),
                    None => out.push(new),
                }
            }
            if !out.is_empty() || changed {
                let held = Expr::raw(Node::Fun(Fun::Exp, add_all(add)));
                return Some(mul_all([mul_all(out), held]));
            }
        }
        _ => {}
    }
    (arg.ask(Fact::Zero) == Some(true)).then(Expr::one)
}

fn log_eval(arg: &Expr) -> Option<Expr> {
    match arg.node() {
        Node::Num(n) if n.is_zero() => return Some(Expr::special(Special::Zoo)),
        Node::Num(n) if n.is_one() => return Some(Expr::zero()),
        Node::Num(Num::Rat(r)) if r.numer() == 1 => return Some(neg(&fun(Fun::Log, &Expr::int(r.denom())))),
        Node::Fun(Fun::Exp, u) if u.ask(Fact::ExtendedReal) == Some(true) => return Some(u.clone()),
        Node::E => return Some(Expr::one()),
        _ => {}
    }
    if !arg.has_symbols() && arg.ask(Fact::Negative) == Some(true) {
        return Some(Expr::special(Special::I));
    }
    (arg.ask(Fact::Zero) == Some(true)).then(|| Expr::special(Special::Zoo))
}

fn sin_eval(arg: &Expr) -> Option<Expr> {
    if arg.is_zero() {
        return Some(Expr::zero());
    }
    if arg.leading_negative() {
        return Some(neg(&fun(Fun::Sin, &neg(arg))));
    }
    if let Some(pc) = pi_coeff(arg) {
        if pc.ask(Fact::Integer) == Some(true) {
            return Some(Expr::zero());
        }
        let Some(r) = pc.as_rat() else {
            let narg = mul_all([pc, Expr::pi()]);
            return (narg != *arg).then(|| fun(Fun::Sin, &narg));
        };
        if r.denom() == 2 {
            let k = r.checked_sub(Rat::HALF)?.numer();
            return Some(Expr::int(if k % 2 == 0 { 1 } else { -1 }));
        }
        let x = rational_mod(r, 2)?;
        if x > Rat::ONE {
            return Some(neg(&fun(Fun::Sin, &times_pi(rational_mod(x, 1)?))));
        }
        if x.checked_mul(Rat::int(2))? > Rat::ONE {
            return Some(fun(Fun::Sin, &times_pi(Rat::ONE.checked_sub(x)?)));
        }
        let narg = times_pi(rational_mod(r.checked_add(Rat::new(3, 2)?)?, 2)?);
        let result = fun(Fun::Cos, &narg);
        if is_fun(&result, Fun::Cos).is_none() {
            return Some(result);
        }
        let reduced = times_pi(r);
        return (reduced != *arg).then(|| fun(Fun::Sin, &reduced));
    }
    if let Node::Add(args) = arg.node()
        && let Some((x, m)) = peel_pi(args)
    {
        let m = times_pi(m);
        return Some(add_all([mul_all([fun(Fun::Sin, &m), fun(Fun::Cos, &x)]), mul_all([fun(Fun::Cos, &m), fun(Fun::Sin, &x)])]));
    }
    if arg.ask(Fact::Zero) == Some(true) {
        return Some(Expr::zero());
    }
    match arg.node() {
        Node::Fun(Fun::Asin, x) => Some(x.clone()),
        Node::Fun(Fun::Atan, x) => Some(div(x, &sqrt(&one_plus(&square(x))))),
        Node::Fun(Fun::Acos, x) => Some(sqrt(&one_minus(&square(x)))),
        _ => None,
    }
}

fn cos_eval(arg: &Expr) -> Option<Expr> {
    if arg.is_zero() {
        return Some(Expr::one());
    }
    if arg.leading_negative() {
        return Some(fun(Fun::Cos, &neg(arg)));
    }
    if let Some(pc) = pi_coeff(arg) {
        if pc.ask(Fact::Integer) == Some(true) {
            return Some(pow(&Expr::int(-1), &pc));
        }
        let Some(r) = pc.as_rat() else {
            let narg = mul_all([pc, Expr::pi()]);
            return (narg != *arg).then(|| fun(Fun::Cos, &narg));
        };
        if r.denom() == 2 {
            return Some(Expr::zero());
        }
        let q = r.denom();
        let p = r.numer().rem_euclid(2 * q);
        if p > q {
            return Some(neg(&fun(Fun::Cos, &times_pi(r.checked_sub(Rat::ONE)?))));
        }
        if 2 * p > q {
            return Some(neg(&fun(Fun::Cos, &times_pi(Rat::ONE.checked_sub(r)?))));
        }
        let table2: [(i128, i128, i128); 8] = [(12, 3, 4), (20, 4, 5), (30, 5, 6), (15, 6, 10), (24, 6, 8), (40, 8, 10), (60, 20, 30), (120, 40, 60)];
        if let Some((_, a, b)) = table2.iter().find(|(k, ..)| *k == q) {
            let (a, b) = (times_pi(Rat::new(p, *a)?), times_pi(Rat::new(p, *b)?));
            let (va, vb) = (fun(Fun::Cos, &a), fun(Fun::Cos, &b));
            let (wa, wb) = (fun(Fun::Cos, &sub(&half_pi(), &a)), fun(Fun::Cos, &sub(&half_pi(), &b)));
            return Some(add_all([mul_all([va, vb]), mul_all([wa, wb])]));
        }
        if q > 12 {
            return None;
        }
        if q == 3 {
            return Some(Expr::half());
        }
        if q == 5 {
            let root = mul_all([Expr::rat(1, 4), sqrt(&Expr::int(5))]);
            return Some(add_all([Expr::rat(if p == 1 { 1 } else { -1 }, 4), root]));
        }
        if q % 2 == 0 {
            let value = fun(Fun::Cos, &times_pi(r.checked_mul(Rat::int(2))?));
            let x = r.checked_mul(Rat::int(2))?.checked_add(Rat::ONE)?.checked_div(Rat::int(2))?;
            let whole = if x.is_negative() { -x.abs().floor() } else { x.floor() };
            let root = sqrt(&div(&one_plus(&value), &Expr::int(2)));
            return Some(if whole % 2 == 0 { root } else { mul_all([Expr::int(-1), root]) });
        }
        return None;
    }
    if let Node::Add(args) = arg.node()
        && let Some((x, m)) = peel_pi(args)
    {
        let m = times_pi(m);
        return Some(sub(&mul_all([fun(Fun::Cos, &m), fun(Fun::Cos, &x)]), &mul_all([fun(Fun::Sin, &m), fun(Fun::Sin, &x)])));
    }
    if arg.ask(Fact::Zero) == Some(true) {
        return Some(Expr::one());
    }
    match arg.node() {
        Node::Fun(Fun::Acos, x) => Some(x.clone()),
        Node::Fun(Fun::Atan, x) => Some(div(&Expr::one(), &sqrt(&one_plus(&square(x))))),
        Node::Fun(Fun::Asin, x) => Some(sqrt(&one_minus(&square(x)))),
        _ => None,
    }
}

fn tan_eval(arg: &Expr) -> Option<Expr> {
    if arg.is_zero() {
        return Some(Expr::zero());
    }
    if arg.leading_negative() {
        return Some(neg(&fun(Fun::Tan, &neg(arg))));
    }
    if let Some(pc) = pi_coeff(arg) {
        if pc.ask(Fact::Integer) == Some(true) {
            return Some(Expr::zero());
        }
        let Some(r) = pc.as_rat() else {
            let narg = mul_all([pc, Expr::pi()]);
            return (narg != *arg).then(|| fun(Fun::Tan, &narg));
        };
        let q = r.denom();
        let p = r.numer().rem_euclid(q);
        if q == 5 || q == 10 {
            let five = sqrt(&Expr::int(5));
            let two_fifths = mul_all([Expr::rat(2, 5), five.clone()]);
            let twice = mul_all([Expr::int(2), five]);
            let table = |n: i128| match n {
                1 => sqrt(&sub(&Expr::one(), &two_fifths)),
                2 => sqrt(&sub(&Expr::int(5), &twice)),
                3 => sqrt(&add_all([Expr::one(), two_fifths.clone()])),
                _ => sqrt(&add_all([Expr::int(5), twice.clone()])),
            };
            let n = 10 * p / q;
            return Some(if n > 5 { neg(&table(10 - n)) } else { table(n) });
        }
        let quotient = |narg: &Expr, over_sine: bool| -> Option<Expr> {
            let (c, s) = (fun(Fun::Cos, narg), fun(Fun::Cos, &sub(narg, &half_pi())));
            if is_fun(&c, Fun::Cos).is_some() || is_fun(&s, Fun::Cos).is_some() {
                return None;
            }
            Some(if over_sine {
                if s.is_zero() {
                    return Some(Expr::special(Special::Zoo));
                }
                sub(&div(&Expr::one(), &s), &div(&c, &s))
            } else {
                if c.is_zero() {
                    return Some(Expr::special(Special::Zoo));
                }
                div(&s, &c)
            })
        };
        if q % 2 == 0
            && let Some(value) = quotient(&mul_all([times_pi(r), Expr::int(2)]), true)
        {
            return Some(value);
        }
        let table2: [(i128, i128, i128); 8] = [(12, 3, 4), (20, 4, 5), (30, 5, 6), (15, 6, 10), (24, 6, 8), (40, 8, 10), (60, 20, 30), (120, 40, 60)];
        if let Some((_, a, b)) = table2.iter().find(|(k, ..)| *k == q) {
            let (va, vb) = (fun(Fun::Tan, &times_pi(Rat::new(p, *a)?)), fun(Fun::Tan, &times_pi(Rat::new(p, *b)?)));
            return Some(div(&sub(&va, &vb), &one_plus(&mul_all([va, vb]))));
        }
        let reduced = rational_mod(r.checked_add(Rat::HALF)?, 1)?.checked_sub(Rat::HALF)?;
        let narg = times_pi(reduced);
        if let Some(value) = quotient(&narg, false) {
            return Some(value);
        }
        return (narg != *arg).then(|| fun(Fun::Tan, &narg));
    }
    if let Node::Add(args) = arg.node()
        && let Some((x, m)) = peel_pi(args)
        && m.is_integer()
    {
        return Some(fun(Fun::Tan, &x));
    }
    if arg.ask(Fact::Zero) == Some(true) {
        return Some(Expr::zero());
    }
    match arg.node() {
        Node::Fun(Fun::Atan, x) => Some(x.clone()),
        Node::Fun(Fun::Asin, x) => Some(div(x, &sqrt(&one_minus(&square(x))))),
        Node::Fun(Fun::Acos, x) => Some(div(&sqrt(&one_minus(&square(x))), x)),
        _ => None,
    }
}

fn tables() -> &'static (FxHashMap<Expr, Expr>, FxHashMap<Expr, Expr>) {
    &TABLES
}

static TABLES: std::sync::LazyLock<(FxHashMap<Expr, Expr>, FxHashMap<Expr, Expr>)> = std::sync::LazyLock::new(|| {
    let read = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (crate::parse(k).expect("table key"), crate::parse(v).expect("table value"))).collect();
    let asin = read(&[
        ("sqrt(3)/2", "pi/3"),
        ("sqrt(2)/2", "pi/4"),
        ("1/sqrt(2)", "pi/4"),
        ("sqrt((5 - sqrt(5))/8)", "pi/5"),
        ("sqrt(2)*sqrt(5 - sqrt(5))/4", "pi/5"),
        ("sqrt((5 + sqrt(5))/8)", "pi*Rational(2, 5)"),
        ("sqrt(2)*sqrt(5 + sqrt(5))/4", "pi*Rational(2, 5)"),
        ("1/2", "pi/6"),
        ("sqrt(2 - sqrt(2))/2", "pi/8"),
        ("sqrt(1/2 - sqrt(2)/4)", "pi/8"),
        ("sqrt(2 + sqrt(2))/2", "pi*Rational(3, 8)"),
        ("sqrt(1/2 + sqrt(2)/4)", "pi*Rational(3, 8)"),
        ("(sqrt(5) - 1)/4", "pi/10"),
        ("(1 - sqrt(5))/4", "-pi/10"),
        ("(sqrt(5) + 1)/4", "pi*Rational(3, 10)"),
        ("sqrt(6)/4 - sqrt(2)/4", "pi/12"),
        ("-sqrt(6)/4 + sqrt(2)/4", "-pi/12"),
        ("(sqrt(3) - 1)/sqrt(8)", "pi/12"),
        ("(1 - sqrt(3))/sqrt(8)", "-pi/12"),
        ("sqrt(6)/4 + sqrt(2)/4", "pi*Rational(5, 12)"),
        ("(1 + sqrt(3))/sqrt(8)", "pi*Rational(5, 12)"),
    ]);
    let atan = read(&[
        ("sqrt(3)/3", "pi/6"),
        ("1/sqrt(3)", "pi/6"),
        ("sqrt(3)", "pi/3"),
        ("sqrt(2) - 1", "pi/8"),
        ("1 - sqrt(2)", "-pi/8"),
        ("1 + sqrt(2)", "pi*Rational(3, 8)"),
        ("sqrt(5 - 2*sqrt(5))", "pi/5"),
        ("sqrt(5 + 2*sqrt(5))", "pi*Rational(2, 5)"),
        ("sqrt(1 - 2*sqrt(5)/5)", "pi/10"),
        ("sqrt(1 + 2*sqrt(5)/5)", "pi*Rational(3, 10)"),
        ("2 - sqrt(3)", "pi/12"),
        ("-2 + sqrt(3)", "-pi/12"),
        ("2 + sqrt(3)", "pi*Rational(5, 12)"),
    ]);
    (asin, atan)
});

fn reduce_angle(ang: &Expr, period: i128) -> Option<(Expr, f64)> {
    let v = ang.numeric().or_else(|| ang.is_zero().then_some(0.))?;
    let span = period as f64 * std::f64::consts::PI;
    let k = (v / span).floor();
    if k == 0. {
        return Some((ang.clone(), v));
    }
    let shift = mul_all([Expr::int(-(k as i128) * period), Expr::pi()]);
    Some((add_all([ang.clone(), shift]), v - k * span))
}

fn asin_eval(arg: &Expr) -> Option<Expr> {
    match arg.as_rat() {
        Some(r) if r.is_zero() => return Some(Expr::zero()),
        Some(r) if r.is_one() => return Some(half_pi()),
        Some(r) if r == Rat::NEG_ONE => return Some(neg(&half_pi())),
        _ => {}
    }
    if arg.is_zero() {
        return Some(Expr::zero());
    }
    if arg.leading_negative() {
        return Some(neg(&fun(Fun::Asin, &neg(arg))));
    }
    if !arg.has_symbols()
        && let Some(v) = tables().0.get(arg)
    {
        return Some(v.clone());
    }
    if arg.ask(Fact::Zero) == Some(true) {
        return Some(Expr::zero());
    }
    let pi = std::f64::consts::PI;
    if let Some(ang) = is_fun(arg, Fun::Sin)
        && let Some((mut ang, mut v)) = reduce_angle(ang, 2)
    {
        if v > pi {
            (ang, v) = (sub(&Expr::pi(), &ang), pi - v);
        }
        if v > pi / 2. {
            (ang, v) = (sub(&Expr::pi(), &ang), pi - v);
        }
        if v < -pi / 2. {
            ang = sub(&neg(&Expr::pi()), &ang);
        }
        return Some(ang);
    }
    if let Some(ang) = is_fun(arg, Fun::Cos)
        && comparable(ang)
    {
        return Some(sub(&half_pi(), &fun(Fun::Acos, arg)));
    }
    None
}

fn acos_eval(arg: &Expr) -> Option<Expr> {
    match arg.as_rat() {
        Some(r) if r.is_zero() => return Some(half_pi()),
        Some(r) if r.is_one() => return Some(Expr::zero()),
        Some(r) if r == Rat::NEG_ONE => return Some(Expr::pi()),
        _ => {}
    }
    if arg.is_zero() {
        return Some(half_pi());
    }
    if !arg.has_symbols() {
        if let Some(v) = tables().0.get(arg) {
            return Some(sub(&half_pi(), v));
        }
        if let Some(v) = tables().0.get(&neg(arg)) {
            return Some(add_all([half_pi(), v.clone()]));
        }
    }
    let (inner, minus) = match arg.node() {
        Node::Mul(args) if args.len() == 2 && args[0].as_rat() == Some(Rat::NEG_ONE) => (&args[1], true),
        _ => (arg, false),
    };
    if let Some(ang) = is_fun(inner, Fun::Cos)
        && comparable(ang)
    {
        let start = if minus { sub(&Expr::pi(), ang) } else { ang.clone() };
        let (ang, v) = reduce_angle(&start, 2)?;
        let pi = std::f64::consts::PI;
        return Some(if v > pi { sub(&mul_all([Expr::int(2), Expr::pi()]), &ang) } else { ang });
    }
    if let Some(ang) = is_fun(inner, Fun::Sin)
        && comparable(ang)
    {
        let asin = fun(Fun::Asin, inner);
        return Some(if minus { add_all([half_pi(), asin]) } else { sub(&half_pi(), &asin) });
    }
    None
}

fn atan_eval(arg: &Expr) -> Option<Expr> {
    match arg.as_rat() {
        Some(r) if r.is_zero() => return Some(Expr::zero()),
        Some(r) if r.is_one() => return Some(times_pi(Rat::new(1, 4)?)),
        Some(r) if r == Rat::NEG_ONE => return Some(neg(&times_pi(Rat::new(1, 4)?))),
        _ => {}
    }
    if arg.is_zero() {
        return Some(Expr::zero());
    }
    if arg.leading_negative() {
        return Some(neg(&fun(Fun::Atan, &neg(arg))));
    }
    if !arg.has_symbols()
        && let Some(v) = tables().1.get(arg)
    {
        return Some(v.clone());
    }
    if arg.ask(Fact::Zero) == Some(true) {
        return Some(Expr::zero());
    }
    if let Some(ang) = is_fun(arg, Fun::Tan)
        && let Some((ang, v)) = reduce_angle(ang, 1)
    {
        return Some(if v > std::f64::consts::PI / 2. { sub(&ang, &Expr::pi()) } else { ang });
    }
    None
}

fn hyperbolic_sign(f: Fun, arg: &Expr, at_zero: i128, odd: bool) -> Option<Expr> {
    let flipped = |arg: &Expr| {
        let inner = fun(f, &neg(arg));
        if odd { neg(&inner) } else { inner }
    };
    match arg.node() {
        Node::Num(n) if n.is_zero() => Some(Expr::int(at_zero)),
        Node::Num(n) if n.is_negative() => Some(flipped(arg)),
        Node::Num(_) => None,
        _ if arg.leading_negative() => Some(flipped(arg)),
        _ => (arg.ask(Fact::Zero) == Some(true)).then(|| Expr::int(at_zero)),
    }
}

fn sign_eval(arg: &Expr) -> Option<Expr> {
    if let Node::Mul(args) = arg.node() {
        let (mut s, rest): (i128, Vec<Expr>) = match args[0].node() {
            Node::Num(Num::Rat(r)) => (r.numer().signum(), args[1..].to_vec()),
            Node::Num(Num::Float(x)) if *x < 0. => {
                let mut rest = args.to_vec();
                rest[0] = Expr::float(-*x);
                (-1, rest)
            }
            _ => (1, args.to_vec()),
        };
        let plain =
            !matches!(args[0].node(), Node::Num(Num::Rat(_)) | Node::Num(Num::Float(_))) || matches!(args[0].node(), Node::Num(Num::Float(x)) if *x > 0.);
        let mut unknown: Vec<Expr> = Vec::with_capacity(rest.len());
        for a in &rest {
            if a.ask(Fact::ExtendedNegative) == Some(true) {
                s = -s;
            } else if a.ask(Fact::ExtendedPositive) != Some(true) {
                unknown.push(a.clone());
            }
        }
        if plain && unknown.len() == rest.len() {
            return None;
        }
        let inner = match unknown.len() {
            0 => Expr::one(),
            1 => unknown.pop().unwrap(),
            _ => Expr::raw(Node::Mul(unknown.into())),
        };
        return Some(mul_all([Expr::int(s), fun(Fun::Sign, &inner)]));
    }
    if arg.ask(Fact::Zero) == Some(true) {
        return Some(Expr::zero());
    }
    if arg.ask(Fact::ExtendedPositive) == Some(true) {
        return Some(Expr::one());
    }
    if arg.ask(Fact::ExtendedNegative) == Some(true) {
        return Some(Expr::int(-1));
    }
    is_fun(arg, Fun::Sign).map(|_| arg.clone())
}

fn round_eval(f: Fun, arg: &Expr) -> Option<Expr> {
    let round = |v: f64| if f == Fun::Floor { v.floor() } else { v.ceil() };
    match arg.node() {
        Node::Num(Num::Rat(r)) => return Some(Expr::int(if f == Fun::Floor { r.floor() } else { -(-*r).floor() })),
        Node::Num(Num::Float(x)) => return Some(Expr::int(round(*x) as i128)),
        Node::Fun(Fun::Floor | Fun::Ceiling, _) => return Some(arg.clone()),
        _ => {}
    }
    if arg.ask(Fact::Integer) == Some(true) {
        return Some(arg.clone());
    }
    if !arg.has_symbols() {
        return arg.numeric().map(|v| Expr::int(round(v) as i128));
    }
    if let Node::Add(args) = arg.node() {
        let (whole, rest): (Vec<Expr>, Vec<Expr>) =
            args.iter().cloned().partition(|t| t.as_rat().is_some_and(Rat::is_integer) || t.ask(Fact::Integer) == Some(true));
        if !whole.is_empty() {
            return Some(add_all([add_all(whole), Expr::raw(Node::Fun(f, add_all(rest)))]));
        }
    }
    None
}

fn eval(f: Fun, arg: &Expr) -> Option<Expr> {
    match f {
        Fun::Exp => exp_eval(arg),
        Fun::Log => log_eval(arg),
        Fun::Sin => sin_eval(arg),
        Fun::Cos => cos_eval(arg),
        Fun::Tan => tan_eval(arg),
        Fun::Asin => asin_eval(arg),
        Fun::Acos => acos_eval(arg),
        Fun::Atan => atan_eval(arg),
        Fun::Sinh => hyperbolic_sign(f, arg, 0, true).or_else(|| match arg.node() {
            Node::Fun(Fun::Asinh, x) => Some(x.clone()),
            Node::Fun(Fun::Acosh, x) => Some(mul_all([sqrt(&sub(x, &Expr::one())), sqrt(&one_plus(x))])),
            Node::Fun(Fun::Atanh, x) => Some(div(x, &sqrt(&one_minus(&square(x))))),
            _ => None,
        }),
        Fun::Cosh => hyperbolic_sign(f, arg, 1, false).or_else(|| match arg.node() {
            Node::Fun(Fun::Asinh, x) => Some(sqrt(&one_plus(&square(x)))),
            Node::Fun(Fun::Acosh, x) => Some(x.clone()),
            Node::Fun(Fun::Atanh, x) => Some(div(&Expr::one(), &sqrt(&one_minus(&square(x))))),
            _ => None,
        }),
        Fun::Tanh => hyperbolic_sign(f, arg, 0, true).or_else(|| match arg.node() {
            Node::Fun(Fun::Asinh, x) => Some(div(x, &sqrt(&one_plus(&square(x))))),
            Node::Fun(Fun::Acosh, x) => Some(div(&mul_all([sqrt(&sub(x, &Expr::one())), sqrt(&one_plus(x))]), x)),
            Node::Fun(Fun::Atanh, x) => Some(x.clone()),
            _ => None,
        }),
        Fun::Asinh => match arg.as_rat() {
            Some(r) if r.is_one() => Some(fun(Fun::Log, &one_plus(&sqrt(&Expr::int(2))))),
            Some(r) if r == Rat::NEG_ONE => Some(fun(Fun::Log, &sub(&sqrt(&Expr::int(2)), &Expr::one()))),
            _ => hyperbolic_sign(f, arg, 0, true).or_else(|| match arg.node() {
                Node::Fun(Fun::Sinh, z) if !z.has_symbols() && z.ask(Fact::Real) == Some(true) => Some(z.clone()),
                _ => None,
            }),
        },
        Fun::Acosh => match arg.node() {
            Node::Num(n) if n.is_one() => Some(Expr::zero()),
            Node::Num(Num::Rat(r)) if r.is_zero() || *r == Rat::NEG_ONE => Some(Expr::special(Special::I)),
            Node::Fun(Fun::Cosh, z) if !z.has_symbols() && z.ask(Fact::Real) == Some(true) => Some(fun(Fun::Abs, z)),
            _ => (arg.ask(Fact::Zero) == Some(true)).then(|| Expr::special(Special::I)),
        },
        Fun::Atanh => match arg.as_rat() {
            Some(r) if r.is_one() => Some(Expr::special(Special::Inf)),
            Some(r) if r == Rat::NEG_ONE => Some(Expr::special(Special::NegInf)),
            _ => hyperbolic_sign(f, arg, 0, true).or_else(|| match arg.node() {
                Node::Fun(Fun::Tanh, z) if !z.has_symbols() && z.ask(Fact::Real) == Some(true) => Some(z.clone()),
                _ => None,
            }),
        },
        Fun::Abs => crate::abs::abs_eval(arg),
        Fun::Sign => sign_eval(arg),
        Fun::Floor | Fun::Ceiling => round_eval(f, arg),
    }
}

pub fn fun(f: Fun, arg: &Expr) -> Expr {
    if arg.has_special() {
        return Expr::nan();
    }
    if let Some(value) = eval(f, arg) {
        return value;
    }
    if let Node::Num(Num::Float(x)) = arg.node() {
        let Some(v) = crate::float::apply(f, *x) else { return Expr::special(Special::I) };
        return if v == 0. && f == Fun::Exp {
            Expr::float(0.)
        } else {
            match tidy(v) {
                Some(n) => Expr::num(n),
                None => crate::build::overflow(),
            }
        };
    }
    Expr::raw(Node::Fun(f, arg.clone()))
}

impl Expr {
    pub fn apply(&self, f: Fun) -> Expr {
        fun(f, self)
    }

    pub fn exp(&self) -> Expr {
        fun(Fun::Exp, self)
    }

    pub fn log(&self) -> Expr {
        fun(Fun::Log, self)
    }

    pub fn sin(&self) -> Expr {
        fun(Fun::Sin, self)
    }

    pub fn cos(&self) -> Expr {
        fun(Fun::Cos, self)
    }

    pub fn tan(&self) -> Expr {
        fun(Fun::Tan, self)
    }

    pub fn asin(&self) -> Expr {
        fun(Fun::Asin, self)
    }

    pub fn acos(&self) -> Expr {
        fun(Fun::Acos, self)
    }

    pub fn atan(&self) -> Expr {
        fun(Fun::Atan, self)
    }

    pub fn sinh(&self) -> Expr {
        fun(Fun::Sinh, self)
    }

    pub fn cosh(&self) -> Expr {
        fun(Fun::Cosh, self)
    }

    pub fn tanh(&self) -> Expr {
        fun(Fun::Tanh, self)
    }

    pub fn asinh(&self) -> Expr {
        fun(Fun::Asinh, self)
    }

    pub fn acosh(&self) -> Expr {
        fun(Fun::Acosh, self)
    }

    pub fn atanh(&self) -> Expr {
        fun(Fun::Atanh, self)
    }

    pub fn abs(&self) -> Expr {
        fun(Fun::Abs, self)
    }

    pub fn sign(&self) -> Expr {
        fun(Fun::Sign, self)
    }
}
