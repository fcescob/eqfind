use rustc_hash::FxHashMap;

use crate::assume::{Fact, imaginary_free};
use crate::build::{div, mul_all, neg};
use crate::expand::expand_products;
use crate::expr::{Expr, Fun, Node};
use crate::funcs::fun;
use crate::num::Rat;
use crate::power::pow;

fn flagged(e: &Expr) -> bool {
    e.is_add() && e.leading_negative()
}

fn minus_one() -> Expr {
    Expr::int(-1)
}

fn sub_pre(e: &Expr) -> Expr {
    let replacements: FxHashMap<Expr, Expr> = e
        .subexpressions()
        .into_iter()
        .filter(flagged)
        .map(|a| {
            let negated = neg(&a);
            (a, Expr::raw(Node::Mul([minus_one(), negated].into())))
        })
        .collect();
    let first = e.xreplace(&replacements);
    let mut again: FxHashMap<Expr, Expr> = FxHashMap::default();
    for a in first.subexpressions() {
        if !a.is_add() {
            continue;
        }
        if let Some(known) = replacements.get(&a) {
            again.insert(a, known.clone());
        } else if a.leading_negative() {
            let negated = neg(&a);
            again.insert(a, Expr::raw(Node::Mul([Expr::one(), minus_one(), negated].into())));
        }
    }
    first.xreplace(&again)
}

fn sub_post(e: &Expr) -> Expr {
    let mut out = e.clone();
    for node in e.preorder() {
        if let Node::Mul(args) = node.node()
            && args.len() > 2
            && args[0].is_one()
            && args[1].as_rat() == Some(Rat::NEG_ONE)
        {
            let rest = if args.len() == 3 { args[2].clone() } else { Expr::raw(Node::Mul(args[2..].into())) };
            let mut map = FxHashMap::default();
            map.insert(node.clone(), neg(&rest));
            out = out.xreplace(&map);
        }
    }
    out
}

fn settle(e: &Expr) -> Expr {
    e.transform_up(&|x| match x.node() {
        Node::Mul(_) => {
            let twice = neg(&neg(x));
            (twice != *x).then_some(twice)
        }
        _ => None,
    })
}

fn signsimp(e: &Expr, evaluate: bool) -> Expr {
    if e.is_atom() {
        return e.clone();
    }
    if !e.any(&flagged) {
        return e.clone();
    }
    let out = sub_post(&sub_pre(e));
    if let Node::Add(args) = out.node() {
        let rebuilt = crate::build::add_all(args.iter().map(|a| signsimp(a, true)));
        if !evaluate && flagged(&rebuilt) {
            return Expr::raw(Node::Mul([minus_one(), neg(&rebuilt)].into()));
        }
        return rebuilt;
    }
    if evaluate { settle(&out) } else { out }
}

fn is_abs(e: &Expr) -> bool {
    matches!(e.node(), Node::Fun(Fun::Abs, _))
}

pub(crate) fn abs_eval(arg: &Expr) -> Option<Expr> {
    if let Node::Fun(Fun::Sign, a) = arg.node()
        && a.ask(Fact::Zero) == Some(false)
    {
        return Some(Expr::one());
    }
    let arg = &signsimp(arg, false);
    if !arg.is_atom() {
        let (n, d) = arg.numer_denom();
        if d.has_symbols() && !n.has_symbols() {
            return Some(div(&fun(Fun::Abs, &n), &fun(Fun::Abs, &d)));
        }
    }
    match arg.node() {
        Node::Mul(args) => {
            let (mut known, mut unknown): (Vec<Expr>, Vec<Expr>) = (Vec::with_capacity(args.len()), Vec::new());
            for t in args.iter() {
                if let Node::Pow(b, x) = t.node()
                    && x.ask(Fact::Integer) == Some(true)
                    && x.ask(Fact::Negative) == Some(true)
                {
                    let inner = fun(Fun::Abs, b);
                    if is_abs(&inner) {
                        unknown.push(t.clone());
                    } else {
                        known.push(pow(&inner, x));
                    }
                } else {
                    let inner = fun(Fun::Abs, t);
                    if is_abs(&inner) {
                        unknown.push(t.clone());
                    } else {
                        known.push(inner);
                    }
                }
            }
            let rest = if unknown.is_empty() { Expr::one() } else { Expr::raw(Node::Fun(Fun::Abs, mul_all(unknown))) };
            return Some(mul_all([mul_all(known), rest]));
        }
        Node::Pow(b, x) => {
            let (base, exponent) = match b.as_rat() {
                Some(r) if r.numer() == 1 && r.denom() != 1 => (Expr::int(r.denom()), neg(x)),
                _ => (b.clone(), x.clone()),
            };
            if base.ask(Fact::ExtendedReal) == Some(true) {
                if exponent.ask(Fact::Integer) == Some(true) {
                    if exponent.ask(Fact::Even) == Some(true) {
                        return Some(arg.clone());
                    }
                    if base.as_rat() == Some(Rat::NEG_ONE) {
                        return Some(Expr::one());
                    }
                    return Some(pow(&fun(Fun::Abs, &base), &exponent));
                }
                if imaginary_free(&exponent) {
                    if base.ask(Fact::ExtendedNonnegative) == Some(true) {
                        return Some(pow(&base, &exponent));
                    }
                    if base.ask(Fact::ExtendedNegative) == Some(true) {
                        return Some(pow(&neg(&base), &exponent));
                    }
                }
                return None;
            }
        }
        Node::Fun(Fun::Exp, u) => {
            return imaginary_free(u).then(|| arg.clone());
        }
        _ => {}
    }
    if arg.ask(Fact::Zero) == Some(true) {
        return Some(Expr::zero());
    }
    if arg.ask(Fact::ExtendedNonnegative) == Some(true) {
        return Some(arg.clone());
    }
    if arg.ask(Fact::ExtendedNonpositive) == Some(true) {
        return Some(neg(arg));
    }
    if arg.ask(Fact::ExtendedReal) == Some(true) {
        return None;
    }
    let conj = signsimp(&conjugate(arg)?, false);
    if *arg != conj && *arg != neg(&conj) {
        return Some(pow(&expand_products(&mul_all([arg.clone(), conj])), &Expr::half()));
    }
    None
}

fn conjugate(e: &Expr) -> Option<Expr> {
    let real = |e: &Expr| (e.ask(Fact::ExtendedReal) == Some(true)).then(|| e.clone());
    match e.node() {
        Node::Add(args) | Node::Mul(args) => {
            let parts = args.iter().map(conjugate).collect::<Option<Vec<Expr>>>()?;
            Some(if e.is_add() { crate::build::add_all(parts) } else { mul_all(parts) })
        }
        Node::Pow(b, x) => {
            if x.ask(Fact::Integer) == Some(true) {
                Some(pow(&conjugate(b)?, x))
            } else if b.ask(Fact::Positive) == Some(true) {
                Some(pow(b, &conjugate(x)?))
            } else {
                real(e)
            }
        }
        Node::Fun(f @ (Fun::Exp | Fun::Sin | Fun::Cos | Fun::Tan | Fun::Sinh | Fun::Cosh | Fun::Tanh | Fun::Sign), a) => Some(fun(*f, &conjugate(a)?)),
        Node::Fun(Fun::Acos, z) => {
            let inside = z.ask(Fact::ExtendedReal) == Some(true)
                && crate::build::add_all([z.clone(), Expr::one()]).ask(Fact::Nonnegative) == Some(true)
                && crate::build::add_all([z.clone(), Expr::int(-1)]).ask(Fact::Nonpositive) == Some(true);
            if z.ask(Fact::ExtendedReal) == Some(false) || inside { Some(fun(Fun::Acos, &conjugate(z)?)) } else { None }
        }
        Node::Fun(..) => real(e),
        _ => Some(e.clone()),
    }
}
