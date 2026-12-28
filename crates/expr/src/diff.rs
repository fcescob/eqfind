use rustc_hash::FxHashMap;

use crate::assume::Fact;
use crate::build::{add_all, div, mul_all, neg, sub};
use crate::expr::{Expr, Fun, Node, Sym};
use crate::funcs::fun;
use crate::power::pow;

fn square(e: &Expr) -> Expr {
    pow(e, &Expr::int(2))
}

fn inverse(e: &Expr) -> Expr {
    pow(e, &Expr::int(-1))
}

fn sqrt(e: &Expr) -> Expr {
    pow(e, &Expr::half())
}

fn outer(f: Fun, e: &Expr, a: &Expr) -> Option<Expr> {
    let one = Expr::one;
    Some(match f {
        Fun::Exp => e.clone(),
        Fun::Log => inverse(a),
        Fun::Sin => fun(Fun::Cos, a),
        Fun::Cos => neg(&fun(Fun::Sin, a)),
        Fun::Tan => add_all([one(), square(e)]),
        Fun::Asin => inverse(&sqrt(&sub(&one(), &square(a)))),
        Fun::Acos => mul_all([Expr::int(-1), inverse(&sqrt(&sub(&one(), &square(a))))]),
        Fun::Atan => inverse(&add_all([one(), square(a)])),
        Fun::Sinh => fun(Fun::Cosh, a),
        Fun::Cosh => fun(Fun::Sinh, a),
        Fun::Tanh => sub(&one(), &square(&fun(Fun::Tanh, a))),
        Fun::Asinh => inverse(&sqrt(&add_all([square(a), one()]))),
        Fun::Acosh => inverse(&mul_all([sqrt(&add_all([a.clone(), Expr::int(-1)])), sqrt(&add_all([a.clone(), one()]))])),
        Fun::Atanh => inverse(&sub(&one(), &square(a))),
        Fun::Abs => fun(Fun::Sign, a),
        Fun::Sign | Fun::Floor | Fun::Ceiling => return None,
    })
}

struct Derivative {
    var: Sym,
    memo: FxHashMap<Expr, Expr>,
    depends: FxHashMap<Expr, bool>,
}

impl Derivative {
    fn depends(&mut self, e: &Expr) -> bool {
        if !e.has_symbols() {
            return false;
        }
        if let Node::Sym(s) = e.node() {
            return *s == self.var;
        }
        if let Some(known) = self.depends.get(e) {
            return *known;
        }
        let mut found = false;
        for child in e.children() {
            if self.depends(child) {
                found = true;
                break;
            }
        }
        self.depends.insert(e.clone(), found);
        found
    }

    fn of(&mut self, e: &Expr) -> Expr {
        if !self.depends(e) {
            return Expr::zero();
        }
        if let Some(hit) = self.memo.get(e) {
            return hit.clone();
        }
        let out = match e.node() {
            Node::Sym(_) => Expr::one(),
            Node::Add(args) => {
                let terms: Vec<Expr> = args.iter().map(|a| self.of(a)).collect();
                add_all(terms)
            }
            Node::Mul(args) => {
                let mut terms = Vec::with_capacity(args.len());
                for i in 0..args.len() {
                    let d = self.of(&args[i]);
                    if d.is_zero() {
                        continue;
                    }
                    terms.push(mul_all(args.iter().enumerate().map(|(j, a)| if i == j { d.clone() } else { a.clone() })));
                }
                add_all(terms)
            }
            Node::Pow(b, x) => {
                let (dbase, dexp) = (self.of(b), self.of(x));
                let through_exp = if dexp.is_zero() { Expr::zero() } else { mul_all([dexp, fun(Fun::Log, b)]) };
                let through_base = div(&mul_all([dbase, x.clone()]), b);
                mul_all([e.clone(), add_all([through_exp, through_base])])
            }
            Node::Fun(f, a) => {
                let da = self.of(a);
                if da.ask(Fact::Zero) == Some(true) {
                    Expr::zero()
                } else {
                    match outer(*f, e, a) {
                        Some(df) if *f == Fun::Abs => mul_all([da, df]),
                        Some(df) => mul_all([df, da]),
                        None => Expr::zero(),
                    }
                }
            }
            _ => Expr::zero(),
        };
        self.memo.insert(e.clone(), out.clone());
        out
    }
}

impl Expr {
    pub fn diff(&self, var: Sym) -> Expr {
        if self.has_special() {
            return Expr::nan();
        }
        Derivative { var, memo: FxHashMap::default(), depends: FxHashMap::default() }.of(self)
    }
}
