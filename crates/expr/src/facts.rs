use crate::assume::Fact::{self, *};
use crate::assume::{fuzzy_and as and3, fuzzy_or as or3, imaginary_free, not as not3, numeric_sign as constant_sign};
use crate::build::{add_all, mul_all};
use crate::expr::{Expr, Fun, Node};
use crate::funcs::fun;
use crate::power::pow;

fn shifted(a: &Expr, by: i128) -> Expr {
    add_all([a.clone(), Expr::int(by)])
}

fn within_unit(a: &Expr) -> Option<bool> {
    match a.ask(ExtendedReal) {
        Some(true) => add_all([Expr::one(), mul_all([Expr::int(-1), fun(Fun::Abs, a)])]).ask(Nonnegative),
        other => other,
    }
}

fn rational(e: &Expr, f: Fun, a: &Expr, exclude_zero: bool) -> Option<bool> {
    let again = fun(f, a);
    match again.node() {
        Node::Fun(g, u) if *g == f => {
            let nonzero = !exclude_zero || u.ask(Zero) == Some(false);
            (u.ask(Rational) == Some(true) && nonzero).then_some(false)
        }
        _ if &again == e => None,
        _ => again.ask(Rational),
    }
}

fn algebraic(e: &Expr, f: Fun, a: &Expr) -> Option<bool> {
    let evaluated = |again: Expr| if again == *e { None } else { again.ask(Algebraic) };
    match f {
        Fun::Exp => {
            if a.ask(Zero) == Some(false) {
                if a.ask(Algebraic) == Some(true) {
                    return Some(false);
                }
                if mul_all([a.clone(), pow(&Expr::pi(), &Expr::int(-1))]).ask(Rational) == Some(true) {
                    return Some(false);
                }
            }
            None
        }
        Fun::Log => {
            let again = fun(f, a);
            if !matches!(again.node(), Node::Fun(Fun::Log, _)) {
                return evaluated(again);
            }
            match add_all([a.clone(), Expr::int(-1)]).ask(Zero) {
                Some(true) => Some(true),
                Some(false) if a.ask(Algebraic) == Some(true) => Some(false),
                _ => None,
            }
        }
        Fun::Sin | Fun::Cos | Fun::Tan => {
            let again = fun(f, a);
            if !matches!(again.node(), Node::Fun(g, _) if *g == f) {
                return evaluated(again);
            }
            if a.ask(Zero) == Some(false) && a.ask(Algebraic) == Some(true) {
                return Some(false);
            }
            let multiple = match a.node() {
                Node::Pi => true,
                Node::Mul(args) => args.len() == 2 && args[0].as_rat().is_some() && matches!(args[1].node(), Node::Pi),
                _ => false,
            };
            multiple.then_some(true)
        }
        _ => None,
    }
}

pub(crate) fn fun_fact(e: &Expr, f: Fun, a: &Expr, fact: Fact) -> Option<bool> {
    let yes = |fact: Fact| a.ask(fact) == Some(true);
    if fact == Commutative {
        return Some(true);
    }
    if fact == Algebraic && f != Fun::Abs {
        return algebraic(e, f, a);
    }
    match f {
        Fun::Exp => match fact {
            ExtendedReal | ExtendedPositive => yes(ExtendedReal).then_some(true),
            Complex => or3([a.ask(Complex), a.ask(ExtendedNegative)]),
            Finite => yes(Finite).then_some(true),
            Zero => Some(false),
            Rational => {
                let zero = a.ask(Zero);
                if zero == Some(true) {
                    Some(true)
                } else if yes(Rational) && zero == Some(false) {
                    Some(false)
                } else {
                    None
                }
            }
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Log => match fact {
            ExtendedReal => a.ask(ExtendedPositive),
            Complex => and3([a.ask(Complex), not3(a.ask(Zero))]),
            Finite => {
                if yes(Zero) {
                    Some(false)
                } else {
                    a.ask(Finite)
                }
            }
            ExtendedPositive => shifted(a, -1).ask(ExtendedPositive),
            ExtendedNonnegative => shifted(a, -1).ask(ExtendedNonnegative),
            Zero => shifted(a, -1).ask(Zero),
            Rational => {
                let one = shifted(a, -1).ask(Zero);
                if one == Some(true) {
                    Some(true)
                } else if yes(Rational) && one == Some(false) {
                    Some(false)
                } else {
                    None
                }
            }
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Sin | Fun::Cos => match fact {
            ExtendedReal | Finite => yes(ExtendedReal).then_some(true),
            Complex => (yes(ExtendedReal) || yes(Complex)).then_some(true),
            Zero if f == Fun::Sin => yes(Zero).then_some(true),
            Rational => rational(e, f, a, true),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Tan => match fact {
            ExtendedReal => a.ask(ExtendedReal),
            Zero => yes(Zero).then_some(true),
            Real | Finite | Complex => {
                let shifted = add_all([mul_all([a.clone(), pow(&Expr::pi(), &Expr::int(-1))]), Expr::rat(-1, 2)]);
                (yes(Real) && shifted.ask(Integer) == Some(false)).then_some(true)
            }
            Rational => rational(e, f, a, true),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Asin => match fact {
            ExtendedReal => within_unit(a),
            Positive | Negative => match within_unit(a) {
                Some(true) => a.ask(fact),
                other => other,
            },
            Rational => rational(e, f, a, false),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Acos => match fact {
            ExtendedReal | Nonnegative => within_unit(a),
            Rational => rational(e, f, a, false),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Atan => match fact {
            Nonnegative => a.ask(ExtendedNonnegative),
            Positive => a.ask(ExtendedPositive),
            Real => a.ask(ExtendedReal),
            Zero => a.ask(Zero),
            Rational => rational(e, f, a, false),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Sinh | Fun::Tanh => match fact {
            ExtendedReal => yes(ExtendedReal).then_some(true),
            Real => (yes(Real) || imaginary_free(a)).then_some(true),
            Finite if f == Fun::Sinh => a.ask(Finite),
            Finite => (yes(ExtendedReal) || !a.has_symbols()).then_some(true),
            Positive | Negative => yes(ExtendedReal).then(|| a.ask(fact)).flatten(),
            Zero => yes(Zero).then_some(true),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Cosh => match fact {
            Finite => a.ask(Finite),
            Real => (yes(Real) || yes(Imaginary) || imaginary_free(a)).then_some(true),
            Positive | Nonnegative => imaginary_free(a).then_some(true),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Asinh => match fact {
            ExtendedReal => a.ask(ExtendedReal),
            Finite => a.ask(Finite),
            Zero => a.ask(Zero),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Acosh => match fact {
            ExtendedReal => and3([a.ask(ExtendedReal), shifted(a, -1).ask(ExtendedNonnegative)]),
            Finite => a.ask(Finite),
            Zero => (shifted(a, -1).ask(Zero) == Some(true)).then_some(true),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Atanh => match fact {
            ExtendedReal => {
                and3([a.ask(ExtendedReal), add_all([Expr::one(), mul_all([Expr::int(-1), a.clone()])]).ask(Nonnegative), shifted(a, 1).ask(Nonnegative)])
            }
            Finite => not3(or3([shifted(a, -1).ask(Zero), shifted(a, 1).ask(Zero)])),
            Zero => yes(Zero).then_some(true),
            Imaginary => a.ask(Imaginary),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Abs => match fact {
            ExtendedReal | ExtendedNonnegative => Some(true),
            ExtendedNegative | Negative | Imaginary => Some(false),
            ExtendedNonzero | ExtendedPositive => not3(a.ask(Zero)),
            Zero => a.ask(Zero),
            Real => yes(Finite).then_some(true),
            Integer | Rational | Even | Odd => yes(ExtendedReal).then(|| a.ask(fact)).flatten(),
            Algebraic => a.ask(Algebraic),
            _ => None,
        },
        Fun::Sign => match fact {
            Complex | Finite => Some(true),
            Infinite => Some(false),
            Imaginary => a.ask(Imaginary),
            Integer => a.ask(ExtendedReal),
            Nonnegative => yes(Nonnegative).then_some(true),
            Nonpositive => yes(Nonpositive).then_some(true),
            Zero => a.ask(Zero),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
        Fun::Floor | Fun::Ceiling => match fact {
            Finite => a.ask(Finite),
            Real | Integer => a.ask(Real),
            Negative | Nonnegative if f == Fun::Floor => a.ask(fact),
            Positive | Nonpositive if f == Fun::Ceiling => a.ask(fact),
            ExtendedPositive => constant_sign(e, true),
            ExtendedNegative => constant_sign(e, false),
            _ => None,
        },
    }
}
