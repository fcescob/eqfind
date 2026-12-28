use std::hash::Hasher;

use eqfind_core::{Expr, Fun as Known, Node};
use rustc_hash::FxHasher;

use crate::{cost, elementary};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Fun {
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Asin,
    Atan,
    Tanh,
    Abs,
}

impl Fun {
    pub fn apply(self, x: f64) -> f64 {
        match self {
            Fun::Exp => x.exp(),
            Fun::Log => x.ln(),
            Fun::Sin => x.sin(),
            Fun::Cos => x.cos(),
            Fun::Tan => x.tan(),
            Fun::Asin => x.asin(),
            Fun::Atan => x.atan(),
            Fun::Tanh => x.tanh(),
            Fun::Abs => x.abs(),
        }
    }

    pub fn apply_all(self, values: &mut [f64]) {
        match self {
            Fun::Exp => elementary::exp(values),
            Fun::Log => elementary::ln(values),
            Fun::Sin => elementary::sin(values),
            Fun::Cos => elementary::cos(values),
            _ => values.iter_mut().for_each(|v| *v = self.apply(*v)),
        }
    }

    pub fn slope(self, x: f64, value: f64) -> f64 {
        match self {
            Fun::Exp => value,
            Fun::Log => 1. / x,
            Fun::Sin => x.cos(),
            Fun::Cos => -x.sin(),
            Fun::Tan => 1. + value * value,
            Fun::Asin => (1. - x * x).sqrt().recip(),
            Fun::Atan => 1. / (1. + x * x),
            Fun::Tanh => 1. - value * value,
            Fun::Abs => x.signum(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Term {
    Var(usize),
    Sum(Sum),
    Prod(Vec<(Term, f64)>),
    Fun(Fun, Box<Term>),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Sum {
    pub terms: Vec<(f64, Term)>,
    pub offset: f64,
}

pub(crate) fn power(x: f64, p: f64) -> f64 {
    if p == 1. {
        x
    } else if p == -1. {
        1. / x
    } else if p == 2. {
        x * x
    } else if p == 0.5 {
        x.sqrt()
    } else if p == -0.5 {
        1. / x.sqrt()
    } else if p == 3. {
        x * x * x
    } else if p == -2. {
        1. / (x * x)
    } else if p == 1.5 {
        x * x.sqrt()
    } else if p == -1.5 {
        1. / (x * x.sqrt())
    } else if p == 4. {
        (x * x) * (x * x)
    } else if p.fract() == 0. {
        x.powi(p as i32)
    } else if (2. * p).fract() == 0. {
        x.sqrt().powi((2. * p) as i32)
    } else if (4. * p).fract() == 0. {
        x.sqrt().sqrt().powi((4. * p) as i32)
    } else {
        (p * x.ln()).exp()
    }
}

fn simple(value: impl Fn() -> f64) -> Option<Expr> {
    let value = value();
    if value.is_finite() && cost::fraction(value.abs()).is_some() { cost::closed(value) } else { None }
}

fn mix(parts: &[u64]) -> u64 {
    let mut hash = FxHasher::default();
    for &part in parts {
        hash.write_u64(part);
    }
    hash.finish().rotate_left(23) ^ 0x9e37_79b9_7f4a_7c15
}

impl Term {
    pub fn key(&self) -> u64 {
        match self {
            Term::Var(i) => mix(&[1, *i as u64]),
            Term::Fun(f, a) => mix(&[2, *f as u64, a.key()]),
            Term::Prod(factors) => mix(&[3, factors.iter().fold(0, |k, (b, p)| k ^ mix(&[b.key(), p.to_bits()]))]),
            Term::Sum(s) => s.key(),
        }
    }

    fn scaled(&self, c: f64) -> Option<Expr> {
        let k = simple(|| c.abs().ln())?;
        let sign = if c < 0. { Expr::int(-1) } else { Expr::one() };
        match self {
            Term::Fun(Fun::Exp, a) => Some(sign * (a.expr() + k).exp()),
            Term::Prod(factors) => {
                let at = factors.iter().position(|(b, p)| *p == 1. && matches!(b, Term::Fun(Fun::Exp, _)))?;
                let Term::Fun(_, a) = &factors[at].0 else { return None };
                let rest = factors.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, f)| f.clone()).collect();
                Some(sign * (a.expr() + k).exp() * Term::Prod(rest).expr())
            }
            _ => None,
        }
    }

    pub fn cost(&self, d: usize) -> f64 {
        match self {
            Term::Var(_) => cost::variable(d),
            Term::Fun(f, a) => cost::function(*f) + a.cost(d),
            Term::Prod(factors) => {
                let bare = factors.iter().all(|(_, p)| *p < 0.);
                (factors.len() - 1) as f64 * cost::TIMES
                    + if bare { cost::RECIPROCAL } else { 0. }
                    + factors.iter().map(|(b, p)| b.cost(d) + cost::power(*p)).sum::<f64>()
            }
            Term::Sum(s) => s.cost(d),
        }
    }

    fn expr(&self) -> Expr {
        match self {
            Term::Var(i) => Expr::sym(*i),
            Term::Sum(s) => s.expr(),
            Term::Prod(factors) => Expr::product(factors.iter().map(|(b, p)| if *p == 1. { b.expr() } else { b.expr().pow(&cost::symbol(*p)) })),
            Term::Fun(f, a) => {
                let known = match f {
                    Fun::Exp => Known::Exp,
                    Fun::Log => Known::Log,
                    Fun::Sin => Known::Sin,
                    Fun::Cos => Known::Cos,
                    Fun::Tan => Known::Tan,
                    Fun::Asin => Known::Asin,
                    Fun::Atan => Known::Atan,
                    Fun::Tanh => Known::Tanh,
                    Fun::Abs => Known::Abs,
                };
                a.expr().apply(known)
            }
        }
    }

    fn parse(e: &Expr) -> Option<Term> {
        Some(match e.node() {
            Node::Sym(s) => Term::Var(s.input()?),
            _ if e.is_constant() => Term::Sum(Sum::constant(e.to_f64())),
            Node::Add(args) => Term::Sum(Sum { terms: args.iter().map(|a| Some((1., Term::parse(a)?))).collect::<Option<_>>()?, offset: 0. }),
            Node::Mul(args) => Term::Prod(args.iter().map(|a| Some((Term::parse(a)?, 1.))).collect::<Option<_>>()?),
            Node::Pow(b, p) if p.is_constant() => Term::Prod(vec![(Term::parse(b)?, p.to_f64())]),
            Node::Fun(f, a) => {
                let f = match f {
                    Known::Exp => Fun::Exp,
                    Known::Log => Fun::Log,
                    Known::Sin => Fun::Sin,
                    Known::Cos => Fun::Cos,
                    Known::Tan => Fun::Tan,
                    Known::Asin | Known::Acos => Fun::Asin,
                    Known::Atan => Fun::Atan,
                    Known::Tanh => Fun::Tanh,
                    Known::Abs => Fun::Abs,
                    _ => return None,
                };
                let term = Term::Fun(f, Box::new(Term::parse(a)?));
                if matches!(e.node(), Node::Fun(Known::Acos, _)) {
                    return Some(Term::Sum(Sum { terms: vec![(-1., term)], offset: std::f64::consts::FRAC_PI_2 }));
                }
                term
            }
            _ => return None,
        })
    }

    pub fn canonical(self) -> Sum {
        match self {
            Term::Var(_) => Sum { terms: vec![(1., self)], offset: 0. },
            Term::Sum(s) => s.canonical(),
            Term::Prod(factors) => product(factors),
            Term::Fun(f, a) => function(f, a.canonical()),
        }
    }
}

impl From<Term> for Sum {
    fn from(term: Term) -> Sum {
        Sum { terms: vec![(1., term)], offset: 0. }
    }
}

impl Sum {
    pub fn constant(offset: f64) -> Sum {
        Sum { terms: Vec::new(), offset }
    }

    pub fn parse(e: &Expr) -> Option<Sum> {
        Some(Term::parse(e)?.canonical())
    }

    pub fn key(&self) -> u64 {
        mix(&[4, self.offset.to_bits(), self.terms.iter().fold(0, |k, (c, t)| k ^ mix(&[c.to_bits(), t.key()]))])
    }

    pub fn cost(&self, d: usize) -> f64 {
        self.terms.len().saturating_sub(1) as f64 * cost::PLUS + self.terms.iter().map(|(_, t)| t.cost(d)).sum::<f64>()
    }

    pub fn expr(&self) -> Expr {
        let mut offset = cost::closed(self.offset);
        let mut parts = Vec::with_capacity(self.terms.len() + 1);
        for (c, t) in &self.terms {
            if offset.is_none()
                && let Term::Fun(Fun::Log, a) = t
                && let Some(k) = simple(|| (self.offset / c).exp())
            {
                parts.push(cost::symbol(*c) * (k * a.expr()).log());
                offset = Some(Expr::zero());
                continue;
            }
            parts.push(match cost::closed(*c) {
                Some(c) => c * t.expr(),
                None => t.scaled(*c).unwrap_or_else(|| Expr::float(*c) * t.expr()),
            });
        }
        parts.push(offset.unwrap_or_else(|| Expr::float(self.offset)));
        Expr::sum(parts)
    }

    pub fn term(mut self) -> Term {
        if self.offset == 0. && self.terms.len() == 1 && self.terms[0].0 == 1. { self.terms.swap_remove(0).1 } else { Term::Sum(self) }
    }

    fn add(&mut self, scale: f64, other: Sum) {
        self.offset += scale * other.offset;
        for (c, t) in other.terms {
            let key = t.key();
            match self.terms.iter().position(|(_, u)| u.key() == key) {
                Some(i) => {
                    let total = self.terms[i].0 + scale * c;
                    if total.abs() <= 1e-14 * self.terms[i].0.abs() {
                        self.terms.remove(i);
                    } else {
                        self.terms[i].0 = total;
                    }
                }
                None if scale * c != 0. => self.terms.push((scale * c, t)),
                None => {}
            }
        }
    }

    pub fn canonical(self) -> Sum {
        let mut out = Sum::constant(self.offset);
        for (c, t) in self.terms {
            out.add(c, t.canonical());
        }
        out
    }

    fn monic(&mut self, signed: bool) -> f64 {
        let lead = if signed { self.terms[0].0 } else { self.terms[0].0.abs() };
        for (c, _) in &mut self.terms {
            *c /= lead;
        }
        self.offset /= lead;
        lead
    }
}

fn product(factors: Vec<(Term, f64)>) -> Sum {
    let mut scale = 1.;
    let mut out: Vec<(Term, f64)> = Vec::new();
    let mut exponent = Sum::default();
    fn push(out: &mut Vec<(Term, f64)>, exponent: &mut Sum, base: Term, p: f64) {
        match base {
            Term::Fun(Fun::Exp, a) => exponent.add(p, a.canonical()),
            Term::Prod(inner) if p.fract() == 0. => {
                for (b, q) in inner {
                    push(out, exponent, b, q * p);
                }
            }
            base => {
                let key = base.key();
                match out.iter().position(|(b, _)| b.key() == key) {
                    Some(i) => {
                        out[i].1 += p;
                        if out[i].1 == 0. {
                            out.remove(i);
                        }
                    }
                    None => out.push((base, p)),
                }
            }
        }
    }
    for (base, p) in factors {
        if p == 0. {
            continue;
        }
        let mut base = base.canonical();
        if base.terms.is_empty() {
            scale *= power(base.offset, p);
            continue;
        }
        scale *= power(base.monic(p.fract() == 0.), p);
        push(&mut out, &mut exponent, base.term(), p);
    }
    if !exponent.terms.is_empty() || exponent.offset != 0. {
        scale *= exponent.offset.exp();
        exponent.offset = 0.;
        if !exponent.terms.is_empty() {
            out.push((Term::Fun(Fun::Exp, Box::new(exponent.term())), 1.));
        }
    }
    let term = match out.len() {
        0 => return Sum::constant(scale),
        1 if out[0].1 == 1. => out.swap_remove(0).0,
        _ => Term::Prod(out),
    };
    let mut sum = Sum::default();
    match term {
        Term::Sum(s) => sum.add(scale, s),
        term => sum.terms.push((scale, term)),
    }
    sum
}

fn function(f: Fun, mut a: Sum) -> Sum {
    if a.terms.is_empty() {
        return Sum::constant(f.apply(a.offset));
    }
    let wrap = |scale: f64, a: Sum, offset: f64| Sum { terms: vec![(scale, Term::Fun(f, Box::new(a.term())))], offset };
    match f {
        Fun::Exp => {
            let scale = a.offset.exp();
            a.offset = 0.;
            wrap(scale, a, 0.)
        }
        Fun::Log => {
            let offset = a.monic(false).ln();
            if a.offset == 0.
                && a.terms.len() == 1
                && a.terms[0].0 == 1.
                && let Term::Prod(factors) = &mut a.terms[0].1
                && factors.len() == 1
                && factors[0].1.fract() != 0.
            {
                let (base, p) = factors.swap_remove(0);
                return wrap(p, base.canonical(), offset);
            }
            wrap(1., a, offset)
        }
        Fun::Abs => {
            let scale = a.monic(true).abs();
            wrap(scale, a, 0.)
        }
        Fun::Sin | Fun::Cos | Fun::Tan | Fun::Asin | Fun::Atan | Fun::Tanh => {
            let flip = a.terms[0].0 < 0.;
            if flip {
                a.offset = -a.offset;
                for (c, _) in &mut a.terms {
                    *c = -*c;
                }
            }
            wrap(if flip && f != Fun::Cos { -1. } else { 1. }, a, 0.)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x(i: usize) -> Term {
        Term::Var(i)
    }

    #[test]
    fn scales_leave_powers_logarithms_and_exponentials() {
        let inner = Term::Sum(Sum { terms: vec![(3., x(0))], offset: 6. });
        let law = Sum { terms: vec![(2., Term::Prod(vec![(inner.clone(), 2.)]))], offset: 0. }.canonical();
        assert_eq!(law.expr().to_string(), "18*(x0 + 2)**2");
        let law = Term::Fun(Fun::Log, Box::new(inner.clone())).canonical();
        assert!((law.offset - 3_f64.ln()).abs() < 1e-15 && law.terms[0].0 == 1.);
        let law = Term::Fun(Fun::Exp, Box::new(inner)).canonical();
        assert!((law.terms[0].0 - 6_f64.exp()).abs() < 1e-12 && law.offset == 0.);
    }

    #[test]
    fn equal_factors_and_terms_merge() {
        let law = Sum { terms: vec![(1., Term::Prod(vec![(x(0), 1.), (x(1), -1.), (x(0), 1.)])), (2., x(1)), (-2., x(1))], offset: 1. }.canonical();
        assert_eq!(law.expr().to_string(), "x0**2/x1 + 1");
        let a = Term::Prod(vec![(x(0), 1.), (x(1), 2.)]);
        let b = Term::Prod(vec![(x(1), 2.), (x(0), 1.)]);
        assert_eq!(a.key(), b.key());
    }

    #[test]
    fn a_fractional_power_keeps_the_sign_of_its_argument() {
        let inner = Term::Sum(Sum { terms: vec![(-1., x(0))], offset: 2. });
        let law = Term::Prod(vec![(inner, 0.5)]).canonical();
        assert_eq!(law.expr().to_string(), "sqrt(2 - x0)");
    }
}
