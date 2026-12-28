use crate::cost;
use crate::law::{Fun, Sum, Term};

pub(crate) struct Site<'a> {
    pub node: usize,
    pub slots: std::ops::Range<usize>,
    pub coefficient: Option<usize>,
    pub term: &'a Term,
}

pub(crate) fn sites(law: &Sum) -> Vec<Site<'_>> {
    let mut walk = Walk::default();
    walk.sum(law);
    walk.sites
}

#[derive(Default)]
struct Walk<'a> {
    node: usize,
    slot: usize,
    sites: Vec<Site<'a>>,
}

impl<'a> Walk<'a> {
    fn sum(&mut self, s: &'a Sum) {
        for (_, t) in &s.terms {
            self.slot += 1;
            self.term(t, Some(self.slot - 1));
        }
        self.slot += 1;
    }

    fn term(&mut self, t: &'a Term, coefficient: Option<usize>) {
        let start = self.slot;
        match t {
            Term::Var(_) => {}
            Term::Sum(s) => self.sum(s),
            Term::Prod(factors) => {
                for (b, _) in factors {
                    self.slot += 1;
                    self.term(b, None);
                }
            }
            Term::Fun(_, a) => self.term(a, None),
        }
        self.sites.push(Site { node: self.node, slots: start..self.slot, coefficient, term: t });
        self.node += 1;
    }
}

pub(crate) fn rewrite(law: &Sum, node: usize, new: &mut dyn FnMut(&Term) -> Term) -> Sum {
    fn sum(s: &Sum, at: &mut usize, node: usize, new: &mut dyn FnMut(&Term) -> Term) -> Sum {
        Sum { terms: s.terms.iter().map(|(c, t)| (*c, term(t, at, node, new))).collect(), offset: s.offset }
    }
    fn term(t: &Term, at: &mut usize, node: usize, new: &mut dyn FnMut(&Term) -> Term) -> Term {
        let out = match t {
            Term::Var(i) => Term::Var(*i),
            Term::Sum(s) => Term::Sum(sum(s, at, node, new)),
            Term::Prod(factors) => Term::Prod(factors.iter().map(|(b, p)| (term(b, at, node, new), *p)).collect()),
            Term::Fun(f, a) => Term::Fun(*f, Box::new(term(a, at, node, new))),
        };
        *at += 1;
        if *at - 1 == node { new(t) } else { out }
    }
    let mut at = 0;
    sum(law, &mut at, node, new)
}

pub(crate) fn affine(scale: f64, t: Term, offset: f64) -> Term {
    Term::Sum(Sum { terms: vec![(scale, t)], offset })
}

pub(crate) const FREE: f64 = 1e-9;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Change {
    Add,
    Grow,
    Times,
    Swap,
}

pub(crate) struct Move {
    pub law: usize,
    pub level: usize,
    pub node: Option<usize>,
    pub change: Change,
    pub cost: f64,
}

impl Move {
    pub fn apply(&self, law: &Sum, f: Term, c: f64) -> Sum {
        let Some(node) = self.node else {
            let mut law = law.clone();
            law.terms.push((c, f));
            return law;
        };
        rewrite(law, node, &mut |t| {
            let (t, f) = (t.clone(), f.clone());
            match self.change {
                Change::Add => Term::Sum(Sum { terms: vec![(1., t), (c, f)], offset: FREE }),
                Change::Grow => Term::Prod(vec![(t, 1.), (affine(c, f, 1.), 1.)]),
                Change::Times => affine(c, Term::Prod(vec![(t, 1.), (f, 1.)]), 0.),
                Change::Swap => affine(c, f, 0.),
            }
        })
    }
}

pub(crate) fn shorter(law: &Sum) -> Vec<Sum> {
    let without = |s: &Sum, k: usize| {
        let mut s = s.clone();
        s.terms.remove(k);
        s
    };
    let mut out = Vec::new();
    if law.terms.len() > 1 {
        out.extend((0..law.terms.len()).map(|k| without(law, k)));
    }
    for site in sites(law) {
        let parts = match site.term {
            Term::Var(_) => 0,
            Term::Fun(..) => 1,
            Term::Prod(f) => f.len(),
            Term::Sum(s) => s.terms.len() + usize::from(s.offset != 0.),
        };
        for k in 0..parts {
            out.push(rewrite(law, site.node, &mut |t| match t {
                Term::Var(i) => Term::Var(*i),
                Term::Fun(_, a) => (**a).clone(),
                Term::Prod(f) if f.len() == 1 => f[0].0.clone(),
                Term::Prod(f) => {
                    let mut f = f.clone();
                    f.remove(k);
                    Term::Prod(f)
                }
                Term::Sum(s) if k < s.terms.len() && s.terms.len() > 1 => Term::Sum(without(s, k)),
                Term::Sum(s) => Term::Sum(Sum { terms: s.terms.clone(), offset: 0. }),
            }));
        }
    }
    out
}

pub(crate) fn shifted(law: &Sum) -> Vec<Sum> {
    let sites = sites(law);
    let idle: Vec<usize> = sites.iter().filter(|s| matches!(s.term, Term::Fun(Fun::Exp, _))).map(|s| s.node - 1).collect();
    sites
        .iter()
        .filter(|s| s.coefficient.is_none() && !idle.contains(&s.node))
        .filter(|s| !matches!(s.term, Term::Sum(s) if s.offset != 0.))
        .map(|s| rewrite(law, s.node, &mut |t| affine(1., t.clone(), FREE)))
        .collect()
}

pub(crate) fn dressed(law: &Sum, positive: &[usize]) -> Vec<Sum> {
    let mut out = Vec::new();
    for site in sites(law) {
        let held: Vec<usize> = match site.term {
            Term::Var(i) => vec![*i],
            Term::Prod(f) => f.iter().filter_map(|(b, _)| if let Term::Var(i) = b { Some(*i) } else { None }).collect(),
            _ => continue,
        };
        if held.is_empty() || positive.iter().all(|j| held.contains(j)) {
            continue;
        }
        out.push(rewrite(law, site.node, &mut |t| {
            let mut factors = if let Term::Prod(f) = t { f.clone() } else { vec![(t.clone(), 1.)] };
            for (b, p) in &mut factors {
                if matches!(b, Term::Var(i) if positive.contains(i)) {
                    *p += 1e-6;
                }
            }
            factors.extend(positive.iter().filter(|j| !held.contains(j)).map(|&j| (Term::Var(j), 1e-3)));
            Term::Prod(factors)
        }));
    }
    out
}

pub(crate) fn turned(law: &Sum) -> Vec<Sum> {
    let mut out = Vec::new();
    for site in sites(law) {
        let Term::Fun(f @ (Fun::Sin | Fun::Cos), a) = site.term else { continue };
        let Term::Sum(a) = a.as_ref() else { continue };
        if a.offset == 0. {
            continue;
        }
        for k in [-4_i32, -3, -2, -1, 1, 2, 3, 4] {
            let quarter = (k + i32::from(*f == Fun::Sin)).rem_euclid(4) as usize;
            let (g, sign) = [(Fun::Cos, 1.), (Fun::Sin, 1.), (Fun::Cos, -1.), (Fun::Sin, -1.)][quarter];
            let arg = Sum { terms: a.terms.clone(), offset: a.offset + f64::from(k) * std::f64::consts::FRAC_PI_2 };
            out.push(rewrite(law, site.node, &mut |_| affine(sign, Term::Fun(g, Box::new(Term::Sum(arg.clone()))), 0.)));
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Shape {
    Fun(Fun),
    Power(f64),
}

impl Shape {
    pub const ALL: [Shape; 14] = [
        Shape::Fun(Fun::Exp),
        Shape::Fun(Fun::Log),
        Shape::Fun(Fun::Sin),
        Shape::Fun(Fun::Cos),
        Shape::Fun(Fun::Tanh),
        Shape::Fun(Fun::Abs),
        Shape::Fun(Fun::Tan),
        Shape::Fun(Fun::Asin),
        Shape::Fun(Fun::Atan),
        Shape::Power(2.),
        Shape::Power(0.5),
        Shape::Power(-0.5),
        Shape::Power(-1.),
        Shape::Power(-2.),
    ];

    pub fn apply(self, x: f64) -> f64 {
        match self {
            Shape::Fun(f) => f.apply(x),
            Shape::Power(p) => crate::law::power(x, p),
        }
    }

    pub fn slope(self, x: f64, value: f64) -> f64 {
        match self {
            Shape::Fun(f) => f.slope(x, value),
            Shape::Power(p) => p * value / x,
        }
    }

    pub fn cost(self) -> f64 {
        match self {
            Shape::Fun(f) => cost::function(f),
            Shape::Power(p) => cost::power(p),
        }
    }

    pub fn term(self, arg: Term) -> Term {
        match self {
            Shape::Fun(f) => Term::Fun(f, Box::new(arg)),
            Shape::Power(p) => Term::Prod(vec![(arg, p)]),
        }
    }

    pub fn frame(self, lo: f64, hi: f64) -> (f64, f64) {
        match self {
            Shape::Fun(Fun::Log) | Shape::Power(0.5 | -0.5 | -1. | -2.) if lo <= 0. => (1., 0.2 * (hi - lo) - lo),
            Shape::Fun(Fun::Log) | Shape::Power(_) => (1., 0.),
            Shape::Fun(Fun::Abs) => (1., if lo < 0. && hi > 0. { 0. } else { -0.5 * (lo + hi) }),
            Shape::Fun(Fun::Asin) if lo < -1. || hi > 1. => (1.8 / (hi - lo), -0.9 * (hi + lo) / (hi - lo)),
            Shape::Fun(Fun::Asin) => (1., 0.),
            Shape::Fun(_) => ((1. / (hi - lo)).min(1.), 0.),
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
    fn a_quarter_turn_changes_the_formula_and_not_the_law() {
        let wave = Term::Fun(Fun::Sin, Box::new(affine(1., x(0), 0.3)));
        let law = Sum { terms: vec![(2., wave), (1., x(1))], offset: 0. };
        let turned = turned(&law);
        assert_eq!(turned.len(), 8);
        for other in turned {
            for point in [[0.2, 1.], [-2., 0.4], [5., -3.]] {
                assert!((other.clone().canonical().expr().eval_at(&point) - law.expr().eval_at(&point)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn every_part_can_be_left_out() {
        let root = Term::Prod(vec![(affine(1., x(0), 1.), 0.5), (x(1), 1.)]);
        let law = Sum { terms: vec![(1., root), (1., x(2))], offset: 0. };
        let texts: Vec<String> = shorter(&law).into_iter().map(|l| l.canonical().expr().to_string()).collect();
        for text in ["x2", "x1*sqrt(x0 + 1)", "x1 + x2", "x2 + sqrt(x0 + 1)", "sqrt(x0)*x1 + x2"] {
            assert!(texts.iter().any(|t| t == text), "{text}: {texts:?}");
        }
    }
}
