use std::collections::BTreeMap;
use std::ops::{Add, Mul, Neg, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use eqfind_core::{Expr, Node, Num, Sym};

pub mod regular;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Poly {
    gens: Vec<Sym>,
    terms: BTreeMap<Vec<u32>, BigRational>,
}

impl Poly {
    fn zero(gens: &[Sym]) -> Poly {
        Poly { gens: gens.to_vec(), terms: BTreeMap::new() }
    }

    fn constant(gens: &[Sym], c: BigRational) -> Poly {
        let mut p = Poly::zero(gens);
        if !c.is_zero() {
            p.terms.insert(vec![0; gens.len()], c);
        }
        p
    }

    fn generator(gens: &[Sym], i: usize) -> Poly {
        let mut monomial = vec![0; gens.len()];
        monomial[i] = 1;
        let mut p = Poly::zero(gens);
        p.terms.insert(monomial, BigRational::one());
        p
    }

    pub fn from_expr(expr: &Expr, gens: &[Sym]) -> Option<Poly> {
        if expr.has_float() || expr.has_special() {
            return None;
        }
        build(expr, gens).or_else(|| build(&expr.expand(), gens))
    }

    #[cfg(test)]
    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.terms.len()
    }

    #[cfg(test)]
    fn coefficient(&self, monomial: &[u32]) -> BigRational {
        self.terms.get(monomial).cloned().unwrap_or_else(BigRational::zero)
    }

    #[cfg(test)]
    fn total_degree(&self) -> u32 {
        self.terms.keys().map(|m| m.iter().sum()).max().unwrap_or(0)
    }

    #[cfg(test)]
    fn degree(&self, i: usize) -> u32 {
        self.terms.keys().map(|m| m[i]).max().unwrap_or(0)
    }

    fn check(&self, other: &Poly) {
        assert_eq!(self.gens, other.gens, "polynomials over different generators");
    }

    fn accumulate(&mut self, monomial: Vec<u32>, c: BigRational) {
        use std::collections::btree_map::Entry;
        match self.terms.entry(monomial) {
            Entry::Vacant(slot) => {
                slot.insert(c);
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += c;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }

    fn add(&self, other: &Poly) -> Poly {
        self.check(other);
        let mut out = self.clone();
        for (m, c) in &other.terms {
            out.accumulate(m.clone(), c.clone());
        }
        out
    }

    fn sub(&self, other: &Poly) -> Poly {
        self.check(other);
        let mut out = self.clone();
        for (m, c) in &other.terms {
            out.accumulate(m.clone(), -c);
        }
        out
    }

    fn neg(&self) -> Poly {
        Poly { gens: self.gens.clone(), terms: self.terms.iter().map(|(m, c)| (m.clone(), -c)).collect() }
    }

    fn scale(&self, factor: &BigRational) -> Poly {
        if factor.is_zero() {
            return Poly::zero(&self.gens);
        }
        Poly { gens: self.gens.clone(), terms: self.terms.iter().map(|(m, c)| (m.clone(), c * factor)).collect() }
    }

    fn mul(&self, other: &Poly) -> Poly {
        self.check(other);
        let mut out = Poly::zero(&self.gens);
        for (m, c) in &self.terms {
            for (n, d) in &other.terms {
                out.accumulate(m.iter().zip(n).map(|(a, b)| a + b).collect(), c * d);
            }
        }
        out
    }

    fn pow(&self, exponent: u32) -> Poly {
        let mut acc = Poly::constant(&self.gens, BigRational::one());
        let mut base = self.clone();
        let mut n = exponent;
        while n > 0 {
            if n & 1 == 1 {
                acc = acc.mul(&base);
            }
            n >>= 1;
            if n > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }

    pub fn to_expr(&self) -> Option<Expr> {
        let symbols: Vec<Expr> = self.gens.iter().map(|g| Expr::symbol(&g.name())).collect();
        let mut terms = Vec::with_capacity(self.terms.len());
        for (m, c) in &self.terms {
            let coefficient = Expr::rat(c.numer().to_i128()?, c.denom().to_i128()?);
            let powers = symbols.iter().zip(m).filter(|(_, e)| **e != 0).map(|(s, e)| s.powi(i64::from(*e)));
            terms.push(Expr::product(std::iter::once(coefficient).chain(powers)));
        }
        Some(Expr::sum(terms))
    }
}

fn build(e: &Expr, gens: &[Sym]) -> Option<Poly> {
    match e.node() {
        Node::Num(Num::Rat(r)) => Some(Poly::constant(gens, BigRational::new(BigInt::from(r.numer()), BigInt::from(r.denom())))),
        Node::Sym(s) => gens.iter().position(|g| g == s).map(|i| Poly::generator(gens, i)),
        Node::Add(args) => {
            let mut acc = Poly::zero(gens);
            for a in args.iter() {
                acc = acc.add(&build(a, gens)?);
            }
            Some(acc)
        }
        Node::Mul(args) => {
            let mut acc = Poly::constant(gens, BigRational::one());
            for a in args.iter() {
                acc = acc.mul(&build(a, gens)?);
            }
            Some(acc)
        }
        Node::Pow(b, x) => {
            let k = u32::try_from(x.as_int()?).ok()?;
            Some(build(b, gens)?.pow(k))
        }
        _ => None,
    }
}

impl Add for &Poly {
    type Output = Poly;
    fn add(self, other: &Poly) -> Poly {
        Poly::add(self, other)
    }
}

impl Sub for &Poly {
    type Output = Poly;
    fn sub(self, other: &Poly) -> Poly {
        Poly::sub(self, other)
    }
}

impl Mul for &Poly {
    type Output = Poly;
    fn mul(self, other: &Poly) -> Poly {
        Poly::mul(self, other)
    }
}

impl Neg for &Poly {
    type Output = Poly;
    fn neg(self) -> Poly {
        Poly::neg(self)
    }
}

#[cfg(test)]
mod tests {
    use eqfind_core::expr::parse;

    use super::*;

    fn poly(text: &str, gens: &[Sym]) -> Option<Poly> {
        Poly::from_expr(&parse(text).expect("formula"), gens)
    }

    #[test]
    fn arithmetic_degrees_and_round_trip() {
        let gens = [Sym(0), Sym(1)];
        let sum = poly("x0 + x1/2", &gens).expect("polynomial");
        let cube = sum.pow(3);
        assert_eq!(cube, poly("x0**3 + 3*x0**2*x1/2 + 3*x0*x1**2/4 + x1**3/8", &gens).expect("polynomial"));
        assert_eq!((cube.total_degree(), cube.degree(0), cube.degree(1), cube.len()), (3, 3, 3, 4));
        assert_eq!(cube.coefficient(&[1, 2]), BigRational::new(BigInt::from(3), BigInt::from(4)));
        assert!(cube.coefficient(&[2, 2]).is_zero());
        assert_eq!(Poly::from_expr(&cube.to_expr().expect("small coefficients"), &gens), Some(cube.clone()));
        assert!((&cube - &cube).is_zero());
        assert_eq!(&(&cube + &cube) - &cube, cube);
        assert_eq!(&(-&sum) * &sum, sum.pow(2).scale(&-BigRational::one()));
        assert_eq!(Poly::zero(&gens).total_degree(), 0);
        let big = poly("3*x0 + 1", &gens).expect("polynomial").pow(200);
        assert_eq!(big.coefficient(&[200, 0]).numer().bits(), 317);
        assert_eq!(big.to_expr(), None);
    }

    #[test]
    fn only_rational_polynomials_in_the_generators_convert() {
        let gens = [Sym(0)];
        for text in ["x0*x1", "pi*x0", "0.5*x0", "sqrt(x0)", "1/x0", "sin(x0)", "x0**x0", "2**x0", "sqrt(2)*x0"] {
            assert_eq!(poly(text, &gens), None, "{text}");
        }
        assert_eq!(poly("(sqrt(2) + x0)*(sqrt(2) - x0) + x0**2", &gens), Some(Poly::constant(&gens, BigRational::from(BigInt::from(2)))));
    }
}
