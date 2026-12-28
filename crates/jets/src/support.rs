use std::collections::BTreeMap;

use eqfind_core::{Expr, Node, Num};
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let b = &b[..a.len()];
    let mut acc = [0f64; 16];
    let ((xs, xt), (ys, yt)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..16 {
            acc[l] = x[l].mul_add(y[l], acc[l]);
        }
    }
    let ((xq, xr), (yq, yr)) = (xt.as_chunks::<4>(), yt.as_chunks::<4>());
    for (x, y) in xq.iter().zip(yq) {
        for l in 0..4 {
            acc[l] = x[l].mul_add(y[l], acc[l]);
        }
    }
    let mut tail = 0.;
    for (x, y) in xr.iter().zip(yr) {
        tail = x.mul_add(*y, tail);
    }
    for l in 0..8 {
        acc[l] += acc[l + 8];
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

#[inline]
pub fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = a.mul_add(xi, *yi);
    }
}

#[inline]
pub fn int_pow(x: f64, k: usize) -> f64 {
    match k {
        0 => 1.,
        1 => x,
        2 => x * x,
        _ => x.powf(k as f64),
    }
}

pub fn fsum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut kept = 0;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0. {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        partials.push(x);
    }
    let Some(mut hi) = partials.pop() else { return 0. };
    let mut lo = 0.;
    while let Some(y) = partials.pop() {
        let x = hi;
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0. {
            break;
        }
    }
    if let Some(&below) = partials.last()
        && ((lo < 0. && below < 0.) || (lo > 0. && below > 0.))
    {
        let y = lo * 2.;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    hi
}

type Poly = BTreeMap<Vec<u16>, BigInt>;

fn constant(c: BigInt, vars: usize) -> Poly {
    let mut p = Poly::new();
    if !c.is_zero() {
        p.insert(vec![0; vars], c);
    }
    p
}

fn add_scaled(acc: &mut Poly, p: &Poly, shift: &[u16], factor: &BigInt) {
    for (e, c) in p {
        let key: Vec<u16> = e.iter().zip(shift).map(|(a, b)| a + b).collect();
        let entry = acc.entry(key).or_insert_with(BigInt::zero);
        *entry += c * factor;
        if entry.is_zero() {
            let key: Vec<u16> = e.iter().zip(shift).map(|(a, b)| a + b).collect();
            acc.remove(&key);
        }
    }
}

fn mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::new();
    for (e, c) in a {
        add_scaled(&mut out, b, e, c);
    }
    out
}

fn sub(a: &Poly, b: &Poly) -> Poly {
    let mut out = a.clone();
    if let Some(first) = b.keys().next() {
        add_scaled(&mut out, b, &vec![0; first.len()], &-BigInt::one());
    }
    out
}

fn degree(p: &Poly, v: usize) -> u16 {
    p.keys().map(|e| e[v]).max().unwrap_or(0)
}

fn coefficient(p: &Poly, v: usize, k: u16) -> Poly {
    p.iter()
        .filter(|(e, _)| e[v] == k)
        .map(|(e, c)| {
            let mut e = e.clone();
            e[v] = 0;
            (e, c.clone())
        })
        .collect()
}

fn shifted(p: &Poly, v: usize, k: u16) -> Poly {
    p.iter()
        .map(|(e, c)| {
            let mut e = e.clone();
            e[v] += k;
            (e, c.clone())
        })
        .collect()
}

fn divide(a: &Poly, b: &Poly) -> Option<Poly> {
    let (lead, lead_c) = b.iter().next_back()?;
    let mut rest = a.clone();
    let mut out = Poly::new();
    while let Some((e, c)) = rest.iter().next_back().map(|(e, c)| (e.clone(), c.clone())) {
        if e.iter().zip(lead).any(|(x, y)| x < y) || !(&c % lead_c).is_zero() {
            return None;
        }
        let shift: Vec<u16> = e.iter().zip(lead).map(|(x, y)| x - y).collect();
        let factor = &c / lead_c;
        add_scaled(&mut rest, b, &shift, &-&factor);
        out.insert(shift, factor);
    }
    Some(out)
}

fn pseudo_remainder(f: &Poly, g: &Poly, v: usize) -> Poly {
    let dg = degree(g, v);
    let lead = coefficient(g, v, dg);
    let mut r = f.clone();
    while !r.is_empty() && degree(&r, v) >= dg {
        let dr = degree(&r, v);
        let top = coefficient(&r, v, dr);
        r = sub(&mul(&lead, &r), &shifted(&mul(&top, g), v, dr - dg));
    }
    r
}

fn content(p: &Poly, v: usize, vars: usize) -> Poly {
    let mut acc = Poly::new();
    for k in 0..=degree(p, v) {
        let c = coefficient(p, v, k);
        if !c.is_empty() {
            acc = gcd(&acc, &c, vars);
        }
    }
    acc
}

fn normalized(mut p: Poly) -> Poly {
    if p.values().next_back().is_some_and(Signed::is_negative) {
        p.values_mut().for_each(|c| *c = -&*c);
    }
    p
}

fn gcd(a: &Poly, b: &Poly, vars: usize) -> Poly {
    if a.is_empty() {
        return normalized(b.clone());
    }
    if b.is_empty() {
        return normalized(a.clone());
    }
    let Some(v) = (0..vars).find(|&v| degree(a, v) > 0 || degree(b, v) > 0) else {
        let g = a.values().chain(b.values()).fold(BigInt::zero(), |g, c| g.gcd(c));
        return constant(g, vars);
    };
    let (ca, cb) = (content(a, v, vars), content(b, v, vars));
    let common = gcd(&ca, &cb, vars);
    if degree(a, v) == 0 || degree(b, v) == 0 {
        return common;
    }
    let (Some(mut f), Some(mut g)) = (divide(a, &ca), divide(b, &cb)) else { return common };
    if degree(&f, v) < degree(&g, v) {
        std::mem::swap(&mut f, &mut g);
    }
    loop {
        let r = pseudo_remainder(&f, &g, v);
        if r.is_empty() {
            break;
        }
        if degree(&r, v) == 0 {
            return common;
        }
        let Some(primitive) = divide(&r, &content(&r, v, vars)) else { return common };
        f = std::mem::replace(&mut g, primitive);
    }
    normalized(mul(&common, &g))
}

type Monomial = (Vec<(usize, u16)>, BigInt, BigInt);

fn polynomial(e: &Expr, gens: &mut Vec<Expr>) -> Option<(Vec<Monomial>, BigInt)> {
    let terms: &[Expr] = match e.node() {
        Node::Add(args) => args,
        _ => std::slice::from_ref(e),
    };
    let mut out = Vec::with_capacity(terms.len());
    let mut denominator = BigInt::one();
    for term in terms {
        let (c, rest) = term.coeff_rest();
        let Num::Rat(c) = c else { return None };
        let factors: &[Expr] = match rest.node() {
            Node::Mul(args) => args,
            _ => std::slice::from_ref(&rest),
        };
        let mut powers = Vec::new();
        for factor in factors {
            if factor.is_one() {
                continue;
            }
            let (base, k) = match factor.node() {
                Node::Pow(b, x) => match x.as_int() {
                    Some(k) if k > 0 && k <= i64::from(u16::MAX) => (b.clone(), k as u16),
                    _ => (factor.clone(), 1),
                },
                Node::Num(_) => return None,
                _ => (factor.clone(), 1),
            };
            let at = gens.iter().position(|g| *g == base).unwrap_or_else(|| {
                gens.push(base);
                gens.len() - 1
            });
            powers.push((at, k));
        }
        let (p, q) = (BigInt::from(c.numer()), BigInt::from(c.denom()));
        denominator = denominator.lcm(&q);
        out.push((powers, p, q));
    }
    Some((out, denominator))
}

fn dense(terms: &[Monomial], denominator: &BigInt, vars: usize) -> Poly {
    let mut p = Poly::new();
    for (powers, numer, denom) in terms {
        let mut e = vec![0u16; vars];
        for &(at, k) in powers {
            e[at] += k;
        }
        let entry = p.entry(e).or_insert_with(BigInt::zero);
        *entry += numer * (denominator / denom);
    }
    p.retain(|_, c| !c.is_zero());
    p
}

fn expression(p: &Poly, gens: &[Expr]) -> Option<Expr> {
    let mut terms = Vec::with_capacity(p.len());
    for (e, c) in p {
        let factors = e.iter().zip(gens).filter(|(k, _)| **k > 0).map(|(&k, g)| g.powi(i64::from(k)));
        terms.push(Expr::int(c.to_i128()?) * Expr::product(factors));
    }
    Some(Expr::sum(terms))
}

pub fn cancel(e: &Expr) -> Expr {
    let (numer, denom) = e.numer_denom();
    let (numer, denom) = (numer.expand(), denom.expand());
    let mut gens = Vec::new();
    let (Some((p, dp)), Some((q, dq))) = (polynomial(&numer, &mut gens), polynomial(&denom, &mut gens)) else {
        return e.clone();
    };
    let vars = gens.len();
    if vars == 0 {
        return e.expand();
    }
    let (p, q) = (dense(&p, &dp, vars), dense(&q, &dq, vars));
    if p.is_empty() || q.is_empty() {
        return e.clone();
    }
    let g = gcd(&p, &q, vars);
    let (Some(p), Some(q)) = (divide(&p, &g), divide(&q, &g)) else { return e.clone() };
    let unit = dq.gcd(&dp);
    let (mut up, mut down) = (dq / &unit, dp / &unit);
    if q.values().next_back().is_some_and(Signed::is_negative) {
        (up, down) = (-up, -down);
    }
    let scale = |poly: &Poly, by: &BigInt| -> Poly { poly.iter().map(|(e, c)| (e.clone(), c * by)).collect() };
    match (expression(&scale(&p, &up), &gens), expression(&scale(&q, &down), &gens)) {
        (Some(top), Some(bottom)) => top / bottom,
        _ => e.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    fn agree(a: &Expr, b: &Expr) {
        for point in [[0.7, 1.3, -0.4], [1.9, 0.2, 2.5], [-1.1, 0.6, 0.9]] {
            let (x, y) = (a.eval_at(&point), b.eval_at(&point));
            assert!((x - y).abs() <= 1e-12 * y.abs().max(1.), "{a} = {x}, {b} = {y}");
        }
    }

    #[test]
    fn removes_common_factors() {
        for (text, expected) in [
            ("(x0**2 - x1**2)/(x0 - x1)", "x0 + x1"),
            ("(x0**2*x1 + x0*x1**2)/(2*x0*x1)", "(x0 + x1)/2"),
            ("x0*sin(x1)/(x0**2*sin(x1) + x0*sin(x1)*x2)", "1/(x0 + x2)"),
            ("(x0**3 + 3*x0**2*x1 + 3*x0*x1**2 + x1**3)/(x0**2 + 2*x0*x1 + x1**2)", "x0 + x1"),
            ("x1**2/(4*x0**2) + x2/x0", "(x1**2 + 4*x0*x2)/(4*x0**2)"),
            ("(x0*x1 + x0)/(x1**2 - 1) - 3/7", "(7*x0 - 3*x1 + 3)/(7*x1 - 7)"),
        ] {
            let (e, want) = (parse(text).unwrap(), parse(expected).unwrap());
            let got = cancel(&e);
            agree(&got, &want);
            let (_, denominator) = got.numer_denom();
            let (_, wanted) = want.numer_denom();
            assert_eq!(denominator.expand().count_ops(), wanted.expand().count_ops(), "{text} -> {got}");
        }
    }

    #[test]
    fn leaves_floats_alone() {
        let e = parse("(0.5*x0**2 - x0)/(x0)").unwrap();
        assert_eq!(cancel(&e), e);
    }

    #[test]
    fn sums_are_correctly_rounded() {
        assert_eq!(fsum([0.1; 10]), 1.);
        assert_eq!(fsum([1e100, 1., -1e100, 1e-100, 1e50, -1., -1e50]), 1e-100);
        assert_eq!(fsum([1., 1e-16, 1e-16]), 1.0000000000000002);
        assert_eq!(fsum(std::iter::empty()), 0.);
    }

    #[test]
    fn integer_powers_evaluate_correctly() {
        assert_eq!(int_pow(1.7, 0), 1.);
        assert_eq!(int_pow(1.7, 2), 1.7 * 1.7);
        assert_eq!(int_pow(1.7, 3), 1.7f64.powf(3.));
    }
}
