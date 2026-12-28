use eqfind_core::expr::{add_all, fun, limit_denominator, mul_all, neg, pow};
pub(crate) use eqfind_core::linalg::argsort_quick as argsort;
use eqfind_core::{Expr, Fun, Node, Num, Rat};
use eqfind_phase::similarity::number;

pub(crate) fn short(a: f64) -> Option<Expr> {
    if !a.is_finite() {
        return None;
    }
    if let Some(n) = limit_denominator(a, 256)
        && !n.is_zero()
        && (n.to_f64() - a).abs() < 2e-8 * a.abs()
    {
        return Some(Expr::num(Num::Rat(n)));
    }
    number(a, 0.).ok()
}

fn settle(e: &Expr) -> Expr {
    let rebuilt = match e.node() {
        Node::Add(args) | Node::Mul(args) => {
            let new: Vec<Expr> = args.iter().map(settle).collect();
            if new.iter().zip(args.iter()).all(|(a, b)| a == b) {
                e.clone()
            } else {
                let rebuilt = if e.is_add() { add_all(new.iter().cloned()) } else { mul_all(new.iter().cloned()) };
                if args.iter().zip(&new).any(|(old, new)| rebuilt == *old && old != new) {
                    return rebuilt;
                }
                rebuilt
            }
        }
        Node::Pow(base, exponent) => {
            let (b, x) = (settle(base), settle(exponent));
            if b == *base && x == *exponent {
                e.clone()
            } else {
                let rebuilt = pow(&b, &x);
                if (rebuilt == *base && *base != b) || (rebuilt == *exponent && *exponent != x) {
                    return rebuilt;
                }
                rebuilt
            }
        }
        Node::Fun(f, a) => {
            let inner = settle(a);
            if inner == *a {
                e.clone()
            } else {
                let rebuilt = fun(*f, &inner);
                if rebuilt == *a {
                    return rebuilt;
                }
                rebuilt
            }
        }
        _ => return e.clone(),
    };
    if rebuilt.is_mul() {
        let twice = neg(&neg(&rebuilt));
        if twice != rebuilt {
            return twice;
        }
    }
    rebuilt
}

pub(crate) fn absolute(e: &Expr) -> Expr {
    let settled = settle(e);
    let out = settled.abs();
    if !settled.is_mul() && matches!(out.node(), Node::Fun(Fun::Abs, a) if *a == settled) {
        return Expr::raw(Node::Fun(Fun::Abs, e.clone()));
    }
    out
}

pub(crate) fn count_ops(e: &Expr) -> usize {
    let negative = |e: &Expr| e.mul_args()[0].as_num().is_some_and(Num::is_negative);
    let mut ops = 0isize;
    let mut stack = vec![e.clone()];
    while let Some(mut a) = stack.pop() {
        match a.node() {
            Node::Num(Num::Rat(r)) => {
                if !r.is_one() {
                    ops += isize::from(r.is_negative()) + isize::from(r.denom() != 1);
                }
                continue;
            }
            Node::Mul(args) => {
                if negative(&a) {
                    ops += 1;
                    a = if args[0].as_rat() == Some(Rat::NEG_ONE) {
                        if args.len() == 2 { args[1].clone() } else { Expr::raw(Node::Mul(args[1..].into())) }
                    } else {
                        neg(&a)
                    };
                }
                let (n, d) = a.fraction();
                if let Some(whole) = n.as_rat().filter(|r| r.is_integer()) {
                    ops += 1 + isize::from(whole.is_negative());
                    stack.push(d);
                    continue;
                }
                if !d.is_one() {
                    if !d.as_rat().is_some_and(Rat::is_integer) {
                        stack.push(d);
                    }
                    ops += 1;
                    stack.push(n);
                    continue;
                }
            }
            Node::Add(args) => {
                let mut negatives = 0;
                for (i, t) in args.iter().enumerate() {
                    if negative(t) {
                        negatives += 1;
                        stack.push(neg(t));
                    } else {
                        stack.push(t.clone());
                    }
                    ops += isize::from(i > 0);
                }
                if negatives == args.len() {
                    ops += 1;
                }
                continue;
            }
            _ => {}
        }
        match a.node() {
            Node::Pow(b, x) if x.as_rat() == Some(Rat::NEG_ONE) => {
                ops += 1;
                stack.push(b.clone());
            }
            Node::E => ops += 1,
            Node::Pow(b, x) if matches!(b.node(), Node::E) => {
                ops += 1;
                stack.push(x.clone());
            }
            Node::Mul(args) => {
                ops += args.len() as isize - 1;
                stack.extend(args.iter().cloned());
            }
            Node::Pow(b, x) => {
                ops += 1;
                stack.push(b.clone());
                stack.push(x.clone());
            }
            Node::Fun(_, x) => {
                ops += 1;
                stack.push(x.clone());
            }
            _ => {}
        }
    }
    ops.max(0) as usize
}

fn pattern(v: &[f64]) -> Vec<u64> {
    let mut bits = vec![0u64; v.len().div_ceil(64)];
    let first = v[0] < 0.;
    for (k, a) in v.iter().enumerate() {
        if (*a < 0.) != first {
            let at = 8 * (k / 8) + 7 - k % 8;
            bits[at / 64] |= 1 << (at % 64);
        }
    }
    bits
}

fn bit_length(bits: &[u64]) -> usize {
    bits.iter().rposition(|w| *w != 0).map_or(0, |i| 64 * i + 64 - bits[i].leading_zeros() as usize)
}

pub(crate) fn sign_span(values: &[&[f64]], target: &[f64]) -> Option<Vec<bool>> {
    let words = (values.len() + 1).div_ceil(64);
    let mut pivots: Vec<(usize, Vec<u64>, Vec<u64>)> = Vec::new();
    let mut last = (Vec::new(), Vec::new());
    for (i, v) in values.iter().copied().chain(std::iter::once(target)).enumerate() {
        let mut bits = pattern(v);
        let mut mask = vec![0u64; words];
        mask[i / 64] |= 1 << (i % 64);
        loop {
            let h = bit_length(&bits);
            if h == 0 {
                break;
            }
            match pivots.iter().find(|p| p.0 == h) {
                None => {
                    pivots.push((h, bits.clone(), mask.clone()));
                    break;
                }
                Some((_, b, m)) => {
                    bits.iter_mut().zip(b).for_each(|(x, y)| *x ^= y);
                    mask.iter_mut().zip(m).for_each(|(x, y)| *x ^= y);
                }
            }
        }
        last = (bits, mask);
    }
    (bit_length(&last.0) == 0).then(|| (0..values.len()).map(|i| last.1[i / 64] >> (i % 64) & 1 == 1).collect())
}

pub(crate) fn round2_decimal(x: f64) -> f64 {
    if !x.is_finite() || x == 0. {
        return x;
    }
    format!("{x:.2}").parse().unwrap_or(x)
}

#[inline]
pub(crate) fn round2(x: f64) -> f64 {
    (x * 100.).round_ties_even() / 100.
}

pub(crate) fn peak(v: &[f64]) -> f64 {
    let mut top = 0f64;
    for a in v {
        if a.is_nan() {
            return f64::NAN;
        }
        top = top.max(a.abs());
    }
    top
}

pub(crate) fn range(v: &[f64]) -> (f64, f64) {
    v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &a| (lo.min(a), hi.max(a)))
}

#[inline]
pub(crate) fn sign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        x
    }
}

pub(crate) fn row_norm(v: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(v.iter().map(|a| a * a));
    eqfind_core::linalg::pairwise_sum(scratch).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_snaps_to_small_denominators_only() {
        assert_eq!(short(0.75).unwrap(), Expr::rat(3, 4));
        assert_eq!(short(1.0 / 255.0).unwrap(), Expr::rat(1, 255));
        assert_eq!(short(-8.07 + 1e-11).unwrap(), Expr::rat(-807, 100));
        assert!(short(0.123456).unwrap().is_float());
        assert!(short(0.).unwrap().is_float());
        assert!(short(f64::NAN).is_none() && short(f64::INFINITY).is_none());
    }

    #[test]
    fn sign_span_finds_the_factors_of_a_sign() {
        let a = [1., -2., 3., -4., 5., 6., -7., 8., 9., -1.];
        let b = [1., 2., -3., -4., 5., -6., 7., 8., -9., 1.];
        let ab: Vec<f64> = a.iter().zip(&b).map(|(p, q)| p * q).collect();
        assert_eq!(sign_span(&[&a, &b], &ab), Some(vec![true, true]));
        assert_eq!(sign_span(&[&a, &b], &b), Some(vec![false, true]));
        assert_eq!(sign_span(&[&a], &b), None);
    }

    #[test]
    fn rounding_to_two_decimals() {
        assert_eq!(round2_decimal(2.675), 2.67);
        assert_eq!(round2(2.675), 2.68);
        assert_eq!(round2(-0.125), -0.12);
    }
}
