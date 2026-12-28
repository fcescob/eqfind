use eqfind_core::linalg::{all_finite, max_abs};

fn value(p: &[f64], x: f64) -> f64 {
    p.iter().rev().fold(0., |v, &a| v.mul_add(x, a))
}

fn near_zero(p: &[f64], x: f64, y: f64) -> bool {
    let bound = p.iter().rev().fold(0_f64, |v, a| v.mul_add(x.abs(), a.abs()));
    y.abs() <= 8. * p.len() as f64 * f64::EPSILON * bound
}

fn crossing(p: &[f64], mut lo: f64, mut hi: f64, mut a: f64, mut b: f64) -> f64 {
    for _ in 0..96 {
        let mid = if lo < 0. && hi > 0. {
            0.
        } else if lo.abs().min(hi.abs()) * 4. < lo.abs().max(hi.abs()) {
            let (i, j) = (lo.abs().to_bits(), hi.abs().to_bits());
            f64::from_bits(i.min(j) + i.abs_diff(j) / 2).copysign(lo + hi)
        } else {
            lo + (hi - lo) * 0.5
        };
        if mid == lo || mid == hi {
            break;
        }
        let v = value(p, mid);
        if v == 0. {
            return mid;
        }
        if v.is_sign_negative() == a.is_sign_negative() {
            lo = mid;
            a = v;
        } else {
            hi = mid;
            b = v;
        }
    }
    if a.abs() <= b.abs() { lo } else { hi }
}

fn unit_roots(p: &[f64]) -> Vec<f64> {
    if p.len() == 2 {
        let x = -p[0] / p[1];
        return if x.abs() <= 1. { vec![x] } else { Vec::new() };
    }
    let d: Vec<_> = p.iter().enumerate().skip(1).map(|(i, a)| i as f64 * a).collect();
    let turns = unit_roots(&d);
    let mut out = Vec::with_capacity(p.len() - 1);
    let mut lo = -1.;
    let mut a = value(p, lo);
    let mut zero = near_zero(p, lo, a);
    if zero {
        out.push(lo);
    }
    for hi in turns.into_iter().filter(|x| x.abs() < 1.).chain([1.]) {
        let b = value(p, hi);
        let at_root = near_zero(p, hi, b);
        if at_root {
            out.push(hi);
        } else if !zero && a.is_sign_negative() != b.is_sign_negative() {
            out.push(crossing(p, lo, hi, a, b));
        }
        lo = hi;
        a = b;
        zero = at_root;
    }
    out
}

pub(crate) fn real_roots(coeff: &[f64]) -> Vec<f64> {
    let Some(last) = coeff.iter().rposition(|&a| a != 0.) else { return Vec::new() };
    if last == 0 || last > 64 || !all_finite(coeff) {
        return Vec::new();
    }
    let first = coeff.iter().position(|&a| a != 0.).unwrap();
    let mut roots = Vec::new();
    if first != 0 {
        roots.push(0.);
    }
    if first < last {
        let scale = max_abs(&coeff[first..=last]);
        let mut p: Vec<_> = coeff[first..=last].iter().map(|a| a / scale).collect();
        roots.extend(unit_roots(&p));
        p.reverse();
        roots.extend(unit_roots(&p).into_iter().filter(|x| x.abs() < 1.).map(f64::recip).filter(|x| x.is_finite()));
        roots.sort_unstable_by(f64::total_cmp);
        roots.dedup_by(|a, b| (*a - *b).abs() <= 16. * f64::EPSILON * a.abs().max(b.abs()));
    }
    roots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolates_repeated_roots_in_both_charts_and_trims_zeros() {
        let r = real_roots(&[0., 0., 2.25, -7.5, 3.25, 5., 1., 0.]);
        assert_eq!(r.len(), 3);
        for (x, expected) in r.into_iter().zip([-3., 0., 0.5]) {
            assert!((x - expected).abs() < 1e-13);
        }
    }

    #[test]
    fn resolves_widely_separated_roots_without_overflow() {
        let r = real_roots(&[1., -1e110, 1.]);
        assert_eq!(r.len(), 2);
        assert!((r[0] * 1e110 - 1.).abs() < 1e-14 && (r[1] / 1e110 - 1.).abs() < 1e-14);
        assert!(real_roots(&[1., 0., 1.]).is_empty());
        assert!(real_roots(&[0., 0.]).is_empty());
    }
}
