use eqfind_core::Rat;
use eqfind_core::expr::limit_denominator;

pub(super) fn nearest(x: f64, bound: usize) -> Option<Rat> {
    if bound == 0 || !x.is_finite() {
        return None;
    }
    limit_denominator(x, bound as u64)
}

pub(super) fn neighbors(r: Rat, bound: usize) -> Option<[Rat; 2]> {
    let (p, q, max) = (r.numer(), r.denom(), bound as i128);
    if q > max {
        return None;
    }
    let rem = p.rem_euclid(q);
    let (mut u, mut v) = (q, rem);
    let (mut a, mut b) = (0, 1);
    while v != 0 {
        (a, b) = (b, a - (u / v) * b);
        (u, v) = (v, u % v);
    }
    let side = |sign: i128| {
        let d = max - (max + sign * a).rem_euclid(q);
        let whole = p.div_euclid(q).checked_mul(d)?;
        let fraction = if q == 1 {
            sign
        } else {
            let product = (rem as u128 * d as u128).checked_add_signed(sign)?;
            (product / q as u128) as i128
        };
        Rat::new(whole.checked_add(fraction)?, d)
    };
    Some([side(-1)?, side(1)?])
}
