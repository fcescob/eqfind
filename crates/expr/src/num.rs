use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Rat {
    p: i128,
    q: i128,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Rat {
    pub const ZERO: Rat = Rat { p: 0, q: 1 };
    pub const ONE: Rat = Rat { p: 1, q: 1 };
    pub const NEG_ONE: Rat = Rat { p: -1, q: 1 };
    pub const HALF: Rat = Rat { p: 1, q: 2 };

    pub fn new(p: i128, q: i128) -> Option<Rat> {
        if q == 0 || p == i128::MIN || q == i128::MIN {
            return None;
        }
        let g = gcd(p, q).max(1);
        let s = if q < 0 { -1 } else { 1 };
        Some(Rat { p: s * (p / g), q: (q / g).abs() })
    }

    pub const fn int(n: i128) -> Rat {
        Rat { p: n, q: 1 }
    }

    pub fn numer(self) -> i128 {
        self.p
    }

    pub fn denom(self) -> i128 {
        self.q
    }

    pub fn is_integer(self) -> bool {
        self.q == 1
    }

    pub fn is_zero(self) -> bool {
        self.p == 0
    }

    pub fn is_one(self) -> bool {
        self.p == 1 && self.q == 1
    }

    pub fn is_negative(self) -> bool {
        self.p < 0
    }

    pub fn is_positive(self) -> bool {
        self.p > 0
    }

    pub fn abs(self) -> Rat {
        Rat { p: self.p.abs(), q: self.q }
    }

    pub fn recip(self) -> Option<Rat> {
        Rat::new(self.q, self.p)
    }

    pub fn checked_add(self, o: Rat) -> Option<Rat> {
        let g = gcd(self.q, o.q);
        let (a, b) = (o.q / g, self.q / g);
        let p = self.p.checked_mul(a)?.checked_add(o.p.checked_mul(b)?)?;
        Rat::new(p, self.q.checked_mul(a)?)
    }

    pub fn checked_sub(self, o: Rat) -> Option<Rat> {
        self.checked_add(-o)
    }

    pub fn checked_mul(self, o: Rat) -> Option<Rat> {
        let (g1, g2) = (gcd(self.p, o.q).max(1), gcd(o.p, self.q).max(1));
        Rat::new((self.p / g1).checked_mul(o.p / g2)?, (self.q / g2).checked_mul(o.q / g1)?)
    }

    pub fn checked_div(self, o: Rat) -> Option<Rat> {
        self.checked_mul(o.recip()?)
    }

    pub fn checked_powi(self, n: i64) -> Option<Rat> {
        let base = if n < 0 { self.recip()? } else { self };
        let (mut p, mut q) = (1i128, 1i128);
        let (mut bp, mut bq) = (base.p, base.q);
        let mut k = n.unsigned_abs();
        while k > 0 {
            if k & 1 == 1 {
                p = p.checked_mul(bp)?;
                q = q.checked_mul(bq)?;
            }
            k >>= 1;
            if k > 0 {
                bp = bp.checked_mul(bp)?;
                bq = bq.checked_mul(bq)?;
            }
        }
        Some(Rat { p, q })
    }

    pub fn to_f64(self) -> f64 {
        self.p as f64 / self.q as f64
    }

    pub fn floor(self) -> i128 {
        self.p.div_euclid(self.q)
    }

    pub fn from_f64_exact(x: f64) -> Option<Rat> {
        let (n, d) = exact_fraction(x)?;
        Rat::new(n.to_i128()?, d.to_i128()?)
    }
}

impl PartialOrd for Rat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rat {
    fn cmp(&self, o: &Self) -> Ordering {
        match (self.p.checked_mul(o.q), o.p.checked_mul(self.q)) {
            (Some(a), Some(b)) => a.cmp(&b),
            _ => (BigInt::from(self.p) * o.q).cmp(&(BigInt::from(o.p) * self.q)),
        }
    }
}

pub fn exact_fraction(x: f64) -> Option<(BigInt, BigInt)> {
    if !x.is_finite() {
        return None;
    }
    let bits = x.to_bits();
    let sign = if bits >> 63 == 1 { -1 } else { 1 };
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & ((1u64 << 52) - 1);
    let (mantissa, e) = if exponent == 0 { (fraction, -1074) } else { (fraction | (1 << 52), exponent - 1075) };
    if mantissa == 0 {
        return Some((BigInt::zero(), BigInt::one()));
    }
    let tz = mantissa.trailing_zeros() as i64;
    let (m, e) = (BigInt::from(mantissa >> tz) * sign, e + tz);
    Some(if e >= 0 { (m << e as usize, BigInt::one()) } else { (m, BigInt::one() << (-e) as usize) })
}

fn odd_times_power(x: f64) -> Option<(i128, i32)> {
    if !x.is_finite() || x == 0. {
        return None;
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    let (mantissa, e) = if exponent == 0 { (fraction, -1074) } else { (fraction | (1 << 52), exponent - 1075) };
    let zeros = mantissa.trailing_zeros();
    let m = (mantissa >> zeros) as i128;
    Some((if bits >> 63 == 1 { -m } else { m }, e + zeros as i32))
}

fn limit_small(num: i128, den: i128, bound: i128) -> Option<Rat> {
    let (mut p0, mut q0, mut p1, mut q1) = (0i128, 1i128, 1i128, 0i128);
    let (mut n, mut d) = (num, den);
    loop {
        let a = n.div_euclid(d);
        let Some(q2) = a.checked_mul(q1).and_then(|v| v.checked_add(q0)).filter(|q2| *q2 <= bound) else { break };
        let p2 = p0 + a * p1;
        (p0, q0, p1, q1) = (p1, q1, p2, q2);
        (n, d) = (d, n - a * d);
    }
    let k = (bound - q0).div_euclid(q1);
    let last = q0 + k * q1;
    let near = d.checked_mul(2).and_then(|v| v.checked_mul(last)).is_some_and(|v| v <= den);
    if near { Rat::new(p1, q1) } else { Rat::new(p0 + k * p1, last) }
}

pub fn limit_denominator(x: f64, max_denominator: u64) -> Option<Rat> {
    assert!(max_denominator >= 1);
    if let Some((m, e)) = odd_times_power(x)
        && (-126..0).contains(&e)
    {
        let den = 1i128 << -e;
        return if den <= i128::from(max_denominator) { Rat::new(m, den) } else { limit_small(m, den, i128::from(max_denominator)) };
    }
    limit_big(x, max_denominator)
}

fn limit_big(x: f64, max_denominator: u64) -> Option<Rat> {
    let (num, den) = exact_fraction(x)?;
    let bound = BigInt::from(max_denominator);
    if den <= bound {
        return Rat::new(num.to_i128()?, den.to_i128()?);
    }
    let (mut p0, mut q0, mut p1, mut q1) = (BigInt::zero(), BigInt::one(), BigInt::one(), BigInt::zero());
    let (mut n, mut d) = (num, den.clone());
    loop {
        let a = n.div_floor(&d);
        let q2 = &q0 + &a * &q1;
        if q2 > bound {
            break;
        }
        let p2 = &p0 + &a * &p1;
        (p0, q0, p1, q1) = (p1, q1, p2, q2);
        (n, d) = (d.clone(), n - &a * &d);
    }
    let k = (&bound - &q0).div_floor(&q1);
    let (p, q) = if BigInt::from(2) * &d * (&q0 + &k * &q1) <= den { (p1, q1) } else { (&p0 + &k * &p1, &q0 + &k * &q1) };
    debug_assert!(q.is_positive());
    Rat::new(p.to_i128()?, q.to_i128()?)
}

pub fn exact_root(n: i128, k: u32) -> Option<i128> {
    if n < 0 || k == 0 {
        return None;
    }
    if n < 2 || k == 1 {
        return Some(n);
    }
    let guess = (n as f64).powf(1. / k as f64).round() as i128;
    (guess.saturating_sub(1)..=guess + 1).find(|&r| r >= 0 && r.checked_pow(k) == Some(n))
}

#[derive(Clone, Copy, Debug)]
pub enum Num {
    Rat(Rat),
    Float(f64),
}

impl Num {
    pub const ZERO: Num = Num::Rat(Rat::ZERO);
    pub const ONE: Num = Num::Rat(Rat::ONE);
    pub const NEG_ONE: Num = Num::Rat(Rat::NEG_ONE);

    pub fn int(n: i128) -> Num {
        Num::Rat(Rat::int(n))
    }

    pub fn float(x: f64) -> Option<Num> {
        x.is_finite().then_some(Num::Float(if x == 0. { 0. } else { x }))
    }

    pub fn to_f64(self) -> f64 {
        match self {
            Num::Rat(r) => r.to_f64(),
            Num::Float(x) => x,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Num::Float(_))
    }

    pub fn as_rat(self) -> Option<Rat> {
        match self {
            Num::Rat(r) => Some(r),
            Num::Float(_) => None,
        }
    }

    pub fn as_int(self) -> Option<i64> {
        match self {
            Num::Rat(r) if r.is_integer() => i64::try_from(r.numer()).ok(),
            _ => None,
        }
    }

    pub fn is_zero(self) -> bool {
        match self {
            Num::Rat(r) => r.is_zero(),
            Num::Float(x) => x == 0.,
        }
    }

    pub fn is_one(self) -> bool {
        matches!(self, Num::Rat(r) if r.is_one())
    }

    pub fn is_negative(self) -> bool {
        match self {
            Num::Rat(r) => r.is_negative(),
            Num::Float(x) => x < 0.,
        }
    }

    pub fn is_positive(self) -> bool {
        match self {
            Num::Rat(r) => r.is_positive(),
            Num::Float(x) => x > 0.,
        }
    }

    pub fn abs(self) -> Num {
        if self.is_negative() { -self } else { self }
    }

    pub fn checked_add(self, o: Num) -> Option<Num> {
        if let (Num::Rat(a), Num::Rat(b)) = (self, o)
            && let Some(r) = a.checked_add(b)
        {
            return Some(Num::Rat(r));
        }
        tidy(self.to_f64() + o.to_f64())
    }

    pub fn checked_mul(self, o: Num) -> Option<Num> {
        match (self, o) {
            (Num::Rat(a), Num::Rat(b)) => match a.checked_mul(b) {
                Some(r) => Some(Num::Rat(r)),
                None => tidy(a.to_f64() * b.to_f64()),
            },
            _ => {
                let v = self.to_f64() * o.to_f64();
                if v == 0. && !self.is_zero() && !o.is_zero() { Some(Num::Float(0.)) } else { tidy(v) }
            }
        }
    }
}

pub(crate) fn tidy(x: f64) -> Option<Num> {
    if !x.is_finite() {
        None
    } else if x == 0. {
        Some(Num::ZERO)
    } else {
        Some(Num::Float(x))
    }
}

impl std::ops::Neg for Rat {
    type Output = Rat;

    fn neg(self) -> Rat {
        Rat { p: -self.p, q: self.q }
    }
}

impl std::ops::Neg for Num {
    type Output = Num;

    fn neg(self) -> Num {
        match self {
            Num::Rat(r) => Num::Rat(-r),
            Num::Float(x) => Num::Float(if x == 0. { 0. } else { -x }),
        }
    }
}

impl PartialEq for Num {
    fn eq(&self, o: &Num) -> bool {
        match (self, o) {
            (Num::Rat(a), Num::Rat(b)) => a == b,
            (Num::Float(a), Num::Float(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}

impl Eq for Num {}

impl Hash for Num {
    fn hash<H: Hasher>(&self, h: &mut H) {
        match self {
            Num::Rat(r) => {
                0u8.hash(h);
                r.hash(h);
            }
            Num::Float(x) => {
                1u8.hash(h);
                x.to_bits().hash(h);
            }
        }
    }
}

impl Ord for Num {
    fn cmp(&self, o: &Num) -> Ordering {
        match (self, o) {
            (Num::Rat(a), Num::Rat(b)) => a.cmp(b),
            _ => self.to_f64().partial_cmp(&o.to_f64()).unwrap_or(Ordering::Equal).then(self.is_float().cmp(&o.is_float())),
        }
    }
}

impl PartialOrd for Num {
    fn partial_cmp(&self, o: &Num) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_denominator_matches_cpython() {
        let cases: [(f64, u64, i128, i128); 9] = [
            (std::f64::consts::PI, 128, 355, 113),
            (std::f64::consts::PI, 10, 22, 7),
            (0.1, 128, 1, 10),
            (-2.0 / 3.0, 6, -2, 3),
            (0.333, 6, 1, 3),
            (1e-9, 128, 0, 1),
            (123456.5, 64, 246913, 2),
            (0.5000001, 64, 1, 2),
            (2.0f64.sqrt(), 128, 140, 99),
        ];
        for (x, n, p, q) in cases {
            assert_eq!(limit_denominator(x, n), Rat::new(p, q), "{x} / {n}");
        }
        assert_eq!(limit_denominator(f64::NAN, 8), None);
    }

    #[test]
    fn machine_integer_search_equals_the_arbitrary_precision_one() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        let mut fast = 0;
        for _ in 0..200_000 {
            let mantissa = 1. + (next() >> 11) as f64 / (1u64 << 53) as f64;
            let x = mantissa * 2f64.powi((next() % 141) as i32 - 80) * if next() & 1 == 0 { 1. } else { -1. };
            let x = if next() % 4 == 0 { (x * 4096.).round() / 4096. } else { x };
            let bound = match next() % 4 {
                0 => 1 + next() % 8,
                1 => 1 + next() % 1024,
                2 => 1 + next() % 1_000_000,
                _ => 1 + (next() >> 1),
            };
            fast += usize::from(odd_times_power(x).is_some_and(|(_, e)| (-126..0).contains(&e)));
            assert_eq!(limit_denominator(x, bound), limit_big(x, bound), "{x:e} / {bound}");
        }
        assert!(fast > 100_000, "the machine path ran {fast} times");
    }

    #[test]
    fn checked_arithmetic_reduces_and_reports_overflow() {
        let a = Rat::new(6, -4).unwrap();
        assert_eq!((a.numer(), a.denom()), (-3, 2));
        assert_eq!(a.checked_add(Rat::new(1, 6).unwrap()), Rat::new(-4, 3));
        assert_eq!(a.checked_powi(-3), Rat::new(-8, 27));
        assert_eq!(Rat::int(i128::MAX).checked_mul(Rat::int(2)), None);
        assert_eq!(Num::Rat(Rat::int(i128::MAX)).checked_mul(Num::int(2)).map(Num::is_float), Some(true));
        assert_eq!(Rat::new(-7, 2).unwrap().floor(), -4);
    }

    #[test]
    fn exact_zero_annihilates_and_floats_stay_distinct_from_rationals() {
        assert_eq!(Num::ZERO.checked_mul(Num::Float(3.5)), Some(Num::ZERO));
        assert_ne!(Num::Float(2.), Num::int(2));
        assert_eq!(Num::float(-0.0), Some(Num::Float(0.)));
        assert_eq!(Num::float(f64::INFINITY), None);
    }

    #[test]
    fn roots_and_factors() {
        assert_eq!(exact_root(1 << 60, 3), Some(1 << 20));
        assert_eq!(exact_root(10, 2), None);
        assert_eq!(Rat::from_f64_exact(0.75), Rat::new(3, 4));
    }
}
