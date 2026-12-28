use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::nat::{Int, Nat};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Round {
    Nearest,
    Floor,
    Ceiling,
    Down,
    Up,
}

impl Round {
    pub(crate) fn reciprocal(self) -> Round {
        match self {
            Round::Down => Round::Up,
            Round::Up => Round::Down,
            Round::Floor => Round::Ceiling,
            Round::Ceiling => Round::Floor,
            Round::Nearest => Round::Nearest,
        }
    }

    pub(crate) fn negative(self) -> Round {
        match self {
            Round::Floor => Round::Ceiling,
            Round::Ceiling => Round::Floor,
            other => other,
        }
    }

    pub(crate) fn truncates(self, negative: bool) -> bool {
        match self {
            Round::Floor => !negative,
            Round::Ceiling => negative,
            Round::Down => true,
            Round::Up => false,
            Round::Nearest => unreachable!("nearest has no fixed direction"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fault {
    Complex,
    ZeroDivision,
    Range,
}

pub type Fallible<T> = Result<T, Fault>;

pub(crate) const SHIFT_LIMIT: i64 = 1 << 26;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Exp {
    Small(i64),
    Big(Box<BigInt>),
}

impl From<i64> for Exp {
    fn from(n: i64) -> Exp {
        Exp::Small(n)
    }
}

impl Exp {
    pub fn from_big(n: BigInt) -> Exp {
        match n.to_i64() {
            Some(v) => Exp::Small(v),
            None => Exp::Big(Box::new(n)),
        }
    }

    pub fn to_big(&self) -> BigInt {
        match self {
            Exp::Small(v) => BigInt::from(*v),
            Exp::Big(b) => (**b).clone(),
        }
    }

    pub fn saturating(&self) -> i64 {
        const LIMIT: i64 = 1 << 62;
        match self {
            Exp::Small(v) => (*v).clamp(-LIMIT, LIMIT),
            Exp::Big(b) if b.is_negative() => -LIMIT,
            Exp::Big(_) => LIMIT,
        }
    }

    fn plus(&self, n: i64) -> Exp {
        match self {
            Exp::Small(v) => match v.checked_add(n) {
                Some(s) => Exp::Small(s),
                None => Exp::from_big(BigInt::from(*v) + n),
            },
            Exp::Big(b) => Exp::from_big(&**b + n),
        }
    }

    fn sum(&self, o: &Exp) -> Exp {
        match o {
            Exp::Small(b) => self.plus(*b),
            Exp::Big(b) => Exp::from_big(self.to_big() + &**b),
        }
    }

    fn diff(&self, o: &Exp) -> Exp {
        match (self, o) {
            (Exp::Small(a), Exp::Small(b)) => match a.checked_sub(*b) {
                Some(d) => Exp::Small(d),
                None => Exp::from_big(BigInt::from(*a) - *b),
            },
            _ => Exp::from_big(self.to_big() - o.to_big()),
        }
    }

    fn times(&self, n: &BigInt) -> Exp {
        if let (Exp::Small(a), Some(k)) = (self, n.to_i64())
            && let Some(p) = a.checked_mul(k)
        {
            return Exp::Small(p);
        }
        Exp::from_big(self.to_big() * n)
    }

    fn is_odd(&self) -> bool {
        match self {
            Exp::Small(v) => v & 1 == 1,
            Exp::Big(b) => b.is_odd(),
        }
    }

    fn halved(&self) -> Exp {
        match self {
            Exp::Small(v) => Exp::Small(v >> 1),
            Exp::Big(b) => Exp::from_big(&**b >> 1u32),
        }
    }

    fn is_zero(&self) -> bool {
        matches!(self, Exp::Small(0))
    }
}

impl Ord for Exp {
    fn cmp(&self, o: &Exp) -> Ordering {
        match (self, o) {
            (Exp::Small(a), Exp::Small(b)) => a.cmp(b),
            _ => self.to_big().cmp(&o.to_big()),
        }
    }
}

impl PartialOrd for Exp {
    fn partial_cmp(&self, o: &Exp) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl fmt::Display for Exp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Exp::Small(v) => write!(f, "{v}"),
            Exp::Big(b) => write!(f, "{b}"),
        }
    }
}

const NAN_EXP: i64 = -123;
const INF_EXP: i64 = -456;
const NINF_EXP: i64 = -789;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mpf {
    sign: bool,
    man: Nat,
    exp: Exp,
}

impl Mpf {
    fn marker(sign: bool, exp: i64) -> Mpf {
        Mpf { sign, man: Nat::zero(), exp: Exp::Small(exp) }
    }

    fn unit(sign: bool, exp: Exp) -> Mpf {
        Mpf { sign, man: Nat::one(), exp }
    }

    pub fn zero() -> Mpf {
        Mpf::marker(false, 0)
    }

    pub fn one() -> Mpf {
        Mpf::unit(false, Exp::Small(0))
    }

    pub fn neg_one() -> Mpf {
        Mpf::unit(true, Exp::Small(0))
    }

    pub fn nan() -> Mpf {
        Mpf::marker(false, NAN_EXP)
    }

    pub fn inf() -> Mpf {
        Mpf::marker(false, INF_EXP)
    }

    pub fn neg_inf() -> Mpf {
        Mpf::marker(true, NINF_EXP)
    }

    pub fn sign(&self) -> bool {
        self.sign
    }

    pub fn mantissa(&self) -> BigUint {
        self.man.to_biguint()
    }

    pub fn man(&self) -> &Nat {
        &self.man
    }

    pub fn exp(&self) -> &Exp {
        &self.exp
    }

    pub fn exp_sat(&self) -> i64 {
        self.exp.saturating()
    }

    pub fn bc(&self) -> i64 {
        if !self.man.is_zero() {
            return self.man.bits() as i64;
        }
        match self.exp {
            Exp::Small(NAN_EXP) => -1,
            Exp::Small(INF_EXP) => -2,
            Exp::Small(NINF_EXP) => -3,
            _ => 0,
        }
    }

    pub fn mag(&self) -> Exp {
        self.exp.plus(self.bc())
    }

    pub fn mag_sat(&self) -> i64 {
        self.mag().saturating()
    }

    pub fn is_zero(&self) -> bool {
        self.man.is_zero() && self.exp.is_zero()
    }

    pub fn is_special(&self) -> bool {
        self.man.is_zero() && !self.exp.is_zero()
    }

    pub fn is_nan(&self) -> bool {
        self.man.is_zero() && self.exp == Exp::Small(NAN_EXP)
    }

    pub fn is_inf(&self) -> bool {
        self.man.is_zero() && self.exp == Exp::Small(INF_EXP)
    }

    pub fn is_neg_inf(&self) -> bool {
        self.man.is_zero() && self.exp == Exp::Small(NINF_EXP)
    }

    pub fn is_finite(&self) -> bool {
        !self.is_special()
    }

    pub fn is_one(&self) -> bool {
        !self.sign && self.man.is_one() && self.exp.is_zero()
    }

    pub fn is_neg_one(&self) -> bool {
        self.sign && self.man.is_one() && self.exp.is_zero()
    }

    pub fn from_f64(x: f64) -> Mpf {
        if x.is_nan() {
            return Mpf::nan();
        }
        if x.is_infinite() {
            return if x > 0. { Mpf::inf() } else { Mpf::neg_inf() };
        }
        let bits = x.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1u64 << 52) - 1);
        let (man, exp) = if biased == 0 { (fraction, -1074) } else { (fraction | (1 << 52), biased - 1075) };
        if man == 0 {
            return Mpf::zero();
        }
        let tz = man.trailing_zeros();
        Mpf { sign: bits >> 63 == 1, man: Nat::from_u64(man >> tz), exp: Exp::Small(exp + i64::from(tz)) }
    }

    pub fn from_int(n: &BigInt) -> Mpf {
        from_man_exp(Int::from_bigint(n), Exp::Small(0), 0, Round::Down)
    }

    pub fn from_i64(n: i64) -> Mpf {
        from_man_exp(Int::from(n), Exp::Small(0), 0, Round::Down)
    }

    pub fn from_man_exp(man: &BigInt, exp: Exp) -> Mpf {
        from_man_exp(Int::from_bigint(man), exp, 0, Round::Down)
    }

    pub fn to_rational(&self) -> Option<(BigInt, BigInt)> {
        if self.is_special() {
            return None;
        }
        let Exp::Small(exp) = self.exp else { return None };
        if exp.abs() > SHIFT_LIMIT {
            return None;
        }
        let man = self.signed_man().to_bigint();
        Some(if exp >= 0 { (man << exp as u64, BigInt::one()) } else { (man, BigInt::one() << (-exp) as u64) })
    }

    pub fn to_f64(&self, rnd: Round) -> f64 {
        if self.man.is_zero() {
            return match self.exp {
                Exp::Small(0) => 0.,
                Exp::Small(INF_EXP) => f64::INFINITY,
                Exp::Small(NINF_EXP) => f64::NEG_INFINITY,
                _ => f64::NAN,
            };
        }
        let short = pos(self, 53, rnd);
        let man = short.man.low_u64();
        let (exp, bc) = (short.exp.saturating(), short.man.bits() as i64);
        let value = if exp + bc > 1024 {
            f64::INFINITY
        } else if exp >= -1074 {
            man as f64 * pow2(exp)
        } else {
            let shift = -1074 - exp;
            if shift > 63 {
                0.
            } else {
                let (q, rem, half) = (man >> shift, man & ((1u64 << shift) - 1), 1u64 << (shift - 1));
                let up = rem > half || (rem == half && q & 1 == 1);
                (q + u64::from(up)) as f64 * pow2(-1074)
            }
        };
        signed(self.sign, value)
    }

    pub fn to_f64_directed(&self, rnd: Round) -> f64 {
        if self.man.is_zero() {
            return self.to_f64(rnd);
        }
        let truncate = match rnd {
            Round::Nearest => return self.to_f64(Round::Nearest),
            other => other.truncates(self.sign),
        };
        let bc = self.man.bits() as i64;
        let exp = self.exp.saturating();
        let top = exp + bc;
        if top > 1024 {
            return signed(self.sign, if truncate { f64::MAX } else { f64::INFINITY });
        }
        let keep = top + 1074;
        if keep <= 0 {
            return signed(self.sign, if truncate { 0. } else { f64::from_bits(1) });
        }
        let keep = keep.min(53);
        if bc <= keep {
            return self.to_f64(Round::Nearest);
        }
        let drop = (bc - keep) as u64;
        let mut man = self.man.rsh(drop).low_u64();
        if !truncate {
            man += 1;
        }
        let exp = exp + drop as i64;
        let value = if exp + 64 - i64::from(man.leading_zeros()) > 1024 { f64::INFINITY } else { man as f64 * pow2(exp) };
        signed(self.sign, value)
    }

    pub(crate) fn to_fixed(&self, prec: i64) -> Fallible<Int> {
        let offset = self.exp.saturating() + prec;
        let man = self.signed_man();
        if offset >= 0 {
            if offset > SHIFT_LIMIT {
                return Err(Fault::Range);
            }
            Ok(man << offset as u64)
        } else {
            Ok(man >> (-offset) as u64)
        }
    }

    pub(crate) fn signed_man(&self) -> Int {
        Int::new(self.sign, self.man.clone())
    }
}

impl fmt::Display for Mpf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.man.is_zero() {
            return f.write_str(if self.is_zero() {
                "0"
            } else if self.is_inf() {
                "inf"
            } else if self.is_neg_inf() {
                "-inf"
            } else {
                "nan"
            });
        }
        write!(f, "{}{:x}p{}", if self.sign { "-" } else { "" }, self.man, self.exp)
    }
}

impl FromStr for Mpf {
    type Err = ();

    fn from_str(text: &str) -> Result<Mpf, ()> {
        match text {
            "0" => return Ok(Mpf::zero()),
            "inf" => return Ok(Mpf::inf()),
            "-inf" => return Ok(Mpf::neg_inf()),
            "nan" => return Ok(Mpf::nan()),
            _ => {}
        }
        let (negative, digits) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let (man, exp) = digits.split_once('p').ok_or(())?;
        let man = BigInt::parse_bytes(man.as_bytes(), 16).filter(|m| !m.is_negative()).ok_or(())?;
        let exp = exp.parse::<BigInt>().map_err(|_| ())?;
        Ok(Mpf::from_man_exp(&if negative { -man } else { man }, Exp::from_big(exp)))
    }
}

fn signed(negative: bool, magnitude: f64) -> f64 {
    if negative { -magnitude } else { magnitude }
}

fn pow2(e: i64) -> f64 {
    debug_assert!((-1074..=1023).contains(&e));
    if e >= -1022 { f64::from_bits(((e + 1023) as u64) << 52) } else { f64::from_bits(1u64 << (e + 1074)) }
}

pub(crate) fn normalize(sign: bool, mut man: Nat, mut exp: Exp, prec: u64, rnd: Round) -> Mpf {
    if man.is_zero() {
        return Mpf::zero();
    }
    let bc = man.bits();
    let mut drop = man.trailing_zeros().expect("nonzero");
    if prec != 0 && bc > prec {
        let n = bc - prec;
        let up = match rnd {
            Round::Nearest => man.bit(n - 1) && (drop < n - 1 || man.bit(n)),
            _ => !rnd.truncates(sign) && drop < n,
        };
        man.shr_assign(n);
        if up {
            man.add_small_assign(1);
        }
        exp = exp.plus(n as i64);
        drop = man.trailing_zeros().expect("nonzero");
    }
    if drop > 0 {
        man.shr_assign(drop);
        exp = exp.plus(drop as i64);
    }
    Mpf { sign, man, exp }
}

pub(crate) fn from_man_exp(man: Int, exp: Exp, prec: u64, rnd: Round) -> Mpf {
    let (sign, magnitude) = man.into_parts();
    normalize(sign, magnitude, exp, prec, rnd)
}

pub fn pos(s: &Mpf, prec: u64, rnd: Round) -> Mpf {
    if prec == 0 || s.man.bits() <= prec {
        return s.clone();
    }
    normalize(s.sign, s.man.clone(), s.exp.clone(), prec, rnd)
}

pub fn neg(s: &Mpf) -> Mpf {
    if s.man.is_zero() {
        return if s.is_inf() {
            Mpf::neg_inf()
        } else if s.is_neg_inf() {
            Mpf::inf()
        } else {
            s.clone()
        };
    }
    Mpf { sign: !s.sign, man: s.man.clone(), exp: s.exp.clone() }
}

pub fn abs(s: &Mpf) -> Mpf {
    if s.man.is_zero() {
        return if s.is_neg_inf() { Mpf::inf() } else { s.clone() };
    }
    Mpf { sign: false, man: s.man.clone(), exp: s.exp.clone() }
}

pub fn signum(s: &Mpf) -> i32 {
    if s.man.is_zero() {
        return if s.is_inf() {
            1
        } else if s.is_neg_inf() {
            -1
        } else {
            0
        };
    }
    if s.sign { -1 } else { 1 }
}

pub fn shift(s: &Mpf, n: i64) -> Mpf {
    if s.man.is_zero() {
        return s.clone();
    }
    Mpf { sign: s.sign, man: s.man.clone(), exp: s.exp.plus(n) }
}

fn signed_sum(asign: bool, a: &Nat, bsign: bool, b: &Nat) -> (bool, Nat) {
    if asign == bsign {
        return (asign, a.plus(b));
    }
    match a.cmp(b) {
        Ordering::Greater => (asign, a.minus(b)),
        Ordering::Less => (bsign, b.minus(a)),
        Ordering::Equal => (false, Nat::zero()),
    }
}

fn add_signed(s: &Mpf, t: &Mpf, prec: u64, rnd: Round, subtract: bool) -> Fallible<Mpf> {
    let tsign = t.sign ^ subtract;
    if !s.man.is_zero() && !t.man.is_zero() {
        let offset = s.exp.diff(&t.exp).saturating();
        let (hi, hsign, lo, lsign, offset) = if offset >= 0 { (s, s.sign, t, tsign, offset) } else { (t, tsign, s, s.sign, -offset) };
        if offset > 100 && prec != 0 {
            let delta = offset + hi.man.bits() as i64 - lo.man.bits() as i64;
            if delta > prec as i64 + 4 {
                let offset = prec + 4;
                let shifted = hi.man.lsh(offset);
                let man = if hsign == lsign { shifted.add_small(1) } else { shifted.minus(&Nat::one()) };
                return Ok(normalize(hsign, man, hi.exp.plus(-(offset as i64)), prec, rnd));
            }
        }
        if offset > SHIFT_LIMIT {
            return Err(Fault::Range);
        }
        let (sign, man) = if offset == 0 { signed_sum(hsign, &hi.man, lsign, &lo.man) } else { signed_sum(hsign, &hi.man.lsh(offset as u64), lsign, &lo.man) };
        return Ok(normalize(sign, man, lo.exp.clone(), prec, rnd));
    }
    if s.man.is_zero() {
        if !s.exp.is_zero() {
            let same = if subtract { *s == neg(t) } else { s == t };
            return Ok(if same || !t.man.is_zero() || t.exp.is_zero() { s.clone() } else { Mpf::nan() });
        }
        return Ok(if subtract { pos(&neg(t), prec, rnd) } else { pos(t, prec, rnd) });
    }
    if !t.exp.is_zero() {
        return Ok(if subtract { neg(t) } else { t.clone() });
    }
    Ok(pos(s, prec, rnd))
}

pub fn add(s: &Mpf, t: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    add_signed(s, t, prec, rnd, false)
}

pub fn sub(s: &Mpf, t: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    add_signed(s, t, prec, rnd, true)
}

pub fn mul(s: &Mpf, t: &Mpf, prec: u64, rnd: Round) -> Mpf {
    if !s.man.is_zero() && !t.man.is_zero() {
        return normalize(s.sign ^ t.sign, s.man.times(&t.man), s.exp.sum(&t.exp), prec, rnd);
    }
    let (s_special, t_special) = (s.is_special(), t.is_special());
    if !s_special && !t_special {
        return Mpf::zero();
    }
    if s.is_nan() || t.is_nan() {
        return Mpf::nan();
    }
    let (s, t) = if t_special { (t, s) } else { (s, t) };
    if t.is_zero() {
        return Mpf::nan();
    }
    if signum(s) * signum(t) > 0 { Mpf::inf() } else { Mpf::neg_inf() }
}

pub fn div(s: &Mpf, t: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if s.man.is_zero() || t.man.is_zero() {
        if s.is_zero() {
            if t.is_zero() {
                return Err(Fault::ZeroDivision);
            }
            return Ok(if t.is_nan() { Mpf::nan() } else { Mpf::zero() });
        }
        if t.is_zero() {
            return Err(Fault::ZeroDivision);
        }
        let (s_special, t_special) = (s.is_special(), t.is_special());
        if (s_special && t_special) || s.is_nan() || t.is_nan() {
            return Ok(Mpf::nan());
        }
        if !t_special {
            return Ok(if signum(s) * signum(t) > 0 { Mpf::inf() } else { Mpf::neg_inf() });
        }
        return Ok(Mpf::zero());
    }
    let sign = s.sign ^ t.sign;
    let exp = s.exp.diff(&t.exp);
    if t.man.is_one() {
        return Ok(normalize(sign, s.man.clone(), exp, prec, rnd));
    }
    let (sbc, tbc) = (s.man.bits() as i64, t.man.bits() as i64);
    let extra = (prec as i64 - sbc + tbc + 5).max(5);
    let (quot, rem) = s.man.lsh(extra as u64).div_rem(&t.man);
    Ok(if rem.is_zero() {
        normalize(sign, quot, exp.plus(-extra), prec, rnd)
    } else {
        normalize(sign, quot.lsh(1).add_small(1), exp.plus(-extra - 1), prec, rnd)
    })
}

pub fn sqrt(s: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if s.sign {
        return Err(Fault::Complex);
    }
    if s.man.is_zero() {
        return Ok(s.clone());
    }
    let mut exp = s.exp.clone();
    let odd = exp.is_odd();
    if odd {
        exp = exp.plus(-1);
    } else if s.man.is_one() {
        return Ok(normalize(false, Nat::one(), exp.halved(), prec, rnd));
    }
    let mut shift = (2 * prec as i64 - s.man.bits() as i64 - i64::from(odd) + 4).max(4);
    shift += shift & 1;
    let scaled = s.man.lsh(shift as u64 + u64::from(odd));
    let mut root = scaled.sqrt_floor();
    if !matches!(rnd, Round::Floor | Round::Down) && root.times(&root) != scaled {
        root = root.lsh(1).add_small(1);
        shift += 2;
    }
    Ok(normalize(false, root, exp.plus(-shift).halved(), prec, rnd))
}

pub fn pow_int(s: &Mpf, n: &BigInt, prec: u64, rnd: Round) -> Fallible<Mpf> {
    let odd = n.bit(0);
    if s.is_special() {
        if s.is_nan() {
            return Ok(Mpf::nan());
        }
        return Ok(match n.sign() {
            Sign::Plus if s.sign && odd => Mpf::neg_inf(),
            Sign::Plus => Mpf::inf(),
            Sign::NoSign => Mpf::nan(),
            Sign::Minus => Mpf::zero(),
        });
    }
    if n.is_zero() {
        return Ok(Mpf::one());
    }
    if s.man.is_zero() {
        return if n.is_negative() { Err(Fault::ZeroDivision) } else { Ok(Mpf::zero()) };
    }
    if n.is_one() {
        return Ok(pos(s, prec, rnd));
    }
    if let Some(small) = n.to_i64() {
        if small == 2 {
            return Ok(normalize(false, s.man.times(&s.man), s.exp.sum(&s.exp), prec, rnd));
        }
        if small == -1 {
            return div(&Mpf::one(), s, prec, rnd);
        }
    }
    if n.is_negative() {
        let inverse = pow_int(s, &-n, prec + 5, rnd.reciprocal())?;
        return div(&Mpf::one(), &inverse, prec, rnd);
    }
    let result_sign = s.sign && odd;
    if s.man.is_one() {
        return Ok(Mpf::unit(result_sign, s.exp.times(n)));
    }
    let bc = s.man.bits();
    if let Some(k) = n.to_u32().filter(|k| bc * u64::from(*k) < 1000) {
        return Ok(normalize(result_sign, s.man.pow(k), s.exp.times(n), prec, rnd));
    }
    let rounds_down = rnd == Round::Nearest || rnd.truncates(result_sign);
    let workprec = prec + 4 * n.bits() + 4;
    let cut = |m: &mut Nat, e: &mut Exp| {
        let bits = m.bits();
        if bits > workprec {
            let drop = bits - workprec;
            let inexact = !rounds_down && m.any_below(drop);
            *m = m.rsh(drop);
            if inexact {
                *m = m.add_small(1);
            }
            *e = e.plus(drop as i64);
        }
    };
    let (mut pm, mut pe) = (Nat::one(), Exp::Small(0));
    let (mut man, mut exp) = (s.man.clone(), s.exp.clone());
    let mut n = n.magnitude().clone();
    loop {
        if n.bit(0) {
            pm = pm.times(&man);
            pe = pe.sum(&exp);
            cut(&mut pm, &mut pe);
            n -= 1u32;
            if n.is_zero() {
                break;
            }
        }
        man = man.times(&man);
        exp = exp.sum(&exp);
        cut(&mut man, &mut exp);
        n >>= 1u32;
    }
    Ok(normalize(result_sign, pm, pe, prec, rnd))
}

pub(crate) fn perturb(x: &Mpf, eps_negative: bool, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if rnd == Round::Nearest {
        return Ok(pos(x, prec, rnd));
    }
    let away = if x.sign { matches!(rnd, Round::Down | Round::Ceiling) ^ eps_negative } else { matches!(rnd, Round::Up | Round::Ceiling) ^ eps_negative };
    if away {
        let eps = Mpf::unit(eps_negative, x.exp.plus(x.bc() - prec as i64 - 1));
        add(x, &eps, prec, rnd)
    } else {
        Ok(pos(x, prec, rnd))
    }
}

pub fn cmp(s: &Mpf, t: &Mpf) -> i32 {
    if s.man.is_zero() || t.man.is_zero() {
        if s.is_zero() {
            return -signum(t);
        }
        if t.is_zero() {
            return signum(s);
        }
        if s == t {
            return 0;
        }
        if t.is_nan() || s.is_inf() || t.is_neg_inf() {
            return 1;
        }
        return -1;
    }
    if s.sign != t.sign {
        return if s.sign { -1 } else { 1 };
    }
    let flip = |c: Ordering| {
        let v = match c {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        };
        if s.sign { -v } else { v }
    };
    if s.exp == t.exp {
        return flip(s.man.cmp(&t.man));
    }
    let by_size = s.mag().cmp(&t.mag());
    if by_size != Ordering::Equal {
        return flip(by_size);
    }
    let gap = t.man.bits() as i64 - s.man.bits() as i64;
    if gap > 0 { flip(s.man.lsh(gap as u64).cmp(&t.man)) } else { flip(s.man.cmp(&t.man.lsh((-gap) as u64))) }
}

pub fn lt(s: &Mpf, t: &Mpf) -> bool {
    !s.is_nan() && !t.is_nan() && cmp(s, t) < 0
}

pub fn le(s: &Mpf, t: &Mpf) -> bool {
    !s.is_nan() && !t.is_nan() && cmp(s, t) <= 0
}

pub fn gt(s: &Mpf, t: &Mpf) -> bool {
    !s.is_nan() && !t.is_nan() && cmp(s, t) > 0
}

pub fn ge(s: &Mpf, t: &Mpf) -> bool {
    !s.is_nan() && !t.is_nan() && cmp(s, t) >= 0
}

pub fn min_max<'a>(values: &[&'a Mpf]) -> (&'a Mpf, &'a Mpf) {
    let (mut lo, mut hi) = (values[0], values[0]);
    for &x in &values[1..] {
        if lt(x, lo) {
            lo = x;
        }
        if gt(x, hi) {
            hi = x;
        }
    }
    (lo, hi)
}

fn round_int(s: &Mpf, rnd: Round) -> Mpf {
    if s.is_special() || s.exp >= Exp::Small(0) {
        return s.clone();
    }
    let mag = s.mag_sat();
    if mag < 1 {
        return match (rnd, s.sign) {
            (Round::Ceiling, true) | (Round::Floor, false) => Mpf::zero(),
            (Round::Ceiling, false) => Mpf::one(),
            _ => Mpf::neg_one(),
        };
    }
    pos(s, (s.man.bits() as i64).min(mag) as u64, rnd)
}

pub fn floor(s: &Mpf, prec: u64, rnd: Round) -> Mpf {
    pos(&round_int(s, Round::Floor), prec, rnd)
}

pub fn ceil(s: &Mpf, prec: u64, rnd: Round) -> Mpf {
    pos(&round_int(s, Round::Ceiling), prec, rnd)
}

pub fn sum(xs: &[Mpf], prec: u64, rnd: Round) -> Fallible<Mpf> {
    let mut man = Int::zero();
    let mut exp = Exp::Small(0);
    let max_extra_prec = if prec != 0 { 2 * prec as i64 } else { 1_000_000 };
    let mut special: Option<Mpf> = None;
    for x in xs {
        if !x.man.is_zero() {
            let xman = x.signed_man();
            let delta = x.exp.diff(&exp).saturating();
            if delta >= 0 {
                if delta > max_extra_prec && (man.is_zero() || delta - man.bits() as i64 > max_extra_prec) {
                    man = xman;
                    exp = x.exp.clone();
                } else {
                    man += xman << delta as u64;
                }
            } else if -delta - x.man.bits() as i64 > max_extra_prec {
                if man.is_zero() {
                    man = xman;
                    exp = x.exp.clone();
                }
            } else {
                man = (man << (-delta) as u64) + xman;
                exp = x.exp.clone();
            }
        } else if !x.exp.is_zero() {
            special = Some(add(special.as_ref().unwrap_or(&Mpf::zero()), x, 1, Round::Down)?);
        }
    }
    if let Some(s) = special {
        return Ok(s);
    }
    Ok(from_man_exp(man, exp, prec, rnd))
}
