use std::hint::black_box;
use std::sync::{LazyLock, RwLock};

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Zero};
use rustc_hash::FxHashMap;

use crate::mpf::{Exp, Fallible, Fault, Mpf, Round, abs, add, cmp, div, from_man_exp, mul, neg, normalize, perturb, pow_int, shift, sqrt, sub};
use crate::nat::{Int, Nat};

const EXP_COSH_CUTOFF: u64 = 600;
const EXP_SERIES_U_CUTOFF: u64 = 1500;
const COS_SIN_CACHE_PREC: u64 = 400;
const COS_SIN_CACHE_STEP: u64 = 8;
const LOG_TAYLOR_PREC: u64 = 2500;
const LOG_TAYLOR_SHIFT: u64 = 9;
const LOG_AGM_MAG_PREC_RATIO: i64 = 20;
const ATAN_TAYLOR_PREC: u64 = 3000;
const ATAN_TAYLOR_SHIFT: u64 = 7;

const MAG_LIMIT: i64 = 1 << 20;

const POWER_LIMIT: i64 = 1 << 14;

fn one_shl(n: u64) -> Int {
    Int::power_of_two(n)
}

fn lshift(x: &Int, n: i64) -> Int {
    if n >= 0 { x << n as u64 } else { x >> (-n) as u64 }
}

fn floor_div(a: Int, k: u64) -> Int {
    a.div_small_floor(k)
}

fn from_fixed(man: Int, wp: u64, prec: u64, rnd: Round) -> Mpf {
    from_man_exp(man, Exp::Small(-(wp as i64)), prec, rnd)
}

fn int_to_f64(x: &Nat) -> f64 {
    x.to_f64()
}

fn f64_to_int(f: f64) -> Int {
    Int::from(Nat::from_f64(f))
}

fn c_pow(x: f64, y: f64) -> f64 {
    x.powf(black_box(y))
}

fn giant_steps(start: u64, target: u64) -> Vec<u64> {
    let mut steps = vec![target];
    while *steps.last().expect("nonempty") > start * 2 {
        steps.push(steps.last().expect("nonempty") / 2 + 2);
    }
    steps.reverse();
    steps
}

fn isqrt_fast(x: &Int) -> Int {
    let bits = x.bits();
    if bits <= 800 {
        let x = x.magnitude();
        let mut y = Nat::from_f64(c_pow(x.to_f64(), 0.5));
        if bits > 100 {
            y = y.plus(&x.div_rem(&y).0).rsh(1);
            if bits > 200 {
                y = y.plus(&x.div_rem(&y).0).rsh(1);
                if bits > 400 {
                    y = y.plus(&x.div_rem(&y).0).rsh(1);
                }
            }
        }
        return Int::from(y);
    }
    let guard_bits = 10u64;
    let x = x.abs() << (2 * guard_bits);
    let mut bc = bits + 2 * guard_bits;
    bc += bc & 1;
    let hbc = bc / 2;
    let startprec = hbc.min(50);
    let head = int_to_f64((&x >> (bc - 2 * startprec)).magnitude());
    let mut r = f64_to_int(2f64.powi(2 * startprec as i32) * c_pow(head, -0.5));
    let mut pp = startprec;
    for p in giant_steps(startprec, hbc) {
        let r2 = (&r * &r) >> (2 * pp - p);
        let xr2 = ((&x >> (bc - p)) * r2) >> p;
        r = (r * ((Int::from(3) << p) - xr2)) >> (pp + 1);
        pp = p;
    }
    (r * (x >> hbc)) >> (pp + guard_bits)
}

struct Memo {
    cell: RwLock<Remembered>,
    compute: fn(u64) -> BigInt,
}

struct Remembered {
    prec: u64,
    value: Option<BigInt>,
    recent: Vec<(u64, Int)>,
}

const MEMO_MARGIN: u32 = 64;

impl Memo {
    const fn new(compute: fn(u64) -> BigInt) -> Memo {
        Memo { cell: RwLock::new(Remembered { prec: 0, value: None, recent: Vec::new() }), compute }
    }

    fn floor(&self, prec: u64) -> BigInt {
        let mut guard = 32u64;
        loop {
            let approx = (self.compute)(prec + guard);
            let modulus = BigInt::one() << guard;
            let low = approx.mod_floor(&modulus);
            let margin = BigInt::from(MEMO_MARGIN);
            if low >= margin && low < modulus - margin {
                return approx >> guard;
            }
            guard += 32;
        }
    }

    fn get(&self, prec: u64) -> Int {
        if let Some((_, hit)) = self.cell.read().expect("no panic while held").recent.iter().find(|(p, _)| *p == prec) {
            return hit.clone();
        }
        let mut cell = self.cell.write().expect("no panic while held");
        if cell.value.is_none() || prec > cell.prec {
            let longer = (prec as f64 * 1.05 + 10.) as u64;
            cell.value = Some(self.floor(longer));
            cell.prec = longer;
        }
        let out = Int::from_bigint(&(cell.value.as_ref().expect("just set") >> (cell.prec - prec)));
        if cell.recent.len() == 16 {
            cell.recent.remove(0);
        }
        cell.recent.push((prec, out.clone()));
        out
    }
}

fn bsp_acot(q: &BigInt, a: u64, b: u64, hyperbolic: bool) -> (BigInt, BigInt, BigInt) {
    if b - a == 1 {
        let a1 = BigInt::from(2 * a + 3);
        let p = if hyperbolic || a & 1 == 1 { BigInt::one() } else { -BigInt::one() };
        return (p, &a1 * q * q, a1);
    }
    let m = (a + b) / 2;
    let (p1, q1, r1) = bsp_acot(q, a, m, hyperbolic);
    let (p2, q2, r2) = bsp_acot(q, m, b, hyperbolic);
    (&q2 * p1 + &r1 * p2, q1 * q2, r1 * r2)
}

fn acot_fixed(a: u64, prec: u64, hyperbolic: bool) -> BigInt {
    let terms = (0.35 * prec as f64 / (a as f64).ln() + 20.) as u64;
    let a = BigInt::from(a);
    let (p, q, _) = bsp_acot(&a, 0, terms, hyperbolic);
    ((p + &q) << prec).div_floor(&(q * a))
}

fn machin(coefs: &[(i64, u64)], prec: u64, hyperbolic: bool) -> BigInt {
    let extraprec = 10;
    let mut s = BigInt::zero();
    for &(c, n) in coefs {
        s += BigInt::from(c) * acot_fixed(n, prec + extraprec, hyperbolic);
    }
    s >> extraprec
}

static LN2: Memo = Memo::new(|prec| machin(&[(18, 26), (-2, 4801), (8, 8749)], prec, true));

pub(crate) fn ln2_fixed(prec: u64) -> Int {
    LN2.get(prec)
}

fn bs_chudnovsky(a: u64, b: u64) -> (BigInt, BigInt, BigInt) {
    if b - a == 1 {
        let wide = BigInt::from(b);
        let g = (BigInt::from(6) * &wide - 5) * (BigInt::from(2) * &wide - 1) * (BigInt::from(6) * &wide - 1);
        let p = wide.pow(3) * BigInt::from(10_939_058_860_032_000u64);
        let mut q: BigInt = &g * (BigInt::from(13_591_409u64) + BigInt::from(545_140_134u64) * &wide);
        if b & 1 == 1 {
            q = -q;
        }
        return (g, p, q);
    }
    let mid = (a + b) / 2;
    let (g1, p1, q1) = bs_chudnovsky(a, mid);
    let (g2, p2, q2) = bs_chudnovsky(mid, b);
    let q = q1 * &p2 + q2 * &g1;
    (g1 * g2, p1 * p2, q)
}

static PI: Memo = Memo::new(|prec| {
    #[allow(clippy::approx_constant)]
    let terms = (prec as f64 / 3.3219280948 / 14.181647462 + 2.) as u64;
    let (_, p, q) = bs_chudnovsky(0, terms);
    let c = BigInt::from(640_320u64);
    let sqrt_c = isqrt_fast(&Int::from_bigint(&(&c << (2 * prec)))).to_bigint();
    (&p * &c * sqrt_c).div_floor(&((q + BigInt::from(13_591_409u64) * p) * 12))
});

pub(crate) fn pi_fixed(prec: u64) -> Int {
    PI.get(prec)
}

fn bspe(a: u64, b: u64) -> (BigInt, BigInt) {
    if b - a == 1 {
        return (BigInt::one(), BigInt::from(b));
    }
    let m = (a + b) / 2;
    let (p1, q1) = bspe(a, m);
    let (p2, q2) = bspe(m, b);
    (p1 * &q2 + p2, q1 * q2)
}

static E: Memo = Memo::new(|prec| {
    let terms = (1.1 * prec as f64 / (prec as f64).ln() + 20.) as u64;
    let (p, q) = bspe(0, terms);
    ((p + &q) << prec).div_floor(&q)
});

fn e_fixed(prec: u64) -> Int {
    E.get(prec)
}

fn constant(fixed: fn(u64) -> Int, prec: u64, rnd: Round) -> Mpf {
    let wp = prec + 20;
    let mut v = fixed(wp);
    if matches!(rnd, Round::Up | Round::Ceiling) {
        v += Int::one();
    }
    from_fixed(v, wp, prec, rnd)
}

pub fn pi(prec: u64, rnd: Round) -> Mpf {
    constant(pi_fixed, prec, rnd)
}

pub fn e(prec: u64, rnd: Round) -> Mpf {
    constant(e_fixed, prec, rnd)
}

struct Series {
    c: Int,
    one: Int,
    wp: u64,
    halvings: u64,
    extra: u64,
    negative: bool,
}

fn series(x: &Int, prec: u64, alternating: bool) -> Series {
    let negative = x.is_negative();
    let r = (0.5 * c_pow(prec as f64, 0.5)) as i64;
    let xmag = x.bits() as i64 - prec as i64;
    let r = (xmag + r).max(0);
    let extra = (10 + 2 * r.max(-xmag)) as u64;
    let r = r as u64;
    let wp = prec + extra;
    let x = x.abs() << (extra - r);
    let one = one_shl(wp);
    let c = if prec < EXP_SERIES_U_CUTOFF {
        let x2 = x.mul_shr(&x, wp);
        let x4 = x2.mul_shr(&x2, wp);
        let mut a = x2.clone();
        let (mut s0, mut s1) = (Int::zero(), Int::zero());
        let mut k = 2u64;
        while !a.is_zero() {
            a.div_small_floor_assign((k - 1) * k);
            s0 += &a;
            k += 2;
            a.div_small_floor_assign((k - 1) * k);
            s1 += &a;
            k += 2;
            a = a.mul_shr(&x4, wp);
        }
        let s1 = x2.mul_shr(&s1, wp);
        if alternating { s1 - s0 + &one } else { s1 + s0 + &one }
    } else {
        let u = (0.3 * c_pow(prec as f64, 0.35)) as usize;
        let x2 = (&x * &x) >> wp;
        let mut a = x2.clone();
        let mut xpowers = vec![one.clone(), x2.clone()];
        for _ in 1..u {
            let next = (xpowers.last().expect("nonempty") * &x2) >> wp;
            xpowers.push(next);
        }
        let mut sums = vec![Int::zero(); u];
        let mut k = 2u64;
        while !a.is_zero() {
            for sum in &mut sums {
                a = floor_div(a, (k - 1) * k);
                if alternating && k & 2 != 0 {
                    *sum -= &a;
                } else {
                    *sum += &a;
                }
                k += 2;
            }
            a = (a * xpowers.last().expect("nonempty")) >> wp;
        }
        let mut c = one.clone();
        for (i, sum) in sums.into_iter().enumerate() {
            c += if i == 0 { sum } else { (sum * &xpowers[i]) >> wp };
        }
        c
    };
    Series { c, one, wp, halvings: r, extra, negative }
}

fn exp_series(x: &Int, prec: u64) -> Int {
    let Series { c, one, wp, halvings, extra, negative } = series(x, prec, false);
    let s = isqrt_fast(&(&c * &c - (one << wp)));
    let mut v = if negative { c - s } else { c + s };
    for _ in 0..halvings {
        v = v.mul_shr(&v, wp);
    }
    v >> extra
}

fn cosine_sine_series(x: &Int, prec: u64, trigonometric: bool) -> (Int, Int) {
    let Series { mut c, one, wp, halvings, extra, negative } = series(x, prec, trigonometric);
    for _ in 0..halvings {
        c = c.mul_shr(&c, wp - 1);
        c -= &one;
    }
    let mut s = isqrt_fast(&((one << wp) - &c * &c));
    if negative {
        s = -s;
    }
    (c >> extra, s >> extra)
}

fn exp_basecase(x: &Int, prec: u64) -> Int {
    if prec > EXP_COSH_CUTOFF {
        return exp_series(x, prec);
    }
    let r = c_pow(prec as f64, 0.5) as u64;
    let prec = prec + r;
    let mut s0 = one_shl(prec);
    let mut s1 = s0.clone();
    let x2 = x.mul_shr(x, prec);
    let mut a = x2.clone();
    let mut k = 2u64;
    while !a.is_zero() {
        a.div_small_floor_assign(k);
        s0 += &a;
        k += 1;
        a.div_small_floor_assign(k);
        s1 += &a;
        k += 1;
        a = a.mul_shr(&x2, prec);
    }
    let mut s = s0 + s1.mul_shr(x, prec);
    for _ in 0..r {
        s = s.mul_shr(&s, prec);
    }
    s >> r
}

fn exp_expneg_basecase(x: &Int, prec: u64) -> (Int, Int) {
    if prec > EXP_COSH_CUTOFF {
        let (cosh, sinh) = cosine_sine_series(x, prec, false);
        return (&cosh + &sinh, cosh - sinh);
    }
    let a = exp_basecase(x, prec);
    let b = one_shl(2 * prec).div_floor(&a);
    (a, b)
}

static COS_SIN_CACHE: LazyLock<RwLock<FxHashMap<u64, (Int, Int)>>> = LazyLock::new(Default::default);

fn cos_sin_basecase(x: &Int, prec: u64) -> (Int, Int) {
    if prec > COS_SIN_CACHE_PREC {
        return cosine_sine_series(x, prec, true);
    }
    let precs = prec - COS_SIN_CACHE_STEP;
    let t = x >> precs;
    let n = t.magnitude().to_u64().expect("the head of a reduced angle is small");
    let offset = COS_SIN_CACHE_PREC - prec;
    let cached = COS_SIN_CACHE.read().expect("no panic while held").get(&n).map(|(c, s)| (c >> offset, s >> offset));
    let (cos_t, sin_t) = match cached {
        Some(pair) => pair,
        None => {
            let w = &t << (10 + COS_SIN_CACHE_PREC - COS_SIN_CACHE_STEP);
            let (c, s) = cosine_sine_series(&w, 10 + COS_SIN_CACHE_PREC, true);
            let (c, s): (Int, Int) = (c >> 10, s >> 10);
            let pair = (&c >> offset, &s >> offset);
            COS_SIN_CACHE.write().expect("no panic while held").insert(n, (c, s));
            pair
        }
    };
    let x = x - (t << precs);
    let mut cos = one_shl(prec);
    let mut sin = x.clone();
    let mut k = 2u64;
    let mut a = -x.mul_shr(&x, prec);
    while !a.is_zero() {
        a.div_small_floor_assign(k);
        cos += &a;
        k += 1;
        a = a.mul_shr(&x, prec);
        a.div_small_floor_assign(k);
        sin += &a;
        k += 1;
        a = -a.mul_shr(&x, prec);
    }
    ((&cos * &cos_t - &sin * &sin_t) >> prec, (sin * cos_t + cos * sin_t) >> prec)
}

fn rotate(c: Int, s: Int, n: &Int) -> (Int, Int) {
    match n.mod4() {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    }
}

fn cos_sin_fixed(x: &Int, prec: u64) -> (Int, Int) {
    let pi2 = pi_fixed(prec - 1);
    let (n, t) = x.div_mod_floor(&pi2);
    let (c, s) = cos_sin_basecase(&t, prec);
    rotate(c, s, &n)
}

fn reduce_ln2(man: Int, exp: i64, mag: i64, wp: u64) -> Fallible<(Int, Int)> {
    if mag > 1 {
        if mag > MAG_LIMIT {
            return Err(Fault::Range);
        }
        let wpmod = wp + mag as u64;
        let t = lshift(&man, exp + wpmod as i64);
        let (n, t) = t.div_mod_floor(&ln2_fixed(wpmod));
        Ok((t >> mag as u64, n))
    } else {
        Ok((lshift(&man, exp + wp as i64), Int::zero()))
    }
}

pub fn exp(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.man().is_zero() {
        return Ok(if x.is_zero() {
            Mpf::one()
        } else if x.is_neg_inf() {
            Mpf::zero()
        } else {
            x.clone()
        });
    }
    let mag = x.mag_sat();
    let wp = prec + 14;
    if prec > 600 && x.exp_sat() >= 0 {
        if mag > MAG_LIMIT {
            return Err(Fault::Range);
        }
        let base = e(wp + (1.45 * mag as f64) as u64, Round::Down);
        return pow_int(&base, &(x.signed_man().to_bigint() << x.exp_sat() as u64), prec, rnd);
    }
    if mag < -(wp as i64) {
        return perturb(&Mpf::one(), x.sign(), prec, rnd);
    }
    let (t, n) = reduce_ln2(x.signed_man(), x.exp_sat(), mag, wp)?;
    let man = exp_basecase(&t, wp);
    Ok(from_man_exp(man, Exp::from_big(n.to_bigint() - wp), prec, rnd))
}

enum Hyperbolic {
    Pair(Mpf, Mpf),
    Tanh(Mpf),
}

fn cosh_sinh_core(x: &Mpf, prec: u64, rnd: Round, tanh: bool) -> Fallible<Hyperbolic> {
    if x.is_special() {
        return Ok(if tanh {
            Hyperbolic::Tanh(if x.is_inf() {
                Mpf::one()
            } else if x.is_neg_inf() {
                Mpf::neg_one()
            } else {
                Mpf::nan()
            })
        } else if x.is_inf() {
            Hyperbolic::Pair(Mpf::inf(), Mpf::inf())
        } else if x.is_neg_inf() {
            Hyperbolic::Pair(Mpf::inf(), Mpf::neg_inf())
        } else {
            Hyperbolic::Pair(Mpf::nan(), Mpf::nan())
        });
    }
    let sign = x.sign();
    let mag = x.mag_sat();
    let mut wp = prec + 14;
    if mag < -4 {
        if mag < -(wp as i64) {
            if tanh {
                return Ok(Hyperbolic::Tanh(perturb(x, !sign, prec, rnd)?));
            }
            return Ok(Hyperbolic::Pair(perturb(&Mpf::one(), false, prec, rnd)?, perturb(x, sign, prec, rnd)?));
        }
        wp += (-mag) as u64;
    }
    if mag > 10 && (mag > 62 || 3 * (1i64 << (mag - 1)) > wp as i64) {
        if tanh {
            let limit = if sign { Mpf::neg_one() } else { Mpf::one() };
            return Ok(Hyperbolic::Tanh(perturb(&limit, !sign, prec, rnd)?));
        }
        let c = shift(&exp(&abs(x), prec, rnd)?, -1);
        let s = if sign { neg(&c) } else { c.clone() };
        return Ok(Hyperbolic::Pair(c, s));
    }
    let (t, n) = reduce_ln2(Int::from(x.man().clone()), x.exp_sat(), mag, wp)?;
    let n = n.to_i64().ok_or(Fault::Range)?;
    let (a, b) = exp_expneg_basecase(&t, wp);
    let b = b >> (2 * n) as u64;
    let cosh = &a + &b;
    let mut sinh = a - b;
    if sign {
        sinh = -sinh;
    }
    if tanh {
        let man = (sinh << wp).div_floor(&cosh);
        return Ok(Hyperbolic::Tanh(from_fixed(man, wp, prec, rnd)));
    }
    let scale = Exp::Small(n - wp as i64 - 1);
    Ok(Hyperbolic::Pair(from_man_exp(cosh, scale.clone(), prec, rnd), from_man_exp(sinh, scale, prec, rnd)))
}

pub fn cosh_sinh(x: &Mpf, prec: u64, rnd: Round) -> Fallible<(Mpf, Mpf)> {
    match cosh_sinh_core(x, prec, rnd, false)? {
        Hyperbolic::Pair(c, s) => Ok((c, s)),
        Hyperbolic::Tanh(_) => unreachable!("asked for the pair"),
    }
}

pub fn cosh(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    Ok(cosh_sinh(x, prec, rnd)?.0)
}

pub fn sinh(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    Ok(cosh_sinh(x, prec, rnd)?.1)
}

pub fn tanh(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    match cosh_sinh_core(x, prec, rnd, true)? {
        Hyperbolic::Tanh(t) => Ok(t),
        Hyperbolic::Pair(..) => unreachable!("asked for tanh"),
    }
}

pub fn mod_pi2(man: &Nat, exp: i64, mag: i64, wp: u64) -> Fallible<(Int, Int, u64)> {
    let man = Int::from(man.clone());
    if mag > 0 {
        if mag > MAG_LIMIT {
            return Err(Fault::Range);
        }
        let mag = mag as u64;
        let mut i = 0u32;
        loop {
            let cancellation_prec = 20u64.checked_shl(i).filter(|c| *c < MAG_LIMIT as u64).ok_or(Fault::Range)?;
            let wpmod = wp + mag + cancellation_prec;
            let pi2 = pi_fixed(wpmod - 1);
            let pi4 = &pi2 >> 1;
            let t = lshift(&man, wpmod as i64 + exp);
            let (n, y) = t.div_mod_floor(&pi2);
            let small = if y > pi4 { &pi2 - &y } else { y.clone() };
            if !(small >> (wp + mag - 10)).is_zero() {
                return Ok((y >> mag, n, wpmod - mag));
            }
            i += 1;
        }
    }
    let wp = wp + (-mag) as u64;
    Ok((lshift(&man, exp + wp as i64), Int::zero(), wp))
}

fn cos_sin_reduced(x: &Mpf, wp: u64) -> Fallible<(Int, Int, u64)> {
    let (t, n, wp) = mod_pi2(x.man(), x.exp_sat(), x.mag_sat(), wp)?;
    let (c, s) = cos_sin_basecase(&t, wp);
    let (c, s) = rotate(c, s, &n);
    Ok((c, if x.sign() { -s } else { s }, wp))
}

fn tiny(x: &Mpf, wp: u64) -> bool {
    x.mag_sat() < -(wp as i64)
}

pub fn cos_sin(x: &Mpf, prec: u64, rnd: Round) -> Fallible<(Mpf, Mpf)> {
    if x.man().is_zero() {
        return Ok(if x.is_zero() { (Mpf::one(), Mpf::zero()) } else { (Mpf::nan(), Mpf::nan()) });
    }
    let wp = prec + 10;
    if tiny(x, wp) {
        return Ok((perturb(&Mpf::one(), true, prec, rnd)?, perturb(x, !x.sign(), prec, rnd)?));
    }
    let (c, s, wp) = cos_sin_reduced(x, wp)?;
    Ok((from_fixed(c, wp, prec, rnd), from_fixed(s, wp, prec, rnd)))
}

pub fn cos(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.man().is_zero() {
        return Ok(if x.is_zero() { Mpf::one() } else { Mpf::nan() });
    }
    let wp = prec + 10;
    if tiny(x, wp) {
        return perturb(&Mpf::one(), true, prec, rnd);
    }
    let (c, _, wp) = cos_sin_reduced(x, wp)?;
    Ok(from_fixed(c, wp, prec, rnd))
}

pub fn sin(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.man().is_zero() {
        return Ok(if x.is_zero() { Mpf::zero() } else { Mpf::nan() });
    }
    let wp = prec + 10;
    if tiny(x, wp) {
        return perturb(x, !x.sign(), prec, rnd);
    }
    let (_, s, wp) = cos_sin_reduced(x, wp)?;
    Ok(from_fixed(s, wp, prec, rnd))
}

pub fn tan(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.man().is_zero() {
        return Ok(if x.is_zero() { Mpf::zero() } else { Mpf::nan() });
    }
    let wp = prec + 10;
    if tiny(x, wp) {
        return perturb(x, x.sign(), prec, rnd);
    }
    let (c, s, _) = cos_sin_reduced(x, wp)?;
    div(&from_man_exp(s, Exp::Small(0), 0, Round::Down), &from_man_exp(c, Exp::Small(0), 0, Round::Down), prec, rnd)
}

fn atanh_series(v: Int, prec: u64) -> Int {
    let v2 = v.mul_shr(&v, prec);
    let v4 = v2.mul_shr(&v2, prec);
    let mut s1 = floor_div(v.clone(), 3);
    let mut term = v.mul_shr(&v4, prec);
    let mut s0 = v;
    let mut k = 5u64;
    while !term.is_zero() {
        s0 += floor_div(term.clone(), k);
        k += 2;
        s1 += floor_div(term.clone(), k);
        term = term.mul_shr(&v4, prec);
        k += 2;
    }
    s0 + s1.mul_shr(&v2, prec)
}

fn log_taylor(x: &Int, prec: u64, r: u64) -> Int {
    let mut x = x.clone();
    for _ in 0..r {
        x = isqrt_fast(&(x << prec));
    }
    let one = one_shl(prec);
    let v = ((&x - &one) << prec).div_floor(&(x + one));
    let negative = v.is_negative();
    let s = atanh_series(v.abs(), prec) << (1 + r);
    if negative { -s } else { s }
}

fn log_cache_prec(prec: u64) -> u64 {
    if prec < 2 { 22 } else { prec.next_power_of_two().min(LOG_TAYLOR_PREC) + 20 }
}

static LOG_CACHE: LazyLock<RwLock<FxHashMap<(u64, u64), Int>>> = LazyLock::new(Default::default);

fn log_taylor_cached(x: &Int, prec: u64) -> Int {
    let n = (x >> (prec - LOG_TAYLOR_SHIFT)).magnitude().to_u64().expect("the head of a reduced argument is small");
    let cached_prec = log_cache_prec(prec);
    let dprec = cached_prec - prec;
    let hit = LOG_CACHE.read().expect("no panic while held").get(&(n, cached_prec)).map(|v| v >> dprec);
    let log_a = match hit {
        Some(v) => v,
        None => {
            let a = Int::from(n as i64) << (cached_prec - LOG_TAYLOR_SHIFT);
            let full = log_taylor(&a, cached_prec, 8);
            let v = &full >> dprec;
            LOG_CACHE.write().expect("no panic while held").insert((n, cached_prec), full);
            v
        }
    };
    let a = Int::from(n as i64) << (prec - LOG_TAYLOR_SHIFT);
    let u = ((x - &a) << LOG_TAYLOR_SHIFT).div_small_floor(n);
    let v = (&u << prec).div_floor(&(one_shl(prec + 1) + u));
    log_a + (atanh_series(v, prec) << 1)
}

fn agm_fixed(mut a: Int, mut b: Int) -> Int {
    let mut i = 0;
    loop {
        let anew = (&a + &b) >> 1;
        if i > 4 && (&a - &anew).abs() < Int::from(8) {
            return a;
        }
        b = isqrt_fast(&(&a * &b));
        a = anew;
        i += 1;
    }
}

fn log_agm(x: &Int, prec: u64) -> Int {
    let x2 = (x * x) >> prec;
    let mut s = x2.clone();
    let mut a = x2.clone();
    let mut b = x2.clone();
    while !a.is_zero() {
        b = (&b * &x2) >> prec;
        a = (&a * &b) >> prec;
        s += &a;
    }
    s += one_shl(prec);
    s = (&s * &s) >> (prec - 2);
    s = (s * isqrt_fast(&(x << prec))) >> prec;
    let mut t = x.clone();
    let mut a = x.clone();
    let mut b = x.clone();
    while !a.is_zero() {
        b = (&b * &x2) >> prec;
        a = (&a * &b) >> prec;
        t += &a;
    }
    t = one_shl(prec) + (t << 1);
    t = (&t * &t) >> prec;
    let p = agm_fixed(s, t);
    (pi_fixed(prec) << prec).div_floor(&p)
}

pub fn log(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.man().is_zero() {
        if x.is_zero() {
            return Ok(Mpf::neg_inf());
        }
        if !x.sign() {
            return Ok(x.clone());
        }
    }
    if x.sign() {
        return Err(Fault::Complex);
    }
    let mut wp = prec + 20;
    let man = x.man();
    if man.is_one() {
        if x.is_one() {
            return Ok(Mpf::zero());
        }
        return Ok(from_fixed(Int::from_bigint(&x.exp().to_big()) * ln2_fixed(wp), wp, prec, rnd));
    }
    let bc = man.bits();
    let mag = x.mag_sat();
    let abs_mag = mag.abs();
    if abs_mag <= 1 {
        let below = abs_mag == 0;
        let tman = if below { Nat::one().lsh(bc).minus(man) } else { man.minus(&Nat::one().lsh(bc - 1)) };
        let tbc = tman.bits();
        let cancellation = bc - tbc;
        if cancellation > wp {
            let t = normalize(below, tman, Exp::Small(abs_mag - bc as i64), tbc, Round::Nearest);
            return perturb(&t, below, prec, rnd);
        }
        wp += cancellation;
    }
    let wide_mag = || if mag.abs() < 1 << 62 { Int::from(mag) } else { Int::from_bigint(&x.mag().to_big()) };
    if abs_mag > 10000 && wide_mag().bits() > wp {
        return Ok(from_fixed(Int::from_bigint(&x.exp().to_big()) * ln2_fixed(wp), wp, prec, rnd));
    }
    if wp <= LOG_TAYLOR_PREC {
        let reduced = lshift(&Int::from(man.clone()), wp as i64 - bc as i64);
        let mut m = log_taylor_cached(&reduced, wp);
        if mag != 0 {
            m += wide_mag() * ln2_fixed(wp);
        }
        return Ok(from_fixed(m, wp, prec, rnd));
    }
    let optimal_mag = (-(wp as i64)).div_euclid(LOG_AGM_MAG_PREC_RATIO);
    let n = Int::from(optimal_mag) - wide_mag();
    wp += (-optimal_mag) as u64;
    let scaled = lshift(&Int::from(man.clone()), optimal_mag - bc as i64 + wp as i64);
    let m = -log_agm(&scaled, wp) - n * ln2_fixed(wp);
    Ok(from_fixed(m, wp, prec, rnd))
}

fn atan_newton(x: &Int, prec: u64) -> Int {
    let start = if prec >= 100 {
        (int_to_f64((x >> (prec - 53)).magnitude()) / 9007199254740992.).atan()
    } else {
        (int_to_f64(x.magnitude()) / 2f64.powi(prec as i32)).atan()
    };
    let mut prevp = 50u64;
    let mut r = f64_to_int(start * 9007199254740992.) >> (53 - prevp);
    let extra_p = 50;
    for wp in giant_steps(prevp, prec) {
        let wp = wp + extra_p;
        r <<= wp - prevp;
        let (cos, sin) = cos_sin_fixed(&r, wp);
        let tan = (sin << wp).div_floor(&cos);
        let target = lshift(x, wp as i64 - prec as i64);
        let a = ((&tan - target) << wp).div_floor(&(one_shl(wp) + ((&tan * &tan) >> wp)));
        r -= a;
        prevp = wp;
    }
    lshift(&r, prec as i64 - prevp as i64)
}

static ATAN_CACHE: LazyLock<RwLock<FxHashMap<(u64, u64), Int>>> = LazyLock::new(Default::default);

fn atan_taylor(x: &Int, prec: u64) -> Int {
    let n = (x >> (prec - ATAN_TAYLOR_SHIFT)).magnitude().to_u64().expect("the head of a reduced argument is small");
    let prec2 = prec.next_power_of_two() + 20;
    let dprec = prec2 - prec;
    let hit = ATAN_CACHE.read().expect("no panic while held").get(&(n, prec2)).map(|v| v >> dprec);
    let atan_a = match hit {
        Some(v) => v,
        None => {
            let a = Int::from(n as i64) << (prec2 - ATAN_TAYLOR_SHIFT);
            let full = atan_newton(&a, prec2);
            let v = &full >> dprec;
            ATAN_CACHE.write().expect("no panic while held").insert((n, prec2), full);
            v
        }
    };
    let a = Int::from(n as i64) << (prec - ATAN_TAYLOR_SHIFT);
    let d = x - &a;
    let v = (&d << prec).div_floor(&(a.mul_shr(&a, prec) + a.mul_shr(&d, prec) + one_shl(prec)));
    let v2 = v.mul_shr(&v, prec);
    let v4 = v2.mul_shr(&v2, prec);
    let mut s1 = floor_div(v.clone(), 3);
    let mut term = v.mul_shr(&v4, prec);
    let mut s0 = v;
    let mut k = 5u64;
    while !term.is_zero() {
        s0 += floor_div(term.clone(), k);
        k += 2;
        s1 += floor_div(term.clone(), k);
        term = term.mul_shr(&v4, prec);
        k += 2;
    }
    atan_a + s0 - s1.mul_shr(&v2, prec)
}

fn atan_inf(negative: bool, prec: u64, rnd: Round) -> Mpf {
    if negative { neg(&shift(&pi(prec, rnd.negative()), -1)) } else { shift(&pi(prec, rnd), -1) }
}

pub fn atan(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.man().is_zero() {
        if x.is_zero() {
            return Ok(Mpf::zero());
        }
        if x.is_nan() {
            return Ok(Mpf::nan());
        }
        return Ok(atan_inf(x.sign(), prec, rnd));
    }
    let sign = x.sign();
    let mag = x.mag_sat();
    if mag > prec as i64 + 20 {
        return Ok(atan_inf(sign, prec, rnd));
    }
    if -mag > prec as i64 + 20 {
        return perturb(x, !sign, prec, rnd);
    }
    let wp = prec + 30 + mag.unsigned_abs();
    let reciprocal = mag >= 2;
    let mut t = if reciprocal { div(&Mpf::one(), x, wp, Round::Down)?.to_fixed(wp as i64)? } else { x.to_fixed(wp as i64)? };
    if sign {
        t = -t;
    }
    let mut a = if wp < ATAN_TAYLOR_PREC { atan_taylor(&t, wp) } else { atan_newton(&t, wp) };
    if reciprocal {
        a = ((pi_fixed(wp) >> 1) + Int::one()) - a;
    }
    if sign {
        a = -a;
    }
    Ok(from_fixed(a, wp, prec, rnd))
}

pub fn asin(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.mag_sat() > 0 && !x.is_one() && !x.is_neg_one() {
        return Err(Fault::Complex);
    }
    let wp = prec + 15;
    let a = mul(x, x, 0, Round::Down);
    let b = add(&Mpf::one(), &sqrt(&sub(&Mpf::one(), &a, wp, Round::Down)?, wp, Round::Down)?, wp, Round::Down)?;
    let c = div(x, &b, wp, Round::Down)?;
    Ok(shift(&atan(&c, prec, rnd)?, 1))
}

pub fn acos(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.mag_sat() > 0 {
        if !x.is_one() && !x.is_neg_one() {
            return Err(Fault::Complex);
        }
        if x.is_neg_one() {
            return Ok(pi(prec, rnd));
        }
    }
    let wp = prec + 15;
    let a = mul(x, x, 0, Round::Down);
    let b = sqrt(&sub(&Mpf::one(), &a, wp, Round::Down)?, wp, Round::Down)?;
    let c = div(&b, &add(&Mpf::one(), x, wp, Round::Down)?, wp, Round::Down)?;
    Ok(shift(&atan(&c, prec, rnd)?, 1))
}

pub fn asinh(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    let mut wp = prec + 20;
    let sign = x.sign();
    let mag = x.mag_sat();
    if mag < -8 {
        if mag < -(wp as i64) {
            return perturb(x, !sign, prec, rnd);
        }
        wp += (-mag) as u64;
    }
    let q = sqrt(&add(&mul(x, x, 0, Round::Down), &Mpf::one(), wp, Round::Down)?, wp, Round::Down)?;
    let q = add(&abs(x), &q, wp, Round::Down)?;
    if sign { Ok(neg(&log(&q, prec, rnd.negative())?)) } else { log(&q, prec, rnd) }
}

pub fn acosh(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    let wp = prec + 15;
    if cmp(x, &Mpf::one()) == -1 {
        return Err(Fault::Complex);
    }
    let q = sqrt(&add(&mul(x, x, 0, Round::Down), &Mpf::neg_one(), wp, Round::Down)?, wp, Round::Down)?;
    log(&add(x, &q, wp, Round::Down)?, prec, rnd)
}

pub fn atanh(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    if x.is_special() {
        if x.is_nan() {
            return Ok(x.clone());
        }
        return Err(Fault::Complex);
    }
    let sign = x.sign();
    let mag = x.mag_sat();
    if mag > 0 {
        if mag == 1 && x.man().is_one() {
            return Ok(if sign { Mpf::neg_inf() } else { Mpf::inf() });
        }
        return Err(Fault::Complex);
    }
    let mut wp = prec + 15;
    if mag < -8 {
        if mag < -(wp as i64) {
            return perturb(x, sign, prec, rnd);
        }
        wp += (-mag) as u64;
    }
    let a = add(x, &Mpf::one(), wp, Round::Down)?;
    let b = sub(&Mpf::one(), x, wp, Round::Down)?;
    Ok(shift(&log(&div(&a, &b, wp, Round::Down)?, prec, rnd)?, -1))
}

pub fn pow(s: &Mpf, t: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    let texp = t.exp_sat();
    if s.sign() && texp < 0 {
        return Err(Fault::Complex);
    }
    if texp >= 0 {
        if texp > POWER_LIMIT && !s.man().is_one() {
            return Err(Fault::Range);
        }
        if texp > MAG_LIMIT {
            return Err(Fault::Range);
        }
        return pow_int(s, &(t.signed_man().to_bigint() << texp as u64), prec, rnd);
    }
    if texp == -1 {
        if t.man().is_one() {
            if t.sign() {
                return div(&Mpf::one(), &sqrt(s, prec + 10, rnd.reciprocal())?, prec, rnd);
            }
            return sqrt(s, prec, rnd);
        }
        let root = sqrt(s, prec + 10, if t.sign() { rnd.reciprocal() } else { rnd })?;
        return pow_int(&root, &t.signed_man().to_bigint(), prec, rnd);
    }
    let c = log(s, prec + 10, rnd)?;
    exp(&mul(t, &c, 0, Round::Down), prec, rnd)
}
