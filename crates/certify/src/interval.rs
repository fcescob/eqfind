use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use eqfind_mpmath::elefun;
use eqfind_mpmath::mpf::{self, Fallible, Mpf, Round};

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Interval {
    pub(crate) lo: Mpf,
    pub(crate) hi: Mpf,
}

const GUARD: u64 = 64;

impl Interval {
    pub(crate) fn point(x: Mpf) -> Interval {
        Interval { lo: x.clone(), hi: x }
    }

    fn whole() -> Interval {
        Interval { lo: Mpf::neg_inf(), hi: Mpf::inf() }
    }

    pub(crate) fn is_bounded(&self) -> bool {
        mpf::gt(&self.lo, &Mpf::neg_inf()) && mpf::lt(&self.hi, &Mpf::inf())
    }
}

fn or(a: Mpf, fallback: Mpf) -> Mpf {
    if a.is_nan() { fallback } else { a }
}

pub(crate) fn from_int(n: &BigInt, prec: u64) -> Interval {
    let exact = Mpf::from_int(n);
    Interval { lo: mpf::pos(&exact, prec, Round::Floor), hi: mpf::pos(&exact, prec, Round::Ceiling) }
}

pub(crate) fn from_f64(x: f64, prec: u64) -> Interval {
    let exact = Mpf::from_f64(x);
    if exact.is_nan() {
        return Interval::whole();
    }
    Interval { lo: mpf::pos(&exact, prec, Round::Floor), hi: mpf::pos(&exact, prec, Round::Ceiling) }
}

pub(crate) fn add(s: &Interval, t: &Interval, prec: u64) -> Fallible<Interval> {
    let a = mpf::add(&s.lo, &t.lo, prec, Round::Floor)?;
    let b = mpf::add(&s.hi, &t.hi, prec, Round::Ceiling)?;
    Ok(Interval { lo: or(a, Mpf::neg_inf()), hi: or(b, Mpf::inf()) })
}

fn neg(s: &Interval) -> Interval {
    Interval { lo: mpf::neg(&s.hi), hi: mpf::neg(&s.lo) }
}

pub(crate) fn abs(s: &Interval, prec: u64) -> Interval {
    let (sas, sbs) = (mpf::signum(&s.lo), mpf::signum(&s.hi));
    if sas >= 0 {
        return Interval { lo: mpf::pos(&s.lo, prec, Round::Floor), hi: mpf::pos(&s.hi, prec, Round::Ceiling) };
    }
    if sbs >= 0 {
        let negsa = mpf::neg(&s.lo);
        let top = if mpf::lt(&negsa, &s.hi) { &s.hi } else { &negsa };
        return Interval { lo: Mpf::zero(), hi: mpf::pos(top, prec, Round::Ceiling) };
    }
    Interval { lo: mpf::pos(&mpf::neg(&s.hi), prec, Round::Floor), hi: mpf::pos(&mpf::neg(&s.lo), prec, Round::Ceiling) }
}

pub(crate) fn mul(s: &Interval, t: &Interval, prec: u64) -> Interval {
    let (sa, sb, ta, tb) = (&s.lo, &s.hi, &t.lo, &t.hi);
    let (sas, sbs, tas, tbs) = (mpf::signum(sa), mpf::signum(sb), mpf::signum(ta), mpf::signum(tb));
    if sas == 0 && sbs == 0 {
        return if ta.is_neg_inf() || tb.is_inf() { Interval::whole() } else { Interval::point(Mpf::zero()) };
    }
    if tas == 0 && tbs == 0 {
        return if sa.is_neg_inf() || sb.is_inf() { Interval::whole() } else { Interval::point(Mpf::zero()) };
    }
    let down = |x: &Mpf, y: &Mpf| mpf::mul(x, y, prec, Round::Floor);
    let up = |x: &Mpf, y: &Mpf| mpf::mul(x, y, prec, Round::Ceiling);
    let (a, b, a_nan, b_nan) = if sas >= 0 {
        if tas >= 0 {
            (down(sa, ta), up(sb, tb), Mpf::zero(), Mpf::inf())
        } else if tbs <= 0 {
            (down(sb, ta), up(sa, tb), Mpf::neg_inf(), Mpf::zero())
        } else {
            (down(sb, ta), up(sb, tb), Mpf::neg_inf(), Mpf::inf())
        }
    } else if sbs <= 0 {
        if tas >= 0 {
            (down(sa, tb), up(sb, ta), Mpf::neg_inf(), Mpf::zero())
        } else if tbs <= 0 {
            (down(sb, tb), up(sa, ta), Mpf::zero(), Mpf::inf())
        } else {
            (down(sa, tb), up(sa, ta), Mpf::neg_inf(), Mpf::inf())
        }
    } else {
        let exact = |x: &Mpf, y: &Mpf| mpf::mul(x, y, 0, Round::Down);
        let cases = [exact(sa, ta), exact(sa, tb), exact(sb, ta), exact(sb, tb)];
        if cases.iter().any(Mpf::is_nan) {
            return Interval::whole();
        }
        let (lo, hi) = mpf::min_max(&[&cases[0], &cases[1], &cases[2], &cases[3]]);
        return Interval { lo: mpf::pos(lo, prec, Round::Floor), hi: mpf::pos(hi, prec, Round::Ceiling) };
    };
    Interval { lo: or(a, a_nan), hi: or(b, b_nan) }
}

fn square(s: &Interval, prec: u64) -> Interval {
    let (sa, sb) = (&s.lo, &s.hi);
    if mpf::ge(sa, &Mpf::zero()) {
        return Interval { lo: mpf::mul(sa, sa, prec, Round::Floor), hi: mpf::mul(sb, sb, prec, Round::Ceiling) };
    }
    if mpf::le(sb, &Mpf::zero()) {
        return Interval { lo: mpf::mul(sb, sb, prec, Round::Floor), hi: mpf::mul(sa, sa, prec, Round::Ceiling) };
    }
    let negsa = mpf::neg(sa);
    let (_, top) = mpf::min_max(&[&negsa, sb]);
    Interval { lo: Mpf::zero(), hi: mpf::mul(top, top, prec, Round::Ceiling) }
}

pub(crate) fn div(s: &Interval, t: &Interval, prec: u64) -> Fallible<Interval> {
    let (sa, sb, ta, tb) = (&s.lo, &s.hi, &t.lo, &t.hi);
    let (sas, sbs, tas, tbs) = (mpf::signum(sa), mpf::signum(sb), mpf::signum(ta), mpf::signum(tb));
    if sas == 0 && sbs == 0 {
        return Ok(if (tas < 0 && tbs > 0) || tas == 0 || tbs == 0 { Interval::whole() } else { Interval::point(Mpf::zero()) });
    }
    if tas < 0 && tbs > 0 {
        return Ok(Interval::whole());
    }
    if tas < 0 {
        return div(&neg(s), &neg(t), prec);
    }
    let down = |x: &Mpf, y: &Mpf| mpf::div(x, y, prec, Round::Floor);
    let up = |x: &Mpf, y: &Mpf| mpf::div(x, y, prec, Round::Ceiling);
    if tas == 0 {
        if (sas < 0 && sbs > 0) || tas == tbs {
            return Ok(Interval::whole());
        }
        if sas >= 0 {
            return Ok(Interval { lo: down(sa, tb)?, hi: Mpf::inf() });
        }
        return Ok(Interval { lo: Mpf::neg_inf(), hi: up(sb, tb)? });
    }
    let (a, b, a_nan, b_nan) = if sas >= 0 {
        (down(sa, tb)?, up(sb, ta)?, Mpf::zero(), Mpf::inf())
    } else if sbs <= 0 {
        (down(sa, ta)?, up(sb, tb)?, Mpf::neg_inf(), Mpf::zero())
    } else {
        (down(sa, ta)?, up(sb, ta)?, Mpf::neg_inf(), Mpf::inf())
    };
    Ok(Interval { lo: or(a, a_nan), hi: or(b, b_nan) })
}

pub(crate) fn sqrt(s: &Interval, prec: u64) -> Fallible<Interval> {
    Ok(Interval { lo: mpf::sqrt(&s.lo, prec, Round::Floor)?, hi: mpf::sqrt(&s.hi, prec, Round::Ceiling)? })
}

pub(crate) fn pow_int(s: &Interval, n: &BigInt, prec: u64) -> Fallible<Interval> {
    if n.is_negative() {
        return div(&Interval::point(Mpf::one()), &pow_int(s, &-n, prec + 20)?, prec);
    }
    if n.is_zero() {
        return Ok(Interval::point(Mpf::one()));
    }
    if n.is_one() {
        return Ok(s.clone());
    }
    if *n == BigInt::from(2) {
        return Ok(square(s, prec));
    }
    let down = |x: &Mpf| mpf::pow_int(x, n, prec, Round::Floor);
    let up = |x: &Mpf| mpf::pow_int(x, n, prec, Round::Ceiling);
    if n.is_odd() || mpf::signum(&s.lo) >= 0 {
        return Ok(Interval { lo: down(&s.lo)?, hi: up(&s.hi)? });
    }
    if mpf::signum(&s.hi) <= 0 {
        return Ok(Interval { lo: down(&s.hi)?, hi: up(&s.lo)? });
    }
    let negsa = mpf::neg(&s.lo);
    let top = if mpf::ge(&negsa, &s.hi) { &negsa } else { &s.hi };
    Ok(Interval { lo: Mpf::zero(), hi: up(top)? })
}

fn certified(direct: Mpf, fine: Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    let margin = mpf::shift(&mpf::abs(&fine), 6 - (prec + GUARD) as i64);
    if rnd == Round::Floor {
        let safe = mpf::sub(&fine, &margin, prec, Round::Floor)?;
        Ok(if mpf::lt(&safe, &direct) { safe } else { direct })
    } else {
        let safe = mpf::add(&fine, &margin, prec, Round::Ceiling)?;
        Ok(if mpf::gt(&safe, &direct) { safe } else { direct })
    }
}

fn exp_bound(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    let direct = elefun::exp(x, prec, rnd)?;
    if x.is_zero() || x.is_special() {
        return Ok(direct);
    }
    certified(direct, elefun::exp(x, prec + GUARD, rnd)?, prec, rnd)
}

fn log_bound(x: &Mpf, prec: u64, rnd: Round) -> Fallible<Mpf> {
    let direct = elefun::log(x, prec, rnd)?;
    if x.is_one() || x.is_zero() || x.is_special() {
        return Ok(direct);
    }
    certified(direct, elefun::log(x, prec + GUARD, rnd)?, prec, rnd)
}

pub(crate) fn exp(s: &Interval, prec: u64) -> Fallible<Interval> {
    Ok(Interval { lo: exp_bound(&s.lo, prec, Round::Floor)?, hi: exp_bound(&s.hi, prec, Round::Ceiling)? })
}

pub(crate) fn log(s: &Interval, prec: u64) -> Fallible<Interval> {
    Ok(Interval { lo: log_bound(&s.lo, prec, Round::Floor)?, hi: log_bound(&s.hi, prec, Round::Ceiling)? })
}

fn constant(value: fn(u64, Round) -> Mpf, prec: u64) -> Fallible<Interval> {
    Ok(Interval {
        lo: certified(value(prec, Round::Floor), value(prec + GUARD, Round::Floor), prec, Round::Floor)?,
        hi: certified(value(prec, Round::Ceiling), value(prec + GUARD, Round::Ceiling), prec, Round::Ceiling)?,
    })
}

pub(crate) fn pi(prec: u64) -> Fallible<Interval> {
    constant(elefun::pi, prec)
}

pub(crate) fn e(prec: u64) -> Fallible<Interval> {
    constant(elefun::e, prec)
}

fn cos_sin_quadrant(x: &Mpf, wp: u64) -> Fallible<(Mpf, Mpf, BigInt)> {
    if x.is_zero() {
        return Ok((Mpf::one(), Mpf::zero(), BigInt::zero()));
    }
    let (c, s) = elefun::cos_sin(x, wp, Round::Down)?;
    let n = if x.mag_sat() <= 0 { BigInt::zero() } else { elefun::mod_pi2(x.man(), x.exp_sat(), x.mag_sat(), 15)?.1.to_bigint() };
    Ok((c, s, if x.sign() { -BigInt::one() - n } else { n }))
}

pub(crate) fn cos_sin(x: &Interval, prec: u64) -> Fallible<(Interval, Interval)> {
    let full = || Interval { lo: Mpf::neg_one(), hi: Mpf::one() };
    if x.lo.is_zero() && x.hi.is_zero() {
        return Ok((Interval::point(Mpf::one()), Interval::point(Mpf::zero())));
    }
    let unbounded = |v: &Mpf| v.is_inf() || v.is_neg_inf();
    if unbounded(&x.lo) || unbounded(&x.hi) {
        return Ok((full(), full()));
    }
    let wp = prec + 20;
    let (ca, sa, na) = cos_sin_quadrant(&x.lo, wp)?;
    let (cb, sb, nb) = cos_sin_quadrant(&x.hi, wp)?;
    let (mut ca, mut cb) = if mpf::lt(&cb, &ca) { (cb, ca) } else { (ca, cb) };
    let (mut sa, mut sb) = if mpf::lt(&sb, &sa) { (sb, sa) } else { (sa, sb) };
    if na != nb {
        if &nb - &na >= BigInt::from(4) {
            return Ok((full(), full()));
        }
        let four = BigInt::from(4);
        let crosses = |offset: i32| (&na - offset).div_floor(&four) != (&nb - offset).div_floor(&four);
        if crosses(0) {
            cb = Mpf::one();
        }
        if crosses(2) {
            ca = Mpf::neg_one();
        }
        if crosses(1) {
            sb = Mpf::one();
        }
        if crosses(3) {
            sa = Mpf::neg_one();
        }
    }
    let nudge = mpf::shift(&Mpf::one(), 10 - wp as i64);
    let more = mpf::add(&Mpf::one(), &nudge, 0, Round::Down)?;
    let less = mpf::sub(&Mpf::one(), &nudge, 0, Round::Down)?;
    let finalize = |v: Mpf, rnd: Round| -> Mpf {
        let p = if v.sign() == (rnd == Round::Floor) { &more } else { &less };
        let v = mpf::mul(&v, p, prec, rnd);
        if v.mag_sat() >= 1 {
            return if v.sign() { Mpf::neg_one() } else { Mpf::one() };
        }
        v
    };
    ca = finalize(ca, Round::Floor);
    cb = finalize(cb, Round::Ceiling);
    sa = finalize(sa, Round::Floor);
    sb = finalize(sb, Round::Ceiling);
    Ok((Interval { lo: ca, hi: cb }, Interval { lo: sa, hi: sb }))
}
