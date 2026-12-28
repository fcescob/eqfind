use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, AddAssign, Mul, Neg, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign};

use num_bigint::{BigInt, BigUint, Sign};

const INLINE: usize = 12;

const LONG: usize = 128;

#[derive(Clone)]
pub struct Nat {
    len: usize,
    inline: [u64; INLINE],
    heap: Vec<u64>,
}

impl Nat {
    pub const fn zero() -> Nat {
        Nat { len: 0, inline: [0; INLINE], heap: Vec::new() }
    }

    pub const fn one() -> Nat {
        Nat::from_u64(1)
    }

    pub const fn from_u64(v: u64) -> Nat {
        let mut inline = [0; INLINE];
        inline[0] = v;
        Nat { len: (v != 0) as usize, inline, heap: Vec::new() }
    }

    fn alloc(len: usize) -> Nat {
        Nat { len, inline: [0; INLINE], heap: if len > INLINE { vec![0; len] } else { Vec::new() } }
    }

    #[inline]
    fn buf(&mut self) -> &mut [u64] {
        if self.len <= INLINE { &mut self.inline[..self.len] } else { &mut self.heap[..self.len] }
    }

    fn trimmed(mut self) -> Nat {
        let mut len = self.len;
        {
            let limbs = self.limbs();
            while len > 0 && limbs[len - 1] == 0 {
                len -= 1;
            }
        }
        if self.len > INLINE && len <= INLINE {
            self.inline[..len].copy_from_slice(&self.heap[..len]);
            self.heap = Vec::new();
        }
        self.len = len;
        self
    }

    fn from_limbs(limbs: &[u64]) -> Nat {
        let mut out = Nat::alloc(limbs.len());
        out.buf().copy_from_slice(limbs);
        out.trimmed()
    }

    #[inline]
    pub fn limbs(&self) -> &[u64] {
        if self.len <= INLINE { &self.inline[..self.len] } else { &self.heap[..self.len] }
    }

    pub fn from_biguint(n: &BigUint) -> Nat {
        Nat::from_limbs(&n.to_u64_digits())
    }

    pub fn to_biguint(&self) -> BigUint {
        let bytes: Vec<u8> = self.limbs().iter().flat_map(|l| l.to_le_bytes()).collect();
        BigUint::from_bytes_le(&bytes)
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        self.len == 1 && self.inline[0] == 1
    }

    #[inline]
    pub fn bits(&self) -> u64 {
        match self.limbs().last() {
            Some(top) => 64 * self.len as u64 - u64::from(top.leading_zeros()),
            None => 0,
        }
    }

    pub fn trailing_zeros(&self) -> Option<u64> {
        let at = self.limbs().iter().position(|l| *l != 0)?;
        Some(64 * at as u64 + u64::from(self.limbs()[at].trailing_zeros()))
    }

    #[inline]
    pub fn any_below(&self, n: u64) -> bool {
        self.trailing_zeros().is_some_and(|tz| tz < n)
    }

    pub fn bit(&self, i: u64) -> bool {
        self.limbs().get((i / 64) as usize).is_some_and(|l| l >> (i % 64) & 1 == 1)
    }

    #[inline]
    pub fn low_u64(&self) -> u64 {
        if self.len == 0 { 0 } else { self.limbs()[0] }
    }

    pub fn to_u64(&self) -> Option<u64> {
        (self.len <= 1).then(|| self.low_u64())
    }

    pub fn to_f64(&self) -> f64 {
        let bits = self.bits();
        if bits <= 64 {
            return self.low_u64() as f64;
        }
        let drop = bits - 64;
        let top = self.rsh(drop).low_u64() | u64::from(self.any_below(drop));
        if drop > 1100 { f64::INFINITY } else { top as f64 * 2f64.powi(drop as i32) }
    }

    pub fn from_f64(x: f64) -> Nat {
        debug_assert!(x >= 0. && x.is_finite());
        if x < 18446744073709551616. {
            return Nat::from_u64(x as u64);
        }
        let raw = x.to_bits();
        let exp = ((raw >> 52) & 0x7ff) - 1075;
        Nat::from_u64((raw & ((1u64 << 52) - 1)) | (1 << 52)).lsh(exp)
    }

    pub fn lsh(&self, n: u64) -> Nat {
        if self.len == 0 || n == 0 {
            return self.clone();
        }
        let (whole, part) = ((n / 64) as usize, (n % 64) as u32);
        let a = self.limbs();
        let mut out = Nat::alloc(a.len() + whole + 1);
        let buf = out.buf();
        if part == 0 {
            buf[whole..whole + a.len()].copy_from_slice(a);
        } else {
            let mut carry = 0;
            for (slot, limb) in buf[whole..].iter_mut().zip(a) {
                *slot = (limb << part) | carry;
                carry = limb >> (64 - part);
            }
            buf[whole + a.len()] = carry;
        }
        out.trimmed()
    }

    pub fn rsh(&self, n: u64) -> Nat {
        let (whole, part) = ((n / 64) as usize, (n % 64) as u32);
        if whole >= self.len {
            return Nat::zero();
        }
        if n == 0 {
            return self.clone();
        }
        let a = &self.limbs()[whole..];
        let mut out = Nat::alloc(a.len());
        let buf = out.buf();
        if part == 0 {
            buf.copy_from_slice(a);
        } else {
            for i in 0..a.len() {
                let above = if i + 1 < a.len() { a[i + 1] << (64 - part) } else { 0 };
                buf[i] = (a[i] >> part) | above;
            }
        }
        out.trimmed()
    }

    pub fn plus(&self, other: &Nat) -> Nat {
        let (a, b) = if self.len >= other.len { (self.limbs(), other.limbs()) } else { (other.limbs(), self.limbs()) };
        let mut out = Nat::alloc(a.len() + 1);
        let buf = out.buf();
        let mut carry = false;
        for i in 0..a.len() {
            let (sum, c1) = a[i].overflowing_add(if i < b.len() { b[i] } else { 0 });
            let (sum, c2) = sum.overflowing_add(u64::from(carry));
            buf[i] = sum;
            carry = c1 | c2;
        }
        buf[a.len()] = u64::from(carry);
        out.trimmed()
    }

    pub fn minus(&self, other: &Nat) -> Nat {
        debug_assert!(*self >= *other, "natural subtraction below zero");
        let (a, b) = (self.limbs(), other.limbs());
        let mut out = Nat::alloc(a.len());
        let buf = out.buf();
        let mut borrow = false;
        for i in 0..a.len() {
            let (diff, b1) = a[i].overflowing_sub(if i < b.len() { b[i] } else { 0 });
            let (diff, b2) = diff.overflowing_sub(u64::from(borrow));
            buf[i] = diff;
            borrow = b1 | b2;
        }
        out.trimmed()
    }

    pub fn add_small(&self, v: u64) -> Nat {
        let mut out = self.clone();
        out.add_small_assign(v);
        out
    }

    fn trim(&mut self) {
        if self.len > INLINE {
            *self = std::mem::replace(self, Nat::zero()).trimmed();
            return;
        }
        while self.len > 0 && self.inline[self.len - 1] == 0 {
            self.len -= 1;
        }
    }

    pub fn add_small_assign(&mut self, v: u64) {
        if self.len >= INLINE {
            *self = self.plus(&Nat::from_u64(v));
            return;
        }
        let mut carry = v;
        for limb in &mut self.inline[..self.len] {
            let (sum, over) = limb.overflowing_add(carry);
            *limb = sum;
            carry = u64::from(over);
            if carry == 0 {
                return;
            }
        }
        if carry != 0 {
            self.inline[self.len] = carry;
            self.len += 1;
        }
    }

    pub fn add_assign(&mut self, other: &Nat) {
        if self.len >= INLINE || other.len > self.len {
            *self = self.plus(other);
            return;
        }
        let n = self.len;
        let mut carry = false;
        for i in 0..other.len {
            let (sum, c1) = self.inline[i].overflowing_add(other.inline[i]);
            let (sum, c2) = sum.overflowing_add(u64::from(carry));
            self.inline[i] = sum;
            carry = c1 | c2;
        }
        let mut i = other.len;
        while carry && i < n {
            let (sum, over) = self.inline[i].overflowing_add(1);
            self.inline[i] = sum;
            carry = over;
            i += 1;
        }
        if carry {
            self.inline[n] = 1;
            self.len = n + 1;
        }
    }

    pub fn sub_assign(&mut self, other: &Nat) {
        debug_assert!(*self >= *other, "natural subtraction below zero");
        if self.len > INLINE {
            *self = self.minus(other);
            return;
        }
        let mut borrow = false;
        for i in 0..other.len {
            let (diff, b1) = self.inline[i].overflowing_sub(other.inline[i]);
            let (diff, b2) = diff.overflowing_sub(u64::from(borrow));
            self.inline[i] = diff;
            borrow = b1 | b2;
        }
        let mut i = other.len;
        while borrow {
            let (diff, under) = self.inline[i].overflowing_sub(1);
            self.inline[i] = diff;
            borrow = under;
            i += 1;
        }
        self.trim();
    }

    pub fn shr_assign(&mut self, n: u64) {
        if self.len > INLINE {
            *self = self.rsh(n);
            return;
        }
        let (whole, part) = ((n / 64) as usize, (n % 64) as u32);
        if whole >= self.len {
            self.len = 0;
            return;
        }
        let kept = self.len - whole;
        if part == 0 {
            self.inline.copy_within(whole..self.len, 0);
        } else {
            for i in 0..kept {
                let above = if i + 1 < kept { self.inline[whole + i + 1] << (64 - part) } else { 0 };
                self.inline[i] = (self.inline[whole + i] >> part) | above;
            }
        }
        self.len = kept;
        self.trim();
    }

    pub fn div_small_assign(&mut self, d: u64) -> u64 {
        if self.len > INLINE || d >> 32 != 0 {
            let (q, r) = self.div_rem_small(d);
            *self = q;
            return r;
        }
        assert!(d != 0, "division by zero");
        let mut rem = 0u64;
        for limb in self.inline[..self.len].iter_mut().rev() {
            let high = (rem << 32) | (*limb >> 32);
            let low = ((high % d) << 32) | (*limb & 0xffff_ffff);
            *limb = ((high / d) << 32) | (low / d);
            rem = low % d;
        }
        self.trim();
        rem
    }

    pub fn times_rsh(&self, other: &Nat, shift: u64) -> (Nat, bool) {
        let (a, b) = (self.limbs(), other.limbs());
        if a.is_empty() || b.is_empty() {
            return (Nat::zero(), false);
        }
        let total = a.len() + b.len();
        if total > 2 * INLINE {
            let product = self.times(other);
            let lost = product.any_below(shift);
            return (product.rsh(shift), lost);
        }
        let mut product = [0u64; 2 * INLINE];
        multiply(&mut product[..total], a, b);
        let (whole, part) = ((shift / 64) as usize, (shift % 64) as u32);
        if whole >= total {
            return (Nat::zero(), true);
        }
        let lost = product[..whole].iter().any(|l| *l != 0) || (part != 0 && product[whole] << (64 - part) != 0);
        let kept = total - whole;
        let mut out = Nat::alloc(kept);
        let buf = out.buf();
        if part == 0 {
            buf.copy_from_slice(&product[whole..total]);
        } else {
            for i in 0..kept {
                let above = if i + 1 < kept { product[whole + i + 1] << (64 - part) } else { 0 };
                buf[i] = (product[whole + i] >> part) | above;
            }
        }
        (out.trimmed(), lost)
    }

    pub fn times(&self, other: &Nat) -> Nat {
        let (a, b) = (self.limbs(), other.limbs());
        if a.is_empty() || b.is_empty() {
            return Nat::zero();
        }
        if a.len().min(b.len()) > LONG {
            return Nat::from_biguint(&(self.to_biguint() * other.to_biguint()));
        }
        let mut out = Nat::alloc(a.len() + b.len());
        multiply(out.buf(), a, b);
        out.trimmed()
    }

    pub fn pow(&self, exponent: u32) -> Nat {
        let (mut acc, mut base, mut n) = (Nat::one(), self.clone(), exponent);
        while n > 0 {
            if n & 1 == 1 {
                acc = acc.times(&base);
            }
            n >>= 1;
            if n > 0 {
                base = base.times(&base);
            }
        }
        acc
    }

    pub fn div_rem_small(&self, d: u64) -> (Nat, u64) {
        assert!(d != 0, "division by zero");
        let a = self.limbs();
        let mut out = Nat::alloc(a.len());
        let buf = out.buf();
        let mut rem = 0u64;
        if d >> 32 == 0 {
            for i in (0..a.len()).rev() {
                let high = (rem << 32) | (a[i] >> 32);
                let low = ((high % d) << 32) | (a[i] & 0xffff_ffff);
                buf[i] = ((high / d) << 32) | (low / d);
                rem = low % d;
            }
        } else {
            let scale = d.leading_zeros();
            let (divisor, scaled) = (d << scale, self.lsh(u64::from(scale)));
            let limbs = scaled.limbs();
            if limbs.len() > a.len() {
                rem = limbs[a.len()];
            }
            for i in (0..a.len()).rev() {
                (buf[i], rem) = div_wide(rem, limbs[i], divisor);
            }
            rem >>= scale;
        }
        (out.trimmed(), rem)
    }

    pub fn div_rem(&self, d: &Nat) -> (Nat, Nat) {
        assert!(!d.is_zero(), "division by zero");
        if *self < *d {
            return (Nat::zero(), self.clone());
        }
        if d.len == 1 {
            let (q, r) = self.div_rem_small(d.limbs()[0]);
            return (q, Nat::from_u64(r));
        }
        if d.len > LONG {
            let (a, b) = (self.to_biguint(), d.to_biguint());
            return (Nat::from_biguint(&(&a / &b)), Nat::from_biguint(&(a % b)));
        }
        let n = d.len;
        let m = self.len - n;
        let scale = d.limbs()[n - 1].leading_zeros();
        let divisor = d.lsh(u64::from(scale));
        let v = divisor.limbs();
        let mut dividend = Nat::alloc(self.len + 1);
        {
            let (a, u) = (self.limbs(), dividend.buf());
            if scale == 0 {
                u[..a.len()].copy_from_slice(a);
            } else {
                let mut carry = 0;
                for (slot, limb) in u.iter_mut().zip(a) {
                    *slot = (limb << scale) | carry;
                    carry = limb >> (64 - scale);
                }
                u[a.len()] = carry;
            }
        }
        let u = dividend.buf();
        let mut quotient = Nat::alloc(m + 1);
        let q = quotient.buf();
        let (top, next) = (v[n - 1], v[n - 2]);
        for j in (0..=m).rev() {
            let (mut qhat, mut rhat, mut settled) = if u[j + n] >= top {
                let (r, over) = u[j + n - 1].overflowing_add(top);
                (u64::MAX, r, over)
            } else {
                let (q, r) = div_wide(u[j + n], u[j + n - 1], top);
                (q, r, false)
            };
            while !settled && u128::from(qhat) * u128::from(next) > ((u128::from(rhat) << 64) | u128::from(u[j + n - 2])) {
                qhat -= 1;
                (rhat, settled) = rhat.overflowing_add(top);
            }
            let digit = u128::from(qhat);
            let (mut carry, mut borrow) = (0u64, 0u64);
            for i in 0..n {
                let product = digit * u128::from(v[i]) + u128::from(carry);
                carry = (product >> 64) as u64;
                let (diff, b1) = u[j + i].overflowing_sub(product as u64);
                let (diff, b2) = diff.overflowing_sub(borrow);
                u[j + i] = diff;
                borrow = u64::from(b1) + u64::from(b2);
            }
            let (diff, b1) = u[j + n].overflowing_sub(carry);
            let (diff, b2) = diff.overflowing_sub(borrow);
            u[j + n] = diff;
            if b1 || b2 {
                qhat -= 1;
                let mut carry = false;
                for i in 0..n {
                    let (sum, c1) = u[j + i].overflowing_add(v[i]);
                    let (sum, c2) = sum.overflowing_add(u64::from(carry));
                    u[j + i] = sum;
                    carry = c1 | c2;
                }
                u[j + n] = u[j + n].wrapping_add(u64::from(carry));
            }
            q[j] = qhat;
        }
        for limb in &mut u[n..] {
            *limb = 0;
        }
        let remainder = dividend.trimmed().rsh(u64::from(scale));
        (quotient.trimmed(), remainder)
    }

    pub fn sqrt_floor(&self) -> Nat {
        let bits = self.bits();
        if bits <= 128 {
            let limbs = self.limbs();
            let wide = limbs.iter().rev().fold(0u128, |acc, l| (acc << 64) | u128::from(*l));
            return Nat::from_u64(sqrt_u128(wide));
        }
        let shift = (bits - 127) & !1;
        let head = self.rsh(shift);
        let head = (u128::from(head.limbs()[1]) << 64) | u128::from(head.limbs()[0]);
        let mut r = Nat::from_u64(sqrt_u128(head)).plus(&Nat::one()).lsh(shift / 2);
        let mut good = 62;
        while good <= bits / 2 {
            r = r.plus(&self.div_rem(&r).0).rsh(1);
            good *= 2;
        }
        if r.times(&r) > *self {
            r.sub_assign(&Nat::one());
            if r.times(&r) > *self {
                loop {
                    let next = r.plus(&self.div_rem(&r).0).rsh(1);
                    if next >= r {
                        break;
                    }
                    r = next;
                }
            }
        }
        r
    }
}

fn sqrt_u128(n: u128) -> u64 {
    if n == 0 {
        return 0;
    }
    let seed = (n as f64).sqrt();
    let mut r = if seed >= 18446744073709551615. { u64::MAX } else { (seed as u64).max(1) };
    r = ((u128::from(r) + n / u128::from(r)) >> 1).min(u128::from(u64::MAX)) as u64;
    while u128::from(r) * u128::from(r) > n {
        r -= 1;
    }
    while r < u64::MAX && u128::from(r + 1) * u128::from(r + 1) <= n {
        r += 1;
    }
    r
}

#[inline]
fn div_wide(hi: u64, lo: u64, d: u64) -> (u64, u64) {
    const B: u64 = 1 << 32;
    debug_assert!(d >> 63 == 1 && hi < d);
    let (d1, d0) = (d >> 32, d & 0xffff_ffff);
    let (l1, l0) = (lo >> 32, lo & 0xffff_ffff);
    let mut q1 = hi / d1;
    let mut rhat = hi - q1 * d1;
    while q1 >= B || q1 * d0 > (rhat << 32) + l1 {
        q1 -= 1;
        rhat += d1;
        if rhat >= B {
            break;
        }
    }
    let mid = hi.wrapping_mul(B).wrapping_add(l1).wrapping_sub(q1.wrapping_mul(d));
    let mut q0 = mid / d1;
    rhat = mid - q0 * d1;
    while q0 >= B || q0 * d0 > (rhat << 32) + l0 {
        q0 -= 1;
        rhat += d1;
        if rhat >= B {
            break;
        }
    }
    let rem = mid.wrapping_mul(B).wrapping_add(l0).wrapping_sub(q0.wrapping_mul(d));
    (q1 * B + q0, rem)
}

fn multiply(out: &mut [u64], a: &[u64], b: &[u64]) {
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &y) in b.iter().enumerate() {
            let t = u128::from(x) * u128::from(y) + u128::from(out[i + j]) + u128::from(carry);
            out[i + j] = t as u64;
            carry = (t >> 64) as u64;
        }
        out[i + b.len()] = carry;
    }
}

impl From<u64> for Nat {
    fn from(v: u64) -> Nat {
        Nat::from_u64(v)
    }
}

impl PartialEq for Nat {
    fn eq(&self, other: &Nat) -> bool {
        self.limbs() == other.limbs()
    }
}

impl Eq for Nat {}

impl Ord for Nat {
    fn cmp(&self, other: &Nat) -> Ordering {
        self.len.cmp(&other.len).then_with(|| self.limbs().iter().rev().cmp(other.limbs().iter().rev()))
    }
}

impl PartialOrd for Nat {
    fn partial_cmp(&self, other: &Nat) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for Nat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_biguint())
    }
}

impl fmt::LowerHex for Nat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:x}", self.to_biguint())
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Int {
    neg: bool,
    mag: Nat,
}

impl Int {
    pub const fn zero() -> Int {
        Int { neg: false, mag: Nat::zero() }
    }

    pub const fn one() -> Int {
        Int { neg: false, mag: Nat::one() }
    }

    pub fn new(negative: bool, magnitude: Nat) -> Int {
        Int { neg: negative && !magnitude.is_zero(), mag: magnitude }
    }

    pub fn power_of_two(n: u64) -> Int {
        Int { neg: false, mag: Nat::one().lsh(n) }
    }

    pub fn from_bigint(n: &BigInt) -> Int {
        Int::new(n.sign() == Sign::Minus, Nat::from_biguint(n.magnitude()))
    }

    pub fn to_bigint(&self) -> BigInt {
        BigInt::from_biguint(if self.neg { Sign::Minus } else { Sign::Plus }, self.mag.to_biguint())
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }

    #[inline]
    pub fn is_negative(&self) -> bool {
        self.neg
    }

    pub fn magnitude(&self) -> &Nat {
        &self.mag
    }

    pub fn into_parts(self) -> (bool, Nat) {
        (self.neg, self.mag)
    }

    pub fn abs(&self) -> Int {
        Int { neg: false, mag: self.mag.clone() }
    }

    pub fn bits(&self) -> u64 {
        self.mag.bits()
    }

    pub fn to_i64(&self) -> Option<i64> {
        let v = self.mag.to_u64()?;
        if self.neg { (v <= 1 << 63).then(|| (v as i64).wrapping_neg()) } else { i64::try_from(v).ok() }
    }

    pub fn mod4(&self) -> u32 {
        let low = (self.mag.low_u64() & 3) as u32;
        if self.neg { (4 - low) & 3 } else { low }
    }

    pub fn shr_floor(&self, n: u64) -> Int {
        let shifted = self.mag.rsh(n);
        if self.neg && self.mag.any_below(n) { Int::new(true, shifted.add_small(1)) } else { Int::new(self.neg, shifted) }
    }

    pub fn div_small_floor(mut self, k: u64) -> Int {
        self.div_small_floor_assign(k);
        self
    }

    pub fn div_small_floor_assign(&mut self, k: u64) {
        let rem = self.mag.div_small_assign(k);
        if self.neg {
            if rem != 0 {
                self.mag.add_small_assign(1);
            }
            self.neg = !self.mag.is_zero();
        }
    }

    pub fn mul_shr(&self, other: &Int, shift: u64) -> Int {
        let negative = self.neg != other.neg;
        let (mut mag, lost) = self.mag.times_rsh(&other.mag, shift);
        if negative && lost {
            mag.add_small_assign(1);
        }
        Int::new(negative, mag)
    }

    pub fn shr_floor_assign(&mut self, n: u64) {
        let up = self.neg && self.mag.any_below(n);
        self.mag.shr_assign(n);
        if up {
            self.mag.add_small_assign(1);
        }
        self.neg &= !self.mag.is_zero();
    }

    fn accumulate(&mut self, other_neg: bool, other: &Nat) {
        if self.neg == other_neg {
            self.mag.add_assign(other);
        } else if self.mag >= *other {
            self.mag.sub_assign(other);
            self.neg &= !self.mag.is_zero();
        } else {
            self.mag = other.minus(&self.mag);
            self.neg = other_neg;
        }
    }

    pub fn div_mod_floor(&self, d: &Int) -> (Int, Int) {
        let (q, r) = self.mag.div_rem(&d.mag);
        if self.neg == d.neg {
            return (Int::new(false, q), Int::new(d.neg, r));
        }
        if r.is_zero() {
            return (Int::new(true, q), Int::zero());
        }
        (Int::new(true, q.add_small(1)), Int::new(d.neg, d.mag.minus(&r)))
    }

    pub fn div_floor(&self, d: &Int) -> Int {
        self.div_mod_floor(d).0
    }

    fn sum(&self, other_neg: bool, other: &Nat) -> Int {
        if self.neg == other_neg {
            return Int::new(self.neg, self.mag.plus(other));
        }
        match self.mag.cmp(other) {
            Ordering::Less => Int::new(other_neg, other.minus(&self.mag)),
            _ => Int::new(self.neg, self.mag.minus(other)),
        }
    }
}

impl From<i64> for Int {
    fn from(v: i64) -> Int {
        Int::new(v < 0, Nat::from_u64(v.unsigned_abs()))
    }
}

impl From<Nat> for Int {
    fn from(mag: Nat) -> Int {
        Int { neg: false, mag }
    }
}

impl Ord for Int {
    fn cmp(&self, other: &Int) -> Ordering {
        match (self.neg, other.neg) {
            (false, false) => self.mag.cmp(&other.mag),
            (true, true) => other.mag.cmp(&self.mag),
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
        }
    }
}

impl PartialOrd for Int {
    fn partial_cmp(&self, other: &Int) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for Int {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_bigint())
    }
}

macro_rules! binary {
    ($trait:ident, $method:ident, $ty:ty, |$a:ident, $b:ident| $body:expr) => {
        impl $trait<&$ty> for &$ty {
            type Output = $ty;
            #[inline]
            fn $method(self, other: &$ty) -> $ty {
                let ($a, $b) = (self, other);
                $body
            }
        }
        impl $trait<$ty> for $ty {
            type Output = $ty;
            #[inline]
            fn $method(self, other: $ty) -> $ty {
                $trait::$method(&self, &other)
            }
        }
        impl $trait<&$ty> for $ty {
            type Output = $ty;
            #[inline]
            fn $method(self, other: &$ty) -> $ty {
                $trait::$method(&self, other)
            }
        }
        impl $trait<$ty> for &$ty {
            type Output = $ty;
            #[inline]
            fn $method(self, other: $ty) -> $ty {
                $trait::$method(self, &other)
            }
        }
    };
}

binary!(Add, add, Nat, |a, b| Nat::plus(a, b));
binary!(Sub, sub, Nat, |a, b| Nat::minus(a, b));
binary!(Mul, mul, Nat, |a, b| Nat::times(a, b));
binary!(Add, add, Int, |a, b| a.sum(b.neg, &b.mag));
binary!(Sub, sub, Int, |a, b| a.sum(!b.neg, &b.mag));
binary!(Mul, mul, Int, |a, b| Int::new(a.neg != b.neg, a.mag.times(&b.mag)));

macro_rules! shifts {
    ($ty:ty, $left:expr, $right:expr) => {
        impl Shl<u64> for &$ty {
            type Output = $ty;
            #[inline]
            fn shl(self, n: u64) -> $ty {
                $left(self, n)
            }
        }
        impl Shl<u64> for $ty {
            type Output = $ty;
            #[inline]
            fn shl(self, n: u64) -> $ty {
                $left(&self, n)
            }
        }
        impl Shr<u64> for &$ty {
            type Output = $ty;
            #[inline]
            fn shr(self, n: u64) -> $ty {
                $right(self, n)
            }
        }
        impl Shr<u64> for $ty {
            type Output = $ty;
            #[inline]
            fn shr(self, n: u64) -> $ty {
                $right(&self, n)
            }
        }
        impl ShlAssign<u64> for $ty {
            #[inline]
            fn shl_assign(&mut self, n: u64) {
                *self = $left(self, n);
            }
        }
    };
}

shifts!(Nat, Nat::lsh, Nat::rsh);
shifts!(Int, |a: &Int, n| Int { neg: a.neg, mag: a.mag.lsh(n) }, Int::shr_floor);

impl ShrAssign<u64> for Nat {
    #[inline]
    fn shr_assign(&mut self, n: u64) {
        Nat::shr_assign(self, n);
    }
}

impl ShrAssign<u64> for Int {
    #[inline]
    fn shr_assign(&mut self, n: u64) {
        self.shr_floor_assign(n);
    }
}

impl Neg for Int {
    type Output = Int;
    fn neg(self) -> Int {
        Int::new(!self.neg, self.mag)
    }
}

impl Neg for &Int {
    type Output = Int;
    fn neg(self) -> Int {
        Int::new(!self.neg, self.mag.clone())
    }
}

impl AddAssign<&Int> for Int {
    fn add_assign(&mut self, other: &Int) {
        self.accumulate(other.neg, &other.mag);
    }
}

impl AddAssign<Int> for Int {
    fn add_assign(&mut self, other: Int) {
        self.accumulate(other.neg, &other.mag);
    }
}

impl SubAssign<&Int> for Int {
    fn sub_assign(&mut self, other: &Int) {
        self.accumulate(!other.neg, &other.mag);
    }
}

impl SubAssign<Int> for Int {
    fn sub_assign(&mut self, other: Int) {
        self.accumulate(!other.neg, &other.mag);
    }
}

#[cfg(test)]
mod tests {
    use num_integer::Integer;
    use num_traits::Zero;

    use super::*;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn nat(&mut self, limbs: usize) -> Nat {
            let len = (self.next() % (limbs as u64 + 1)) as usize;
            let digits: Vec<u64> = (0..len)
                .map(|_| match self.next() % 6 {
                    0 => 0,
                    1 => u64::MAX,
                    2 => 1 << (self.next() % 64),
                    _ => self.next(),
                })
                .collect();
            let n = Nat::from_limbs(&digits);
            if self.next().is_multiple_of(4) { n.rsh(self.next() % 64) } else { n }
        }

        fn int(&mut self, limbs: usize) -> Int {
            Int::new(self.next().is_multiple_of(2), self.nat(limbs))
        }
    }

    #[test]
    fn naturals_agree_with_num_bigint() {
        let mut rng = Random(0x9E37_79B9_7F4A_7C15);
        for round in 0..30_000 {
            let size = match round % 100 {
                0 => 300,
                1..=4 => 100,
                5..=14 => 30,
                _ => 9,
            };
            let (a, b) = (rng.nat(size), rng.nat(size));
            let (x, y) = (a.to_biguint(), b.to_biguint());
            assert_eq!(Nat::from_biguint(&x), a);
            assert_eq!(a.bits(), x.bits());
            assert_eq!(a.trailing_zeros(), x.trailing_zeros());
            assert_eq!(a.cmp(&b), x.cmp(&y));
            assert_eq!((&a + &b).to_biguint(), &x + &y);
            assert_eq!((&a * &b).to_biguint(), &x * &y);
            if a >= b {
                assert_eq!((&a - &b).to_biguint(), &x - &y);
            }
            let n = rng.next() % 200;
            assert_eq!((&a << n).to_biguint(), &x << n);
            assert_eq!((&a >> n).to_biguint(), &x >> n);
            assert_eq!(a.bit(n), x.bit(n));
            if !b.is_zero() {
                let (q, r) = a.div_rem(&b);
                assert_eq!((q.to_biguint(), r.to_biguint()), x.div_rem(&y), "{a:?} / {b:?}");
            }
            let small = rng.next() >> (rng.next() % 64);
            if small != 0 {
                let (q, r) = a.div_rem_small(small);
                assert_eq!((q.to_biguint(), BigUint::from(r)), x.div_rem(&BigUint::from(small)));
            }
            assert_eq!(a.sqrt_floor().to_biguint(), x.sqrt(), "sqrt {a:?}");
            let square = &a * &a;
            assert_eq!(square.sqrt_floor(), a);
            if !a.is_zero() {
                assert_eq!(square.add_small(1).sqrt_floor(), a);
                assert_eq!((&square - &Nat::one()).sqrt_floor(), &a - &Nat::one());
            }
            assert_eq!(a.pow(3).to_biguint(), x.pow(3));
            let mut c = a.clone();
            c.add_assign(&b);
            assert_eq!(c.to_biguint(), &x + &y);
            c.sub_assign(&b);
            assert_eq!(c, a);
            c.shr_assign(n);
            assert_eq!(c.to_biguint(), &x >> n);
            let mut c = a.clone();
            c.add_small_assign(small);
            assert_eq!(c.to_biguint(), &x + small);
            if small != 0 {
                let mut c = a.clone();
                let r = c.div_small_assign(small);
                assert_eq!((c.to_biguint(), BigUint::from(r)), x.div_rem(&BigUint::from(small)));
            }
            let (shifted, lost) = a.times_rsh(&b, n);
            let product = &x * &y;
            assert_eq!(shifted.to_biguint(), &product >> n);
            assert_eq!(lost, (&product >> n) << n != product);
        }
    }

    #[test]
    fn wide_division_agrees_with_128_bit_division() {
        let mut rng = Random(0x0123_4567_89AB_CDEF);
        for round in 0..2_000_000 {
            let d = match round % 5 {
                0 => 1 << 63,
                1 => u64::MAX,
                _ => rng.next() | 1 << 63,
            };
            let hi = match round % 7 {
                0 => d - 1,
                1 => 0,
                _ => rng.next() % d,
            };
            let lo = match rng.next() % 4 {
                0 => 0,
                1 => u64::MAX,
                _ => rng.next(),
            };
            let wide = (u128::from(hi) << 64) | u128::from(lo);
            assert_eq!(div_wide(hi, lo, d), ((wide / u128::from(d)) as u64, (wide % u128::from(d)) as u64), "{hi:x} {lo:x} / {d:x}");
        }
    }

    #[test]
    fn integers_follow_python_rounding() {
        let mut rng = Random(0xD1B5_4A32_D192_ED03);
        for _ in 0..40_000 {
            let (a, b) = (rng.int(9), rng.int(5));
            let (x, y) = (a.to_bigint(), b.to_bigint());
            assert_eq!(Int::from_bigint(&x), a);
            assert_eq!(a.cmp(&b), x.cmp(&y));
            assert_eq!((&a + &b).to_bigint(), &x + &y);
            assert_eq!((&a - &b).to_bigint(), &x - &y);
            assert_eq!((&a * &b).to_bigint(), &x * &y);
            let n = rng.next() % 200;
            assert_eq!((&a >> n).to_bigint(), &x >> n);
            assert_eq!((&a << n).to_bigint(), &x << n);
            assert_eq!(a.mod4(), u32::try_from(x.mod_floor(&BigInt::from(4))).unwrap());
            if !y.is_zero() {
                let (q, r) = a.div_mod_floor(&b);
                assert_eq!((q.to_bigint(), r.to_bigint()), x.div_mod_floor(&y), "{a:?} / {b:?}");
            }
            let small = (rng.next() >> (rng.next() % 64)).max(1);
            assert_eq!(a.clone().div_small_floor(small).to_bigint(), x.div_floor(&BigInt::from(small)));
            assert_eq!(a.to_i64(), i64::try_from(&x).ok());
            assert_eq!(a.mul_shr(&b, n).to_bigint(), (&x * &y) >> n);
            let mut c = a.clone();
            c += &b;
            assert_eq!(c.to_bigint(), &x + &y);
            c -= &b;
            assert_eq!(c, a);
            c >>= n;
            assert_eq!(c.to_bigint(), &x >> n);
        }
    }

    #[test]
    fn doubles_round_as_python_does() {
        let mut rng = Random(7);
        for _ in 0..20_000 {
            let a = rng.nat(6);
            let bits = a.bits();
            let expected = if bits <= 53 {
                a.low_u64() as f64
            } else {
                let drop = bits - 53;
                let mut kept = (&a >> drop).low_u64();
                let (half, sticky) = (a.bit(drop - 1), a.any_below(drop - 1));
                if half && (sticky || kept & 1 == 1) {
                    kept += 1;
                }
                kept as f64 * 2f64.powi(drop as i32)
            };
            assert_eq!(a.to_f64().to_bits(), expected.to_bits(), "{a:?}");
            let back = Nat::from_f64(expected);
            assert_eq!(back.to_f64().to_bits(), expected.to_bits());
        }
    }
}
