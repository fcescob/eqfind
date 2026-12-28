use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct I {
    pub lo: f64,
    pub hi: f64,
}

fn sum(a: f64, b: f64, upper: bool) -> f64 {
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let z = s - a;
    let err = (a - (s - z)) + (b - z);
    if upper && err > 0. {
        s.next_up()
    } else if !upper && err < 0. {
        s.next_down()
    } else {
        s
    }
}

impl I {
    pub fn at(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    pub fn mid(self) -> f64 {
        self.lo.midpoint(self.hi)
    }

    pub fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }

    pub fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    pub fn sqrt(self) -> Self {
        if self.lo == self.hi && (self.lo == 0. || self.lo == 1.) {
            return self;
        }
        Self { lo: self.lo.max(0.).sqrt().next_down().max(0.), hi: self.hi.sqrt().next_up() }
    }

    pub fn div_positive(self, d: Self) -> Self {
        if self.magnitude() == 0. || (d.lo == 1. && d.hi == 1.) {
            return self;
        }
        Self { lo: (self.lo / if self.lo < 0. { d.lo } else { d.hi }).next_down(), hi: (self.hi / if self.hi > 0. { d.lo } else { d.hi }).next_up() }
    }
}

impl Add for I {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self { lo: sum(self.lo, b.lo, false), hi: sum(self.hi, b.hi, true) }
    }
}

impl Sub for I {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + Self { lo: -b.hi, hi: -b.lo }
    }
}

impl Mul<f64> for I {
    type Output = Self;
    fn mul(self, x: f64) -> Self {
        if x == 0. || self.magnitude() == 0. {
            return Self::default();
        }
        let (lo, hi) = if x < 0. { (self.hi * x, self.lo * x) } else { (self.lo * x, self.hi * x) };
        if x.abs() == 1. || (self.lo == self.hi && self.lo.abs() == 1.) { Self { lo, hi } } else { Self { lo: lo.next_down(), hi: hi.next_up() } }
    }
}

impl Mul for I {
    type Output = Self;
    fn mul(self, x: Self) -> Self {
        let a = self * x.lo;
        if x.lo == x.hi {
            return a;
        }
        let b = self * x.hi;
        Self { lo: a.lo.min(b.lo), hi: a.hi.max(b.hi) }
    }
}
