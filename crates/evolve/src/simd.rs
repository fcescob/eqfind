use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy)]
pub(crate) struct F2([f64; 2]);

#[derive(Clone, Copy)]
pub(crate) struct M2([u64; 2]);

impl M2 {
    #[inline(always)]
    pub(crate) fn new(lanes: [bool; 2]) -> Self {
        Self(lanes.map(|lane| if lane { u64::MAX } else { 0 }))
    }
}

impl F2 {
    #[inline(always)]
    pub(crate) fn splat(x: f64) -> Self {
        Self([x; 2])
    }

    #[inline(always)]
    pub(crate) fn zero() -> Self {
        Self::splat(0.0)
    }

    #[inline(always)]
    pub(crate) fn load(x: &[f64; 2]) -> Self {
        Self(*x)
    }

    #[inline(always)]
    pub(crate) fn store(self, out: &mut [f64; 2]) {
        *out = self.0;
    }

    #[inline(always)]
    pub(crate) fn array(self) -> [f64; 2] {
        self.0
    }

    #[inline(always)]
    pub(crate) fn mul_add(self, b: Self, c: Self) -> Self {
        Self([self.0[0].mul_add(b.0[0], c.0[0]), self.0[1].mul_add(b.0[1], c.0[1])])
    }

    #[inline(always)]
    pub(crate) fn select(mask: M2, a: Self, b: Self) -> Self {
        let lane = |k: usize| f64::from_bits(a.0[k].to_bits() & mask.0[k] | b.0[k].to_bits() & !mask.0[k]);
        Self([lane(0), lane(1)])
    }
}

impl Add for F2 {
    type Output = Self;

    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self([self.0[0] + b.0[0], self.0[1] + b.0[1]])
    }
}

impl Sub for F2 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self([self.0[0] - b.0[0], self.0[1] - b.0[1]])
    }
}

impl Mul for F2 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self([self.0[0] * b.0[0], self.0[1] * b.0[1]])
    }
}

impl Div for F2 {
    type Output = Self;

    #[inline(always)]
    fn div(self, b: Self) -> Self {
        Self([self.0[0] / b.0[0], self.0[1] / b.0[1]])
    }
}

impl Neg for F2 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1]])
    }
}
