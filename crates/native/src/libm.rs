const LN_2: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
const TINY: f64 = f64::from_bits(0x3e40_0000_0000_0000);
const HUGE: f64 = f64::from_bits(0x41a0_0000_0000_0000);
const TWO_55: f64 = f64::from_bits(0x4360_0000_0000_0000);
const TWO_M55: f64 = f64::from_bits(0x3c80_0000_0000_0000);

#[inline]
pub fn asinh(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    let a = x.abs();
    let r = if a < TINY {
        if x == 0. {
            return x;
        }
        (a * TWO_55 - f64::MIN_POSITIVE) * TWO_M55
    } else if a <= f64::from_bits(0x3ff5_5555_5555_5555) {
        let inverse = 1. / a;
        (a + a / (inverse + inverse.mul_add(inverse, 1.).sqrt())).ln_1p()
    } else if a <= HUGE {
        ((a + a) + 1. / (a + x.mul_add(x, 1.).sqrt())).ln()
    } else {
        a.ln() + LN_2
    };
    if x < 0. { -r } else { r }
}

#[inline]
pub fn acosh(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    if x < 1. {
        return f64::NAN;
    }
    if x < 1.25 {
        let t = x - 1.;
        return (t + t.mul_add(t, t + t).sqrt()).ln_1p();
    }
    if x < HUGE {
        return ((x + x) + -1. / (x + x.mul_add(x, -1.).sqrt())).ln();
    }
    x.ln() + LN_2
}

#[inline]
pub fn atanh(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    let a = x.abs();
    if a > 1. {
        return (-a).sqrt();
    }
    let r = if a < TINY {
        if x == 0. {
            return x;
        }
        (a * TWO_55 + f64::MIN_POSITIVE) * TWO_M55
    } else {
        ((a + a) / (1. - a)).ln_1p() * 0.5
    };
    if x < 0. { -r } else { r }
}

pub use eqfind_leaf::numpy::tanh as np_tanh;

#[inline(never)]
pub fn sin_cos(x: f64) -> (f64, f64) {
    x.sin_cos()
}

#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    x.powf(std::hint::black_box(y))
}

#[inline]
pub fn np_sign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else if x == 0. {
        0.
    } else {
        x
    }
}

#[inline]
pub fn np_power(x: &[f64], e: f64, out: &mut Vec<f64>) {
    out.clear();
    if e == -1. {
        out.extend(x.iter().map(|&v| 1. / v));
    } else if e == 0. {
        out.extend(x.iter().map(|_| 1.));
    } else if e == 0.5 {
        out.extend(x.iter().map(|&v| v.sqrt()));
    } else if e == 1. {
        out.extend_from_slice(x);
    } else if e == 2. {
        out.extend(x.iter().map(|&v| v * v));
    } else {
        let e = std::hint::black_box(e);
        out.extend(x.iter().map(|&v| v.powf(e)));
    }
}

#[inline]
pub(crate) fn round11(x: f64) -> f64 {
    (x * 1e11).round_ties_even() / 1e11
}
