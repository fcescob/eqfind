use std::hint::black_box;

pub(crate) const EPS: f64 = f64::EPSILON;

#[inline(always)]
pub(crate) fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

#[inline]
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    x.powf(black_box(y))
}

#[inline]
pub(crate) fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[inline]
pub(crate) fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
pub(crate) fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

#[inline]
pub(crate) fn np_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

#[inline]
pub(crate) fn np_sign(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        0.
    }
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

#[inline]
pub(crate) fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn norm_inf(v: &[f64]) -> f64 {
    let mut peak = 0f64;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        peak = peak.max(x.abs());
    }
    peak
}

pub(crate) fn np_min(v: &[f64]) -> f64 {
    let mut low = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < low {
            low = x;
        }
    }
    low
}

pub(crate) fn np_argmin(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x < v[best] {
            best = i;
        }
    }
    best
}

pub(crate) fn np_sum(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 8 {
        let mut acc = 0.;
        for &x in v {
            acc += x;
        }
        acc
    } else if n <= 128 {
        let mut r = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]];
        let mut i = 8;
        while i + 8 <= n {
            for (k, slot) in r.iter_mut().enumerate() {
                *slot += v[i + k];
            }
            i += 8;
        }
        let mut acc = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &v[i..] {
            acc += x;
        }
        acc
    } else {
        let mut half = n / 2;
        half -= half % 8;
        np_sum(&v[..half]) + np_sum(&v[half..])
    }
}

pub(crate) fn nextafter(x: f64, toward: f64) -> f64 {
    if x.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if x == toward {
        return toward;
    }
    if x == 0. {
        return f64::from_bits(1).copysign(toward);
    }
    let bits = x.to_bits();
    let away_from_zero = (toward > x) == (x > 0.);
    f64::from_bits(if away_from_zero { bits + 1 } else { bits - 1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nextafter_steps_one_ulp_in_the_requested_direction() {
        assert_eq!(nextafter(1., 2.), 1. + f64::EPSILON);
        assert_eq!(nextafter(1., 0.), 1. - f64::EPSILON / 2.);
        assert_eq!(nextafter(-1., 0.), -1. + f64::EPSILON / 2.);
        assert_eq!(nextafter(-1., -2.), -1. - f64::EPSILON);
        assert_eq!(nextafter(0., 1.), f64::from_bits(1));
        assert_eq!(nextafter(0., -1.), -f64::from_bits(1));
        assert_eq!(nextafter(f64::MAX, f64::INFINITY), f64::INFINITY);
        assert_eq!(nextafter(3., 3.), 3.);
    }

    #[test]
    fn python_and_numpy_extrema_differ_only_on_nan() {
        assert_eq!(py_max(1., 2.), 2.);
        assert_eq!(py_max(1., f64::NAN), 1.);
        assert!(py_max(f64::NAN, 1.).is_nan());
        assert!(py_min(f64::NAN, 1.).is_nan());
        assert!(np_maximum(1., f64::NAN).is_nan());
        assert!(np_minimum(f64::NAN, 1.).is_nan());
        assert_eq!(np_argmin(&[3., f64::NAN, 1.]), 1);
        assert_eq!(np_argmin(&[3., 1., 1.]), 1);
    }
}
