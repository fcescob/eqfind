use std::cmp::Ordering;

pub(crate) fn descending(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => b.partial_cmp(&a).unwrap_or(Ordering::Equal),
        (left, right) => left.cmp(&right),
    }
}

#[inline]
pub(crate) fn at_least(value: f64, floor: f64) -> f64 {
    if value.is_nan() { value } else { value.max(floor) }
}

pub(crate) fn pairwise_sum32(v: &[f32]) -> f32 {
    let n = v.len();
    if n < 8 {
        let mut acc = -0f32;
        for &x in v {
            acc += x;
        }
        return acc;
    }
    if n <= 128 {
        let (blocks, rest) = v.as_chunks::<8>();
        let mut r = blocks[0];
        for block in &blocks[1..] {
            for (lane, &x) in r.iter_mut().zip(block) {
                *lane += x;
            }
        }
        let mut acc = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in rest {
            acc += x;
        }
        return acc;
    }
    let mut half = n / 2;
    half -= half % 8;
    pairwise_sum32(&v[..half]) + pairwise_sum32(&v[half..])
}

const ASINH_TINY: f64 = 7.450580596923828e-9;

const ASINH_SPLIT: f64 = 4. / 3.;

const ASINH_HUGE: f64 = 134217728.;

#[inline]
pub(crate) fn asinh_argument(a: f64) -> f64 {
    let i = 1. / a;
    let small = a + a / (i.mul_add(i, 1.).sqrt() + i);
    let large = 2. * a + 1. / (a.mul_add(a, 1.).sqrt() + a);
    if a < ASINH_SPLIT { small } else { large }
}

#[inline]
pub(crate) fn asinh_with(x: f64, argument: f64) -> f64 {
    let a = x.abs();
    let value = if a < ASINH_TINY {
        a
    } else if a < ASINH_SPLIT {
        argument.ln_1p()
    } else if a < ASINH_HUGE {
        argument.ln()
    } else {
        a.ln() + std::f64::consts::LN_2
    };
    value.copysign(x)
}

#[inline]
pub(crate) fn cube(x: f64) -> f64 {
    let square = x * x;
    let low = x.mul_add(x, -square);
    let high = square * x;
    high + (square.mul_add(x, -high) + low * x)
}

#[inline]
pub(crate) fn fourth(x: f64) -> f64 {
    let square = x * x;
    let low = x.mul_add(x, -square);
    let high = square * square;
    high + (square.mul_add(square, -high) + 2. * square * low)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asinh(x: f64) -> f64 {
        asinh_with(x, asinh_argument(x.abs()))
    }

    #[test]
    fn asinh_handles_all_magnitude_ranges() {
        let cases: [(f64, f64); 10] = [
            (0., 0.),
            (5e-9, 5e-9),
            (1e-8, 9.999999999999999e-9),
            (0.001, 0.0009999998333334083),
            (0.5, 0.48121182505960347),
            (-1.25, -1.0475930126492587),
            (1.3333333333333333, 1.0986122886681098),
            (1.5, 1.1947632172871094),
            (-37.25, -4.310979248776363),
            (1e9, 21.416413017506354),
        ];
        for (x, expected) in cases {
            assert_eq!(asinh(x).to_bits(), expected.to_bits(), "asinh({x})");
        }
        assert!(asinh(-0.).is_sign_negative());
        assert!(asinh(f64::NAN).is_nan());
        assert_eq!(asinh(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn powers_are_rounded_once() {
        assert_eq!(cube(1.1), 1.3310000000000004);
        assert_eq!(fourth(1.1), 1.4641000000000004);
        assert_eq!(cube(-3.), -27.);
        assert_eq!(fourth(-3.), 81.);
        assert_eq!(cube(0.), 0.);
    }

    #[test]
    fn single_precision_sum_uses_eight_lanes() {
        let mut v = vec![1e-8f32; 35];
        v[9] = 1.;
        assert_eq!(pairwise_sum32(&v), 1. + 2f32.powi(-22));
        assert_eq!(v.iter().fold(0f32, |acc, &x| acc + x), 1. + 2f32.powi(-23));
    }
}
