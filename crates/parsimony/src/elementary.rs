use eqfind_core::linalg::fused;

const MAGIC: f64 = 6_755_399_441_055_744.;
const LN2: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];
const QUARTER: [f64; 3] = [1.570_796_326_734_125_6, 6.077_100_506_303_966e-11, 2.022_266_248_795_950_6e-21];
const FAR: f64 = 700.;
const TURNS: f64 = 1_048_576.;

#[inline(always)]
fn each(values: &mut [f64], ordinary: impl Fn(f64) -> bool, near: impl Fn(f64) -> f64, far: impl Fn(f64) -> f64) {
    if values.iter().fold(true, |all, &v| all & ordinary(v)) {
        values.iter_mut().for_each(|v| *v = near(*v));
    } else {
        values.iter_mut().for_each(|v| *v = far(*v));
    }
}

#[inline(always)]
fn polynomial<const N: usize>(x: f64, c: [f64; N]) -> f64 {
    c[..N - 1].iter().rev().fold(c[N - 1], |sum, &c| fused(x, sum, c))
}

pub(crate) fn exp(values: &mut [f64]) {
    each(values, |x| x.abs() <= FAR, exp_near, f64::exp);
}

pub(crate) fn ln(values: &mut [f64]) {
    each(values, |x| (f64::MIN_POSITIVE..=f64::MAX).contains(&x), ln_near, f64::ln);
}

pub(crate) fn sin(values: &mut [f64]) {
    each(values, |x| x.abs() <= TURNS, |x| wave_near(x).0, f64::sin);
}

pub(crate) fn cos(values: &mut [f64]) {
    each(values, |x| x.abs() <= TURNS, |x| wave_near(x).1, f64::cos);
}

pub(crate) fn waves(arg: &[f64], sin: &mut [f64], cos: &mut [f64]) {
    if arg.iter().fold(true, |all, &x| all & (x.abs() <= TURNS)) {
        arg.iter().zip(sin).zip(cos).for_each(|((&x, s), c)| (*s, *c) = wave_near(x));
    } else {
        arg.iter().zip(sin).for_each(|(&x, s)| *s = x.sin());
        arg.iter().zip(cos).for_each(|(&x, c)| *c = x.cos());
    }
}

#[inline(always)]
fn exp_near(x: f64) -> f64 {
    let shifted = x * std::f64::consts::LOG2_E + MAGIC;
    let k = shifted - MAGIC;
    let r = x - k * LN2[0] - k * LN2[1];
    const TAIL: [f64; 12] = [
        1. / 2.,
        1. / 6.,
        1. / 24.,
        1. / 120.,
        1. / 720.,
        1. / 5_040.,
        1. / 40_320.,
        1. / 362_880.,
        1. / 3_628_800.,
        1. / 39_916_800.,
        1. / 479_001_600.,
        1. / 6_227_020_800.,
    ];
    let value = 1. + fused(r * r, polynomial(r, TAIL), r);
    f64::from_bits(value.to_bits().wrapping_add(shifted.to_bits() << 52))
}

#[inline(always)]
fn ln_near(x: f64) -> f64 {
    let bits = x.to_bits();
    let raised = bits.wrapping_add(0x0009_5f61_9980_c432);
    let exponent = raised.wrapping_sub(1_f64.to_bits()) & 0xfff0_0000_0000_0000;
    let f = f64::from_bits(bits.wrapping_sub(exponent)) - 1.;
    const WHOLE: f64 = 4_503_599_627_370_496.;
    let k = f64::from_bits((raised >> 52) | WHOLE.to_bits()) - (WHOLE + 1023.);
    const P: [f64; 7] = [
        6.666_666_666_666_735e-1,
        3.999_999_999_940_942e-1,
        2.857_142_874_366_239e-1,
        2.222_219_843_214_978_4e-1,
        1.818_357_216_161_805e-1,
        1.531_383_769_920_937_3e-1,
        1.479_819_860_511_658_6e-1,
    ];
    let s = f / (2. + f);
    let z = s * s;
    let half = 0.5 * f * f;
    k * LN2[0] - ((half - (s * fused(z, polynomial(z, P), half) + k * LN2[1])) - f)
}

#[inline(always)]
fn wave_near(x: f64) -> (f64, f64) {
    let shifted = x * std::f64::consts::FRAC_2_PI + MAGIC;
    let k = shifted - MAGIC;
    let r = x - k * QUARTER[0] - k * QUARTER[1] - k * QUARTER[2];
    let z = r * r;
    const S: [f64; 6] = [
        -1.666_666_666_666_663_2e-1,
        8.333_333_333_322_49e-3,
        -1.984_126_982_985_795e-4,
        2.755_731_370_707_006_8e-6,
        -2.505_076_025_340_686_3e-8,
        1.589_690_995_211_55e-10,
    ];
    const C: [f64; 6] = [
        4.166_666_666_666_66e-2,
        -1.388_888_888_887_411e-3,
        2.480_158_728_947_673e-5,
        -2.755_731_435_139_066_3e-7,
        2.087_572_321_298_175e-9,
        -1.135_964_755_778_819_5e-11,
    ];
    let sine = fused(z * r, polynomial(z, S), r);
    let most = 1. - 0.5 * z;
    let cosine = most + fused(z * z, polynomial(z, C), (1. - most) - 0.5 * z);
    let at = |turn| {
        let quarter = shifted.to_bits().wrapping_add(turn);
        let value = if quarter & 1 == 0 { sine } else { cosine };
        f64::from_bits(value.to_bits() ^ ((quarter & 2) << 62))
    };
    (at(0), at(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    type Column = fn(&mut [f64]);

    fn worst(column: Column, library: fn(f64) -> f64, x: &[f64]) -> f64 {
        let mut values = x.to_vec();
        column(&mut values);
        let off = |(v, x): (&f64, &f64)| {
            let want = library(*x);
            if *v == want || v.is_nan() && want.is_nan() { 0. } else { (v - want).abs() / (want.abs().next_up() - want.abs()) }
        };
        values.iter().zip(x).map(off).fold(0., f64::max)
    }

    #[test]
    fn columns_of_ordinary_size_agree_with_the_library() {
        let mut rng = Generator::new(5);
        for (size, n) in [(1e-3, 20_000), (1., 20_000), (8., 100_000), (690., 100_000)] {
            let x = rng.uniform_vec(-size, size, n);
            assert!(worst(exp, f64::exp, &x) <= 2.);
            let grown: Vec<f64> = x.iter().map(|v| v.exp()).collect();
            assert!(worst(ln, f64::ln, &grown) <= 2.);
        }
        for size in [1e-3, 1., 8., 1e3, TURNS] {
            let x = rng.uniform_vec(-size, size, 100_000);
            assert!(worst(sin, f64::sin, &x) <= 3., "{size}");
            assert!(worst(cos, f64::cos, &x) <= 3., "{size}");
        }
    }

    #[test]
    fn a_wave_near_its_zeros_and_a_logarithm_near_one_keep_their_digits() {
        let near = |center: f64| (0..200).map(move |i| f64::from_bits(center.to_bits() - 100 + i));
        let zeros: Vec<f64> = [1_u32, 2, 3, 7, 1_001, 333_333, 667_543].iter().flat_map(|&k| near(f64::from(k) * std::f64::consts::FRAC_PI_2)).collect();
        assert!(worst(sin, f64::sin, &zeros) <= 3.);
        assert!(worst(cos, f64::cos, &zeros) <= 3.);
        let ones: Vec<f64> = near(1.).chain(near(std::f64::consts::SQRT_2)).chain(near(0.5_f64.sqrt())).chain([f64::MIN_POSITIVE, f64::MAX]).collect();
        assert!(worst(ln, f64::ln, &ones) <= 2.);
    }

    #[test]
    fn a_column_with_any_other_argument_goes_to_the_library() {
        for odd in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 710., -745., 1e300, 3e7, -1., 0., -0., 1e-310] {
            let x = [0.5, odd, 2.];
            for (column, library) in [(exp as Column, f64::exp as fn(f64) -> f64), (ln, f64::ln), (sin, f64::sin), (cos, f64::cos)] {
                assert!(worst(column, library, &x) <= 3., "{odd}");
            }
        }
    }
}
