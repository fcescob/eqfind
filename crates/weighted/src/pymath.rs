use std::fmt;

pub fn hypot(v: &[f64]) -> f64 {
    let mut max = 0f64;
    let mut found_nan = false;
    for &x in v {
        let x = x.abs();
        found_nan |= x.is_nan();
        if x > max {
            max = x;
        }
    }
    let mut scratch: Vec<f64> = v.iter().map(|x| x.abs()).collect();
    vector_norm(&mut scratch, max, found_nan)
}

fn frexp_exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let significand = bits & ((1 << 52) - 1);
        (64 - significand.leading_zeros() as i32) - 1074
    } else {
        biased - 1022
    }
}

fn power_of_two(e: i32) -> f64 {
    debug_assert!((-1074..=1023).contains(&e));
    if e < -1022 { f64::from_bits(1 << (e + 1074)) } else { f64::from_bits(((1023 + e) as u64) << 52) }
}

fn dl_mul(x: f64, y: f64) -> (f64, f64) {
    let z = x * y;
    (z, x.mul_add(y, -z))
}

fn dl_fast_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let y = (a - x) + b;
    (x, y)
}

fn vector_norm(vec: &mut [f64], max: f64, found_nan: bool) -> f64 {
    if max.is_infinite() {
        return max;
    }
    if found_nan {
        return f64::NAN;
    }
    if max == 0. || vec.len() <= 1 {
        return max;
    }
    let max_e = frexp_exponent(max);
    if max_e < -1023 {
        for x in vec.iter_mut() {
            *x /= f64::MIN_POSITIVE;
        }
        return f64::MIN_POSITIVE * vector_norm(vec, max / f64::MIN_POSITIVE, found_nan);
    }
    let scale = power_of_two(-max_e);
    let (mut csum, mut frac1, mut frac2) = (1f64, 0f64, 0f64);
    for &x in vec.iter() {
        let x = x * scale;
        let (hi, lo) = dl_mul(x, x);
        let (sum, tail) = dl_fast_sum(csum, hi);
        csum = sum;
        frac1 += lo;
        frac2 += tail;
    }
    let mut h = (csum - 1. + (frac1 + frac2)).sqrt();
    let (hi, lo) = dl_mul(-h, h);
    let (sum, tail) = dl_fast_sum(csum, hi);
    csum = sum;
    frac1 += lo;
    frac2 += tail;
    let x = csum - 1. + (frac1 + frac2);
    h += x / (2. * h);
    h / scale
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsumError {
    Overflow,
    OppositeInfinities,
}

impl fmt::Display for FsumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            FsumError::Overflow => "intermediate overflow in fsum",
            FsumError::OppositeInfinities => "-inf + inf in fsum",
        })
    }
}

impl std::error::Error for FsumError {}

pub fn fsum(terms: impl IntoIterator<Item = f64>) -> Result<f64, FsumError> {
    let mut partials: Vec<f64> = Vec::new();
    let (mut special_sum, mut inf_sum) = (0f64, 0f64);
    for term in terms {
        let mut x = term;
        let mut kept = 0;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0. {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        if x != 0. {
            if x.is_finite() {
                partials.push(x);
            } else {
                if term.is_finite() {
                    return Err(FsumError::Overflow);
                }
                if term.is_infinite() {
                    inf_sum += term;
                }
                special_sum += term;
                partials.clear();
            }
        }
    }
    if special_sum != 0. {
        return if inf_sum.is_nan() { Err(FsumError::OppositeInfinities) } else { Ok(special_sum) };
    }
    let Some(mut hi) = partials.pop() else { return Ok(0.) };
    let mut lo = 0.;
    while let Some(y) = partials.pop() {
        let x = hi;
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0. {
            break;
        }
    }
    if let Some(&next) = partials.last()
        && ((lo < 0. && next < 0.) || (lo > 0. && next > 0.))
    {
        let y = lo * 2.;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    Ok(hi)
}
