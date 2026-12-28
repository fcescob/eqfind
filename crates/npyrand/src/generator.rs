use crate::pcg64::Pcg64;
use crate::seed_sequence::{SeedSequence, int_words};
use crate::ziggurat::{EXP_R, FE_DOUBLE, FI_DOUBLE, KE_DOUBLE, KI_DOUBLE, NOR_INV_R, NOR_R, WE_DOUBLE, WI_DOUBLE};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generator {
    bit: Pcg64,
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Self::from_u128(u128::from(seed))
    }

    pub fn from_u128(seed: u128) -> Self {
        let (words, len) = int_words(seed);
        Self { bit: Pcg64::from_entropy_words(&words[..len]) }
    }

    pub fn from_seq(seed: &[u64]) -> Self {
        Self::from_seed_sequence(&SeedSequence::from_seq(seed))
    }

    pub fn from_seed_sequence(seed_sequence: &SeedSequence) -> Self {
        Self { bit: Pcg64::new(seed_sequence) }
    }

    pub fn from_bit_generator(bit_generator: Pcg64) -> Self {
        Self { bit: bit_generator }
    }

    pub fn bit_generator(&mut self) -> &mut Pcg64 {
        &mut self.bit
    }

    #[inline]
    pub fn random(&mut self) -> f64 {
        self.bit.next_double()
    }

    pub fn fill_random(&mut self, out: &mut [f64]) {
        for slot in out {
            *slot = self.bit.next_double();
        }
    }

    pub fn random_vec(&mut self, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n];
        self.fill_random(&mut out);
        out
    }

    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let range = uniform_range(low, high);
        range.mul_add(self.bit.next_double(), low)
    }

    pub fn fill_uniform(&mut self, low: f64, high: f64, out: &mut [f64]) {
        let range = uniform_range(low, high);
        for slot in out {
            *slot = range.mul_add(self.bit.next_double(), low);
        }
    }

    pub fn uniform_vec(&mut self, low: f64, high: f64, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n];
        self.fill_uniform(low, high, &mut out);
        out
    }

    pub fn uniform_columns(&mut self, low: &[f64], high: &[f64], rows: usize) -> Vec<f64> {
        assert_eq!(low.len(), high.len(), "low and high must have the same length");
        for (&lo, &hi) in low.iter().zip(high) {
            uniform_range(lo, hi);
        }
        let mut out = Vec::with_capacity(rows * low.len());
        for _ in 0..rows {
            for (&lo, &hi) in low.iter().zip(high) {
                out.push((hi - lo).mul_add(self.bit.next_double(), lo));
            }
        }
        out
    }

    #[inline]
    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let r = self.bit.next_u64();
            let idx = (r & 0xff) as usize;
            let r = r >> 8;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let magnitude = rabs as f64 * WI_DOUBLE[idx];
            let x = if r & 1 != 0 { -magnitude } else { magnitude };
            if rabs < KI_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -NOR_INV_R * (-self.bit.next_double()).ln_1p();
                    let yy = -(-self.bit.next_double()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 != 0 { -(NOR_R + xx) } else { NOR_R + xx };
                    }
                }
            }
            let edge = (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]).mul_add(self.bit.next_double(), FI_DOUBLE[idx]);
            if edge < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    pub fn fill_standard_normal(&mut self, out: &mut [f64]) {
        for slot in out {
            *slot = self.standard_normal();
        }
    }

    pub fn standard_normal_vec(&mut self, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n];
        self.fill_standard_normal(&mut out);
        out
    }

    #[inline]
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        check_non_negative(scale, "scale");
        scale.mul_add(self.standard_normal(), loc)
    }

    pub fn fill_normal(&mut self, loc: f64, scale: f64, out: &mut [f64]) {
        check_non_negative(scale, "scale");
        for slot in out {
            *slot = scale.mul_add(self.standard_normal(), loc);
        }
    }

    pub fn normal_vec(&mut self, loc: f64, scale: f64, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n];
        self.fill_normal(loc, scale, &mut out);
        out
    }

    #[inline]
    pub fn standard_exponential(&mut self) -> f64 {
        loop {
            let ri = self.bit.next_u64() >> 3;
            let idx = (ri & 0xff) as usize;
            let ri = ri >> 8;
            let x = ri as f64 * WE_DOUBLE[idx];
            if ri < KE_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                return EXP_R - (-self.bit.next_double()).ln_1p();
            }
            let edge = (FE_DOUBLE[idx - 1] - FE_DOUBLE[idx]).mul_add(self.bit.next_double(), FE_DOUBLE[idx]);
            if edge < (-x).exp() {
                return x;
            }
        }
    }

    pub fn standard_exponential_vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.standard_exponential()).collect()
    }

    pub fn standard_gamma(&mut self, shape: f64) -> f64 {
        check_non_negative(shape, "shape");
        self.gamma_unchecked(shape)
    }

    pub fn standard_gamma_vec(&mut self, shape: f64, n: usize) -> Vec<f64> {
        check_non_negative(shape, "shape");
        (0..n).map(|_| self.gamma_unchecked(shape)).collect()
    }

    pub fn gamma(&mut self, shape: f64, scale: f64) -> f64 {
        check_non_negative(scale, "scale");
        scale * self.standard_gamma(shape)
    }

    pub fn gamma_vec(&mut self, shape: f64, scale: f64, n: usize) -> Vec<f64> {
        check_non_negative(shape, "shape");
        check_non_negative(scale, "scale");
        (0..n).map(|_| scale * self.gamma_unchecked(shape)).collect()
    }

    fn gamma_unchecked(&mut self, shape: f64) -> f64 {
        if shape == 1.0 {
            return self.standard_exponential();
        }
        if shape == 0.0 {
            return 0.0;
        }
        if shape < 1.0 {
            loop {
                let u = self.bit.next_double();
                let v = self.standard_exponential();
                if u <= 1.0 - shape {
                    let x = u.powf(1.0 / shape);
                    if x <= v {
                        return x;
                    }
                } else {
                    let y = -((1.0 - u) / shape).ln();
                    let x = shape.mul_add(y, 1.0 - shape).powf(1.0 / shape);
                    if x <= v + y {
                        return x;
                    }
                }
            }
        }
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let (x, v) = loop {
                let x = self.standard_normal();
                let v = c.mul_add(x, 1.0);
                if v <= 0.0 {
                    continue;
                }
                break (x, v);
            };
            let v = v * v * v;
            let u = self.bit.next_double();
            let x2 = x * x;
            if u < (-(0.0331 * x2)).mul_add(x2, 1.0) {
                return b * v;
            }
            if u.ln() < (0.5 * x).mul_add(x, b * (1.0 - v + v.ln())) {
                return b * v;
            }
        }
    }

    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        let (off, range) = closed_range(low, i128::from(high) - 1);
        off.wrapping_add(self.bounded(range)) as i64
    }

    pub fn integers_vec(&mut self, low: i64, high: i64, n: usize) -> Vec<i64> {
        self.integers_closed_vec(low, i128::from(high) - 1, n)
    }

    pub fn integers_endpoint(&mut self, low: i64, high: i64) -> i64 {
        let (off, range) = closed_range(low, i128::from(high));
        off.wrapping_add(self.bounded(range)) as i64
    }

    pub fn integers_endpoint_vec(&mut self, low: i64, high: i64, n: usize) -> Vec<i64> {
        self.integers_closed_vec(low, i128::from(high), n)
    }

    fn integers_closed_vec(&mut self, low: i64, high: i128, n: usize) -> Vec<i64> {
        if n == 0 {
            return Vec::new();
        }
        let (off, range) = closed_range(low, high);
        let mut out = vec![0i64; n];
        self.bounded_fill(range, |value| off.wrapping_add(value) as i64, &mut out);
        out
    }

    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = self.interval(i as u64) as usize;
            x.swap(i, j);
        }
    }

    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = (0..n).collect();
        self.shuffle(&mut out);
        out
    }

    pub fn permutation_of<T: Clone>(&mut self, x: &[T]) -> Vec<T> {
        let mut out = x.to_vec();
        self.shuffle(&mut out);
        out
    }

    pub fn choice_index(&mut self, n: usize) -> usize {
        assert!(n > 0, "a must be a positive integer unless no samples are taken");
        self.bounded(n as u64 - 1) as usize
    }

    pub fn choice(&mut self, n: usize, size: usize, replace: bool) -> Vec<usize> {
        if !replace {
            return self.choice_without_replacement(n, size, true);
        }
        if size == 0 {
            return Vec::new();
        }
        assert!(n > 0, "a must be a positive integer unless no samples are taken");
        let mut out = vec![0usize; size];
        self.bounded_fill(n as u64 - 1, |value| value as usize, &mut out);
        out
    }

    pub fn choice_without_replacement(&mut self, n: usize, size: usize, shuffle: bool) -> Vec<usize> {
        assert!(size <= n, "Cannot take a larger sample than population when replace is False");
        let cutoff = if shuffle { 50 } else { 20 };
        if n > 10_000 && size > n / cutoff {
            let mut idx: Vec<usize> = (0..n).collect();
            self.shuffle_tail(&mut idx, (n - size).max(1));
            return idx.split_off(n - size);
        }

        const EMPTY: u64 = u64::MAX;
        let mask = mask_at_least((1.2 * size as f64) as u64);
        let mut hash_set = vec![EMPTY; mask as usize + 1];
        let mut idx = Vec::with_capacity(size);
        for j in (n - size) as u64..n as u64 {
            let val = self.bounded(j);
            let mut loc = (val & mask) as usize;
            while hash_set[loc] != EMPTY && hash_set[loc] != val {
                loc = (loc + 1) & mask as usize;
            }
            if hash_set[loc] == EMPTY {
                hash_set[loc] = val;
                idx.push(val as usize);
            } else {
                loc = (j & mask) as usize;
                while hash_set[loc] != EMPTY {
                    loc = (loc + 1) & mask as usize;
                }
                hash_set[loc] = j;
                idx.push(j as usize);
            }
        }
        if shuffle {
            self.shuffle_tail(&mut idx, 1);
        }
        idx
    }

    pub fn choice_from<T: Clone>(&mut self, a: &[T], size: usize, replace: bool) -> Vec<T> {
        self.choice(a.len(), size, replace).into_iter().map(|i| a[i].clone()).collect()
    }

    pub fn choice_one<'a, T>(&mut self, a: &'a [T]) -> &'a T {
        &a[self.choice_index(a.len())]
    }

    fn shuffle_tail(&mut self, data: &mut [usize], first: usize) {
        for i in (first..data.len()).rev() {
            let j = self.bounded(i as u64) as usize;
            data.swap(i, j);
        }
    }

    #[inline]
    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mask = mask_at_least(max);
        if max <= 0xffff_ffff {
            loop {
                let value = u64::from(self.bit.next_u32()) & mask;
                if value <= max {
                    return value;
                }
            }
        }
        loop {
            let value = self.bit.next_u64() & mask;
            if value <= max {
                return value;
            }
        }
    }

    #[inline]
    fn bounded(&mut self, range: u64) -> u64 {
        if range == 0 {
            0
        } else if range < 0xffff_ffff {
            u64::from(self.lemire32(range as u32))
        } else if range == 0xffff_ffff {
            u64::from(self.bit.next_u32())
        } else if range == u64::MAX {
            self.bit.next_u64()
        } else {
            self.lemire64(range)
        }
    }

    fn bounded_fill<T>(&mut self, range: u64, map: impl Fn(u64) -> T, out: &mut [T]) {
        if range == 0 {
            for slot in out {
                *slot = map(0);
            }
        } else if range < 0xffff_ffff {
            let range = range as u32;
            for slot in out {
                *slot = map(u64::from(self.lemire32(range)));
            }
        } else if range == 0xffff_ffff {
            for slot in out {
                *slot = map(u64::from(self.bit.next_u32()));
            }
        } else if range == u64::MAX {
            for slot in out {
                *slot = map(self.bit.next_u64());
            }
        } else {
            for slot in out {
                *slot = map(self.lemire64(range));
            }
        }
    }

    #[inline]
    fn lemire32(&mut self, range: u32) -> u32 {
        let range_excl = range + 1;
        let mut m = u64::from(self.bit.next_u32()) * u64::from(range_excl);
        let mut leftover = m as u32;
        if leftover < range_excl {
            let threshold = (u32::MAX - range) % range_excl;
            while leftover < threshold {
                m = u64::from(self.bit.next_u32()) * u64::from(range_excl);
                leftover = m as u32;
            }
        }
        (m >> 32) as u32
    }

    #[inline]
    fn lemire64(&mut self, range: u64) -> u64 {
        let range_excl = range + 1;
        let mut m = u128::from(self.bit.next_u64()) * u128::from(range_excl);
        let mut leftover = m as u64;
        if leftover < range_excl {
            let threshold = (u64::MAX - range) % range_excl;
            while leftover < threshold {
                m = u128::from(self.bit.next_u64()) * u128::from(range_excl);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

#[inline]
fn uniform_range(low: f64, high: f64) -> f64 {
    let range = high - low;
    assert!(range.is_finite(), "high - low range exceeds valid bounds");
    check_non_negative(range, "high - low");
    range
}

#[inline]
fn check_non_negative(value: f64, name: &str) {
    assert!(value.is_nan() || value.is_sign_positive(), "{name} < 0");
}

#[inline]
fn closed_range(low: i64, high: i128) -> (u64, u64) {
    assert!(i128::from(low) <= high, "low > high (or low >= high with an exclusive endpoint)");
    (low as u64, (high - i128::from(low)) as u64)
}

#[inline]
fn mask_at_least(max: u64) -> u64 {
    if max == 0 { 0 } else { u64::MAX >> max.leading_zeros() }
}
