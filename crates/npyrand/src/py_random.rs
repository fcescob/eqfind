use std::collections::HashSet;

use crate::seed_sequence::int_words;

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyRandom {
    state: [u32; N],
    index: usize,
}

impl PyRandom {
    pub fn new(seed: u64) -> Self {
        Self::from_int(i128::from(seed))
    }

    pub fn from_int(seed: i128) -> Self {
        let (key, len) = int_words(seed.unsigned_abs());
        Self::from_key(&key[..len])
    }

    pub fn from_key(key: &[u32]) -> Self {
        assert!(!key.is_empty(), "init_by_array needs at least one key word");
        let mut mt = [0u32; N];
        mt[0] = 19_650_218;
        for i in 1..N {
            mt[i] = 1_812_433_253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }

        let mut i = 1;
        let mut j = 0;
        for _ in 0..N.max(key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_664_525)).wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_566_083_941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        Self { state: mt, index: N }
    }

    fn refill(&mut self) {
        let mt = &mut self.state;
        let twist = |upper: u32, lower: u32| {
            let y = (upper & UPPER_MASK) | (lower & LOWER_MASK);
            (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 }
        };
        for kk in 0..N - M {
            mt[kk] = mt[kk + M] ^ twist(mt[kk], mt[kk + 1]);
        }
        for kk in N - M..N - 1 {
            mt[kk] = mt[kk + M - N] ^ twist(mt[kk], mt[kk + 1]);
        }
        mt[N - 1] = mt[M - 1] ^ twist(mt[N - 1], mt[0]);
        self.index = 0;
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.refill();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    #[inline]
    pub fn random(&mut self) -> f64 {
        let a = self.next_u32() >> 5;
        let b = self.next_u32() >> 6;
        (f64::from(a) * 67_108_864.0 + f64::from(b)) * (1.0 / 9_007_199_254_740_992.0)
    }

    #[inline]
    pub fn getrandbits(&mut self, k: u32) -> u64 {
        assert!(k <= 64, "getrandbits returns at most 64 bits; use getrandbits_words");
        if k == 0 {
            0
        } else if k <= 32 {
            u64::from(self.next_u32() >> (32 - k))
        } else {
            let low = u64::from(self.next_u32());
            let high = u64::from(self.next_u32() >> (64 - k));
            low | (high << 32)
        }
    }

    pub fn getrandbits_words(&mut self, k: usize) -> Vec<u32> {
        let words = k.div_ceil(32);
        let mut out = Vec::with_capacity(words);
        for i in 0..words {
            let remaining = k - 32 * i;
            let r = self.next_u32();
            out.push(if remaining < 32 { r >> (32 - remaining) } else { r });
        }
        out
    }

    #[inline]
    pub fn randbelow(&mut self, n: u64) -> u64 {
        assert!(n > 0, "randbelow needs a positive bound");
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    pub fn randrange(&mut self, start: i64, stop: i64) -> i64 {
        assert!(start < stop, "empty range in randrange({start}, {stop})");
        let width = (i128::from(stop) - i128::from(start)) as u64;
        (i128::from(start) + i128::from(self.randbelow(width))) as i64
    }

    pub fn randint(&mut self, a: i64, b: i64) -> i64 {
        assert!(a <= b, "empty range in randrange({a}, {})", i128::from(b) + 1);
        let offset = match u64::try_from(i128::from(b) - i128::from(a) + 1) {
            Ok(width) => self.randbelow(width),
            Err(_) => loop {
                let low = self.getrandbits(64);
                if self.next_u32() >> 31 == 0 {
                    break low;
                }
            },
        };
        (i128::from(a) + i128::from(offset)) as i64
    }

    #[inline]
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = self.randbelow(i as u64 + 1) as usize;
            x.swap(i, j);
        }
    }

    pub fn choice<'a, T>(&mut self, seq: &'a [T]) -> &'a T {
        assert!(!seq.is_empty(), "Cannot choose from an empty sequence");
        &seq[self.randbelow(seq.len() as u64) as usize]
    }

    pub fn choices<T: Clone>(&mut self, population: &[T], k: usize) -> Vec<T> {
        assert!(k == 0 || !population.is_empty(), "Cannot choose from an empty population");
        let n = population.len() as f64;
        (0..k).map(|_| population[(self.random() * n).floor() as usize].clone()).collect()
    }

    pub fn choices_weighted<T: Clone>(&mut self, population: &[T], weights: &[f64], k: usize) -> Vec<T> {
        assert_eq!(weights.len(), population.len(), "The number of weights does not match the population");
        let mut running = 0.0;
        let cum_weights: Vec<f64> = weights
            .iter()
            .map(|&w| {
                running += w;
                running
            })
            .collect();
        let total = cum_weights.last().copied().unwrap_or(0.0);
        assert!(total > 0.0, "Total of weights must be greater than zero");
        assert!(total.is_finite(), "Total of weights must be finite");
        let searched = &cum_weights[..cum_weights.len() - 1];
        (0..k)
            .map(|_| {
                let x = self.random() * total;
                population[searched.partition_point(|&c| c <= x)].clone()
            })
            .collect()
    }

    pub fn sample_indices(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n, "Sample larger than population or is negative");
        let mut result = Vec::with_capacity(k);
        if n <= sample_setsize(k) {
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = self.randbelow((n - i) as u64) as usize;
                result.push(pool[j]);
                pool[j] = pool[n - i - 1];
            }
        } else {
            let mut selected = HashSet::with_capacity(k);
            for _ in 0..k {
                let mut j = self.randbelow(n as u64) as usize;
                while !selected.insert(j) {
                    j = self.randbelow(n as u64) as usize;
                }
                result.push(j);
            }
        }
        result
    }

    pub fn sample<T: Clone>(&mut self, population: &[T], k: usize) -> Vec<T> {
        self.sample_indices(population.len(), k).into_iter().map(|i| population[i].clone()).collect()
    }
}

fn sample_setsize(k: usize) -> usize {
    if k <= 5 {
        return 21;
    }
    let mut power = 4usize;
    while power < 3 * k {
        power = power.saturating_mul(4);
    }
    power.saturating_add(21)
}
