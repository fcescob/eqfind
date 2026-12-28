#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key(u32, u32);

pub(crate) fn key(seed: u64) -> Key {
    Key((seed >> 32) as u32, seed as u32)
}

fn threefry2x32(key: Key, count: (u32, u32)) -> (u32, u32) {
    const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let ks = [key.0, key.1, key.0 ^ key.1 ^ 0x1BD1_1BDA];
    let (mut x, mut y) = (count.0.wrapping_add(ks[0]), count.1.wrapping_add(ks[1]));
    for round in 0..5 {
        for r in ROTATIONS[round % 2] {
            x = x.wrapping_add(y);
            y = y.rotate_left(r) ^ x;
        }
        x = x.wrapping_add(ks[(round + 1) % 3]);
        y = y.wrapping_add(ks[(round + 2) % 3]).wrapping_add(round as u32 + 1);
    }
    (x, y)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bits {
    key: Key,
    half: usize,
    odd: usize,
}

impl Bits {
    pub(crate) fn new(key: Key, count: usize) -> Self {
        Self { key, half: count / 2, odd: count % 2 }
    }

    #[inline]
    pub(crate) fn word(&self, index: usize) -> u32 {
        let second = self.half + self.odd;
        if index < self.half {
            threefry2x32(self.key, (index as u32, (second + index) as u32)).0
        } else if index >= second {
            threefry2x32(self.key, ((index - second) as u32, index as u32)).1
        } else {
            threefry2x32(self.key, (self.half as u32, 0)).0
        }
    }
}

pub(crate) fn split(key: Key, num: usize) -> Vec<Key> {
    let bits = Bits::new(key, 2 * num);
    (0..num).map(|i| Key(bits.word(2 * i), bits.word(2 * i + 1))).collect()
}

#[inline]
fn uniform(word: u32) -> f32 {
    const BELOW_ONE: f32 = 1. - f32::EPSILON / 2.;
    (word as f32 * (1. / 4_294_967_296.)).min(BELOW_ONE)
}

#[inline]
fn gumbel(word: u32) -> f32 {
    -(-uniform(word).ln()).ln()
}

pub(crate) fn categorical_gumbel(logits: &[f32], bits: &Bits, row: usize) -> usize {
    let base = row * logits.len();
    let (mut best, mut at) = (f32::NEG_INFINITY, 0);
    for (j, &logit) in logits.iter().enumerate() {
        let value = gumbel(bits.word(base + j)) + logit;
        if value > best {
            (best, at) = (value, j);
        }
    }
    at
}

#[derive(Clone, Debug)]
pub(crate) struct InverseCdf {
    cdf: Vec<f32>,
    total: f32,
}

impl InverseCdf {
    pub(crate) fn new(logits: &[f32]) -> Self {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weight = |x: f32| if max.is_infinite() { f32::from(x == max) } else { (x - max).exp() };
        let mut cdf = Vec::with_capacity(logits.len());
        let mut total = 0f32;
        for &x in logits {
            cdf.push(total);
            total += weight(x);
        }
        Self { cdf, total }
    }

    pub(crate) fn sample(&self, word: u32) -> usize {
        let u = uniform(word) * self.total;
        let (mut lo, mut hi) = (0, self.cdf.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if u < self.cdf[mid] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo.saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_and_split_match_vectors() {
        assert_eq!(key(4771), Key(0, 4771));
        assert_eq!(key((1 << 40) + 5), Key(256, 5));
        let keys = split(key(4771), 5);
        let expected = [(2867639839, 1423150509), (1564122518, 1345492239), (1430647210, 1548900956), (2813909197, 744141851), (1568542248, 1521135442)];
        assert_eq!(keys, expected.map(|(a, b)| Key(a, b)));
    }

    #[test]
    fn blocks_are_addressable_by_word() {
        for count in [1usize, 2, 3, 4, 5, 8, 331, 1024, 1025] {
            let k = Key(0x1234_5678, 0x9abc_def0);
            let (half, odd) = (count / 2, count % 2);
            let mut block = vec![0u32; count];
            for i in 0..half {
                let (a, b) = threefry2x32(k, (i as u32, (half + odd + i) as u32));
                block[i] = a;
                block[half + odd + i] = b;
            }
            if odd == 1 {
                block[half] = threefry2x32(k, (half as u32, 0)).0;
            }
            let bits = Bits::new(k, count);
            assert_eq!((0..count).map(|i| bits.word(i)).collect::<Vec<_>>(), block);
        }
    }

    #[test]
    fn uniform_stays_below_one() {
        assert_eq!(uniform(0), 0.);
        assert_eq!(uniform(1 << 31), 0.5);
        assert_eq!(uniform(u32::MAX), f32::from_bits(0x3f7f_ffff));
        assert_eq!(uniform(u32::MAX - 128), f32::from_bits(0x3f7f_ffff));
        assert_eq!(uniform(u32::MAX - 129), f32::from_bits(0x3f7f_ffff));
        assert_eq!(gumbel(0), f32::NEG_INFINITY);
    }

    #[test]
    fn inverse_cdf_samples_from_logits() {
        let table = InverseCdf::new(&[-(4f32.ln()), f32::NEG_INFINITY, -(2f32.ln()), 0.]);
        assert!((table.total - 1.75).abs() < 1e-6);
        let word = |u: f64| (u / 1.75 * 4_294_967_296.) as u32;
        assert_eq!([0.0, 0.2, 0.3, 0.7, 0.8, 1.7].map(|u| table.sample(word(u))), [0, 0, 2, 2, 3, 3]);
        let table = InverseCdf::new(&[0., f32::INFINITY, 1., f32::INFINITY]);
        assert_eq!((table.cdf.as_slice(), table.total), (&[0., 0., 1., 1.][..], 2.));
        assert_eq!([0u32, 1 << 30, 1 << 31, u32::MAX].map(|w| table.sample(w)), [1, 1, 3, 3]);
    }
}
