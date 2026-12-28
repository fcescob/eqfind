const DEFAULT_POOL_SIZE: usize = 4;
const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

#[inline]
fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

#[inline]
fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^ (result >> XSHIFT)
}

#[inline]
pub(crate) fn int_words(mut n: u128) -> ([u32; 4], usize) {
    let mut words = [0u32; 4];
    let mut len = 0;
    loop {
        words[len] = n as u32;
        len += 1;
        n >>= 32;
        if n == 0 {
            return (words, len);
        }
    }
}

pub(crate) fn mix_entropy(pool: &mut [u32], entropy: &[u32], spawn_key: &[u32]) {
    let n = pool.len();
    let padded = if !spawn_key.is_empty() && entropy.len() < n { n } else { entropy.len() };
    let total = padded + spawn_key.len();
    let word = |i: usize| {
        if i < entropy.len() {
            entropy[i]
        } else if i < padded {
            0
        } else {
            spawn_key[i - padded]
        }
    };

    let mut hash_const = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(if i < total { word(i) } else { 0 }, &mut hash_const);
    }
    for i_src in 0..n {
        for i_dst in 0..n {
            if i_src != i_dst {
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], &mut hash_const));
            }
        }
    }
    for i_src in n..total {
        for slot in pool.iter_mut() {
            *slot = mix(*slot, hashmix(word(i_src), &mut hash_const));
        }
    }
}

pub(crate) fn expand_pool(pool: &[u32], out: &mut [u32]) {
    let mut hash_const = INIT_B;
    for (slot, &src) in out.iter_mut().zip(pool.iter().cycle()) {
        let mut value = src ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        value = value.wrapping_mul(hash_const);
        *slot = value ^ (value >> XSHIFT);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence {
    entropy: Vec<u32>,
    spawn_key: Vec<u32>,
    pool: Vec<u32>,
    n_children_spawned: u32,
}

impl SeedSequence {
    pub fn new(entropy: u64) -> Self {
        Self::from_u128(u128::from(entropy))
    }

    pub fn from_u128(entropy: u128) -> Self {
        let (words, len) = int_words(entropy);
        Self::from_words(&words[..len], &[], DEFAULT_POOL_SIZE, 0)
    }

    pub fn from_seq(entropy: &[u64]) -> Self {
        let mut words = Vec::with_capacity(entropy.len());
        for &e in entropy {
            let (w, len) = int_words(u128::from(e));
            words.extend_from_slice(&w[..len]);
        }
        Self::from_words(&words, &[], DEFAULT_POOL_SIZE, 0)
    }

    pub fn from_words(entropy: &[u32], spawn_key: &[u32], pool_size: usize, n_children_spawned: u32) -> Self {
        assert!(pool_size >= DEFAULT_POOL_SIZE, "The size of the entropy pool should be at least {DEFAULT_POOL_SIZE}");
        let mut pool = vec![0u32; pool_size];
        mix_entropy(&mut pool, entropy, spawn_key);
        Self { entropy: entropy.to_vec(), spawn_key: spawn_key.to_vec(), pool, n_children_spawned }
    }

    pub fn entropy_words(&self) -> &[u32] {
        &self.entropy
    }

    pub fn spawn_key(&self) -> &[u32] {
        &self.spawn_key
    }

    pub fn pool(&self) -> &[u32] {
        &self.pool
    }

    pub fn n_children_spawned(&self) -> u32 {
        self.n_children_spawned
    }

    pub fn generate_state_u32(&self, n_words: usize) -> Vec<u32> {
        let mut state = vec![0u32; n_words];
        expand_pool(&self.pool, &mut state);
        state
    }

    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let words = self.generate_state_u32(2 * n_words);
        let (pairs, _) = words.as_chunks::<2>();
        pairs.iter().map(|&[low, high]| u64::from(low) | (u64::from(high) << 32)).collect()
    }

    pub fn spawn(&mut self, n_children: usize) -> Vec<SeedSequence> {
        let mut key = Vec::with_capacity(self.spawn_key.len() + 1);
        key.extend_from_slice(&self.spawn_key);
        key.push(0);
        let last = key.len() - 1;
        (0..n_children)
            .map(|_| {
                key[last] = self.n_children_spawned;
                self.n_children_spawned += 1;
                Self::from_words(&self.entropy, &key, self.pool.len(), 0)
            })
            .collect()
    }
}
