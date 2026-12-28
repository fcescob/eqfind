use crate::seed_sequence::{SeedSequence, expand_pool, mix_entropy};

const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    pub fn new(seed_sequence: &SeedSequence) -> Self {
        Self::from_pool(seed_sequence.pool())
    }

    pub(crate) fn from_entropy_words(entropy: &[u32]) -> Self {
        let mut pool = [0u32; 4];
        mix_entropy(&mut pool, entropy, &[]);
        Self::from_pool(&pool)
    }

    fn from_pool(pool: &[u32]) -> Self {
        let mut words = [0u32; 8];
        expand_pool(pool, &mut words);
        let val = |i: usize| u128::from(words[2 * i]) | (u128::from(words[2 * i + 1]) << 32);
        let initstate = (val(0) << 64) | val(1);
        let initseq = (val(2) << 64) | val(3);

        let inc = (initseq << 1) | 1;
        let mut generator = Self { state: 0, inc, has_uint32: false, uinteger: 0 };
        generator.step();
        generator.state = generator.state.wrapping_add(initstate);
        generator.step();
        generator
    }

    pub fn from_state(state: u128, inc: u128, has_uint32: bool, uinteger: u32) -> Self {
        Self { state, inc, has_uint32, uinteger }
    }

    pub fn state(&self) -> (u128, u128, bool, u32) {
        (self.state, self.inc, self.has_uint32, self.uinteger)
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULTIPLIER).wrapping_add(self.inc);
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let folded = ((self.state >> 64) as u64) ^ (self.state as u64);
        folded.rotate_right((self.state >> 122) as u32)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    #[inline]
    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}
