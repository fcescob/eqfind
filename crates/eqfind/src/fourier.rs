//! Radix-two passes over powers of one or more sampled coordinates. The
//! dispersed-grid caller can put readings directly at reversed addresses.
use std::f64::consts::TAU;
use std::sync::LazyLock;

pub(super) const SIDE: usize = 1024;
#[derive(Copy, Clone, Default)]
pub(super) struct Complex(pub f64, pub f64);
impl Complex {
    pub(super) fn rotation(a: f64) -> Self {
        let (s, c) = a.sin_cos();
        Self(c, s)
    }
    pub(super) fn mul(self, v: Self) -> Self {
        Self(self.0 * v.0 - self.1 * v.1, self.0 * v.1 + self.1 * v.0)
    }
    pub(super) fn add(self, v: Self) -> Self {
        Self(self.0 + v.0, self.1 + v.1)
    }
    fn sub(self, v: Self) -> Self {
        Self(self.0 - v.0, self.1 - v.1)
    }
    pub(super) fn power(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}
static ROOTS: LazyLock<[Complex; SIDE / 2]> = LazyLock::new(|| std::array::from_fn(|i| Complex::rotation(-TAU * i as f64 / SIDE as f64)));
#[inline]
pub(super) fn reverse(j: usize, width: usize) -> usize {
    j.reverse_bits() >> (usize::BITS - width.ilog2())
}

pub(super) fn pass(grid: &mut [Complex], width: usize, stride: usize) {
    debug_assert!(width.is_power_of_two() && width <= SIDE);
    let roots = &*ROOTS;
    let mut size = 2;
    while size <= width {
        let shift = SIDE / size;
        let gap = stride * (size / 2);
        for block in grid.chunks_exact_mut(2 * gap) {
            let (low, high) = block.split_at_mut(gap);
            if stride == 1 {
                for (t, (u, v)) in low.iter_mut().zip(high).enumerate() {
                    let y = v.mul(roots[t * shift]);
                    *v = u.sub(y);
                    *u = u.add(y);
                }
            } else {
                for (j, (left, right)) in low.chunks_exact_mut(stride).zip(high.chunks_exact_mut(stride)).enumerate() {
                    let c = roots[j * shift];
                    for (u, v) in left.iter_mut().zip(right) {
                        let y = v.mul(c);
                        *v = u.sub(y);
                        *u = u.add(y);
                    }
                }
            }
        }
        size *= 2;
    }
}

pub(super) fn transform(grid: &mut [Complex], width: usize) {
    debug_assert!(width > 1);
    let mut stride = 1;
    while stride < grid.len() {
        for block in grid.chunks_exact_mut(stride * width) {
            for j in 1..width {
                let b = reverse(j, width);
                if b > j {
                    for k in 0..stride {
                        block.swap(j * stride + k, b * stride + k);
                    }
                }
            }
        }
        pass(grid, width, stride);
        stride *= width;
    }
}
