use std::sync::atomic::{AtomicUsize, Ordering};

use crate::PROBES;

// A worker waiting at a nested Rayon join can steal an entire unrelated
// fit. Share an idle pool, but run locally while searches overlap. Only
// scheduling depends on this counter; the probe stream and order do not.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

pub(super) struct SearchLoad;

impl SearchLoad {
    pub(super) fn enter() -> Self {
        ACTIVE.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for SearchLoad {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(super) fn parallel() -> bool {
    rayon::current_num_threads() > 1 && ACTIVE.load(Ordering::Relaxed) <= 1
}

pub type Column = [f64; PROBES];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Chain,
    EvenOdd,
    Tail,
    Eight,
}

#[inline]
pub fn kernel(rows: usize, cols: usize, row: usize, col: usize, transposed: bool) -> Kernel {
    let vector = match (transposed, cols <= 102) {
        (false, _) => Kernel::Chain,
        (true, true) => Kernel::Tail,
        (true, false) => Kernel::Eight,
    };
    if rows == 1 {
        vector
    } else if cols == 1 {
        Kernel::Tail
    } else if rows * cols * PROBES >= 6400 || rows.min(cols) >= 8 {
        Kernel::Chain
    } else if rows % 2 == 1 && row == rows - 1 {
        vector
    } else if col < cols - cols % 4 {
        Kernel::EvenOdd
    } else {
        Kernel::Chain
    }
}

#[inline(always)]
pub fn dot(kernel: Kernel, a: &Column, b: &Column) -> f64 {
    match kernel {
        Kernel::Chain => {
            let mut acc = 0.;
            for k in 0..PROBES {
                acc = a[k].mul_add(b[k], acc);
            }
            acc
        }
        Kernel::EvenOdd => {
            let mut acc = [0f64; 2];
            for k in 0..PROBES {
                acc[k % 2] = a[k].mul_add(b[k], acc[k % 2]);
            }
            acc[0] + acc[1]
        }
        Kernel::Tail => {
            let mut acc = [a[0] * b[0], a[1] * b[1]];
            for k in 2..8 {
                acc[k % 2] = a[k].mul_add(b[k], acc[k % 2]);
            }
            (acc[0] + a[8] * b[8]) + (acc[1] + a[9] * b[9])
        }
        Kernel::Eight => {
            let p: Column = std::array::from_fn(|k| a[k] * b[k]);
            ((((p[0] + p[8]) + p[4]) + ((p[1] + p[9]) + p[5])) + (p[2] + p[6])) + (p[3] + p[7])
        }
    }
}

const _: () = assert!(PROBES == 10);

pub fn zero_sum_probes(rng: &mut eqfind_npyrand::Generator) -> [Column; 3] {
    let mut w = [[0f64; PROBES]; 3];
    for row in &mut w {
        rng.fill_standard_normal(row);
    }
    for row in &mut w {
        let mean = eqfind_core::linalg::mean(row);
        row.iter_mut().for_each(|v| *v -= mean);
    }
    w
}

pub fn median(mut v: Column) -> f64 {
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    v.sort_unstable_by(f64::total_cmp);
    (v[PROBES / 2 - 1] + v[PROBES / 2]) / 2.
}

#[inline]
pub fn max_abs(v: &Column) -> f64 {
    let mut m = 0f64;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.max(x.abs());
    }
    m
}

#[inline]
pub fn sign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else if x == 0. {
        0.
    } else {
        f64::NAN
    }
}

#[inline]
pub fn scalar_power(x: f64, p: f64) -> f64 {
    if p == 2. {
        x * x
    } else if p == -1. {
        1. / x
    } else if p == 0.5 {
        x.sqrt()
    } else {
        x.powf(p)
    }
}

#[inline]
pub fn round_to(x: f64, scale: f64) -> f64 {
    (x * scale).round_ties_even() / scale
}

#[inline]
pub fn unique_bits(x: f64) -> u64 {
    if x == 0. {
        0
    } else if x.is_nan() {
        f64::NAN.to_bits()
    } else {
        x.to_bits()
    }
}

pub fn stable_order(keys: &[u32], mut ids: Vec<u32>) -> Vec<u32> {
    const BITS: usize = 11;
    const SIZE: usize = 1 << BITS;
    let mut next = vec![0; ids.len()];
    for shift in (0..u32::BITS).step_by(BITS) {
        let digit = |id: u32| (keys[id as usize] >> shift) as usize & (SIZE - 1);
        let mut starts = [0usize; SIZE + 1];
        for &id in &ids {
            starts[digit(id) + 1] += 1;
        }
        for d in 0..SIZE {
            starts[d + 1] += starts[d];
        }
        for &id in &ids {
            let slot = &mut starts[digit(id)];
            next[*slot] = id;
            *slot += 1;
        }
        std::mem::swap(&mut ids, &mut next);
    }
    ids
}

pub fn cheapest(cost: &[f64], limit: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..cost.len()).collect();
    let by = |a: &usize, b: &usize| cost[*a].total_cmp(&cost[*b]).then(a.cmp(b));
    if order.len() > limit {
        order.select_nth_unstable_by(limit, by);
        order.truncate(limit);
    }
    order.sort_unstable_by(by);
    order
}
