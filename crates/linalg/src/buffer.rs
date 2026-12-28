use std::cell::RefCell;
use std::ops::{Deref, DerefMut};

const KEPT: usize = 12;
const LONGEST: usize = 1 << 18;
const WASTE: usize = 2;

thread_local! {
    static SPARE: RefCell<Vec<Vec<f64>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn take(len: usize) -> Option<Vec<f64>> {
    SPARE
        .try_with(|spare| {
            let mut spare = spare.borrow_mut();
            let fits = |b: &Vec<f64>| (len..=WASTE * len.max(64)).contains(&b.capacity());
            spare.iter().rposition(fits).map(|at| spare.swap_remove(at))
        })
        .ok()
        .flatten()
}

pub(crate) fn give(data: Vec<f64>) {
    if data.capacity() == 0 || data.capacity() > LONGEST {
        return;
    }
    let _ = SPARE.try_with(|spare| {
        let mut spare = spare.borrow_mut();
        if spare.len() == KEPT {
            spare.remove(0);
        }
        spare.push(data);
    });
}

const POOLED: usize = 2048;

pub(crate) fn storage(len: usize) -> Vec<f64> {
    let spare = if len >= POOLED { take(len) } else { None };
    spare.map_or_else(
        || Vec::with_capacity(len),
        |mut data| {
            data.clear();
            data
        },
    )
}

pub(crate) fn zeros(len: usize) -> Vec<f64> {
    let spare = if len >= POOLED { take(len) } else { None };
    spare.map_or_else(
        || vec![0.; len],
        |mut data| {
            data.clear();
            data.resize(len, 0.);
            data
        },
    )
}

pub(crate) fn overwritten(len: usize) -> Vec<f64> {
    let spare = if len >= POOLED { take(len) } else { None };
    spare.map_or_else(
        || vec![0.; len],
        |mut data| {
            data.resize(len, 0.);
            data
        },
    )
}

pub(crate) fn retire(data: Vec<f64>) {
    if data.capacity() >= POOLED {
        give(data);
    }
}

#[derive(Debug)]
pub(crate) struct Buffer(Vec<f64>);

impl Buffer {
    pub fn stale(len: usize) -> Self {
        let Some(mut data) = take(len) else { return Self(vec![0.; len]) };
        data.resize(len, 0.);
        Self(data)
    }

    pub fn zeroed(len: usize) -> Self {
        let mut out = Self::stale(len);
        out.0.fill(0.);
        out
    }

    pub fn copy_of(src: &[f64]) -> Self {
        let mut out = Self::stale(src.len());
        out.0.copy_from_slice(src);
        out
    }

    pub fn into_vec(mut self) -> Vec<f64> {
        std::mem::take(&mut self.0)
    }
}

impl Clone for Buffer {
    fn clone(&self) -> Self {
        Self::copy_of(&self.0)
    }
}

impl Deref for Buffer {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &[f64] {
        &self.0
    }
}

impl DerefMut for Buffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f64] {
        &mut self.0
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        give(std::mem::take(&mut self.0));
    }
}
