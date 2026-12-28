use std::cmp::Ordering;

use eqfind_core::Mat;
pub use eqfind_core::linalg::argsort_quick as argsort;

#[inline(always)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f64; 8];
    let ((x, x_rest), (y, y_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (p, q) in x.iter().zip(y) {
        for k in 0..8 {
            acc[k] = fused(p[k], q[k], acc[k]);
        }
    }
    let mut tail = 0.;
    for (p, q) in x_rest.iter().zip(y_rest) {
        tail = fused(*p, *q, tail);
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

#[inline(always)]
pub(crate) fn dots<const R: usize>(rows: [&[f64]; R], x: &[f64]) -> [f64; R] {
    let (blocks, tail) = x.as_chunks::<4>();
    let parts = rows.map(|row| {
        let (whole, rest) = row[..x.len()].as_chunks::<4>();
        (&whole[..blocks.len()], rest)
    });
    let mut acc = [[0f64; 4]; R];
    for (b, xs) in blocks.iter().enumerate() {
        for r in 0..R {
            let part = &parts[r].0[b];
            for k in 0..4 {
                acc[r][k] = fused(part[k], xs[k], acc[r][k]);
            }
        }
    }
    std::array::from_fn(|r| {
        let mut rest = 0.;
        for (p, q) in parts[r].1.iter().zip(tail) {
            rest = fused(*p, *q, rest);
        }
        (acc[r][0] + acc[r][2]) + (acc[r][1] + acc[r][3]) + rest
    })
}

pub(crate) fn matvec(a: &Mat, x: &[f64], out: &mut [f64]) {
    let n = a.cols();
    assert!(x.len() == n && out.len() == a.rows(), "matvec shape mismatch");
    let data = a.as_slice();
    let (blocks, rest) = out.as_chunks_mut::<4>();
    let whole = blocks.len() * 4;
    for (b, slot) in blocks.iter_mut().enumerate() {
        let at = b * 4 * n;
        *slot = dots(std::array::from_fn(|r| &data[at + r * n..at + (r + 1) * n]), x);
    }
    for (r, slot) in rest.iter_mut().enumerate() {
        *slot = dots([a.row(whole + r)], x)[0];
    }
}

pub(crate) fn reject(basis: &Mat, x: &[f64], weights: &mut [f64], out: &mut [f64]) {
    matvec(basis, x, weights);
    out.copy_from_slice(x);
    let (blocks, rest) = weights.as_chunks::<4>();
    for (b, w) in blocks.iter().enumerate() {
        let rows: [&[f64]; 4] = std::array::from_fn(|r| &basis.row(4 * b + r)[..out.len()]);
        for (t, o) in out.iter_mut().enumerate() {
            *o = fused(-w[3], rows[3][t], fused(-w[2], rows[2][t], fused(-w[1], rows[1][t], fused(-w[0], rows[0][t], *o))));
        }
    }
    for (r, w) in rest.iter().enumerate() {
        for (o, v) in out.iter_mut().zip(basis.row(4 * blocks.len() + r)) {
            *o = fused(-w, *v, *o);
        }
    }
}

#[inline]
pub(crate) fn length(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[derive(Default, Debug)]
pub(crate) struct Sorter {
    cells: Vec<(u32, u32)>,
    moved: Vec<(u32, u32)>,
    sorted: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ascending<'a> {
    pub(crate) order: &'a [u32],
    cells: &'a [(u32, u32)],
}

impl Ascending<'_> {
    #[inline]
    pub(crate) fn cell(&self, at: usize) -> u32 {
        self.cells[at].0
    }
}

const DIGIT: u32 = 11;
const GRID: u32 = 2 * DIGIT;

impl Sorter {
    pub(crate) fn ascending(&mut self, keys: &[f64]) -> Option<Ascending<'_>> {
        const MASK: u32 = (1 << DIGIT) - 1;
        let top = (1u32 << GRID) - 1;
        let mut counts = [[0u32; 1 << DIGIT]; 2];
        self.cells.clear();
        for (i, &key) in keys.iter().enumerate() {
            if key.is_nan() {
                continue;
            }
            if !(0. ..=1.).contains(&key) {
                return None;
            }
            let cell = ((key * f64::from(top + 1)) as u32).min(top);
            counts[0][(cell & MASK) as usize] += 1;
            counts[1][(cell >> DIGIT) as usize] += 1;
            self.cells.push((cell, i as u32));
        }
        for digit in &mut counts {
            let mut total = 0;
            for count in digit.iter_mut() {
                (*count, total) = (total, total + *count);
            }
        }
        self.moved.clear();
        self.moved.resize(self.cells.len(), (0, 0));
        for &(cell, i) in &self.cells {
            let at = &mut counts[0][(cell & MASK) as usize];
            self.moved[*at as usize] = (cell, i);
            *at += 1;
        }
        for &(cell, i) in &self.moved {
            let at = &mut counts[1][(cell >> DIGIT) as usize];
            self.cells[*at as usize] = (cell, i);
            *at += 1;
        }
        self.sorted.clear();
        self.sorted.extend(self.cells.iter().map(|entry| entry.1));
        let mut start = 0;
        while start < self.cells.len() {
            let cell = self.cells[start].0;
            let mut end = start + 1;
            while end < self.cells.len() && self.cells[end].0 == cell {
                end += 1;
            }
            let run = &mut self.sorted[start..end];
            if run.len() > 16 {
                run.sort_by(|&p, &q| keys[p as usize].partial_cmp(&keys[q as usize]).unwrap_or(Ordering::Equal));
            } else {
                for at in 1..run.len() {
                    let item = run[at];
                    let mut j = at;
                    while j > 0 && keys[item as usize] < keys[run[j - 1] as usize] {
                        run[j] = run[j - 1];
                        j -= 1;
                    }
                    run[j] = item;
                }
            }
            start = end;
        }
        Some(Ascending { order: &self.sorted, cells: &self.cells })
    }
}

#[cfg(test)]
mod tests {
    use eqfind_npyrand::Generator;

    use super::*;

    #[test]
    fn ascending_is_argsort_where_keys_differ() {
        let mut rng = Generator::new(5);
        let mut sorter = Sorter::default();
        for n in [0, 1, 2, 17, 500, 3000] {
            let mut keys: Vec<f64> = rng.random_vec(n);
            for i in (0..n.saturating_sub(3)).step_by(7) {
                keys[i + 1] = keys[i] + 1e-13 * (i % 5) as f64;
                keys[i + 2] = keys[i];
            }
            if n > 10 {
                keys[3] = f64::NAN;
                keys[4] = 1.;
                keys[5] = 0.;
            }
            let mut want: Vec<u32> = (0..n as u32).filter(|&i| !keys[i as usize].is_nan()).collect();
            want.sort_by(|&p, &q| keys[p as usize].partial_cmp(&keys[q as usize]).unwrap().then(p.cmp(&q)));
            let sorted = sorter.ascending(&keys).expect("keys in the unit interval");
            assert_eq!(sorted.order, &want[..], "{n} keys");
            for at in 1..want.len() {
                let gap = keys[want[at] as usize] - keys[want[at - 1] as usize];
                assert!(gap >= 2e-7 || sorted.cell(at) - sorted.cell(at - 1) <= 1);
            }
        }
        assert!(sorter.ascending(&[0.5, 1.5]).is_none() && sorter.ascending(&[-0.1]).is_none());
    }

    #[test]
    fn blocked_products_do_not_depend_on_the_block() {
        let mut rng = Generator::new(2);
        for n in [1, 3, 4, 7, 48, 61, 80] {
            let x = rng.standard_normal_vec(n);
            let mut a = Mat::from_vec(9, n, rng.standard_normal_vec(9 * n));
            let twin = a.row(0).to_vec();
            for i in [1, 2, 3, 6, 8] {
                a.row_mut(i).copy_from_slice(&twin);
            }
            let mut out = vec![0.; 9];
            matvec(&a, &x, &mut out);
            for i in [1, 2, 3, 6, 8] {
                assert_eq!(out[i].to_bits(), out[0].to_bits(), "row {i} of width {n}");
            }
            let plain: f64 = twin.iter().zip(&x).map(|(p, q)| p * q).sum();
            assert!((out[0] - plain).abs() <= 1e-13 * (n as f64));
        }
    }
}
