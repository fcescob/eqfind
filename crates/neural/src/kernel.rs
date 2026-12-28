use rayon::prelude::*;
use std::sync::{Condvar, Mutex, PoisonError};

pub(crate) const SYSTEM: bool = cfg!(all(target_os = "macos", feature = "accelerate"));

const STREAMS: usize = 6;

const GATED: usize = 1 << 20;

struct Gate {
    free: Mutex<usize>,
    turn: Condvar,
}

static GATE: Gate = Gate { free: Mutex::new(STREAMS), turn: Condvar::new() };

struct Stream<'a>(&'a Gate);

impl Gate {
    fn enter(&self) -> Stream<'_> {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        while *free == 0 {
            free = self.turn.wait(free).unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
        Stream(self)
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.0.turn.notify_one();
    }
}

const PARALLEL_PACK: usize = 1 << 16;

const LANES: usize = 16;

type Quad = [f32; 4];

type Lane = [Quad; 4];

#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub(crate) data: &'a [f32],
    pub(crate) stride: usize,
    pub(crate) offset: usize,
}

impl<'a> Rows<'a> {
    pub(crate) fn dense(data: &'a [f32], width: usize) -> Self {
        Self { data, stride: width, offset: 0 }
    }

    #[inline(always)]
    fn row(&self, r: usize, width: usize) -> &'a [f32] {
        let at = r * self.stride + self.offset;
        &self.data[at..at + width]
    }
}

pub(crate) struct RowsMut<'a> {
    pub(crate) data: &'a mut [f32],
    pub(crate) stride: usize,
    pub(crate) offset: usize,
}

impl<'a> RowsMut<'a> {
    pub(crate) fn dense(data: &'a mut [f32], width: usize) -> Self {
        Self { data, stride: width, offset: 0 }
    }
}

pub(crate) struct Linear {
    inputs: usize,
    outputs: usize,
    panels: Vec<Lane>,
    bias: Vec<Lane>,
    dense: Vec<f32>,
    flat: Vec<f32>,
}

impl Linear {
    #[cfg(test)]
    fn pack(weight: &[f32], bias: Option<&[f32]>, outputs: usize, inputs: usize) -> Self {
        assert_eq!(weight.len(), outputs * inputs, "weight is not {outputs}x{inputs}");
        Self::pack_with(|j, k| weight[j * inputs + k], bias, outputs, inputs)
    }

    pub(crate) fn pack_with(entry: impl Fn(usize, usize) -> f32 + Sync, bias: Option<&[f32]>, outputs: usize, inputs: usize) -> Self {
        if let Some(bias) = bias {
            assert_eq!(bias.len(), outputs, "bias does not match {outputs} outputs");
        }
        if SYSTEM {
            let mut dense = vec![0f32; outputs * inputs];
            let fill = |(k, row): (usize, &mut [f32])| {
                for (j, w) in row.iter_mut().enumerate() {
                    *w = entry(j, k);
                }
            };
            if outputs > 0 && outputs * inputs >= PARALLEL_PACK {
                dense.par_chunks_exact_mut(outputs).enumerate().for_each(fill);
            } else if outputs > 0 {
                dense.chunks_exact_mut(outputs).enumerate().for_each(fill);
            }
            let flat = bias.map_or_else(|| vec![0f32; outputs], <[f32]>::to_vec);
            return Self { inputs, outputs, panels: Vec::new(), bias: Vec::new(), dense, flat };
        }
        let count = outputs.div_ceil(LANES);
        let mut panels = vec![Lane::default(); count * inputs];
        let fill = |(p, panel): (usize, &mut [Lane])| {
            let width = LANES.min(outputs - p * LANES);
            for (k, lane) in panel.iter_mut().enumerate() {
                for (l, w) in lane.as_flattened_mut().iter_mut().enumerate().take(width) {
                    *w = entry(p * LANES + l, k);
                }
            }
        };
        if inputs > 0 && outputs * inputs >= PARALLEL_PACK {
            panels.par_chunks_exact_mut(inputs).enumerate().for_each(fill);
        } else if inputs > 0 {
            panels.chunks_exact_mut(inputs).enumerate().for_each(fill);
        }
        let mut packed = vec![Lane::default(); count];
        for (j, &b) in bias.unwrap_or_default().iter().enumerate() {
            packed[j / LANES].as_flattened_mut()[j % LANES] = b;
        }
        Self { inputs, outputs, panels, bias: packed, dense: Vec::new(), flat: Vec::new() }
    }

    pub(crate) fn inputs(&self) -> usize {
        self.inputs
    }

    pub(crate) fn outputs(&self) -> usize {
        self.outputs
    }

    fn work(&self) -> usize {
        self.inputs * self.outputs
    }

    fn panel(&self, p: usize) -> &[Lane] {
        &self.panels[p * self.inputs..(p + 1) * self.inputs]
    }

    pub(crate) fn rows(&self, x: Rows<'_>, out: &mut RowsMut<'_>, count: usize) {
        if SYSTEM {
            return self.rows_system(x, out, count);
        }
        let panels = self.bias.len();
        let quads = count / 4;
        for p in 0..panels {
            let panel = self.panel(p);
            for q in 0..quads {
                let r = 4 * q;
                let mut acc = [self.bias[p]; 4];
                rows4(panel, [0, 1, 2, 3].map(|i| x.row(r + i, self.inputs)), &mut acc);
                for (i, lane) in acc.iter().enumerate() {
                    self.store(out, r + i, p, lane);
                }
            }
        }
        let r = 4 * quads;
        match count - r {
            3 => {
                let rows = [0, 1, 2].map(|i| x.row(r + i, self.inputs));
                for p in 0..panels {
                    let mut acc = [self.bias[p]; 3];
                    rows3(self.panel(p), rows, &mut acc);
                    for (i, lane) in acc.iter().enumerate() {
                        self.store(out, r + i, p, lane);
                    }
                }
            }
            2 => {
                let rows = [0, 1].map(|i| x.row(r + i, self.inputs));
                for p in (0..panels).step_by(2) {
                    let at = [p, (p + 1).min(panels - 1)];
                    let mut acc = [self.bias[at[0]], self.bias[at[1]], self.bias[at[0]], self.bias[at[1]]];
                    rows2(at.map(|p| self.panel(p)), rows, &mut acc);
                    for (j, &p) in at.iter().enumerate().take(panels - p) {
                        self.store(out, r, p, &acc[j]);
                        self.store(out, r + 1, p, &acc[2 + j]);
                    }
                }
            }
            1 => {
                let row = x.row(r, self.inputs);
                for p in (0..panels).step_by(4) {
                    let at = [0, 1, 2, 3].map(|j| (p + j).min(panels - 1));
                    let mut acc = at.map(|p| self.bias[p]);
                    rows1(at.map(|p| self.panel(p)), row, &mut acc);
                    for (j, &p) in at.iter().enumerate().take(panels - p) {
                        self.store(out, r, p, &acc[j]);
                    }
                }
            }
            _ => {}
        }
    }

    fn store(&self, out: &mut RowsMut<'_>, r: usize, p: usize, lane: &Lane) {
        let first = p * LANES;
        let width = LANES.min(self.outputs - first);
        let at = r * out.stride + out.offset + first;
        out.data[at..at + width].copy_from_slice(&lane.as_flattened()[..width]);
    }

    fn rows_system(&self, x: Rows<'_>, out: &mut RowsMut<'_>, count: usize) {
        if count == 0 {
            return;
        }
        let (inputs, outputs) = (self.inputs, self.outputs);
        for r in 0..count {
            let at = r * out.stride + out.offset;
            out.data[at..at + outputs].copy_from_slice(&self.flat);
        }
        let read = &x.data[x.offset..x.offset + (count - 1) * x.stride + inputs];
        let written = &mut out.data[out.offset..out.offset + (count - 1) * out.stride + outputs];
        let _stream = (count * self.work() >= GATED).then(|| GATE.enter());
        eqfind_linalg::matmul_add_f32(read, x.stride, &self.dense, written, out.stride, count, inputs);
    }
}

#[inline(always)]
fn advance(acc: &mut Quad, w: &Quad, x: f32) {
    for l in 0..4 {
        acc[l] = w[l].mul_add(x, acc[l]);
    }
}

#[inline(never)]
fn rows4(panel: &[Lane], x: [&[f32]; 4], acc: &mut [Lane; 4]) {
    let n = panel.len();
    let [x0, x1, x2, x3] = x;
    let (x0, x1, x2, x3) = (&x0[..n], &x1[..n], &x2[..n], &x3[..n]);
    let [mut a0, mut a1, mut a2, mut a3] = *acc;
    for k in 0..n {
        let w = &panel[k];
        for q in 0..4 {
            advance(&mut a0[q], &w[q], x0[k]);
            advance(&mut a1[q], &w[q], x1[k]);
            advance(&mut a2[q], &w[q], x2[k]);
            advance(&mut a3[q], &w[q], x3[k]);
        }
    }
    *acc = [a0, a1, a2, a3];
}

#[inline(never)]
fn rows3(panel: &[Lane], x: [&[f32]; 3], acc: &mut [Lane; 3]) {
    let n = panel.len();
    let [x0, x1, x2] = x;
    let (x0, x1, x2) = (&x0[..n], &x1[..n], &x2[..n]);
    let [mut a0, mut a1, mut a2] = *acc;
    for k in 0..n {
        let w = &panel[k];
        for q in 0..4 {
            advance(&mut a0[q], &w[q], x0[k]);
            advance(&mut a1[q], &w[q], x1[k]);
            advance(&mut a2[q], &w[q], x2[k]);
        }
    }
    *acc = [a0, a1, a2];
}

#[inline(never)]
fn rows2(panels: [&[Lane]; 2], x: [&[f32]; 2], acc: &mut [Lane; 4]) {
    let n = panels[0].len();
    let ([p0, p1], [x0, x1]) = (panels, x);
    let (p0, p1, x0, x1) = (&p0[..n], &p1[..n], &x0[..n], &x1[..n]);
    let [mut a0, mut a1, mut a2, mut a3] = *acc;
    for k in 0..n {
        let (w0, w1) = (&p0[k], &p1[k]);
        for q in 0..4 {
            advance(&mut a0[q], &w0[q], x0[k]);
            advance(&mut a1[q], &w1[q], x0[k]);
            advance(&mut a2[q], &w0[q], x1[k]);
            advance(&mut a3[q], &w1[q], x1[k]);
        }
    }
    *acc = [a0, a1, a2, a3];
}

#[inline(never)]
fn rows1(panels: [&[Lane]; 4], x: &[f32], acc: &mut [Lane; 4]) {
    let n = panels[0].len();
    let [p0, p1, p2, p3] = panels;
    let (p0, p1, p2, p3, x) = (&p0[..n], &p1[..n], &p2[..n], &p3[..n], &x[..n]);
    let [mut a0, mut a1, mut a2, mut a3] = *acc;
    for k in 0..n {
        let (w0, w1, w2, w3) = (&p0[k], &p1[k], &p2[k], &p3[k]);
        for q in 0..4 {
            advance(&mut a0[q], &w0[q], x[k]);
            advance(&mut a1[q], &w1[q], x[k]);
            advance(&mut a2[q], &w2[q], x[k]);
            advance(&mut a3[q], &w3[q], x[k]);
        }
    }
    *acc = [a0, a1, a2, a3];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32 - 0.5) * 3.
            })
            .collect()
    }

    fn chain(weight: &[f32], bias: f32, x: &[f32]) -> f32 {
        weight.iter().zip(x).fold(bias, |sum, (w, x)| w.mul_add(*x, sum))
    }

    #[test]
    fn every_shape_computes_the_same_chain() {
        for (outputs, inputs) in [(337, 64), (16, 5), (1, 3), (130, 17), (48, 1), (33, 40), (640, 128)] {
            let weight = values(outputs * inputs, 1 + outputs as u32);
            let bias = values(outputs, 7);
            let layer = Linear::pack(&weight, Some(&bias), outputs, inputs);
            assert_eq!((layer.inputs(), layer.outputs(), layer.work()), (inputs, outputs, inputs * outputs));
            let x = values(9 * inputs, 3);
            let expected: Vec<u32> =
                x.chunks_exact(inputs).flat_map(|row| (0..outputs).map(|j| chain(&weight[j * inputs..(j + 1) * inputs], bias[j], row).to_bits())).collect();
            for count in 0..=9 {
                let mut out = vec![f32::NAN; 9 * outputs];
                layer.rows(Rows::dense(&x, inputs), &mut RowsMut::dense(&mut out, outputs), count);
                if SYSTEM {
                    for (found, bits) in out[..count * outputs].iter().zip(&expected) {
                        let chain = f32::from_bits(*bits);
                        assert!((found - chain).abs() <= 1e-4 * chain.abs().max(1.), "{count} rows of {inputs} -> {outputs}: {found} against {chain}");
                    }
                } else {
                    let bits: Vec<u32> = out[..count * outputs].iter().map(|v| v.to_bits()).collect();
                    assert_eq!(bits, expected[..count * outputs], "{count} rows of {inputs} -> {outputs}");
                }
                assert!(out[count * outputs..].iter().all(|v| v.is_nan()), "rows past the count were written");
            }
        }
    }

    #[test]
    fn rows_can_live_inside_wider_records() {
        let (outputs, inputs, count) = (20, 6, 5);
        let weight = values(outputs * inputs, 11);
        let layer = Linear::pack_with(|j, k| weight[j * inputs + k], None, outputs, inputs);
        let dense = values(count * inputs, 5);
        let mut expected = vec![0f32; count * outputs];
        layer.rows(Rows::dense(&dense, inputs), &mut RowsMut::dense(&mut expected, outputs), count);
        let mut wide = vec![9f32; count * 11];
        for (record, row) in wide.as_chunks_mut::<11>().0.iter_mut().zip(dense.chunks_exact(inputs)) {
            record[3..3 + inputs].copy_from_slice(row);
        }
        let mut out = vec![-1f32; count * 25];
        layer.rows(Rows { data: &wide, stride: 11, offset: 3 }, &mut RowsMut { data: &mut out, stride: 25, offset: 2 }, count);
        for (record, row) in out.as_chunks::<25>().0.iter().zip(expected.chunks_exact(outputs)) {
            assert_eq!(&record[2..22], row);
            assert!(record[..2].iter().chain(&record[22..]).all(|&v| v == -1.));
        }
    }
}
