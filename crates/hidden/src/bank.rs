use std::collections::HashMap;

use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::ptp;
use eqfind_core::{Expr, Mat};

use crate::qr::Cols;
use crate::support::{column_norm, column_norm_in_row_order, comb, tanh};

const GATES: usize = 12;

fn gate_value(op: usize, x: f64) -> f64 {
    match op {
        0 => x.sin(),
        1 => x.cos(),
        2 => x.exp(),
        3 => tanh(x),
        4 => (x * x).ln_1p(),
        5 => (1. + x * x).sqrt(),
        6 => x.abs(),
        7 => x.atan(),
        8 => x.abs().ln(),
        9 => x.abs().sqrt(),
        10 => (-x * x).exp(),
        _ => (-x).exp(),
    }
}

fn gate_expr(op: usize, x: &Expr) -> Expr {
    match op {
        0 => x.sin(),
        1 => x.cos(),
        2 => x.exp(),
        3 => x.tanh(),
        4 => (1 + x * x).log(),
        5 => (1 + x * x).sqrt(),
        6 => x.abs(),
        7 => x.atan(),
        8 => x.abs().log(),
        9 => x.abs().sqrt(),
        10 => (-x * x).exp(),
        _ => (-x).exp(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(crate) struct Word {
    len: u8,
    at: [u32; 3],
}

impl Word {
    pub fn new(axes: &[usize]) -> Word {
        let mut at = [0; 3];
        for (slot, &axis) in at.iter_mut().zip(axes) {
            *slot = axis as u32;
        }
        Word { len: axes.len() as u8, at }
    }

    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn axes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.at[..self.len()].iter().map(|&a| a as usize)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Gate {
    pub op: usize,
    pub axes: Word,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Key {
    pub gate: Option<Gate>,
    pub word: Word,
}

pub(crate) struct Bank {
    pub n: usize,
    symbols: Vec<Expr>,
    data: Vec<f64>,
    pub scales: Vec<f64>,
    pub keys: Vec<Key>,
    pub poly: Vec<usize>,
    pub diagonal: Vec<usize>,
    pub rich: Vec<usize>,
    pub direct: Vec<usize>,
    pub envelopes: Vec<usize>,
    index: HashMap<Key, usize>,
    pub penalty: Vec<f64>,
}

impl Bank {
    pub fn new(x: &Mat, symbols: Vec<Expr>) -> Bank {
        let (n, d) = x.shape();
        let columns = x.columns();
        let words: Vec<Word> = (0..4).flat_map(|k| combinations_with_replacement(d, k)).map(|w| Word::new(&w)).collect();
        let quadratic = comb(d + 2, 2);
        let mut values: Vec<f64> = Vec::with_capacity(words.len() * n);
        for word in &words {
            let mut axes = word.axes();
            match axes.next() {
                None => values.resize(values.len() + n, 1.),
                Some(first) => {
                    let start = values.len();
                    values.extend_from_slice(&columns[first]);
                    for axis in axes {
                        values[start..].iter_mut().zip(&columns[axis]).for_each(|(v, x)| *v *= x);
                    }
                }
            }
        }
        let mut keys: Vec<Key> = words.iter().map(|&word| Key { gate: None, word }).collect();
        let gates = (0..d).map(|i| vec![i]).chain(combinations(d, 2));
        let mut gated = vec![0.; n];
        for axes in gates {
            let single = axes.len() == 1;
            let argument: Vec<f64> =
                if single { columns[axes[0]].clone() } else { columns[axes[0]].iter().zip(&columns[axes[1]]).map(|(a, b)| a * b).collect() };
            let width = if single && d <= 6 { quadratic } else { d + 1 };
            for op in 0..if single { GATES } else { 3 } {
                gated.iter_mut().zip(&argument).for_each(|(g, u)| *g = gate_value(op, *u));
                if gated.iter().all(|v| v.is_finite()) && ptp(&gated) != 0. {
                    for w in 0..width {
                        let start = values.len();
                        values.extend_from_within(w * n..(w + 1) * n);
                        values[start..].iter_mut().zip(&gated).for_each(|(v, g)| *v *= g);
                    }
                    let gate = Some(Gate { op, axes: Word::new(&axes) });
                    keys.extend(words[..width].iter().map(|&word| Key { gate, word }));
                }
            }
        }
        let mut data = Vec::with_capacity(values.len());
        let mut scales = Vec::with_capacity(keys.len());
        let mut live = Vec::with_capacity(keys.len());
        for (column, key) in values.chunks_exact(n.max(1)).zip(&keys) {
            let scale = if d == 1 { column_norm_in_row_order(column) } else { column_norm(column) };
            if scale > 0. && scale.is_finite() {
                data.extend(column.iter().map(|v| v / scale));
                scales.push(scale);
                live.push(*key);
            }
        }
        let keys = live;
        let select = |test: &dyn Fn(&Key) -> bool| -> Vec<usize> { (0..keys.len()).filter(|&i| test(&keys[i])).collect() };
        let poly = select(&|k| k.gate.is_none() && k.word.len() <= 2);
        let diagonal = poly.iter().copied().filter(|&i| i == 0 || (keys[i].word.len() == 2 && keys[i].word.at[0] == keys[i].word.at[1])).collect();
        let mut rich = poly.clone();
        rich.extend(select(&|k| k.gate.is_some_and(|g| g.axes.len() == 1) && k.word.is_empty()));
        let direct = select(&|k| k.gate.is_none() || k.word.is_empty());
        let envelopes = select(&|k| k.gate.is_none_or(|g| g.axes.len() == 1 && k.word.len() <= 1 && g.op < 5));
        let index = keys.iter().enumerate().map(|(i, k)| (*k, i)).collect();
        let penalty = keys.iter().map(|k| 1.035f64.powf(-((k.word.len() + k.gate.map_or(0, |g| 1 + g.axes.len())) as f64))).collect();
        Bank { n, symbols, data, scales, keys, poly, diagonal, rich, direct, envelopes, index, penalty }
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn col(&self, i: usize) -> &[f64] {
        &self.data[i * self.n..(i + 1) * self.n]
    }

    pub fn gather(&self, ids: &[usize]) -> Cols {
        let mut out = Cols::with_capacity(self.n, ids.len());
        for &i in ids {
            out.data.extend_from_slice(self.col(i));
        }
        out.cols = ids.len();
        out
    }

    pub fn combine(&self, ids: &[usize], coef: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; self.n];
        for (&i, &c) in ids.iter().zip(coef) {
            out.iter_mut().zip(self.col(i)).for_each(|(o, v)| *o += c * v);
        }
        out
    }

    pub fn find(&self, key: &Key) -> Option<usize> {
        self.index.get(key).copied()
    }

    pub fn exchanges(&self, ids: &[usize]) -> Vec<usize> {
        let mut out = Vec::new();
        for &i in ids {
            let Key { gate, word } = self.keys[i];
            let Some(gate) = gate.filter(|g| g.axes.len() == 1) else { continue };
            let inner = gate.axes.at[0] as usize;
            for (j, axis) in word.axes().enumerate() {
                let mut swapped: Vec<usize> = word.axes().collect();
                swapped[j] = inner;
                swapped.sort_unstable();
                let key = Key { gate: Some(Gate { op: gate.op, axes: Word::new(&[axis]) }), word: Word::new(&swapped) };
                out.extend(self.find(&key));
            }
        }
        out
    }

    pub fn monomial(&self, word: Word) -> Expr {
        Expr::product(word.axes().map(|j| self.symbols[j].clone()))
    }

    pub fn gate(&self, gate: Option<Gate>) -> Expr {
        match gate {
            None => Expr::one(),
            Some(g) => gate_expr(g.op, &self.monomial(g.axes)),
        }
    }

    pub fn term(&self, i: usize) -> Expr {
        self.gate(self.keys[i].gate) * self.monomial(self.keys[i].word)
    }
}
