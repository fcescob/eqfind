use eqfind_core::constants::coefficient;
use eqfind_core::iter::combinations;
use eqfind_core::linalg::{matrix_rank, qr};
use eqfind_core::{Expr, Mat};
use eqfind_lift::Dictionary;

use crate::coordinate::number;
use crate::kernel::{length, reject};
use crate::sparsify::{Fit, Frame};
use crate::supports::{Bank, supports};

const COUPLINGS: usize = 6;

fn couplings(x: f64, z: f64) -> [f64; COUPLINGS] {
    [x + z, x - z, x * x + z * z, x * x - z * z, 1. + x * z, 1. - x * z]
}

fn coupling(op: usize, x: &Expr, z: &Expr) -> Expr {
    match op {
        0 => x + z,
        1 => x - z,
        2 => x * x + z * z,
        3 => x * x - z * z,
        4 => 1 + x * z,
        _ => 1 - x * z,
    }
}

fn integral(c: &Expr) -> bool {
    c.as_int().is_some() || c.is_zero()
}

pub(crate) fn power_graphs(columns: &[Vec<f64>], y: &[f64], symbols: &[Expr], dictionary: &Dictionary, emit: &mut dyn FnMut(Expr) -> bool) -> bool {
    let (n, d) = (y.len(), columns.len());
    if columns.iter().flatten().any(|v| *v == 0.) || y.contains(&0.) {
        return false;
    }
    let mut basis: Vec<Vec<f64>> = vec![vec![1.; n]];
    basis.extend(columns.iter().map(|c| c.iter().map(|v| v.abs().ln()).collect::<Vec<f64>>()));
    basis.extend(columns.iter().cloned());
    let width = basis.len();
    let matrix = Mat::from_cols(&basis);
    if 2 * width > n || matrix_rank(&matrix, None).ok() != Some(width) {
        return false;
    }
    let q = qr(&matrix).0.t();
    let span: Vec<&[f64]> = q.row_iter().collect();
    let target: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
    let mut signal = target.clone();
    reject(&mut signal, &span);
    let norm = length(&signal);
    if norm < 1e-11 {
        return false;
    }
    let unary = dictionary.unary;
    let pairs = combinations(d, 2);
    let mut logits = Mat::zeros(unary + COUPLINGS * pairs.len(), n);
    for k in 0..unary {
        logits.row_mut(k).iter_mut().zip(dictionary.values.row(k)).for_each(|(l, v)| *l = v.abs().ln());
    }
    for (p, pair) in pairs.iter().enumerate() {
        for t in 0..n {
            for (op, value) in couplings(columns[pair[0]][t], columns[pair[1]][t]).into_iter().enumerate() {
                logits[(unary + COUPLINGS * p + op, t)] = value.abs().ln();
            }
        }
    }
    let (mut good, mut scale, mut store) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..logits.rows() {
        let row = logits.row(k);
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        let at = store.len();
        store.extend_from_slice(row);
        reject(&mut store[at..], &span);
        let size = length(&store[at..]);
        if size > 1e-9 {
            good.push(k);
            scale.push(size);
        } else {
            store.truncate(at);
        }
    }
    if good.is_empty() {
        return false;
    }
    let mut bank = Bank::explicit(store.chunks_exact(n).collect(), &scale);
    let unit: Vec<f64> = signal.iter().map(|v| v / norm).collect();
    let corr = bank.times(&[&unit]).remove(0);
    let mut frame = None;
    for (support, error) in supports(&mut bank, &unit, corr, n - width) {
        if error > 0.02 {
            continue;
        }
        let ids: Vec<usize> = support.iter().map(|&b| good[b]).collect();
        let extra: Vec<&[f64]> = ids.iter().map(|&k| logits.row(k)).collect();
        let frame = frame.get_or_insert_with(|| Frame::from_columns(&basis));
        let Some(Fit { ids: indices, weights: beta, loss }) = frame.sparsify(&extra, &target) else { continue };
        if !beta.iter().all(|b| b.is_finite()) || beta.iter().any(|b| b.abs() > 100.) {
            continue;
        }
        let mut value = Expr::one();
        for (&j, &b) in indices.iter().zip(&beta) {
            let c = number(b, loss < 1e-17);
            if j == 0 {
                value = value * coefficient(b.exp()).unwrap_or_else(|| c.exp());
                continue;
            }
            if d < j && j <= 2 * d {
                value = value * (c * &symbols[j - 1 - d]).exp();
                continue;
            }
            let mut base = if j <= d {
                symbols[j - 1].clone()
            } else {
                let k = ids[j - 1 - 2 * d];
                if k < unary {
                    dictionary.atom(k)
                } else {
                    let pair = &pairs[(k - unary) / COUPLINGS];
                    coupling((k - unary) % COUPLINGS, &symbols[pair[0]], &symbols[pair[1]])
                }
            };
            if !integral(&c) {
                base = base.abs();
            }
            value = value * base.pow(&c);
        }
        if emit(value.clone()) || emit(-value) {
            return true;
        }
    }
    false
}
