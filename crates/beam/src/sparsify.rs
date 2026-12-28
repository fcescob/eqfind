use eqfind_core::Mat;
use eqfind_core::linalg::{QrFactor, argmax, dot, qr, qr_r, svdvals};
use eqfind_lift::support::argsort;

use crate::evidence::log_evidence;
use crate::kernel::{length, reject};

const RCOND: f64 = 1e-11;

#[derive(Debug, PartialEq)]
pub(crate) struct Fit {
    pub(crate) ids: Vec<usize>,
    pub(crate) weights: Vec<f64>,
    pub(crate) loss: f64,
}

pub(crate) struct Frame {
    rows: usize,
    scale: Vec<f64>,
    scaled: Mat,
    qt: Mat,
    r: Mat,
    inverse: Mat,
    leverage: Vec<f64>,
    spread: f64,
    finite: bool,
}

fn upper_inverse(r: &Mat) -> Mat {
    let k = r.rows();
    let mut inv = Mat::zeros(k, k);
    for j in 0..k {
        inv[(j, j)] = 1. / r[(j, j)];
        for i in (0..j).rev() {
            let sum: f64 = (i + 1..=j).map(|l| r[(i, l)] * inv[(l, j)]).sum();
            inv[(i, j)] = -sum / r[(i, i)];
        }
    }
    inv
}

fn solve_upper(r: &Mat, size: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b[..size].to_vec();
    for i in (0..size).rev() {
        let row = r.row(i);
        x[i] = (x[i] - dot(&row[i + 1..size], &x[i + 1..size])) / row[i];
    }
    x
}

pub(crate) fn column_lengths(columns: &[Vec<f64>]) -> Vec<f64> {
    columns.iter().map(|c| c.iter().fold(0., |s, v| s + v * v).sqrt()).collect()
}

impl Frame {
    pub(crate) fn new(scaled: Mat, scale: Vec<f64>, q: &Mat, r: Mat) -> Frame {
        let inverse = upper_inverse(&r);
        let leverage: Vec<f64> = inverse.row_iter().map(|row| dot(row, row)).collect();
        let spread = leverage.iter().sum();
        let finite = scale.iter().all(|s| s.is_finite() && *s > 0.);
        Frame { rows: q.rows(), scale, scaled, qt: q.t(), r, inverse, leverage, spread, finite }
    }

    pub(crate) fn from_columns(columns: &[Vec<f64>]) -> Frame {
        let rows = columns.first().map_or(0, Vec::len);
        let scale = column_lengths(columns);
        let a = Mat::from_fn(rows, columns.len(), |i, j| columns[j][i] / scale[j]);
        let factor = QrFactor::new(&a);
        let (q, r) = (factor.q(), factor.r());
        Frame::new(a, scale, &q, r)
    }

    pub(crate) fn basis(&self) -> Vec<&[f64]> {
        self.qt.row_iter().collect()
    }

    pub(crate) fn sparsify(&self, extra: &[&[f64]], y: &[f64]) -> Option<Fit> {
        let (n, k, m) = (self.rows, self.scale.len(), extra.len());
        let p = k + m;
        let mut scale = self.scale.clone();
        let mut added: Vec<Vec<f64>> = Vec::with_capacity(m);
        for column in extra {
            let size = column.iter().fold(0., |s, v| s + v * v).sqrt();
            scale.push(size);
            added.push(column.iter().map(|v| v / size).collect());
        }
        let mut fresh = added.clone();
        let size = length(y);
        if !self.finite || !scale[k..].iter().all(|s| s.is_finite() && *s > 0.) || !(0. < size && size < 1e100) {
            return None;
        }
        if p > n {
            return None;
        }
        let basis = self.basis();
        let mut r = Mat::zeros(p, p);
        for i in 0..k {
            r.row_mut(i)[..k].copy_from_slice(self.r.row(i));
        }
        for (j, column) in fresh.iter_mut().enumerate() {
            let along = reject(column, &basis);
            let again = reject(column, &basis);
            for i in 0..k {
                r[(i, k + j)] = along[i] + again[i];
            }
        }
        let outside = (m > 0).then(|| qr(&Mat::from_cols(&fresh)));
        let ortho = outside.as_ref().map(|(q, _)| q.t());
        if let Some((_, tail)) = &outside {
            for i in 0..m {
                r.row_mut(k + i)[k..].copy_from_slice(tail.row(i));
            }
        }
        let mut rest = y.to_vec();
        let mut c = reject(&mut rest, &basis);
        for (ci, extra) in c.iter_mut().zip(reject(&mut rest, &basis)) {
            *ci += extra;
        }
        if let Some(ortho) = &ortho {
            let rows: Vec<&[f64]> = ortho.row_iter().collect();
            c.extend(reject(&mut rest, &rows));
        }
        let tail = length(&rest);
        let tail = tail * tail;

        let corner = outside.as_ref().map_or_else(|| Mat::zeros(0, 0), |(_, tail)| upper_inverse(tail));
        let mut leverage = self.leverage.clone();
        let mut spread = self.spread;
        if m > 0 {
            let mut cross = vec![0.; m];
            let mut mixed = vec![0.; m];
            for i in 0..k {
                let inv = &self.inverse.row(i)[i..];
                for (j, slot) in cross.iter_mut().enumerate() {
                    *slot = (i..k).map(|l| inv[l - i] * r[(l, k + j)]).sum();
                }
                for (j, slot) in mixed.iter_mut().enumerate() {
                    *slot = -(0..=j).map(|l| cross[l] * corner[(l, j)]).sum::<f64>();
                }
                let extra = dot(&mixed, &mixed);
                leverage[i] += extra;
                spread += extra;
            }
            for i in 0..m {
                let row = corner.row(i);
                let own = dot(row, row);
                leverage.push(own);
                spread += own;
            }
        }
        let (smallest_low, smallest_high) = (1. / spread.sqrt(), (p as f64).sqrt() / spread.sqrt());
        let full = if smallest_low > 1.05 * RCOND * (p as f64).sqrt() {
            true
        } else if smallest_high < RCOND / 1.05 {
            false
        } else {
            svdvals(&r).is_ok_and(|s| s.iter().all(|v| *v > RCOND * s[0]))
        };
        if !full {
            return None;
        }

        let mut beta = solve_upper(&corner_factor(&r, k, m), m, &c[k..]);
        let mut head = c[..k].to_vec();
        for (i, slot) in head.iter_mut().enumerate() {
            *slot -= (0..m).map(|j| r[(i, k + j)] * beta[j]).sum::<f64>();
        }
        let mut solution = solve_upper(&self.r, k, &head);
        solution.append(&mut beta);
        let negated: Vec<f64> = solution.iter().zip(&leverage).map(|(b, l)| -(b * b / l)).collect();
        let order = argsort(&negated);

        let stacked = Mat::from_fn(p, p + 1, |i, j| if j < p { r[(i, order[j])] } else { c[i] });
        let turned = qr_r(&stacked);
        let proj: Vec<f64> = (0..p).map(|i| turned[(i, p)]).collect();
        let energy = dot(y, y);
        let mut errors = vec![0.; p];
        let mut dropped = 0.;
        for j in (0..p).rev() {
            errors[j] = (tail + dropped) / energy;
            dropped += proj[j] * proj[j];
        }
        let penalty = (p as f64 + 1.).ln();
        let scores: Vec<f64> = errors.iter().enumerate().map(|(j, e)| log_evidence(n as f64, (j + 1) as f64, *e) - (j + 1) as f64 * penalty).collect();
        let kept = argmax(&scores) + 1;
        let ids = order[..kept].to_vec();
        let chosen = Mat::from_fn(n, kept, |i, j| if ids[j] < k { self.scaled[(i, ids[j])] } else { added[ids[j] - k][i] });
        let factor = QrFactor::new(&chosen);
        let mut along = y.to_vec();
        factor.apply_qt(&mut along);
        let weights = solve_upper(&factor.r(), kept, &along).iter().zip(&ids).map(|(w, id)| w / scale[*id]).collect();
        Some(Fit { ids, weights, loss: errors[kept - 1] })
    }
}

fn corner_factor(r: &Mat, k: usize, m: usize) -> Mat {
    Mat::from_fn(m, m, |i, j| r[(k + i, k + j)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::linalg::lstsq;

    fn noise(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    fn dense(columns: &[Vec<f64>], y: &[f64]) -> Option<Fit> {
        let (n, p) = (y.len(), columns.len());
        let scale = column_lengths(columns);
        let size = length(y);
        if !scale.iter().all(|s| s.is_finite() && *s > 0.) || !(0. < size && size < 1e100) {
            return None;
        }
        let a = Mat::from_fn(n, p, |i, j| columns[j][i] / scale[j]);
        let solved = lstsq(&a, y, Some(RCOND)).ok()?;
        if solved.rank != p {
            return None;
        }
        let inv = upper_inverse(&qr_r(&a));
        let negated: Vec<f64> = solved.x.iter().zip(inv.row_iter()).map(|(b, row)| -(b * b / dot(row, row))).collect();
        let order = argsort(&negated);
        let (q, r) = qr(&a.select_cols(&order));
        let proj = q.tmatvec(y);
        let fitted = q.matvec(&proj);
        let rest: Vec<f64> = y.iter().zip(&fitted).map(|(a, b)| a - b).collect();
        let tail = length(&rest) * length(&rest);
        let energy = dot(y, y);
        let mut errors = vec![0.; p];
        let mut dropped = 0.;
        for j in (0..p).rev() {
            errors[j] = (tail + dropped) / energy;
            dropped += proj[j] * proj[j];
        }
        let penalty = (p as f64 + 1.).ln();
        let scores: Vec<f64> = errors.iter().enumerate().map(|(j, e)| log_evidence(n as f64, (j + 1) as f64, *e) - (j + 1) as f64 * penalty).collect();
        let kept = argmax(&scores) + 1;
        let ids = order[..kept].to_vec();
        let weights = solve_upper(&r, kept, &proj).iter().zip(&ids).map(|(w, id)| w / scale[*id]).collect();
        Some(Fit { ids, weights, loss: errors[kept - 1] })
    }

    fn close(a: &Fit, b: &Fit, tolerance: f64) {
        assert_eq!(a.ids, b.ids);
        for (x, y) in a.weights.iter().zip(&b.weights) {
            assert!((x - y).abs() <= tolerance * y.abs().max(1e-300), "{x} vs {y}");
        }
        assert!((a.loss - b.loss).abs() <= tolerance * b.loss.abs() + 1e-26, "{} vs {}", a.loss, b.loss);
    }

    #[test]
    fn framed_refit_agrees_with_the_dense_one() {
        let n = 60;
        for seed in 0..20u64 {
            let k = 1 + (seed % 6) as usize;
            let m = (seed % 4) as usize;
            let columns: Vec<Vec<f64>> = (0..k + m).map(|j| noise(n, 31 * seed + j as u64)).collect();
            let mut y = vec![0.; n];
            for (j, column) in columns.iter().enumerate().filter(|(j, _)| j % 2 == 0) {
                y.iter_mut().zip(column).for_each(|(t, v)| *t += (j as f64 + 1.5) * v);
            }
            if seed % 3 == 0 {
                y.iter_mut().zip(noise(n, 7000 + seed)).for_each(|(t, e)| *t += 0.2 * e);
            }
            let frame = Frame::from_columns(&columns[..k]);
            let extra: Vec<&[f64]> = columns[k..].iter().map(Vec::as_slice).collect();
            let fast = frame.sparsify(&extra, &y).expect("full rank");
            let slow = dense(&columns, &y).expect("full rank");
            close(&fast, &slow, 1e-9);
        }
    }

    #[test]
    fn dependent_columns_are_refused() {
        let n = 30;
        let a = noise(n, 1);
        let b = noise(n, 2);
        let sum: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let y = noise(n, 3);
        let frame = Frame::from_columns(&[a.clone(), b.clone()]);
        assert_eq!(frame.sparsify(&[&sum], &y), None);
        assert_eq!(dense(&[a.clone(), b.clone(), sum], &y), None);
        let zero = vec![0.; n];
        assert_eq!(frame.sparsify(&[&zero], &y), None);
        assert_eq!(frame.sparsify(&[], &zero), None);
        assert_eq!(Frame::from_columns(&[a, zero]).sparsify(&[], &y), None);
    }

    #[test]
    fn a_design_near_the_rank_tolerance_is_decided_by_its_singular_values() {
        let n = 40;
        let a = noise(n, 11);
        let b = noise(n, 12);
        let y = noise(n, 13);
        for (shift, full) in [(1e-9, true), (3e-12, false)] {
            let near: Vec<f64> = a.iter().zip(&b).map(|(x, e)| x + shift * e).collect();
            let frame = Frame::from_columns(std::slice::from_ref(&a));
            assert_eq!(frame.sparsify(&[&near], &y).is_some(), full, "{shift}");
            assert_eq!(dense(&[a.clone(), near], &y).is_some(), full, "{shift}");
        }
    }
}
