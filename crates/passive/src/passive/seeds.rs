use std::rc::Rc;

use eqfind_core::Mat;
use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::{LinAlgError, dot, eigh, eigh_generalized, lstsq_gelsy, lstsq_gelsy_mat, max_abs, mean, median, pairwise_sum, svd};

use super::fit::Block;
use super::tables::argmax_abs;
use crate::support::{Cols, column_means, column_stds, max, norm};

pub(super) struct Seed {
    pub linear: bool,
    pub blocks: [Block; 2],
}

fn charts(y: &[f64]) -> Mat {
    let middle = median(y);
    let t: Vec<f64> = y.iter().map(|v| v - middle).collect();
    let width = median(&t.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if width != 0. && max_abs(&t) > 10. * width {
        return Mat::from_fn(y.len(), 2, |r, c| {
            let s = t[r] / (2. * width);
            let q = 1. / (1. + s * s);
            if c == 0 { 2. * s * q } else { 2. * q - 1. }
        });
    }
    Mat::from_cols(&[y])
}

fn moments(x: &Mat, t: &Mat) -> Result<(Mat, f64), LinAlgError> {
    let (n, d, charts) = (t.rows(), x.cols(), t.cols());
    let mut words: Vec<Vec<usize>> = Vec::new();
    let mut starts = Vec::new();
    for k in 0..4 {
        starts.push(words.len());
        words.extend(combinations_with_replacement(d, k));
    }
    let position = |word: &[usize]| -> usize {
        let k = word.len();
        starts[k] + words[starts[k]..].iter().position(|w| w[..] == *word).expect("monomials are closed under division")
    };
    let parents: Vec<(usize, usize)> = words.iter().skip(1).map(|w| (position(&w[..w.len() - 1]), w[w.len() - 1])).collect();
    let mut m = Mat::zeros(n, words.len());
    for r in 0..n {
        let (row, point) = (m.row_mut(r), x.row(r));
        row[0] = 1.;
        for (i, &(parent, last)) in parents.iter().enumerate() {
            row[i + 1] = row[parent] * point[last];
        }
    }
    let p = lstsq_gelsy_mat(&m, t, Some(2e-12))?.x;
    let fitted = m.matmul(&p);
    let center = column_means(t, n);
    let miss: Vec<f64> = fitted.as_slice().iter().zip(t.as_slice()).map(|(f, t)| (f - t) * (f - t)).collect();
    let spread: Vec<f64> = t.as_slice().iter().enumerate().map(|(i, v)| (v - center[i % charts]) * (v - center[i % charts])).collect();
    let signal = 1. - pairwise_sum(&miss) * (n as f64 - 1.) / (pairwise_sum(&spread) * (n as f64 - words.len() as f64));
    let quadratic = starts[3];
    let mut slopes = Mat::zeros(quadratic, charts * d);
    for (word, at) in words.iter().zip(0..).skip(1) {
        for (k, &j) in word.iter().enumerate() {
            let rest: Vec<usize> = word.iter().enumerate().filter(|(l, _)| *l != k).map(|(_, &v)| v).collect();
            let row = slopes.row_mut(position(&rest));
            for c in 0..charts {
                row[c * d + j] += p[(at, c)];
            }
        }
    }
    let width = d * (d + 1);
    let mut h = Mat::zeros(n * charts, width);
    let mut gradient = vec![0.; charts * d];
    for r in 0..n {
        let monomial = m.row(r);
        gradient.fill(0.);
        for (w, &value) in monomial[..quadratic].iter().enumerate() {
            for (g, &s) in gradient.iter_mut().zip(slopes.row(w)) {
                *g += value * s;
            }
        }
        for c in 0..charts {
            let row = h.row_mut(r * charts + c);
            for i in 0..d {
                for k in 0..=d {
                    row[i * (d + 1) + k] = gradient[c * d + i] * monomial[k];
                }
            }
        }
    }
    Ok((h.t().matmul(&h), signal))
}

fn tangent(h: &Mat, d: usize, axes: &[usize]) -> Result<Option<Vec<f64>>, LinAlgError> {
    let m = axes.len();
    let rows = m * (m + 1);
    let pick: Vec<usize> = axes.iter().flat_map(|&a| std::iter::once(0).chain(axes.iter().map(|&j| j + 1)).map(move |z| a * (d + 1) + z)).collect();
    let sub = Mat::from_fn(rows, rows, |p, q| h[(pick[p], pick[q])]);
    let pairs: Vec<(usize, usize)> = (0..m).flat_map(|i| (i..m).map(move |j| (i, j))).collect();
    let params = m + pairs.len();
    let mut l = Mat::zeros(rows, params);
    for j in 0..m {
        l[(j * (m + 1), j)] = 1.;
    }
    for (c, &(i, j)) in pairs.iter().enumerate() {
        l[(i * (m + 1) + j + 1, m + c)] += 1.;
        l[(j * (m + 1) + i + 1, m + c)] += 1.;
    }
    let a = l.t().matmul(&sub).matmul(&l);
    let trace = Mat::from_fn(m + 1, m + 1, |k, q| (0..m).fold(0., |s, i| s + sub[(i * (m + 1) + k, i * (m + 1) + q)]));
    let mut weighted = Mat::zeros(rows, params);
    for i in 0..m {
        let part = trace.matmul(&l.slice_rows(i * (m + 1), (i + 1) * (m + 1)));
        weighted.as_mut_slice()[i * (m + 1) * params..(i + 1) * (m + 1) * params].copy_from_slice(part.as_slice());
    }
    let mut b = l.t().matmul(&weighted);
    let total = (0..params).fold(0., |s, i| s + b[(i, i)]);
    if total <= 0. {
        return Ok(None);
    }
    for i in 0..params {
        b[(i, i)] += 1e-11 * total / params as f64;
    }
    Ok(Some(eigh_generalized(&a, &b)?.1.col(params - 1)))
}

fn partitions(d: usize) -> Vec<[Vec<usize>; 2]> {
    let mut out = Vec::new();
    for m in 2..=(d / 2).min(4) {
        if d - m > 4 {
            continue;
        }
        for a in combinations(d, m) {
            if m * 2 != d || a[0] == 0 {
                let rest = (0..d).filter(|i| !a.contains(i)).collect();
                out.push([a, rest]);
            }
        }
    }
    out
}

fn block_words(axes: &[usize]) -> Vec<Vec<usize>> {
    let mut words: Vec<Vec<usize>> = axes.iter().map(|&i| vec![i]).collect();
    words.extend(combinations_with_replacement(axes.len(), 2).into_iter().map(|w| vec![axes[w[0]], axes[w[1]]]));
    words
}

pub(super) fn seeds(x: &Mat, y: &[f64], fast: bool, partition: Option<&[Vec<usize>; 2]>) -> Result<Vec<Seed>, LinAlgError> {
    let (d, n) = (x.cols(), y.len());
    let mut out = Vec::new();
    let t = charts(y);
    let (h, signal) = moments(x, &t)?;
    let energy: Vec<f64> = (0..d).map(|i| h[(i * (d + 1), i * (d + 1))]).collect();
    if fast && signal > 0.99 {
        let mut sorted = energy.clone();
        sorted.sort_by(|a, b| super::fit::ascending(*a, *b));
        if sorted[d - 4] < 1e-6 * max(&energy) {
            return Ok(out);
        }
    }
    let words = block_words(&(0..d).collect::<Vec<_>>());
    let position = |word: &[usize]| words.iter().position(|w| w[..] == *word).expect("a block's words are quadratic monomials of the inputs");
    let mut frame = Mat::from_fn(x.rows(), words.len(), |r, c| words[c].iter().map(|&i| x[(r, i)]).product());
    let center = column_means(&frame, n);
    for r in 0..frame.rows() {
        frame.row_mut(r).iter_mut().zip(&center).for_each(|(v, c)| *v -= c);
    }
    let head = frame.slice_rows(0, n);
    let first = t.col(0);
    let level = mean(&first);
    let target: Vec<f64> = first.iter().map(|v| v - level).collect();
    let marginal = lstsq_gelsy(&head, &target, Some(2e-12))?;
    if marginal.rank != words.len() {
        return Ok(out);
    }
    let p = marginal.x;
    let residual: Vec<f64> = head.matvec(&p).iter().zip(&target).map(|(f, t)| f - t).collect();
    if norm(&residual) < 1e-12 * norm(&target) && t.cols() == 1 {
        let floor = 1e-11 * max_abs(&p);
        if p.iter().zip(&words).filter(|(_, w)| w[0] != w[w.len() - 1]).all(|(c, _)| c.abs() < floor) {
            return Ok(out);
        }
    }
    let mixed = signal < 0.1 || t.cols() > 1;
    let moment = mixed.then(|| {
        let scales = column_stds(&head, n);
        let mut weighted = head.clone();
        for (r, &t) in target.iter().enumerate() {
            weighted.row_mut(r).iter_mut().for_each(|v| *v *= t);
        }
        let mut cross = head.t().matmul(&weighted);
        for i in 0..words.len() {
            for j in 0..words.len() {
                cross[(i, j)] /= scales[i] * scales[j];
            }
        }
        (scales, cross)
    });
    let proposed;
    let cuts: &[[Vec<usize>; 2]] = match partition {
        Some(pair) => std::slice::from_ref(pair),
        None => {
            proposed = partitions(d);
            &proposed
        }
    };
    for pair in cuts {
        let names: [Rc<[Vec<usize>]>; 2] = [0, 1].map(|s| block_words(&pair[s]).into());
        let columns = [0, 1].map(|s| names[s].iter().map(|w| position(w)).collect::<Vec<usize>>());
        let frames = [0, 1].map(|s| Rc::new(Cols::select(&frame, &columns[s])));
        let block = |s: usize, weights: Vec<f64>| Block { words: names[s].clone(), frame: frames[s].clone(), weights };
        if let Some((scales, cross)) = &moment {
            let (i, j) = (&columns[0], &columns[1]);
            let factor = svd(&Mat::from_fn(i.len(), j.len(), |a, b| cross[(i[a], j[b])]))?;
            let left: Vec<f64> = i.iter().enumerate().map(|(a, &col)| factor.u[(a, 0)] / scales[col]).collect();
            let right: Vec<f64> = j.iter().zip(factor.vt.row(0)).map(|(&col, v)| v / scales[col]).collect();
            let channel: Vec<f64> = frames[0].combine_rows(&left, n).iter().zip(&frames[1].combine_rows(&right, n)).map(|(a, b)| a * b).collect();
            if dot(&channel, &target).abs() > 0.4 * norm(&channel) * norm(&target) {
                out.push(Seed { linear: false, blocks: [block(0, left), block(1, right)] });
            }
            if fast && signal < 0.1 {
                continue;
            }
        }
        let mut starts: Vec<[Vec<f64>; 3]> = Vec::new();
        for (axes, cols) in pair.iter().zip(&columns) {
            let Some(c) = tangent(&h, d, axes)? else { break };
            let m = axes.len();
            let conormal = eigh(&Mat::from_fn(m, m, |a, b| h[(axes[a] * (d + 1), axes[b] * (d + 1))]))?.1.col(m - 1);
            let mut line = vec![0.; c.len()];
            line[..m].copy_from_slice(&conormal);
            starts.push([c, cols.iter().map(|&col| p[col]).collect(), line]);
        }
        if starts.len() != 2 {
            continue;
        }
        for method in 0..3 {
            if starts.iter().all(|cs| max_abs(&cs[method]) > 0.) {
                let scaled = |s: usize| {
                    let cs = &starts[s][method];
                    let lead = cs[argmax_abs(cs)];
                    block(s, cs.iter().map(|c| c / lead).collect())
                };
                out.push(Seed { linear: method == 2, blocks: [scaled(0), scaled(1)] });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_follow_expected_enumeration() {
        assert_eq!(partitions(4), [[vec![0, 1], vec![2, 3]], [vec![0, 2], vec![1, 3]], [vec![0, 3], vec![1, 2]]]);
        assert_eq!(partitions(5).len(), 10);
        assert_eq!(partitions(7).len(), 35);
        assert!(partitions(9).is_empty());
        assert_eq!(block_words(&[1, 3]), [vec![1], vec![3], vec![1, 1], vec![1, 3], vec![3, 3]]);
    }
}
