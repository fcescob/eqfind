use eqfind_core::Mat;
use eqfind_core::linalg::{all_finite, argmax, argsort_quick, axpy, dot, max_abs, mean, pairwise_sum, ptp, qr};

use crate::library::Library;

struct Collision {
    i: usize,
    j: usize,
    ratio: f64,
}

fn collisions(a: &[f64], b: &[f64], c: &[f64], signal: &[f64], width: Option<usize>, mixed: bool) -> Vec<Collision> {
    let len = a.len();
    let mut scale = Vec::with_capacity(len);
    let mut key = Vec::with_capacity(len);
    for u in 0..len {
        let s = (a[u].abs() + b[u].abs()).copysign(b[u]);
        scale.push(s);
        key.push(match width {
            Some(n) => a[u] / s + 3. * (u / n) as f64,
            None => a[u] / s,
        });
    }
    let order = argsort_quick(&key);
    let half = signal.len() / 2;
    let mut found = Vec::new();
    for pair in order.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let near = key[j] - key[i] < 1e-9;
        if !near {
            continue;
        }
        let ratio = scale[i] / scale[j];
        let mut amplitude = (signal[i] - ratio * signal[j]).abs();
        if mixed && ((i < half) != (j < half)) {
            amplitude = scale[i].abs();
        }
        if amplitude > 1e-10 * (scale[i].abs() + signal[i].abs())
            && (c[i] - ratio * c[j]).abs() < 1e-8 * amplitude
            && (a[i] - ratio * a[j]).abs() < 1e-8 * amplitude
        {
            found.push(Collision { i, j, ratio });
        }
    }
    found
}

pub(crate) fn rays(values: &Mat, y: &[f64], sink: &mut dyn FnMut(&[usize]) -> bool) -> bool {
    let n = values.rows();
    let mut p = vec![vec![0.; 2 * n]; 5];
    for (r, row) in p.iter_mut().enumerate() {
        for k in 0..n {
            let v = values[(k, r)];
            row[k] = v;
            row[n + k] = v * y[r];
        }
    }
    let (first, rest) = p.split_at_mut(1);
    for row in rest.iter_mut() {
        for (v, &b) in row.iter_mut().zip(&first[0]) {
            *v -= b;
        }
    }
    let (head, tail) = p.split_at_mut(2);
    for (q, row) in tail.iter_mut().enumerate() {
        let f = (y[2 + q] - y[0]) / (y[1] - y[0]);
        for (v, &b) in row.iter_mut().zip(&head[1]) {
            *v -= f * b;
        }
    }
    let top = if y[1].abs() > y[0].abs() { y[1].abs() } else { y[0].abs() };
    let mut signal = p[1][..n].to_vec();
    signal.extend((n..2 * n).map(|k| (p[0][k] * (y[1] - y[0]) - p[1][k] * y[0]) / top));
    for idx in 0..2 * n {
        let size = p[2][idx].abs() + p[3][idx].abs() + p[4][idx].abs();
        if size < 1e-10 * signal[idx].abs() && idx % n != 0 && sink(&[idx]) {
            return true;
        }
    }
    let found = collisions(&p[2], &p[3], &p[4], &signal, None, true);
    if found.is_empty() {
        return false;
    }
    let m = values.cols().min(12);
    let t = &y[..m];
    let (mut den, mut line) = (vec![0.; m], vec![0.; m]);
    let mut pairs = Vec::new();
    for hit in &found {
        let (f, g) = (values.row(hit.i % n), values.row(hit.j % n));
        let side = |index: usize, below: bool| if (index < n) == below { 1. } else { 0. };
        for r in 0..m {
            let (fr, gr) = (f[r], g[r] * hit.ratio);
            den[r] = side(hit.i, false) * fr - side(hit.j, false) * gr;
            line[r] = side(hit.i, true) * fr - side(hit.j, true) * gr + den[r] * t[r];
        }
        let delta = line[1] - line[0];
        let ok = (0..m).all(|r| {
            let res = line[r] - line[0] - delta * ((t[r] - t[0]) / (t[1] - t[0]));
            res.abs() < 1e-7 * (den[r] * (t[1] - t[0]) - delta).abs()
        });
        if ok {
            pairs.push([hit.i, hit.j]);
        }
    }
    pairs.sort_by_key(|pair| pair[0] % n + pair[1] % n);
    pairs.iter().any(|pair| sink(pair))
}

fn additive(p: [&[f64]; 4], n: usize, sink: &mut dyn FnMut(usize, &[usize]) -> bool) -> bool {
    let signal = p[0];
    for k in 0..signal.len() {
        let size = p[1][k].abs() + p[2][k].abs() + p[3][k].abs();
        if size < 1e-10 * signal[k].abs() && sink(k / n, &[k % n]) {
            return true;
        }
    }
    collisions(p[1], p[2], p[3], signal, Some(n), false).iter().any(|hit| sink(hit.i / n, &[hit.i % n, hit.j % n]))
}

fn norm_pairwise(v: impl Iterator<Item = f64>) -> f64 {
    let squares: Vec<f64> = v.map(|x| x * x).collect();
    pairwise_sum(&squares).sqrt()
}

pub(crate) type DenseSink<'a> = dyn FnMut(&[usize], &[usize], usize) -> bool + 'a;

pub(crate) fn dense(lib: &Library, values: &Mat, target: &[Vec<f64>], sink: &mut DenseSink) -> bool {
    let y = &target[0];
    let m = y.len();
    if ptp(y) <= 1e-8 * y[0].abs() {
        let affine: Vec<usize> = (0..=lib.d).collect();
        if sink(&affine, &[0], 0) {
            return true;
        }
    }
    let take = (m as isize - 10).max(1) as usize;
    let ids: Vec<usize> = lib.linear.iter().take(take).copied().filter(|&k| all_finite(values.row(k))).collect();
    let k = ids.len();
    let room = (m as isize - k as isize - 2).max(1) as usize;
    let den = &lib.quadratic[..room.min(lib.quadratic.len())];
    let end = k + den.len();
    let cols = end + target.len() - 1;
    let mut design = Mat::zeros(m, cols);
    for i in 0..m {
        let row = design.row_mut(i);
        for (c, &id) in ids.iter().enumerate() {
            row[c] = values[(id, i)];
        }
        for (c, &id) in den.iter().enumerate() {
            row[k + c] = y[i] * values[(id, i)];
        }
        for (c, t) in target[1..].iter().enumerate() {
            row[end + c] = t[i];
        }
    }
    if !design.is_finite() {
        return false;
    }
    let (q, r) = qr(&design);
    let rank = r.rows();
    let residual = |j: usize| (k..rank).map(|i| r[(i, k + j)]).fold(0., |s, v| s + v * v).sqrt();
    for (c, t) in target.iter().enumerate() {
        let center = mean(t);
        let norm = norm_pairwise(t.iter().map(|v| v - center));
        let j = if c == 0 { 0 } else { den.len() + c - 1 };
        if residual(j) < 1e-10 * norm && sink(&ids, &[0], c) {
            return true;
        }
    }
    let dependent = (0..den.len()).find(|&j| r[(k + j, k + j)].abs() < 1e-11 * norm_pairwise(design.col_iter(k + j)));
    if let Some(j) = dependent
        && j != 0
        && sink(&ids, &den[..=j], 0)
    {
        return true;
    }

    if q.cols() >= k + 4 {
        let count = values.rows();
        let mut p = vec![vec![0.; count]; 4];
        for (r, row) in p.iter_mut().enumerate() {
            let direction: Vec<f64> = q.col_iter(k + r).collect();
            for (node, out) in row.iter_mut().enumerate() {
                *out = dot(&direction, values.row(node));
            }
        }
        let mut num = ids.clone();
        let stopped = additive([&p[0], &p[1], &p[2], &p[3]], count, &mut |_, support| {
            let informative = support.iter().all(|&j| max_abs(&[p[0][j], p[1][j], p[2][j], p[3][j]]) > 1e-12 * max_abs(values.row(j)));
            if !informative {
                return false;
            }
            num.truncate(k);
            num.extend_from_slice(support);
            sink(&num, &[0], 0)
        });
        if stopped {
            return true;
        }
    }

    if target.len() > 1 {
        let core = lib.core;
        let charts = target.len() - 1;
        let mut v = vec![vec![0.; core]; 5];
        for (r, row) in v.iter_mut().enumerate() {
            for (node, out) in row.iter_mut().enumerate() {
                *out = values[(node, r)];
            }
        }
        let (first, rest) = v.split_at_mut(1);
        for row in rest.iter_mut() {
            for (x, &b) in row.iter_mut().zip(&first[0]) {
                *x -= b;
            }
        }
        let mut p = vec![vec![0.; charts * core]; 4];
        for c in 0..charts {
            let t = &target[1 + c];
            let step = t[1] - t[0];
            let at = c * core;
            p[0][at..at + core].copy_from_slice(&v[1]);
            for r in 0..3 {
                let slope = (t[2 + r] - t[0]) / step;
                for node in 0..core {
                    p[1 + r][at + node] = v[2 + r][node] - slope * v[1][node];
                }
            }
        }
        let mut num = vec![0];
        return additive([&p[0], &p[1], &p[2], &p[3]], core, &mut |chart, support| {
            num.truncate(1);
            num.extend_from_slice(support);
            sink(&num, &[0], chart + 1)
        });
    }
    false
}

pub(crate) fn pursue(mut values: Mat, y: &[f64], sink: &mut dyn FnMut(&[usize]) -> bool) -> bool {
    let (count, m) = values.shape();
    let mut norms = vec![0.; count];
    let mut bad = vec![false; count];
    for k in 0..count {
        let row = values.row_mut(k);
        let center = mean(row);
        row.iter_mut().for_each(|v| *v -= center);
        let size = dot(row, row);
        if !size.is_finite() || size == 0. {
            row.fill(0.);
            bad[k] = true;
            norms[k] = f64::INFINITY;
        } else {
            norms[k] = size;
        }
    }
    let floor: Vec<f64> = norms.iter().map(|v| v * 1e-12).collect();
    let center = mean(y);
    let mut r: Vec<f64> = y.iter().map(|v| v - center).collect();
    let energy = dot(&r, &r);
    let mut selected: Vec<usize> = Vec::new();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut score = vec![0.; count];
    for _ in 0..(m as isize - 4).clamp(0, 7) {
        for (k, s) in score.iter_mut().enumerate() {
            let corr = dot(values.row(k), &r);
            *s = corr * corr / norms[k];
        }
        let k = argmax(&score);
        let mut q = values.row(k).to_vec();
        for prev in &basis {
            let along = dot(prev, &q);
            axpy(-along, prev, &mut q);
        }
        let size = dot(&q, &q).sqrt();
        if size == 0. {
            break;
        }
        q.iter_mut().for_each(|v| *v /= size);
        let along = dot(&q, &r);
        axpy(-along, &q, &mut r);
        selected.push(k);
        if dot(&r, &r) < 1e-18 * energy {
            return sink(&selected);
        }
        for (j, norm) in norms.iter_mut().enumerate() {
            let along = dot(values.row(j), &q);
            *norm -= along * along;
            if *norm <= floor[j] {
                *norm = f64::INFINITY;
            }
        }
        basis.push(q);
    }

    let mostly_explained = dot(&r, &r) < 0.3 * energy;
    if selected.is_empty() || m < 6 || !mostly_explained {
        return false;
    }
    let ids: Vec<usize> = (0..count).filter(|&k| !bad[k]).collect();
    let width = ids.len();
    let anchors: Vec<usize> = selected.iter().map(|&s| ids.partition_point(|&k| k < s)).collect();
    if anchors.iter().any(|&a| a >= width) {
        return false;
    }
    let mut v = vec![vec![0.; width]; 6];
    for (row, out) in v.iter_mut().enumerate() {
        for (c, &id) in ids.iter().enumerate() {
            out[c] = values[(id, row)];
        }
    }
    let (first, rest) = v.split_at_mut(1);
    for row in rest.iter_mut() {
        for (x, &b) in row.iter_mut().zip(&first[0]) {
            *x -= b;
        }
    }
    let (head, tail) = v.split_at_mut(2);
    for (q, row) in tail.iter_mut().enumerate() {
        let f = (y[2 + q] - y[0]) / (y[1] - y[0]);
        for (x, &b) in row.iter_mut().zip(&head[1]) {
            *x -= f * b;
        }
    }
    let rows = [1, 3, 4, 5];
    let mut p = vec![vec![0.; anchors.len() * width]; 4];
    for (out, &row) in p.iter_mut().zip(&rows) {
        for (a, &anchor) in anchors.iter().enumerate() {
            let slope = v[row][anchor] / v[2][anchor];
            for c in 0..width {
                out[a * width + c] = v[row][c] - slope * v[2][c];
            }
        }
    }
    let mut support = Vec::new();
    additive([&p[0], &p[1], &p[2], &p[3]], width, &mut |anchor, atoms| {
        support.clear();
        support.push(selected[anchor]);
        support.extend(atoms.iter().map(|&j| ids[j]));
        sink(&support)
    })
}
