use eqfind_core::linalg::{Mat, Svd, argmax, max_abs, median, norm, svd};

use crate::Failure;
use crate::panel::{Panel, Reading};
use crate::support::{Layout, divide, linear, ls, max_first, scale, slice_max, slice_min, span, sparse};

pub(crate) struct Test<'r> {
    pub reading: &'r Reading,
    pub ids: Vec<usize>,
    pub b: Mat,
    pub w: Vec<f64>,
    pub inverse: Mat,
    pub c: Mat,
}

pub(crate) fn intervene<'r>(panel: &mut Panel, f: &'r Reading, ids: &[usize], tests: &mut Vec<Test<'r>>, probes: &Mat) -> Result<(), Failure> {
    let t = &f.t;
    let n = t.len();
    let (lin, quad) = (panel.linear, panel.quad);
    let ids: Vec<usize> = std::iter::once(0).chain(ids.iter().copied()).collect();
    let k = ids.len();
    let magnitudes: Vec<f64> = t.iter().map(|v| v.abs()).collect();
    let floor = max_first(median(&magnitudes), max_abs(t) * 1e-10);
    let w: Vec<f64> = t
        .iter()
        .map(|&v| {
            let size = v.hypot(floor);
            1. / (size * size)
        })
        .collect();
    let pairs: Vec<(usize, usize)> = (0..k).flat_map(|i| (i..k).map(move |j| (i, j))).collect();
    let nb = k + pairs.len();
    if (nb * lin + quad) as f64 > 1.2 * n as f64 {
        return Ok(());
    }
    let b = {
        let h: Vec<&[f64]> = ids.iter().map(|&j| panel.a[j].as_slice()).collect();
        Mat::from_fn(n, nb, |row, col| {
            if col < k {
                h[col][row] * t[row]
            } else {
                let (i, j) = pairs[col - k];
                h[i][row] * h[j][row]
            }
        })
    };
    let mut nuisance = Mat::zeros(n, quad + nb * lin);
    for row in 0..n {
        let out = nuisance.row_mut(row);
        for p in 0..quad {
            out[p] = w[row] * panel.a[p][row];
        }
        for (bi, &value) in b.row(row).iter().enumerate() {
            for v in 0..lin {
                out[quad + bi * lin + v] = w[row] * (value * panel.a[v][row]);
            }
        }
    }
    if !nuisance.is_finite() {
        return Ok(());
    }
    let sizes = scale(&nuisance, Layout::Rows);
    divide(&mut nuisance, &sizes);
    let q = span(&nuisance);
    if q.rank() + lin + 10 > n {
        return Ok(());
    }
    let squared: Vec<f64> = (0..n).map(|row| w[row] * t[row] * t[row]).collect();
    let mut l = Mat::from_fn(n, lin, |row, v| squared[row] * panel.a[v][row]);
    let sizes = scale(&l, Layout::Rows);
    divide(&mut l, &sizes);
    let Svd { u, s: a, vt } = svd(&q.reject(&l))?;
    let last = a[lin - 1];
    if tests.len() < 9 && last > 2e-10 {
        let mut c = q.reject(probes);
        let width = c.cols();
        let tail: Vec<usize> = (1..width).collect();
        let shadow = u.matmul(&u.t_matmul(&c.select_cols(&tail)));
        for (row, &weight) in w.iter().enumerate() {
            let out = c.row_mut(row);
            for (v, s) in out[1..].iter_mut().zip(shadow.row(row)) {
                *v -= s;
            }
            for v in out.iter_mut() {
                *v *= weight;
            }
        }
        let sizes_c = scale(&c, Layout::Rows);
        divide(&mut c, &sizes_c);
        let weighted = Mat::from_fn(lin, lin, |i, j| vt[(j, i)] / a[j]);
        let mut inverse = weighted.matmul(&u.t());
        for (i, size) in sizes.iter().enumerate() {
            for v in inverse.row_mut(i) {
                *v /= size;
            }
        }
        tests.push(Test { reading: f, ids: ids.clone(), b: b.clone(), w: w.clone(), inverse, c });
    }
    if last > 2e-8 {
        return Ok(());
    }
    let h = panel.select(&ids);
    let h_sizes = panel.sizes(&ids);
    let p = panel.leading(quad);
    let v_terms = panel.leading(lin);
    let size_t = norm(t);
    for i in (0..lin).filter(|&i| a[i] < 2e-8).take(3) {
        let v = vt.row(i);
        let mut den: Vec<f64> = v.iter().zip(&sizes).map(|(v, s)| v / s).collect();
        let d = v_terms.matvec(&den);
        let mut contracted = Mat::zeros(n, nb + quad);
        for row in 0..n {
            let out = contracted.row_mut(row);
            for (o, &value) in out[..nb].iter_mut().zip(b.row(row)) {
                *o = w[row] * (value * d[row]);
            }
            for (o, &value) in out[nb..].iter_mut().zip(p.row(row)) {
                *o = w[row] * value;
            }
        }
        let units = scale(&contracted, Layout::Rows);
        divide(&mut contracted, &units);
        let target: Vec<f64> = (0..n).map(|row| squared[row] * d[row]).collect();
        let coeff = ls(&contracted, &target)?;
        let mut beta: Vec<f64> = (0..k).map(|j| coeff[j] / units[j] / 2.).collect();
        for (value, size) in beta.iter_mut().zip(&h_sizes) {
            if value.abs() * size < size_t * 2e-10 {
                *value = 0.;
            }
        }
        let u: Vec<f64> = t.iter().zip(h.matvec(&beta)).map(|(t, bypass)| t - bypass).collect();
        let (low, high) = (slice_min(&u), slice_max(&u));
        if low < 0. && 0. < high {
            continue;
        }
        let top: Vec<f64> = (0..n).map(|row| u[row] * u[row] * d[row]).collect();
        let weighted_p = Mat::from_fn(n, quad, |row, col| w[row] * p[(row, col)]);
        let weighted_top: Vec<f64> = top.iter().zip(&w).map(|(v, w)| w * v).collect();
        let Some(c) = sparse(&weighted_p, Layout::Rows, &weighted_top, 1e-9)? else { continue };
        let residual: Vec<f64> = p.matvec(&c).iter().zip(&top).zip(&w).map(|((fit, top), w)| w * (fit - top)).collect();
        if norm(&residual) > 2e-6 * norm(&weighted_top) {
            continue;
        }
        let peak = max_abs(v);
        for (value, v) in den.iter_mut().zip(v) {
            if v.abs() < 1e-9 * peak {
                *value = 0.;
            }
        }
        let lead = den[argmax(&den.iter().map(|v| v.abs()).collect::<Vec<_>>())];
        let numerator = linear(&panel.terms[..quad], &c.iter().map(|v| v / lead).collect::<Vec<_>>())?;
        let denominator = linear(&panel.terms[..lin], &den.iter().map(|v| v / lead).collect::<Vec<_>>())?;
        let root = numerator / denominator;
        let bypass = linear(ids.iter().map(|&j| &panel.terms[j]), &beta)?;
        let sign: i64 = if high > 0. { 1 } else { -1 };
        panel.offer(f.lift(&(bypass + sign * root.sqrt())));
    }
    Ok(())
}
