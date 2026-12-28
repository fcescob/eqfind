use std::cmp::Ordering;
use std::f64::consts::PI;
use std::sync::OnceLock;

use eqfind_core::linalg::{argmax, axpy, dot, inv, lstsq, lstsq_mat, max_abs, mean, median, pairwise_sum, ptp, qr, solve, std, svd, svd_full};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;
use eqfind_optimize::{Bounds, LsqLinearOptions, lsq_linear};

use crate::latent::{self, Axis, Combine, Link, Op, Path, Seeds, cmp_paths, constant, constant_row, evaluate, evaluate_jac, regress, symbolic};
use crate::support::{Fallible, argmin_by, argsort_desc, chebder, chebvander, cmp_f64, lt, max, max2, midranks, min, min_abs, norm, sort_by_key};

struct Chart {
    single: bool,
    axes: Vec<usize>,
    signals: Mat,
    weights: Vec<f64>,
    defect: f64,
}

#[derive(Clone)]
enum Branch {
    Coef(Vec<f64>),
    Path(Path),
}

#[derive(Clone)]
struct Tree {
    branches: Vec<Branch>,
    weights: Vec<f64>,
    link: Path,
}

enum Inputs<'a> {
    Bases(&'a [Mat]),
    Values(&'a [&'a [f64]]),
}

fn sequential_sum(v: &[f64]) -> f64 {
    v.iter().fold(0., |s, x| s + x)
}

fn row_sums(m: &Mat, first: usize) -> [f64; 4] {
    if first + 4 > m.rows() {
        return std::array::from_fn(|k| if first + k < m.rows() { sequential_sum(m.row(first + k)) } else { 0. });
    }
    let [a, b, c, d]: [&[f64]; 4] = std::array::from_fn(|k| m.row(first + k));
    let mut sums = [0f64; 4];
    for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
        sums = [sums[0] + a, sums[1] + b, sums[2] + c, sums[3] + d];
    }
    sums
}

fn center_sequential(v: &mut [f64]) {
    let m = sequential_sum(v) / v.len() as f64;
    v.iter_mut().for_each(|x| *x -= m);
}

fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

fn row_sum(m: &Mat) -> Vec<f64> {
    let mut scratch = vec![0.; m.rows()];
    (0..m.cols())
        .map(|i| {
            for (r, s) in scratch.iter_mut().enumerate() {
                *s = m[(r, i)];
            }
            pairwise_sum(&scratch)
        })
        .collect()
}

fn cone(y: &[f64]) -> Mat {
    const ORDER: usize = 8;
    let n = y.len();
    let (lo, span) = (min(y), ptp(y));
    let t: Vec<f64> = y.iter().map(|v| (v - lo) / span).collect();
    let binomial = |j: usize| (0..j).fold(1usize, |acc, i| acc * (ORDER - i) / (i + 1)) as f64;
    let mut h = Mat::zeros(2 * ORDER, n);
    let mut running = vec![0.; n];
    for (row, j) in (1..=ORDER).rev().enumerate() {
        for i in 0..n {
            running[i] += binomial(j) * t[i].powf(j as f64) * (1. - t[i]).powf((ORDER - j) as f64);
        }
        h.row_mut(row).copy_from_slice(&running);
    }
    for (k, edge) in [0.0003, 0.003, 0.03, 0.3].into_iter().enumerate() {
        for i in 0..n {
            h[(ORDER + k, i)] = t[i] / (t[i] + edge);
            h[(ORDER + 4 + k, i)] = (t[i] - 1.) / (1. - t[i] + edge);
        }
    }
    let rank = midranks(y);
    for r in 0..2 * ORDER {
        let row = h.row_mut(r);
        center_sequential(row);
        let gauge = dot(&rank, row);
        row.iter_mut().for_each(|v| *v /= gauge);
    }
    h
}

fn inverse(b: &Mat, h: &Mat) -> Fallible<(Vec<f64>, Vec<f64>)> {
    let n = h.cols();
    let generators = h.rows();
    let design = b.t();
    let coef = lstsq_mat(&design, &h.t(), Some(1e-8))?.x;
    let fitted = design.matmul(&coef);
    let system = Mat::from_fn(n + 1, generators, |i, c| if i < n { h[(c, i)] - fitted[(i, c)] } else { 1. });
    let mut target = vec![0.; n + 1];
    target[n] = 1.;
    let options = LsqLinearOptions { bounds: Some(Bounds::uniform(generators, 0., f64::INFINITY)), tol: 1e-13, max_iter: None };
    let mut w = lsq_linear(&system, &target, &options)?.x;
    let mut value = h.tmatvec(&w);
    let scale = std(&value);
    value.iter_mut().for_each(|v| *v /= scale);
    w.iter_mut().for_each(|v| *v /= scale);
    Ok((value, coef.matvec(&w)))
}

fn additive(axes: &[usize], blocks: &[&Mat], h: &Mat) -> Fallible<(Chart, Vec<f64>)> {
    let n = h.cols();
    let (value, coef) = inverse(&Mat::vstack(blocks), h)?;
    let width = blocks[0].rows();
    let mut parts = Mat::zeros(axes.len(), n);
    for (i, block) in blocks.iter().enumerate() {
        for (j, &c) in coef[i * width..(i + 1) * width].iter().enumerate() {
            axpy(c, block.row(j), parts.row_mut(i));
        }
    }
    let total = row_sum(&parts);
    let gap: Vec<f64> = value.iter().zip(&total).map(|(a, b)| a - b).collect();
    let defect = norm(&gap) / (n as f64).sqrt();
    Ok((Chart { single: false, axes: axes.to_vec(), signals: parts, weights: vec![1.; axes.len()], defect }, value))
}

fn pursue(q: &[Mat], y: &[f64], h: &Mat) -> Fallible<Vec<Chart>> {
    let n = y.len();
    let mut trials = Vec::new();
    let Some(first) = q.first() else { return Ok(trials) };
    let average: Vec<f64> = (0..n).map(|i| pairwise_sum(&h.col(i))).collect();
    let spread = std(&average);
    let mut residual: Vec<f64> = y.iter().zip(&average).map(|(v, a)| v + a / spread).collect();
    let mut axes: Vec<usize> = Vec::new();
    for _ in 0..5.min(q.len()).min((n - 4) / (2 * first.rows() + 1)) {
        let mut score: Vec<f64> = q.iter().map(|b| norm(&b.matvec(&residual))).collect();
        for &i in &axes {
            score[i] = -1.;
        }
        let i = argmax(&score);
        if score[i] < 0.24 * (n as f64).sqrt() * norm(&residual) {
            break;
        }
        axes.push(i);
        let blocks: Vec<&Mat> = axes.iter().map(|&i| &q[i]).collect();
        let (chart, value) = additive(&axes, &blocks, h)?;
        let total = row_sum(&chart.signals);
        residual = value.iter().zip(&total).map(|(a, b)| a - b).collect();
        let done = chart.defect < 0.003;
        if axes.len() >= 2 {
            trials.push(chart);
        }
        if done {
            break;
        }
    }
    Ok(trials)
}

fn tensor_design(f: &Mat, g: &Mat, wf: usize, wg: usize) -> Mat {
    Mat::from_fn(f.cols(), wf * wg, |i, c| f[(c / wg, i)] * g[(c % wg, i)])
}

fn angles(axes: &[Axis], cols: &Columns, z: &Mat, y: &[f64]) -> Fallible<Option<(Mat, Vec<f64>)>> {
    let n = y.len();
    let free: Vec<usize> = (0..axes.len()).filter(|&i| axes[i].free().is_some()).collect();
    let k = 6.min(((n as f64 * 0.3).sqrt() as i64) - 1);
    if free.is_empty() || axes.len() != 2 || k < 3 {
        return Ok(None);
    }
    let k = k as usize;
    let directions: Vec<Vec<f64>> = free
        .iter()
        .map(|&i| {
            let (input, op) = axes[i].free().expect("filtered above");
            let column = cols.col(input);
            if op == Combine::Hypot { column.iter().map(|v| v * v).collect() } else { column.to_vec() }
        })
        .collect();
    let mut current = z.clone();
    let mut mix = vec![0.; axes.len()];
    let mut moved = false;
    for _ in 0..5 {
        let scale: Vec<f64> = current.row_iter().map(|row| ptp(row) / 2.).collect();
        let vander: Vec<Mat> = (0..2)
            .map(|r| {
                let center = mean(current.row(r));
                chebvander(&current.row(r).iter().map(|v| (v - center) / scale[r]).collect::<Vec<_>>(), k)
            })
            .collect();
        let (f, g) = (&vander[0], &vander[1]);
        let design = tensor_design(f, g, k + 1, k + 1);
        let coeff = lstsq(&design, y, Some(1e-7))?.x;
        let fitted = design.matvec(&coeff);
        let residual: Vec<f64> = y.iter().zip(&fitted).map(|(a, b)| a - b).collect();
        if std(&residual) > 0.45 {
            break;
        }
        let surface = Mat::from_vec(k + 1, k + 1, coeff);
        let mut jac = Mat::zeros(n, free.len());
        for (c, (&i, direction)) in free.iter().zip(&directions).enumerate() {
            let d = if i == 0 { chebder(&surface) } else { chebder(&surface.t()).t() };
            let slope = tensor_design(f, g, d.rows(), d.cols()).matvec(d.as_slice());
            for t in 0..n {
                jac[(t, c)] = direction[t] * slope[t] / scale[i];
            }
        }
        let along = design.matmul(&lstsq_mat(&design, &jac, Some(1e-7))?.x);
        jac.as_mut_slice().iter_mut().zip(along.as_slice()).for_each(|(v, a)| *v -= a);
        let delta = lstsq(&jac, &residual, Some(1e-6))?.x;
        let peak = max_abs(&delta);
        if !(0.003 < peak && peak < 2.) {
            break;
        }
        let mut trial = current.clone();
        for (c, &i) in free.iter().enumerate() {
            axpy(delta[c], &directions[c], trial.row_mut(i));
        }
        if !trial.row_iter().all(|row| ptp(row) > 1e-11 * max_abs(row)) {
            break;
        }
        current = trial;
        for (c, &i) in free.iter().enumerate() {
            mix[i] += delta[c];
        }
        moved = true;
    }
    Ok(moved.then_some((current, mix)))
}

fn terms(parts: &Mat, with_product: bool) -> Mat {
    if with_product { Mat::vstack(&[parts, &Mat::from_rows(&[product(parts.row(0), parts.row(1))])]) } else { parts.clone() }
}

fn frame(t: &[f64], k: usize) -> Fallible<Option<(Mat, Mat)>> {
    let (lo, span) = (min(t), ptp(t));
    let s: Vec<f64> = t.iter().map(|v| 2. * (v - lo) / span - 1.).collect();
    let p = chebvander(&s, k).t();
    let (b, r) = qr(&p);
    if min_abs(&(0..=k).map(|i| r[(i, i)]).collect::<Vec<_>>()) < 1e-7 {
        return Ok(None);
    }
    let coeff = chebder(&inv(&r)?);
    let lower = Mat::from_fn(p.rows(), k, |i, j| p[(i, j)]);
    Ok(Some((b, lower.matmul(&coeff))))
}

fn differential(axes: &[usize], u: &[f64], v: &[f64], y: &[f64], each: &mut dyn FnMut(Chart) -> Fallible<bool>) -> Fallible<bool> {
    let n = y.len();
    let k = 8.min(((n as f64 * 0.38).sqrt() as i64) - 1);
    if k < 3 {
        return Ok(false);
    }
    let k = k as usize;
    let (Some((f, df)), Some((g, dg))) = (frame(u, k)?, frame(v, k)?) else { return Ok(false) };
    let w = k + 1;
    let design = Mat::from_fn(n, w * w, |i, c| f[(i, c / w)] * g[(i, c % w)]);
    let coef = lstsq(&design, y, Some(1e-6))?.x;
    let fitted = design.matvec(&coef);
    let error = std(&y.iter().zip(&fitted).map(|(a, b)| a - b).collect::<Vec<_>>());
    if error > 0.13 {
        return Ok(false);
    }
    let surface = Mat::from_vec(w, w, coef);
    let contract = |a: &Mat, b: &Mat| -> Vec<f64> {
        let ac = a.matmul(&surface);
        (0..n).map(|i| dot(ac.row(i), b.row(i))).collect()
    };
    let (du, dv) = (contract(&df, &g), contract(&f, &dg));
    let leverage: Vec<f64> = (0..n).map(|i| norm(df.row(i)) * norm(g.row(i)) + norm(dg.row(i)) * norm(f.row(i))).collect();
    let a = Mat::from_fn(n, 2 * k, |i, c| (if c < k { dv[i] * df[(i, c + 1)] } else { -du[i] * dg[(i, c - k + 1)] }) / leverage[i]);
    let vt = svd(&a)?.vt;
    let last = vt.row(vt.rows() - 1);
    let part = |m: &Mat, w: &[f64]| -> Vec<f64> { (0..n).map(|i| dot(&m.row(i)[1..1 + w.len()], w)).collect() };
    let mut parts = Mat::from_rows(&[part(&f, &last[..k]), part(&g, &last[k..])]);
    let scale = std(&row_sum(&parts));
    parts.as_mut_slice().iter_mut().for_each(|t| *t /= scale);
    if each(Chart { single: false, axes: axes.to_vec(), signals: parts, weights: vec![1.; 2], defect: error })? {
        return Ok(true);
    }
    let low = |a: &Mat, b: &Mat, i: usize, c: usize| a[(i, c / 4)] * b[(i, c % 4)];
    let a = Mat::from_fn(n, 15, |i, c| (dv[i] * low(&df, &g, i, c + 1) - du[i] * low(&f, &dg, i, c + 1)) / leverage[i]);
    let dec = svd(&a)?;
    let rank = dec.s.len();
    if dec.s[rank - 1] > 0.75 * dec.s[rank - 2] {
        return Ok(false);
    }
    let null = dec.vt.row(rank - 1);
    let mixed = Mat::from_fn(3, 3, |r, c| null[(r + 1) * 4 + c]);
    let factors = svd_full(&mixed)?;
    if factors.s[0] < 0.05 || factors.s[1] > 0.25 * factors.s[0] {
        return Ok(false);
    }
    let mut p: Vec<f64> = (0..n).map(|i| (0..15).map(|c| low(&f, &g, i, c + 1) * null[c]).sum()).collect();
    let spread = std(&p);
    p.iter_mut().for_each(|t| *t /= spread);
    let root = (n as f64).sqrt();
    let mut parts = Mat::from_rows(&[part(&f, &factors.u.col(0)), part(&g, factors.vt.row(0))]);
    parts.as_mut_slice().iter_mut().for_each(|t| *t *= root);
    let constant = Mat::from_rows(&[f.col(0)]);
    let (loss, w) = regress(terms(&parts, true), &constant, &p)?;
    if loss < 0.16 * root {
        return each(Chart { single: false, axes: axes.to_vec(), signals: parts, weights: w, defect: loss / root });
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn bilinear(axes: &[usize], f: &Mat, g: &Mat, one: &Mat, h: &Mat, mut left: Vec<f64>, mut right: Vec<f64>, y: &[f64]) -> Fallible<Chart> {
    let n = y.len();
    let root = (n as f64).sqrt();
    let mut parts = Mat::from_rows(&[&left, &right]);
    let (_, mut w) = regress(terms(&parts, true), one, y)?;
    let mut loss = f64::NAN;
    for _ in 0..5 {
        let (a, b, c) = (w[0], w[1], w[2]);
        let mut tangent = Mat::zeros(3 + f.rows() + g.rows(), n);
        tangent.row_mut(0).copy_from_slice(&left);
        tangent.row_mut(1).copy_from_slice(&right);
        for i in 0..n {
            tangent[(2, i)] = left[i] * right[i];
        }
        for j in 0..f.rows() {
            for i in 0..n {
                tangent[(3 + j, i)] = (a + c * right[i]) * f[(j, i)];
            }
        }
        for j in 0..g.rows() {
            for i in 0..n {
                tangent[(3 + f.rows() + j, i)] = (b + c * left[i]) * g[(j, i)];
            }
        }
        for r in 0..tangent.rows() {
            center_sequential(tangent.row_mut(r));
        }
        let value = inverse(&tangent, h)?.0;
        (loss, left, right) = latent::separate(f, g, left, right, one, &value)?;
        parts = Mat::from_rows(&[&left, &right]);
        w = regress(terms(&parts, true), one, &value)?.1;
        if loss < 1e-5 * root {
            break;
        }
    }
    Ok(Chart { single: false, axes: axes.to_vec(), signals: parts, weights: w, defect: loss / root })
}

fn supports(keys: &[Axis], z: &Mat, basis: &[Mat], y: &[f64], h: &Mat, each: &mut dyn FnMut(&[usize]) -> Fallible<bool>) -> Fallible<bool> {
    let n = y.len();
    let singles: Vec<usize> = (0..keys.len()).filter(|&i| keys[i].is_single()).collect();
    let cost = |c: &Chart| c.defect * (1. + 0.2 * c.axes.len() as f64);
    let q: Vec<Mat> = basis.iter().map(|b| b.slice_rows(0, b.rows().min(4))).collect();
    let chosen: Vec<Mat> = singles.iter().map(|&i| q[i].clone()).collect();
    let trials = pursue(&chosen, y, h)?;
    if let Some(at) = argmin_by(&trials, cost) {
        let simple = &trials[at];
        if simple.defect < 0.06 && each(&simple.axes.iter().map(|&i| singles[i]).collect::<Vec<_>>())? {
            return Ok(true);
        }
    }
    let trials = pursue(&q, y, h)?;
    if let Some(at) = argmin_by(&trials, cost) {
        let best = &trials[at];
        if best.axes.len() > 2 && best.defect < 0.1 && trials[0].defect > 0.3 && each(&best.axes)? {
            return Ok(true);
        }
        if each(&trials[0].axes)? || each(&best.axes)? {
            return Ok(true);
        }
    }
    let root = (n as f64).sqrt();
    let scaled: Vec<f64> = y.iter().map(|v| v / root).collect();
    for (i, j) in latent::pairs(z, &constant_row(n), &scaled)?.into_iter().take(2) {
        if each(&[i, j])? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn charts(axes: &[usize], z: &Mat, blocks: &[Mat], y: &[f64], h: &Mat, each: &mut dyn FnMut(Chart) -> Fallible<bool>) -> Fallible<bool> {
    let n = y.len();
    let (chart, _) = additive(axes, &blocks.iter().collect::<Vec<_>>(), h)?;
    let defect = chart.defect;
    if defect < 0.12 && each(chart)? {
        return Ok(true);
    }
    if axes.len() != 2 {
        return Ok(false);
    }
    let root = (n as f64).sqrt();
    let one = constant_row(n);
    let (f, g) = (&blocks[0], &blocks[1]);
    let k = (f.rows() as i64).min(((n as f64 * 0.5).sqrt() as i64) - 1).max(0) as usize;
    let (loss, coef) = regress(latent::tensor(f, g, k), &one, y)?;
    if loss > 0.24 * root {
        return Ok(false);
    }
    let dec = svd_full(&Mat::from_vec(k, k, coef[2 * k..].to_vec()))?;
    if dec.s.first().is_some_and(|s| *s > 1e-4 * norm(&coef)) && 2 * f.rows() + 4 < n / 2 {
        let lead = |m: &Mat, w: &[f64]| {
            let mut out = vec![0.; n];
            for (j, &c) in w.iter().enumerate() {
                axpy(c, m.row(j), &mut out);
            }
            out
        };
        let (loss, left, right) = latent::separate(f, g, lead(f, &dec.u.col(0)), lead(g, dec.vt.row(0)), &one, y)?;
        if loss < 0.24 * root && each(bilinear(axes, f, g, &one, h, left, right, y)?)? {
            return Ok(true);
        }
    }
    if defect > 0.008 {
        return differential(axes, z.row(0), z.row(1), y, each);
    }
    Ok(false)
}

struct Support<'a> {
    axes: Vec<Axis>,
    raw: Mat,
    current: Mat,
    mix: Vec<f64>,
    blocks: Vec<Mat>,
    seeds: Vec<OnceLock<Seeds>>,
    shared: Option<(&'a [OnceLock<Seeds>], &'a [usize])>,
}

impl Support<'_> {
    fn seeds(&self, i: usize) -> &Seeds {
        let build = || latent::seeds(self.current.row(i));
        match self.shared {
            Some((bank, at)) => bank[at[i]].get_or_init(build),
            None => self.seeds[i].get_or_init(build),
        }
    }
}

fn forward(p: &[f64], path: &[Link]) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let (value, mut jac) = latent::chain(p, path, None, vec![vec![1.; p.len()]]);
    let slope = jac.remove(0);
    (value, slope, jac)
}

struct Fit {
    error: f64,
    residual: Vec<f64>,
    jac: Mat,
    parts: Mat,
}

fn tree_state(tree: &Tree, cols: &Columns, inputs: &Inputs, y: &[f64], below: Option<f64>) -> Option<Fit> {
    let n = y.len();
    let m = tree.branches.len();
    let mixed = tree.weights.len() > m;
    let mut parts = Mat::zeros(m, n);
    let mut gradients: Vec<Vec<Vec<f64>>> = Vec::with_capacity(m);
    for (i, branch) in tree.branches.iter().enumerate() {
        match (branch, inputs) {
            (Branch::Coef(c), Inputs::Bases(blocks)) => {
                for (j, &w) in c.iter().enumerate() {
                    axpy(w, blocks[i].row(j), parts.row_mut(i));
                }
                gradients.push(Vec::new());
            }
            (Branch::Path(path), Inputs::Values(values)) => {
                let (value, mut jac) = evaluate_jac(values[i], path, Some(cols));
                parts.row_mut(i).copy_from_slice(&value);
                for column in jac.iter_mut() {
                    let center = mean(column);
                    column.iter_mut().for_each(|v| *v -= center);
                }
                gradients.push(jac);
            }
            _ => return None,
        }
    }
    for i in 0..m {
        center_sequential(parts.row_mut(i));
    }
    let cross = mixed.then(|| product(parts.row(0), parts.row(1)));
    let term = |t: usize| -> &[f64] { if t < m { parts.row(t) } else { cross.as_deref().expect("mixed trees have a product term") } };
    let count = m + usize::from(mixed);
    let mut p = vec![0.; n];
    for (t, &w) in tree.weights.iter().enumerate() {
        axpy(w, term(t), &mut p);
    }
    let (mut h, slope, link_jac) = forward(&p, &tree.link);
    let center = mean(&h);
    h.iter_mut().for_each(|v| *v -= center);
    let size = dot(&h, &h);
    if !size.is_finite() || size < 1e-24 {
        return None;
    }
    let gain = dot(y, &h) / size;
    let residual: Vec<f64> = y.iter().zip(&h).map(|(a, b)| a - gain * b).collect();
    let error = (dot(&residual, &residual) / n as f64).sqrt();
    if !below.is_none_or(|limit| error < limit) {
        return None;
    }
    let branch_columns: usize = tree
        .branches
        .iter()
        .zip(&gradients)
        .map(|(b, g)| match b {
            Branch::Coef(c) => c.len(),
            Branch::Path(_) => g.len(),
        })
        .sum();
    let mut jac = Mat::zeros(count + branch_columns + link_jac.len(), n);
    let mut at = 0;
    for t in 0..count {
        jac.row_mut(at).iter_mut().zip(&slope).zip(term(t)).for_each(|((o, s), v)| *o = s * v);
        at += 1;
    }
    let mut weight = vec![0.; n];
    for i in 0..m {
        for (t, w) in weight.iter_mut().enumerate() {
            let inner = if mixed { tree.weights[i] + tree.weights[2] * parts[(1 - i, t)] } else { tree.weights[i] };
            *w = slope[t] * inner;
        }
        let mut emit = |v: &[f64]| {
            jac.row_mut(at).iter_mut().zip(&weight).zip(v).for_each(|((o, w), x)| *o = w * x);
            at += 1;
        };
        match (&tree.branches[i], inputs) {
            (Branch::Coef(c), Inputs::Bases(blocks)) => (0..c.len()).for_each(|j| emit(blocks[i].row(j))),
            _ => gradients[i].iter().for_each(|v| emit(v)),
        }
    }
    for column in &link_jac {
        jac.row_mut(at).copy_from_slice(column);
        at += 1;
    }
    let mut sums = [0f64; 4];
    jac.scale(gain);
    for r in 0..jac.rows() {
        if r % 4 == 0 {
            sums = row_sums(&jac, r);
        }
        let mean = sums[r % 4] / n as f64;
        let row = jac.row_mut(r);
        row.iter_mut().for_each(|x| *x -= mean);
        let along = dot(&h, row) / size;
        row.iter_mut().zip(&h).for_each(|(v, t)| *v -= t * along);
    }
    if !jac.is_finite() {
        return None;
    }
    Some(Fit { error, residual, jac, parts })
}

fn tree_step(tree: &Tree, delta: &[f64]) -> Tree {
    let mut it = delta.iter().copied();
    let mut next = || it.next().unwrap_or(f64::NAN);
    let weights: Vec<f64> = tree.weights.iter().map(|w| w + next()).collect();
    let branches = tree
        .branches
        .iter()
        .map(|b| match b {
            Branch::Coef(c) => Branch::Coef(c.iter().map(|v| v + next()).collect()),
            Branch::Path(p) => Branch::Path(latent::step(p, &mut std::iter::from_fn(|| Some(next())))),
        })
        .collect();
    let link = latent::step(&tree.link, &mut std::iter::from_fn(|| Some(next())));
    Tree { branches, weights, link }
}

fn refit(tree: &Tree, cols: &Columns, inputs: &Inputs, y: &[f64], steps: usize) -> Fallible<Option<(f64, Tree, Mat)>> {
    let Some(mut state) = tree_state(tree, cols, inputs, y, None) else { return Ok(None) };
    let mut tree = tree.clone();
    let mut damping = 0.0002;
    let mut normal: Option<(Vec<f64>, Mat, Vec<f64>)> = None;
    for _ in 0..steps {
        let error = state.error;
        if error < 4e-15 {
            break;
        }
        let count = state.jac.rows();
        if normal.is_none() {
            let mut scale: Vec<f64> = state.jac.row_iter().map(norm).collect();
            if !scale.iter().all(|s| s.is_finite()) {
                return Ok(None);
            }
            scale.iter_mut().for_each(|s| *s = s.max(1e-12));
            let mut a = state.jac.clone();
            for (r, s) in scale.iter().enumerate() {
                a.row_mut(r).iter_mut().for_each(|v| *v /= s);
            }
            let mut gram = Mat::zeros(count, count);
            for i in 0..count {
                for j in i..count {
                    let t = dot(a.row(i), a.row(j));
                    gram[(i, j)] = t;
                    gram[(j, i)] = t;
                }
            }
            let rhs = a.matvec(&state.residual);
            normal = Some((scale, gram, rhs));
        }
        let Some((scale, gram, rhs)) = &normal else { unreachable!("filled above") };
        let mut damped = gram.clone();
        for i in 0..count {
            damped[(i, i)] += damping;
        }
        let mut delta = solve(&damped, rhs)?;
        delta.iter_mut().zip(scale).for_each(|(d, s)| *d /= s);
        let trial = tree_step(&tree, &delta);
        match tree_state(&trial, cols, inputs, y, Some(error)) {
            Some(new) => {
                let gained = error - new.error;
                (tree, state) = (trial, new);
                normal = None;
                damping = max2(1e-12, 0.23 * damping);
                if gained < 1e-10 * error {
                    break;
                }
            }
            None => {
                damping *= 8.;
                if damping > 1e4 {
                    break;
                }
            }
        }
    }
    Ok(Some((state.error, tree, state.parts)))
}

type Scored = (f64, Path, f64);

fn cmp_scored(a: &Scored, b: &Scored) -> Ordering {
    cmp_f64(a.0, b.0).then_with(|| cmp_paths(&a.1, &b.1)).then(cmp_f64(a.2, b.2))
}

fn decode(target: &[f64], seeds: &Seeds, deep: bool) -> Fallible<Vec<Scored>> {
    let z = seeds.coordinate();
    let n = z.len();
    let scale = norm(target);
    if scale == 0. {
        return Ok(Vec::new());
    }
    let (mut paths, _, _) = latent::branches(target, seeds, false, false, deep)?;
    if !paths.iter().any(|p| p.is_empty()) {
        paths.push(Vec::new());
    }
    let score = |path: &[Link]| -> Option<Scored> {
        let value = evaluate(z, path, None, false)?;
        let center = mean(&value);
        let v: Vec<f64> = value.iter().map(|t| t - center).collect();
        let size = dot(&v, &v);
        if !(size > 1e-18 * dot(&value, &value) && size.is_finite()) {
            return None;
        }
        let gain = dot(target, &v) / size;
        let rest: Vec<f64> = target.iter().zip(&v).map(|(t, s)| t - gain * s).collect();
        let loss = norm(&rest) / scale;
        Some((loss * (1. + 0.1 * f64::from(u8::from(path.len() > 1))), path.to_vec(), gain))
    };
    let mut scores: Vec<Scored> = paths.iter().filter_map(|path| score(path)).collect();
    if deep && !scores.is_empty() {
        let best = scores.iter().min_by(|a, b| cmp_scored(a, b)).expect("not empty").1.clone();
        if best.len() > 1 {
            let unit: Vec<f64> = target.iter().map(|t| t / scale).collect();
            let (_, short) = latent::align(z, &unit, &constant_row(n), &best[..best.len() - 1], 12)?;
            scores.extend(score(&short));
        }
    }
    scores.sort_by(cmp_scored);
    Ok(scores)
}

fn grow(tree: &Tree, parts: &Mat, support: &Support) -> Fallible<Vec<Tree>> {
    let (axes, mix) = (&support.axes, &support.mix);
    let mut beam: Vec<(f64, Vec<Branch>, Vec<f64>)> = vec![(0., Vec::new(), tree.weights.clone())];
    for (i, axis) in axes.iter().enumerate() {
        let seeds = support.seeds(i);
        let mut choices = decode(parts.row(i), seeds, false)?;
        if choices.first().is_some_and(|c| 0.0002 < c.0 && c.0 < 0.25) {
            choices = decode(parts.row(i), seeds, true)?;
        }
        let mut extended = Vec::new();
        for (err, path, scale) in choices.iter().take(4) {
            let mut path = latent::adapt(*axis, path);
            if mix[i] != 0. {
                path[0].a = mix[i];
            }
            for (previous, branches, w) in &beam {
                let mut weight = w.clone();
                weight[i] *= scale;
                if w.len() > axes.len() {
                    *weight.last_mut().expect("not empty") *= scale;
                }
                let mut branches = branches.clone();
                branches.push(Branch::Path(path.clone()));
                extended.push((previous + err, branches, weight));
            }
        }
        sort_by_key(&mut extended, |a| a.0);
        extended.truncate(4);
        beam = extended;
    }
    Ok(beam.into_iter().map(|(_, branches, weights)| Tree { branches, weights, link: tree.link.clone() }).collect())
}

fn fold_starts(p: &[f64], links: &[Scored]) -> Vec<(f64, Path)> {
    let mut seen: Vec<Vec<Op>> = Vec::new();
    let mut out = Vec::new();
    for (err, path, _) in links {
        let (last, inner) = path.split_last().expect("deep paths are not empty");
        let kind: Vec<Op> = inner.iter().map(|l| l.op).collect();
        if !matches!(last.op, Op::Sin | Op::Cos) || last.a == 0. || seen.contains(&kind) {
            continue;
        }
        let Some(h) = evaluate(p, inner, None, false) else { continue };
        let phase = if last.op == Op::Sin { PI / 2. } else { 0. };
        let nearest = ((last.a * median(&h) + last.b - phase) / PI).round_ties_even();
        let knot = (phase + nearest * PI - last.b) / last.a;
        if min(&h) < knot && knot < max(&h) && ptp(&h) < 4. * knot.abs() {
            seen.push(kind);
            let mut start = inner.to_vec();
            start.push(Link::new(Op::Sin, PI / (2. * knot), 0.));
            out.push((*err, start));
        }
    }
    out
}

fn solve_chart(chart: &Chart, support: &Support, cols: &Columns, y: &[f64], each: &mut dyn FnMut(f64, Tree, &Chart) -> Fallible<bool>) -> Fallible<bool> {
    let (axes, raw, blocks) = (&support.axes, &support.raw, &support.blocks);
    let n = y.len();
    let mixed = chart.weights.len() > axes.len();
    let all = terms(&chart.signals, mixed);
    let mut p = vec![0.; n];
    for (t, &w) in chart.weights.iter().enumerate() {
        axpy(w, all.row(t), &mut p);
    }
    if !p.iter().all(|v| v.is_finite()) || std(&p) < 1e-8 {
        return Ok(false);
    }
    let coeff: Vec<Branch> =
        blocks.iter().enumerate().map(|(i, b)| Branch::Coef(b.matvec(chart.signals.row(i)).iter().map(|v| v / n as f64).collect())).collect();
    let seeds = latent::seeds(&p);
    let mut links: Vec<(f64, Path)> = decode(y, &seeds, false)?.into_iter().map(|(err, link, _)| (err, link)).collect();
    if links.first().is_some_and(|l| max2(0.002, 2. * chart.defect) < l.0 && l.0 < 0.35) {
        let deeper: Vec<Scored> = decode(y, &seeds, true)?.into_iter().filter(|t| t.1.len() > 1).collect();
        links.truncate(2);
        links.extend(fold_starts(&p, &deeper));
        links.extend(deeper.into_iter().take(5).map(|(err, link, _)| (err, link)));
    }
    let mut flexible: Vec<(f64, Tree, Mat)> = Vec::new();
    let mut best = f64::INFINITY;
    for (k, (err, _)) in links.iter().enumerate() {
        if k == 0 || *err < best {
            best = *err;
        }
    }
    let bases = Inputs::Bases(blocks);
    for (err, link) in &links {
        if *err > 0.24 || *err > max2(best * 2. + 0.02, links[0].0) {
            continue;
        }
        let tree = Tree { branches: coeff.clone(), weights: chart.weights.clone(), link: link.clone() };
        if let Some(fit) = refit(&tree, cols, &bases, y, if link.len() == 1 { 23 } else { 16 })?
            && fit.0 < 0.01
        {
            let done = fit.0 < max2(1e-7, chart.defect * 0.025);
            flexible.push(fit);
            if done {
                break;
            }
        }
    }
    sort_by_key(&mut flexible, |t| t.0 * (1. + 0.02 * t.1.link.len() as f64));
    let rows: Vec<&[f64]> = raw.row_iter().collect();
    let values = Inputs::Values(&rows);
    let floor = flexible.first().map_or(0., |f| f.0);
    for (loss, tree, parts) in flexible.iter().take(2) {
        if *loss > max2(0.0001, floor * 2.) {
            break;
        }
        for candidate in grow(tree, parts, support)? {
            let Some(mut fit) = refit(&candidate, cols, &values, y, 18)? else { continue };
            if fit.0 > 0.02 {
                continue;
            }
            if fit.0 > 2e-14 {
                match refit(&fit.1, cols, &values, y, 24)? {
                    Some(again) => fit = again,
                    None => continue,
                }
            }
            if each(fit.0, fit.1, chart)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn candidates(keys: &[Axis], z: &Mat, cols: &Columns, y: &[f64], each: &mut dyn FnMut(f64, Tree, &Chart) -> Fallible<bool>) -> Fallible<bool> {
    let n = y.len();
    let basis = latent::bases(z, 9.min(3.max((n - 6) / 5)));
    let banks: Vec<OnceLock<Seeds>> = keys.iter().map(|_| OnceLock::new()).collect();
    let marginal: Vec<f64> = basis.iter().map(|b| norm(&b.matvec(y)) / n as f64).collect();
    for i in argsort_desc(&marginal).into_iter().take(2) {
        if marginal[i] < 0.994 {
            break;
        }
        let seeds = banks[i].get_or_init(|| latent::seeds(z.row(i)));
        for (loss, path, _) in decode(y, seeds, true)?.into_iter().take(3) {
            if loss > 0.06 {
                break;
            }
            let (branch, link) = match path.split_last() {
                Some((last, inner)) => {
                    let center = mean(&evaluate(z.row(i), inner, None, false).expect("unverified evaluation always returns"));
                    (inner.to_vec(), vec![Link::new(last.op, last.a, last.b + last.a * center)])
                }
                None => (Vec::new(), Vec::new()),
            };
            let tree = Tree { branches: vec![Branch::Path(latent::adapt(keys[i], &branch))], weights: vec![1.], link };
            let row = [z.row(i)];
            if let Some((error, tree, parts)) = refit(&tree, cols, &Inputs::Values(&row), y, if loss < 0.001 { 90 } else { 24 })?
                && error < 1e-8
            {
                let chart = Chart { single: true, axes: vec![i], signals: parts, weights: tree.weights.clone(), defect: loss };
                if each(error, tree, &chart)? {
                    return Ok(true);
                }
            }
        }
    }
    if keys.iter().filter(|k| k.is_single()).count() < 2 {
        return Ok(false);
    }
    let h = cone(y);
    let mut seen: Vec<Vec<usize>> = Vec::new();
    supports(keys, z, &basis, y, &h, &mut |support| {
        let mut key = support.to_vec();
        key.sort_unstable();
        key.dedup();
        if seen.contains(&key) || support.len() * 3 > n / 2 {
            return Ok(false);
        }
        seen.push(key);
        let axes: Vec<Axis> = support.iter().map(|&i| keys[i]).collect();
        let mut used: Vec<usize> = axes.iter().flat_map(|a| [a.inputs().0, a.inputs().1]).collect();
        used.sort_unstable();
        used.dedup();
        if used.len() < 2 {
            return Ok(false);
        }
        let raw = z.select_rows(support);
        let moved = angles(&axes, cols, &raw, y)?;
        let width = basis[0].rows().min(n / (2 * support.len()));
        let shared = moved.is_none().then_some((&banks[..], support));
        let (current, mix, blocks): (Mat, Vec<f64>, Vec<Mat>) = match moved {
            Some((current, mix)) => {
                let blocks = latent::bases(&current, width);
                (current, mix, blocks)
            }
            None => (raw.clone(), vec![0.; axes.len()], support.iter().map(|&i| basis[i].slice_rows(0, width)).collect()),
        };
        let seeds = axes.iter().map(|_| OnceLock::new()).collect();
        let study = Support { axes, raw, current, mix, blocks, seeds, shared };
        charts(support, &study.current, &study.blocks, y, &h, &mut |chart| {
            let weakest = chart.signals.row_iter().map(std).fold(f64::INFINITY, |m, s| if m.is_nan() || s.is_nan() { f64::NAN } else { m.min(s) });
            if chart.defect > 0.2 || weakest < 1e-5 {
                return Ok(false);
            }
            solve_chart(&chart, &study, cols, y, each)
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn compose(
    tree: &Tree,
    chart: &Chart,
    axes: &[Axis],
    cols: &Columns,
    y: &[f64],
    rows: &[usize],
    test: &[usize],
    symbols: &[Expr],
    sd: f64,
) -> Fallible<Option<(Expr, f64)>> {
    let n = y.len();
    let m = axes.len();
    let (mut inputs, mut signals) = (Vec::new(), Vec::new());
    for (axis, branch) in axes.iter().zip(&tree.branches) {
        let Branch::Path(path) = branch else { return Ok(None) };
        let raw = axis.values(cols);
        let Some(v) = evaluate(&raw, path, Some(cols), true) else { return Ok(None) };
        if !v.iter().all(|t| t.is_finite()) {
            return Ok(None);
        }
        inputs.push(raw);
        signals.push(v);
    }
    let mu: Vec<f64> = signals.iter().map(|v| sequential_sum(&rows.iter().map(|&r| v[r]).collect::<Vec<_>>()) / rows.len() as f64).collect();
    let mixed = tree.weights.len() > m;
    let mut p = vec![0.; n];
    for i in 0..n {
        let centered: Vec<f64> = (0..m).map(|c| signals[c][i] - mu[c]).collect();
        let mut value = 0.;
        for c in 0..m {
            value += centered[c] * tree.weights[c];
        }
        if mixed {
            value += centered[0] * centered[1] * tree.weights[2];
        }
        p[i] = value;
    }
    let Some(h) = evaluate(&p, &tree.link, None, true) else { return Ok(None) };
    if !h.iter().all(|t| t.is_finite()) {
        return Ok(None);
    }
    let design = Mat::from_fn(rows.len(), 2, |i, c| if c == 0 { h[rows[i]] } else { 1. });
    let target: Vec<f64> = rows.iter().map(|&r| y[r]).collect();
    let fit = lstsq(&design, &target, Some(1e-13))?.x;
    let (a, b) = (fit[0], fit[1]);
    let signed: Vec<f64> = h.iter().map(|t| a * t + b).collect();
    let tolerance: f64 = if chart.single || rows.len() < 36 { 1e-7 } else { 0.008 };
    let held: Vec<f64> = test.iter().map(|&r| ((signed[r] - y[r]) / sd).powi(2)).collect();
    if !lt(mean(&held), tolerance * tolerance) {
        return Ok(None);
    }
    let terms: Vec<Expr> = (0..m)
        .map(|c| {
            let Branch::Path(path) = &tree.branches[c] else { unreachable!("checked above") };
            symbolic(axes[c].expr(symbols), path, symbols, cols, &inputs[c])
        })
        .collect();
    let mut weights = tree.weights[..m].to_vec();
    let mut shift = -dot(&mu, &weights);
    let mut interaction = if mixed { tree.weights[tree.weights.len() - 1] } else { 0. };
    if mixed {
        for c in 0..m {
            weights[c] -= interaction * mu[m - 1 - c];
        }
        shift += interaction * mu.iter().product::<f64>();
    }
    let mut path = tree.link.clone();
    if let Some(first) = path.first_mut() {
        let (scale, offset) = (first.a, first.b);
        weights.iter_mut().for_each(|w| *w *= scale);
        interaction *= scale;
        shift = scale * shift + offset;
        (first.a, first.b) = (1., 0.);
    }
    let gauge = weights.iter().product::<f64>() / interaction;
    let (coords, mut index): (Vec<Expr>, Expr) = if mixed && interaction.abs() > 1e-10 && gauge.abs() < 1e4 {
        shift -= gauge;
        let coords: Vec<Expr> = (0..m).map(|c| &terms[c] + constant(weights[m - 1 - c] / interaction)).collect();
        let index = constant(interaction) * &coords[0] * &coords[1];
        (coords, index)
    } else {
        let mut coords: Vec<Expr> = (0..m).map(|c| constant(weights[c]) * &terms[c]).collect();
        if mixed {
            coords.push(constant(interaction) * &terms[0] * &terms[1]);
        }
        let index = Expr::sum(coords.iter().cloned());
        (coords, index)
    };
    if shift.abs() > 1e-11 {
        index = index + constant(shift);
    }
    let mut formula = constant(a) * symbolic(index.clone(), &path, symbols, cols, &p);
    if b.abs() > 1e-11 * sd {
        formula = formula + constant(b);
    }
    if formula.is_constant() || formula.has_special() {
        return Ok(None);
    }
    let pred = cols.eval(&formula);
    let index_values = cols.eval(&index);
    let finite = |v: &[f64]| v.iter().all(|t| t.is_finite());
    if index.has_special() || coords.iter().any(Expr::has_special) || !finite(&pred) || !finite(&index_values) || !coords.iter().all(|c| finite(&cols.eval(c)))
    {
        return Ok(None);
    }
    let gap: Vec<f64> = pred.iter().zip(&signed).map(|(u, v)| u - v).collect();
    if !lt(max_abs(&gap), 1e-8 * sd) {
        return Ok(None);
    }
    let errors: Vec<f64> = pred.iter().zip(y).map(|(u, v)| ((u - v) / sd).powi(2)).collect();
    Ok(Some((formula, mean(&errors).sqrt())))
}

fn search(x: &Mat, y: &[f64]) -> Fallible<Vec<Expr>> {
    let (n, d) = x.shape();
    if n < 24 || d == 0 {
        return Ok(Vec::new());
    }
    let order = Generator::new(815).permutation(n);
    let split = 288.min(n - 5.max(n / 5));
    let (rows, test) = order.split_at(split);
    let train = x.select_rows(rows);
    let response: Vec<f64> = rows.iter().map(|&r| y[r]).collect();
    let sd = std(&response);
    if !sd.is_finite() || sd <= 1e-13 * max_abs(&response) {
        return Ok(Vec::new());
    }
    let center = mean(&response);
    let target: Vec<f64> = response.iter().map(|v| (v - center) / sd).collect();
    let mut distinct = response.clone();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    if distinct.len() < 6 {
        return Ok(Vec::new());
    }
    let cols = Columns::new(&train);
    let mut active: Vec<usize> = Vec::new();
    for j in (0..d).filter(|&j| ptp(cols.col(j)) > 0.) {
        if !active.iter().any(|&i| cols.col(i) == cols.col(j)) {
            active.push(j);
        }
    }
    let all = latent::axes(&active);
    if all.is_empty() {
        return Ok(Vec::new());
    }
    let raw: Vec<Vec<f64>> = all.iter().map(|k| k.values(&cols)).collect();
    let mut valid: Vec<usize> = (0..all.len())
        .filter(|&t| {
            let span = ptp(&raw[t]);
            span.is_finite() && span > 1e-11 * max_abs(&raw[t])
        })
        .collect();
    if valid.is_empty() {
        return Ok(Vec::new());
    }
    if valid.len() > 84 {
        let squared: Vec<f64> = target.iter().map(|v| v * v).collect();
        let score: Vec<f64> = valid
            .iter()
            .map(|&t| {
                if all[t].is_single() {
                    return f64::INFINITY;
                }
                let q = latent::basis(&raw[t], 3);
                norm(&q.matvec(&target)) + 0.3 * norm(&q.matvec(&squared))
            })
            .collect();
        valid = argsort_desc(&score).into_iter().take(84).map(|k| valid[k]).collect();
    }
    let z = Mat::from_rows(&valid.iter().map(|&t| &raw[t][..]).collect::<Vec<_>>());
    let keys: Vec<Axis> = valid.iter().map(|&t| all[t]).collect();
    let symbols = Expr::inputs(d);
    let full = Columns::new(x);
    let mut results: Vec<(Expr, f64)> = Vec::new();
    let mut exact = None;
    candidates(&keys, &z, &cols, &target, &mut |loss, tree, chart| {
        if loss > 0.005 || results.first().is_some_and(|(_, err)| loss > *err) {
            return Ok(false);
        }
        let axes: Vec<Axis> = chart.axes.iter().map(|&i| keys[i]).collect();
        if let Some((formula, error)) = compose(&tree, chart, &axes, &full, y, rows, test, &symbols, sd)? {
            if error < 1e-9 {
                exact = Some(formula);
                return Ok(true);
            }
            results.push((formula, error));
            sort_by_key(&mut results, |t| t.1);
        }
        Ok(false)
    })?;
    if let Some(formula) = exact {
        return Ok(vec![formula]);
    }
    results.truncate(5);
    Ok(results.into_iter().map(|(formula, _)| formula).collect())
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    search(x, y).unwrap_or_default()
}
