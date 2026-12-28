use std::cmp::Ordering;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{argmin, axpy, dot, lstsq, max_abs, mean, ptp, qr, solve, std, svd};
use eqfind_core::{Columns, Expr, Fun, Mat, Node, Num};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use crate::support::{
    Abort, Fallible, argmin_by, argsort, argsort_desc, cmp_f64, floored_mod, least_squares, max, max2, min, min_abs, min2, norm, reject, smallest_singular,
    sort_by_key,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Combine {
    Mul,
    Add,
    Sub,
    Div,
    Hypot,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Axis {
    Single(usize),
    Pair(usize, usize, Combine),
}

impl Axis {
    pub(crate) fn is_single(self) -> bool {
        matches!(self, Axis::Single(_))
    }

    pub(crate) fn inputs(self) -> (usize, usize) {
        match self {
            Axis::Single(i) => (i, i),
            Axis::Pair(i, j, _) => (i, j),
        }
    }

    pub(crate) fn free(self) -> Option<(usize, Combine)> {
        match self {
            Axis::Pair(_, j, op @ (Combine::Add | Combine::Sub | Combine::Hypot)) => Some((j, op)),
            _ => None,
        }
    }

    fn linear(self) -> bool {
        matches!(self, Axis::Single(_) | Axis::Pair(_, _, Combine::Add | Combine::Sub))
    }

    pub(crate) fn values(self, cols: &Columns) -> Vec<f64> {
        match self {
            Axis::Single(i) => cols.col(i).to_vec(),
            Axis::Pair(i, j, op) => {
                let pairs = cols.col(i).iter().zip(cols.col(j));
                match op {
                    Combine::Mul => pairs.map(|(u, v)| u * v).collect(),
                    Combine::Div => pairs.map(|(u, v)| u / v).collect(),
                    Combine::Hypot => pairs.map(|(u, v)| u * u + v * v).collect(),
                    Combine::Add => pairs.map(|(u, v)| u + v).collect(),
                    Combine::Sub => pairs.map(|(u, v)| u - v).collect(),
                }
            }
        }
    }

    pub(crate) fn expr(self, symbols: &[Expr]) -> Expr {
        match self {
            Axis::Single(i) => symbols[i].clone(),
            Axis::Pair(i, j, op) => {
                let (u, v) = (&symbols[i], &symbols[j]);
                match op {
                    Combine::Mul => u * v,
                    Combine::Div => u / v,
                    Combine::Hypot => u * u + v * v,
                    Combine::Add => u + v,
                    Combine::Sub => u - v,
                }
            }
        }
    }
}

pub(crate) fn axes(indices: &[usize]) -> Vec<Axis> {
    let mut out: Vec<Axis> = indices.iter().map(|&i| Axis::Single(i)).collect();
    out.extend(indices.iter().map(|&i| Axis::Pair(i, i, Combine::Mul)));
    for (a, &i) in indices.iter().enumerate() {
        for &j in &indices[a + 1..] {
            for op in [Combine::Mul, Combine::Add, Combine::Sub, Combine::Div, Combine::Hypot] {
                out.push(Axis::Pair(i, j, op));
            }
            out.push(Axis::Pair(j, i, Combine::Div));
        }
    }
    out
}

fn project(v: &mut [f64], qt: &Mat) {
    match qt.rows() {
        1 => {
            let row = qt.row(0);
            let along = dot(row, v);
            v.iter_mut().zip(row).for_each(|(x, a)| *x -= along * a);
            return;
        }
        2 => {
            let (first, second) = (qt.row(0), qt.row(1));
            let along = [dot(first, v), dot(second, v)];
            v.iter_mut().zip(first).zip(second).for_each(|((x, a), b)| *x -= along[0] * a + along[1] * b);
            return;
        }
        _ => {}
    }
    let mut back = vec![0.; v.len()];
    for row in qt.row_iter() {
        axpy(dot(row, v), row, &mut back);
    }
    for (x, b) in v.iter_mut().zip(&back) {
        *x -= b;
    }
}

fn project_rows(m: &mut Mat, qt: &Mat) {
    for i in 0..m.rows() {
        project(m.row_mut(i), qt);
    }
}

fn affine(x: &Mat) -> Fallible<Mat> {
    let (n, d) = x.shape();
    let mut a = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
    for j in 0..=d {
        let scale = max_abs(&a.col(j));
        if scale > 0. {
            for i in 0..n {
                a[(i, j)] /= scale;
            }
        }
    }
    let f = svd(&a)?;
    let keep: Vec<usize> = (0..f.s.len()).filter(|&k| f.s[k] > f.s[0] * 1e-11).collect();
    Ok(Mat::from_fn(keep.len(), n, |r, i| f.u[(i, keep[r])]))
}

pub(crate) fn constant_row(n: usize) -> Mat {
    Mat::filled(1, n, 1. / (n as f64).sqrt())
}

pub(crate) fn basis(z: &[f64], k: usize) -> Mat {
    let n = z.len();
    let peak = max_abs(z);
    let mut t: Vec<f64> = z.iter().map(|v| v / peak).collect();
    let center = mean(&t);
    t.iter_mut().for_each(|v| *v -= center);
    let mut powers = Mat::zeros(n, k + 1);
    for i in 0..n {
        powers[(i, 0)] = 1.;
        for j in 1..=k {
            powers[(i, j)] = if j == 1 { t[i] } else { powers[(i, j - 1)] * t[i] };
        }
    }
    let (q, r) = qr(&powers);
    let root = (n as f64).sqrt();
    Mat::from_fn(k, n, |j, i| {
        let live = if r[(j + 1, j + 1)].abs() > 1e-9 { 1. } else { 0. };
        q[(i, j + 1)] * live * root
    })
}

pub(crate) fn bases(z: &Mat, k: usize) -> Vec<Mat> {
    z.row_iter().map(|row| basis(row, k)).collect()
}

pub(crate) fn tensor(f: &Mat, g: &Mat, width: usize) -> Mat {
    let n = f.cols();
    let mut out = Mat::zeros(2 * width + width * width, n);
    for a in 0..width {
        out.row_mut(a).copy_from_slice(f.row(a));
        out.row_mut(width + a).copy_from_slice(g.row(a));
    }
    for a in 0..width {
        for b in 0..width {
            let row = out.row_mut(2 * width + a * width + b);
            for ((o, x), y) in row.iter_mut().zip(f.row(a)).zip(g.row(b)) {
                *o = x * y;
            }
        }
    }
    out
}

fn tensor_off(f: &Mat, g: &Mat, pf: &Mat, pg: &Mat, width: usize, qt: &Mat) -> Mat {
    let n = f.cols();
    let mut out = Mat::zeros(2 * width + width * width, n);
    for a in 0..width {
        out.row_mut(a).copy_from_slice(pf.row(a));
        out.row_mut(width + a).copy_from_slice(pg.row(a));
    }
    for a in 0..width {
        for b in 0..width {
            let row = out.row_mut(2 * width + a * width + b);
            for ((o, x), y) in row.iter_mut().zip(f.row(a)).zip(g.row(b)) {
                *o = x * y;
            }
            project(row, qt);
        }
    }
    out
}

pub(crate) fn regress(mut design: Mat, qt: &Mat, y: &[f64]) -> Fallible<(f64, Vec<f64>)> {
    project_rows(&mut design, qt);
    ridge(&design, y)
}

fn ridge(design: &Mat, y: &[f64]) -> Fallible<(f64, Vec<f64>)> {
    let k = design.rows();
    let mut gram = Mat::zeros(k, k);
    for i in 0..k {
        for j in i..k {
            let v = dot(design.row(i), design.row(j));
            gram[(i, j)] = v;
            gram[(j, i)] = v;
        }
        gram[(i, i)] += 1e-7 * y.len() as f64;
    }
    let w = solve(&gram, &design.matvec(y))?;
    let fitted = design.tmatvec(&w);
    let residual: Vec<f64> = y.iter().zip(&fitted).map(|(a, b)| a - b).collect();
    Ok((norm(&residual), w))
}

fn stack(rows: &[&[f64]]) -> Mat {
    Mat::from_rows(rows)
}

fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

fn combine(m: &Mat, w: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; m.cols()];
    for (j, &c) in w.iter().enumerate() {
        axpy(c, m.row(j), &mut out);
    }
    out
}

pub(crate) fn pairs(z: &Mat, qt: &Mat, y: &[f64]) -> Fallible<Vec<(usize, usize)>> {
    let n = y.len();
    let h: Vec<Mat> = (0..z.rows()).into_par_iter().with_min_len(8).map(|i| basis(z.row(i), 3)).collect();
    let size = h.len();
    let marginal: Vec<f64> = h
        .iter()
        .map(|b| {
            let v = norm(&b.matvec(y));
            v * v / n as f64
        })
        .collect();
    let weighted: Vec<Mat> = h
        .iter()
        .map(|b| {
            let mut w = b.clone();
            for r in 0..3 {
                w.row_mut(r).iter_mut().zip(y).for_each(|(v, t)| *v *= t);
            }
            w
        })
        .collect();
    let energy: Vec<Vec<f64>> = h.iter().map(|b| (0..n).map(|i| (0..3).map(|r| b[(r, i)] * b[(r, i)]).sum()).collect()).collect();
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut score = Vec::new();
    for i in 0..size {
        for j in i + 1..size {
            let mut mixed = 0.;
            for a in 0..3 {
                for b in 0..3 {
                    let m = dot(weighted[i].row(a), h[j].row(b));
                    mixed += m * m;
                }
            }
            let floor = dot(&energy[i], &energy[j]);
            left.push(i);
            right.push(j);
            score.push(mixed / if floor.is_nan() { floor } else { floor.max(1e-12) } * 9.);
        }
    }
    let order = argsort_desc(&marginal);
    let strong = &order[..order.len().min(4)];
    let mut chosen: Vec<bool> = left.iter().zip(&right).map(|(i, j)| strong.contains(i) || strong.contains(j)).collect();
    for &t in argsort_desc(&score).iter().take(72) {
        chosen[t] = true;
    }
    let kept: Vec<(usize, usize)> = (0..chosen.len()).filter(|&t| chosen[t]).map(|t| (left[t], right[t])).collect();
    let off: Vec<Mat> = h
        .par_iter()
        .with_min_len(8)
        .map(|b| {
            let mut p = b.clone();
            project_rows(&mut p, qt);
            p
        })
        .collect();
    let losses: Vec<f64> =
        kept.par_iter().with_min_len(8).map(|&(i, j)| Ok(ridge(&tensor_off(&h[i], &h[j], &off[i], &off[j], 3, qt), y)?.0)).collect::<Fallible<_>>()?;
    Ok(argsort(&losses).into_iter().take(6).map(|t| kept[t]).collect())
}

pub(crate) type Split = (f64, Vec<f64>, Vec<f64>);

fn quotient(f: &Mat, g: &Mat, qt: &Mat, y: &[f64]) -> Fallible<Option<Split>> {
    let n = y.len();
    let (k, p) = (f.rows(), qt.rows());
    let width = (n as i64 - 5 - k as i64).div_euclid(p as i64 + 1);
    if width < 2 {
        return Ok(None);
    }
    let gw = (width as usize - 1).min(g.rows()) + 1;
    let ones = vec![1.; n];
    let gcol = |b: usize| if b == 0 { &ones[..] } else { g.row(b - 1) };
    let space = Mat::from_fn(n, p * gw + k, |i, c| if c < p * gw { qt[(c / gw, i)] * gcol(c % gw)[i] } else { f[(c - p * gw, i)] });
    let response = Mat::from_fn(n, gw, |i, b| y[i] * gcol(b)[i]);
    let (_, last) = smallest_singular(&reject(&space, &response, 1e-9)?)?;
    let mut denominator = vec![0.; n];
    for (b, &c) in last.iter().enumerate() {
        axpy(c, gcol(b), &mut denominator);
    }
    if min_abs(&denominator) < 1e-10 || std(&denominator) < 1e-6 {
        return Ok(None);
    }
    let fcol = |c: usize| if c == 0 { &ones[..] } else { f.row(c - 1) };
    let mut a = Mat::from_fn(k + 1, n, |c, i| fcol(c)[i] / denominator[i]);
    project_rows(&mut a, qt);
    let c = least_squares(&a.row_iter().collect::<Vec<_>>(), y, Some(1e-10))?;
    let fitted = a.tmatvec(&c);
    let residual: Vec<f64> = y.iter().zip(&fitted).map(|(u, v)| u - v).collect();
    let mut numerator = vec![0.; n];
    for (j, &w) in c.iter().enumerate() {
        axpy(w, fcol(j), &mut numerator);
    }
    Ok(Some((norm(&residual), numerator, denominator)))
}

pub(crate) fn separate(f: &Mat, g: &Mat, mut left: Vec<f64>, mut right: Vec<f64>, qt: &Mat, y: &[f64]) -> Fallible<Split> {
    let n = y.len();
    let trio = |l: &[f64], r: &[f64]| stack(&[l, r, &product(l, r)]);
    let update = |basis: &Mat, other: &[f64], weight: &[f64]| -> Fallible<Vec<f64>> {
        let design = Mat::from_fn(basis.rows() + 1, n, |r, i| if r == 0 { other[i] } else { weight[i] * basis[(r - 1, i)] });
        let (_, coef) = regress(design, qt, y)?;
        let mut value = combine(basis, &coef[1..]);
        let scale = max2(norm(&value) / (n as f64).sqrt(), 1e-12);
        value.iter_mut().for_each(|v| *v /= scale);
        Ok(value)
    };
    for _ in 0..3 {
        let (loss, coef) = regress(trio(&left, &right), qt, y)?;
        if loss < 1e-6 {
            break;
        }
        let weight: Vec<f64> = right.iter().map(|r| coef[0] + coef[2] * r).collect();
        left = update(f, &right, &weight)?;
        let (_, coef) = regress(trio(&left, &right), qt, y)?;
        let weight: Vec<f64> = left.iter().map(|l| coef[1] + coef[2] * l).collect();
        right = update(g, &left, &weight)?;
    }
    let (loss, _) = regress(trio(&left, &right), qt, y)?;
    Ok((loss, left, right))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Product,
    Sum,
    Ratio,
}

struct Curve {
    error: f64,
    i: usize,
    j: usize,
    left: Vec<f64>,
    right: Vec<f64>,
    mode: Mode,
}

fn latents(z: &Mat, qt: &Mat, y: &[f64], axes: &[Axis]) -> Fallible<Vec<Curve>> {
    let n = y.len();
    let mut pairs = pairs(z, qt, y)?;
    let single = |input: usize| axes.iter().position(|a| *a == Axis::Single(input));
    for &(i, j) in &pairs.clone()[..pairs.len().min(3)] {
        for (a, b) in [(i, j), (j, i)] {
            let (u, v) = (axes[a].inputs(), axes[b].inputs());
            let inside = |t: usize| t == u.0 || t == u.1;
            let shared = inside(v.0) || inside(v.1);
            let extra: Vec<usize> = if v.0 == v.1 { vec![v.0] } else { vec![v.0, v.1] }.into_iter().filter(|&t| !inside(t)).collect();
            if shared
                && extra.len() == 1
                && let Some(partner) = single(extra[0])
                && !pairs.contains(&(a, partner))
                && !pairs.contains(&(partner, a))
            {
                pairs.push((a, partner));
            }
        }
    }
    if max_abs(y) > 0.38 {
        let singles: Vec<usize> = (0..axes.len()).filter(|&i| axes[i].is_single()).collect();
        for (a, &i) in singles.iter().enumerate() {
            for &j in &singles[a + 1..] {
                if !pairs.contains(&(i, j)) {
                    pairs.push((i, j));
                }
            }
        }
    }
    let k = 7.min(((n - qt.rows()) as f64).sqrt() as usize - 2);
    let mut used: Vec<usize> = pairs.iter().flat_map(|&(i, j)| [i, j]).collect();
    used.sort_unstable();
    used.dedup();
    let instruments: Vec<(Mat, Mat)> = used
        .par_iter()
        .map(|&i| {
            let raw = basis(z.row(i), k);
            let mut off = raw.clone();
            project_rows(&mut off, qt);
            (raw, off)
        })
        .collect();
    let instrument = |i: usize| &instruments[used.binary_search(&i).expect("collected above")];
    let study = |&(i, j): &(usize, usize)| -> Fallible<Vec<Curve>> {
        let mut curves = Vec::new();
        let ((f, pf), (g, pg)) = (instrument(i), instrument(j));
        let mut best: Option<Split> = None;
        let widths = if k > 5 { vec![5, k] } else { vec![k] };
        for width in widths {
            let (_, coef) = ridge(&tensor_off(f, g, pf, pg, width, qt), y)?;
            let mixed = Mat::from_vec(width, width, coef[2 * width..].to_vec());
            let dec = svd(&mixed)?;
            if dec.s[0] > 1e-5 * norm(&coef) {
                let result = separate(f, g, combine(f, &dec.u.col(0)), combine(g, dec.vt.row(0)), qt, y)?;
                if best.as_ref().is_none_or(|b| result.0 < b.0) {
                    best = Some(result);
                }
            }
        }
        if let Some((error, left, right)) = best {
            curves.push(Curve { error, i, j, left, right, mode: Mode::Product });
        }
        let (error, coef) = ridge(&Mat::vstack(&[pf, pg]), y)?;
        curves.push(Curve { error, i, j, left: combine(f, &coef[..k]), right: combine(g, &coef[k..]), mode: Mode::Sum });
        for (a, b, num, den) in [(i, j, f, g), (j, i, g, f)] {
            if let Some((error, left, right)) = quotient(num, den, qt, y)? {
                curves.push(Curve { error, i: a, j: b, left, right, mode: Mode::Ratio });
            }
        }
        Ok(curves)
    };
    let studied: Vec<Vec<Curve>> = pairs.par_iter().map(study).collect::<Fallible<_>>()?;
    let mut curves: Vec<Curve> = studied.into_iter().flatten().collect();
    sort_by_key(&mut curves, |c| c.error);
    Ok(curves)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Op {
    Sin,
    Cos,
    Exp,
    Tanh,
    Atan,
    Log,
    Sqrt,
    Inv,
    Square,
    Cube,
    Mix,
    Mix2,
}

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::Sin => "sin",
            Op::Cos => "cos",
            Op::Exp => "exp",
            Op::Tanh => "tanh",
            Op::Atan => "atan",
            Op::Log => "log",
            Op::Sqrt => "sqrt",
            Op::Inv => "inv",
            Op::Square => "square",
            Op::Cube => "cube",
            Op::Mix => "mix",
            Op::Mix2 => "mix2",
        }
    }

    fn has_slope(self) -> bool {
        matches!(self, Op::Sin | Op::Cos | Op::Exp | Op::Tanh | Op::Atan | Op::Mix | Op::Mix2)
    }

    fn has_shift(self) -> bool {
        !matches!(self, Op::Exp | Op::Mix | Op::Mix2)
    }

    fn is_mix(self) -> bool {
        matches!(self, Op::Mix | Op::Mix2)
    }

    #[inline]
    fn apply(self, t: f64) -> f64 {
        match self {
            Op::Sin => t.sin(),
            Op::Cos => t.cos(),
            Op::Exp => t.exp(),
            Op::Tanh => t.tanh(),
            Op::Atan => t.atan(),
            Op::Log => t.ln(),
            Op::Sqrt => t.sqrt(),
            Op::Inv => 1. / t,
            Op::Square => t * t,
            Op::Cube => t.powf(3.),
            Op::Mix | Op::Mix2 => t,
        }
    }

    #[inline]
    fn derivative(self, t: f64, h: f64) -> f64 {
        match self {
            Op::Sin => t.cos(),
            Op::Cos => -t.sin(),
            Op::Exp => h,
            Op::Tanh => 1. - h * h,
            Op::Atan => 1. / (1. + t * t),
            Op::Log => 1. / t,
            Op::Sqrt => 0.5 / h,
            Op::Inv => -h * h,
            Op::Square => 2. * t,
            Op::Cube => 3. * t * t,
            Op::Mix | Op::Mix2 => 1.,
        }
    }

    fn build(self, t: Expr) -> Expr {
        match self {
            Op::Sin => t.sin(),
            Op::Cos => t.cos(),
            Op::Exp => t.exp(),
            Op::Tanh => t.tanh(),
            Op::Atan => t.atan(),
            Op::Log => t.log(),
            Op::Sqrt => t.sqrt(),
            Op::Inv => t.recip(),
            Op::Square => &t * &t,
            Op::Cube => t.powi(3),
            Op::Mix | Op::Mix2 => t,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Link {
    pub(crate) op: Op,
    pub(crate) a: f64,
    pub(crate) b: f64,
}

impl Link {
    pub(crate) fn new(op: Op, a: f64, b: f64) -> Link {
        Link { op, a, b }
    }
}

pub(crate) type Path = Vec<Link>;

pub(crate) fn cmp_paths(p: &[Link], q: &[Link]) -> Ordering {
    for (a, b) in p.iter().zip(q) {
        let order = a.op.name().cmp(b.op.name()).then(cmp_f64(a.a, b.a)).then(cmp_f64(a.b, b.b));
        if order != Ordering::Equal {
            return order;
        }
    }
    p.len().cmp(&q.len())
}

fn cmp_scored(a: &(f64, Path), b: &(f64, Path)) -> Ordering {
    cmp_f64(a.0, b.0).then_with(|| cmp_paths(&a.1, &b.1))
}

fn direction(op: Op, column: &[f64]) -> Vec<f64> {
    if op == Op::Mix2 { column.iter().map(|v| v * v).collect() } else { column.to_vec() }
}

pub(crate) fn evaluate(z: &[f64], path: &[Link], x: Option<&Columns>, verify: bool) -> Option<Vec<f64>> {
    let mut z = z.to_vec();
    for link in path {
        if link.op.is_mix() {
            let column = x.expect("a mixing link needs the inputs").col(link.b as usize);
            if link.op == Op::Mix2 {
                z.iter_mut().zip(column).for_each(|(v, c)| *v += link.a * (c * c));
            } else {
                z.iter_mut().zip(column).for_each(|(v, c)| *v += link.a * c);
            }
            continue;
        }
        for v in z.iter_mut() {
            *v = link.a * *v + link.b;
        }
        if verify && !z.iter().all(|v| v.is_finite()) {
            return None;
        }
        for v in z.iter_mut() {
            *v = link.op.apply(*v);
        }
    }
    Some(z)
}

pub(crate) fn evaluate_jac(z: &[f64], path: &[Link], x: Option<&Columns>) -> (Vec<f64>, Vec<Vec<f64>>) {
    chain(z, path, x, Vec::new())
}

pub(crate) fn chain(z: &[f64], path: &[Link], x: Option<&Columns>, mut jac: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = z.len();
    let mut z = z.to_vec();
    let mut d = vec![0.; n];
    for link in path {
        if link.op.is_mix() {
            let dir = direction(link.op, x.expect("a mixing link needs the inputs").col(link.b as usize));
            z.iter_mut().zip(&dir).for_each(|(v, c)| *v += link.a * c);
            jac.push(dir);
            continue;
        }
        let mut h = vec![0.; n];
        for i in 0..n {
            let t = link.a * z[i] + link.b;
            h[i] = link.op.apply(t);
            d[i] = link.op.derivative(t, h[i]);
        }
        for column in jac.iter_mut() {
            column.iter_mut().zip(&d).for_each(|(v, di)| *v *= link.a * di);
        }
        if link.op.has_slope() {
            jac.push(product(&d, &z));
        }
        if link.op != Op::Exp {
            jac.push(d.clone());
        }
        z = h;
    }
    (z, jac)
}

pub(crate) fn step(path: &[Link], delta: &mut impl Iterator<Item = f64>) -> Path {
    path.iter()
        .map(|l| {
            let a = if l.op.has_slope() { l.a + delta.next().unwrap_or(f64::NAN) } else { l.a };
            let b = if l.op.has_shift() { l.b + delta.next().unwrap_or(f64::NAN) } else { l.b };
            Link::new(l.op, a, b)
        })
        .collect()
}

pub(crate) struct Seeds {
    paths: Vec<Path>,
    bank: Mat,
    z: Vec<f64>,
    nuisance: [OnceLock<Fallible<Mat>>; 2],
    screens: [OnceLock<Screen>; 2],
    families: [OnceLock<Families>; 2],
    shallow: Mutex<Option<Arc<Shallow>>>,
}

impl Seeds {
    pub(crate) fn coordinate(&self) -> &[f64] {
        &self.z
    }

    fn nuisance(&self, trend: bool) -> Fallible<&Mat> {
        let space = self.nuisance[usize::from(trend)].get_or_init(|| if trend { affine(&Mat::from_cols(&[&self.z])) } else { Ok(constant_row(self.z.len())) });
        space.as_ref().map_err(|e| *e)
    }

    fn screen(&self, trend: bool) -> &Screen {
        self.screens[usize::from(trend)].get_or_init(|| {
            let n = self.z.len();
            let peak = max_abs(&self.z);
            let design = if trend { Mat::from_fn(n, 2, |i, j| if j == 0 { 1. } else { self.z[i] / peak }) } else { Mat::filled(n, 1, 1.) };
            Screen::new(design, &self.bank, None)
        })
    }
}

struct Screen {
    design: Mat,
    qt: Mat,
    projected: Mat,
    scale: Vec<f64>,
    size: Vec<f64>,
}

impl Screen {
    fn new(design: Mat, bank: &Mat, weight: Option<&[f64]>) -> Screen {
        let qt = qr(&design).0.t();
        let mut projected = bank.clone();
        let (mut scale, mut size) = (Vec::with_capacity(bank.rows()), Vec::with_capacity(bank.rows()));
        for i in 0..bank.rows() {
            let row = projected.row_mut(i);
            if let Some(w) = weight {
                row.iter_mut().zip(w).for_each(|(v, wi)| *v *= wi);
            }
            size.push(norm(row));
            project(row, &qt);
            scale.push(norm(row));
        }
        Screen { design, qt, projected, scale, size }
    }
}

pub(crate) fn seeds(z: &[f64]) -> Seeds {
    let (lo, hi) = (min(z), max(z));
    let span = hi - lo;
    let mut rates = vec![0.5, 1., 1.5, 2., 3., PI];
    rates.extend([1., 2., 4., 6., 9., 13., 19.].iter().map(|r| r / span));
    let mut paths: Vec<Path> = vec![vec![], vec![Link::new(Op::Square, 1., 0.)], vec![Link::new(Op::Cube, 1., 0.)]];
    let mut rows: Vec<Vec<f64>> = vec![z.to_vec(), z.iter().map(|v| v * v).collect(), z.iter().map(|v| v.powf(3.)).collect()];
    let mut add = |op: Op, a: f64, b: f64| {
        paths.push(vec![Link::new(op, a, b)]);
        rows.push(z.iter().map(|v| op.apply(a * v + b)).collect());
    };
    for op in [Op::Sin, Op::Cos] {
        rates.iter().for_each(|&r| add(op, r, 0.));
    }
    rates.iter().for_each(|&r| add(Op::Exp, r, 0.));
    rates.iter().for_each(|&r| add(Op::Exp, -r, 0.));
    rates.iter().for_each(|&r| add(Op::Tanh, r, 0.));
    rates.iter().step_by(2).for_each(|&r| add(Op::Atan, r, 0.));
    let offsets = [1e-3, 0.04, 0.1, 0.24, 0.45, 1., 3.].map(|o| span * o);
    for (sign, edge) in [(1., -lo), (-1., hi)] {
        for op in [Op::Log, Op::Sqrt, Op::Inv] {
            for b in [0., 1., -1.].into_iter().chain(offsets.iter().map(|o| edge + o)) {
                add(op, sign, b);
            }
        }
    }
    let valid: Vec<usize> = (0..rows.len()).filter(|&i| max_abs(&rows[i]) < 1e100).collect();
    Seeds {
        paths: valid.iter().map(|&i| paths[i].clone()).collect(),
        bank: Mat::from_rows(&valid.iter().map(|&i| &rows[i][..]).collect::<Vec<_>>()),
        z: z.to_vec(),
        nuisance: Default::default(),
        screens: Default::default(),
        families: Default::default(),
        shallow: Mutex::new(None),
    }
}

struct Outer {
    row: usize,
    slope: f64,
    intercept: Vec<f64>,
    open: bool,
}

fn outer_links(target: &[f64], seeds: &Seeds, screen: &Screen, weight: Option<&[f64]>) -> Fallible<Vec<Outer>> {
    let bank = &seeds.bank;
    let (count, n) = bank.shape();
    let mut r = target.to_vec();
    project(&mut r, &screen.qt);
    let along = screen.projected.matvec(&r);
    let score: Vec<f64> = (0..count).map(|i| if screen.scale[i] > 1e-10 * screen.size[i] { along[i].abs() / screen.scale[i] } else { -1. }).collect();
    let mut chosen = Vec::new();
    if count == 0 || !score.iter().all(|s| s.is_finite()) {
        return Ok(chosen);
    }
    let design: Vec<Vec<f64>> = screen.design.columns();
    let design: Vec<&[f64]> = design.iter().map(Vec::as_slice).collect();
    let mut seen: Vec<Option<Op>> = Vec::new();
    let mut rest = vec![0.; n];
    for i in argsort_desc(&score) {
        let path = &seeds.paths[i];
        if score[i] < 0. || chosen.len() >= if weight.is_some() { 4 } else { 8 } {
            break;
        }
        let kind = path.first().map(|l| l.op);
        if seen.contains(&kind) {
            continue;
        }
        seen.push(kind);
        let slope = along[i] / (screen.scale[i] * screen.scale[i]);
        match weight {
            Some(w) => (0..n).for_each(|t| rest[t] = target[t] - w[t] * bank[(i, t)] * slope),
            None => (0..n).for_each(|t| rest[t] = target[t] - bank[(i, t)] * slope),
        }
        let intercept = least_squares(&design, &rest, None)?;
        chosen.push(Outer { row: i, slope, intercept, open: !path.is_empty() && seen.len() <= 3 });
    }
    Ok(chosen)
}

fn children(target: &[f64], seeds: &Seeds, screen: &Screen, outer: &[Outer]) -> Fallible<Vec<Path>> {
    let (z, bank) = (&seeds.z[..], &seeds.bank);
    let n = z.len();
    let mut deeper = Vec::new();
    for link in outer.iter().filter(|o| o.open) {
        let (i, slope) = (link.row, link.slope);
        let Link { op, a, b } = seeds.paths[i][0];
        let arg: Vec<f64> = z.iter().map(|v| a * v + b).collect();
        let d: Vec<f64> = (0..n).map(|t| slope * op.derivative(arg[t], bank[(i, t)])).collect();
        if !d.iter().all(|v| v.is_finite()) || !d.iter().any(|v| *v != 0.) {
            continue;
        }
        let child: Vec<f64> = (0..n)
            .map(|t| {
                let fitted: f64 = link.intercept.iter().enumerate().map(|(c, w)| screen.design[(t, c)] * w).sum();
                d[t] * arg[t] + target[t] - fitted - slope * bank[(i, t)]
            })
            .collect();
        let weighted = Screen::new(Mat::from_cols(&[&d]), bank, Some(&d));
        for inner in outer_links(&child, seeds, &weighted, Some(&d))? {
            let (mut u, mut v) = (inner.slope, inner.intercept[0]);
            if seeds.paths[inner.row].is_empty() || u.abs() < 1e-12 {
                continue;
            }
            if !op.has_slope() {
                (u, v) = (sign(u), v / u.abs());
            }
            if op == Op::Exp {
                v = 0.;
            }
            let mut path = seeds.paths[inner.row].clone();
            path.push(Link::new(op, u, v));
            deeper.push(path);
        }
    }
    Ok(deeper)
}

struct Shallow {
    target: Vec<f64>,
    trend: bool,
    outer: Vec<Outer>,
    aligned: Option<Aligned>,
}

struct Aligned {
    unit: Vec<f64>,
    direct: Vec<(f64, Path)>,
}

impl Seeds {
    fn shallow(&self, target: &[f64], trend: bool) -> Fallible<Arc<Shallow>> {
        let memo = |slot: &Mutex<Option<Arc<Shallow>>>| slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone();
        if let Some(hit) = memo(&self.shallow).filter(|m| m.trend == trend && m.target == target) {
            return Ok(hit);
        }
        let outer = outer_links(target, self, self.screen(trend), None)?;
        let qt = self.nuisance(trend)?;
        let mut r = target.to_vec();
        project(&mut r, qt);
        let scale = norm(&r);
        let aligned = if scale <= 1e-11 * norm(target) {
            None
        } else {
            r.iter_mut().for_each(|v| *v /= scale);
            let mut direct = Vec::with_capacity(outer.len());
            for link in &outer {
                direct.push(align(&self.z, &r, qt, &self.paths[link.row], 4)?);
            }
            direct.sort_by(cmp_scored);
            Some(Aligned { unit: r, direct })
        };
        let fresh = Arc::new(Shallow { target: target.to_vec(), trend, outer, aligned });
        *self.shallow.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(fresh.clone());
        Ok(fresh)
    }
}

fn sign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        x
    }
}

pub(crate) fn align(z: &[f64], target: &[f64], qt: &Mat, path: &[Link], steps: usize) -> Fallible<(f64, Path)> {
    Ok(match optimize(z, None, path, &[], qt, target, steps, None)? {
        Some((loss, path, _)) => (loss, path),
        None => (f64::INFINITY, path.to_vec()),
    })
}

const ANGLES: [f64; 5] = [1.2, 2.4, 4., 6., 9.];
const GAINS: [f64; 6] = [-4., -2.4, -1., 1., 2.4, 4.];
const OFFSETS: [f64; 3] = [0.05, 0.3, 1.];

struct Families {
    idx: Vec<usize>,
    span: Vec<f64>,
    center: Vec<f64>,
    bottom: Vec<f64>,
    waves: Vec<(Mat, Vec<[f64; 3]>)>,
    gains: Vec<(Mat, Vec<f64>)>,
    logs: Vec<(Mat, Vec<f64>)>,
}

impl Families {
    fn new(bank: &Mat, qt: &Mat) -> Families {
        let n = bank.cols();
        let span: Vec<f64> = bank.row_iter().map(ptp).collect();
        let idx: Vec<usize> = (0..bank.rows()).filter(|&i| span[i] > 0.03 * max_abs(bank.row(i))).collect();
        let span: Vec<f64> = idx.iter().map(|&i| span[i]).collect();
        let center: Vec<f64> = idx.iter().map(|&i| mean(bank.row(i))).collect();
        let bottom: Vec<f64> = idx.iter().map(|&i| min(bank.row(i))).collect();
        let normalized = Mat::from_fn(idx.len(), n, |k, t| (bank[(idx[k], t)] - center[k]) / span[k]);
        let ridge = 1e-7 * n as f64;
        let waves = ANGLES
            .iter()
            .map(|angle| {
                let mut rows = Mat::zeros(2 * idx.len(), n);
                let mut grams = Vec::with_capacity(idx.len());
                for k in 0..idx.len() {
                    for t in 0..n {
                        let (sin, cos) = (angle * normalized[(k, t)]).sin_cos();
                        rows[(2 * k, t)] = sin;
                        rows[(2 * k + 1, t)] = cos;
                    }
                    project(rows.row_mut(2 * k), qt);
                    project(rows.row_mut(2 * k + 1), qt);
                    let (s, c) = (rows.row(2 * k), rows.row(2 * k + 1));
                    grams.push([dot(s, s) + ridge, dot(s, c), dot(c, c) + ridge]);
                }
                (rows, grams)
            })
            .collect();
        let wrapped = |f: &dyn Fn(usize, usize) -> f64| {
            let mut rows = Mat::from_fn(idx.len(), n, f);
            let norms = (0..idx.len())
                .map(|k| {
                    project(rows.row_mut(k), qt);
                    norm(rows.row(k))
                })
                .collect();
            (rows, norms)
        };
        let gains = GAINS.iter().map(|gain| wrapped(&|k, t| (gain * normalized[(k, t)]).exp())).collect();
        let logs = OFFSETS.iter().map(|offset| wrapped(&|k, t| ((bank[(idx[k], t)] - bottom[k]) / span[k] + offset).ln())).collect();
        Families { idx, span, center, bottom, waves, gains, logs }
    }
}

fn solve2(g: [f64; 3], b: [f64; 2]) -> Fallible<[f64; 2]> {
    let [a, c, d] = g;
    let (p, q, top, r, s, low) = if c.abs() > a.abs() { (c, d, b[1], a, c, b[0]) } else { (a, c, b[0], c, d, b[1]) };
    if p == 0. {
        return Err(Abort);
    }
    let factor = r / p;
    let pivot = s - factor * q;
    if pivot == 0. {
        return Err(Abort);
    }
    let y = (low - factor * top) / pivot;
    Ok([(top - q * y) / p, y])
}

fn profiles(seeds: &Seeds, trend: bool, target: &[f64]) -> Fallible<Vec<Path>> {
    let qt = seeds.nuisance(trend)?;
    let families = seeds.families[usize::from(trend)].get_or_init(|| Families::new(&seeds.bank, qt));
    let Families { idx, span, center, bottom, .. } = families;
    if idx.is_empty() {
        return Ok(Vec::new());
    }
    let mut fitted: Vec<Vec<(f64, f64)>> = Vec::with_capacity(ANGLES.len());
    for (rows, grams) in &families.waves {
        let mut row = Vec::with_capacity(idx.len());
        for (k, gram) in grams.iter().enumerate() {
            let (s, c) = (rows.row(2 * k), rows.row(2 * k + 1));
            let w = solve2(*gram, [dot(s, target), dot(c, target)])?;
            let mut loss = 0.;
            for ((y, si), ci) in target.iter().zip(s).zip(c) {
                let rest = y - (si * w[0] + ci * w[1]);
                loss += rest * rest;
            }
            row.push((loss.sqrt(), w[1].atan2(w[0])));
        }
        fitted.push(row);
    }
    let mut candidates: Vec<(f64, Path)> = Vec::new();
    let extended = |i: usize, link: Link| {
        let mut path = seeds.paths[i].clone();
        path.push(link);
        path
    };
    for (k, &i) in idx.iter().enumerate() {
        if seeds.paths[i].is_empty() {
            continue;
        }
        let best = argmin(&fitted.iter().map(|row| row[k].0).collect::<Vec<_>>());
        let (loss, phase) = fitted[best][k];
        let rate = ANGLES[best] / span[k];
        let shift = floored_mod(phase - rate * center[k] + PI / 2., PI) - PI / 2.;
        candidates.push((loss, extended(i, Link::new(Op::Sin, rate, shift))));
    }
    let mut correlate = |(rows, norms): &(Mat, Vec<f64>), take: usize, link: &dyn Fn(usize) -> Link| {
        let loss: Vec<f64> = (0..idx.len())
            .map(|k| {
                let corr = dot(rows.row(k), target) / norms[k];
                let rest = 1. - corr * corr;
                (if rest.is_nan() { rest } else { rest.max(0.) }).sqrt()
            })
            .collect();
        for k in argsort(&loss).into_iter().take(take) {
            let i = idx[k];
            if !seeds.paths[i].is_empty() {
                candidates.push((loss[k], extended(i, link(k))));
            }
        }
    };
    for (gain, family) in GAINS.iter().zip(&families.gains) {
        correlate(family, 6, &|k| Link::new(Op::Exp, gain / span[k], 0.));
    }
    for (offset, family) in OFFSETS.iter().zip(&families.logs) {
        correlate(family, 5, &|k| Link::new(Op::Log, 1., offset * span[k] - bottom[k]));
    }
    candidates.sort_by(cmp_scored);
    let mut seen: Vec<(Op, Op)> = Vec::new();
    let mut out = Vec::new();
    for (_, path) in candidates {
        let kinds = (path[0].op, path[1].op);
        if !seen.contains(&kinds) {
            out.push(path);
            seen.push(kinds);
            if seen.len() == 10 {
                break;
            }
        }
    }
    Ok(out)
}

pub(crate) fn branches(target: &[f64], seeds: &Seeds, trend: bool, denominator: bool, refine: bool) -> Fallible<(Vec<Path>, Mat, Vec<usize>)> {
    let z = &seeds.z[..];
    let n = z.len();
    let empty = || (Vec::new(), Mat::zeros(0, n), Vec::new());
    let shallow = seeds.shallow(target, trend)?;
    let Some(Aligned { unit: r, direct }) = &shallow.aligned else { return Ok(empty()) };
    let mut scored = direct.clone();
    if refine && !direct.is_empty() && 0.0002 < direct[0].0 && direct[0].0 < 0.35 {
        let qt = seeds.nuisance(trend)?;
        let mut deeper = children(target, seeds, seeds.screen(trend), &shallow.outer)?;
        deeper.extend(profiles(seeds, trend, r)?);
        for path in &deeper {
            scored.push(align(z, r, qt, path, 10)?);
        }
    }
    sort_by_key(&mut scored, |a| a.0 + 0.003 * f64::from(u8::from(a.1.len() > 1)));
    scored.truncate(12);
    let mut ranked = scored;
    for p in direct.iter().take(3) {
        if !ranked.contains(p) {
            ranked.push(p.clone());
        }
    }
    let (mut paths, mut values, mut depth) = (Vec::new(), Vec::new(), Vec::new());
    for (loss, mut path) in ranked {
        if !loss.is_finite() {
            continue;
        }
        let Some(mut value) = evaluate(z, &path, None, false) else { continue };
        if denominator {
            let center = mean(&value);
            let v: Vec<f64> = value.iter().map(|t| t - center).collect();
            let slope = dot(&v, target) / dot(&v, &v);
            let shift = mean(target) / slope - center;
            path.push(Link::new(Op::Inv, 1., shift));
            value.iter_mut().for_each(|t| *t = 1. / (*t + shift));
        }
        let center = mean(&value);
        let centered: Vec<f64> = value.iter().map(|t| t - center).collect();
        let scale = norm(&centered) / (n as f64).sqrt();
        if scale.is_finite() && scale > 1e-10 * center.abs() {
            depth.push(path.len() - usize::from(denominator));
            paths.push(path);
            values.push(centered.iter().map(|t| t / scale).collect::<Vec<f64>>());
        }
    }
    if paths.is_empty() {
        return Ok(empty());
    }
    Ok((paths, Mat::from_rows(&values), depth))
}

pub(crate) fn adapt(axis: Axis, path: &[Link]) -> Path {
    match axis.free() {
        Some((input, op)) => {
            let mix = if op == Combine::Hypot { Op::Mix2 } else { Op::Mix };
            std::iter::once(Link::new(mix, 0., input as f64)).chain(path.iter().copied()).collect()
        }
        None => path.to_vec(),
    }
}

#[derive(Clone, PartialEq, Debug)]
struct Guess {
    loss: f64,
    i: usize,
    j: usize,
    f: Path,
    g: Path,
}

impl Guess {
    fn same_trees(&self, other: &Guess) -> bool {
        self.i == other.i && self.j == other.j && self.f == other.f && self.g == other.g
    }
}

fn proposals(z: &Mat, axes: &[Axis], qt: &Mat, y: &[f64]) -> Fallible<Vec<Guess>> {
    let mut cache: Vec<Option<Seeds>> = (0..z.rows()).map(|_| None).collect();
    let mut guesses = Vec::new();
    let curves = latents(z, qt, y, axes)?;
    let mut expanded: Vec<(usize, usize)> = Vec::new();
    for curve in curves.iter().take(5) {
        let Curve { error, i, j, .. } = *curve;
        if error > max2(0.08, 3. * curves[0].error) {
            break;
        }
        let pair = (i.min(j), i.max(j));
        let refine = !expanded.contains(&pair) && expanded.len() < 2 && error < 0.15;
        if !expanded.contains(&pair) {
            expanded.push(pair);
        }
        for index in [i, j] {
            if cache[index].is_none() {
                cache[index] = Some(seeds(z.row(index)));
            }
        }
        let branch = |index: usize, target: &[f64], denominator: bool| {
            let bank = cache[index].as_ref().expect("seeded above");
            branches(target, bank, axes[index].linear() && curve.mode == Mode::Sum, denominator, refine)
        };
        let (f, fv, fd) = branch(i, &curve.left, false)?;
        let (g, gv, gd) = branch(j, &curve.right, curve.mode == Mode::Ratio)?;
        if f.is_empty() || g.is_empty() {
            continue;
        }
        let (rows, cols) = (f.len(), g.len());
        let mut scores = Vec::with_capacity(rows * cols);
        for k in 0..rows * cols {
            let (left, right) = (fv.row(k / cols), gv.row(k % cols));
            scores.push(regress(stack(&[left, right, &product(left, right)]), qt, y)?.0);
        }
        let deep = |l: usize, r: usize| fd[l] > 1 || gd[r] > 1;
        let mut priority: Vec<f64> = (0..rows * cols)
            .map(|k| {
                let (l, r) = (k / cols, k % cols);
                scores[k] + 0.004 * f64::from(u8::from(deep(l, r))) + 0.001 * ((1 + l) * (1 + r)) as f64
            })
            .collect();
        priority[0] = min2(priority[0], error);
        let basic: Vec<f64> = (0..rows * cols).map(|k| if deep(k / cols, k % cols) { f64::INFINITY } else { scores[k] }).collect();
        if basic.iter().any(|v| v.is_finite()) {
            let at = argmin(&basic);
            priority[at] = min2(priority[at], error);
        }
        for k in argsort(&priority).into_iter().take(24) {
            let (l, r) = (k / cols, k % cols);
            guesses.push(Guess { loss: priority[k], i, j, f: adapt(axes[i], &f[l]), g: adapt(axes[j], &g[r]) });
        }
    }
    sort_by_key(&mut guesses, |g| g.loss);
    Ok(guesses)
}

struct State {
    loss: f64,
    residual: Vec<f64>,
    basis: Mat,
    jac: Vec<Vec<f64>>,
}

fn state(u: &[f64], v: Option<&[f64]>, f: &[Link], g: &[Link], qt: &Mat, y: &[f64], x: Option<&Columns>) -> Fallible<Option<State>> {
    let n = y.len();
    let (a, mut ja) = evaluate_jac(u, f, x);
    let Some(v) = v else {
        let mut h = a.clone();
        project(&mut h, qt);
        let size = dot(&h, &h);
        if !size.is_finite() || size <= 1e-20 * dot(&a, &a) {
            return Ok(None);
        }
        let gain = dot(y, &h) / size;
        let residual: Vec<f64> = y.iter().zip(&h).map(|(t, s)| t - gain * s).collect();
        let root = size.sqrt();
        h.iter_mut().for_each(|s| *s /= root);
        ja.iter_mut().for_each(|col| col.iter_mut().for_each(|t| *t *= gain));
        return Ok(Some(State { loss: norm(&residual), residual, basis: Mat::from_vec(1, n, h), jac: ja }));
    };
    let (b, mut jb) = evaluate_jac(v, g, x);
    let ab = product(&a, &b);
    let mut design = stack(&[&a, &b, &ab]);
    let raw: Vec<f64> = (0..3).map(|r| norm(design.row(r))).collect();
    project_rows(&mut design, qt);
    let length: Vec<f64> = (0..3).map(|r| norm(design.row(r))).collect();
    if !length.iter().all(|l| l.is_finite()) {
        return Ok(None);
    }
    let scale: Vec<f64> = (0..3).map(|r| if length[r] > 1e-11 * raw[r] { length[r] } else { f64::INFINITY }).collect();
    for (r, s) in scale.iter().enumerate() {
        design.row_mut(r).iter_mut().for_each(|t| *t /= s);
    }
    let coef = least_squares(&[design.row(0), design.row(1), design.row(2)], y, Some(1e-10))?;
    let fitted = design.tmatvec(&coef);
    let residual: Vec<f64> = y.iter().zip(&fitted).map(|(t, s)| t - s).collect();
    let (c, d, e) = (coef[0] / scale[0], coef[1] / scale[1], coef[2] / scale[2]);
    for col in ja.iter_mut() {
        col.iter_mut().zip(&b).for_each(|(t, bi)| *t *= c + e * bi);
    }
    for col in jb.iter_mut() {
        col.iter_mut().zip(&a).for_each(|(t, ai)| *t *= d + e * ai);
    }
    ja.extend(jb);
    Ok(Some(State { loss: norm(&residual), residual, basis: design, jac: ja }))
}

#[allow(clippy::too_many_arguments)]
fn optimize(
    u: &[f64],
    v: Option<&[f64]>,
    f: &[Link],
    g: &[Link],
    qt: &Mat,
    y: &[f64],
    steps: usize,
    x: Option<&Columns>,
) -> Fallible<Option<(f64, Path, Path)>> {
    let Some(mut current) = state(u, v, f, g, qt, y, x)? else { return Ok(None) };
    let (mut f, mut g) = (f.to_vec(), g.to_vec());
    let mut damping = 1e-4;
    let mut normal: Option<(Vec<f64>, Mat, Vec<f64>)> = None;
    for _ in 0..steps {
        let loss = current.loss;
        if loss < 1e-12 || current.jac.is_empty() {
            break;
        }
        let linear = current.basis.rows();
        let count = linear + current.jac.len();
        if normal.is_none() {
            let mut a = Mat::zeros(count, y.len());
            for r in 0..linear {
                a.row_mut(r).copy_from_slice(current.basis.row(r));
            }
            let mut scale = vec![1.; current.jac.len()];
            let mut finite = true;
            for (r, column) in current.jac.iter().enumerate() {
                let row = a.row_mut(linear + r);
                row.copy_from_slice(column);
                project(row, qt);
                let length = norm(row);
                finite &= length.is_finite();
                if length > 0. {
                    scale[r] = length;
                }
                row.iter_mut().for_each(|t| *t /= scale[r]);
            }
            if !finite {
                break;
            }
            let mut gram = Mat::zeros(count, count);
            for i in 0..count {
                for j in i..count {
                    let t = dot(a.row(i), a.row(j));
                    gram[(i, j)] = t;
                    gram[(j, i)] = t;
                }
            }
            let rhs = a.matvec(&current.residual);
            normal = Some((scale, gram, rhs));
        }
        let Some((scale, gram, rhs)) = &normal else { unreachable!("filled above") };
        let mut damped = gram.clone();
        for i in 0..count {
            damped[(i, i)] += damping;
        }
        let solution = solve(&damped, rhs)?;
        let mut delta = solution[linear..].iter().zip(scale).map(|(s, l)| s / l);
        let (trial_f, trial_g) = (step(&f, &mut delta), step(&g, &mut delta));
        match state(u, v, &trial_f, &trial_g, qt, y, x)? {
            Some(new) if new.loss < loss => {
                let gained = loss - new.loss;
                (current, f, g) = (new, trial_f, trial_g);
                normal = None;
                damping = max2(1e-13, damping * 0.2);
                if gained < 1e-12 * loss {
                    break;
                }
            }
            _ => damping *= 8.,
        }
    }
    Ok(Some((current.loss, f, g)))
}

fn polish(z: &Mat, qt: &Mat, y: &[f64], guess: &Guess, steps: usize, x: &Columns) -> Fallible<Option<Guess>> {
    let fit = optimize(z.row(guess.i), Some(z.row(guess.j)), &guess.f, &guess.g, qt, y, steps, Some(x))?;
    Ok(fit.map(|(loss, f, g)| Guess { loss, i: guess.i, j: guess.j, f, g }))
}

pub(crate) fn constant(x: f64) -> Expr {
    if x.abs() > 1e6 {
        return Expr::float(x);
    }
    match limit_denominator(x, 128) {
        Some(r) if x == 0. || (x - r.to_f64()).abs() < 2e-10 * x.abs() => Expr::num(Num::Rat(r)),
        _ => Expr::float(x),
    }
}

pub(crate) fn symbolic(mut x: Expr, path: &[Link], symbols: &[Expr], cols: &Columns, values: &[f64]) -> Expr {
    for link in path {
        let (a, b) = (link.a, link.b);
        if link.op.is_mix() {
            let column = b as usize;
            if a.abs() < 1e-10 && a.abs() * max_abs(&direction(link.op, cols.col(column))) < 1e-10 * max_abs(values) {
                continue;
            }
            let along = if link.op == Op::Mix2 { &symbols[column] * &symbols[column] } else { symbols[column].clone() };
            x = x + constant(a) * along;
        } else {
            let mut shift = constant(b);
            let after_exp = link.op == Op::Inv && matches!(x.node(), Node::Fun(Fun::Exp, _));
            if b.abs() < 1e-10 && (matches!(link.op, Op::Tanh | Op::Atan) || after_exp) {
                shift = Expr::zero();
            }
            if matches!(link.op, Op::Sin | Op::Cos) && b.abs() < 1e6 {
                let half_turns = (b * 2. / PI).round_ties_even();
                if (b - half_turns * PI / 2.).abs() < 1e-10 {
                    shift = Expr::int(half_turns as i128) * Expr::pi() / 2;
                }
            }
            x = link.op.build(constant(a) * x + shift);
        }
    }
    x
}

fn recompose(symbols: &[Expr], axes: &[Axis], x: &Mat, cols: &Columns, y: &[f64], guess: &Guess) -> Fallible<Option<(Expr, Vec<f64>)>> {
    let (n, dim) = x.shape();
    let (u, v) = (axes[guess.i].values(cols), axes[guess.j].values(cols));
    let (Some(a), Some(b)) = (evaluate(&u, &guess.f, Some(cols), true), evaluate(&v, &guess.g, Some(cols), true)) else { return Ok(None) };
    let ab = product(&a, &b);
    let ones = vec![1.; n];
    let column = |c: usize| -> &[f64] {
        match c {
            0 => &ones,
            c if c <= dim => cols.col(c - 1),
            c if c == dim + 1 => &a,
            c if c == dim + 2 => &b,
            _ => &ab,
        }
    };
    let total = dim + 4;
    let length: Vec<f64> = (0..total).map(|c| norm(column(c))).collect();
    if !length.iter().all(|l| l.is_finite()) {
        return Ok(None);
    }
    let mut keep: Vec<bool> = length.iter().map(|l| *l > 0.).collect();
    for c in 0..dim {
        keep[c + 1] &= ptp(cols.col(c)) > 0.;
    }
    let scale = norm(y);
    let solve_kept = |keep: &[bool]| -> Fallible<(Vec<usize>, Mat, Vec<f64>)> {
        let used: Vec<usize> = (0..total).filter(|&c| keep[c]).collect();
        let design = Mat::from_fn(n, used.len(), |i, c| column(used[c])[i] / length[used[c]]);
        let coef = lstsq(&design, y, Some(1e-11))?.x;
        Ok((used, design, coef))
    };
    let mut fit = None;
    for _ in 0..2 {
        let (used, design, coef) = solve_kept(&keep)?;
        let fitted = design.matvec(&coef);
        let residual: Vec<f64> = y.iter().zip(&fitted).map(|(t, s)| t - s).collect();
        let floor = max2(1e-10 * scale, 0.16 * norm(&residual));
        let active: Vec<bool> = coef.iter().map(|c| c.abs() > floor).collect();
        if active.iter().all(|t| *t) {
            fit = Some((used, coef));
            break;
        }
        for (c, on) in used.iter().zip(&active) {
            keep[*c] = *on;
        }
    }
    let (used, coef) = match fit {
        Some(fit) => fit,
        None => {
            let (used, _, coef) = solve_kept(&keep)?;
            (used, coef)
        }
    };
    if !keep[total - 3..].iter().any(|k| *k) {
        return Ok(None);
    }
    let mut weights = vec![0.; total];
    for (c, w) in used.iter().zip(&coef) {
        weights[*c] = w / length[*c];
    }
    if !weights.iter().all(|w| w.is_finite()) {
        return Ok(None);
    }
    let mut prediction = vec![0.; n];
    for (c, &w) in weights.iter().enumerate() {
        axpy(w, column(c), &mut prediction);
    }
    let left = symbolic(axes[guess.i].expr(symbols), &guess.f, symbols, cols, &u);
    let right = symbolic(axes[guess.j].expr(symbols), &guess.g, symbols, cols, &v);
    let (wa, wb, wc) = (weights[total - 3], weights[total - 2], weights[total - 1]);
    let interaction = if wc != 0. && (wa * wb / wc).abs() <= 100. * max_abs(y) && (max2(wa.abs(), wb.abs()) / wc).is_finite() {
        weights[0] -= wa * wb / wc;
        constant(wc) * (left + constant(wb / wc)) * (right + constant(wa / wc))
    } else {
        constant(wa) * &left + constant(wb) * &right + constant(wc) * &left * &right
    };
    let affine = Expr::sum((0..dim).filter(|&c| weights[c + 1] != 0.).map(|c| constant(weights[c + 1]) * &symbols[c]));
    Ok(Some((affine + constant(weights[0]) + interaction, prediction)))
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    search(x, y).unwrap_or_default()
}

fn search(x: &Mat, y: &[f64]) -> Fallible<Vec<Expr>> {
    let (n, d) = x.shape();
    if n < 24.max(3 * d + 10) || d == 0 {
        return Ok(Vec::new());
    }
    let subsample = n > 192;
    let (panel, target) = if subsample {
        let rows = Generator::new(515).choice(n, 192, false);
        (x.select_rows(&rows), rows.iter().map(|&r| y[r]).collect())
    } else {
        (x.clone(), y.to_vec())
    };
    let cols = Columns::new(&panel);
    let indices: Vec<usize> = (0..d).filter(|&j| ptp(cols.col(j)) > 0.).collect();
    let keys = axes(&indices);
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let values: Vec<Vec<f64>> = keys.iter().map(|k| k.values(&cols)).collect();
    let mut valid: Vec<usize> = (0..keys.len())
        .filter(|&t| {
            let spread = ptp(&values[t]);
            spread.is_finite() && spread > 1e-12 * max_abs(&values[t])
        })
        .collect();
    if valid.len() < 2 {
        return Ok(Vec::new());
    }
    let qt = affine(&panel)?;
    let mut response = target.clone();
    project(&mut response, &qt);
    let scale = norm(&response);
    if !scale.is_finite() || scale <= 1e-11 * norm(&target) {
        return Ok(Vec::new());
    }
    response.iter_mut().for_each(|v| *v /= scale);
    if valid.len() > 100 {
        let relevance: Vec<f64> =
            valid.iter().map(|&t| if t < indices.len() { f64::INFINITY } else { norm(&basis(&values[t], 3).matvec(&response)) }).collect();
        valid = argsort_desc(&relevance).into_iter().take(100).map(|k| valid[k]).collect();
    }
    let z = Mat::from_rows(&valid.iter().map(|&t| &values[t][..]).collect::<Vec<_>>());
    let axes: Vec<Axis> = valid.iter().map(|&t| keys[t]).collect();
    let mut distinct: Vec<Guess> = Vec::new();
    for guess in proposals(&z, &axes, &qt, &response)? {
        if !distinct.iter().any(|s| s.same_trees(&guess)) {
            distinct.push(guess);
            if distinct.len() == 28 {
                break;
            }
        }
    }
    let mut candidates: Vec<Guess> = Vec::new();
    'round: for batch in distinct.chunks(rayon::current_num_threads().max(1)) {
        let polished: Vec<Option<Guess>> = batch.par_iter().map(|guess| polish(&z, &qt, &response, guess, 15, &cols)).collect::<Fallible<_>>()?;
        for fit in polished {
            let exact = fit.as_ref().is_some_and(|f| f.loss < 1e-11);
            candidates.extend(fit);
            if exact {
                break 'round;
            }
        }
    }
    sort_by_key(&mut candidates, |c| c.loss);
    if candidates.first().is_none_or(|c| c.loss > 0.65) {
        return Ok(Vec::new());
    }
    let compact = argmin_by(&candidates, |t| t.loss * (1. + 0.02 * (t.f.len() + t.g.len()) as f64)).expect("not empty");
    let mut shortlist: Vec<&Guess> = candidates.iter().take(5).collect();
    if !shortlist.contains(&&candidates[compact]) {
        shortlist.push(&candidates[compact]);
    }
    let symbols = Expr::inputs(d);
    let full = Columns::new(x);
    let baseline = if subsample {
        let mut rest = y.to_vec();
        project(&mut rest, &affine(x)?);
        norm(&rest)
    } else {
        scale
    };
    let mut found: Vec<(Expr, f64)> = Vec::new();
    for guess in shortlist {
        let Some(fit) = polish(&z, &qt, &response, guess, 24, &cols)? else { continue };
        if fit.loss > 0.55 {
            continue;
        }
        let Some((expr, signed)) = recompose(&symbols, &axes, x, &full, y, &fit)? else { continue };
        if found.iter().any(|(e, _)| *e == expr) || expr.is_constant() || expr.has_special() {
            continue;
        }
        let pred = full.eval(&expr);
        if !pred.iter().all(|v| v.is_finite()) {
            continue;
        }
        let gap: Vec<f64> = pred.iter().zip(&signed).map(|(p, s)| p - s).collect();
        if norm(&gap) > 1e-8 * baseline {
            continue;
        }
        let miss: Vec<f64> = pred.iter().zip(y).map(|(p, t)| p - t).collect();
        let error = norm(&miss) / baseline;
        if error < 0.60 {
            let cost = error * (1. + 0.002 * expr.count_ops() as f64);
            found.push((expr, cost));
            if error < 1e-10 {
                break;
            }
        }
    }
    sort_by_key(&mut found, |t| t.1);
    Ok(found.into_iter().map(|t| t.0).collect())
}
