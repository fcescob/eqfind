use std::collections::BTreeMap;
use std::fmt;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{all_finite, argmax, argsort, dot, lstsq, max_abs, mean, pairwise_sum, qr_r};
use eqfind_core::{Expr, Mat, Node};
use eqfind_npyrand::Generator;

use crate::support::{Ridge, bidiagonalize};

const STRENGTHS: [f64; 20] = [
    0.0001,
    0.0031622776601683794,
    0.1,
    3.1622776601683795,
    100.0,
    3162.2776601683795,
    100000.0,
    3162277.6601683795,
    100000000.0,
    3162277660.1683793,
    100000000000.0,
    3162277660168.3794,
    100000000000000.0,
    3162277660168379.5,
    1e17,
    3.1622776601683794e18,
    1e20,
    3.1622776601683794e21,
    1e23,
    3.1622776601683796e24,
];
const MAX_TERMS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    NonFinite,
    Degenerate,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Shape => "expected at least 24 rows, 1-10 inputs and one response vector",
            Error::NonFinite => "expected finite observations",
            Error::Degenerate => "no design with a finite marginal likelihood",
        })
    }
}

impl std::error::Error for Error {}

type Term = Vec<(usize, usize)>;

fn terms(d: usize) -> Vec<Term> {
    let degree = (22 - 3 * d as i64).clamp(5, 18) as usize;
    let budget = [0., 0., 13., 8., 6., 4.5, 4., 3.5, 3., 3., 3.][d];
    let mut result: Vec<Term> = (0..d).flat_map(|j| (1..=degree).map(move |k| vec![(j, k)])).collect();
    for k in 2..=budget as usize {
        for word in combinations_with_replacement(d, k) {
            let mut legs: Term = Vec::new();
            for &j in &word {
                match legs.last_mut() {
                    Some((axis, count)) if *axis == j => *count += 1,
                    _ => legs.push((j, 1)),
                }
            }
            if legs.len() > 1 && k as f64 + 0.5 * (legs.len() - 1) as f64 <= budget {
                result.push(legs);
            }
        }
    }
    result
}

fn columns(z: &Mat, terms: &[Term]) -> Mat {
    let (n, d) = z.shape();
    let degree = terms.iter().flatten().map(|leg| leg.1).max().unwrap_or(0);
    let width = degree + 1;
    let weights: Vec<f64> = (0..width).map(|k| ((2 * k + 1) as f64).sqrt()).collect();
    let mut legs = vec![0.; d * width];
    let mut out = Mat::zeros(n, terms.len());
    for i in 0..n {
        for (p, &x) in legs.chunks_exact_mut(width).zip(z.row(i)) {
            p[0] = x * 0. + 1.;
            if degree > 0 {
                p[1] = x;
            }
            for k in 2..width {
                let kf = k as f64;
                p[k] = (p[k - 1] * x * (2. * kf - 1.) - p[k - 2] * (kf - 1.)) / kf;
            }
            p.iter_mut().zip(&weights).for_each(|(v, w)| *v *= w);
        }
        for (cell, term) in out.row_mut(i).iter_mut().zip(terms) {
            *cell = term.iter().map(|&(j, k)| legs[j * width + k]).product();
        }
    }
    out
}

fn column_sums(a: &Mat) -> Vec<f64> {
    if a.cols() == 1 {
        return vec![pairwise_sum(a.as_slice())];
    }
    let mut sums = vec![0.; a.cols()];
    if let Some(first) = a.row_iter().next() {
        sums.copy_from_slice(first);
    }
    for row in a.row_iter().skip(1) {
        sums.iter_mut().zip(row).for_each(|(s, v)| *s += v);
    }
    sums
}

fn center_columns(a: &mut Mat) -> Vec<f64> {
    let (n, p) = a.shape();
    let mut column = vec![0.; n];
    let mut means = Vec::with_capacity(p);
    for j in 0..p {
        column.iter_mut().zip(a.col_iter(j)).for_each(|(c, v)| *c = v);
        means.push(mean(&column));
    }
    for i in 0..n {
        a.row_mut(i).iter_mut().zip(&means).for_each(|(v, c)| *v -= c);
    }
    means
}

#[derive(Clone, Debug)]
struct Frame {
    offset: Vec<f64>,
    center: Vec<f64>,
    radius: Vec<f64>,
}

fn frames(x: &Mat) -> Vec<(Mat, Frame)> {
    let (n, d) = x.shape();
    let bounds = |x: &Mat| -> (Vec<f64>, Vec<f64>) {
        let mut lo = x.row(0).to_vec();
        let mut hi = lo.clone();
        for row in x.row_iter().skip(1) {
            for ((l, h), &v) in lo.iter_mut().zip(&mut hi).zip(row) {
                if v < *l || v.is_nan() {
                    *l = v;
                }
                if v > *h || v.is_nan() {
                    *h = v;
                }
            }
        }
        (lo, hi)
    };
    let (lo, hi) = bounds(x);
    let stable: Vec<bool> = lo.iter().zip(&hi).map(|(l, h)| *l > 0. || *h < 0.).collect();
    let mut out = Vec::with_capacity(2);
    for warp in [false, true] {
        if warp && !stable.iter().any(|s| *s) {
            break;
        }
        let mut offset = vec![0.; d];
        let mut x = x.clone();
        let (mut lo, mut hi) = (lo.clone(), hi.clone());
        if warp {
            for j in (0..d).filter(|&j| stable[j]) {
                offset[j] = lo[j].abs().max(hi[j].abs()) * 1e-12;
            }
            for i in 0..n {
                for (j, v) in x.row_mut(i).iter_mut().enumerate() {
                    if stable[j] {
                        *v = (v.abs() + offset[j]).ln();
                    }
                }
            }
            (lo, hi) = bounds(&x);
            if lo.iter().zip(&hi).any(|(l, h)| l == h) {
                continue;
            }
        }
        let mut center = vec![0.; d];
        let mut radius = vec![0.; d];
        for j in 0..d {
            let extent = lo[j].abs().max(hi[j].abs());
            let symmetric = lo[j] < -0.65 * extent && hi[j] > 0.65 * extent;
            center[j] = if symmetric { 0. } else { lo[j] / 2. + hi[j] / 2. };
            radius[j] = (hi[j] - center[j]).max(center[j] - lo[j]);
        }
        for i in 0..n {
            for (j, v) in x.row_mut(i).iter_mut().enumerate() {
                *v = (*v - center[j]) / radius[j];
            }
        }
        out.push((x, Frame { offset, center, radius }));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    Linear,
    Square,
    Log,
    Inverse,
}

struct Responses {
    links: Vec<Link>,
    targets: Mat,
    mean: Vec<f64>,
    norm: Vec<f64>,
    shift: Vec<f64>,
}

fn responses(y: &[f64]) -> Responses {
    let n = y.len();
    let mut choices: Vec<(Link, Vec<f64>, f64)> = vec![(Link::Linear, y.to_vec(), 0.)];
    if y[0] != y[1] {
        let v: Vec<f64> = y.iter().map(|t| t.abs()).collect();
        let smallest = v.iter().fold(f64::INFINITY, |m, &t| if t.is_nan() || m.is_nan() { f64::NAN } else { m.min(t) });
        if smallest > 0. {
            let logs = |scale: f64| pairwise_sum(&v[2..].iter().map(|t| (scale * t).ln()).collect::<Vec<_>>());
            choices.push((Link::Square, y.iter().zip(&v).map(|(a, b)| a * b).collect(), logs(2.)));
            let sign = |t: f64| {
                if t > 0. {
                    1.
                } else if t < 0. {
                    -1.
                } else {
                    t
                }
            };
            if y.iter().all(|t| sign(*t) == sign(y[0])) {
                choices.push((Link::Log, v.iter().map(|t| t.ln()).collect(), -logs(1.)));
                if smallest > 1e-12 {
                    choices.push((Link::Inverse, v.iter().map(|t| 1. / t).collect(), -2. * logs(1.)));
                }
            }
        }
        choices.retain(|c| c.1[0] != c.1[1]);
    }
    let m = choices.len();
    let mut targets = Mat::from_fn(n, m, |i, j| choices[j].1[i]);
    let delta: Vec<f64> = (0..m).map(|j| (targets[(1, j)] - targets[(0, j)]).abs()).collect();
    let mean: Vec<f64> = column_sums(&targets).iter().map(|s| s / n as f64).collect();
    for i in 0..n {
        targets.row_mut(i).iter_mut().zip(&mean).for_each(|(t, c)| *t -= c);
    }
    let norm: Vec<f64> = column_sums(&targets.map(|t| t * t)).iter().map(|s| s.sqrt()).collect();
    let mut shift: Vec<f64> = choices.iter().zip(&norm).map(|(c, size)| c.2 - (n - 1) as f64 * size.ln()).collect();
    if m > 1 {
        shift.iter_mut().zip(&delta).for_each(|(s, d)| *s += d.ln());
    }
    for i in 0..n {
        targets.row_mut(i).iter_mut().zip(&norm).for_each(|(t, size)| *t /= size);
    }
    Responses { links: choices.iter().map(|c| c.0).collect(), targets, mean, norm, shift }
}

struct Design {
    table: Mat,
    basis: Mat,
    targets: Mat,
    tail: Vec<f64>,
}

impl Design {
    fn new(table: Mat, targets: &Mat) -> Design {
        let (n, p) = table.shape();
        let m = targets.cols();
        if n <= p {
            return Design { basis: table.clone(), table, targets: targets.clone(), tail: vec![0.; m] };
        }
        let r = qr_r(&Mat::hstack(&[&table, targets]));
        let basis = Mat::from_fn(p, p, |i, j| r[(i, j)]);
        let reduced = Mat::from_fn(p, m, |i, j| r[(i, p + j)]);
        let tail = (0..m).map(|j| (p..r.rows()).map(|i| r[(i, p + j)] * r[(i, p + j)]).sum()).collect();
        Design { table, basis, targets: reduced, tail }
    }

    fn rows(&self) -> usize {
        self.table.rows()
    }
}

struct Posterior {
    score: f64,
    response: usize,
    beta: Vec<f64>,
}

fn evidence(design: Mat, scale: &[f64], tail: &[f64], rows: usize, shift: &[f64]) -> Result<Posterior, Error> {
    let m = tail.len();
    let form = bidiagonalize(design, scale.len());
    let mut outside = tail.to_vec();
    for i in form.diagonal.len()..form.rows() {
        outside.iter_mut().zip(form.rhs(i)).for_each(|(r, t)| *r += t * t);
    }
    let half = 0.5 * (rows as f64 - 1.);
    let mut best: Option<(f64, usize, usize)> = None;
    let mut rss = vec![0.; m];
    'grid: for (g, &strength) in STRENGTHS.iter().enumerate() {
        rss.copy_from_slice(&outside);
        let (volume, _) = Ridge::new(&form, strength).sweep(&mut rss, None);
        for j in 0..m {
            let score = shift[j] - 0.5 * volume - half * rss[j].ln();
            if score.is_nan() {
                best = Some((score, g, j));
                break 'grid;
            }
            if best.is_none_or(|b| score > b.0) {
                best = Some((score, g, j));
            }
        }
    }
    let (score, g, j) = best.ok_or(Error::Degenerate)?;
    let (_, solution) = Ridge::new(&form, STRENGTHS[g]).sweep(&mut rss, Some(j));
    let mut beta = form.restore(&solution);
    beta.iter_mut().zip(scale).for_each(|(b, s)| *b *= s);
    Ok(Posterior { score, response: j, beta })
}

fn scaled(basis: &Mat, ids: &[usize], scale: &[f64], targets: &Mat) -> Mat {
    let (q, m) = (ids.len(), targets.cols());
    let mut out = Mat::zeros(basis.rows(), q + m);
    for i in 0..basis.rows() {
        let (source, row) = (basis.row(i), out.row_mut(i));
        for ((cell, &c), s) in row.iter_mut().zip(ids).zip(scale) {
            *cell = source[c] * s;
        }
        row[q..].copy_from_slice(targets.row(i));
    }
    out
}

fn pursuit(design: &Design, response: usize, observed: &[f64], degree: &[f64], order: &[f64]) -> Result<(f64, Vec<usize>, Vec<f64>), Error> {
    let n = design.rows() as f64;
    let (r, p) = design.basis.shape();
    let cost: Vec<f64> = degree.iter().zip(order).map(|(d, o)| 0.3 + 0.45 * (d - o) + 0.7 * (o - 1.)).collect();
    let penalty: Vec<f64> = cost.iter().map(|c| (c + 0.5 * n.ln()).powf(1.5)).collect();
    let mut d = design.basis.clone();
    let squares = |d: &Mat, out: &mut [f64]| {
        out.fill(0.);
        for row in d.row_iter() {
            out.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
        }
    };
    let mut norm = vec![0.; p];
    squares(&d, &mut norm);
    let mut residual = design.targets.col(response);
    let mut ids: Vec<usize> = Vec::new();
    let mut price = 0.;
    let denom = STRENGTHS.map(|g| 1. + n * g);
    let (mut best, mut count, mut shrink) = (0., 0, 0.);
    let (mut sq, mut along, mut ratio, mut v) = (vec![0.; p], vec![0.; p], vec![0.; p], vec![0.; r]);
    for k in 1..=p.min(2 * design.rows() / 3).min(MAX_TERMS) {
        squares(&d, &mut sq);
        along.fill(0.);
        for (row, t) in d.row_iter().zip(&residual) {
            along.iter_mut().zip(row).for_each(|(a, v)| *a += t * v);
        }
        for c in 0..p {
            let gain = if sq[c] > 1e-8 * norm[c] { along[c] * along[c] / sq[c] } else { 0. };
            along[c] = gain;
            ratio[c] = gain / penalty[c];
        }
        let j = argmax(&ratio);
        if along[j] < 1e-26 || k > count + 6 {
            break;
        }
        ids.push(j);
        price += cost[j];
        let size = sq[j].sqrt();
        for (v, row) in v.iter_mut().zip(d.row_iter()) {
            *v = row[j] / size;
        }
        let step = dot(&v, &residual);
        residual.iter_mut().zip(&v).for_each(|(t, a)| *t -= a * step);
        along.fill(0.);
        for (row, a) in d.row_iter().zip(&v) {
            along.iter_mut().zip(row).for_each(|(w, x)| *w += a * x);
        }
        for (i, a) in v.iter().enumerate() {
            d.row_mut(i).iter_mut().zip(&along).for_each(|(x, w)| *x -= a * w);
        }
        let rss = dot(&residual, &residual) + design.tail[response];
        let scores = denom.map(|d| -0.5 * k as f64 * d.ln() - 0.5 * (n - 1.) * (rss + (1. - rss) / d).ln() - price);
        let g = argmax(&scores);
        if scores[g] > best {
            (best, count, shrink) = (scores[g], k, 1. - 1. / denom[g]);
        }
    }
    ids.truncate(count);
    if count == 0 {
        return Ok((best, ids, Vec::new()));
    }
    let fit = lstsq(&design.table.select_cols(&ids), observed, None).map_err(|_| Error::Degenerate)?;
    Ok((best, ids, fit.x.iter().map(|b| shrink * b).collect()))
}

struct Selection {
    frame: Frame,
    response: usize,
    terms: Vec<Term>,
    center: Vec<f64>,
    beta: Vec<f64>,
}

fn select(x: &Mat, terms: &[Term], responses: &Responses) -> Result<Selection, Error> {
    let order: Vec<f64> = terms.iter().map(|t| t.len() as f64).collect();
    let degree: Vec<f64> = terms.iter().map(|t| t.iter().map(|leg| leg.1).sum::<usize>() as f64).collect();
    let mut scales: Vec<Vec<f64>> = vec![
        degree.iter().map(|d| if *d == 1. { 1. } else { 0. }).collect(),
        degree.iter().map(|d| 0.25f64.powf(d - 1.) * if *d <= 2. { 1. } else { 0. }).collect(),
    ];
    let interactions: &[f64] = if x.cols() > 1 { &[0., 0.12, 0.55] } else { &[0.] };
    for decay in [0.08f64, 0.24, 0.55] {
        for interaction in interactions {
            scales.push(degree.iter().zip(&order).map(|(d, o)| decay.powf(d - o) * interaction.powf(o - 1.)).collect());
        }
    }
    let mut best = f64::NEG_INFINITY;
    let mut selected: Option<(usize, usize, usize, Vec<usize>)> = None;
    let mut candidates: Vec<(Frame, Design, Vec<f64>)> = Vec::with_capacity(2);
    for (z, frame) in frames(x) {
        let mut a = columns(&z, terms);
        let mean = center_columns(&mut a);
        let design = Design::new(a, &responses.targets);
        for (which, scale) in scales.iter().enumerate() {
            let active: Vec<usize> = (0..scale.len()).filter(|&c| scale[c] != 0.).collect();
            let weights: Vec<f64> = active.iter().map(|&c| scale[c]).collect();
            let fit = evidence(scaled(&design.basis, &active, &weights, &design.targets), &weights, &design.tail, design.rows(), &responses.shift)?;
            if fit.score > best {
                best = fit.score;
                let size: Vec<f64> = fit.beta.iter().map(|b| -b.abs()).collect();
                let ranked = argsort(&size).into_iter().map(|c| active[c]).collect();
                selected = Some((candidates.len(), fit.response, which, ranked));
            }
        }
        candidates.push((frame, design, mean));
    }
    let (at, j, which, ranked) = selected.ok_or(Error::Degenerate)?;
    let (frame, design, mean) = candidates.swap_remove(at);
    let scale = &scales[which];
    let (mut best, mut keep, mut beta) = pursuit(&design, j, &responses.targets.col(j), &degree, &order)?;
    let limit = MAX_TERMS.min(ranked.len());
    let target = Mat::from_cols(&[design.targets.col(j)]);
    for k in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
        let ids = &ranked[..k.min(ranked.len())];
        let weights: Vec<f64> = ids.iter().map(|&c| scale[c]).collect();
        let fit = evidence(scaled(&design.basis, ids, &weights, &target), &weights, &design.tail[j..=j], design.rows(), &[0.])?;
        let score = fit.score - 0.25 * ids.len() as f64;
        if score > best {
            (best, keep, beta) = (score, ids.to_vec(), fit.beta);
        }
        if k >= limit {
            break;
        }
    }
    Ok(Selection { frame, response: j, terms: keep.iter().map(|&c| terms[c].clone()).collect(), center: keep.iter().map(|&c| mean[c]).collect(), beta })
}

fn legendre_monomials(k: usize) -> Vec<f64> {
    let top = ((2 * k + 1) as f64).sqrt();
    if k < 2 {
        let mut c = vec![0.; k + 1];
        c[k] = top;
        return c;
    }
    let times_x = |c: &[f64]| -> Vec<f64> { std::iter::once(c[0] * 0.).chain(c.iter().copied()).collect() };
    let (mut c0, mut c1) = (vec![0.], vec![top]);
    for i in (2..=k).rev() {
        let scale = i as f64;
        let lower: Vec<f64> = c1.iter().map(|v| -(v * (scale - 1.) / scale)).collect();
        let mut upper: Vec<f64> = times_x(&c1).iter().map(|v| v * (2. * scale - 1.) / scale).collect();
        upper.iter_mut().zip(&c0).for_each(|(a, b)| *a += b);
        (c0, c1) = (lower, upper);
    }
    let mut out = times_x(&c1);
    out.iter_mut().zip(&c0).for_each(|(a, b)| *a += b);
    out
}

fn powers(k: usize) -> Vec<(usize, f64)> {
    legendre_monomials(k).into_iter().enumerate().filter(|(_, v)| *v != 0.).collect()
}

fn times_power(e: Expr, z: &Expr, k: usize) -> Expr {
    if k == 0 { e } else { e * z.powi(k as i64) }
}

fn horner(items: &[(Vec<usize>, f64)], axis: usize, z: &[Expr]) -> Expr {
    if axis == z.len() {
        return Expr::float(items[0].1);
    }
    let mut result = Expr::zero();
    let mut end = items.len();
    let mut prev = items[end - 1].0[axis];
    while end > 0 {
        let k = items[end - 1].0[axis];
        let start = items[..end].partition_point(|item| item.0[axis] < k);
        result = times_power(result, &z[axis], prev - k) + horner(&items[start..end], axis + 1, z);
        prev = k;
        end = start;
    }
    times_power(result, &z[axis], prev)
}

fn formula(z: &[Expr], widths: &[f64], terms: &[Term], intercept: f64, beta: &[f64]) -> Expr {
    let mut coefficients: BTreeMap<Vec<usize>, f64> = BTreeMap::new();
    coefficients.insert(vec![0; z.len()], intercept);
    for (term, &b) in terms.iter().zip(beta) {
        let factors: Vec<Vec<(usize, f64)>> = term.iter().map(|leg| powers(leg.1)).collect();
        let mut choice = vec![0; term.len()];
        'product: loop {
            let mut key = vec![0; z.len()];
            let mut value = b;
            for ((&(j, _), monomials), &at) in term.iter().zip(&factors).zip(&choice) {
                let (p, v) = monomials[at];
                key[j] = p;
                value *= v / widths[j].powf(p as f64);
            }
            *coefficients.entry(key).or_insert(0.) += value;
            for leg in (0..term.len()).rev() {
                choice[leg] += 1;
                if choice[leg] < factors[leg].len() {
                    continue 'product;
                }
                choice[leg] = 0;
            }
            break;
        }
    }
    let items: Vec<(Vec<usize>, f64)> = coefficients.into_iter().collect();
    horner(&items, 0, z)
}

fn at_least(t: &Expr, floor: f64) -> Expr {
    if let Some(value) = t.as_num() {
        return Expr::float(if value.to_f64() < floor { floor } else { value.to_f64() });
    }
    let s = (t - Expr::float(floor)).sign();
    t * (1 + &s) / 2 + Expr::float(floor / 2.) * (1 - s).abs()
}

fn at_most(t: &Expr, ceiling: f64) -> Expr {
    if let Some(value) = t.as_num() {
        return Expr::float(if value.to_f64() > ceiling { ceiling } else { value.to_f64() });
    }
    let s = (t - Expr::float(ceiling)).sign();
    t * (1 - &s) / 2 + Expr::float(ceiling / 2.) * (1 + s).abs()
}

fn scaled_exp(scale: f64, t: &Expr) -> Expr {
    if let Node::Add(args) = t.node()
        && let Some(constant) = args[0].as_num()
    {
        let c = constant.to_f64();
        let factor = if c.exp().is_normal() { scale * c.exp() } else { scale * (c / 2.).exp() * (c / 2.).exp() };
        return Expr::float(factor) * Expr::sum(args[1..].iter().cloned()).exp();
    }
    Expr::float(scale) * t.exp()
}

struct Model {
    axes: Vec<usize>,
    link: Link,
    frame: Frame,
    terms: Vec<Term>,
    beta: Vec<f64>,
    intercept: f64,
    unit: f64,
    first: f64,
}

enum Fitted {
    Constant(f64),
    Surface(Model),
}

impl Model {
    fn bound(&self) -> f64 {
        let mut total = 0.;
        for (b, term) in self.beta.iter().zip(&self.terms) {
            total += b.abs() * (term.iter().map(|leg| 2 * leg.1 + 1).product::<usize>() as f64).sqrt();
        }
        total
    }

    fn ceiling(&self) -> Option<f64> {
        let log_unit = self.unit.ln();
        let ceiling = 700. - if log_unit > 0. { log_unit } else { 0. };
        (self.intercept + self.bound() > ceiling).then_some(ceiling)
    }

    fn formula(&self) -> Expr {
        let Frame { offset, center, radius } = &self.frame;
        let widths: Vec<f64> = radius.iter().map(|r| if *r > 1e-10 && *r < 1e10 { *r } else { 1. }).collect();
        let z: Vec<Expr> = (0..self.axes.len())
            .map(|i| {
                let mut v = Expr::sym(self.axes[i]);
                if offset[i] != 0. {
                    v = (v.abs() + Expr::float(offset[i])).log();
                }
                let shifted = v - Expr::float(center[i]);
                let width = radius[i] / widths[i];
                if width == 1. { shifted } else { shifted / Expr::float(width) }
            })
            .collect();
        let t = formula(&z, &widths, &self.terms, self.intercept, &self.beta);
        match self.link {
            Link::Linear => t,
            Link::Square if self.intercept.abs() > self.bound() => Expr::float(self.unit.copysign(self.intercept)) * t.abs().sqrt(),
            Link::Square => Expr::float(self.unit) * (t.sign() * t.abs().sqrt()),
            Link::Log => match self.ceiling() {
                Some(ceiling) => Expr::float(self.unit.copysign(self.first)) * at_most(&t, ceiling).exp(),
                None => scaled_exp(self.unit.copysign(self.first), &t),
            },
            Link::Inverse => Expr::float(self.unit.copysign(self.first)) / at_least(&t, 0.1),
        }
    }

    fn predict(&self, test: &Mat) -> Vec<f64> {
        let Frame { offset, center, radius } = &self.frame;
        let mut t = vec![self.intercept; test.rows()];
        if !self.terms.is_empty() {
            let z = Mat::from_fn(test.rows(), self.axes.len(), |i, j| {
                let v = test[(i, self.axes[j])];
                let v = if offset[j] > 0. { (v.abs() + offset[j]).ln() } else { v };
                (v - center[j]) / radius[j]
            });
            let fitted = columns(&z, &self.terms).matvec(&self.beta);
            t.iter_mut().zip(&fitted).for_each(|(t, f)| *t += f);
        }
        match self.link {
            Link::Linear => {}
            Link::Square => {
                if self.intercept.abs() > self.bound() {
                    let scale = self.unit.copysign(self.intercept);
                    t.iter_mut().for_each(|t| *t = scale * t.abs().sqrt());
                } else {
                    let sign = |t: f64| {
                        if t > 0. {
                            1.
                        } else if t < 0. {
                            -1.
                        } else {
                            t
                        }
                    };
                    t.iter_mut().for_each(|t| *t = self.unit * (sign(*t) * t.abs().sqrt()));
                }
            }
            Link::Log => {
                if let Some(ceiling) = self.ceiling() {
                    t.iter_mut().for_each(|t| *t = if *t > ceiling { ceiling } else { *t });
                }
                let scale = self.unit.copysign(self.first);
                t.iter_mut().for_each(|t| *t = scale * t.exp());
            }
            Link::Inverse => {
                let scale = self.unit.copysign(self.first);
                t.iter_mut().for_each(|t| *t = scale / if *t < 0.1 { 0.1 } else { *t });
            }
        }
        t
    }
}

impl Fitted {
    fn formula(&self) -> Expr {
        match self {
            Fitted::Constant(value) => Expr::float(*value),
            Fitted::Surface(model) => model.formula(),
        }
    }

    fn predict(&self, test: &Mat) -> Vec<f64> {
        match self {
            Fitted::Constant(value) => vec![*value; test.rows()],
            Fitted::Surface(model) => model.predict(test),
        }
    }
}

fn fit_model(x: &Mat, y: &[f64]) -> Result<Fitted, Error> {
    let (n, d) = x.shape();
    if n == 0 || y.len() != n {
        return Err(Error::Shape);
    }
    let cols = x.columns();
    let varies = |c: &[f64]| c.iter().any(|v| *v != c[0]) || c.iter().any(|v| v.is_nan());
    let axes: Vec<usize> = (0..d).filter(|&j| varies(&cols[j]) && !cols[..j].contains(&cols[j])).collect();
    if axes.is_empty() || !varies(y) {
        return Ok(Fitted::Constant(if varies(y) { mean(y) } else { y[0] }));
    }
    if axes.len() > 10 {
        return Err(Error::Shape);
    }
    let x = x.select_cols(&axes);
    let counts: Vec<usize> = axes
        .iter()
        .map(|&j| {
            let mut sorted: Vec<f64> = cols[j].iter().copied().filter(|v| !v.is_nan()).collect();
            let missing = usize::from(sorted.len() < n);
            sorted.sort_by(f64::total_cmp);
            sorted.dedup();
            sorted.len() + missing
        })
        .collect();
    let terms: Vec<Term> = terms(axes.len()).into_iter().filter(|t| t.iter().all(|&(i, k)| k < counts[i])).collect();
    if terms.is_empty() {
        return Err(Error::Degenerate);
    }
    let unit = max_abs(y);
    let scaled: Vec<f64> = y.iter().map(|v| v / unit).collect();
    let responses = responses(&scaled);
    let Selection { frame, response: j, terms, center, mut beta } = select(&x, &terms, &responses)?;
    let link = responses.links[j];
    beta.iter_mut().for_each(|b| *b *= responses.norm[j]);
    let mut intercept = responses.mean[j] - center.iter().zip(&beta).map(|(c, b)| c * b).sum::<f64>();
    if link == Link::Linear {
        beta.iter_mut().for_each(|b| *b *= unit);
        intercept *= unit;
    }
    Ok(Fitted::Surface(Model { axes, link, frame, terms, beta, intercept, unit, first: y[0] }))
}

pub fn fit(x: &Mat, y: &[f64]) -> Result<Expr, Error> {
    Ok(fit_model(x, y)?.formula())
}

pub fn approximate(x: &Mat, y: &[f64]) -> Result<(Expr, f64), Error> {
    let (n, d) = x.shape();
    if !(1..=10).contains(&d) || n < 24 || y.len() != n {
        return Err(Error::Shape);
    }
    if !x.is_finite() || !all_finite(y) {
        return Err(Error::NonFinite);
    }
    let rows = Generator::new(0).choice(n, n.min(512), false);
    let x = x.select_rows(&rows);
    let y: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
    let n = y.len();
    let mut errors = vec![0.; n];
    for fold in 0..3 {
        let (hold, train): (Vec<usize>, Vec<usize>) = (0..n).partition(|i| i % 3 == fold);
        let response: Vec<f64> = train.iter().map(|&i| y[i]).collect();
        let predicted = fit_model(&x.select_rows(&train), &response)?.predict(&x.select_rows(&hold));
        for (&i, p) in hold.iter().zip(&predicted) {
            errors[i] = p - y[i];
        }
    }
    let scale = (n as f64).sqrt();
    let rmse = errors[1..].iter().fold(errors[0] / scale, |total, e| total.hypot(e / scale));
    let floor = f64::MIN_POSITIVE.max(16. * f64::EPSILON * max_abs(&y));
    let error = if !rmse.is_finite() {
        f64::MAX
    } else if rmse > floor {
        rmse
    } else {
        floor
    };
    Ok((fit_model(&x, &y)?.formula(), error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_counts_stay_within_the_column_budget() {
        let counts: Vec<usize> = (1..=10).map(|d| terms(d).len()).collect();
        assert_eq!(counts, [18, 98, 137, 141, 105, 95, 98, 68, 81, 95]);
        assert_eq!(terms(3)[39], vec![(0, 1), (1, 1)]);
    }

    #[test]
    fn legendre_monomials_match_exact_coefficients() {
        assert_eq!(powers(1), [(1, 3f64.sqrt())]);
        let p4 = legendre_monomials(4);
        for (got, want) in p4.iter().zip([1.125, 0., -11.25, 0., 13.125]) {
            assert!((got - want).abs() < 1e-14, "{p4:?}");
        }
    }

    #[test]
    fn clamps_reproduce_maximum_and_minimum_bit_for_bit() {
        let x = Expr::sym(0);
        let t = &x * Expr::float(2.) + Expr::float(0.5);
        let (low, high) = (at_least(&t, 0.1), at_most(&t, 693.7));
        for v in [-5., -1e30, 0.3, 346.5, 500., 1e30, 1e-300, 0.1234567, -0.25, 346.75] {
            let value: f64 = 2. * v + 0.5;
            assert_eq!(low.eval_at(&[v]), value.max(0.1), "Max at {v}");
            assert_eq!(high.eval_at(&[v]), value.min(693.7), "Min at {v}");
        }
        for v in [-0.2, (-0.2f64).next_up(), (-0.2f64).next_down(), 346.6, 346.6f64.next_down(), 346.6f64.next_up()] {
            let value: f64 = 2. * v + 0.5;
            assert!((low.eval_at(&[v]) - value.max(0.1)).abs() <= 2e-16 * value.max(0.1), "Max at {v}");
            assert!((high.eval_at(&[v]) - value.min(693.7)).abs() <= 2e-16 * value.min(693.7), "Min at {v}");
        }
        assert!(low.eval_at(&[f64::NAN]).is_nan() && high.eval_at(&[f64::NAN]).is_nan());
        assert_eq!(low.eval_at(&[f64::INFINITY]), f64::INFINITY);
        assert_eq!(high.eval_at(&[f64::NEG_INFINITY]), f64::NEG_INFINITY);
        assert_eq!(at_least(&Expr::float(-3.), 0.1), Expr::float(0.1));
    }
}
