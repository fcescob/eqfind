use eqfind_core::expr::limit_denominator;
use eqfind_core::iter::combinations;
use eqfind_core::linalg::{argmax, argpartition, dot, lstsq, mean, median, pairwise_sum, ptp};
use eqfind_core::{Columns, Expr, Mat, Num};
use eqfind_pursuit::Library;

use crate::PhaseError;
use crate::phase_solve::solve_inner;
use crate::support::{argsort, max, min, np_round, py_max, rowdot};
use crate::terms::{add_args, factor_terms};

type Flow = Result<bool, PhaseError>;

type Key = Vec<(usize, i64)>;

fn number(v: f64) -> Result<Expr, PhaseError> {
    if !v.is_finite() {
        return Err(PhaseError::not_finite(v));
    }
    if let Some(n) = limit_denominator(v, 10_000)
        && !n.is_zero()
        && (n.to_f64() - v).abs() < 1e-9 * v.abs()
    {
        return Ok(Expr::num(Num::Rat(n)));
    }
    Ok(Expr::float(v))
}

fn linear(label: &dyn Fn(usize) -> Expr, ix: &[usize], b: &[f64]) -> Result<Expr, PhaseError> {
    let mut total = Expr::zero();
    for (&j, &c) in ix.iter().zip(b) {
        if c != 0. {
            total = &total + &(&number(c)? * &label(j));
        }
    }
    Ok(total)
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn length(v: &[f64], squares: &mut Vec<f64>) -> f64 {
    squares.clear();
    squares.extend(v.iter().map(|a| a * a));
    pairwise_sum(squares).sqrt()
}

fn normal(a: &mut Mat) -> Vec<f64> {
    let mut squares = Vec::with_capacity(a.cols());
    (0..a.rows())
        .map(|i| {
            let row = a.row_mut(i);
            let size = length(row, &mut squares);
            if size > 0. && size.is_finite() {
                row.iter_mut().for_each(|v| *v /= size);
            } else {
                row.fill(0.);
            }
            size
        })
        .collect()
}

fn reject(row: &mut [f64], f: &[f64]) {
    let along = rowdot(row, f);
    row.iter_mut().zip(f).for_each(|(v, e)| *v -= along * e);
}

fn power(x: f64, e: i64) -> f64 {
    match e {
        1 => x,
        2 => x * x,
        -1 => 1. / x,
        e => x.powf(e as f64),
    }
}

fn magnitudes(v: &[f64]) -> Vec<f64> {
    v.iter().map(|a| a.abs()).collect()
}

fn argmax_abs(v: &[f64]) -> usize {
    argmax(&magnitudes(v))
}

fn unit_columns(a: &Mat, pairwise: bool) -> Option<(Mat, Vec<f64>)> {
    let (n, k) = a.shape();
    let sizes: Vec<f64> = if pairwise {
        let mut squares = Vec::with_capacity(n);
        (0..k).map(|j| length(&a.col(j), &mut squares)).collect()
    } else {
        column_norms(a)
    };
    if sizes.iter().any(|s| *s == 0. || !s.is_finite()) {
        return None;
    }
    Some((Mat::from_fn(n, k, |i, j| a[(i, j)] / sizes[j]), sizes))
}

fn column_norms(a: &Mat) -> Vec<f64> {
    let mut squares = vec![0.; a.cols()];
    for row in a.row_iter() {
        squares.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
    }
    squares.iter().map(|s| s.sqrt()).collect()
}

fn refit(a: &Mat, y: &[f64], pairwise: bool) -> Result<Option<Vec<f64>>, PhaseError> {
    let Some((scaled, sizes)) = unit_columns(a, pairwise) else { return Ok(None) };
    let mut b = lstsq(&scaled, y, Some(1e-11))?.x;
    let top = max(&magnitudes(&b));
    for (v, s) in b.iter_mut().zip(&sizes) {
        if v.abs() < 1e-10 * top {
            *v = 0.;
        }
        *v /= s;
    }
    Ok(Some(b))
}

#[derive(Clone, Copy)]
enum Name {
    One,
    Input(usize),
    Sin(usize),
    Cos(usize),
    Log(usize, bool),
    Sum(usize, usize),
    Difference(usize, usize),
    Product(usize, usize),
}

#[derive(Clone, Copy)]
enum Inner {
    Log,
    Sqrt,
    Reciprocal,
    Sin,
    Cos,
}

#[derive(Clone, Copy)]
enum Label {
    Root { i: usize, j: usize, p: i64, negative: bool, inverse: bool },
    Nested { i: usize, magnitude: bool, inner: Inner, j: usize, join: u8, cosine: bool },
}

struct Factors<'a> {
    lib: &'a Library,
    f: Mat,
    names: Vec<Name>,
    base: Vec<usize>,
    labels: Vec<Label>,
    gates: Mat,
    scale: Vec<f64>,
    mult: Mat,
    den: Mat,
}

impl<'a> Factors<'a> {
    fn new(lib: &'a Library) -> Factors<'a> {
        let (n, d) = lib.x.shape();
        let columns = lib.x.columns();
        let mut f: Vec<Vec<f64>> = vec![vec![1.; n]];
        f.extend(columns.iter().cloned());
        let mut names = vec![Name::One];
        names.extend((0..d).map(Name::Input));
        let mut nested: Vec<Vec<f64>> = Vec::new();
        let mut waves: Vec<Label> = Vec::new();
        for (i, v) in columns.iter().enumerate() {
            let magnitude = !(min(v) >= 0.);
            let log: Vec<f64> = v.iter().map(|a| a.abs().ln()).collect();
            let sin: Vec<f64> = v.iter().map(|a| a.sin()).collect();
            let cos: Vec<f64> = v.iter().map(|a| a.cos()).collect();
            f.extend([sin.clone(), cos.clone(), log.clone()]);
            names.extend([Name::Sin(i), Name::Cos(i), Name::Log(i, magnitude)]);
            let inner = [
                (log, Inner::Log),
                (v.iter().map(|a| a.abs().sqrt()).collect(), Inner::Sqrt),
                (v.iter().map(|a| 1. / a).collect(), Inner::Reciprocal),
                (sin, Inner::Sin),
                (cos, Inner::Cos),
            ];
            for (w, kind) in &inner {
                for (j, b) in columns.iter().enumerate().filter(|(j, _)| *j != i) {
                    for join in 0..3u8 {
                        let h = w.iter().zip(b).map(|(p, q)| match join {
                            0 => p + q,
                            1 => p - q,
                            _ => p * q,
                        });
                        nested.push(h.clone().map(f64::sin).collect());
                        nested.push(h.map(f64::cos).collect());
                        for cosine in [false, true] {
                            waves.push(Label::Nested { i, magnitude, inner: *kind, j, join, cosine });
                        }
                    }
                }
            }
        }
        for pair in combinations(d, 2) {
            let (i, j) = (pair[0], pair[1]);
            let (a, b) = (&columns[i], &columns[j]);
            f.push(a.iter().zip(b).map(|(p, q)| p + q).collect());
            f.push(a.iter().zip(b).map(|(p, q)| p - q).collect());
            f.push(a.iter().zip(b).map(|(p, q)| p * q).collect());
            names.extend([Name::Sum(i, j), Name::Difference(i, j), Name::Product(i, j)]);
        }
        let mut classes: Vec<(Vec<bool>, Vec<usize>)> = Vec::new();
        let mut roots: Vec<Vec<f64>> = Vec::new();
        let mut labels: Vec<Label> = Vec::new();
        for (i, v) in f.iter().enumerate() {
            if !v.iter().all(|a| a.is_finite() && *a != 0.) {
                continue;
            }
            let pattern: Vec<bool> = v.iter().map(|a| (*a < 0.) == (v[0] < 0.)).collect();
            let class = classes.iter().position(|c| c.0 == pattern).unwrap_or_else(|| {
                classes.push((pattern, Vec::new()));
                classes.len() - 1
            });
            for &j in classes[class].1.iter().take(3) {
                let negative = v[0].is_sign_negative() != f[j][0].is_sign_negative();
                let orientation = if negative { -1. } else { 1. };
                let exponents: &[i64] = if j != 0 { &[1, -1] } else { &[1] };
                for &p in exponents {
                    let root: Vec<f64> = v.iter().zip(&f[j]).map(|(a, b)| (orientation * a * power(*b, p)).sqrt()).collect();
                    let inverse: Vec<f64> = root.iter().map(|r| 1. / r).collect();
                    roots.extend([root, inverse]);
                    for inverse in [false, true] {
                        labels.push(Label::Root { i, j, p, negative, inverse });
                    }
                }
            }
            classes[class].1.push(i);
            if roots.len() >= 80 {
                break;
            }
        }
        let base: Vec<usize> = (0..lib.cubic).chain(lib.extras.iter().copied()).collect();
        labels.extend(waves);
        let den = lib.bank.select_rows(&base);
        let mut gates = Mat::zeros(base.len() + roots.len() + nested.len(), n);
        gates.as_mut_slice()[..base.len() * n].copy_from_slice(den.as_slice());
        for (row, values) in roots.iter().chain(&nested).enumerate() {
            gates.row_mut(base.len() + row).copy_from_slice(values);
        }
        let scale = normal(&mut gates);
        let extra = f.len() - (d + 1);
        let mut mult = Mat::zeros(lib.cubic + extra, n);
        mult.as_mut_slice()[..lib.cubic * n].copy_from_slice(&lib.bank.as_slice()[..lib.cubic * n]);
        for (row, values) in f[d + 1..].iter().enumerate() {
            mult.row_mut(lib.cubic + row).copy_from_slice(values);
        }
        Factors { lib, f: Mat::from_rows(&f), names, base, labels, gates, scale, mult, den }
    }

    fn atom(&self, i: usize) -> Expr {
        self.lib.linear_expr(&[(i, 1.)])
    }

    fn name(&self, i: usize) -> Expr {
        let s = &self.lib.s;
        match self.names[i] {
            Name::One => Expr::one(),
            Name::Input(i) => s[i].clone(),
            Name::Sin(i) => s[i].sin(),
            Name::Cos(i) => s[i].cos(),
            Name::Log(i, magnitude) => (if magnitude { s[i].abs() } else { s[i].clone() }).log(),
            Name::Sum(i, j) => &s[i] + &s[j],
            Name::Difference(i, j) => &s[i] - &s[j],
            Name::Product(i, j) => &s[i] * &s[j],
        }
    }

    fn gate(&self, i: usize) -> Expr {
        if i < self.base.len() {
            return self.atom(self.base[i]);
        }
        let s = &self.lib.s;
        match self.labels[i - self.base.len()] {
            Label::Root { i, j, p, negative, inverse } => {
                let first = self.name(i);
                let radicand = &(if negative { -&first } else { first }) * &self.name(j).powi(p);
                if inverse { radicand.sqrt().recip() } else { radicand.sqrt() }
            }
            Label::Nested { i, magnitude, inner, j, join, cosine } => {
                let t = &s[i];
                let u = if magnitude { t.abs() } else { t.clone() };
                let l = match inner {
                    Inner::Log => u.log(),
                    Inner::Sqrt => u.sqrt(),
                    Inner::Reciprocal => t.recip(),
                    Inner::Sin => t.sin(),
                    Inner::Cos => t.cos(),
                };
                let arg = match join {
                    0 => &l + &s[j],
                    1 => &l - &s[j],
                    _ => &l * &s[j],
                };
                if cosine { arg.cos() } else { arg.sin() }
            }
        }
    }

    fn value(&self, i: usize) -> Vec<f64> {
        self.gates.row(i).iter().map(|v| v * self.scale[i]).collect()
    }

    fn factor(&self, i: usize) -> Expr {
        if i < self.lib.cubic { self.atom(i) } else { self.name(i - self.lib.cubic + self.lib.s.len() + 1) }
    }

    fn gauges(&self, z: &[f64]) -> Result<Vec<(Key, Vec<f64>)>, PhaseError> {
        let n = z.len();
        let mut out = vec![(Key::new(), z.to_vec())];
        let top = max(&magnitudes(z));
        let live: Vec<usize> = (0..n).filter(|&k| z[k].abs() > 1e-100 * top).collect();
        if live.len() < 16.max(n / 2) {
            return Ok(out);
        }
        let mut f = Mat::from_fn(self.f.rows(), live.len(), |i, k| self.f[(i, live[k])].abs().ln());
        for i in 0..f.rows() {
            let row = f.row_mut(i);
            let center = mean(row);
            row.iter_mut().for_each(|v| *v -= center);
        }
        let mut g = f.clone();
        normal(&mut g);
        let mut u: Vec<f64> = live.iter().map(|&k| z[k].abs().ln()).collect();
        let center = mean(&u);
        u.iter_mut().for_each(|v| *v -= center);
        let mut r = u.clone();
        let mut ids: Vec<usize> = Vec::new();
        let mut seen: Vec<Key> = Vec::new();
        for _ in 0..5 {
            let j = argmax_abs(&g.matvec(&r));
            if j == 0 || ids.contains(&j) {
                break;
            }
            ids.push(j);
            let a = Mat::from_fn(live.len(), ids.len(), |k, c| f[(ids[c], k)]);
            let b = lstsq(&a, &u, Some(1e-9))?.x;
            if b[b.len() - 1].abs() < 0.34 || max(&magnitudes(&b)) > 8. {
                break;
            }
            r = a.matvec(&b).iter().zip(&u).map(|(p, t)| t - p).collect();
            let powers: Key = ids.iter().zip(&b).filter(|(_, c)| c.abs() > 0.5).map(|(&i, c)| (i, c.round_ties_even() as i64)).collect();
            for subset in [&powers[..], &powers[powers.len().min(1)..]] {
                if subset.is_empty() || seen.iter().any(|k| k == subset) {
                    continue;
                }
                seen.push(subset.to_vec());
                let gauge: Vec<f64> = (0..n).map(|k| subset.iter().fold(1., |acc, &(i, p)| acc * power(self.f[(i, k)], p))).collect();
                if gauge.iter().all(|v| v.is_finite() && *v != 0.) {
                    out.push((subset.to_vec(), z.iter().zip(&gauge).map(|(a, b)| a / b).collect()));
                }
            }
        }
        Ok(out)
    }

    fn product(&self, key: &[(usize, i64)]) -> Expr {
        key.iter().fold(Expr::one(), |acc, &(i, p)| &acc * &self.name(i).powi(p))
    }
}

#[allow(clippy::too_many_arguments)]
fn pursue(
    t: &[f64],
    mult: &Mat,
    atoms: &Mat,
    weight: &[f64],
    fixed: &[&[f64]],
    depth: usize,
    other: usize,
    sink: &mut dyn FnMut(usize, &[usize], &[f64]) -> Flow,
) -> Flow {
    let n = t.len();
    let (count, width) = (mult.rows(), atoms.rows());
    let mut d = Mat::from_fn(width, n, |i, k| weight[k] * atoms[(i, k)]);
    normal(&mut d);
    let dt = d.t();
    let scaled: Vec<f64> = weight.iter().zip(t).map(|(w, v)| w * v).collect();
    let target = Mat::from_fn(count, n, |j, k| scaled[k] * mult[(j, k)]);
    let mut r = target.clone();
    let mag = normal(&mut r);
    let mut rows: Vec<usize> = (0..count).collect();
    let mut energy = Mat::filled(count, width, 1.);
    if other != 0 {
        for j in 0..count {
            energy[(j, j + other)] = 0.;
        }
    }
    let spend = |energy: &mut Mat, v: &Mat| {
        let shadow = v.matmul(&dt);
        energy.as_mut_slice().iter_mut().zip(shadow.as_slice()).for_each(|(e, s)| *e -= s * s);
    };
    let mut q: Vec<Mat> = Vec::new();
    let mut chosen: Vec<Vec<usize>> = Vec::new();
    for h in fixed {
        let column: Vec<f64> = weight.iter().zip(*h).map(|(w, v)| w * v).collect();
        let mut v = Mat::from_fn(count, n, |j, k| column[k] * mult[(j, k)]);
        for f in &q {
            for j in 0..count {
                reject(v.row_mut(j), f.row(j));
            }
        }
        normal(&mut v);
        for j in 0..count {
            reject(r.row_mut(j), v.row(j));
        }
        spend(&mut energy, &v);
        q.push(v);
    }
    for step in 0..=depth {
        let loss: Vec<f64> = r.row_iter().map(|row| rowdot(row, row)).collect();
        for i in (0..rows.len()).filter(|&i| loss[i] < 1e-14).take(4) {
            let j = rows[i];
            if mag[j] == 0. || !mag[j].is_finite() {
                continue;
            }
            let ix: Vec<usize> = chosen.iter().map(|k| k[i]).collect();
            let terms = fixed.len() + ix.len();
            let panel = Mat::from_fn(n, terms, |k, c| if c < fixed.len() { fixed[c][k] * mult[(j, k)] } else { atoms[(ix[c - fixed.len()], k)] });
            let weighted = Mat::from_fn(n, terms, |k, c| weight[k] * panel[(k, c)]);
            let Some(b) = refit(&weighted, target.row(j), false)? else { continue };
            let miss: Vec<f64> = panel.matvec(&b).iter().zip(weight).zip(target.row(j)).map(|((p, w), v)| w * p - v).collect();
            if norm(&miss) <= 1e-7 * mag[j] && sink(j, &ix, &b)? {
                return Ok(true);
            }
        }
        if step == depth {
            break;
        }
        let mut score = r.matmul(&dt);
        score.as_mut_slice().iter_mut().zip(energy.as_slice()).for_each(|(s, e)| *s = *s * *s / if *e > 1e-10 { *e } else { f64::INFINITY });
        if other != 0 && step == 0 {
            for i in 0..rows.len() {
                score.row_mut(i)[other..].fill(0.);
            }
        }
        let ix: Vec<usize> = score.row_iter().map(argmax).collect();
        let gain: Vec<f64> = ix.iter().enumerate().map(|(i, &a)| score[(i, a)]).collect();
        let mut keep: Vec<usize> = (0..rows.len()).filter(|&i| loss[i] > 1e-14 && gain[i] > 0.075 * loss[i]).collect();
        if keep.is_empty() {
            break;
        }
        if keep.len() > 24 {
            let ratio: Vec<f64> = keep.iter().map(|&i| -gain[i] / loss[i]).collect();
            keep = argsort(&ratio).into_iter().take(24).map(|o| keep[o]).collect();
        }
        rows = keep.iter().map(|&i| rows[i]).collect();
        r = r.select_rows(&keep);
        energy = energy.select_rows(&keep);
        q = q.iter().map(|f| f.select_rows(&keep)).collect();
        chosen = chosen.iter().map(|f| keep.iter().map(|&i| f[i]).collect()).collect();
        let picked: Vec<usize> = keep.iter().map(|&i| ix[i]).collect();
        let mut v = d.select_rows(&picked);
        chosen.push(picked);
        for f in &q {
            for i in 0..rows.len() {
                reject(v.row_mut(i), f.row(i));
            }
        }
        normal(&mut v);
        for i in 0..rows.len() {
            reject(r.row_mut(i), v.row(i));
        }
        spend(&mut energy, &v);
        q.push(v);
    }
    Ok(false)
}

struct Shift {
    terms: Vec<(usize, f64)>,
    z: Vec<f64>,
}

fn shifts(lib: &Library, y: &[f64]) -> Vec<Shift> {
    let bank = &lib.bank;
    let n = y.len();
    let mut out = Vec::new();
    let mut u = y.to_vec();
    let mut terms: Vec<(usize, f64)> = Vec::new();
    let mut squares = Vec::with_capacity(n);
    let mut row = vec![0.; n];
    for _ in 0..3 {
        let s = median(&magnitudes(&u));
        if s == 0. {
            break;
        }
        let w: Vec<f64> = u.iter().map(|v| 1. / v.hypot(s)).collect();
        let weighted: Vec<f64> = u.iter().zip(&w).map(|(a, b)| a * b).collect();
        let mut sizes = Vec::with_capacity(bank.rows());
        let mut score = Vec::with_capacity(bank.rows());
        for values in bank.row_iter() {
            row.iter_mut().zip(values).zip(&w).for_each(|((o, v), w)| *o = v * w);
            let size = length(&row, &mut squares);
            let usable = size > 0. && size.is_finite();
            if usable {
                row.iter_mut().for_each(|v| *v /= size);
            }
            score.push(if usable { dot(&row, &weighted) } else { 0. });
            sizes.push(size);
        }
        let mut ids = argsort(&score.iter().map(|v| -v.abs()).collect::<Vec<_>>());
        ids.truncate(16);
        let vals = bank.select_rows(&ids);
        let mut c: Vec<f64> = ids.iter().map(|&i| score[i] / sizes[i]).collect();
        for _ in 0..4 {
            for (k, c) in c.iter_mut().enumerate() {
                let values = vals.row(k);
                let r: Vec<f64> = u.iter().zip(values).map(|(a, v)| a - *c * v).collect();
                let spread = median(&magnitudes(&r));
                let wt: Vec<f64> = r.iter().map(|v| 1. / v.hypot(spread)).collect();
                let v: Vec<f64> = wt.iter().zip(values).map(|(a, b)| a * b).collect();
                let right: Vec<f64> = u.iter().zip(&wt).map(|(a, b)| a * b).collect();
                *c = rowdot(&v, &right) / rowdot(&v, &v);
            }
        }
        let snapped: Vec<f64> = c
            .iter()
            .map(|c| {
                let whole = c.round_ties_even();
                if (c - whole).abs() < 0.12 && c.abs() > 0.5 { whole } else { np_round(*c, 2) }
            })
            .collect();
        let signs: Vec<f64> = ids.iter().map(|&i| crate::support::sign(score[i])).collect();
        let b = [signs, snapped];
        let left = |i: usize, j: usize| -> Vec<f64> { u.iter().zip(vals.row(j)).map(|(a, v)| a - b[i][j] * v).collect() };
        let mut best = (0, 0, f64::INFINITY);
        let mut seen = false;
        for (i, weights) in b.iter().enumerate() {
            for j in 0..weights.len() {
                let quality = median(&magnitudes(&left(i, j))) / s;
                let quality = if quality.is_finite() { quality } else { f64::INFINITY };
                if !seen || quality < best.2 {
                    best = (i, j, quality);
                    seen = true;
                }
            }
        }
        let (i, j, quality) = best;
        if terms.is_empty() && quality > 0.45 && max(&magnitudes(y)) > 6. * s {
            let short: Vec<usize> = (0..lib.carriers).chain(lib.extras.iter().copied()).collect();
            let rem = |h: usize| -> Vec<f64> {
                let block = bank.row(short[h % short.len()]);
                if h < short.len() { y.iter().zip(block).map(|(a, v)| a - v).collect() } else { y.iter().zip(block).map(|(a, v)| a + v).collect() }
            };
            let loss: Vec<f64> = (0..2 * short.len()).map(|h| median(&magnitudes(&rem(h)))).collect();
            for &h in argsort(&loss).iter().take(2) {
                if loss[h] > 0.9 * s {
                    break;
                }
                let term = (short[h % short.len()], if h < short.len() { 1. } else { -1. });
                if term != (ids[j], b[i][j]) {
                    out.push(Shift { terms: vec![term], z: rem(h) });
                }
            }
        }
        if quality > 0.65 {
            break;
        }
        u = left(i, j);
        terms.push((ids[j], b[i][j]));
        out.push(Shift { terms: terms.clone(), z: u.clone() });
    }
    out.push(Shift { terms: Vec::new(), z: y.to_vec() });
    out
}

struct Chart {
    terms: Vec<(usize, f64)>,
    key: Key,
    e: i64,
    polarity: i64,
    u: Vec<f64>,
}

fn charts(pool: &Factors, shifts: &[Shift]) -> Result<Vec<Chart>, PhaseError> {
    let mut out = Vec::new();
    for shift in shifts {
        for (key, t) in pool.gauges(&shift.z)? {
            let (lo, hi) = (min(&t), max(&t));
            let orders: &[i64] = if lo * hi > 0. { &[1, 2, 3, 4] } else { &[1, 3] };
            for &p in orders {
                let polarity = if hi < 0. && p % 2 == 0 { -1 } else { 1 };
                for e in [p, -p] {
                    let u: Vec<f64> = if e == 1 { t.clone() } else { t.iter().map(|v| power(*v, e)).collect() };
                    let middle = median(&magnitudes(&u));
                    if u.iter().all(|v| v.is_finite()) && 1e-70 < middle && middle < 1e70 {
                        out.push(Chart { terms: shift.terms.clone(), key: key.clone(), e, polarity, u });
                    }
                }
            }
        }
    }
    Ok(out)
}

fn restore(pool: &Factors, chart: &Chart, a: &Expr) -> Expr {
    let a = if chart.e.abs() == 3 {
        &a.sign() * &a.abs().powr(1, i128::from(chart.e))
    } else {
        let root = a.powr(1, i128::from(chart.e));
        if chart.polarity < 0 { -&root } else { root }
    };
    &pool.lib.linear_expr(&chart.terms) + &(&pool.product(&chart.key) * &a)
}

fn bounded(pool: &Factors, charts: &[Chart], seeds: &[Expr], sink: &mut dyn FnMut(Expr) -> Flow) -> Flow {
    let bound = 1. + 1e-10;
    let mut signals: Vec<(&Chart, Expr, Vec<f64>)> = Vec::new();
    for chart in charts.iter().filter(|c| c.e == 1) {
        let t = &chart.u;
        let n = t.len();
        let peak = max(&magnitudes(t));
        let gauged = !chart.key.is_empty();
        if gauged && (0.99..=1. + 1e-9).contains(&peak) {
            signals.push((chart, Expr::zero(), t.clone()));
        }
        if gauged || peak < 2. {
            continue;
        }
        let mut keep: Vec<usize> = (0..pool.gates.rows()).collect();
        let mut extreme = argpartition(&t.iter().map(|v| -v.abs()).collect::<Vec<_>>(), 8);
        extreme.truncate(8);
        let every: Vec<usize> = (0..n).collect();
        let (mut lo, mut hi, mut good) = (Vec::new(), Vec::new(), Vec::new());
        for rows in [&extreme, &every] {
            lo.clear();
            hi.clear();
            good.clear();
            for (at, &gate) in keep.iter().enumerate() {
                let g = pool.gates.row(gate);
                let (mut below, mut above, mut impossible) = (f64::NEG_INFINITY, f64::INFINITY, false);
                for &row in rows {
                    let center = if g[row] != 0. { t[row] / g[row] } else { 0. };
                    let width = bound / g[row].abs();
                    let (first, last) = (center - width, center + width);
                    below = if first.is_nan() || below.is_nan() { f64::NAN } else { below.max(first) };
                    above = if last.is_nan() || above.is_nan() { f64::NAN } else { above.min(last) };
                    impossible |= g[row] == 0. && t[row].abs() > bound;
                }
                lo.push(below);
                hi.push(above);
                if below <= above && !impossible {
                    good.push(at);
                }
            }
            keep = good.iter().map(|&at| keep[at]).collect();
            if keep.is_empty() {
                break;
            }
        }
        for (&j, &i) in good.iter().zip(&keep) {
            let (low, high) = (lo[j] / pool.scale[i], hi[j] / pool.scale[i]);
            let mid = (low + high) * 0.5;
            if high - low > 0.02 * mid.abs() || !(0. < mid.abs() && mid.abs() < 1e100) {
                continue;
            }
            for root in [1i128, 2] {
                let raised = if root == 1 { mid.abs() } else { mid.abs().powf(2.) };
                let Some(ratio) = limit_denominator(raised, 64) else { return Err(PhaseError::not_finite(raised)) };
                let size = if root == 1 { ratio.to_f64() } else { ratio.to_f64().powf(0.5) };
                let b = crate::support::sign(mid) * size;
                if low <= b && b <= high {
                    let u: Vec<f64> = t.iter().zip(pool.value(i)).map(|(a, g)| a - b * g).collect();
                    if py_max(min(&u), -max(&u)) < -0.97 {
                        let a = Expr::num(Num::Rat(ratio)).powr(1, root);
                        signals.push((chart, &(if mid < 0. { -&a } else { a }) * &pool.gate(i), u));
                    }
                    break;
                }
            }
        }
    }
    let mut tried: Vec<(&[(usize, f64)], &[(usize, i64)], &Expr)> = Vec::new();
    for (chart, offset, u) in &signals {
        let name = (&chart.terms[..], &chart.key[..], offset);
        if tried.contains(&name) {
            continue;
        }
        tried.push(name);
        for wave in solve_inner(&pool.lib.x, u, seeds)? {
            if sink(restore(pool, chart, &(offset + &wave)))? {
                return Ok(true);
            }
        }
        if tried.len() == 2 {
            break;
        }
    }
    Ok(false)
}

fn dominant(pool: &Factors, charts: &[Chart]) -> Vec<(usize, usize, f64)> {
    let (count, n) = (charts.len(), pool.gates.cols());
    let scales: Vec<f64> = charts.iter().map(|c| median(&magnitudes(&c.u))).collect();
    let t = Mat::from_fn(count, n, |j, k| charts[j].u[k]);
    let w = Mat::from_fn(count, n, |j, k| 1. / t[(j, k)].hypot(scales[j]));
    let x = Mat::from_fn(count, n, |j, k| t[(j, k)] * w[(j, k)]);
    let gt = pool.gates.t();
    let denom = w.map(|v| v * v).matmul(&gt.map(|v| v * v));
    let clipped = Mat::from_fn(count, n, |j, k| w[(j, k)] * x[(j, k)]).matmul(&gt);
    let plain = t.matmul(&gt);
    let mut squares = Vec::with_capacity(n);
    let mut candidates: Vec<(f64, usize, usize, f64)> = Vec::new();
    for j in 0..count {
        let energy = rowdot(x.row(j), x.row(j));
        let size = length(t.row(j), &mut squares);
        let corr: Vec<f64> = (0..pool.gates.rows())
            .map(|i| {
                let clip = clipped[(j, i)].abs() / (denom[(j, i)] * energy).sqrt();
                let clip = if clip.is_finite() { clip } else { 0. };
                let bulk = plain[(j, i)].abs() / size;
                clip.max(if bulk > 0.91 { bulk } else { 0. })
            })
            .collect();
        if !(max(&corr) > 0.66) {
            continue;
        }
        let order = argsort(&corr.iter().map(|v| -v).collect::<Vec<_>>());
        for &i in order.iter().take(2) {
            if corr[i] < 0.66 {
                break;
            }
            let g = pool.value(i);
            let mut wt = w.row(j).to_vec();
            let (mut b, mut loss) = (f64::NAN, f64::NAN);
            for _ in 0..4 {
                let f: Vec<f64> = g.iter().zip(&wt).map(|(a, b)| a * b).collect();
                let right: Vec<f64> = t.row(j).iter().zip(&wt).map(|(a, b)| a * b).collect();
                b = dot(&f, &right) / dot(&f, &f);
                let residual: Vec<f64> = t.row(j).iter().zip(&g).map(|(a, g)| a - b * g).collect();
                loss = median(&magnitudes(&residual)) / scales[j];
                if loss < 1e-9 {
                    break;
                }
                let floor = loss * scales[j];
                wt = residual.iter().map(|v| 1. / v.hypot(floor)).collect();
            }
            if loss < 0.56 {
                candidates.push((loss, j, i, b));
            }
        }
    }
    let rank = |c: &(f64, usize, usize, f64)| c.0 + 0.12 * (charts[c.1].e.abs() - 1) as f64;
    candidates.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
    candidates.into_iter().take(10).map(|(_, j, i, b)| (j, i, b)).collect()
}

fn decode(pool: &Factors, t: &[f64], i: usize, b: f64, sink: &mut dyn FnMut(Expr) -> Flow) -> Flow {
    let n = t.len();
    let g = pool.value(i);
    let residual: Vec<f64> = t.iter().zip(&g).map(|(a, g)| a - b * g).collect();
    let floor = py_max(median(&magnitudes(&residual)), 1e-10 * median(&magnitudes(t)));
    let weight: Vec<f64> = residual.iter().map(|v| 1. / v.hypot(floor)).collect();
    let bank = &pool.lib.bank;
    let plain = pool.den.rows();
    let d = Mat::from_fn(plain + pool.lib.cubic, n, |r, k| if r < plain { pool.den[(r, k)] } else { g[k] * bank[(r - plain, k)] });
    let nonzero = |j: usize| pool.mult.row(j).iter().all(|v| *v != 0.);
    let label = |j: usize| if j < plain { pool.gate(j) } else { &pool.gate(i) * &pool.atom(j - plain) };
    let stopped = pursue(t, &pool.mult, &d, &weight, &[&g], 5, 0, &mut |j, ix, beta| {
        if !nonzero(j) {
            return Ok(false);
        }
        let den = pool.factor(j);
        let num = &(&(&number(beta[0])? * &pool.gate(i)) * &den) + &linear(&label, ix, &beta[1..])?;
        sink(&num / &den)
    })?;
    if stopped {
        return Ok(true);
    }
    let squared: Vec<f64> = t.iter().map(|v| v * v).collect();
    let heavier: Vec<f64> = weight.iter().map(|v| v * v).collect();
    let cross: Vec<f64> = t.iter().zip(&g).map(|(a, b)| a * b).collect();
    let square: Vec<f64> = g.iter().map(|v| v * v).collect();
    pursue(&squared, &pool.mult, &pool.den, &heavier, &[&cross, &square], 5, 0, &mut |j, ix, beta| {
        if !nonzero(j) {
            return Ok(false);
        }
        let a = beta[0] / 2.;
        let z: Vec<f64> = t.iter().zip(&g).map(|(v, g)| v - a * g).collect();
        let (lo, hi) = (min(&z), max(&z));
        if lo < 0. && 0. < hi {
            return Ok(false);
        }
        let coef = beta[1] + a * a;
        let mut rad = &linear(&|k| pool.gate(k), ix, &beta[2..])? / &pool.factor(j);
        if coef.abs() > 1e-9 * py_max(a * a, beta[1].abs()) {
            rad = &rad + &(&number(coef)? * &pool.gate(i).powi(2));
        }
        let root = rad.sqrt();
        sink(&(&number(a)? * &pool.gate(i)) + &(if hi > 0. { root } else { -&root }))
    })
}

fn interior(lib: &Library, env: &[f64], target: &[f64], lead: &[f64], mask: &[bool], sink: &mut dyn FnMut(bool, Expr) -> Flow) -> Flow {
    let inside: Vec<usize> = (0..mask.len()).filter(|&r| mask[r]).collect();
    let gap: Vec<f64> = inside.iter().map(|&r| target[r] - lead[r]).collect();
    if norm(&gap) <= 1e-8 * norm(&inside.iter().map(|&r| target[r]).collect::<Vec<_>>()) {
        return sink(false, Expr::zero());
    }
    for shared in [true, false] {
        let live: Vec<usize> = inside.iter().copied().filter(|&r| !shared || lead[r] != 0.).collect();
        if live.len() < 12 {
            continue;
        }
        let z: Vec<f64> = live.iter().map(|&r| (target[r] - lead[r]) / (env[r] * if shared { lead[r] } else { 1. })).collect();
        if !z.iter().all(|v| v.is_finite()) {
            continue;
        }
        let size = norm(&z);
        for width in [lib.carriers, lib.cubic] {
            if width as f64 > live.len() as f64 * 0.7 {
                break;
            }
            let panel = Mat::from_fn(live.len(), width, |r, c| lib.bank[(c, live[r])]);
            let Some(b) = refit(&panel, &z, false)? else { continue };
            let miss: Vec<f64> = panel.matvec(&b).iter().zip(&z).map(|(p, v)| v - p).collect();
            if norm(&miss) > 1e-6 * size {
                continue;
            }
            let sizes = column_norms(&panel);
            let active: Vec<usize> = (0..width).filter(|&c| b[c].abs() * sizes[c] > 1e-7 * size).collect();
            if active.is_empty() {
                continue;
            }
            if let Some(b) = refit(&panel.select_cols(&active), &z, true)?
                && sink(shared, linear(&|i| lib.linear_expr(&[(i, 1.)]), &active, &b)?)?
            {
                return Ok(true);
            }
            break;
        }
    }
    Ok(false)
}

fn tail_roots(lib: &Library, ids: &[usize], atoms: &Mat, expr: &dyn Fn(usize) -> Expr, v: &[f64], sink: &mut dyn FnMut(&[f64], Expr) -> Flow) -> Flow {
    if !v.iter().all(|a| a.is_finite()) || (min(v) < 0. && 0. < max(v)) {
        return Ok(false);
    }
    let one = vec![1.; v.len()];
    let rows = lib.bank.cols();
    for p in [1i64, 2, 3] {
        let raised: Vec<f64> = v.iter().map(|a| power(*a, p)).collect();
        let scaled = Mat::from_fn(atoms.rows(), atoms.cols(), |i, c| raised[c] * atoms[(i, c)]);
        let stopped = pursue(&one, atoms, &scaled, &one, &[], 3, 0, &mut |i, ix, b| {
            let ratio: Vec<f64> = (0..rows).map(|r| lib.bank[(ids[i], r)] / ix.iter().zip(b).map(|(&a, c)| c * lib.bank[(ids[a], r)]).sum::<f64>()).collect();
            if !ratio.iter().all(|a| a.is_finite()) || (p == 2 && min(&ratio) < 0.) {
                return Ok(false);
            }
            let rad = &expr(i) / &linear(expr, ix, b)?;
            match p {
                3 => sink(&ratio.iter().map(|a| a.cbrt()).collect::<Vec<_>>(), &rad.sign() * &rad.abs().powr(1, 3)),
                2 => {
                    let negative = max(v) < 0.;
                    let root = rad.sqrt();
                    sink(&ratio.iter().map(|a| if negative { -a.sqrt() } else { a.sqrt() }).collect::<Vec<_>>(), if negative { -&root } else { root })
                }
                _ => sink(&ratio, rad),
            }
        })?;
        if stopped {
            return Ok(true);
        }
    }
    Ok(false)
}

fn tails(lib: &Library, y: &[f64], sink: &mut dyn FnMut(Expr) -> Flow) -> Flow {
    let n = y.len();
    let d = lib.s.len();
    let bank = &lib.bank;
    let top = max(&magnitudes(y));
    let live: Vec<bool> = y.iter().map(|v| v.abs() > 1e-240 * top).collect();
    let alive: Vec<usize> = (0..n).filter(|&r| live[r]).collect();
    if alive.len() < 40 {
        return Ok(false);
    }
    let mut z: Vec<f64> = alive.iter().map(|&r| y[r].abs().ln()).collect();
    let center = mean(&z);
    z.iter_mut().for_each(|v| *v -= center);
    if ptp(&z) < 60. {
        return Ok(false);
    }
    let degree = lib.extras[0];
    let mut h = Mat::from_fn(degree - 1, alive.len(), |i, c| bank[(i + 1, alive[c])]);
    for i in 0..h.rows() {
        let row = h.row_mut(i);
        let center = mean(row);
        row.iter_mut().for_each(|v| *v -= center);
    }
    let sizes = normal(&mut h);
    let scores = h.matvec(&z);
    let j = argmax_abs(&scores);
    if scores[j].abs() < 0.96 * norm(&z) {
        return Ok(false);
    }
    let rate = scores[j] / sizes[j];
    if !rate.is_finite() {
        return Err(PhaseError::not_finite(rate));
    }
    let whole = rate.round_ties_even();
    let a = if (rate - whole).abs() < 0.07 && rate.abs() > 0.5 { whole } else { np_round(rate, 2) };
    let power: Vec<f64> = bank.row(j + 1).iter().map(|v| a * v).collect();
    let tail: Vec<usize> = (0..n).filter(|&r| live[r] && power[r] < -42.).collect();
    if tail.len() < 24 {
        return Ok(false);
    }
    let ids: Vec<usize> = (0..lib.cubic).chain(lib.extras.iter().copied()).collect();
    let atoms = Mat::from_fn(ids.len(), tail.len(), |i, c| bank[(ids[i], tail[c])]);
    let m = Mat::from_fn(lib.carriers, tail.len(), |i, c| bank[(i, tail[c])]);
    let expr = |i: usize| lib.linear_expr(&[(ids[i], 1.)]);
    let mut design = m.clone();
    normal(&mut design);
    let design = design.t();
    let mut squares = Vec::with_capacity(tail.len());
    let directions = std::iter::once((0, 0.)).chain((1..=d).flat_map(|i| [(i, -1.), (i, 1.)]));
    for (k, orientation) in directions {
        let env: Vec<f64> = (0..n).map(|r| (power[r] + orientation * bank[(k, r)]).exp()).collect();
        if !env.iter().all(|v| v.is_finite()) || tail.iter().any(|&r| env[r] == 0.) {
            continue;
        }
        let ratio: Vec<f64> = tail.iter().map(|&r| env[r] / y[r]).collect();
        let target = Mat::from_fn(1 + d, tail.len(), |i, c| m[(i, c)] * ratio[c]);
        if !target.is_finite() {
            continue;
        }
        let mut labels: Vec<Vec<usize>> = vec![Vec::new(); 1 + d];
        let mut r = target.clone();
        let sizes: Vec<f64> = r.row_iter().map(|row| length(row, &mut squares)).collect();
        for _ in 0..4 {
            let best: Vec<usize> = r.matmul(&design).row_iter().map(argmax_abs).collect();
            for (row, &atom) in best.iter().enumerate() {
                labels[row].push(atom);
                let ix = labels[row].clone();
                let panel = Mat::from_fn(tail.len(), ix.len(), |c, q| m[(ix[q], c)]);
                let Some(b) = refit(&panel, target.row(row), true)? else { continue };
                let fitted = panel.matvec(&b);
                r.row_mut(row).iter_mut().zip(target.row(row)).zip(&fitted).for_each(|((o, t), p)| *o = t - p);
                let error = norm(r.row(row));
                if error > 0.12 * sizes[row] {
                    continue;
                }
                let exact = error < 1e-9 * sizes[row];
                let clean: Vec<f64> = if exact {
                    b
                } else {
                    b.iter()
                        .map(|v| {
                            let whole = v.round_ties_even();
                            if (v - whole).abs() < 0.08 { whole } else { np_round(*v, 2) }
                        })
                        .collect()
                };
                let leading: Vec<f64> = (0..n).map(|r| ix.iter().zip(&clean).map(|(&q, c)| c * bank[(q, r)]).sum()).collect();
                let observed: Vec<f64> = (0..n).map(|r| if live[r] { bank[(row, r)] * env[r] / y[r] } else { 0. }).collect();
                let mask: Vec<bool> = (0..n).map(|r| live[r] && env[r] > 1e-5).collect();
                let mut emit = |values: Option<&[f64]>, factor: Expr| -> Flow {
                    let layer: Vec<f64> = match values {
                        Some(values) => leading.iter().zip(values).map(|(a, b)| a + b).collect(),
                        None => leading.clone(),
                    };
                    interior(lib, &env, &observed, &layer, &mask, &mut |shared, correction| {
                        let base = &linear(&expr, &ix, &clean)? + &factor;
                        let slower = match orientation {
                            o if o > 0. => expr(k),
                            o if o < 0. => -&expr(k),
                            _ => Expr::zero(),
                        };
                        let exp = (&(&number(a)? * &lib.linear_expr(&[(j + 1, 1.)])) + &slower).exp();
                        let den = if shared { &base * &(&Expr::one() + &(&exp * &correction)) } else { &base + &(&exp * &correction) };
                        sink(&(&expr(row) * &exp) / &den)
                    })
                };
                let stopped = if exact {
                    emit(None, Expr::zero())?
                } else {
                    let rest: Vec<f64> = panel.matvec(&clean).iter().zip(target.row(row)).map(|(p, t)| t - p).collect();
                    tail_roots(lib, &ids, &atoms, &expr, &rest, &mut |values, factor| emit(Some(values), factor))?
                };
                if stopped {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

fn search(lib: &Library, y: &[f64], seeds: &[Expr], phase: bool, sink: &mut dyn FnMut(Expr) -> Flow) -> Flow {
    let size = magnitudes(y);
    if min(&size) < 1e-25 * max(&size) && tails(lib, y, sink)? {
        return Ok(true);
    }
    let shifts: Vec<Shift> = shifts(lib, y)
        .into_iter()
        .filter(|s| {
            let size = magnitudes(&s.z);
            ptp(&s.z) != 0. && max(&size) > 6. * median(&size)
        })
        .collect();
    if shifts.is_empty() {
        return Ok(false);
    }
    let pool = Factors::new(lib);
    let charts = charts(&pool, &shifts)?;
    if charts.is_empty() {
        return Ok(false);
    }
    if phase && bounded(&pool, &charts, seeds, sink)? {
        return Ok(true);
    }
    for (j, i, b) in dominant(&pool, &charts) {
        if decode(&pool, &charts[j].u, i, b, &mut |expr| sink(restore(&pool, &charts[j], &expr)))? {
            return Ok(true);
        }
    }
    let gate_stop = if lib.unary_count < lib.extras.len() { lib.extras[lib.unary_count] } else { lib.bank.rows() };
    let numerator: Vec<usize> = (0..lib.cubic).chain(lib.extras[0]..gate_stop).collect();
    let width = numerator.len();
    let n = y.len();
    for chart in charts.iter().filter(|c| c.e.abs() <= 2).take(12) {
        let t = &chart.u;
        let middle = median(&magnitudes(t));
        let w: Vec<f64> = t.iter().map(|v| 1. / v.hypot(middle)).collect();
        let atoms = Mat::from_fn(width + pool.den.rows(), n, |r, k| if r < width { lib.bank[(numerator[r], k)] } else { t[k] * pool.den[(r - width, k)] });
        let stopped = pursue(t, &pool.den, &atoms, &w, &[], 5, width, &mut |i, ix, b| {
            let (mut num, mut rest) = (Expr::zero(), Expr::zero());
            for (&j, &c) in ix.iter().zip(b) {
                if j < width {
                    num = &num + &(&number(c)? * &pool.atom(numerator[j]));
                } else {
                    rest = &rest + &(&number(c)? * &pool.gate(j - width));
                }
            }
            let den = &pool.gate(i) - &rest;
            if den.is_zero() {
                return Ok(false);
            }
            sink(restore(&pool, chart, &(&num / &den)))
        })?;
        if stopped {
            return Ok(true);
        }
    }
    Ok(false)
}

pub fn propose(x: &Mat, y: &[f64], seeds: &[Expr], phase: bool) -> Result<Vec<Expr>, PhaseError> {
    let (n, d) = x.shape();
    if n != y.len() || n < 24 || d == 0 || ptp(y) == 0. {
        return Ok(Vec::new());
    }
    let mut simple: Vec<Expr> = Vec::new();
    'seeds: for seed in seeds {
        for term in add_args(seed) {
            let (_, h) = term.coeff_rest();
            if !h.is_atom() && h.count_ops() <= 6 && !simple.contains(&h) {
                simple.push(h);
                if simple.len() == 8 {
                    break 'seeds;
                }
            }
        }
    }
    let lib = Library::new(x, &simple);
    if lib.extras.is_empty() {
        return Ok(Vec::new());
    }
    let scale = max(&magnitudes(y));
    let scaled: Vec<f64> = y.iter().map(|v| v / scale).collect();
    let center = mean(&scaled);
    let spread = norm(&scaled.iter().map(|v| v - center).collect::<Vec<_>>());
    let cols = Columns::new(x);
    let mut found = None;
    search(&lib, y, seeds, phase, &mut |expr| {
        let expr = factor_terms(&expr);
        if expr.has_special() {
            return Ok(false);
        }
        let miss: Vec<f64> = cols.eval(&expr).iter().zip(&scaled).map(|(p, v)| v - p / scale).collect();
        if norm(&miss) <= 1e-7 * spread {
            found = Some(expr);
            return Ok(true);
        }
        Ok(false)
    })?;
    Ok(found.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_snap_to_small_fractions() {
        assert_eq!(number(0.25), Ok(Expr::rat(1, 4)));
        assert_eq!(number(-8.43), Ok(Expr::rat(-843, 100)));
        assert_eq!(number(0.123456789), Ok(Expr::float(0.123456789)));
        assert_eq!(number(0.), Ok(Expr::float(0.)));
        assert!(number(f64::NAN).is_err());
    }

    #[test]
    fn row_products_follow_the_two_lane_order() {
        let a = [1e16, 1., -1e16, 1., 3., 5., 7., 9., 0.5];
        let b = [1.; 9];
        let even = (0.5f64).mul_add(1., (1e16f64).mul_add(1., (-1e16f64).mul_add(1., (3f64).mul_add(1., 7.))));
        let odd = (1f64).mul_add(1., (1f64).mul_add(1., (5f64).mul_add(1., 9.)));
        assert_eq!(rowdot(&a, &b), even + odd);
    }
}
