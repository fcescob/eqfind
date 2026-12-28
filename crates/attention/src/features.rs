use std::fmt;

use std::collections::HashMap;
use std::sync::OnceLock;

use eqfind_core::Mat;
use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::LinAlgError;

use crate::numeric::{dot, eigvalsh, fmadd, mean, norm, pairwise_sum, product_sum};
use crate::support::solve;

pub const RANKS: [(usize, usize); 4] = [(1, 1), (1, 2), (2, 1), (2, 2)];

const CUT_WIDTH: usize = 107;
const LOCAL: usize = 49;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Input(&'static str),
    LinAlg(LinAlgError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Input(what) => f.write_str(what),
            Error::LinAlg(e) => write!(f, "linear algebra failed: {e:?}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<LinAlgError> for Error {
    fn from(e: LinAlgError) -> Self {
        Error::LinAlg(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tokens {
    width: usize,
    pub(crate) data: Vec<f32>,
}

impl Tokens {
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.width..(i + 1) * self.width]
    }
}

pub fn cuts(d: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut pairs = Vec::new();
    for k in 2..d.saturating_sub(1) {
        if k.max(d - k) > 4 {
            continue;
        }
        for tail in combinations(d - 1, k - 1) {
            let a: Vec<usize> = std::iter::once(0).chain(tail.iter().map(|&i| i + 1)).collect();
            let b: Vec<usize> = (0..d).filter(|i| !a.contains(i)).collect();
            pairs.push((a, b));
        }
    }
    pairs
}

fn at_least(value: f64, floor: f64) -> f64 {
    if value.is_nan() { value } else { value.max(floor) }
}

fn max_abs(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::NEG_INFINITY, |m, v| if v.abs() > m || v.is_nan() { v.abs() } else { m })
}

fn normalize_columns(x: &Mat) -> Vec<f64> {
    let (n, d) = x.shape();
    let count = n as f64;
    let mut out = Vec::with_capacity(n * d);
    for j in 0..d {
        let scale = at_least(max_abs(x.col_iter(j)), f64::MIN_POSITIVE);
        let start = out.len();
        out.extend(x.col_iter(j).map(|v| v / scale));
        let column = &mut out[start..];
        let center = column.iter().fold(0., |acc, &v| acc + v) / count;
        let mut square = 0.;
        for v in column.iter_mut() {
            *v -= center;
            square += *v * *v;
        }
        let spread = at_least((square / count).sqrt(), 1e-14);
        for v in column.iter_mut() {
            *v /= spread;
        }
    }
    out
}

fn normalize_response(y: &[f64]) -> Vec<f64> {
    let scale = at_least(max_abs(y.iter().copied()), f64::MIN_POSITIVE);
    let mut t: Vec<f64> = y.iter().map(|v| v / scale).collect();
    let center = mean(&t);
    for v in &mut t {
        *v -= center;
    }
    let squares: Vec<f64> = t.iter().map(|v| v * v).collect();
    let spread = at_least(mean(&squares).sqrt(), 1e-14);
    for v in &mut t {
        *v /= spread;
    }
    t
}

const MOMENT_DEGREE: usize = 6;

struct Basis {
    terms: usize,
    moments: usize,
    gram: Vec<u32>,
}

impl Basis {
    fn new(d: usize) -> Basis {
        fn number(d: usize, first: usize, word: &mut Vec<u8>, ids: &mut HashMap<Vec<u8>, u32>) {
            for j in first..d {
                word.push(j as u8);
                ids.insert(word.clone(), ids.len() as u32);
                if word.len() < MOMENT_DEGREE {
                    number(d, j, word, ids);
                }
                word.pop();
            }
        }
        let mut ids = HashMap::from([(Vec::new(), 0)]);
        number(d, 0, &mut Vec::new(), &mut ids);
        let words: Vec<Vec<u8>> = (0..=3).flat_map(|k| combinations_with_replacement(d, k)).map(|word| word.into_iter().map(|i| i as u8).collect()).collect();
        let terms = words.len();
        let mut gram = Vec::with_capacity(terms * terms);
        for a in &words {
            for b in &words {
                let mut word = [a.as_slice(), b.as_slice()].concat();
                word.sort_unstable();
                gram.push(ids[&word]);
            }
        }
        Basis { terms, moments: ids.len(), gram }
    }

    fn get(d: usize) -> &'static Basis {
        static CACHE: [OnceLock<Basis>; 9] = [const { OnceLock::new() }; 9];
        CACHE[d].get_or_init(|| Basis::new(d))
    }
}

struct Moments<'a> {
    d: usize,
    n: usize,
    columns: &'a [f64],
    response: &'a [f64],
    sums: Vec<f64>,
    rhs: Vec<f64>,
    next: [usize; 3],
}

impl Moments<'_> {
    fn descend(&mut self, degree: usize, first: usize, parent: &[f64], levels: &mut [f64]) {
        let n = self.n;
        for j in first..self.d {
            let column = &self.columns[j * n..(j + 1) * n];
            let id = self.next[0];
            self.next[0] += 1;
            if degree == MOMENT_DEGREE {
                self.sums[id] = dot(parent, column);
                continue;
            }
            let (own, deeper) = levels.split_at_mut(n);
            self.sums[id] = product_sum(parent, column, own);
            if degree <= 3 {
                let term = self.next[degree - 1];
                self.next[degree - 1] += 1;
                self.rhs[term] = dot(own, self.response);
            }
            self.descend(degree + 1, j, own, deeper);
        }
    }
}

struct Proxy {
    d: usize,
    g: Vec<f64>,
    h: Vec<f64>,
    c: Vec<f64>,
    residual: f64,
}

fn proxy(x: &[f64], d: usize, t: &[f64]) -> Result<Proxy, Error> {
    let n = t.len();
    let count = n as f64;
    let basis = Basis::get(d);
    let p = basis.terms;
    let quadratic = 1 + d;
    let cubic = quadratic + d * (d + 1) / 2;
    let mut levels = vec![0.; (MOMENT_DEGREE - 2) * n];
    let mut walk = Moments { d, n, columns: x, response: t, sums: vec![0.; basis.moments], rhs: vec![0.; p], next: [1, quadratic, cubic] };
    walk.sums[0] = count;
    walk.rhs[0] = pairwise_sum(t);
    for j in 0..d {
        let column = &x[j * n..(j + 1) * n];
        let id = walk.next[0];
        walk.next[0] += 1;
        walk.sums[id] = pairwise_sum(column);
        walk.rhs[1 + j] = dot(column, t);
        walk.descend(2, j, column, &mut levels);
    }
    let Moments { sums, rhs: mut beta, .. } = walk;
    let mut gram: Vec<f64> = basis.gram.iter().map(|&id| sums[id as usize]).collect();
    let ridge = count * if count >= 1.5 * p as f64 { 1e-6 } else { 0.002 };
    for i in 0..p {
        gram[i * p + i] += ridge;
    }
    solve(&mut gram, p, &mut beta)?;
    let mut fitted = vec![beta[0]; n];
    let (pair, _) = levels.split_at_mut(n);
    let (mut second, mut third) = (quadratic, cubic);
    for i in 0..d {
        let xi = &x[i * n..(i + 1) * n];
        for (f, &v) in fitted.iter_mut().zip(xi) {
            *f = fmadd(beta[1 + i], v, *f);
        }
        for j in i..d {
            let xj = &x[j * n..(j + 1) * n];
            let weight = beta[second];
            second += 1;
            for (((f, m), &a), &b) in fitted.iter_mut().zip(pair.iter_mut()).zip(xi).zip(xj) {
                *m = a * b;
                *f = fmadd(weight, *m, *f);
            }
            for k in j..d {
                let weight = beta[third];
                third += 1;
                for ((f, &m), &c) in fitted.iter_mut().zip(pair.iter()).zip(&x[k * n..(k + 1) * n]) {
                    *f = fmadd(weight, m * c, *f);
                }
            }
        }
    }
    for (f, &target) in fitted.iter_mut().zip(t) {
        let r = *f - target;
        *f = r * r;
    }
    let residual = mean(&fitted).sqrt();
    let mut h = vec![0.; d * d];
    let mut c = vec![0.; d * d * d];
    let mut at = quadratic;
    for i in 0..d {
        for j in i..d {
            let value = beta[at] * if i == j { 2. } else { 1. };
            h[i * d + j] = value;
            h[j * d + i] = value;
            at += 1;
        }
    }
    for i in 0..d {
        for j in i..d {
            for k in j..d {
                let weight = if i == k {
                    6.
                } else if i == j || j == k {
                    2.
                } else {
                    1.
                };
                let value = beta[at] * weight;
                for (u, v, w) in [(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)] {
                    c[(u * d + v) * d + w] = value;
                }
                at += 1;
            }
        }
    }
    Ok(Proxy { d, g: beta[1..1 + d].to_vec(), h, c, residual })
}

fn stats(values: &[f64], out: &mut [f32], scratch: &mut Vec<f64>) {
    scratch.clear();
    scratch.extend(values.iter().map(|v| v.abs()));
    let count = values.len() as f64;
    let total = pairwise_sum(scratch);
    let (mut largest, mut smallest) = (f64::NAN, f64::NAN);
    if !total.is_nan() {
        largest = scratch.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        smallest = scratch.iter().fold(f64::INFINITY, |m, &v| m.min(v));
    }
    for v in scratch.iter_mut() {
        *v *= *v;
    }
    out[0] = (total / count) as f32;
    out[1] = largest as f32;
    out[2] = smallest as f32;
    out[3] = (pairwise_sum(scratch) / count).sqrt() as f32;
}

fn spectrum(rows: &[f64], count: usize, out: &mut [f32]) -> Result<(), Error> {
    let len = rows.len() / count;
    let row: [&[f64]; 4] = std::array::from_fn(|i| if i < count { &rows[i * len..][..len] } else { &rows[..0] });
    let mut gram = [[0.; 4]; 4];
    for e in 0..len {
        for i in 0..count {
            let a = row[i][e];
            for j in 0..=i {
                gram[i][j] = fmadd(a, row[j][e], gram[i][j]);
            }
        }
    }
    let values = eigvalsh(&mut gram, count).map_err(|_| Error::LinAlg(LinAlgError::NotConverged))?;
    let mut singular = [0.; 4];
    for (s, &w) in singular.iter_mut().zip(values[..count].iter().rev()) {
        *s = at_least(w, 0.).sqrt();
    }
    let top = singular[0] + 1e-7;
    out[0] = top.ln() as f32;
    for i in 1..4 {
        out[i] = ((singular[i] + 1e-7) / top).ln() as f32;
    }
    Ok(())
}

fn side(proxy: &Proxy, a: &[usize], b: &[usize], out: &mut [f32], scratch: &mut Vec<f64>) -> Result<(), Error> {
    let d = proxy.d;
    let (m, w) = (a.len(), b.len());
    let wide = 1 + w;
    let tall = m + m * m;
    let h = |i: usize, j: usize| proxy.h[i * d + j];
    let c = |i: usize, j: usize, k: usize| proxy.c[(i * d + j) * d + k];
    let mut g = [0.; 4];
    let mut aa = [0.; 16];
    let mut ab = [0.; 16];
    let mut aab = [0.; 64];
    let mut abb = [0.; 64];
    for (i, &p) in a.iter().enumerate() {
        g[i] = proxy.g[p];
        for (j, &q) in a.iter().enumerate() {
            aa[i * m + j] = h(p, q);
            for (l, &r) in b.iter().enumerate() {
                aab[(i * m + j) * w + l] = c(p, q, r);
            }
        }
        for (j, &q) in b.iter().enumerate() {
            ab[i * w + j] = h(p, q);
            for (l, &r) in b.iter().enumerate() {
                abb[(i * w + j) * w + l] = c(p, q, r);
            }
        }
    }
    let (g, aa, ab, aab, abb) = (&g[..m], &aa[..m * m], &ab[..m * w], &aab[..m * m * w], &abb[..m * w * w]);
    let mut mixed = [0.; 100];
    for i in 0..m {
        mixed[i * wide] = g[i];
        mixed[i * wide + 1..(i + 1) * wide].copy_from_slice(&ab[i * w..(i + 1) * w]);
    }
    for q in 0..m * m {
        mixed[(m + q) * wide] = aa[q];
        mixed[(m + q) * wide + 1..(m + q + 1) * wide].copy_from_slice(&aab[q * w..(q + 1) * w]);
    }
    let mixed = &mixed[..tall * wide];
    let scale = at_least(norm(g, scratch), 1e-12);
    let mut unit = [0.; 4];
    for (u, &v) in unit.iter_mut().zip(g) {
        *u = v / scale;
    }
    let mut wedge = [0.; 4];
    for (l, slot) in wedge.iter_mut().enumerate().take(w) {
        let along = (0..m).fold(0., |acc, i| fmadd(unit[i], ab[i * w + l], acc));
        let (mut total, mut across) = (0., 0.);
        for i in 0..m {
            let entry = ab[i * w + l];
            let transverse = entry - unit[i] * along;
            total += entry * entry;
            across += transverse * transverse;
        }
        *slot = across.sqrt() / at_least(total.sqrt(), 1e-10);
    }
    let mut base = [0.; 20];
    base[..m].copy_from_slice(g);
    base[m..tall].copy_from_slice(aa);
    let scale = at_least(norm(&base[..tall], scratch), 1e-12);
    for v in &mut base[..tall] {
        *v /= scale;
    }
    let mut remainder = [0.; 80];
    for l in 0..w {
        let along = (0..tall).fold(0., |acc, i| fmadd(base[i], mixed[i * wide + 1 + l], acc));
        for i in 0..tall {
            remainder[l * tall + i] = mixed[i * wide + 1 + l] - base[i] * along;
        }
    }
    out[0] = m as f32;
    stats(g, &mut out[1..5], scratch);
    stats(aa, &mut out[5..9], scratch);
    stats(ab, &mut out[9..13], scratch);
    stats(aab, &mut out[13..17], scratch);
    stats(abb, &mut out[17..21], scratch);
    stats(&wedge[..w], &mut out[21..25], scratch);
    spectrum(ab, m, &mut out[25..29])?;
    spectrum(&mixed[..m * wide], m, &mut out[29..33])?;
    let mut rows = [0.; 84];
    let jet = wide + w * w;
    for i in 0..m {
        rows[i * jet..i * jet + wide].copy_from_slice(&mixed[i * wide..(i + 1) * wide]);
        rows[i * jet + wide..(i + 1) * jet].copy_from_slice(&abb[i * w * w..(i + 1) * w * w]);
    }
    spectrum(&rows[..m * jet], m, &mut out[33..37])?;
    for l in 0..w {
        for q in 0..m * m {
            rows[l * m * m + q] = aab[q * w + l];
        }
    }
    spectrum(&rows[..w * m * m], w, &mut out[37..41])?;
    for l in 0..w {
        for i in 0..tall {
            rows[l * tall + i] = mixed[i * wide + 1 + l];
        }
    }
    spectrum(&rows[..w * tall], w, &mut out[41..45])?;
    spectrum(&remainder[..w * tall], w, &mut out[45..49])
}

pub fn cut_tokens(x: &Mat, y: &[f64]) -> Result<Tokens, Error> {
    let (n, d) = x.shape();
    if !(4..=8).contains(&d) || n < 32 || y.len() != n {
        return Err(Error::Input("expected batches of scalar panels, 4..8 inputs, >=32 rows"));
    }
    let t = normalize_response(y);
    let proxy = proxy(&normalize_columns(x), d, &t)?;
    let mut scratch = Vec::with_capacity(512);
    let cubes: Vec<f64> = t.iter().map(|v| v.powf(3.)).collect();
    let fourths: Vec<f64> = t.iter().map(|v| v.powf(4.)).collect();
    let table = [
        d as f64,
        (n as f64).ln(),
        (proxy.residual + 1e-7).ln(),
        max_abs(t.iter().copied()),
        mean(&cubes).abs(),
        mean(&fourths),
        norm(&proxy.g, &mut scratch),
        norm(&proxy.h, &mut scratch),
        norm(&proxy.c, &mut scratch),
    ];
    let pairs = cuts(d);
    let mut local = vec![0f32; 2 * pairs.len() * LOCAL];
    for ((a, b), out) in pairs.iter().zip(local.as_chunks_mut::<{ 2 * LOCAL }>().0) {
        let (first, second) = out.split_at_mut(LOCAL);
        side(&proxy, a, b, first, &mut scratch)?;
        side(&proxy, b, a, second, &mut scratch)?;
    }
    let mut data = Vec::with_capacity(2 * pairs.len() * CUT_WIDTH);
    for pair in local.as_chunks::<{ 2 * LOCAL }>().0 {
        let (first, second) = pair.split_at(LOCAL);
        for (own, partner) in [(first, second), (second, first)] {
            data.extend_from_slice(own);
            data.extend_from_slice(partner);
            data.extend(table.iter().map(|&v| v as f32));
        }
    }
    Ok(Tokens { width: CUT_WIDTH, data })
}
