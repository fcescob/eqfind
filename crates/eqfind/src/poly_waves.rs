use std::cell::{OnceCell, RefCell};
use std::f64::consts::FRAC_2_PI;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{lstsq, median};
use eqfind_core::{Columns, Expr, Mat};

const ONE: usize = 8;
const ZERO: usize = 9;
const EPS: f64 = 1e-8;
const LARGEST: f64 = 1e9;

fn at(r: &[f64], i: usize) -> f64 {
    match i {
        ONE => 1.,
        ZERO => 0.,
        _ => r[i],
    }
}

fn var(i: usize) -> Expr {
    match i {
        ONE => Expr::one(),
        ZERO => Expr::zero(),
        _ => Expr::sym(i),
    }
}

#[derive(Clone, Copy)]
struct Product([usize; 3], usize);

impl Product {
    fn value(self, r: &[f64]) -> f64 {
        let [a, b, c] = self.0;
        at(r, a) * at(r, b) * at(r, c) / at(r, self.1)
    }

    fn expr(self) -> Expr {
        let [a, b, c] = self.0;
        var(a) * var(b) * var(c) / var(self.1)
    }
}

fn products(d: usize, ratios: bool) -> Vec<Product> {
    let mut list = Vec::new();
    for i in 0..d {
        for j in (i..d).chain([ONE]) {
            for k in (j..d).chain([ONE]) {
                let top = [i, j, k];
                list.push(Product(top, ONE));
                if ratios {
                    for l in 0..d {
                        if !top.contains(&l) {
                            list.push(Product(top, l));
                        }
                    }
                }
            }
        }
    }
    list
}

fn short(lo: f64, hi: f64) -> Option<f64> {
    if !(lo <= hi && lo.is_finite() && hi.is_finite()) {
        return None;
    }
    let mid = 0.5 * (lo + hi);
    let mut unit = 1.;
    for _ in 0..=10 {
        let a = (mid * unit).round() / unit;
        if a >= lo && a <= hi {
            return Some(a);
        }
        unit *= 10.;
    }
    Some(mid)
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    index: RefCell<Index>,
}

impl Panel<'_> {
    fn verify(&self, law: Expr) -> Option<Expr> {
        let p = predict(&law, &Columns::new(self.x))?;
        let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        (p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) && fvu(&p, self.y)? <= 1e-22).then_some(law)
    }
}

struct Wave<'a> {
    table: &'a Panel<'a>,
    z: &'a [f64],
    restore: &'a dyn Fn(Expr) -> Expr,
}

#[derive(Clone, Copy, PartialEq)]
enum Basis {
    Polynomial,
    Laurent,
    Squared,
}

fn scales(d: usize, basis: Basis) -> Vec<(usize, usize, i64)> {
    let mut list = vec![(ONE, ZERO, 1)];
    if basis == Basis::Polynomial {
        for a in 0..d {
            for b in a + 1..d {
                list.extend([(a, b, 1), (a, b, -1)]);
            }
        }
    }
    list
}

impl Wave<'_> {
    fn check(&self, h: impl Fn(&[f64]) -> f64, expr: impl Fn() -> Expr) -> Option<Expr> {
        self.check_rows(|i| h(self.table.x.row(i)), expr)
    }

    fn check_rows(&self, h: impl Fn(usize) -> f64, expr: impl Fn() -> Expr) -> Option<Expr> {
        let mut choices = [true; 4];
        let mut n = 0;
        for (i, &z) in self.z.iter().enumerate() {
            let phase = h(i);
            if phase.abs() > LARGEST {
                continue;
            }
            let (s, c) = phase.sin_cos();
            for (keep, t) in choices.iter_mut().zip([c, -c, s, -s]) {
                *keep &= (z - t).abs() < 3e-5;
            }
            if !choices.contains(&true) {
                return None;
            }
            n += 1;
            if n == 5 {
                break;
            }
        }
        if n < 3 {
            return None;
        }
        let e = expr();
        choices.into_iter().enumerate().find_map(|(j, ok)| {
            if !ok {
                return None;
            }
            let wave = if j < 2 { e.cos() } else { e.sin() };
            self.table.verify((self.restore)(if j % 2 == 0 { wave } else { -wave }))
        })
    }

    fn products(&self, basis: Basis, full: bool) -> Option<Expr> {
        let x = self.table.x;
        let d = x.cols();
        let i = (0..x.rows()).filter(|&i| self.z[i].abs() < 0.97).min_by(|&i, &j| {
            let size = |i| x.row(i).iter().map(|v| v.abs()).product::<f64>();
            size(i).total_cmp(&size(j))
        })?;
        let r = x.row(i);
        let theta = self.z[i].abs().acos();
        let terms: Vec<_> = products(d, basis == Basis::Laurent).into_iter().map(|m| (m, m.value(r))).collect();
        let squares: Vec<_> = terms.iter().map(|(_, mv)| mv * mv).collect();
        let mut cells = vec![0; terms.len()];
        let table = OnceCell::new();
        let scales = scales(d, basis);
        let mut index = self.table.index.borrow_mut();
        index.clear();
        for outer in (0..d).chain([ONE]) {
            if basis == Basis::Squared {
                for den in (0..d).chain([ONE]) {
                    let l = at(r, outer);
                    let scale = l / at(r, den);
                    index.offsets(r, l, scale, theta);
                    for (a, &ra) in r.iter().enumerate() {
                        for (b_id, &(b, bv)) in terms.iter().enumerate() {
                            for sign in [1i64, -1] {
                                let factor = scale * (ra + sign as f64 * bv).powi(2);
                                for (cell, square) in cells.iter_mut().zip(&squares) {
                                    *cell = Index::nearest(factor * square * FRAC_2_PI);
                                }
                                let blocks = cells.chunks(8).enumerate().filter(|(_, cells)| index.taken.any(cells));
                                for (m_id, &cell) in blocks.flat_map(|(k, cells)| (8 * k..).zip(cells)) {
                                    let m = terms[m_id].0;
                                    for (v, w) in index.chain(cell) {
                                        let (values, axes) = table.get_or_init(|| {
                                            let values = Mat::from_fn(terms.len(), x.rows(), |k, i| terms[k].0.value(x.row(i)));
                                            (values, Mat::from_fn(ZERO + 1, x.rows(), |k, i| if k < d || k >= ONE { at(x.row(i), k) } else { 0. }))
                                        });
                                        let (mr, br) = (values.row(m_id), values.row(b_id));
                                        let [ar, ur, vr, wr, dr] = [a, outer, v, w, den].map(|k| axes.row(k));
                                        let phase = |i: usize| {
                                            let core = mr[i] * (ar[i] + sign as f64 * br[i]);
                                            ur[i] * (vr[i] + (wr[i] + core * core) / dr[i])
                                        };
                                        if phase(0).abs() > LARGEST {
                                            let rows = ar.iter().zip(br).zip(mr).zip(ur).zip(vr).zip(wr).zip(dr);
                                            let usable: u64 = rows
                                                .map(|((((((a, b), m), u), v), w), d)| {
                                                    let core = m * (a + sign as f64 * b);
                                                    u64::from((u * (v + (w + core * core) / d)).abs() <= LARGEST)
                                                })
                                                .sum();
                                            if usable < 3 {
                                                continue;
                                            }
                                        }
                                        if let Some(law) = self.check_rows(phase, || {
                                            let core = m.expr().powi(2) * (var(a) + sign * &b.expr()).powi(2);
                                            var(outer) * (var(v) + (var(w) + core) / var(den))
                                        }) {
                                            return Some(law);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for &(a, b, sign) in &scales {
                    let scale = at(r, outer) * (at(r, a) + sign as f64 * at(r, b));
                    index.offsets(r, 1., scale, theta);
                    let bound = if full { 4 } else { 2 };
                    for &(m, mv) in &terms {
                        for k in (1i64..=bound).flat_map(|k| [k, -k]) {
                            for (c, v) in index.lookup(scale * mv * k as f64 * FRAC_2_PI) {
                                if let Some(law) = self.check(
                                    |row| at(row, c) + at(row, outer) * (at(row, a) + sign as f64 * at(row, b)) * (at(row, v) + k as f64 * m.value(row)),
                                    || var(c) + var(outer) * (var(a) + sign * &var(b)) * (var(v) + k * &m.expr()),
                                ) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn rates(&self, basis: Basis, full: bool) -> Option<Expr> {
        let x = self.table.x;
        let d = x.cols();
        let terms = products(d, basis == Basis::Laurent);
        let scales = scales(d, basis);
        let mut taken = Cells::new();
        let mut buckets = Vec::new();
        let mut lifts = Vec::new();
        let turns = if full { 8 } else { 4 };
        let samples: Vec<_> = self.z.iter().enumerate().filter(|&(_, &v)| v.abs() < 0.97).map(|(i, z)| (x.row(i), z.abs().acos() * FRAC_2_PI)).collect();
        let early = samples.len().min(16);
        let table = Mat::from_fn(terms.len(), early, |k, i| terms[k].value(samples[i].0));
        for outer in (0..d).chain([ONE]) {
            for &(a, b, sign) in &scales {
                let scale = |r: &[f64]| at(r, outer) * (at(r, a) + sign as f64 * at(r, b));
                let sizes: Vec<_> = samples.iter().map(|&(r, _)| scale(r)).collect();
                for (&m, known) in terms.iter().zip(table.row_iter()) {
                    let mut low = samples.iter().zip(&sizes).enumerate().filter_map(|(i, (&(r, h), &s))| {
                        let q = s * known.get(i).copied().unwrap_or_else(|| m.value(r)) * FRAC_2_PI;
                        (0.03..2.).contains(&q.abs()).then_some((r, h, s, q))
                    });
                    let (Some(mut u), Some(mut v)) = (low.next(), low.next()) else { continue };
                    if u.3.abs() < v.3.abs() {
                        std::mem::swap(&mut u, &mut v);
                    }
                    let (r, h, s, q) = u;
                    let (t, g, l, p) = v;
                    let ratio = p / q;
                    taken.clear();
                    buckets.clear();
                    lifts.clear();
                    for n in -turns..=turns {
                        for k in [n as f64 - h, n as f64 + h] {
                            for y in [g, -g] {
                                let bucket = Index::bucket(y - ratio * k);
                                neighbours(bucket).into_iter().for_each(|k| taken.insert(k));
                                buckets.push((bucket, lifts.len()));
                            }
                            lifts.push(k);
                        }
                    }
                    for i in (0..d).chain([ZERO]) {
                        for j in (0..d).chain([ZERO]) {
                            let shift = (at(r, i) + s * at(r, j)) * FRAC_2_PI;
                            let frac = shift - shift.round();
                            let key = (at(t, i) + l * at(t, j)) * FRAC_2_PI - ratio * frac;
                            let bucket = Index::bucket(key);
                            if !taken.contains(bucket) {
                                continue;
                            }
                            for &(near, id) in buckets.iter().rev() {
                                if !neighbours(near).contains(&bucket) {
                                    continue;
                                }
                                let k = (lifts[id] - frac) / q;
                                let eps = 1e-8 * k.abs().max(1.);
                                let Some(k) = short(k - eps, k + eps) else { continue };
                                if let Some(law) = self.check(
                                    |row| at(row, i) + scale(row) * (at(row, j) + k * m.value(row)),
                                    || var(i) + var(outer) * (var(a) + sign * &var(b)) * (var(j) + constant(k) * m.expr()),
                                ) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn powers(&self, sine: bool) -> Option<Expr> {
        let x = self.table.x;
        let d = x.cols();
        let mut anchors: Vec<_> = self
            .z
            .iter()
            .enumerate()
            .filter_map(|(i, z)| {
                let h = if sine { z.abs().asin() } else { z.abs().acos() };
                (1e-4..0.2).contains(&h).then_some((i, h))
            })
            .collect();
        if anchors.len() < 2 {
            return None;
        }
        anchors.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let [(i, h), (j, g)] = [anchors[0], anchors[1]];
        let (r, t) = (x.row(i), x.row(j));
        let mut lifts = Vec::new();
        for s in (0..d).chain([ONE]) {
            for power in [1i64, -1] {
                if s == ONE && power < 0 {
                    continue;
                }
                for p in 2..=6 {
                    let root = |angle: f64, y: f64| (angle / y.abs().powi(power as i32)).powf(1. / p as f64);
                    let u = root(h, at(r, s));
                    let v = root(g, at(t, s));
                    for a in [u, -u] {
                        for b in [v, -v] {
                            lifts.push((a, b, s, power, p));
                        }
                    }
                }
            }
        }
        let mut shifts = Vec::new();
        for a in 0..d {
            for b in (0..d).chain([ZERO]) {
                if a == b {
                    continue;
                }
                for sign in [1i64, -1] {
                    if sign == 1 && a >= b || sign < 0 && b == ZERO {
                        continue;
                    }
                    shifts.push((a, b, sign, r[a] + sign as f64 * at(r, b), t[a] + sign as f64 * at(t, b)));
                }
            }
        }
        let mut index = self.table.index.borrow_mut();
        index.clear();
        for num in (0..d).chain([ONE]) {
            for den in (0..d).chain([ONE]) {
                if num == den && den != ONE {
                    continue;
                }
                let ratio = |row: &[f64]| at(row, num) / at(row, den);
                let (u, v) = (ratio(r), ratio(t));
                for c in 0..d {
                    let (l, m) = (u * r[c], v * t[c]);
                    let scale = l.abs().max(m.abs());
                    if !(scale > 0. && scale.is_finite()) {
                        continue;
                    }
                    let project = |a: f64, b: f64| (a * m - b * l) / scale;
                    index.clear();
                    for (id, &(q, z, ..)) in lifts.iter().enumerate() {
                        index.insert(project(q, z), (id, 0));
                    }
                    for &(a, b, sign, ar, at_) in &shifts {
                        for f in 0..d {
                            if f == c {
                                continue;
                            }
                            let (w, y) = (ar + u * r[f], at_ + v * t[f]);
                            let key = project(w, y);
                            for (id, _) in index.lookup(key) {
                                let (q, z, s, power, p) = lifts[id];
                                if (project(q, z) - key).abs() > 1e-6 {
                                    continue;
                                }
                                let k = if l.abs() > m.abs() { (q - w) / l } else { (z - y) / m };
                                let tol = 1e-7 * k.abs().max(1.);
                                let Some(k) = short(k - tol, k + tol) else { continue };
                                let eval = |row: &[f64]| {
                                    let base = row[a] + sign as f64 * at(row, b) + ratio(row) * (row[f] + k * row[c]);
                                    at(row, s).powi(power as i32) * base.powi(p)
                                };
                                let phase = |real: bool| {
                                    let base = var(a) + sign * &var(b) + var(num) * (var(f) + constant(k) * var(c)) / var(den);
                                    let raised = if real { base.pow(&Expr::float(p as f64)) } else { base.powi(p as i64) };
                                    var(s).powi(power) * raised
                                };
                                if let Some(law) = self.check(eval, || phase(p > 2)).or_else(|| if p > 2 { self.check(eval, || phase(false)) } else { None }) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

const BINS: usize = 1 << 14;

struct Cells {
    round: u8,
    marks: Vec<u8>,
}

impl Cells {
    fn new() -> Self {
        Self { round: 1, marks: vec![0; BINS] }
    }
    fn clear(&mut self) {
        if self.round == u8::MAX {
            self.marks.fill(0);
            self.round = 0;
        }
        self.round += 1;
    }
    fn insert(&mut self, k: usize) {
        self.marks[k] = self.round;
    }
    fn contains(&self, k: usize) -> bool {
        self.marks[k] == self.round
    }
    fn any(&self, cells: &[usize]) -> bool {
        cells.iter().fold(false, |any, &k| any | self.contains(k))
    }
}

fn neighbours(k: usize) -> [usize; 3] {
    [k.wrapping_sub(1) & (BINS - 1), k, (k + 1) & (BINS - 1)]
}

struct Index {
    taken: Cells,
    heads: Vec<usize>,
    links: Vec<(usize, (usize, usize))>,
}

impl Index {
    fn new() -> Self {
        Self { taken: Cells::new(), heads: vec![0; BINS], links: Vec::new() }
    }
    fn clear(&mut self) {
        self.links.clear();
        self.taken.clear();
    }
    fn head(&self, k: usize) -> usize {
        if self.taken.contains(k) { self.heads[k] } else { usize::MAX }
    }
    fn bucket(z: f64) -> usize {
        (z * BINS as f64).round() as i64 as usize & (BINS - 1)
    }
    fn nearest(z: f64) -> usize {
        const INTEGER: f64 = 1.5 * (1u64 << 52) as f64;
        (z * BINS as f64 + INTEGER).to_bits() as usize & (BINS - 1)
    }
    fn insert(&mut self, z: f64, value: (usize, usize)) {
        for i in neighbours(Self::bucket(z)) {
            self.links.push((self.head(i), value));
            self.heads[i] = self.links.len() - 1;
            self.taken.insert(i);
        }
    }
    fn lookup(&self, z: f64) -> impl Iterator<Item = (usize, usize)> {
        self.chain(Self::bucket(z))
    }
    fn chain(&self, k: usize) -> impl Iterator<Item = (usize, usize)> {
        let mut i = self.head(k);
        std::iter::from_fn(move || {
            let &(next, value) = self.links.get(i)?;
            i = next;
            Some(value)
        })
    }
    fn offsets(&mut self, r: &[f64], l: f64, scale: f64, theta: f64) {
        self.clear();
        for u in (0..r.len()).chain([ZERO]) {
            for v in (0..r.len()).chain([ZERO]) {
                let shift = at(r, u) * l + at(r, v) * scale;
                for angle in [theta, -theta] {
                    self.insert((angle - shift) * FRAC_2_PI, (u, v));
                }
            }
        }
    }
}

fn strip(t: &[f64], z: &[f64], e: &[f64]) -> Option<(f64, f64)> {
    // At a fixed slope only the largest lower and smallest upper intercept
    // matter. A conflict cuts off a whole interval of slopes. Start at zero
    // (already known infeasible), then tighten each endpoint to feasibility.
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for lower in [true, false] {
        let mut a = if lower { 0. } else { hi };
        loop {
            let (mut l, mut h) = (f64::NEG_INFINITY, f64::INFINITY);
            let (mut i, mut j) = (0, 0);
            for k in 0..t.len() {
                let c = z[k] - a * t[k];
                if c - e[k] <= l && c + e[k] >= h {
                    continue;
                }
                if c - e[k] > l {
                    l = c - e[k];
                    i = k;
                }
                if c + e[k] < h {
                    h = c + e[k];
                    j = k;
                }
                if l <= h {
                    continue;
                }
                let d = t[i] - t[j];
                if d == 0. {
                    return None;
                }
                let b = (z[i] - z[j]) / d;
                let r = (e[i] + e[j]) / d.abs();
                lo = lo.max(b - r);
                hi = hi.min(b + r);
                if lo > hi {
                    return None;
                }
            }
            let bound = if lower { lo } else { hi };
            if bound == a {
                break;
            }
            a = bound;
        }
    }
    let a = short(lo, hi)?;
    if a == 0. {
        return None;
    }
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..t.len() {
        let b = z[i] - a * t[i];
        lo = lo.max(b - e[i]);
        hi = hi.min(b + e[i]);
    }
    let b = short(lo, hi)?;
    (b != 0.).then_some((a, b))
}

fn signed(z: &[f64]) -> bool {
    z.iter().all(|v| v.abs() <= 1. + 3e-5) && z.iter().any(|&v| v < -0.8) && z.iter().any(|&v| v > 0.8)
}

// Fitting many envelopes can force a few residuals against the bounds.
// A wrapped phase spends appreciable mass near the turning points (about
// 14% above |z| = 0.975 for uniform phase); allow substantial nonuniformity.
fn wrapped(z: &[f64]) -> bool {
    signed(z) && z.iter().filter(|v| v.abs() > 0.975).count() >= z.len() / 32
}

impl Panel<'_> {
    fn affine(&self, full: bool) -> Option<Expr> {
        let (n, d) = self.x.shape();
        let design = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { self.x[(i, j)] });
        let fit = lstsq(&design, self.y, Some(1e-12)).ok()?;
        let mut r = self.y.to_vec();
        let mut terms = Vec::new();
        for (j, &k) in fit.x[..d].iter().enumerate() {
            let k = k.round();
            if k.abs() > 16. {
                return None;
            }
            if k != 0. {
                for (i, t) in r.iter_mut().enumerate() {
                    *t -= k * self.x[(i, j)];
                }
                terms.push((k as i64, j));
            }
        }
        if terms.is_empty() {
            return None;
        }
        let lo = r.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let trend = || Expr::sum(terms.iter().map(|&(k, j)| k * &var(j)).collect::<Vec<_>>());
        if lo >= -EPS && hi <= 1. + EPS && hi > 1e-5 && r.iter().filter(|&&v| v < 1e-3).count() >= n / 2 {
            for value in &mut r {
                *value = value.max(0.).sqrt();
            }
            let wave = Wave { table: self, z: &r, restore: &|w| trend() + w.powi(2) };
            return wave.reciprocal(true, full);
        }
        let c = short(hi - 1. - EPS, lo + 1. + EPS)?;
        for v in &mut r {
            *v -= c;
        }
        if !signed(&r) {
            return None;
        }
        let wave = Wave { table: self, z: &r, restore: &|w| trend() + constant(c) + w };
        wave.products(Basis::Polynomial, full).or_else(|| wave.powers(false)).or_else(|| wave.powers(true)).or_else(|| wave.rates(Basis::Polynomial, full))
    }

    fn scaled(&self, full: bool) -> Option<Expr> {
        let (n, d) = self.x.shape();
        if self.y.iter().all(|v| v.abs() <= 1. + EPS) {
            return None;
        }
        let mut z = vec![0.; n];
        let mut e = vec![0.; n];
        let mut t = vec![0.; n];
        let mut residual = vec![0.; n];
        for j in 0..d {
            let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
            for i in 0..n {
                let inv = self.x[(i, j)].recip();
                z[i] = self.y[i] * inv;
                e[i] = (1. + EPS) * inv.abs();
                lo = lo.max(z[i] - e[i]);
                hi = hi.min(z[i] + e[i]);
            }
            if lo <= hi || !e.iter().all(|v| v.is_finite()) {
                continue;
            }
            for k in 0..d {
                for p in 1..=4 {
                    for (i, v) in t.iter_mut().enumerate() {
                        *v = self.x[(i, k)].powi(p);
                    }
                    let Some((a, b)) = strip(&t, &z, &e) else { continue };
                    for i in 0..n {
                        residual[i] = self.y[i] - (a * t[i] + b) * self.x[(i, j)];
                    }
                    if !wrapped(&residual) {
                        continue;
                    }
                    let wave = Wave { table: self, z: &residual, restore: &|w| constant(a) * var(k).powi(p as i64) * var(j) + constant(b) * var(j) + w };
                    if let Some(law) = wave.products(Basis::Squared, full) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn pole_coefficient(&self, t: &[f64], z: &[f64], center: usize, gain: impl Fn(&[f64]) -> f64) -> Option<f64> {
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for i in 0..t.len() {
            let row = self.x.row(i);
            let h = row[center];
            if h.abs() <= 1. || t[i] == 0. {
                continue;
            }
            let g = gain(row);
            let l = (z[i] - g / (h - 1.)) / t[i];
            let r = (z[i] - g / (h + 1.)) / t[i];
            let eps = 2e-14 * (1. + (z[i] / t[i]).abs());
            lo = lo.max(l.min(r) - eps);
            hi = hi.min(l.max(r) + eps);
            if lo > hi {
                return None;
            }
        }
        if hi - lo > 0.05 * (lo + hi).abs() {
            return None;
        }
        short(lo, hi)
    }

    fn pole(&self, full: bool) -> Option<Expr> {
        let (n, d) = self.x.shape();
        if eqfind_core::linalg::ptp(self.y) < 0.25 * eqfind_core::linalg::max_abs(self.y) {
            return None;
        }
        let centers: Vec<_> = (0..d).filter(|&j| self.x.col_iter(j).filter(|v| v.abs() > 1.).take(3).count() == 3).collect();
        if centers.is_empty() {
            return None;
        }
        let mut t = vec![0.; n];
        let mut z = vec![0.; n];
        let mut ratios = Vec::with_capacity(n);
        let mut residual = vec![0.; n];
        for j in 0..d {
            let mut rows: Vec<_> = (0..n).collect();
            rows.select_nth_unstable_by(n / 2, |&a, &b| self.x[(b, j)].abs().total_cmp(&self.x[(a, j)].abs()));
            let leading = &rows[..n / 2];
            for p in 2..=8 {
                for (i, v) in t.iter_mut().enumerate() {
                    *v = self.x[(i, j)].powi(p);
                }
                if eqfind_core::linalg::ptp(&t) < 0.25 * eqfind_core::linalg::max_abs(&t) {
                    continue;
                }
                for k in 0..d {
                    for sign in [1i64, -1] {
                        ratios.clear();
                        ratios.extend(leading.iter().map(|&i| (self.y[i] - sign as f64 * self.x[(i, k)]) / t[i]));
                        let mid = ratios.len() / 2;
                        let a = *ratios.select_nth_unstable_by(mid, f64::total_cmp).1;
                        if !a.is_finite() || a == 0. || ratios.iter().filter(|&&v| (v - a).abs() < 0.05 * a.abs()).count() < mid {
                            continue;
                        }
                        for (i, value) in z.iter_mut().enumerate() {
                            *value = self.y[i] - sign as f64 * self.x[(i, k)];
                        }
                        for &center in &centers {
                            let gains = (0..d).flat_map(|u| (0..d).flat_map(move |v| (v..d).chain([ONE]).map(move |w| (u, v, w))));
                            for (u, v, w) in gains {
                                let gain = |row: &[f64]| row[u] / (row[v] * at(row, w));
                                let Some(a) = self.pole_coefficient(&t, &z, center, gain) else { continue };
                                for i in 0..n {
                                    let row = self.x.row(i);
                                    residual[i] = gain(row) / (z[i] - a * t[i]) - row[center];
                                }
                                if !wrapped(&residual) {
                                    continue;
                                }
                                let wave = Wave {
                                    table: self,
                                    z: &residual,
                                    restore: &|wave| sign * &var(k) + constant(a) * var(j).powi(p as i64) + var(u) / (var(v) * var(w) * (var(center) + wave)),
                                };
                                if let Some(law) = wave.products(Basis::Laurent, full).or_else(|| wave.rates(Basis::Laurent, full)) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn divided(&self, full: bool) -> Option<Expr> {
        let (n, d) = self.x.shape();
        let mut z = vec![0.; n];
        for j in 0..d {
            for k in (j..d).chain([ONE]) {
                for a in 0..d {
                    for sign in [1i64, -1] {
                        let mut lo = f64::NEG_INFINITY;
                        let mut hi = f64::INFINITY;
                        for (i, &y) in self.y.iter().enumerate() {
                            let row = self.x.row(i);
                            let scale = row[j] * at(row, k);
                            let c = y - sign as f64 * row[a] / scale;
                            let slack = (1. + EPS) / scale.abs();
                            lo = lo.max(c - slack);
                            hi = hi.min(c + slack);
                            if lo > hi {
                                break;
                            }
                        }
                        if hi - lo > 0.05 {
                            continue;
                        }
                        let Some(c) = short(lo, hi) else { continue };
                        for (i, v) in z.iter_mut().enumerate() {
                            let row = self.x.row(i);
                            *v = row[j] * at(row, k) * (self.y[i] - c) - sign as f64 * row[a];
                        }
                        if !wrapped(&z) {
                            continue;
                        }
                        let wave = Wave { table: self, z: &z, restore: &|w| constant(c) + (w + sign * &var(a)) / (var(j) * var(k)) };
                        if let Some(law) = wave.reciprocal(false, full) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

type Four = [f64; 4];

fn det(a: Four, b: Four, c: Four) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

impl Wave<'_> {
    fn reciprocal(&self, square: bool, full: bool) -> Option<Expr> {
        let x = self.table.x;
        let d = x.cols();
        let mut rows: Vec<_> = self
            .z
            .iter()
            .enumerate()
            .filter_map(|(i, z)| {
                let angle = if square { z.abs().asin() } else { z.abs().acos() };
                (1e-4..0.6).contains(&angle).then_some((i, angle))
            })
            .collect();
        if rows.len() < 4 {
            return None;
        }
        rows.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        if square {
            rows.reverse();
        }
        let trace = |m: Product| -> Four { std::array::from_fn(|i| m.value(x.row(rows[i].0))) };
        let terms: Vec<_> = products(d, !square).into_iter().filter(|m| square || m.0[2] == ONE).map(|m| (m, trace(m))).collect();
        let mut factors = vec![(Product([ONE; 3], ONE), ONE)];
        if square {
            for &(m, _) in &terms {
                factors.push((m, ONE));
                for j in m.0[2]..d {
                    factors.push((m, j));
                }
            }
            let limit = if full { 160 } else { 80 };
            if factors.len() > limit {
                factors.sort_by_cached_key(|&(m, j)| {
                    let mut lo = f64::INFINITY;
                    let mut hi = 0f64;
                    for &(i, h) in &rows {
                        let r = x.row(i);
                        let v = (h * m.value(r) * at(r, j)).abs();
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    (hi / lo).to_bits()
                });
                factors.truncate(limit);
            }
        }
        let offset = if square { 1. } else { 0. };
        let mut targets = Vec::new();
        for &(m, j) in &factors {
            for signs in 0..if square { 16 } else { 8 } {
                let q: Four = std::array::from_fn(|i| {
                    let (id, h) = rows[i];
                    let r = x.row(id);
                    let sign = if signs & (1 << i) == 0 { 1. } else { -1. };
                    (sign / h - offset) / (m.value(r) * at(r, j))
                });
                targets.push((q, m, j));
            }
        }
        for w in if square { 0..d } else { ONE..ONE + 1 } {
            let c: Four = std::array::from_fn(|i| at(x.row(rows[i].0), w));
            for (id, &(u, a)) in terms.iter().enumerate() {
                for &(v, b) in &terms[..id] {
                    let denom = det(a, b, c);
                    if denom.abs() < 1e-12 {
                        continue;
                    }
                    let mut normal = [0.; 4];
                    for (i, t) in normal.iter_mut().enumerate() {
                        let mut p = a;
                        let mut q = b;
                        let mut r = c;
                        p.swap(i, 3);
                        q.swap(i, 3);
                        r.swap(i, 3);
                        *t = if i == 3 { denom } else { -det(p, q, r) };
                    }
                    for &(q, m, j) in &targets {
                        let dot: Four = std::array::from_fn(|i| q[i] * normal[i]);
                        if !(dot.iter().sum::<f64>().abs() <= 2e-8 * dot.iter().map(|t| t.abs()).sum::<f64>()) {
                            continue;
                        }
                        let [a, b, c] = [det(q, b, c), det(a, q, c), det(a, b, q)].map(|z| {
                            let k = z / denom;
                            let eps = 2e-7 * k.abs().max(1.);
                            short(k - eps, k + eps).unwrap_or(k)
                        });
                        let h = |r: &[f64]| (offset + m.value(r) * at(r, j) * (a * u.value(r) + b * v.value(r) + c * at(r, w))).recip();
                        let phase = || {
                            let t = constant(a) * u.expr() + constant(b) * v.expr() + constant(c) * var(w);
                            (constant(offset) + m.expr() * var(j) * t).recip()
                        };
                        if square {
                            if !rows.iter().take(8).all(|&(i, _)| (h(x.row(i)).sin().abs() - self.z[i]).abs() < 1e-6) {
                                continue;
                            }
                            if let Some(law) = self.table.verify((self.restore)(phase().sin())) {
                                return Some(law);
                            }
                        } else if let Some(law) = self.check(h, phase) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64], full: bool) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || x.rows() != y.len() || y.len() < 32 {
        return None;
    }
    let panel = Panel { x, y, index: RefCell::new(Index::new()) };
    panel.affine(full).or_else(|| panel.scaled(full)).or_else(|| panel.pole(full)).or_else(|| panel.divided(full))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, text: &str, full: bool) {
        let mut rng = Generator::new(701);
        let x = Mat::from_vec(128, d, rng.uniform_vec(-5., 5., 128 * d));
        let target = parse(text).unwrap();
        let y = Columns::new(&x).eval(&target);
        let law = propose(&x, &y, full).unwrap_or_else(|| panic!("missed {text}"));
        let fresh = Columns::new(&Mat::from_vec(64, d, rng.uniform_vec(-5., 5., 64 * d)));
        assert!(fvu(&fresh.eval(&law), &fresh.eval(&target)).unwrap() <= 1e-22, "{text} -> {law}");
    }

    #[test]
    fn powers_across_many_turns() {
        transfer(6, "x3-2*x1+1+sin((x4-x0+x2*(x1-0.843*x3)/x5)**4.0/x3)", false);
        transfer(5, "0.85*x2**2*x4-2.41*x4+sin(x3*(x1+(x4+x3**2*x0**2*(x0-x1*x1)**2)/x2))", true);
    }

    #[test]
    fn nonintegral_rates_under_scale_and_pole() {
        transfer(5, "x4+2*x2-sin(x3+x1*(x2-x4)*(x0-1.752*x3**2*x2))", false);
        transfer(6, "-x4+5.73*x0**4+x2/(x3*x5*(x1+sin(x5*(x4-0.358*x3*x0*x0/x2))))", true);
    }

    #[test]
    fn reciprocal_phase_with_unobserved_signs() {
        transfer(5, "x2+sin(1/(1+x3*x4**2*(0.737*x2*x4-1.418*x1**2+0.93*x0)))**2", false);
        transfer(5, "0.53+(x2+cos(1/(0.7*x0*x2/x4+1.37*x1/x3)))/(x1*x3)", true);
    }
}
