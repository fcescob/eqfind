use eqfind_core::Mat;
use eqfind_core::linalg::{LinAlgError, dot, mean, solve};

use crate::chart::{Op, arity, map_into};
use crate::support::{max_left, nan_max};

#[derive(Debug)]
pub(crate) struct Abort;

impl From<LinAlgError> for Abort {
    fn from(_: LinAlgError) -> Abort {
        Abort
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Base {
    pub features: Mat,
    pub offset: Vec<f64>,
    pub radius: Vec<f64>,
    pub terms: Vec<Vec<usize>>,
    pub initial: Vec<f64>,
    pub branches: Vec<Op>,
    pub product: bool,
    pub quotient: bool,
}

impl Base {
    pub fn rows(&self) -> usize {
        self.features.cols()
    }
}

#[derive(Default)]
pub(crate) struct Scratch {
    pub u: Vec<f64>,
    pub r: Vec<f64>,
    jac: Vec<f64>,
    width: usize,
    v: Vec<f64>,
    f: Vec<f64>,
    d: Vec<f64>,
    sums: Vec<f64>,
    tape: Vec<f64>,
    slot: usize,
    replay: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Fit {
    pub loss: f64,
    pub p: Vec<f64>,
    pub slope: f64,
    pub center: f64,
}

fn normalize(x: &[f64], u: &mut Vec<f64>, columns: &mut [f64], checked: bool) -> bool {
    let n = x.len();
    let (mut lo, mut hi) = ([f64::INFINITY; 4], [f64::NEG_INFINITY; 4]);
    let (chunks, remainder) = x.as_chunks::<4>();
    for &v in remainder {
        lo[0] = if v < lo[0] { v } else { lo[0] };
        hi[0] = if v > hi[0] { v } else { hi[0] };
    }
    for chunk in chunks {
        for k in 0..4 {
            let v = chunk[k];
            lo[k] = if v < lo[k] { v } else { lo[k] };
            hi[k] = if v > hi[k] { v } else { hi[k] };
        }
    }
    if checked && x.iter().fold(false, |nan, v| nan | v.is_nan()) {
        return false;
    }
    let lo = lo[0].min(lo[1]).min(lo[2].min(lo[3]));
    let hi = hi[0].max(hi[1]).max(hi[2].max(hi[3]));
    let r = (hi - lo) * 0.5;
    if !(0. < r && r < f64::INFINITY) {
        return false;
    }
    let mid = (lo + hi) * 0.5;
    u.clear();
    u.extend(x.iter().map(|&v| (v - mid) / r));
    if !columns.is_empty() {
        let i = x.iter().position(|&v| v == lo).unwrap_or(0);
        let j = x.iter().position(|&v| v == hi).unwrap_or(0);
        for column in columns.chunks_exact_mut(n) {
            let (a, b) = (column[i], column[j]);
            let (shift, tilt) = (0.5 * (a + b), 0.5 * (b - a));
            for (value, &u) in column.iter_mut().zip(u.iter()) {
                *value = (*value - shift - u * tilt) / r;
            }
        }
    }
    true
}

fn may_be_undefined(op: Op) -> bool {
    matches!(op, b'L' | b'P')
}

impl Scratch {
    fn step(&mut self, tangent: bool, lo: usize, hi: usize, op: Op, p: &[f64]) -> bool {
        let n = self.u.len();
        let k = p[0];
        let b = if arity(op) == 2 { p[1] } else { 0. };
        let at = self.slot * n;
        self.slot += 1;
        if self.tape.len() < at + n {
            self.tape.resize(at + n, 0.);
        }
        let Scratch { tape, u, jac, d, replay, .. } = self;
        let v = &mut tape[at..at + n];
        if !*replay {
            map_into(u, op, k, b, v);
        }
        if !tangent {
            return normalize(v, u, &mut [], may_be_undefined(op));
        }
        d.clear();
        d.resize(n, 0.);
        let (old, new) = jac[lo * n..(hi + arity(op)) * n].split_at_mut((hi - lo) * n);
        let (first, second) = new.split_at_mut(n);
        let rows = d.iter_mut().zip(first.iter_mut()).zip(u.iter().zip(v.iter()));
        match op {
            b'E' => rows.for_each(|((d, c), (&u, &v))| {
                *c = u * v;
                *d = k * v;
            }),
            b'L' => rows.for_each(|((d, c), (&u, _))| {
                let t = 1. / (1. + k * u);
                *c = u * t;
                *d = k * t;
            }),
            b'R' => rows.for_each(|((d, c), (&u, &v))| {
                let t = -v * v;
                *c = u * t;
                *d = k * t;
            }),
            b'Q' => rows.for_each(|((d, c), (&u, _))| {
                *d = 2. * (u + k);
                *c = *d;
            }),
            b'P' | b'U' => rows.zip(second.iter_mut()).for_each(|(((d, c), (&u, &v)), s)| {
                let z = u + b;
                *d = if z != 0. { k * v / z } else { 0. };
                *c = v * (if z != 0. { z.abs() } else { 1. }).ln();
                *s = *d;
            }),
            b'S' => rows.zip(second.iter_mut()).for_each(|(((d, c), (&u, _)), s)| {
                let t = (k * u + b).cos();
                *c = u * t;
                *s = t;
                *d = k * t;
            }),
            b'A' => rows.zip(second.iter_mut()).for_each(|(((d, c), (&u, _)), s)| {
                let w = k * u + b;
                let t = 1. / (1. + w * w);
                *c = u * t;
                *s = t;
                *d = k * t;
            }),
            _ => rows.zip(second.iter_mut()).for_each(|(((d, c), (&u, &v)), s)| {
                let t = 1. - v * v;
                *c = u * t;
                *s = t;
                *d = k * t;
            }),
        }
        for column in old.chunks_exact_mut(n) {
            for (value, &d) in column.iter_mut().zip(d.iter()) {
                *value *= d;
            }
        }
        normalize(v, u, &mut jac[lo * n..(hi + arity(op)) * n], may_be_undefined(op))
    }

    fn reserve(&mut self, rows: usize, width: usize) {
        self.width = width;
        if self.jac.len() < rows * width {
            self.jac.resize(rows * width, 0.);
        }
    }

    fn evaluate(&mut self, base: &Base, p: &[f64], tangent: bool) -> bool {
        self.slot = 0;
        let (m, n) = base.features.shape();
        let feature = |j: usize| base.features.row(j);
        let combine = |out: &mut Vec<f64>, features: &[f64]| {
            out.clear();
            out.extend_from_slice(&features[..n]);
            for j in 1..m {
                let weight = p[j - 1];
                out.iter_mut().zip(&features[j * n..(j + 1) * n]).for_each(|(o, f)| *o += weight * f);
            }
        };
        if base.quotient {
            let q = &p[m - 1..2 * m - 1];
            self.d.clear();
            self.d.extend(feature(0).iter().map(|f| f * q[0]));
            for (j, &weight) in q.iter().enumerate().skip(1) {
                self.d.iter_mut().zip(feature(j)).for_each(|(d, f)| *d += weight * f);
            }
            self.d.iter_mut().for_each(|d| *d += 1.);
            combine(&mut self.v, base.features.as_slice());
            self.v.iter_mut().zip(&self.d).for_each(|(v, d)| *v /= d);
            if tangent {
                for (j, column) in self.jac[..(2 * m - 1) * n].chunks_exact_mut(n).enumerate() {
                    if j < m - 1 {
                        column.iter_mut().zip(feature(j + 1)).zip(&self.d).for_each(|((c, f), d)| *c = f / d);
                    } else {
                        let f = feature(j + 1 - m);
                        column.iter_mut().zip(f).zip(self.v.iter().zip(&self.d)).for_each(|((c, f), (v, d))| *c = -v * f / d);
                    }
                }
            }
            let columns = if tangent { &mut self.jac[..(2 * m - 1) * n] } else { &mut [][..] };
            return normalize(&self.v, &mut self.u, columns, true);
        }
        if base.branches.is_empty() {
            if tangent {
                self.jac[..(m - 1) * n].copy_from_slice(&base.features.as_slice()[n..]);
            }
            if m == 1 {
                self.u.clear();
                self.u.extend_from_slice(feature(0));
                return true;
            }
            combine(&mut self.v, base.features.as_slice());
            let columns = if tangent { &mut self.jac[..(m - 1) * n] } else { &mut [][..] };
            return normalize(&self.v, &mut self.u, columns, true);
        }
        self.f.clear();
        self.f.extend_from_slice(base.features.as_slice());
        let first = if base.product { m } else { m - 1 };
        let mut j = first;
        for (i, &op) in base.branches.iter().enumerate() {
            if op == b'I' {
                continue;
            }
            self.u.clear();
            self.u.extend_from_slice(&self.f[i * n..(i + 1) * n]);
            if !self.step(tangent, j, j, op, &p[j..]) {
                return false;
            }
            self.f[i * n..(i + 1) * n].copy_from_slice(&self.u);
            j += arity(op);
        }
        if base.product {
            self.f[..n].iter_mut().for_each(|f| *f += p[0]);
            self.f[n..2 * n].iter_mut().for_each(|f| *f += p[1]);
            self.v.clear();
            self.v.extend(self.f[..n].iter().zip(&self.f[n..2 * n]).map(|(a, b)| a * b));
        } else {
            combine(&mut self.v, &self.f);
        }
        if tangent {
            let (head, charts) = self.jac[..j * n].split_at_mut(first * n);
            if base.product {
                head[..n].copy_from_slice(&self.f[n..2 * n]);
                head[n..].copy_from_slice(&self.f[..n]);
            } else {
                head.copy_from_slice(&self.f[n..]);
            }
            let mut columns = charts.chunks_exact_mut(n);
            for (i, &op) in base.branches.iter().enumerate() {
                for column in columns.by_ref().take(arity(op)) {
                    if base.product {
                        column.iter_mut().zip(&self.f[(1 - i) * n..(2 - i) * n]).for_each(|(c, f)| *c *= f);
                    } else {
                        let weight = if i == 0 { 1. } else { p[i - 1] };
                        column.iter_mut().for_each(|c| *c *= weight);
                    }
                }
            }
        }
        let columns = if tangent { &mut self.jac[..j * n] } else { &mut [][..] };
        normalize(&self.v, &mut self.u, columns, true)
    }

    pub fn primitive(&mut self, base: &Base, p: &[f64], tangent: bool) -> bool {
        if tangent {
            self.reserve(base.rows(), base.initial.len());
        }
        self.evaluate(base, p, tangent)
    }

    fn profile(&mut self, base: &Base, word: &[Op], p: &[f64], tangent: bool) -> bool {
        if tangent {
            self.reserve(base.rows(), p.len());
        }
        if !self.evaluate(base, p, tangent) {
            return false;
        }
        let mut j = base.initial.len();
        for &op in word {
            if !self.step(tangent, 0, j, op, &p[j..]) {
                return false;
            }
            j += arity(op);
        }
        true
    }

    pub fn project(&mut self, base: &Base, word: &[Op], p: &[f64], y: &[f64], tangent: bool) -> Option<(f64, f64)> {
        self.projection(base, word, p, y, tangent, false)
    }

    fn projection(&mut self, base: &Base, word: &[Op], p: &[f64], y: &[f64], tangent: bool, known: bool) -> Option<(f64, f64)> {
        self.replay = known;
        let valid = self.profile(base, word, p, tangent);
        self.replay = false;
        if !valid {
            return None;
        }
        let n = self.u.len();
        let center = mean(&self.u);
        if center.is_nan() {
            return None;
        }
        self.v.clear();
        self.v.extend(self.u.iter().map(|u| u - center));
        let v = &self.v;
        let norm = dot(v, v);
        let slope = dot(v, y) / norm;
        self.r.clear();
        self.r.extend(v.iter().zip(y).map(|(v, y)| slope * v - y));
        let w = self.width;
        if tangent && w > 0 {
            self.sums.clear();
            for group in self.jac[..w * n].chunks(4 * n) {
                let mut sums = [0f64; 4];
                if group.len() == 4 * n {
                    let (a, rest) = group.split_at(n);
                    let (b, rest) = rest.split_at(n);
                    let (c, d) = rest.split_at(n);
                    for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
                        sums[0] += a;
                        sums[1] += b;
                        sums[2] += c;
                        sums[3] += d;
                    }
                } else {
                    for (sum, column) in sums.iter_mut().zip(group.chunks_exact(n)) {
                        *sum = column.iter().fold(0., |sum, x| sum + x);
                    }
                }
                self.sums.extend_from_slice(&sums[..group.len() / n]);
            }
            for (column, sum) in self.jac[..w * n].chunks_exact_mut(n).zip(&self.sums) {
                let center = sum / n as f64;
                column.iter_mut().for_each(|x| *x -= center);
                let along = dot(v, column) / norm;
                column.iter_mut().zip(v).for_each(|(x, v)| *x = (*x - v * along) * slope);
            }
        }
        Some((slope, center))
    }

    fn tangent_columns(&self) -> &[f64] {
        &self.jac[..self.width * self.u.len()]
    }

    pub fn tangent_is_finite(&self) -> bool {
        self.tangent_columns().iter().fold(true, |finite, x| finite & x.is_finite())
    }

    pub fn tangent(&self) -> Mat {
        let n = self.u.len();
        let columns = self.tangent_columns();
        Mat::from_fn(n, self.width, |row, c| columns[c * n + row])
    }
}

pub(crate) fn fit(scratch: &mut Scratch, base: &Base, word: &[Op], start: &[f64], y: &[f64], steps: usize, warm: bool) -> Result<Option<Fit>, Abort> {
    let mut p = if warm { start.to_vec() } else { [base.initial.as_slice(), start].concat() };
    let count = p.len();
    let n = y.len();
    let mut best = None;
    let mut damping = 1e-7;
    let mut gram = Mat::zeros(count, count);
    let mut system = Mat::zeros(count, count);
    let mut rhs = vec![0.; count];
    let mut diagonal = vec![0.; count];
    let mut q = vec![0.; count];
    let mut known = false;
    'outer: for _ in 0..steps {
        let Some((slope, center)) = scratch.projection(base, word, &p, y, true, std::mem::take(&mut known)) else { break };
        let loss = dot(&scratch.r, &scratch.r);
        best = Some(Fit { loss, p: p.clone(), slope, center });
        if loss < 1e-28 || count == 0 || !scratch.tangent_is_finite() {
            break;
        }
        let columns = scratch.tangent_columns();
        for a in 0..count {
            let column = &columns[a * n..(a + 1) * n];
            rhs[a] = dot(column, &scratch.r);
            for b in a..count {
                let value = dot(column, &columns[b * n..(b + 1) * n]);
                gram[(a, b)] = value;
                gram[(b, a)] = value;
            }
            diagonal[a] = gram[(a, a)];
        }
        let peak = diagonal.iter().fold(f64::NEG_INFINITY, |m, &x| nan_max(m, x));
        let floor = max_left(peak * 1e-14, 1e-30);
        diagonal.iter_mut().for_each(|x| *x = nan_max(*x, floor));
        for _ in 0..6 {
            system.as_mut_slice().copy_from_slice(gram.as_slice());
            for a in 0..count {
                system[(a, a)] += damping * diagonal[a];
            }
            let delta = solve(&system, &rhs)?;
            for ((q, p), delta) in q.iter_mut().zip(&p).zip(&delta) {
                *q = p - delta;
            }
            if let Some((slope, center)) = scratch.project(base, word, &q, y, false) {
                let trial = dot(&scratch.r, &scratch.r);
                if trial < loss * (1. - 1e-10) {
                    p.copy_from_slice(&q);
                    best = Some(Fit { loss: trial, p: p.clone(), slope, center });
                    damping = max_left(1e-15, damping * 0.12);
                    known = true;
                    continue 'outer;
                }
            }
            damping *= 20.;
        }
        break;
    }
    Ok(best)
}
