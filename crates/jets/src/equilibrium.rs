use std::cell::RefCell;
use std::cmp::Ordering;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{self, cond, eigh, lstsq_gelsy, matrix_rank, null_space, qr, solve_triangular, svd};
use eqfind_core::{Expr, Mat};
use eqfind_optimize::{LsqMethod, LsqOptions, TryLsqError, XScale, try_least_squares};
use rayon::prelude::*;

use crate::support::{axpy, dot, fsum};

const FUNCTIONS: usize = 3;
const NAMES: [&str; FUNCTIONS] = ["tanh", "sin", "atan"];

#[inline]
fn apply(kind: u8, z: f64) -> f64 {
    match kind {
        0 => z.tanh(),
        1 => z.sin(),
        _ => z.atan(),
    }
}

#[inline]
fn derivative(kind: u8, z: f64, value: f64) -> f64 {
    match kind {
        0 => 1. - value * value,
        1 => z.cos(),
        _ => 1. / (1. + z * z),
    }
}

fn contraction(kinds: &[u8], weights: &[f64]) -> f64 {
    let waves = || kinds.iter().zip(weights).filter(|(k, _)| **k == 1).map(|(_, w)| w.abs());
    let monotone = || kinds.iter().zip(weights).filter(|(k, _)| **k != 1).map(|(_, &w)| w);
    let upper = fsum(waves().chain(monotone().filter(|&w| w > 0.)));
    let lower = fsum(waves().chain(monotone().filter(|&w| w < 0.).map(|w| -w)));
    upper.max(lower).next_up()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostics {
    pub contraction_bound: f64,
    pub loss: f64,
    pub max_residual: f64,
    pub max_prediction_error_bound: f64,
    pub jacobian_condition: f64,
    pub evaluations: usize,
    pub functions: Vec<&'static str>,
    pub affine: Vec<f64>,
    pub weights: Vec<f64>,
    pub directions: Mat,
}

#[derive(Clone, Debug)]
pub struct Equilibrium {
    pub relation: Expr,
    pub coordinates: Vec<Expr>,
    pub diagnostics: Diagnostics,
    affine: Vec<f64>,
    directions: Mat,
    kinds: Vec<u8>,
    weights: Vec<f64>,
    bound: f64,
}

impl Equilibrium {
    pub fn predict(&self, x: &Mat) -> Vec<f64> {
        let radius = fsum(self.kinds.iter().zip(&self.weights).map(|(&k, w)| w.abs() * if k == 2 { std::f64::consts::FRAC_PI_2 } else { 1. }));
        let mut offsets = vec![0.; self.kinds.len()];
        x.row_iter()
            .map(|row| {
                let center = linalg::dot(row, &self.affine[1..]) + self.affine[0];
                for (offset, direction) in offsets.iter_mut().zip(self.directions.row_iter()) {
                    *offset = linalg::dot(direction, row);
                }
                let (mut lo, mut hi) = (center - radius, center + radius);
                let tol = 16. * f64::EPSILON * center.abs().max(1.);
                let mut t = center;
                for iteration in 0..64 {
                    let (mut residual, mut slope) = (t - center, 1.);
                    for ((&k, w), offset) in self.kinds.iter().zip(&self.weights).zip(&offsets) {
                        let z = t + offset;
                        let value = apply(k, z);
                        residual -= w * value;
                        slope -= w * derivative(k, z, value);
                    }
                    if residual < 0. {
                        lo = t;
                    }
                    if residual > 0. {
                        hi = t;
                    }
                    if residual.abs() <= tol * (1. - self.bound) || hi - lo <= tol {
                        break;
                    }
                    let mut mid = lo + 0.5 * (hi - lo);
                    if iteration < 10 {
                        let proposal = t - residual / slope;
                        if proposal > lo && proposal < hi {
                            mid = proposal;
                        }
                    }
                    t = mid;
                }
                t
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
struct Abort;

fn solve(matrix: &Mat, rhs: &[f64]) -> Result<Vec<f64>, Abort> {
    lstsq_gelsy(matrix, rhs, None).map(|fit| fit.x).map_err(|_| Abort)
}

fn remove(basis: &[Vec<f64>], values: &mut [f64], scratch: &mut [f64]) {
    scratch.fill(0.);
    for q in basis {
        axpy(dot(values, q), q, scratch);
    }
    for (v, p) in values.iter_mut().zip(scratch.iter()) {
        *v -= p;
    }
}

fn column_means(x: &Mat) -> Vec<f64> {
    let mut sums = vec![0.; x.cols()];
    for row in x.row_iter() {
        for (s, v) in sums.iter_mut().zip(row) {
            *s += v;
        }
    }
    sums.iter().map(|s| s / x.rows() as f64).collect()
}

fn combine(columns: &[Vec<f64>], weights: impl Iterator<Item = f64>, out: &mut [f64]) {
    out.fill(0.);
    for (column, w) in columns.iter().zip(weights) {
        axpy(w, column, out);
    }
}

fn ridge_plane(x: &[Vec<f64>], basis_q: &[Vec<f64>], target: &[f64]) -> Result<(Mat, f64), Abort> {
    let (n, d) = (target.len(), x.len());
    let pairs: Vec<(usize, usize)> = (0..d).flat_map(|i| (i..d).map(move |j| (i, j))).collect();
    let triples = combinations_with_replacement(d, 3);
    let mut columns: Vec<Vec<f64>> = basis_q.to_vec();
    for &(i, j) in &pairs {
        columns.push(x[i].iter().zip(&x[j]).map(|(a, b)| a * b).collect());
    }
    for t in &triples {
        columns.push((0..n).map(|r| x[t[0]][r] * x[t[1]][r] * x[t[2]][r]).collect());
    }
    let coef = solve(&Mat::from_cols(&columns), target)?;
    let coef = &coef[d + 1..];
    let mut hessian = Mat::zeros(d, d);
    for (&(i, j), c) in pairs.iter().zip(coef) {
        hessian[(i, j)] = *c;
    }
    let at = |a: usize, b: usize, c: usize| (a * d + b) * d + c;
    let mut cubic = vec![0.; d * d * d];
    for (t, c) in triples.iter().zip(&coef[pairs.len()..]) {
        cubic[at(t[0], t[1], t[2])] = *c;
    }
    let mut once = vec![0.; d * d * d];
    let mut full = vec![0.; d * d * d];
    for a in 0..d {
        for b in 0..d {
            for c in 0..d {
                once[at(a, b, c)] = cubic[at(a, b, c)] + cubic[at(a, c, b)];
            }
        }
    }
    for a in 0..d {
        for b in 0..d {
            for c in 0..d {
                full[at(a, b, c)] = once[at(a, b, c)] + once[at(b, a, c)] + once[at(b, c, a)];
            }
        }
    }
    let unfolded = Mat::from_fn(d, d + d * d, |a, c| if c < d { hessian[(a, c)] + hessian[(c, a)] } else { 0.5 * full[a * d * d + c - d] });
    let mut plane = svd(&unfolded).map_err(|_| Abort)?.u.select_cols(&[0, 1]);

    const DEGREE: usize = 6;
    let exponents: Vec<(usize, usize)> = (2..=DEGREE).flat_map(|p| (0..=p).map(move |a| (a, p - a))).collect();
    let mut scratch = vec![0.; n];
    let mut powers = vec![vec![vec![1.; n]; DEGREE + 1]; 2];
    let mut unexplained = target.to_vec();
    let mut z = vec![0.; n];
    for _ in 0..6 {
        for (side, power) in powers.iter_mut().enumerate() {
            combine(x, (0..d).map(|a| plane[(a, side)]), &mut z);
            for p in 1..=DEGREE {
                let (low, high) = power.split_at_mut(p);
                for ((out, prev), z) in high[0].iter_mut().zip(&low[p - 1]).zip(&z) {
                    *out = prev * z;
                }
            }
        }
        let (u, v) = (&powers[0], &powers[1]);
        let mut basis: Vec<Vec<f64>> = exponents
            .iter()
            .map(|&(i, j)| {
                let mut row: Vec<f64> = u[i].iter().zip(&v[j]).map(|(a, b)| a * b).collect();
                remove(basis_q, &mut row, &mut scratch);
                row
            })
            .collect();
        let w = solve(&Mat::from_cols(&basis), target)?;
        let below = |k: usize| (k + DEGREE) % (DEGREE + 1);
        let mut grad = [vec![0.; n], vec![0.; n]];
        for (&(i, j), w) in exponents.iter().zip(&w) {
            let (wi, wj) = (w * i as f64, w * j as f64);
            for r in 0..n {
                grad[0][r] += wi * (u[below(i)][r] * v[j][r]);
                grad[1][r] += wj * (u[i][r] * v[below(j)][r]);
            }
        }
        let complement = null_space(&plane.t(), None).map_err(|_| Abort)?;
        let free = complement.cols();
        let along: Vec<Vec<f64>> = (0..free)
            .map(|c| {
                let mut out = vec![0.; n];
                combine(x, (0..d).map(|a| complement[(a, c)]), &mut out);
                out
            })
            .collect();
        let mut tangent: Vec<Vec<f64>> = Vec::with_capacity(2 * free + basis.len());
        for g in &grad {
            for direction in &along {
                let mut row: Vec<f64> = g.iter().zip(direction).map(|(a, b)| a * b).collect();
                remove(basis_q, &mut row, &mut scratch);
                tangent.push(row);
            }
        }
        unexplained.copy_from_slice(target);
        for (w, b) in w.iter().zip(&basis) {
            axpy(-w, b, &mut unexplained);
        }
        let moves = tangent.len();
        tangent.append(&mut basis);
        let delta = solve(&Mat::from_cols(&tangent), &unexplained)?;
        let delta = &delta[..moves];
        if linalg::norm(delta) < 1e-4 {
            break;
        }
        let moved = Mat::from_fn(d, 2, |a, side| plane[(a, side)] + (0..free).map(|c| complement[(a, c)] * delta[side * free + c]).sum::<f64>());
        plane = qr(&moved).0;
    }
    Ok((plane, linalg::norm(&unexplained)))
}

#[derive(Clone, Debug)]
struct Fit {
    loss: f64,
    kinds: Vec<u8>,
    directions: Mat,
    residual: Vec<f64>,
    evaluations: usize,
    id: usize,
}

type Request = (Vec<u8>, Mat, bool);
type Seed = (f64, Request);

struct Seeds {
    unshifted: Vec<Seed>,
    singles: Vec<Seed>,
    pairs: Vec<Seed>,
    unexplained: f64,
}

struct Atoms {
    v: Mat,
    h: Vec<f64>,
    slopes: Vec<f64>,
    unexplained: f64,
}

struct Profile {
    n: usize,
    d: usize,
    scale: Vec<f64>,
    a: Vec<Vec<f64>>,
    centered: Vec<Vec<f64>>,
    design: Mat,
    q: Vec<Vec<f64>>,
    beta: Vec<f64>,
    y: Vec<f64>,
    r: Vec<f64>,
    norm: f64,
}

struct State {
    fresh: bool,
    previous: Vec<f64>,
    z: Vec<f64>,
    raw: Vec<f64>,
    h: Vec<f64>,
    inverse: Vec<f64>,
    c: Vec<f64>,
    residual: Vec<f64>,
    scratch: Vec<f64>,
    failed: bool,
}

impl State {
    fn new(n: usize, m: usize, d: usize) -> State {
        State {
            fresh: false,
            previous: vec![0.; m * d],
            z: vec![0.; m * n],
            raw: vec![0.; m * n],
            h: vec![0.; m * n],
            inverse: vec![0.; m * n],
            c: vec![0.; m],
            residual: vec![0.; n],
            scratch: vec![0.; n],
            failed: false,
        }
    }
}

fn pseudo_inverse(rows: &[f64], n: usize, out: &mut [f64]) -> Result<(), Abort> {
    let m = rows.len() / n;
    if rows.iter().any(|v| !v.is_finite()) {
        return Err(Abort);
    }
    if m == 1 {
        let norm = dot(rows, rows).sqrt();
        let inv = if norm > 0. { 1. / norm } else { 0. };
        for (o, v) in out.iter_mut().zip(rows) {
            *o = inv * (v * inv);
        }
        return Ok(());
    }
    let (q, upper) = qr(&Mat::from_fn(n, m, |r, c| rows[c * n + r]));
    let parts = svd(&upper).map_err(|_| Abort)?;
    let cutoff = 1e-15 * parts.s[0];
    out.fill(0.);
    let mut left = vec![0.; n];
    for (l, &s) in parts.s.iter().enumerate() {
        if !(s > cutoff) {
            continue;
        }
        for (r, value) in left.iter_mut().enumerate() {
            *value = (0..m).map(|c| q[(r, c)] * parts.u[(c, l)]).sum::<f64>() / s;
        }
        for (i, row) in out.chunks_exact_mut(n).enumerate() {
            axpy(parts.vt[(l, i)], &left, row);
        }
    }
    Ok(())
}

impl Profile {
    fn new(x: &Mat, y: &[f64]) -> Result<Profile, Abort> {
        let (n, d) = x.shape();
        let means = column_means(x);
        let mut scale = vec![0.; d];
        for row in x.row_iter() {
            for ((s, v), m) in scale.iter_mut().zip(row).zip(&means) {
                *s += (v - m) * (v - m);
            }
        }
        scale.iter_mut().for_each(|s| *s = (*s / n as f64).sqrt());
        let standardized = Mat::from_fn(n, d, |r, c| x[(r, c)] / scale[c]);
        let means = column_means(&standardized);
        let a = standardized.columns();
        let centered = a.iter().zip(&means).map(|(column, m)| column.iter().map(|v| v - m).collect()).collect();
        let design = Mat::from_fn(n, d + 1, |r, c| if c == 0 { 1. } else { standardized[(r, c - 1)] });
        let (q, upper) = qr(&design);
        let beta = solve_triangular(&upper, &q.tmatvec(y), false, false).map_err(|_| Abort)?;
        let r: Vec<f64> = y.iter().zip(design.matvec(&beta)).map(|(y, fitted)| y - fitted).collect();
        let norm = linalg::norm(&r);
        Ok(Profile { n, d, scale, a, centered, design, q: q.columns(), beta: beta[1..].to_vec(), y: y.to_vec(), r, norm })
    }

    fn project(&self, values: &mut [f64], rebase: bool, scratch: &mut [f64]) {
        remove(&self.q, values, scratch);
        if rebase {
            for (v, r) in values.iter_mut().zip(&self.r) {
                *v -= r;
            }
        }
    }

    fn argument(&self, direction: &[f64], z: &mut [f64]) {
        combine(&self.a, direction.iter().copied(), z);
        for (z, y) in z.iter_mut().zip(&self.y) {
            *z += y;
        }
    }

    fn features(&self, kinds: &[u8], v: &[f64], z: &mut [f64], values: &mut [f64]) {
        let (n, d) = (self.n, self.d);
        for (i, &kind) in kinds.iter().enumerate() {
            let (z, values) = (&mut z[i * n..(i + 1) * n], &mut values[i * n..(i + 1) * n]);
            self.argument(&v[i * d..(i + 1) * d], z);
            for (value, &z) in values.iter_mut().zip(z.iter()) {
                *value = apply(kind, z);
            }
        }
    }

    fn objective(&self, kinds: &[u8], rebase: bool, v: &[f64], s: &mut State) -> Result<(), Abort> {
        let (n, m) = (self.n, kinds.len());
        s.fresh = true;
        s.previous.copy_from_slice(v);
        self.features(kinds, v, &mut s.z, &mut s.raw);
        s.h.copy_from_slice(&s.raw);
        for row in s.h.chunks_exact_mut(n) {
            self.project(row, rebase, &mut s.scratch);
        }
        pseudo_inverse(&s.h, n, &mut s.inverse)?;
        for (c, row) in s.c.iter_mut().zip(s.inverse.chunks_exact(n)) {
            *c = dot(row, &self.r);
        }
        if rebase && s.c.iter().sum::<f64>() < -0.5 {
            let (head, tail) = s.inverse.split_at_mut(n);
            if m > 1 {
                let (base, others) = s.h.split_at(n);
                let shifted: Vec<f64> = others.chunks_exact(n).flat_map(|row| row.iter().zip(base).map(|(a, b)| a - b)).collect();
                pseudo_inverse(&shifted, n, tail)?;
            }
            head.fill(0.);
            for row in tail.chunks_exact(n) {
                for (h, t) in head.iter_mut().zip(row) {
                    *h += t;
                }
            }
            head.iter_mut().for_each(|h| *h = -*h);
            let shifted: Vec<f64> = self.r.iter().zip(&s.h[..n]).map(|(r, h)| r + 0.5 * h).collect();
            for (c, row) in s.c.iter_mut().zip(s.inverse.chunks_exact(n)) {
                *c = dot(row, &shifted);
            }
            s.c[0] -= 0.5;
        }
        s.residual.fill(0.);
        for (c, h) in s.c.iter().zip(s.h.chunks_exact(n)) {
            axpy(*c, h, &mut s.residual);
        }
        for (out, r) in s.residual.iter_mut().zip(&self.r) {
            *out -= r;
        }
        Ok(())
    }

    fn jacobian(&self, kinds: &[u8], s: &mut State) -> Mat {
        let (n, d, m) = (self.n, self.d, kinds.len());
        let mut row = vec![0.; n];
        let mut slopes = vec![0.; n];
        let mut along = vec![0.; m];
        let mut out = Mat::zeros(n, m * d);
        for (i, &kind) in kinds.iter().enumerate() {
            let (z, raw) = (&s.z[i * n..(i + 1) * n], &s.raw[i * n..(i + 1) * n]);
            for ((slope, &z), &value) in slopes.iter_mut().zip(z).zip(raw) {
                *slope = derivative(kind, z, value);
            }
            let (own, c) = (&s.inverse[i * n..(i + 1) * n], s.c[i]);
            for (a, column) in self.a.iter().enumerate() {
                for ((out, slope), reading) in row.iter_mut().zip(&slopes).zip(column) {
                    *out = slope * reading;
                }
                remove(&self.q, &mut row, &mut s.scratch);
                let correction = dot(&row, &s.residual);
                for (weight, h) in along.iter_mut().zip(s.h.chunks_exact(n)) {
                    *weight = dot(&row, h);
                }
                for (weight, inverse) in along.iter().zip(s.inverse.chunks_exact(n)) {
                    axpy(-weight, inverse, &mut row);
                }
                let at = i * d + a;
                for ((target, value), inv) in out.as_mut_slice().iter_mut().skip(at).step_by(m * d).zip(&row).zip(own) {
                    *target = value * c - correction * inv;
                }
            }
        }
        out
    }

    fn fit(&self, kinds: &[u8], v: &Mat, rebase: bool) -> Result<Fit, Abort> {
        let m = kinds.len();
        let state = RefCell::new(State::new(self.n, m, self.d));
        let options = LsqOptions {
            jac: Some(Box::new(|x: &[f64]| {
                let mut s = state.borrow_mut();
                if (!s.fresh || s.previous != x) && self.objective(kinds, rebase, x, &mut s).is_err() {
                    s.failed = true;
                }
                self.jacobian(kinds, &mut s)
            })),
            bounds: None,
            method: LsqMethod::Lm,
            ftol: Some(1e-13),
            xtol: Some(1e-13),
            gtol: Some(1e-13),
            x_scale: XScale::Scalar(1.),
            max_nfev: Some(50),
        };
        let residuals = |x: &[f64]| {
            let mut s = state.borrow_mut();
            self.objective(kinds, rebase, x, &mut s)?;
            Ok::<_, Abort>(s.residual.clone())
        };
        let result = match try_least_squares(residuals, v.as_slice(), &options) {
            Ok(result) => result,
            Err(TryLsqError::Fun(abort)) => return Err(abort),
            Err(TryLsqError::Lsq(_)) => return Err(Abort),
        };
        if state.borrow().failed {
            return Err(Abort);
        }
        Ok(Fit {
            loss: linalg::norm(&result.fun) / self.norm,
            kinds: kinds.to_vec(),
            directions: Mat::from_vec(m, self.d, result.x),
            residual: result.fun,
            evaluations: result.nfev,
            id: usize::MAX,
        })
    }

    fn atoms(&self, target: &[f64]) -> Result<Atoms, Abort> {
        let (n, d) = (self.n, self.d);
        let (plane, unexplained) = ridge_plane(&self.centered, &self.q, target)?;
        const RADII: [f64; 8] = [0.2, 0.4, 0.7, 1.0, 1.4, 1.9, 2.6, 3.6];
        const ANGLES: usize = 32;
        let step = 2. * std::f64::consts::PI / ANGLES as f64;
        let seeds = ANGLES * RADII.len();
        let mut v = Mat::zeros(seeds, d);
        for angle in 0..ANGLES {
            let (cos, sin) = ((angle as f64 * step).cos(), (angle as f64 * step).sin());
            for (k, radius) in RADII.iter().enumerate() {
                let row = v.row_mut(angle * RADII.len() + k);
                for a in 0..d {
                    let unit = plane[(a, 0)] * cos + plane[(a, 1)] * sin;
                    row[a] = unit * radius - self.beta[a];
                }
            }
        }
        let mut by_seed = vec![0.; FUNCTIONS * seeds * n];
        let mut slope_by_seed = vec![0.; FUNCTIONS * seeds];
        let run = |(seed, (values, slopes)): (usize, (&mut [f64], &mut [f64]))| {
            let (mut z, mut steep, mut scratch) = (vec![0.; n], vec![0.; n], vec![0.; n]);
            self.argument(v.row(seed), &mut z);
            for (kind, (values, slope)) in values.chunks_exact_mut(n).zip(slopes).enumerate() {
                for ((out, s), &z) in values.iter_mut().zip(&mut steep).zip(&z) {
                    *out = apply(kind as u8, z);
                    *s = derivative(kind as u8, z, *out);
                }
                *slope = linalg::mean(&steep);
                self.project(values, false, &mut scratch);
            }
        };
        if rayon::current_num_threads() > 1 {
            by_seed.par_chunks_exact_mut(FUNCTIONS * n).zip(slope_by_seed.par_chunks_exact_mut(FUNCTIONS)).enumerate().for_each(run);
        } else {
            let slopes = slope_by_seed.as_chunks_mut::<FUNCTIONS>().0.iter_mut().map(|chunk| &mut chunk[..]);
            by_seed.chunks_exact_mut(FUNCTIONS * n).zip(slopes).enumerate().for_each(run);
        }
        let mut h = vec![0.; FUNCTIONS * seeds * n];
        let mut slopes = vec![0.; FUNCTIONS * seeds];
        for seed in 0..seeds {
            for kind in 0..FUNCTIONS {
                let (from, to) = ((seed * FUNCTIONS + kind) * n, (kind * seeds + seed) * n);
                h[to..to + n].copy_from_slice(&by_seed[from..from + n]);
                slopes[kind * seeds + seed] = slope_by_seed[seed * FUNCTIONS + kind];
            }
        }
        Ok(Atoms { v, h, slopes, unexplained })
    }

    fn seeds(&self) -> Result<Seeds, Abort> {
        let n = self.n;
        let Atoms { v, mut h, slopes, unexplained } = self.atoms(&self.r)?;
        let p = v.rows();
        let direct: Vec<f64> =
            h.chunks_exact(n).map(|row| (dot(row, &self.r).abs() / self.norm) / (dot(row, row) + (0.18 * self.norm).powi(2)).sqrt()).collect();
        for (row, slope) in h.chunks_exact_mut(n).zip(&slopes) {
            axpy(-slope, &self.r, row);
            let size = (dot(row, row) + (0.1 * self.norm).powi(2)).sqrt();
            row.iter_mut().for_each(|v| *v /= size);
        }
        let corr: Vec<f64> = h.chunks_exact(n).map(|row| dot(row, &self.r) / self.norm).collect();
        let (mut singles, mut pairs, mut unshifted) = (Vec::new(), Vec::new(), Vec::new());
        let pick = |rows: &[usize]| v.select_rows(rows);
        for i in 0..FUNCTIONS {
            let block: Vec<f64> = corr[i * p..(i + 1) * p].iter().map(|c| c.abs()).collect();
            let k = linalg::argmax(&block);
            singles.push((block[k], (vec![i as u8], pick(&[k]), true)));
            let k = linalg::argmax(&direct[i * p..(i + 1) * p]);
            let best = direct[i * p + k];
            if best > 0.9 {
                unshifted.push((best, (vec![i as u8], pick(&[k]), false)));
            }
        }
        for kinds in combinations_with_replacement(FUNCTIONS, 2) {
            let (i, j) = (kinds[0], kinds[1]);
            let row = |k: usize, x: usize| &h[(k * p + x) * n..(k * p + x + 1) * n];
            let best_of_row = |x: usize| {
                let a = corr[i * p + x];
                let left = row(i, x);
                let mut best = (f64::NEG_INFINITY, usize::MAX);
                for y in if i == j { x + 1 } else { 0 }..p {
                    let b = corr[j * p + y];
                    let g = dot(left, row(j, y));
                    let score = (a * a + b * b - 2. * a * b * g) / (1. - g * g).max(f64::EPSILON);
                    if score.is_nan() {
                        return (score, y);
                    }
                    if score > best.0 {
                        best = (score, y);
                    }
                }
                best
            };
            let rows: Vec<(f64, usize)> =
                if rayon::current_num_threads() > 1 { (0..p).into_par_iter().map(best_of_row).collect() } else { (0..p).map(best_of_row).collect() };
            let mut best = (f64::NEG_INFINITY, 0, 0);
            for (x, &(score, y)) in rows.iter().enumerate() {
                if score.is_nan() {
                    best = (score, x, y);
                    break;
                }
                if y != usize::MAX && score > best.0 {
                    best = (score, x, y);
                }
            }
            pairs.push((best.0, (vec![i as u8, j as u8], pick(&[best.1, best.2]), true)));
        }
        Ok(Seeds { unshifted, singles, pairs, unexplained })
    }

    fn grow(&self, fit: &Fit) -> Result<Vec<Seed>, Abort> {
        let (n, m) = (self.n, fit.kinds.len());
        let deflated: Vec<f64> = fit.residual.iter().map(|r| -r).collect();
        let Atoms { v, mut h, slopes, .. } = self.atoms(&deflated)?;
        let mut scratch = vec![0.; n];
        let mut z = vec![0.; m * n];
        let mut current = vec![0.; m * n];
        self.features(&fit.kinds, fit.directions.as_slice(), &mut z, &mut current);
        for row in current.chunks_exact_mut(n) {
            self.project(row, true, &mut scratch);
        }
        let fitted = qr(&Mat::from_cols(&current.chunks_exact(n).collect::<Vec<_>>())).0.columns();
        let penalty = 0.05 * linalg::norm(&fit.residual);
        let gain: Vec<f64> = h
            .chunks_exact_mut(n)
            .zip(&slopes)
            .map(|(row, slope)| {
                axpy(-slope, &self.r, row);
                remove(&fitted, row, &mut scratch);
                dot(row, &fit.residual).abs() / (dot(row, row) + penalty * penalty).sqrt()
            })
            .collect();
        let p = v.rows();
        let mut seeds = Vec::with_capacity(FUNCTIONS);
        for i in 0..FUNCTIONS {
            let k = linalg::argmax(&gain[i * p..(i + 1) * p]);
            let mut kinds = fit.kinds.clone();
            kinds.push(i as u8);
            let mut directions = fit.directions.as_slice().to_vec();
            directions.extend_from_slice(v.row(k));
            seeds.push((gain[i * p + k], (kinds, Mat::from_vec(m + 1, self.d, directions), true)));
        }
        Ok(descending(seeds))
    }

    fn split(&self, single: &Fit) -> Result<Option<Request>, Abort> {
        let (n, d) = (self.n, self.d);
        let k = single.kinds[0];
        let v = single.directions.row(0);
        let mut z = vec![0.; n];
        self.argument(v, &mut z);
        let f: Vec<f64> = z.iter().map(|&z| apply(k, z)).collect();
        let slope: Vec<f64> = z.iter().zip(&f).map(|(&z, &f)| derivative(k, z, f)).collect();
        let curvature: Vec<f64> = (0..n)
            .map(|r| match k {
                0 => -2. * f[r] * slope[r],
                1 => -f[r],
                _ => -2. * z[r] * (slope[r] * slope[r]),
            })
            .collect();
        let pairs: Vec<(usize, usize)> = (0..d).flat_map(|i| (i..d).map(move |j| (i, j))).collect();
        let mut columns = self.q.clone();
        columns.push(f);
        for a in &self.a {
            columns.push(slope.iter().zip(a).map(|(s, a)| s * a).collect());
        }
        for &(i, j) in &pairs {
            columns.push((0..n).map(|r| curvature[r] * self.a[i][r] * self.a[j][r]).collect());
        }
        let coef = solve(&Mat::from_cols(&columns), &self.y)?;
        let amplitude = coef[self.q.len()];
        if amplitude == 0. {
            return Ok(None);
        }
        let mut matrix = Mat::zeros(d, d);
        for (&(i, j), c) in pairs.iter().zip(&coef[coef.len() - pairs.len()..]) {
            matrix[(i, j)] += *c;
            matrix[(j, i)] += *c;
        }
        let (values, axes) = eigh(&matrix).map_err(|_| Abort)?;
        let magnitudes: Vec<f64> = values.iter().map(|v| v.abs()).collect();
        let index = linalg::argmax(&magnitudes);
        let reach = (values[index] / amplitude).abs().sqrt();
        let mut directions = Mat::zeros(2, d);
        for a in 0..d {
            let delta = reach * axes[(a, index)];
            directions[(0, a)] = v[a] - delta;
            directions[(1, a)] = v[a] + delta;
        }
        Ok(Some((vec![k, k], directions, true)))
    }

    fn certify(&self, fit: &Fit, evaluations: usize) -> Result<Option<Equilibrium>, Abort> {
        let (n, d, m) = (self.n, self.d, fit.kinds.len());
        let kinds = &fit.kinds;
        let (mut z, mut values) = (vec![0.; m * n], vec![0.; m * n]);
        self.features(kinds, fit.directions.as_slice(), &mut z, &mut values);
        let design = Mat::from_fn(n, d + 1 + m, |r, c| if c <= d { self.design[(r, c)] } else { values[(c - d - 1) * n + r] });
        let co = solve(&design, &self.y)?;
        let weights = co[d + 1..].to_vec();
        let bound = contraction(kinds, &weights);
        if !(bound < 1.) {
            return Ok(None);
        }
        let residual: Vec<f64> = design.matvec(&co).iter().zip(&self.y).map(|(fitted, y)| fitted - y).collect();
        let loss = linalg::norm(&residual) / self.norm;
        let max_residual = linalg::max_abs(&residual);
        let forward_bound = max_residual / (1. - bound);
        if loss > 1e-8 || forward_bound > 2e-11 * linalg::max_abs(&self.y).max(1.) {
            return Ok(None);
        }
        let joint = Mat::from_fn(n, d + 1 + m + m * d, |r, c| {
            if c < d + 1 + m {
                design[(r, c)]
            } else {
                let (i, a) = ((c - d - 1 - m) / d, (c - d - 1 - m) % d);
                weights[i] * derivative(kinds[i], z[i * n + r], values[i * n + r]) * self.a[a][r]
            }
        });
        let condition = cond(&joint).map_err(|_| Abort)?;
        if !(condition < 1. / f64::EPSILON.sqrt()) {
            return Ok(None);
        }
        let mut affine = co[..d + 1].to_vec();
        for (a, scale) in affine[1..].iter_mut().zip(&self.scale) {
            *a /= scale;
        }
        let directions = Mat::from_fn(m, d, |i, a| fit.directions[(i, a)] / self.scale[a]);
        let t = Expr::symbol("t");
        let linear = |row: &[f64]| Expr::sum(row.iter().enumerate().map(|(a, &w)| Expr::float(w) * Expr::sym(a)));
        let coordinates: Vec<Expr> = directions.row_iter().map(|v| &t + linear(v)).collect();
        let feedback = weights.iter().zip(kinds).zip(&coordinates).map(|((&w, &k), argument)| {
            Expr::float(w)
                * match k {
                    0 => argument.tanh(),
                    1 => argument.sin(),
                    _ => argument.atan(),
                }
        });
        let rhs = Expr::float(affine[0]) + linear(&affine[1..]) + Expr::sum(feedback);
        let diagnostics = Diagnostics {
            contraction_bound: bound,
            loss,
            max_residual,
            max_prediction_error_bound: forward_bound,
            jacobian_condition: condition,
            evaluations,
            functions: kinds.iter().map(|&k| NAMES[k as usize]).collect(),
            affine: affine.clone(),
            weights: weights.clone(),
            directions: directions.clone(),
        };
        Ok(Some(Equilibrium { relation: t - rhs, coordinates, diagnostics, affine, directions, kinds: kinds.clone(), weights, bound }))
    }
}

fn descending(mut seeds: Vec<Seed>) -> Vec<Seed> {
    seeds.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then_with(|| b.1.0.cmp(&a.1.0)));
    seeds
}

fn best_of(fits: &[Fit]) -> &Fit {
    fits.iter().reduce(|best, fit| if fit.loss < best.loss { fit } else { best }).expect("at least one fit")
}

struct Stream<'a> {
    profile: &'a Profile,
    evaluations: usize,
    work: usize,
    count: usize,
    serial: bool,
    result: Option<Equilibrium>,
}

struct Stop;

impl Stream<'_> {
    fn offer(&mut self, mut fit: Fit) -> Result<Fit, Stop> {
        fit.id = self.count;
        self.count += 1;
        self.evaluations += fit.evaluations;
        self.work += fit.evaluations * fit.kinds.len().max(2);
        if fit.loss < 1e-8 {
            match self.profile.certify(&fit, self.evaluations) {
                Ok(Some(result)) => {
                    self.result = Some(result);
                    return Err(Stop);
                }
                Ok(None) => {}
                Err(Abort) => return Err(Stop),
            }
        }
        if self.work >= 1700 { Err(Stop) } else { Ok(fit) }
    }

    fn fits(&mut self, requests: Vec<Request>) -> Result<Vec<Fit>, Stop> {
        let profile = self.profile;
        let mut out = Vec::with_capacity(requests.len());
        if self.serial || requests.len() < 2 {
            for (kinds, v, rebase) in requests {
                let fit = profile.fit(&kinds, &v, rebase).map_err(|_| Stop)?;
                out.push(self.offer(fit)?);
            }
        } else {
            let fitted: Vec<Result<Fit, Abort>> = requests.par_iter().map(|(kinds, v, rebase)| profile.fit(kinds, v, *rebase)).collect();
            for fit in fitted {
                out.push(self.offer(fit.map_err(|_| Stop)?)?);
            }
        }
        Ok(out)
    }

    fn grown(&mut self, fit: &Fit) -> Result<Vec<Fit>, Stop> {
        let seeds = self.profile.grow(fit).map_err(|_| Stop)?;
        self.fits(seeds.into_iter().map(|(_, request)| request).collect())
    }

    fn candidates(&mut self) -> Result<(), Stop> {
        let profile = self.profile;
        let Seeds { unshifted, singles, pairs, unexplained } = profile.seeds().map_err(|_| Stop)?;
        let requests = |seeds: Vec<Seed>| descending(seeds).into_iter().map(|(_, request)| request);
        let (tried, ones) = (unshifted.len(), singles.len());
        let mut leading = self.fits(requests(unshifted).chain(requests(singles)).chain(requests(pairs)).collect())?;
        let mut second = leading.split_off(tried + ones);
        let mut first = leading.split_off(tried);
        first.sort_by(|a, b| a.loss.partial_cmp(&b.loss).unwrap_or(Ordering::Equal));
        if first[0].loss < 0.25
            && let Some(request) = profile.split(&first[0]).map_err(|_| Stop)?
        {
            self.fits(vec![request])?;
        }
        if unexplained > 0.86 * profile.norm {
            return Ok(());
        }
        let best = best_of(&second).clone();
        let mut early = Vec::new();
        if best.loss > 0.15 && second[0].loss < 0.9 * first[0].loss {
            early = self.grown(&second[0].clone())?;
        }
        let mut alternatives = Vec::new();
        for i in 0..FUNCTIONS as u8 {
            for j in 0..FUNCTIONS as u8 {
                if [i, j] != best.kinds[..] {
                    alternatives.push((vec![i, j], best.directions.clone(), true));
                }
            }
        }
        second.extend(self.fits(alternatives)?);
        for single in &first {
            second.extend(self.grown(single)?);
        }

        let mut order: Vec<usize> = (0..second.len()).collect();
        order.sort_by(|&a, &b| second[a].loss.partial_cmp(&second[b].loss).unwrap_or(Ordering::Equal));
        let mut seen: Vec<Vec<u8>> = Vec::new();
        let mut mirrored = Vec::new();
        for at in order {
            let fit = &second[at];
            if fit.loss > 0.15 {
                break;
            }
            let mut key = fit.kinds.clone();
            key.sort_unstable();
            if !seen.contains(&key) {
                seen.push(key);
                for signs in [[-1., 1.], [1., -1.], [-1., -1.]] {
                    let v = Mat::from_fn(fit.directions.rows(), profile.d, |i, a| (fit.directions[(i, a)] + profile.beta[a]) * signs[i] - profile.beta[a]);
                    mirrored.push((fit.kinds.clone(), v, true));
                }
            }
        }
        second.extend(self.fits(mirrored)?);

        let mut previous = first[0].clone();
        let mut best = best_of(&second).clone();
        while best.loss < (0.9 * previous.loss).min(0.55) {
            previous = best;
            let mut expanded = if previous.id == second[0].id { early.clone() } else { Vec::new() };
            if expanded.is_empty() {
                expanded = self.grown(&previous)?;
            }
            best = best_of(&expanded).clone();
            for i in 0..best.kinds.len() {
                let kinds = best.kinds.clone();
                for k in 0..FUNCTIONS as u8 {
                    if k != kinds[i] {
                        let mut swapped = kinds.clone();
                        swapped[i] = k;
                        let trial = self.fits(vec![(swapped, best.directions.clone(), true)])?.remove(0);
                        if trial.loss < best.loss {
                            best = trial;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

pub fn recover(x: &Mat, y: &[f64]) -> Option<Equilibrium> {
    let (n, d) = x.shape();
    if d < 3 || n < 48.max(4 * (d + 1)) || y.len() != n || !x.is_finite() || !linalg::all_finite(y) {
        return None;
    }
    let means = column_means(x);
    let spread = Mat::from_fn(n, d, |r, c| x[(r, c)] - means[c]);
    if matrix_rank(&spread, None).ok()? < d {
        return None;
    }
    let profile = Profile::new(x, y).ok()?;
    if profile.norm <= 1e-12 * linalg::norm(y).max(1.) {
        return None;
    }
    let mut stream = Stream { profile: &profile, evaluations: 0, work: 0, count: 0, serial: rayon::current_num_threads() < 2, result: None };
    let _ = stream.candidates();
    stream.result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pseudo_inverse_matches_the_svd_route() {
        let n = 40;
        let mut rng = eqfind_npyrand::Generator::new(5);
        for m in 1..=4 {
            let mut rows = vec![0.; m * n];
            rng.fill_standard_normal(&mut rows);
            if m == 3 {
                for r in 0..n {
                    rows[2 * n + r] = rows[r] + 1e-7 * rows[2 * n + r];
                }
            }
            let mut got = vec![0.; m * n];
            pseudo_inverse(&rows, n, &mut got).unwrap();
            let want = linalg::pinv(&Mat::from_fn(n, m, |r, c| rows[c * n + r]), None).unwrap();
            let scale = want.as_slice().iter().fold(0f64, |a, v| a.max(v.abs()));
            for (a, b) in got.iter().zip(want.as_slice()) {
                assert!((a - b).abs() <= 1e-8 * scale, "m={m}: {a} vs {b}");
            }
        }
        let mut rows = vec![0.; 2 * n];
        rng.fill_standard_normal(&mut rows[..n]);
        let (first, second) = rows.split_at_mut(n);
        second.copy_from_slice(first);
        let mut got = vec![0.; 2 * n];
        pseudo_inverse(&rows, n, &mut got).unwrap();
        let norm2 = dot(&rows[..n], &rows[..n]);
        for r in 0..n {
            assert!((got[r] - rows[r] / (2. * norm2)).abs() <= 1e-12);
            assert!((got[n + r] - got[r]).abs() <= 1e-12);
        }
    }

    #[test]
    fn contraction_bounds_both_endpoints() {
        assert_eq!(contraction(&[0, 2], &[0.3, -0.5]), 0.5f64.next_up());
        assert_eq!(contraction(&[1, 0], &[-0.25, 0.5]), 0.75f64.next_up());
    }
}
