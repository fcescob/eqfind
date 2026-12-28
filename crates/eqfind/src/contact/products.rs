//! Invert aliased waves using the spacing of *arguments*, not sampled phases.
//! Within a binade, representable angles lie on a uniform grid. An inverse
//! sine gives two narrow strips modulo pi; their intersections with the
//! grid are a two-dimensional lattice problem, even after billions of turns.
//! A witness is only a possible phase. Require independent rows to agree on
//! its scale, regress an ordinary polynomial, and replay the original wave.

use super::{add, function as wave, mul, scale};
use eqfind_core::linalg::{lstsq_gelsy, norm};
use eqfind_core::{Expr, Fun, Mat, values};
use std::f64::consts::PI;

fn replay(x: &Mat, y: &[f64], e: Expr) -> Option<Expr> {
    let p = values(&e, x);
    let rms = norm(y) / (y.len() as f64).sqrt();
    let mut error = 0.;
    for (v, &t) in p.into_iter().zip(y) {
        let delta = v - t;
        if delta.abs() > 5e-9 * rms {
            return None;
        }
        error += delta * delta;
    }
    (error < 1e-18 * rms * rms * y.len() as f64).then_some(e)
}

// Fixed-point radians. Keep enough bits of pi that the error in n*pi is
// smaller than the uncertainty in a principal angle, including the last
// binade we visit. The low part is sin(pi_hi) to double precision.
const UNIT: f64 = (1_u128 << 112) as f64;
const LAST: usize = 47;

#[derive(Clone, Copy)]
struct Point {
    n: i128,
    r: i128,
}

struct Grid {
    a: Point,
    b: Point,
    step: i128,
    bound: f64,
}

impl Grid {
    fn new(k: usize) -> Self {
        let step = 1_i128 << (60 + k);
        let pi = (PI * UNIT) as i128 + (PI.sin() * UNIT) as i128;
        let bound = (1_u64 << k) as f64;
        let mut a = Point { n: 1, r: pi % step };
        let mut b = Point { n: 0, r: step };
        // Gauss reduction in a metric whose unit box spans the possible
        // winding numbers and about one ulp in the principal angle.
        let dot = |a: Point, b: Point| {
            let s = bound / (1_u64 << 60) as f64;
            a.n as f64 * b.n as f64 + (a.r as f64 * s) * (b.r as f64 * s)
        };
        loop {
            if dot(b, b) < dot(a, a) {
                std::mem::swap(&mut a, &mut b);
            }
            let q = (dot(a, b) / dot(a, a)).round_ties_even() as i128;
            if q == 0 {
                break;
            }
            b.n -= q * a.n;
            b.r -= q * a.r;
        }
        Self { a, b, step, bound }
    }

    fn lift(&self, theta: f64, f: Fun, y: f64, out: &mut Vec<f64>) {
        let Self { a, b, step, bound } = *self;
        let det = (a.n * b.r - b.n * a.r) as f64;
        let center = -((theta * UNIT) as i128) % step;
        let mid = (1.5 * bound - theta) / PI;
        let radius = 0.5 * bound / PI;
        let slack = 6. * f64::EPSILON * UNIT;
        // Project a rectangle onto the two dual basis vectors. An outward
        // pad protects the endpoints from rounding in this projection.
        let interval = |v: Point, d: f64| {
            let m = (mid * v.r as f64 - center as f64 * v.n as f64) / d;
            let h = (radius * (v.r as f64).abs() + slack * (v.n as f64).abs()) / d.abs();
            (m - h).floor() as i128..=(m + h).ceil() as i128
        };
        let js = interval(a, -det);
        for i in interval(b, det) {
            for j in js.clone() {
                if (i * a.r + j * b.r - center).abs() > slack as i128 {
                    continue;
                }
                let n = (i * a.n + j * b.n) as f64;
                let z = n.mul_add(PI, theta + n * PI.sin());
                if !(bound..2. * bound).contains(&z) {
                    continue;
                }
                let v = f.apply(z);
                let sign = if f == Fun::Sin && v.is_sign_negative() != y.is_sign_negative() { -1. } else { 1. };
                if (sign * v - y).abs() <= f64::EPSILON * y.abs() {
                    out.push(sign * z);
                }
            }
        }
    }
}

struct Witness {
    row: usize,
    phases: Vec<f64>,
}

fn witnesses(row: usize, y: f64, f: Fun) -> Witness {
    static GRIDS: std::sync::LazyLock<[Grid; LAST]> = std::sync::LazyLock::new(|| std::array::from_fn(|i| Grid::new(i + 1)));
    let theta = if f == Fun::Sin { y.abs().asin() } else { y.acos() };
    let mut phases = Vec::new();
    for grid in &*GRIDS {
        grid.lift(theta, f, y, &mut phases);
        grid.lift(-theta, f, y, &mut phases);
    }
    Witness { row, phases }
}

fn fit(columns: &[&[f64]], y: &[f64]) -> Option<Vec<f64>> {
    let scales: Vec<_> = columns.iter().map(|col| norm(col)).collect();
    if scales.iter().any(|s| !s.is_normal()) {
        return None;
    }
    let a = Mat::from_fn(y.len(), columns.len(), |i, j| columns[j][i] / scales[j]);
    let mut fit = lstsq_gelsy(&a, y, Some(1e-11)).ok()?;
    if fit.rank != columns.len() {
        return None;
    }
    for (c, s) in fit.x.iter_mut().zip(scales) {
        *c /= s;
    }
    Some(fit.x)
}

fn predict(columns: &[&[f64]], weights: &[f64], i: usize) -> f64 {
    columns.iter().zip(weights).map(|(col, c)| col[i] * c).sum()
}

fn residual(columns: &[&[f64]], weights: &[f64], y: &[f64]) -> f64 {
    y.iter().enumerate().map(|(i, v)| (predict(columns, weights, i) - v).powi(2)).sum::<f64>().sqrt()
}

#[derive(Clone, Copy)]
enum Atom {
    One,
    Axis(usize),
    Root(usize),
    Log(usize),
    Periodic(usize, Fun),
}

impl Atom {
    fn bank(d: usize) -> Vec<Self> {
        let mut bank = vec![Self::One];
        for j in 0..d {
            bank.extend([Self::Axis(j), Self::Root(j), Self::Log(j), Self::Periodic(j, Fun::Sin), Self::Periodic(j, Fun::Cos)]);
        }
        bank
    }

    fn value(self, r: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Axis(j) => r[j],
            Self::Root(j) => r[j].abs().sqrt(),
            Self::Log(j) => r[j].abs().ln(),
            Self::Periodic(j, f) => f.apply(r[j]),
        }
    }

    fn expr(self) -> Expr {
        match self {
            Self::One => Expr::one(),
            Self::Axis(j) => Expr::sym(j),
            Self::Root(j) => Expr::sym(j).abs().sqrt(),
            Self::Log(j) => wave(Fun::Log, Expr::sym(j).abs()),
            Self::Periodic(j, f) => wave(f, Expr::sym(j)),
        }
    }
}

type Monomial = Vec<usize>;

fn monomials(axes: &[usize], degree: usize) -> Vec<Monomial> {
    let mut result = vec![vec![]];
    let mut start = 0;
    for _ in 0..degree {
        let end = result.len();
        for i in start..end {
            for &j in axes {
                if result[i].last().is_none_or(|&k| j >= k) {
                    let mut term = result[i].clone();
                    term.push(j);
                    result.push(term);
                }
            }
        }
        start = end;
    }
    result
}

fn product(r: &[f64], term: &[usize]) -> f64 {
    term.iter().map(|&j| r[j]).product()
}

fn term_expr(term: &[usize], coefficient: f64) -> Expr {
    match term.iter().copied().map(Expr::sym).reduce(mul) {
        Some(t) => scale(coefficient, t),
        None if coefficient == 1. => Expr::one(),
        None => Expr::float(coefficient),
    }
}

// A product of two binary64 numbers need not be representable as a product
// with a different factor. Test the inverse rounding cell before asking for
// phases. This is a rejection test for an envelope, never a fit criterion.
fn envelopes(x: &Mat, y: &[f64], atoms: &[Atom]) -> Option<Expr> {
    let mut bias = vec![0.; y.len()];
    for j in 0..=x.cols() {
        let axis = if j == x.cols() { Atom::One } else { Atom::Axis(j) };
        for atom in std::iter::once(None).chain(atoms.iter().copied().map(Some)) {
            if matches!(atom, Some(Atom::Axis(k)) if k == j) || (j == x.cols() && matches!(atom, Some(Atom::One))) {
                continue;
            }
            for (v, row) in bias.iter_mut().zip(x.row_iter()) {
                *v = atom.map_or(0., |a| a.value(row));
            }
            for sign in [1., -1.] {
                if sign < 0. && atom.is_none() {
                    break;
                }
                // |y| <= |p*t + b|. Where |y| > |b| only the outer ray is
                // possible, giving a lower bound for p without any phase.
                let mut lower = 0_f64;
                let mut rays = 0;
                for (i, &v) in y.iter().enumerate() {
                    if v.abs() > bias[i].abs() {
                        let t = axis.value(x.row(i));
                        lower = lower.max((v.abs() - sign * t.signum() * bias[i]) / t.abs());
                        rays += 1;
                    }
                }
                if !lower.is_normal() || rays < 16 {
                    continue;
                }
                let amplitude = |i: usize, p: f64| p * axis.value(x.row(i)) + sign * bias[i];
                // For well mixed phases the distance of the closest maximum
                // to the envelope decreases quadratically in the sample size.
                let upper = lower * (1. + 96. / (rays as f64).powi(2));
                let mut moment = 0.;
                for (i, &v) in y.iter().enumerate() {
                    let u = v / amplitude(i, upper);
                    if u.abs() > 1.01 {
                        moment = f64::INFINITY;
                        break;
                    }
                    moment += u * u;
                }
                if !(0.3..0.7).contains(&(moment / y.len() as f64)) {
                    continue;
                }
                let mut unit = 1.;
                for _ in 0..8 {
                    let lo = (lower * unit).ceil();
                    let hi = (upper * unit).floor();
                    if hi - lo > 4096. || hi > (1_u64 << 52) as f64 {
                        break;
                    }
                    for k in lo as u64..=hi as u64 {
                        if unit > 1. && k % 10 == 0 {
                            continue;
                        }
                        let p = k as f64 / unit;
                        if j == x.cols() && atom.is_none() && p == 1. {
                            continue;
                        }
                        // Around powers of two, almost every output is a
                        // representable product, so round trips say little.
                        // Inside a binade, if m(y) >= m(a), adjacent products
                        // are m(a) ulps apart. Count expected rejections.
                        let mantissa = |t: f64| f64::from_bits((t.to_bits() & ((1_u64 << 52) - 1)) | 1_f64.to_bits());
                        let mut evidence = 0.;
                        if !y.iter().enumerate().all(|(i, &v)| {
                            let a = amplitude(i, p);
                            if v.abs() > a.abs() || (v / a) * a != v {
                                return false;
                            }
                            let m = mantissa(a);
                            if mantissa(v) >= m {
                                evidence += 1. - m.recip();
                            }
                            true
                        }) || (evidence < 5. && mantissa(p) != 1.)
                        {
                            continue;
                        }
                        let z: Vec<_> = y.iter().enumerate().map(|(i, v)| v / amplitude(i, p)).collect();
                        let mut e = scale(p, axis.expr());
                        if let Some(b) = atom {
                            e = add(e, scale(sign, b.expr()));
                        }
                        if let Some(law) = polynomial(x, y, &z, Some(&e)) {
                            return Some(law);
                        }
                    }
                    unit *= 10.;
                }
            }
        }
    }
    None
}

// Cosine leaves the sign of each lift unresolved. A square section on one
// or two active variables is small enough to try all relative orientations.
// The remaining observations determine their own signs by projection.
fn consensus(cols: &[&[f64]], phase: &[f64], f: Fun, tolerance: f64) -> Option<(Vec<usize>, Vec<f64>)> {
    let m = cols.len();
    let choices = if f == Fun::Cos && m <= 6 { 1 << (m - 1) } else { 1 };
    let mut seed = vec![0.; m];
    let mut inliers = Vec::with_capacity(phase.len());
    let mut targets = Vec::with_capacity(phase.len());
    for start in 0..=(phase.len() - m).min(6) {
        let block: Vec<_> = cols.iter().map(|c| &c[start..start + m]).collect();
        for mask in 0..choices {
            for (j, z) in seed.iter_mut().enumerate() {
                let t = phase[start + j];
                *z = if mask & (1 << j) == 0 { t } else { -t };
            }
            let Some(weights) = fit(&block, &seed) else { break };
            inliers.clear();
            targets.clear();
            for (i, &v) in phase.iter().enumerate() {
                let p = predict(cols, &weights, i);
                let t = if f == Fun::Cos { v.copysign(p) } else { v };
                if (p - t).abs() < tolerance {
                    inliers.push(i);
                    targets.push(t);
                }
            }
            if inliers.len() >= m + 4 && 3 * inliers.len() >= 2 * phase.len() {
                return Some((inliers, targets));
            }
        }
    }
    None
}

// A translation in a Horner coordinate is invisible to polynomial regression:
// x_i L + R = (x_i + s) L + (R - s L). The slopes of L give all shifts
// which cancel a linear term of R. Preserve the winning evaluation tree;
// reassociation before argument reduction can move even the sign of a wave.
fn restore(x: &Mat, y: &[f64], f: Fun, amplitude: Option<&Expr>, terms: &[Monomial], coeff: &[f64]) -> Option<Expr> {
    // monomials() puts the constant and linear block first.
    let end = terms.partition_point(|t| t.len() < 2);
    let linear = &terms[1..end];
    let mut slopes = [0.; 6];
    for lead in linear {
        let axis = lead[0];
        slopes.fill(0.);
        let mut rest = None;
        for (t, &c) in terms[end..].iter().zip(&coeff[end..]) {
            if c == 0. {
                continue;
            }
            if t.contains(&axis) {
                let other = if t[0] == axis { t[1] } else { t[0] };
                slopes[other] = c;
            } else {
                let other = term_expr(t, c);
                rest = Some(match rest {
                    Some(p) => add(p, other),
                    None => other,
                });
            }
        }
        let slope = linear.iter().filter(|t| slopes[t[0]] != 0.).map(|t| scale(slopes[t[0]], Expr::sym(t[0]))).reduce(add);
        let Some(slope) = slope else { continue };
        let drift = || linear.iter().zip(&coeff[1..end]).map(|(t, &c)| (t[0], c, slopes[t[0]]));
        for s in std::iter::once(0.).chain(drift().filter_map(|(_, c, a)| (c != 0. && a != 0.).then(|| c / a))) {
            let base = if s == 0. { Expr::sym(axis) } else { add(Expr::sym(axis), Expr::float(s)) };
            let mut phase = mul(base, slope.clone());
            if let Some(q) = &rest {
                phase = add(phase, q.clone());
            }
            for (j, c, a) in drift() {
                let r = shortest(c - s * a, 8. * f64::EPSILON * (c.abs() + (s * a).abs()));
                if r != 0. {
                    phase = add(phase, scale(r, Expr::sym(j)));
                }
            }
            if coeff[0] != 0. {
                phase = add(phase, Expr::float(coeff[0]));
            }
            let w = wave(f, phase);
            let e = if let Some(a) = amplitude { mul(a.clone(), w) } else { w };
            if values(&e, x).iter().zip(y).all(|(p, y)| (p - y).abs() <= 64. * f64::EPSILON * (1. + y.abs())) {
                return Some(e);
            }
        }
    }
    None
}

fn polynomial(x: &Mat, y: &[f64], z: &[f64], amplitude: Option<&Expr>) -> Option<Expr> {
    // Small readings give the narrowest inverse intervals. Count rows, not
    // raw witnesses: a single poorly resolved extremum can admit many turns.
    let mut rows: Vec<_> = (0..z.len()).filter(|&i| z[i].abs() < 0.35 && z[i] != 0.).collect();
    if rows.len() < 16 {
        return None;
    }
    rows.sort_unstable_by(|&i, &j| z[i].abs().total_cmp(&z[j].abs()));
    rows.truncate(80);
    for f in [Fun::Sin, Fun::Cos] {
        let mut bins = [0; LAST + 1];
        let mut lifts = Vec::with_capacity(rows.len());
        for &i in &rows {
            let w = witnesses(i, z[i], f);
            let mut last = 0;
            for v in &w.phases {
                let k = ((v.abs().to_bits() >> 52) - 1023) as usize;
                for count in &mut bins[(k.saturating_sub(5)).max(last)..=k] {
                    *count += 1;
                }
                last = k + 1;
            }
            lifts.push(w);
        }
        let coverage = *bins[1..].iter().max()?;
        if coverage * 4 < rows.len() * 3 {
            continue;
        }
        // Center the window on its plateau rather than clipping either
        // tail when neighboring windows have identical support.
        let first = (1..=LAST).find(|&j| bins[j] == coverage)?;
        let width = bins[first..].iter().take_while(|&&n| n == coverage).count();
        let k = first + (width - 1) / 2;
        // A wide interval can leave too few unique lifts in a dense
        // binade. Shrink around the same center, reusing every witness.
        for radius in (1..=3).rev() {
            let low = (1_u64 << (k + 3 - radius)) as f64;
            let high = (1_u64 << (k + 3 + radius)) as f64;
            let mut ids = Vec::new();
            let mut phase = Vec::new();
            for w in &lifts {
                let mut it = w.phases.iter().copied().filter(|v| (low..high).contains(&v.abs()));
                if let Some(v) = it.next()
                    && it.next().is_none()
                {
                    ids.push(w.row);
                    phase.push(v);
                }
            }
            let mut masks: Vec<_> = (1_u32..(1 << x.cols())).filter(|m| m.count_ones() <= 4).collect();
            masks.sort_unstable_by_key(|m| m.count_ones());
            for mask in masks {
                let axes: Vec<_> = (0..x.cols()).filter(|&j| (mask >> j) & 1 != 0).collect();
                let terms = monomials(&axes, 2);
                let m = terms.len();
                if ids.len() < m + 6 {
                    continue;
                }
                let data: Vec<Vec<_>> = terms.iter().map(|t| ids.iter().map(|&i| product(x.row(i), t)).collect()).collect();
                let cols: Vec<_> = data.iter().map(Vec::as_slice).collect();
                // Some singleton lifts are still false. Fit independent short
                // sections and require a consensus before polishing coefficients.
                if let Some((inliers, v)) = consensus(&cols, &phase, f, 1e-7 * low) {
                    let design: Vec<Vec<_>> = cols.iter().map(|c| inliers.iter().map(|&i| c[i]).collect()).collect();
                    let block: Vec<_> = design.iter().map(Vec::as_slice).collect();
                    let Some(weights) = fit(&block, &v) else { continue };
                    let mut unit = 1.;
                    for _ in 0..15 {
                        let coeff: Vec<_> = weights.iter().map(|c| (c * unit).round() / unit).collect();
                        unit *= 10.;
                        if residual(&block, &coeff, &v) > 1e-8 * (v.len() as f64).sqrt() {
                            continue;
                        }
                        let Some(arg) = terms.iter().zip(coeff.iter().copied()).filter(|(_, c)| *c != 0.).map(|(t, c)| term_expr(t, c)).reduce(add) else {
                            continue;
                        };
                        let w = wave(f, arg);
                        let e = if let Some(a) = amplitude { mul(a.clone(), w) } else { w };
                        if let Some(law) = replay(x, y, e) {
                            return Some(restore(x, y, f, amplitude, &terms, &coeff).unwrap_or(law));
                        }
                    }
                }
            }
        }
    }
    None
}

struct LowPhase {
    terms: Vec<(Monomial, f64)>,
    drift: Option<Expr>,
}

fn shortest(c: f64, uncertainty: f64) -> f64 {
    let mut unit = 1.;
    for _ in 0..16 {
        let v = (c * unit).round() / unit;
        if (v - c).abs() <= uncertainty {
            return v;
        }
        unit *= 10.;
    }
    c
}

// Separate orders of magnitude before looking for a factorization. A small
// additive drift is invisible to the initial relative fit but can account
// for many complete turns. Fit it jointly with the lower polynomial orders.
fn resolve_drift(x: &Mat, ids: &[usize], target: &[f64], columns: &[&[f64]], noise: f64, atoms: &[Atom]) -> Option<(Vec<f64>, Option<Expr>)> {
    let tails: Vec<Vec<_>> = atoms.iter().map(|&a| ids.iter().map(|&i| a.value(x.row(i))).collect()).collect();
    let mut bank = columns.to_vec();
    for end in 0..=tails.len() {
        for start in 0..=end {
            bank.truncate(columns.len());
            if start != 0 && start != end {
                bank.push(&tails[start - 1]);
            } else if start != 0 {
                continue;
            }
            if end != 0 {
                bank.push(&tails[end - 1]);
            }
            if bank.is_empty() {
                if norm(target) <= noise {
                    return Some((vec![], None));
                }
                continue;
            }
            let Some(mut coeff) = fit(&bank, target) else { continue };
            if residual(&bank, &coeff, target) > noise {
                continue;
            }
            for (p, column) in coeff.iter_mut().zip(&bank) {
                *p = shortest(*p, 16. * noise / norm(column));
            }
            if residual(&bank, &coeff, target) > noise {
                continue;
            }
            let drift = [start, end]
                .into_iter()
                .filter(|&j| j != 0)
                .zip(coeff.drain(columns.len()..))
                .filter(|(_, c)| *c != 0.)
                .map(|(j, c)| scale(c, atoms[j - 1].expr()))
                .reduce(add);
            return Some((coeff, drift));
        }
    }
    None
}

fn nearest(w: &Witness, base: f64, f: Fun) -> f64 {
    let mut best = f64::INFINITY;
    for &v in &w.phases {
        let candidate = if f == Fun::Cos { v.copysign(base) } else { v };
        if (candidate - base).abs() < (best - base).abs() {
            best = candidate;
        }
    }
    best
}

fn weak_phase(x: &Mat, w: &[Witness], f: Fun, atoms: &[Atom]) -> Option<LowPhase> {
    let terms = monomials(&(0..x.cols()).collect::<Vec<_>>(), 4);
    // A leading power predicts a window in which to choose a lift. Reject
    // coincidences by counting rows independently of the size of the phase.
    let mut best = w.len() * 2 / 3;
    let mut lead = None;
    for t in &terms[1..] {
        for sign in [1., -1.] {
            if f == Fun::Cos && sign < 0. {
                break;
            }
            let mut count = 0;
            for (i, row) in w.iter().enumerate() {
                let p = sign * product(x.row(row.row), t);
                if (nearest(row, p, f) - p).abs() < 0.05 * p.abs() {
                    count += 1;
                }
                if count + w.len() - i - 1 <= best {
                    break;
                }
            }
            if count > best {
                best = count;
                lead = Some((t, sign));
            }
        }
    }
    let (head, sign) = lead?;
    let mut ids = Vec::new();
    let mut target = Vec::new();
    let mut size = 0.;
    for row in w {
        let base = sign * product(x.row(row.row), head);
        let v = nearest(row, base, f);
        if (v - base).abs() < 0.05 * base.abs() {
            ids.push(row.row);
            target.push(v - base);
            size += v * v;
        }
    }
    let size = size.sqrt();
    let noise = 8. * f64::EPSILON * size;
    let data: Vec<Vec<_>> = terms.iter().map(|t| ids.iter().map(|&i| product(x.row(i), t)).collect()).collect();
    let mut support: Vec<usize> = Vec::new();
    let mut selected = Vec::new();
    let mut error = norm(&target);
    for depth in 0..=4 {
        if let Some((weights, drift)) = resolve_drift(x, &ids, &target, &selected, noise, atoms) {
            let mut poly = vec![(head.clone(), sign)];
            for (&j, c) in support.iter().zip(weights) {
                if c != 0. {
                    poly.push((terms[j].clone(), c));
                }
            }
            return Some(LowPhase { terms: poly, drift });
        }
        if depth == 4 {
            break;
        }
        let mut next = None;
        let mut score = error;
        for (j, t) in terms.iter().enumerate() {
            if t == head || support.contains(&j) {
                continue;
            }
            selected.push(data[j].as_slice());
            if let Some(coeff) = fit(&selected, &target) {
                let r = residual(&selected, &coeff, &target);
                if r < score {
                    score = r;
                    next = Some(j);
                }
            }
            selected.pop();
        }
        let j = next?;
        support.push(j);
        selected.push(&data[j]);
        error = score;
    }
    None
}

// Preserve alternate Horner factorizations: they may agree as polynomials
// but not as machine arguments to a wave.
fn forms(terms: &[(Monomial, f64)], d: usize) -> Vec<Expr> {
    let mut result = Vec::new();
    for j in 0..d {
        if terms.iter().filter(|(t, _)| t.contains(&j)).count() < 2 {
            continue;
        }
        let (mut group, other): (Vec<_>, Vec<_>) = terms.iter().cloned().partition(|(t, _)| t.contains(&j));
        for (t, _) in &mut group {
            t.remove(t.iter().position(|&a| a == j).unwrap());
        }
        let outer = forms(&other, d);
        for p in forms(&group, d) {
            let part = mul(Expr::sym(j), p);
            if outer.is_empty() {
                result.push(part);
            } else {
                result.extend(outer.iter().map(|q| add(q.clone(), part.clone())));
            }
        }
    }
    if let Some(sum) = terms.iter().map(|(t, c)| term_expr(t, *c)).reduce(add) {
        result.push(sum);
    }
    result
}

fn merge_products(factors: &[Expr], count: usize, accept: &mut dyn FnMut(&[Expr]) -> Option<Expr>) -> Option<Expr> {
    if factors.len() == count {
        return accept(factors);
    }
    for i in 0..factors.len() {
        for j in i + 1..factors.len() {
            let mut smaller = factors.to_vec();
            smaller[i] = mul(smaller[i].clone(), smaller.swap_remove(j));
            if let Some(e) = merge_products(&smaller, count, accept) {
                return Some(e);
            }
        }
    }
    None
}

struct Sector<'a> {
    x: &'a Mat,
    y: &'a [f64],
    f: Fun,
    sign: f64,
    exponential: Expr,
}

impl Sector<'_> {
    fn finish(&self, product: Expr, drift: &Option<Expr>) -> Option<Expr> {
        let arg = if let Some(t) = drift { add(product, t.clone()) } else { product };
        replay(self.x, self.y, scale(self.sign, wave(self.f, arg)))
    }

    // The highest exponential power and the zero-exponential polynomial
    // supply opposite faces of the same product. Divide out common factors
    // and join the remaining factors by distributivity. The intervening
    // observations must decide both the grouping and multiplication order.
    fn join(&self, fixed: &[usize], power: usize, low: &LowPhase) -> Option<Expr> {
        let mut terms = low.terms.clone();
        let mut common = Vec::new();
        for j in 0..self.x.cols() {
            while terms.iter().all(|(t, _)| t.contains(&j)) {
                common.push(j);
                for (t, _) in &mut terms {
                    t.remove(t.iter().position(|&a| a == j)?);
                }
            }
        }
        for &j in fixed {
            common.remove(common.iter().position(|&v| v == j)?);
        }
        for p in forms(&terms, self.x.cols()) {
            let mut factors: Vec<_> = common.iter().copied().map(Expr::sym).collect();
            if factors.is_empty() || p != Expr::one() {
                factors.push(p);
            }
            let count = power.min(factors.len());
            let answer = merge_products(&factors, count, &mut |parts| {
                let mut bank: Vec<_> = fixed.iter().copied().map(Expr::sym).collect();
                for (k, part) in parts.iter().enumerate() {
                    let mut e = self.exponential.clone();
                    if k == 0 {
                        for _ in count..power {
                            e = mul(e, self.exponential.clone());
                        }
                    }
                    bank.push(add(e, part.clone()));
                }
                merge_products(&bank, 1, &mut |p| self.finish(p[0].clone(), &low.drift))
            });
            if answer.is_some() {
                return answer;
            }
        }
        None
    }
}

fn multiscale(x: &Mat, y: &[f64], atoms: &[Atom]) -> Option<Expr> {
    let terms = monomials(&(0..x.cols()).collect::<Vec<_>>(), 2);
    for j in 0..x.cols() {
        for direction in [1., -1.] {
            let arg = |i: usize| direction * x[(i, j)];
            let mut high: Vec<_> = (0..y.len()).filter(|&i| arg(i) > 64.).collect();
            if high.len() < 12 {
                continue;
            }
            let mut weak: Vec<_> = (0..y.len()).filter(|&i| arg(i) < -32. && y[i] != 0. && y[i].abs() < 0.93).collect();
            if weak.len() < 14 {
                continue;
            }
            // Near extrema the admissible inverse strip is much wider and
            // an accidental lift may be closer than the correct one.
            weak.sort_unstable_by(|&i, &k| y[i].abs().total_cmp(&y[k].abs()));
            weak.truncate(36);
            high.truncate(24);
            let exp: Vec<_> = high.iter().map(|&i| arg(i).exp()).collect();
            for t in &terms {
                for power in 1..=3 - t.len() {
                    // For a three-factor product, each distinct choice of
                    // the last multiplicand can change the rounded phase.
                    let orders = if t.len() + power == 3 { t.len() + 1 } else { 1 };
                    for last in 0..orders {
                        let phases: Vec<_> = high
                            .iter()
                            .zip(&exp)
                            .map(|(&i, &e)| {
                                let mut v = 1.;
                                for (k, &axis) in t.iter().enumerate() {
                                    if k != last {
                                        v *= x[(i, axis)];
                                    }
                                }
                                for _ in usize::from(last == t.len())..power {
                                    v *= e;
                                }
                                v * t.get(last).map_or(e, |&axis| x[(i, axis)])
                            })
                            .collect();
                        for f in [Fun::Sin, Fun::Cos] {
                            for sign in [1., -1.] {
                                let hits = high.iter().zip(&phases).filter(|&(&i, &v)| (sign * f.apply(v) - y[i]).abs() < 1e-12).count();
                                if hits * 4 < high.len() * 3 {
                                    continue;
                                }
                                let w: Vec<_> = weak.iter().map(|&i| witnesses(i, sign * y[i], f)).collect();
                                let low = weak_phase(x, &w, f, atoms)?;
                                let sector = Sector { x, y, f, sign, exponential: scale(direction, Expr::sym(j)).exp() };
                                if let Some(e) = sector.join(t, power, &low) {
                                    return Some(e);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=6).contains(&x.cols()) || y.len() != x.rows() || y.len() < 64 || y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // In a winding chart both lobes must be sampled. A few repeated
    // ordinates otherwise admit thousands of indistinguishable gains.
    let mut signs = [0; 2];
    for &v in y {
        if v != 0. {
            signs[usize::from(v > 0.)] += 1;
        }
    }
    if signs.into_iter().min()? < 8 {
        return None;
    }
    let atoms = Atom::bank(x.cols());
    if y.iter().all(|v| v.abs() <= 1.) && y.iter().any(|v| v.abs() > 0.98) {
        if let Some(e) = multiscale(x, y, &atoms).or_else(|| polynomial(x, y, y, None)) {
            return Some(e);
        }
    }
    envelopes(x, y, &atoms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn translation_of_a_quadratic_preserves_the_order_of_reduction() {
        let mut rng = Generator::new(51822);
        let mut draw = |n, hi| {
            let x = Mat::from_vec(n, 3, rng.uniform_vec(120., hi, 3 * n));
            let y = x
                .row_iter()
                .map(|r| {
                    let (u, v) = (r[2], r[0]);
                    ((v + 1.78) * (v + u) + 0.875 * v - 2.25).sin()
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(410, 800.);
        let e = propose(&x, &y).unwrap();
        let (z, t) = draw(103, 34000.);
        assert!(values(&e, &z).iter().zip(t).all(|(p, y)| (p - y).abs() < 1e-13), "{e}");
        y[279] += 0.02;
        assert!(propose(&x, &y).is_none());
    }
}
