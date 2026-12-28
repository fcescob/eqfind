//! Polynomial de-trending for angular observations. Least squares leaks the
//! oscillation into the low-degree terms. Fit the narrowest enclosing strip
//! instead: its two edges estimate the signal at phase zero and phase pi.

use super::{AMP, Atom, BIAS, DIM, DRIFT, Mat, Normal, Params};

const TERMS: usize = DIM - DRIFT;
const SIZE: usize = TERMS + 2;
type Point = [f64; SIZE];
type Square = [Point; SIZE];

fn inverse(mut a: Square, n: usize) -> Option<Square> {
    let mut inv = [[0.; SIZE]; SIZE];
    for (j, row) in inv.iter_mut().enumerate() {
        row[j] = 1.;
    }
    for j in 0..n {
        let k = (j..n).max_by(|&u, &v| a[u][j].abs().total_cmp(&a[v][j].abs()))?;
        if a[k][j].abs() < 1e-10 {
            return None;
        }
        a.swap(j, k);
        inv.swap(j, k);
        let s = a[j][j].recip();
        for k in 0..n {
            a[j][k] *= s;
            inv[j][k] *= s;
        }
        for i in 0..n {
            if i == j {
                continue;
            }
            let t = a[i][j];
            for k in 0..n {
                a[i][k] -= t * a[j][k];
                inv[i][k] -= t * inv[j][k];
            }
        }
    }
    Some(inv)
}

fn dot(a: &Point, b: &Point) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// A dual feasible basis consists of signed constraints whose positive
// combination cancels the design columns. Insert the most violated point
// and do the dual ratio test to preserve this invariant.
fn strip(features: &[Point], y: &[f64], m: usize) -> Option<Point> {
    let mut a = [[0.; SIZE]; SIZE];
    a[..=m].copy_from_slice(&features[..=m]);
    let basis = inverse(a, m)?;
    let mut rhs = [0.; SIZE];
    for i in 0..=m {
        let coord: f64 = (0..m).map(|j| a[m][j] * basis[j][i]).sum();
        let s = if i < m && coord > 0. { -1. } else { 1. };
        for v in &mut a[i][..m] {
            *v *= s;
        }
        a[i][m] = 1.;
        rhs[i] = s * y[i];
    }
    let mut inv = inverse(a, m + 1)?;
    for _ in 0..72 {
        let mut p = inv.map(|v| dot(&v, &rhs));
        let half = p[m];
        p[m] = 0.;
        let mut worst = 0.0_f64;
        let mut next = 0;
        for (i, row) in features.iter().enumerate() {
            let e = y[i] - dot(row, &p);
            if e.abs() > worst.abs() {
                next = i;
                worst = e;
            }
        }
        if worst.abs() <= half * (1. + 1e-9) {
            p[m] = half;
            return Some(p);
        }
        let s = worst.signum();
        let mut weights = inv[m];
        for (j, &x) in features[next][..m].iter().enumerate() {
            for (w, &v) in weights.iter_mut().zip(&inv[j]) {
                *w += s * x * v;
            }
        }
        let ratio = |j: usize| inv[m][j] / weights[j];
        let k = (0..=m).filter(|&j| weights[j] > 1e-10).min_by(|&i, &j| ratio(i).total_cmp(&ratio(j)))?;
        rhs[k] = s * y[next];
        for row in &mut inv[..=m] {
            let v = row[k] / weights[k];
            for j in 0..=m {
                row[j] -= v * weights[j];
            }
            row[k] = v;
        }
    }
    None
}

pub(super) fn trend(x: &Mat, y: &[f64], atoms: &[Atom], residual: &mut [f64]) -> Option<(Vec<Atom>, f64)> {
    const D: usize = 15;
    let n = atoms.iter().take_while(|a| a.degree <= 2).count();
    if n >= D {
        return None;
    }
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let mut ss = 0.;
    let mut peak = 0.0_f64;
    for &v in y {
        ss += (v - mean).powi(2);
        peak = peak.max((v - mean).abs());
    }
    if !ss.is_normal() || peak * peak * y.len() as f64 > 36. * ss {
        return None;
    }
    let mut normal = Normal::<D>::new();
    for (i, &v) in y.iter().enumerate() {
        let mut g = [0.; D];
        g[0] = 1.;
        for (j, &a) in atoms[..n].iter().enumerate() {
            g[j + 1] = a.value(x.row(i)) / a.span;
        }
        normal.add(g, v, 1.);
    }
    let mut p = [0.; D];
    normal.update(&mut p)?;
    let mut error = 0.;
    let mut high = 0.0_f64;
    for (i, &v) in y.iter().enumerate() {
        let mut r = v - p[0];
        for (j, &a) in atoms[..n].iter().enumerate() {
            r -= p[j + 1] * a.value(x.row(i)) / a.span;
        }
        residual[i] = r;
        high = high.max(r.abs());
        error += r * r;
    }
    let rms = (error / y.len() as f64).sqrt();
    if error > 0.88 * ss || error < 1e-22 * ss || high > 4.2 * rms {
        return None;
    }
    let mut active = Vec::with_capacity(TERMS);
    for (j, &a) in atoms[..n].iter().enumerate() {
        if p[j + 1].abs() > 0.65 * rms {
            if active.len() == TERMS {
                return Some((Vec::new(), rms));
            }
            active.push(a);
        }
    }
    Some((active, rms))
}

pub(super) fn enclose(x: &Mat, y: &[f64], active: &[Atom], rms: f64, target: &mut [f64]) -> Option<Params> {
    if active.is_empty() {
        return None;
    }
    let mut features = vec![[0.; SIZE]; y.len()];
    for (i, row) in features.iter_mut().enumerate() {
        row[0] = 1.;
        for (j, &a) in active.iter().enumerate() {
            row[j + 1] = a.value(x.row(i)) / a.span;
        }
    }
    let m = active.len() + 1;
    let mut c = strip(&features, y, m)?;
    let mut initial = [0.; DIM];
    initial[AMP] = c[m];
    initial[BIAS] = c[0];
    if !(1.05 * rms..2.2 * rms).contains(&c[m]) {
        return None;
    }
    c[m] = 0.;
    c[0] = 0.;
    for (j, a) in active.iter().enumerate() {
        initial[DRIFT + j] = c[j + 1] / a.span;
    }
    let mut energy = 0.;
    for (i, z) in target.iter_mut().enumerate() {
        *z = y[i] - dot(&features[i], &c);
        energy += ((*z - initial[BIAS]) / initial[AMP]).powi(2);
    }
    if !(0.38..0.72).contains(&(energy / y.len() as f64)) {
        return None;
    }
    Some(initial)
}

// For y = m + a cos(phase), the two bounding sheets m ± a can
// cross. The residual's second moment points to the main gain axis.
// Alternate assigning each point to a sheet and regressing the two
// affine forms. Decreasing the weight of interior points approaches
// an enclosing cone without committing to the initial orientation.
pub(super) fn cone(x: &Mat, y: &[f64], axes: &[Atom], target: &mut [f64]) -> Option<(Params, Vec<Atom>, Vec<Atom>)> {
    const W: usize = TERMS + 1;
    if axes.len() >= W {
        return None;
    }
    let row = |i| {
        let mut a = [0.; W];
        a[0] = 1.;
        for (j, axis) in axes.iter().enumerate() {
            a[j + 1] = axis.value(x.row(i)) / axis.span;
        }
        a
    };
    let mut normal = Normal::new();
    for (i, &v) in y.iter().enumerate() {
        normal.add(row(i), v, 1.);
    }
    let mut mean = [0.; W];
    normal.update(&mut mean)?;
    let mut ss = 0.;
    let mut variation = 0.;
    let mut peak = 0.0_f64;
    let eval = |a: [f64; W], p: [f64; W]| a.iter().zip(p).map(|(x, b)| x * b).sum::<f64>();
    for (i, z) in target.iter_mut().enumerate() {
        *z = y[i] - eval(row(i), mean);
        ss += *z * *z;
        variation += (y[i] - mean[0]).powi(2);
        peak = peak.max(z.abs());
    }
    let var = ss / y.len() as f64;
    if !var.is_normal() || ss < 1e-22 * variation || peak * peak > 20. * var {
        return None;
    }
    let mut moment = [0.; W];
    let mut slope = [0.; W];
    for (i, &t) in target.iter().enumerate() {
        let diff = t * t - var;
        for (j, a) in row(i).iter().enumerate().skip(1) {
            moment[j] += diff * a * a;
            slope[j] += diff * a;
        }
    }
    let mut j = (1..=axes.len()).max_by(|&j, &k| moment[j].total_cmp(&moment[k]))?;
    if moment[j] < 0.06 * ss {
        if slope.iter().all(|v| v.abs() < 0.12 * ss) {
            return None;
        }
        j = 0;
    }
    let rms = var.sqrt();
    let mut sheets = [mean; 2];
    sheets[0][j] -= rms;
    sheets[1][j] += rms;
    let mut weight = 1.;
    for _ in 0..18 {
        let mut normals = [Normal::new(), Normal::new()];
        for (i, &v) in y.iter().enumerate() {
            let a = row(i);
            let [left, right] = sheets.map(|p| v - eval(a, p));
            let side = usize::from(right.abs() < left.abs());
            let interior = left.is_sign_positive() != right.is_sign_positive();
            normals[side].add(a, v, if interior { weight } else { 1. });
        }
        for (normal, p) in normals.into_iter().zip(&mut sheets) {
            p.fill(0.);
            normal.update(p)?;
        }
        weight *= 0.5;
    }
    let mean: [f64; W] = std::array::from_fn(|i| sheets[1][i].midpoint(sheets[0][i]));
    let amp: [f64; W] = std::array::from_fn(|i| sheets[1][i] - mean[i]);
    let mut energy = 0.;
    for (i, z) in target.iter_mut().enumerate() {
        let a = row(i);
        let g = eval(a, amp);
        *z = if g == 0. { 0. } else { ((y[i] - eval(a, mean)) / g).clamp(-1., 1.) };
        energy += *z * *z;
    }
    if !(0.38..0.62).contains(&(energy / y.len() as f64)) {
        return None;
    }
    let mut initial = [0.; DIM];
    initial[BIAS] = mean[0];
    initial[AMP] = amp[0];
    let mut next = DRIFT;
    let mut active = |coef: &[f64]| -> Option<Vec<Atom>> {
        let mut terms = Vec::new();
        for (&a, &c) in axes.iter().zip(coef) {
            if c.abs() > 0.02 * rms {
                *initial.get_mut(next)? = c / a.span;
                next += 1;
                terms.push(a);
            }
        }
        Some(terms)
    };
    let drift = active(&mean[1..])?;
    let gain = active(&amp[1..])?;
    (!gain.is_empty()).then_some((initial, drift, gain))
}
