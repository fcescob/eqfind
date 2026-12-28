//! Polynomial modulation makes a line a repeated root of translation, not
//! several nearby frequencies. Estimate the shift on a short regular grid;
//! fit and validate only on the original irregular samples.
use eqfind_core::{
    Expr, Mat,
    check::fvu,
    linalg::{dot, eigvals, lstsq_gelsy, lstsq_gelsy_mat, median, std, svd},
    values,
};

#[derive(Clone, Copy)]
struct Row {
    t: f64,
    y: f64,
}

// A local Newton interpolant supplies translations on a regular grid.
fn interpolate(rows: &[Row], x: f64) -> f64 {
    const K: usize = 14;
    let i = rows.partition_point(|r| r.t < x).saturating_sub(K / 2).min(rows.len() - K);
    let w = &rows[i..i + K];
    let mut f: [f64; K] = std::array::from_fn(|j| w[j].y);
    for k in 1..K {
        for j in (k..K).rev() {
            f[j] = (f[j] - f[j - 1]) / (w[j].t - w[j - k].t);
        }
    }
    let mut y = f[K - 1];
    for j in (0..K - 1).rev() {
        let t = x - w[j].t;
        y = y * t + f[j];
    }
    y
}

#[derive(Clone, Copy)]
struct Mode {
    w: f64,
    growth: f64,
    count: usize,
}

// ESPRIT: the first and last m rows of the Hankel range differ by one
// shift. Its eigenangles measure frequencies and its radii measure damping.
fn spectrum(rows: &[Row], turns: usize) -> Option<(usize, Vec<Mode>)> {
    const D: usize = 20;
    let m = D * (turns / 26 + 1).clamp(2, 6);
    let h = 0.94 / m as f64;
    let trace: Vec<_> = (0..=2 * m).map(|i| interpolate(rows, rows[0].t + 0.06 + i as f64 * h)).collect();
    let hankel = Mat::from_fn(m + 1, D + 1, |i, j| trace[i + j * (m / D)]);
    let dec = svd(&hankel).ok()?;
    let s = &dec.s;
    let rank = (2..=16)
        .filter(|&i| s[i] < 2e-4 * s[0] && s[i - 1] > 1e-10 * s[0] && s[i] < 0.08 * s[i - 1])
        .max_by(|&i, &j| (s[i - 1] * s[j]).total_cmp(&(s[j - 1] * s[i])))?;
    let top = Mat::from_fn(m, rank, |i, j| dec.u[(i, j)]);
    let bottom = Mat::from_fn(m, rank, |i, j| dec.u[(i + 1, j)]);
    let shift = lstsq_gelsy_mat(&top, &bottom, None).ok()?;
    let mut roots = eigvals(&shift.x).ok()?;
    for z in &mut roots {
        *z = z.ln() / h;
    }
    roots.sort_unstable_by(|a, b| a.im.total_cmp(&b.im));
    // A multiple root splits under interpolation error. Average the
    // cluster in log coordinates and keep its dimension as the order.
    let mut drift = 0;
    let mut modes: Vec<Mode> = Vec::new();
    for z in roots {
        if z.re.abs() > 3. {
            return None;
        }
        if z.im.abs() < 0.7 {
            drift += 1;
        } else if z.im > 0. {
            if let Some(q) = modes.last_mut()
                && z.im - q.w < 2.4
            {
                q.count += 1;
                q.w += (z.im - q.w) / q.count as f64;
                q.growth += (z.re - q.growth) / q.count as f64;
            } else {
                modes.push(Mode { w: z.im, growth: z.re, count: 1 });
            }
        }
    }
    if modes.first().is_some_and(|q| q.w < 3. && q.count == 1 && q.growth.abs() > 0.03) {
        modes.remove(0);
        drift += 2;
    }
    for q in &mut modes {
        if q.growth.abs() < 1e-4 || q.w < 3. {
            q.growth = 0.;
        }
    }
    // A steep trend can hide every extremum. In that case require a
    // complete cycle in the measured interval, not just a Taylor arc.
    if turns == 0 && !modes.iter().any(|q| q.w > std::f64::consts::PI) {
        return None;
    }
    (!modes.is_empty() && drift <= 5 && modes.iter().all(|q| q.count <= 4)).then_some((drift, modes))
}

fn powers(row: &mut [f64], t: f64, mut y: f64) {
    for v in row {
        *v = y;
        y *= t;
    }
}

// Solve for all quadratures at each step. Including the same columns in
// the Jacobian projects the nonlinear update away from the linear span.
fn project(rows: &[Row], drift: usize, modes: &mut [Mode]) -> Option<Vec<f64>> {
    let n = rows.len();
    let d = drift + modes.iter().map(|m| 2 * m.count).sum::<usize>();
    let width = d + modes.len() + modes.iter().filter(|m| m.growth != 0.).count();
    let mut a = Mat::zeros(n, d);
    let mut jac = Mat::zeros(n, width);
    let y: Vec<_> = rows.iter().map(|r| r.y).collect();
    let scale = std(&y).powi(2) * n as f64;
    let mut residual = vec![0.; n];
    let mut best = f64::INFINITY;
    for _ in 0..10 {
        for (u, p) in a.as_mut_slice().chunks_exact_mut(d).zip(rows) {
            powers(&mut u[..drift], p.t, 1.);
            let mut j = drift;
            for m in modes.iter() {
                let (s, c) = (p.t * m.w).sin_cos();
                let gain = if m.growth == 0. { 1. } else { (p.t * m.growth).exp() };
                for z in [s * gain, c * gain] {
                    powers(&mut u[j..j + m.count], p.t, z);
                    j += m.count;
                }
            }
        }
        let fit = lstsq_gelsy(&a, &y, Some(1e-11)).ok()?;
        if fit.rank != d {
            return None;
        }
        let mut coeff = fit.x;
        for ((z, u), &v) in residual.iter_mut().zip(a.row_iter()).zip(&y) {
            *z = v - dot(u, &coeff);
        }
        let loss = dot(&residual, &residual) / scale;
        if !(loss < best * 0.999 && loss < 0.04) {
            return None;
        }
        best = loss;
        // A slow line can be nearly parallel to the drift. Refit once
        // without negligible terms rather than printing their cancellation.
        let polish = loss < 1e-26;
        if polish {
            let cutoff = 1e-10 * coeff.iter().fold(0_f64, |v, c| v.max(c.abs()));
            if coeff.iter().all(|c| c.abs() > cutoff) {
                return Some(coeff);
            }
            for c in &mut coeff {
                if c.abs() <= cutoff {
                    *c = 0.;
                }
            }
        }
        for (i, p) in rows.iter().enumerate() {
            let u = a.row(i);
            let v = jac.row_mut(i);
            v[..d].copy_from_slice(u);
            if polish {
                residual[i] = p.y - dot(u, &coeff);
                for (col, &c) in v.iter_mut().zip(&coeff) {
                    if c == 0. {
                        *col = 0.;
                    }
                }
            }
            let (mut j, mut k) = (drift, d);
            for m in modes.iter() {
                let (s, c) = (j..j + m.count, j + m.count..j + 2 * m.count);
                v[k] = p.t * (dot(&u[c.clone()], &coeff[s.clone()]) - dot(&u[s], &coeff[c]));
                k += 1;
                let end = j + 2 * m.count;
                if m.growth != 0. {
                    v[k] = p.t * dot(&u[j..end], &coeff[j..end]);
                    k += 1;
                }
                j = end;
            }
        }
        let step = lstsq_gelsy(&jac, &residual, Some(1e-12)).ok()?;
        let mut k = d;
        for m in modes.iter_mut() {
            m.w += step.x[k];
            k += 1;
            if m.growth != 0. {
                m.growth += step.x[k];
                k += 1;
            }
        }
        if polish {
            for (c, delta) in coeff.iter_mut().zip(step.x) {
                if *c != 0. {
                    *c += delta;
                }
            }
            return Some(coeff);
        }
    }
    None
}

fn recover(rows: &[Row], turns: usize, radius: f64, arg: Expr) -> Option<Expr> {
    let (mut drift, mut modes) = spectrum(rows, turns)?;
    let n = rows.len().min(96);
    let sample: Vec<_> = (0..n).map(|i| rows[i * (rows.len() - 1) / (n - 1)]).collect();
    let seed = modes.clone();
    let fit = project(&sample, drift, &mut modes).or_else(|| {
        // Rank truncation can lose a pair near zero. Promote the slow
        // cluster at fixed second spectral moment, or allow more drift
        // and absorb uncertain damping into the amplitude polynomial.
        modes.copy_from_slice(&seed);
        let first = &mut modes[0];
        if first.w < 3. {
            drift = drift.max(1);
            if first.count < 3 {
                first.w *= (first.count as f64 / (first.count + 1) as f64).sqrt();
                first.count += 1;
            }
        } else {
            drift = (drift + 2).min(5);
            for q in &mut modes {
                if q.growth.abs() > 0.003 && q.count < 3 {
                    q.count += 1;
                }
                q.growth = 0.;
            }
        }
        project(&sample, drift, &mut modes)
    })?;
    let poly = |a: &[f64]| a.iter().enumerate().rev().fold(Expr::zero(), |z, (i, &c)| z * arg.clone() + Expr::float(c / radius.powi(i as i32)));
    let mut e = poly(&fit[..drift]);
    let mut j = drift;
    for m in &modes {
        let t = Expr::float(m.w / radius) * arg.clone();
        let d = m.count;
        let line = if d == 1 && fit[j] != 0. && fit[j + 1] != 0. {
            Expr::float(fit[j].hypot(fit[j + 1])) * (t + Expr::float(fit[j + 1].atan2(fit[j]))).sin()
        } else {
            poly(&fit[j..j + d]) * t.clone().sin() + poly(&fit[j + d..j + 2 * d]) * t.cos()
        };
        e = e + if m.growth.abs() < 1e-12 { line } else { (Expr::float(m.growth / radius) * arg.clone()).exp() * line };
        j += 2 * d;
    }
    Some(e)
}

fn accepts(e: &Expr, x: &Mat, y: &[f64]) -> bool {
    let z = values(e, x);
    if !fvu(&z, y).is_some_and(|v| v < 1e-20) {
        return false;
    }
    let level = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    z.iter().zip(y).all(|(p, v)| (p - v).abs() <= 1e-9 * (v.abs() + level))
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 84 {
        return None;
    }
    let mut rows = Vec::with_capacity(y.len());
    for axis in 0..x.cols() {
        rows.clear();
        rows.extend(x.col_iter(axis).zip(y).map(|(t, &y)| Row { t, y }));
        rows.sort_unstable_by(|a, b| a.t.total_cmp(&b.t));
        rows.dedup_by(|a, b| a.t == b.t && a.y == b.y);
        if rows.len() < 84 || rows.windows(2).any(|p| p[0].t == p[1].t) {
            continue;
        }
        let radius = (rows.last()?.t - rows[0].t) * 0.5;
        if !radius.is_normal() {
            continue;
        }
        let mid = rows[0].t + radius;
        let base = if mid.abs() > 1.5 * radius { mid } else { 0. };
        for r in &mut rows {
            r.t = (r.t - base) / radius;
        }
        for inverse in [false, true] {
            if inverse {
                if rows.iter().any(|r| r.y == 0.) {
                    continue;
                }
                for r in &mut rows {
                    r.y = r.y.recip();
                }
            }
            let turns = rows.windows(3).filter(|p| (p[1].y - p[0].y) * (p[1].y - p[2].y) > 0.).count();
            if turns > rows.len() / 3 {
                continue;
            }
            if let Some(e) = recover(&rows, turns, radius, Expr::sym(axis) - Expr::float(base)) {
                let e = if inverse { Expr::one() / e } else { e };
                if accepts(&e, x, y) {
                    return Some(e);
                }
            }
        }
    }
    None
}
