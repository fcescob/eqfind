use std::f64::consts::PI;

use eqfind_core::iter::{combinations_with_replacement, product};
use eqfind_core::linalg::{argmax, argmin, dot, eigh, lstsq, mean, median, norm, ptp, qr, std};
use eqfind_core::{Expr, Fun, Mat};
use eqfind_optimize::{LsqMethod, LsqOptions, TryLsqError, least_squares, try_least_squares};

use crate::PhaseError;
use crate::similarity::number;
use crate::support::{max, min, sign};

impl From<eqfind_optimize::LsqError> for PhaseError {
    fn from(_: eqfind_optimize::LsqError) -> PhaseError {
        PhaseError::Value("least squares rejected the problem")
    }
}

fn peak(v: &[f64]) -> f64 {
    let mut m = v[0].abs();
    for a in &v[1..] {
        if a.abs() > m {
            m = a.abs();
        }
    }
    m
}

fn powers(symbols: &[Expr], p: &[f64]) -> Result<Expr, PhaseError> {
    let mut out = Expr::one();
    for (x, q) in symbols.iter().zip(p) {
        if q.abs() > 1e-10 {
            out = &out * &x.pow(&number(*q, 1e-9)?);
        }
    }
    Ok(out)
}

fn column_moments(m: &Mat) -> (Vec<f64>, Vec<f64>) {
    let (n, k) = m.shape();
    let mut center = vec![0.; k];
    for row in m.row_iter() {
        center.iter_mut().zip(row).for_each(|(s, a)| *s += a);
    }
    center.iter_mut().for_each(|s| *s /= n as f64);
    let mut spread = vec![0.; k];
    for row in m.row_iter() {
        for ((s, a), c) in spread.iter_mut().zip(row).zip(&center) {
            *s += (a - c) * (a - c);
        }
    }
    spread.iter_mut().for_each(|s| *s = (*s / n as f64).sqrt());
    (center, spread)
}

fn logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let gap = x - y;
    if gap > 0. {
        x + (-gap).exp().ln_1p()
    } else if gap <= 0. {
        y + gap.exp().ln_1p()
    } else {
        gap
    }
}

fn secant(design: &Mat, t: &[f64], init: &[Vec<f64>; 2], add: bool) -> Result<Option<[Vec<f64>; 2]>, PhaseError> {
    let (n, m) = design.shape();
    let linearize = |w: &[f64]| -> (Vec<f64>, Mat) {
        let mut miss = vec![0.; n];
        let mut jac = Mat::zeros(n, 2 * m);
        for i in 0..n {
            let row = design.row(i);
            let u = [dot(row, &w[..m]), dot(row, &w[m..])];
            let (h, v) = if add {
                let h = logaddexp(u[0], u[1]);
                (h, [(u[0] - h).exp(), (u[1] - h).exp()])
            } else {
                let v = [u[0].clamp(-300., 300.).exp(), -u[1].clamp(-300., 300.).exp()];
                (v[0] + v[1], v)
            };
            miss[i] = h - t[i];
            let out = jac.row_mut(i);
            for (k, a) in row.iter().enumerate() {
                out[k] = v[0] * a;
                out[m + k] = v[1] * a;
            }
        }
        (miss, jac)
    };
    let start: Vec<f64> = init[0].iter().chain(&init[1]).copied().collect();
    let options = LsqOptions {
        jac: Some(Box::new(|w: &[f64]| linearize(w).1)),
        method: LsqMethod::Lm,
        ftol: Some(1e-12),
        xtol: Some(1e-12),
        gtol: Some(1e-12),
        max_nfev: Some(55),
        ..LsqOptions::default()
    };
    let sol = least_squares(|w| linearize(w).0, &start, &options)?;
    Ok((norm(&sol.fun) < 1e-8).then(|| [sol.x[..m].to_vec(), sol.x[m..].to_vec()]))
}

fn mixtures(logs: &Mat, y: &[f64], symbols: &[Expr]) -> Result<Option<Expr>, PhaseError> {
    let (n, d) = logs.shape();
    let (center, scales) = column_moments(logs);
    let mut least = scales[0];
    for s in &scales[1..] {
        if *s < least {
            least = *s;
        }
    }
    if least < 1e-8 {
        return Ok(None);
    }
    let x = Mat::from_fn(n, d, |i, j| (logs[(i, j)] - center[j]) / scales[j]);
    let design = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
    let z: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
    let same = min(y) > 0. || max(y) < 0.;
    let mut level = mean(&z);
    let t: Vec<f64> = z.iter().map(|v| v - level).collect();
    let mut p = lstsq(&design, &t, None)?.x;
    let (fit, degree, orientation) = if same {
        let residual: Vec<f64> = design.matvec(&p).iter().zip(&t).map(|(a, b)| b - a).collect();
        let weighted = Mat::from_fn(n, d, |i, j| residual[i] * x[(i, j)]);
        let (values, axes) = eigh(&x.t_matmul(&weighted))?;
        let lead = argmax(&values.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let side = if values[d - 1].abs() >= values[0].abs() { 1. } else { -1. };
        let v = x.matvec(&axes.col(lead));
        let middle = median(&v);
        let left: Vec<usize> = (0..n).filter(|&i| v[i] < middle).collect();
        let right: Vec<usize> = (0..n).filter(|&i| !(v[i] < middle)).collect();
        let half =
            |rows: &[usize]| -> Result<Vec<f64>, PhaseError> { Ok(lstsq(&design.select_rows(rows), &rows.iter().map(|&i| t[i]).collect::<Vec<_>>(), None)?.x) };
        let init = [half(&left)?, half(&right)?];
        let mut found = None;
        for degree in [2. * side, side, -2. * side, -side] {
            let target: Vec<f64> = t.iter().map(|a| degree * a).collect();
            let start = [init[0].iter().map(|a| degree * a).collect(), init[1].iter().map(|a| degree * a).collect()];
            if let Some(fit) = secant(&design, &target, &start, true)? {
                found = Some((fit, degree));
                break;
            }
        }
        let Some((fit, degree)) = found else { return Ok(None) };
        (fit, degree as i128, sign(y[0]) as i64)
    } else {
        let signs: Vec<f64> = y.iter().map(|v| sign(*v)).collect();
        let q = lstsq(&design, &signs, None)?.x;
        let agree = design.matvec(&q).iter().zip(&signs).filter(|(a, b)| sign(**a) == **b).count();
        if (agree as f64 / n as f64) < 0.8 {
            return Ok(None);
        }
        let top = max(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()).ln();
        p[0] += level - top;
        level = top;
        let unit = level.exp();
        let target: Vec<f64> = y.iter().map(|v| v / unit).collect();
        let start = [p.iter().zip(&q).map(|(a, b)| a + 0.1 * b).collect(), p.iter().zip(&q).map(|(a, b)| a - 0.1 * b).collect()];
        let Some(fit) = secant(&design, &target, &start, false)? else { return Ok(None) };
        (fit, 1, 1)
    };
    let mut terms = Vec::with_capacity(2);
    for coeff in &fit {
        let exponents: Vec<f64> = coeff[1..].iter().zip(&scales).map(|(c, s)| c / s).collect();
        let offset = coeff[0] + degree as f64 * level - dot(&center, &exponents);
        if offset.abs() > 600. || peak(&exponents) > 24. {
            return Ok(None);
        }
        terms.push(&number(offset.exp(), 0.)? * &powers(symbols, &exponents)?);
    }
    let inner = if same { &terms[0] + &terms[1] } else { &terms[0] - &terms[1] };
    Ok(Some(&inner.powr(1, degree) * orientation))
}

fn indices(x: &Mat, symbols: &[Expr]) -> Vec<(Vec<f64>, Expr)> {
    let columns = x.columns();
    let mut out = Vec::new();
    for i in 0..symbols.len() {
        out.push((columns[i].clone(), symbols[i].clone()));
        for j in 0..i {
            let pair = |f: fn(f64, f64) -> f64| columns[i].iter().zip(&columns[j]).map(|(a, b)| f(*a, *b)).collect::<Vec<_>>();
            out.push((pair(|a, b| a * b), &symbols[i] * &symbols[j]));
            out.push((pair(|a, b| a / b), &symbols[i] / &symbols[j]));
            out.push((pair(|a, b| b / a), &symbols[j] / &symbols[i]));
        }
    }
    out
}

fn frequencies() -> Vec<f64> {
    let (start, step) = (2f64, 0.8f64);
    let count = ((680. - start) / step).ceil() as usize;
    let delta = (start + step) - start;
    (0..count).map(|i| if i == 1 { start + step } else { start + i as f64 * delta }).collect()
}

fn energies(grid: &[f64], u: &[f64], r: &[f64]) -> Vec<f64> {
    grid.iter()
        .map(|g| {
            let (cosines, sines): (Vec<f64>, Vec<f64>) = u.iter().map(|a| ((g * a).cos(), (g * a).sin())).unzip();
            dot(&cosines, r).powi(2) + dot(&sines, r).powi(2)
        })
        .collect()
}

fn spectrum(x: &Mat, y: &[f64], logs: &Mat, z: &[f64], symbols: &[Expr]) -> Result<Option<Expr>, PhaseError> {
    let (n, d) = logs.shape();
    let mut residual: Vec<f64> = vec![1.; n];
    let mut coef = Vec::new();
    for _ in 0..10 {
        let w: Vec<f64> = residual.iter().map(|r| (if *r > 0. { 1. } else { 0.04 }) / (r.abs() + 1e-4).sqrt()).collect();
        let weighted = Mat::from_fn(n, d + 1, |i, j| (if j == 0 { 1. } else { logs[(i, j - 1)] }) * w[i]);
        coef = lstsq(&weighted, &z.iter().zip(&w).map(|(a, b)| a * b).collect::<Vec<_>>(), None)?.x;
        residual = (0..n).map(|i| z[i] - (coef[0] + dot(logs.row(i), &coef[1..]))).collect();
    }
    let p: Vec<f64> = coef[1..].iter().map(|c| (2. * c).round_ties_even() / 2.).collect();
    if !p.iter().any(|a| *a != 0.) || peak(&p) > 8. {
        return Ok(None);
    }
    let mut t: Vec<f64> = (0..n).map(|i| y[i] / dot(logs.row(i), &p).exp()).collect();
    let top = max(&t.iter().map(|a| a.abs()).collect::<Vec<_>>());
    t.iter_mut().for_each(|a| *a /= top);
    let center = mean(&t);
    let r: Vec<f64> = t.iter().map(|a| a - center).collect();
    if !t.iter().all(|a| a.is_finite()) || std(&t) < 0.18 {
        return Ok(None);
    }
    let grid = frequencies();
    let k = n.min(160);
    let mut best: Option<(f64, Vec<f64>, Expr, f64)> = None;
    for (a, h) in indices(x, symbols) {
        let radius = ptp(&a);
        if radius <= 0. || peak(&a) > 100. * radius {
            continue;
        }
        let middle = mean(&a);
        let u: Vec<f64> = a[..k].iter().map(|v| (v - middle) / radius).collect();
        let energy = energies(&grid, &u, &r[..k]);
        let j = argmax(&energy);
        if best.as_ref().is_none_or(|b| energy[j] > b.0) {
            best = Some((energy[j], a, h, grid[j]));
        }
    }
    let Some((strength, a, h, mut frequency)) = best else { return Ok(None) };
    if strength < 0.07 * k as f64 * dot(&r[..k], &r[..k]) {
        return Ok(None);
    }
    let radius = ptp(&a);
    let u: Vec<f64> = a.iter().map(|v| v / radius).collect();
    let solve = |w: &[f64]| -> Result<(Vec<f64>, Vec<f64>), PhaseError> {
        let m = w.len();
        let basis = Mat::from_fn(n, 1 + 2 * m, |i, j| {
            if j == 0 {
                1.
            } else if j <= m {
                (u[i] * w[j - 1]).sin()
            } else {
                (u[i] * w[j - 1 - m]).cos()
            }
        });
        let c = lstsq(&basis, &t, None)?.x;
        Ok((basis.matvec(&c).iter().zip(&t).map(|(a, b)| a - b).collect(), c))
    };
    let mut w: Vec<f64> = Vec::new();
    let center_u = mean(&u);
    let centered: Vec<f64> = u.iter().map(|a| a - center_u).collect();
    for _ in 0..4 {
        let mut start = w.clone();
        start.push(frequency);
        let options = LsqOptions { gtol: Some(1e-13), max_nfev: Some(32), ..LsqOptions::default() };
        w = match try_least_squares(|q| solve(q).map(|(miss, _)| miss), &start, &options) {
            Ok(sol) => sol.x,
            Err(TryLsqError::Fun(raised)) => return Err(raised),
            Err(TryLsqError::Lsq(rejected)) => return Err(rejected.into()),
        };
        let (miss, weights) = solve(&w)?;
        if norm(&miss) < 1e-8 {
            let factor = max(&(0..n).map(|i| (y[i] / dot(&x.row(i).iter().map(|v| v.ln()).collect::<Vec<_>>(), &p).exp()).abs()).collect::<Vec<_>>());
            if !factor.is_finite() {
                return Ok(None);
            }
            let mut series = number(weights[0], 0.)?;
            for (k, rate) in w.iter().enumerate() {
                let arg = &number(rate / radius, 0.)? * &h;
                for (f, c) in [(Fun::Sin, weights[k + 1]), (Fun::Cos, weights[w.len() + k + 1])] {
                    if c.abs() > 1e-10 {
                        series = &series + &(&number(c, 0.)? * &arg.apply(f));
                    }
                }
            }
            return Ok(Some(&(&number(factor, 0.)? * &powers(symbols, &p)?) * &series));
        }
        frequency = grid[argmax(&energies(&grid, &centered, &miss))];
    }
    Ok(None)
}

fn chebvander(u: &[f64], degree: usize) -> Mat {
    let mut v = Mat::zeros(u.len(), degree + 1);
    for (i, x) in u.iter().enumerate() {
        let row = v.row_mut(i);
        row[0] = x * 0. + 1.;
        if degree > 0 {
            row[1] = *x;
            let twice = 2. * x;
            for k in 2..=degree {
                row[k] = row[k - 1] * twice - row[k - 2];
            }
        }
    }
    v
}

fn trim(mut c: Vec<f64>) -> Vec<f64> {
    while c.len() > 1 && c[c.len() - 1] == 0. {
        c.pop();
    }
    c
}

fn cheb2poly(c: &[f64]) -> Vec<f64> {
    let c = trim(c.to_vec());
    let n = c.len();
    if n < 3 {
        return c;
    }
    let timesx = |p: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(p.len() + 1);
        out.push(p[0] * 0.);
        out.extend_from_slice(p);
        out
    };
    let combine = |a: &[f64], b: &[f64], weight: f64| -> Vec<f64> {
        let mut out = vec![0.; a.len().max(b.len())];
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = match (a.get(k), b.get(k)) {
                (Some(p), Some(q)) => p + weight * q,
                (Some(p), None) => *p,
                (None, Some(q)) => weight * q,
                (None, None) => 0.,
            };
        }
        trim(out)
    };
    let mut c0 = vec![c[n - 2]];
    let mut c1 = vec![c[n - 1]];
    for i in (2..n).rev() {
        let previous = c0;
        c0 = combine(&[c[i - 2]], &c1, -1.);
        let doubled: Vec<f64> = timesx(&c1).iter().map(|a| a * 2.).collect();
        c1 = combine(&trim(previous), &trim(doubled), 1.);
    }
    combine(&c0, &trim(timesx(&c1)), 1.)
}

fn lattice(d: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.; d]];
    for degree in 1..=4 {
        for group in combinations_with_replacement(d, degree) {
            let mut count = vec![0f64; d];
            for &g in &group {
                count[g] += 1.;
            }
            let live: Vec<usize> = (0..d).filter(|&j| count[j] != 0.).collect();
            for signs in product(&[1., -1.], live.len()) {
                let mut v = count.clone();
                for (&j, s) in live.iter().zip(&signs) {
                    v[j] *= s;
                }
                out.push(v);
            }
        }
    }
    out
}

fn section(x: &Mat, y: &[f64], logs: &Mat, z: &[f64], symbols: &[Expr]) -> Result<Option<Expr>, PhaseError> {
    let (n, d) = logs.shape();
    let mut best: Option<(f64, Vec<f64>, Vec<f64>, Expr)> = None;
    for (a, h) in indices(x, symbols) {
        let width = ptp(&a);
        if width == 0. || !width.is_finite() {
            continue;
        }
        let low = min(&a);
        let u: Vec<f64> = a.iter().map(|v| (v - low) * (2. / width) - 1.).collect();
        let curve = chebvander(&u, 6);
        let design = Mat::from_fn(n, d + 7, |i, j| if j < d { logs[(i, j)] } else { curve[(i, j - d)] });
        let mut w = vec![1.; n];
        let mut coeff = Vec::new();
        let mut r = Vec::new();
        for _ in 0..4 {
            let weighted = Mat::from_fn(n, d + 7, |i, j| design[(i, j)] * w[i]);
            coeff = lstsq(&weighted, &z.iter().zip(&w).map(|(a, b)| a * b).collect::<Vec<_>>(), None)?.x;
            r = design.matvec(&coeff).iter().zip(z).map(|(a, b)| (b - a).abs()).collect();
            w = r.iter().map(|v| (v + 1e-4).powf(-0.6)).collect();
        }
        let score = median(&r);
        if best.as_ref().is_none_or(|b| score < b.0) {
            best = Some((score, coeff[..d].to_vec(), a, h));
        }
    }
    let Some((score, p, a, h)) = best else { return Ok(None) };
    if score > 0.008 {
        return Ok(None);
    }
    if peak(&p) > 12. || peak(&p.iter().map(|v| 2. * v - (2. * v).round_ties_even()).collect::<Vec<_>>()) > 0.1 {
        return Ok(None);
    }
    let p: Vec<f64> = p.iter().map(|v| (2. * v).round_ties_even() / 2.).collect();
    let exponents = lattice(d);
    let weights = Mat::from_fn(n, exponents.len(), |i, k| dot(logs.row(i), &exponents[k]).exp());
    if !weights.is_finite() {
        return Ok(None);
    }
    let width = ptp(&a);
    let low = min(&a);
    let u: Vec<f64> = a.iter().map(|v| (v - low) * (2. / width) - 1.).collect();
    let basis = chebvander(&u, 18);
    let mut center = vec![0.; d];
    for row in x.row_iter() {
        center.iter_mut().zip(row).for_each(|(s, v)| *s += v.ln());
    }
    center.iter_mut().for_each(|s| *s /= n as f64);
    let level = mean(&y.iter().map(|v| v.abs().ln()).collect::<Vec<_>>());
    for orientation in [-1., 1.] {
        let prefix: Vec<f64> = (0..n).map(|i| orientation * (dot(logs.row(i), &p) - z[i])).collect();
        if peak(&prefix) > 60. {
            continue;
        }
        let curve = Mat::from_fn(n, 19, |i, k| basis[(i, k)] * prefix[i].exp());
        let (q, _) = qr(&curve);
        let mut sums = vec![0.; q.cols()];
        for row in q.row_iter() {
            sums.iter_mut().zip(row).for_each(|(s, v)| *s += v);
        }
        let r: Vec<f64> = q.matvec(&sums).iter().map(|v| 1. - v).collect();
        let mut scaled = Mat::from_fn(n, exponents.len(), |i, k| weights[(i, k)] * (-orientation * z[i]).exp());
        let mut sizes = vec![0.; scaled.cols()];
        for row in scaled.row_iter() {
            sizes.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
        }
        sizes.iter_mut().for_each(|s| *s = s.sqrt());
        for i in 0..n {
            scaled.row_mut(i).iter_mut().zip(&sizes).for_each(|(v, s)| *v /= s);
        }
        let shadow = q.t_matmul(&scaled);
        let along = scaled.tmatvec(&r);
        let score: Vec<f64> = (0..scaled.cols())
            .map(|k| {
                let mut covered = 0.;
                for row in 0..shadow.rows() {
                    covered += shadow[(row, k)] * shadow[(row, k)];
                }
                let rem = 1. - covered;
                along[k].abs() / (if rem > 1e-9 { rem } else { f64::INFINITY }).sqrt()
            })
            .collect();
        let j = argmax(&score);
        let size = norm(&r);
        if size > 1e-6 && score[j] < 0.99 * size {
            continue;
        }
        for degree in [6, 10, 14, 18] {
            let design = Mat::from_fn(n, degree + 2, |i, k| if k <= degree { curve[(i, k)] } else { scaled[(i, j)] });
            let coeff = lstsq(&design, &vec![1.; n], None)?.x;
            if peak(&design.matvec(&coeff).iter().map(|v| v - 1.).collect::<Vec<_>>()) > 2e-6 {
                continue;
            }
            let v = &(&(&h - &Expr::float(low)) * &Expr::float(2. / width)) - &Expr::one();
            let mut poly = Expr::zero();
            for c in cheb2poly(&coeff[..=degree]).iter().rev() {
                poly = &(&poly * &v) + &Expr::float(*c);
            }
            let flipped: Vec<f64> = p.iter().map(|a| orientation * a).collect();
            let mut f = &(&powers(symbols, &flipped)? * &Expr::float((-orientation * dot(&center, &p)).exp())) * &poly;
            f = &f + &(&powers(symbols, &exponents[j])? * &Expr::float(coeff[degree + 1] * (-dot(&center, &exponents[j])).exp() / sizes[j]));
            return Ok(Some(&Expr::float(sign(y[0]) * level.exp()) * &f.powi(orientation as i64)));
        }
    }
    Ok(None)
}

fn interior(x: &Mat, stride: usize) -> Vec<usize> {
    let n = x.rows();
    let mut keep: Vec<bool> = (0..n).map(|i| i % stride != 0).collect();
    for column in x.columns() {
        keep[argmin(&column)] = false;
        keep[argmax(&column)] = false;
    }
    (0..n).filter(|&i| keep[i]).collect()
}

fn thin(x: &Mat, y: &[f64]) -> Result<Option<Expr>, PhaseError> {
    let (rows, d) = x.shape();
    if rows < 256 || x.as_slice().contains(&0.) || (min(y) < 0. && 0. < max(y)) {
        return Ok(None);
    }
    let mut logs = x.map(|v| v.abs().ln());
    let (center, spread) = column_moments(&logs);
    let least = min(&spread);
    if !(0. < least && least < 1e-4) {
        return Ok(None);
    }
    let narrow = argmin(&spread);
    for i in 0..rows {
        logs.row_mut(i).iter_mut().zip(&center).for_each(|(a, c)| *a -= c);
    }
    let tilt: Vec<f64> = (0..rows).map(|i| logs[(i, narrow)] / spread[narrow]).collect();
    let symbols = Expr::inputs(d);
    let used = interior(x, 4);
    for j in (0..d).filter(|&j| spread[j] > 0.05) {
        let column = x.col(j);
        let (top, low) = (max(&column), min(&column));
        let (mid, scale) = ((top + low) * 0.5, (top - low) * 0.5);
        let basis = chebvander(&column.iter().map(|v| (v - mid) / scale).collect::<Vec<_>>(), 12);
        let broad = Mat::from_fn(used.len(), d + 13, |r, k| if k < d { logs[(used[r], k)] } else { basis[(used[r], k - d)] });
        let mut p = lstsq(&broad, &used.iter().map(|&i| y[i].abs().ln()).collect::<Vec<_>>(), Some(1e-10))?.x;
        p.truncate(d);
        p[narrow] = 0.;
        p[j] = 0.;
        if peak(&p) > 10. || peak(&p.iter().map(|v| 2. * v - (2. * v).round_ties_even()).collect::<Vec<_>>()) > 0.12 {
            continue;
        }
        let p: Vec<f64> = p.iter().map(|v| (2. * v).round_ties_even() / 2.).collect();
        let mut v: Vec<f64> = (0..rows).map(|i| y[i] / dot(logs.row(i), &p).exp()).collect();
        let unit = median(&v);
        v.iter_mut().for_each(|a| *a /= unit);
        for n in [4usize, 7, 10, 13] {
            let both = Mat::from_fn(rows, 2 * n, |i, k| if k < n { basis[(i, k)] } else { basis[(i, k - n)] * tilt[i] });
            for power in [2i128, -2, 1, -1] {
                let q: Vec<f64> = v
                    .iter()
                    .map(|a| match power {
                        2 => a * a,
                        -2 => a.powf(-2.),
                        1 => *a,
                        _ => 1. / a,
                    })
                    .collect();
                let cleared = Mat::from_fn(rows, 4 * n - 1, |i, k| if k < 2 * n { both[(i, k)] / q[i] } else { both[(i, k - 2 * n + 1)] });
                let w = lstsq(&cleared.select_rows(&used), &vec![1.; used.len()], Some(1e-13))?.x;
                let ratio: Vec<f64> = (0..rows).map(|i| dot(both.row(i), &w[..2 * n]) / (1. - dot(&both.row(i)[1..], &w[2 * n..])) / q[i]).collect();
                let (below, above) = ((min(&ratio) - 1.).abs(), (max(&ratio) - 1.).abs());
                if !((if above > below { above } else { below }) < 5e-7) {
                    continue;
                }
                let w = lstsq(&cleared, &vec![1.; rows], Some(1e-13))?.x;
                let u = &(&symbols[j] - &Expr::float(mid)) / &Expr::float(scale);
                let h = &(&symbols[narrow].abs().log() - &Expr::float(center[narrow])) / &Expr::float(spread[narrow]);
                let series = |c: &[f64]| Expr::sum(cheb2poly(c).iter().enumerate().map(|(i, v)| &Expr::float(*v) * &u.powi(i as i64)));
                let part = |c: &[f64]| &series(&c[..n]) + &(&h * &series(&c[n..]));
                let mut bottom = vec![1.];
                bottom.extend(w[2 * n..].iter().map(|a| -a));
                let curve = &part(&w[..2 * n]) / &part(&bottom);
                let magnitudes: Vec<Expr> = symbols.iter().map(Expr::abs).collect();
                let env = powers(&magnitudes, &p)?;
                return Ok(Some(&(&Expr::float(unit * (-dot(&center, &p)).exp()) * &env) * &curve.powr(1, power)));
            }
        }
    }
    Ok(None)
}

fn angular(x: &Mat, y: &[f64], symbols: &[Expr]) -> Result<Option<Expr>, PhaseError> {
    let (n, d) = x.shape();
    if d > 4 || n < 192 {
        return Ok(None);
    }
    let columns = x.columns();
    let axes: Vec<usize> = (0..d).filter(|&j| max(&columns[j]) < 2. * PI && ptp(&columns[j]) > 1.).collect();
    if axes.is_empty() {
        return Ok(None);
    }
    let unit = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let z: Vec<f64> = y.iter().map(|v| v.abs() / unit).collect();
    if min(&z) < 0.01 || max(&z) > 100. {
        return Ok(None);
    }
    let used = interior(x, 5);
    for &axis in &axes {
        for trig in [Fun::Cos, Fun::Sin] {
            let mut a = x.clone();
            for i in 0..n {
                a[(i, axis)] = trig.apply(a[(i, axis)]);
            }
            let (center, scale) = column_moments(&a);
            if scale.contains(&0.) {
                continue;
            }
            for i in 0..n {
                for ((v, c), s) in a.row_mut(i).iter_mut().zip(&center).zip(&scale) {
                    *v = (*v - c) / s;
                }
            }
            let mut bank: Vec<Vec<f64>> = vec![vec![1.; n]];
            let mut keys: Vec<Vec<usize>> = vec![Vec::new()];
            for degree in 1..5 {
                for key in combinations_with_replacement(d, degree) {
                    bank.push((0..n).map(|i| key.iter().fold(1., |acc, &k| acc * a[(i, k)])).collect());
                    keys.push(key);
                }
                if 2 * keys.len() > used.len() / 3 {
                    break;
                }
                let terms = keys.len();
                let v = Mat::from_cols(&bank);
                for power in [-2i128, 2, -1, 1] {
                    let t: Vec<f64> = z
                        .iter()
                        .map(|a| match power {
                            2 => a * a,
                            -2 => a.powf(-2.),
                            1 => *a,
                            _ => 1. / a,
                        })
                        .collect();
                    let design = Mat::from_fn(n, 2 * terms - 1, |i, k| if k < terms { v[(i, k)] } else { t[i] * v[(i, k - terms + 1)] });
                    let w = lstsq(&design.select_rows(&used), &used.iter().map(|&i| t[i]).collect::<Vec<_>>(), Some(1e-12))?.x;
                    let worst =
                        max(&(0..n).map(|i| (dot(v.row(i), &w[..terms]) / (1. - dot(&v.row(i)[1..], &w[terms..])) / t[i] - 1.).abs()).collect::<Vec<_>>());
                    if !(worst < 2e-5) {
                        continue;
                    }
                    let w = lstsq(&design, &t, Some(1e-12))?.x;
                    let mut inputs = symbols.to_vec();
                    inputs[axis] = inputs[axis].apply(trig);
                    let u: Vec<Expr> = inputs.iter().zip(&center).zip(&scale).map(|((s, b), a)| &(s - &Expr::float(*b)) / &Expr::float(*a)).collect();
                    let basis: Vec<Expr> = keys.iter().map(|key| Expr::product(key.iter().map(|&i| u[i].clone()))).collect();
                    let top = Expr::sum(w.iter().zip(&basis).map(|(c, s)| &Expr::float(*c) * s));
                    let bottom = &Expr::one() - &Expr::sum(w[terms..].iter().zip(&basis[1..]).map(|(c, s)| &Expr::float(*c) * s));
                    return Ok(Some(&Expr::float(unit.copysign(y[0])) * &(&top / &bottom).powr(1, power)));
                }
            }
        }
    }
    Ok(None)
}

fn search(x: &Mat, y: &[f64]) -> Result<Vec<Expr>, PhaseError> {
    let (n, d) = x.shape();
    if n != y.len() || n < 96 || !(1..=8).contains(&d) || y.contains(&0.) || ptp(y) == 0. {
        return Ok(Vec::new());
    }
    if let Some(found) = thin(x, y)? {
        return Ok(vec![found]);
    }
    let direction: Vec<f64> = x.row(0).iter().map(|v| sign(*v)).collect();
    if direction.contains(&0.) || x.row_iter().any(|row| row.iter().zip(&direction).any(|(v, s)| sign(*v) != *s)) {
        return Ok(Vec::new());
    }
    let symbols: Vec<Expr> = Expr::inputs(d).iter().zip(&direction).map(|(x, s)| if *s < 0. { -x } else { x.clone() }).collect();
    let mut logs = x.map(|v| v.abs().ln());
    if let Some(found) = mixtures(&logs, y, &symbols)? {
        return Ok(vec![found]);
    }
    let ly: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
    if (min(y) < 0. && 0. < max(y)) || ptp(&ly) > 80. {
        return Ok(Vec::new());
    }
    let (center, _) = column_moments(&logs);
    for i in 0..n {
        logs.row_mut(i).iter_mut().zip(&center).for_each(|(a, c)| *a -= c);
    }
    let level = mean(&ly);
    let z: Vec<f64> = ly.iter().map(|v| v - level).collect();
    let magnitudes = x.map(f64::abs);
    if let Some(found) = section(&magnitudes, y, &logs, &z, &symbols)? {
        return Ok(vec![found]);
    }
    if let Some(found) = spectrum(&magnitudes, y, &logs, &z, &symbols)? {
        return Ok(vec![found]);
    }
    Ok(angular(&magnitudes, y, &symbols)?.into_iter().collect())
}

pub fn propose(x: &Mat, y: &[f64]) -> Result<Vec<Expr>, PhaseError> {
    search(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chebyshev_series_convert_to_powers() {
        assert_eq!(cheb2poly(&[1., 2., 3., 4.]), vec![-2., -10., 6., 16.]);
        assert_eq!(cheb2poly(&[1., 2., 0., 0.]), vec![1., 2.]);
        let v = chebvander(&[0.5], 3);
        assert_eq!(v.row(0), &[1., 0.5, -0.5, -1.]);
    }

    #[test]
    fn frequency_grid_steps_uniformly() {
        let grid = frequencies();
        assert_eq!(grid.len(), 848);
        assert_eq!(grid[1], 2.8);
        assert_eq!(grid[2].to_bits(), (2f64 + 2. * (2.8f64 - 2.)).to_bits());
    }
}
