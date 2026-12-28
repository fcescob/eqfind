use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, max_abs, mean, norm, ptp, qr, std};
use eqfind_core::{Columns, Expr, Mat};

use crate::descent::screen::directions;

fn reject(q: &Mat, v: &mut [f64]) {
    for row in q.row_iter() {
        axpy(-dot(v, row), row, v);
    }
}

fn centered(v: &mut [f64]) -> f64 {
    let center = mean(v);
    v.iter_mut().for_each(|t| *t -= center);
    center
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    axes: Vec<usize>,
    logs: Mat,
    base: Mat,
    q: Mat,
    signal: Vec<f64>,
    size: f64,
}

impl<'a> Panel<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let (n, d) = x.shape();
        if !(2..=8).contains(&d) || n < 64 || n != y.len() || !x.is_finite() {
            return None;
        }
        let axes: Vec<_> = (0..d).filter(|&j| x.col_iter(j).all(|a| a != 0.)).collect();
        let k = axes.len();
        let base = Mat::from_fn(n, 1 + k + d, |i, j| match j {
            0 => 1.,
            _ if j <= k => x[(i, axes[j - 1])].abs().ln(),
            _ => x[(i, j - k - 1)],
        });
        let mut logs = Mat::from_fn(k, n, |j, i| base[(i, j + 1)]);
        for j in 0..k {
            centered(logs.row_mut(j));
        }
        let q = qr(&base).0.t();
        let mut signal = y.to_vec();
        reject(&q, &mut signal);
        let size = norm(&signal);
        if !(size > 1e-12 * norm(y) && size < 0.92 * std(y) * (n as f64).sqrt()) {
            return None;
        }
        Some(Self { x, y, axes, logs, base, q, signal, size })
    }

    fn log(&self, j: usize) -> Expr {
        Expr::sym(self.axes[j]).abs().log()
    }

    fn accepted(&self, expr: Expr) -> Option<Expr> {
        let values = predict(&expr, &Columns::new(self.x))?;
        (fvu(&values, self.y)? <= 1e-22 && values.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-11 * (1. + t.abs()))).then_some(expr)
    }

    fn carrier(&self) -> Option<(Vec<f64>, Expr)> {
        let mut threshold = 0.6 * self.size / std(self.y);
        let mut z = vec![0.; self.y.len()];
        let mut best = None;
        for &j in &self.axes {
            for exponent in [1, -1] {
                for (i, u) in z.iter_mut().enumerate() {
                    *u = self.y[i] / self.x[(i, j)].powi(exponent);
                }
                let spread = std(&z);
                reject(&self.q, &mut z);
                let loss = norm(&z) / spread;
                if loss < threshold {
                    threshold = loss;
                    best = Some((j, exponent));
                }
            }
        }
        let (j, exponent) = best?;
        for (i, u) in z.iter_mut().enumerate() {
            *u = self.y[i] / self.x[(i, j)].powi(exponent);
        }
        Some((z, Expr::sym(j).powi(exponent.into())))
    }

    fn curvature(&self) -> Option<Mat> {
        let k = self.axes.len();
        let p = self.base.cols();
        let mut design = Mat::zeros(self.y.len(), p + k * (k + 1) / 2);
        for i in 0..self.y.len() {
            let row = design.row_mut(i);
            row[..p].copy_from_slice(self.base.row(i));
            let mut r = p;
            for j in 0..k {
                for l in 0..=j {
                    row[r] = self.logs[(j, i)] * self.logs[(l, i)];
                    r += 1;
                }
            }
        }
        let fit = lstsq_gelsy(&design, &self.signal, Some(1e-11)).ok()?;
        let m = Mat::from_fn(k, k, |i, j| {
            let (h, l) = (i.max(j), i.min(j));
            fit.x[p + h * (h + 1) / 2 + l] * if h == l { 1. } else { 0.5 }
        });
        Some(m)
    }
}

#[derive(Clone, Copy)]
struct Pair {
    a: usize,
    b: usize,
    scale: f64,
    extra: Option<(usize, f64)>,
}

impl Pair {
    fn value(self, values: &Mat, i: usize) -> f64 {
        values[(self.a, i)] + self.scale * values[(self.b, i)] + self.extra.map_or(0., |(j, s)| s * values[(j, i)])
    }
}

struct Bank {
    atoms: Vec<Expr>,
    values: Mat,
    poly: usize,
    pairs: Vec<Pair>,
    features: Mat,
}

impl Bank {
    fn new(x: &Mat) -> Self {
        let cols = Columns::new(x);
        let axes = Expr::inputs(x.cols());
        let mut atoms = vec![Expr::one()];
        atoms.extend(axes.iter().cloned());
        let mut squares = Vec::new();
        for (i, u) in axes.iter().enumerate() {
            for v in &axes[..=i] {
                atoms.push(u * v);
            }
            squares.push(atoms.len() - 1);
        }
        let poly = atoms.len();
        for axis in &axes {
            atoms.push(axis.sin());
        }
        let sines = atoms.len();
        for axis in &axes {
            atoms.push(axis.cos());
        }
        let waves = atoms.len();
        for (i, axis) in axes.iter().enumerate() {
            if !cols.col(i).contains(&0.) {
                atoms.push(axis.abs().log());
            }
            if cols.col(i).iter().all(|&x| x >= 0.) {
                atoms.push(axis.sqrt());
            }
        }
        let simple = atoms.len();
        for u in &axes {
            for v in &axes {
                atoms.push(u * &v.sin());
            }
        }
        let mut values = Mat::zeros(atoms.len(), x.rows());
        for (i, atom) in atoms.iter().enumerate() {
            values.row_mut(i).copy_from_slice(&cols.eval(atom));
        }
        let mut pairs = Vec::new();
        let d = x.cols();
        let positive = x.as_slice().iter().all(|v| *v > 0.);
        let mut data = Vec::with_capacity((2 * simple + d * d) * (d + 1) * x.rows());
        let mut push = |a, b, scale: f64| {
            let start = data.len();
            data.extend(values.row(a).iter().zip(values.row(b)).map(|(u, v)| (u + scale * v).abs().ln()));
            if data[start..].iter().all(|v| v.is_finite()) {
                pairs.push(Pair { a, b, scale, extra: None });
            } else {
                data.truncate(start);
            }
        };
        for b in 1..atoms.len() {
            for a in 0..b.min(1 + d) {
                push(a, b, 1.);
                if b < simple {
                    push(a, b, -1.);
                }
            }
            if b < poly {
                for &a in &squares {
                    if a < b {
                        push(a, b, 1.);
                    }
                }
            } else if b < sines {
                for a in d + 1..poly {
                    push(a, b, 1.);
                }
            }
            if (poly..waves).contains(&b) {
                push(b, 0, 0.);
            }
            if b >= simple {
                let carrier = (b - simple) / d;
                let mut a = d + 1;
                for i in 0..d {
                    for j in 0..=i {
                        if i != carrier && j != carrier && (!positive || values.row(a).iter().zip(values.row(b)).all(|(u, v)| u + v > 0.)) {
                            push(a, b, 1.);
                        }
                        a += 1;
                    }
                }
            }
        }
        let features = Mat::from_vec(pairs.len(), x.rows(), data);
        Self { atoms, values, poly, pairs, features }
    }

    fn expr(&self, pair: Pair, number: fn(f64) -> Expr) -> Expr {
        let mut sum = &self.atoms[pair.a] + number(pair.scale) * &self.atoms[pair.b];
        if let Some((j, s)) = pair.extra {
            sum = sum + number(s) * &self.atoms[j];
        }
        sum.abs().log()
    }
}

#[derive(Clone)]
struct Shape {
    slopes: [f64; 8],
    log: Option<Pair>,
    weight: f64,
}

impl Shape {
    fn along(&self, step: &[f64], fraction: f64, k: usize) -> Self {
        let mut next = self.clone();
        axpy(fraction, &step[..k], &mut next.slopes[..k]);
        if let Some(pair) = &mut next.log {
            next.weight += fraction * step[k];
            pair.scale += fraction * step[k + 1];
            if let Some((_, s)) = &mut pair.extra {
                *s += fraction * step[k + 2];
            }
        }
        next
    }
}

struct Profile {
    shape: Shape,
    v: Vec<f64>,
    wave: Vec<f64>,
    gain: f64,
    residual: Vec<f64>,
    loss: f64,
}

struct Search<'a> {
    panel: &'a Panel<'a>,
    bank: &'a Bank,
}

impl Search<'_> {
    fn profile(&self, shape: Shape) -> Option<Profile> {
        let p = self.panel;
        let mut v = vec![1.; p.y.len()];
        for (j, z) in p.logs.row_iter().enumerate() {
            axpy(shape.slopes[j], z, &mut v);
        }
        let mut wave = vec![0.; p.y.len()];
        if let Some(pair) = shape.log {
            let values = &self.bank.values;
            for (i, u) in wave.iter_mut().enumerate() {
                *u = pair.value(values, i).abs().ln();
            }
            centered(&mut wave);
            axpy(shape.weight, &wave, &mut v);
        }
        for (w, &u) in wave.iter_mut().zip(&v) {
            if !(u > 0.) {
                return None;
            }
            *w = u.ln();
        }
        reject(&p.q, &mut wave);
        let gain = dot(&p.signal, &wave) / dot(&wave, &wave);
        if !gain.is_finite() || gain == 0. {
            return None;
        }
        let mut residual = p.signal.clone();
        axpy(-gain, &wave, &mut residual);
        let loss = norm(&residual) / p.size;
        Some(Profile { shape, v, wave, gain, residual, loss })
    }

    fn jacobian(&self, fit: &Profile) -> Mat {
        let p = self.panel;
        let k = p.axes.len();
        let extra = fit.shape.log.map_or(0, |arg| 2 + usize::from(arg.extra.is_some()));
        let mut jac = Mat::zeros(k + extra, p.y.len());
        for j in 0..k {
            jac.row_mut(j).copy_from_slice(p.logs.row(j));
        }
        if let Some(pair) = fit.shape.log {
            for i in 0..p.y.len() {
                let b = self.bank.values[(pair.b, i)];
                let w = pair.value(&self.bank.values, i);
                jac[(k, i)] = w.abs().ln();
                jac[(k + 1, i)] = fit.shape.weight * b / w;
                if let Some((j, _)) = pair.extra {
                    jac[(k + 2, i)] = fit.shape.weight * self.bank.values[(j, i)] / w;
                }
            }
            for j in k..k + extra {
                centered(jac.row_mut(j));
            }
        }
        let power = dot(&fit.wave, &fit.wave);
        for j in 0..jac.rows() {
            let col = jac.row_mut(j);
            for (u, &v) in col.iter_mut().zip(&fit.v) {
                *u /= v;
            }
            reject(&p.q, col);
            axpy(-dot(col, &fit.wave) / power, &fit.wave, col);
        }
        jac.t()
    }

    fn refine(&self, mut fit: Profile) -> Profile {
        for i in 0..22 {
            if fit.loss < 1e-13 || (i >= 5 && fit.loss > 0.28) || (i >= 10 && fit.loss > 0.01) {
                break;
            }
            let jac = self.jacobian(&fit);
            let Ok(delta) = lstsq_gelsy(&jac, &fit.residual, Some(1e-11)) else { break };
            let mut step = 1. / fit.gain;
            let mut improved = false;
            for _ in 0..8 {
                let trial = fit.shape.along(&delta.x, step, self.panel.axes.len());
                if let Some(next) = self.profile(trial)
                    && next.loss < fit.loss * 0.99999
                {
                    fit = next;
                    improved = true;
                    break;
                }
                step *= 0.5;
            }
            if !improved {
                break;
            }
        }
        fit
    }

    fn decode(&self, fit: &Profile) -> Option<Expr> {
        let p = self.panel;
        if fit.loss > 1e-9 {
            return None;
        }
        let h = p.base.cols();
        let design = Mat::from_fn(p.y.len(), h + 1, |i, j| if j == h { fit.v[i].ln() } else { p.base[(i, j)] });
        let model = lstsq_gelsy(&design, p.y, Some(1e-12)).ok()?;
        let k = p.axes.len();
        let mut offset = 1.;
        for j in 0..k {
            offset -= fit.shape.slopes[j] * (p.base[(0, j + 1)] - p.logs[(j, 0)]);
        }
        if let Some(pair) = fit.shape.log {
            let v = &self.bank.values;
            let shift: f64 = (0..p.y.len()).map(|i| pair.value(v, i).abs().ln()).sum();
            offset -= fit.shape.weight * shift / p.y.len() as f64;
        }
        let scale = fit.shape.log.map_or_else(|| max_abs(&fit.shape.slopes), |_| fit.shape.weight.abs());
        if !(scale > 0.) {
            return None;
        }
        let floor = 1e-12 * max_abs(&model.x);
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let mut inner = number(offset / scale);
            for (j, &slope) in fit.shape.slopes[..k].iter().enumerate() {
                let a = slope / scale;
                if a.abs() > 1e-12 {
                    inner = inner + number(a) * p.log(j);
                }
            }
            if let Some(pair) = fit.shape.log {
                inner = inner + number(fit.shape.weight / scale) * self.bank.expr(pair, number);
            }
            let mut expr = number(model.x[h]) * inner.log();
            for j in 0..h {
                let c = if j == 0 { model.x[j] + model.x[h] * scale.ln() } else { model.x[j] };
                if c.abs() < floor {
                    continue;
                }
                let term = if j == 0 {
                    Expr::one()
                } else if j <= k {
                    p.log(j - 1)
                } else {
                    Expr::sym(j - k - 1)
                };
                expr = expr + number(c) * term;
            }
            if let Some(law) = p.accepted(expr) {
                return Some(law);
            }
        }
        None
    }

    fn extend(&self, fit: &Profile, out: &mut Vec<(f64, Shape)>) {
        let p = self.panel;
        let jac = self.jacobian(fit);
        let h = p.base.cols();
        let design = Mat::from_fn(p.y.len(), h + 1 + jac.cols(), |i, j| {
            if j < h {
                p.base[(i, j)]
            } else if j == h {
                fit.wave[i]
            } else {
                jac[(i, j - h - 1)]
            }
        });
        let q = qr(&design).0.t();
        let mut signal = fit.residual.clone();
        reject(&q, &mut signal);
        let size = norm(&signal);
        let mut scores = Vec::new();
        let mut w = fit.v.clone();
        let choices = if let Some(arg) = fit.shape.log {
            for (i, u) in w.iter_mut().enumerate() {
                *u *= arg.value(&self.bank.values, i);
            }
            &self.bank.values
        } else {
            &self.bank.features
        };
        let mut v = vec![0.; p.y.len()];
        for (j, f) in choices.row_iter().enumerate() {
            if fit.shape.log.is_some_and(|a| a.a == j || a.b == j) {
                continue;
            }
            for i in 0..v.len() {
                v[i] = f[i] / w[i];
            }
            reject(&q, &mut v);
            let norm2 = dot(&v, &v);
            let coef = dot(&signal, &v) / norm2;
            let score = coef.abs() * norm2.sqrt() / size;
            if score > 0.34 {
                scores.push((score, j));
            }
        }
        scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (score, j) in scores.into_iter().take(4) {
            let mut shape = fit.shape.clone();
            if let Some(arg) = &mut shape.log {
                if score < 0.5 {
                    break;
                }
                arg.extra = Some((j, 0.));
            } else {
                shape.log = Some(self.bank.pairs[j]);
                shape.weight = 0.;
            }
            out.push((score, shape));
        }
    }

    fn nested(&self) -> Option<Expr> {
        let p = self.panel;
        let k = p.axes.len();
        let empty = Shape { slopes: [0.; 8], log: None, weight: 0. };
        let mut best = None;
        if k > 0 {
            let m = p.curvature()?;
            let dir = m.row_iter().max_by(|u, v| dot(u, u).total_cmp(&dot(v, v)))?;
            let proj = p.logs.tmatvec(dir);
            for sign in [1., -1.] {
                let mut shape = empty.clone();
                let edge = proj.iter().map(|t| -sign * t).fold(0., f64::max);
                axpy(0.65 * sign / edge, dir, &mut shape.slopes[..k]);
                if let Some(seed) = self.profile(shape) {
                    let fit = self.refine(seed);
                    if let Some(law) = self.decode(&fit) {
                        return Some(law);
                    }
                    if best.as_ref().is_none_or(|b: &Profile| b.loss > fit.loss) {
                        best = Some(fit);
                    }
                }
            }
        }

        let mut v = vec![0.; p.y.len()];
        let mut nominate = |pair: Pair, u: &mut [f64], out: &mut Vec<(f64, Shape)>| {
            centered(u);
            let mut extent = [0_f64; 2];
            for (&z, w) in u.iter().zip(&mut v) {
                extent[0] = extent[0].max(-z);
                extent[1] = extent[1].max(z);
                *w = z * z;
            }
            let mut uu = dot(u, u);
            let mut uv = dot(u, &v);
            let mut vv = dot(&v, &v);
            for q in p.q.row_iter() {
                let (s, t) = (dot(u, q), dot(&v, q));
                uu -= s * s;
                uv -= s * t;
                vv -= t * t;
            }
            if !(uu > 0. && vv * uu > uv * uv) {
                return;
            }
            let corr = uv / uu;
            let a = dot(u, &p.signal) / uu;
            let b = (dot(&v, &p.signal) - uv * a) / (vv - corr * uv);
            let score = (a * a * uu + b * b * (vv - corr * uv)).sqrt() / p.size;
            if score > 0.38 {
                let ratio = -2. * b / (a - b * corr);
                for (i, &sign) in [1., -1.].iter().enumerate() {
                    let r = if ratio * sign > 0. { (ratio.abs() * extent[i]).clamp(0.15, 0.82) } else { 0.5 };
                    let shape = Shape { log: Some(pair), weight: sign * r / extent[i], ..empty };
                    out.push((score, shape));
                }
            }
        };
        let mut ranked = Vec::new();
        let mut u = vec![0.; p.y.len()];
        for (&pair, f) in self.bank.pairs.iter().zip(self.bank.features.row_iter()) {
            u.copy_from_slice(f);
            nominate(pair, &mut u, &mut ranked);
        }
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        ranked.truncate(8);
        let starts: Vec<_> = ranked.iter().filter(|(s, shape)| *s > 0.5 && shape.weight > 0.).filter_map(|(_, shape)| shape.log).collect();
        if let Some(fit) = best.filter(|b| b.loss < 0.85) {
            self.extend(&fit, &mut ranked);
        }
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut promising = Vec::new();
        for (_, shape) in ranked {
            if let Some(seed) = self.profile(shape) {
                let fit = self.refine(seed);
                if let Some(law) = self.decode(&fit) {
                    return Some(law);
                }
                if fit.loss < 0.62 {
                    promising.push(fit);
                }
            }
        }
        promising.sort_unstable_by(|a, b| a.loss.total_cmp(&b.loss));
        let mut children = Vec::new();
        for fit in promising.iter().take(4) {
            self.extend(fit, &mut children);
        }
        for mut pair in starts {
            let values = &self.bank.values;
            let scale = norm(values.row(pair.a));
            if pair.scale != 0. {
                pair.scale = pair.scale.signum() * scale / norm(values.row(pair.b));
            }
            for j in 0..self.bank.poly {
                if j == pair.a || j == pair.b {
                    continue;
                }
                pair.extra = Some((j, scale / norm(values.row(j))));
                for (i, u) in u.iter_mut().enumerate() {
                    *u = pair.value(values, i).abs().ln();
                }
                nominate(pair, &mut u, &mut children);
            }
        }
        children.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        children.truncate(6);
        for (_, shape) in children {
            if let Some(seed) = self.profile(shape)
                && let Some(law) = self.decode(&self.refine(seed))
            {
                return Some(law);
            }
        }
        None
    }
}

const CHECKS: usize = 8;
const BINS: usize = 4096;

struct Inverse {
    shift: Option<(usize, i64)>,
    sign: i64,
    factor: usize,
}

fn direction(v: &[f64]) -> Option<(usize, [f64; CHECKS])> {
    let mut pivot = 0;
    for j in 1..CHECKS {
        if v[j].abs() > v[pivot].abs() {
            pivot = j;
        }
    }
    if v[pivot] == 0. || !v[pivot].is_finite() {
        return None;
    }
    let line = std::array::from_fn(|j| v[j] / v[pivot]);
    let key = line[usize::from(pivot == 0)];
    let bin = ((key + 1.) * (BINS as f64 / 2.)) as usize;
    Some((bin.min(BINS - 1), line))
}

impl Search<'_> {
    fn read_inverse(&self, map: &Inverse, carriers: &[Expr], values: &Mat, n: usize, f: Option<usize>, z: &[f64]) -> Option<Expr> {
        let p = self.panel;
        let b = self.bank;
        let k = p.axes.len();
        let h = b.poly + usize::from(n > p.x.cols());
        let width = h + k + usize::from(f.is_some());
        let mut design = Mat::from_fn(p.y.len(), width, |i, j| {
            if j < b.poly {
                b.values[(j, i)]
            } else if j < h {
                values[(n, i)]
            } else if j < h + k {
                values[(n, i)] * p.base[(i, 1 + j - h)]
            } else {
                values[(n, i)] * b.features[(f.unwrap(), i)]
            }
        });
        let scales = design.col_norms();
        for row in design.as_mut_slice().chunks_exact_mut(width) {
            for (a, b) in row.iter_mut().zip(&scales) {
                *a /= b;
            }
        }
        if !design.is_finite() {
            return None;
        }
        let fit = lstsq_gelsy(&design, z, Some(1e-11)).ok()?;
        let floor = 1e-9 * max_abs(&fit.x);
        let ids: Vec<_> = (0..fit.x.len()).filter(|&j| fit.x[j].abs() > floor).collect();
        if !ids.iter().any(|&j| j >= h) || ids.len() > 16 {
            return None;
        }
        let fit = lstsq_gelsy(&design.select_cols(&ids), z, Some(1e-12)).ok()?;
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let mut inner = Expr::zero();
            let mut logs = Expr::zero();
            for (&j, &coef) in ids.iter().zip(&fit.x) {
                let c = number(coef / scales[j]);
                if j < b.poly {
                    inner = inner + c * &b.atoms[j];
                } else {
                    let term = if j < h {
                        Expr::one()
                    } else if j < h + k {
                        p.log(j - h)
                    } else {
                        b.expr(b.pairs[f?], number)
                    };
                    logs = logs + c * term;
                }
            }
            let shift = map.shift.map_or_else(Expr::zero, |(j, s)| s * &Expr::sym(j));
            let argument = &carriers[map.factor] * (inner + &carriers[n] * logs);
            let law = shift + map.sign * &argument.log();
            if let Some(expr) = p.accepted(law) {
                return Some(expr);
            }
        }
        None
    }

    fn inverse(&self) -> Option<Expr> {
        let p = self.panel;
        let b = self.bank;
        if ptp(p.y) > 80. || max_abs(p.y) > 300. {
            return None;
        }
        let (rows, d) = p.x.shape();
        let cols = Columns::new(p.x);
        let mut carriers = b.atoms[..=d].to_vec();
        for &j in &p.axes {
            carriers.push(Expr::sym(j).powi(-1));
        }
        let inner = carriers.len();
        carriers.extend(b.atoms[d + 1..b.poly].iter().cloned());
        for (i, u) in b.atoms[1..=d].iter().enumerate() {
            for &j in &p.axes {
                if i != j {
                    carriers.push(u / &Expr::sym(j));
                }
                if j <= i && !cols.col(i).contains(&0.) {
                    carriers.push((u * &Expr::sym(j)).powi(-1));
                }
            }
        }
        let mut values = Mat::zeros(carriers.len(), rows);
        for (i, m) in carriers.iter().enumerate() {
            values.row_mut(i).copy_from_slice(&cols.eval(m));
        }
        let mut maps = Vec::new();
        let mut data = Vec::with_capacity(2 * (2 * d + 1) * carriers.len() * rows);
        let mut z = vec![0.; rows];
        let shifts = std::iter::once(None).chain((0..d).flat_map(|j| [Some((j, 1)), Some((j, -1))]));
        for shift in shifts {
            for sign in [1, -1] {
                for (i, v) in z.iter_mut().enumerate() {
                    let t = shift.map_or(0., |(j, s)| s as f64 * p.x[(i, j)]);
                    *v = (sign as f64 * (p.y[i] - t)).exp();
                }
                if !(max_abs(&z) < 1e140) {
                    continue;
                }
                for (factor, m) in values.row_iter().enumerate() {
                    if m.contains(&0.) {
                        continue;
                    }
                    data.extend(z.iter().zip(m).map(|(a, b)| a / b));
                    maps.push(Inverse { shift, sign, factor });
                }
            }
        }
        let targets = Mat::from_vec(maps.len(), rows, data);
        let k = p.axes.len();
        let group = rows.checked_sub(b.poly + CHECKS)? / (k + 1);
        if group == 0 {
            return None;
        }
        let mut budget = 2 * inner;
        let mut starts = vec![usize::MAX; BINS];
        let mut links = Vec::new();
        for lo in (0..inner).step_by(group) {
            let hi = inner.min(lo + group);
            let mut basis = Mat::zeros(rows, b.poly + k * (hi - lo) + hi.saturating_sub(lo.max(d + 1)));
            for i in 0..rows {
                let row = basis.row_mut(i);
                for (j, v) in row[..b.poly].iter_mut().enumerate() {
                    *v = b.values[(j, i)];
                }
                let mut h = b.poly;
                for n in lo..hi {
                    let carrier = values[(n, i)];
                    if n > d {
                        row[h] = carrier;
                        h += 1;
                    }
                    for j in 0..k {
                        row[h] = carrier * p.base[(i, 1 + j)];
                        h += 1;
                    }
                }
            }
            let tests = directions(&basis, basis.cols()..basis.cols() + CHECKS).t();
            let weighted = Mat::from_fn(rows, (hi - lo) * CHECKS, |i, j| tests[(i, j % CHECKS)] * values[(lo + j / CHECKS, i)]);
            let candidates = b.features.matmul(&weighted);
            starts.fill(usize::MAX);
            links.clear();
            for (f, row) in candidates.row_iter().enumerate() {
                for (a, v) in row.as_chunks::<CHECKS>().0.iter().enumerate() {
                    let Some((key, line)) = direction(v) else { continue };
                    links.push((starts[key], line, lo + a, f));
                    starts[key] = links.len() - 1;
                }
            }
            let signatures = targets.matmul(&tests);
            for (m, v) in signatures.row_iter().enumerate() {
                if dot(v, v) < 1e-20 * dot(targets.row(m), targets.row(m)) {
                    for n in lo..hi {
                        if let Some(law) = self.read_inverse(&maps[m], &carriers, &values, n, None, targets.row(m)) {
                            return Some(law);
                        }
                        budget -= 1;
                        if budget == 0 {
                            return None;
                        }
                    }
                    continue;
                }
                let Some((key, line)) = direction(v) else { continue };
                for &head in &starts[key.saturating_sub(1)..=(key + 1).min(BINS - 1)] {
                    let mut link = head;
                    while link != usize::MAX {
                        let (next, u, n, f) = &links[link];
                        if u.iter().zip(line).all(|(a, b)| (a - b).abs() < 2e-6) {
                            if let Some(law) = self.read_inverse(&maps[m], &carriers, &values, *n, Some(*f), targets.row(m)) {
                                return Some(law);
                            }
                            budget -= 1;
                            if budget == 0 {
                                return None;
                            }
                        }
                        link = *next;
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let panel = Panel::new(x, y)?;
    let bank = Bank::new(x);
    let search = Search { panel: &panel, bank: &bank };
    if let Some(law) = search.nested().or_else(|| search.inverse()) {
        return Some(law);
    }
    let (z, carrier) = panel.carrier()?;
    let divided = Panel::new(x, &z)?;
    let law = (Search { panel: &divided, bank: &bank }).nested()?;
    panel.accepted(carrier * law)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64) -> Mat {
        Mat::from_vec(112, 5, Generator::new(seed).uniform_vec(1.2, 4.7, 560))
    }

    fn extrapolate(formulas: &[&str]) {
        let x = panel(7132);
        let training = Columns::new(&x);
        let test = Columns::new(&panel(8371));
        for &text in formulas {
            let truth = parse(text).unwrap();
            let y = training.eval(&truth);
            let law = propose(&x, &y).unwrap_or_else(|| panic!("no reconstruction of {text}"));
            assert!(fvu(&test.eval(&law), &test.eval(&truth)).unwrap() < 1e-18, "{law}");
        }
    }

    #[test]
    fn free_gains_powers_and_shared_arguments() {
        extrapolate(&[
            "0.872*x4+1.77361*log(x1*x3*log(3.89*x1*x4/x2**0.5)/x0)",
            "-2.319113*log(x0*x1/(x2*log(4.127*(x2+x3)*x0/x4)))",
            "1.62871*log(x3*x0**2*log(2.83*(x2+0.7912*x1**2)))",
            "1.62871*log(x0*x3**2*log(2.83*(x1+0.7912*x2**2)))",
            "x0-1.438914*log(x4/x0*log(5.2*(x1+sin(x3))))",
            "0.531*x3*log(x1/x2*log(1.27*x1*x4*x0))",
        ]);
    }

    #[test]
    fn products_inside_a_polynomial_bypass() {
        extrapolate(&[
            "x2+log((x3/x2)*(0.39*x3+x4*x0+1.327*x1*log((x3+sin(x2))*x1/x4)))",
            "x1+log(x2*(2.5+x0*x4+0.63*log((x3+x0*x1)*x3/x2)/x4))",
            "x2+log((x3/x2)*(0.39*x3+x4*x0+1.327*x1*log((x3+sin(x2)/x0)*x1)))",
        ]);
    }

    #[test]
    fn a_single_wrong_sign_rejects_the_tower() {
        let draw = |seed| Mat::from_vec(112, 5, Generator::new(seed).uniform_vec(1.4, 3.35, 560));
        let x = draw(7132);
        let test = Columns::new(&draw(8371));
        let truth = parse("x2+log((x3/x2)*(0.39*x3+x4*x0+1.327*x1*log((x3+sin(x2)*x1/x4)*x1)))").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap();
        assert!(fvu(&test.eval(&law), &test.eval(&truth)).unwrap() < 1e-18, "{law}");
        y[105] = -y[105];
        assert!(propose(&x, &y).is_none());
    }
}
