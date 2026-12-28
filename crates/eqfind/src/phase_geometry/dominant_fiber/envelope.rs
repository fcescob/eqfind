use super::super::trial::{Effort, Stop};
use super::residue::{axial, axis, factors, value};
use super::{Expr, Mat, Span, dot, max_abs, median, norm, remove, solve};

#[derive(Clone)]
struct Root {
    j: usize,
    center: f64,
    power: i32,
    warp: Vec<(u64, f64)>,
}

impl Root {
    fn at(&self, row: &[f64]) -> f64 {
        let u = (row[self.j] - self.center).powi(self.power);
        self.warp.iter().fold(u, |s, &(m, a)| s + a * value(m, row))
    }
}

fn scale(x: &Mat, j: usize) -> (f64, f64) {
    let mu = x.col_iter(j).sum::<f64>() / x.rows() as f64;
    let sd = (x.col_iter(j).map(|u| (u - mu).powi(2)).sum::<f64>() / x.rows() as f64).sqrt();
    (mu, sd)
}

fn roots(x: &Mat, y: &[f64]) -> Option<Vec<Root>> {
    let floor = max_abs(y) * 1e-14;
    let mut r: Vec<_> = y.iter().map(|u| u.abs().max(floor).ln()).collect();
    let mut out: Vec<Root> = Vec::new();
    let n = y.len() as f64;
    for _ in 0..3 {
        let mu = r.iter().sum::<f64>() / n;
        for v in &mut r {
            *v -= mu;
        }
        let length = norm(&r);
        let mut best = 0.4 * length;
        let mut pick = None;
        for j in 0..x.cols() {
            if out.iter().any(|z| z.j == j) {
                continue;
            }
            let (m, s) = scale(x, j);
            if !s.is_normal() {
                continue;
            }
            let width = (0.05 * s).powi(2);
            let cusp = |k: i32| {
                let c = m + s * (k as f64 / 16.);
                let (mut sum, mut sq, mut cross) = (0., 0., 0.);
                for (u, &t) in x.col_iter(j).zip(&r) {
                    let v = 0.5 * ((u - c).powi(2) + width).ln();
                    sum += v;
                    sq += v * v;
                    cross += v * t;
                }
                let len = sq - sum * sum / n;
                (cross / len.sqrt(), cross / len, c)
            };
            if !(-32..=32).step_by(8).any(|k| cusp(k).0 > 0.25 * length) {
                continue;
            }
            for k in -32..=32 {
                let (score, slope, c) = cusp(k);
                let p = slope.round() as i32;
                if score > best && (1..=4).contains(&p) {
                    best = score;
                    pick = Some((Root { j, center: c, power: p, warp: Vec::new() }, width));
                }
            }
        }
        let Some((z, w)) = pick else { break };
        for (u, t) in x.col_iter(z.j).zip(&mut r) {
            *t -= 0.5 * z.power as f64 * ((u - z.center).powi(2) + w).ln();
        }
        out.push(z);
    }
    (out.len() >= 2).then_some(out)
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Trend,
    Gain,
    Base,
    Fold,
    Sin,
    Cos,
    Pole,
}

#[derive(Clone, Copy)]
struct Coef {
    part: Part,
    mon: u64,
    a: f64,
}

#[derive(Clone, Copy)]
enum Profile {
    Wave(usize),
    Hinge(usize),
    Smooth,
}

#[derive(Clone)]
pub(super) struct Product {
    roots: Vec<Root>,
    coefs: Vec<Coef>,
    profile: Profile,
    shift: f64,
    pole: Option<(usize, f64)>,
}

impl Product {
    fn add(&mut self, part: Part, mon: u64) {
        self.coefs.push(Coef { part, mon, a: 0. });
    }

    fn width(&self) -> usize {
        self.coefs.len()
            + self.roots.iter().map(|z| z.warp.len() + 1).sum::<usize>()
            + usize::from(!matches!(self.profile, Profile::Smooth))
            + usize::from(self.pole.is_some())
    }

    fn row(&self, row: &[f64], target: f64, grad: &mut [f64]) -> f64 {
        let mut sums = [0.; 7];
        for (a, g) in self.coefs.iter().zip(grad.iter_mut()) {
            *g = value(a.mon, row);
            sums[a.part as usize] += a.a * *g;
        }
        let [trend, gain, base, fold, sin, cos, pole] = sums;
        let (s, c, h, d) = match self.profile {
            Profile::Wave(j) => {
                let (s, c) = (self.shift * row[j]).sin_cos();
                (s, c, 0., row[j] * (sin * c - cos * s))
            }
            Profile::Hinge(j) => {
                let u = row[j] - self.shift;
                (0., 0., u.abs(), -u.signum() * fold)
            }
            Profile::Smooth => (0., 0., 0., 0.),
        };
        let inv = self.pole.map_or(0., |(j, t)| (row[j] - t).recip());
        let inner = !matches!(self.profile, Profile::Wave(_));
        let f = base + sin * s + cos * c + fold * h + if inner { pole * inv } else { 0. };
        let mut roots = [1.; 3];
        for (z, v) in self.roots.iter().zip(&mut roots) {
            *v = z.at(row);
        }
        let p = roots.iter().product::<f64>();
        let g = p * (1. + gain);
        let dp = if inner { g * inv } else { inv };
        let partial = [1., p * f, g, g * h, g * s, g * c, dp];
        for (t, a) in self.coefs.iter().zip(grad.iter_mut()) {
            *a *= partial[t.part as usize];
        }
        let mut k = self.coefs.len();
        for (l, z) in self.roots.iter().enumerate() {
            let other = roots[(l + 1) % 3] * roots[(l + 2) % 3] * (1. + gain) * f;
            grad[k] = -(z.power as f64) * (row[z.j] - z.center).powi(z.power - 1) * other;
            k += 1;
            for &(m, _) in &z.warp {
                grad[k] = other * value(m, row);
                k += 1;
            }
        }
        if !matches!(self.profile, Profile::Smooth) {
            grad[k] = d * g;
            k += 1;
        }
        if self.pole.is_some() {
            grad[k] = dp * pole * inv;
        }
        (target - trend) - g * f - if inner { 0. } else { pole * inv }
    }

    fn step(&mut self, delta: &[f64]) {
        for (a, d) in self.coefs.iter_mut().zip(delta) {
            a.a += d;
        }
        let mut k = self.coefs.len();
        for z in &mut self.roots {
            z.center += delta[k];
            k += 1;
            for (_, a) in &mut z.warp {
                *a += delta[k];
                k += 1;
            }
        }
        if !matches!(self.profile, Profile::Smooth) {
            self.shift += delta[k];
            k += 1;
        }
        if let Some((_, t)) = &mut self.pole {
            *t += delta[k];
        }
    }

    fn fit(&mut self, x: &Mat, y: &[f64], start: bool) -> Option<(Vec<f64>, Mat)> {
        self.iterate(x, y, start, Effort::Full).ok()
    }

    fn misses(&self, x: &Mat, y: &[f64], bound: f64) -> bool {
        match self.clone().iterate(x, y, true, Effort::Trial) {
            Ok((r, _)) => norm(&r) > 1.01 * bound,
            Err(stop) => stop == Stop::Reject,
        }
    }

    fn iterate(&mut self, x: &Mat, y: &[f64], start: bool, effort: Effort) -> Result<(Vec<f64>, Mat), Stop> {
        let mut a = Mat::zeros(y.len(), self.width());
        let mut r = vec![0.; y.len()];
        let mut last = f64::INFINITY;
        for iter in 0..14 {
            for (i, e) in r.iter_mut().enumerate() {
                *e = self.row(x.row(i), y[i], a.row_mut(i));
            }
            let size = norm(&r);
            if !size.is_finite() {
                return Err(Stop::Reject);
            }
            if iter == 13 || (iter >= 3 && size >= last * 0.999999) {
                return Ok((r, a));
            }
            last = size;
            if start && iter == 0 {
                let indices: Vec<_> = self.coefs.iter().enumerate().filter(|(_, t)| t.part != Part::Gain).map(|(i, _)| i).collect();
                let dc = effort.solve(&mut a.select_cols(&indices), &r)?;
                for (k, v) in indices.into_iter().zip(dc) {
                    self.coefs[k].a += v;
                }
            } else {
                self.step(&effort.solve(&mut a, &r)?);
            }
        }
        Err(Stop::Reject)
    }

    fn prune(&mut self, a: &Mat, floor: f64) {
        let size = a.col_norms();
        let mut k = 0;
        self.coefs.retain(|t| {
            let keep = t.a.abs() * size[k] > floor;
            k += 1;
            keep
        });
    }

    pub(super) fn emit(&self, number: fn(f64) -> Expr) -> Expr {
        let mut sums: [Expr; 7] = std::array::from_fn(|_| Expr::float(0.));
        for t in &self.coefs {
            let s = &mut sums[t.part as usize];
            *s = s.clone() + factors(t.mon).fold(number(t.a), |v, j| v * Expr::sym(j));
        }
        let [trend, gain, base, fold, sin, cos, pole] = sums;
        let pole = self.pole.map(|(j, t)| pole / (Expr::sym(j) - number(t))).unwrap_or_else(|| Expr::float(0.));
        let g = self.roots.iter().fold(Expr::one() + gain, |g, z| {
            let shifted = (Expr::sym(z.j) - number(z.center)).powi(i64::from(z.power));
            g * z.warp.iter().fold(shifted, |v, &(m, a)| v + factors(m).fold(number(a), |w, j| w * Expr::sym(j)))
        });
        match self.profile {
            Profile::Wave(j) => {
                let angle = number(self.shift) * Expr::sym(j);
                trend + pole + g * (base + sin * angle.clone().sin() + cos * angle.cos())
            }
            Profile::Hinge(j) => trend + g * (base + fold * (Expr::sym(j) - number(self.shift)).abs() + pole),
            Profile::Smooth => trend + g * (base + pole),
        }
    }
}

fn amplitude(x: &Mat, roots: &[Root]) -> Vec<f64> {
    x.row_iter().map(|row| roots.iter().map(|z| z.at(row)).product()).collect()
}

fn wave(x: &Mat, y: &[f64], roots: &[Root]) -> Option<Product> {
    let g = amplitude(x, roots);
    if dot(&g, y).abs() > 0.75 * norm(&g) * norm(y) {
        return None;
    }
    let mut best = 0.72 * dot(y, y);
    let mut pick = None;
    for j in 0..x.cols() {
        let (_, sd) = scale(x, j);
        for k in 2..=64 {
            let w = k as f64 / (4. * sd);
            let (mut ss, mut cc, mut sc, mut sy, mut cy) = (0., 0., 0., 0., 0.);
            for ((u, &v), &t) in x.col_iter(j).zip(&g).zip(y) {
                let (s, c) = (w * u).sin_cos();
                let s = s * v;
                let c = c * v;
                ss += s * s;
                cc += c * c;
                sc += s * c;
                sy += s * t;
                cy += c * t;
            }
            let gain = (sy * sy * cc + cy * cy * ss - 2. * sy * cy * sc) / (ss * cc - sc * sc);
            if gain > best {
                best = gain;
                pick = Some((j, w));
            }
        }
    }
    let (j, shift) = pick?;
    let mut model = Product { roots: roots.to_vec(), coefs: Vec::new(), profile: Profile::Wave(j), shift, pole: None };
    for part in [Part::Base, Part::Sin, Part::Cos, Part::Trend] {
        model.add(part, 0);
    }
    for k in 0..x.cols() {
        model.add(Part::Gain, axis(k));
        model.add(Part::Trend, axis(k));
    }
    let size = norm(y);
    if model.misses(x, y, 0.01 * size) {
        return None;
    }
    let (mut r, mut jac) = model.fit(x, y, true)?;
    if norm(&r) > 0.01 * size {
        return None;
    }
    for _ in 0..6 {
        if norm(&r) < 1e-13 * size {
            break;
        }
        let mut span = Span::new(&r);
        for k in 0..jac.cols() {
            span.include(jac.col_iter(k).collect())?;
        }
        let candidate = span.pick((0..x.cols()).flat_map(|i| (0..=i).map(move |k| axis(i) + axis(k))), 0.4, |m, v| {
            for (u, row) in v.iter_mut().zip(x.row_iter()) {
                *u = value(m, row);
            }
        });
        if let Some(m) = candidate {
            model.add(Part::Trend, m);
        } else if model.pole.is_none() {
            let Some((j, t)) = axial(x, &remove(&jac, r)?) else { break };
            model.pole = Some((j, t));
            model.add(Part::Pole, 0);
        } else {
            break;
        }
        (r, jac) = model.fit(x, y, model.coefs.last()?.part == Part::Pole)?;
    }
    model.prune(&jac, 2e-14 * size);
    model.fit(x, y, false)?;
    Some(model)
}

fn inner_pole(x: &Mat, y: &[f64], base: &Product, r: &[f64], jac: &Mat, u: u64) -> Option<Product> {
    let b = base.coefs.iter().position(|t| t.part == Part::Base && t.mon == 0)?;
    let size = max_abs(r);
    if size.powi(2) > 0.95 * dot(r, r) {
        return None;
    }
    let mut weights = jac.col_iter(b).map(f64::abs).collect::<Vec<_>>();
    let floor = 0.1 * median(&weights);
    for (w, t) in weights.iter_mut().zip(r) {
        *w = (t / size).powi(2) / (*w + floor);
    }
    let total = dot(&weights, &weights);
    let (pivot, spread) = (0..x.cols())
        .map(|j| {
            let m = x.col_iter(j).zip(&weights).map(|(z, w)| z * w * w).sum::<f64>() / total;
            let v = x.col_iter(j).zip(&weights).map(|(z, w)| ((z - m) * w).powi(2)).sum::<f64>();
            (j, v / scale(x, j).1.powi(2))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    if spread > 0.1 * total {
        return None;
    }
    let mut a = Mat::from_fn(y.len(), 2 + usize::from(u != 0), |i, k| {
        weights[i]
            * match k {
                0 => r[i],
                1 => jac[(i, b)],
                _ => jac[(i, b)] * value(u, x.row(i)),
            }
    });
    let rhs = x.col_iter(pivot).enumerate().map(|(i, z)| weights[i] * r[i] * z).collect::<Vec<_>>();
    let c = solve(&mut a, &rhs)?;
    let mut trial = base.clone();
    trial.pole = Some((pivot, c[0]));
    trial.coefs.push(Coef { part: Part::Pole, mon: 0, a: c[1] });
    if u != 0 {
        trial.coefs.push(Coef { part: Part::Pole, mon: u, a: c[2] });
    }
    let (err, grad) = trial.fit(x, y, false)?;
    if norm(&err) > 0.5 * norm(r) {
        return None;
    }
    if u == 0 {
        return Some(trial);
    }
    let mut span = Span::new(&err);
    for k in 0..grad.cols() {
        span.include(grad.col_iter(k).collect())?;
    }
    let mut gain = vec![0.; x.rows()];
    for (i, v) in gain.iter_mut().enumerate() {
        let slope = trial.coefs.iter().filter(|t| t.part == Part::Gain).map(|t| t.a * value(t.mon, x.row(i))).sum::<f64>();
        *v = (y[i] - err[i]) / (1. + slope);
    }
    if let Some(j) = span.pick((0..x.cols()).filter(|&j| axis(j) != u), 0.6, |j, v| {
        for (i, t) in v.iter_mut().enumerate() {
            *t = gain[i] * x[(i, j)];
        }
    }) {
        trial.add(Part::Gain, axis(j));
        trial.fit(x, y, false)?;
    }
    Some(trial)
}

fn wedge(x: &Mat, y: &[f64], roots: &[Root]) -> Option<Product> {
    let g = amplitude(x, roots);
    let mut span = Span::new(y);
    span.include(g.clone())?;
    for j in 0..x.cols() {
        span.include(x.col_iter(j).zip(&g).map(|(u, t)| u * t).collect())?;
    }
    if norm(&span.r) > 0.35 * norm(y) {
        return None;
    }
    let head = y.iter().zip(&span.r).map(|(u, r)| u - r).collect::<Vec<_>>();
    for z in roots {
        let v = x
            .col_iter(z.j)
            .enumerate()
            .map(|(i, u)| {
                let dx = u - z.center;
                if dx == 0. { 0. } else { head[i] / dx }
            })
            .collect();
        span.include(v)?;
    }
    let j = span.pick(0..x.cols(), 0.45, |j, v| {
        for ((u, t), a) in x.col_iter(j).zip(&g).zip(v) {
            *a = u.abs() * t;
        }
    })?;
    let mut model = Product { roots: roots.to_vec(), coefs: Vec::new(), profile: Profile::Hinge(j), shift: 0., pole: None };
    model.add(Part::Base, 0);
    model.add(Part::Fold, 0);
    for k in 0..x.cols() {
        for part in [Part::Base, Part::Fold, Part::Gain] {
            model.add(part, axis(k));
        }
    }
    let size = norm(y);
    if model.misses(x, y, 0.01 * size) {
        return None;
    }
    let (r, jac) = model.fit(x, y, true)?;
    if norm(&r) > 0.01 * size {
        return None;
    }
    let slopes = jac.col_norms();
    let u = model
        .coefs
        .iter()
        .enumerate()
        .filter(|(_, t)| t.part == Part::Gain)
        .max_by(|(i, a), (k, b)| (a.a.abs() * slopes[*i]).total_cmp(&(b.a.abs() * slopes[*k])))
        .map(|(_, t)| t.mon)?;
    model.prune(&jac, 3. * norm(&r));
    let (r, _) = model.fit(x, y, false)?;
    if norm(&r) > 1e-12 * size && model.coefs.iter().any(|t| t.part == Part::Gain && t.mon == u) {
        model.add(Part::Gain, 2 * u);
        model.add(Part::Gain, 3 * u);
        let (r, jac) = model.fit(x, y, false)?;
        if let Some(p) = inner_pole(x, y, &model, &r, &jac, u) {
            return Some(p);
        }
        model.prune(&jac, norm(&r));
        model.fit(x, y, false)?;
    }
    Some(model)
}

fn smooth(x: &Mat, y: &[f64], roots: &[Root]) -> Option<Product> {
    let g = amplitude(x, roots);
    if dot(&g, y).abs() < 0.95 * norm(&g) * norm(y) {
        return None;
    }
    let mut model = Product { roots: roots.to_vec(), coefs: Vec::new(), profile: Profile::Smooth, shift: 0., pole: None };
    model.add(Part::Base, 0);
    for j in 0..x.cols() {
        model.add(Part::Base, axis(j));
    }
    let (mut r, mut jac) = model.fit(x, y, true)?;
    let size = norm(y);
    for _ in 0..10 {
        if norm(&r) < 1e-13 * size {
            break;
        }
        let mut span = Span::new(&r);
        for k in 0..jac.cols() {
            span.include(jac.col_iter(k).collect())?;
        }
        let mut channels = Mat::zeros(model.roots.len() + 1, x.rows());
        for (k, row) in x.row_iter().enumerate() {
            channels[(0, k)] = jac[(k, 0)];
            let head = model.coefs.iter().map(|t| t.a * value(t.mon, row)).sum::<f64>();
            for i in 0..model.roots.len() {
                channels[(i + 1, k)] = model.roots.iter().enumerate().filter(|(l, _)| *l != i).fold(head, |a, (_, z)| a * z.at(row));
            }
        }
        let mut choices = Vec::new();
        for (l, z) in model.roots.iter().enumerate() {
            if z.power > 1 {
                choices.push((l + 1, 0));
            }
            for j in 0..x.cols() {
                if j != z.j {
                    choices.push((l + 1, axis(j)));
                }
                if z.power > 1 && !z.warp.is_empty() {
                    for k in 0..=j {
                        choices.push((l + 1, axis(j) + axis(k)));
                    }
                }
            }
        }
        for j in 0..x.cols() {
            for k in 0..=j {
                choices.push((0, axis(j) + axis(k)));
            }
        }
        let Some((l, m)) = span.pick(choices.into_iter(), 0.55, |(l, m), v| {
            for (i, u) in v.iter_mut().enumerate() {
                *u = channels[(l, i)] * value(m, x.row(i));
            }
        }) else {
            break;
        };
        if l == 0 {
            model.add(Part::Base, m);
        } else {
            model.roots[l - 1].warp.push((m, 0.));
        }
        (r, jac) = model.fit(x, y, false)?;
    }
    if norm(&r) > 0.001 * size {
        return None;
    }
    model.prune(&jac, (2. * norm(&r)).max(1e-14 * size));
    let (r, jac) = model.fit(x, y, false)?;
    if norm(&r) > size * 1e-12
        && let Some(p) = inner_pole(x, y, &model, &r, &jac, 0)
    {
        return Some(p);
    }
    Some(model)
}

fn balance(model: &mut Product, x: &Mat, y: &[f64]) -> Option<()> {
    for z in &mut model.roots {
        if z.power > 1 {
            z.warp.push((0, 0.));
        }
    }
    let mut jac = Mat::zeros(y.len(), model.width());
    let mut r = vec![0.; y.len()];
    let scale = max_abs(y);
    let weights: Vec<_> = y.iter().map(|t| (t.abs() / scale + 1e-10).cbrt().powi(-2)).collect();
    for _ in 0..4 {
        for (i, u) in r.iter_mut().enumerate() {
            let row = jac.row_mut(i);
            *u = model.row(x.row(i), y[i], row) * weights[i];
            for t in row {
                *t *= weights[i];
            }
        }
        model.step(&solve(&mut jac, &r)?);
    }
    Some(())
}

pub(super) fn fit(x: &Mat, y: &[f64]) -> Option<Product> {
    let roots = roots(x, y)?;
    let mut model = wave(x, y, &roots).or_else(|| smooth(x, y, &roots)).or_else(|| wedge(x, y, &roots[..2]))?;
    if matches!(model.profile, Profile::Hinge(_)) && model.roots.iter().any(|z| z.power > 1) {
        balance(&mut model, x, y)?;
    }
    let mut grad = vec![0.; model.width()];
    let energy = x.row_iter().zip(y).map(|(row, &v)| model.row(row, v, &mut grad).powi(2)).sum::<f64>();
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let variance = y.iter().map(|t| (t - mean).powi(2)).sum::<f64>();
    (energy < 1e-6 * variance).then_some(model)
}
