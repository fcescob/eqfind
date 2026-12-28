use super::{Expr, Mat, Model, Panel, dot, max_abs, solve};
use eqfind_core::linalg::{axpy, qr};

struct Loading {
    clock: usize,
    axis: usize,
    divisor: Option<usize>,
    roots: Vec<usize>,
    cross: Option<(usize, usize)>,
    p: Vec<f64>,
}

fn transition(x: f64, center: f64, rate: f64) -> f64 {
    0.5 * (1. + ((x - center) * rate).tanh().recip())
}

impl Loading {
    fn estimate(data: &Panel<'_>, model: &Model) -> Option<Self> {
        let d = data.x.cols();
        let n = data.y.len();
        let [gain, phase, frequency, intercept]: [f64; 4] = model.p[..4].try_into().ok()?;
        let pedestal = (data.center / data.height + intercept) / gain;
        if pedestal.abs() <= 1.25 || model.nested {
            return None;
        }
        let clock = model.axis;
        let v: Vec<_> = data.x.col_iter(clock).zip(data.y).map(|(x, y)| y / data.height / (pedestal + (frequency * x + phase).cos())).collect();
        let design = |i, j| if j == 0 { 1. } else { data.x[(i, j - 1)] };
        let mut a = Mat::from_fn(n, d + 1, design);
        let beta = solve(&mut a, &v)?;
        let mut residual = v.clone();
        for (r, x) in residual.iter_mut().zip(data.x.row_iter()) {
            *r -= beta[0] + dot(&beta[1..], x);
        }
        let mut order: Vec<_> = (0..n).collect();
        let mut best = 0.06 * dot(&residual, &residual);
        let mut edge = None;
        for j in 0..d {
            let x = |i| data.x[(i, j)];
            order.sort_unstable_by(|&i, &k| x(i).total_cmp(&x(k)));
            let mut sum = 0.;
            for k in 1..n - n / 10 {
                sum += residual[order[k - 1]];
                let size = k as f64 * (n - k) as f64 / n as f64;
                if k >= n / 10 && sum * sum > best * size && x(order[k - 1]) != x(order[k]) {
                    best = sum * sum / size;
                    edge = Some((j, x(order[k - 1]).midpoint(x(order[k]))));
                }
            }
        }
        let (axis, cut) = edge?;
        let mut a = Mat::from_fn(n, d + 2, |i, j| if j == d + 1 { (data.x[(i, axis)] - cut).signum() } else { design(i, j) });
        let beta = solve(&mut a, &v)?;
        for ((r, x), t) in residual.iter_mut().zip(data.x.row_iter()).zip(v) {
            *r = (t - beta[0] - dot(&beta[1..=d], x)) / beta[d + 1];
        }
        order.select_nth_unstable_by(2, |&i, &j| residual[j].abs().total_cmp(&residual[i].abs()));
        let [i, j] = [order[0], order[1]];
        if residual[i].abs().min(residual[j].abs()) < 1.4 {
            return None;
        }
        let u = residual[i].recip().atanh();
        let rate = (u - residual[j].recip().atanh()) / (data.x[(i, axis)] - data.x[(j, axis)]);
        let center = data.x[(i, axis)] - u / rate;
        if !rate.is_normal() || !center.is_finite() {
            return None;
        }
        let mut p = vec![frequency, phase, pedestal, center, rate, 2. * beta[d + 1], beta[0] - beta[d + 1]];
        p.extend_from_slice(&beta[1..=d]);
        Some(Self { clock, axis, divisor: None, roots: vec![], cross: None, p })
    }

    fn eval(&self, x: &[f64], row: &mut [f64]) -> f64 {
        let p = &self.p;
        let t = x[self.clock];
        let (s, c) = (p[0] * t + p[1]).sin_cos();
        let wave = c + p[2];
        let f = transition(x[self.axis], p[3], p[4]);
        let den = self.divisor.map_or(1., |i| 1. + p[6] * x[i]);
        let mut a = p[5] * f / den;
        let df = 2. * p[5] * wave * f * (1. - f) / den;
        row[3] = -p[4] * df;
        row[4] = (x[self.axis] - p[3]) * df;
        row[5] = wave * f / den;
        let mut j = 6;
        if let Some(i) = self.divisor {
            row[j] = -wave * a * x[i] / den;
            j += 1;
        }
        row[j] = wave;
        a += p[j];
        j += 1;
        let mut bypass = 0.;
        if self.roots.is_empty() {
            a += dot(&p[j..], x);
            for (g, &t) in row[j..].iter_mut().zip(x) {
                *g = wave * t;
            }
        } else {
            let root = self.roots.iter().enumerate().map(|(k, &i)| 1. + p[j + 1 + k] * x[i]).product::<f64>().sqrt();
            a += p[j] * root;
            row[j] = wave * root;
            let gain = 0.5 * p[j] * row[j];
            j += 1;
            for &i in &self.roots {
                row[j] = gain * x[i] / (1. + p[j] * x[i]);
                j += 1;
            }
            row[j] = 1.;
            row[j + 1..j + 1 + x.len()].copy_from_slice(x);
            if let Some((i, k)) = self.cross {
                row[j + 1 + x.len()] = x[i] * x[k];
            }
            bypass = dot(&p[j..], &row[j..]);
        }
        row[0] = -s * a * t;
        row[1] = -s * a;
        row[2] = a;
        wave * a + bypass
    }

    fn fit(&mut self, data: &Panel<'_>) -> Option<(Vec<f64>, Mat)> {
        let mut a = Mat::zeros(data.y.len(), self.p.len());
        let mut residual = vec![0.; data.y.len()];
        for j in 0..=10 {
            for (i, v) in residual.iter_mut().enumerate() {
                *v = data.y[i] / data.height - self.eval(data.x.row(i), a.row_mut(i));
                if !v.is_finite() {
                    return None;
                }
            }
            if j == 10 || max_abs(&residual) < 1e-12 {
                break;
            }
            for (p, step) in self.p.iter_mut().zip(solve(&mut a, &residual)?) {
                *p += step;
            }
        }
        Some((residual, a))
    }

    fn expr(&self, height: f64, number: fn(f64) -> Expr) -> Expr {
        let p = &self.p;
        let x = Expr::sym;
        let scale = |v| number(height * v);
        let wave = (number(p[0]) * x(self.clock) + number(p[1])).cos() + number(p[2]);
        let z = number(p[4]) * (x(self.axis) - number(p[3]));
        let mut loading = scale(0.5 * p[5]) * (Expr::one() + z.tanh().powi(-1));
        let mut j = 6;
        if let Some(i) = self.divisor {
            loading = loading / (Expr::one() + number(p[j]) * x(i));
            j += 1;
        }
        loading = loading + scale(p[j]);
        j += 1;
        let affine = |mut e: Expr, beta: &[f64]| {
            for (i, &g) in beta.iter().enumerate() {
                if g.abs() > 1e-12 {
                    e = e + scale(g) * x(i);
                }
            }
            e
        };
        if self.roots.is_empty() {
            return wave * affine(loading, &p[j..]);
        }
        let mut product = Expr::one();
        for (k, &i) in self.roots.iter().enumerate() {
            product = product * (Expr::one() + number(p[j + 1 + k]) * x(i));
        }
        loading = loading + scale(p[j]) * product.sqrt();
        j += 1 + self.roots.len();
        let mut bypass = scale(p[j]);
        let mut end = p.len();
        if let Some((i, k)) = self.cross {
            end -= 1;
            bypass = bypass + scale(p[end]) * x(i) * x(k);
        }
        wave * loading + affine(bypass, &p[j + 1..end])
    }
}

fn select<T>(r: &[f64], jac: &Mat, candidates: impl Iterator<Item = T>, value: impl Fn(&T, usize) -> f64) -> Option<T> {
    let q = qr(jac).0.t();
    let mut gain = 0.1 * dot(r, r);
    let mut result = None;
    let mut v = vec![0.; r.len()];
    for id in candidates {
        for (i, t) in v.iter_mut().enumerate() {
            *t = value(&id, i);
        }
        for row in q.row_iter() {
            axpy(-dot(&v, row), row, &mut v);
        }
        let score = dot(r, &v).powi(2) / dot(&v, &v);
        if score > gain {
            result = Some(id);
            gain = score;
        }
    }
    result
}

pub(super) fn recover(data: &Panel<'_>, model: &Model) -> Option<Expr> {
    let mut load = Loading::estimate(data, model)?;
    let d = data.x.cols();
    let replay = |load: &Loading, r: &[f64]| data.replay(r, |num| load.expr(data.height, num));
    let (r, jac) = load.fit(data)?;
    if let Some(law) = replay(&load, &r) {
        return Some(law);
    }
    if let Some(k) = select(&r, &jac, 0..d, |&j, i| jac[(i, 5)] * data.x[(i, j)]) {
        load.divisor = Some(k);
        load.p.insert(6, 0.);
        let (r, _) = load.fit(data)?;
        if let Some(law) = replay(&load, &r) {
            return Some(law);
        }
    }
    let start = 6 + usize::from(load.divisor.is_some());
    let head = load.p[start];
    let slopes = &load.p[start + 1..];
    let peak = max_abs(slopes);
    let mut shape = vec![0., head];
    for (i, &slope) in slopes.iter().enumerate() {
        if slope.abs() > 0.08 * peak {
            load.roots.push(i);
            shape.push(2. * slope / head);
        }
    }
    if load.roots.is_empty() {
        return None;
    }
    load.p.truncate(start);
    load.p.extend(shape);
    load.p.resize(load.p.len() + d + 1, 0.);
    let (r, jac) = load.fit(data)?;
    if let Some(law) = replay(&load, &r) {
        return Some(law);
    }
    let pairs = (0..d).flat_map(|j| (0..=j).map(move |k| (j, k)));
    load.cross = Some(select(&r, &jac, pairs, |&(j, k), i| data.x[(i, j)] * data.x[(i, k)])?);
    load.p.push(0.);
    let (r, _) = load.fit(data)?;
    replay(&load, &r)
}
