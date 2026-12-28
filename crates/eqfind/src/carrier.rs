use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq_gelsy, max_abs, median, qr, svd};
use eqfind_core::{Columns, Expr, Mat};

mod seed;
mod tangent;
#[cfg(test)]
mod tests;

struct Data {
    x: Mat,
    y: Vec<f64>,
    units: Vec<f64>,
    center: f64,
    scale: f64,
}

#[derive(Clone, Copy)]
struct Chart {
    phase: usize,
    additive: usize,
    pivot: usize,
    weak: Option<(usize, usize)>,
}

struct State {
    chart: Chart,
    c: Vec<f64>,
}

fn regress(a: &mut Mat, y: &[f64], full: bool) -> Option<Vec<f64>> {
    if !a.is_finite() || !all_finite(y) {
        return None;
    }
    let scales = a.col_norms();
    if scales.iter().any(|v| !v.is_normal()) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (z, v) in row.iter_mut().zip(&scales) {
            *z /= v;
        }
    }
    let fit = lstsq_gelsy(a, y, Some(1e-10)).ok()?;
    if full && fit.rank < a.cols() {
        return None;
    }
    let mut c = fit.x;
    for (z, v) in c.iter_mut().zip(scales) {
        *z /= v;
    }
    all_finite(&c).then_some(c)
}

fn omit(x: &[f64], b: &[f64], j: usize) -> f64 {
    dot(&x[..j], &b[..j]) + dot(&x[j + 1..], &b[j..])
}

impl Data {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        let (n, d) = x.shape();
        if !(3..=10).contains(&d) || n < 160.max(3 * (d + 1).pow(2) + 2 * d + 8) || n != y.len() {
            return None;
        }
        let center = median(y);
        let mut y = y.iter().map(|t| t - center).collect::<Vec<_>>();
        let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !scale.is_normal() || !(12.0..1e10).contains(&(max_abs(&y) / scale)) {
            return None;
        }
        for t in &mut y {
            *t /= scale;
        }
        let mut units = vec![1.];
        for j in 0..d {
            let peak = x.col_iter(j).map(f64::abs).fold(0., f64::max);
            if !(1e-20..1e20).contains(&peak) {
                return None;
            }
            units.push(f64::from_bits(peak.to_bits() & (0x7ff_u64 << 52)));
        }
        let x = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] / units[j] });
        Some(Self { x, y, units, center, scale })
    }

    fn fit(&self, mut state: State, ids: Option<&[usize]>) -> Option<State> {
        let n = ids.map_or(self.y.len(), <[usize]>::len);
        let index = |k| ids.map_or(k, |ii| ii[k]);
        let mut jac = Mat::zeros(n, state.c.len());
        let mut target = vec![0.; n];
        let mut next = State { chart: state.chart, c: state.c.clone() };
        for _ in 0..22 {
            for (k, t) in target.iter_mut().enumerate() {
                let i = index(k);
                *t = -state.residual(self.x.row(i), self.y[i], Some(jac.row_mut(k))).0;
            }
            let energy = dot(&target, &target);
            if energy < 1e-27 * n as f64 {
                break;
            }
            let step = regress(&mut jac, &target, true)?;
            let mut rate = 1.;
            let mut improved = false;
            for _ in 0..8 {
                for ((v, b), s) in next.c.iter_mut().zip(&state.c).zip(&step) {
                    *v = b + rate * s;
                }
                let mut loss = 0.;
                for k in 0..n {
                    let i = index(k);
                    loss += next.residual(self.x.row(i), self.y[i], None).0.powi(2);
                    if loss >= energy {
                        break;
                    }
                }
                if loss < energy {
                    std::mem::swap(&mut state.c, &mut next.c);
                    improved = energy - loss > 1e-11 * energy;
                    break;
                }
                rate *= 0.5;
            }
            if !improved {
                break;
            }
        }
        Some(state)
    }
}

impl State {
    fn residual(&self, x: &[f64], y: f64, grad: Option<&mut [f64]>) -> (f64, f64) {
        let d = x.len() - 1;
        let p = &self.c;
        let ch = self.chart;
        let den = x[ch.pivot] + omit(x, &p[6..6 + d], ch.pivot);
        let mut main = dot(x, &p[6 + d..7 + 2 * d]);
        let alt = omit(x, &p[7 + 2 * d..7 + 3 * d], ch.pivot);
        let start = 7 + 3 * d;
        let mut v = 1.;
        if let Some((i, j)) = ch.weak {
            v = x[i] + p[start] + p[start + 1] * x[j];
            main += p[start + 2] / v;
        }
        let (s, c) = (p[0] * x[ch.phase]).sin_cos();
        let h = 1. + p[4] * s + p[5] * c;
        let u = x[ch.additive] + p[1];
        let bypass = p[3] + p[2] / u - y;
        let z = den * main + alt;
        if let Some(g) = grad {
            g[..6].copy_from_slice(&[(p[4] * c - p[5] * s) * x[ch.phase] * z, -p[2] * den / (u * u), den / u, den, s * z, c * z]);
            let mut k = 0;
            for (j, &t) in x.iter().enumerate() {
                g[6 + d + j] = h * den * t;
                if j != ch.pivot {
                    g[6 + k] = (bypass + h * main) * t;
                    g[7 + 2 * d + k] = h * t;
                    k += 1;
                }
            }
            if let Some((_, j)) = ch.weak {
                let slope = -h * den * p[start + 2] / (v * v);
                g[start..].copy_from_slice(&[slope, slope * x[j], h * den / v]);
            }
        }
        (bypass * den + h * z, h * den)
    }

    fn emit(&self, data: &Data, trim: bool) -> Expr {
        let d = data.x.cols() - 1;
        let ch = self.chart;
        let p = &self.c;
        let scalar = |t: f64| if trim && t.abs() < 1e-12 { Expr::zero() } else { Expr::float(t) };
        let axis = |i: usize| if i == 0 { Expr::one() } else { Expr::sym(i - 1) / Expr::float(data.units[i]) };
        let free = |b: &[f64]| Expr::sum((0..=d).filter(|&j| j != ch.pivot).zip(b).map(|(i, &t)| scalar(t) * axis(i)));
        let den = axis(ch.pivot) + free(&p[6..6 + d]);
        let mut main = Expr::sum((0..=d).map(|i| scalar(p[6 + d + i]) * axis(i)));
        let alt = free(&p[7 + 2 * d..7 + 3 * d]);
        if let Some((i, j)) = ch.weak {
            let k = 7 + 3 * d;
            main = main + Expr::float(p[k + 2]) / (axis(i) + scalar(p[k]) + scalar(p[k + 1]) * axis(j));
        }
        let phase = Expr::float(p[0]) * axis(ch.phase);
        let wave = Expr::one() + scalar(p[4]) * phase.sin() + scalar(p[5]) * phase.cos();
        Expr::float(data.center + data.scale * p[3])
            + Expr::float(data.scale * p[2]) / (axis(ch.additive) + scalar(p[1]))
            + Expr::float(data.scale) * wave * (main + alt / den)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let data = Data::new(x, y)?;
    let cols = Columns::new(x);
    let check = |state: &State| {
        [true, false].into_iter().map(|trim| state.emit(&data, trim)).find(|e| predict(e, &cols).and_then(|v| fvu(&v, y)).is_some_and(|s| s < 1e-22))
    };
    for (axis, w) in data.tones() {
        for trial in data.starts(axis, w) {
            let Some(model) = data.fit(trial, None) else { continue };
            let mut errors: Vec<_> = data
                .x
                .row_iter()
                .zip(&data.y)
                .enumerate()
                .map(|(i, (x, y))| {
                    let (r, g) = model.residual(x, *y, None);
                    (r.abs(), i, g)
                })
                .collect();
            let m = errors.len() * 99 / 100;
            errors.select_nth_unstable_by(m, |a, b| a.0.total_cmp(&b.0));
            let core = &errors[..m];
            let signal = core.iter().map(|v| v.2 * v.2).sum::<f64>();
            let loss = core.iter().map(|v| v.0 * v.0).sum::<f64>();
            if !(loss < 0.01 * signal) {
                continue;
            }
            if errors[m].0 < 1e-8
                && let Some(law) = check(&model)
            {
                return Some(law);
            }
            let kept: Vec<_> = core.iter().map(|e| e.1).collect();
            let Some(model) = data.fit(model, Some(&kept)) else { continue };
            if let Some(law) = data.secondary(&model).and_then(|state| check(&state)) {
                return Some(law);
            }
        }
    }
    None
}
