use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::{limit_denominator, mul_all};
use eqfind_core::linalg::{all_finite, lstsq, lstsq_mat, max_abs, mean, ptp, std};
use eqfind_core::{Columns, Expr, Mat, Num};

mod homogeneous;
mod rounding;
pub(super) use rounding::pitch;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Radius {
    a: usize,
    b: usize,
    plus: bool,
}

impl Radius {
    fn expr(self) -> Expr {
        let a = Expr::sym(self.a).powi(2);
        let b = Expr::sym(self.b).powi(2);
        if self.plus { (a + b).sqrt() } else { (a - b).sqrt() }
    }

    fn at(self, x: &[f64]) -> f64 {
        let a = x[self.a];
        let b = x[self.b];
        if self.plus { (a * a + b * b).sqrt() } else { (a * a - b * b).sqrt() }
    }
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    log_x: Mat,
    log_y: Vec<f64>,
    powers: i32,
    axes: Option<&'a [usize]>,
}

impl Panel<'_> {
    fn restore(&self, e: Expr) -> Expr {
        match self.axes {
            Some(ids) => e.substitute_inputs(&ids.iter().copied().map(Expr::sym).collect::<Vec<_>>()),
            None => e,
        }
    }

    fn finish(&self, rhs: Expr, power: i32) -> Option<Expr> {
        let e = if power == 1 {
            rhs
        } else if self.y[0] < 0. {
            -rhs.sqrt()
        } else {
            rhs.sqrt()
        };
        let pred = predict(&e, &Columns::new(self.x))?;
        (pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 2e-13 * y.abs()) && fvu(&pred, self.y)? <= 1e-23).then_some(e)
    }
}

fn simple(c: f64) -> Option<Expr> {
    let q = limit_denominator(c, 32)?;
    ((q.to_f64() - c).abs() <= 5e-6 * c.abs().max(1.)).then(|| Expr::num(Num::Rat(q)))
}

fn product(powers: &[i32]) -> Expr {
    mul_all(powers.iter().enumerate().filter(|&(_, &p)| p != 0).map(|(i, &p)| Expr::sym(i).powi(p.into())))
}

fn factor(design: &Mat, w: &[f64], radius: Option<Radius>) -> Option<Vec<i32>> {
    let lo = w.iter().copied().fold(f64::INFINITY, f64::min);
    let width = ptp(w);
    let first = (f64::EPSILON * max_abs(w) / width).log2().ceil().clamp(-52., 0.) as i32;
    let diffs = Mat::from_fn(w.len(), (4 - first) as usize * 2, |i, j| {
        let a = (w[i] - lo) / width;
        let gap = 2f64.powi((j / 2) as i32 + first);
        (gap + if j % 2 == 0 { a } else { 1. - a }).ln()
    });
    let fit = lstsq_mat(design, &diffs, None).ok()?;
    let mut best = 0.1;
    let mut choice = None;
    for (j, ss) in fit.residual_ss?.into_iter().enumerate() {
        let avg = diffs.col_iter(j).sum::<f64>() / w.len() as f64;
        let energy: f64 = diffs.col_iter(j).map(|v| (v - avg).powi(2)).sum();
        let error = (ss / energy).sqrt();
        if error < best {
            best = error;
            choice = Some(j);
        }
    }
    let j = choice?;
    let d = design.cols() - 1 - usize::from(radius.is_some());
    let mut p = Vec::with_capacity(d);
    for k in 0..d {
        let exponent = if radius.is_some_and(|r| k == r.a || k == r.b) { 0 } else { fit.x[(k, j)].round() as i32 };
        if !(-8..=8).contains(&exponent) {
            return None;
        }
        p.push(exponent);
    }
    p.iter().any(|&v| v != 0).then_some(p)
}

struct Correction<'a> {
    carrier: Expr,
    power: i32,
    m: Expr,
    values: Vec<f64>,
    unit: f64,
    w: &'a [f64],
}

impl Correction<'_> {
    fn linear(&self, panel: &Panel, base: &Expr, scale: f64) -> Option<Expr> {
        let x0 = mean(&self.values);
        let y0 = mean(self.w);
        let mut xy = 0.;
        let mut xx = 0.;
        for (&x, &y) in self.values.iter().zip(self.w) {
            xy += (x - x0) * (y - y0);
            xx += (x - x0).powi(2);
        }
        let slope = xy / xx;
        if !slope.is_finite() || self.values.iter().zip(self.w).any(|(x, y)| ((y - y0) - slope * (x - x0)).abs() > 5e-14) {
            return None;
        }
        let g = scale * (y0 - slope * x0);
        let h = scale * slope / self.unit;
        if let (Some(a), Some(b)) = (simple(g), simple(h))
            && !a.is_zero()
            && !b.is_zero()
            && let Some(law) = panel.finish(&a * base + b * (base * &self.m), self.power)
        {
            return Some(law);
        }
        panel.finish(Expr::float(g) * base + Expr::float(h) * (base * &self.m), self.power)
    }

    fn primitive(&self, panel: &Panel) -> Option<Expr> {
        let center = mean(self.w);
        let a = Mat::from_fn(self.w.len(), 2, |i, j| if j == 0 { 1. } else { self.values[i] * self.w[i].powi(2) });
        let rhs: Vec<_> = self.w.iter().map(|w| w - center).collect();
        let fit = lstsq(&a, &rhs, None).ok()?;
        if fit.rank != 2 {
            return None;
        }
        let c = center + fit.x[0];
        let d = fit.x[1] / self.unit;
        let root = (Expr::one() - Expr::float(4. * c * d) * &self.m).sqrt();
        panel.finish(Expr::float(2. * c) * &self.carrier / (Expr::one() + root), self.power)
    }

    fn field(&self, panel: &Panel, r: Radius) -> Option<Expr> {
        let center = mean(self.w);
        let span = ptp(self.w);
        let u: Vec<_> = self.w.iter().map(|w| (w - center) / span).collect();
        let angle: Vec<_> = panel.x.row_iter().map(|x| x[r.a] / r.at(x)).collect();
        let a = Mat::from_fn(u.len(), 7, |i, j| {
            if j == 0 {
                return 1.;
            }
            let shape = [1. / angle[i], 1., angle[i]][(j - 1) % 3];
            self.values[i] * shape * if j <= 3 { 1. } else { u[i] }
        });
        let fit = lstsq(&a, &u, Some(1e-10)).ok()?;
        if fit.residual_ss? > 1e-23 / span.powi(2) {
            return None;
        }
        let c = fit.x;
        let gain = center + span * c[0];
        let mut shape = [0.; 6];
        for k in 0..3 {
            shape[k] = (span * c[k + 1] - center * c[k + 4]) / gain;
            shape[k + 3] = -c[k + 4];
        }
        let scale = max_abs(&shape);
        let t = Expr::sym(r.a) / r.expr();
        for snap in [true, false] {
            let mut g = gain;
            let mut h = scale;
            let Some(v) = shape.iter().map(|&x| if snap { simple(x / scale) } else { Some(Expr::float(x / scale)) }).collect::<Option<Vec<_>>>() else {
                continue;
            };
            if snap {
                let q: Vec<_> = v.iter().map(Expr::to_f64).collect();
                let terms = |i: usize, k| self.values[i] * (q[k] / angle[i] + q[k + 1] + q[k + 2] * angle[i]);
                let mut jac = Mat::zeros(u.len(), 2);
                let mut residual = vec![0.; u.len()];
                for _ in 0..3 {
                    for (i, &w) in self.w.iter().enumerate() {
                        let (n, d) = (terms(i, 0), terms(i, 3));
                        jac[(i, 0)] = 1. + h * n;
                        jac[(i, 1)] = g * n - w * d;
                        residual[i] = (w - g) - h * jac[(i, 1)];
                    }
                    let step = lstsq(&jac, &residual, None).ok()?;
                    if step.rank < 2 {
                        break;
                    }
                    g += step.x[0];
                    h += step.x[1];
                }
            }
            let m = Expr::float(h / self.unit) * &self.m;
            let part = |k: usize| Expr::one() + &m * (&v[k] / &t + &v[k + 1] + &v[k + 2] * &t);
            let e = Expr::float(g) * &self.carrier * part(0) / part(3);
            if let Some(expr) = panel.finish(e, self.power) {
                return Some(expr);
            }
        }
        None
    }
}

impl Panel<'_> {
    fn weak(&self, power: i32, design: &Mat, carrier: Expr, radius: Option<Radius>) -> Option<Expr> {
        let cols = Columns::new(self.x);
        let mut w = predict(&carrier, &cols)?;
        for (u, y) in w.iter_mut().zip(self.y) {
            *u = y.powi(power) / *u;
        }
        let scale = mean(&w);
        if !(1e-12..0.2).contains(&(ptp(&w) / scale.abs())) {
            return None;
        }
        for u in &mut w {
            *u /= scale;
        }
        let m = product(&factor(design, &w, radius)?);
        let mut values = predict(&m, &cols)?;
        let unit = max_abs(&values);
        if unit == 0. {
            return None;
        }
        for u in &mut values {
            *u /= unit;
        }
        let c = Correction { carrier: Expr::float(scale) * &carrier, power, m, values, unit, w: &w };
        match radius {
            None => c.linear(self, &carrier, scale).or_else(|| c.primitive(self)),
            Some(r) => c.field(self, r),
        }
    }

    fn carriers(&self) -> Option<Expr> {
        let d = self.x.cols();
        let fit = lstsq(&self.log_x, &self.log_y, None).ok()?;
        if fit.residual_ss.is_some_and(|s| s < 1e-4 * self.y.len() as f64) {
            for power in 1..=self.powers {
                let p: Vec<_> = fit.x[..d].iter().map(|v| (v * power as f64).round() as i32).collect();
                if p.iter().all(|v| (-8..=8).contains(v))
                    && let Some(expr) = self.weak(power, &self.log_x, product(&p), None)
                {
                    return Some(expr);
                }
            }
        }
        if d < 3 {
            return None;
        }
        let spread = std(&self.log_y);
        let mut logs = Vec::with_capacity(self.y.len());
        for i in 0..d {
            for j in i + 1..d {
                for plus in [true, false] {
                    let (a, b) = if self.x[(0, i)].abs() > self.x[(0, j)].abs() { (i, j) } else { (j, i) };
                    let r = Radius { a, b, plus };
                    logs.clear();
                    logs.extend(self.x.row_iter().map(|x| r.at(x).ln()));
                    if !all_finite(&logs) {
                        continue;
                    }
                    for (a, b) in [(a, b), (b, a)] {
                        if !plus && a != r.a {
                            continue;
                        }
                        let local = Mat::from_fn(self.y.len(), 3, |i, j| [self.log_x[(i, a)], logs[i], 1.][j]);
                        let f = lstsq(&local, &self.log_y, None).ok()?;
                        if !f.residual_ss.is_some_and(|s| s < self.y.len() as f64 * (0.01_f64.min(0.05 * spread)).powi(2)) {
                            continue;
                        }
                        let r = Radius { a, b, plus };
                        for power in 1..=self.powers {
                            let exponent = |j: usize| (f.x[j] * power as f64).round() as i32;
                            let (u, v) = (exponent(0), exponent(1));
                            if !(-6..=6).contains(&u) || !(-6..=6).contains(&v) || v == 0 {
                                continue;
                            }
                            let carrier = Expr::sym(a).powi(u.into()) * r.expr().powi(v.into());
                            let design = Mat::from_fn(self.y.len(), d + 2, |i, j| if j <= d { self.log_x[(i, j)] } else { logs[i] });
                            if let Some(e) = self.weak(power, &design, carrier, Some(r)) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

fn on_panel<T>(x: &Mat, y: &[f64], solve: impl FnOnce(&Panel) -> Option<T>) -> Option<T> {
    if y.len() != x.rows() || y.len() < 40 || !x.is_finite() || !all_finite(y) || ptp(y) == 0. {
        return None;
    }
    let mut ids = [0; 12];
    let mut d = 0;
    for j in 0..x.cols() {
        if x.col_iter(j).any(|v| v == 0.) || x.col_iter(j).all(|v| v.abs() == x[(0, j)].abs()) {
            continue;
        }
        *ids.get_mut(d)? = j;
        d += 1;
    }
    if d < 2 {
        return None;
    }
    let axes = (d != x.cols()).then_some(&ids[..d]);
    let compact = axes.map(|ids| x.select_cols(ids));
    let x = compact.as_ref().unwrap_or(x);
    let log_x = Mat::from_fn(y.len(), d + 1, |i, j| if j == d { 1. } else { x[(i, j)].abs().ln() });
    let log_y: Vec<_> = y.iter().map(|v| v.abs().ln()).collect();
    if !all_finite(&log_y) {
        return None;
    }
    let powers = if y.iter().all(|v| v.signum() == y[0].signum()) { 2 } else { 1 };
    solve(&Panel { x, y, log_x, log_y, powers, axes })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    on_panel(x, y, |panel| {
        let e = panel.carriers().or_else(|| homogeneous::search(panel))?;
        Some(panel.restore(e))
    })
}

pub(super) fn numerical(x: &Mat, y: &[f64]) -> Option<rounding::Numerical> {
    if y.contains(&0.) && x.rows() == y.len() {
        let keep: Vec<_> = (0..y.len()).filter(|&i| y[i] != 0.).collect();
        let z = on_panel(&x.select_rows(&keep), &keep.iter().map(|&i| y[i]).collect::<Vec<_>>(), rounding::fit)?;
        return z.agrees(x, y).then_some(z);
    }
    on_panel(x, y, rounding::fit)
}
