use super::*;

const WIDTH: usize = 2 * ORDER + 1;

#[derive(Clone, Copy)]
struct Fit {
    rate: f64,
    freq: f64,
    tilt: [f64; 3],
    beta: [f64; WIDTH],
    loss: f64,
}

struct CurveFit<'a> {
    curve: &'a Curve<'a>,
    scaled: Mat,
    units: Vec<f64>,
    values: &'a [f64],
    axis: usize,
    span: f64,
    center: f64,
}

impl Curve<'_> {
    pub(super) fn predict_noisy(&self, panel: &Panel) -> Option<Expr> {
        let d = self.basis.cols();
        let n = self.x.len();
        let units: Vec<_> = self.basis.col_norms().iter().map(|t| t / (n as f64).sqrt()).collect();
        if units.iter().any(|t| !t.is_normal()) {
            return None;
        }
        let scaled = Mat::from_fn(n, d, |i, j| self.basis[(i, j)] / units[j]);
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by(|&i, &j| self.x[i].total_cmp(&self.x[j]));
        let mut scatter = [[0.; 3]; 3];
        let mut loss = 0.;
        for ids in order.chunks(n.div_ceil(28).max(10)) {
            if ids.len() < 2 * d {
                break;
            }
            let x = scaled.select_rows(ids);
            let y = ids.iter().map(|&i| panel.y[i]).collect::<Vec<_>>();
            let local = lstsq_gelsy(&x, &y, Some(1e-8)).ok()?;
            if local.rank != d {
                return None;
            }
            for i in 0..d {
                for j in 0..d {
                    scatter[i][j] += local.x[i] * local.x[j];
                }
            }
            loss += x.row_iter().zip(&y).map(|(r, t)| (dot(r, &local.x) - t).powi(2)).sum::<f64>();
        }
        if loss > 0.72 * dot(panel.y, panel.y) {
            return None;
        }
        let axis = (0..d).max_by(|&i, &j| scatter[i][i].total_cmp(&scatter[j][j]))?;
        let mut tilt = [0.; 3];
        tilt[axis] = 1.;
        for _ in 0..6 {
            let v = scatter.map(|row| dot(&row, &tilt));
            if !v[axis].is_normal() {
                return None;
            }
            tilt = v.map(|z| z / v[axis]);
        }
        let fit = CurveFit { curve: self, scaled, units, values: panel.y, axis, span: ptp(self.x), center: mean(self.x) };
        fit.solve(panel, tilt)
    }
}

impl CurveFit<'_> {
    fn design(&self, p: i32, f: &Fit, active: &[usize]) -> Option<(Mat, Vec<f64>)> {
        let n = self.values.len();
        let w = active.len();
        let mut a = Mat::zeros(n + w, w);
        let mut raw = Vec::with_capacity(n);
        for (i, &x) in self.curve.x.iter().enumerate() {
            let r = (x / self.span).powi(p) * ((x - self.center) * f.rate).exp();
            raw.push(r);
            let gain = r * dot(self.scaled.row(i), &f.tilt[..self.scaled.cols()]);
            let (s, c) = (x * f.freq).sin_cos();
            let (mut t, mut z) = (0., 1.);
            let mut basis = [0.; WIDTH];
            basis[0] = gain;
            for k in 1..=ORDER {
                (t, z) = (t * c + z * s, z * c - t * s);
                basis[k] = gain * t;
                basis[k + ORDER] = gain * z;
            }
            for (v, &k) in a.row_mut(i).iter_mut().zip(active) {
                *v = basis[k];
            }
        }
        let ridge = 0.00025 * norm(&raw);
        if !ridge.is_normal() {
            return None;
        }
        for j in 0..w {
            a[(n + j, j)] = ridge;
        }
        Some((a, raw))
    }

    fn profile(&self, p: i32, mut f: Fit, active: &[usize], iterations: usize) -> Option<Fit> {
        let n = self.values.len();
        let d = self.scaled.cols();
        let w = active.len();
        let mut y = self.values.to_vec();
        y.resize(n + w, 0.);
        let mut best = None;
        for step in 0..=iterations {
            if f.rate.abs() * self.span > 48. || f.freq * self.span < 1. {
                break;
            }
            let (design, raw) = self.design(p, &f, active)?;
            let beta = lstsq_gelsy(&design, &y, Some(1e-10)).ok()?.x;
            let pred = design.matvec(&beta);
            let err: Vec<_> = y.iter().zip(&pred).map(|(a, b)| a - b).collect();
            let loss = dot(&err, &err);
            if !loss.is_finite() || best.is_some_and(|b: Fit| b.loss <= loss) {
                break;
            }
            f.beta.fill(0.);
            for (&k, &v) in active.iter().zip(&beta) {
                f.beta[k] = v;
            }
            f.loss = loss;
            best = Some(f);
            if step == iterations {
                break;
            }
            let mut jac = Mat::zeros(n + w, w + 1 + d);
            for i in 0..n + w {
                jac.row_mut(i)[..w].copy_from_slice(design.row(i));
            }
            for i in 0..n {
                let x = self.curve.x[i];
                let mut value = f.beta[0];
                let mut angle = 0.;
                for k in 1..=ORDER {
                    let (s, c) = (f.freq * k as f64 * x).sin_cos();
                    value += f.beta[k] * s + f.beta[k + ORDER] * c;
                    angle += k as f64 * (f.beta[k] * c - f.beta[k + ORDER] * s);
                }
                let r = jac.row_mut(i);
                r[w] = (x - self.center) * pred[i];
                r[w + 1] = angle * x * raw[i] * dot(self.scaled.row(i), &f.tilt[..d]);
                for j in 0..d {
                    if j != self.axis {
                        r[w + 2 + j - usize::from(j > self.axis)] = raw[i] * value * self.scaled[(i, j)];
                    }
                }
            }
            let Some(delta) = regress(&mut jac, &err) else { break };
            let scale = 1_f64.max(max_abs(&delta[w..w + 2]) * self.span / 1.5).max(2. * max_abs(&delta[w + 2..]));
            f.rate += delta[w] / scale;
            f.freq += delta[w + 1] / scale;
            for j in 0..d {
                if j != self.axis {
                    f.tilt[j] += delta[w + 2 + j - usize::from(j > self.axis)] / scale;
                }
            }
        }
        best
    }

    fn solve(&self, panel: &Panel, tilt: [f64; 3]) -> Option<Expr> {
        let n = self.values.len() as f64;
        let denom = self.curve.x.iter().map(|v| (v - self.center).powi(2)).sum::<f64>();
        let project = |v: &[f64]| v.iter().zip(self.curve.x).map(|(z, t)| z.abs().ln() * (t - self.center)).sum::<f64>() / denom;
        let (base, shift) = (project(self.values), project(self.curve.x));
        let full: Vec<_> = (0..WIDTH).collect();
        let mut winner = None;
        let mut price = f64::INFINITY;
        for power in 0..=5 {
            let rate = base - power as f64 * shift;
            let seed = (2..=22)
                .filter_map(|j| {
                    let freq = j as f64 * FRAC_PI_2 / self.span;
                    self.profile(power, Fit { rate, freq, tilt, beta: [0.; WIDTH], loss: 0. }, &full, 0)
                })
                .min_by(|a, b| a.loss.total_cmp(&b.loss));
            let Some(seed) = seed else { continue };
            if seed.loss > 0.45 * dot(self.values, self.values) {
                continue;
            }
            let Some(fit) = self.profile(power, seed, &full, 12) else { continue };
            let mut offer = |f: Fit, size: usize| {
                let score = n * f.loss.max(1e-90).ln() + size as f64 * n.ln();
                if score < price {
                    price = score;
                    winner = Some((power, f));
                }
            };
            offer(fit, WIDTH);
            let cut = 0.05 * max_abs(&fit.beta);
            let active: Vec<_> = full.iter().copied().filter(|&j| fit.beta[j].abs() >= cut).collect();
            if (1..WIDTH).contains(&active.len())
                && let Some(reduced) = self.profile(power, fit, &active, 8)
            {
                offer(reduced, active.len());
            }
        }
        let (power, f) = winner?;
        let x = Expr::sym(self.curve.axis);
        let scale = (-f.rate * self.center).exp() / self.span.powi(power);
        let direction = Expr::sum(self.curve.names.iter().zip(&self.units).zip(f.tilt).map(|((v, u), a)| Expr::float(a / u) * v));
        let terms = Expr::sum(f.beta.iter().enumerate().filter(|(_, t)| **t != 0.).map(|(i, &t)| {
            let h = if i == 0 {
                Expr::one()
            } else if i <= ORDER {
                (Expr::float(i as f64 * f.freq) * &x).sin()
            } else {
                (Expr::float((i - ORDER) as f64 * f.freq) * &x).cos()
            };
            Expr::float(t * scale) * h
        }));
        let law = direction * terms * x.powi(power.into()) * (Expr::float(f.rate) * x).exp();
        (panel.error(&law) < 0.04).then_some(law)
    }
}
