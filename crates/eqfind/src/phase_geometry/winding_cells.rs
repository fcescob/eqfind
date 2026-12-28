use super::{Columns, Expr, Mat, constant, dot, fit, fvu, max_abs, median, predict, solve};

mod carrier;
mod loading;

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    z: Vec<f64>,
    center: f64,
    height: f64,
}

struct Carrier {
    axis: usize,
    frequency: f64,
    phase: f64,
    inner: Option<[f64; 2]>,
}

#[derive(Clone, Copy)]
enum Bend {
    Shear(usize),
    Fraction(usize),
}

#[derive(Clone, Copy)]
enum Residue {
    Near(usize, usize),
    Far(usize, usize),
}

#[derive(Clone)]
struct Model {
    axis: usize,
    nested: bool,
    drift: Option<Bend>,
    knot: Option<usize>,
    pole: Option<Residue>,
    p: Vec<f64>,
}

impl Model {
    fn new(d: usize, carrier: Carrier) -> Self {
        let mut p = vec![1., carrier.phase, carrier.frequency, 0.];
        p.resize(4 + d, 0.);
        if let Some(inner) = carrier.inner {
            p.extend(inner);
        }
        Self { axis: carrier.axis, nested: carrier.inner.is_some(), drift: None, knot: None, pole: None, p }
    }

    fn eval(&self, x: &[f64], jac: &mut [f64]) -> f64 {
        let p = &self.p;
        let t = x[self.axis];
        let base = 4 + x.len();
        let mut j = base;
        let mut theta = p[1];
        if self.nested {
            let (s, c) = (p[2] * t + p[j + 1]).sin_cos();
            theta += p[j] * s;
            jac[2] = p[j] * c * t;
            jac[j] = s;
            jac[j + 1] = p[j] * c;
            j += 2;
        } else {
            theta += p[2] * t;
            jac[2] = t;
        }
        if let Some(bend) = self.drift {
            match bend {
                Bend::Shear(i) => {
                    theta += x[i] * (p[j] + p[j + 1] * t);
                    jac[j] = x[i];
                    jac[j + 1] = x[i] * t;
                }
                Bend::Fraction(i) => {
                    let v = x[i] / (1. + p[j + 1] * x[i]);
                    theta += p[j] * v;
                    jac[j] = v;
                    jac[j + 1] = -p[j] * v * v;
                }
            }
            j += 2;
        }
        let (s, c) = theta.sin_cos();
        jac[0] = c;
        jac[1] = -p[0] * s;
        jac[2] *= jac[1];
        jac[3] = 1.;
        jac[4..base].copy_from_slice(x);
        let quadrature = jac[1];
        for v in &mut jac[base..j] {
            *v *= quadrature;
        }
        let mut y = p[0] * c + p[3];
        if let Some(i) = self.knot {
            let u = x[i] - p[j + 1];
            y += p[j] * u.abs();
            jac[j] = u.abs();
            jac[j + 1] = -p[j] * u.signum();
            j += 2;
        }
        match self.pole {
            Some(Residue::Near(i, k)) => {
                let v = (x[i] + p[j + 1] + p[j + 2] * x[k]).recip();
                y += p[j] * v;
                jac[j] = v;
                jac[j + 1] = -p[j] * v * v;
                jac[j + 2] = jac[j + 1] * x[k];
            }
            Some(Residue::Far(i, k)) => {
                let v = x[i] / (1. + p[j + 1] * x[i]);
                jac[4 + i] = v;
                y += p[j] * x[k] * v;
                jac[j] = x[k] * v;
                jac[j + 1] = -(p[4 + i] + p[j] * x[k]) * v * v;
            }
            None => {}
        }
        y + dot(&p[4..base], &jac[4..base])
    }

    fn refine(&mut self, data: &Panel<'_>, steps: usize) -> Option<Vec<f64>> {
        let mut jac = Mat::zeros(data.y.len(), self.p.len());
        let mut r = vec![0.; data.y.len()];
        for step in 0..=steps {
            for (i, v) in r.iter_mut().enumerate() {
                *v = data.z[i] - self.eval(data.x.row(i), jac.row_mut(i));
            }
            if step == steps || max_abs(&r) < 1e-14 {
                break;
            }
            let delta = solve(&mut jac, &r)?;
            for (p, d) in self.p.iter_mut().zip(delta) {
                *p += d;
            }
        }
        r.iter().all(|v| v.is_finite()).then_some(r)
    }

    fn expr(&self, data: &Panel<'_>, num: fn(f64) -> Expr) -> Expr {
        let p = &self.p;
        let x = Expr::sym;
        let d = data.x.cols();
        let mut j = 4 + d;
        let mut theta = num(p[2]) * x(self.axis);
        if self.nested {
            theta = num(p[j]) * (theta + num(p[j + 1])).sin();
            j += 2;
        }
        theta = theta + num(p[1]);
        if let Some(bend) = self.drift {
            let drift = match bend {
                Bend::Shear(i) => x(i) * (num(p[j]) + num(p[j + 1]) * x(self.axis)),
                Bend::Fraction(i) => num(p[j]) * x(i) / (Expr::one() + num(p[j + 1]) * x(i)),
            };
            theta = theta + drift;
            j += 2;
        }
        let scaled = |a| num(data.height * a);
        let mut law = scaled(p[0]) * theta.cos() + num(data.center + data.height * p[3]);
        if let Some(i) = self.knot {
            law = law + scaled(p[j]) * (x(i) - num(p[j + 1])).abs();
            j += 2;
        }
        for i in 0..d {
            if matches!(self.pole, Some(Residue::Far(k, _)) if i == k) {
                continue;
            }
            let size = data.x.col_iter(i).map(f64::abs).fold(0., f64::max);
            if p[4 + i].abs() * size > 1e-12 {
                law = law + scaled(p[4 + i]) * x(i);
            }
        }
        match self.pole {
            Some(Residue::Near(i, k)) => law + scaled(p[j]) / (x(i) + num(p[j + 1]) + num(p[j + 2]) * x(k)),
            Some(Residue::Far(i, k)) => law + x(i) * (scaled(p[4 + i]) + scaled(p[j]) * x(k)) / (Expr::one() + num(p[j + 1]) * x(i)),
            None => law,
        }
    }
}

impl Panel<'_> {
    fn finish(&self, model: &Model, r: &[f64]) -> Option<Expr> {
        self.replay(r, |num| model.expr(self, num))
    }

    fn replay(&self, r: &[f64], build: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        if max_abs(r) > 1e-9 {
            return None;
        }
        let cols = Columns::new(self.x);
        let floor = median(&self.y.iter().map(|u| u.abs()).collect::<Vec<_>>()).min(1.);
        for num in [constant as fn(f64) -> Expr, Expr::float] {
            let law = build(num);
            if let Some(v) = predict(&law, &cols)
                && fvu(&v, self.y).is_some_and(|e| e <= 1e-22)
                && v.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor)
            {
                return Some(law);
            }
        }
        None
    }

    fn drift(&self, model: &mut Model, residual: &mut Vec<f64>) {
        let mut jac = vec![0.; model.p.len()];
        let q: Vec<_> = self
            .x
            .row_iter()
            .map(|row| {
                model.eval(row, &mut jac);
                jac[1]
            })
            .collect();
        let mut best = 0.06 * dot(residual, residual);
        let mut axis = None;
        for j in 0..self.x.cols() {
            if j == model.axis {
                continue;
            }
            for shear in [false, true] {
                let (mut gain, mut energy) = (0., 0.);
                for (i, row) in self.x.row_iter().enumerate() {
                    let v = q[i] * row[j] * if shear { row[model.axis] } else { 1. };
                    gain += v * residual[i];
                    energy += v * v;
                }
                let score = gain * gain / energy;
                if score > best {
                    best = score;
                    axis = Some((j, gain / energy, shear));
                }
            }
        }
        let Some((j, g, shear)) = axis else { return };
        let mut winner = None;
        let mut loss = dot(residual, residual);
        for bend in [Bend::Shear(j), Bend::Fraction(j)] {
            if shear && matches!(bend, Bend::Fraction(_)) {
                continue;
            }
            let mut candidate = model.clone();
            candidate.drift = Some(bend);
            candidate.p.extend(if shear { [0., g] } else { [g, 0.] });
            if let Some(r) = candidate.refine(self, 8) {
                let err = dot(&r, &r);
                if err < loss {
                    loss = err;
                    winner = Some((candidate, r));
                }
            }
        }
        if let Some((candidate, r)) = winner {
            *model = candidate;
            *residual = r;
        }
    }

    fn hinge(&self, model: &mut Model, residual: &mut Vec<f64>) {
        let n = self.y.len();
        let mut order: Vec<_> = (0..n).collect();
        let mut best = 0.25 * dot(residual, residual);
        let mut winner = None;
        for j in 0..self.x.cols() {
            let x = |i| self.x[(i, j)];
            let avg = self.x.col_iter(j).sum::<f64>() / n as f64;
            let norm = self.x.col_iter(j).map(|t| (t - avg).powi(2)).sum::<f64>();
            order.sort_unstable_by(|&i, &k| x(k).total_cmp(&x(i)));
            let (mut u, mut v, mut a, mut b) = (0., 0., 0., 0.);
            for (k, &i) in order.iter().enumerate() {
                let h = x(i) - avg;
                if (n / 20..n - n / 20).contains(&k) {
                    let mass = u - k as f64 * h;
                    let size = v - 2. * h * u + k as f64 * h * h - mass * mass / n as f64 - (v - h * u).powi(2) / norm;
                    let gain = b - h * a;
                    let score = gain * gain / size;
                    if score > best {
                        winner = Some((j, x(i), 0.5 * gain / size));
                        best = score;
                    }
                }
                u += h;
                v += h * h;
                a += residual[i];
                b += h * residual[i];
            }
        }
        if let Some((j, c, g)) = winner {
            let mut candidate = model.clone();
            candidate.knot = Some(j);
            candidate.p.extend([g, c]);
            if let Some(r) = candidate.refine(self, 8)
                && dot(&r, &r) < dot(residual, residual)
            {
                *model = candidate;
                *residual = r;
            }
        }
    }

    fn near(&self, model: &Model, residual: &[f64]) -> Option<Expr> {
        let mut order: Vec<_> = (0..residual.len()).collect();
        const CONTACTS: usize = 4;
        let n = CONTACTS;
        order.select_nth_unstable_by(n, |&i, &j| residual[j].abs().total_cmp(&residual[i].abs()));
        let tail = &order[..n];
        let mut a = Mat::zeros(n, 3);
        let mut b = [0.; CONTACTS];
        for i in 0..self.x.cols() {
            let avg = tail.iter().map(|&j| self.x[(j, i)]).sum::<f64>() / n as f64;
            let spread = tail.iter().map(|&j| (self.x[(j, i)] - avg).powi(2)).sum::<f64>();
            let scale = self.x.col_iter(i).map(|t| (t - avg).powi(2)).sum::<f64>();
            if spread * self.y.len() as f64 > 0.1 * scale * n as f64 {
                continue;
            }
            for k in 0..self.x.cols() {
                if i == k {
                    continue;
                }
                for (m, &row) in tail.iter().enumerate() {
                    let r = residual[row];
                    a.row_mut(m).copy_from_slice(&[1., -r, -r * self.x[(row, k)]]);
                    b[m] = r * self.x[(row, i)];
                }
                let Some(seed) = solve(&mut a, &b) else { continue };
                let mut candidate = model.clone();
                candidate.pole = Some(Residue::Near(i, k));
                candidate.p.extend(seed);
                if let Some(r) = candidate.refine(self, 10)
                    && let Some(law) = self.finish(&candidate, &r)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn far(&self, model: &Model, residual: &[f64]) -> Option<Expr> {
        let mut best = 0.1 * dot(residual, residual);
        let mut pair = None;
        for i in 0..self.x.cols() {
            for k in 0..i {
                let (mut gain, mut energy) = (0., 0.);
                for (row, &r) in self.x.row_iter().zip(residual) {
                    let v = row[i] * row[k];
                    gain += r * v;
                    energy += v * v;
                }
                if gain * gain / energy > best {
                    best = gain * gain / energy;
                    pair = Some((i, k, gain / energy));
                }
            }
        }
        let (i, k, gain) = pair?;
        for (i, k) in [(i, k), (k, i)] {
            let mut candidate = model.clone();
            candidate.pole = Some(Residue::Far(i, k));
            candidate.p.extend([gain, 0.]);
            if let Some(r) = candidate.refine(self, 9)
                && let Some(law) = self.finish(&candidate, &r)
            {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=10).contains(&x.cols()) || y.len() < 128 {
        return None;
    }
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let center = lo.midpoint(hi);
    let height = hi - center;
    if !height.is_normal() {
        return None;
    }
    let z: Vec<_> = y.iter().map(|t| (t - center) / height).collect();
    let m2 = dot(&z, &z) / z.len() as f64;
    let kurt = z.iter().map(|v| v.powi(4)).sum::<f64>() / (m2 * m2 * z.len() as f64);
    if !(0.32..0.68).contains(&m2) || !(1.2..1.95).contains(&kurt) {
        return None;
    }
    let panel = Panel { x, y, z, center, height };
    let mut model = Model::new(x.cols(), carrier::estimate(&panel)?);
    let mut r = model.refine(&panel, 9)?;
    if dot(&r, &r) > 0.25 * dot(&panel.z, &panel.z) {
        return None;
    }
    if let Some(law) = panel.finish(&model, &r).or_else(|| loading::recover(&panel, &model)) {
        return Some(law);
    }
    panel.drift(&mut model, &mut r);
    if let Some(law) = panel.finish(&model, &r) {
        return Some(law);
    }
    panel.hinge(&mut model, &mut r);
    panel.finish(&model, &r).or_else(|| panel.far(&model, &r)).or_else(|| panel.near(&model, &r))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(n: usize, d: usize, start: usize) -> Mat {
        let primes = [2., 3., 5., 7., 11., 13.];
        Mat::from_fn(n, d, |i, j| {
            let t = (i + start + 1) as f64;
            3.25 * ((t * t * f64::sqrt(primes[j])).fract() - 0.5)
        })
    }

    fn transfer(d: usize, target: fn(&[f64]) -> f64) {
        let x = points(401, d, 0);
        let y: Vec<_> = x.row_iter().map(target).collect();
        let law = propose(&x, &y).expect("no carrier");
        let x = points(57, d, 990);
        let p = predict(&law, &Columns::new(&x)).expect("lost real domain");
        for (row, value) in x.row_iter().zip(p) {
            let y = target(row);
            assert!((value - y).abs() <= 1e-10 * (1. + y.abs()), "{law} at {row:?}");
        }
    }

    #[test]
    fn separates_phase_shear_from_a_hinge_and_a_distant_pole() {
        transfer(5, |x| {
            let theta = 28.441 * x[1] - 0.246 + x[4] * (0.09 - 0.12 * x[1]);
            theta.cos() + 0.018 * x[0] - 0.092 * (x[3] - 0.5).abs() + x[2] * (0.004 - 0.002 * x[0]) / (1. - 0.17 * x[2])
        });
    }

    #[test]
    fn recovers_unsigned_clock_velocity_and_oblique_pole() {
        transfer(4, |x| {
            let theta = 194.83 * (0.745 * x[0] + 0.172).sin() - 0.349 + 0.18 * x[2] / (1. + 0.08 * x[2]);
            2.4 * theta.cos() + 0.0007 / (x[3] + 0.07 + 0.003 * x[1]) + 0.058 * x[1]
        });
        transfer(4, |x| {
            let theta = 132.46 * (0.53 * x[3] - 0.216).sin() - 0.244 + 0.19 * x[2] / (1. + 0.13 * x[2]);
            1.7 * theta.cos() + 0.024 * x[1]
        });
    }

    #[test]
    fn demodulates_plateaus_with_and_without_root_factors() {
        transfer(3, |x| {
            let gain = 1. + 0.01 * x[1] + 0.002 / (24. * (x[2] - 0.125)).tanh();
            (3.4 + (130.86 * x[0] + 0.5).cos()) * gain
        });
        transfer(6, |x| {
            let root = ((1. + 0.025 * x[3]) * (1. + 0.008 * x[0])).sqrt();
            let step = (1. + 1. / (14. * (x[2] - 0.125)).tanh()) / (1. + 0.04 * x[4]);
            (2.65 + (217.39 * x[1] - 0.4).cos()) * (0.2 + 0.89 * root + 0.004 * step) + 0.001 * x[5] - 0.0001 * x[4] * x[3]
        });
    }

    #[test]
    fn does_not_ignore_a_corrupted_carrier_reading() {
        let x = points(401, 3, 0);
        let mut y: Vec<_> = x.row_iter().map(|r| (112. * r[1] - 1.29).cos() - 0.038 * (r[0] + 0.35).abs() + 0.004 * r[2]).collect();
        assert!(propose(&x, &y).is_some());
        y[57] += 1e-5;
        assert!(propose(&x, &y).is_none());
    }
}
