use super::{Columns, Expr, Mat, dot, fit, fvu, max_abs, norm, predict, solve};
use eqfind_core::linalg::{mean, ptp};

struct Coordinate {
    values: Vec<f64>,
    expr: Expr,
}

impl Coordinate {
    fn new(cols: &Columns, expr: Expr) -> Option<Self> {
        let mut values = predict(&expr, cols)?;
        let (origin, width) = (mean(&values), 0.5 * ptp(&values));
        if !width.is_normal() {
            return None;
        }
        for v in &mut values {
            *v = (*v - origin) / width;
        }
        Some(Self { values, expr: (expr - Expr::float(origin)) / Expr::float(width) })
    }
}

struct Frame<'a> {
    x: &'a Mat,
    y: &'a [f64],
    spread: f64,
    u: usize,
    j: usize,
    k: usize,
    rate: [f64; 2],
}

impl Frame<'_> {
    fn find<'a>(x: &'a Mat, y: &'a [f64]) -> Option<Frame<'a>> {
        let n = y.len().min(128);
        let t = &y[..n];
        let avg = mean(t);
        let z: Vec<_> = t.iter().map(|t| t - avg).collect();
        let ss = dot(&z, &z);
        if !ss.is_normal() {
            return None;
        }
        let mut best = 0.76;
        let mut result = None;
        let mut res = vec![0.; n];
        for u in 0..x.cols() {
            let center = x.col_iter(u).take(n).sum::<f64>() / n as f64;
            let mut sq = 0.;
            let mut cov = 0.;
            for i in 0..n {
                let h = x[(i, u)] - center;
                sq += h * h;
                cov += z[i] * h;
            }
            if !(0.04..0.96).contains(&(cov * cov / (ss * sq))) {
                continue;
            }
            for i in 0..n {
                res[i] = z[i] - cov / sq * (x[(i, u)] - center);
            }
            let size = dot(&res, &res);
            for j in 0..x.cols() {
                for k in 0..j {
                    if j == u || k == u {
                        continue;
                    }
                    for rate in [[1., 1.], [1., -1.], [2., 2.], [2., -2.]] {
                        let (mut a, mut b, mut aa, mut ab, mut ar, mut br) = (0., 0., 0., 0., 0., 0.);
                        for (i, &r) in res.iter().enumerate() {
                            let (s, c) = (rate[0] * x[(i, j)] + rate[1] * x[(i, k)]).sin_cos();
                            a += s;
                            b += c;
                            aa += s * s;
                            ab += s * c;
                            ar += s * r;
                            br += c * r;
                        }
                        let m = n as f64;
                        let bb = m - aa - b * b / m;
                        aa -= a * a / m;
                        ab -= a * b / m;
                        let det = aa * bb - ab * ab;
                        let score = (bb * ar * ar + aa * br * br - 2. * ab * ar * br) / (det * size);
                        if det > 1e-8 * m * m && (best..=1.0000001).contains(&score) {
                            best = score;
                            result = Some(Frame { x, y, u, j, k, rate, spread: (ss / m).sqrt() });
                        }
                    }
                }
            }
        }
        result
    }

    fn locate(&self, basis: &Mat) -> Option<([f64; 5], Vec<f64>)> {
        let (n, d) = basis.shape();
        let y = &self.y[..n];
        let mut initial = Mat::zeros(n, 10);
        for (i, row) in initial.as_mut_slice().as_chunks_mut::<10>().0.iter_mut().enumerate() {
            let (s, c) = (self.rate[0] * self.x[(i, self.j)] + self.rate[1] * self.x[(i, self.k)]).sin_cos();
            for k in 0..3 {
                let t = basis[(i, k)];
                row[k] = t;
                row[3 + k] = t * c;
                row[6 + k] = t * s;
            }
            row[9] = y[i];
        }
        let mut short = initial.select_cols(&[0, 1, 2, 3, 6]);
        let center = 0.5 * solve(&mut initial, &y.iter().map(|t| t * t).collect::<Vec<_>>())?[9];
        let low = y.iter().copied().fold(f64::INFINITY, f64::min);
        let center = center.clamp(low - 8. * self.spread, low - 0.15 * self.spread);
        let m = solve(&mut short, y)?;
        let gain = (2. / (mean(y) - center)).min(0.7 / m[3].hypot(m[4]));
        let mut p = [center, m[3] * gain, m[4] * gain, self.rate[0], self.rate[1]];
        let mut target = vec![0.; n];
        let mut err = vec![0.; n];
        let mut jac = Mat::zeros(n, d + 5);
        let mut surface = Mat::zeros(n, d);
        for _ in 0..14 {
            for i in 0..n {
                let a = self.x[(i, self.j)];
                let b = self.x[(i, self.k)];
                let (s, c) = (p[3] * a + p[4] * b).sin_cos();
                let v = 1. + p[1] * c + p[2] * s;
                if v <= 0.01 {
                    return None;
                }
                let factor = v.sqrt();
                let row = jac.row_mut(i);
                let slope = 0.5 * (p[2] * c - p[1] * s) / v;
                row[..5].copy_from_slice(&[1., 0.5 * c / v, 0.5 * s / v, a * slope, b * slope]);
                for (j, h) in surface.row_mut(i).iter_mut().enumerate() {
                    *h = factor * basis[(i, j)];
                    row[5 + j] = *h;
                }
                target[i] = y[i] - p[0];
            }
            let coeff = solve(&mut surface, &target)?;
            for (i, r) in jac.as_mut_slice().chunks_exact_mut(d + 5).enumerate() {
                let amp = dot(&r[5..], &coeff);
                for v in &mut r[1..5] {
                    *v *= amp;
                }
                err[i] = target[i] - amp;
            }
            let rms = norm(&err) / ((n as f64).sqrt() * self.spread);
            if rms < 1e-5 {
                return Some((p, coeff));
            }
            let step = solve(&mut jac, &err)?;
            if norm(&step[..5]) < 1e-7 {
                return (rms < 4e-4).then_some((p, coeff));
            }
            let scale = 1f64.max(step[1].hypot(step[2]) / 0.3).max(step[3].hypot(step[4]) / 0.4).max(step[0].abs() / (3. * self.spread));
            for (v, s) in p.iter_mut().zip(step) {
                *v += s / scale;
            }
        }
        None
    }

    fn recover(&self, first: &Coordinate, second: &Coordinate, cols: &Columns) -> Option<Expr> {
        let (u, v) = (&first.values, &second.values);
        let n = self.y.len().min(160);
        let mut basis = Mat::filled(n, 15, 1.);
        for (i, row) in basis.as_mut_slice().as_chunks_mut::<15>().0.iter_mut().enumerate() {
            let mut start = 1;
            for degree in 1..=4 {
                row[start] = row[start - degree] * v[i];
                for k in 1..=degree {
                    row[start + k] = row[start + k - degree - 1] * u[i];
                }
                start += degree + 1;
            }
        }
        let (ph, beta) = self.locate(&basis)?;
        let (f, fy, fx, fyy, fxy, fxx) = (beta[0], beta[1], beta[2], 2. * beta[3], beta[4], 2. * beta[5]);
        let g = -fy * fy / fyy;
        let s = (fx + g * fxy / fy) / (f + g);
        let d = s - fxy / fy;
        let b = s - (fxx - g * (2. * s * d - d * d)) / (s * f);
        let params = [ph[0], ph[1], ph[2], g, b, f / g, d, fy / g, ph[3], ph[4], s / b];
        if params.iter().any(|t| !t.is_finite()) || max_abs(&[b, d, fy / g]) > 1.3 {
            return None;
        }
        let p = fit(self.y.len(), 10, params, |i, [a, h, k, g, b, c, d, e, w, t, p]| {
            let (r, q) = (self.x[(i, self.j)], self.x[(i, self.k)]);
            let (si, co) = (r * w + q * t).sin_cos();
            let shape = 1. + h * co + k * si;
            let slope = 1. + b * u[i];
            let arg = 1. + d * u[i] + e * v[i];
            let gain = g * shape.sqrt() * slope.powf(p);
            let z = gain * (c + arg.ln());
            let half = 0.5 * z / shape;
            let phase = half * (k * co - h * si);
            (
                self.y[i] - (a + z),
                [1., half * co, half * si, z / g, p * z * u[i] / slope, gain, gain * u[i] / arg, gain * v[i] / arg, phase * r, phase * q, z * slope.ln()],
            )
        })?;
        let number = Expr::float;
        let angle = number(p[8]) * Expr::sym(self.j) + number(p[9]) * Expr::sym(self.k);
        let carrier = (Expr::one() + number(p[1]) * angle.cos() + number(p[2]) * angle.sin()).sqrt();
        let power = (Expr::one() + number(p[4]) * &first.expr).pow(&number(p[10]));
        let arg = Expr::one() + number(p[6]) * &first.expr + number(p[7]) * &second.expr;
        let law = number(p[0]) + number(p[3]) * power * carrier * (number(p[5]) + arg.log());
        (fvu(&predict(&law, cols)?, self.y)? <= 1e-22).then_some(law)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(3..=6).contains(&x.cols()) || y.len() < 144 || max_abs(x.as_slice()) > 64. || !(1e-20..1e20).contains(&max_abs(y)) {
        return None;
    }
    let frame = Frame::find(x, y)?;
    let cols = Columns::new(x);
    let first = Coordinate::new(&cols, Expr::sym(frame.u))?;
    for i in [frame.j, frame.k] {
        let z = Expr::sym(i);
        for expr in [z.clone(), (-&z).exp(), z.exp(), z.abs().log()] {
            if let Some(second) = Coordinate::new(&cols, expr)
                && let Some(law) = frame.recover(&first, &second, &cols)
            {
                return Some(law);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn unknown_power_and_independent_detuning() {
        let mut rng = Generator::new(736);
        for (rate, p) in [(2.2, 1.1), (2.02, 0.86)] {
            let mut draw = |n, extrapolate| {
                let mut x = Mat::from_vec(n, 4, rng.uniform_vec(-1., 1., n * 4));
                for i in 0..n {
                    x[(i, 3)] = 0.85 + 0.45 * x[(i, 3)];
                    x[(i, 1)] = if extrapolate { 3. + 1.2 * x[(i, 1)] } else { 9.5 + 2.5 * x[(i, 1)] };
                }
                let y = x
                    .row_iter()
                    .map(|r| {
                        let (u, v) = (r[1], r[3]);
                        let (s, c) = (rate * v - 1.94 * r[0]).sin_cos();
                        1.46 * (1.37 + 0.93 * u).powf(p) * (1. + 0.22 * c - 0.27 * s).sqrt() * (0.8 + 0.7 * u + 2.6 * (-v).exp()).ln() - 2.8
                    })
                    .collect::<Vec<_>>();
                (x, y)
            };
            let (x, mut y) = draw(386, false);
            let law = propose(&x, &y).expect("missed modulated load");
            let (u, z) = draw(113, true);
            let pred = Columns::new(&u).eval(&law);
            assert!(fvu(&pred, &z).unwrap() < 1e-17, "{law}");
            y[269] += 0.003;
            assert!(propose(&x, &y).is_none());
        }
    }
}
