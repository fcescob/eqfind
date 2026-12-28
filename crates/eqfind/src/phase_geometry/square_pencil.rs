use super::{Columns, Expr, Mat, dot, fvu, max_abs, norm, predict, solve};
use eqfind_core::linalg::{mean, std};

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    drift: Mat,
    spread: f64,
}

impl Panel<'_> {
    fn candidate(&self) -> Option<(usize, usize, f64)> {
        let d = self.x.cols();
        let m = self.drift.cols();
        let n = self.y.len().min(160);
        let mut base = self.drift.slice_rows(0, n);
        let coef = solve(&mut base, &self.y[..n])?;
        let residual = |c: &[f64]| self.drift.row_iter().take(n).zip(self.y).map(|(r, t)| (t - dot(r, c)).powi(2)).sum::<f64>();
        let loss = residual(&coef);
        if loss <= 1e-16 * self.spread * self.spread {
            return None;
        }
        let mut champion = None;
        let mut best = 0.1 * loss;
        for axis in 0..d {
            let column = self.x.col(axis);
            let center = mean(&column[..n]);
            let mut jet = Mat::zeros(n, m + 5);
            for i in 0..n {
                let a = self.x[(i, axis)] - center;
                let r = jet.row_mut(i);
                r[..m].copy_from_slice(self.drift.row(i));
                let mut z = a * a;
                for t in &mut r[m..] {
                    z *= a;
                    *t = z;
                }
            }
            let scale = jet.col_norms();
            let Some(beta) = solve(&mut jet, &self.y[..n]) else { continue };
            let rate = 4. * beta[m + 1] / beta[m];
            if !(0.1..=4.).contains(&(rate * std(&column)).abs()) {
                continue;
            }
            let b: Vec<_> = beta.iter().zip(scale).map(|(v, s)| v * s).collect();
            let error = jet.row_iter().zip(self.y).map(|(r, t)| (t - dot(r, &b)).powi(2)).sum::<f64>();
            if error < best {
                let size = |j: usize| b[j + 1].abs() + b[j + 1 + d].abs();
                let weight = (0..d).filter(|&j| j != axis).max_by(|&a, &b| size(a).total_cmp(&size(b)))?;
                champion = Some((axis, weight, rate));
                best = error;
            }
        }
        champion
    }

    fn factor(&self, axes: [usize; 3], mut rates: [f64; 2]) -> Option<Expr> {
        let [a, b, h] = axes;
        let n = self.y.len();
        let m = self.drift.cols();
        let width = m + 16;
        let mut design = Mat::zeros(n, width);
        let mut jac = Mat::zeros(n, width + 2);
        let mut r = vec![0.; n];
        let mut init = None;
        for step in 0..14 {
            for (i, row) in design.as_mut_slice().chunks_exact_mut(width).enumerate() {
                let t = self.x.row(i);
                let v = t[h];
                let q = v * v;
                let z = (rates[0] * t[a]).exp();
                let (s, c) = (rates[1] * t[b]).sin_cos();
                row[..m].copy_from_slice(self.drift.row(i));
                row[m..].copy_from_slice(&[v * q, q * q, z, z * v, z * q, z * z, s, c, s * z, c * z, s * v, c * v, s * q, c * q, s * s, s * c]);
            }
            let co = eqfind_core::linalg::lstsq_gelsy(&design, self.y, Some(1e-12)).ok()?;
            if co.rank != width {
                return None;
            }
            let p = &co.x[m + 2..];
            for (i, row) in design.row_iter().enumerate() {
                r[i] = self.y[i] - dot(row, &co.x);
                let g = jac.row_mut(i);
                g[..width].copy_from_slice(row);
                let q = &row[m + 2..];
                let (s, c) = (q[4], q[5]);
                g[width] = self.x[(i, a)] * (dot(&p[..3], &q[..3]) + 2. * p[3] * q[3] + dot(&p[6..8], &q[6..8]));
                let mut wave = 2. * s * c * p[12] + (c * c - s * s) * p[13];
                for k in (4..12).step_by(2) {
                    wave += q[k + 1] * p[k] - q[k] * p[k + 1];
                }
                g[width + 1] = self.x[(i, b)] * wave;
            }
            let err = norm(&r) / self.spread;
            if err < 1e-11 {
                let sign = p[3].signum();
                let pivot = p[3].abs().sqrt();
                let k = 0.5 * sign / pivot;
                init = Some((sign, [p[0] * k, pivot, p[1] * k, p[2] * k, p[6] * k, p[7] * k]));
                break;
            }
            if step >= 3 && err > 1e-3 {
                return None;
            }
            let update = solve(&mut jac, &r)?;
            for (u, &v) in rates.iter_mut().zip(&update[width..]) {
                *u += v.clamp(-0.3, 0.3);
            }
            if rates[1] <= 0. || (step >= 6 && norm(&update[width..]) < 1e-11) {
                return None;
            }
        }
        let (sign, mut w) = init?;
        let mut trend = vec![0.; m];
        let mut tangent = Mat::zeros(n, m + 8);
        for _ in 0..5 {
            for (i, t) in self.x.row_iter().enumerate() {
                let z = (rates[0] * t[a]).exp();
                let (s, c) = (rates[1] * t[b]).sin_cos();
                let vars = [1., z, t[h], t[h] * t[h], s, c];
                let root = dot(&vars, &w);
                let (base, g) = tangent.row_mut(i).split_at_mut(m);
                base.copy_from_slice(self.drift.row(i));
                r[i] = self.y[i] - sign * root * root - dot(base, &trend);
                g[..6].copy_from_slice(&vars);
                g[6] = w[1] * t[a] * z;
                g[7] = t[b] * (w[4] * c - w[5] * s);
                for v in g {
                    *v *= 2. * sign * root;
                }
            }
            if norm(&r) < 1e-13 * self.spread {
                break;
            }
            let update = solve(&mut tangent, &r)?;
            for (v, c) in trend.iter_mut().chain(&mut w).chain(&mut rates).zip(update) {
                *v += c;
            }
        }
        let d = self.x.cols();
        let v = Expr::sym(h);
        let angle = Expr::float(rates[1]) * Expr::sym(b);
        let vars = [Expr::one(), (Expr::float(rates[0]) * Expr::sym(a)).exp(), v.clone(), v.powi(2), angle.sin(), angle.cos()];
        let root = Expr::sum(vars.into_iter().zip(w).map(|(z, c)| Expr::float(c) * z));
        let sizes = self.drift.col_norms();
        let drift = Expr::sum(trend.iter().enumerate().filter(|(j, c)| c.abs() * sizes[*j] > 1e-13 * self.spread).map(|(j, &c)| {
            let value = Expr::float(c);
            match j {
                0 => value,
                j if j <= d => value * Expr::sym(j - 1),
                _ => value * Expr::sym(j - 1 - d).powi(2),
            }
        }));
        let law = drift + if sign > 0. { root.powi(2) } else { -root.powi(2) };
        (fvu(&predict(&law, &Columns::new(self.x))?, self.y)? <= 1e-23).then_some(law)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(3..=8).contains(&d) || n < 128 || max_abs(x.as_slice()) > 20. || !crate::ordinary_unit(y) {
        return None;
    }
    let spread = std(y) * (n as f64).sqrt();
    if !spread.is_normal() {
        return None;
    }
    let drift = Mat::from_fn(n, 2 * d + 1, |i, j| match j {
        0 => 1.,
        j if j <= d => x[(i, j - 1)],
        _ => x[(i, j - 1 - d)].powi(2),
    });
    let table = Panel { x, y, drift, spread };
    let (a, h, rate) = table.candidate()?;
    for b in 0..d {
        if b == a || b == h {
            continue;
        }
        let frequency = 1. / std(&x.col(b));
        if let Some(law) = table.factor([a, b, h], [rate, frequency]) {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_weaker_clock_behind_an_unknown_drift_and_negative_square() {
        let mut rng = Generator::new(340);
        let law = |t: &[f64]| {
            13. + 0.12 * t[1] + 0.018 * t[2].powi(2)
                - (40. + 0.3 * (-0.95 * t[4]).exp() + 0.4 * t[3] + 0.002 * t[3].powi(2) + 0.004 * (0.82 * t[0]).sin() + 0.002 * (0.82 * t[0]).cos()).powi(2)
        };
        let x = Mat::from_vec(370, 5, rng.uniform_vec(-2.2, 2.2, 370 * 5));
        let mut y: Vec<_> = x.row_iter().map(law).collect();
        let model = propose(&x, &y).unwrap();
        let test = Mat::from_vec(145, 5, rng.uniform_vec(-4., 4., 145 * 5));
        let expected: Vec<_> = test.row_iter().map(law).collect();
        assert!(fvu(&Columns::new(&test).eval(&model), &expected).unwrap() < 1e-20, "{model}");
        y[201] += 0.4;
        assert!(propose(&x, &y).is_none());
    }
}
