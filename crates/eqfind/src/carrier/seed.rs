use super::*;

impl Data {
    pub(super) fn tones(&self) -> Vec<(usize, f64)> {
        let n = self.y.len();
        let mut y: Vec<_> = self.y.iter().map(|t| t / (0.75 + t * t)).collect();
        let (q, _) = qr(&self.x);
        axpy(-1., &q.matvec(&q.tmatvec(&y)), &mut y);
        let energy = 0.5 * n as f64 * dot(&y, &y);
        if !energy.is_normal() {
            return Vec::new();
        }
        let mut trials = Vec::new();
        for j in 1..self.x.cols() {
            let x = self.x.col(j);
            let (lo, hi) = x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
            if hi - lo < 1e-6 {
                continue;
            }
            let delta = std::f64::consts::FRAC_PI_2 / (hi - lo);
            let mut s = [0.; 128];
            let mut c = [0.; 128];
            for (&v, &t) in x.iter().zip(&y) {
                let (u, w) = (delta * v).sin_cos();
                let (mut a, mut b) = (0., t);
                for i in 1..128 {
                    (a, b) = (a * w + b * u, b * w - a * u);
                    s[i] += a;
                    c[i] += b;
                }
            }
            let power = |k: usize| s[k] * s[k] + c[k] * c[k];
            let k = (4..128).max_by(|&i, &j| power(i).total_cmp(&power(j))).unwrap();
            if power(k) > 0.08 * energy {
                trials.push((power(k), j, delta * k as f64));
            }
        }
        trials.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        trials.into_iter().take(3).filter_map(|(_, j, w)| Some((j, self.refine(j, w)?))).collect()
    }

    fn refine(&self, axis: usize, initial: f64) -> Option<f64> {
        let x = self.x.col(axis);
        let n = x.len();
        let mut a = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.,
            1 => (x[i] * initial).sin(),
            _ => (x[i] * initial).cos(),
        });
        let mut residual = self.y.iter().map(|t| t.clamp(-2.5, 2.5)).collect::<Vec<_>>();
        let b = regress(&mut a, &residual, true)?;
        let mut p = [initial, b[0], b[1], b[2]];
        let mut jac = Mat::zeros(n, 4);
        for width in [1., 0.1] {
            let cost = |p: [f64; 4]| {
                x.iter()
                    .zip(&self.y)
                    .map(|(x, y)| {
                        let (s, c) = (x * p[0]).sin_cos();
                        ((p[1] + p[2] * s + p[3] * c - y) / width).powi(2).ln_1p()
                    })
                    .sum::<f64>()
            };
            for _ in 0..15 {
                for (i, &v) in x.iter().enumerate() {
                    let (s, c) = (v * p[0]).sin_cos();
                    let r = self.y[i] - (p[1] + p[2] * s + p[3] * c);
                    let w = 1. / (1. + (r / width).powi(2)).sqrt();
                    jac.row_mut(i).copy_from_slice(&[w * v * (p[2] * c - p[3] * s), w, w * s, w * c]);
                    residual[i] = w * r;
                }
                let step = regress(&mut jac, &residual, true)?;
                if max_abs(&step) < 1e-8 {
                    break;
                }
                let loss = cost(p);
                let t = (0..6).map(|i| std::array::from_fn(|j| p[j] + step[j] * 0.5_f64.powi(i))).find(|&v| cost(v) < loss);
                if let Some(next) = t {
                    p = next;
                } else {
                    break;
                }
            }
        }
        Some(p[0])
    }

    fn divisor(&self, wave: &[(f64, f64)], p: &Mat, mut bank: Mat) -> Option<(f64, Vec<f64>)> {
        let m = p.cols();
        let span = Mat::from_fn(p.rows(), 3 * m, |i, j| {
            p[(i, j % m)]
                * match j / m {
                    0 => 1.,
                    1 => wave[i].0,
                    _ => wave[i].1,
                }
        });
        let (q, r) = qr(&span);
        if (0..span.cols()).any(|j| r[(j, j)].abs() < 1e-11) {
            return None;
        }
        let cols = bank.cols();
        for (row, y) in bank.as_mut_slice().chunks_exact_mut(cols).zip(&self.y) {
            for z in row {
                *z *= y;
            }
        }
        let proj = q.matmul(&q.t_matmul(&bank));
        axpy(-1., proj.as_slice(), bank.as_mut_slice());
        let s = svd(&bank).ok()?;
        let gap = s.s[cols - 1] / s.s[cols - 2];
        gap.is_finite().then(|| (gap, s.vt.row(cols - 1).to_vec()))
    }

    pub(super) fn starts(&self, axis: usize, w: f64) -> Vec<State> {
        let (n, d) = self.x.shape();
        let wave: Vec<_> = self.x.col_iter(axis).map(|t| (w * t).sin_cos()).collect();
        let terms: Vec<_> = (0..d).flat_map(|j| (j..d).map(move |k| (j, k))).collect();
        let h = Mat::from_fn(n, terms.len(), |i, j| self.x[(i, terms[j].0)] * self.x[(i, terms[j].1)]);
        let Some((_, coef)) = self.divisor(&wave, &h, h.clone()) else { return Vec::new() };
        let Some(key) = (d..coef.len()).filter(|&j| terms[j].0 != terms[j].1).max_by(|&j, &k| coef[j].abs().total_cmp(&coef[k].abs())) else {
            return Vec::new();
        };
        let (left, right) = terms[key];
        let mut candidates = Vec::new();
        for additive in [left, right] {
            let num =
                Mat::from_fn(n, 2 * terms.len() - d, |i, j| if j < terms.len() { h[(i, j)] } else { self.x[(i, additive)] * h[(i, j - terms.len() + d)] });
            let den = Mat::from_fn(n, 2 * d - 1, |i, j| if j < d { self.x[(i, j)] } else { self.x[(i, additive)] * self.x[(i, j - d + 1)] });
            let Some((gap, b)) = self.divisor(&wave, &num, den) else { continue };
            if gap < 0.4
                && let Some(s) = self.initialize(&wave, w, axis, additive, &b)
            {
                candidates.push((gap, s));
            }
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        candidates.into_iter().map(|t| t.1).collect()
    }

    fn initialize(&self, wave: &[(f64, f64)], w: f64, phase: usize, additive: usize, b: &[f64]) -> Option<State> {
        let (n, h) = self.x.shape();
        let d = h - 1;
        let pivot = (1..h).filter(|&i| i != additive).max_by(|&i, &j| b[d + i].abs().total_cmp(&b[d + j].abs()))?;
        let scale = b[d + pivot];
        if scale.abs() < 1e-6 {
            return None;
        }
        let delta = b[pivot] / scale;
        let mut coef = vec![(b[additive] - delta * b[d + additive]) / scale];
        coef.extend(b[h..].iter().map(|v| v / scale));
        let den = self.x.matvec(&coef);
        coef.remove(pivot);
        let m = h + d;
        let mut a = Mat::zeros(n, 3 * m + 1);
        for i in 0..n {
            let x = self.x.row(i);
            let row = a.row_mut(i);
            row[0] = den[i] / (x[additive] + delta);
            for j in 0..m {
                let v = if j < h {
                    den[i] * x[j]
                } else {
                    let k = j - h;
                    x[k + usize::from(k >= pivot)]
                };
                row[1 + j] = v;
                row[1 + j + m] = v * wave[i].0;
                row[1 + j + 2 * m] = v * wave[i].1;
            }
        }
        let target: Vec<_> = self.y.iter().zip(&den).map(|(t, u)| t * u).collect();
        let v = regress(&mut a, &target, true)?;
        let (f, quadratures) = v[1..].split_at(m);
        let (g, k) = quadratures.split_at(m);
        let amp = dot(&f[1..], &f[1..]);
        let p = dot(&f[1..], &g[1..]) / amp;
        let q = dot(&f[1..], &k[1..]) / amp;
        let intercept = (p * g[0] + q * k[0]) / (p * p + q * q);
        let mut c = vec![w, delta, v[0], f[0] - intercept, p, q];
        c.extend(coef);
        c.push(intercept);
        c.extend_from_slice(&f[1..]);
        all_finite(&c).then_some(State { chart: Chart { phase, additive, pivot, weak: None }, c })
    }
}
