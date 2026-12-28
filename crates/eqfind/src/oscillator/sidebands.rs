use super::*;
mod contacts;
mod odd;

const MAIN: usize = 224;
const SIDE: usize = 768;

struct Spectrum {
    basis: Mat,
    response: Mat,
    step: f64,
}

impl Spectrum {
    fn new(x: &[f64], y: &[f64], unit: f64) -> Option<Self> {
        let step = PI / (10. * max_abs(x));
        if !step.is_normal() {
            return None;
        }
        let n = x.len();
        let mut wave = Mat::zeros(SIDE, n);
        let mut response = Mat::zeros(2 * MAIN, n);
        for (i, t) in x.iter().enumerate() {
            let (s, c) = (t * step).sin_cos();
            let (mut a, mut b) = (3. * step * t).sin_cos();
            for k in 0..SIDE {
                (a, b) = (a * c + b * s, b * c - a * s);
                wave[(k, i)] = b;
                if k < MAIN {
                    response[(MAIN + k, i)] = a;
                }
            }
        }
        for row in wave.as_mut_slice().chunks_exact_mut(n).chain(response.as_mut_slice()[n * MAIN..].chunks_exact_mut(n)) {
            let center = mean(row);
            for t in &mut *row {
                *t -= center;
            }
            let scale = norm(row);
            if scale < 1e-8 {
                return None;
            }
            for t in row {
                *t /= scale;
            }
        }
        response.as_mut_slice()[..n * MAIN].copy_from_slice(&wave.as_slice()[..n * MAIN]);
        for row in response.as_mut_slice().chunks_exact_mut(n) {
            for (p, t) in row.iter_mut().zip(y) {
                *p *= t / unit;
            }
        }
        Some(Self { basis: wave.t(), response, step })
    }
}

#[derive(Clone, Copy)]
struct Seed {
    phase: usize,
    numerator: usize,
    base: f64,
    inner: f64,
    shift: f64,
    merit: f64,
}

impl Panel<'_> {
    fn seeds(&self) -> Option<Vec<Seed>> {
        let d = self.cols.dimension();
        let spec = (0..d).map(|j| Spectrum::new(self.cols.col(j), self.y, self.peak)).collect::<Option<Vec<_>>>()?;
        let count = self.y.len() / 14;
        let mut contacts: Vec<_> = (0..self.y.len()).collect();
        let mut seeds = Vec::new();
        for (phase, x) in spec.iter().enumerate() {
            for (numerator, y) in spec.iter().enumerate() {
                if phase == numerator {
                    continue;
                }
                let lines = x.response.matmul(&y.basis);
                let mut best = 0.024;
                let mut index = None;
                for i in 0..MAIN {
                    for (j, (&a, &b)) in lines.row(i).iter().zip(lines.row(MAIN + i)).enumerate() {
                        let score = a * a + b * b;
                        if score > best {
                            best = score;
                            index = Some((i, j, (-b).atan2(a)));
                        }
                    }
                }
                let Some((i, j, angle)) = index else { continue };
                let base = x.step * (i + 4) as f64;
                let side = y.step * (j + 4) as f64;
                for k in 1..=4 {
                    let inner = side / (2 * k) as f64;
                    let gap: Vec<_> = self.cols.col(numerator).iter().map(|u| (u * inner).sin().abs()).collect();
                    contacts.select_nth_unstable_by(count, |&a, &b| gap[a].total_cmp(&gap[b]));
                    let mut seed = Seed { phase, numerator, base, inner, shift: 0., merit: 0. };
                    for shift in [0., angle, angle + PI] {
                        let error = contacts[..count]
                            .iter()
                            .map(|&i| {
                                let v = (base * self.cols.col(phase)[i] + shift).cos();
                                (self.y[i] / self.peak - v).powi(2).min(0.81)
                            })
                            .sum::<f64>();
                        let merit = best / (1. + 8. * error / count as f64);
                        if merit > seed.merit {
                            seed.shift = shift;
                            seed.merit = merit;
                        }
                    }
                    if seed.merit > 0.009 {
                        seeds.push(seed);
                    }
                }
            }
        }
        seeds.sort_unstable_by(|a, b| b.merit.total_cmp(&a.merit));
        Some(seeds)
    }

    pub(super) fn sidebands(&self) -> Option<Expr> {
        odd::recover(self).or_else(|| self.try_seeds(contacts::candidates(self)?)).or_else(|| self.try_seeds(self.seeds()?))
    }

    fn try_seeds(&self, seeds: Vec<Seed>) -> Option<Expr> {
        for seed in seeds.into_iter().take(6) {
            for k in 0..self.cols.dimension() {
                if k == seed.phase || k == seed.numerator {
                    continue;
                }
                let scan = Scan { seed, denominator: k, panel: self };
                if let Some(p) = scan.search()
                    && let Some(law) = scan.refine(p)
                {
                    return Some(law);
                }
            }
        }
        None
    }
}

struct Scan<'a> {
    panel: &'a Panel<'a>,
    seed: Seed,
    denominator: usize,
}

type Params = [f64; 6];

impl Scan<'_> {
    fn search(&self) -> Option<Params> {
        let Seed { phase, numerator, base, inner, shift, .. } = self.seed;
        let x = self.panel.cols.col(phase);
        let y = self.panel.cols.col(numerator);
        let z = self.panel.cols.col(self.denominator);
        let step = 0.125 / max_abs(z);
        let mut best = 0.24;
        let mut answer = None;
        let n = 96.min(x.len());
        let angles: Vec<_> = (0..n).map(|i| ((base * x[i] + shift).sin_cos(), (inner * y[i]).sin())).collect();
        for j in 1..=512 {
            let rate = step * j as f64;
            let mut cost = [[0.; 2]; 64];
            let mut count = 0;
            for (i, &((s, c), v)) in angles.iter().enumerate() {
                let d = (rate * z[i]).cos();
                if d.abs() < 0.6 {
                    continue;
                }
                count += 1;
                let (u, w) = (v / (8. * d)).sin_cos();
                let t = self.panel.y[i] / self.panel.peak;
                let (mut a, mut b) = (0., 1.);
                for loss in &mut cost {
                    (a, b) = (a * w + b * u, b * w - a * u);
                    loss[0] += (b * c - a * s - t).powi(2);
                    loss[1] += (b * c + a * s - t).powi(2);
                }
            }
            if count < n / 3 {
                continue;
            }
            for (k, v) in cost.iter().enumerate() {
                for (idx, t) in v.iter().enumerate() {
                    if *t < best * count as f64 {
                        best = *t / count as f64;
                        let gain = (k + 1) as f64 * if idx == 0 { 0.125 } else { -0.125 };
                        answer = Some([base, shift, inner, rate, gain, 1.]);
                    }
                }
            }
        }
        answer
    }

    fn refine(&self, mut p: Params) -> Option<Expr> {
        let Seed { phase, numerator, .. } = self.seed;
        let x = self.panel.cols.col(phase);
        let y = self.panel.cols.col(numerator);
        let z = self.panel.cols.col(self.denominator);
        let floors: &[f64] = if self.panel.noisy {
            &[0.65, 0.35, 0.20, 0.12, 0.08, 0.05, 0.03, 0.015, 0.008, 0.004, 0.002, 0.001, 0.]
        } else {
            &[0.65, 0.35, 0.15, 0.05, 0.01, 0.]
        };
        for &floor in floors {
            let rows: Vec<_> = (0..x.len()).filter(|&i| (z[i] * p[3]).cos().abs() >= floor).collect();
            if rows.len() < 12 {
                return None;
            }
            let mut jac = Mat::zeros(rows.len(), 6);
            let mut r = vec![0.; rows.len()];
            for it in 0..14 {
                for (k, &i) in rows.iter().enumerate() {
                    let (u, du) = (p[2] * y[i]).sin_cos();
                    let (dv, v) = (p[3] * z[i]).sin_cos();
                    let (s, c) = (p[0] * x[i] + p[1] + p[4] * u / v).sin_cos();
                    let d = -p[5] * s;
                    jac.row_mut(k).copy_from_slice(&[d * x[i], d, d * p[4] * du * y[i] / v, d * p[4] * u * dv * z[i] / (v * v), d * u / v, c]);
                    r[k] = self.panel.y[i] / self.panel.peak - p[5] * c;
                    if self.panel.noisy && floor < 0.6 {
                        let weight = 1. / (1. + (r[k] / 0.17).powi(2));
                        for t in jac.row_mut(k) {
                            *t *= weight;
                        }
                        r[k] *= weight;
                    }
                }
                if it == 0 && floor < 0.6 && !self.panel.noisy && norm(&r) > 0.1 * (rows.len() as f64).sqrt() {
                    return None;
                }
                let step = regress(&mut jac, &r)?;
                for (t, v) in p.iter_mut().zip(&step) {
                    *t += v;
                }
                if max_abs(&step) < 1e-14 {
                    break;
                }
            }
        }
        if self.panel.noisy {
            let x = Expr::sym(phase);
            let y = Expr::sym(numerator);
            let z = Expr::sym(self.denominator);
            let inner = Expr::float(p[2]) * &y;
            let pole = Expr::float(p[3]) * &z;
            let d = pole.cos();
            let softened = d.powi(2) + Expr::float(1e-18);
            let ratio = inner.sin() * &d / &softened;
            let scale = Expr::float(p[4]);
            let phi = Expr::float(p[0]) * &x + Expr::float(p[1]) + &scale * &ratio;
            let dk = &scale * y * inner.cos() * &d / &softened;
            let dt = scale * z * inner.sin() * pole.sin() / softened;
            let law = diffusion::estimate(self.panel, p[5] * self.panel.peak, phi, false, &[x, Expr::one(), dk, dt, ratio])?;
            return (self.panel.error(&law) < 0.10).then_some(law);
        }
        for f in [constant as fn(f64) -> Expr, Expr::float] {
            let t = f(p[0]) * Expr::sym(phase);
            let u = (f(p[2]) * Expr::sym(numerator)).sin();
            let v = (f(p[3]) * Expr::sym(self.denominator)).cos();
            let shift = if p[1].abs() < 1e-12 { Expr::zero() } else { f(p[1]) };
            let law = f(p[5] * self.panel.peak) * (t + shift + f(p[4]) * u / v).cos();
            if self.panel.error(&law) < 1e-17 {
                return Some(law);
            }
        }
        None
    }
}
