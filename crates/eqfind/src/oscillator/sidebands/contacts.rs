use super::*;

const INNER: usize = MAIN * 3;

struct Kernel {
    step: f64,
    response: Vec<[f32; MAIN]>,
    contact: Vec<Vec<(usize, f32)>>,
}

impl Kernel {
    fn new(x: &[f64], y: &[f64], scale: f64) -> Option<Self> {
        let step = PI / (10. * max_abs(x));
        if !step.is_normal() {
            return None;
        }
        let n = x.len();
        let mut response = Vec::with_capacity(n);
        let mut contact: Vec<_> = (0..INNER).map(|_| Vec::with_capacity(n / 5)).collect();
        let mut weight = [0.; INNER];
        let mut average = [0f32; MAIN];
        for (i, &v) in x.iter().enumerate() {
            let t = step * v / 3.;
            let (s, c) = t.sin_cos();
            let (mut a, mut b) = (8. * t).sin_cos();
            for k in 0..INNER {
                if a.abs() < 0.27 {
                    let w = (-0.5 * (a / 0.065).powi(2)).exp();
                    contact[k].push((i, w as f32));
                    weight[k] += w * w;
                }
                (a, b) = (a * c + b * s, b * c - a * s);
            }
            let (s, c) = (v * step).sin_cos();
            let (mut a, mut b) = (4. * step * v).sin_cos();
            let target = y[i] / scale;
            let mut row = [0.; MAIN];
            for (p, mean) in row.iter_mut().zip(&mut average) {
                let error = (b - target) / 0.36;
                *p = (-0.5 * error * error).exp() as f32;
                *mean += *p;
                (a, b) = (a * c + b * s, b * c - a * s);
            }
            response.push(row);
        }
        for v in &mut average {
            *v /= n as f32;
        }
        for row in &mut response {
            for (p, t) in row.iter_mut().zip(&average) {
                *p -= t;
            }
        }
        for (column, t) in contact.iter_mut().zip(weight) {
            let scale = t.max(1.).sqrt().recip() as f32;
            for (_, v) in column {
                *v *= scale;
            }
        }
        Some(Self { step, response, contact })
    }

    fn strongest(&self, other: &Self, phase: usize, numerator: usize) -> Option<Seed> {
        let mut best = 1.92;
        let mut seed = None;
        for (k, links) in other.contact.iter().enumerate() {
            let mut line = [0f32; MAIN];
            for &(i, w) in links {
                for (value, t) in line.iter_mut().zip(&self.response[i]) {
                    *value += w * t;
                }
            }
            for (j, &quality) in line.iter().enumerate() {
                if quality > best {
                    best = quality;
                    let base = self.step * (j + 4) as f64;
                    let inner = other.step * (k + 8) as f64 / 3.;
                    seed = Some(Seed { phase, numerator, base, inner, shift: 0., merit: quality.into() });
                }
            }
        }
        seed
    }
}

pub(super) fn candidates(panel: &Panel) -> Option<Vec<Seed>> {
    let d = panel.cols.dimension();
    let banks = (0..d).map(|j| Kernel::new(panel.cols.col(j), panel.y, panel.peak)).collect::<Option<Vec<_>>>()?;
    let mut seeds = Vec::new();
    for (phase, x) in banks.iter().enumerate() {
        for (numerator, y) in banks.iter().enumerate() {
            if phase != numerator
                && let Some(seed) = x.strongest(y, phase, numerator)
            {
                seeds.push(seed);
            }
        }
    }
    seeds.sort_unstable_by(|a, b| b.merit.total_cmp(&a.merit));
    Some(seeds)
}
