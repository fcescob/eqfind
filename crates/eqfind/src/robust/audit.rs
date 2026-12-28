use eqfind_core::Mat;
use eqfind_core::linalg::{all_finite, dot, norm, svd};

fn log_gamma_half(n: usize) -> f64 {
    let mut acc = if n % 2 == 1 { 0.5 * std::f64::consts::PI.ln() } else { 0. };
    for i in (1 + (1 - n % 2)..n).step_by(2) {
        acc += (0.5 * i as f64).ln();
    }
    acc
}

fn fraction(a: f64, b: f64, x: f64) -> Option<f64> {
    let floor = |v: f64| if v.abs() < 1e-280 { 1e-280_f64.copysign(v) } else { v };
    let mut c = 1.;
    let mut d = 1. / floor(1. - (a + b) * x / (a + 1.));
    let mut f = d;
    for i in 1..=512 {
        let m = i as f64;
        let k = a + 2. * m;
        let mut delta = 1.;
        for numerator in [m * (b - m) * x / ((k - 1.) * k), -(a + m) * (a + b + m) * x / (k * (k + 1.))] {
            c = floor(1. + numerator / c);
            d = 1. / floor(1. + numerator * d);
            delta = c * d;
            f *= delta;
        }
        if (delta - 1.).abs() < 4. * f64::EPSILON {
            return f.is_finite().then_some(f);
        }
    }
    None
}

pub(crate) fn multiplier(k: usize, df: usize, alpha: f64) -> Option<f64> {
    if !(alpha > 0. && alpha < 1.) || k == 0 || df == 0 {
        return None;
    }
    let (a, b) = (0.5 * df as f64, 0.5 * k as f64);
    let ln_norm = log_gamma_half(k + df) - log_gamma_half(df) - log_gamma_half(k);
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..96 {
        let x = (lo + hi) * 0.5_f64;
        if x == lo || x == hi {
            break;
        }
        let scale = (ln_norm + a * x.ln() + b * (-x).ln_1p()).exp();
        let prob = if x < (a + 1.) / (a + b + 2.) { scale * fraction(a, b, x)? / a } else { 1. - scale * fraction(b, a, 1. - x)? / b };
        if !prob.is_finite() {
            return None;
        }
        if prob < alpha {
            lo = x;
        } else {
            hi = x;
        }
    }
    (lo > 0.).then(|| ((1. - lo) / lo).sqrt())
}

#[derive(Clone, Debug)]
pub struct Audit {
    pub weights: Vec<f64>,
    pub rank: usize,
    pub radius: f64,
    pub guaranteed_gain: f64,
    pub possible_gain: f64,
    pub standalone: Option<usize>,
}

impl Audit {
    pub fn stop(&self, min_mse_gain: f64) -> bool {
        self.possible_gain <= min_mse_gain
    }
}

pub fn assess(residual: &[f64], directions: &Mat, alpha: f64) -> Option<Audit> {
    let (n, d) = directions.shape();
    if n == 0 || d == 0 || n != residual.len() || !directions.is_finite() || !all_finite(residual) || !(0. < alpha && alpha < 1.) {
        return None;
    }
    let mut scale = Vec::with_capacity(d);
    let mut normalized = directions.clone();
    for j in 0..d {
        let size = norm(&directions.col(j));
        scale.push(size);
        if size > 0. {
            for i in 0..n {
                normalized[(i, j)] /= size;
            }
        }
    }
    if !all_finite(&scale) {
        return None;
    }
    let factors = svd(&normalized).ok()?;
    let rank = factors.s.iter().take_while(|&&s| s > 1e-10 * factors.s[0]).count();
    let mut weights = vec![0.; d];
    if rank == 0 {
        return Some(Audit { weights, rank, radius: 0., guaranteed_gain: 0., possible_gain: 0., standalone: None });
    }
    let multiplier = multiplier(rank, n - rank, alpha)?;
    let mut coeff = factors.u.tmatvec(residual);
    coeff[rank..].fill(0.);
    let length = norm(&coeff);
    let mut error = factors.u.matvec(&coeff);
    for (v, y) in error.iter_mut().zip(residual) {
        *v -= y;
    }
    let radius = multiplier * norm(&error);
    let gain = (length - radius).max(0.);
    let possible_gain = ((length + radius) / (n as f64).sqrt()).powi(2);
    if !possible_gain.is_finite() {
        return None;
    }
    let mut standalone = None;
    let mut best = 0.;
    if gain > 0. {
        for (c, &s) in coeff[..rank].iter_mut().zip(&factors.s) {
            *c = (*c / s) * (gain / length);
        }
        weights = factors.vt.tmatvec(&coeff);
        for (j, w) in weights.iter_mut().enumerate() {
            let size = scale[j];
            if size == 0. {
                *w = 0.;
                continue;
            }
            *w /= size;
            if rank == factors.s.len() {
                let lower = 2. * dot(&normalized.col(j), residual) - size - 2. * radius;
                if lower > 0. && lower * size > best {
                    best = lower * size;
                    standalone = Some(j);
                }
            }
        }
        if !all_finite(&weights) {
            return None;
        }
    }
    let guaranteed_gain = if let Some(j) = standalone {
        weights.fill(0.);
        weights[j] = 1.;
        best / n as f64
    } else {
        (gain / (n as f64).sqrt()).powi(2)
    };
    Some(Audit { weights, rank, radius, possible_gain, guaranteed_gain, standalone })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_and_fisher_quantiles() {
        assert!((multiplier(1, 10, 0.05).unwrap() * 10_f64.sqrt() - 2.22813885196494).abs() < 2e-10);
        assert!((multiplier(2, 20, 0.05).unwrap().powi(2) * 10. - 3.49282847673563).abs() < 1e-10);
    }

    #[test]
    fn misspecification_and_duplicates_do_not_buy_independent_votes() {
        let x = Mat::from_fn(16, 2, |i, j| if i % 2 == 0 { 1. + j as f64 } else { -1. - j as f64 });
        let unresolved = assess(&[7.; 16], &x, 0.05).unwrap();
        assert_eq!(unresolved.weights, [0., 0.]);
        let good = assess(&x.col(1), &x, 0.05).unwrap();
        assert_eq!(good.rank, 1);
        assert!((good.guaranteed_gain - 4.).abs() < 1e-11);
        assert!(good.stop(4.01));
        assert!(!good.stop(3.9));
        assert!(x.matvec(&good.weights).iter().zip(x.col(1)).all(|(a, b)| (a - b).abs() < 1e-11));
    }
}
