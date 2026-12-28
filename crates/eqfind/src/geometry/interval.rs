use super::Rational;
use eqfind_linalg::{axpy, dot, max_abs};

const MAX: usize = 2 * 2 * (3 + 1);
const ROUND: f64 = 256. * f64::EPSILON;
type Row = [f64; MAX];

struct Basis {
    z: Row,
    ray: [Row; MAX],
    cost: Row,
}

impl Basis {
    fn new(n: usize) -> Self {
        let mut basis = Self { z: [0.; MAX], ray: [[0.; MAX]; MAX], cost: [1.; MAX] };
        for (j, row) in basis.ray[..n].iter_mut().enumerate() {
            row[j] = 1.;
        }
        basis
    }

    fn pivot(&mut self, a: &[f64], gap: f64) -> Option<()> {
        let n = a.len();
        let mut slope = [0.; MAX];
        let mut leave = None;
        let (mut price, mut largest) = (f64::INFINITY, 0.);
        for (j, s) in slope[..n].iter_mut().enumerate() {
            let ray = &self.ray[j][..n];
            *s = dot(a, ray);
            if *s > 32. * f64::EPSILON * max_abs(ray) {
                let ratio = self.cost[j] / *s;
                if ratio < price || (ratio == price && *s > largest) {
                    leave = Some(j);
                    price = ratio;
                    largest = *s;
                }
            }
        }
        let k = leave?;
        let mut axis = [0.; MAX];
        for (v, &r) in axis[..n].iter_mut().zip(&self.ray[k]) {
            *v = r / slope[k];
        }
        axpy(gap, &axis[..n], &mut self.z[..n]);
        for (j, &s) in slope[..n].iter().enumerate() {
            if j != k && s != 0. {
                axpy(-s, &axis[..n], &mut self.ray[j][..n]);
                self.cost[j] = (self.cost[j] - s * price).max(0.);
            }
        }
        self.ray[k] = axis;
        self.cost[k] = price;
        Some(())
    }
}

fn at(c: &[f64], u: f64) -> f64 {
    c.iter().rev().fold(0., |v, &a| v.mul_add(u, a))
}

pub(super) fn fit(u: &[f64], lower: &[f64], upper: &[f64], degree: usize) -> Option<Rational> {
    if u.is_empty() || u.len() != lower.len() || u.len() != upper.len() || lower.iter().zip(upper).any(|(l, h)| l > h) {
        return None;
    }
    let m = degree + 1;
    let d = 2 * m;
    let n = 2 * d;
    let mut basis = Basis::new(n);
    for _ in 0..256 {
        let mut coeff = [0.; MAX / 2];
        for (j, c) in coeff[..d].iter_mut().enumerate() {
            *c = basis.z[j] - basis.z[d + j];
        }
        let (p, q) = coeff[..d].split_at(m);
        let mut gap = ROUND;
        let mut plane = (0., 0., 0.);
        let mut offer = |loss: f64, x, a, b| {
            if loss > gap {
                gap = loss;
                plane = (x, a, b);
            }
        };
        if degree == 1 {
            for x in [-1., 1.] {
                offer(1. - at(q, x), x, 0., 1.);
            }
        }
        for ((&x, &lo), &hi) in u.iter().zip(lower).zip(upper) {
            let (v, w) = (at(p, x), at(q, x));
            if degree > 1 {
                offer(1. - w, x, 0., 1.);
            }
            let tol = ROUND * (v.abs() + w.abs());
            if lo * w - v > tol {
                offer(lo * w - v, x, 1., -lo);
            }
            if v - hi * w > tol {
                offer(v - hi * w, x, -1., hi);
            }
        }
        if gap == ROUND {
            let law = Rational { p: p.to_vec(), q: q.to_vec() };
            if !coeff[..d].iter().all(|c| c.is_finite()) || (degree == 1 && q[0] <= q[1].abs()) {
                return None;
            }
            for ((&x, &lo), &hi) in u.iter().zip(lower).zip(upper) {
                let y = law.eval(x);
                let tol = 2. * ROUND * (1. + y.abs());
                if at(q, x) <= 0. || !y.is_finite() || y < lo - tol || y > hi + tol {
                    return None;
                }
            }
            return Some(law);
        }

        let mut row = [0.; MAX];
        let (j, &z) = basis.z[..n].iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1))?;
        if -z > gap {
            row[j] = 1.;
            gap = -z;
        } else {
            let (x, a, b) = plane;
            let mut power = 1.;
            for k in 0..m {
                row[k] = a * power;
                row[m + k] = b * power;
                power *= x;
            }
            for k in 0..d {
                row[d + k] = -row[k];
            }
        }
        basis.pivot(&row[..n], gap)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn irregular_bounded_readings_recover_a_fraction() {
        let u = [0.89, -0.73, 0.12, -0.28, 0.44, -0.94, 0.05, 0.89];
        let truth = |x: f64| (0.08 + 0.58 * x) / (1. + 0.34 * x);
        let mut y = u.map(truth);
        for (i, v) in y.iter_mut().enumerate() {
            *v += if i % 2 == 0 { 0.0007 } else { -0.0007 };
        }
        let law = fit(&u, &y.map(|v| v - 0.001), &y.map(|v| v + 0.001), 1).unwrap();
        assert!(law.q[0] > law.q[1].abs());
        for (x, v) in u.into_iter().zip(y) {
            assert!((law.eval(x) - v).abs() <= 0.001 + 1e-12);
        }
        for x in [-0.8, -0.45, 0., 0.7] {
            assert!((law.eval(x) - truth(x)).abs() < 0.004);
        }
    }

    #[test]
    fn affine_denominator_must_stay_positive_beyond_the_samples() {
        let u = [-0.6, 0., 0.35, 0.5];
        let y = u.map(|x| 0.1 / (0.7 - x));
        assert!(fit(&u, &y, &y, 1).is_none());
    }

    #[test]
    fn a_quadratic_can_change_sign_in_an_unsampled_gap() {
        let u = [0.62, -1., 0.38, -0.8, 0.91, -0.44, 0.73];
        let y = u.map(|x| 0.04 / (x * x - 0.08));
        let law = fit(&u, &y, &y, 2).unwrap();
        for (x, v) in u.into_iter().zip(y) {
            assert!(at(&law.q, x) > 0.);
            assert!((law.eval(x) - v).abs() < 1e-12);
        }
    }

    #[test]
    fn a_common_zero_cannot_hide_incompatible_replicates() {
        let u = [0., 0.5, -0.7, 0.5];
        assert!(fit(&u, &[-0.1, 0.3, -0.5, 0.6], &[0.1, 0.4, -0.2, 0.7], 3).is_none());
        assert!(fit(&[0.], &[0.2], &[0.1], 1).is_none());
    }
}
