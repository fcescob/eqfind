use eqfind_core::linalg::{all_finite, axpy, dot, max_abs, mean, norm};
use eqfind_core::{Expr, Mat};

const MAX: usize = 128;
const SIZE: usize = 9;

struct Axis {
    values: Vec<f64>,
    z: Expr,
}

impl Axis {
    fn new(x: &Mat, j: usize) -> Option<Self> {
        let mut values = x.col(j);
        let (lo, hi) = values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &t| (l.min(t), h.max(t)));
        let center = lo.midpoint(hi);
        let scale = 0.5 * (hi - lo);
        if !(scale > 1e-10 * center.abs().max(1e-20)) {
            return None;
        }
        for v in &mut values {
            *v = (*v - center) / scale;
        }
        Some(Self { values, z: (Expr::sym(j) - Expr::float(center)) / Expr::float(scale) })
    }
}

#[derive(Clone, Copy)]
struct Shape {
    center: f64,
    width: f64,
    power: usize,
}

struct Fit {
    loss: f64,
    risk: f64,
    step: [f64; 2],
    beta: [f64; SIZE],
    shape: Shape,
}

struct Profile<'a> {
    u: Option<&'a Axis>,
    v: &'a Axis,
    target: &'a [f64],
    degree: usize,
}

impl Profile<'_> {
    fn fit(&self, shape: Shape) -> Option<Fit> {
        let n = self.target.len();
        let mut q = [[0.; MAX]; SIZE];
        let mut upper = [[0.; SIZE]; SIZE];
        let mut beta = [0.; SIZE];
        let mut tail = [0.; MAX];
        let r = &mut tail[..n];
        r.copy_from_slice(self.target);
        let mut leverage = [0.; MAX];
        let mut location = [0.; MAX];
        let mut width = [0.; MAX];
        let (dc, dw) = (&mut location[..n], &mut width[..n]);
        let count = self.degree + 1 + self.u.is_some() as usize * self.degree;
        for (i, &v) in self.v.values.iter().enumerate() {
            let t = (v - shape.center) / shape.width;
            let a = if shape.power == 4 { t * t * t } else { t };
            let inv = if shape.power == 0 { 1. } else { 1. / (1. + a * t) };
            q[0][i] = inv;
            let grad = shape.power as f64 * a * inv;
            dc[i] = grad / shape.width;
            dw[i] = grad * t;
            let mut s = inv;
            for col in &mut q[1..=self.degree] {
                s *= v;
                col[i] = s;
            }
            if let Some(u) = self.u {
                let mut s = inv;
                for col in &mut q[self.degree + 1..count] {
                    s *= u.values[i];
                    col[i] = s;
                }
            }
        }
        for j in 0..count {
            let (done, todo) = q.split_at_mut(j);
            let v = &mut todo[0][..n];
            for (i, col) in done.iter().enumerate() {
                let w = dot(v, &col[..n]);
                upper[i][j] = w;
                axpy(-w, &col[..n], v);
            }
            let size = norm(v);
            if !(size > 1e-8) {
                return None;
            }
            upper[j][j] = size;
            for (t, h) in v.iter_mut().zip(&mut leverage) {
                *t /= size;
                *h += *t * *t;
            }
            beta[j] = dot(v, r);
            axpy(-beta[j], v, r);
        }
        let loss = dot(r, r);
        if loss > 0.28 {
            return None;
        }
        let mut step = [0.; 2];
        if shape.power > 0 {
            for i in 0..n {
                let p = self.target[i] - r[i];
                dc[i] *= p;
                dw[i] *= p;
            }
            for z in &q[..count] {
                axpy(-dot(&z[..n], dc), &z[..n], dc);
                axpy(-dot(&z[..n], dw), &z[..n], dw);
            }
            let ll = dot(dc, dc);
            if !(ll > 1e-14) {
                return None;
            }
            let t = dot(dc, dw) / ll;
            axpy(-t, dc, dw);
            let ww = dot(dw, dw);
            if !(ww > 1e-14) {
                return None;
            }
            step[1] = dot(r, dw) / ww;
            step[0] = dot(r, dc) / ll - t * step[1];
            for i in 0..n {
                leverage[i] += dc[i].powi(2) / ll + dw[i].powi(2) / ww;
            }
        }
        let mut risk = 0.;
        for (v, &h) in r.iter().zip(&leverage) {
            if h >= 1. - 1e-8 {
                return None;
            }
            risk += (v / (1. - h)).powi(2);
        }
        if !risk.is_finite() {
            return None;
        }
        for i in (0..count).rev() {
            beta[i] = (beta[i] - dot(&upper[i][i + 1..count], &beta[i + 1..count])) / upper[i][i];
        }
        Some(Fit { loss, risk, step, beta, shape })
    }

    fn refine(&self, mut trial: Fit) -> Fit {
        for _ in 0..12 {
            let mut step = trial.step;
            let prev = trial.loss;
            for _ in 0..5 {
                let mut s = trial.shape;
                s.center = (s.center + step[0]).clamp(-1.5, 1.5);
                s.width = (s.width * step[1].clamp(-1., 1.).exp()).clamp(0.02, 6.);
                if let Some(next) = self.fit(s)
                    && next.loss < trial.loss
                {
                    trial = next;
                    break;
                }
                step = step.map(|z| 0.5 * z);
            }
            if prev - trial.loss <= 1e-8 * prev {
                break;
            }
        }
        trial
    }

    fn search(&self, peak: bool) -> Option<Fit> {
        if !peak {
            return self.fit(Shape { center: 0., width: 1., power: 0 });
        }
        let mut best: [Option<Fit>; 2] = [None, None];
        for width in [0.09, 0.25, 0.6, 1.2] {
            for j in -4..=4 {
                let shape = Shape { center: 0.25 * j as f64, width, power: self.degree };
                if let Some(fit) = self.fit(shape) {
                    if best[0].as_ref().is_none_or(|old| fit.risk < old.risk) {
                        best[1] = best[0].take();
                        best[0] = Some(fit);
                    } else if best[1].as_ref().is_none_or(|old| fit.risk < old.risk) {
                        best[1] = Some(fit);
                    }
                }
            }
        }
        best.into_iter().flatten().map(|seed| self.refine(seed)).min_by(|a, b| a.risk.total_cmp(&b.risk))
    }

    fn emit(&self, fit: &Fit, unit: f64, mu: f64) -> Expr {
        let poly = |z: &Expr, c: &[f64]| c.iter().rev().fold(Expr::zero(), |a, &k| a * z + Expr::float(k));
        let d = self.degree;
        let mut top = poly(&self.v.z, &fit.beta[..=d]);
        if let Some(u) = self.u {
            top = top + &u.z * poly(&u.z, &fit.beta[d + 1..=2 * d]);
        }
        let s = fit.shape;
        let den = if s.power == 0 { Expr::one() } else { Expr::one() + ((&self.v.z - Expr::float(s.center)) / Expr::float(s.width)).powi(s.power as i64) };
        Expr::float(mu) + Expr::float(unit) * top / den
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(24..=MAX).contains(&n) || !(1..=4).contains(&d) || n != y.len() || max_abs(x.as_slice()) > 1e20 {
        return None;
    }
    let axes: Vec<_> = (0..d).filter_map(|j| Axis::new(x, j)).collect();
    let mu = mean(y);
    let mut target: Vec<_> = y.iter().map(|a| a - mu).collect();
    let unit = norm(&target);
    if !unit.is_normal() || !mu.is_finite() {
        return None;
    }
    for t in &mut target {
        *t /= unit;
    }
    let mut winner = None;
    let mut best = 0.10;
    for (j, v) in axes.iter().enumerate() {
        for (i, axis) in axes.iter().enumerate() {
            let u = (i != j).then_some(axis);
            for degree in [2, 4] {
                let profile = Profile { u, v, target: &target, degree };
                for peak in [false, true] {
                    if !peak && i > j {
                        continue;
                    }
                    let Some(fit) = profile.search(peak) else { continue };
                    let df = degree * (1 + usize::from(u.is_some())) + 2 * usize::from(peak);
                    let risk = fit.risk * (2. * df as f64 / n as f64).exp();
                    if risk < best && all_finite(&fit.beta) {
                        best = risk;
                        winner = Some((Profile { u, v, target: &target, degree }, fit));
                    }
                }
            }
        }
    }
    let (profile, fit) = winner?;
    Some(profile.emit(&fit, unit, mu))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn shifted_peak_has_a_positive_denominator_even_off_sample() {
        let mut rng = Generator::new(524);
        let x = Mat::from_vec(380, 3, rng.uniform_vec(-3., 3., 1140));
        let law = |r: &[f64]| -0.75 + (1.2 * (r[2] - 0.2).powi(4) - 2. * r[1] + 0.51 * r[1].powi(3)) / (2.85 + (r[1] + 0.63).powi(4));
        let train = x.slice_rows(0, 84);
        let y: Vec<_> = train.row_iter().map(|r| law(r) + 0.07 * rng.standard_normal()).collect();
        let expr = propose(&train, &y).unwrap();
        let test = x.slice_rows(84, 380);
        let expected: Vec<_> = test.row_iter().map(law).collect();
        assert!(fvu(&values(&expr, &test), &expected).unwrap() < 0.003, "{expr}");
        assert!(eqfind_certify::enclose(&expr, &eqfind_certify::input_box(&[(-10., 10.); 3]), 24).is_some());
    }
}
