use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{all_finite, lstsq_gelsy, max_abs, median};
use eqfind_core::{Columns, Expr, Mat};
mod spherical;

struct Curve {
    z: Vec<f64>,
    y: Vec<f64>,
    unit: f64,
    axis: Expr,
}

fn fit(a: &mut Mat, y: &[f64]) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if scales.iter().any(|v| !v.is_normal()) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (u, s) in row.iter_mut().zip(&scales) {
            *u /= s;
        }
    }
    let mut res = lstsq_gelsy(a, y, Some(1e-11)).ok()?;
    if res.rank != scales.len() {
        return None;
    }
    for (v, s) in res.x.iter_mut().zip(scales) {
        *v /= s;
    }
    all_finite(&res.x).then_some(res.x)
}

impl Curve {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        if x.cols() != 1 || y.len() < 48 || y.len() != x.rows() {
            return None;
        }
        let unit = max_abs(y);
        if !(1e-60..=1e60).contains(&unit) {
            return None;
        }
        let mut order: Vec<_> = (0..x.rows()).collect();
        order.sort_unstable_by(|&i, &j| x[(i, 0)].total_cmp(&x[(j, 0)]));
        order.dedup_by(|a, b| x[(*a, 0)] == x[(*b, 0)]);
        if order.len() < 48 {
            return None;
        }
        let (lo, hi) = (x[(order[0], 0)], x[(*order.last()?, 0)]);
        let radius = (hi - lo) * 0.5;
        let middle = lo + radius;
        if !radius.is_normal() || radius < 1e-8 * middle.abs() {
            return None;
        }
        let z = order.iter().map(|&i| (x[(i, 0)] - middle) / radius).collect();
        let y = order.into_iter().map(|i| y[i] / unit).collect();
        let axis = (Expr::sym(0) - Expr::float(middle)) / Expr::float(radius);
        Some(Self { z, y, unit, axis })
    }

    fn harmonic(&self) -> Option<Expr> {
        let lo = self.y.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = self.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ordinate = |i: usize| (2. * self.y[i] - lo - hi) / (hi - lo);
        let mut edges: Vec<_> = (1..self.z.len()).filter(|&i| ordinate(i).abs().max(ordinate(i - 1).abs()) < 0.8).collect();
        let gap = |i: usize| self.z[i] - self.z[i - 1];
        edges.sort_unstable_by(|&i, &j| gap(i).total_cmp(&gap(j)));
        let rates: Vec<_> = edges.into_iter().take(15).map(|i| (ordinate(i).asin() - ordinate(i - 1).asin()).abs() / gap(i)).collect();
        if rates.len() < 6 {
            return None;
        }
        let speed = median(&rates);
        if !(1.5..1e8).contains(&speed) || rates.iter().filter(|&&w| (w - speed).abs() < 0.05 * speed).count() < rates.len() / 2 {
            return None;
        }
        let mut w = speed;
        let n = self.z.len();
        let mut h = Mat::from_fn(n, 4, |i, j| {
            let z = self.z[i];
            match j {
                0 => 1.,
                1 => z,
                2 => (w * z).sin(),
                _ => (w * z).cos(),
            }
        });
        let start = fit(&mut h, &self.y)?;
        let mut phase = start[3].atan2(start[2]);
        let mut a = start[2].hypot(start[3]);
        let mut b = 0.;
        let mut jac = Mat::zeros(n, 6);
        for _ in 0..10 {
            for (i, &z) in self.z.iter().enumerate() {
                let (s, c) = (w * z + phase).sin_cos();
                let d = (a + b * z) * c;
                jac.row_mut(i).copy_from_slice(&[1., z, s, s * z, d, d * z]);
            }
            let step = fit(&mut jac, &self.y)?;
            if step[4].abs() > 1.5 || step[5].abs() > 2. {
                return None;
            }
            phase += step[4];
            w += step[5];
            a = step[2];
            b = step[3];
            if step[4].abs() + step[5].abs() < 5e-13 * w.abs().max(1.) {
                let affine = |v: f64, k: f64| Expr::float(v * self.unit) + Expr::float(k * self.unit) * &self.axis;
                return Some(affine(step[0], step[1]) + affine(a, b) * (Expr::float(w) * &self.axis + Expr::float(phase)).sin());
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<(Expr, bool)> {
    let curve = Curve::new(x, y)?;
    let valid = |e: &Expr| predict(e, &Columns::new(x)).and_then(|p| fvu(&p, y)).is_some_and(|v| v <= 1e-22);
    if let Some(e) = curve.harmonic()
        && valid(&e)
    {
        return Some((e, false));
    }
    let e = curve.spherical()?;
    valid(&e).then_some((e, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    fn transfer(f: impl Fn(f64) -> f64, field: bool) {
        let mut rng = Generator::new(3942);
        let x = Mat::from_vec(400, 1, rng.uniform_vec(-1.3, 1.1, 400));
        let mut y = x.col_iter(0).map(&f).collect::<Vec<_>>();
        let (e, approx) = propose(&x, &y).unwrap();
        assert_eq!(field, approx);
        let test = Mat::from_vec(75, 1, rng.uniform_vec(-1.55, 1.43, 75));
        assert!(fvu(&values(&e, &test), &test.col_iter(0).map(&f).collect::<Vec<_>>()).unwrap() < 1e-20, "{e}");
        y[241] += 0.01;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn several_hundred_turns_with_an_affine_envelope() {
        transfer(|x| 0.02 + 0.001 * x + (2.6 - 0.0007 * x) * (821.285 * x - 0.915).sin(), false);
    }

    #[test]
    fn shifted_spherical_and_cylindrical_modes() {
        transfer(
            |x| {
                let a = 14.75 * (x - 0.3);
                0.12 - 2.7 * a.sin() / a
            },
            true,
        );
        transfer(
            |x| {
                let a = 17.525 * (x + 0.21);
                -0.17 + 1.6 * (0..128).map(|j| (a * (j as f64 * std::f64::consts::TAU / 128.).cos()).cos()).sum::<f64>() / 128.
            },
            true,
        );
    }
}
