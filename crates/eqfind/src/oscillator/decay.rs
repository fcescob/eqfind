use super::*;
use crate::descent::screen::misses;
mod compact;
mod predictive;

const ORDER: usize = 5;

struct Curve<'a> {
    x: &'a [f64],
    axis: usize,
    basis: Mat,
    names: Vec<Expr>,
}

impl Panel<'_> {
    pub(super) fn decay(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let n = self.y.len();
        if d > 3 || self.y.contains(&0.) || !self.y.iter().any(|t| t.signum() != self.y[0].signum()) {
            return None;
        }
        for axis in 0..d {
            let x = self.cols.col(axis);
            let size = max_abs(x);
            if ptp(x) < 0.15 * size || !x.iter().all(|t| *t > 1e-8 * size) {
                continue;
            }
            let mut names = vec![Expr::one()];
            let mut basis = Mat::filled(n, d, 1.);
            for i in 0..d {
                if i != axis {
                    basis.set_col(names.len(), self.cols.col(i));
                    names.push(Expr::sym(i));
                }
            }
            let curve = Curve { x, axis, basis, names };
            let result = if self.noisy { curve.predict_noisy(self) } else { curve.search(self) };
            if let Some(law) = result {
                return Some(law);
            }
        }
        None
    }
}

impl Curve<'_> {
    fn search(&self, panel: &Panel) -> Option<Expr> {
        let x = self.x;
        let center = mean(x);
        let spread = x.iter().map(|t| (t - center).powi(2)).sum::<f64>();
        let span = ptp(x);
        let mut target = vec![0.; x.len()];
        let scales = self.basis.col_norms();
        if scales.contains(&0.) {
            return None;
        }
        let slope = |f: fn(f64) -> f64, values: &[f64]| values.iter().zip(x).map(|(&y, t)| f(y) * (t - center)).sum::<f64>() / spread;
        let raw = slope(|t| t.abs().ln(), panel.y);
        let shift = slope(f64::ln, x);
        let d = self.basis.cols();
        let mut moments = Mat::zeros(x.len(), d);
        let waves = Mat::from_rows(
            &(4..72)
                .flat_map(|k| [f64::sin, f64::cos].map(|f| x.iter().map(|t| f(f64::from(k) * FRAC_PI_2 / span * t)).collect::<Vec<_>>()))
                .collect::<Vec<_>>(),
        );
        for p in 0..=5 {
            let a = raw - f64::from(p) * shift;
            if !((max_abs(x) * a).abs() < 60.) {
                continue;
            }
            for ((out, t), v) in target.iter_mut().zip(x).zip(panel.y) {
                *out = v / (t.powi(p) * (t * a).exp());
            }
            let limit = 6. * median(&target.iter().map(|v| v.abs()).collect::<Vec<_>>());
            if !limit.is_normal() {
                continue;
            }
            for v in &mut target {
                *v = v.clamp(-limit, limit);
            }
            let mut spectrum = Vec::new();
            for ((v, z), r) in moments.as_mut_slice().chunks_exact_mut(d).zip(&target).zip(self.basis.row_iter()) {
                v.iter_mut().zip(r).for_each(|(v, u)| *v = z * u);
            }
            let traces = waves.matmul(&moments);
            for (k, [sine, cosine]) in (4..72).zip(traces.as_slice().chunks_exact(2 * d).map(|t| [&t[..d], &t[d..]])) {
                let freq = f64::from(k) * FRAC_PI_2 / span;
                let power = sine.iter().zip(cosine).zip(&scales).map(|((s, c), t)| (s * s + c * c) / (t * t)).sum::<f64>();
                spectrum.push((power, freq));
            }
            spectrum.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let mut peaks = Vec::new();
            let threshold = 0.035 * dot(&target, &target);
            for (v, w) in spectrum {
                if v < threshold || peaks.len() == 2 {
                    break;
                }
                if peaks.iter().all(|t: &f64| (w - t).abs() * span > PI) {
                    peaks.push(w);
                }
            }
            for w in std::iter::once(1.).chain(peaks.into_iter().flat_map(|w| (1..=ORDER).map(move |k| w / k as f64))) {
                if w * span > 1.
                    && let Some(law) = self.refine(panel, p, a, w)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn refine(&self, panel: &Panel, p: i32, mut a: f64, mut w: f64) -> Option<Expr> {
        let d = self.basis.cols();
        let m = (2 * ORDER + 1) * d;
        let n = self.x.len();
        let mut rhs = vec![0.; n];
        let mut design = Mat::zeros(n, m);
        let mut derivative = Mat::zeros(n, m);
        let mut best = f64::INFINITY;
        for _ in 0..14 {
            if a.abs() * max_abs(self.x) > 72. {
                return None;
            }
            for (i, &x) in self.x.iter().enumerate() {
                let b = self.basis.row(i);
                rhs[i] = panel.y[i] / (x.powi(p) * (a * x).exp());
                let row = design.row_mut(i);
                let jac = derivative.row_mut(i);
                row[..d].copy_from_slice(b);
                for k in 1..=ORDER {
                    let t = k as f64 * x;
                    let (s, c) = (w * t).sin_cos();
                    for j in 0..d {
                        row[k * d + j] = b[j] * s;
                        row[(k + ORDER) * d + j] = b[j] * c;
                        jac[k * d + j] = b[j] * t * c;
                        jac[(k + ORDER) * d + j] = -b[j] * t * s;
                    }
                }
            }
            let size = norm(&rhs);
            if misses(&design, &rhs, best.min(0.5) * size) {
                return None;
            }
            let coeff = lstsq_gelsy(&design, &rhs, Some(1e-12)).ok()?;
            if coeff.rank < m {
                return None;
            }
            let values = design.matvec(&coeff.x);
            for (r, t) in rhs.iter_mut().zip(&values) {
                *r -= t;
            }
            let loss = norm(&rhs) / size;
            if !(loss < 0.5 && loss < best) {
                return None;
            }
            if loss < 1e-8
                && let Some(law) = self.factor(panel, p, a, w, &coeff.x)
            {
                return Some(law);
            }
            if loss < 1e-12 {
                let axis = Expr::sym(self.axis);
                let limit = max_abs(&coeff.x) * 1e-10;
                for literal in [constant as fn(f64) -> Expr, Expr::float] {
                    let mut terms = Vec::new();
                    for (i, &v) in coeff.x.iter().enumerate() {
                        if v.abs() <= limit {
                            continue;
                        }
                        let k = i / d;
                        let z = literal(v) * &self.names[i % d];
                        let t = literal(w) * &axis;
                        terms.push(if k == 0 {
                            z
                        } else if k <= ORDER {
                            z * (constant(k as f64) * t).sin()
                        } else {
                            z * (constant((k - ORDER) as f64) * t).cos()
                        });
                    }
                    let law = axis.powi(p.into()) * (literal(a) * &axis).exp() * Expr::sum(terms);
                    if panel.error(&law) < 1e-22 {
                        return Some(law);
                    }
                }
            }
            best = loss;
            let angle = derivative.matvec(&coeff.x);
            let mut full = Mat::from_fn(n, m + 2, |i, j| {
                if j < m {
                    design[(i, j)]
                } else if j == m {
                    values[i] * self.x[i]
                } else {
                    angle[i]
                }
            });
            let step = regress(&mut full, &rhs)?;
            if step[m].hypot(step[m + 1]) * ptp(self.x) > 5. {
                return None;
            }
            a += step[m];
            w += step[m + 1];
        }
        None
    }
}
