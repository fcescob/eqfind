use super::super::rational;
use super::super::screen::directions;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, norm};
use eqfind_core::{Columns, Expr, Mat};

struct Field<'a> {
    z: &'a [f64],
    columns: &'a Columns,
    design: Mat,
    terms: Vec<Expr>,
    tests: Mat,
    signal: Vec<f64>,
}

impl Field<'_> {
    fn decode(&self, h: Expr) -> Option<Expr> {
        let values = self.columns.eval(&h);
        let m = self.terms.len();
        let a = Mat::from_fn(self.z.len(), m + 1, |i, j| if j == m { values[i] } else { self.design[(i, j)] });
        if !a.is_finite() {
            return None;
        }
        let fit = lstsq_gelsy(&a, self.z, Some(1e-12)).ok()?;
        let floor = norm(self.z) * 1e-8;
        let active: Vec<_> = a.col_norms().iter().zip(fit.x).enumerate().filter_map(|(j, (s, c))| (s * c.abs() > floor).then_some(j)).collect();
        if active.last() != Some(&m) || active.len() > 12 {
            return None;
        }
        let fit = lstsq_gelsy(&a.select_cols(&active), self.z, Some(1e-12)).ok()?;
        if fit.rank < active.len() {
            return None;
        }
        let expr = Expr::sum(active.iter().zip(fit.x).map(|(&j, c)| rational(c) * if j == m { &h } else { &self.terms[j] }));
        self.columns.eval(&expr).iter().zip(self.z).all(|(p, y)| (p - y).abs() < 2e-11 * (1. + y.abs())).then_some(expr)
    }

    fn search(&self, axes: &[Expr]) -> Option<Expr> {
        let n = self.z.len();
        let mut v = vec![0.; n];
        let mut h = vec![0.; n];
        let mut dh = h.clone();
        let size = norm(&self.signal);
        if size < 1e-9 * norm(self.z) {
            return None;
        }
        for (i, u) in axes.iter().enumerate() {
            let x = self.columns.col(i);
            for (j, w) in axes.iter().enumerate() {
                if self.columns.col(j).contains(&0.) {
                    continue;
                }
                for (a, b) in v.iter_mut().zip(self.columns.col(j)) {
                    *a = b.recip();
                }
                let scale = norm(x) / norm(&v);
                if !(1e-12..1e12).contains(&scale) {
                    continue;
                }
                for sign in [1i64, -1] {
                    let mut lo = f64::NEG_INFINITY;
                    let mut hi = f64::INFINITY;
                    for k in 0..n {
                        let r = -sign as f64 * x[k] / v[k];
                        if v[k] > 0. {
                            lo = lo.max(r);
                        } else {
                            hi = hi.min(r);
                        }
                        if lo >= hi {
                            break;
                        }
                    }
                    if lo >= hi {
                        continue;
                    }
                    let start = if lo.is_infinite() {
                        hi - scale
                    } else if hi.is_infinite() {
                        lo + scale
                    } else {
                        (lo + hi) * 0.5
                    };
                    let mut ratio = start;
                    let mut center = start;
                    let mut last = size;
                    for _ in 0..16 {
                        for k in 0..n {
                            h[k] = (sign as f64 * x[k] + ratio * v[k]).sqrt();
                            dh[k] = 0.5 * v[k] / h[k];
                        }
                        let q = self.tests.matvec(&h);
                        let qq = dot(&q, &q);
                        let gain = dot(&q, &self.signal) / qq;
                        let mut r = self.signal.clone();
                        axpy(-gain, &q, &mut r);
                        let loss = norm(&r);
                        if loss < 1e-9 * size {
                            if let Some(law) = self.decode((sign * u + rational(ratio) / w).sqrt()) {
                                return Some(law);
                            }
                            break;
                        }
                        if last < size && loss >= last {
                            ratio = 0.5 * (center + ratio);
                            continue;
                        }
                        if !(loss < 0.92 * size) {
                            break;
                        }
                        last = loss;
                        center = ratio;
                        let mut j = self.tests.matvec(&dh);
                        axpy(-dot(&j, &q) / qq, &q, &mut j);
                        let next = ratio + dot(&r, &j) / (gain * dot(&j, &j));
                        ratio = if next <= lo {
                            (ratio + lo) * 0.5
                        } else if next >= hi {
                            (ratio + hi) * 0.5
                        } else {
                            next
                        };
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, z: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    let cols = Columns::new(x);
    let axes = Expr::inputs(d);
    let mut base = vec![Expr::one()];
    base.extend(axes.iter().cloned());
    for (i, u) in axes.iter().enumerate() {
        for v in &axes[..=i] {
            base.push(u * v);
        }
    }
    if n < base.len() + d * d + 12 {
        return None;
    }
    for cosine in [true, false] {
        let mut terms = base.clone();
        for u in &axes {
            let g = if cosine { u.cos() } else { u.sin() };
            terms.extend(axes.iter().map(|v| v * &g));
        }
        let design = Mat::from_cols(&terms.iter().map(|t| cols.eval(t)).collect::<Vec<_>>());
        let tests = directions(&design, (n - 12..n).rev());
        let signal = tests.matvec(z);
        let field = Field { z, columns: &cols, design, terms, tests, signal };
        if let Some(law) = field.search(&axes) {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn radical_and_bilinear_trend_are_not_separable() {
        let truth = parse("x1*x2-x0+x3*cos(x2)+x1-1.715*sqrt(x1+0.813/x3)").unwrap();
        let draw = |seed| Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(0.1, 6., 512));
        let x = draw(910);
        let y = Columns::new(&x).eval(&truth);
        let got = propose(&x, &y).unwrap();
        let test = Columns::new(&draw(429));
        assert!(test.eval(&got).iter().zip(test.eval(&truth)).all(|(a, b)| (a - b).abs() < 1e-11));
    }
}
