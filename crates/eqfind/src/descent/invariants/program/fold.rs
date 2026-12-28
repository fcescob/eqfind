use super::super::super::rational;
use super::*;
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{all_finite, allclose, axpy};

struct Anchors {
    rows: Vec<usize>,
    weights: Mat,
}

impl Anchors {
    fn new(x: &Mat) -> Option<Self> {
        let d = x.cols();
        let mut a = Mat::from_fn(x.rows(), d + 1, |i, j| if j == d { 1. } else { x[(i, j)] });
        let design = a.clone();
        let mut rows = Vec::new();
        for _ in 0..=d {
            let (i, q) = a.row_iter().enumerate().max_by(|(_, u), (_, v)| dot(u, u).total_cmp(&dot(v, v)))?;
            rows.push(i);
            let mut q = q.to_vec();
            let n = norm(&q);
            if n < 1e-10 {
                return None;
            }
            q.iter_mut().for_each(|v| *v /= n);
            for k in 0..a.rows() {
                let v = a.row_mut(k);
                axpy(-dot(v, &q), &q, v);
            }
        }
        let basis = design.select_rows(&rows);
        let mut weights = Mat::zeros(d + 1, d + 1);
        for i in 0..=d {
            let mut rhs = vec![0.; d + 1];
            rhs[i] = 1.;
            let fit = lstsq_gelsy(&basis, &rhs, Some(1e-12)).ok()?;
            if fit.rank <= d {
                return None;
            }
            weights.set_col(i, &fit.x);
        }
        Some(Self { rows, weights })
    }

    fn unfold(&self, x: &Mat, z: &[f64], shift: usize) -> Option<Expr> {
        let d = x.cols();
        let u = |i| if shift == d { 0. } else { x[(i, shift)] };
        let mut coef = [0.; 4];
        for mask in 0..(1 << self.rows.len()) {
            let mut values = [0.; 4];
            for (j, &i) in self.rows.iter().enumerate() {
                values[j] = (if mask & (1 << j) == 0 { z[i] - u(i) } else { -z[i] - u(i) }).recip();
            }
            for (j, row) in self.weights.row_iter().enumerate() {
                coef[j] = dot(row, &values[..=d]);
            }
            if !z.iter().enumerate().all(|(i, &t)| {
                let v = dot(x.row(i), &coef[..d]) + coef[d];
                ((v * u(i) + 1.).abs() - (t * v).abs()).abs() < 1e-6 * (1. + (t * v).abs())
            }) {
                continue;
            }
            let a = Mat::from_fn(x.rows(), d + 1, |i, j| {
                let v = dot(x.row(i), &coef[..d]) + coef[d];
                let t = z[i].copysign(u(i) + v.recip()) - u(i);
                t * if j == d { 1. } else { x[(i, j)] }
            });
            let fit = lstsq_gelsy(&a, &vec![1.; x.rows()], Some(1e-12)).ok()?;
            if fit.rank <= d {
                continue;
            }
            let cutoff = 1e-12 * (x.rows() as f64).sqrt();
            let den = Expr::sum(
                fit.x
                    .into_iter()
                    .zip(a.col_norms())
                    .enumerate()
                    .filter(|&(_, (c, s))| s * c.abs() > cutoff)
                    .map(|(j, (c, _))| rational(c) * if j == d { Expr::one() } else { Expr::sym(j) }),
            );
            if den.is_zero() {
                continue;
            }
            let shift = if shift == d { Expr::zero() } else { Expr::sym(shift) };
            return Some(shift + Expr::one() / den);
        }
        None
    }
}

pub(super) fn propose(x: &Mat, cols: &Columns, y: &[f64]) -> Option<Expr> {
    if x.cols() > 3 || y.iter().any(|t| *t < 0.) {
        return None;
    }
    let anchors = Anchors::new(x)?;
    let axes = Expr::inputs(x.cols());
    let mut envelopes = vec![Expr::one()];
    for (i, u) in axes.iter().enumerate() {
        for (j, v) in axes.iter().enumerate() {
            if i == j {
                continue;
            }
            envelopes.extend([u.powi(2) + v, u.powi(2) - v]);
        }
    }
    let mut carriers = vec![Expr::one()];
    for u in &axes {
        for g in [u.clone(), u.abs().sqrt(), u.abs().log()] {
            for wave in [g.sin(), g.cos()] {
                carriers.extend([wave.clone(), wave / u]);
            }
        }
    }
    let carriers: Vec<_> = carriers.into_iter().filter_map(|c| Some((predict(&c, cols)?, c))).collect();
    let mut z = vec![0.; x.rows()];
    for power in [4, 2] {
        let root: Vec<_> = y.iter().map(|t| if power == 4 { t.sqrt().sqrt() } else { t.sqrt() }).collect();
        for e in &envelopes {
            let envelope: Vec<_> = cols.eval(e).into_iter().map(|v| v.abs().sqrt()).collect();
            for (values, carrier) in &carriers {
                for i in 0..z.len() {
                    z[i] = root[i] / (envelope[i] * values[i].abs());
                }
                if !all_finite(&z) {
                    continue;
                }
                for shift in 0..=x.cols() {
                    if let Some(inner) = anchors.unfold(x, &z, shift) {
                        let law = e.abs().powi(power / 2) * (carrier * inner).powi(power);
                        if predict(&law, cols).is_some_and(|p| fvu(&p, y).is_some_and(|e| e <= 1e-22) && allclose(&p, y, 1e-10, 1e-12)) {
                            return Some(law);
                        }
                    }
                }
            }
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
    fn folding_does_not_depend_on_the_majority_sign() {
        let draw = |seed| Mat::from_vec(112, 2, Generator::new(seed).uniform_vec(-3., 3., 224));
        let x = draw(814);
        let cols = Columns::new(&x);
        let law = parse("(x1**2-x0)**2*(cos(x1)*(x0+1/(2.4*x1-1.6*x0+0.72)))**4").unwrap();
        let answer = propose(&x, &cols, &cols.eval(&law)).unwrap();
        let test = Columns::new(&draw(122));
        assert!(allclose(&test.eval(&answer), &test.eval(&law), 1e-10, 1e-12));
    }
}
