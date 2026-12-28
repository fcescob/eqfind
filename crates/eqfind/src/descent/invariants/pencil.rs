use super::super::rational;
use super::super::screen::directions;
use eqfind_core::linalg::{dot, lstsq_gelsy, norm};
use eqfind_core::{Columns, Expr, Mat};

struct Pencil<'a> {
    z: &'a [f64],
    cols: Columns,
    h: Mat,
    terms: Vec<Expr>,
}

struct Frame<'a> {
    axis: usize,
    design: &'a Mat,
    scales: &'a [f64],
}

impl Pencil<'_> {
    fn recover(&self, frame: &Frame<'_>, gate: &Expr, carrier: usize, rhs: &[f64], shift: f64) -> Option<Expr> {
        let fit = lstsq_gelsy(frame.design, rhs, Some(1e-12)).ok()?;
        let width = self.terms.len();
        let scale = norm(rhs);
        let ids: Vec<_> = (0..width).filter(|&j| fit.x[j].abs() > 1e-7 * scale).collect();
        if ids.is_empty() || ids.len() > 8 {
            return None;
        }
        let mut b = 0.;
        let mut weight = 0.;
        let mut beta = Vec::new();
        for &j in &ids {
            let a = fit.x[j] / frame.scales[j];
            b -= a * fit.x[j + width] / frame.scales[j + width];
            weight += a * a;
            beta.push(a);
        }
        b /= 2. * weight;
        let mut c = shift;
        if !(b.abs() < 1e4 && c.abs() < 1e4) {
            return None;
        }
        let t = self.cols.col(frame.axis);
        let u = self.cols.col(carrier);
        let g = self.cols.eval(gate);
        let h = self.h.select_cols(&ids);
        let mut jac = Mat::zeros(t.len(), 2 + ids.len());
        let mut error = vec![0.; t.len()];
        let mut orientation = 0.;
        for _ in 0..5 {
            for i in 0..t.len() {
                let root = dot(h.row(i), &beta).sqrt();
                if !(root > 0.) {
                    return None;
                }
                let v = g[i] * (u[i] + c) / root;
                if orientation == 0. && v.abs() > 1e-8 {
                    orientation = (v * (self.z[i] - b * t[i])).signum();
                }
                let pred = b * t[i] + orientation * v;
                error[i] = self.z[i] - pred;
                jac[(i, 0)] = t[i];
                jac[(i, 1)] = orientation * g[i] / root;
                for j in 0..ids.len() {
                    jac[(i, j + 2)] = -0.5 * orientation * v * h[(i, j)] / (root * root);
                }
            }
            if !jac.is_finite() || norm(&error) > 1e-3 * norm(self.z) {
                return None;
            }
            let step = lstsq_gelsy(&jac, &error, Some(1e-13)).ok()?;
            if step.rank < jac.cols() {
                return None;
            }
            b += step.x[0];
            c += step.x[1];
            for (p, s) in beta.iter_mut().zip(&step.x[2..]) {
                *p += s;
            }
        }
        let sign = if orientation < 0. { -1i64 } else { 1 };
        for number in [rational as fn(f64) -> Expr, Expr::float] {
            let p = Expr::sum(ids.iter().zip(&beta).map(|(&id, &v)| number(v) * &self.terms[id]));
            let law = number(b) * Expr::sym(frame.axis) + sign * gate * (Expr::sym(carrier) + number(c)) / p.sqrt();
            if self.cols.eval(&law).iter().zip(self.z).all(|(p, y)| (p - y).abs() <= 1e-11 * (1. + y.abs())) {
                return Some(law);
            }
        }
        None
    }

    fn search(&self, axes: &[Expr]) -> Option<Expr> {
        let k = self.h.cols();
        let n = self.h.rows();
        if 3 * k + 8 >= n {
            return None;
        }
        let mut rhs = vec![0.; n];
        for a in 0..axes.len() {
            let t = self.cols.col(a);
            let mut design = Mat::from_fn(n, 3 * k, |i, j| {
                let v = match j / k {
                    0 => self.z[i] * self.z[i],
                    1 => self.z[i] * t[i],
                    _ => t[i] * t[i],
                };
                self.h[(i, j % k)] * v
            });
            let scales = design.col_norms();
            for row in design.as_mut_slice().chunks_exact_mut(3 * k) {
                for (v, s) in row.iter_mut().zip(&scales) {
                    *v /= s;
                }
            }
            if !design.is_finite() {
                continue;
            }
            let frame = Frame { axis: a, design: &design, scales: &scales };
            let probes = directions(&design, (n - 8..n).rev());
            for u in axes {
                for gate in [u.sin(), u.cos(), u.abs().log()] {
                    let g = self.cols.eval(&gate);
                    if !g.iter().all(|v| v.is_finite()) {
                        continue;
                    }
                    for carrier in 0..axes.len() {
                        let m = self.cols.col(carrier);
                        let mut trace = |power: i32| {
                            for i in 0..n {
                                rhs[i] = g[i] * g[i] * m[i].powi(power);
                            }
                            probes.matvec(&rhs)
                        };
                        let (x, y, z) = (trace(0), trace(1), trace(2));
                        let xx = dot(&x, &x);
                        let xy = dot(&x, &y);
                        let yy = dot(&y, &y);
                        let det = xx * yy - xy * xy;
                        if !(det > 1e-10 * xx * yy) {
                            continue;
                        }
                        let c = (dot(&x, &z) * xy - dot(&y, &z) * xx) / (2. * det);
                        let loss = (0..8).map(|i| (z[i] + 2. * c * y[i] + c * c * x[i]).powi(2)).sum::<f64>();
                        if !(loss < 1e-14 * dot(&z, &z)) {
                            continue;
                        }
                        for i in 0..n {
                            rhs[i] = (g[i] * (m[i] + c)).powi(2);
                        }
                        if let Some(law) = self.recover(&frame, &gate, carrier, &rhs, c) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, z: &[f64]) -> Option<Expr> {
    if x.cols() > 4 {
        return None;
    }
    let cols = Columns::new(x);
    let axes = Expr::inputs(x.cols());
    let mut terms = vec![Expr::one()];
    terms.extend(axes.iter().cloned());
    for (i, u) in axes.iter().enumerate() {
        for v in &axes[..=i] {
            terms.push(u * v);
        }
        if !cols.col(i).contains(&0.) {
            terms.push(u.abs().log());
        }
        for (j, v) in axes.iter().enumerate() {
            if i == j {
                continue;
            }
            terms.push(u * v.powi(2));
            if !cols.col(j).contains(&0.) {
                terms.push(u * v.abs().log());
            }
        }
    }
    let h = Mat::from_cols(&terms.iter().map(|t| cols.eval(t)).collect::<Vec<_>>());
    Pencil { z, cols, h, terms }.search(&axes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn independent_shifts_survive_radical_elimination() {
        let draw = |seed| Mat::from_vec(128, 3, Generator::new(seed).uniform_vec(0.2, 5., 384));
        let x = draw(91);
        let truth = parse("1.72813*x0-(x1+0.738901)*sin(x2)/sqrt(4+x0*x2**2+0.51*x0*log(x1))").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap();
        let test = Columns::new(&draw(624));
        assert!(test.eval(&law).iter().zip(test.eval(&truth)).all(|(a, b)| (a - b).abs() < 1e-10));
        y.swap(4, 17);
        assert!(propose(&x, &y).is_none());
    }
}
