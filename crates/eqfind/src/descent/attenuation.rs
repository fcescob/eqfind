use super::{Join, Op, rational};
use eqfind_core::Expr;
use eqfind_core::linalg::{axpy, dot, lstsq, norm, qr};

struct Sample<'a> {
    z: Vec<f64>,
    rows: Vec<usize>,
    space: Vec<usize>,
    q: eqfind_core::Mat,
    join: &'a Join<'a>,
}

impl Sample<'_> {
    fn refine(&self, u: usize, x: usize, mut b: f64, mut a: f64) -> Option<(Expr, f64)> {
        let pool = &self.join.pool;
        let mut v = vec![0.; self.rows.len()];
        let mut da = v.clone();
        let mut db = v.clone();
        let mut last = 1.;
        for _ in 0..15 {
            for (i, &j) in self.rows.iter().enumerate() {
                let c = pool.row(x)[j];
                let s = (-a * c).exp() / pool.row(u)[j];
                let r = (self.z[i] - b) * s;
                v[i] = r * r;
                da[i] = -2. * c * v[i];
                db[i] = -2. * s * r;
            }
            let length = norm(&v);
            if !(1e-20..1e30).contains(&length) {
                return None;
            }
            let mut residual = v.clone();
            for basis in self.q.row_iter() {
                for col in [&mut residual, &mut da, &mut db] {
                    axpy(-dot(basis, col), basis, col);
                }
            }
            let loss = norm(&residual) / length;
            if loss < 1e-8 {
                let design = eqfind_core::Mat::from_fn(v.len(), self.space.len(), |i, k| pool.row(self.space[k])[self.rows[i]]);
                let beta = lstsq(&design, &v, Some(1e-12)).ok()?.x;
                let ids: Vec<_> = beta.iter().enumerate().filter_map(|(j, c)| (c.abs() * norm(&design.col(j)) > 1e-6 * length).then_some(j)).collect();
                if ids.is_empty() || ids.len() > 8 {
                    return None;
                }
                let fit = lstsq(&design.select_cols(&ids), &v, Some(1e-12)).ok()?;
                let inside = Expr::sum(ids.iter().zip(fit.x).map(|(&j, c)| rational(c) * pool.expr(self.space[j])));
                let sign = if (self.z[0] - b) * pool.row(u)[self.rows[0]] > 0. { 1i64 } else { -1 };
                let phase = sign * &pool.expr(u) * (rational(a) * pool.expr(x)).exp() * inside.sqrt();
                return Some((phase.exp(), b.exp()));
            }
            if !(loss < last) {
                return None;
            }
            last = loss;
            let aa = dot(&da, &da);
            let ab = dot(&da, &db);
            let bb = dot(&db, &db);
            let ac = dot(&da, &residual);
            let bc = dot(&db, &residual);
            let det = aa * bb - ab * ab;
            if !(det > 1e-10 * aa * bb) {
                return None;
            }
            a -= (bb * ac - ab * bc) / det;
            b -= (aa * bc - ab * ac) / det;
        }
        None
    }
}

impl Join<'_> {
    pub(super) fn attenuation(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let p = &self.pool;
        let mut r = vec![0.; self.y.len()];
        for m in 0..=d {
            for h in 1..=d {
                for sign in [1i64, -1] {
                    let mut gone = 0;
                    for (i, v) in r.iter_mut().enumerate() {
                        let offset = sign as f64 * p.row(h)[i];
                        *v = self.y[i] * p.row(m)[i] - offset;
                        gone += usize::from(v.abs() < 1e-13 * offset.abs());
                    }
                    if gone < 6 || gone + 20 > r.len() {
                        continue;
                    }
                    let rows: Vec<_> = (0..r.len()).filter(|&i| r[i].abs() > 1e-5 * p.row(h)[i].abs()).collect();
                    if rows.len() < 20 {
                        continue;
                    }
                    let polarity = r[rows[0]].signum();
                    if rows.iter().any(|&i| r[i] * polarity <= 0.) {
                        continue;
                    }
                    let mut logs: Vec<_> = rows.iter().map(|&i| r[i].abs().ln()).collect();
                    logs.sort_unstable_by(f64::total_cmp);
                    let b = logs.windows(4).min_by(|a, b| (a[3] - a[0]).total_cmp(&(b[3] - b[0])))?[1];
                    let rows: Vec<_> = rows.into_iter().filter(|&i| (r[i].abs().ln() - b).abs() > 0.006).collect();
                    let space: Vec<_> = p.core.iter().copied().filter(|&j| matches!(p.nodes[j].op, Op::One | Op::X(_) | Op::Sin | Op::Cos)).collect();
                    if rows.len() < space.len() + 6 {
                        continue;
                    }
                    let z = rows.iter().map(|&i| r[i].abs().ln()).collect();
                    let q = qr(&eqfind_core::Mat::from_fn(rows.len(), space.len(), |i, j| p.row(space[j])[rows[i]])).0.t();
                    let fit = Sample { rows, space, z, q, join: self };
                    for u in 0..=d {
                        let direction = (fit.z[0] - b).signum() * p.row(u)[fit.rows[0]].signum();
                        if fit.rows.iter().enumerate().any(|(i, &j)| (fit.z[i] - b) * p.row(u)[j] * direction <= 0.) {
                            continue;
                        }
                        let log: Vec<_> = fit.rows.iter().enumerate().map(|(i, &j)| ((fit.z[i] - b) / p.row(u)[j]).abs().ln()).collect();
                        for x in 1..=d {
                            let a = eqfind_core::Mat::from_fn(log.len(), 2, |i, j| if j == 0 { 1. } else { p.row(x)[fit.rows[i]] });
                            let Ok(slope) = lstsq(&a, &log, None) else { continue };
                            if slope.residual_ss.is_some_and(|s| s > 1.5 * log.len() as f64) {
                                continue;
                            }
                            for start in [slope.x[1].round(), slope.x[1]] {
                                if let Some((inner, gain)) = fit.refine(u, x, b, start) {
                                    let model = (sign * &p.expr(h) + rational(polarity * gain) * inner) / p.expr(m);
                                    if self.accepts(&model) {
                                        return Some(model);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use eqfind_core::check::agrees;
    use eqfind_core::expr::parse;
    use eqfind_core::{Columns, Mat};
    use eqfind_npyrand::Generator;

    #[test]
    fn products_inside_a_nested_exponential() {
        let sample = |seed| {
            let mut x = Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(-3.8, 5.5, 512));
            for i in 0..x.rows() {
                x[(i, 3)] = 2. + x[(i, 3)].abs();
            }
            x
        };
        let x = sample(899);
        let law = parse("(x1+0.71*exp(x2*exp(-1.73*x2)*sqrt(0.55*x3+0.73*sin(x1))))/x0").unwrap();
        let y = Columns::new(&x).eval(&law);
        let got = super::super::propose(&x, &y).unwrap();
        let test = Columns::new(&sample(143));
        assert!(agrees(&got, &test, &test.eval(&law), 1e-10, 1e-12), "{got}");
    }
}
