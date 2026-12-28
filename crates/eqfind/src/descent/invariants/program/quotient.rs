use super::super::super::rational;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, mean, norm, qr};
use eqfind_core::{Columns, Expr, Mat};

struct Column {
    term: Expr,
    v: Vec<f64>,
    length: f64,
}
struct Start {
    a: usize,
    b: usize,
    m: usize,
    slopes: [f64; 2],
    loss: f64,
}

fn directions(x: &Mat, cols: &Columns, r: &[f64]) -> (Vec<Column>, Vec<Start>) {
    let mut fields = Vec::new();
    let d = x.cols();
    let axes = Expr::inputs(d);
    for (i, u) in axes.iter().enumerate() {
        let mut add = |term: Expr| {
            let mut v = cols.eval(&term);
            let mu = mean(&v);
            for t in &mut v {
                *t -= mu;
            }
            let length = norm(&v);
            if !(1e-10..1e50).contains(&length) {
                return;
            }
            for t in &mut v {
                *t /= length;
            }
            fields.push(Column { term, v, length });
        };
        add(u.clone());
        add(u.powi(2));
        for (j, v) in axes.iter().enumerate() {
            add(u.powi(2) * v);
            if i >= j {
                add(u * v);
            }
            if !cols.col(j).contains(&0.) {
                add(u.powi(2) * v.abs().log());
            }
        }
    }
    let mut starts = Vec::<Start>::new();
    for m in 0..=d {
        let mut t: Vec<_> = r.iter().enumerate().map(|(i, a)| a.abs().ln() - if m == d { 0. } else { x[(i, m)].abs().ln() }).collect();
        let mu = mean(&t);
        for v in &mut t {
            *v -= mu;
        }
        let energy = dot(&t, &t);
        if !(energy > 3. * t.len() as f64) {
            continue;
        }
        let projection: Vec<_> = fields.iter().map(|f| dot(&f.v, &t)).collect();
        for (a, u) in fields.iter().enumerate() {
            for (b, v) in fields[..a].iter().enumerate() {
                let cross = dot(&u.v, &v.v);
                let det = 1. - cross * cross;
                if det < 1e-10 {
                    continue;
                }
                let p = (projection[a] - cross * projection[b]) / det;
                let q = (projection[b] - cross * projection[a]) / det;
                let loss = (energy - p * projection[a] - q * projection[b]) / t.len() as f64;
                if !(loss < 5. && loss * (t.len() as f64) < 0.25 * energy) {
                    continue;
                }
                let pos = starts.partition_point(|s| s.loss < loss);
                if pos < 5 {
                    starts.insert(pos, Start { a, b, m, slopes: [p / u.length, q / v.length], loss });
                    starts.truncate(5);
                }
            }
        }
    }
    (fields, starts)
}

struct Trial<'a> {
    x: &'a Mat,
    cols: &'a Columns,
    r: &'a [f64],
    mask: &'a [f64],
    exponent: [&'a Expr; 2],
    u: [Vec<f64>; 2],
    weight: Vec<f64>,
    log: Vec<f64>,
}

impl Trial<'_> {
    fn refine(&self, terms: &[Expr], mut a: [f64; 2]) -> Option<Expr> {
        let n = self.x.rows();
        if terms.len() + 4 > n {
            return None;
        }
        let mut design = Mat::from_cols(&terms.iter().map(|e| self.cols.eval(e)).collect::<Vec<_>>());
        if !design.is_finite() {
            return None;
        }
        let q = qr(&design).0.t();
        let mut z = vec![0.; n];
        let mut da = z.clone();
        let mut db = z.clone();
        let mut residual = z.clone();
        let mut last = 1.;
        let mut prior = a;
        for _ in 0..18 {
            for (i, v) in z.iter_mut().enumerate() {
                *v = self.u[0][i] * a[0] + self.u[1][i] * a[1] - self.log[i];
            }
            let peak = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !(peak.abs() < 100.) {
                return None;
            }
            for (v, w) in z.iter_mut().zip(&self.weight) {
                *v = (*v - peak).exp().copysign(*w);
            }
            let size = norm(&z);
            for (i, v) in z.iter_mut().enumerate() {
                *v /= size;
                da[i] = *v * self.u[0][i];
                db[i] = *v * self.u[1][i];
            }
            axpy(-dot(&z, &da), &z, &mut da);
            axpy(-dot(&z, &db), &z, &mut db);
            residual.copy_from_slice(&z);
            for row in q.row_iter() {
                for v in [&mut residual, &mut da, &mut db] {
                    axpy(-dot(row, v), row, v);
                }
            }
            let loss = norm(&residual);
            if loss < 1e-9 {
                let mut rhs = z;
                let rates = a.map(rational);
                let exponent = &rates[0] * self.exponent[0] + &rates[1] * self.exponent[1];
                for (i, t) in self.cols.eval(&exponent).into_iter().enumerate() {
                    rhs[i] = (t - self.log[i]).exp().copysign(self.weight[i]);
                    let w = (self.r[i].abs() * 1e5).min(1.);
                    rhs[i] *= w;
                    for v in design.row_mut(i) {
                        *v *= w;
                    }
                }
                if !rhs.iter().all(|v| v.is_finite()) {
                    return None;
                }
                let beta = lstsq_gelsy(&design, &rhs, Some(1e-12)).ok()?;
                let cutoff = norm(&rhs) * 1e-6;
                let ids: Vec<_> = design.col_norms().iter().zip(beta.x).enumerate().filter_map(|(i, (s, c))| (s * c.abs() > cutoff).then_some(i)).collect();
                if ids.is_empty() || ids.len() > 10 {
                    return None;
                }
                let fit = lstsq_gelsy(&design.select_cols(&ids), &rhs, Some(1e-12)).ok()?;
                if fit.rank < ids.len() {
                    return None;
                }
                let den = Expr::sum(ids.iter().zip(fit.x).map(|(&i, c)| rational(c) * &terms[i]));
                if den.is_zero() {
                    return None;
                }
                let ratio = exponent.exp() / den;
                return self
                    .cols
                    .eval(&ratio)
                    .iter()
                    .zip(self.mask)
                    .zip(self.r)
                    .all(|((p, m), y)| (p * m - y).abs() <= 1e-10 * (1. + y.abs()))
                    .then_some(ratio);
            }
            if loss >= last {
                for k in 0..2 {
                    a[k] = 0.5 * (prior[k] + a[k]);
                }
                continue;
            }
            if loss > 0.85 || (last - loss) < 1e-12 * last {
                break;
            }
            last = loss;
            prior = a;
            let aa = dot(&da, &da);
            let ab = dot(&da, &db);
            let bb = dot(&db, &db);
            let ar = dot(&da, &residual);
            let br = dot(&db, &residual);
            let det = aa * bb - ab * ab;
            if !(det > 1e-12 * aa * bb) {
                break;
            }
            a[0] -= (ar * bb - br * ab) / det;
            a[1] -= (br * aa - ar * ab) / det;
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64], base: &Expr) -> Option<Expr> {
    let cols = Columns::new(x);
    let baseline = cols.eval(base);
    let active = |floor: f64| (0..x.rows()).filter(|&i| (y[i] - baseline[i]).abs() > floor).collect::<Vec<_>>();
    let mut live = active(1e-4);
    if live.len() < 2 * x.cols() + 10 {
        live = active(1e-8);
    }
    if live.len() < x.cols() + 8 || live.len() > x.rows() * 9 / 10 {
        return None;
    }
    let r: Vec<_> = live.iter().map(|&i| y[i] - baseline[i]).collect();
    let panel = x.select_rows(&live);
    let c = Columns::new(&panel);
    let (fields, starts) = directions(&panel, &c, &r);
    let axes = Expr::inputs(x.cols());
    let mut linear = vec![Expr::one()];
    linear.extend(axes.iter().cloned());
    for (i, u) in axes.iter().enumerate() {
        if cols.col(i).iter().all(|v| *v > 0.) {
            linear.push(u.log());
        }
    }
    for start in starts {
        let mask = axes.get(start.m).cloned().unwrap_or_else(Expr::one);
        let m = c.eval(&mask);
        if m.contains(&0.) {
            continue;
        }
        let log = r.iter().zip(&m).map(|(r, m)| r.abs().ln() - m.abs().ln()).collect();
        let weight = r.iter().zip(&m).map(|(r, m)| r.signum() * m.signum()).collect();
        let exponent = [&fields[start.a].term, &fields[start.b].term];
        let trial = Trial { x: &panel, cols: &c, r: &r, mask: &m, exponent, u: exponent.map(|v| c.eval(v)), log, weight };
        let mut basis = linear.clone();
        let together = linear.len() + axes.len() + 1 + 4 <= live.len();
        if together {
            basis.extend(axes.iter().map(|v| v.powi(2)));
        }
        for square in 0..if together { 1 } else { x.cols() } {
            if !together {
                basis.push(axes[square].powi(2));
            }
            for (i, u) in axes.iter().enumerate() {
                for v in &axes[..i] {
                    basis.push(u * v);
                    if let Some(inner) = trial.refine(&basis, start.slopes) {
                        let expr = if let Some(symbol) = mask.as_sym()
                            && !base.is_add()
                            && let (rest, dependent) = base.as_independent(symbol)
                            && dependent == mask
                        {
                            &mask * (rest + inner)
                        } else {
                            base + &mask * inner
                        };
                        if cols.eval(&expr).iter().zip(y).all(|(a, b)| (a - b).abs() <= 1e-10 * (1. + b.abs())) {
                            return Some(expr);
                        }
                    }
                    basis.pop();
                }
            }
            if !together {
                basis.pop();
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
    fn mixed_rate_denominator_and_extinct_rows() {
        let draw = |seed| {
            let mut x = Mat::from_vec(384, 4, Generator::new(seed).uniform_vec(-4., 4., 1536));
            for i in 0..x.rows() {
                x[(i, 1)] = x[(i, 1)].abs() + 0.3;
                x[(i, 3)] = 3. + x[(i, 3)].abs();
            }
            x
        };
        let truth = parse("x2*x1+x2*exp(1.72*x0**2*x1-1.09*x3**2*log(x1))/(9+x0*x2+0.38*x0**2+x3)").unwrap();
        let x = draw(972);
        let mut y = Columns::new(&x).eval(&truth);
        let shift = parse("x2*x1").unwrap();
        let law = propose(&x, &y, &shift).unwrap();
        let test = Columns::new(&draw(711));
        assert!(test.eval(&law).iter().zip(test.eval(&truth)).all(|(a, b)| (a - b).abs() <= 1e-10 * (1. + b.abs())));
        let printed = parse(&law.to_string()).unwrap();
        let t = (709.3_f64 / 1.72).sqrt();
        let v = printed.eval_at(&[t, 1., 4., 3.]);
        let expected = 4. * (1. + 709.3_f64.exp() / (12. + 4. * t + 0.38 * t * t));
        assert!((v / expected - 1.).abs() < 1e-11, "{printed}: {v}");
        assert_eq!(printed.eval_at(&[t, 1., 0., 3.]), 0.);
        let hidden = y.iter().zip(Columns::new(&x).eval(&shift)).position(|(y, b)| *y == b).unwrap();
        y[hidden] += 1.;
        assert!(propose(&x, &y, &shift).is_none());
    }
}
