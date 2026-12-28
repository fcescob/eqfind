use super::*;

fn onset(s: &Solver, y: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if y.len() < 4 * d + 10 || d > 6 {
        return None;
    }
    for (i, u) in s.axes.iter().enumerate() {
        let t = s.cols.col(i);
        let bound = t.iter().copied().fold(f64::INFINITY, f64::min);
        if bound <= 0. || ptp(t) < bound {
            continue;
        }
        let mut h = vec![Expr::one()];
        h.extend(s.axes.iter().cloned());
        h.extend(s.axes.iter().map(|a| a * u.sqrt()));
        let fixed: Vec<_> = h.iter().map(|p| s.cols.eval(p)).collect();
        for (j, a) in s.axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for wave in [a.sin(), a.cos()] {
                let w = s.cols.eval(&wave);
                let mut cols = fixed.clone();
                cols.extend((0..d).map(|k| s.cols.col(k).iter().zip(&w).map(|(x, w)| x * w).collect()));
                let m = cols.len();
                cols.resize(1 + m + d, vec![0.; t.len()]);
                let mut delta = 0.85 * bound;
                let mut previous = 0.08 * norm(y);
                for _ in 0..14 {
                    for (r, &x) in t.iter().enumerate() {
                        let root = (x - delta).sqrt();
                        for k in 0..d {
                            cols[m + k][r] = root * cols[m - d + k][r];
                        }
                    }
                    let design = Mat::from_cols(&cols[..m + d]);
                    if misses(&design, y, previous) {
                        break;
                    }
                    let Ok(fit) = lstsq_gelsy(&design, y, Some(1e-12)) else {
                        break;
                    };
                    let mut r = design.matvec(&fit.x);
                    for (j, v) in r.iter_mut().enumerate() {
                        *v = y[j] - *v;
                    }
                    let loss = norm(&r);
                    if loss >= previous {
                        break;
                    }
                    if loss < 1e-11 * norm(y) {
                        let root = (u - rational(delta)).sqrt();
                        let mut terms = h.clone();
                        terms.extend(s.axes.iter().map(|x| x * &wave));
                        terms.extend(s.axes.iter().map(|x| x * &wave * &root));
                        if let Some(law) = linear(&s.cols, y, &terms)
                            && accepts(&s.cols, y, &law)
                        {
                            return Some(law);
                        }
                        break;
                    }
                    previous = loss;
                    for (r, &x) in t.iter().enumerate() {
                        let amp: f64 = (0..d).map(|k| cols[m + k][r] * fit.x[m + k]).sum();
                        cols[m + d][r] = -0.5 * amp / (x - delta);
                    }
                    let Ok(step) = lstsq_gelsy(&Mat::from_cols(&cols), &r, Some(1e-12)) else {
                        break;
                    };
                    delta += step.x[m + d].clamp(-bound, 0.9 * (bound - delta));
                }
            }
        }
    }
    None
}

fn pole(s: &Solver, y: &[f64]) -> Option<Expr> {
    for (i, g) in s.axes.iter().enumerate() {
        if ptp(s.cols.col(i)) < std::f64::consts::TAU {
            continue;
        }
        for wave in [g.sin(), g.cos()] {
            if !s.cols.eval(&wave).iter().all(|t| *t > 0.) {
                continue;
            }
            for u in &s.axes {
                let mut terms = s.axes.clone();
                terms.extend(s.axes.iter().map(|v| u * v));
                terms.push(u * wave.log());
                let a = Mat::from_cols(&terms.iter().map(|e| s.cols.eval(e)).collect::<Vec<_>>());
                let Ok(fit) = lstsq_gelsy(&a, y, Some(1e-12)) else {
                    continue;
                };
                if fit.rank < terms.len() || fit.x.iter().any(|v| v.abs() > 16. || (v - v.round()).abs() > 0.05) || fit.x.last()?.abs() < 0.5 {
                    continue;
                }
                let base = Expr::sum(terms.iter().zip(fit.x).map(|(x, w)| w.round() as i64 * x));
                let r: Vec<_> = s.cols.eval(&base).iter().zip(y).map(|(b, y)| y - b).collect();
                if r.contains(&0.) {
                    continue;
                }
                for (j, v) in s.axes.iter().enumerate() {
                    for w in &s.axes[..j] {
                        for sign in [1i64, -1] {
                            let p = u * v * w * (v + sign * w);
                            for t in &s.axes {
                                let a = &p * t;
                                let values = s.cols.eval(&a);
                                let lhs: Vec<_> = values.iter().zip(&r).map(|(a, r)| a * r).collect();
                                let mid = eqfind_core::linalg::median(&lhs);
                                if mid == 0. || lhs.iter().filter(|v| (*v - mid).abs() < 0.01 * mid.abs()).count() < y.len() / 2 {
                                    continue;
                                }
                                for x in &s.axes {
                                    let b = t / (u * x);
                                    let rhs: Vec<_> = s.cols.eval(&b).iter().zip(&r).map(|(b, r)| b * r).collect();
                                    let design = Mat::from_cols(&[&lhs, &rhs]);
                                    if !design.is_finite() {
                                        continue;
                                    }
                                    let Ok(c) = lstsq_gelsy(&design, &vec![1.; r.len()], Some(1e-12)) else {
                                        continue;
                                    };
                                    let den = rational(c.x[0]) * &a + rational(c.x[1]) * b;
                                    if den.is_zero() {
                                        continue;
                                    }
                                    let law = &base + Expr::one() / den;
                                    if accepts(&s.cols, y, &law) {
                                        return Some(law);
                                    }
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

fn attenuation(s: &Solver, y: &[f64]) -> Option<Expr> {
    if s.axes.len() > 4 || y.iter().filter(|v| **v == 0.).count() < y.len() / 8 {
        return None;
    }
    for (i, u) in s.axes.iter().enumerate() {
        if !s.cols.col(i).iter().all(|v| *v >= 1.) {
            continue;
        }
        for v in &s.axes {
            if v == u {
                continue;
            }
            let h = (u.log() / (v.powi(2) + u.sqrt())).sqrt();
            for w in &s.axes {
                for power in [2, 4] {
                    let growth = w + w.powi(power);
                    let t = s.cols.eval(&growth);
                    let rows: Vec<_> = (0..y.len()).filter(|&j| t[j] < 12. && y[j] != 0.).collect();
                    if rows.len() < 12 || rows.len() == y.len() {
                        continue;
                    }
                    let cols = Columns::new(&s.x.select_rows(&rows));
                    let mut terms = vec![Expr::one(), u.clone(), v.clone(), u.powi(2), v.powi(2), u * v, u.powi(2) * v, u * v.powi(2)];
                    terms.push(growth.exp());
                    for sign in [1i64, -1] {
                        let outer = u + sign * w + &h;
                        let z: Vec<_> = cols.eval(&(v / &outer)).into_iter().zip(&rows).map(|(z, &j)| z / y[j]).collect();
                        let Some(p) = linear(&cols, &z, &terms) else {
                            continue;
                        };
                        let law = v / (outer * p);
                        if accepts(&s.cols, y, &law) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

fn translated(s: &Solver, y: &[f64]) -> Option<Expr> {
    if s.axes.len() > 3 {
        return None;
    }
    for (i, u) in s.axes.iter().enumerate() {
        let x = s.cols.col(i);
        let mut h = vec![Expr::one(), u.clone()];
        for (j, v) in s.axes.iter().enumerate() {
            if j == i {
                continue;
            }
            h.extend([u * v, u * v.powi(2)]);
            if s.cols.col(j).iter().all(|v| *v > 0.) {
                h.push(u * v.log());
            }
        }
        let m = h.len();
        let p: Vec<_> = h.iter().map(|t| s.cols.eval(t)).collect();
        for w in [u.sin(), u.cos()] {
            let a = s.cols.eval(&w);
            let z: Vec<_> = y.iter().zip(x).map(|(y, x)| y - x * x).collect();
            let b: Vec<_> = x.iter().zip(&a).map(|(x, w)| (x * w).powi(2)).collect();
            let design = Mat::from_fn(y.len(), 3 * m + 2, |r, j| match j / m {
                0 => z[r] * z[r] * p[j][r],
                1 => -2. * z[r] * x[r] * p[j - m][r],
                2 => x[r] * x[r] * p[j - 2 * m][r],
                _ => -a[r] * a[r] * if j == 3 * m { 2. * x[r] } else { 1. },
            });
            let Ok(fit) = lstsq_gelsy(&design, &b, Some(1e-12)) else {
                continue;
            };
            let k = fit.x[3 * m];
            if fit.rank < design.cols() || (k * k - fit.x[3 * m + 1]).abs() > 1e-7 || !(1e-7..1e5).contains(&k.abs()) {
                continue;
            }
            let size = max_abs(&fit.x[..m]);
            if (0..m).any(|j| (k * fit.x[j] - fit.x[j + m]).abs() > 1e-7 * size || (k * k * fit.x[j] - fit.x[j + 2 * m]).abs() > 1e-7 * size) {
                continue;
            }
            let shift = [Expr::one().sin(), Expr::one().cos()].into_iter().find(|t| (t.eval_at(&[]) - k).abs() < 1e-9).unwrap_or_else(|| rational(k));
            let scale = 1. / fit.x[0].sqrt();
            if !(1e-8..1e8).contains(&scale) {
                continue;
            }
            let poly = Expr::sum(h.iter().zip(&fit.x).filter(|&(_, c)| c.abs() > size * 1e-8).map(|(t, c)| rational(c * scale * scale) * t));
            for sign in [1i64, -1] {
                let law = (u + &shift) * (u + sign * &rational(scale) * &w / poly.sqrt());
                if accepts(&s.cols, y, &law) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn propose(s: &Solver, y: &[f64]) -> Option<Expr> {
    pole(s, y).or_else(|| attenuation(s, y)).or_else(|| translated(s, y)).or_else(|| onset(s, y))
}
