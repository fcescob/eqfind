use super::*;

fn regress(a: &Mat, y: &[f64]) -> Option<Vec<f64>> {
    if !a.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let fit = lstsq_gelsy(a, y, Some(1e-12)).ok()?;
    (fit.rank == a.cols() && a.row_iter().zip(y).all(|(r, t)| (dot(r, &fit.x) - t).abs() < 2e-7 * (1. + t.abs()))).then_some(fit.x)
}

pub(super) fn inverse(s: &Solver, z: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if d > 5 || max_abs(z) < 0.25 || z.iter().filter(|v| v.abs() < 0.25).count() < z.len() / 2 {
        return None;
    }
    let mut ids: Vec<_> = (0..z.len()).filter(|&i| (1e-12..0.65).contains(&z[i].abs())).collect();
    if ids.len() < 28 {
        return None;
    }
    ids.sort_unstable_by(|&i, &j| z[i].abs().total_cmp(&z[j].abs()));
    let panel = s.x.select_rows(&ids);
    let cols = Columns::new(&panel);
    let mut basis = s.axes.clone();
    for a in &s.axes {
        for b in &s.axes {
            basis.push(a * b.powi(2));
        }
    }
    if basis.len() + 10 > ids.len() {
        return None;
    }
    let n = ids.len();
    let columns: Vec<_> = basis.iter().map(|e| cols.eval(e)).collect();
    let test = directions(&Mat::from_cols(&columns), basis.len()..basis.len() + 6);
    let mut cross = vec![0.; n];
    let mut square = vec![0.; n];
    let mut weights = vec![0.; n];
    let mut design = Mat::zeros(n, basis.len() + 2);
    let mut rhs = vec![0.; n];
    for (i, u) in s.axes.iter().enumerate() {
        let x = cols.col(i);
        let t: Vec<_> = ids.iter().zip(x).map(|(&idx, x)| (x / z[idx].asin()).powi(2)).collect();
        for (j, v) in s.axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for k in 0..=d {
                let other = if k == d { Expr::one() } else { Expr::sym(k) };
                for a in [1i64, -1] {
                    for b in [-1i64, 0, 1] {
                        let sum = u + a * &v.powi(2) + Expr::int(b.into());
                        let q = cols.eval(&sum);
                        for power in [2, 4] {
                            let mut valid = true;
                            for r in 0..n {
                                let scale = if k == d { 1. } else { cols.col(k)[r] } / (x[r] * q[r].powi(power));
                                let h = t[r] * scale;
                                let g = x[r] * x[r] * scale;
                                if !(h.abs() < 1e15 && g.abs() < 1e15) {
                                    valid = false;
                                    break;
                                }
                                weights[r] = 1. / (1. + h.abs() + g.abs()).powi(2);
                                rhs[r] = h * h;
                                cross[r] = 2. * g * h;
                                square[r] = g * g;
                            }
                            if !valid {
                                continue;
                            }
                            let project = |v: &[f64]| std::array::from_fn::<_, 6, _>(|i| dot(test.row(i), v));
                            let (a, b, c) = (project(&rhs), project(&cross), project(&square));
                            let (aa, bb, cc) = (dot(&a, &a), dot(&b, &b), dot(&c, &c));
                            let (ab, bc, ac) = (dot(&a, &b), dot(&b, &c), dot(&a, &c));
                            let volume = aa * bb * cc;
                            if volume + 2. * ab * bc * ac - aa * bc * bc - bb * ac * ac - cc * ab * ab > 1e-8 * volume {
                                continue;
                            }
                            for r in 0..n {
                                let w = weights[r];
                                rhs[r] *= w;
                                design[(r, 0)] = w * cross[r];
                                design[(r, 1)] = w * square[r];
                                for (p, col) in columns.iter().enumerate() {
                                    design[(r, p + 2)] = w * col[r];
                                }
                            }
                            let Some(fit) = regress(&design, &rhs) else {
                                continue;
                            };
                            if (fit[0] * fit[0] + fit[1]).abs() > 1e-6 * (1. + fit[1].abs()) {
                                continue;
                            }
                            let size = max_abs(&fit[2..]);
                            let support: Vec<_> = fit[2..].iter().enumerate().filter_map(|(i, c)| (c.abs() > size * 1e-7).then_some(i)).collect();
                            if !(1..=4).contains(&support.len()) {
                                continue;
                            }
                            let keep: Vec<_> = [0, 1].into_iter().chain(support.iter().map(|i| i + 2)).collect();
                            let Some(beta) = regress(&design.select_cols(&keep), &rhs) else {
                                continue;
                            };
                            let scale = max_abs(&beta[2..]).powf(-0.25);
                            if !(1e-8..1e8).contains(&scale) {
                                continue;
                            }
                            let r = Expr::sum(support.iter().zip(&beta[2..]).map(|(&j, c)| rational(c * scale.powi(4)) * &basis[j]));
                            let shift = rational(beta[0] * scale * scale) * u.powi(2);
                            let lift = u * sum.powi(power.into()) * r.sqrt() / &other;
                            for sign in [1i64, -1] {
                                let law = (rational(scale) * u / (&shift + sign * &lift).sqrt()).sin();
                                if accepts(&s.cols, z, &law) {
                                    return Some(law);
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

pub(super) fn envelope(s: &Solver, y: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if d > 4 || y.contains(&0.) {
        return None;
    }
    let mut scales = Vec::new();
    let mut basis = vec![Expr::one()];
    for (i, a) in s.axes.iter().enumerate() {
        for b in &s.axes[..=i] {
            basis.push(a * b);
        }
        for b in &s.axes {
            scales.push(a.powi(2) * b);
        }
    }
    for (i, u) in s.axes.iter().enumerate() {
        for v in &s.axes {
            for w in &s.axes {
                if v != w {
                    basis.push(u * (v - w).exp());
                }
            }
        }
        for v in &s.axes[..i] {
            scales.push(u * v);
        }
    }
    if basis.len() + 8 >= y.len() {
        return None;
    }
    let mut envelopes = Vec::new();
    for u in &s.axes {
        for wave in [u.sin(), u.cos()] {
            for (i, v) in s.axes.iter().enumerate() {
                for w in &s.axes[..i] {
                    for a in [1i64, -1] {
                        let e = (v + a * w) / &wave;
                        let z: Vec<_> = s.cols.eval(&e).into_iter().zip(y).map(|(e, y)| e / y).collect();
                        if z.iter().all(|v| *v > 0. && v.is_finite()) {
                            envelopes.push((e, z));
                        }
                    }
                }
            }
        }
    }
    if envelopes.is_empty() {
        return None;
    }
    let a = Mat::from_cols(&basis.iter().map(|b| s.cols.eval(b)).collect::<Vec<_>>());
    if !a.is_finite() {
        return None;
    }
    let q = directions(&a, a.cols()..a.cols() + 6);
    for carrier in &scales {
        let g = s.cols.eval(carrier);
        if g.contains(&0.) {
            continue;
        }
        for (e, v) in &envelopes {
            let z: Vec<_> = v.iter().zip(&g).map(|(v, g)| v * v / g).collect();
            let square: Vec<_> = z.iter().map(|t| t * t).collect();
            let (l, r) = (q.matvec(&z), q.matvec(&square));
            if !(dot(&l, &r).powi(2) > (1. - 1e-10) * dot(&l, &l) * dot(&r, &r)) {
                continue;
            }
            let design = Mat::from_fn(y.len(), basis.len() + 1, |i, j| if j == basis.len() { z[i] } else { a[(i, j)] });
            let Some(beta) = regress(&design, &square) else {
                continue;
            };
            let keep: Vec<_> = beta.iter().enumerate().filter_map(|(i, c)| (c.abs() > max_abs(&beta) * 1e-7).then_some(i)).collect();
            if !(3..=8).contains(&keep.len()) || keep[0] != 0 || keep.last() != Some(&basis.len()) {
                continue;
            }
            let Some(beta) = regress(&design.select_cols(&keep), &square) else {
                continue;
            };
            let shift = beta[beta.len() - 1] * 0.5;
            if (beta[0] + shift * shift).abs() > 1e-7 * (1. + shift * shift) {
                continue;
            }
            let a = max_abs(&beta[1..beta.len() - 1]).powf(-0.25);
            if !(1e-9..1e9).contains(&a) {
                continue;
            }
            let inner = Expr::sum(keep[1..keep.len() - 1].iter().zip(&beta[1..]).map(|(&j, c)| rational(c * a.powi(4)) * &basis[j]));
            for sign in [1i64, -1] {
                let law = e * rational(a) * (Expr::one() / (carrier * (rational(shift * a * a) + sign * &inner.sqrt()))).sqrt();
                if accepts(&s.cols, y, &law) {
                    return Some(law);
                }
            }
        }
    }
    None
}
