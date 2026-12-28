use super::*;

impl Trend {
    pub(super) fn secant(&self, panel: &Panel) -> Option<Expr> {
        let v = self.axis.v?;
        let n = self.points.len();
        let b: Vec<_> = self.b.iter().copied().map(power).collect::<Option<_>>()?;
        let scale = panel.carrier(&b);
        let base = predict(&scale, &panel.cols)?;
        let sample = [n / 10, n / 4, n / 2, 3 * n / 4, 9 * n / 10].map(|i| self.points[i]);
        let y = sample.map(|(_, i)| panel.y[i] / base[i]);
        if !all_finite(&y) || sample[0].0 <= 0. || sample[4].0 <= sample[0].0 {
            return None;
        }
        let z = sample.map(|(t, _)| (t / sample[2].0).sqrt());
        let bank: [[f64; 5]; 49] = std::array::from_fn(|i| z.map(|u| u.powi(i as i32 - 24)));
        let axis = Expr::sym(self.axis.u) / Expr::sym(v);
        for (i, p) in bank.iter().enumerate() {
            for (j, q) in bank[..i].iter().enumerate() {
                let det = p[0] * q[4] - p[4] * q[0];
                if !det.is_normal() {
                    continue;
                }
                let a = (y[0] * q[4] - y[4] * q[0]) / det;
                let c = (p[0] * y[4] - p[4] * y[0]) / det;
                if !(1..4).all(|k| {
                    let (u, w) = (a * p[k], c * q[k]);
                    (u + w - y[k]).abs() <= 1e-6 * (u.abs() + w.abs())
                }) {
                    continue;
                }
                let exps = [i as i64 - 24, j as i64 - 24];
                let columns = exps.map(|e| axis.powr(e.into(), 2));
                let mut values = [predict(&columns[0], &panel.cols)?, predict(&columns[1], &panel.cols)?];
                let mut units = [1.; 2];
                for (col, unit) in values.iter_mut().zip(&mut units) {
                    for ((x, y), m) in col.iter_mut().zip(panel.y).zip(&base) {
                        *x *= m / y;
                    }
                    *unit = norm(col);
                    for x in col {
                        *x /= *unit;
                    }
                }
                let Some(fit) = solve(&Mat::from_cols(&values), &vec![1.; panel.y.len()]) else { continue };
                let rho = dot(&values[0], &values[1]);
                let sine = (1. - rho * rho).max(0.).sqrt();
                if fit[0].abs().min(fit[1].abs()) * sine <= 64. * f64::EPSILON * (panel.y.len() as f64).sqrt() {
                    let k = usize::from(fit[1].abs() > fit[0].abs());
                    let mut powers = b.clone();
                    powers[self.axis.u] += 6 * exps[k];
                    powers[v] -= 6 * exps[k];
                    let gain = values[k].iter().sum::<f64>() / units[k];
                    if gain.is_normal() {
                        let law = number(gain) * panel.carrier(&powers);
                        if panel.accepts(&law) {
                            return Some(law);
                        }
                    }
                    continue;
                }
                let k = fit[0] / units[0];
                let l = fit[1] / units[1];
                if !(k.is_finite() && l.is_finite()) {
                    continue;
                }
                let simple = |gain: f64| {
                    let q = limit_denominator(gain, 128)?;
                    ((q.to_f64() - gain).abs() < 1e-7 * gain.abs()).then_some(Expr::num(Num::Rat(q)))
                };
                if let (Some(a), Some(b)) = (simple(k), simple(l)) {
                    let main = &scale * (a * &columns[0] + b * &columns[1]);
                    if let Some(law) = variation(panel, &main, &scale, &axis, exps) {
                        return Some(law);
                    }
                    if panel.accepts(&main) {
                        return Some(main);
                    }
                }
                let law = &scale * (number(k) * &columns[0] + number(l) * &columns[1]);
                if panel.accepts(&law) {
                    return Some(law);
                }
            }
        }
        None
    }
}

fn variation(panel: &Panel, main: &Expr, scale: &Expr, axis: &Expr, exps: [i64; 2]) -> Option<Expr> {
    let pred = predict(main, &panel.cols)?;
    let error: Vec<_> = pred.iter().zip(panel.y).map(|(p, y)| (y - p) / y).collect();
    if !(1e-11..1e-5).contains(&max_abs(&error)) {
        return None;
    }
    let ids: Vec<_> = (0..error.len()).filter(|&i| error[i].abs() > 64. * f64::EPSILON).collect();
    let d = panel.cols.dimension();
    if ids.len() < 4 * (d + 1) {
        return None;
    }
    let a = Mat::from_fn(ids.len(), d + 1, |i, j| if j == d { 1. } else { panel.cols.col(j)[ids[i]].abs().ln() });
    let target: Vec<_> = ids.iter().map(|&i| error[i].abs().ln()).collect();
    let (slopes, _) = trimmed(&a, &target)?;
    if slopes[..d].iter().any(|v| v.abs() > 8.) {
        return None;
    }
    let beta: Vec<_> = slopes[..d].iter().map(|v| 12 * v.round() as i64).collect();
    let carrier = scale * panel.carrier(&beta);
    let t = predict(axis, &panel.cols)?;
    let mut ratio = predict(&carrier, &panel.cols)?;
    let mut rhs = error.clone();
    for ((m, z), y) in ratio.iter_mut().zip(&mut rhs).zip(panel.y) {
        let w = 1. / (z.abs() + 1e-13);
        *m *= w / y;
        *z *= w;
    }
    let mut best = 0.01 * norm(&rhs);
    let mut winner = None;
    for k in -24..=24 {
        if exps.contains(&k) {
            continue;
        }
        let p = [exps[0], exps[1], k];
        let mut a = Mat::from_fn(t.len(), 3, |i, j| ratio[i] * t[i].powf(0.5 * p[j] as f64));
        let scales = a.col_norms();
        if scales.iter().any(|q| !q.is_normal()) {
            continue;
        }
        for row in a.as_mut_slice().as_chunks_mut::<3>().0 {
            for (u, s) in row.iter_mut().zip(&scales) {
                *u /= s;
            }
        }
        let Some(mut c) = solve(&a, &rhs) else { continue };
        let loss = a.row_iter().zip(&rhs).map(|(r, y)| (dot(r, &c) - y).powi(2)).sum::<f64>().sqrt();
        if loss < best {
            for (v, s) in c.iter_mut().zip(&scales) {
                *v /= s;
            }
            best = loss;
            winner = Some((p, c));
        }
    }
    let (powers, c) = winner?;
    let delta = Expr::sum(powers.into_iter().zip(c).map(|(p, v)| Expr::float(v) * axis.powr(p.into(), 2)));
    let law = main + carrier * delta;
    panel.accepts(&law).then_some(law)
}
