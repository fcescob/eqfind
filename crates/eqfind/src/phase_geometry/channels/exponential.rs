use super::{Data, Expr, Mat, PI, all_finite, axpy, dot, fit, max_abs, median, norm, solve, with_trend};

fn growth(data: &Data<'_>, numerator: Option<(usize, i64)>, z: &[f64]) -> Option<Expr> {
    let x = data.x;
    let (n, d) = x.shape();
    let size = median(&z.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !size.is_normal() || !all_finite(z) || max_abs(z) < 1e5 * size {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    let count = (n / 10).max(16);
    order.select_nth_unstable_by(count, |&i, &j| z[j].abs().total_cmp(&z[i].abs()));
    let tail = &order[..count];
    for t in 0..d {
        let u = x.col(t);
        let mid = tail.iter().map(|&i| u[i]).sum::<f64>() / count as f64;
        let var = tail.iter().map(|&i| (u[i] - mid).powi(2)).sum::<f64>();
        if !var.is_normal() {
            continue;
        }
        for axis in (0..d).map(Some).chain([None]) {
            let weight = |i: usize| axis.map_or(1., |j| x[(i, j)]);
            let log = |i: usize| (z[i] / weight(i)).abs().ln();
            let mut rate = tail.iter().map(|&i| (u[i] - mid) * log(i)).sum::<f64>() / var;
            let constant = tail.iter().map(|&i| log(i) - rate * u[i]).sum::<f64>() / count as f64;
            if !constant.is_finite() || tail.iter().any(|&i| (log(i) - rate * u[i] - constant).abs() > 1e-3) {
                continue;
            }
            let mut gain = constant.exp().copysign(z[tail[0]] / weight(tail[0]));
            let mut b = vec![0.; d + 1];
            let mut rhs = vec![0.; n];
            let mut a = Mat::zeros(n, d + 3);
            for _ in 0..7 {
                for (i, r) in x.row_iter().enumerate() {
                    let w = 1. / z[i].hypot(size);
                    let v = weight(i) * (rate * u[i]).exp();
                    let y = gain * v + dot(r, &b[..d]) + b[d];
                    rhs[i] = w * (z[i] - y);
                    let row = a.row_mut(i);
                    for (p, &x) in row.iter_mut().zip(r) {
                        *p = w * x;
                    }
                    row[d..].copy_from_slice(&[w, w * v, w * v * gain * u[i]]);
                }
                if max_abs(&rhs) < 1e-14 {
                    break;
                }
                let Some(step) = solve(&mut a, &rhs) else { break };
                axpy(1., &step[..=d], &mut b);
                gain += step[d + 1];
                rate += step[d + 2];
            }
            if max_abs(&rhs) < 1e-9
                && let Some(law) = data.finish(|num| {
                    let m = axis.map_or_else(Expr::one, Expr::sym);
                    let f = with_trend(num(gain) * m * (num(rate) * Expr::sym(t)).exp(), x, &b, size, num);
                    if let Some((j, p)) = numerator { Expr::sym(j).powi(p) / f } else { f }
                })
            {
                return Some(law);
            }
        }
    }
    None
}

fn modulated(data: &Data<'_>, i: usize, j: usize, sign: f64, mid: f64, log: &[f64]) -> Option<Expr> {
    let x = data.x;
    let n = x.rows();
    let t: Vec<_> = x.row_iter().map(|r| r[i] / r[j]).collect();
    if !all_finite(&t) {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    let cut = 4 * n / 5;
    order.select_nth_unstable_by(cut, |&a, &b| t[a].abs().total_cmp(&t[b].abs()));
    let span = t[order[cut]].abs();
    if !span.is_normal() {
        return None;
    }
    let mut best = 0.1 * norm(log);
    let mut initial = None;
    let mut h = Mat::zeros(cut, 3);
    let y: Vec<_> = order[..cut].iter().map(|&a| log[a]).collect();
    for bin in 1..=64 {
        let k = bin as f64 * PI / (8. * span);
        for (l, &idx) in order[..cut].iter().enumerate() {
            let (s, c) = (k * t[idx]).sin_cos();
            h.row_mut(l).copy_from_slice(&[1., s, c]);
        }
        let Ok(b) = super::lstsq_gelsy(&h, &y, Some(1e-12)) else { continue };
        let e = h.row_iter().zip(&y).map(|(r, y)| (dot(r, &b.x) - y).powi(2)).sum::<f64>().sqrt();
        if e < best {
            best = e;
            initial = Some([mid, b.x[0], b.x[1], b.x[2], k]);
        }
    }
    let eval = |l: usize, [a, b, p, q, k]: [f64; 5]| {
        let r = order[l];
        let u = x[(r, i)];
        let z = sign * data.y[r] - a * u;
        let (s, c) = (k * t[r]).sin_cos();
        let w = (z / (data.y[r].abs() + 0.01 * data.size)).min(1.);
        let step = z.ln() - b - p * s - q * c;
        (step * w, [u / z, 1., s, c, (p * c - q * s) * t[r]].map(|g| w * g))
    };
    let p = fit(cut, 14, initial?, eval)?;
    if (0..cut).any(|l| eval(l, p).0.abs() > 1e-6) {
        return None;
    }
    let [a, b, p, q, k] = fit(n, 6, p, eval)?;
    data.finish(|num| {
        let angle = num(k) * Expr::sym(i) / Expr::sym(j);
        let f = if q.abs() < 1e-12 * p.abs() { num(p) * angle.sin() } else { num(p) * angle.sin() + num(q) * angle.cos() };
        num(sign * a) * Expr::sym(i) + num(sign * b.exp()) * f.exp()
    })
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let (x, y) = (data.x, data.y);
    if let Some(law) = growth(data, None, y) {
        return Some(law);
    }
    if y.iter().all(|&v| v != 0.) {
        let mut z = vec![0.; x.rows()];
        for power in 1..=3 {
            for i in 0..x.cols() {
                for (p, (u, &v)) in z.iter_mut().zip(x.col_iter(i).zip(y)) {
                    *p = u.powi(power) / v;
                }
                if let Some(f) = growth(data, Some((i, i64::from(power))), &z) {
                    return Some(f);
                }
            }
        }
    }
    if max_abs(y) < 8. * data.size {
        return None;
    }
    for i in 0..x.cols() {
        for sign in [1., -1.] {
            let mut lo = f64::NEG_INFINITY;
            let mut hi = f64::INFINITY;
            for (u, &z) in x.col_iter(i).zip(y) {
                if u > 0. {
                    hi = hi.min(sign * z / u);
                } else if u < 0. {
                    lo = lo.max(sign * z / u);
                }
                if lo >= hi {
                    break;
                }
            }
            if !(lo < hi && hi - lo < 0.05 * (hi.abs() + lo.abs())) {
                continue;
            }
            let mid = 0.5 * (lo + hi);
            let log: Vec<_> = x.col_iter(i).zip(y).map(|(u, &v)| (sign * v - mid * u).ln()).collect();
            if !all_finite(&log) {
                continue;
            }
            for j in 0..x.cols() {
                if j != i
                    && let Some(f) = modulated(data, i, j, sign, mid, &log)
                {
                    return Some(f);
                }
            }
        }
    }
    None
}

fn silent(x: &Mat, y: &[f64], axis: usize, den: &[f64], order: &[usize]) -> Option<[f64; 2]> {
    let rows = &order[..32];
    let z: Vec<_> = rows.iter().map(|&i| (y[i].acos() * den[i].abs()).ln()).collect();
    let mut best = 16;
    let mut seed = None;
    for i in 0..12 {
        for j in 0..i {
            let a = (z[i] - z[j]) / (x[(rows[i], axis)] - x[(rows[j], axis)]);
            let b = z[i] - a * x[(rows[i], axis)];
            if !a.is_normal() || !b.is_finite() {
                continue;
            }
            let count = rows.iter().zip(&z).filter(|&(&r, &v)| (v - a * x[(r, axis)] - b).abs() < 1e-5).count();
            if count > best {
                best = count;
                seed = Some([a, b.exp()]);
            }
        }
    }
    seed
}

pub(super) fn folded(data: &Data<'_>) -> Option<Expr> {
    let x = data.x;
    let y = data.y;
    let d = x.cols();
    if !(3..=6).contains(&d) || max_abs(y) > 1. || y.iter().all(|v| v.abs() < 0.9) {
        return None;
    }
    let mut den = vec![0.; y.len()];
    let mut order: Vec<_> = (0..y.len()).collect();
    for v in 0..d {
        order.sort_unstable_by(|&a, &b| x[(a, v)].abs().total_cmp(&x[(b, v)].abs()));
        if x[(order[31], v)].abs() > 0.25 * x[(order[y.len() / 2], v)].abs() {
            continue;
        }
        for i in 0..d {
            for j in i + 1..d {
                for sign in [1., -1.] {
                    for (p, r) in den.iter_mut().zip(x.row_iter()) {
                        *p = r[i] + sign * r[j];
                    }
                    if den.contains(&0.) {
                        continue;
                    }
                    for t in 0..d {
                        if t == v {
                            continue;
                        }
                        let Some([a, b]) = silent(x, y, t, &den, &order) else { continue };
                        for power in 2_i32..=12 {
                            let eval = |l: usize, [k, h, g]: [f64; 3]| {
                                let w = x[(l, t)];
                                let e = (k * w).exp() / den[l];
                                let m = x[(l, v)].powi(power);
                                let (s, c) = (h * e + g * m).sin_cos();
                                (c - y[l], [s * h * e * w, s * e, s * m])
                            };
                            let mut num = 0.;
                            let mut scale = 0.;
                            for l in 0..x.rows() {
                                let (r, p) = eval(l, [a, b, 0.]);
                                num += r * p[2];
                                scale += p[2] * p[2];
                            }
                            let Some([k, h, g]) = fit(x.rows(), 10, [a, b, num / scale], eval) else { continue };
                            if (0..8).any(|l| eval(l, [k, h, g]).0.abs() > 1e-9) {
                                continue;
                            }
                            if let Some(law) = data.finish(|num| {
                                let d = Expr::sym(i) + num(sign) * Expr::sym(j);
                                (num(h) * (num(k) * Expr::sym(t)).exp() / d + num(g) * Expr::sym(v).powi(i64::from(power))).cos()
                            }) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}
