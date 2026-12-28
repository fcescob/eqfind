use super::super::{ptp, spectrum::strongest_real};
use super::{Data, Expr, Mat, PI, all_finite, fit, max_abs, median, solve};

fn center(t: &[f64], z: &[f64], order: &[usize]) -> Option<[f64; 3]> {
    let (a, m, b) = (order[0], order[order.len() / 2], *order.last()?);
    let span = t[b] - t[a];
    let diff = z[b] - z[a];
    let u = (t[m] - t[a]) / span;
    let v = (z[m] - z[a]) / diff;
    if !(0. < u && u < 1. && 0. < v && v < 1.) || (v - u).abs() < 1e-8 {
        return None;
    }
    let mut last = 0.;
    for i in 1..16 {
        let f = (z[order[i * order.len() / 16]] - z[a]) / diff;
        if f < last || f > 1. {
            return None;
        }
        last = f;
    }
    let (mut lo, mut hi) = if v > u { (0_f64, 32_f64) } else { (-32., 0.) };
    for _ in 0..48 {
        let s = 0.5 * (lo + hi);
        if (u * s.exp_m1()).ln_1p() / s < v {
            lo = s;
        } else {
            hi = s;
        }
    }
    let s = 0.5 * (lo + hi);
    let h = t[a] - span / s.exp_m1();
    let gain = diff / s;
    let offset = z[a] - gain * (t[a] - h).abs().ln();
    if t.iter().zip(z).any(|(&t, &z)| (z - gain * (t - h).abs().ln() - offset).abs() > 1e-5 * diff.abs()) {
        return None;
    }
    fit(t.len(), 4, [h, gain, offset], |i, [h, g, b]| {
        let r = t[i] - h;
        let l = r.abs().ln();
        (z[i] - (g * l + b), [-g / r, l, 1.])
    })
}

fn nested(data: &Data<'_>, i: usize, order: &[usize]) -> Option<Expr> {
    let x = data.x;
    if x.col_iter(i).any(|h| h == 0.) || data.y.contains(&0.) {
        return None;
    }
    let t: Vec<_> = x.col_iter(i).map(|v| v.abs().ln()).collect();
    let mut z = vec![0.; t.len()];
    for j in (0..x.cols()).map(Some).chain([None]) {
        let value = |l: usize| j.map_or(1., |k| x[(l, k)]);
        for (l, r) in z.iter_mut().enumerate() {
            *r = x[(l, i)] * value(l) / data.y[l];
        }
        if let Some([h, gain, offset]) = center(&t, &z, order)
            && let Some(law) = data.finish(|num| {
                let a = Expr::sym(i);
                let inner = a.abs().log() - num(h);
                let b = if offset.abs() < 1e-13 * gain.abs() { Expr::zero() } else { num(offset) };
                a * j.map_or_else(Expr::one, Expr::sym) / (num(gain) * inner.abs().log() + b)
            })
        {
            return Some(law);
        }
    }
    None
}

fn direction(x: &Mat, y: &[f64], order: &[usize], [u, v, t]: [usize; 3]) -> Option<f64> {
    let mut slopes = Vec::with_capacity(order.len());
    for rows in order.windows(4) {
        let mut a = 0.;
        let mut b = 0.;
        for &i in rows {
            let mut d = 1.;
            for &j in rows {
                if i != j {
                    d *= x[(i, t)] - x[(j, t)];
                }
            }
            let w = y[i] / d;
            a += w * x[(i, u)];
            b += w * x[(i, v)];
        }
        let r = -a / b;
        if r.is_finite() {
            slopes.push(r);
        }
    }
    if slopes.len() < y.len() / 2 {
        return None;
    }
    let m = median(&slopes);
    (m.is_normal() && slopes.iter().filter(|&&q| (q - m).abs() < 0.001 * m.abs()).count() * 2 > slopes.len()).then_some(m)
}

fn invert(data: &Data<'_>, order: &[usize], axes: [usize; 3]) -> Option<Expr> {
    let (x, y) = (data.x, data.y);
    let [u, v, t] = axes;
    let r = direction(x, y, order, axes)?;
    let z: Vec<_> = x.row_iter().zip(y).map(|(p, &y)| (p[u] + r * p[v]) * y).collect();
    let n = z.len();
    let tail = &order[2 * n / 3..];
    let mean = tail.iter().map(|&i| x[(i, t)].abs().ln()).sum::<f64>() / tail.len() as f64;
    let scale =
        tail.iter().map(|&i| (x[(i, t)].abs().ln() - mean) * z[i]).sum::<f64>() / tail.iter().map(|&i| (x[(i, t)].abs().ln() - mean).powi(2)).sum::<f64>();
    let arg = x.col(t);
    let step = PI / (4. * max_abs(&arg));
    for s in [scale.recip(), 1.] {
        let e: Vec<_> = z.iter().map(|t| (s * t).exp()).collect();
        if !all_finite(&e) || !ptp(&e).is_normal() {
            continue;
        }
        let a = median(&tail.iter().map(|&i| e[i] / arg[i]).collect::<Vec<_>>());
        let peak = strongest_real::<144>(step, 2, arg.iter().zip(&e).map(|(&t, &v)| (t, v - a * t)))?;
        let k = peak.rate.abs();
        let mut h = Mat::from_fn(n, 4, |i, j| match j {
            0 => (k * arg[i]).cos(),
            1 => (k * arg[i]).sin(),
            2 => arg[i],
            _ => 1.,
        });
        let Some(p) = solve(&mut h, &e) else { continue };
        let initial = [s, r * s, k, p[0], p[1], p[2], p[3]];
        let Some([a, b, k, p, q, m, d]) = fit(n, 14, initial, |i, [a, b, k, p, q, m, d]| {
            let (h, l) = (x[(i, u)] * y[i], x[(i, v)] * y[i]);
            let g = (a * h + b * l).exp();
            let t = arg[i];
            let (si, co) = (k * t).sin_cos();
            (g - (p * co + q * si + m * t + d), [-g * h, -g * l, t * (q * co - p * si), co, si, t, 1.])
        }) else {
            continue;
        };
        if let Some(law) = data.finish(|num| {
            let tiny = |v: f64| if v.abs() < 1e-12 * p.hypot(q) { Expr::zero() } else { num(v) };
            let phase = num(k) * Expr::sym(t);
            let inner = tiny(p) * phase.cos() + tiny(q) * phase.sin() + num(m) * Expr::sym(t) + tiny(d);
            inner.log() / (num(a) * Expr::sym(u) + num(b) * Expr::sym(v))
        }) {
            return Some(law);
        }
    }
    None
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let (n, d) = data.x.shape();
    if !(1..=5).contains(&d) {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    for i in 0..d {
        let t = |l: usize| data.x[(l, i)];
        order.sort_unstable_by(|&a, &b| t(a).abs().total_cmp(&t(b).abs()));
        if let Some(law) = nested(data, i, &order) {
            return Some(law);
        }
        if !(3..=4).contains(&d) || max_abs(data.y) < 8. * data.size {
            continue;
        }
        order.sort_unstable_by(|&a, &b| t(a).total_cmp(&t(b)));
        for u in 0..d {
            for v in u + 1..d {
                if u != i
                    && v != i
                    && let Some(law) = invert(data, &order, [u, v, i])
                {
                    return Some(law);
                }
            }
        }
    }
    None
}
