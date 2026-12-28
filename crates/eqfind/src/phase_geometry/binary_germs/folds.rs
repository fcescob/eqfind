use super::{Expr, Pair, fit, num, project, ptp};

fn stationary(p: &Pair<'_>, order: &[usize]) -> Option<Expr> {
    let n = order.len();
    let ([offset, slope], _) = project(n / 8, |j| {
        let i = order[j];
        (p.y[i], [1., p.b[i]])
    })?;
    let z: Vec<_> = order.iter().map(|&i| p.y[i] - offset - slope * p.b[i]).collect();
    let span = ptp(&z);
    if !span.is_normal() || ptp(&z[..n / 8]) > 0.02 * span {
        return None;
    }
    let start = z.iter().position(|v| v.abs() > 0.2 * span)?;
    let aperture = 1.35 * p.a[order[start]].abs();
    let count = order.partition_point(|&i| p.a[i].abs() <= aperture);
    if count < 24 || count - start < 6 {
        return None;
    }
    let energy = super::dot(&z[..count], &z[..count]) / count as f64;
    for power in 2..=10 {
        let mut best = 0.001 * span.powi(2);
        let mut seed = None;
        let t: Vec<_> = order[..count].iter().map(|&i| (p.a[i] / aperture).powi(power)).collect();
        for k in 1..=24 {
            let omega = k as f64 * 0.5;
            let Some(([u, v, f, g], loss)) = project(count, |j| {
                let (s, c) = (omega * t[j]).sin_cos();
                (z[j], [1., p.b[order[j]], s, c])
            }) else {
                continue;
            };
            let err = loss * energy;
            if err < best {
                best = err;
                let phase = (-f).atan2(g).rem_euclid(std::f64::consts::TAU);
                seed = Some([u + offset, v + slope, f.hypot(g), phase, omega / aperture.powi(power)]);
            }
        }
        if let Some(state) = seed
            && let Some(law) = extend(p, order, count, span, power, state)
        {
            return Some(law);
        }
    }
    None
}

fn extend(p: &Pair<'_>, order: &[usize], count: usize, span: f64, power: i32, mut state: [f64; 5]) -> Option<Expr> {
    let n = order.len();
    let t: Vec<_> = order.iter().map(|&i| p.a[i].powf(f64::from(power))).collect();
    let mut end = count;
    loop {
        state = fit(end, 7, state, |j, [u, v, r, phase, w]| {
            let i = order[j];
            let (s, c) = (phase + w * t[j]).sin_cos();
            (p.y[i] - u - v * p.b[i] - r * c, [1., p.b[i], c, -r * s, -r * s * t[j]])
        })?;
        let [u, v, r, phase, w] = state;
        if (0..end).any(|j| {
            let i = order[j];
            (p.y[i] - u - v * p.b[i] - r * (phase + w * t[j]).cos()).abs() > 1e-6 * span
        }) {
            return None;
        }
        if end == n {
            break;
        }
        let bound = 16. * t[end - 1].abs();
        end = t.partition_point(|&v| v.abs() <= bound).max(end + 1);
    }
    let [u, v, r, phase, w] = state;
    let (a, b) = p.vars();
    let t = a.pow(&Expr::float(f64::from(power)));
    p.replay(num(u) + num(v) * b + num(r) * (num(phase) + num(w) * t).cos())
}

fn laurent(p: &Pair<'_>, order: &[usize]) -> Option<Expr> {
    let n = order.len();
    let gain = 0.5 * ptp(p.y);
    let offset = p.y.iter().copied().fold(f64::INFINITY, f64::min) + gain;
    let v: Vec<_> = p.y.iter().map(|y| ((y - offset) / gain).clamp(-1., 1.)).collect();
    if v.iter().filter(|z| z.abs() > 0.95).count() * 12 < n {
        return None;
    }
    let away = &order[n / 2..];
    let ([h, u, c, d, q, r], loss) = project(away.len(), |j| {
        let i = away[j];
        let a = p.a[i];
        (v[i].asin(), [1., a, a * a, a * a * a, 1. / a, p.b[i] / a])
    })?;
    let w = (-6. * d / u).sqrt();
    if loss > 0.001 || !w.is_normal() {
        return None;
    }
    let b = -2. * c / (w * w);
    let mut state = [offset, gain, h - b, u / w, b, q, r, w];
    for section in [away, order] {
        state = fit(section.len(), 7, state, |j, [m, g, h, u, v, q, r, w]| {
            let i = section[j];
            let (a, b) = (p.a[i], p.b[i]);
            let (f, t) = (w * a).sin_cos();
            let (s, c) = (h + u * f + v * t + (q + r * b) / a).sin_cos();
            let z = g * c;
            (p.y[i] - m - g * s, [1., s, z, z * f, z * t, z / a, z * b / a, z * a * (u * t - v * f)])
        })?;
    }
    let [m, g, h, u, v, q, r, w] = state;
    let (a, b) = p.vars();
    let t = num(w) * a.clone();
    let phase = num(h) + num(u) * t.sin() + num(v) * t.cos() + (num(q) + num(r) * b) / a;
    p.replay(num(m) + num(g) * phase.sin())
}

pub(super) fn propose(p: &Pair<'_>, order: &mut [usize]) -> Option<Expr> {
    order.sort_unstable_by(|&i, &j| p.a[i].abs().total_cmp(&p.a[j].abs()));
    stationary(p, order).or_else(|| laurent(p, order))
}
