use super::super::spectrum;
use super::{Carrier, Mat, Panel, fit, solve};
use eqfind_core::linalg::dot;

fn line(rows: &[(f64, f64)], step: f64, bins: usize) -> (f64, f64, f64) {
    let trace = spectrum::trace(bins, rows.iter().map(|&(t, y)| (t * step, y)));
    let mut best = (0., 0., 0.);
    for i in 1..=bins {
        let (x, y) = trace.bin(i);
        let power = x * x + y * y;
        if power > best.2 {
            best = (i as f64 * step, (-y).atan2(x), power);
        }
    }
    best.2 = best.2.sqrt() / rows.len() as f64;
    best
}

fn velocity(rows: &[(f64, f64)]) -> Option<f64> {
    let (f, phase, strength) = line(rows, 2., 800);
    if strength < 0.18 {
        return None;
    }
    let [b, f, q] = fit(rows.len(), 9, [phase, f, 0.], |i, [b, f, q]| {
        let (t, y) = rows[i];
        let (s, c) = (b + f * t + q * t * t).sin_cos();
        (y - c, [-s, -s * t, -s * t * t])
    })?;
    let loss = rows.iter().map(|&(t, y)| (y - (b + f * t + q * t * t).cos()).powi(2)).sum::<f64>();
    (loss < 0.16 * rows.len() as f64 && (30. ..=1600.).contains(&f)).then_some(f)
}

fn nested(rows: &[(f64, f64)]) -> Option<[f64; 3]> {
    let mut cells = Vec::new();
    let mut local = Vec::new();
    for i in -20..=20 {
        let t = i as f64 * 0.1;
        local.clear();
        local.extend(rows.iter().filter(|(x, _)| (x - t).abs() < 0.115).map(|&(x, y)| (x - t, y)));
        if local.len() >= 15
            && let Some(v) = velocity(&local)
        {
            cells.push((t, v));
        }
    }
    let n = cells.len();
    if n < 9 || cells[n - 1].0 - cells[0].0 < 1. {
        return None;
    }
    let mut m = Mat::zeros(n, 3);
    let y: Vec<_> = cells.iter().map(|(_, v)| v * v).collect();
    let mut err = vec![0.; n];
    let mut best = f64::INFINITY;
    let mut seed = None;
    for i in 4..=60 {
        let k = i as f64 * 0.04;
        for (j, &(t, _)) in cells.iter().enumerate() {
            let (s, c) = (2. * k * t).sin_cos();
            m.row_mut(j).copy_from_slice(&[1., s, c]);
        }
        let Some(p) = solve(&mut m, &y) else { continue };
        let g = (2. * p[0]).sqrt();
        let b = (-p[1]).atan2(p[2]) / 2.;
        for (e, &(t, v)) in err.iter_mut().zip(&cells) {
            *e = (g * (k * t + b).cos().abs() - v).abs();
        }
        let score = *err.select_nth_unstable_by(n / 2, f64::total_cmp).1;
        if score < best {
            seed = Some([g, k, b]);
            best = score;
        }
    }
    let [g, k, b] = fit(n, 12, seed?, |i, [g, k, b]| {
        let (t, v) = cells[i];
        let (s, c) = (k * t + b).sin_cos();
        let e = v - g * c.abs();
        let w = (1. + (e / 1.5).powi(2)).sqrt().sqrt().recip();
        let d = -w * g * s * c.signum();
        (w * e, [w * c.abs(), d * t, d])
    })?;
    (k > 0. && g > 0.).then_some([g / k, k, b])
}

pub(super) fn estimate(panel: &Panel<'_>) -> Option<Carrier> {
    let n = panel.y.len();
    let mean = panel.z.iter().sum::<f64>() / n as f64;
    let variance = dot(&panel.z, &panel.z) / n as f64 - mean * mean;
    let mut best = 0.3;
    let mut axis = None;
    let mut order: Vec<_> = (0..n).collect();
    let mut gaps = vec![(0., 0.); n - 1];
    for j in 0..panel.x.cols() {
        order.sort_unstable_by(|&i, &k| panel.x[(i, j)].total_cmp(&panel.x[(k, j)]));
        for (p, pair) in gaps.iter_mut().zip(order.windows(2)) {
            let (i, k) = (pair[0], pair[1]);
            let d = panel.x[(k, j)] - panel.x[(i, j)];
            *p = (if d == 0. { f64::INFINITY } else { d }, (panel.z[k] - panel.z[i]).powi(2));
        }
        let m = n / 12;
        gaps.select_nth_unstable_by(m, |a, b| a.0.total_cmp(&b.0));
        let score = gaps[..m].iter().map(|v| v.1).sum::<f64>() / (2. * variance * m as f64);
        if score < best && gaps[m].0.is_finite() {
            axis = Some(j);
            best = score;
        }
    }
    let axis = axis?;
    let center = panel.x.col_iter(axis).sum::<f64>() / n as f64;
    let size = (panel.x.col_iter(axis).map(|t| (t - center).powi(2)).sum::<f64>() / n as f64).sqrt();
    let rows: Vec<_> = panel.x.col_iter(axis).zip(&panel.z).map(|(t, &y)| ((t - center) / size, y)).collect();
    let (f, b, strength) = line(&rows, 0.25, 6400);
    if strength > 0.32 {
        return Some(Carrier { axis, frequency: f / size, phase: b - f * center / size, inner: None });
    }
    let [a, k, offset] = nested(&rows)?;
    let (mut re, mut im) = (0., 0.);
    for &(t, y) in &rows {
        let (s, c) = (a * (k * t + offset).sin()).sin_cos();
        re += y * c;
        im -= y * s;
    }
    (re.hypot(im) > 0.15 * n as f64).then_some(Carrier { axis, frequency: k / size, phase: im.atan2(re), inner: Some([a, offset - k * center / size]) })
}
