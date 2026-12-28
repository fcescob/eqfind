use super::*;

fn angle(z: f64) -> (f64, f64) {
    let c = (-z).exp();
    let s = (-(-2. * z).exp_m1()).sqrt();
    let p = s.atan2(c);
    (p.ln(), c / (s * p))
}

fn line(u: impl Iterator<Item = (f64, f64)>, n: usize) -> Option<(f64, f64, f64)> {
    let (mut k, mut x, mut y, mut xx, mut xy, mut yy) = (0, 0., 0., 0., 0., 0.);
    for (a, b) in u {
        k += 1;
        x += a;
        y += b;
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    if k < 12.max(n / 5) {
        return None;
    }
    let m = k as f64;
    let cov = xy - x * y / m;
    let d = cov / (xx - x * x / m);
    let score = d * cov / (yy - y * y / m);
    (d < 0. && score.is_finite()).then_some((score, (y - d * x) / m, d))
}

fn sharpen(carrier: &[f64], gap: &[f64], q: f64, p: f64, d: f64, delta: f64) -> (f64, f64) {
    let mut tips: Vec<_> = carrier.iter().zip(gap).filter(|&(&h, _)| d / h > 0.).map(|(&h, &g)| (h, (-q * (g + delta)).exp())).collect();
    tips.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    tips.truncate(8);
    if tips.first().is_none_or(|t| p * (d / t.0).exp() < 100.) {
        return (p, d);
    }
    let mut best = (f64::INFINITY, p, d);
    for i in -12..=12 {
        let di = f64::from_bits(d.to_bits().wrapping_add_signed(i));
        let di = if (di - di.round()).abs() < 1e-13 * di.abs() { di.round() } else { di };
        let mut scales = [0.; 8];
        for (z, &(h, _)) in scales.iter_mut().zip(&tips) {
            *z = (di / h).exp();
        }
        for j in -32..=32 {
            let pj = f64::from_bits(p.to_bits().wrapping_add_signed(j));
            let mut err = 0.;
            for (&z, &(_, target)) in scales.iter().zip(&tips) {
                err += ((pj * z).cos() - target).powi(2);
                if err >= best.0 {
                    break;
                }
            }
            if err < best.0 {
                best = (err, pj, di);
            }
        }
        if di == di.round() {
            break;
        }
    }
    (best.1, best.2)
}

pub(super) fn search(panel: &Mat, x: &[f64], y: &[f64], j: usize) -> Option<Expr> {
    let span = ptp(y);
    let peak = max_abs(x);
    if !(peak > 0.) {
        return None;
    }
    for sign in [1., -1.] {
        let edge = y.iter().map(|&v| sign * v).fold(f64::NEG_INFINITY, f64::max);
        let gap: Vec<_> = y.iter().map(|&v| edge - sign * v).collect();
        let plateau: Vec<_> = (0..x.len()).filter(|&i| gap[i] < 1e-3 * span).map(|i| x[i]).collect();
        if plateau.len() < 3 {
            continue;
        }
        let resolved: Vec<_> = (0..x.len()).filter(|&i| gap[i] > 1e-5 * span).collect();
        let guide: Vec<_> = resolved.iter().map(|&i| angle(2. * gap[i] / span).0).collect();
        let mut seeds = Vec::new();
        let mut wave = vec![(0., 0.); resolved.len()];
        let mut tips = vec![(0., 0.); plateau.len()];
        let offsets: [_; 32] = std::array::from_fn(|i| (i as f64 * PI / 16.).sin_cos());
        for k in 1..=480 {
            let w = 0.1 * k as f64 / peak;
            for (p, &i) in wave.iter_mut().zip(&resolved) {
                *p = (w * x[i]).sin_cos();
            }
            for (p, &t) in tips.iter_mut().zip(&plateau) {
                *p = (w * t).sin_cos();
            }
            for (shift, &(s, c)) in offsets.iter().enumerate() {
                let close = tips.iter().filter(|&&(u, v)| (-0.2..0.6).contains(&(c * v - s * u))).count();
                if 2 * close < plateau.len() {
                    continue;
                }
                let pairs = wave.iter().zip(&guide).filter_map(|(&(u, v), &z)| {
                    let t = c * v - s * u;
                    (t > 0.14).then(|| (t.recip(), z))
                });
                if let Some((score, _, _)) = line(pairs, x.len())
                    && score > 0.78
                {
                    let phase = if shift > 16 { shift as f64 - 32. } else { shift as f64 };
                    seeds.push((score, w, phase * PI / 16.));
                }
            }
        }
        seeds.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, w, theta) in seeds.iter().take(6) {
            let ids: Vec<_> = resolved.iter().copied().filter(|&i| (w * x[i] + theta).cos() > 0.16).collect();
            let mut initial = None;
            let mut merit = 0.;
            for k in -2..=4 {
                let q = 2f64.powi(k) / span;
                let points = ids.iter().map(|&i| ((w * x[i] + theta).cos().recip(), angle(q * gap[i]).0));
                if let Some((score, c, d)) = line(points, x.len())
                    && score > merit
                {
                    merit = score;
                    initial = Some([w, theta, c - 0.5 * q.ln(), d, q, 0.]);
                }
            }
            let Some(p) = initial else { continue };
            let Some([w, theta, c, d, q, delta]) = polish(ids.len(), p, |i, [w, theta, c, d, q, delta]| {
                let i = ids[i];
                let (u, v) = (w * x[i] + theta).sin_cos();
                let g = gap[i] + delta;
                let (a, da) = angle(q * g);
                let diff = a - 0.5 * q.ln() - c;
                let slope = -diff * u;
                (diff * v - d, [x[i] * slope, slope, -v, -1., (da * g - 0.5 / q) * v, da * q * v])
            }) else {
                continue;
            };
            let c = c + 0.5 * q.ln();
            if !(q > 0. && c.exp().is_finite() && d < 0.) {
                continue;
            }
            if delta < -1e-12 * span || ids.iter().any(|&i| ((angle(q * (gap[i] + delta)).0 - c) * (w * x[i] + theta).cos() - d).abs() > 1e-6) {
                continue;
            }
            let t = constant(w) * Expr::sym(j);
            let carrier = (t + sparse(theta, 1.)).cos();
            let h = Columns::new(panel).eval(&carrier);
            let (p, d) = sharpen(&h, &gap, q, c.exp(), d, delta);
            let phase = constant(p) * (constant(d) / carrier).exp();
            let law = sparse(sign * (edge + delta), span) + constant(sign / q) * phase.cos().log();
            if let Some(e) = accepted(law, panel, y) {
                return Some(e);
            }
        }
    }
    None
}
