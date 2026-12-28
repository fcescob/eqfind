use super::*;
use std::f64::consts::TAU;

impl<'a> Envelope<'a> {
    pub(super) fn weighted(panel: &'a Panel, axis: usize) -> Option<Self> {
        let v = panel.cols.col(axis);
        let y = panel.y;
        let width = max_abs(v);
        if !(1e-8..1e5).contains(&width) || ptp(v) < 0.5 * width {
            return None;
        }
        let mut center = mean(y);
        let mut scale = panel.peak / width;
        for _ in 0..12 {
            let (mut w, mut a, mut b, mut l, mut r) = (0., 0., 0., 0., 0.);
            for (&z, &t) in v.iter().zip(y) {
                let m = z.abs().copysign(t - center);
                let weight = if (t - center).abs() > scale * m.abs() { 1. } else { 0.0025 };
                w += weight;
                a += weight * m;
                b += weight * m * m;
                l += weight * t;
                r += weight * t * m;
            }
            let d = w * b - a * a;
            if !(d > 1e-9 * w * b) {
                return None;
            }
            let tx = (b * l - a * r) / d;
            let ts = (w * r - a * l) / d;
            if tx == center && ts == scale {
                break;
            }
            center = tx;
            scale = ts;
        }
        if !scale.is_normal() || scale <= 0. {
            return None;
        }
        let mut moments = [0.; 5];
        let mut support = Vec::new();
        let mut values = vec![0.; y.len()];
        for (i, &z) in v.iter().enumerate() {
            let a = z.abs() / width;
            let b = (y[i] - center).abs() / (scale * width);
            for (p, t) in moments.iter_mut().zip([a, b, a * a, b * b, a * b]) {
                *p += t;
            }
            if a > 0.25 {
                values[i] = ((y[i] - center) / (scale * z)).clamp(-1., 1.);
                if values[i].abs() < 0.95 {
                    support.push(i);
                }
            }
        }
        let n = y.len() as f64;
        let [a, b, aa, bb, ab] = moments;
        let correlation = (n * ab - a * b) / ((n * aa - a * a) * (n * bb - b * b)).sqrt();
        if !(support.len() >= 32 && correlation > 0.58 && (0.25..0.75).contains(&(dot(&values, &values) / n))) {
            return None;
        }
        Some(Self { panel, v, axis, center, scale, values, support })
    }

    pub(super) fn circular(&self, u: &[f64], i: usize, j: usize) -> Option<Expr> {
        let v = self.v;
        let info: Vec<_> = self.values.iter().zip(v).map(|(z, t)| t.abs() * (1. - z * z).sqrt()).collect();
        let mut order = self.support.clone();
        order.sort_unstable_by(|&a, &b| info[b].total_cmp(&info[a]));
        let mut best = 0.;
        let mut pair = None;
        for (k, &a) in order.iter().take(100).enumerate() {
            for &b in &order[..k] {
                let area = info[a] * info[b] * (u[a] * v[b] - u[b] * v[a]).abs();
                if area > best {
                    best = area;
                    pair = Some((a, b));
                }
            }
        }
        let (mut a, mut b) = pair?;
        if u[a].abs() < u[b].abs() {
            std::mem::swap(&mut a, &mut b);
        }
        let det = u[a] * v[b] - u[b] * v[a];
        let mut checks: Vec<_> = order
            .iter()
            .filter(|&&m| m != a && m != b)
            .map(|&m| {
                let x = (u[m] * v[b] - u[b] * v[m]) / det;
                let y = (u[a] * v[m] - u[m] * v[a]) / det;
                let variance = (x / info[a]).powi(2) + (y / info[b]).powi(2) + info[m].recip().powi(2);
                (variance, x, y, self.values[m].acos() / TAU)
            })
            .collect();
        checks.select_nth_unstable_by(14, |a, b| a.0.total_cmp(&b.0));
        let alpha = 256. / max_abs(u);
        let beta = 32. / max_abs(v);
        let span = (alpha * u[a].abs() + beta * v[a].abs()).ceil() as i32;
        let width = beta * (det / u[a]).abs();
        let phase = self.values[a].acos() / TAU;
        let other = self.values[b].acos() / TAU;
        let rows: Vec<_> = (0..v.len()).collect();
        for shift in [0., FRAC_PI_2, PI] {
            let offset = shift / TAU;
            let lower = if shift == FRAC_PI_2 { -span - 1 } else { 0 };
            for m in lower..=span + 1 {
                for x in [phase, -phase].map(|p| m as f64 + p - offset) {
                    let center = x * u[b] / u[a];
                    for v0 in [other - offset, -other - offset] {
                        let lo = (center - width - v0).ceil() as i32;
                        let hi = (center + width - v0).floor() as i32;
                        'alias: for k in lo..=hi {
                            let y = k as f64 + v0;
                            let l = (x * v[b] - y * v[a]) / det;
                            if l.abs() > alpha {
                                continue;
                            }
                            let mut cost = 0.;
                            for &(_, px, py, t) in &checks[..14] {
                                let phi = x * px + y * py + offset;
                                let err = (phi - phi.round()).abs() - t;
                                cost += err * err;
                                if cost > 0.006 {
                                    continue 'alias;
                                }
                            }
                            let rate = (y * u[a] - x * u[b]) / det;
                            if let Some(law) = self.refine(u, i, j, [self.center, self.scale, TAU * l, TAU * rate], shift, &rows) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}
