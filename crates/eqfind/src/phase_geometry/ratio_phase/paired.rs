use super::super::spectrum::strongest_real;
use super::{Clock, Expr, Mat, Section, linear, solve, wrap};

struct Edge {
    dt: f64,
    center: f64,
    radius: f64,
}

impl Edge {
    fn error(&self, c: f64) -> f64 {
        let t = c - self.center;
        t - self.radius.copysign(t)
    }
}

fn weight(err: f64) -> f64 {
    1. / (1. + (err / 0.08).powi(2))
}

fn slope(edges: &[(f64, Edge)]) -> Option<(f64, f64)> {
    let span = edges.iter().map(|(_, e)| e.dt.abs()).fold(0., f64::max);
    if !(span > 0. && span.is_finite()) {
        return None;
    }
    let step = 0.16 / span;
    let mut scores = [0.; 192];
    for (_, e) in edges {
        let unit = (step * e.dt).cos();
        let (mut prev, mut cur) = (1., unit);
        for s in &mut scores {
            *s += weight(e.error(cur));
            (prev, cur) = (cur, 2. * unit * cur - prev);
        }
    }
    let (bin, &score) = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    if score < 0.56 * edges.len() as f64 {
        return None;
    }
    let mut k = (bin + 1) as f64 * step;
    for _ in 0..3 {
        let (mut g, mut h) = (0., 0.);
        for (_, e) in edges {
            let (s, c) = (k * e.dt).sin_cos();
            let r = e.error(c);
            let j = s * e.dt;
            g += weight(r) * j * r;
            h += weight(r) * j * j;
        }
        k += g / h;
    }
    k.is_normal().then_some((score, k))
}

impl Section<'_> {
    fn modulation(&self, order: &[usize], axis: usize, t: &[f64]) -> Option<Clock> {
        let candidates: Vec<_> = order
            .iter()
            .map(|&i| {
                let shift = t[i];
                [self.angle[i] - shift, -self.angle[i] - shift]
            })
            .collect();
        let mut y = Vec::with_capacity(order.len());
        let mut phase = 0.;
        for (i, pair) in candidates.iter().enumerate() {
            let distance = |v| {
                (i.saturating_sub(3)..(i + 4).min(order.len()))
                    .filter(|&j| i != j)
                    .map(|j| {
                        let [a, b] = candidates[j].map(|z| wrap(v - z).abs());
                        a.min(b) / i.abs_diff(j) as f64
                    })
                    .sum::<f64>()
            };
            let nearer = if distance(pair[0]) < distance(pair[1]) { pair[0] } else { pair[1] };
            phase += wrap(nearer - phase);
            y.push(phase);
        }
        let radius = order.iter().map(|&i| self.x[(i, axis)].abs()).fold(0., f64::max);
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let samples = order.iter().zip(&y).map(|(&i, v)| (self.x[(i, axis)], v - mean));
        let peak = strongest_real::<257>(0.4 / radius, 2, samples)?;
        let mut h = Mat::zeros(order.len(), 3);
        for (j, &i) in order.iter().enumerate() {
            let (s, c) = (peak.rate * self.x[(i, axis)]).sin_cos();
            h.row_mut(j).copy_from_slice(&[1., s, c]);
        }
        let b = solve(&mut h, &y)?;
        Some(Clock { axis: Some(axis), params: [wrap(b[0]), b[1].hypot(b[2]), peak.rate, b[2].atan2(b[1])] })
    }

    pub(super) fn paired(&self) -> Option<Expr> {
        let (n, d) = self.x.shape();
        let energy = self.z.iter().map(|v| v * v).sum::<f64>() / n as f64;
        if !(0.25..0.8).contains(&energy) || d < 2 {
            return None;
        }
        let mut t = vec![0.; n];
        let mut order: Vec<_> = (0..n).collect();
        let mut edges = Vec::with_capacity(n);
        let mut nominees = Vec::new();
        for num in 0..d {
            for den in 0..=d {
                if den == num {
                    continue;
                }
                for (i, v) in t.iter_mut().enumerate() {
                    *v = self.x[(i, num)] / if den == d { 1. } else { self.x[(i, den)] };
                }
                let m = n * 17 / 20;
                order.select_nth_unstable_by(m, |&i, &j| t[i].abs().total_cmp(&t[j].abs()));
                if !t[order[m]].is_finite() {
                    continue;
                }
                let central = &mut order[..m];
                for axis in 0..d {
                    if den == d && axis == num {
                        continue;
                    }
                    order_by(self, central, axis);
                    edges.clear();
                    for pair in central.windows(2) {
                        let (i, j) = (pair[0], pair[1]);
                        let (u, v) = (self.z[i], self.z[j]);
                        edges.push((
                            (self.x[(j, axis)] - self.x[(i, axis)]).abs(),
                            Edge { dt: t[j] - t[i], center: u * v, radius: ((1. - u * u) * (1. - v * v)).max(0.).sqrt() },
                        ));
                    }
                    edges.select_nth_unstable_by(64, |a, b| a.0.total_cmp(&b.0));
                    if let Some((score, rate)) = slope(&edges[..64]) {
                        nominees.push((score, rate, num, den, axis));
                    }
                }
            }
        }
        nominees.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (_, rate, num, den, axis) in nominees.into_iter().take(3) {
            let mut plane = vec![0.; d + 1];
            plane[if den == d { 0 } else { den + 1 }] = 1. / rate;
            for (i, v) in t.iter_mut().enumerate() {
                *v = self.x[(i, num)] / linear(&plane, self.h.row(i));
            }
            let m = n * 17 / 20;
            order.select_nth_unstable_by(m, |&i, &j| t[i].abs().total_cmp(&t[j].abs()));
            order_by(self, &mut order[..m], axis);
            if let Some(clock) = self.modulation(&order[..m], axis, &t)
                && let Some(law) = self.refine(num, plane, clock, self.trend.clone())
            {
                return Some(law);
            }
        }
        None
    }
}

fn order_by(s: &Section<'_>, order: &mut [usize], axis: usize) {
    order.sort_unstable_by(|&i, &j| s.x[(i, axis)].total_cmp(&s.x[(j, axis)]));
}
