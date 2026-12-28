//! The first harmonic of log |cos| has twice the frequency of the
//! carrier. Eliminate smooth trends, then refine the peak directly on
//! the irregular rows. Rank support pairs after projecting away both
//! phase and frequency derivatives: neither is known exactly yet.
use super::*;
use crate::fourier::{Complex, SIDE, pass, reverse};
pub(super) fn peaks(x: &Mat, y: &[f64]) -> Vec<Ray> {
    let n = y.len().min(SIDE / 2);
    let d = x.cols();
    let mut b = y[..n].iter().map(|t| t.abs().ln()).collect::<Vec<_>>();
    if !b.iter().all(|v| v.is_finite()) {
        return vec![];
    }
    let a = Mat::from_fn(n, 1 + 3 * d, |i, j| {
        if j == 0 {
            1.
        } else {
            let v = x[(i, (j - 1) % d)];
            match (j - 1) / d {
                0 => v,
                1 => v * v,
                _ => v.abs().max(1e-100).ln(),
            }
        }
    });
    let Ok(f) = lstsq_gelsy(&a, &b, Some(1e-11)) else { return vec![] };
    for (r, v) in a.row_iter().zip(&mut b) {
        *v -= dot(r, &f.x)
    }
    let mag = norm(&b) * (n as f64).sqrt();
    if !mag.is_normal() {
        return vec![];
    }
    let mut hits = vec![];
    let mut clock = vec![0.; n];
    for j in 0..d {
        for k in j..=d {
            let mut p = Ray { a: j, b: k, w: 0., phase: 0., score: 0. };
            for (z, row) in clock.iter_mut().zip(x.row_iter()) {
                *z = p.value(row)
            }
            let span = eqfind_core::linalg::ptp(&clock);
            if !span.is_normal() {
                continue;
            }
            let step = TAU / (1.55 * span);
            let width = ((span * (n as f64).sqrt()).ceil().clamp(128., SIDE as f64) as usize).next_power_of_two();
            let mut tile = [Complex::default(); SIDE];
            for (&u, &v) in clock.iter().zip(&b) {
                let t = u * step * width as f64 / TAU;
                let a = t.floor();
                let i = a as i64 as usize;
                let r = t - a;
                let m = width - 1;
                tile[reverse(i & m, width)].0 += v * (1. - r);
                tile[reverse(i.wrapping_add(1) & m, width)].0 += v * r
            }
            pass(&mut tile[..width], width, 1);
            let mut best = 0;
            let mut score = 0.;
            for k in 5..width * 3 / 8 {
                let power = tile[k].power() * (1. + 3.9 * (k as f64 / width as f64).powi(2)).powi(2);
                if power > score {
                    score = power;
                    best = k
                }
            }
            if score < 0.042 * mag * mag {
                continue;
            }
            let mut w = step * best as f64;
            let mut size = step * 0.5;
            let m = |w: f64| {
                clock.iter().zip(&b).fold(Complex::default(), |s, (&t, &v)| {
                    let (y, x) = (-w * t).sin_cos();
                    Complex(s.0 + x * v, s.1 + y * v)
                })
            };
            let mut v = m(w);
            for _ in 0..6 {
                let lo = m(w - size);
                let hi = m(w + size);
                let dd = hi.power() + lo.power() - 2. * v.power();
                let r = if dd < 0. {
                    (0.5 * (lo.power() - hi.power()) / dd).clamp(-1., 1.)
                } else if hi.power() > lo.power() {
                    1.
                } else {
                    -1.
                };
                w += r * size;
                v = m(w);
                size *= 0.5
            }
            p.score = v.power().sqrt() / mag;
            p.w = 0.5 * w;
            p.phase = 0.5 * v.1.atan2(v.0);
            if p.score > 0.2 {
                hits.push(p)
            }
        }
    }
    hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    hits.truncate(3);
    hits
}

#[test]
fn a_carrier_crossing_the_zero_bin_retains_its_frequency() {
    let x = Mat::from_fn(384, 2, |i, j| match (i, j) {
        (0, 0) => -0.0001,
        (_, 0) => (i * 197 % 383) as f64 / 48. - 4.,
        _ => 1. + (i * 53 % 389) as f64 / 389.,
    });
    let rate = 12.3;
    let y: Vec<_> = x.row_iter().map(|r| r[1] * (rate * r[0] + 0.21).cos()).collect();
    assert!(peaks(&x, &y).iter().any(|p| p.a == 0 && p.b == x.cols() && (p.w - rate).abs() < 0.1));
}

fn project_pair(x: [[f64; K]; 3], y: [[f64; K]; 3]) -> Option<(f64, f64)> {
    let [mut u, xs, xt] = x;
    let [mut v, ys, yt] = y;
    let mut q = [xs, xt, ys, yt];
    for i in 0..4 {
        let (a, b) = q.split_at_mut(i);
        let v = &mut b[0];
        for p in a {
            axpy(-dot(v, p), p, v)
        }
        let n = norm(v);
        if !n.is_normal() {
            return None;
        }
        for z in v {
            *z /= n
        }
    }
    for t in &q {
        axpy(-dot(&u, t), t, &mut u);
        axpy(-dot(&v, t), t, &mut v)
    }
    let cross = dot(&u, &v);
    let v2 = dot(&v, &v);
    let r = cross.abs() / (dot(&u, &u) * v2).sqrt();
    (r > 0.94).then_some((r, -cross / v2))
}

impl<const N: usize> Project<'_, N> {
    pub(super) fn peak(&self, mut p: Ray) -> Option<Expr> {
        // Taking a reciprocal negates the log-amplitude harmonic.
        if self.load {
            p.phase += PI / 2.;
        }
        let t: [f64; N] = from_fn(|i| p.value(self.x.row(i)));
        let mut work = vec![];
        let mut archive = vec![];
        let f = t.map(|u| (p.w * u + p.phase).sin_cos());
        let mut lifted = Mat::zeros(self.axes.len() * 3, N);
        for (i, &j) in self.axes.iter().enumerate() {
            for k in 0..N {
                let x = self.b.v[j][k] * self.weight[k];
                let (s, c) = f[k];
                lifted[(3 * i, k)] = x * c;
                lifted[(3 * i + 1, k)] = x * s;
                lifted[(3 * i + 2, k)] = x * s * t[k]
            }
        }
        let proj = lifted.matmul(&Mat::from_fn(N, K, |i, j| self.q[(j, i)]));
        for (i, triplet) in proj.as_slice().chunks_exact(K * 3).enumerate() {
            let row = lifted.row(i * 3);
            let l = row.iter().map(|t| t.abs()).sum::<f64>();
            if !(l * l > 6. * dot(row, row)) {
                continue;
            }
            let packet = from_fn::<_, 3, _>(|j| from_fn::<_, K, _>(|k| triplet[j * K + k]));
            let f = packet[1];
            let g = packet[2];
            let mut r = packet[0];
            let mut v = g;
            let a = dot(&f, &f);
            axpy(-dot(&f, &v) / a, &f, &mut v);
            axpy(-dot(&f, &r) / a, &f, &mut r);
            let n = dot(&v, &v);
            axpy(-dot(&v, &r) / n, &v, &mut r);
            if norm(&r) < 0.05 * norm(row) {
                work.push((1., i, i, 0.))
            }
            for &(j, ref other) in &archive {
                if let Some((r, g)) = project_pair(packet, *other) {
                    work.push((r, i, j, g))
                }
            }
            archive.push((i, packet));
        }
        work.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        for (_, i, j, gain) in work.into_iter().take(48) {
            if let Some(e) = self.align(p, &t, [self.axes[i], self.axes[j]], gain) {
                return Some(e);
            }
        }
        None
    }
}
