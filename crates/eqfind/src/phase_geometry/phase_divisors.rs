use std::f64::consts::{PI, TAU};

use eqfind_core::check::fvu;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{max_abs, mean, median, solve};
use eqfind_core::{Columns, Expr, Mat};

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    peak: f64,
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(3..=9).contains(&x.cols()) || y.len() < 64 || x.rows() != y.len() {
        return None;
    }
    let peak = max_abs(y);
    if peak == 0. || !peak.is_finite() || !y.iter().all(|v| v.is_finite()) || !x.is_finite() {
        return None;
    }
    let panel = Panel { x, y, peak };
    let bias = mean(y) / peak;
    if bias.abs() > 0.4 {
        let amplitude = peak.copysign(bias);
        if y.iter().filter(|&&v| v / amplitude > 0.99).count() * 3 >= y.len() {
            return panel.divisor(amplitude);
        }
        return None;
    }
    let power = y.iter().map(|v| (v / peak).powi(2)).sum::<f64>() / y.len() as f64;
    if (power - 0.5).abs() > 0.1 || bias.abs() > 0.2 || !y.iter().any(|&v| v > 0.97 * peak) || !y.iter().any(|&v| v < -0.97 * peak) {
        return None;
    }
    panel.product()
}

fn number(x: f64) -> Expr {
    if x == x.round() && x.abs() < 1e6 { Expr::int(x as i128) } else { Expr::float(x) }
}

fn snap(v: f64) -> f64 {
    limit_denominator(v, 128).map(|q| q.to_f64()).filter(|x| (x - v).abs() < 1e-13).unwrap_or(v)
}

impl Panel<'_> {
    fn verify(&self, columns: &Columns, law: Expr) -> Option<Expr> {
        let p = columns.eval(&law);
        let floor = median(&self.y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
        (p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) && fvu(&p, self.y)? <= 1e-22).then_some(law)
    }

    fn polish<const N: usize>(&self, mut p: [f64; N], stage: impl Fn([f64; N], &[f64], f64) -> Option<([f64; N], f64)>) -> Option<[f64; N]> {
        let mut gram = Mat::zeros(N, N);
        for _ in 0..8 {
            let mut rhs = [0.; N];
            gram.as_mut_slice().fill(0.);
            for (row, &target) in self.x.row_iter().zip(self.y) {
                let Some((j, e)) = stage(p, row, target) else { continue };
                for i in 0..N {
                    rhs[i] += j[i] * e;
                    for k in 0..=i {
                        gram[(i, k)] += j[i] * j[k];
                    }
                }
            }
            for i in 0..N {
                for k in 0..i {
                    gram[(k, i)] = gram[(i, k)];
                }
            }
            let step = solve(&gram, &rhs).ok()?;
            let mut done = true;
            for (v, d) in p.iter_mut().zip(step) {
                if !d.is_finite() {
                    return None;
                }
                *v += d;
                done &= d.abs() <= 2e-15 * (1. + v.abs());
            }
            if done {
                break;
            }
        }
        Some(p)
    }

    fn divisor(&self, amplitude: f64) -> Option<Expr> {
        let mut ids: Vec<_> = (0..self.y.len()).collect();
        let n = (ids.len() / 16).max(12);
        ids.select_nth_unstable_by(n, |&i, &j| (self.y[i] / amplitude).total_cmp(&(self.y[j] / amplitude)));
        let strip = &ids[..n];
        let mut best = 0.12;
        let mut plane = None;
        for i in 0..self.x.cols() {
            for j in i + 1..self.x.cols() {
                let center = |axis| strip.iter().map(|&k| self.x[(k, axis)]).sum::<f64>() / n as f64;
                let (u, v) = (center(i), center(j));
                let (mut aa, mut ab, mut bb) = (0., 0., 0.);
                for &k in strip {
                    let a = self.x[(k, i)] - u;
                    let b = self.x[(k, j)] - v;
                    aa += a * a;
                    ab += a * b;
                    bb += b * b;
                }
                let (i, j, u, v, aa, bb) = if aa <= bb { (i, j, u, v, aa, bb) } else { (j, i, v, u, bb, aa) };
                if bb == 0. {
                    continue;
                }
                let r = -ab / bb;
                let b = -u - r * v;
                let scale2 = self.x.row_iter().map(|row| (row[i] + r * row[j] + b).powi(2)).sum::<f64>() / self.y.len() as f64;
                let width = (aa + r * ab) / (scale2 * n as f64);
                if width < best {
                    best = width;
                    plane = Some((i, j, r, b, scale2.sqrt()));
                }
            }
        }
        let (i, j, r, b, width) = plane?;
        let mut sample = Vec::with_capacity(128);
        for (row, &y) in self.x.row_iter().zip(self.y) {
            let d = row[i] + r * row[j] + b;
            let h = (y / amplitude).acos();
            if d.abs() > width * 0.5 && (1e-5..1.).contains(&h) {
                sample.push((row, h * d * d));
                if sample.len() == 128 {
                    break;
                }
            }
        }
        if sample.len() < 24 {
            return None;
        }
        let avg = sample.iter().map(|p| p.1).sum::<f64>() / sample.len() as f64;
        let power = sample.iter().map(|p| (p.1 - avg).powi(2)).sum::<f64>();
        let mut best = 0.2 * power * sample.len() as f64;
        let mut harmonic = None;
        for k in 0..self.x.cols() {
            if k == i || k == j {
                continue;
            }
            let lo = self.x.col_iter(k).fold(f64::INFINITY, f64::min);
            let hi = self.x.col_iter(k).fold(f64::NEG_INFINITY, f64::max);
            if hi <= lo {
                continue;
            }
            let step = PI / (4. * (hi - lo));
            let mut modes = [(0., 0.); 128];
            for &(row, value) in &sample {
                let (s, c) = (2. * step * row[k]).sin_cos();
                let (mut x, mut y) = (value - avg, 0.);
                for (a, b) in &mut modes {
                    (x, y) = (c * x - s * y, c * y + s * x);
                    *a += x;
                    *b += y;
                }
            }
            for (m, (x, y)) in modes.into_iter().enumerate() {
                let score = x * x + y * y;
                if score > best {
                    best = score;
                    harmonic = Some((k, (m + 1) as f64 * step, -0.5 * y.atan2(x)));
                }
            }
        }
        let (k, w, h) = harmonic?;
        let [r, b, g, w, h] = self.polish([r, b, 2. * avg, w, h], |[r, b, g, w, h], row, y| {
            let d = row[i] + r * row[j] + b;
            let phase = (y / amplitude).acos();
            if d.abs() < 0.5 * width || !(1e-5..1.).contains(&phase) {
                return None;
            }
            let (s, c) = (w * row[k] + h).sin_cos();
            let a = 2. * phase * d;
            let q = 2. * g * s * c;
            Some(([a * row[j], a, -c * c, q * row[k], q], g * c * c - phase * d * d))
        })?;
        let mut params = [r, b, g, w, h, amplitude];
        for limit in [1.5, 24.] {
            params = self.polish(params, |[r, b, g, w, h, a], row, y| {
                let d = row[i] + r * row[j] + b;
                let (sn, cs) = (w * row[k] + h).sin_cos();
                let phase = g * (cs * cs) / (d * d);
                if phase > limit || d == 0. {
                    return None;
                }
                let (s, c) = phase.sin_cos();
                let u = a * s * 2. * phase / d;
                let v = a * s * 2. * g * sn * cs / (d * d);
                Some(([u * row[j], u, -a * s * (cs * cs) / (d * d), v * row[k], v, c], y - a * c))
            })?;
        }
        let [r, b, g, w, h, a] = params.map(snap);
        if g <= 0. {
            return None;
        }
        let columns = Columns::new(self.x);
        let carrier = (number(w) * Expr::sym(k) + number(h)).cos().powi(2);
        let carrier2 = columns.eval(&carrier);
        let divisor = |r| (Expr::sym(i) + number(r) * Expr::sym(j) + number(b)).powi(2);
        let mut best = f64::INFINITY;
        let mut choice = None;
        for r in [r, r.next_up(), r.next_down()] {
            let d2 = columns.eval(&divisor(r));
            let rows = carrier2.iter().zip(&d2).zip(self.y);
            let (mut num, mut den) = (0., 0.);
            for ((&c, &d), &y) in rows.clone() {
                let phase = g * c / d;
                let (s, q) = phase.sin_cos();
                let jac = -a * s * phase;
                num += jac * (y - a * q);
                den += jac * jac;
            }
            let gain = g + g * (num / den).clamp(-1e-14, 1e-14);
            for g in [g, gain, gain.next_up(), gain.next_down()] {
                let mut loss = 0.;
                for ((&c, &d), &y) in rows.clone() {
                    let residual = a * (g * c / d).cos() - y;
                    loss += residual * residual;
                    if loss >= best {
                        break;
                    }
                }
                if loss < best {
                    best = loss;
                    choice = Some((r, g));
                }
            }
        }
        let (r, g) = choice?;
        self.verify(&columns, number(a) * (number(g) * carrier / divisor(r)).cos())
    }
}

#[derive(Clone, Copy)]
struct Point {
    x: f64,
    z: f64,
    u: f64,
    v: f64,
    angle: f64,
}

fn area(a: Point, b: Point, c: Point) -> f64 {
    (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x)
}

fn roots([d, c, b, a]: [f64; 4]) -> [f64; 3] {
    let none = f64::NAN;
    if a.abs() <= 1e-12 * b.abs() {
        let disc = (c * c - 4. * b * d).sqrt();
        let q = -0.5 * (c + disc.copysign(c));
        return [q / b, d / q, none];
    }
    let offset = b / (3. * a);
    let p = c / (3. * a) - offset * offset;
    let q = 0.5 * (offset * (3. * p + offset * offset) - d / a);
    let disc = q * q + p * p * p;
    if disc >= 0. {
        let u = (q + disc.sqrt().copysign(q)).cbrt();
        [if u == 0. { -offset } else { u - p / u - offset }, none, none]
    } else {
        let radius = (-p).sqrt();
        let (s, c) = ((q / (radius * radius * radius)).clamp(-1., 1.).acos() / 3.).sin_cos();
        let x = radius * c;
        let y = 3f64.sqrt() * radius * s;
        [2. * x - offset, y - x - offset, -y - x - offset]
    }
}

impl Panel<'_> {
    fn product(&self) -> Option<Expr> {
        let mut samples = Vec::with_capacity(self.y.len().min(512));
        for (row, &y) in self.x.row_iter().zip(self.y) {
            if y.abs() <= 0.98 * self.peak {
                samples.push((row, (y / self.peak).acos()));
                if samples.len() == 512 {
                    break;
                }
            }
        }
        if samples.len() < 10 {
            return None;
        }
        let half = PI / 12.;
        let slope = half.tan();
        let d = self.x.cols();
        let charts = 6 * d * (d - 1) * (d - 2);
        let sheets = (1usize..=4).rev().find(|k| 16 * charts * k.pow(4) <= 160_000)?;
        for sector in 0..6 {
            let (s, c) = (sector as f64 * PI / 6.).sin_cos();
            for i in 0..self.x.cols() {
                for j in 0..self.x.cols() {
                    if j == i {
                        continue;
                    }
                    for k in 0..self.x.cols() {
                        if k == j || k == i {
                            continue;
                        }
                        let mut nearest = [(f64::INFINITY, 0); 10];
                        for (id, &(row, _)) in samples.iter().enumerate() {
                            let (x, y, z) = (row[i], row[j], row[k]);
                            let u = c * x + s * y;
                            let v = c * y - s * x;
                            let score = (u * u + half * half / 3. * v * v) * ((x + z + 1.).powi(2) + 0.25 * (x * x + z * z + 1.));
                            if score >= nearest[9].0 {
                                continue;
                            }
                            let mut n = 9;
                            while n > 0 && score < nearest[n - 1].0 {
                                nearest[n] = nearest[n - 1];
                                n -= 1;
                            }
                            nearest[n] = (score, id);
                        }
                        let points = nearest.map(|(_, id)| {
                            let (row, angle) = samples[id];
                            let (x, y, z) = (row[i], row[j], row[k]);
                            Point { x, z, u: c * x + s * y, v: (c * y - s * x) * slope, angle }
                        });
                        if let Some(law) = self.lift([i, j, k], points, s, c, slope, sheets) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }

    fn lift(&self, axes: [usize; 3], mut p: [Point; 10], s: f64, c: f64, slope: f64, sheets: usize) -> Option<Expr> {
        let area_at = |i| area(p[(i + 1) % 4], p[(i + 2) % 4], p[(i + 3) % 4]);
        let pivot = (0..4).max_by(|&i, &j| area_at(i).abs().total_cmp(&area_at(j).abs()))?;
        p.swap(3, pivot);
        let det = area(p[0], p[1], p[2]);
        if det == 0. {
            return None;
        }
        let mut coef = [[0.; 4]; 4];
        for (i, col) in coef.iter_mut().enumerate() {
            let [a, b, c] = [1, 2, 3].map(|j| p[(i + j) % 4]);
            let m = if i % 2 == 0 { area(a, b, c) } else { -area(a, b, c) };
            let u = a.u * b.u;
            let v = a.u * b.v + a.v * b.u;
            let w = a.v * b.v;
            *col = [u * c.u * m, (u * c.v + v * c.u) * m, (v * c.v + w * c.u) * m, w * c.v * m];
        }
        for sign in [1., -1.] {
            let angles = p.map(|a| if sign > 0. { a.angle } else { PI - a.angle });
            let recover = |a: f64, b: f64, d: f64, t: f64| {
                if !(-1.0..=1.0).contains(&t) {
                    return None;
                }
                let f = a / (p[0].u + t * p[0].v);
                let g = b / (p[1].u + t * p[1].v);
                let h = d / (p[2].u + t * p[2].v);
                let x = ((g - f) * (p[2].z - p[0].z) - (h - f) * (p[1].z - p[0].z)) / det;
                let z = ((p[1].x - p[0].x) * (h - f) - (p[2].x - p[0].x) * (g - f)) / det;
                let offset = f - x * p[0].x - z * p[0].z;
                if !(4..10).all(|l| {
                    let phase = (p[l].u + t * p[l].v) * (x * p[l].x + z * p[l].z + offset);
                    ((phase - TAU * (phase / TAU).round()).abs() - angles[l]).abs() < 0.03
                }) {
                    return None;
                }
                let scale = c - s * t * slope;
                let r = (s + c * t * slope) / scale;
                self.finish_product(axes, [r, x * scale, z * scale, offset * scale, sign * self.peak])
            };
            let lifts = [0, 1, 2, 3].map(|i| {
                let h = angles[i];
                [h, -h, TAU - h, h - TAU, TAU + h, -TAU - h, 2. * TAU - h, h - 2. * TAU]
            });
            let n = 2 * sheets;
            for &a in lifts[0][..n].iter().step_by(2) {
                for &b in &lifts[1][..n] {
                    for &d in &lifts[2][..n] {
                        let base: [f64; 4] = std::array::from_fn(|m| a * coef[0][m] + b * coef[1][m] + d * coef[2][m]);
                        for &e in &lifts[3][..n] {
                            let poly: [f64; 4] = std::array::from_fn(|m| base[m] + e * coef[3][m]);
                            if poly[0].abs() > poly[1].abs() + poly[2].abs() + poly[3].abs() {
                                continue;
                            }
                            if let Some(law) = roots(poly).into_iter().find_map(|t| recover(a, b, d, t)) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn finish_product(&self, [i, j, k]: [usize; 3], p: [f64; 5]) -> Option<Expr> {
        let [r, a, b, h, amp] = self
            .polish(p, |[r, a, b, h, amp], row, y| {
                let u = row[i] + r * row[j];
                let v = a * row[i] + b * row[k] + h;
                let (s, c) = (u * v).sin_cos();
                let d = -amp * s;
                Some(([d * v * row[j], d * u * row[i], d * u * row[k], d * u, c], y - amp * c))
            })?
            .map(snap);
        let u = Expr::sym(i) + number(r) * Expr::sym(j);
        let v = number(a) * Expr::sym(i) + number(b) * Expr::sym(k) + number(h);
        self.verify(&Columns::new(self.x), number(amp) * (u * v).cos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(seed: u64, n: usize, d: usize, radius: f64) -> Mat {
        let mut state = seed;
        Mat::from_fn(n, d, |_, _| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            radius * ((state >> 11) as f64 / (1u64 << 52) as f64 - 1.)
        })
    }

    fn transfer(d: usize, radius: f64, f: impl Fn(&[f64]) -> f64) {
        let x = sample(1234, 384, d, radius);
        let mut y: Vec<_> = x.row_iter().map(&f).collect();
        let law = propose(&x, &y).unwrap();
        let fresh = sample(672, 96, d, 1.3 * radius);
        let p = Columns::new(&fresh).eval(&law);
        for (row, v) in fresh.row_iter().zip(p) {
            assert!((f(row) - v).abs() < 1e-10);
        }
        let last = y.last_mut().unwrap();
        *last = -*last;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn oblique_product_with_negative_amplitude() {
        transfer(5, 5., |r| -2.81 * ((r[4] - 1.6 * r[0]) * (0.83 * r[4] - 2.2 * r[3] + 0.35)).cos());
    }

    #[test]
    fn product_with_windings_even_near_a_vanishing_plane() {
        transfer(3, 7., |r| 2.45 * ((r[2] + 0.73 * r[0]) * (3.1 * r[2] + 1.4 * r[1] - 1.3)).cos());
    }

    #[test]
    fn shifted_strip_and_shifted_carrier() {
        transfer(5, 5., |r| -1.24 * (0.62 * (1.71 * r[3] - 0.62).cos().powi(2) / (r[4] + 0.54 * r[0] + 0.35).powi(2)).cos());
    }
}
