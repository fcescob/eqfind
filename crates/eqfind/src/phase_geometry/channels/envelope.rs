use super::{Data, Expr, PI, all_finite, fit, max_abs};

struct Strip<'a> {
    data: &'a Data<'a>,
    z: &'a [f64],
    multiplier: usize,
    trend: usize,
    inverse: bool,
    slope: f64,
    height: f64,
}

fn bounds(t: &[f64], z: &[f64]) -> Option<(f64, f64)> {
    let mut slope = 0.;
    for _ in 0..16 {
        let mut high = (f64::NEG_INFINITY, 0., 0.);
        let mut low = (f64::INFINITY, 0., 0.);
        for (&x, &y) in t.iter().zip(z) {
            let b = y * x.signum();
            let r = b - slope * x.abs();
            if r > high.0 {
                high = (r, b, x.abs());
            }
            if r < low.0 {
                low = (r, b, x.abs());
            }
        }
        let next = (high.1 + low.1) / (high.2 + low.2);
        if !next.is_finite() {
            return None;
        }
        if (next - slope).abs() <= 1e-14 * slope.abs() {
            let height = high.0.max(-low.0);
            return height.is_normal().then_some((slope, height));
        }
        slope = next;
    }
    None
}

impl Strip<'_> {
    fn decode(&self, trend: f64, gain: f64, child: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        self.data.finish(|num| {
            let l = num(trend) * Expr::sym(self.trend);
            let m = Expr::sym(self.multiplier);
            let f = num(gain) * child(num);
            if self.inverse { m / (l + f) } else { l + m * f }
        })
    }

    fn section(&self, axis: usize, r: &[f64], order: &[usize]) -> Option<Expr> {
        let x = self.data.x;
        let v = self.trend;
        let span = x.col_iter(v).map(f64::abs).fold(0., f64::max);
        if !span.is_normal() {
            return None;
        }
        let window = &order[..48];
        let sign = window[..12].iter().map(|&j| r[j]).sum::<f64>().signum();
        let step = PI / (128. * span);
        let (mut a, mut b, mut c) = ([0.; 48], [0.; 48], [0.; 48]);
        for (l, &i) in window.iter().enumerate() {
            let u = x[(i, axis)];
            let bound = if u == 0. { 0. } else { (r[i] * sign).clamp(-1., 1.).acos() / u.abs() };
            let cos = (step * x[(i, v)]).cos();
            (a[l], b[l], c[l]) = (bound, bound * cos, 2. * cos);
        }
        let mut best = (f64::INFINITY, 0.);
        for j in 1..=4096 {
            let mut reach = [0_u64; 48];
            for (n, b) in reach.iter_mut().zip(&b) {
                *n = u64::from(b.abs() >= best.0);
            }
            if reach.iter().sum::<u64>() < 4 {
                let mut largest = [0.; 4];
                for b in &b {
                    let mut z = b.abs();
                    for p in &mut largest {
                        if z > *p {
                            std::mem::swap(p, &mut z);
                        }
                    }
                }
                if largest[3] < best.0 {
                    best = (largest[3], step * j as f64);
                }
            }
            for l in 0..48 {
                (a[l], b[l]) = (b[l], c[l] * b[l] - a[l]);
            }
        }
        let (p, q) = best;
        if !p.is_normal() || q * span < 0.25 {
            return None;
        }
        let rows: Vec<_> = order.iter().copied().take(order.len() / 3).filter(|&i| (q * x[(i, v)]).cos().abs() > 0.5).collect();
        if rows.len() < 12 {
            return None;
        }
        let eval = |i: usize, [a, g, b, k]: [f64; 4]| {
            let (u, w) = (x[(i, axis)], x[(i, v)]);
            let (s, c) = (k * w).sin_cos();
            let (sn, cs) = (b * u / c).sin_cos();
            let r = self.z[i] - a * w - g * cs;
            (r * c * c, [w * c * c, cs * c * c, -g * sn * u * c, -g * sn * b * u * s * w])
        };
        let seed = fit(rows.len(), 9, [self.slope, self.height * sign, p, q], |j, p| eval(rows[j], p))?;
        if rows.iter().any(|&i| eval(i, seed).0.abs() > 1e-6 * self.height) {
            return None;
        }
        let [a, g, b, k] = fit(x.rows(), 6, seed, eval)?;
        self.decode(a, g, |num| (num(b) * Expr::sym(axis) / (num(k) * Expr::sym(v)).cos()).cos())
    }

    fn modulated(&self, axis: usize, r: &[f64], order: &[usize]) -> Option<Expr> {
        let x = self.data.x;
        let sign = order[..4].iter().map(|&i| r[i]).sum::<f64>().signum();
        let eval = |l: usize, [a, g, p, b, k]: [f64; 5]| {
            let i = order[l];
            let w = x[(i, axis)];
            let m = x[(i, self.multiplier)];
            let u = x[(i, self.trend)];
            let (s, c) = (k * w).sin_cos();
            let (sn, cs) = (p * w + b * s).sin_cos();
            let h = -g * m * sn;
            (self.data.y[i] - a * u - g * m * cs, [u, m * cs, h * w, h * s, h * b * w * c])
        };
        for n in [20, 12, 32] {
            let rows = &order[..n];
            let span = x[(rows[n - 1], axis)].abs();
            if !span.is_normal() {
                continue;
            }
            let angle: Vec<_> = rows.iter().map(|&i| (sign * r[i]).clamp(-1., 1.).acos()).collect();
            let turn = (0..n).max_by(|&i, &j| angle[i].total_cmp(&angle[j]))?;
            let mut best = 0.01;
            let mut init = None;
            for stop in [turn + 1, turn, n] {
                let target: Vec<_> = angle.iter().enumerate().map(|(i, &t)| if i < stop { t } else { 2. * PI - t }).collect();
                for bin in 3..=60 {
                    let k = 0.1 * bin as f64 / span;
                    let (mut aa, mut ab, mut bb, mut ar, mut br, mut rr) = (0., 0., 0., 0., 0., 0.);
                    for (&j, &z) in rows.iter().zip(&target) {
                        let v = x[(j, axis)].abs();
                        let s = (k * v).sin();
                        aa += v * v;
                        ab += v * s;
                        bb += s * s;
                        ar += v * z;
                        br += s * z;
                        rr += z * z;
                    }
                    let det = aa * bb - ab * ab;
                    if det <= 1e-12 * aa * bb {
                        continue;
                    }
                    let p = (ar * bb - br * ab) / det;
                    let b = (br * aa - ar * ab) / det;
                    let e = rr - ar * p - br * b;
                    if e < best {
                        best = e;
                        init = Some([self.slope, sign * self.height, p, b, k]);
                    }
                }
            }
            let Some(seed) = init else { continue };
            let Some(local) = fit(n, 10, seed, eval) else { continue };
            if (0..n).any(|j| eval(j, local).0.abs() > 1e-8 * self.data.size) {
                continue;
            }
            let Some([a, g, p, b, k]) = fit(x.rows(), 6, local, eval) else { continue };
            if let Some(law) = self.decode(a, g, |num| {
                let w = Expr::sym(axis);
                (num(p) * &w + num(b) * (num(k) * w).sin()).cos()
            }) {
                return Some(law);
            }
        }
        None
    }
}

fn search(data: &Data<'_>, multiplier: usize, inverse: bool, z: &[f64], t: &mut [f64]) -> Option<Expr> {
    let x = data.x;
    let n = x.rows();
    if !all_finite(z) {
        return None;
    }
    for trend in 0..x.cols() {
        for (i, p) in t.iter_mut().enumerate() {
            *p = if inverse { x[(i, trend)] } else { x[(i, trend)] / x[(i, multiplier)] };
        }
        if !all_finite(t) {
            continue;
        }
        let Some((slope, height)) = bounds(t, z) else { continue };
        if slope.abs() * max_abs(t) < height {
            continue;
        }
        let r: Vec<_> = z.iter().zip(t.iter()).map(|(&z, &t)| (z - t * slope) / height).collect();
        if r.iter().filter(|&&v| v > 0.88).count() * 16 < n || r.iter().filter(|&&v| v < -0.88).count() * 16 < n {
            continue;
        }
        let env = Strip { data, z, multiplier, trend, inverse, slope, height };
        let mut order: Vec<_> = (0..n).collect();
        for axis in 0..x.cols() {
            order.sort_unstable_by(|&i, &j| x[(i, axis)].abs().total_cmp(&x[(j, axis)].abs()));
            if inverse {
                if order[..12].iter().map(|&i| r[i]).sum::<f64>().abs() < 5. {
                    continue;
                }
                if let Some(law) = env.section(axis, &r, &order) {
                    return Some(law);
                }
            } else {
                let roughness = order.windows(2).map(|p| (r[p[1]] - r[p[0]]).powi(2)).sum::<f64>();
                if roughness < 0.84 * n as f64
                    && let Some(law) = env.modulated(axis, &r, &order)
                {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let x = data.x;
    let mut z = vec![0.; x.rows()];
    let mut t = vec![0.; x.rows()];
    for i in 0..x.cols() {
        for inverse in [false, true] {
            for (j, p) in z.iter_mut().enumerate() {
                *p = if inverse { x[(j, i)] / data.y[j] } else { data.y[j] / x[(j, i)] };
            }
            if let Some(law) = search(data, i, inverse, &z, &mut t) {
                return Some(law);
            }
        }
    }
    None
}
