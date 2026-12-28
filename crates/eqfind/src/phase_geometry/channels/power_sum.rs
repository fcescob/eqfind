use super::super::{Columns, fvu, predict};
use super::{Data, Expr, dot, fit, max_abs};
use eqfind_core::{Fun, Node};

type Point = [f64; 3];

fn cross([a, b, c]: Point, [x, y, z]: Point) -> Point {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

struct Curve<'a> {
    data: &'a Data<'a>,
    coords: Vec<Point>,
    axes: [usize; 2],
    height: f64,
    degree: i32,
}

impl Curve<'_> {
    fn program(&self, gain: f64, [u, v, w, k]: [f64; 4]) -> Expr {
        let [i, j] = self.axes;
        let first = Expr::float(u) * Expr::sym(i) + Expr::float(v) * Expr::sym(j);
        let h = Expr::raw(Node::Add(Box::new([first, Expr::float(w) / Expr::sym(j)])));
        let power = Expr::raw(Node::Pow(h, Expr::float(f64::from(self.degree))));
        let angle = Expr::raw(Node::Mul(Box::new([Expr::float(k), power])));
        Expr::raw(Node::Mul(Box::new([Expr::float(gain), Expr::raw(Node::Fun(Fun::Cos, angle))])))
    }

    fn through(&self, co: Point) -> Option<Expr> {
        let n = self.coords.len();
        let p = self.degree;
        let mut count = 0;
        for (r, &y) in self.coords.iter().zip(self.data.y) {
            let h = dot(r, &co);
            if h.abs() > 1.8 {
                continue;
            }
            if (h.powi(p).cos() - y / self.height).abs() > 0.05 {
                return None;
            }
            count += 1;
        }
        if count < 6 {
            return None;
        }
        let mut order: Vec<_> = (0..n).collect();
        let size = |i: usize| dot(&self.coords[i], &co).abs();
        order.sort_unstable_by(|&i, &j| size(i).total_cmp(&size(j)));
        let mut params = [co[0], co[1], co[2], self.height];
        for m in [count, count.min(n / 2) * 2, n] {
            let eval = |l: usize, [a, b, c, g]: [f64; 4]| {
                let i = order[l];
                let [u, v, w] = self.coords[i];
                let h = a * u + b * v + c * w;
                let (s, cos) = h.powf(f64::from(p)).sin_cos();
                let slope = -g * s * f64::from(p) * h.powi(p - 1);
                let volume = (a * u).abs() + (b * v).abs() + (c * w).abs();
                let weight = (g.abs() + slope.abs() * volume).recip();
                ((self.data.y[i] - g * cos) * weight, [slope * u, slope * v, slope * w, cos].map(|d| d * weight))
            };
            params = fit(m, 8, params, eval)?;
            if (0..m).any(|l| eval(l, params).0.abs() > 1e-10) {
                return None;
            }
        }
        self.normalize(params)
    }

    fn normalize(&self, [a, b, c, g]: [f64; 4]) -> Option<Expr> {
        let [i, j] = self.axes;
        let p = self.degree;
        let cols = Columns::new(self.data.x);
        let mut best = f64::INFINITY;
        let mut result = None;
        let gain = if (g - 1.).abs() < 1e-13 { 1. } else { g };
        for scale in [a, b, c] {
            if !scale.is_normal() {
                continue;
            }
            let initial = [a / scale, b / scale, c / scale, scale.powi(p)];
            let mut candidates = Vec::new();
            let nearby = |x: f64| [x, x.next_up(), x.next_down()];
            for u in nearby(initial[0]) {
                for v in nearby(initial[1]) {
                    for w in nearby(initial[2]) {
                        if u != 1. && v != 1. && w != 1. {
                            continue;
                        }
                        let k = initial[3];
                        for r in [k, k.next_up(), k.next_down(), k.next_up().next_up(), k.next_down().next_down()] {
                            let mut e = 0.;
                            for (t, row) in self.data.x.row_iter().enumerate() {
                                let h = u * row[i] + v * row[j] + w / row[j];
                                let err = gain * (r * h.powf(f64::from(p))).cos() - self.data.y[t];
                                e += err * err;
                            }
                            candidates.push((e, [u, v, w, r]));
                        }
                    }
                }
            }
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for (_, params) in candidates.into_iter().take(3) {
                let expr = self.program(gain, params);
                let Some(z) = predict(&expr, &cols) else { continue };
                let Some(score) = fvu(&z, self.data.y) else { continue };
                if score < best && score <= 1e-16 && z.iter().zip(self.data.y).all(|(p, y)| (p - y).abs() <= 1e-7 * (y.abs() + self.data.size.min(1.))) {
                    result = Some(expr);
                    best = score;
                    if best < 1e-24 {
                        return result;
                    }
                }
            }
        }
        result
    }

    fn align(&self, co: Point, anchor: (usize, f64)) -> Option<Expr> {
        let [i, j] = self.axes;
        let p = f64::from(self.degree);
        let row = self.data.x.row(anchor.0);
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| co[b].abs().total_cmp(&co[a].abs()));
        let mut best = 1e-16 * dot(self.data.y, self.data.y);
        let mut result = None;
        for unit in order {
            if !co[unit].is_normal() {
                continue;
            }
            let mut loading = co.map(|a| a / co[unit]);
            let (s, t) = ((unit + 1) % 3, (unit + 2) % 3);
            let nearby = |x: f64| {
                let mut a = x;
                let mut b = x;
                std::iter::once(x).chain((0..16).flat_map(move |_| {
                    a = a.next_up();
                    b = b.next_down();
                    [a, b]
                }))
            };
            for left in nearby(co[s] / co[unit]) {
                loading[s] = left;
                for right in nearby(co[t] / co[unit]) {
                    loading[t] = right;
                    let [u, v, w] = loading;
                    let power = |r: &[f64]| (u * r[i] + v * r[j] + w / r[j]).powf(p);
                    let k = anchor.1 / power(row).abs();
                    if !k.is_normal() {
                        continue;
                    }
                    for rate in [k, k.next_up(), k.next_down()] {
                        let mut err = 0.;
                        for (r, &y) in self.data.x.row_iter().zip(self.data.y) {
                            let e = self.height * (rate * power(r)).cos() - y;
                            err += e * e;
                            if err >= best {
                                break;
                            }
                        }
                        if err < best {
                            best = err;
                            result = Some([u, v, w, rate]);
                            if best == 0. {
                                return Some(self.program(self.height, result?));
                            }
                        }
                    }
                }
            }
        }
        Some(self.program(self.height, result?))
    }

    fn fit_angles(&self, hits: &[(usize, f64)]) -> Option<Expr> {
        let p = f64::from(self.degree);
        let samples: Vec<_> = hits.iter().map(|&(i, a)| (self.coords[i], a.powf(1. / p))).collect();
        let mut best = 0;
        let mut start = [0.; 3];
        for k in 2..samples.len().min(8) {
            let (c, h) = samples[k];
            for j in 1..k {
                let (b, g) = samples[j];
                let u = cross(b, c);
                for &(a, f) in &samples[..j] {
                    let det = dot(&a, &u);
                    if !det.is_normal() {
                        continue;
                    }
                    let v = cross(c, a);
                    let w = cross(a, b);
                    for s in [-g, g] {
                        for t in [-h, h] {
                            let co = std::array::from_fn(|l| (f * u[l] + s * v[l] + t * w[l]) / det);
                            let n = samples.iter().filter(|(r, z)| (dot(r, &co).abs() - z).abs() < 1e-9 * z).count();
                            if n > best {
                                best = n;
                                start = co;
                            }
                        }
                    }
                }
            }
        }
        if best < 7 {
            return None;
        }
        let inliers: Vec<_> =
            hits.iter().copied().zip(&samples).filter_map(|(hit, (r, z))| ((dot(r, &start).abs() - z).abs() < 1e-9 * z).then_some(hit)).collect();
        let co = fit(best, 6, start, |l, beta| {
            let (i, phase) = inliers[l];
            let row = self.coords[i];
            let h = dot(&row, &beta);
            let slope = p * h.abs().powi(self.degree - 1) * h.signum();
            let scale = row.iter().zip(beta).map(|(r, a)| (r * a).abs()).sum::<f64>();
            ((phase - h.abs().powf(p)) / (slope * scale), row.map(|r| r / scale))
        })?;
        self.align(co, inliers[0])
    }

    fn lift(&self, anchors: &[usize]) -> Option<Expr> {
        let roots: Vec<_> = anchors.iter().map(|&i| (self.data.y[i] / self.height).clamp(-1., 1.).acos().powf(1. / f64::from(self.degree))).collect();
        for k in 2..anchors.len() {
            let c = self.coords[anchors[k]];
            for j in 1..k {
                let b = self.coords[anchors[j]];
                let u = cross(b, c);
                for i in 0..j {
                    let a = self.coords[anchors[i]];
                    let det = dot(&a, &u);
                    if !det.is_normal() {
                        continue;
                    }
                    let v = cross(c, a);
                    let w = cross(a, b);
                    for s in [-roots[j], roots[j]] {
                        for t in [-roots[k], roots[k]] {
                            let co = std::array::from_fn(|l| (roots[i] * u[l] + s * v[l] + t * w[l]) / det);
                            if let Some(law) = self.through(co) {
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

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let (n, d) = data.x.shape();
    if !(2..=4).contains(&d) {
        return None;
    }
    let peak = max_abs(data.y);
    if !peak.is_normal() {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| data.y[b].total_cmp(&data.y[a]));
    if data.y[order[0]] < 0.995 * peak || data.y[order[n - 1]] > -0.995 * peak {
        return None;
    }
    let near = order.iter().take_while(|&&i| data.y[i] > 0.999 * peak).count();
    if near < 2 {
        return None;
    }
    let height = if (peak - 1.).abs() < 1e-4 { 1. } else { peak };
    for i in 0..d {
        for j in 0..d {
            if i == j || data.x.col_iter(j).any(|v| v == 0.) {
                continue;
            }
            let coords: Vec<_> = data.x.row_iter().map(|r| [r[i], r[j], 1. / r[j]]).collect();
            let mut indices: Vec<_> = (0..n).collect();
            let size = |i: usize| dot(&coords[i], &coords[i]);
            indices.select_nth_unstable_by(24, |&a, &b| size(a).total_cmp(&size(b)));
            indices.truncate(24);
            for &idx in &order[..near.min(10)] {
                if !indices.contains(&idx) {
                    indices.push(idx);
                }
            }
            let mut curve = Curve { data, coords, axes: [i, j], height, degree: 0 };
            for p in 3..=6 {
                curve.degree = p;
                if let Some(law) = curve.lift(&indices) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn unwrapped(data: &Data<'_>, height: f64, hits: &[(usize, f64)]) -> Option<Expr> {
    for [i, j] in [[0, 1], [1, 0]] {
        if data.x.col_iter(j).any(|v| v == 0.) {
            continue;
        }
        let coords = data.x.row_iter().map(|r| [r[i], r[j], 1. / r[j]]).collect();
        let mut curve = Curve { data, coords, axes: [i, j], height, degree: 0 };
        for p in 2..=6 {
            curve.degree = p;
            if let Some(law) = curve.fit_angles(hits) {
                return Some(law);
            }
        }
    }
    None
}
