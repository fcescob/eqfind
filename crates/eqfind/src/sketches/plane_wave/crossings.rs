//! Six exterior products carry oriented quadrature area in independent
//! four-row projections. At a shared rate two planes intersect, so their
//! exterior product vanishes. Look for an orientation reversal, then
//! locate the common root from all six projections. This still works
//! when no sampled frequency has a small residual.
use super::*;
fn wedge(u: &[f64], v: &[f64]) -> [f64; 6] {
    let d = |i: usize, j: usize| u[i] * v[j] - u[j] * v[i];
    [d(0, 1), d(0, 2), d(0, 3), d(1, 2), -d(1, 3), d(2, 3)]
}
fn crossing(u: &[f64; 6], v: &[f64; 6]) -> f64 {
    u[0] * v[5] + u[1] * v[4] + u[2] * v[3] + u[3] * v[2] + u[4] * v[1] + u[5] * v[0]
}
type Exterior = [[f64; 6]; 6];
fn minor(u: &[f64], v: &[f64]) -> Exterior {
    from_fn(|i| wedge(&u[4 * i..], &v[4 * i..]))
}
struct Plane {
    u: [f64; K],
    v: [f64; K],
    a: f64,
    b: f64,
    c: f64,
}
impl Plane {
    fn new(p: &[f64], q: &[f64]) -> Option<Self> {
        let a = norm(p);
        if !a.is_normal() {
            return None;
        }
        let u = from_fn(|i| p[i] / a);
        let b = dot(q, &u);
        let mut v = from_fn(|i| q[i] - b * u[i]);
        let c = norm(&v);
        if !(c > 1e-8 * b.abs()) {
            return None;
        }
        for t in &mut v {
            *t /= c
        }
        Some(Self { u, v, a, b, c })
    }
    fn rotate(&self, p: f64, q: f64) -> (f64, f64) {
        let y = q / self.c;
        ((p - y * self.b) / self.a, y)
    }
    fn meet(&self, v: &Self) -> Option<(f64, f64, f64)> {
        let a = dot(&self.u, &v.u);
        let b = dot(&self.u, &v.v);
        let c = dot(&self.v, &v.u);
        let d = dot(&self.v, &v.v);
        let u = a * a + b * b;
        let t = c * c + d * d;
        let h = a * c + b * d;
        let tr = u + t;
        if tr < 0.84 {
            return None;
        }
        let power = 0.5 * (tr + ((u - t).powi(2) + 4. * h * h).sqrt());
        if power < 0.86 {
            return None;
        }
        let (x, y) = if u > t { (power - t, h) } else { (h, power - u) };
        let (al, bl) = self.rotate(x, y);
        let (ar, br) = v.rotate(a * x + c * y, b * x + d * y);
        let norm = al * al + bl * bl;
        let angular = (al * br - ar * bl).powi(2) / (norm * (ar * ar + br * br));
        if !(angular < 0.17) {
            return None;
        }
        Some((power - angular, -(al * ar + bl * br) / norm, (-bl).atan2(al)))
    }
}

impl<const N: usize> Project<'_, N> {
    fn identify(&self, p: Ray, t: &[f64; N], axes: [usize; 2], span: f64, mut a: [f64; 6]) -> Option<Expr> {
        let mut w = p.w;
        let mut step = span;
        let mut blocks = [[0.; K]; 4];
        let alias = [&self.b.v[axes[0]], &self.b.v[axes[1]]];
        for _ in 0..7 {
            let phase = t.map(|h| (w * h).sin_cos());
            for i in 0..2 {
                let mut x = [0.; N];
                let mut y = [0.; N];
                for k in 0..N {
                    let weight = alias[i][k] * self.weight[k];
                    x[k] = phase[k].1 * weight;
                    y[k] = phase[k].0 * weight
                }
                for (k, q) in self.q.row_iter().enumerate() {
                    blocks[2 * i][k] = dot(q, &x);
                    blocks[2 * i + 1][k] = dot(q, &y)
                }
            }
            let f = minor(&blocks[0], &blocks[1]);
            let g = minor(&blocks[2], &blocks[3]);
            let next: [f64; 6] = if axes[0] == axes[1] { f[0] } else { from_fn(|i| crossing(&f[i], &g[i])) };
            let change = from_fn::<_, 6, _>(|i| next[i] - a[i]);
            let dw = -step * dot(&next, &change) / dot(&change, &change);
            if dw.abs() < 1e-8 * w.abs() {
                break;
            }
            if !(dw.abs() < span.abs() * 1.5) {
                return None;
            }
            w += dw;
            a = next;
            step = dw;
        }
        if axes[0] == axes[1] {
            let u = &blocks[0];
            let v = &blocks[1];
            let phase = dot(u, v).atan2(dot(v, v));
            return self.align(Ray { w, phase, ..p }, t, axes, 0.);
        }
        let f = Plane::new(&blocks[0], &blocks[1])?;
        let g = Plane::new(&blocks[2], &blocks[3])?;
        let (score, gain, phase) = f.meet(&g)?;
        self.align(Ray { score, w, phase, ..p }, t, axes, gain)
    }
    pub(super) fn low(&self) -> Option<Expr> {
        type Crossing = (Ray, [usize; 2], f64, [f64; 6]);
        let mut win: Vec<Crossing> = Vec::new();
        let cmp = |a: &Crossing, b: &Crossing| b.0.score.total_cmp(&a.0.score);
        let d = self.x.cols();
        let v = Mat::from_fn(N, self.base * K, |i, j| self.b.v[j / K][i] * self.q[(j % K, i)]);
        const SAMPLES: usize = 34;
        let mut a = Mat::zeros(2 * SAMPLES, N);
        let mut prior = vec![[[0.; 6]; 6]; self.base];
        let mut now = prior.clone();
        for i in 0..d {
            for j in i..=d {
                let p = Ray { a: i, b: j, w: 0., phase: 0., score: 0. };
                let t: [f64; N] = from_fn(|i| p.value(self.x.row(i)));
                let width = eqfind_core::linalg::ptp(&t);
                if !width.is_normal() {
                    continue;
                }
                let step = 0.34 / width;
                for l in 0..N {
                    let (s, c) = (0.5 * step * t[l]).sin_cos();
                    let (x, y) = (c * c - s * s, 2. * s * c);
                    let (mut u, mut v) = (c * self.weight[l], s * self.weight[l]);
                    for k in 0..SAMPLES {
                        a[(2 * k, l)] = u;
                        a[(2 * k + 1, l)] = v;
                        (u, v) = (u * x - v * y, u * y + v * x)
                    }
                }
                let z = a.matmul(&v);
                for k in 0..SAMPLES {
                    let w = (k as f64 + 0.5) * step;
                    for h in 0..self.base {
                        let (c, s) = (&z.row(2 * k)[h * K..(h + 1) * K], &z.row(2 * k + 1)[h * K..(h + 1) * K]);
                        now[h] = minor(c, s);
                        if win.len() > 2048 {
                            win.select_nth_unstable_by(96, cmp);
                            win.truncate(96)
                        }
                        if k == 0 {
                            continue;
                        }
                        let (a, b) = (&now[h][0], &prior[h][0]);
                        let c = dot(a, b);
                        if c < 0. && c * c > 0.6 * dot(a, a) * dot(b, b) {
                            win.push((Ray { w, score: -c / (norm(a) * norm(b)), ..p }, [h, h], step, *b))
                        }
                        for r in 0..h {
                            let x = crossing(&now[h][0], &now[r][0]);
                            let y = crossing(&prior[h][0], &prior[r][0]);
                            let x1 = crossing(&now[h][1], &now[r][1]);
                            let y1 = crossing(&prior[h][1], &prior[r][1]);
                            if x * y >= 0. && x1 * y1 >= 0. {
                                continue;
                            }
                            if x * y >= 0. && crossing(&now[h][2], &now[r][2]) * crossing(&prior[h][2], &prior[r][2]) >= 0. {
                                continue;
                            }
                            let u = from_fn::<_, 6, _>(|t| crossing(&now[h][t], &now[r][t]));
                            let v = from_fn::<_, 6, _>(|t| crossing(&prior[h][t], &prior[r][t]));
                            let score = -dot(&u, &v) / (norm(&u) * norm(&v));
                            if score > 0.62 {
                                win.push((Ray { w, score, ..p }, [h, r], step, v))
                            }
                        }
                    }
                    std::mem::swap(&mut now, &mut prior);
                }
            }
        }
        if win.len() > 96 {
            win.select_nth_unstable_by(96, cmp);
            win.truncate(96)
        }
        win.sort_unstable_by(cmp);
        for (p, axes, step, start) in win.into_iter().take(96) {
            let t = from_fn(|i| p.value(self.x.row(i)));
            if let Some(e) = self.identify(p, &t, axes, step, start) {
                return Some(e);
            }
        }
        None
    }
}
