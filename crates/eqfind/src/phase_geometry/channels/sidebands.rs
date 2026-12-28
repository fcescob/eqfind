use super::{Data, Expr, Mat, PI, axpy, dot, fit, max_abs, solve};

mod invert;

const BINS: usize = 45;
const ORDER: usize = 4;

#[derive(Clone, Copy)]
enum Link {
    Folded,
    Modulated,
    Log,
}

struct Trace<'a> {
    data: &'a Data<'a>,
    link: Link,
    z: Vec<f64>,
    trend: usize,
    slope: f64,
    origin: f64,
    scale: f64,
}

#[derive(Clone, Copy)]
struct Pair {
    i: usize,
    j: usize,
    k: f64,
    q: f64,
}

fn mean(z: &[f64]) -> f64 {
    z.iter().sum::<f64>() / z.len() as f64
}

impl<'a> Trace<'a> {
    fn new(data: &'a Data<'a>) -> Option<Self> {
        let (x, y) = (data.x, data.y);
        let n = y.len();
        let mut z = y.to_vec();
        let mid = mean(y);
        for p in &mut z {
            *p -= mid;
        }
        let variance = dot(&z, &z);
        let mut best = 0.;
        let mut trend = 0;
        let mut slope = 0.;
        for j in 0..x.cols() {
            let center = x.col_iter(j).sum::<f64>() / n as f64;
            let mut sq = 0.;
            let mut cov = 0.;
            for (p, &r) in x.col_iter(j).zip(&z) {
                sq += (p - center).powi(2);
                cov += (p - center) * r;
            }
            let score = cov * cov / (sq * variance);
            if score > best {
                best = score;
                trend = j;
                slope = cov / sq;
            }
        }
        if best < 0.22 {
            if max_abs(y) > 2. * data.size {
                return None;
            }
            return Some(Self { data, link: Link::Folded, z, trend, slope: 0., origin: mid, scale: 1. });
        }
        if x.cols() < 3 {
            return None;
        }
        for (r, u) in z.iter_mut().zip(x.col_iter(trend)) {
            *r -= slope * u;
        }
        let offset = mean(&z);
        for r in &mut z {
            *r -= offset;
        }
        let mut scale = (dot(&z, &z) / n as f64).sqrt();
        if !scale.is_normal() || scale < 1e-10 * data.size {
            return None;
        }
        let hi = z.iter().copied().fold(0., f64::max) / scale;
        let lo = -z.iter().copied().fold(0., f64::min) / scale;
        let link = if hi.max(lo) < 1.95 {
            Link::Modulated
        } else if hi.max(lo) > 2.6 && hi.min(lo) < 1.95 {
            if hi > lo {
                scale = -scale;
            }
            for r in &mut z {
                *r = (2. * *r / scale).exp();
            }
            let level = mean(&z);
            for r in &mut z {
                *r -= level;
            }
            Link::Log
        } else {
            return None;
        };
        Some(Self { data, link, z, trend, slope, origin: mid + offset, scale })
    }

    fn axes(&self) -> Option<(usize, usize)> {
        let x = self.data.x;
        let mut best = 0.6 * 32. * dot(&self.z, &self.z) / x.rows() as f64;
        let mut result = None;
        let mut order: Vec<_> = (0..x.rows()).collect();
        let allowed = |j| matches!(self.link, Link::Folded) || j != self.trend;
        let radius: Vec<_> = (0..x.cols()).map(|i| x.col_iter(i).map(f64::abs).fold(0., f64::max)).collect();
        for i in 0..x.cols() {
            if !allowed(i) || !radius[i].is_normal() {
                continue;
            }
            order.sort_unstable_by(|&a, &b| x[(a, i)].total_cmp(&x[(b, i)]));
            for j in i + 1..x.cols() {
                if !allowed(j) || !radius[j].is_normal() {
                    continue;
                }
                let mut near = [(f64::INFINITY, f64::INFINITY); 16];
                for (idx, &a) in order.iter().enumerate() {
                    for &b in &order[idx + 1..] {
                        let dx = ((x[(b, i)] - x[(a, i)]) / radius[i]).powi(2);
                        if dx >= near[15].0 {
                            break;
                        }
                        let dist = dx + ((x[(b, j)] - x[(a, j)]) / radius[j]).powi(2);
                        if dist < near[15].0 {
                            let l = near.partition_point(|p| p.0 < dist);
                            near.copy_within(l..15, l + 1);
                            near[l] = (dist, (self.z[b] - self.z[a]).powi(2));
                        }
                    }
                }
                let cost = near.iter().map(|p| p.1).sum();
                if cost < best {
                    best = cost;
                    result = Some((i, j));
                }
            }
        }
        result
    }

    fn modes(&self, axis: usize, order: usize, weight: bool) -> (Mat, f64, Vec<f64>) {
        let x = self.data.x;
        let step = PI / (5. * x.col_iter(axis).map(f64::abs).fold(0., f64::max));
        let mut a = Mat::zeros(x.rows(), 2 * BINS * order);
        let mut center = vec![0.; a.cols()];
        for (i, t) in x.col_iter(axis).enumerate() {
            let (s, c) = (step * t).sin_cos();
            let (mut h, mut v) = (c, s);
            for pair in a.row_mut(i).as_chunks_mut::<2>().0 {
                pair[0] = h;
                pair[1] = v;
                (h, v) = (c * h - s * v, s * h + c * v);
            }
            axpy(1., a.row(i), &mut center);
        }
        let mut energy = vec![0.; a.cols()];
        for (i, &v) in self.z.iter().enumerate() {
            let row = a.row_mut(i);
            axpy(-1. / x.rows() as f64, &center, row);
            axpy(v, row, &mut energy);
            if weight {
                for p in row {
                    *p *= v;
                }
            }
        }
        let scores = energy.as_chunks::<2>().0.iter().map(|p| p[0].powi(2) + p[1].powi(2)).collect();
        (a, step, scores)
    }

    fn recover(&self) -> Option<Expr> {
        let (i, j) = self.axes()?;
        let order = if matches!(self.link, Link::Log) { 2 } else { ORDER };
        let (a, dk, u) = self.modes(i, order, true);
        let (b, dq, v) = self.modes(j, order, false);
        let cross = a.t_matmul(&b);
        let power = |k: usize, q: usize| {
            let (s, t) = (2 * (k - 1), 2 * (q - 1));
            2. * (cross[(s, t)].powi(2) + cross[(s, t + 1)].powi(2) + cross[(s + 1, t)].powi(2) + cross[(s + 1, t + 1)].powi(2))
        };
        let norm = dot(&self.z, &self.z) * self.z.len() as f64;
        let mut scores = Vec::new();
        for k in 2..=BINS {
            for q in 2..=BINS {
                let pair = Pair { i, j, k: k as f64 * dk, q: q as f64 * dq };
                let (score, flip) = match self.link {
                    Link::Log => (power(k, q) + 0.35 * (u[2 * k - 1] + v[2 * q - 1]), false),
                    Link::Modulated => {
                        let mut left = 0.35 * u[k - 1];
                        let mut right = 0.35 * v[q - 1];
                        for n in 1..=order {
                            left += power(k, n * q) / (n as f64).sqrt();
                            right += power(n * k, q) / (n as f64).sqrt();
                        }
                        (left.max(right), right > left)
                    }
                    Link::Folded => {
                        let mut sum = 0.;
                        for n in 1..=order {
                            sum += 0.35 * (u[n * k - 1] + v[n * q - 1]) / (n as f64).sqrt();
                            for m in 1..=order {
                                sum += power(n * k, m * q) / ((n * m) as f64).sqrt();
                            }
                        }
                        (sum, false)
                    }
                };
                if score > 0.1 * norm {
                    scores.push((score, k, q, flip, pair));
                }
            }
        }
        scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut picked = Vec::<(usize, usize)>::new();
        for (_, k, q, flip, mut pair) in scores {
            if picked.iter().any(|&(a, b)| k.abs_diff(a) < 3 && q.abs_diff(b) < 3) {
                continue;
            }
            picked.push((k, q));
            if flip {
                pair = Pair { i: j, j: i, k: pair.q, q: pair.k };
            }
            let result = match self.link {
                Link::Log => invert::logarithm(self, pair),
                Link::Modulated | Link::Folded => invert::angular(self, pair),
            };
            if result.is_some() || picked.len() == 5 {
                return result;
            }
        }
        None
    }
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    if !(2..=6).contains(&data.x.cols()) || data.y.len() < 160 || max_abs(data.y) > 10. * data.size {
        return None;
    }
    Trace::new(data)?.recover()
}
