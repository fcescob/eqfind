use super::*;
mod weighted;

struct Envelope<'a> {
    panel: &'a Panel<'a>,
    v: &'a [f64],
    axis: usize,
    center: f64,
    scale: f64,
    values: Vec<f64>,
    support: Vec<usize>,
}

impl Panel<'_> {
    pub(super) fn modulated(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        if d < 2 || dot(self.y, self.y) > 0.42 * self.y.len() as f64 * self.peak.powi(2) {
            return None;
        }
        for axis in 0..d {
            let band = if self.noisy { Envelope::weighted(self, axis) } else { Envelope::fit(self, axis) };
            let Some(band) = band else { continue };
            for i in 0..d {
                for j in i..d {
                    if let Some(e) = band.waves(i, j) {
                        return Some(e);
                    }
                }
            }
        }
        None
    }
}

impl<'a> Envelope<'a> {
    fn fit(panel: &'a Panel, axis: usize) -> Option<Self> {
        let v = panel.cols.col(axis);
        let width = max_abs(v);
        if !(ptp(v) > 0.5 * width) {
            return None;
        }
        let mut center = 0.;
        let mut scale = 0.;
        let y = panel.y;
        let bound = 4. * panel.peak / width;
        for i in 0..v.len() {
            for j in 0..i {
                let size = v[i].abs() + v[j].abs();
                let gap = (y[i] - y[j]).abs();
                if gap > scale * size {
                    if gap > bound * size {
                        return None;
                    }
                    scale = gap / size;
                    center = (y[i] * v[j].abs() + y[j] * v[i].abs()) / size;
                }
            }
        }
        let mut values = vec![0.; v.len()];
        let mut support = Vec::new();
        for (i, &t) in v.iter().enumerate() {
            if t.abs() < width * 0.04 {
                continue;
            }
            values[i] = ((y[i] - center) / (scale * t)).clamp(-1., 1.);
            if values[i].abs() < 0.94 {
                support.push(i);
            }
        }
        if support.len() < 32 || dot(&values, &values) < 0.28 * v.len() as f64 {
            return None;
        }
        Some(Self { panel, v, axis, center, scale, values, support })
    }

    fn waves(&self, i: usize, j: usize) -> Option<Expr> {
        let u: Vec<_> = self.panel.cols.col(i).iter().zip(self.panel.cols.col(j)).map(|(x, y)| x * y).collect();
        if max_abs(&u) < 1e-10 {
            return None;
        }
        if self.panel.noisy {
            return self.circular(&u, i, j);
        }
        let alpha = 320. / max_abs(&u);
        let beta = 48. / max_abs(self.v);
        let cost = |r: usize| alpha * u[r].abs() + beta * self.v[r].abs();
        let mut order = self.support.clone();
        order.sort_unstable_by(|&r, &s| cost(r).total_cmp(&cost(s)));
        let v = self.v;
        let mut best = 0.;
        let mut pair = None;
        for (k, &a) in order[..12].iter().enumerate() {
            for &b in &order[..k] {
                let det = u[a] * v[b] - u[b] * v[a];
                let score = det.abs() * (1. - self.values[a].abs()).sqrt() * (1. - self.values[b].abs()).sqrt();
                if score > best {
                    best = score;
                    pair = Some((a, b, det));
                }
            }
        }
        let (a, b, det) = pair?;
        let check: Vec<_> = order.iter().copied().filter(|&i| i != a && i != b).take(12).collect();
        let branches = |r: usize| {
            let phi = self.values[r].acos();
            let n = (cost(r).ceil() as i32 + 1).min(60);
            (-n..=n).flat_map(move |k| [1., -1.].map(|s| f64::from(2 * k) * PI + s * phi)).collect::<Vec<_>>()
        };
        let left = branches(a);
        let right = branches(b);
        for shift in [0., FRAC_PI_2, PI] {
            for &x in &left {
                for &y in &right {
                    let l = ((x - shift) * v[b] - (y - shift) * v[a]) / det;
                    let k = ((y - shift) * u[a] - (x - shift) * u[b]) / det;
                    if l.abs() > 2. * PI * alpha || k.abs() > 2. * PI * beta {
                        continue;
                    }
                    if check.iter().filter(|&&m| ((l * u[m] + k * v[m] + shift).cos() - self.values[m]).abs() > 0.03).take(3).count() < 3
                        && let Some(law) = self.refine(&u, i, j, [self.center, self.scale, l, k], shift, &order)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn refine(&self, u: &[f64], i: usize, j: usize, mut p: [f64; 4], shift: f64, order: &[usize]) -> Option<Expr> {
        for n in [24, order.len()] {
            let mut jac = Mat::zeros(n, 4);
            let mut r = vec![0.; n];
            for _ in 0..9 {
                for (k, &m) in order[..n].iter().enumerate() {
                    let v = self.v[m];
                    let (s, c) = (p[2] * u[m] + p[3] * v + shift).sin_cos();
                    let d = -s * p[1] * v;
                    jac.row_mut(k).copy_from_slice(&[1., v * c, d * u[m], d * v]);
                    r[k] = (self.panel.y[m] - p[0]) - p[1] * v * c;
                }
                if max_abs(&r) < self.panel.peak * 1e-13 {
                    break;
                }
                let step = regress(&mut jac, &r)?;
                for (t, v) in p.iter_mut().zip(step) {
                    *t += v;
                }
            }
        }
        let v = Expr::sym(self.axis);
        for f in [constant as fn(f64) -> Expr, Expr::float] {
            let phi = f(p[2]) * Expr::sym(i) * Expr::sym(j) + f(p[3]) * &v;
            let wave = if shift == 0. {
                phi.cos()
            } else if shift == PI {
                -phi.cos()
            } else {
                -phi.sin()
            };
            let law = f(p[0]) + f(p[1]) * &v * wave;
            if self.panel.error(&law) < if self.panel.noisy { 0.04 } else { 1e-22 } {
                return Some(law);
            }
        }
        None
    }
}
