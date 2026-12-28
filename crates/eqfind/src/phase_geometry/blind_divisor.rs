use super::{Expr, Mat, all_finite, axpy, dot, finish, median, norm, qr, solve, with_trend};

mod preimages;

#[derive(Clone, Copy, PartialEq)]
enum Link {
    One,
    Root,
    Log,
}

impl Link {
    fn value(self, x: f64) -> f64 {
        match self {
            Self::One => 1.,
            Self::Root => x.sqrt(),
            Self::Log => x.ln(),
        }
    }

    fn apply(self, x: Expr) -> Expr {
        match self {
            Self::One => Expr::one(),
            Self::Root => x.sqrt(),
            Self::Log => x.log(),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Weight {
    Unit,
    Axis,
    Inverse,
    SinePole,
    CosinePole,
}

#[derive(Clone, Copy)]
struct Feature {
    axis: usize,
    link: Link,
    weight: Weight,
}

impl Feature {
    fn value(self, row: &[f64]) -> f64 {
        let t = row[self.axis];
        let z = self.link.value(t);
        match self.weight {
            Weight::Unit => z,
            Weight::Axis => z * t,
            Weight::Inverse => z / t,
            Weight::SinePole => z / t.sin().powi(2),
            Weight::CosinePole => z / t.cos().powi(2),
        }
    }

    fn expr(self) -> Expr {
        let t = Expr::sym(self.axis);
        let z = self.link.apply(t.clone());
        match self.weight {
            Weight::Unit => z,
            Weight::Axis => z * t,
            Weight::Inverse => z / t,
            Weight::SinePole => z / t.sin().powi(2),
            Weight::CosinePole => z / t.cos().powi(2),
        }
    }
}

fn project(q: &Mat, v: &mut [f64]) {
    for r in q.row_iter() {
        axpy(-dot(v, r), r, v);
    }
}

fn recover(n: usize, width: usize, moving: bool, mut t: f64, row: impl Fn(usize, f64, &[f64], &mut [f64]) -> (f64, f64)) -> Option<(Vec<f64>, f64)> {
    let mut support: Vec<_> = (0..width).collect();
    let mut b = vec![0.; width];
    let mut r = vec![0.; width];
    let mut f = vec![0.; n];
    let mut a = Mat::zeros(n, width);
    let mut trimmed = false;
    for iter in 0..12 {
        let update = moving && iter != 0;
        let columns = support.len() + usize::from(update);
        let resized = a.cols() != columns;
        if resized {
            a = Mat::zeros(n, columns);
        }
        let mut err = 0.;
        for (i, h) in f.iter_mut().enumerate() {
            let (target, slope) = row(i, t, &b, &mut r);
            let v = a.row_mut(i);
            for (p, &j) in support.iter().enumerate() {
                v[p] = r[j];
            }
            if update {
                v[support.len()] = slope;
            }
            *h = target;
            err += (dot(&r, &b) - target).powi(2);
        }
        let size = norm(&f);
        let loss = err.sqrt() / size;
        if iter > 0 && loss < 2e-13 && !(resized && trimmed) {
            if !trimmed {
                trimmed = true;
                let scales = a.col_norms();
                let old = support.len();
                support.retain(|&j| {
                    if b[j].abs() * scales[j] > 1e-8 * size {
                        true
                    } else {
                        b[j] = 0.;
                        false
                    }
                });
                if support.is_empty() {
                    return None;
                }
                if support.len() < old {
                    continue;
                }
            }
            return Some((b, t));
        }
        if !resized && ((!moving && iter > 0) || (iter > 4 && loss > 1e-5)) {
            return None;
        }
        let step = solve(&mut a, &f)?;
        for (j, &k) in support.iter().enumerate() {
            b[k] = step[j];
        }
        if update {
            t += step[support.len()];
        }
    }
    None
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: f64,
    weights: Vec<f64>,
    positive: Vec<usize>,
}

impl Panel<'_> {
    fn affine(&self, i: usize, r: &mut [f64]) {
        let w = self.weights[i];
        let m = self.x.cols() + 1;
        for (j, &t) in self.x.row(i).iter().enumerate() {
            r[j] = w * self.y[i] * t;
            r[m + j] = -w * t;
        }
        r[m - 1] = w * self.y[i];
        r[2 * m - 1] = -w;
    }

    fn relation(&self, f: Feature, g: Option<Feature>, pole: Option<(usize, i32, f64)>) -> Option<Expr> {
        let m = self.x.cols() + 1;
        let width = 2 * m + usize::from(g.is_some()) + usize::from(pole.is_some());
        let seed = pole.map_or(0., |(_, _, h)| h);
        let (b, h) = recover(self.y.len(), width, pole.is_some(), seed, |i, h, b, r| {
            self.affine(i, r);
            let x = self.x.row(i);
            let w = self.weights[i];
            if let Some(g) = g {
                r[2 * m] = w * g.value(x);
            }
            let mut slope = 0.;
            if let Some((j, k, _)) = pole {
                let z = x[j] / (x[f.axis].sqrt().powi(k) + h * x[j]);
                r[width - 1] = w * self.y[i] * z;
                slope = -b[width - 1] * r[width - 1] * z;
            }
            (w * f.value(x), slope)
        })?;
        finish(self.x, self.y, self.scale, |num| {
            let mut top = with_trend(f.expr(), self.x, &b[m..2 * m], 0., num);
            if let Some(g) = g {
                top = top - num(b[2 * m]) * g.expr();
            }
            let mut bottom = with_trend(Expr::zero(), self.x, &b[..m], 0., num);
            if let Some((j, k, _)) = pole {
                let v = Expr::sym(j);
                let u = Expr::sym(f.axis).sqrt().powi(i64::from(k));
                bottom = bottom + num(b[width - 1]) * &v / (u + num(h) * v);
            }
            top / bottom
        })
    }

    fn numerators(&self) -> Option<Expr> {
        let n = self.y.len().min(80);
        let mut a = Mat::zeros(n, 2 * (self.x.cols() + 1));
        for i in 0..n {
            self.affine(i, a.row_mut(i));
        }
        let q = qr(&a).0.t();
        let mut bank = Vec::<(Feature, Vec<f64>, f64)>::new();
        for &axis in &self.positive {
            for link in [Link::Root, Link::Log] {
                for weight in [Weight::Unit, Weight::Axis, Weight::Inverse, Weight::SinePole, Weight::CosinePole] {
                    let f = Feature { axis, link, weight };
                    let mut r: Vec<_> = (0..n).map(|i| self.weights[i] * f.value(self.x.row(i))).collect();
                    let size = norm(&r);
                    if !size.is_normal() {
                        continue;
                    }
                    project(&q, &mut r);
                    let length = norm(&r);
                    if length < 1e-12 * size {
                        if let Some(law) = self.relation(f, None, None) {
                            return Some(law);
                        }
                    } else {
                        bank.push((f, r, length));
                    }
                }
            }
        }
        for (j, (f, u, s)) in bank.iter().enumerate() {
            for (g, v, t) in &bank[..j] {
                if dot(u, v).abs() >= (1. - 1e-12) * s * t
                    && let Some(law) = self.relation(*f, Some(*g), None)
                {
                    return Some(law);
                }
            }
        }
        self.displaced(&q, &bank)
    }

    fn displaced(&self, q: &Mat, bank: &[(Feature, Vec<f64>, f64)]) -> Option<Expr> {
        let n = q.cols();
        let mut v = vec![0.; n];
        let mut v2 = vec![0.; n];
        let mut candidates = Vec::new();
        for &axis in &self.positive {
            let mut g: Vec<_> = (0..n).map(|i| self.weights[i] / self.x[(i, axis)]).collect();
            project(q, &mut g);
            let gg = dot(&g, &g);
            if !gg.is_normal() {
                continue;
            }
            let loads: Vec<_> = bank
                .iter()
                .filter(|(f, _, _)| f.axis == axis && f.weight == Weight::Unit)
                .map(|(f, r, _)| {
                    let mut u = r.clone();
                    axpy(-dot(&u, &g) / gg, &g, &mut u);
                    let energy = dot(&u, &u);
                    (*f, u, energy)
                })
                .collect();
            for j in 0..self.x.cols() {
                if j == axis {
                    continue;
                }
                for k in 1..=4 {
                    for (i, z) in v.iter_mut().enumerate() {
                        let t = self.x[(i, j)] / self.x[(i, axis)].sqrt().powi(k);
                        *z = self.weights[i] * self.y[i] * t;
                        v2[i] = *z * t;
                    }
                    for col in [&mut v, &mut v2] {
                        project(q, col);
                        axpy(-dot(col, &g) / gg, &g, col);
                    }
                    let vv = dot(&v, &v);
                    let slope = dot(&v2, &v) / vv;
                    axpy(-slope, &v, &mut v2);
                    let ss = dot(&v2, &v2);
                    for (f, u, energy) in &loads {
                        let a = dot(u, &v) / vv;
                        let b = dot(u, &v2) / ss;
                        let score = (a * a * vv + b * b * ss) / energy;
                        let shift = -b / (a - b * slope);
                        if score > 0.94 && shift.is_finite() {
                            candidates.push((score, *f, j, k, shift));
                        }
                    }
                }
            }
        }
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (_, f, j, k, shift) in candidates.into_iter().take(6) {
            let g = Feature { axis: f.axis, link: Link::One, weight: Weight::Inverse };
            if let Some(law) = self.relation(f, Some(g), Some((j, k, shift))) {
                return Some(law);
            }
        }
        None
    }

    fn shared_wave(&self, axis: usize, u: Feature, v: Feature, indices: &[usize], w: &[f64]) -> Option<Expr> {
        let d = self.x.cols();
        let m = d + 1;
        let mut a = Mat::zeros(indices.len(), m + 4);
        for (i, &j) in indices.iter().enumerate() {
            let x = self.x.row(j);
            let z = x[axis].recip();
            a.row_mut(i)[..d].copy_from_slice(x);
            a.row_mut(i)[d..].copy_from_slice(&[1., z, z * w[i], z.powi(3), z.powi(3) * w[i]]);
        }
        let coeff = solve(&mut a, w)?;
        let rms = norm(w) / (w.len() as f64).sqrt();
        let j = m + usize::from(coeff[m + 1].abs() * rms > coeff[m].abs());
        let seed = (-6. * coeff[j + 2] / coeff[j]).sqrt();
        if !seed.is_normal() || seed > self.x[(indices[indices.len() - 1], axis)].abs() {
            return None;
        }
        let carrier: Vec<_> = self.x.row_iter().zip(self.y).map(|(x, y)| y * x[axis] * v.value(x) / u.value(x)).collect();
        let (b, freq) = recover(self.y.len(), m + 2, true, seed, |i, t, b, r| {
            let x = self.x.row(i);
            let (s, c) = (t / x[axis]).sin_cos();
            r[..d].copy_from_slice(x);
            r[d..].copy_from_slice(&[1., s, s * carrier[i]]);
            (carrier[i], (b[m] + b[m + 1] * carrier[i]) * c / x[axis])
        })?;
        finish(self.x, self.y, self.scale, |num| {
            let x = Expr::sym(axis);
            let s = (num(freq) / &x).sin();
            let top = with_trend(num(b[m]) * &s, self.x, &b[..m], 0., num);
            top * u.expr() / (x * v.expr() * (Expr::one() - num(b[m + 1]) * s))
        })
    }

    fn waves(&self) -> Option<Expr> {
        let d = self.x.cols();
        let n = 64;
        let mut indices: Vec<_> = (0..self.y.len()).collect();
        let mut w = [0.; 64];
        let mut r = [0.; 64];
        let mut z = [0.; 64];
        for axis in 0..d {
            if self.x.col_iter(axis).any(|t| t == 0.) {
                continue;
            }
            indices.sort_unstable_by(|&a, &b| self.x[(b, axis)].abs().total_cmp(&self.x[(a, axis)].abs()));
            let section = &indices[..n];
            let design = Mat::from_fn(n, d + 2, |i, j| {
                let x = self.x.row(section[i]);
                if j == d {
                    1.
                } else if j == d + 1 {
                    x[axis].recip()
                } else {
                    x[j]
                }
            });
            let q = qr(&design).0.t();
            let mut loads = Vec::new();
            for &j in &self.positive {
                if j != axis {
                    for link in [Link::One, Link::Root, Link::Log] {
                        let f = Feature { axis: j, link, weight: Weight::Unit };
                        let values: [f64; 64] = std::array::from_fn(|i| f.value(self.x.row(section[i])));
                        loads.push((f, values));
                    }
                }
            }
            for (f, values) in &loads {
                let u = Feature { weight: Weight::Axis, ..*f };
                let base: [f64; 64] = std::array::from_fn(|i| self.y[section[i]] / (values[i] * self.x[(section[i], f.axis)]));
                for (v, load) in &loads {
                    if (v.axis == f.axis) != (v.link == Link::One) {
                        continue;
                    }
                    for (i, &h) in section.iter().enumerate() {
                        z[i] = base[i] * load[i];
                        w[i] = z[i] * self.x[(h, axis)];
                    }
                    if !all_finite(&w) {
                        continue;
                    }
                    r.copy_from_slice(&w);
                    project(&q, &mut r);
                    let length = norm(&r);
                    if length > 0.15 * norm(&w) {
                        continue;
                    }
                    project(&q, &mut z);
                    if dot(&z, &r).abs() >= 0.999 * norm(&z) * length
                        && let Some(law) = self.shared_wave(axis, u, *v, section, &w)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=10).contains(&x.cols()) || y.len() < 64 || x.rows() != y.len() {
        return None;
    }
    if let Some(law) = preimages::propose(x, y) {
        return Some(law);
    }
    let positive: Vec<_> = (0..x.cols()).filter(|&j| x.col_iter(j).all(|t| t > 0.)).collect();
    if positive.is_empty() {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let weights = y.iter().map(|v| v.hypot(scale).recip()).collect();
    let panel = Panel { x, y, scale, weights, positive };
    panel.numerators().or_else(|| panel.waves())
}

#[cfg(test)]
mod tests {
    use super::super::{Columns, fvu};
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(sample: impl Fn(&mut [f64; 5]) -> f64) {
        let mut rng = Generator::new(20488);
        let mut draw = |n, width: f64| {
            let mut x = Mat::from_vec(n, 5, rng.uniform_vec(-width, width, n * 5));
            let y = x.as_mut_slice().as_chunks_mut::<5>().0.iter_mut().map(&sample).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(384, 6.);
        let law = propose(&x, &y).expect("missing divisor");
        let (fresh, truth) = draw(136, 9.5);
        let error = fvu(&Columns::new(&fresh).eval(&law), &truth).unwrap();
        assert!(error < 1e-22, "{law}, FVU {error}");
        y[245] += 0.6;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn quotient_pair_and_wave_divisor() {
        transfer(|x| {
            x[1] = x[1].abs() + 1.;
            x[4] = x[4].abs() + 2.;
            (x[4].sqrt() * x[4] - 2.3 * x[1].ln() / x[1] + x[0]) / (3.4 - x[2] + x[3])
        });
        transfer(|x| {
            x[2] = x[2].abs() + 2.;
            (x[2].sqrt() / x[2].sin().powi(2) - 0.19) / (x[4] + 2.1)
        });
    }

    #[test]
    fn movable_poles_and_shared_phase() {
        transfer(|x| {
            x[3] += 18.;
            (1.3 * x[3].ln() - 0.71 / x[3] + 0.4 * x[4] + 1.) / (13. - x[1] + 0.9 * x[0] / (x[3] + 0.17 * x[0]))
        });
        transfer(|x| {
            x[0] = x[0].abs() + 3.;
            x[2] = x[2].abs() + 1.;
            x[4] = x[4].abs() + 1.2;
            let s = (1.13 / x[2]).sin();
            x[4] * x[4].sqrt() * (1.17 * x[1] - 0.28 + 1.47 * s) / (x[2] * x[0].ln() * (1. - 0.38 * s))
        });
    }

    #[test]
    fn quantized_lifts_with_independent_affine_loads() {
        transfer(|x| {
            let t = -0.84 * x[3] + 0.36 + x[1] * (1.7 * x[0] - 0.8 * x[2] + x[4] * (2.49 - 0.72 * x[0] - 0.29 * x[2]));
            -0.07 * (1.3 * t.sin()).exp()
        });
    }
}
