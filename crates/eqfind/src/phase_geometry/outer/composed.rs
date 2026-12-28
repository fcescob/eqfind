use super::super::spectrum::strongest_real;
use super::{Expr, Mat, Panel, Word, all_finite, axpy, dot, finish, max_abs, norm, solve};
use std::f64::consts::FRAC_PI_2;

#[derive(Copy, Clone)]
enum Link {
    Linear,
    Sine,
    Cosine,
}

struct Curve<'a> {
    panel: &'a Panel<'a>,
    y: &'a [f64],
    size: f64,
    nuisance: &'a [Word],
}

impl Curve<'_> {
    fn fit(&self, t: &[f64], arg: impl Fn() -> Expr, link: Link, mut rate: f64, mut shape: f64, core: f64) -> Option<Expr> {
        let x = self.panel.x;
        let m = self.nuisance.len();
        let line = matches!(link, Link::Linear);
        let n = t.len();
        let k = m + if line { self.panel.design.cols() } else { 1 };
        let mut params = vec![0.; k];
        let mut a = Mat::zeros(n, k);
        let mut rhs = vec![0.; n];
        for step in 0..15 {
            for (i, &u) in t.iter().enumerate() {
                let weight = if step < 4 && u.abs() > core { 0. } else { (core / u.abs()).min(1.) };
                let (wave, dw, ds) = if line {
                    let (v, p) = (rate * u + shape).sin_cos();
                    (v, p * u, p)
                } else {
                    let (s, c) = (rate * u).sin_cos();
                    let (v, p) = (shape * s).sin_cos();
                    let (v, der) = if matches!(link, Link::Sine) { (v, p) } else { (p, -v) };
                    (v, der * shape * c * u, der * s)
                };
                let row = a.row_mut(i);
                for (p, w) in row.iter_mut().zip(self.nuisance) {
                    *p = w.value(x.row(i)) * weight;
                }
                let gain = if line {
                    let h = self.panel.design.row(i);
                    for (p, &x) in row[m..k].iter_mut().zip(h) {
                        *p = weight * x * wave;
                    }
                    dot(&params[m..], h)
                } else {
                    row[m] = weight * wave;
                    params[m]
                };
                rhs[i] = weight * self.y[i] - dot(&row[..k], &params);
                if step != 0 {
                    row[k] = weight * gain * dw;
                    row[k + 1] = weight * gain * ds;
                }
            }
            let err = max_abs(&rhs) / self.size;
            if step > 4 && err < 2e-14 {
                break;
            }
            if step == 1 && err > 1.5 || step >= 6 && err > 1e-3 {
                return None;
            }
            let delta = solve(&mut a, &rhs)?;
            axpy(1., &delta[..k], &mut params);
            if step == 0 {
                a = Mat::zeros(n, k + 2);
            } else {
                rate += delta[k];
                shape += delta[k + 1];
            }
        }
        let axis = arg();
        finish(x, self.y, self.size, |num| {
            let angle = num(rate) * &axis;
            let wave = match link {
                Link::Sine => (num(shape) * angle.sin()).sin(),
                Link::Cosine => (num(shape) * angle.sin()).cos(),
                Link::Linear => {
                    let q = (shape / FRAC_PI_2).round();
                    if (shape - q * FRAC_PI_2).abs() < 1e-12 {
                        match (q as i64).rem_euclid(4) {
                            0 => angle.sin(),
                            1 => angle.cos(),
                            2 => -angle.sin(),
                            _ => -angle.cos(),
                        }
                    } else {
                        (angle + num(shape)).sin()
                    }
                }
            };
            let amp = if line { super::super::with_trend(Expr::zero(), x, &params[m..], self.size, num) } else { num(params[m]) };
            let mut law = amp * wave;
            for (&b, &w) in params.iter().zip(self.nuisance) {
                let size = x.row_iter().map(|r| w.value(r).abs()).fold(0., f64::max);
                if b.abs() * size > 2e-12 * self.size {
                    law = law + num(b) * w.expr();
                }
            }
            law
        })
    }

    fn moment(&self, r: &[f64], j: usize, weight: Option<usize>) -> Option<Expr> {
        let x = self.panel.x;
        let t = x.col(j);
        let radius = max_abs(&t);
        if !radius.is_normal() {
            return None;
        }
        let n = t.len().min(160);
        let mut ss = 0.;
        let samples = (0..n).map(|i| {
            let v = r[i] * weight.map_or(1., |k| x[(i, k)]);
            ss += v * v;
            (t[i], v)
        });
        let p = strongest_real::<129>(FRAC_PI_2 / radius, 1, samples)?;
        if p.strength < 0.37 * (ss / n as f64).sqrt() {
            return None;
        }
        let arg = || Expr::sym(j);
        if let Some(law) = self.fit(&t, arg, Link::Linear, p.rate, FRAC_PI_2 + p.phase, f64::INFINITY) {
            return Some(law);
        }
        if weight.is_none() {
            for (link, rate, b) in [(Link::Cosine, p.rate / 2., 1.7), (Link::Sine, p.rate, 1.7), (Link::Sine, p.rate / 3., 4.)] {
                if let Some(law) = self.fit(&t, arg, link, rate, b, f64::INFINITY) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn odd(&self, t: &[f64], arg: impl Fn() -> Expr) -> Option<Expr> {
        if !all_finite(t) {
            return None;
        }
        let mut p: Vec<_> = (0..t.len()).collect();
        p.select_nth_unstable_by(22, |&i, &j| t[i].abs().total_cmp(&t[j].abs()));
        let radius = t[p[22]].abs();
        if !radius.is_normal() {
            return None;
        }
        let mut design = Mat::zeros(22, 7);
        let mut z = [0.; 22];
        for (i, &k) in p[..22].iter().enumerate() {
            let u = t[k] / radius;
            z[i] = self.y[k];
            let row = design.row_mut(i);
            row[0] = 1.;
            row[1] = u;
            for j in 2..7 {
                row[j] = row[j - 1] * u * u;
            }
        }
        let c = super::super::lstsq_gelsy(&design, &z, Some(1e-11)).ok()?;
        if c.rank != 7 || c.x[1] == 0. || !design.row_iter().zip(z).all(|(r, v)| (v - dot(r, &c.x)).abs() < 1e-6 * self.size) {
            return None;
        }
        let sum = -6. * c.x[2] / c.x[1];
        let product = (120. * c.x[3] / c.x[1] - sum * sum) / 8.;
        let det = sum * sum - 4. * product;
        if !(sum > 0. && product > 0. && det >= -0.01 * sum * sum) {
            return None;
        }
        let first = 0.5 * (sum + det.max(0.).sqrt());
        let second = product / first;
        let core = t[*p.select_nth_unstable_by(t.len() / 2, |&i, &j| t[i].abs().total_cmp(&t[j].abs())).1].abs();
        for (u, v) in [(first, second), (second, first)] {
            if let Some(law) = self.fit(t, &arg, Link::Sine, u.sqrt() / radius, (v / u).sqrt(), core) {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn recover(panel: &Panel<'_>, y: &[f64], size: f64) -> Option<Expr> {
    let x = panel.x;
    let d = x.cols();
    if d > 5 || max_abs(y) > 50. * size {
        return None;
    }
    let words: Vec<_> = panel.weights.iter().copied().filter(|w| w.under.is_none()).collect();
    let a = Mat::from_fn(x.rows(), words.len(), |i, j| words[j].value(x.row(i)));
    let fit = super::super::lstsq_gelsy(&a, y, Some(1e-12)).ok()?;
    let mut r = a.matvec(&fit.x);
    axpy(-1., y, &mut r);
    let fraction = norm(&r) / norm(y);
    if fraction < 0.8 && fraction > 1e-12 && max_abs(&r) < 5. * norm(&r) / (y.len() as f64).sqrt() {
        let curve = Curve { panel, y, size, nuisance: &words };
        for i in 0..d {
            if let Some(law) = curve.moment(&r, i, None) {
                return Some(law);
            }
            if fraction > 0.1 {
                for j in 0..d {
                    if let Some(law) = curve.moment(&r, i, Some(j)) {
                        return Some(law);
                    }
                }
            }
        }
    }
    if d >= 3 && fraction > 0.7 && max_abs(y) < 3. * size {
        let curve = Curve { panel, y, size, nuisance: &[super::ONE] };
        let mut t = vec![0.; y.len()];
        for a in 0..d {
            for b in 0..d {
                for c in 0..b {
                    if a == b || a == c {
                        continue;
                    }
                    for (p, r) in t.iter_mut().zip(x.row_iter()) {
                        *p = r[b] * r[c] / r[a].powi(2);
                    }
                    if let Some(law) = curve.odd(&t, || Expr::sym(b) * Expr::sym(c) / Expr::sym(a).powi(2)) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}
