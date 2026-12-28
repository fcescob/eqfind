use super::super::trial::{Effort, Stop, rehearsed};
use super::super::{Expr, Mat, axpy, dot, finish, lstsq_gelsy, max_abs, median, norm, ptp, solve, spectrum::strongest_real};
use std::f64::consts::PI;

mod jet;

struct Section<'a> {
    x: &'a Mat,
    y: &'a [f64],
    size: f64,
    pivot: usize,
    envelope: Option<usize>,
    order: &'a [usize],
}

impl Section<'_> {
    fn u(&self, i: usize) -> f64 {
        self.x[(i, self.pivot)]
    }

    fn w(&self, i: usize) -> f64 {
        self.envelope.map_or(1., |k| self.x[(i, k)])
    }

    fn basis(&self, i: usize, k: usize) -> f64 {
        if k == self.x.cols() { 1. } else { self.x[(i, k)] }
    }

    fn siblings(&self) -> impl Iterator<Item = usize> {
        (0..=self.x.cols()).filter(|&j| match self.envelope {
            None => j != self.pivot && j != self.x.cols(),
            Some(k) => j != k,
        })
    }

    fn isolate(&self) -> Option<Vec<f64>> {
        let d = self.siblings().count();
        if d == 0 {
            return Some(self.y.to_vec());
        }
        let n = 64;
        let mut a = Mat::zeros(n, d);
        let mut b = vec![0.; n];
        let mut used = 0;
        for p in 0..n {
            let start = p * (self.order.len() - 2) / n;
            let [i, j, k] = self.order[start..start + 3] else { unreachable!() };
            let (s, t, u) = (self.u(i), self.u(j), self.u(k));
            let (l, m, r) = (self.w(i), self.w(j), self.w(k));
            let (p0, p1, p2) = ((u - t) * m * r, (s - u) * r * l, (t - s) * l * m);
            let h = (p0.abs() + p1.abs() + p2.abs()).recip();
            if !h.is_normal() {
                continue;
            }
            let annihilate = |v, w, z| (p0 * v + p1 * w + p2 * z) * h;
            b[used] = annihilate(self.y[i], self.y[j], self.y[k]);
            for (p, q) in a.row_mut(used).iter_mut().zip(self.siblings()) {
                *p = annihilate(self.basis(i, q), self.basis(j, q), self.basis(k, q));
            }
            used += 1;
        }
        if used < n * 3 / 4 {
            return None;
        }
        let mut beta = vec![0.; d];
        let mut weighted = a.clone();
        let mut residual = b.clone();
        for iteration in 0..5 {
            let fit = lstsq_gelsy(&weighted, &residual, Some(1e-12)).ok()?;
            if fit.rank != d {
                return None;
            }
            axpy(1., &fit.x, &mut beta);
            let mut mag = [0.; 64];
            for i in 0..used {
                residual[i] = b[i] - dot(a.row(i), &beta);
                mag[i] = residual[i].abs();
            }
            let s = *mag[..used].select_nth_unstable_by(used / 2, f64::total_cmp).1;
            if !(s < (if iteration == 0 { 0.025 } else { 0.006 }) * self.size) {
                return None;
            }
            if iteration == 4 || s < 1e-14 * self.size {
                break;
            }
            for (i, e) in residual[..used].iter_mut().enumerate() {
                let c = (1. + (*e / s).powi(2)).sqrt().recip();
                *e *= c;
                for (v, w) in weighted.row_mut(i).iter_mut().zip(a.row(i)) {
                    *v = c * w;
                }
            }
        }
        Some((0..self.y.len()).map(|i| self.y[i] - self.siblings().zip(&beta).map(|(k, b)| self.basis(i, k) * b).sum::<f64>()).collect())
    }

    fn suggest(&self) -> Option<Expr> {
        let e = self.isolate()?;
        let u: Vec<_> = (0..self.y.len()).map(|i| self.u(i)).collect();
        if self.envelope.is_none() {
            let mut secants = Vec::new();
            for p in self.order.windows(2) {
                let (i, j) = (p[0], p[1]);
                let s = (u[j] - u[i]) / (e[j] - e[i]);
                if s.is_normal() {
                    secants.push(((u[j] + u[i]) * 0.5, s));
                }
            }
            let n = secants.len() / 3;
            if n > 8 {
                let center = |v: &[(f64, f64)]| (v[v.len() / 2].0, median(&v.iter().map(|p| p.1).collect::<Vec<_>>()));
                let (a, r) = center(&secants[..n]);
                let (b, s) = center(&secants[secants.len() - n..]);
                let h = a - r * (b - a) / (s - r);
                if h.is_finite()
                    && let Some(law) = self.fit(&u, false, Link::Log(h))
                {
                    return Some(law);
                }
            }
        }
        if let Some(law) = self.analytic(&u, &e, false) {
            return Some(law);
        }
        if u.iter().all(|v| *v > 0.) {
            let z: Vec<_> = u.iter().map(|v| v.ln()).collect();
            if let Some(law) = self.analytic(&z, &e, true) {
                return Some(law);
            }
        }
        None
    }

    fn analytic(&self, t: &[f64], e: &[f64], logarithm: bool) -> Option<Expr> {
        let span = ptp(t);
        if !span.is_normal() {
            return None;
        }
        if let Some(link) = jet::identify(self, t)
            && let Some(law) = self.fit(t, logarithm, link)
        {
            return Some(law);
        }
        let mut a = 0.;
        let mut b = 0.;
        for (i, &z) in e.iter().enumerate() {
            a += self.w(i) * z;
            b += self.w(i).powi(2);
        }
        let avg = a / b;
        let n = t.len().min(160);
        let mut energy = 0.;
        let points = (0..n).map(|k| {
            let i = k * t.len() / n;
            let z = self.w(i) * (e[i] - avg * self.w(i));
            energy += z.abs();
            (t[i], z)
        });
        let peak = strongest_real::<193>(PI / span, 1, points)?;
        if peak.strength * (n as f64) < 0.4 * energy {
            return None;
        }
        self.fit(t, logarithm, Link::Wave(peak.rate))
    }

    fn fit(&self, t: &[f64], logarithm: bool, link: Link) -> Option<Expr> {
        let (coeff, link) = rehearsed(|effort| self.refine(t, link, effort))?;
        self.write(logarithm, link, &coeff)
    }

    fn refine(&self, t: &[f64], mut link: Link, effort: Effort) -> Result<(Vec<f64>, Link), Stop> {
        let d = self.x.cols();
        let m = d + 1;
        let k = m + link.linear();
        let n = self.y.len();
        let mut coeff = vec![0.; k];
        let mut jac = Mat::zeros(n, k);
        let mut rhs = vec![0.; n];
        let mut previous = f64::INFINITY;
        let radius = 0.045 * ptp(t);
        for iter in 0..16 {
            let mut used = 0;
            for (i, &s) in t.iter().enumerate() {
                if let Link::Log(h) = link
                    && iter < 4
                    && (s - h).abs() < radius
                {
                    continue;
                }
                let row = jac.row_mut(used);
                row[..d].copy_from_slice(self.x.row(i));
                row[d] = 1.;
                link.fill(s, self.w(i), &coeff[m..], &mut row[m..]).ok_or(Stop::Reject)?;
                rhs[used] = self.y[i] - dot(&row[..k], &coeff);
                used += 1;
            }
            if used < 2 * k {
                return Err(Stop::Reject);
            }
            if used < n {
                rhs[used..].fill(0.);
                let cols = jac.cols();
                jac.as_mut_slice()[used * cols..].fill(0.);
            }
            let error = norm(&rhs) / ((used as f64).sqrt() * self.size);
            if effort == Effort::Trial {
                if error < 1e-7 {
                    return Err(Stop::Unsure);
                }
                if iter > 4 && (error >= previous * (1. + 1e-6) || iter == 15) {
                    return Err(Stop::Reject);
                }
            } else if iter > 4 && (error < 1e-14 || error >= previous || iter == 15) {
                if !(error < 1e-10) {
                    return Err(Stop::Reject);
                }
                break;
            }
            if iter == 1 && effort.above(error, 0.85)? || iter == 6 && effort.above(error, 1e-3)? {
                return Err(Stop::Reject);
            }
            previous = error;
            let step = effort.solve(&mut jac, &rhs)?;
            axpy(1., &step[..k], &mut coeff);
            if iter == 0 {
                jac = Mat::zeros(n, k + link.nonlinear());
            } else {
                link.update(&step[k..]);
            }
        }
        Ok((coeff, link))
    }

    fn write(&self, logarithm: bool, link: Link, coeff: &[f64]) -> Option<Expr> {
        let m = self.x.cols() + 1;
        let t = Expr::sym(self.pivot);
        let t = if logarithm { t.log() } else { t };
        finish(self.x, self.y, self.size, |num| {
            let mut law = link.render(&t, &coeff[m..], num);
            if let Some(j) = self.envelope {
                law = law * Expr::sym(j);
            }
            super::super::with_trend(law, self.x, &coeff[..m], self.size, num)
        })
    }
}

#[derive(Clone, Copy)]
enum Link {
    Log(f64),
    Exp(f64),
    Wave(f64),
    Radical(f64, f64),
}

impl Link {
    fn linear(self) -> usize {
        if matches!(self, Self::Wave(_)) { 2 } else { 1 }
    }
    fn nonlinear(self) -> usize {
        if matches!(self, Self::Radical(..)) { 2 } else { 1 }
    }

    fn fill(self, t: f64, w: f64, c: &[f64], a: &mut [f64]) -> Option<()> {
        let (f, der) = a.split_at_mut(self.linear());
        match self {
            Self::Log(h) => {
                let u = t - h;
                if u == 0. {
                    return None;
                }
                f[0] = w * u.abs().ln();
                if !der.is_empty() {
                    der[0] = -w * c[0] / u;
                }
            }
            Self::Exp(k) => {
                f[0] = w * (k * t).exp();
                if !der.is_empty() {
                    der[0] = t * c[0] * f[0];
                }
            }
            Self::Wave(k) => {
                let (s, v) = (k * t).sin_cos();
                f[0] = w * s;
                f[1] = w * v;
                if !der.is_empty() {
                    der[0] = t * (c[0] * f[1] - c[1] * f[0]);
                }
            }
            Self::Radical(k, h) => {
                let u = (k * t + h).sqrt();
                if !u.is_finite() {
                    return None;
                }
                let (s, v) = u.sin_cos();
                f[0] = w * v;
                if !der.is_empty() {
                    der[1] = -0.5 * c[0] * w * if u == 0. { 1. } else { s / u };
                    der[0] = der[1] * t;
                }
            }
        }
        Some(())
    }

    fn update(&mut self, step: &[f64]) {
        match self {
            Self::Log(h) | Self::Exp(h) | Self::Wave(h) => *h += step[0],
            Self::Radical(k, h) => {
                *k += step[0];
                *h += step[1];
            }
        }
    }

    fn render(self, t: &Expr, c: &[f64], num: fn(f64) -> Expr) -> Expr {
        let small = |v: f64, scale: f64| if v.abs() < 1e-12 * scale { Expr::zero() } else { num(v) };
        match self {
            Self::Log(h) => num(c[0]) * (t - small(h, 1.)).abs().log(),
            Self::Exp(k) => num(c[0]) * (num(k) * t).exp(),
            Self::Wave(k) => {
                let v = num(k) * t;
                let size = max_abs(c);
                small(c[0], size) * v.sin() + small(c[1], size) * v.cos()
            }
            Self::Radical(k, h) => num(c[0]) * (num(k) * t + small(h, 1.)).sqrt().cos(),
        }
    }
}

fn secant(x: &Mat, y: &[f64], size: f64, pivot: usize, order: &[usize]) -> Option<Expr> {
    let (mut i, j, mut k) = (order[0], order[order.len() / 2], order[order.len() - 1]);
    let increasing = y[k] >= y[i];
    if !order.windows(2).all(|p| if increasing { y[p[1]] >= y[p[0]] } else { y[p[1]] <= y[p[0]] }) {
        return None;
    }
    let t = |i| x[(i, pivot)];
    let frac = |i, k| (y[j] - y[i]) / (y[k] - y[i]);
    if frac(i, k) > (t(j) - t(i)) / (t(k) - t(i)) {
        std::mem::swap(&mut i, &mut k);
    }
    let span = t(k) - t(i);
    let h = (t(j) - t(i)) / span;
    let r = frac(i, k);
    if !(r > 0. && r < h && h < 1.) {
        return None;
    }
    let (mut lo, mut hi) = (0., 1024.);
    for _ in 0..64 {
        let q: f64 = 0.5 * (lo + hi);
        let v = ((h - 1.) * q).exp() * (-q * h).exp_m1() / (-q).exp_m1();
        if v > r {
            lo = q;
        } else {
            hi = q;
        }
    }
    let mut rate = hi / span;
    let z = (rate * t(i)).exp();
    let mut c = (y[k] - y[i]) / ((rate * t(k)).exp() - z);
    let mut p = y[i] - c * z;
    if !c.is_normal() || !p.is_finite() {
        return None;
    }
    let mut a = Mat::zeros(y.len(), 3);
    let mut residual = vec![0.; y.len()];
    for _ in 0..5 {
        for (i, b) in residual.iter_mut().enumerate() {
            let w = (0.01 * size.min(1.) + y[i].abs()).recip();
            let v = (rate * t(i)).exp();
            a.row_mut(i).copy_from_slice(&[w, w * v, w * c * v * t(i)]);
            *b = w * (y[i] - (p + c * v));
        }
        if max_abs(&residual) < 1e-14 {
            break;
        }
        let delta = solve(&mut a, &residual)?;
        p += delta[0];
        c += delta[1];
        rate += delta[2];
    }
    finish(x, y, size, |num| num(p) + num(c) * (num(rate) * Expr::sym(pivot)).exp())
}

pub(super) fn propose(x: &Mat, y: &[f64], size: f64) -> Option<Expr> {
    let mut order: Vec<_> = (0..y.len()).collect();
    let steep = max_abs(y) > 1e4 * size;
    for pivot in 0..x.cols() {
        order.sort_unstable_by(|&i, &j| x[(i, pivot)].total_cmp(&x[(j, pivot)]));
        if x[(order[0], pivot)] == x[(order[y.len() - 1], pivot)] {
            continue;
        }
        if steep && let Some(law) = secant(x, y, size, pivot, &order) {
            return Some(law);
        }
        let weights = std::iter::once(None).chain((0..x.cols()).filter(|&j| j != pivot).map(Some));
        for envelope in weights {
            let section = Section { x, y, size, pivot, envelope, order: &order };
            if let Some(law) = section.suggest() {
                return Some(law);
            }
        }
    }
    None
}
