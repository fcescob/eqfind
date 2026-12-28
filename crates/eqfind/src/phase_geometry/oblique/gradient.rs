use super::super::trial::{Null, Stop};
use super::{Atom, Channel, Expr, Map, Mat, Model, all_finite, dot, finish, max_abs, with_trend};
use eqfind_core::linalg::svd;

struct Patch<'a> {
    model: &'a Model<'a>,
    z: [&'a Channel; 2],
    other: Vec<usize>,
    trend: &'a [f64],
    residual: &'a [f64],
    rates: Vec<[f64; 2]>,
}

#[derive(Clone, Copy)]
struct Monomial(usize, usize);

impl Monomial {
    fn expr(self, z: &[&Channel; 2]) -> Expr {
        z[0].map.expr().powi(self.0 as i64) * z[1].map.expr().powi(self.1 as i64)
    }
}

struct Space {
    terms: Vec<Monomial>,
    size: usize,
}

impl Space {
    fn new(p: usize, q: usize) -> Self {
        let mut terms: Vec<_> = (0..=q).flat_map(|j| (0..=p).map(move |i| Monomial(i, j))).collect();
        let size = terms.len();
        terms.extend((0..=p).map(|i| Monomial(i, q + 1)));
        terms.extend((0..=q).map(|j| Monomial(p + 1, j)));
        Self { terms, size }
    }

    fn eval(&self, uv: [f64; 2], dst: &mut [f64]) {
        let [u, v] = uv.map(|x| [1., x, x * x, x * x * x]);
        for (f, &Monomial(i, j)) in dst.iter_mut().zip(&self.terms) {
            *f = u[i] * v[j];
        }
    }

    fn derivative(&self, uv: [f64; 2], coeff: &[f64]) -> [f64; 2] {
        let [u, v] = uv.map(|x| [1., x, x * x, x * x * x]);
        let mut grad = [0.; 2];
        for (&b, &Monomial(i, j)) in coeff.iter().zip(&self.terms) {
            if i != 0 {
                grad[0] += i as f64 * b * u[i - 1] * v[j];
            }
            if j != 0 {
                grad[1] += j as f64 * b * u[i] * v[j - 1];
            }
        }
        grad
    }
}

struct Frame {
    coefficients: Vec<f64>,
    gap: f64,
}

impl Patch<'_> {
    fn background(&self, basis: &Space) -> usize {
        basis.terms.len() + self.other.len() * basis.size
    }

    fn design(&self, basis: &Space, rates: &[[f64; 2]], jet: bool) -> Option<(Mat, Vec<f64>)> {
        let m = basis.size;
        let h = basis.terms.len();
        let k = if jet { h } else { m };
        let width = self.background(basis) + 2 * k * rates.len() + m;
        let n = if jet { self.residual.len().min(160) } else { self.residual.len() };
        if n < 2 * width {
            return None;
        }
        let mut design = Mat::zeros(n, width);
        for i in 0..n {
            let uv = self.z.map(|z| z.t[i]);
            let (f, tail) = design.row_mut(i).split_at_mut(h);
            basis.eval(uv, f);
            let mut j = 0;
            for &axis in &self.other {
                for (&v, t) in f.iter().zip(&mut tail[j..j + m]) {
                    *t = self.model.x[(i, axis)] * v;
                }
                j += m;
            }
            for rate in rates {
                let (s, c) = dot(rate, &uv).sin_cos();
                for l in 0..k {
                    tail[j + l] = c * f[l];
                    tail[j + k + l] = s * f[l];
                }
                j += 2 * k;
            }
            for (&v, t) in f.iter().zip(&mut tail[j..]) {
                *t = -self.residual[i] * v;
            }
        }
        let norms = design.col_norms();
        if norms.iter().any(|v| !v.is_normal()) {
            return None;
        }
        for row in design.as_mut_slice().chunks_exact_mut(width) {
            for (v, s) in row.iter_mut().zip(&norms) {
                *v /= s;
            }
        }
        Some((design, norms))
    }

    fn fit(&self, basis: &Space, rates: &[[f64; 2]], jet: bool) -> Option<Frame> {
        let (design, norms) = self.design(basis, rates, jet)?;
        let width = design.cols();
        let z = svd(&design).ok()?;
        let gap = z.s[width - 1] / z.s[width - 2];
        if !(gap < 0.3 && z.s[width - 2] > 1e-14) {
            return None;
        }
        let mut coefficients: Vec<_> = z.vt.row(width - 1).iter().zip(norms).map(|(v, s)| v / s).collect();
        let unit = max_abs(&coefficients[width - basis.size..]);
        if !unit.is_normal() {
            return None;
        }
        for t in &mut coefficients {
            *t /= unit;
        }
        all_finite(&coefficients).then_some(Frame { coefficients, gap })
    }

    fn correct(&self, basis: &Space, rates: &mut [[f64; 2]], frame: Frame, limit: f64) -> Option<f64> {
        let h = basis.terms.len();
        let waves = frame.coefficients[self.background(basis)..].chunks_exact(2 * h);
        let mut change = 0_f64;
        let mut row = vec![0.; h];
        for (rate, pair) in rates.iter_mut().zip(waves) {
            let (c, s) = pair.split_at(h);
            let mut norm = 0.;
            let mut slope = [0.; 2];
            for i in 0..self.residual.len().min(160) {
                let uv = self.z.map(|z| z.t[i]);
                basis.eval(uv, &mut row);
                let (a, b) = (dot(c, &row), dot(s, &row));
                norm += a * a + b * b;
                let (dc, ds) = (basis.derivative(uv, c), basis.derivative(uv, s));
                for j in 0..2 {
                    slope[j] += b * dc[j] - a * ds[j];
                }
            }
            for j in 0..2 {
                let step = slope[j] / norm;
                if !(step.abs() * self.z[j].radius < limit) {
                    return None;
                }
                rate[j] += step;
                change = change.max(step.abs() * self.z[j].radius);
            }
        }
        Some(change)
    }

    fn rehearse(&self, basis: &Space) -> Result<(), Stop> {
        let mut rates = self.rates.clone();
        let mut last = 0.;
        for _ in 0..5 {
            let (design, norms) = self.design(basis, &rates, true).ok_or(Stop::Reject)?;
            let z = Null::new(&design, &vec![1.; design.cols()], 0.3, 1e-14)?;
            last = z.value / z.next;
            if last < 1e-7 {
                return Err(Stop::Unsure);
            }
            let coefficients = z.vector.iter().zip(norms).map(|(v, s)| v / s).collect();
            let step = self.correct(basis, &mut rates, Frame { coefficients, gap: last }, 1. + 1e-6).ok_or(Stop::Reject)?;
            if step > 1. - 1e-6 {
                return Err(Stop::Unsure);
            }
            if step < 1e-8 {
                break;
            }
        }
        Err(if last > 2e-5 { Stop::Reject } else { Stop::Unsure })
    }

    fn recover(&self, basis: Space) -> Option<Expr> {
        if self.rehearse(&basis) == Err(Stop::Reject) {
            return None;
        }
        let mut rates = self.rates.clone();
        let mut last = f64::INFINITY;
        for _ in 0..5 {
            let jet = self.fit(&basis, &rates, true)?;
            if jet.gap > last && jet.gap > 1e-7 {
                return None;
            }
            last = jet.gap;
            let step = self.correct(&basis, &mut rates, jet, 1.)?;
            if step < 1e-10 {
                break;
            }
        }
        if last > 1e-5 {
            return None;
        }
        let frame = self.fit(&basis, &rates, false)?;
        let coeff = frame.coefficients;
        let (p, q) = coeff.split_at(coeff.len() - basis.size);
        let size = max_abs(self.model.y);
        finish(self.model.x, self.model.y, size, |num| {
            let poly = |b: &[f64]| Expr::sum(b.iter().zip(&basis.terms).filter(|(k, _)| **k != 0.).map(|(&k, &t)| num(k) * t.expr(&self.z)));
            let mut numerator = poly(&p[..basis.terms.len()]);
            let mut outside = Expr::zero();
            let mut add = |b: &[f64], factor: Expr| {
                let a = dot(q, b) / dot(q, q);
                if b.iter().zip(q).all(|(&v, &d)| (v - a * d).abs() <= 1e-10 * a.abs()) {
                    outside = &outside + num(a) * factor;
                } else {
                    numerator = &numerator + poly(b) * factor;
                }
            };
            let mut terms = p[basis.terms.len()..].chunks_exact(basis.size);
            for &j in &self.other {
                add(terms.next().unwrap(), Expr::sym(j));
            }
            for rate in &rates {
                let angle = Expr::sum(rate.iter().zip(self.z).filter(|(k, z)| k.abs() * z.radius > 1e-10).map(|(&k, z)| num(k) * z.map.expr()));
                add(terms.next().unwrap(), angle.cos());
                add(terms.next().unwrap(), angle.sin());
            }
            with_trend(outside + numerator / poly(q), self.model.x, self.trend, size, num)
        })
    }
}

pub(super) fn recover(model: &Model<'_>, channels: &[Channel], beta: &[f64], residual: &[f64]) -> Option<Expr> {
    let (x, y) = (model.x, model.y);
    let trend = &beta[..=x.cols()];
    let target: Vec<_> = x.row_iter().zip(y).map(|(r, t)| t - trend[r.len()] - dot(r, &trend[..r.len()])).collect();
    if dot(residual, residual) > 0.2 * dot(&target, &target) {
        return None;
    }
    let primary = model.waves[0].v.axis;
    let second = model.waves.iter().flat_map(|w| [Some(w.v), w.u]).flatten().map(|t| t.axis).find(|u| !std::ptr::eq(*u, primary));
    let axes =
        second.into_iter().chain(channels.iter().filter(|z| second.is_none() && !std::ptr::eq(*z, primary) && matches!(z.map, Map::Power(Atom::Axis(_)))));
    for axis in axes {
        let z = [primary, axis];
        let mut rates = Vec::new();
        for wave in &model.waves {
            let mut pair = [0.; 2];
            for t in [Some(wave.v), wave.u].into_iter().flatten() {
                let j = z.iter().position(|u| std::ptr::eq(*u, t.axis))?;
                pair[j] = t.k;
            }
            rates.push(pair);
        }
        let other = (0..x.cols()).filter(|&j| !z.iter().any(|c| matches!(c.map, Map::Power(Atom::Axis(i)) if i == j))).collect();
        let patch = Patch { model, z, other, trend, residual: &target, rates };
        for (p, q) in [(1, 0), (0, 1), (1, 1), (2, 0), (2, 1), (1, 2)] {
            if let Some(law) = patch.recover(Space::new(p, q)) {
                return Some(law);
            }
        }
    }
    None
}
