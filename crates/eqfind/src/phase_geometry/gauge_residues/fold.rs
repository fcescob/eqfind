use super::{Data, Expr, Mat, Term, axis, dot, exponent, horner, median, monomial, norm, powers, solve};

fn square_free(d: usize, order: usize, excluded: Term) -> Vec<Term> {
    let mut terms = powers(d, order);
    terms.retain(|&t| (0..d).all(|j| exponent(t, j) + exponent(excluded, j) <= 1));
    terms
}

struct Product {
    u: usize,
    v: usize,
    rate: f64,
    knot: f64,
    a: Vec<(Term, f64)>,
    b: Vec<(Term, f64)>,
    error: f64,
}

fn seed(data: &Data<'_>) -> Option<Product> {
    let x = data.x;
    let y = &data.y;
    if y.contains(&0.) || super::max_abs(y) < 100. {
        return None;
    }
    let log = y.iter().map(|t| t.abs().ln()).collect::<Vec<_>>();
    let mean = log.iter().sum::<f64>() / y.len() as f64;
    let size = log.iter().map(|t| (t - mean).powi(2)).sum::<f64>().sqrt();
    let (u, corr) = (0..x.cols())
        .map(|j| {
            let mu = x.col_iter(j).sum::<f64>() / y.len() as f64;
            let cov = x.col_iter(j).zip(&log).map(|(z, t)| (z - mu) * (t - mean)).sum::<f64>();
            let spread = x.col_iter(j).map(|z| (z - mu).powi(2)).sum::<f64>().sqrt();
            (j, cov / (spread * size))
        })
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
    if corr.abs() < 0.6 {
        return None;
    }
    let mid = median(&x.col_iter(u).collect::<Vec<_>>());
    let tail = x.col_iter(u).enumerate().filter_map(|(i, z)| ((z - mid) * corr > 0.).then_some(i)).collect::<Vec<_>>();
    let mut trend = Mat::from_fn(tail.len(), x.cols() + 1, |i, j| if j == x.cols() { 1. } else { x[(tail[i], j)] });
    let rate = solve(&mut trend, &tail.iter().map(|&i| log[i]).collect::<Vec<_>>())?[u];
    let terms = square_free(x.cols(), 2, axis(u));
    let m = terms.len();
    let mut jac = Mat::zeros(y.len(), 2 * m);
    let mut r = Vec::with_capacity(y.len());
    for (i, &t) in y.iter().enumerate() {
        let w = 1. / (0.1 + t.abs());
        r.push(t * w);
        let e = (rate * x[(i, u)]).exp();
        let (p, b) = jac.row_mut(i).split_at_mut(m);
        for (k, &s) in terms.iter().enumerate() {
            p[k] = w * monomial(s, x.row(i));
            b[k] = e * p[k];
        }
    }
    let c = solve(&mut jac, &r)?;
    let mut wave = Vec::with_capacity(y.len());
    let (mut numer, mut denom) = (0., 0.);
    for (i, t) in r.iter_mut().enumerate() {
        let (mut p, mut b) = (0., 0.);
        for (k, &s) in terms.iter().enumerate() {
            let z = monomial(s, x.row(i));
            p += c[k] * z;
            b += c[m + k] * z;
        }
        numer += b * p;
        denom += b * b;
        wave.push(b * (rate * x[(i, u)]).exp() / (0.1 + y[i].abs()));
        *t -= p / (0.1 + y[i].abs()) + wave[i];
    }
    let offset = numer / denom;
    let mut merit = 0.35 * norm(&r);
    let mut pick = None;
    let mut hinge = vec![0.; y.len()];
    for v in 0..x.cols() {
        if u == v {
            continue;
        }
        let mut col = x.col_iter(v).collect::<Vec<_>>();
        col.sort_unstable_by(f64::total_cmp);
        let gain = 0.5 * (y.len() as f64).sqrt() / norm(&col);
        let linear = x.col_iter(v).zip(&wave).map(|(z, w)| z * w).collect::<Vec<_>>();
        let (aa, ab, bb) = (dot(&wave, &wave), dot(&wave, &linear), dot(&linear, &linear));
        let det = aa * bb - ab * ab;
        for k in 1..10 {
            let h = col[k * y.len() / 10];
            for (i, z) in hinge.iter_mut().enumerate() {
                *z = wave[i] * (x[(i, v)] - h).abs();
            }
            let (ah, bh) = (dot(&wave, &hinge), dot(&linear, &hinge));
            super::axpy((ab * bh - bb * ah) / det, &wave, &mut hinge);
            super::axpy((ab * ah - aa * bh) / det, &linear, &mut hinge);
            let score = dot(&r, &hinge).abs() / norm(&hinge);
            if score > merit {
                merit = score;
                pick = Some((v, h, gain));
            }
        }
    }
    let (v, knot, g) = pick?;
    let a = vec![(axis(u), 1.), (0, offset), (axis(v), g * offset), (axis(u) + axis(v), g)];
    let b = square_free(x.cols(), 3, axis(u) + axis(v)).into_iter().map(|t| (t, 0.)).collect();
    Some(Product { u, v, rate, knot, a, b, error: f64::INFINITY })
}

impl Product {
    fn transfer(&self, j: usize) -> Option<Self> {
        let bit = axis(j);
        let b: Vec<_> = self.b.iter().copied().filter(|(t, _)| t & bit == 0).collect();
        if b.len() == self.b.len() {
            return None;
        }
        let mut projection = 0.;
        for &(t, k) in &self.b {
            if t & bit != 0 {
                projection += k * b.iter().find(|(s, _)| s + bit == t)?.1;
            }
        }
        let slope = projection / b.iter().map(|(_, v)| v * v).sum::<f64>();
        let mut a = self.a.clone();
        a.extend(self.a.iter().map(|&(t, k)| (t + bit, k * slope)));
        Some(Self { a, b, ..*self })
    }

    fn refine(&mut self, data: &Data<'_>, steps: usize) -> Option<()> {
        let n = self.b.len();
        let width = n + self.a.len() + 1;
        if width * 3 > data.y.len() {
            return None;
        }
        let mut x = vec![0.; data.x.cols()];
        let mut r = vec![0.; data.y.len()];
        let mut chart = vec![0.; self.a.len()];
        for step in 0..steps {
            let mut jac = Mat::zeros(data.y.len(), if step == 0 { n } else { width });
            for (i, &y) in data.y.iter().enumerate() {
                x.copy_from_slice(data.x.row(i));
                let (u, v) = (x[self.u], x[self.v] - self.knot);
                x[self.u] = (self.rate * u).exp();
                x[self.v] = v.abs();
                let (mut a, mut da, mut dh) = (0., 0., 0.);
                for ((t, c), z) in self.a.iter().zip(&mut chart) {
                    *z = monomial(*t, &x);
                    a += c * *z;
                    if t & axis(self.u) != 0 {
                        da += c * *z * u;
                    }
                    if t & axis(self.v) != 0 {
                        dh -= c * monomial(t - axis(self.v), &x) * v.signum();
                    }
                }
                let w = 1. / (0.1 + y.abs());
                let (db, rest) = jac.row_mut(i).split_at_mut(n);
                let mut b = 0.;
                for ((t, c), out) in self.b.iter().zip(db) {
                    let z = monomial(*t, &x);
                    b += c * z;
                    *out = w * a * z;
                }
                r[i] = w * (y - a * b);
                if step != 0 {
                    for (dst, z) in rest.iter_mut().zip(chart[1..].iter().copied().chain([da, dh])) {
                        *dst = w * b * z;
                    }
                }
            }
            self.error = norm(&r);
            let delta = solve(&mut jac, &r)?;
            for ((_, c), step) in self.b.iter_mut().chain(&mut self.a[1..]).zip(&delta) {
                *c += step;
            }
            if step > 0 {
                self.rate += delta[width - 2];
                self.knot += delta[width - 1];
            }
        }
        Some(())
    }

    fn emit(&self, data: &Data<'_>) -> Option<Expr> {
        let mut x = (0..data.x.cols()).map(Expr::sym).collect::<Vec<_>>();
        x[self.u] = (Expr::float(self.rate) * &x[self.u]).exp();
        x[self.v] = (&x[self.v] - Expr::float(self.knot)).abs();
        let poly = |terms: &[(Term, f64)]| {
            let mut active = terms.iter().copied().filter(|(_, c)| c.abs() > 1e-13).collect::<Vec<_>>();
            active.sort_unstable_by_key(|&(t, _)| t);
            horner(&active, &x)
        };
        data.checked(poly(&self.a) * poly(&self.b))
    }
}

pub(super) fn identify(data: &Data<'_>) -> Option<Expr> {
    let mut current = seed(data)?;
    current.refine(data, 9)?;
    while current.error < 0.05 {
        if current.error < 1e-9
            && let Some(law) = current.emit(data)
        {
            return Some(law);
        }
        let mut best = None;
        let mut bound = 0.5 * current.error;
        for j in 0..data.x.cols() {
            let Some(mut next) = current.transfer(j) else { continue };
            if next.refine(data, 5).is_some() && next.error < bound {
                bound = next.error;
                best = Some(next);
            }
        }
        current = best?;
    }
    None
}
