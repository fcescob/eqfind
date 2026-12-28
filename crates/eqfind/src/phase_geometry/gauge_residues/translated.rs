use super::poles::fit;
use super::{Data, Expr, Mat, Term, axis, exponent, horner, max_abs, monomial, powers, solve};

type Poly = Vec<(Term, f64)>;

fn sparse(terms: &[Term], co: &[f64]) -> Poly {
    let cutoff = 1e-8 * max_abs(co);
    terms.iter().copied().zip(co.iter().copied()).filter(|(_, c)| c.abs() > cutoff).collect()
}

fn value(p: &Poly, x: &[f64]) -> f64 {
    p.iter().map(|&(t, c)| c * monomial(t, x)).sum()
}

fn derivative(q: &Poly, x: &[f64], j: usize) -> f64 {
    q.iter().filter(|&&(t, _)| exponent(t, j) == 1).map(|&(t, c)| c * monomial(t - axis(j), x)).sum()
}

#[derive(Clone)]
struct Section {
    trend: Poly,
    p: Poly,
    q: Poly,
}

impl Section {
    fn logarithm(&self, data: &Data<'_>, u: usize, j: usize) -> Option<(f64, f64, f64)> {
        if self.q.iter().map(|&(t, _)| exponent(t, j)).max()? != 1 {
            return None;
        }
        let mut points = Vec::new();
        let mut sign = 0.;
        for (x, &y) in data.x.row_iter().zip(&data.y) {
            let r = y - value(&self.trend, x);
            let p = value(&self.p, x);
            let delta = p - r * value(&self.q, x);
            if r.abs() <= 1e-6 * (1. + y.abs()) || delta.abs() <= 1e-6 * p.abs() {
                continue;
            }
            let v = delta / (r * derivative(&self.q, x, j));
            if sign * v < 0. || !v.is_normal() {
                return None;
            }
            sign = v.signum();
            points.push((x[u], v.abs().ln()));
        }
        if points.len() < 8 {
            return None;
        }
        let n = points.len() as f64;
        let mu = points.iter().map(|p| p.0).sum::<f64>() / n;
        let mv = points.iter().map(|p| p.1).sum::<f64>() / n;
        let a = points.iter().map(|&(x, y)| (x - mu) * (y - mv)).sum::<f64>() / points.iter().map(|p| (p.0 - mu).powi(2)).sum::<f64>();
        let b = mv - a * mu;
        points.iter().all(|&(x, y)| (a * x + b - y).abs() < 0.01).then_some((sign, a, b))
    }

    fn refine(mut self, data: &Data<'_>, u: usize, j: usize, (sign, mut a, mut b): (f64, f64, f64)) -> Option<Expr> {
        let n = self.trend.len() + self.p.len() + self.q.len() + 1;
        let mut jac = Mat::zeros(data.y.len(), n);
        let mut r = vec![0.; data.y.len()];
        let mut shifted = vec![0.; data.x.cols()];
        for _ in 0..4 {
            for (i, &y) in data.y.iter().enumerate() {
                let x = data.x.row(i);
                let z = sign * (a * x[u] + b).exp();
                shifted.copy_from_slice(x);
                shifted[j] += z;
                let q = value(&self.q, &shifted);
                let f = value(&self.p, x) / q;
                let w = 1. / (0.01 + y.abs());
                r[i] = w * (y - value(&self.trend, x) - f);
                let row = jac.row_mut(i);
                let mut out = row.iter_mut();
                for &(t, _) in &self.trend {
                    *out.next()? = w * monomial(t, x);
                }
                for &(t, _) in &self.p {
                    *out.next()? = w * monomial(t, x) / q;
                }
                for &(t, _) in &self.q[1..] {
                    *out.next()? = -w * f * monomial(t, &shifted) / q;
                }
                row[n - 1] = -w * f * z * derivative(&self.q, x, j) / q;
                row[n - 2] = row[n - 1] * x[u];
            }
            let delta = solve(&mut jac, &r)?;
            for ((_, c), du) in self.trend.iter_mut().chain(&mut self.p).chain(&mut self.q[1..]).zip(&delta) {
                *c += du;
            }
            a += delta[n - 2];
            b += delta[n - 1];
        }
        let mut x = (0..data.x.cols()).map(Expr::sym).collect::<Vec<_>>();
        let eval = |p: &mut Poly, x: &[Expr]| {
            p.sort_unstable_by_key(|&(t, _)| t);
            horner(p, x)
        };
        let trend = eval(&mut self.trend, &x);
        let p = eval(&mut self.p, &x);
        x[j] = &x[j] + Expr::float(sign) * (Expr::float(a) * &x[u] + Expr::float(b)).exp();
        data.checked(trend + p / eval(&mut self.q, &x))
    }
}

fn tails(data: &Data<'_>, u: usize, flat: &[usize], rational: &[usize]) -> Option<Expr> {
    let d = data.x.cols();
    let affine = powers(d, 1);
    let mut jac = Mat::from_fn(flat.len(), affine.len(), |i, j| monomial(affine[j], data.x.row(flat[i])));
    let y: Vec<_> = flat.iter().map(|&i| data.y[i]).collect();
    let trend = sparse(&affine, &solve(&mut jac, &y)?);
    if flat.iter().any(|&i| (data.y[i] - value(&trend, data.x.row(i))).abs() > 1e-10 * (1. + data.y[i].abs())) {
        return None;
    }
    let x = Mat::from_fn(rational.len(), d, |i, j| data.x[(rational[i], j)]);
    let y: Vec<_> = rational.iter().map(|&i| data.y[i] - value(&trend, data.x.row(i))).collect();
    let quadratic = powers(d, 2);
    for (p, q) in [(&affine[..1], &affine), (&affine, &affine), (&affine, &quadratic), (&quadratic, &quadratic)] {
        let Some(f) = fit(&x, &y, x.row(0), p, q) else { continue };
        if f.error > 1e-10 {
            continue;
        }
        let mut q = sparse(q, &f.q);
        q.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        let section = Section { trend: trend.clone(), p: sparse(p, &f.p), q };
        for j in 0..d {
            if let Some(coeff) = section.logarithm(data, u, j)
                && let Some(law) = section.clone().refine(data, u, j, coeff)
            {
                return Some(law);
            }
        }
    }
    None
}

pub(super) fn identify(data: &Data<'_>) -> Option<Expr> {
    let n = data.y.len();
    let mut order = (0..n).collect::<Vec<_>>();
    for u in 0..data.x.cols() {
        order.sort_unstable_by(|&a, &b| data.x[(a, u)].total_cmp(&data.x[(b, u)]));
        let (left, right) = (&order[..n / 4], &order[n - n / 4..]);
        if let Some(law) = tails(data, u, left, right).or_else(|| tails(data, u, right, left)) {
            return Some(law);
        }
    }
    None
}
