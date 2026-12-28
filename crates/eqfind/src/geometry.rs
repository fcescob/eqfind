mod flow;
mod interval;
pub(super) mod quantized;
mod quotient;
mod rank;
#[cfg(test)]
mod tests;

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{max_abs, median};
use eqfind_core::{Columns, Expr, Mat};

struct Rational {
    p: Vec<f64>,
    q: Vec<f64>,
}

impl Rational {
    fn eval(&self, u: f64) -> f64 {
        let poly = |c: &[f64]| c.iter().rev().fold(0., |s, a| s * u + a);
        poly(&self.p) / poly(&self.q)
    }

    fn expression(&self, x: &Expr, gain: f64) -> Expr {
        let poly = |c: &[f64]| c.iter().rev().fold(Expr::zero(), |s, &a| s * x + Expr::float(a));
        Expr::float(gain) * poly(&self.p) / poly(&self.q)
    }
}

fn scale(u: &[f64], x: &Expr) -> Option<(Vec<f64>, Expr)> {
    let (lo, hi) = u.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &a| (l.min(a), h.max(a)));
    let center = 0.5 * lo + 0.5 * hi;
    let radius = (hi - center).max(center - lo);
    if radius == 0. {
        return Some((vec![0.; u.len()], Expr::zero()));
    }
    if !radius.is_normal() {
        return None;
    }
    let v = u.iter().map(|t| (t - center) / radius).collect();
    Some((v, (x - Expr::float(center)) / Expr::float(radius)))
}

fn rational(u: &[f64], y: &[f64], x: &Expr, degree: usize) -> Option<Expr> {
    let peak = max_abs(u);
    if !peak.is_normal() || !max_abs(y).is_normal() {
        return None;
    }
    let v: Vec<_> = u.iter().map(|t| t / peak).collect();
    let fit = rank::fit(&v, y, degree)?;
    Some(fit.expression(&(x / Expr::float(peak)), 1.))
}

pub fn bounded(u: &[f64], lower: &[f64], upper: &[f64], degree: usize) -> Option<Expr> {
    if u.is_empty()
        || u.len() != lower.len()
        || u.len() != upper.len()
        || !(1..=3).contains(&degree)
        || !u.iter().chain(lower).chain(upper).all(|a| a.is_finite())
        || lower.iter().zip(upper).any(|(l, h)| l > h)
    {
        return None;
    }
    let size = max_abs(lower).max(max_abs(upper)).max(f64::MIN_POSITIVE);
    let (v, coord) = scale(u, &Expr::sym(0))?;
    let lo: Vec<_> = lower.iter().map(|a| a / size).collect();
    let hi: Vec<_> = upper.iter().map(|a| a / size).collect();
    let expr = interval::fit(&v, &lo, &hi, degree)?.expression(&coord, size);
    let valid = u.iter().enumerate().all(|(i, &t)| {
        let p = expr.eval_at(&[t]);
        let slack = 128. * f64::EPSILON * lower[i].abs().max(upper[i].abs());
        p.is_finite() && p >= lower[i] - slack && p <= upper[i] + slack
    });
    valid.then_some(expr)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut order: Vec<_> = (0..x.rows()).collect();
    for j in 0..x.cols() {
        let t = x.col(j);
        let axis = Expr::sym(j);
        order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        if flow::ordered(order.iter().map(|&i| y[i]))
            && let Some((_, law)) = flow::recover(&t, y, &axis, &order)
            && resolved(&law, x, y)
        {
            return Some(law);
        }
        if let Some(law) = rational(&t, y, &axis, 3)
            && resolved(&law, x, y)
        {
            return Some(law);
        }
    }
    quotient::discover(x, y)
}

pub(super) fn resolved(expr: &Expr, x: &Mat, y: &[f64]) -> bool {
    let Some(pred) = predict(expr, &Columns::new(x)) else { return false };
    let typical = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    pred.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-8 * t.abs() + 1e-11 * typical) && fvu(&pred, y).is_some_and(|s| s <= 1e-18)
}

pub(super) fn denoise(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 24 {
        return None;
    }
    let size = max_abs(y);
    if !size.is_normal() {
        return None;
    }
    let r: Vec<_> = y.iter().map(|a| a / size).collect();
    let mean = r.iter().sum::<f64>() / r.len() as f64;
    let spread = r.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    let mut best = 0.1 * spread;
    let mut result = None;
    let mut order: Vec<_> = (0..x.rows()).collect();
    for j in 0..x.cols() {
        let t = x.col(j);
        order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        let rough = order.windows(2).map(|p| (r[p[1]] - r[p[0]]).powi(2)).sum::<f64>();
        if !(rough > 0. && rough < 0.12 * spread) {
            continue;
        }
        let width = (rough * 8. / r.len() as f64).sqrt().min(0.25);
        let lo: Vec<_> = r.iter().map(|a| a - width).collect();
        let hi: Vec<_> = r.iter().map(|a| a + width).collect();
        let axis = Expr::sym(j);
        let mut offer = |values: &[f64], expr: &Expr| {
            let Some((u, coord)) = scale(values, expr) else { return };
            for degree in 1..=3 {
                let Some(law) = interval::fit(&u, &lo, &hi, degree) else { continue };
                let loss = u.iter().zip(&r).map(|(&t, v)| (law.eval(t) - v).powi(2)).sum::<f64>();
                if loss < best {
                    best = loss;
                    result = Some(law.expression(&coord, size));
                }
                break;
            }
        };
        offer(&t, &axis);
        if let Some(rate) = flow::estimate(&t, &r, &order) {
            let mid = 0.5 * t[order[0]] + 0.5 * t[order[t.len() - 1]];
            let (u, v) = flow::chart(&t, &axis, mid, rate);
            offer(&u, &v);
        }
    }
    result
}
