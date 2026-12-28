use super::{Expr, Fun, Mat, add, agrees, axis, function, scale};
use crate::phase_geometry::fit;
use eqfind_core::linalg::median;

fn sweep(x: &Mat, y: &[f64], axis: usize, order: &[usize]) -> Option<Expr> {
    let n = y.len();
    let m = n / 3;
    let at = |i: usize| x[(order[i], axis)];
    let obs = |i: usize| y[order[i]];
    let slope = (obs(m / 8) - obs(0)) / (at(m / 8) - at(0));
    let offset = obs(0) - slope * at(0);
    let residual = |i| obs(i) - slope * at(i) - offset;
    let amplitude = residual(m - 1);
    let origin = at(m - 1);
    let rate = (amplitude / residual(2 * m / 3)).ln() / (origin - at(2 * m / 3));
    let span = rate * (origin - at(0));
    if !(1.5..50.).contains(&span) || (0..m).any(|i| residual(i).abs() > 1.05 * amplitude.abs()) {
        return None;
    }
    let [a, b, height, k] = fit(m, 9, [slope, offset, amplitude, rate], |i, [a, b, h, k]| {
        let u = at(i);
        let e = (k * (u - origin)).exp();
        (obs(i) - (a * u + b + h * e), [u, 1., e, h * e * (u - origin)])
    })?;
    if (0..m).any(|i| (obs(i) - (a * at(i) + b + height * (k * (at(i) - origin)).exp())).abs() > 0.01 * height.abs()) {
        return None;
    }
    let g = median(&(n - m..n).map(|i| (obs(i) - a * at(i) - b).abs()).collect::<Vec<_>>()).copysign(height);
    let c = height / g * (-k * origin).exp();
    if !c.is_normal() || k * (at(n - 1) - at(0)) <= 0. {
        return None;
    }
    let mut params = [a, b, g, c, k];
    let mut count = 0;
    for cap in [0.25_f64, 0.7, 1.3, 4., 16., 128., 1e4] {
        let limit = (cap / c).ln();
        let rows = order.partition_point(|&i| k * x[(i, axis)] < limit);
        if count == rows || rows < 12 {
            continue;
        }
        count = rows;
        params = fit(count, 12, params, |i, [a, b, g, c, k]| {
            let u = at(i);
            let z = c * (k * u).exp();
            let (s, t) = z.sin_cos();
            let v = obs(i) - a * u - b;
            let w = (g.hypot(v) * z.abs().max(1.)).recip();
            let h = w * (v * s + g * t) * z;
            (w * (v * t - g * s), [w * t * u, w * t, w * s, h / c, h * u])
        })?;
    }
    align(x, y, axis, params)
}

fn align(x: &Mat, y: &[f64], i: usize, [a, b, g, c, k]: [f64; 5]) -> Option<Expr> {
    let b = if b.abs() <= 1e-14 * g.abs() { 0. } else { b };
    let nearby = |p: f64| [p, p.next_down(), p.next_up(), p.next_down().next_down(), p.next_up().next_up()];
    let mut best = f64::INFINITY;
    let mut chosen = None;
    for shift in [false, true] {
        for rate in nearby(k) {
            for coefficient in nearby(if shift { c.ln() } else { c }) {
                let mut loss = 0.;
                for (&v, u) in y.iter().zip(x.col_iter(i)) {
                    let t = if shift { (rate * u + coefficient).exp() } else { coefficient * (rate * u).exp() };
                    let err = (v - (a * u + b + g * t.tan())) / (1. + v.abs());
                    loss += err * err;
                    if loss >= best {
                        break;
                    }
                }
                if loss < best {
                    best = loss;
                    chosen = Some((shift, rate, coefficient));
                }
            }
        }
    }
    let (shift, rate, coeff) = chosen?;
    let u = scale(rate, axis(i));
    let phase = if shift { function(Fun::Exp, add(u, Expr::float(coeff))) } else { scale(coeff, function(Fun::Exp, u)) };
    let trend = if b == 0. { scale(a, axis(i)) } else { add(scale(a, axis(i)), Expr::float(b)) };
    let law = add(trend, scale(g, function(Fun::Tan, phase)));
    agrees(&law, x, y).then_some(law)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut order: Vec<_> = (0..y.len()).collect();
    for i in 0..x.cols() {
        order.sort_unstable_by(|&a, &b| x[(a, i)].total_cmp(&x[(b, i)]));
        if let Some(law) = sweep(x, y, i, &order) {
            return Some(law);
        }
        order.reverse();
        if let Some(law) = sweep(x, y, i, &order) {
            return Some(law);
        }
    }
    None
}
