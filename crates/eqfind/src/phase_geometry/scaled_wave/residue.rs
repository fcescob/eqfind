use super::{Axis, Data, Expr, Mat, dot, fit, norm, solve, spectrum};
use std::f64::consts::PI;

fn hidden(data: &Data<'_>, a: &Axis, g: &[f64], z: &[f64], carrier: &Expr) -> Option<Expr> {
    let x = &a.x;
    let n = x.len();
    let mut m = Mat::from_fn(n, 3, |i, j| match j {
        0 => g[i],
        1 => x[i].recip(),
        _ => x[i].powi(-2),
    });
    let c = solve(&mut m, z)?[0];
    let r: Vec<_> = (0..n).map(|i| z[i] - c * g[i]).collect();
    let xr: Vec<_> = (0..n).map(|i| x[i] * r[i]).collect();
    let row = |i: usize| [x[i] * g[i], g[i], r[i], 1.];
    let mut m = Mat::from_fn(n, 4, |i, j| row(i)[j]);
    let bg = solve(&mut m, &xr)?;
    let residual: Vec<_> = (0..n).map(|i| xr[i] - dot(&row(i), &bg)).collect();
    let rms = norm(&residual) / (n as f64).sqrt();
    let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mid = 0.5 * (lo + hi);
    let peak = spectrum::strongest_real::<2048>(PI / (hi - lo), 2, (0..n).map(|i| (x[i] - mid, residual[i])))?;
    if peak.strength < 0.36 * rms {
        return None;
    }
    let frequency = peak.rate.abs();
    for power in [0, -1, 1] {
        let u = |i: usize| x[i].powi(power);
        let mut m = Mat::from_fn(n, 6, |i, j| match j {
            4 => u(i) * (frequency * (x[i] - mid)).sin(),
            5 => u(i) * (frequency * (x[i] - mid)).cos(),
            _ => row(i)[j],
        });
        let Some(v) = solve(&mut m, &xr) else { continue };
        let init = [c + v[0], v[2], v[3], v[4], v[5], frequency];
        let Some([gain, h, d, p, q, f]) = fit(n, 7, init, |i, [gain, h, d, p, q, f]| {
            let t = x[i] - mid;
            let (s, c) = (t * f).sin_cos();
            let y = z[i] - gain * g[i];
            let dx = x[i] - h;
            (dx * y - d - u(i) * (p * s + q * c), [dx * g[i], y, 1., u(i) * s, u(i) * c, t * u(i) * (p * c - q * s)])
        }) else {
            continue;
        };
        let (s, c) = (f * mid).sin_cos();
        let (p, q) = (p * c + q * s, q * c - p * s);
        if let Some(law) = data.replay(|number| {
            let phase = number(f) * a.var();
            let osc = number(p) * phase.clone().sin() + number(q) * phase.cos();
            (Expr::float(gain) * carrier.clone() + (number(d) + a.var().powi(power.into()) * osc) / (a.var() - number(h))).powi(-1)
        }) {
            return Some(law);
        }
    }
    None
}

pub(super) fn identify(data: &Data<'_>, a: &Axis, wave: &[f64], w: &Expr) -> Option<Expr> {
    let z: Vec<_> = data.pilot.iter().map(|y| y.recip()).collect();
    let size = norm(&z);
    let mut g = vec![0.; z.len()];
    for power in [0, 1, -1, 2, -2] {
        for (i, v) in g.iter_mut().enumerate() {
            *v = wave[i] * if power % 2 == 0 { a.x[i].powi(power / 2) } else { a.x[i].sqrt().powi(power) };
        }
        if dot(&z, &g).abs() > 0.999 * size * norm(&g) {
            let load = if power % 2 == 0 { a.var().powi((power / 2).into()) } else { a.var().sqrt().powi(power.into()) };
            if let Some(law) = hidden(data, a, &g, &z, &(load * w.clone())) {
                return Some(law);
            }
        }
    }
    None
}
