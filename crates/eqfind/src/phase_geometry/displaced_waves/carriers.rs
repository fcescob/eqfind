use super::{Curve, Expr, Mat, PI, dot, max_abs, norm, solve, spectrum};

const N: usize = 16;
type Probe = [f64; N];

fn product(a: &Probe, b: &Probe) -> Probe {
    std::array::from_fn(|i| a[i] * b[i])
}

fn plane(a: &Probe, b: &Probe, y: &Probe, tol: f64) -> Option<(f64, f64)> {
    let i = (0..N).max_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs()))?;
    let det = |j: usize| a[i] * b[j] - b[i] * a[j];
    let j = (0..N).max_by(|&i, &j| det(i).abs().total_cmp(&det(j).abs()))?;
    let s = det(j);
    if !s.is_normal() {
        return None;
    }
    let u = (y[i] * b[j] - b[i] * y[j]) / s;
    let v = (a[i] * y[j] - y[i] * a[j]) / s;
    (0..N).all(|k| (u * a[k] + v * b[k] - y[k]).abs() < tol).then_some((u, v))
}

fn sections(data: &Curve) -> Option<Expr> {
    let row = |j| j * (data.y.len() - 1) / (N - 1);
    let x: Probe = std::array::from_fn(|j| data.t()[row(j)]);
    let y: Probe = std::array::from_fn(|j| data.y[row(j)]);
    let tol = max_abs(&y) * 1e-10;
    let axis = Expr::sym(0);
    let powers = [x.map(|t| t.recip()), [1.; N], x.map(f64::sqrt), x, x.map(|t| t * t)];
    let power = |j| match j {
        0 => axis.powi(-1),
        1 => Expr::one(),
        2 => axis.sqrt(),
        3 => axis.clone(),
        _ => axis.powi(2),
    };
    let log = x.map(f64::ln);
    let mut waves = Vec::new();
    let mut clock = |u: Probe, f: Expr| {
        waves.push((u.map(f64::sin), f.sin()));
        waves.push((u.map(f64::cos), f.cos()));
    };
    clock(x, axis.clone());
    clock(log, axis.log());
    clock(std::array::from_fn(|i| log[i] / x[i]), axis.log() / &axis);
    if x[0] > 1. {
        let v = log.map(f64::ln);
        clock(v, axis.log().log());
        clock(std::array::from_fn(|i| v[i] / log[i]), axis.log().log() / axis.log());
    }
    for (h, wave) in &waves {
        let angle = h.map(|v| v.recip().atan());
        for (i, p) in powers.iter().enumerate() {
            let a = product(&angle, p);
            for (j, b) in powers.iter().enumerate() {
                if let Some((u, v)) = plane(&a, b, &y, tol)
                    && let Some(law) = data.replay(|n| n(u) * power(i) * wave.powi(-1).atan() + n(v) * power(j))
                {
                    return Some(law);
                }
            }
        }
    }
    for (i, (f, first)) in waves.iter().enumerate() {
        for (g, second) in &waves[i..] {
            let h = product(f, g);
            for (j, (p, a)) in waves.iter().enumerate() {
                let hp = product(&h, p);
                for (q, b) in &waves[j + 1..] {
                    if let Some((u, v)) = plane(&hp, &product(&h, q), &y, tol)
                        && let Some(law) = data.replay(|n| first * second * (n(u) * a + n(v) * b))
                    {
                        return Some(law);
                    }
                }
            }
            if x[0] <= 1. {
                continue;
            }
            let z: Probe = std::array::from_fn(|k| y[k].abs().ln() - h[k].abs().ln());
            let mut m = Mat::from_fn(N, 3, |k, j| [1., log[k], log[k].ln()][j]);
            let Some(beta) = solve(&mut m, &z) else { continue };
            if (0..N).any(|k| (beta[0] + beta[1] * log[k] + beta[2] * log[k].ln() - z[k]).abs() > 1e-10) {
                continue;
            }
            let gain = beta[0].exp().copysign(y[0] * h[0]);
            if let Some(law) = data.replay(|n| n(gain) * first * second * axis.pow(&n(beta[1])) * axis.log().pow(&n(beta[2]))) {
                return Some(law);
            }
        }
    }
    None
}

fn sweep(data: &Curve, logarithmic: bool) -> Option<Expr> {
    let x = data.t();
    let t = |i: usize| if logarithmic { x[i].ln() } else { x[i] };
    let base = |i: usize| if logarithmic { 0. } else { x[i] * x[i] };
    let n = x.len();
    let step = PI / (t(n - 1) - t(0));
    let trend = |i: usize| if logarithmic { [1., x[i], x[i] * x[i]] } else { [1., 1. / x[i], x[i]] };
    let mut h = Mat::from_fn(n, 3, |i, j| trend(i)[j]);
    let beta = solve(&mut h, &data.y)?;
    let rhs: Vec<_> = (0..n).map(|i| data.y[i] - dot(&beta, &trend(i))).collect();
    let size = norm(&rhs) / (n as f64).sqrt();
    if !size.is_normal() || max_abs(&rhs) > 5. * size {
        return None;
    }
    let count = n.min(144);
    let samples = (0..count).map(|j| {
        let i = j * (n - 1) / (count - 1);
        let (s, c) = base(i).sin_cos();
        let v = rhs[i] / size;
        (t(i), v * c, -v * s)
    });
    let peak = if logarithmic { spectrum::strongest::<128>(step, 1, samples)? } else { spectrum::strongest::<2048>(step, 0, samples)? };
    if peak.strength < 0.38 {
        return None;
    }
    let loads: &[i64] = if logarithmic { &[0] } else { &[0, 1, -1, 2] };
    loads.iter().find_map(|&load| recover(data, logarithmic, load, peak.rate, step))
}

fn recover(data: &Curve, logarithmic: bool, load: i64, mut w: f64, step: f64) -> Option<Expr> {
    let x = data.t();
    let n = x.len();
    let t = |i: usize| if logarithmic { x[i].ln() } else { x[i] };
    let phase = |i: usize, rate: f64| if logarithmic { rate * t(i) } else { x[i] * (x[i] + rate) };
    let trend = |i: usize| if logarithmic { [1., x[i], x[i] * x[i]] } else { [1., 1. / x[i], x[i]] };
    let y: Vec<_> = x.iter().zip(&data.y).map(|(&t, &y)| y / t.sqrt().powi(load as i32)).collect();
    let size = max_abs(&y);
    let mut m = Mat::zeros(n, 5);
    let mut jac = Mat::zeros(n, 6);
    let mut gain = [0., 0.];
    for iter in 0..14 {
        for i in 0..n {
            let (s, c) = phase(i, w).sin_cos();
            let a = trend(i);
            let row = [a[0], a[1], a[2], c, s];
            if iter == 0 {
                m.row_mut(i).copy_from_slice(&row);
            } else {
                jac.row_mut(i)[..5].copy_from_slice(&row);
                jac[(i, 5)] = t(i) * (gain[1] * c - gain[0] * s);
            }
        }
        if iter == 0 {
            let b = solve(&mut m, &y)?;
            gain.copy_from_slice(&b[3..5]);
            continue;
        }
        let b = solve(&mut jac, &y)?;
        gain.copy_from_slice(&b[3..5]);
        w += b[5];
        if b[5].abs() > 2. * step {
            return None;
        }
        if b[5].abs() > 1e-10 * step && iter < 13 {
            continue;
        }
        for rate in [(w * 1e8).round() / 1e8, w] {
            for i in 0..n {
                let (s, c) = phase(i, rate).sin_cos();
                let a = trend(i);
                m.row_mut(i).copy_from_slice(&[a[0], a[1], a[2], c, s]);
                jac.row_mut(i)[..5].copy_from_slice(m.row(i));
            }
            let b = solve(&mut m, &y)?;
            if (0..n).any(|i| (y[i] - dot(&b, &jac.row(i)[..5])).abs() > 1e-8 * size) {
                continue;
            }
            if let Some(law) = data.replay(|num| {
                let x = Expr::sym(0);
                let phase = if logarithmic { num(rate) * x.log() } else { &x * (&x + num(rate)) };
                let trend = if logarithmic { num(b[1]) * &x + num(b[2]) * x.powi(2) } else { num(b[1]) / &x + num(b[2]) * &x };
                x.sqrt().powi(load) * (num(b[0]) + trend + num(b[3]) * phase.cos() + num(b[4]) * phase.sin())
            }) {
                return Some(law);
            }
        }
        break;
    }
    None
}

pub(super) fn identify(data: &Curve) -> Option<Expr> {
    let t = data.t();
    if t[0] <= 0. {
        return None;
    }
    if let Some(law) = sections(data) {
        return Some(law);
    }
    if t[t.len() - 1] > 2. * t[0]
        && let Some(law) = sweep(data, true)
    {
        return Some(law);
    }
    if data.reversals > t.len() / 3 && t[t.len() - 1] > 10. {
        return sweep(data, false);
    }
    None
}
