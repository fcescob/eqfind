use super::{Expr, Mat, Wave, finish, median, solve};

#[derive(Clone, Copy)]
enum Germ {
    Linear,
    Inverse,
    Log,
    Exp,
    DoubleExp,
}

impl Germ {
    fn value(self, x: f64) -> f64 {
        match self {
            Self::Linear => x,
            Self::Inverse => x.recip(),
            Self::Log => x.abs().ln(),
            Self::Exp => x.exp(),
            Self::DoubleExp => x.exp().exp(),
        }
    }

    fn expr(self, x: Expr) -> Expr {
        match self {
            Self::Linear => x,
            Self::Inverse => x.powi(-1),
            Self::Log => x.abs().log(),
            Self::Exp => x.exp(),
            Self::DoubleExp => x.exp().exp(),
        }
    }
}

pub(super) fn plateau(wave: &Wave<'_>) -> Option<Expr> {
    let y = wave.y;
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for level in [lo, hi] {
        let count = y.iter().filter(|&&t| t == level).count();
        if count < y.len() / 4 || count + 12 > y.len() {
            continue;
        }
        let rows: Vec<_> = (0..y.len()).filter(|&i| y[i] != level).collect();
        let mut jac = Mat::zeros(rows.len(), 5);
        let mut rhs = vec![0.; rows.len()];
        for reciprocal in [false, true] {
            if reciprocal && lo <= 0. && hi >= 0. {
                continue;
            }
            for (r, &i) in rows.iter().enumerate() {
                let delta = if reciprocal { (level - y[i]) / y[i] / level } else { y[i] - level };
                rhs[r] = delta.abs().ln() * ((y[i] - level) / (hi - lo));
            }
            for axis in 0..wave.x.cols() {
                for (r, &i) in rows.iter().enumerate() {
                    let v = wave.x[(i, axis)];
                    let w = (y[i] - level) / (hi - lo);
                    let l = v.abs().ln();
                    jac.row_mut(r).copy_from_slice(&[w, w * v, w * v * v, w * l, w * v * l]);
                }
                let Some(mut b) = solve(&mut jac, &rhs) else { continue };
                let fits = |beta: &[f64], tol: f64| {
                    rows.iter().enumerate().all(|(r, &i)| {
                        let t = wave.x[(i, axis)];
                        let log_tail = beta[0] + t * (beta[1] + t * beta[2]) + (beta[3] + t * beta[4]) * t.abs().ln();
                        (log_tail * ((y[i] - level) / (hi - lo)) - rhs[r]).abs() < tol
                    })
                };
                if !fits(&b, 1e-10) {
                    continue;
                }
                let fixed = std::array::from_fn::<_, 5, _>(|j| simple(b[j]));
                if fits(&fixed, 1e-13) {
                    b.copy_from_slice(&fixed);
                }
                let has_zero = wave.x.col_iter(axis).any(|x| x == 0.);
                if let Some(law) = finish(wave.x, y, wave.scale, |num| {
                    let x = Expr::sym(axis);
                    let log_gain = num(b[0]) + num(b[1]) * x.clone() + num(b[2]) * x.clone().powi(2);
                    let power = num(b[3]) + num(b[4]) * x.clone();
                    let tail = if has_zero { log_gain.exp() * x.abs().pow(&power) } else { (log_gain + power * x.abs().log()).exp() };
                    let tail = if level == lo { tail } else { -tail };
                    if reciprocal { (num(level.recip()) - tail).powi(-1) } else { num(level) + tail }
                }) {
                    return Some(law);
                }
            }
        }
    }
    None
}

const N: usize = 48;

fn simple(v: f64) -> f64 {
    if (v - v.round()).abs() < 1e-8 { v.round() } else { v }
}

pub(super) fn identify(wave: &Wave<'_>, axis: usize, order: &[usize]) -> Option<Expr> {
    use Germ::*;
    let rows: [usize; N] = std::array::from_fn(|r| order[r * (order.len() - 1) / (N - 1)]);
    let x = |j| wave.x[(rows[j], axis)];
    let features = [Linear, Inverse, Log, Exp, DoubleExp];
    let values = features.map(|f| std::array::from_fn::<_, N, _>(|j| f.value(x(j))));
    for (i, &head) in features.iter().enumerate() {
        let h = &values[i];
        if !h.iter().all(|v| v.is_normal()) {
            continue;
        }
        let mut d: [f64; N] = std::array::from_fn(|j| wave.y[rows[j]] / h[j]);
        let c = median(&d);
        if !c.is_normal() || !d.iter().all(|v| (v - c).abs() < 0.5 * c.abs()) {
            continue;
        }
        for (j, v) in d.iter_mut().enumerate() {
            *v = (-c).mul_add(h[j], wave.y[rows[j]]) / h[j];
        }
        for (k, &atom) in features.iter().enumerate() {
            if i == k || !values[k].iter().all(|v| v.is_finite()) {
                continue;
            }
            let g = &values[k];
            let mut line = Mat::zeros(N, 3);
            for j in 0..N {
                line.row_mut(j).copy_from_slice(&[1., g[j] / h[j], 1. / h[j]]);
            }
            if let Some(b) = solve(&mut line, &d)
                && (0..N).all(|j| (d[j] - b[0] - (b[1] * g[j] + b[2]) / h[j]).abs() < 1e-13 * c.abs())
            {
                let raw = [c + b[0], b[1], b[2]];
                let mut fixed = raw.map(simple);
                let terms = |j| [h[j], g[j], 1.];
                let residual = |j, [a, b, d]: [f64; 3]| wave.y[rows[j]] - a * h[j] - b * g[j] - d;
                let mut free = (0..3).filter(|&i| fixed[i].fract() != 0.);
                if let Some(i) = free.next()
                    && free.next().is_none()
                    && (0..N).all(|j| terms(j)[i] != 0.)
                {
                    let corrections: [f64; N] = std::array::from_fn(|j| residual(j, fixed) / terms(j)[i]);
                    fixed[i] += median(&corrections);
                }
                let [a, b, d] = if (0..N).all(|j| residual(j, fixed).abs() <= 1e-14 * wave.y[rows[j]].abs()) { fixed } else { raw };
                if let Some(law) = finish(wave.x, wave.y, wave.scale, |num| num(a) * head.expr(Expr::sym(axis)) + num(b) * atom.expr(Expr::sym(axis)) + num(d))
                {
                    return Some(law);
                }
            }
            if matches!(atom, Linear) {
                continue;
            }
            let mut lift = Mat::zeros(N, 5);
            for j in 0..N {
                let w = h[j].recip().powi(2);
                lift.row_mut(j).copy_from_slice(&[2. * d[j], -1., w, x(j) * w, g[j] * w]);
            }
            let Some(b) = solve(&mut lift, &d.map(|t| t * t)) else { continue };
            let sign = ((d[N / 2] - b[0]) * h[N / 2]).signum();
            let raw = [c + b[0], b[2], b[3], b[4]];
            let matches = |[a, bias, e, f]: [f64; 4], tolerance: f64| {
                (0..N).all(|j| {
                    let root = (bias + e * x(j) + f * g[j]).sqrt();
                    (d[j] - (a - c) - sign * root / h[j]).abs() < tolerance * c.abs()
                })
            };
            if (raw[0] - c).abs() <= 0.5 * c.abs() && matches(raw, 1e-12) {
                let fixed = raw.map(simple);
                let [a, d, e, f] = if matches(fixed, 1e-14) { fixed } else { raw };
                if let Some(law) = finish(wave.x, wave.y, wave.scale, |num| {
                    let q = num(d) + num(e) * Expr::sym(axis) + num(f) * atom.expr(Expr::sym(axis));
                    num(a) * head.expr(Expr::sym(axis)) + num(sign) * q.sqrt()
                }) {
                    return Some(law);
                }
            }
        }
    }
    None
}
