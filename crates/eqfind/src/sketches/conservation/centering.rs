//! Solve local shifts from one- and two-sided amplitude constraints.
//! Certify each candidate against the untransformed response.
use super::*;

// Every row bounds the offset of a unit-amplitude signal. A contact
// can identify just one end of the resulting interval. Keep the
// shortest description whose forward image agrees at every row.
fn interval(lo: f64, hi: f64, slack: f64) -> Option<f64> {
    if !lo.is_finite() || !hi.is_finite() || lo > hi || lo <= 0. && hi >= 0. {
        return None;
    }
    let (a, b, sign) = if lo > 0. { (lo, hi, 1.) } else { (-hi, -lo, -1.) };
    if a == 0. || b > 1e30 || b < 1e-30 {
        return None;
    }
    let coarse = b - a > slack * (1. + a.abs());
    let mut best = f64::INFINITY;
    let mut selected = None;
    for v in [a, b] {
        let span = (1. + v.abs()) * slack;
        let start = if coarse { a.max(v - span) } else { a };
        let end = if coarse { b.min(v + span) } else { b };
        let mut step = 10f64.powf(-end.log10().floor());
        for _ in 0..7 {
            let f = if coarse && v == b { (end * step).floor() / step } else { (start * step).ceil() / step };
            if f >= start && f <= end && step <= best {
                best = step;
                selected = Some(sign * f)
            }
            step *= 10.;
        }
    }
    selected
}
fn forward(p: &Exposure, x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut n = 0;
    let mut m = 0.;
    for (i, &t) in p.signal.iter().enumerate() {
        if !t.is_finite() || t.abs() > 1. + 8e-15 {
            return None;
        }
        if neighbours(t).iter().any(|&v| p.play(i, v) == y[i]) {
            n += 1
        }
        m = f64::max(m, t.abs())
    }
    if m < 0.995 || n * 10 < 9 * y.len() {
        return None;
    }
    let lo = p.signal.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = p.signal.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let close = p.signal.iter().filter(|v| v.abs() > 0.998).count();
    if (hi - lo) < 1.9 && (close < 5 || m < 0.99988) {
        return None;
    }
    Join::local(x, y, p)
}
pub(super) fn centered(p: &mut Exposure, x: &Mat, y: &[f64], deep: bool) -> Option<Expr> {
    let tol = 64. / (y.len() as f64).powi(2);
    let span = |a: &[f64]| a.iter().fold((f64::NEG_INFINITY, f64::INFINITY), |(lo, hi), &t| (lo.max(t - 1.), hi.min(t + 1.)));
    let (a, upper) = span(&p.signal);
    if a <= upper {
        for (lo, hi) in [(a, upper.min(a + (1. + a.abs()) * tol)), (a.max(upper - (1. + upper.abs()) * tol), upper)] {
            if let Some(s) = interval(lo, hi, tol)
                && let Some(law) = p.with(Scalar(Side::Add, s), |p| {
                    if let Some(e) = forward(p, x, y) {
                        return Some(e);
                    }
                    if deep && (upper - a) > 0.1 {
                        for l in [Fun::Cos, Fun::Sin] {
                            if let Some(e) = p.with(Link(l), |p| {
                                let peak = p.signal.iter().map(|t| t.abs()).fold(0., f64::max);
                                let g = decimal_cells(peak, peak * (1. + tol), Some)?;
                                p.with(Scalar(Side::Load, g), |p| forward(p, x, y))
                            }) {
                                return Some(e);
                            }
                        }
                    }
                    None
                })
            {
                return Some(law);
            }
            if upper - a < tol {
                break;
            }
        }
    }
    let d = x.cols();
    let mut b = Dictionary::<64>::new(x);
    for j in 1..=d {
        for op in [Square, Cube, Sin, Cos, Root, Exp, Log, Inv] {
            b.unary(j, op);
        }
        for k in 1..=d {
            if j > k {
                b.append(Sum, j, k);
                b.append(Diff, j, k);
                b.product(j, k);
            }
        }
    }
    let mut candidates = vec![];
    for j in 1..b.len() {
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        for (i, &q) in b.v[j].iter().enumerate() {
            let t = p.signal[i];
            let (a, c) = ((t - 1.) / q, (t + 1.) / q);
            lo = lo.max(a.min(c));
            hi = hi.min(a.max(c));
            if hi < lo {
                break;
            }
        }
        if hi >= lo && (lo > 0. || hi < 0.) {
            candidates.push(j)
        }
    }
    if !candidates.is_empty() {
        let cols = Columns::new(x);
        for j in candidates {
            let field = b.expr(j);
            let Some(v) = predict(&field, &cols) else { continue };
            let mut lo = f64::NEG_INFINITY;
            let mut hi = f64::INFINITY;
            for (&q, &t) in v.iter().zip(&p.signal) {
                let (a, c) = ((t - 1.) / q, (t + 1.) / q);
                lo = lo.max(a.min(c));
                hi = hi.min(a.max(c));
                if hi < lo {
                    break;
                }
            }
            if hi < lo {
                continue;
            }
            let Some(s) = interval(lo, hi, tol) else { continue };
            let mut vv = v;
            for t in &mut vv {
                *t *= s
            }
            if let Some(e) = p.with(Operand(Side::Add, coeff(s) * field, vv), |p| forward(p, x, y)) {
                return Some(e);
            }
        }
    }
    if deep && a > upper && a - upper < 8. {
        for j in 1..b.len() {
            for sign in [1., -1.] {
                let mut lo = f64::NEG_INFINITY;
                let mut hi = f64::INFINITY;
                for (i, &z) in b.v[j].iter().enumerate() {
                    let v = p.signal[i] - sign * z;
                    lo = lo.max(v - 1.);
                    hi = hi.min(v + 1.);
                    if lo > hi {
                        break;
                    }
                }
                if hi < lo || hi - lo > 0.5 {
                    continue;
                }
                let field = coeff(sign) * b.expr(j);
                let cols = Columns::new(x);
                let Some(v) = predict(&field, &cols) else { continue };
                let (lo, hi) =
                    p.signal.iter().zip(&v).map(|(z, w)| z - w).fold((f64::NEG_INFINITY, f64::INFINITY), |(lo, hi), t| (lo.max(t - 1.), hi.min(t + 1.)));
                if lo > hi || hi - lo > 0.04 {
                    continue;
                }
                let offset = interval(lo, hi, tol).unwrap_or(0.);
                if let Some(e) = p.with(Operand(Side::Add, field, v), |p| p.with(Scalar(Side::Add, offset), |p| forward(p, x, y))) {
                    return Some(e);
                }
            }
        }
    }
    None
}
pub(super) fn envelope(p: &mut Exposure, x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    let tol = 64. / (y.len() as f64).powi(2);
    for j in 0..d {
        for sign in [1., -1.] {
            let mut lo = f64::NEG_INFINITY;
            let mut hi = f64::INFINITY;
            for (i, &t) in p.signal.iter().enumerate() {
                let a = t.abs();
                let v = sign * x[(i, j)];
                lo = lo.max(-a - v);
                hi = hi.min(a - v);
                if hi <= lo {
                    break;
                }
            }
            if hi <= lo {
                continue;
            }
            let Some(c) = interval((hi - (1. + hi.abs()) * tol * 1.01).max(lo), hi, tol) else { continue };
            let e = coeff(sign) * Expr::sym(j) + coeff(c);
            let v = x.col_iter(j).map(|t| sign * t + c).collect();
            if let Some(e) = p.with(Operand(Side::Under, e, v), |p| forward(p, x, y)) {
                return Some(e);
            }
        }
    }
    None
}
