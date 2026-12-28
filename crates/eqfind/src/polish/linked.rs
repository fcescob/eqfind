//! A change of basis can turn one scale into several independently fitted
//! constants. Test a low-degree Laurent expansion of that scale *jointly*.
//! Near an additive pole, for instance, an error in the denominator can be
//! compensated by errors in every coefficient of a smooth background.
use super::{Columns, Expr, Mat, prune};
use eqfind_core::constants::constant;

fn short(v: f64) -> Option<f64> {
    if !(1e-8..1e8).contains(&v) {
        return None;
    }
    let mut unit = 1.;
    for _ in 0..=10 {
        let c = (v * unit).round() / unit;
        if (c - v).abs() <= f64::EPSILON.sqrt() * v {
            return Some(c);
        }
        unit *= 10.;
    }
    None
}

fn linked(c: f64, powers: &[f64]) -> Option<f64> {
    let tol = f64::EPSILON.sqrt() * c.abs();
    for (j, &a) in powers.iter().enumerate() {
        for &b in &powers[..=j] {
            for v in [a + b, a - b] {
                if (v.abs() - c.abs()).abs() <= tol {
                    return Some(v.copysign(c));
                }
            }
        }
    }
    None
}

// Rank on the fitting rows only. A single cancellation or large observation
// cannot dominate this bounded per-reading roundoff loss. The caller still
// checks the complete table, including sign, domain and high-precision replay.
pub(crate) fn reduce(expr: &Expr, x: &Mat, y: &[f64]) -> Option<Expr> {
    if !expr.has_float() || expr.count_ops() > 96 {
        return None;
    }
    let c = expr.floats();
    if c.len() > 20 {
        return None;
    }
    let cols = std::cell::OnceCell::new();
    let loss = |e: &Expr| {
        let mut sum = 0.;
        for (p, t) in cols.get_or_init(|| Columns::new(x)).eval(e).iter().zip(y) {
            let err = (p - t).abs();
            if !err.is_finite() {
                return f64::INFINITY;
            }
            sum += err / (err + (f64::EPSILON * t.abs()).max(f64::from_bits(1)));
        }
        sum
    };
    let mut best = None;
    let mut bound = None;
    let mut offer = |e: Expr| {
        if e == *expr || e.is_constant() || e.has_special() {
            return;
        }
        let previous = bound.get_or_insert_with(|| loss(expr));
        let err = loss(&e);
        if err < *previous {
            *previous = err;
            best = Some(e);
        }
    };
    if c.iter().any(|a| a.abs() < f64::EPSILON.sqrt()) {
        let clean = prune(expr, x, y);
        if let Some(e) = crate::snapped(&clean) {
            offer(e);
        }
        offer(clean);
    }
    let mut tried = Vec::new();
    for &a in &c {
        for g in [a.abs(), a.abs().recip()].into_iter().filter_map(short) {
            if tried.contains(&g) {
                continue;
            }
            tried.push(g);
            let powers = [0., 1., g, g.recip(), g * g, (g * g).recip()];
            if c.iter().all(|&v| linked(v, &powers).is_some()) {
                offer(expr.map_floats(&|v| linked(v, &powers).map(constant)));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn extrapolate_a_linked_gain_without_losing_a_resolved_offset() {
        let x = Mat::from_fn(160, 1, |i, _| 4. + i as f64 / 80.);
        let exact = parse("2.71*x0 + 1/2.71 + 7.3441/(x0-2.71)").unwrap();
        let y = Columns::new(&x).eval(&exact);
        let noisy = parse("2.70999999996*x0 + 0.369003690041 + 7.344100001/(x0-2.7099999999)").unwrap();
        let found = reduce(&noisy, &x, &y).unwrap();
        let near = [2.710001];
        assert!((found.eval_at(&near) / exact.eval_at(&near) - 1.).abs() < 1e-11, "{found}");
        let tiny = parse("x0 + 1e-12*log(x0)").unwrap();
        assert!(reduce(&tiny, &x, &Columns::new(&x).eval(&tiny)).is_none());
    }
}
