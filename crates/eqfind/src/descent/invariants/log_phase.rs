use eqfind_core::linalg::{dot, lstsq};
use eqfind_core::{Columns, Expr, Mat};
use std::f64::consts::PI;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn decode(x: &Mat, w: &[f64], sign: i64, terms: [&Expr; 3], coeff: [f64; 3]) -> Option<Expr> {
    let c = Columns::new(x);
    let a = Mat::from_cols(&terms.map(|t| c.eval(t)));
    let mut target = Vec::new();
    let mut rows = Vec::new();
    for (i, (row, &y)) in a.row_iter().zip(w).enumerate() {
        let t = dot(row, &coeff);
        if !(t > 0.) || ((2. * t.ln()).cos() - sign as f64 * y).abs() > 1e-6 {
            return None;
        }
        if y.abs() < 0.97 {
            let h = (sign as f64 * y).acos() / 2.;
            let lift = |a: f64| a + PI * ((t.ln() - a) / PI).round();
            let (l, r) = (lift(h), lift(-h));
            let u = if (l - t.ln()).abs() < (r - t.ln()).abs() { l } else { r };
            rows.push(i);
            target.push(u.exp());
        }
    }
    if rows.len() < 8 {
        return None;
    }
    let fit = lstsq(&a.select_rows(&rows), &target, Some(1e-12)).ok()?;
    if fit.rank < 3 {
        return None;
    }
    for shift in (-4..=4).map(|k| (PI * k as f64).exp()).map(Some).chain([None]) {
        let p = Expr::sum(terms.iter().zip(&fit.x).map(|(&term, &b)| shift.map_or_else(|| Expr::float(b), |s| super::super::rational(b * s)) * term));
        if shift.is_some() && !p.floats().is_empty() {
            continue;
        }
        let law = sign * &(2i64 * &p.log()).cos();
        if c.eval(&law).iter().zip(w).all(|(p, y)| (p - y).abs() < 2e-11) {
            return Some(law);
        }
    }
    None
}

pub(super) fn propose(x: &Mat, w: &[f64]) -> Option<Expr> {
    if x.cols() > 4 || w.iter().any(|a| a.abs() > 1. + 1e-8) {
        return None;
    }
    let axes = Expr::inputs(x.cols());
    let mut terms = vec![Expr::one()];
    for (i, u) in axes.iter().enumerate() {
        terms.extend([u.clone(), u.powi(2), u.powi(3)]);
        for v in &axes[..i] {
            terms.push(u * v);
        }
    }
    let mut rows: Vec<_> = (0..x.rows()).filter(|&i| w[i].abs() < 0.92).collect();
    if rows.len() < 8 {
        return None;
    }
    rows.sort_by(|&i, &j| w[i].abs().total_cmp(&w[j].abs()));
    let probes: Vec<[f64; 6]> = terms.iter().map(|t| std::array::from_fn(|i| t.eval_at(x.row(rows[i])))).collect();
    for sign in [1i64, -1] {
        let angle = |i: usize| (sign as f64 * w[rows[i]]).acos() / 2.;
        let lifts = |i| (-2..=2).flat_map(|k| [-angle(i), angle(i)].map(|a| (a + PI * k as f64).exp())).collect::<Vec<_>>();
        let (second, third) = (lifts(1), lifts(2));
        let mut anchors = Vec::with_capacity(200);
        for a in [angle(0).exp(), (-angle(0)).exp()] {
            for &b in &second {
                for &c in &third {
                    anchors.push([a, b, c]);
                }
            }
        }
        for i in 0..terms.len() {
            for j in 0..i {
                for k in 0..j {
                    let sample = |r: usize| [probes[i][r], probes[j][r], probes[k][r]];
                    let (a, b, c) = (sample(0), sample(1), sample(2));
                    let inverse = [cross(b, c), cross(c, a), cross(a, b)];
                    let det = dot(&a, &inverse[0]);
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let check: [_; 3] = std::array::from_fn(|i| inverse.map(|u| dot(&u, &sample(3 + i)) / det));
                    for anchor in &anchors {
                        if !(0..3).all(|p| {
                            let t = dot(&check[p], anchor);
                            t > 0. && ((2. * t.ln()).cos() - sign as f64 * w[rows[3 + p]]).abs() < 1e-7
                        }) {
                            continue;
                        }
                        let c = std::array::from_fn(|r| (0..3).map(|q| inverse[q][r] * anchor[q]).sum::<f64>() / det);
                        if let Some(law) = decode(x, w, sign, [&terms[i], &terms[j], &terms[k]], c) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn folds_are_unwrapped_only_at_the_anchors() {
        let draw = |seed| Mat::from_vec(128, 3, Generator::new(seed).uniform_vec(0.13, 7., 384));
        let truth = parse("-cos(2*log(1.857*x2**3+0.38*x0*x1+2.01*x0))").unwrap();
        let x = draw(318);
        let mut y = Columns::new(&x).eval(&truth);
        let got = propose(&x, &y).unwrap();
        let fresh = Columns::new(&draw(87));
        assert!(fresh.eval(&got).iter().zip(fresh.eval(&truth)).all(|(a, b)| (a - b).abs() < 1e-10));
        y[123] += 0.003;
        assert!(propose(&x, &y).is_none());
    }
}
