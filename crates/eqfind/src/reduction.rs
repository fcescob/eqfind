use eqfind_certify::{Endpoint, Poly, enclose, input_box, poly::regular};
use eqfind_core::check::{fvu, predict};
use eqfind_core::{Columns, Expr, Mat, Node, Sym};
use rustc_hash::FxHashSet;

use crate::{constraints, tensor};

pub(crate) fn rational_path(expr: &Expr, max_denominator: usize) -> Vec<Expr> {
    let mut breaks = Vec::new();
    let mut candidates = Vec::new();
    for value in expr.floats() {
        let mut options = Vec::new();
        let mut best = f64::INFINITY;
        for q in 1..=max_denominator {
            let p = (value * q as f64).round();
            if p.abs() > (1u64 << 53) as f64 {
                break;
            }
            let error = (value - p / q as f64).abs() / value.abs().max(1.);
            if error < best {
                breaks.push(error);
                options.push((error, Expr::rat(p as i128, q as i128)));
                best = error;
                if error == 0. {
                    break;
                }
            }
        }
        candidates.push((value.to_bits(), options));
    }
    breaks.sort_unstable_by(f64::total_cmp);
    breaks.dedup();
    let mut result = Vec::new();
    for threshold in breaks {
        let snapped = expr.map_floats(&|v| {
            let (_, options) = candidates.iter().find(|(k, _)| *k == v.to_bits())?;
            options.iter().find(|(e, _)| *e <= threshold).map(|(_, x)| x.clone())
        });
        if !snapped.has_special() && !snapped.is_constant() && result.last() != Some(&snapped) {
            result.push(snapped);
        }
    }
    result
}

type Bounds = [(Sym, Endpoint, Endpoint)];

fn cut(expr: &Expr, bounds: &Bounds) -> Expr {
    let mut out = expr.clone();
    for sum in expr.preorder().into_iter().rev().filter(Expr::is_add) {
        if !out.has(&sum) {
            continue;
        }
        let safe: Vec<_> = sum.args().iter().filter(|t| enclose(t, bounds, 24).is_some()).cloned().collect();
        if !safe.is_empty() && safe.len() < sum.args().len() {
            out = out.subs(&sum, &Expr::sum(safe));
        }
    }
    out
}

fn cancelled(terms: &[Expr], gens: &[Sym]) -> Vec<Expr> {
    let mut groups = Vec::<(Expr, Vec<Poly>)>::new();
    for term in terms {
        if term.has_float() || term.count_ops() > 20 || term.any(&|e| matches!(e.node(),Node::Pow(_,p) if p.as_int().is_none_or(|k|!(-4..=4).contains(&k)))) {
            continue;
        }
        let (p, q) = term.numer_denom();
        if !q.has_symbols() {
            continue;
        }
        let Some(p) = Poly::from_expr(&p, gens) else { continue };
        if let Some((_, ps)) = groups.iter_mut().find(|(d, _)| *d == q) {
            ps.push(p);
        } else {
            groups.push((q, vec![p]));
        }
    }
    let mut out = Vec::new();
    for (q, ps) in groups {
        let Some(d) = Poly::from_expr(&q, gens) else { continue };
        if let Some(kernel) = regular::basis(&ps, &d) {
            out.extend(kernel.into_iter().filter_map(|s| s.quotient.to_expr()));
        }
    }
    out
}

fn design(features: &[Expr], cols: &Columns, rows: usize) -> Option<Mat> {
    let terms = features.iter().map(|t| predict(t, cols)).collect::<Option<Vec<_>>>()?;
    Some(Mat::from_fn(rows, terms.len(), |i, j| terms[j][i]))
}

fn linear(terms: &[Expr], weights: &[f64]) -> Expr {
    Expr::sum(terms.iter().zip(weights).filter(|(_, w)| **w != 0.).map(|(z, w)| Expr::float(*w) * z.clone()))
}

fn factored(expr: &Expr, cols: &Columns, y: &[f64]) -> Option<Expr> {
    let mut axis = None;
    let mut other = vec![Expr::one()];
    for t in expr.add_args() {
        let (_, z) = t.coeff_rest();
        if let Node::Pow(base, p) = z.node()
            && p.as_int() == Some(2)
            && base.is_add()
            && axis.is_none()
        {
            let mut features = Vec::new();
            for v in base.args() {
                let (_, feature) = v.coeff_rest();
                if !features.contains(&feature) {
                    features.push(feature);
                }
            }
            axis = Some(features);
        } else if !z.is_constant() {
            other.push(z);
        }
    }
    let axis = axis?;
    if !(2..=6).contains(&axis.len()) || axis.len() * (axis.len() + 1) / 2 + other.len() > y.len() / 2 {
        return None;
    }
    let z = design(&axis, cols, y.len())?;
    let h = design(&other, cols, y.len())?;
    let sq = tensor::fit_square(&z, &h, y)?;
    Some(linear(&axis, &sq.axis).powi(2) * Expr::float(sq.scale) + linear(&other, &sq.linear))
}

fn rank(expr: &Expr, loss: f64, n: usize) -> f64 {
    let n = n as f64;
    0.5 * (n * loss.max(1e-24).ln() + expr.floats().len() as f64 * n.ln()) + expr.count_ops() as f64 * std::f64::consts::LN_2
}

fn domain_failure(e: &Expr, ranges: &[(f64, f64)]) -> bool {
    if ranges.iter().any(|(l, h)| !(h - l).is_finite()) {
        return false;
    }
    let mut rng = eqfind_npyrand::Generator::new(7823);
    for _ in 0..32 {
        let x = Mat::from_cols(&ranges.iter().map(|&(l, h)| rng.uniform_vec(l, h, 128)).collect::<Vec<_>>());
        let values = eqfind_core::values(e, &x);
        for (row, v) in x.row_iter().zip(values) {
            if !v.is_finite() {
                let near: Vec<_> = row.iter().zip(ranges).map(|(&t, &(l, h))| t + (0.5 * l + 0.5 * h - t) * 1e-6).collect();
                if !e.eval_at(&near).is_finite() {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn repair(expr: &Expr, x: &Mat, y: &[f64]) -> Option<Expr> {
    let ops = expr.count_ops();
    if ops == 0 || ops > 128 || !expr.has_float() || expr.has_special() {
        return None;
    }
    let cols = Columns::new(x);
    let loss = fvu(&predict(expr, &cols)?, y)?;
    if loss <= 1e-22 || !loss.is_finite() {
        return None;
    }
    let ranges = crate::robust::stress(x);
    let bounds = input_box(&ranges);
    let bounded = enclose(expr, &bounds, 24).is_some();
    if loss <= eqfind_core::check::RECOVERED {
        if bounded {
            return None;
        }
        let safe = cut(expr, &bounds);
        if safe.count_ops() >= ops || enclose(&safe, &bounds, 24).is_none() {
            return None;
        }
        let pred = predict(&safe, &cols)?;
        let limit = 1e-4 * eqfind_core::linalg::std(y);
        return (fvu(&pred, y)? <= 1e-10 && pred.iter().zip(y).all(|(p, t)| (p - t).abs() <= limit) && domain_failure(expr, &ranges)).then_some(safe);
    }
    let baseline = rank(expr, loss, y.len());
    let (score, law) = ranked(expr, x, y, &cols, &bounds, !bounded)
        .into_iter()
        .take_while(|(score, _)| *score < baseline.max(0.))
        .find(|(_, e)| (!bounded || !e.has_float()) && e.count_ops() < ops && enclose(e, &bounds, 24).is_some())?;
    (score < baseline || !bounded && domain_failure(expr, &ranges)).then_some(law)
}

pub(crate) fn candidates(expr: &Expr, x: &Mat, y: &[f64], ranges: &[(f64, f64)]) -> Vec<Expr> {
    if x.rows() != y.len()
        || y.is_empty()
        || x.cols() != ranges.len()
        || expr.count_ops() > 128
        || expr.inputs_used().iter().any(|&i| i >= x.cols())
        || ranges.iter().any(|(l, h)| !l.is_finite() || !h.is_finite() || l > h)
    {
        return Vec::new();
    }
    let bounds = input_box(ranges);
    let cols = Columns::new(x);
    ranked(expr, x, y, &cols, &bounds, false).into_iter().map(|(_, e)| e).filter(|e| enclose(e, &bounds, 24).is_some()).collect()
}

fn ranked(expr: &Expr, x: &Mat, y: &[f64], cols: &Columns, bounds: &Bounds, alternate: bool) -> Vec<(f64, Expr)> {
    let mut proposals = vec![expr.clone()];
    let clean = cut(expr, bounds);
    if clean != *expr {
        proposals.push(clean.clone());
    }
    if let Some(square) = factored(&clean, cols, y) {
        proposals.push(square);
    }
    let mut terms = clean.add_args().iter().filter(|t| !t.is_constant()).map(|t| t.coeff_rest().1).collect::<Vec<_>>();
    if expr.add_args().len() <= 12 {
        let symbols: Vec<_> = (0..x.cols()).map(|i| Sym(i as u32)).collect();
        terms.extend(cancelled(expr.add_args(), &symbols).into_iter().filter(|t| !t.is_constant()));
    }
    if (1..=10).contains(&terms.len()) && terms.len() < y.len() / 3 {
        terms.push(Expr::one());
        if let Some(z) = design(&terms, cols, y.len())
            && let Some(coef) = constraints::simplify(&z, y, 12)
        {
            proposals.push(linear(&terms, &coef));
        }
    }
    if alternate {
        proposals.extend(crate::robust::experts().filter_map(|propose| propose(x, y)));
    }
    let mut seen = FxHashSet::default();
    let mut scored = Vec::new();
    for raw in proposals {
        let path = rational_path(&raw, 6);
        for candidate in std::iter::once(raw).chain(path) {
            if candidate.has_special() || !seen.insert(candidate.clone()) {
                continue;
            }
            let Some(loss) = predict(&candidate, cols).and_then(|v| fvu(&v, y)) else { continue };
            if !loss.is_finite() || loss >= 1. {
                continue;
            }
            scored.push((rank(&candidate, loss, y.len()), candidate));
        }
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn an_unobserved_pole_must_not_survive_the_box_veto() {
        let x = Mat::from_fn(41, 2, |i, j| 0.4 + ((i * (j * 6 + 1)) % 41) as f64 / 31.);
        let law = parse("(x0+x1)**2 - 3/2").unwrap();
        let contaminated = parse("1.01*(x0+0.98*x1+0.0007/(x0-1.11))**2 - 1.48").unwrap();
        let y = Columns::new(&x).eval(&law);
        let reduced = candidates(&contaminated, &x, &y, &[(0.3, 1.9); 2]);
        assert!(reduced.contains(&law));
        assert!(!reduced.contains(&contaminated));
    }

    #[test]
    fn repair_keeps_real_poles_and_removes_spurious_ones() {
        let x = Mat::from_fn(64, 1, |i, _| (i as f64 + 0.5) / 32.);
        let expr = parse("x0 + 0.001/(x0-1)").unwrap();
        let exact = Columns::new(&x).eval(&expr);
        assert!(repair(&expr, &x, &exact).is_none());
        let noisy = (0..x.rows()).map(|i| x[(i, 0)] + 0.002 * (i as f64).sin()).collect::<Vec<_>>();
        assert_eq!(repair(&expr, &x, &noisy), Some(parse("x0").unwrap()));
        let singular = exact.iter().zip(&noisy).enumerate().map(|(i, (v, z))| v + 0.1 * (z - x[(i, 0)])).collect::<Vec<_>>();
        assert!(repair(&expr, &x, &singular).is_none());
    }

    #[test]
    fn a_tiny_invalid_summand_can_spoil_an_otherwise_accurate_prediction() {
        let x = Mat::from_fn(160, 1, |i, _| (i as f64 + 0.5) / 80. - 1.);
        let truth = parse("x0**2 + x0").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let corrupted = parse("x0**2+x0+0.0000003*log(Abs(x0)-0.005)").unwrap();
        let safe = repair(&corrupted, &x, &y).unwrap();
        assert_eq!(safe.eval_at(&[0.]), 0.);
        assert!(fvu(&Columns::new(&x).eval(&safe), &y).unwrap() < 1e-24);
        let exact = Columns::new(&x).eval(&corrupted);
        assert!(repair(&corrupted, &x, &exact).is_none());
    }

    #[test]
    fn common_denominator_cancellations_remain_available() {
        let terms = ["x0**2/(x0-1)", "1/(x0-1)"].map(|s| parse(s).unwrap());
        assert_eq!(cancelled(&terms, &[Sym(0)]), [parse("-x0-1").unwrap()]);
    }
}

#[cfg(test)]
#[test]
fn an_open_domain_hole_is_not_an_isolated_pole() {
    let ranges = [(0., 2.)];
    let parse = eqfind_core::expr::parse;
    assert!(domain_failure(&parse("sqrt(x0-0.1)").unwrap(), &ranges));
    assert!(!domain_failure(&parse("1/(x0-1)").unwrap(), &ranges));
}
