use std::f64::consts::PI;

use eqfind_core::expr::limit_denominator;
use eqfind_core::{Expr, Num};

fn snapped(x: f64) -> Option<Expr> {
    for (unit, symbol) in [(1., Expr::one()), (PI, Expr::pi())] {
        let q = limit_denominator(x / unit, 96)?;
        if (x - q.to_f64() * unit).abs() < 5e-9 * if x.abs() > 1. { x.abs() } else { 1. } {
            return Some(Expr::num(Num::Rat(q)) * symbol);
        }
    }
    None
}

fn number(x: f64) -> Expr {
    snapped(x).unwrap_or_else(|| Expr::float(x))
}

fn combination(values: &[f64], symbols: &[Expr]) -> Expr {
    Expr::sum(values.iter().zip(symbols).filter(|(b, _)| b.abs() > 1e-9).map(|(&b, t)| number(b) * t))
}

fn floats(values: &[f64]) -> usize {
    values.iter().filter(|&&t| snapped(t).is_none()).count()
}

pub(crate) fn render(names: &[Expr], base: &[Expr], amp: &[Expr], weights: &[Vec<f64>], coef: &[f64]) -> Expr {
    let k = amp.len();
    let mut terms = vec![combination(&coef[..base.len()], base)];
    for (column, pair) in weights.iter().zip(coef[base.len()..].chunks_exact(2 * k)) {
        let phase = combination(column, names);
        let (cosines, sines) = pair.split_at(k);
        let mut score = floats(pair);
        let mut shift = Expr::zero();
        let mut amplitudes = pair.to_vec();
        if score > 0 {
            for (&a, &b) in cosines.iter().zip(sines) {
                if a.hypot(b) < 1e-9 {
                    continue;
                }
                for (h, g) in [(a, b), (-b, a)] {
                    let mut angle = h.atan2(g);
                    angle -= PI * (angle / PI).round_ties_even();
                    let Some(offset) = snapped(angle) else { continue };
                    if offset.is_zero() {
                        continue;
                    }
                    let (u, v) = (angle.cos(), angle.sin());
                    let moved: Vec<f64> =
                        (cosines.iter().zip(sines).map(|(&p, &q)| u * p - v * q)).chain(cosines.iter().zip(sines).map(|(&p, &q)| v * p + u * q)).collect();
                    let cost = floats(&moved);
                    if cost < score {
                        (shift, amplitudes, score) = (offset, moved, cost);
                    }
                }
            }
        }
        let angle = &phase + &shift;
        terms.push(combination(&amplitudes[..k], amp) * angle.cos() + combination(&amplitudes[k..], amp) * angle.sin());
    }
    Expr::sum(terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn numbers_snap_to_rationals_and_pi_multiples() {
        assert_eq!(number(0.75), parse("3/4").unwrap());
        assert_eq!(number(-PI / 3.), parse("-pi/3").unwrap());
        assert_eq!(number(1.5 + 1e-9), parse("3/2").unwrap());
        assert!(number(0.123456).is_float());
        assert!(number(1. / 97.).is_float());
        assert_eq!(number(0.), Expr::zero());
    }

    #[test]
    fn a_common_shift_replaces_float_quadratures() {
        let x = Expr::inputs(1);
        let (c, s) = ((PI / 3.).cos(), (PI / 3.).sin());
        let formula = render(&x, &[Expr::one()], &[Expr::one()], &[vec![1.]], &[-1., 2. * c, -2. * s]);
        assert!(!formula.has_float(), "{formula}");
        for point in [-2., 0.3, 1.7] {
            assert!((formula.eval_at(&[point]) - (2. * (point + PI / 3.).cos() - 1.)).abs() < 1e-14);
        }
        let plain = render(&x, &[Expr::one()], &[Expr::one()], &[vec![2.]], &[0., 0.5, 0.25]);
        assert_eq!(plain, parse("cos(2*x0)/2 + sin(2*x0)/4").unwrap());
    }
}
