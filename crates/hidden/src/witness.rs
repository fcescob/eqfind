use eqfind_core::constants::coefficient;
use eqfind_core::linalg::{all_finite, allclose, max_abs, std};
use eqfind_core::{Columns, Expr};

use crate::bank::{Bank, Gate};
use crate::search::{Candidate, Pair};

fn number(v: f64, order: usize) -> Expr {
    let mut simple = coefficient(v);
    if order == 3 && simple.is_none() && 0. < v.abs() && v.abs() < 10. {
        let cube = coefficient(v.abs().powf(3.));
        if let Some(cube) = cube.filter(|c| c.as_rat().is_some()) {
            let root = cube.powr(1, 3);
            simple = Some(if v < 0. { -root } else { root });
        }
    }
    simple.unwrap_or_else(|| Expr::float(v))
}

fn coefficients(bank: &Bank, pair: &Pair, unit: f64, order: usize) -> Vec<(usize, Expr)> {
    pair.0.iter().zip(&pair.1).filter(|(_, c)| **c != 0.).map(|(&i, &c)| (i, number(c * unit / bank.scales[i], order))).collect()
}

fn expression(bank: &Bank, pair: &Pair, order: usize) -> Expr {
    Expr::sum(coefficients(bank, pair, 1., order).into_iter().map(|(i, c)| c * bank.term(i)))
}

fn split(bank: &Bank, pair: &Pair, unit: f64, order: usize) -> Vec<(Expr, Expr)> {
    let mut terms: Vec<(Option<Gate>, Expr)> = Vec::new();
    for (i, c) in coefficients(bank, pair, unit, order) {
        let key = bank.keys[i];
        let term = c * bank.monomial(key.word);
        match terms.iter_mut().find(|(gate, _)| *gate == key.gate) {
            Some((_, sum)) => *sum = &*sum + term,
            None => terms.push((key.gate, Expr::zero() + term)),
        }
    }
    terms.into_iter().map(|(gate, b)| (bank.gate(gate), b)).collect()
}

pub(crate) fn verify(bank: &Bank, table: &Columns, y: &[f64], scale: f64, candidate: &Candidate<'_>, decoded: &Pair) -> Option<Expr> {
    let (order, recovered, coupled) = (candidate.order, &candidate.recovered, candidate.coupled);
    let numerator = if recovered.numerator.0.is_empty() { Expr::one() } else { expression(bank, &recovered.numerator, order) };
    let denominator = expression(bank, &recovered.denominator, order);
    let bypass = split(bank, &recovered.bypass, scale, order);
    let center_gain = if coupled { denominator.recip() } else { Expr::one() };
    let center = &center_gain * Expr::sum(bypass.iter().map(|(g, b)| g * b));
    let ratio = numerator / denominator;
    let gain = match order {
        2 => ratio.sqrt(),
        3 => ratio.sign() * ratio.abs().powr(1, 3),
        _ => ratio,
    };
    if gain.is_constant() {
        return None;
    }
    let parts = split(bank, decoded, scale, order);
    let signal = Expr::sum(parts.iter().map(|(g, b)| g * b));
    let expr = &center + &gain * &signal;
    if expr.is_constant() || expr.has_special() {
        return None;
    }

    let prediction = table.eval(&expr);
    if !all_finite(&prediction) {
        return None;
    }
    let unit = max_abs(y);
    let scaled: Vec<f64> = y.iter().map(|v| v / unit).collect();
    let spread = std(&scaled);
    let replayed = prediction.iter().zip(y).zip(&scaled).all(|((p, v), s)| {
        let least = if s.is_nan() || spread.is_nan() { f64::NAN } else { s.abs().min(spread) };
        let wrong_sign = p.is_sign_negative() != v.is_sign_negative() && *v != 0.;
        let off = (p / unit - s).abs() > 2e-8 * least + 2e-11 * spread;
        !(off || wrong_sign)
    });
    if !replayed {
        return None;
    }
    let (offset, multiplier) = (table.eval(&center), table.eval(&gain));
    let transmission: Vec<f64> = y.iter().zip(&offset).zip(&multiplier).map(|((v, o), m)| (v - o) / m).collect();
    if !allclose(&transmission, &table.eval(&signal), 2e-8, 2e-11 * std(&transmission)) {
        return None;
    }

    let branches_finite = |pairs: &[(Expr, Expr)], factor: &Expr| -> bool {
        pairs.iter().all(|(gate, b)| {
            let latent = b * factor;
            all_finite(&table.eval(gate)) && all_finite(&table.eval(&latent)) && all_finite(&table.eval(&(gate * &latent)))
        })
    };
    if !(all_finite(&offset)
        && all_finite(&multiplier)
        && all_finite(&transmission)
        && branches_finite(&parts, &gain)
        && branches_finite(&bypass, &center_gain))
    {
        return None;
    }
    Some(expr)
}
