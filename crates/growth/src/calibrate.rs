use std::f64::consts::{FRAC_PI_2, FRAC_PI_8};
use std::rc::Rc;

use eqfind_core::linalg::{argmax, median};
use eqfind_core::{Expr, Mat};
use eqfind_leaf::sort::argsort;

use crate::goal::Goal;
use crate::space::{Space, max_nan, min_nan};
use crate::support::short;
use crate::{Failure, kernel};

const STRIDE: usize = 64;

pub(crate) fn signature(t: &[f64]) -> Option<Vec<i64>> {
    let v = &t[..t.len().min(24)];
    let magnitude: Vec<f64> = v.iter().map(|a| a.abs()).collect();
    let pivot = *v.get(argmax(&magnitude))?;
    if pivot == 0. {
        return None;
    }
    let scale = 1e9 / pivot;
    Some(v.iter().map(|a| (a * scale).round_ties_even() as i64).collect())
}

struct Wave<'a> {
    goal: &'a Goal,
    power: i64,
    sign: i64,
    fold: Vec<f64>,
}

fn periodic<'a>(goals: impl Iterator<Item = &'a Goal>) -> Option<Wave<'a>> {
    let mut best: Option<(f64, Wave<'a>)> = None;
    for g in goals {
        let t = &g.t;
        let (mut lowest, mut highest, mut peak) = (f64::INFINITY, f64::NEG_INFINITY, 0f64);
        for &v in t {
            lowest = min_nan(lowest, v);
            highest = max_nan(highest, v);
            peak = max_nan(peak, v.abs());
        }
        if !(0.98..=1. + 1e-9).contains(&peak) {
            continue;
        }
        let (power, sign) = if lowest <= -0.97 && highest >= 0.97 {
            (1, 1)
        } else if (-1e-9..=0.01).contains(&lowest) {
            (2, 1)
        } else if (-0.01..=1e-9).contains(&highest) {
            (2, -1)
        } else {
            continue;
        };
        let fold: Vec<f64> = t
            .iter()
            .map(|&v| {
                let q = if power == 1 { v } else { max_nan(sign as f64 * v, 0.).sqrt() };
                let angle = min_nan(max_nan(q.abs(), 0.), 1.).acos();
                min_nan(angle, FRAC_PI_2 - angle)
            })
            .collect();
        let quality = median(&fold);
        if quality < 0.03 {
            continue;
        }
        let score = (quality - FRAC_PI_8).abs() + 0.002 * g.cost;
        if best.as_ref().is_none_or(|(least, _)| score < *least) {
            best = Some((score, Wave { goal: g, power, sign, fold }));
        }
    }
    best.map(|(_, wave)| wave)
}

fn decode(code: &[i32], leaves: &[Expr]) -> Result<Expr, Failure> {
    const GRAMMAR: &str = "the kernel emits postfix programs of its own operations";
    let mut stack: Vec<Expr> = Vec::new();
    let mut words = code.iter().copied();
    while let Some(op) = words.next() {
        if op == 0 {
            let leaf = words.next().expect(GRAMMAR);
            stack.push(leaves[leaf as usize].clone());
            continue;
        }
        let top = stack.pop().expect(GRAMMAR);
        let value = match op {
            -1 => -top,
            1 => {
                let low = words.next().expect(GRAMMAR) as u32;
                let high = words.next().expect(GRAMMAR) as u32;
                top * short(f64::from_bits(u64::from(high) << 32 | u64::from(low)))?
            }
            2..=5 => {
                let left = stack.pop().expect(GRAMMAR);
                match op {
                    2 => left + top,
                    3 => left * top,
                    4 => left / top,
                    _ => top / left,
                }
            }
            6 => &top * &top,
            7 => top.powi(3),
            8 => top.abs().sqrt(),
            9 => top.abs().log(),
            10 => top.exp(),
            11 => top.sin(),
            12 => top.cos(),
            13 => top.tanh(),
            _ => unreachable!("{GRAMMAR}"),
        };
        stack.push(value);
    }
    Ok(stack.swap_remove(0))
}

pub(crate) fn calibrate(
    x: &Mat,
    symbols: &[Expr],
    space: &Space,
    goals: &[Rc<Goal>],
    sections: &[Rc<Goal>],
    sink: &mut dyn FnMut(Expr) -> bool,
) -> Result<(), Failure> {
    let (n, d) = x.shape();
    let wave = periodic(goals.iter().chain(sections).map(Rc::as_ref));
    let mut peaks = vec![0f64; d];
    for row in x.row_iter() {
        for (peak, v) in peaks.iter_mut().zip(row) {
            *peak = peak.max(v.abs());
        }
    }
    let mut merit: Vec<f64> = x
        .row_iter()
        .map(|row| {
            let square = row.iter().zip(&peaks).map(|(v, peak)| (v / peak) * (v / peak)).reduce(|a, b| a + b).unwrap_or(0.);
            square.sqrt() + if row.contains(&0.) { 10. } else { 0. }
        })
        .collect();
    let oriented: Vec<&Rc<Goal>> = goals.iter().filter(|g| g.reliable.is_some() && g.cost <= 2.).collect();
    let mut penalize = |doubtful: &mut dyn Iterator<Item = bool>, penalty: f64| {
        for (m, doubt) in merit.iter_mut().zip(doubtful) {
            if doubt {
                *m += penalty;
            }
        }
    };
    if let Some(reliable) = oriented.first().and_then(|g| g.reliable.as_deref()) {
        penalize(&mut reliable.iter().map(|sure| !sure), 5.);
    }
    if let Some(wave) = &wave {
        penalize(&mut wave.fold.iter().map(|&distance| distance < 0.05), 10.);
        if let Some(reliable) = wave.goal.reliable.as_deref() {
            penalize(&mut reliable.iter().map(|sure| !sure), 20.);
        }
    }
    let rows: Vec<usize> = argsort(&merit).into_iter().take(kernel::N).map(|row| row as usize).collect();
    debug_assert_eq!(rows.len(), kernel::N, "{n} rows");
    let mut probes = vec![1.; kernel::N];
    for j in 0..d {
        probes.extend(rows.iter().map(|&row| x[(row, j)]));
    }
    let mut selected: Vec<&Goal> = Vec::new();
    let mut seen: Vec<Vec<i64>> = Vec::new();
    let candidates = oriented.iter().copied().chain(goals.iter().take(24)).chain(sections.iter().take(48)).chain(goals.iter().skip(24));
    for g in candidates {
        let Some(key) = signature(&g.t) else {
            continue;
        };
        if seen.contains(&key) || !rows.iter().all(|&row| g.t[row] != 0.) {
            continue;
        }
        seen.push(key);
        selected.push(g);
        if selected.len() >= 128 {
            break;
        }
    }
    if selected.is_empty() {
        return Ok(());
    }
    let mut labels: Vec<f64> = Vec::with_capacity((selected.len() + 1) * kernel::N);
    if let Some(wave) = &wave {
        labels.extend(rows.iter().map(|&row| wave.fold[row]));
    }
    for g in &selected {
        labels.extend(rows.iter().map(|&row| g.t[row]));
    }
    let waves = usize::from(wave.is_some());
    let count = selected.len() + waves;
    let words = kernel::calibrate(&probes, &labels, d + 1, count, 3, waves, STRIDE);
    let mut leaves = vec![Expr::one()];
    leaves.extend_from_slice(symbols);
    for i in (0..count).filter(|i| words[i * STRIDE] != 0) {
        let row = &words[i * STRIDE..(i + 1) * STRIDE];
        let candidate = decode(&row[1..1 + row[0] as usize], &leaves)?;
        match &wave {
            Some(wave) if i == 0 => {
                let quadratures: [fn(&Expr) -> Expr; 2] = [Expr::sin, Expr::cos];
                for f in quadratures {
                    let v = wave.sign * f(&candidate).powi(wave.power);
                    if sink(wave.goal.lift.apply(v.clone(), space, symbols)?) {
                        return Ok(());
                    }
                    if wave.power == 1 && sink(wave.goal.lift.apply(-v, space, symbols)?) {
                        return Ok(());
                    }
                }
            }
            _ => {
                if sink(selected[i - waves].lift.apply(candidate, space, symbols)?) {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signatures_ignore_scale_and_sign() {
        let t: Vec<f64> = (0..40).map(|k| 0.3 + (k as f64 * 0.7).sin()).collect();
        let scaled: Vec<f64> = t.iter().map(|v| -3.5 * v).collect();
        let shifted: Vec<f64> = t.iter().map(|v| v + 1.).collect();
        assert_eq!(signature(&t), signature(&scaled));
        assert_ne!(signature(&t), signature(&shifted));
        assert_eq!(signature(&t).unwrap().len(), 24);
        assert_eq!(signature(&[0.; 32]), None);
        assert_eq!(signature(&[-2., 1., 2.]).unwrap(), [1_000_000_000, -500_000_000, -1_000_000_000]);
    }

    #[test]
    fn programs_decode_to_formulas() {
        let leaves = [Expr::one(), Expr::sym(0), Expr::sym(1)];
        let gain = 0.37f64.to_bits();
        let code = [0, 1, 1, gain as i32, (gain >> 32) as i32, 0, 2, 2, 11, -1];
        let expected = -(Expr::rat(37, 100) * Expr::sym(0) + Expr::sym(1)).sin();
        assert_eq!(decode(&code, &leaves).unwrap(), expected);
        let code = [0, 2, -1, 10, 0, 0, 5];
        assert_eq!(decode(&code, &leaves).unwrap(), (-Expr::sym(1)).exp().recip());
    }
}
