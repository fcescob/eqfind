use eqfind_core::iter::combinations;
use eqfind_core::linalg::{all_finite, dot, max_abs, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_repair::numeric::{cos, sin};

use crate::join::{join, number};
use crate::student::Reader;
use crate::support::{round_cents, round_scale};
use crate::value;

pub(crate) struct Prefix {
    pub(crate) base: Expr,
    pub(crate) total: Vec<f64>,
}

pub(crate) fn prefixes(student: &Expr, reader: &Reader, columns: &Columns, unit: f64) -> Vec<Prefix> {
    if !student.is_add() {
        return Vec::new();
    }
    let rows = columns.rows();
    let mut pieces: Vec<(f64, f64, Expr, Option<Vec<f64>>)> = Vec::new();
    for t in student.args() {
        let (c, u) = t.coeff_rest();
        let c = if c.is_float() { reader.float(c.to_f64()) } else { c.to_f64() };
        if !u.has_symbols() {
            if t.is_num() {
                pieces.push((c.abs() / unit, c, Expr::one(), None));
            }
            continue;
        }
        if let Some(v) = value(&u, columns) {
            let w = c.abs() * std(&v) / unit;
            pieces.push((w, c, u, Some(v)));
        }
    }
    pieces.sort_by(|a, b| (-a.0).total_cmp(&-b.0));
    let mut out = Vec::new();
    let (mut total, mut base) = (vec![0.; rows], Expr::zero());
    for (w, c, u, v) in pieces.into_iter().take(6) {
        if w < 0.012 {
            break;
        }
        let mut rounded = c.round_ties_even();
        if rounded == 0. || (c - rounded).abs() > 0.09 {
            if c.abs() < 0.02 || c.abs() > 20. {
                continue;
            }
            rounded = round_cents(c);
        }
        match &v {
            Some(v) => total.iter_mut().zip(v).for_each(|(t, v)| *t += rounded * v),
            None => total.iter_mut().for_each(|t| *t += rounded * 1.),
        }
        base = &base + number(rounded) * &u;
        out.push(Prefix { base: reader.order(&base), total: total.clone() });
    }
    out
}

pub(crate) fn carriers(x: &Mat, symbols: &[Expr], sink: &mut dyn FnMut(Expr, Vec<f64>)) {
    let rows = x.rows();
    sink(Expr::one(), vec![1.; rows]);
    let columns = x.columns();
    for (t, v) in symbols.iter().zip(&columns) {
        sink(t.clone(), v.clone());
        sink(Expr::one() / t, v.iter().map(|v| 1. / v).collect());
        sink(t * t, v.iter().map(|v| v * v).collect());
        sink(t.sin(), v.iter().map(|&v| sin(v)).collect());
        sink(t.cos(), v.iter().map(|&v| cos(v)).collect());
        if v.iter().all(|&v| v > 0.) {
            sink(t.sqrt(), v.iter().map(|v| v.sqrt()).collect());
            sink(Expr::one() / t.sqrt(), v.iter().map(|v| 1. / v.sqrt()).collect());
        }
    }
    for pair in combinations(symbols.len(), 2) {
        let (i, j) = (pair[0], pair[1]);
        let (u, v) = (&columns[i], &columns[j]);
        sink(&symbols[i] * &symbols[j], u.iter().zip(v).map(|(u, v)| u * v).collect());
        sink(&symbols[i] / &symbols[j], u.iter().zip(v).map(|(u, v)| u / v).collect());
        sink(&symbols[j] / &symbols[i], u.iter().zip(v).map(|(u, v)| v / u).collect());
    }
}

struct Reading {
    score: f64,
    offset: Expr,
    amplitude: Expr,
    wave: Vec<f64>,
    power: i64,
}

pub(crate) fn wave(x: &Mat, y: &[f64], symbols: &[Expr], prefixes: &[Prefix], sink: &mut dyn FnMut(Expr) -> bool) -> bool {
    let n = x.rows();
    let mut carried: Vec<(Expr, Vec<f64>)> = Vec::new();
    carriers(x, symbols, &mut |f, v| {
        if all_finite(&v) && v.iter().all(|&v| v != 0.) {
            carried.push((f, v));
        }
    });
    let axes = x.columns();
    let lengths: Vec<f64> = axes.iter().map(|axis| axis.iter().fold(0., |total, v| total + v * v).sqrt().max(1e-100)).collect();
    let grid: Vec<f64> = {
        let step = 1. / (n - 1) as f64;
        let mut grid: Vec<f64> = (0..n).map(|i| i as f64 * step + 0.).collect();
        grid[n - 1] = 1.;
        grid
    };
    let zeros = vec![0.; n];
    let mut best: Option<Reading> = None;
    let (mut cuts, mut residual, mut angle) = (vec![0.; carried.len() * n], vec![0.; n], vec![0.; n]);
    let (mut index, mut weight) = (vec![0; carried.len()], vec![0.; carried.len()]);
    let bypasses = std::iter::once((Expr::zero(), &zeros)).chain(prefixes.iter().map(|p| (p.base.clone(), &p.total)));
    for (b, v) in bypasses {
        for (i, ((_, a), cut)) in carried.iter().zip(cuts.chunks_exact_mut(n)).enumerate() {
            cut.iter_mut().zip(y.iter().zip(v).zip(a)).for_each(|(c, ((y, v), a))| *c = (y - v) / a);
            let (mut steepest, mut slope) = (f64::NEG_INFINITY, 0.);
            for (j, axis) in axes.iter().enumerate() {
                let corr = dot(cut, axis) / lengths[j];
                if corr.abs() > steepest || corr.is_nan() {
                    (index[i], steepest, slope) = (j, corr.abs(), corr);
                    if corr.is_nan() {
                        break;
                    }
                }
            }
            weight[i] = (slope / lengths[index[i]]).round_ties_even();
        }
        for shifted in [false, true] {
            for (i, ((f, _), cut)) in carried.iter().zip(cuts.chunks_exact(n)).enumerate() {
                let (index, weight) = (index[i], weight[i]);
                if shifted {
                    residual.iter_mut().zip(cut.iter().zip(&axes[index])).for_each(|(r, (c, u))| *r = c - weight * u);
                } else {
                    residual.copy_from_slice(cut);
                }
                let peak = max_abs(&residual);
                let mut gain = round_scale(peak, 100.);
                if peak > 0.989 && peak <= 1. + 1e-8 {
                    gain = 1.;
                }
                if !((0.05..=20.).contains(&gain) && 0.989 * gain < peak && peak <= gain * (1. + 1e-8)) {
                    continue;
                }
                let z = &mut residual;
                z.iter_mut().for_each(|z| *z /= gain);
                let (low, high) = z.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| (low.min(v), high.max(v)));
                let (power, sign) = if low < -0.98 && high > 0.98 {
                    (1, 1.)
                } else if (-1e-8..0.01).contains(&low) {
                    (2, 1.)
                } else if high <= 1e-8 && high > -0.01 {
                    (2, -1.)
                } else {
                    continue;
                };
                if shifted && (weight == 0. || weight.abs() > 50.) {
                    continue;
                }
                if power == 2 {
                    z.iter_mut().for_each(|z| *z = (sign * *z).max(0.).sqrt());
                }
                angle.iter_mut().zip(z.iter()).for_each(|(a, q)| *a = q.abs().clamp(0., 1.).acos());
                angle.sort_by(f64::total_cmp);
                let score = angle.iter().zip(&grid).map(|(a, g)| (a * (2. / std::f64::consts::PI) - g).abs()).fold(0., f64::max);
                if score > 0.2 || best.as_ref().is_some_and(|best| best.score <= score) {
                    continue;
                }
                let offset = if shifted { &b + Expr::int(weight as i128) * f * &symbols[index] } else { b.clone() };
                best = Some(Reading { score, offset, amplitude: Expr::int(sign as i128) * number(gain) * f, wave: z.clone(), power });
            }
        }
    }
    let Some(Reading { offset, amplitude, wave, power, .. }) = best else {
        return false;
    };
    let Some(phase) = join(x, symbols, &wave, true) else {
        return false;
    };
    for oscillation in [phase.sin(), phase.cos()] {
        let term = &amplitude * oscillation.powi(power);
        if sink(&offset + &term) || (power == 1 && sink(&offset - &term)) {
            return true;
        }
    }
    false
}
