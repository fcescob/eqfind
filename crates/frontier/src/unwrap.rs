use std::f64::consts::PI;

use eqfind_core::linalg::{all_finite, argmax, argmin, dot, lstsq, max_abs, mean, median, pairwise_sum, ptp, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_pursuit::{Library, terms};

use crate::Error;
use crate::demand::simple_coefficients;
use crate::support::{amax, amin, comb, maximum, norm, round_places, sign};

type Sink<'a> = dyn FnMut(Expr) -> bool + 'a;

type Envelopes<'a> = dyn FnMut(&Expr, &[f64]) -> Result<bool, Error> + 'a;

fn powers(x: &Mat, degree: usize) -> (Vec<Vec<usize>>, Vec<Vec<f64>>) {
    let (n, d) = x.shape();
    let mut words: Vec<Vec<usize>> = vec![Vec::new()];
    let mut bank: Vec<Vec<f64>> = vec![vec![1.; n]];
    let mut begin = 0;
    for _ in 0..degree {
        let end = words.len();
        for i in begin..end {
            for j in words[i].last().copied().unwrap_or(0)..d {
                let mut word = words[i].clone();
                word.push(j);
                let column: Vec<f64> = bank[i].iter().zip(x.col_iter(j)).map(|(b, v)| b * v).collect();
                words.push(word);
                bank.push(column);
            }
        }
        begin = end;
    }
    (words, bank)
}

fn polynomial<'a>(symbols: &[Expr], words: impl Iterator<Item = &'a Vec<usize>>, coef: &[f64]) -> Expr {
    Expr::sum(words.zip(coef).filter(|(_, c)| **c != 0.).map(|(word, c)| Expr::float(*c) * Expr::product(word.iter().map(|&j| symbols[j].clone()))))
}

fn column_norm(column: impl Iterator<Item = f64>, scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(column.map(|v| v * v));
    pairwise_sum(scratch).sqrt()
}

fn reweight(desired: &[f64], predicted: &[f64], power: f64, weights: &mut [f64], r: &mut Vec<f64>) {
    r.clear();
    r.extend(desired.iter().zip(predicted).map(|(a, b)| (a - b).abs()));
    let floor = median(r);
    for (w, r) in weights.iter_mut().zip(r.iter()) {
        *w = maximum(maximum(floor, *r), 1e-12).powf(power);
    }
}

fn log_wave(x: &Mat, z: &[f64], symbols: &[Expr], sink: &mut Sink) -> Result<bool, Error> {
    let (n, d) = x.shape();
    let t: Vec<f64> = z.iter().map(|v| 1. - 2. * v).collect();
    let center = mean(&t);
    let centred: Vec<f64> = t.iter().map(|v| v - center).collect();
    let size = norm(&centred);
    let root = (n as f64).sqrt();
    if size < 0.15 * root || x.as_slice().contains(&0.) {
        return Ok(false);
    }
    if d == 0 {
        return Err(Error::NoInputs);
    }
    let logs: Vec<Vec<f64>> = (0..d).map(|j| x.col_iter(j).map(|v| v.abs().ln()).collect()).collect();
    let mut magnitudes = Vec::with_capacity(5 * d);
    let mut phases = Vec::with_capacity(5 * d);
    for column in &logs {
        for frequency in 1..=5 {
            let (mut re, mut im) = (0., 0.);
            for (l, c) in column.iter().zip(&centred) {
                let turn = 2. * l * f64::from(frequency);
                re += turn.cos() * c;
                im += turn.sin() * c;
            }
            magnitudes.push(re.hypot(im));
            phases.push(im.atan2(re));
        }
    }
    let peak = argmax(&magnitudes);
    if magnitudes[peak] < 0.31 * size * root {
        return Ok(false);
    }
    let (axis, frequency) = (peak / 5, (peak % 5 + 1) as f64);
    let mut carrier: Vec<f64> = logs[axis].iter().map(|l| frequency * l - 0.5 * phases[peak]).collect();
    let turns = PI * (median(&carrier) / PI).round_ties_even();
    carrier.iter_mut().for_each(|c| *c -= turns);
    let values: Vec<[f64; 26]> = z
        .iter()
        .map(|v| {
            let angle = v.clamp(0., 1.).sqrt().asin();
            std::array::from_fn(|s| {
                let shift = (s % 13) as f64 - 6.;
                (shift * PI + if s < 13 { angle } else { -angle }).exp()
            })
        })
        .collect();
    let mut scratch = Vec::with_capacity(n);
    let mut desired = vec![0.; n];
    let mut weight = vec![0.; n];
    let mut r = Vec::with_capacity(n);
    for degree in [3, 4, 5] {
        if comb(degree + d, d) > n / 5 {
            break;
        }
        let (words, bank) = powers(x, degree);
        let m = words.len();
        let scale: Vec<f64> = bank.iter().map(|column| column_norm(column.iter().copied(), &mut scratch)).collect();
        if !(scale.iter().all(|s| *s != 0.) && all_finite(&scale)) {
            return Ok(false);
        }
        let a = Mat::from_fn(n, m, |i, j| bank[j][i] / scale[j]);
        for offset in [-0.15, 0.12, -0.45, 0.42] {
            let mut v: Vec<f64> = carrier.iter().map(|c| (c + offset).exp()).collect();
            for _ in 0..40 {
                for (i, images) in values.iter().enumerate() {
                    let distance: [f64; 26] = std::array::from_fn(|s| (images[s] - v[i]).abs());
                    desired[i] = images[argmin(&distance)];
                }
                reweight(&desired, &v, -0.8, &mut weight, &mut r);
                let weighted = Mat::from_fn(n, m, |i, j| a[(i, j)] * weight[i]);
                let rhs: Vec<f64> = desired.iter().zip(&weight).map(|(t, w)| t * w).collect();
                let c = lstsq(&weighted, &rhs, Some(1e-11))?.x;
                v = a.matvec(&c);
                if !(amax(&r) < 1e-7) {
                    continue;
                }
                let cut = 1e-10 * norm(&c);
                let active: Vec<usize> = (0..m).filter(|&j| c[j].abs() > cut).collect();
                let section = Mat::from_fn(n, active.len(), |i, j| bank[active[j]][i]);
                let c = lstsq(&section, &desired, Some(1e-12))?.x;
                let h = polynomial(symbols, active.iter().map(|&j| &words[j]), &c);
                if !h.is_constant() && sink(h.log().sin().powi(2)) {
                    return Ok(true);
                }
                break;
            }
        }
    }
    Ok(false)
}

fn inverse_wave(x: &Mat, z: &[f64], symbols: &[Expr], sink: &mut Sink) -> Result<bool, Error> {
    if median(z) > 0.05 {
        return Ok(false);
    }
    let d = x.cols();
    let usable: Vec<usize> = (0..z.len()).filter(|&i| z[i] > 1e-10 && z[i] < 1. - 1e-7 && x.row(i).iter().all(|v| *v != 0.)).collect();
    if usable.len() < 70 {
        return Ok(false);
    }
    let n = usable.len();
    let x = x.select_rows(&usable);
    let z: Vec<f64> = usable.iter().map(|&i| z[i]).collect();
    let t: Vec<f64> = z.iter().map(|v| 1. / v.sqrt().asin()).collect();
    let log_base = Mat::from_fn(n, 1 + d, |i, j| if j == 0 { 1. } else { x[(i, j - 1)].abs().ln() });
    let log_t: Vec<f64> = t.iter().map(|v| v.ln()).collect();
    let baseline = log_base.matvec(&lstsq(&log_base, &log_t, None)?.x);
    let detrended: Vec<f64> = log_t.iter().zip(&baseline).map(|(a, b)| a - b).collect();
    if std(&detrended) > 0.7 * std(&log_t) {
        return Ok(false);
    }
    let mut degree = 8;
    while comb(degree + d, d) > 2400 {
        degree -= 1;
    }
    let (words, bank) = powers(&x, degree);
    let floor = 0.01 * median(&t);
    let unit: Vec<f64> = baseline.iter().map(|b| maximum(b.exp(), floor)).collect();
    let mut scratch = Vec::with_capacity(n);
    let mut h = vec![0.; n];
    let mut r = Vec::with_capacity(n);
    for tilt in [1., 0.9, 1.1] {
        let mut weights: Vec<f64> = unit.iter().map(|u| if tilt == 1. { 1. / u } else { u.powf(-tilt) }).collect();
        let mut selected: Vec<usize> = Vec::new();
        let mut desired = vec![0.; n];
        let mut predicted = vec![0.; n];
        for _ in 0..10 {
            let first = selected.is_empty();
            let probe: Vec<f64> =
                if first { t.iter().zip(&weights).map(|(t, w)| t * w).collect() } else { (0..n).map(|i| weights[i] * (desired[i] - predicted[i])).collect() };
            let mut scores: Vec<f64> = bank
                .iter()
                .map(|column| {
                    for ((h, b), w) in h.iter_mut().zip(column).zip(&weights) {
                        *h = b * w;
                    }
                    let size = column_norm(h.iter().copied(), &mut scratch);
                    let size = if size > 0. { size } else { 1. };
                    if first {
                        h.iter_mut().for_each(|v| *v = (*v / size).abs());
                        dot(&h, &probe)
                    } else {
                        h.iter_mut().for_each(|v| *v /= size);
                        dot(&h, &probe).abs()
                    }
                })
                .collect();
            for &k in &selected {
                scores[k] = 0.;
            }
            let k = argmax(&scores);
            if !(scores[k] > 0.) {
                break;
            }
            if first {
                predicted.clone_from(&bank[k]);
            }
            selected.push(k);
            let a = Mat::from_fn(n, selected.len(), |i, j| bank[selected[j]][i]);
            let mut coef = Vec::new();
            for _ in 0..6 {
                for ((want, t), p) in desired.iter_mut().zip(&t).zip(&predicted) {
                    *want = t * sign(*p);
                }
                let weighted = Mat::from_fn(n, selected.len(), |i, j| a[(i, j)] * weights[i]);
                let rhs: Vec<f64> = desired.iter().zip(&weights).map(|(t, w)| t * w).collect();
                coef = lstsq(&weighted, &rhs, Some(1e-12))?.x;
                predicted = a.matvec(&coef);
                if selected.len() > 1 {
                    reweight(&desired, &predicted, -0.65, &mut weights, &mut r);
                }
            }
            let miss: Vec<f64> = predicted.iter().zip(&t).map(|(p, t)| (p.abs() - t).abs()).collect();
            if median(&miss) > 1e-2 {
                continue;
            }
            for places in [2, 3, 4, 6] {
                let c: Vec<f64> = coef.iter().map(|v| round_places(*v, places)).collect();
                let q = a.matvec(&c);
                let error: Vec<f64> = q.iter().zip(&z).map(|(q, z)| ((1. / q).sin().powi(2) - z).abs()).collect();
                if !(amax(&error) < 1e-6) {
                    continue;
                }
                let h = polynomial(symbols, selected.iter().map(|&k| &words[k]), &c);
                if !h.is_constant() && sink(h.recip().sin().powi(2)) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

fn envelopes(x: &Mat, y: &[f64], sink: &mut Envelopes) -> Result<bool, Error> {
    if sink(&Expr::zero(), y)? {
        return Ok(true);
    }
    let lib = Library::new(x, &[]);
    let mut seen: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut residual = vec![0.; y.len()];
    for prefix in lib.pursuit(&Mat::from_rows(&[y]), 6, None) {
        if prefix.loss[0] > 0.25 {
            continue;
        }
        let ids = &prefix.ix[0];
        for snap in simple_coefficients(&prefix.coef[0]) {
            if snap[snap.len() - 1] == 0. {
                continue;
            }
            for (i, r) in residual.iter_mut().enumerate() {
                let fitted: f64 = ids.iter().zip(&snap).map(|(&id, c)| c * lib.bank[(id, i)]).sum();
                *r = y[i] - fitted;
            }
            if max_abs(&residual) > 1. + 1e-8 {
                continue;
            }
            let terms = terms(ids, &snap, 0.);
            if seen.contains(&terms) {
                continue;
            }
            let base = lib.linear_expr(&terms);
            seen.push(terms);
            if sink(&base, &residual)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Result<Vec<Expr>, Error> {
    let d = x.cols();
    if y.len() < 96 || d > 8 || ptp(y) == 0. || max_abs(y) > 1e60 {
        return Ok(Vec::new());
    }
    let symbols = Expr::inputs(d);
    let cols = Columns::new(x);
    let mut found = None;
    envelopes(x, y, &mut |base, r| {
        let positive = amin(r) >= -1e-9;
        let z: Vec<f64> = if positive { r.to_vec() } else { r.iter().map(|v| -v).collect() };
        let top = amax(&z);
        if amin(&z) < -1e-9 || !(0.1 < top && top < 1. + 1e-9) || ptp(&z) < 0.1 {
            return Ok(false);
        }
        let mut replay = |wave: Expr| {
            let expr = base + if positive { wave } else { -wave };
            if expr.has_special() {
                return false;
            }
            let pred = cols.eval(&expr);
            let worst = amax(&pred.iter().zip(y).map(|(p, t)| (p - t).abs()).collect::<Vec<f64>>());
            if worst < 1e-8 {
                found = Some(expr);
            }
            found.is_some()
        };
        Ok(log_wave(x, &z, &symbols, &mut replay)? || inverse_wave(x, &z, &symbols, &mut replay)?)
    })?;
    Ok(found.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monomials_come_in_graded_order_with_sorted_letters() {
        let x = Mat::from_rows(&[[2., 3.], [5., 7.]]);
        let (words, bank) = powers(&x, 3);
        let expected: [&[usize]; 10] = [&[], &[0], &[1], &[0, 0], &[0, 1], &[1, 1], &[0, 0, 0], &[0, 0, 1], &[0, 1, 1], &[1, 1, 1]];
        assert_eq!(words.len(), expected.len());
        for (word, want) in words.iter().zip(expected) {
            assert_eq!(word.as_slice(), want);
        }
        assert_eq!(bank[4], [6., 35.]);
        assert_eq!(bank[8], [18., 245.]);
    }

    #[test]
    fn zero_coefficients_leave_no_term() {
        let s = Expr::inputs(2);
        let words = [vec![], vec![0], vec![0, 1]];
        assert_eq!(polynomial(&s, words.iter(), &[0., 2.5, 0.]), Expr::float(2.5) * &s[0]);
        assert!(polynomial(&s, words.iter(), &[0., 0., 0.]).is_zero());
    }
}
