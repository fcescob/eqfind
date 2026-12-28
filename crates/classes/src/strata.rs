use eqfind_core::linalg::{all_finite, argmax, max_abs, median, std};
use eqfind_core::{Expr, Mat};
use eqfind_repair::numeric::{cos, norm, sin};

use crate::Failure;
use crate::panel::{Cut, Panel, hole};
use crate::support::{all_nonzero, difference, ls, ls_mat, norms, peak_abs, round2, short, sign, sum, valid};
use crate::waves::{monomial, monomial_values};

pub(crate) fn trim(a: &Mat, b: &[f64]) -> Result<Vec<f64>, Failure> {
    let mut w = vec![1.; b.len()];
    let mut c = Vec::new();
    let (mut rows, mut target, mut r) = (a.clone(), b.to_vec(), Vec::with_capacity(b.len()));
    for _ in 0..8 {
        for (((weighted, row), target), (b, w)) in rows.as_mut_slice().chunks_exact_mut(a.cols()).zip(a.row_iter()).zip(&mut target).zip(b.iter().zip(&w)) {
            weighted.iter_mut().zip(row).for_each(|(weighted, v)| *weighted = v * w);
            *target = b * w;
        }
        c = ls(&rows, &target)?;
        r.clear();
        r.extend(b.iter().zip(a.matvec(&c)).map(|(b, fit)| b - fit));
        let spread = median(&r.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let floor = if 1e-13 > spread { 1e-13 } else { spread };
        w.iter_mut().zip(&r).for_each(|(w, r)| *w = 1. / r.hypot(floor));
    }
    Ok(c)
}

fn abs_log(v: &[f64]) -> Vec<f64> {
    v.iter().map(|v| v.abs().ln()).collect()
}

fn regauge(panel: &mut Panel, l: &Mat) -> Result<(), Failure> {
    let s = panel.symbols.clone();
    let d = s.len();
    let mut atoms: Vec<(Expr, Vec<f64>)> = Vec::new();
    for (i, x) in s.iter().enumerate() {
        let column = &panel.columns[i];
        atoms.push((x.sin(), column.iter().map(|v| sin(*v)).collect()));
        atoms.push((x.cos(), column.iter().map(|v| cos(*v)).collect()));
        for j in 0..i {
            let other = &panel.columns[j];
            atoms.push((&s[j] + x, other.iter().zip(column.iter()).map(|(a, b)| a + b).collect()));
            atoms.push((&s[j] - x, other.iter().zip(column.iter()).map(|(a, b)| a - b).collect()));
        }
    }
    atoms.retain(|(_, v)| all_nonzero(v));
    if atoms.is_empty() {
        return Ok(());
    }
    let logs = Mat::from_cols(&atoms.iter().map(|(_, v)| abs_log(v)).collect::<Vec<_>>());
    for f in panel.cuts.clone() {
        if !all_nonzero(&f.t) {
            continue;
        }
        let b = abs_log(&f.t);
        if std(&b) < 0.5 {
            continue;
        }
        let mut m = l.clone();
        let mut selected: Vec<usize> = Vec::new();
        for depth in 0..4 {
            let c = trim(&m, &b)?;
            if depth > 0 && max_abs(&c[1..]) < 6. {
                let powers: Vec<i64> = c[d + 1..].iter().map(|v| v.round_ties_even() as i64).collect();
                if powers[d..].iter().any(|k| *k != 0) && powers.iter().any(|k| *k < 0) {
                    let factors: Vec<&Expr> = s.iter().chain(selected.iter().map(|&j| &atoms[j].0)).collect();
                    let part = |keep: fn(i64) -> bool| Expr::product(factors.iter().zip(&powers).filter(|(_, k)| keep(**k)).map(|(x, k)| x.powi(k.abs())));
                    let (pos, neg) = (part(|k| k > 0), part(|k| k < 0));
                    let top = if pos.is_one() { Some(None) } else { panel.value(&pos).map(Some) };
                    let den = panel.value(&neg);
                    if let (Some(top), Some(den)) = (top, den)
                        && all_nonzero(&den)
                    {
                        let t: Vec<f64> = match &top {
                            Some(top) => top.iter().zip(f.t.iter()).map(|(top, t)| top / t).collect(),
                            None => f.t.iter().map(|t| 1. / t).collect(),
                        };
                        let ratio: Vec<f64> = t.iter().zip(den.iter()).map(|(t, den)| t / den).collect();
                        let gain = median(&ratio);
                        if 0.01 < gain.abs() && gain.abs() < 100. && median(&ratio.iter().map(|v| (v - gain).abs()).collect::<Vec<_>>()) < 0.12 * gain.abs() {
                            let gain = round2(gain);
                            let residual: Vec<f64> = t.iter().zip(den.iter()).map(|(t, den)| t - gain * den).collect();
                            let frame = f.lift(&(pos / (hole() + short(gain)? * neg)));
                            if valid(&residual) {
                                panel.add(Cut { t: residual.into(), frame });
                            } else {
                                panel.offer(&frame.subs(hole(), &Expr::zero()));
                            }
                            break;
                        }
                    }
                }
            }
            if depth == 3 {
                break;
            }
            let r: Vec<f64> = b.iter().zip(m.matvec(&c)).map(|(b, fit)| b - fit).collect();
            let g = difference(&logs, &m.matmul(&ls_mat(&m, &logs)?));
            let sizes = norms(&g);
            let scores: Vec<f64> = g.col_dots(&r).iter().zip(&sizes).map(|(dot, size)| if *size > 1e-8 { dot.abs() / size } else { 0. }).collect();
            let j = argmax(&scores);
            if scores[j] < 0.32 * norm(&r) || selected.contains(&j) {
                break;
            }
            selected.push(j);
            m = Mat::hstack(&[&m, &Mat::from_cols(&[logs.col(j)])]);
        }
    }
    Ok(())
}

pub(crate) fn strata(panel: &mut Panel) -> Result<(), Failure> {
    let x = panel.x;
    let s = panel.symbols.clone();
    let (n, d) = x.shape();
    if !all_nonzero(x.as_slice()) {
        return Ok(());
    }
    let l = Mat::from_fn(n, 1 + 2 * d, |r, c| match c {
        0 => 1.,
        c if c <= d => x[(r, c - 1)],
        c => x[(r, c - 1 - d)].abs().ln(),
    });
    let a = Mat::from_fn(n, 1 + 5 * d, |r, c| {
        let v = if c == 0 { 0. } else { x[(r, (c - 1) % d)] };
        match c.div_ceil(d) {
            0 => 1.,
            1 => v,
            2 => 1. / v,
            3 => sin(v),
            4 => cos(v),
            _ => v.abs().ln(),
        }
    });
    if !a.is_finite() {
        return Ok(());
    }
    let mut terms = vec![Expr::one()];
    terms.extend(s.iter().cloned());
    terms.extend(s.iter().map(Expr::recip));
    terms.extend(s.iter().map(Expr::sin));
    terms.extend(s.iter().map(Expr::cos));
    terms.extend(s.iter().map(|x| x.abs().log()));
    regauge(panel, &l)?;
    for f in panel.cuts.clone() {
        if !all_nonzero(&f.t) {
            continue;
        }
        for inverse in [false, true] {
            let t: Vec<f64> = if inverse { f.t.iter().map(|v| 1. / v).collect() } else { f.t.to_vec() };
            if !valid(&t) {
                continue;
            }
            let mut r = t.clone();
            let mut expr = Expr::zero();
            for _ in 0..4 {
                if !all_nonzero(&r) || !valid(&r) {
                    break;
                }
                let b = abs_log(&r);
                let c = trim(&l, &b)?;
                if !(max_abs(&c[1..]) < 6.) || std(&l.matvec(&c)) < 0.5 * std(&b) {
                    break;
                }
                let powers: Vec<i64> = c[d + 1..].iter().map(|v| v.round_ties_even() as i64).collect();
                let u = monomial_values(x, &powers);
                let m: Vec<f64> = r.iter().zip(&u).map(|(r, u)| r / u).collect();
                if !all_finite(&m) {
                    break;
                }
                let p = trim(&a, &m)?;
                let cap = 0.1 * peak_abs(&p);
                let mut live: Vec<usize> = (0..p.len()).filter(|&i| p[i].abs() > cap).collect();
                if live.is_empty() || live.len() > 6 {
                    break;
                }
                let mut weights = vec![0.; p.len()];
                while !live.is_empty() {
                    let top = live.iter().fold(f64::NEG_INFINITY, |m, &i| m.max(p[i].abs()));
                    let (tied, rest): (Vec<usize>, Vec<usize>) = live.iter().partition(|&&i| (p[i].abs() - top).abs() < 0.003 * top);
                    if tied.is_empty() {
                        return Err(Failure::Arithmetic("an infinite weight in a coefficient table"));
                    }
                    let mut total = 0.;
                    for &i in &tied {
                        total += p[i].abs();
                    }
                    let level = round2(total / tied.len() as f64);
                    for &i in &tied {
                        weights[i] = sign(p[i]) * level;
                    }
                    live = rest;
                }
                let section = a.matvec(&weights);
                let rest: Vec<f64> = r.iter().zip(u.iter().zip(&section)).map(|(r, (u, v))| r - u * v).collect();
                let size = |v: &[f64]| median(&v.iter().map(|v| v.abs()).collect::<Vec<_>>());
                if size(&rest) > 0.15 * size(&r) {
                    break;
                }
                expr = expr + monomial(&s, &powers) * sum(&terms, &weights)?;
                r = rest;
                let approx: Vec<f64> = t.iter().zip(&r).map(|(t, r)| if inverse { 1. / (t - r) } else { t - r }).collect();
                if norm(&approx.iter().zip(f.t.iter()).map(|(a, t)| a - t).collect::<Vec<_>>()) < 0.002 * norm(&f.t) {
                    panel.offer(&f.lift(&if inverse { expr.recip() } else { expr.clone() }));
                    if panel.limit < 1e-11 {
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}
