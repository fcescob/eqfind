use eqfind_core::linalg::{argmax, lstsq, median, ptp, qr};
use eqfind_core::{Expr, Mat};
use eqfind_design::{Gate, gates, valid};
use eqfind_repair::{Column, Hole, Mode};

use crate::support::{peak, range, row_norm, short, sign, sign_span};
use crate::{Candidate, Chart, Failure, Kind, Sink};

struct Germ {
    hole: usize,
    values: Column,
    chart: Chart,
}

fn germs(holes: &[Hole]) -> Vec<Germ> {
    let mut out = Vec::new();
    for (hole, h) in holes.iter().enumerate() {
        let t = &h.target;
        out.push(Germ { hole, values: t.clone(), chart: Chart::Identity });
        if h.mode == Mode::Times {
            out.push(Germ { hole, values: t.iter().map(|a| a - 1.).collect(), chart: Chart::Shift });
        }
        if peak(t) < 60. {
            out.push(Germ { hole, values: t.iter().map(|a| a.exp_m1()).collect(), chart: Chart::Log1p });
        }
        if range(t).0 > 0. {
            out.push(Germ { hole, values: t.iter().map(|a| a.ln()).collect(), chart: Chart::Exp });
        }
    }
    out
}

fn rejection(rows: &Mat, basis: &Mat, transposed: &Mat) -> Mat {
    let mut out = rows.matmul(basis).matmul(transposed);
    out.as_mut_slice().iter_mut().zip(rows.as_slice()).for_each(|(fitted, value)| *fitted = value - *fitted);
    out
}

pub(crate) fn characters(x: &Mat, names: &[Expr], holes: &[Hole], sink: Sink<'_>) -> Result<bool, Failure> {
    let (n, d) = x.shape();
    if x.as_slice().contains(&0.) || n < 6 * d + 12 {
        return Ok(false);
    }
    let width = 1 + 2 * d;
    let raw = Mat::from_fn(n, width, |i, j| match j {
        0 => 1.,
        j if j <= d => x.row(i)[j - 1].abs().ln(),
        j => x.row(i)[j - 1 - d],
    });
    let (basis, tri) = qr(&raw);
    let (mut least, mut most) = (f64::INFINITY, 0f64);
    for k in 0..width {
        let pivot = tri.row(k)[k].abs();
        if k == 0 || pivot < least {
            least = pivot;
        }
        if k == 0 || pivot > most {
            most = pivot;
        }
    }
    if least < 1e-11 * most {
        return Ok(false);
    }
    let mut params: Vec<Germ> = Vec::new();
    let mut traces: Vec<Vec<f64>> = Vec::new();
    for germ in germs(holes) {
        let u = &germ.values;
        if !valid(u) || (u.iter().filter(|a| **a != 0.).count() as f64) < 0.94 * n as f64 {
            continue;
        }
        let mut t: Vec<f64> = u.iter().map(|a| a.abs().ln()).collect();
        if t.iter().any(|a| !a.is_finite()) {
            let fill = median(&t.iter().copied().filter(|a| a.is_finite()).collect::<Vec<_>>());
            t.iter_mut().filter(|a| !a.is_finite()).for_each(|a| *a = fill);
        }
        if ptp(&t) > 1e-10 {
            params.push(germ);
            traces.push(t);
        }
    }
    if traces.is_empty() {
        return Ok(false);
    }
    let transposed = basis.t();
    let logs = Mat::from_rows(&traces);
    let mut residual = rejection(&logs, &basis, &transposed);
    let columns = x.columns();
    let bank: Vec<Gate> = gates(x).filter(|g| g.values.iter().all(|v| *v != 0.) && valid(&g.values)).collect();
    if bank.is_empty() {
        return Ok(false);
    }
    let mut g = Mat::zeros(bank.len(), n);
    for (k, gate) in bank.iter().enumerate() {
        g.row_mut(k).iter_mut().zip(&gate.values).for_each(|(out, v)| *out = v.abs().ln());
    }
    let mut rows = rejection(&g, &basis, &transposed);
    let mut scratch = Vec::with_capacity(n);
    for k in 0..bank.len() {
        let row = rows.row_mut(k);
        let norm = row_norm(row, &mut scratch);
        if norm < 1e-7 {
            row.fill(0.);
        }
        let unit = if norm.is_nan() { norm } else { norm.max(1e-7) };
        row.iter_mut().for_each(|a| *a /= unit);
    }
    let rows_transposed = rows.t();
    let mut selected: Vec<Vec<usize>> = vec![Vec::new(); params.len()];
    let mut active: Vec<usize> = (0..params.len()).collect();
    for step in 0..4 {
        if active.is_empty() {
            break;
        }
        let matched: Vec<bool> = active.iter().map(|&j| peak(residual.row(j)) < 1e-5).collect();
        for (&j, _) in active.iter().zip(&matched).filter(|(_, hit)| **hit) {
            let germ = &params[j];
            let ids = &selected[j];
            let design = Mat::from_fn(n, width + ids.len(), |i, k| if k < width { raw.row(i)[k] } else { g.row(ids[k - width])[i] });
            let c = lstsq(&design, logs.row(j), Some(1e-12))?.x;
            if peak(&c[1..]) > 20. {
                continue;
            }
            let values: Vec<&[f64]> = columns.iter().map(Vec::as_slice).chain(ids.iter().map(|&k| bank[k].values.as_slice())).collect();
            let Some(parity) = sign_span(&values, &germ.values) else {
                continue;
            };
            let signs = |row: usize| values.iter().zip(&parity).filter(|(_, odd)| **odd).fold(1., |s, (v, _)| s * sign(v[row]));
            let flip = sign(germ.values[0] * signs(0));
            let mut z = design.matvec(&c);
            for (row, fitted) in z.iter_mut().enumerate() {
                *fitted = flip * signs(row) * fitted.exp();
            }
            germ.chart.undo(&mut z);
            let render = || -> Option<Expr> {
                let terms: Vec<Expr> = names.iter().cloned().chain(ids.iter().map(|&k| bank[k].expr(names))).collect();
                let mut factors = vec![Expr::int(flip as i128) * short(c[0].exp())?];
                let powers = c[1..=d].iter().chain(&c[width..]);
                for (i, (&p, term)) in powers.zip(&terms).enumerate() {
                    if p.abs() > 1e-10 {
                        factors.push(term.abs().pow(&short(p)?));
                    }
                    if parity[i] {
                        factors.push(term.sign());
                    }
                }
                let mut tilt = Expr::zero();
                for (&p, name) in c[d + 1..width].iter().zip(names) {
                    if p.abs() > 1e-10 {
                        tilt = tilt + short(p)? * name;
                    }
                }
                Some(germ.chart.undo_expr(Expr::product(factors) * tilt.exp()))
            };
            if sink(Candidate { hole: germ.hole, values: z, render: &render, kind: Kind::Characters }) {
                return Ok(true);
            }
        }
        active = active.iter().zip(&matched).filter(|(_, hit)| !**hit).map(|(&j, _)| j).collect();
        if step == 3 || active.is_empty() {
            break;
        }
        let block = Mat::from_rows(&active.iter().map(|&j| residual.row(j)).collect::<Vec<_>>());
        let scores = block.matmul(&rows_transposed);
        let mut gained: Vec<(usize, usize)> = Vec::new();
        for (at, &j) in active.iter().enumerate() {
            let magnitudes: Vec<f64> = scores.row(at).iter().map(|a| a.abs()).collect();
            let hit = argmax(&magnitudes);
            if magnitudes[hit] > 0.34 * row_norm(residual.row(j), &mut scratch) {
                gained.push((j, hit));
            }
        }
        active = gained.iter().map(|&(j, _)| j).collect();
        for (j, k) in gained {
            selected[j].push(k);
            let chosen = &selected[j];
            let design = Mat::from_fn(n, chosen.len(), |i, c| rows.row(chosen[c])[i]);
            let fit = lstsq(&design, residual.row(j), Some(1e-12))?.x;
            let explained = design.matvec(&fit);
            residual.row_mut(j).iter_mut().zip(&explained).for_each(|(r, e)| *r -= e);
        }
    }
    Ok(false)
}
