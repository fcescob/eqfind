use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{LinAlgError, all_finite, lstsq, median, pinv, qr, std};
use eqfind_core::{Expr, Mat};
use eqfind_design::valid;
use eqfind_repair::numeric::{cos, sin};
use eqfind_repair::{Hole, Mode};

use crate::support::{argsort, peak, range, round2, short};
use crate::{Candidate, Chart, Failure, Kind, Sink};

struct Level {
    hole: usize,
    offset: i64,
    values: Vec<f64>,
    chart: Chart,
}

fn levels(holes: &[Hole]) -> Vec<Level> {
    let mut out = Vec::new();
    for (hole, h) in holes.iter().enumerate() {
        if h.mode == Mode::Replace && h.node.is_some() {
            continue;
        }
        let offset = i64::from(h.mode == Mode::Times);
        let v: Vec<f64> = h.target.iter().map(|a| a - offset as f64).collect();
        let exponential: Option<Vec<f64>> = (peak(&v) < 40.).then(|| v.iter().map(|a| a.exp_m1()).collect());
        let logarithm: Option<Vec<f64>> = (range(&v).0 > -1.).then(|| v.iter().map(|a| a.ln_1p()).collect());
        out.push(Level { hole, offset, values: v, chart: Chart::Identity });
        if let Some(values) = exponential {
            out.push(Level { hole, offset, values, chart: Chart::Log1p });
        }
        if let Some(values) = logarithm {
            out.push(Level { hole, offset, values, chart: Chart::Expm1 });
        }
    }
    out
}

fn trim(a: &Mat, t: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    let (n, width) = a.shape();
    let level = 1e-12 * median(&t.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let mut w = vec![1.; n];
    let mut weighted = Mat::zeros(n, width);
    let mut target = vec![0.; n];
    let mut coeff = Vec::new();
    for _ in 0..7 {
        for i in 0..n {
            weighted.row_mut(i).iter_mut().zip(a.row(i)).for_each(|(out, v)| *out = v * w[i]);
            target[i] = t[i] * w[i];
        }
        coeff = lstsq(&weighted, &target, Some(1e-11))?.x;
        let fitted = a.matvec(&coeff);
        let r: Vec<f64> = t.iter().zip(&fitted).map(|(v, f)| (v - f).abs()).collect();
        let floor = median(&r);
        if floor <= level {
            break;
        }
        w.iter_mut().zip(&r).for_each(|(w, &r)| *w = floor / if r.is_nan() || floor.is_nan() { f64::NAN } else { r.max(floor) });
    }
    Ok(coeff)
}

fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

fn signed_power(v: &mut [f64], sign: i64) {
    if sign < 0 {
        v.iter_mut().for_each(|a| *a = 1. / *a);
    }
}

pub(crate) fn sections(x: &Mat, names: &[Expr], holes: &[Hole], sink: Sink<'_>) -> Result<bool, Failure> {
    let (n, d) = x.shape();
    if x.as_slice().contains(&0.) || n < 80.max(3 * d * (d + 3)) {
        return Ok(false);
    }
    let states: Vec<Level> = levels(holes).into_iter().filter(|s| s.values.iter().all(|v| *v != 0.) && valid(&s.values)).collect();
    if states.is_empty() {
        return Ok(false);
    }
    let width = 1 + 2 * d;
    let frame = Mat::from_fn(n, width, |i, j| match j {
        0 => 1.,
        j if j <= d => x.row(i)[j - 1],
        j => x.row(i)[j - 1 - d].abs().ln(),
    });
    let logs = Mat::from_fn(states.len(), n, |s, i| states[s].values[i].abs().ln());
    let slopes = logs.matmul(&pinv(&frame, None)?.t());
    let fitted = slopes.matmul(&frame.t());
    let live: Vec<usize> = (0..states.len()).filter(|&s| std(fitted.row(s)) > 0.55 * std(logs.row(s)) && peak(&slopes.row(s)[1..]) < 12.).collect();
    if live.is_empty() {
        return Ok(false);
    }
    let pairs = combinations_with_replacement(d, 2);
    let orders: Vec<(usize, usize)> = (0..d).flat_map(|i| (0..d).filter(move |&j| j != i).map(move |j| (i, j))).collect();
    let a = Mat::from_fn(n, 1 + 5 * d + pairs.len(), |i, k| {
        let row = x.row(i);
        match k {
            0 => 1.,
            k if k <= d => row[k - 1],
            k if k <= d + pairs.len() => row[pairs[k - 1 - d][0]] * row[pairs[k - 1 - d][1]],
            k => {
                let (kind, j) = ((k - 1 - d - pairs.len()) / d, (k - 1 - d - pairs.len()) % d);
                match kind {
                    0 => sin(row[j]),
                    1 => cos(row[j]),
                    2 => row[j].abs().ln(),
                    _ => 1. / row[j],
                }
            }
        }
    });
    let b = Mat::from_fn(n, 1 + 2 * d + orders.len(), |i, k| {
        let row = x.row(i);
        match k {
            0 => 1.,
            k if k <= d => row[k - 1],
            k if k <= 2 * d => 1. / row[k - 1 - d],
            k => row[orders[k - 1 - 2 * d].0] / row[orders[k - 1 - 2 * d].1],
        }
    });
    if !a.is_finite() || !b.is_finite() {
        return Ok(false);
    }
    let basis = qr(&a).0;
    let transposed = basis.t();
    let powers: Vec<Vec<i64>> = live.iter().map(|&s| slopes.row(s)[1..].iter().map(|v| v.round_ties_even() as i64).collect()).collect();
    let mut factors = Mat::from_fn(live.len(), n, |r, i| powers[r].iter().zip(&frame.row(i)[1..]).map(|(&p, l)| p as f64 * l).sum::<f64>().exp());
    for (r, power) in powers.iter().enumerate() {
        for i in 0..n {
            let odd = power[d..].iter().zip(x.row(i)).filter(|(_, v)| **v < 0.).map(|(p, _)| p).sum::<i64>().rem_euclid(2) == 1;
            if odd {
                factors.row_mut(r)[i] *= -1.;
            }
        }
    }
    let count = live.len();
    let rows = Mat::from_fn(2 * count, n, |k, i| {
        let raw = states[live[k % count]].values[i] / factors.row(k % count)[i];
        if k < count { raw } else { 1. / raw }
    });
    let scale: Vec<f64> = (0..2 * count).map(|k| median(&rows.row(k).iter().map(|v| v.abs()).collect::<Vec<_>>())).collect();
    let defect = |pilot: &Mat| -> Vec<f64> {
        let projected = pilot.matmul(&basis).matmul(&transposed);
        (0..2 * count).map(|k| median(&rows.row(k).iter().zip(projected.row(k)).map(|(v, p)| (v - p).abs()).collect::<Vec<_>>()) / scale[k]).collect()
    };
    let clipped = Mat::from_fn(2 * count, n, |k, i| {
        let (v, bound) = (rows.row(k)[i], 4. * scale[k]);
        minimum(if v.is_nan() || bound.is_nan() { f64::NAN } else { v.max(-bound) }, bound)
    });
    let loss: Vec<f64> = defect(&rows).into_iter().zip(defect(&clipped)).map(|(p, q)| minimum(p, q)).collect();
    let order: Vec<usize> = (0..2 * count).filter(|&k| loss[k] < 0.09).collect();
    let defects: Vec<f64> = order.iter().map(|&k| loss[k]).collect();
    let tried: Vec<usize> = argsort(&defects).into_iter().take(18).map(|at| order[at]).collect();
    for k in tried {
        let i = k % count;
        let sign: i64 = if k < count { 1 } else { -1 };
        let state = &states[live[i]];
        let mut m = factors.row(i).to_vec();
        signed_power(&mut m, sign);
        let t = rows.row(k);
        if !all_finite(t) || !all_finite(&m) {
            continue;
        }
        let c = trim(&a, t)?;
        let top = c.iter().map(|v| v.abs()).reduce(|top, v| if v > top { v } else { top }).unwrap_or(0.);
        let rounded: Vec<f64> = c.iter().map(|&v| round2(v)).collect();
        let leaders: Vec<f64> = c.iter().zip(&rounded).map(|(v, r)| if v.abs() > 0.1 * top { *r } else { 0. }).collect();
        for short_list in [&leaders, &rounded] {
            let kept = short_list.iter().filter(|v| **v != 0.).count();
            if kept == 0 || kept > 12 {
                continue;
            }
            let leading = a.matvec(short_list);
            let residual: Vec<f64> = (0..n).map(|r| m[r] * (t[r] - leading[r])).collect();
            if !all_finite(&residual) {
                continue;
            }
            let tail = trim(&b, &residual)?;
            let rounded_tail: Vec<f64> = tail.iter().map(|&v| round2(v)).collect();
            let none = vec![0.; tail.len()];
            for remainder in [&rounded_tail, &none] {
                if remainder.iter().filter(|v| **v != 0.).count() > 10 {
                    continue;
                }
                let carried = b.matvec(remainder);
                let mut u: Vec<f64> = (0..n).map(|r| m[r] * leading[r] + carried[r]).collect();
                signed_power(&mut u, sign);
                state.chart.undo(&mut u);
                u.iter_mut().for_each(|v| *v += state.offset as f64);
                let render = || -> Option<Expr> {
                    let reciprocals = || names.iter().map(Expr::recip);
                    let features: Vec<Expr> = std::iter::once(Expr::one())
                        .chain(names.iter().cloned())
                        .chain(pairs.iter().map(|p| &names[p[0]] * &names[p[1]]))
                        .chain(names.iter().map(Expr::sin))
                        .chain(names.iter().map(Expr::cos))
                        .chain(names.iter().map(|name| name.abs().log()))
                        .chain(reciprocals())
                        .collect();
                    let alphabet: Vec<Expr> = std::iter::once(Expr::one())
                        .chain(names.iter().cloned())
                        .chain(reciprocals())
                        .chain(orders.iter().map(|&(i, j)| &names[i] / &names[j]))
                        .collect();
                    let linear = |coefficients: &[f64], atoms: &[Expr]| -> Option<Expr> {
                        let mut terms = Vec::new();
                        for (&c, atom) in coefficients.iter().zip(atoms) {
                            if c != 0. {
                                terms.push(short(c)? * atom);
                            }
                        }
                        Some(Expr::sum(terms))
                    };
                    let exponents: Vec<i64> = powers[i].iter().map(|p| p * sign).collect();
                    let tilts: Vec<f64> = exponents[..d].iter().map(|&p| p as f64).collect();
                    let monomial = exponents[d..].iter().zip(names).filter(|(p, _)| **p != 0).fold(Expr::one(), |product, (&p, name)| product * name.powi(p));
                    let framed = linear(&tilts, names)?.exp() * monomial * linear(short_list, &features)?;
                    let inner = (framed + linear(remainder, &alphabet)?).powi(sign);
                    Some(Expr::sum([Expr::int(state.offset as i128), state.chart.undo_expr(inner)]))
                };
                if sink(Candidate { hole: state.hole, values: u, render: &render, kind: Kind::Filtered }) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}
