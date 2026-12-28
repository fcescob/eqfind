use std::rc::Rc;

use eqfind_core::Mat;
use eqfind_core::linalg::{LinAlgError, all_finite, argmax, lstsq, max_abs, median};
use eqfind_native::libm::np_power;
use eqfind_repair::numeric::norm;

use crate::Failure;
use crate::goal::Goal;
use crate::space::{Space, central, max_nan, min_nan, unit};
use crate::support::{max_first, min_first, round2, std};

fn iter_max(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(f64::NEG_INFINITY, max_nan)
}

fn iter_min(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(f64::INFINITY, min_nan)
}

pub(crate) fn refit(a: &Mat, t: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    let (n, k) = a.shape();
    let scale = a.col_norms();
    let m = Mat::from_fn(n, k, |i, j| a[(i, j)] / scale[j]);
    let mut c = lstsq(&m, t, Some(1e-11))?.x;
    let mut diff = vec![0.; n];
    for _ in 0..4 {
        for ((d, fit), t) in diff.iter_mut().zip(m.matvec(&c)).zip(t) {
            *d = (fit - t).abs();
        }
        let width = median(&diff);
        if width <= 1e-12 * max_abs(t) || iter_max(diff.iter().copied()) < 4. * width {
            break;
        }
        let w: Vec<f64> = diff.iter().map(|&d| width / max_nan(d, width)).collect();
        let weighted = Mat::from_fn(n, k, |i, j| m[(i, j)] * w[i]);
        let target: Vec<f64> = t.iter().zip(&w).map(|(t, w)| t * w).collect();
        c = lstsq(&weighted, &target, Some(1e-11))?.x;
    }
    c.iter_mut().zip(&scale).for_each(|(c, s)| *c /= s);
    Ok(c)
}

pub(crate) fn snap(c: &[f64]) -> Vec<f64> {
    c.iter()
        .map(|&c| {
            let a = c.round_ties_even();
            if a != 0. && (a - c).abs() < 0.075 { a } else { round2(c) }
        })
        .collect()
}

pub(crate) fn grow(
    space: &Space,
    charts: &[Rc<Goal>],
    multiplicative: bool,
    sink: &mut dyn FnMut(f64, Goal, bool) -> Result<bool, Failure>,
) -> Result<bool, Failure> {
    let charts: Vec<&Goal> = charts.iter().map(Rc::as_ref).filter(|goal| !multiplicative || goal.t.iter().all(|&v| v != 0.)).collect();
    let Some(first) = charts.first() else {
        return Ok(false);
    };
    let n = first.t.len();
    let targets = Mat::from_fn(charts.len(), n, |i, k| if multiplicative { charts[i].t[k].abs().ln() } else { charts[i].t[k] });
    let (raw, unit_t) = if multiplicative { (&space.log, &space.orders_t) } else { (&space.v, &space.linear_t) };
    let mut live: Vec<usize> = (0..charts.len()).collect();
    let mut residual = targets.clone();
    let mut ids: Vec<Vec<usize>> = vec![Vec::new(); charts.len()];
    let mut power = Vec::with_capacity(n);
    let mut scratch: Vec<f64> = Vec::with_capacity(n);
    for depth in 0..6 {
        let pursued = residual.select_rows(&live);
        let mut scores = unit(&pursued).matmul(unit_t).map(f64::abs);
        if !multiplicative {
            let clipped = unit(&central(&pursued)).matmul(&space.central_t);
            for (s, c) in scores.as_mut_slice().iter_mut().zip(clipped.as_slice()) {
                *s = max_nan(*s, c.abs());
            }
        }
        for k in 0..live.len() {
            scores.row_mut(k).iter_mut().zip(&space.discount).for_each(|(s, discount)| *s *= discount);
        }
        let top: Vec<usize> = (0..live.len()).map(|k| argmax(scores.row(k))).collect();
        let mut keep = Vec::new();
        for (k, &i) in live.iter().enumerate() {
            let j = top[k];
            if scores[(k, j)] < 0.38 || ids[i].contains(&j) {
                continue;
            }
            ids[i].push(j);
            let js = &ids[i];
            let (t, goal) = (targets.row(i), charts[i]);
            let a = Mat::from_fn(n, js.len() + 1, |row, col| if col == 0 { 1. } else { raw[(js[col - 1], row)] });
            let c = refit(&a, t)?;
            let fitted = a.matvec(&c);
            let diff: Vec<f64> = t.iter().zip(&fitted).map(|(t, v)| t - v).collect();
            residual.row_mut(i).copy_from_slice(&diff);
            let scale = std(t);
            let center = median(t);
            scratch.clear();
            scratch.extend(t.iter().map(|v| (v - center).abs()));
            let spread = median(&scratch);
            scratch.clear();
            scratch.extend(diff.iter().map(|v| v.abs()));
            let quality = min_first(std(&diff) / scale, median(&scratch) / max_first(spread, 1e-90));
            if quality > 1e-10 {
                keep.push(i);
            }
            if quality > 0.88 || !all_finite(&c) {
                continue;
            }
            let price = 0.25 * goal.cost + 0.21 * js.iter().fold(0., |sum, &j| sum + space.cost[j]);
            if multiplicative {
                let p: Vec<f64> = c[1..].iter().map(|c| (2. * c).round_ties_even() * 0.5).collect();
                let largest = p[1..].iter().fold(p[0].abs(), |m, a| max_first(m, a.abs()));
                if !p.iter().any(|&a| a != 0.) || largest > 10. || iter_max(p.iter().zip(&c[1..]).map(|(p, c)| (p - c).abs())) > 0.17 {
                    continue;
                }
                let mut v = vec![1.; n];
                for (&a, &m) in p.iter().zip(js) {
                    if a != 0. {
                        if a.fract() == 0. {
                            np_power(space.v.row(m), a, &mut power);
                        } else {
                            scratch.clear();
                            scratch.extend(space.v.row(m).iter().map(|v| v.abs()));
                            np_power(&scratch, a, &mut power);
                        }
                        v.iter_mut().zip(&power).for_each(|(v, f)| *v *= f);
                    }
                }
                if all_finite(&v) && v.iter().all(|&a| a != 0.) {
                    scratch.clear();
                    scratch.extend(goal.t.iter().zip(&v).map(|(t, v)| (t / v).abs().ln()));
                    let ratio = std(&scratch) / scale;
                    if ratio < 0.9 && sink(price + 3. * ratio, goal.divide(&v, p, js.clone(), 1. + depth as f64), false)? {
                        return Ok(true);
                    }
                }
                continue;
            }
            if quality < 0.001 && sink(quality, goal.subtract(&fitted, c.clone(), js.clone(), 1. + depth as f64), true)? {
                return Ok(true);
            }
            let rounded = snap(&c);
            if !rounded[1..].iter().any(|&a| a != 0.) {
                continue;
            }
            let mut offsets: Vec<f64> = Vec::with_capacity(3);
            for offset in [0., c[0].round_ties_even(), rounded[0]] {
                if !offsets.contains(&offset) {
                    offsets.push(offset);
                }
            }
            for offset in offsets {
                let mut r = rounded.clone();
                r[0] = offset;
                let v = a.matvec(&r);
                if depth == 0 && offset == 0. && (0..n).all(|row| a[(row, 1)] != 0.) {
                    let bound = |row: usize, shift: f64| (t[row] + shift) / a[(row, 1)];
                    let left = iter_max((0..n).map(|row| min_nan(bound(row, -1.), bound(row, 1.))));
                    let right = iter_min((0..n).map(|row| max_nan(bound(row, -1.), bound(row, 1.))));
                    let mid = (left + right) * 50.;
                    if mid.is_finite() {
                        let center = mid.round_ties_even() / 100.;
                        if left - 1e-10 <= center && center <= right + 1e-10 && center != r[1] {
                            let alt = vec![0., center];
                            let section = a.matvec(&alt);
                            if sink(price, goal.subtract(&section, alt, js.clone(), 1.), false)? {
                                return Ok(true);
                            }
                        }
                    }
                }
                scratch.clear();
                scratch.extend(t.iter().zip(&v).map(|(t, v)| t - v));
                let ratio = norm(&scratch) / norm(t);
                if ratio > 1.2 && quality > 0.25 {
                    continue;
                }
                let decimals = r.iter().filter(|&&a| a != a.round_ties_even()).count();
                let score = price + min_first(3. * quality, ratio * 3.) + 0.15 * decimals as f64;
                if sink(score, goal.subtract(&v, r, js.clone(), depth as f64 + 1.), false)? {
                    return Ok(true);
                }
            }
        }
        if keep.is_empty() {
            return Ok(false);
        }
        live = keep;
    }
    Ok(false)
}
