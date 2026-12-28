use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{dot, lstsq_gelsy, norm, qr};
use eqfind_core::{Columns, Expr, Mat};
use std::f64::consts::{PI, TAU};

fn near(z: f64, t: f64) -> f64 {
    let lift = |a: f64| a + TAU * ((t - a) / TAU).round();
    let a = lift(z);
    let b = lift(PI - z);
    if (t - a).abs() <= (t - b).abs() { a } else { b }
}

fn lift(matrix: &Mat, principal: &[f64]) -> Option<Vec<f64>> {
    let (q, r) = qr(matrix);
    if (0..matrix.cols()).any(|i| r[(i, i)].abs() < 1e-8) {
        return None;
    }
    let mut t = principal.to_vec();
    let mut residual = q.matvec(&q.tmatvec(&t));
    for (r, a) in residual.iter_mut().zip(&t) {
        *r = a - *r;
    }
    let remain: Vec<_> = q.row_iter().map(|row| 1. - dot(row, row)).collect();
    for _ in 0..t.len() {
        let (mut gain, mut index, mut value) = (1e-22, 0, 0.);
        for (i, &e) in residual.iter().enumerate() {
            if remain[i] < 1e-9 {
                continue;
            }
            let choice = near(principal[i], t[i] - e / remain[i]);
            let d = choice - t[i];
            let delta = -d * (2. * e + d * remain[i]);
            if delta > gain {
                gain = delta;
                index = i;
                value = choice;
            }
        }
        if gain <= 1e-22 {
            break;
        }
        let step = value - t[index];
        t[index] = value;
        residual[index] += step;
        let a = q.row(index);
        for (v, b) in residual.iter_mut().zip(q.row_iter()) {
            *v -= step * dot(a, b);
        }
    }
    (norm(&residual) < 1e-8 * norm(&t)).then_some(t)
}

fn design(x: &[f64], word: &[usize]) -> f64 {
    word.iter().map(|&k| x[k]).product()
}

fn equilibrate(a: &mut Mat) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if scales.iter().any(|s| !s.is_normal()) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (u, s) in row.iter_mut().zip(&scales) {
            *u /= s;
        }
    }
    Some(scales)
}

fn patch(x: &Mat, words: &[&[usize]], principal: &[f64], distances: &Mat, mask: usize) -> Option<Vec<f64>> {
    let m = words.len();
    let mut radius = vec![0.; x.rows()];
    for (j, row) in distances.row_iter().enumerate() {
        if mask & (1 << j) != 0 {
            for (r, v) in radius.iter_mut().zip(row) {
                *r += v;
            }
        }
    }
    let mut ids: Vec<_> = (0..x.rows()).collect();
    ids.select_nth_unstable_by(m, |&i, &j| radius[i].total_cmp(&radius[j]).then(i.cmp(&j)));
    let mut a = Mat::from_fn(m, m, |i, j| design(x.row(ids[i]), words[j]));
    let scales = equilibrate(&mut a)?;
    let rhs: Vec<_> = ids[..m].iter().map(|&i| principal[i]).collect();
    let mut fit = lstsq_gelsy(&a, &rhs, Some(1e-10)).ok()?;
    if fit.rank != m {
        return None;
    }
    for (v, s) in fit.x.iter_mut().zip(scales) {
        *v /= s;
    }
    let mut t = principal.to_vec();
    for &i in &ids[m..] {
        let row = x.row(i);
        let angle = fit.x.iter().zip(words).map(|(w, k)| w * design(row, k)).sum::<f64>();
        t[i] = near(principal[i], angle);
        if !((t[i] - angle).abs() <= 1e-4) {
            return None;
        }
    }
    Some(t)
}

fn recover(x: &Mat, y: &[f64], words: &[&[usize]], principal: &[f64], patch: Option<Vec<f64>>) -> Option<Expr> {
    let mut a = Mat::from_fn(x.rows(), words.len(), |i, j| design(x.row(i), words[j]));
    let scales = equilibrate(&mut a)?;
    let t = patch.or_else(|| lift(&a, principal))?;
    let dense = lstsq_gelsy(&a, &t, Some(1e-10)).ok()?;
    let floor = 1e-9 * norm(&t);
    let active: Vec<_> = dense.x.iter().enumerate().filter(|(_, c)| c.abs() > floor).map(|(i, _)| i).collect();
    if active.is_empty() || active.len() > x.rows() / 5 {
        return None;
    }
    let basis = a.select_cols(&active);
    let mut beta = lstsq_gelsy(&basis, &t, Some(1e-10)).ok()?.x;
    let mut jac = basis.clone();
    let mut error = vec![0.; x.rows()];
    for _ in 0..2 {
        for (i, row) in basis.row_iter().enumerate() {
            let (s, c) = dot(row, &beta).sin_cos();
            for (p, &x) in jac.row_mut(i).iter_mut().zip(row) {
                *p = c * x;
            }
            error[i] = y[i] - s;
        }
        let step = lstsq_gelsy(&jac, &error, Some(1e-10)).ok()?;
        if step.rank != active.len() {
            return None;
        }
        for (c, v) in beta.iter_mut().zip(step.x) {
            *c += v;
        }
    }
    let columns = Columns::new(x);
    for coeff in [constant, Expr::float] {
        let phase = Expr::sum(active.iter().zip(&beta).map(|(&id, k)| coeff(k / scales[id]) * Expr::product(words[id].iter().map(|&j| Expr::sym(j)))));
        let compact = crate::polish::quartic(&phase);
        for angle in compact.iter().chain([&phase]) {
            let law = angle.sin();
            if let Some(pred) = predict(&law, &columns)
                && fvu(&pred, y).is_some_and(|s| s < 1e-22)
            {
                return Some(law);
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if d > 6 || n < 48 || y.iter().any(|v| v.abs() > 1. + 8. * f64::EPSILON) {
        return None;
    }
    let principal: Vec<_> = y.iter().map(|v| v.clamp(-1., 1.).asin()).collect();
    let mut words = vec![Vec::new()];
    let mut distances = Mat::from_fn(d, n, |j, i| x[(i, j)]);
    for j in 0..d {
        let row = distances.row_mut(j);
        let (lo, hi) = row.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &t| (l.min(t), h.max(t)));
        let center = lo.midpoint(hi);
        let radius = hi - center;
        if !radius.is_normal() {
            return None;
        }
        for v in row {
            *v = ((*v - center) / radius).powi(2);
        }
    }
    let all = (1 << d) - 1;
    for degree in 1..=4 {
        words.extend(combinations_with_replacement(d, degree));
        if degree < 2 {
            continue;
        }
        let full = words.iter().map(Vec::as_slice).collect::<Vec<_>>();
        if full.len() * 5 <= n * 2 {
            let cell = patch(x, &full, &principal, &distances, all);
            if let Some(law) = recover(x, y, &full, &principal, cell) {
                return Some(law);
            }
        }
        if degree == 4 && d > 3 {
            for mask in 1_usize..all {
                if mask.count_ones() != 3 {
                    continue;
                }
                let restricted: Vec<_> = full.iter().copied().filter(|w| w.len() <= 2 || w.iter().all(|&j| mask & (1 << j) != 0)).collect();
                if restricted.len() * 5 <= n * 2
                    && let Some(t) = patch(x, &restricted, &principal, &distances, mask)
                    && let Some(law) = recover(x, y, &restricted, &principal, Some(t))
                {
                    return Some(law);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn folds_on_high_leverage_observations_do_not_fix_the_wrong_sheet() {
        let draw = |seed| Mat::from_vec(360, 3, Generator::new(seed).uniform_vec(-1., 1., 1080));
        let law = |r: &[f64]| (0.25 + 0.53 * r[1] + (r[0] * r[2] + 0.45 * r[1] * r[1] + 0.3 * r[0]).powi(2)).sin();
        let x = draw(7115);
        let mut y = x.row_iter().map(law).collect::<Vec<_>>();
        let answer = propose(&x, &y).unwrap();
        let test = draw(8115);
        assert!(fvu(&values(&answer, &test), &test.row_iter().map(law).collect::<Vec<_>>()).unwrap() < 1e-22);
        y[51] *= -1.;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_single_cell_extends_across_several_turns_with_an_unrelated_background() {
        let mut rng = Generator::new(917);
        let x = Mat::from_vec(750, 5, rng.uniform_vec(-1., 1., 3750));
        let hidden = |r: &[f64]| r[3] * r[2] + 0.51 * r[3] + 0.48 * r[2] * r[2] - 0.53 * r[3] * r[1];
        let law = |r: &[f64]| (0.32 + 0.14 * r[4] - 0.25 * r[0] * r[0] + 2.45 * hidden(r).powi(2)).sin();
        let train = x.slice_rows(0, 409);
        let y = train.row_iter().map(law).collect::<Vec<_>>();
        let answer = propose(&train, &y).unwrap();
        let test = x.slice_rows(409, 750);
        assert!(fvu(&values(&answer, &test), &test.row_iter().map(law).collect::<Vec<_>>()).unwrap() < 1e-21, "{answer}");
        let signal: Vec<_> = test.row_iter().map(hidden).collect();
        assert!(
            answer.preorder().iter().any(|part| {
                let eqfind_core::Node::Pow(base, p) = part.node() else { return false };
                if p.as_int() != Some(2) || !base.is_add() {
                    return false;
                }
                let v = values(base, &test);
                let c = dot(&signal, &v) / dot(&v, &v);
                fvu(&v.iter().map(|t| t * c).collect::<Vec<_>>(), &signal).is_some_and(|s| s < 1e-18)
            }),
            "{answer}"
        );
    }
}
