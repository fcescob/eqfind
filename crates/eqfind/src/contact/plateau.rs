use super::{Expr, Fun, Mat, add, axis, function, scale};
use crate::phase_geometry::fit;
use eqfind_core::linalg::{lstsq_gelsy, median};

fn direction(x: &Mat, rows: &[(usize, f64)]) -> Option<Vec<f64>> {
    let (n, d) = (rows.len(), x.cols());
    if n < 4 * (d + 1) {
        return None;
    }
    let mut a = Mat::zeros(n, d + 1);
    let mut rhs = vec![0.; n];
    let mut residual: Vec<_> = rows.iter().map(|r| r.1).collect();
    let mut beta = vec![0.; d + 1];
    for _ in 0..22 {
        let size = median(&residual.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if size < 1e-8 {
            break;
        }
        for (i, &(j, _)) in rows.iter().enumerate() {
            let w = residual[i].hypot(0.7 * size).recip();
            let row = a.row_mut(i);
            for (p, &x) in row.iter_mut().zip(x.row(j)) {
                *p = w * x;
            }
            row[d] = w;
            rhs[i] = w * residual[i];
        }
        let step = lstsq_gelsy(&a, &rhs, Some(1e-12)).ok()?;
        if step.rank != d + 1 {
            return None;
        }
        for (b, t) in beta.iter_mut().zip(step.x) {
            *b += t;
        }
        for (r, &(i, y)) in residual.iter_mut().zip(rows) {
            *r = y - beta[d] - eqfind_core::linalg::dot(x.row(i), &beta[..d]);
        }
    }
    (residual.iter().filter(|v| v.abs() < 0.01).count() * 2 > n).then_some(beta)
}

fn resolve(x: &Mat, y: &[f64], i: usize, j: usize, [a, b, c, g, r]: [f64; 5]) -> Option<Expr> {
    let neighbors = |p: f64| [p, p.next_up(), p.next_down(), p.next_up().next_up(), p.next_down().next_down()];
    let mut winner = None;
    let mut best = y.len() / 100 + 1;
    for p in neighbors(a) {
        for q in neighbors(b) {
            for gain in neighbors(c) {
                let mut count = 0;
                for (row, &y) in x.row_iter().zip(y) {
                    let e = (p * row[i] + q * row[j]).exp();
                    let agrees = |t: f64| (r + g * (gain * t).tan() - y).abs() <= 2e-11 * (1. + y.abs());
                    if agrees(e) {
                        continue;
                    }
                    count += 1;
                    if !agrees(e.next_up()) && !agrees(e.next_down()) {
                        count = best;
                    }
                    if count >= best {
                        break;
                    }
                }
                if count < best {
                    best = count;
                    winner = Some((p, q, gain));
                }
            }
        }
    }
    let (p, q, gain) = winner?;
    let t = add(scale(p, axis(i)), scale(q, axis(j)));
    let clock = scale(gain, function(Fun::Exp, t));
    Some(add(Expr::float(r), scale(g, function(Fun::Tan, clock))))
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    let mut order = y.to_vec();
    order.sort_unstable_by(f64::total_cmp);
    let width = n / 20;
    let (k, span) = (0..n - width).map(|k| (k, order[k + width] - order[k])).min_by(|a, b| a.1.total_cmp(&b.1))?;
    let mut baseline = order[k];
    let mut offset: Vec<_> = y.iter().map(|t| (t - baseline).abs()).collect();
    let height = *offset.select_nth_unstable_by(3 * n / 4, f64::total_cmp).1;
    if !height.is_normal() || span > 1e-5 * height {
        return None;
    }
    let min = (32. * span / height).max(1e-10);
    let orient = y
        .iter()
        .filter(|&&t| (t - baseline).abs() < 0.017 * height && (t - baseline).abs() > min * height)
        .map(|v| (v - baseline).signum())
        .sum::<f64>()
        .signum();
    if orient < 0. {
        baseline = order[k + width];
    }
    let rows: Vec<_> = y
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| {
            let v = orient * (t - baseline) / height;
            (min..0.017).contains(&v).then(|| (i, v.ln()))
        })
        .collect();
    let beta = direction(x, &rows)?;
    let mut axes: Vec<_> = (0..d).collect();
    axes.sort_unstable_by(|&a, &b| beta[b].abs().total_cmp(&beta[a].abs()));
    let (i, j) = (axes[0], axes[1]);
    let mut p = [beta[i], beta[j], beta[d].exp(), orient * height, baseline];
    let arg = |k: usize| beta[i] * x[(k, i)] + beta[j] * x[(k, j)] + beta[d];
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| arg(a).total_cmp(&arg(b)));
    let mut last = 0;
    for cap in [0.3_f64, 1.3, 16., 128., 1e4] {
        let count = order.partition_point(|&k| arg(k) < cap.ln());
        if count == last {
            continue;
        }
        if count < 12 {
            return None;
        }
        last = count;
        p = fit(count, 12, p, |l, [a, b, c, g, r]| {
            let h = order[l];
            let (u, v) = (x[(h, i)], x[(h, j)]);
            let z = c * (a * u + b * v).exp();
            let t = z.tan();
            let w = (1. + t * t).recip() / z.abs().max(1.);
            let s = g * z.clamp(-1., 1.);
            (w * (y[h] - (r + g * t)), [s * u, s * v, s / c, w * t, w])
        })?;
    }
    resolve(x, y, i, j, p)
}
