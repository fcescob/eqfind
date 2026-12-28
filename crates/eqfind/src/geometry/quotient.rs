use eqfind_core::iter::combinations;
use eqfind_core::linalg::lstsq_gelsy;
use eqfind_core::{Expr, Mat};

use super::flow;

pub(super) fn monomial(powers: &[i32]) -> Expr {
    Expr::product(powers.iter().enumerate().filter(|&(_, &p)| p != 0).map(|(i, &p)| Expr::sym(i).powi(i64::from(p))))
}

fn transverse(logs: &Mat, t: &[f64], order: &[usize], pivot: usize) -> Option<Vec<i32>> {
    let d = logs.cols() - 1;
    let mut a = Mat::zeros(order.len() - 2, d - 1);
    let mut rhs = vec![0.; a.rows()];
    let z: Vec<_> = order.iter().map(|&i| t[i].abs().ln()).collect();
    for (i, triple) in order.windows(3).enumerate() {
        let (l, m, r) = (triple[0], triple[1], triple[2]);
        let gap = z[i + 2] - z[i];
        if t[l].is_sign_negative() != t[r].is_sign_negative() || gap.abs() < 1e-10 {
            continue;
        }
        let frac = (z[i + 1] - z[i]) / gap;
        let residual = |j| logs[(m, j)] - logs[(l, j)] - frac * (logs[(r, j)] - logs[(l, j)]);
        let weight = 1. / (1. + (gap * 10.).powi(2));
        rhs[i] = weight * residual(d);
        for (j, w) in a.row_mut(i).iter_mut().enumerate() {
            *w = weight * residual(j + usize::from(j >= pivot));
        }
    }
    let fit = lstsq_gelsy(&a, &rhs, Some(1e-10)).ok()?;
    let mut powers = Vec::with_capacity(d);
    for p in fit.x {
        if !p.is_finite() || (p - p.round()).abs() > 0.1 || p.abs() > 8. {
            return None;
        }
        powers.push(p.round() as i32);
    }
    powers.insert(pivot, 0);
    Some(powers)
}

pub(super) fn clocks<T>(x: &Mat, mut visit: impl FnMut(&[f64], &[i32], usize, bool) -> Option<T>) -> Option<T> {
    let (n, d) = x.shape();
    let mut b = vec![0; d];
    let mut t = vec![0.; n];
    for width in 1..=d.min(3) {
        for axes in combinations(d, width) {
            for mask in 0..1 << width {
                b.fill(0);
                t.fill(1.);
                for (j, &axis) in axes.iter().enumerate() {
                    let inverse = mask & (1 << j) != 0;
                    b[axis] = if inverse { -1 } else { 1 };
                    for (v, a) in t.iter_mut().zip(x.col_iter(axis)) {
                        *v *= if inverse { a.recip() } else { a };
                    }
                }
                if t.iter().all(|v| v.is_normal())
                    && let Some(law) = visit(&t, &b, axes[0], width == 1 && mask == 0)
                {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn discover(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 4 * d + 6 || y.contains(&0.) || x.as_slice().contains(&0.) {
        return None;
    }
    let logs = Mat::from_fn(n, d + 1, |i, j| if j == d { y[i].abs().ln() } else { x[(i, j)].abs().ln() });
    let mut order: Vec<_> = (0..n).collect();
    let mut r = vec![0.; n];
    clocks(x, |t, b, pivot, raw| {
        order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        let a = if d == 1 { vec![0] } else { transverse(&logs, t, &order, pivot)? };
        let mut stripped = y.to_vec();
        for (j, &p) in a.iter().enumerate().filter(|&(_, &p)| p != 0) {
            for (v, value) in stripped.iter_mut().zip(x.col_iter(j)) {
                *v /= value.powi(p);
            }
        }
        let mut coordinate = None;
        let mut best = None;
        for shift in [0, 1, -1, 2, -2, 3, -3] {
            if raw && shift == 0 && a.iter().all(|&p| p == 0) {
                continue;
            }
            let eligible = flow::ordered(order.iter().map(|&i| {
                r[i] = stripped[i] / t[i].powi(shift);
                r[i]
            }));
            if eligible && let Some((cost, law)) = flow::recover(t, &r, coordinate.get_or_insert_with(|| monomial(b)), &order) {
                let powers: Vec<_> = a.iter().zip(b).map(|(p, q)| p + shift * q).collect();
                let candidate = monomial(&powers) * law;
                if !super::resolved(&candidate, x, y) {
                    continue;
                }
                if cost == 1 {
                    return Some(candidate);
                }
                best = Some(candidate);
            }
        }
        best
    })
}
