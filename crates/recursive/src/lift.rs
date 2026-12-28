use std::f64::consts::PI;

use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, allclose, max_abs, mean, ptp, std};
use eqfind_core::{Expr, Mat, values};

use crate::factor::{self, Sink, polynomials, product_fit};

fn agrees(expr: &Expr, x: &Mat, y: &[f64]) -> bool {
    !expr.has_special() && allclose(&values(expr, x), y, 2e-8, 1e-10 * std(y))
}

fn simple(x: &Mat, y: &[f64]) -> Option<Expr> {
    if ptp(y) <= 1e-10 * max_abs(y) {
        return Some(constant(mean(y)));
    }
    let mut found = None;
    if x.as_slice().iter().all(|v| *v > 0.) && y.iter().all(|v| *v != 0.) {
        product_fit(x, y, &[], &mut |e| {
            let hit = agrees(&e, x, y);
            if hit {
                found = Some(e);
            }
            hit
        });
    }
    found
}

fn lifts(x: &Mat, y: &[f64], sink: &mut Sink) -> bool {
    let d = x.cols();
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    for power in [1i32, 2, -1, -2] {
        if power < 0 && y.contains(&0.) {
            continue;
        }
        if power % 2 == 0 && lo < 0. && 0. < hi {
            continue;
        }
        let lifted: Vec<f64> = y.iter().map(|v| v.powi(power)).collect();
        if !all_finite(&lifted) {
            continue;
        }
        for offset in [1i64, -1] {
            let shifted: Vec<f64> = lifted.iter().map(|v| v - offset as f64).collect();
            if let Some(inner) = simple(x, &shifted) {
                let root = (inner + offset).powr(1, i128::from(power));
                let negative = power % 2 == 0 && y[0] < 0.;
                if sink(if negative { -root } else { root }) {
                    return true;
                }
            }
        }
    }
    if d <= 5 {
        for (cosine, low, high) in [(true, 0., PI), (false, -PI / 2., PI / 2.)] {
            if lo < low || hi > high {
                continue;
            }
            let wave = |t: f64| if cosine { t.cos() } else { t.sin() };
            let target: Vec<f64> = y.iter().map(|v| wave(*v)).collect();
            for i in 0..d {
                let mut lifted = x.clone();
                let column: Vec<f64> = x.col_iter(i).map(wave).collect();
                lifted.set_col(i, &column);
                let var = Expr::sym(i);
                let inside = if cosine { var.cos() } else { var.sin() };
                let stop = polynomials(&lifted, &target, &mut |inner| {
                    let angle = inner.subs(&var, &inside);
                    sink(if cosine { angle.acos() } else { angle.asin() })
                });
                if stop {
                    return true;
                }
            }
        }
    }
    false
}

pub fn fit(x: &Mat, y: &[f64]) -> Option<Expr> {
    let flat = factor::fit(x, y);
    if flat.is_some() || y.len() < 24 || !(ptp(y) != 0.) {
        return flat;
    }
    let mut found = None;
    lifts(x, y, &mut |e| {
        let hit = agrees(&e, x, y);
        if hit {
            found = Some(e);
        }
        hit
    });
    found
}
