mod fit;
mod support;
mod tree;

use eqfind_core::linalg::{dot, pairwise_sum};
use eqfind_core::{Expr, Mat, Node};

use crate::fit::{Elimination, Projection};
use crate::support::{Value, evaluate};
use crate::tree::{Tape, split};

pub const MAX_NFEV: usize = 60;

pub fn refine(expr: &Expr, x: &Mat, y: &[f64], max_nfev: usize) -> Option<Expr> {
    run(expr, x, y, max_nfev, Elimination::Singular)
}

pub fn refine_to_match(expr: &Expr, x: &Mat, y: &[f64], max_nfev: usize) -> Option<Expr> {
    run(expr, x, y, max_nfev, Elimination::Orthogonal)
}

fn run(expr: &Expr, x: &Mat, y: &[f64], max_nfev: usize, elimination: Elimination) -> Option<Expr> {
    let (n, d) = x.shape();
    if max_nfev < 1 || y.is_empty() || y.len() != n || expr.free_symbols().iter().any(|s| s.input().is_none_or(|i| i >= d)) {
        return None;
    }
    let columns = x.columns();
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    let center = if hi == lo { lo } else { lo * 0.5 + hi * 0.5 };
    let magnitude = [f64::max(hi - center, center - lo), center.abs()].into_iter().find(|v| *v != 0.).unwrap_or(1.);
    let mut target: Vec<f64> = y.iter().map(|v| (v - center) / magnitude).collect();
    let mean = pairwise_sum(&target) / n as f64;
    target.iter_mut().for_each(|t| *t -= mean);

    let loss = |e: &Expr| -> f64 {
        let Ok(pred) = evaluate(e, &columns, n) else { return f64::INFINITY };
        let r: Vec<f64> = match pred {
            Value::Scalar(p) => y.iter().map(|v| (p - v) / magnitude).collect(),
            pred => y.iter().enumerate().map(|(i, v)| (pred.get(i) - v) / magnitude).collect(),
        };
        let total = dot(&r, &r);
        if total.is_finite() { total } else { f64::INFINITY }
    };

    let mut original = loss(expr);
    if original < 1e-24 {
        return None;
    }
    let top = match expr.node() {
        Node::Add(args) => &args[..],
        _ => std::slice::from_ref(expr),
    };
    let terms: Vec<_> = top.iter().filter(|t| !t.is_constant()).map(|t| split(t).1).collect();
    if terms.is_empty() || target.iter().all(|t| *t == 0.) {
        let constant = Expr::float(center + mean * magnitude);
        return (loss(&constant) < original).then_some(constant);
    }
    let room = (n / 3).checked_sub(terms.len() + 1)?;
    let mut tape = Tape::new(&columns, n);
    if terms.into_iter().any(|term| tape.root(term).is_err()) {
        return None;
    }
    let mut fit = Projection::new(&mut tape, &target, elimination);
    fit.solve(max_nfev, room.min(12)).ok()?;
    let (fitted, best) = (fit.loss, fit.best.take());
    let best = best.filter(|_| fitted < original * (1. - 1e-10))?;
    let weights: Vec<f64> = best.weights.iter().map(|w| w * magnitude).collect();
    let mut found = None;
    for snap in [true, false] {
        let mut intercept = center + (mean + best.intercept) * magnitude;
        if !intercept.is_finite() || weights.iter().any(|w| !w.is_finite()) {
            continue;
        }
        if snap && intercept.abs() < 1e-11 * magnitude {
            intercept = 0.;
        }
        let candidate = tape.expression(&best.p, &weights, intercept, snap);
        let actual = loss(&candidate);
        if actual < original * (1. - 1e-10) {
            (found, original) = (Some(candidate), actual);
            if actual < fitted * (1. + 1e-8) + 1e-22 {
                break;
            }
        }
    }
    found
}
