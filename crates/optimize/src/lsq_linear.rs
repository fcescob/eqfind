use std::fmt;

use eqfind_linalg::Mat;

use crate::least_squares::{Bounds, compute_grad};
use crate::svd::{SvdError, factor};
use crate::trf::in_bounds;
use crate::util::{EPS, dot, norm_inf};

#[derive(Clone, Debug, PartialEq)]
pub struct LsqLinearOptions {
    pub bounds: Option<Bounds>,
    pub tol: f64,
    pub max_iter: Option<usize>,
}

impl Default for LsqLinearOptions {
    fn default() -> Self {
        Self { bounds: None, tol: 1e-10, max_iter: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LsqLinearResult {
    pub x: Vec<f64>,
    pub fun: Vec<f64>,
    pub cost: f64,
    pub optimality: f64,
    pub active_mask: Vec<i8>,
    pub nit: usize,
    pub status: i32,
    pub message: &'static str,
    pub success: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsqLinearError {
    ShapeMismatch,
    BoundsShape,
    BoundsOrder,
    MaxIterNotPositive,
    NonFinite,
    SvdNotConverged,
}

impl fmt::Display for LsqLinearError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ShapeMismatch => "Inconsistent shapes between `A` and `b`.",
            Self::BoundsShape => "Bounds have wrong shape.",
            Self::BoundsOrder => "Each lower bound must be strictly less than each upper bound.",
            Self::MaxIterNotPositive => "`max_iter` must be None or positive integer.",
            Self::NonFinite => "`A` and `b` must be finite.",
            Self::SvdNotConverged => "SVD did not converge in Linear Least Squares",
        })
    }
}

impl std::error::Error for LsqLinearError {}

fn lstsq(a: &Mat, cols: &[usize], b: &[f64], rcond: f64) -> Result<Vec<f64>, LsqLinearError> {
    let fac = factor(a.rows(), cols.len(), |i, j| a[(i, cols[j])], b).map_err(|e| match e {
        SvdError::NonFinite => LsqLinearError::NonFinite,
        SvdError::NotConverged => LsqLinearError::SvdNotConverged,
    })?;
    let k = fac.s.len();
    let cutoff = rcond * fac.s.first().copied().unwrap_or(0.);
    let w: Vec<f64> = fac.s.iter().zip(&fac.uf).map(|(&s, &u)| if s > cutoff { u / s } else { 0. }).collect();
    Ok(if k == 0 { vec![0.; cols.len()] } else { fac.v.chunks_exact(k).map(|row| dot(row, &w)).collect() })
}

fn residual(a: &Mat, x: &[f64], b: &[f64]) -> Vec<f64> {
    a.row_iter().zip(b).map(|(row, &bi)| dot(row, x) - bi).collect()
}

fn free_rhs(a: &Mat, x: &[f64], on_bound: &[i8], b: &[f64]) -> Vec<f64> {
    let fixed: Vec<f64> = x.iter().zip(on_bound).map(|(&v, &s)| if s != 0 { v } else { 0. }).collect();
    a.row_iter().zip(b).map(|(row, &bi)| bi - dot(row, &fixed)).collect()
}

fn kkt_optimality(g: &[f64], on_bound: &[i8]) -> f64 {
    let mut worst = f64::NEG_INFINITY;
    for (&gi, &s) in g.iter().zip(on_bound) {
        let v = if s == 0 { gi.abs() } else { gi * f64::from(s) };
        if v.is_nan() {
            return f64::NAN;
        }
        if v > worst {
            worst = v;
        }
    }
    worst
}

fn argmax(v: impl Iterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, x) in v.enumerate() {
        if x.is_nan() {
            return i;
        }
        if i == 0 || x > best.1 {
            best = (i, x);
        }
    }
    best.0
}

const MESSAGES: [&str; 4] = [
    "The maximum number of iterations is exceeded.",
    "The first-order optimality measure is less than `tol`.",
    "The relative change of the cost function is less than `tol`.",
    "The unconstrained solution is optimal.",
];

pub fn lsq_linear(a: &Mat, b: &[f64], opts: &LsqLinearOptions) -> Result<LsqLinearResult, LsqLinearError> {
    let (m, n) = a.shape();
    if opts.max_iter == Some(0) {
        return Err(LsqLinearError::MaxIterNotPositive);
    }
    if b.len() != m {
        return Err(LsqLinearError::ShapeMismatch);
    }
    let (lb, ub) = match &opts.bounds {
        Some(bounds) => (bounds.lb.clone(), bounds.ub.clone()),
        None => (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]),
    };
    if lb.len() != n || ub.len() != n {
        return Err(LsqLinearError::BoundsShape);
    }
    if lb.iter().zip(&ub).any(|(l, u)| l >= u) {
        return Err(LsqLinearError::BoundsOrder);
    }
    let tol = opts.tol;
    let all: Vec<usize> = (0..n).collect();

    let x_lsq = lstsq(a, &all, b, EPS / 2.)?;
    if in_bounds(&x_lsq, &lb, &ub) {
        let r = residual(a, &x_lsq, b);
        let cost = 0.5 * dot(&r, &r);
        let optimality = norm_inf(&compute_grad(a, &r));
        return Ok(LsqLinearResult { x: x_lsq, fun: r, cost, optimality, active_mask: vec![0; n], nit: 0, status: 3, message: MESSAGES[3], success: true });
    }

    let rcond = EPS * m.max(n) as f64;

    let mut x = x_lsq;
    let mut on_bound = vec![0i8; n];
    for i in 0..n {
        if x[i] <= lb[i] {
            x[i] = lb[i];
            on_bound[i] = -1;
        }
        if x[i] >= ub[i] {
            x[i] = ub[i];
            on_bound[i] = 1;
        }
    }
    let mut free_set: Vec<usize> = (0..n).filter(|&i| on_bound[i] == 0).collect();

    let mut r = residual(a, &x, b);
    let mut cost = 0.5 * dot(&r, &r);
    let mut g = compute_grad(a, &r);

    let mut iteration = 0;
    while !free_set.is_empty() {
        iteration += 1;
        let b_free = free_rhs(a, &x, &on_bound, b);
        let z = lstsq(a, &free_set, &b_free, rcond)?;

        let mut any_violation = false;
        let mut still_free = Vec::with_capacity(free_set.len());
        for (&i, &zi) in free_set.iter().zip(&z) {
            let below = zi < lb[i];
            let above = zi > ub[i];
            if below {
                x[i] = lb[i];
                on_bound[i] = -1;
            }
            if above {
                x[i] = ub[i];
                on_bound[i] = 1;
            }
            if below || above {
                any_violation = true;
            } else {
                x[i] = zi;
                still_free.push(i);
            }
        }

        r = residual(a, &x, b);
        cost = 0.5 * dot(&r, &r);
        g = compute_grad(a, &r);

        if any_violation {
            free_set = still_free;
        } else {
            break;
        }
    }

    let first_main_iteration = iteration;
    let max_iter = opts.max_iter.unwrap_or(n) + iteration;
    let mut termination_status = None;
    let mut optimality = kkt_optimality(&g, &on_bound);

    for it in first_main_iteration..max_iter {
        iteration = it;
        if optimality < tol {
            termination_status = Some(1);
        }
        if termination_status.is_some() {
            break;
        }

        let move_to_free = argmax(g.iter().zip(&on_bound).map(|(&gi, &s)| gi * f64::from(s)));
        on_bound[move_to_free] = 0;

        loop {
            let free_set: Vec<usize> = (0..n).filter(|&i| on_bound[i] == 0).collect();
            let b_free = free_rhs(a, &x, &on_bound, b);
            let z = lstsq(a, &free_set, &b_free, rcond)?;

            let lbv = (0..free_set.len()).filter(|&k| z[k] < lb[free_set[k]]);
            let ubv = (0..free_set.len()).filter(|&k| z[k] > ub[free_set[k]]);
            let mut hit: Option<(f64, usize, i8)> = None;
            let candidates = lbv.map(|k| (k, -1i8)).chain(ubv.map(|k| (k, 1i8)));
            for (k, side) in candidates {
                let i = free_set[k];
                let bound = if side < 0 { lb[i] } else { ub[i] };
                let alpha = (bound - x[i]) / (z[k] - x[i]);
                match hit {
                    Some((best, _, _)) if best.is_nan() || !(alpha < best || alpha.is_nan()) => {}
                    _ => hit = Some((alpha, k, side)),
                }
            }

            match hit {
                Some((alpha, k, side)) => {
                    for (&i, &zi) in free_set.iter().zip(&z) {
                        x[i] *= 1. - alpha;
                        x[i] += alpha * zi;
                    }
                    on_bound[free_set[k]] = side;
                }
                None => {
                    for (&i, &zi) in free_set.iter().zip(&z) {
                        x[i] = zi;
                    }
                    break;
                }
            }
        }

        r = residual(a, &x, b);
        let cost_new = 0.5 * dot(&r, &r);
        let cost_change = cost - cost_new;
        if cost_change < tol * cost {
            termination_status = Some(2);
        }
        cost = cost_new;

        g = compute_grad(a, &r);
        optimality = kkt_optimality(&g, &on_bound);
    }

    let status = termination_status.unwrap_or(0);
    Ok(LsqLinearResult {
        x,
        fun: r,
        cost,
        optimality,
        active_mask: on_bound,
        nit: iteration + 1,
        status,
        message: MESSAGES[status as usize],
        success: status > 0,
    })
}
