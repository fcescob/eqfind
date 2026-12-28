use eqfind_linalg::Mat;

use crate::least_squares::{LsqError, RawResult, Scale, compute_grad};
use crate::svd::{Factors, SvdError, factor};
use crate::util::{EPS, dot, nextafter, norm, norm_inf, np_argmin, np_maximum, np_min, np_minimum, np_sign, np_sum, pow, py_max, py_min};
use crate::vector_function::{Failure, VectorFunction};

pub(crate) fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter().zip(lb.iter().zip(ub)).all(|(&x, (&l, &u))| x >= l && x <= u)
}

fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i8> {
    let mut active = vec![0i8; x.len()];
    for i in 0..x.len() {
        if rtol == 0. {
            if x[i] <= lb[i] {
                active[i] = -1;
            }
            if x[i] >= ub[i] {
                active[i] = 1;
            }
            continue;
        }
        let lower_dist = x[i] - lb[i];
        let upper_dist = ub[i] - x[i];
        let lower_threshold = rtol * np_maximum(1., lb[i].abs());
        let upper_threshold = rtol * np_maximum(1., ub[i].abs());
        if lb[i].is_finite() && lower_dist <= np_minimum(upper_dist, lower_threshold) {
            active[i] = -1;
        }
        if ub[i].is_finite() && upper_dist <= np_minimum(lower_dist, upper_threshold) {
            active[i] = 1;
        }
    }
    active
}

pub(crate) fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let mut x_new = x.to_vec();
    let active = find_active_constraints(x, lb, ub, rstep);
    for i in 0..x.len() {
        match active[i] {
            -1 if rstep == 0. => x_new[i] = nextafter(lb[i], ub[i]),
            1 if rstep == 0. => x_new[i] = nextafter(ub[i], lb[i]),
            -1 => x_new[i] = lb[i] + rstep * np_maximum(1., lb[i].abs()),
            1 => x_new[i] = ub[i] - rstep * np_maximum(1., ub[i].abs()),
            _ => {}
        }
        if x_new[i] < lb[i] || x_new[i] > ub[i] {
            x_new[i] = 0.5 * (lb[i] + ub[i]);
        }
    }
    x_new
}

fn cl_scaling_vector(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut v = vec![1.; n];
    let mut dv = vec![0.; n];
    for i in 0..n {
        if g[i] < 0. && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.;
        }
        if g[i] > 0. && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.;
        }
    }
    (v, dv)
}

fn compute_jac_scale(j: &Mat, scale_inv_old: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let mut sq = vec![0.; j.cols()];
    for row in j.row_iter() {
        for (acc, &v) in sq.iter_mut().zip(row) {
            *acc += v * v;
        }
    }
    let mut scale_inv: Vec<f64> = sq.iter().map(|s| s.sqrt()).collect();
    match scale_inv_old {
        None => {
            for s in &mut scale_inv {
                if *s == 0. {
                    *s = 1.;
                }
            }
        }
        Some(old) => {
            for (s, &o) in scale_inv.iter_mut().zip(old) {
                *s = np_maximum(*s, o);
            }
        }
    }
    (scale_inv.iter().map(|s| 1. / s).collect(), scale_inv)
}

fn matvec(j: &Mat, s: &[f64]) -> Vec<f64> {
    j.row_iter().map(|row| dot(row, s)).collect()
}

fn weighted_dot(s: &[f64], diag: &[f64], t: &[f64]) -> f64 {
    let mut acc = 0.;
    for i in 0..s.len() {
        acc += (s[i] * diag[i]) * t[i];
    }
    acc
}

fn evaluate_quadratic(j: &Mat, g: &[f64], s: &[f64], diag: Option<&[f64]>) -> f64 {
    let js = matvec(j, s);
    let mut q = dot(&js, &js);
    if let Some(diag) = diag {
        q += weighted_dot(s, diag, s);
    }
    let l = dot(s, g);
    0.5 * q + l
}

fn build_quadratic_1d(j: &Mat, g: &[f64], s: &[f64], diag: &[f64], s0: Option<&[f64]>) -> (f64, f64, f64) {
    let v = matvec(j, s);
    let mut a = dot(&v, &v);
    a += weighted_dot(s, diag, s);
    a *= 0.5;
    let mut b = dot(g, s);
    let mut c = 0.;
    if let Some(s0) = s0 {
        let u = matvec(j, s0);
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0);
        b += weighted_dot(s0, diag, s);
        c += 0.5 * weighted_dot(s0, diag, s0);
    }
    (a, b, c)
}

fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = [lb, ub, 0.];
    let mut len = 2;
    if a != 0. {
        let extremum = -0.5 * b / a;
        if lb < extremum && extremum < ub {
            t[2] = extremum;
            len = 3;
        }
    }
    let mut y = [0.; 3];
    for i in 0..len {
        y[i] = t[i] * (a * t[i] + b) + c;
    }
    let k = np_argmin(&y[..len]);
    (t[k], y[k])
}

fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i8>) {
    let steps: Vec<f64> = (0..x.len()).map(|i| if s[i] != 0. { np_maximum((lb[i] - x[i]) / s[i], (ub[i] - x[i]) / s[i]) } else { f64::INFINITY }).collect();
    let min_step = np_min(&steps);
    let hits = steps.iter().zip(s).map(|(&step, &si)| if step == min_step { np_sign(si) as i8 } else { 0 }).collect();
    (min_step, hits)
}

fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> Result<(f64, f64), LsqError> {
    let a = dot(s, s);
    if a == 0. {
        return Err(LsqError::TrustRegion("`s` is zero."));
    }
    let b = dot(x, s);
    let c = dot(x, x) - pow(delta, 2.);
    if c > 0. {
        return Err(LsqError::TrustRegion("`x` is not within the trust region."));
    }
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    Ok(if t1 < t2 { (t1, t2) } else { (t2, t1) })
}

fn update_tr_radius(delta: f64, actual_reduction: f64, predicted_reduction: f64, step_norm: f64, bound_hit: bool) -> (f64, f64) {
    let ratio = if predicted_reduction > 0. {
        actual_reduction / predicted_reduction
    } else if predicted_reduction == 0. && actual_reduction == 0. {
        1.
    } else {
        0.
    };
    let delta = if ratio < 0.25 {
        0.25 * step_norm
    } else if ratio > 0.75 && bound_hit {
        delta * 2.
    } else {
        delta
    };
    (delta, ratio)
}

fn check_termination(d_f: f64, f: f64, dx_norm: f64, x_norm: f64, ratio: f64, ftol: f64, xtol: f64) -> Option<i32> {
    let ftol_satisfied = d_f < ftol * f && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    match (ftol_satisfied, xtol_satisfied) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        (false, false) => None,
    }
}

fn neg_v_dot(v: &[f64], k: usize, w: &[f64]) -> Vec<f64> {
    v.chunks_exact(k).map(|row| -dot(row, w)).collect()
}

fn solve_lsq_trust_region(n: usize, m: usize, fac: &Factors, delta: f64, initial_alpha: f64) -> (Vec<f64>, f64) {
    let Factors { s, v, uf } = fac;
    let k = s.len();
    let suf: Vec<f64> = s.iter().zip(uf).map(|(s, u)| s * u).collect();

    let phi_and_derivative = |alpha: f64| {
        let denom: Vec<f64> = s.iter().map(|s| s * s + alpha).collect();
        let ratio: Vec<f64> = suf.iter().zip(&denom).map(|(a, d)| a / d).collect();
        let p_norm = norm(&ratio);
        let phi = p_norm - delta;
        let terms: Vec<f64> = suf.iter().zip(&denom).map(|(a, d)| a * a / pow(*d, 3.)).collect();
        let phi_prime = -np_sum(&terms) / p_norm;
        (phi, phi_prime)
    };

    let full_rank = m >= n && k > 0 && s[k - 1] > EPS * m as f64 * s[0];

    if full_rank {
        let w: Vec<f64> = uf.iter().zip(s).map(|(u, s)| u / s).collect();
        let p = neg_v_dot(v, k, &w);
        if norm(&p) <= delta {
            return (p, 0.);
        }
    }

    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.);
        -phi / phi_prime
    } else {
        0.
    };

    let restart = |lower: f64, upper: f64| py_max(0.001 * upper, pow(lower * upper, 0.5));
    let mut alpha = if !full_rank && initial_alpha == 0. { restart(alpha_lower, alpha_upper) } else { initial_alpha };

    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = restart(alpha_lower, alpha_upper);
        }
        let (phi, phi_prime) = phi_and_derivative(alpha);
        if phi < 0. {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = py_max(alpha_lower, alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }

    let w: Vec<f64> = suf.iter().zip(s).map(|(a, s)| a / (s * s + alpha)).collect();
    let mut p = neg_v_dot(v, k, &w);
    let rescale = delta / norm(&p);
    for pi in &mut p {
        *pi *= rescale;
    }
    (p, alpha)
}

#[derive(Clone, Copy)]
struct StepContext<'a> {
    x: &'a [f64],
    j_h: &'a Mat,
    diag_h: &'a [f64],
    g_h: &'a [f64],
    d: &'a [f64],
    delta: f64,
    lb: &'a [f64],
    ub: &'a [f64],
    theta: f64,
}

fn select_step(ctx: &StepContext<'_>, mut p: Vec<f64>, mut p_h: Vec<f64>) -> Result<(Vec<f64>, Vec<f64>, f64), LsqError> {
    let StepContext { x, j_h, diag_h, g_h, d, delta, lb, ub, theta } = *ctx;
    let n = x.len();

    let x_p: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    if in_bounds(&x_p, lb, ub) {
        let p_value = evaluate_quadratic(j_h, g_h, &p_h, Some(diag_h));
        return Ok((p, p_h, -p_value));
    }

    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);

    let mut r_h = p_h.clone();
    for i in 0..n {
        if hits[i] != 0 {
            r_h[i] *= -1.;
        }
    }
    let mut r: Vec<f64> = d.iter().zip(&r_h).map(|(a, b)| a * b).collect();

    for i in 0..n {
        p[i] *= p_stride;
        p_h[i] *= p_stride;
    }
    let x_on_bound: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();

    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta)?;
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);

    let r_stride = py_min(to_bound, to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0. {
        let lower = (1. - theta) * p_stride / r_stride;
        let upper = if r_stride == to_bound { theta * to_bound } else { to_tr };
        (lower, upper)
    } else {
        (0., -1.)
    };

    let r_value;
    if r_stride_l <= r_stride_u {
        let (a, b, c) = build_quadratic_1d(j_h, g_h, &r_h, diag_h, Some(&p_h));
        let (r_stride, value) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        r_value = value;
        for i in 0..n {
            r_h[i] *= r_stride;
            r_h[i] += p_h[i];
            r[i] = r_h[i] * d[i];
        }
    } else {
        r_value = f64::INFINITY;
    }

    for i in 0..n {
        p[i] *= theta;
        p_h[i] *= theta;
    }
    let p_value = evaluate_quadratic(j_h, g_h, &p_h, Some(diag_h));

    let mut ag_h: Vec<f64> = g_h.iter().map(|g| -g).collect();
    let mut ag: Vec<f64> = d.iter().zip(&ag_h).map(|(a, b)| a * b).collect();

    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr { theta * to_bound } else { to_tr };

    let (a, b, _) = build_quadratic_1d(j_h, g_h, &ag_h, diag_h, None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0., ag_stride, 0.);
    for i in 0..n {
        ag_h[i] *= ag_stride;
        ag[i] *= ag_stride;
    }

    Ok(if p_value < r_value && p_value < ag_value {
        (p, p_h, -p_value)
    } else if r_value < p_value && r_value < ag_value {
        (r, r_h, -r_value)
    } else {
        (ag, ag_h, -ag_value)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trf<F, E>(
    vf: &mut VectorFunction<'_, F>,
    x0: &[f64],
    f0: Vec<f64>,
    j0: Mat,
    lb: &[f64],
    ub: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    x_scale: &Scale,
) -> Result<RawResult, Failure<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    let bounded = !lb.iter().zip(ub).all(|(&l, &u)| l == f64::NEG_INFINITY && u == f64::INFINITY);
    let n = x0.len();
    let m = f0.len();
    let jac_scale = matches!(x_scale, Scale::Jac);

    let mut x = x0.to_vec();
    let mut f = f0;
    let mut nfev = 1;
    let mut j = j0;
    let mut njev = 1;

    let mut cost = 0.5 * dot(&f, &f);
    let mut g = compute_grad(&j, &f);

    let (mut scale, mut scale_inv) = match x_scale {
        Scale::Jac => compute_jac_scale(&j, None),
        Scale::Values(s) => (s.clone(), s.iter().map(|v| 1. / v).collect()),
    };

    let mut delta = if bounded {
        let (mut v, dv) = cl_scaling_vector(&x, &g, lb, ub);
        for i in 0..n {
            if dv[i] != 0. {
                v[i] *= scale_inv[i];
            }
        }
        let scaled: Vec<f64> = (0..n).map(|i| x0[i] * scale_inv[i] / v[i].sqrt()).collect();
        norm(&scaled)
    } else {
        let scaled: Vec<f64> = (0..n).map(|i| x0[i] * scale_inv[i]).collect();
        norm(&scaled)
    };
    if delta == 0. {
        delta = 1.;
    }

    let max_nfev = max_nfev.unwrap_or(n * 100);
    let mut alpha = 0.;
    let mut termination_status = None;
    let mut g_norm;

    loop {
        let (mut v, dv) = if bounded { cl_scaling_vector(&x, &g, lb, ub) } else { (vec![1.; n], vec![0.; n]) };
        g_norm = if bounded {
            let gv: Vec<f64> = g.iter().zip(&v).map(|(a, b)| a * b).collect();
            norm_inf(&gv)
        } else {
            norm_inf(&g)
        };
        if g_norm < gtol {
            termination_status = Some(1);
        }
        if termination_status.is_some() || nfev == max_nfev {
            break;
        }

        let (d, diag_h): (Vec<f64>, Vec<f64>) = if bounded {
            for i in 0..n {
                if dv[i] != 0. {
                    v[i] *= scale_inv[i];
                }
            }
            ((0..n).map(|i| v[i].sqrt() * scale[i]).collect(), (0..n).map(|i| g[i] * dv[i] * scale[i]).collect())
        } else {
            (scale.clone(), Vec::new())
        };
        let g_h: Vec<f64> = d.iter().zip(&g).map(|(a, b)| a * b).collect();
        let j_h = Mat::from_fn(m, n, |r, c| j[(r, c)] * d[c]);

        let fac = if bounded {
            factor(
                m + n,
                n,
                |r, c| {
                    if r < m {
                        j_h[(r, c)]
                    } else if r - m == c {
                        diag_h[c].sqrt()
                    } else {
                        0.
                    }
                },
                &f,
            )
        } else {
            factor(m, n, |r, c| j_h[(r, c)], &f)
        }
        .map_err(|e| match e {
            SvdError::NonFinite => LsqError::NonFiniteJacobian,
            SvdError::NotConverged => LsqError::SvdNotConverged,
        })?;

        let theta = py_max(0.995, 1. - g_norm);

        let mut actual_reduction = -1.;
        let mut x_new = Vec::new();
        let mut f_new = Vec::new();
        let mut cost_new = 0.;
        while actual_reduction <= 0. && nfev < max_nfev {
            let (p_h, new_alpha) = solve_lsq_trust_region(n, m, &fac, delta, alpha);
            alpha = new_alpha;

            let (step, step_h, predicted_reduction) = if bounded {
                let p: Vec<f64> = d.iter().zip(&p_h).map(|(a, b)| a * b).collect();
                let ctx = StepContext { x: &x, j_h: &j_h, diag_h: &diag_h, g_h: &g_h, d: &d, delta, lb, ub, theta };
                select_step(&ctx, p, p_h)?
            } else {
                let predicted_reduction = -evaluate_quadratic(&j_h, &g_h, &p_h, None);
                let step: Vec<f64> = d.iter().zip(&p_h).map(|(a, b)| a * b).collect();
                (step, p_h, predicted_reduction)
            };

            let moved: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            x_new = if bounded { make_strictly_feasible(&moved, lb, ub, 0.) } else { moved };
            f_new = vf.fun(&x_new)?.to_vec();
            nfev += 1;

            let step_h_norm = norm(&step_h);

            if !f_new.iter().all(|v| v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }

            cost_new = 0.5 * dot(&f_new, &f_new);
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(delta, actual_reduction, predicted_reduction, step_h_norm, step_h_norm > 0.95 * delta);

            let step_norm = norm(&step);
            termination_status = check_termination(actual_reduction, cost, step_norm, norm(&x), ratio, ftol, xtol);
            if termination_status.is_some() {
                break;
            }

            alpha *= delta / delta_new;
            delta = delta_new;
        }

        if actual_reduction > 0. {
            x = std::mem::take(&mut x_new);
            f = std::mem::take(&mut f_new);
            cost = cost_new;

            j = vf.jac(&x)?.clone();
            njev += 1;

            g = compute_grad(&j, &f);

            if jac_scale {
                (scale, scale_inv) = compute_jac_scale(&j, Some(&scale_inv));
            }
        }
    }

    let active_mask = if bounded { find_active_constraints(&x, lb, ub, xtol) } else { vec![0; n] };
    Ok(RawResult { x, cost, fun: f, jac: j, grad: g, optimality: g_norm, active_mask, nfev, njev: Some(njev), status: termination_status.unwrap_or(0) })
}
