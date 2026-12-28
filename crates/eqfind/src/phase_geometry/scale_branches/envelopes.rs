use super::{Expr, Mat, Primitive, constant, dot, max_abs, norm, relation, replay, solve, sum};
use eqfind_core::linalg::{axpy, qr};

// Include a log coordinate only when the corresponding power law is defined
// throughout the fitting chart. A constant nuisance axis contributes no rank.
fn axes(x: &Mat, rows: &[usize], logarithmic: bool) -> Vec<usize> {
    (0..x.cols())
        .filter(|&j| {
            let t = x[(rows[0], j)];
            rows.iter().any(|&r| x[(r, j)] != t) && (!logarithmic || rows.iter().all(|&r| x[(r, j)] != 0.))
        })
        .collect()
}

// Rows of q are an orthonormal basis for the nuisance space.
fn project(q: &Mat, v: &mut [f64]) {
    for row in q.row_iter() {
        axpy(-dot(row, v), row, v);
    }
}

// Strip an exponential envelope before fitting its amplitude. Fitting in the
// original units would give the largest few observations almost all the weight.
pub(super) fn exponential(x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut rows: Vec<_> = (0..y.len()).filter(|&r| y[r].is_normal()).collect();
    if rows.len() < 4 * x.cols() + 6 {
        return None;
    }
    let raw = axes(x, &rows, false);
    let logs = axes(x, &rows, true);
    let z: Vec<_> = rows.iter().map(|&r| y[r].abs().ln()).collect();
    let mut design = Mat::from_fn(rows.len(), 1 + raw.len() + logs.len(), |r, j| match j {
        0 => 1.,
        j if j <= raw.len() => x[(rows[r], raw[j - 1])],
        j => x[(rows[r], logs[j - 1 - raw.len()])].abs().ln(),
    });
    let beta = solve(&mut design, &z)?;
    // On a narrow positive interval x and log|x| are nearly collinear.
    // Use the joint fit for candidate lattice rates, but the marginal
    // exponential trend to initialize and select free continuous rates.
    let mut trend = Mat::from_fn(rows.len(), raw.len() + 1, |r, j| if j == 0 { 1. } else { x[(rows[r], raw[j - 1])] });
    let simple = solve(&mut trend, &z)?;
    let mut lattice = vec![0.; x.cols()];
    let mut snapped = true;
    let mut slopes = vec![0.; x.cols()];
    let mut active = Vec::new();
    for ((&axis, &rate), &initial) in raw.iter().zip(&beta[1..]).zip(&simple[1..]) {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &r in &rows {
            lo = lo.min(x[(r, axis)]);
            hi = hi.max(x[(r, axis)]);
        }
        if rate.abs() * (hi - lo) >= 1. {
            lattice[axis] = (rate * 2.).round() * 0.5;
            snapped &= (rate - lattice[axis]).abs() < 0.05;
        }
        if initial.abs() * (hi - lo) >= 1. {
            slopes[axis] = initial;
            active.push(axis);
        }
    }
    snapped &= max_abs(&lattice) > 0.;
    if active.is_empty() && !snapped {
        return None;
    }
    let energy =
        rows.iter().zip(&z).map(|(&r, &v)| (v - simple[0] - raw.iter().zip(&simple[1..]).map(|(&j, &a)| a * x[(r, j)]).sum::<f64>()).powi(2)).sum::<f64>();
    if energy > 9. * rows.len() as f64 {
        return None;
    }
    if snapped {
        rows.retain(|&r| dot(x.row(r), &lattice).abs() < 708.);
    }
    rows.truncate(128);
    let n = rows.len();
    if n < raw.len() + 6 {
        return None;
    }
    let mut terms = Vec::new();
    for op in Primitive::PROFILE {
        for &axis in &raw {
            if rows.iter().all(|&r| op.eval(x[(r, axis)]).is_finite()) {
                terms.push((op, axis));
            }
        }
    }
    let table = Mat::from_fn(terms.len() + 1, n, |j, r| {
        if j == 0 {
            1.
        } else {
            let (op, axis) = terms[j - 1];
            op.eval(x[(rows[r], axis)])
        }
    });
    let basis = |j: usize| {
        if j == 0 {
            Expr::one()
        } else {
            let (op, axis) = terms[j - 1];
            op.expr(&Expr::sym(axis))
        }
    };
    let mut z = vec![0.; n];
    let mut residual = vec![0.; n];
    // Simple lattice rates are cheap to test, but are not a constraint: for
    // real rates, Gauss-Newton eliminates the linear amplitudes at each step.
    // Divide by the trial multiplier to reuse a single projector for every
    // profile and all of the derivatives of the rate parameters.
    let center: Vec<_> = active.iter().map(|&j| rows.iter().map(|&r| x[(r, j)]).sum::<f64>() / n as f64).collect();
    let width = table.rows().min(n / 2);
    let a = Mat::from_fn(n, width, |r, j| table[(j, r)]);
    let q = qr(&a).0.t();
    let mut jac = Mat::zeros(active.len(), n);
    for discrete in [true, false] {
        if discrete && !snapped || !discrete && active.is_empty() {
            continue;
        }
        for multiplier in 0..table.rows() {
            if !table.row(multiplier).iter().all(|t| t.is_normal()) {
                continue;
            }
            let mut rates = if discrete { lattice.clone() } else { slopes.clone() };
            let mut error = f64::INFINITY;
            for _ in 0..10 {
                for (&r, t) in rows.iter().zip(&mut z) {
                    *t = y[r] / dot(x.row(r), &rates).exp();
                }
                for (v, w) in z.iter_mut().zip(table.row(multiplier)) {
                    *v /= w;
                }
                residual.copy_from_slice(&z);
                project(&q, &mut residual);
                let next = norm(&residual) / norm(&z);
                // A nearly collinear profile can hide a much larger error in
                // the rates. Continue until the projected residual reaches
                // floating-point noise or no longer decreases.
                if !discrete && next > 32. * f64::EPSILON && next < error {
                    error = next;
                    for (p, &j) in active.iter().enumerate() {
                        let col = jac.row_mut(p);
                        for (r, t) in col.iter_mut().enumerate() {
                            *t = z[r] * (x[(rows[r], j)] - center[p]);
                        }
                        project(&q, col);
                    }
                    let Some(delta) = solve(&mut jac.t(), &residual) else { break };
                    for (&j, t) in active.iter().zip(delta) {
                        rates[j] += t;
                    }
                    continue;
                }
                if next > 1e-11 {
                    break;
                }
                let Some(c) = relation(&a, &z) else { break };
                let profile = basis(multiplier) * sum(&c, basis);
                let phase = sum(&rates, Expr::sym);
                let law = &profile * phase.exp();
                if let Some(e) = crate::polish::censored(&law, x, y)
                    .and_then(|e| replay(x, y, e))
                    .or_else(|| replay(x, y, law.clone()))
                    .or_else(|| replay(x, y, law.expand()))
                {
                    return Some(e);
                }
                break;
            }
        }
    }
    None
}

// log|log(y)| turns multiplicative powers into an affine elasticity
// background. Project it away once, then search a dictionary of monomials
// times a translated log. The monomial, log axis and powers are independent.
pub(super) fn nested(x: &Mat, y: &[f64]) -> Option<Expr> {
    let rows: Vec<_> = (0..y.len()).filter(|&r| y[r].is_normal() && (y[r] - 1.).abs() > 0.02).collect();
    let n = rows.len();
    if n < (2 * x.cols() + 6).max(16) {
        return None;
    }
    let raw = axes(x, &rows, false);
    let logs = axes(x, &rows, true);
    let z: Vec<_> = rows.iter().map(|&r| y[r].ln().abs().ln()).collect();
    let d = logs.len() + 1;
    let base = Mat::from_fn(n, d, |r, j| if j == 0 { 1. } else { x[(rows[r], logs[j - 1])].abs().ln() });
    let orth = qr(&base).0.t();
    let mut residual = z.clone();
    project(&orth, &mut residual);
    let energy = dot(&residual, &residual);
    if energy <= 1e-20 * dot(&z, &z) {
        return None;
    }
    let mut profile = vec![0.; n];
    let mut derivative = vec![0.; n];
    let mut wave = vec![0.; n];
    let coordinate = |r: usize, k: usize| if k == 0 { 1. } else { x[(rows[r], raw[k - 1])] };
    let variable = |k: usize| if k == 0 { Expr::one() } else { Expr::sym(raw[k - 1]) };
    for &axis in &raw {
        let lo = x.col_iter(axis).fold(f64::INFINITY, f64::min);
        let span = x.col_iter(axis).fold(f64::NEG_INFINITY, f64::max) - lo;
        for i in 0..=raw.len() {
            for j in 0..=i {
                for (r, v) in wave.iter_mut().enumerate() {
                    *v = coordinate(r, i) * coordinate(r, j);
                }
                for seed in [1., 0.1 * span, span] {
                    let mut h = seed - lo.min(0.);
                    for iteration in 0..14 {
                        for r in 0..n {
                            let v = x[(rows[r], axis)] + h;
                            profile[r] = wave[r] * v.ln();
                            derivative[r] = wave[r] / v;
                        }
                        project(&orth, &mut profile);
                        let ss = dot(&profile, &profile);
                        let k = dot(&profile, &residual) / ss;
                        if !k.is_normal() || (iteration == 0 && k * k * ss < 0.7 * energy) {
                            break;
                        }
                        project(&orth, &mut derivative);
                        axpy(-dot(&derivative, &profile) / ss, &profile, &mut derivative);
                        let step = dot(&residual, &derivative) / (k * dot(&derivative, &derivative));
                        if !step.is_finite() {
                            break;
                        }
                        h += step.max(-0.75 * (lo + h));
                        if step.abs() > 1e-14 * (1. + h.abs() + span) {
                            continue;
                        }
                        if (ss * k * k - energy).abs() > 1e-10 * energy {
                            break;
                        }
                        let mut design = Mat::from_fn(n, d + 1, |r, j| if j < d { base[(r, j)] } else { wave[r] * (x[(rows[r], axis)] + h).ln() });
                        let Some(c) = solve(&mut design, &z) else { break };
                        let mut power = Expr::one();
                        for (&a, &b) in logs.iter().zip(&c[1..d]) {
                            if b.abs() <= 1e-11 {
                                continue;
                            }
                            let t = Expr::sym(a);
                            power = power * if (b - b.round()).abs() < 1e-11 { t.powi(b.round() as i64) } else { t.abs().pow(&constant(b)) };
                        }
                        let sign = ((y[rows[0]] - 1.) * power.eval_at(x.row(rows[0]))).signum();
                        let shift = if h.abs() < 1e-13 * span { 0. } else { h };
                        let arg = constant(c[d]) * variable(i) * variable(j) * (Expr::sym(axis) + constant(shift)).log();
                        let law = (constant(sign * c[0].exp()) * power * arg.exp()).exp();
                        if let Some(e) = replay(x, y, law) {
                            return Some(e);
                        }
                        break;
                    }
                }
            }
        }
    }
    None
}
