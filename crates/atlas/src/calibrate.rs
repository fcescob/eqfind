use std::cell::RefCell;

use eqfind_core::linalg::{dot, mean, norm, pairwise_sum, ptp, qr, qr_pivot, solve_triangular};
use eqfind_core::{Expr, Mat};
use eqfind_leaf::numpy::tanh;
use eqfind_optimize::{LsqMethod, LsqOptions, least_squares};

use crate::support::{max, min, sign};
use crate::terms::{Binding, Op, Tree};

fn image(op: Op, a: f64) -> (f64, f64) {
    match op {
        Op::Square => (a * a, 2. * a),
        Op::Cube => (a * a * a, 3. * a * a),
        Op::Sin => (a.sin(), a.cos()),
        Op::Cos => (a.cos(), -a.sin()),
        Op::Exp => {
            let v = a.exp();
            (v, v)
        }
        Op::Log => (a.ln(), 1. / a),
        Op::Logabs => (a.abs().ln(), 1. / a),
        Op::Sqrt => {
            let v = a.sqrt();
            (v, 0.5 / v)
        }
        Op::Root => {
            let v = a.abs().sqrt();
            (v, 0.5 * sign(a) / v)
        }
        Op::Inv => {
            let v = 1. / a;
            (v, -v * v)
        }
        Op::Oneplus => (1. + a, 1.),
        Op::Two => (2. + a, 1.),
        Op::Radial => (1. + a * a, 2. * a),
        Op::Tanh => {
            let v = tanh(a);
            (v, 1. - v * v)
        }
        Op::Atan => (a.atan(), 1. / (1. + a * a)),
        Op::Reciproot => {
            let v = 1. / (1. + a * a).sqrt();
            (v, -a * v.powf(3.))
        }
        Op::Add | Op::Sub | Op::Mul | Op::Div => unreachable!("binary operation applied to one argument"),
    }
}

struct Jet {
    value: Vec<f64>,
    grad: Vec<f64>,
}

fn jet(tree: &Tree, inputs: &[&[f64]], p: &[f64]) -> Option<Jet> {
    let n = inputs[0].len();
    let width = 2 * inputs.len();
    let leaves: Vec<Jet> = inputs
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let mut grad = vec![0.; n * width];
            for (r, &v) in x.iter().enumerate() {
                grad[r * width + 2 * i] = v;
                grad[r * width + 2 * i + 1] = 1.;
            }
            Jet { value: x.iter().map(|v| p[2 * i] * v + p[2 * i + 1]).collect(), grad }
        })
        .collect();
    let mut done: Vec<(&Tree, Jet)> = Vec::new();
    for node in tree.nodes() {
        if done.iter().any(|(k, _)| *k == node) {
            continue;
        }
        let get = |t: &Tree| match t {
            Tree::Slot(i) => &leaves[*i],
            _ => &done.iter().find(|(k, _)| *k == t).expect("children precede parents").1,
        };
        let mut value = vec![0.; n];
        let mut grad = vec![0.; n * width];
        match node {
            Tree::Unary(op, a) => {
                let a = get(a);
                for r in 0..n {
                    let (v, g) = image(*op, a.value[r]);
                    value[r] = v;
                    for (dst, &da) in grad[r * width..(r + 1) * width].iter_mut().zip(&a.grad[r * width..]) {
                        *dst = da * g;
                    }
                }
            }
            Tree::Binary(op, a, b) => {
                let (a, b) = (get(a), get(b));
                for r in 0..n {
                    let (av, bv) = (a.value[r], b.value[r]);
                    let v = op.binary(av, bv);
                    value[r] = v;
                    let (da, db) = (&a.grad[r * width..(r + 1) * width], &b.grad[r * width..(r + 1) * width]);
                    let dst = &mut grad[r * width..(r + 1) * width];
                    for k in 0..width {
                        dst[k] = match op {
                            Op::Mul => da[k] * bv + db[k] * av,
                            Op::Div => (da[k] - v * db[k]) / bv,
                            Op::Add => da[k] + db[k],
                            _ => da[k] - db[k],
                        };
                    }
                }
            }
            Tree::Slot(_) => unreachable!("slots are not operations"),
        }
        if !value.iter().all(|v| v.is_finite()) || !grad.iter().all(|v| v.is_finite()) {
            return None;
        }
        done.push((node, Jet { value, grad }));
    }
    done.pop().map(|(_, jet)| jet)
}

struct Iterate {
    diff: Vec<f64>,
    jac: Mat,
    c: Mat,
    beta: Vec<f64>,
}

fn project_off(a: &mut Mat, q: &Mat) {
    let coefficients = q.t_matmul(a);
    let fitted = q.matmul(&coefficients);
    for (dst, f) in a.as_mut_slice().iter_mut().zip(fitted.as_slice()) {
        *dst -= f;
    }
}

fn solve_upper(t: &Mat, b: &[f64]) -> Option<Vec<f64>> {
    solve_triangular(t, b, false, false).ok()
}

pub(crate) fn tune(x: &[&[f64]], live: &[usize], binding: &Binding, y: &[f64]) -> Option<(Binding, Expr)> {
    if !binding.tree.nodes().iter().any(|t| t.op().is_some_and(|op| !op.is_binary() || op == Op::Div)) {
        return None;
    }
    let n = y.len();
    let k = live.len();
    if k > 7 || n < 96 || ptp(y) == 0. {
        return None;
    }
    let mut radii = Vec::with_capacity(k);
    for &i in live {
        radii.push(max(&x[i].iter().map(|v| v.abs()).collect::<Vec<_>>()));
    }
    if radii.contains(&0.) || !radii.iter().all(|r| r.is_finite()) {
        return None;
    }
    let total = |v: &[f64]| if k == 1 { pairwise_sum(v) } else { v.iter().fold(0., |s, a| s + a) };
    let mut centers = Vec::with_capacity(k);
    let mut scales = Vec::with_capacity(k);
    let mut u: Vec<Vec<f64>> = Vec::with_capacity(k);
    for (&i, &radius) in live.iter().zip(&radii) {
        let column: Vec<f64> = x[i].iter().map(|v| v / radius).collect();
        let center = total(&column) / n as f64;
        let squares: Vec<f64> = column.iter().map(|v| (v - center) * (v - center)).collect();
        let scale = (total(&squares) / n as f64).sqrt();
        centers.push(center);
        scales.push(scale);
        u.push(column);
    }
    if scales.iter().any(|s| *s < 1e-10) {
        return None;
    }
    for ((column, &center), &scale) in u.iter_mut().zip(&centers).zip(&scales) {
        column.iter_mut().for_each(|v| *v = (*v - center) / scale);
    }
    let pairs: Vec<(usize, usize)> = (0..k).flat_map(|i| (i..k).map(move |j| (i, j))).collect();
    let d = Mat::from_fn(n, k + 1, |r, c| if c == 0 { 1. } else { u[c - 1][r] });
    let width = 1 + k + pairs.len();
    let b = Mat::from_fn(n, width, |r, c| {
        if c <= k {
            d[(r, c)]
        } else {
            let (i, j) = pairs[c - k - 1];
            u[i][r] * u[j][r]
        }
    });
    let (q, s, perm) = qr_pivot(&b);
    let rank = (0..s.rows().min(s.cols())).filter(|&j| s[(j, j)].abs() > s[(0, 0)].abs() * 1e-9).count();
    let q = Mat::from_fn(n, rank, |r, c| q[(r, c)]);
    let peak = y.iter().fold(f64::NEG_INFINITY, |m, v| if v.abs() > m { v.abs() } else { m });
    let mut t: Vec<f64> = y.iter().map(|v| v / peak).collect();
    let center = mean(&t);
    t.iter_mut().for_each(|v| *v -= center);
    let size = norm(&t);
    if size == 0. {
        return None;
    }
    t.iter_mut().for_each(|v| *v /= size);
    let fitted = q.matvec(&q.tmatvec(&t));
    let residual: Vec<f64> = t.iter().zip(&fitted).map(|(a, f)| a - f).collect();
    if norm(&residual) < 1e-8 {
        return None;
    }
    let inputs: Vec<&[f64]> = binding.operands.iter().map(|&i| x[i]).collect();
    if inputs.iter().any(|c| max(&c.iter().map(|v| v.abs()).collect::<Vec<_>>()) > 1e8) {
        return None;
    }
    let seed: Vec<f64> = inputs.iter().flat_map(|_| [1., 0.]).collect();

    let evaluate = |p: &[f64]| -> Option<Iterate> {
        let Jet { value: z, grad } = jet(&binding.tree, &inputs, p)?;
        if max(&z.iter().map(|v| v.abs()).collect::<Vec<_>>()) > 1e10 || ptp(&z) == 0. {
            return None;
        }
        let c = Mat::from_fn(n, k + 2, |r, col| if col <= k { d[(r, col)] * z[r] } else { z[r] * z[r] });
        let mut a = c.clone();
        project_off(&mut a, &q);
        let (r, tri) = qr(&a);
        let diagonal: Vec<f64> = (0..k + 2).map(|j| tri[(j, j)].abs()).collect();
        let largest = max(&tri.as_slice().iter().map(|v| v.abs()).collect::<Vec<_>>());
        let unit = if largest > 1. { largest } else { 1. };
        if min(&diagonal) < 1e-10 * unit {
            return None;
        }
        let beta = solve_upper(&tri, &r.tmatvec(&residual))?;
        let diff: Vec<f64> = a.matvec(&beta).iter().zip(&residual).map(|(f, e)| f - e).collect();
        let params = seed.len();
        let mut jac = Mat::zeros(n, params);
        for row in 0..n {
            let factor = dot(d.row(row), &beta[..k + 1]) + 2. * beta[k + 1] * z[row];
            for (dst, g) in jac.row_mut(row).iter_mut().zip(&grad[row * params..(row + 1) * params]) {
                *dst = factor * g;
            }
        }
        let first = q.matmul(&q.t_matmul(&jac));
        let second = r.matmul(&r.t_matmul(&jac));
        for ((dst, f), g) in jac.as_mut_slice().iter_mut().zip(first.as_slice()).zip(second.as_slice()) {
            *dst -= f + g;
        }
        if !jac.is_finite() || !diff.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(Iterate { diff, jac, c, beta })
    };

    let zero = evaluate(&seed)?;
    if dot(&zero.diff, &zero.diff) > 0.18 * dot(&residual, &residual) {
        return None;
    }
    let last: RefCell<Option<(Vec<f64>, Iterate)>> = RefCell::new(Some((seed.clone(), zero)));
    let objective = |p: &[f64]| -> Vec<f64> {
        if let Some((at, iterate)) = last.borrow().as_ref()
            && at == p
        {
            return iterate.diff.clone();
        }
        match evaluate(p) {
            Some(iterate) => {
                let diff = iterate.diff.clone();
                *last.borrow_mut() = Some((p.to_vec(), iterate));
                diff
            }
            None => vec![2.; n],
        }
    };
    let jacobian = |p: &[f64]| -> Mat {
        if let Some((at, iterate)) = last.borrow().as_ref()
            && at == p
        {
            return iterate.jac.clone();
        }
        evaluate(p).map_or_else(|| Mat::filled(n, seed.len(), f64::NAN), |iterate| iterate.jac)
    };
    let options = LsqOptions {
        jac: Some(Box::new(jacobian)),
        method: LsqMethod::Lm,
        ftol: Some(1e-12),
        xtol: Some(1e-13),
        gtol: Some(1e-13),
        max_nfev: Some(28),
        ..LsqOptions::default()
    };
    let solution = least_squares(objective, &seed, &options).ok()?;
    let converged = solution.cost < 1e-19;
    if !converged {
        return None;
    }
    let Iterate { c, beta, .. } = evaluate(&solution.x)?;
    let explained = c.matvec(&beta);
    let rest: Vec<f64> = t.iter().zip(&explained).map(|(a, f)| a - f).collect();
    let corner = Mat::from_fn(rank, rank, |i, j| s[(i, j)]);
    let pivoted = solve_upper(&corner, &q.tmatvec(&rest))?;
    let mut coeff = vec![0.; width + k + 2];
    for (&j, &v) in perm.iter().zip(&pivoted) {
        coeff[j] = v;
    }
    coeff[width..].copy_from_slice(&beta);
    let active: Vec<usize> = (0..coeff.len()).filter(|&j| coeff[j].abs() > 2e-10).collect();
    if active.len() > 16 || !active.iter().any(|&j| j >= width) {
        return None;
    }
    let parameters: Vec<(f64, f64)> = solution.x.as_chunks::<2>().0.iter().map(|ab| (ab[0], ab[1])).collect();
    let letter = Binding { tree: binding.tree.clone(), operands: binding.operands.clone(), parameters: Some(parameters) };
    let names = Expr::inputs(k + 1);
    let z = &names[k];
    let old: Vec<Expr> = (0..k).map(|i| &(&names[i] - &Expr::float(centers[i] * radii[i])) / &Expr::float(scales[i] * radii[i])).collect();
    let mut basis: Vec<Expr> = vec![Expr::one()];
    basis.extend(old.iter().cloned());
    basis.extend(pairs.iter().map(|&(i, j)| &old[i] * &old[j]));
    basis.push(z.clone());
    basis.extend(old.iter().map(|v| v * z));
    basis.push(z * z);
    let reader = Expr::sum(active.iter().map(|&j| &Expr::float(coeff[j]) * &basis[j]));
    Some((letter, &Expr::float(mean(y)) + &(&Expr::float(size * peak) * &reader)))
}
