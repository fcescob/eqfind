use super::super::{Expr, Mat, dot, finish, max_abs, solve, with_trend};
use eqfind_linalg::inv;
use std::f64::consts::PI;

fn interpolate<const R: usize>(
    x: &Mat,
    order: impl Iterator<Item = usize>,
    roots: impl Fn(usize) -> Option<[f64; R]>,
    consistent: impl Fn(usize, f64) -> bool,
) -> Option<Vec<f64>> {
    let d = x.cols();
    let k = d + 1;
    let mut anchors = Vec::with_capacity(k);
    let mut query = Vec::with_capacity(4);
    for i in order {
        if let Some(v) = roots(i) {
            if anchors.len() < k {
                anchors.push((i, v));
            } else {
                query.push(i);
                if query.len() == 4 {
                    break;
                }
            }
        }
    }
    if query.len() < 4 {
        return None;
    }
    let a = Mat::from_fn(k, k, |i, j| if j == d { 1. } else { x[(anchors[i].0, j)] });
    let inverse = inv(&a).ok()?;
    let mut row = vec![0.; k];
    let mut value = vec![0.; k];
    let first = query[0];
    for (j, u) in row.iter_mut().enumerate() {
        *u = inverse[(d, j)] + (0..d).map(|p| x[(first, p)] * inverse[(p, j)]).sum::<f64>();
    }
    for mut code in 0..R.pow(k as u32) {
        for (z, (_, angles)) in value.iter_mut().zip(&anchors) {
            *z = angles[code % R];
            code /= R;
        }
        if !consistent(first, dot(&row, &value)) {
            continue;
        }
        let beta = inverse.matvec(&value);
        if query[1..].iter().all(|&i| consistent(i, dot(x.row(i), &beta[..d]) + beta[d])) {
            return Some(beta);
        }
    }
    None
}

fn folded(x: &Mat, z: &[f64], pivot: usize, sine: bool, order: &[usize]) -> Option<Expr> {
    let u = |i: usize| x[(i, pivot)];
    let phase = |i: usize| z[i].clamp(-1., 1.);
    let test = |i: usize, v: f64| {
        let a = u(i) * v;
        let pred = if sine { a.sin() } else { a.cos() };
        (pred - z[i]).abs() < 1e-7
    };
    let mut beta = if sine {
        interpolate(
            x,
            order.iter().copied(),
            |i| {
                let t = phase(i).asin();
                (u(i) != 0.).then(|| [t / u(i), (PI - t) / u(i), (-PI - t) / u(i)])
            },
            test,
        )?
    } else {
        interpolate(
            x,
            order.iter().copied(),
            |i| {
                let t = phase(i).acos();
                (u(i) != 0.).then(|| [t / u(i), -t / u(i)])
            },
            test,
        )?
    };
    let d = x.cols();
    let mut jac = Mat::zeros(z.len(), d + 1);
    let mut rhs = vec![0.; z.len()];
    for _ in 0..4 {
        for (i, p) in rhs.iter_mut().enumerate() {
            let v = dot(x.row(i), &beta[..d]) + beta[d];
            let (s, c) = (u(i) * v).sin_cos();
            let (pred, g) = if sine { (s, c) } else { (c, -s) };
            *p = z[i] - pred;
            if p.abs() > 0.01 {
                return None;
            }
            let a = jac.row_mut(i);
            for (p, t) in a.iter_mut().zip(x.row(i)) {
                *p = g * u(i) * t;
            }
            a[d] = g * u(i);
        }
        let step = solve(&mut jac, &rhs)?;
        for (p, t) in beta.iter_mut().zip(step) {
            *p += t;
        }
    }
    finish(x, z, 1., |num| {
        let arg = Expr::sym(pivot) * with_trend(Expr::zero(), x, &beta, 1., num);
        if sine { arg.sin() } else { arg.cos() }
    })
}

pub(super) fn wave(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    for axis in 0..=d {
        let w = |i| if axis == d { 1. } else { x[(i, axis)] };
        if !(0..y.len()).all(|i| w(i) != 0. && y[i].abs() <= (1. + 1e-11) * w(i).abs()) {
            continue;
        }
        let z: Vec<_> = y.iter().enumerate().map(|(i, v)| v / w(i)).collect();
        let mean_square = dot(&z, &z) / z.len() as f64;
        if !(0.25..0.75).contains(&mean_square) {
            continue;
        }
        let rows: Vec<_> = x.row_iter().map(|r| 1. + dot(r, r)).collect();
        let mut order: Vec<_> = (0..x.rows()).collect();
        for pivot in 0..d {
            let score = |i| rows[i] * x[(i, pivot)].powi(2);
            let n = d + 6;
            order.select_nth_unstable_by(n, |&i, &j| score(i).total_cmp(&score(j)));
            order[..n].sort_unstable_by(|&i, &j| score(i).total_cmp(&score(j)));
            for sine in [true, false] {
                if let Some(law) = folded(x, &z, pivot, sine, &order) {
                    return Some(if axis == d { law } else { Expr::sym(axis) * law });
                }
            }
        }
    }
    None
}

pub(super) fn square(x: &Mat, y: &[f64], size: f64) -> Option<Expr> {
    let d = x.cols();
    let abs: Vec<_> = y.iter().map(|t| t.sqrt()).collect();
    for j in 0..=d {
        let base = |i| if j == d { 0. } else { x[(i, j)] };
        for a in 0..=d {
            for b in 0..=a {
                if a == d && b != d {
                    continue;
                }
                for &sign in if a == b { &[0i64][..] } else { &[-1, 1] } {
                    for scale in [1i64, -1] {
                        let w = |i| scale as f64 * if a == d { 1. } else { x[(i, a)] + sign as f64 * x[(i, b)] };
                        let roots = |i: usize| {
                            let v = w(i);
                            if v == 0. || abs[i] + base(i).abs() > 7. * v.abs() {
                                return None;
                            }
                            Some([((abs[i] - base(i)) / v).exp(), ((-abs[i] - base(i)) / v).exp()])
                        };
                        let test = |i: usize, v: f64| v > 0. && ((base(i) + w(i) * v.ln()).abs() - abs[i]).abs() < 1e-8 * (1. + abs[i]);
                        let Some(mut beta) = interpolate(x, 0..y.len(), roots, test) else { continue };
                        let mut jac = Mat::zeros(y.len(), d + 1);
                        let mut rhs = vec![0.; y.len()];
                        for _ in 0..4 {
                            for (i, r) in rhs.iter_mut().enumerate() {
                                let t = dot(x.row(i), &beta[..d]) + beta[d];
                                if t <= 0. {
                                    return None;
                                }
                                let f = base(i) + w(i) * t.ln();
                                *r = f.signum() * abs[i] - f;
                                let p = jac.row_mut(i);
                                let g = w(i) / t;
                                for (q, v) in p.iter_mut().zip(x.row(i)) {
                                    *q = g * v;
                                }
                                p[d] = g;
                            }
                            let step = solve(&mut jac, &rhs)?;
                            for (p, c) in beta.iter_mut().zip(step) {
                                *p += c;
                            }
                        }
                        if let Some(law) = finish(x, y, size, |num| {
                            let h = with_trend(Expr::zero(), x, &beta, max_abs(&beta), num);
                            let t = if j == d { Expr::zero() } else { Expr::sym(j) };
                            let p = if a == d { Expr::one() } else { Expr::sym(a) + sign * &Expr::sym(b) };
                            (t + scale * &p * h.log()).powi(2)
                        }) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}
