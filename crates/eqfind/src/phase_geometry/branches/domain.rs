use super::super::{Expr, Mat, axpy, dot, finish, norm, qr, solve, with_trend};

fn reject(q: &Mat, z: &mut [f64]) {
    for r in q.row_iter() {
        axpy(-dot(r, z), r, z);
    }
}

fn interval(values: impl Iterator<Item = (f64, f64)>) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for (a, b) in values {
        if b > 0. {
            lo = lo.max(-a / b);
        } else if b < 0. {
            hi = hi.min(-a / b);
        } else if a <= 0. {
            return None;
        }
        if lo >= hi {
            return None;
        }
    }
    Some((lo, hi))
}

fn ratio(u: &[f64], v: &[f64], q: &Mat, y: &[f64], gain: f64, g: &mut [f64], dg: &mut [f64]) -> Option<f64> {
    let (lo, hi) = interval(u.iter().copied().zip(v.iter().copied()))?;
    let mut h = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => 0.5 * (lo + hi),
        (true, false) => lo + (0.1 * lo.abs()).max(norm(u) / norm(v)),
        (false, true) => hi - (0.1 * hi.abs()).max(norm(u) / norm(v)),
        _ => return None,
    };
    for step in 0..18 {
        for (i, a) in g.iter_mut().enumerate() {
            let z = u[i] + h * v[i];
            if !(z > 0.) {
                return None;
            }
            *a = z.ln();
            dg[i] = v[i] / z;
        }
        reject(q, g);
        let c = dot(g, g);
        let b = dot(g, y);
        let threshold = if step < 3 { 0.4 } else { 0.85 };
        if !(b * b > threshold * gain * c) {
            return None;
        }
        reject(q, dg);
        axpy(-dot(g, dg) / c, g, dg);
        let delta = dot(dg, y) * c / (dot(dg, dg) * b);
        if !delta.is_finite() {
            return None;
        }
        let next = h + delta.clamp(0.75 * (lo - h), 0.75 * (hi - h));
        if (next - h).abs() <= 4. * f64::EPSILON * h.abs() || step == 17 {
            axpy(-c / b, y, g);
            return (dot(g, g) < 1e-18 * c).then_some(h);
        }
        h = next;
    }
    None
}

fn radical(x: &Mat, y: &[f64], size: f64, u: usize, v: usize, sign: i64) -> Option<Expr> {
    let (lo, hi) = interval(x.row_iter().filter(|r| r[v] != 0.).map(|r| (sign as f64 * r[u] * r[v].signum(), r[v].signum())))?;
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let mut h = 0.5 * (lo + hi);
    let (n, d) = x.shape();
    let pairs: Vec<_> = (0..d).flat_map(|j| (0..=j).map(move |k| (j, k))).collect();
    let m = d + 1 + pairs.len();
    let k = m + d + 1;
    if n < 3 * k {
        return None;
    }
    let mut c = vec![0.; k];
    let mut rhs = vec![0.; n];
    let mut a = Mat::zeros(n, k);
    for iter in 0..14 {
        for (i, r) in x.row_iter().enumerate() {
            let g = (r[v] * (sign as f64 * r[u] + h)).sqrt();
            let b = a.row_mut(i);
            b[..d].copy_from_slice(r);
            b[d] = 1.;
            for (p, &(j, l)) in b[d + 1..m].iter_mut().zip(&pairs) {
                *p = r[j] * r[l];
            }
            for (p, t) in b[m..].iter_mut().zip(r) {
                *p = g * t;
            }
            b[k - 1] = g;
            rhs[i] = y[i] - dot(&b[..k], &c);
            if iter > 0 {
                b[k] = if r[v] == 0. { 0. } else { 0.5 * r[v] * (dot(r, &c[m..m + d]) + c[k - 1]) / g };
            }
        }
        if iter > 0 {
            let e = norm(&rhs) / ((n as f64).sqrt() * size);
            if e < 1e-14 {
                break;
            }
            if !(e < 0.25) {
                return None;
            }
        }
        let step = solve(&mut a, &rhs)?;
        axpy(1., &step[..k], &mut c);
        if iter == 0 {
            a = Mat::zeros(n, k + 1);
        } else {
            h += step[k].clamp(0.75 * (lo - h), 0.75 * (hi - h));
        }
    }
    finish(x, y, size, |num| {
        let root = (Expr::sym(v) * (sign * &Expr::sym(u) + num(h))).sqrt();
        let w = with_trend(Expr::zero(), x, &c[m..], size, num);
        let mut law = with_trend(w * root, x, &c[..=d], size, num);
        for (&(j, l), &p) in pairs.iter().zip(&c[d + 1..m]) {
            if p.abs() * x.row_iter().map(|r| (r[j] * r[l]).abs()).fold(0., f64::max) > 1e-12 * size {
                law = law + num(p) * Expr::sym(j) * Expr::sym(l);
            }
        }
        law
    })
}

fn logarithm(x: &Mat, y: &[f64], size: f64, denominator: Option<usize>) -> Option<Expr> {
    let (n, d) = x.shape();
    let m = d + 1 + usize::from(denominator.is_some());
    let scaled;
    let target = if let Some(axis) = denominator {
        scaled = y.iter().zip(x.col_iter(axis)).map(|(r, t)| r * t * t).collect::<Vec<_>>();
        scaled.as_slice()
    } else {
        y
    };
    let design = Mat::from_fn(n, m, |i, j| match j {
        k if k == d => 1.,
        k if k > d => y[i] * x[(i, denominator.unwrap())],
        _ => x[(i, j)],
    });
    let q = qr(&design).0.t();
    let mut z = target.to_vec();
    reject(&q, &mut z);
    let gain = dot(&z, &z);
    if !(gain > 0.) {
        return None;
    }
    let mut g = vec![0.; n];
    let mut dg = vec![0.; n];
    let mut u = vec![0.; n];
    let mut v = vec![1.; n];
    for i in 0..d {
        if denominator.is_some_and(|axis| axis != i) {
            continue;
        }
        v.fill(1.);
        let depth = if denominator.is_some() { 1 } else { 6 };
        for p in 1..=depth {
            for (a, b) in v.iter_mut().zip(x.col_iter(i)) {
                *a *= b;
            }
            for j in 0..d {
                if j == i {
                    continue;
                }
                for sign in [1i64, -1] {
                    for (t, r) in u.iter_mut().zip(x.col_iter(j)) {
                        *t = sign as f64 * r;
                    }
                    let Some(h) = ratio(&u, &v, &q, &z, gain, &mut g, &mut dg) else { continue };
                    let mut a = Mat::from_fn(n, m + 1, |k, r| if r < m { design[(k, r)] } else { (u[k] + h * v[k]).ln() });
                    let Some(beta) = solve(&mut a, target) else { continue };
                    let scale = if denominator.is_some() { super::median(&target.iter().map(|t| t.abs()).collect::<Vec<_>>()) } else { size };
                    if let Some(law) = finish(x, y, size, |num| {
                        let arg = sign * &Expr::sym(j) + num(h) * Expr::sym(i).powi(p);
                        let top = with_trend(num(beta[m]) * arg.log(), x, &beta[..=d], scale, num);
                        if let Some(axis) = denominator { top / (Expr::sym(axis) * (Expr::sym(axis) - num(beta[d + 1]))) } else { top }
                    }) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64], size: f64) -> Option<Expr> {
    let d = x.cols();
    for v in 0..d {
        if x.col_iter(v).any(|p| p < 0.) && x.col_iter(v).any(|p| p > 0.) {
            for u in 0..d {
                if u == v {
                    continue;
                }
                for sign in [1, -1] {
                    if let Some(law) = radical(x, y, size, u, v, sign) {
                        return Some(law);
                    }
                }
            }
        }
    }
    if !(2..=4).contains(&d) {
        return None;
    }
    if super::max_abs(y) > 12. * size {
        for axis in 0..d {
            if !x.col_iter(axis).any(|t| t == 0.)
                && let Some(law) = logarithm(x, y, size, Some(axis))
            {
                return Some(law);
            }
        }
    }
    logarithm(x, y, size, None)
}
