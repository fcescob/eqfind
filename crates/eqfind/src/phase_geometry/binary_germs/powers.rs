use super::{Expr, Pair, dot, fit, norm, num, project};

fn module(p: &Pair<'_>) -> Option<Expr> {
    if !p.b.iter().all(|&b| b > 0.) {
        return None;
    }
    let t: Vec<_> = p.a.iter().zip(p.b).map(|(&a, &b)| b.powf(a)).collect();
    let n = p.y.len();
    for inv in [false, true] {
        for clear in [false, true] {
            let solve_at = |shift: f64| {
                project(n, |i| {
                    let (a, b, y) = (p.a[i], p.b[i], p.y[i]);
                    let target = (if inv { y.recip() } else { y }) * (if clear { b } else { 1. });
                    let w = 1. / (target.abs() + 1e-5 * if inv { p.scale.recip() } else { p.scale });
                    let u = a - shift;
                    let f = t[i] * w;
                    (target * w, [w, w * a, w * b, f, f * u, f * u * u, f * u * u * u])
                })
            };
            let Some((mut c, loss)) = solve_at(0.) else { continue };
            if loss > 1e-16 {
                continue;
            }
            let mut shift = 0.;
            if c[6].abs() > 1e-12 {
                let root = -c[5] / (3. * c[6]);
                if root.is_finite()
                    && let Some((v, e)) = solve_at(root)
                    && e < loss
                {
                    shift = root;
                    c = v;
                }
            }
            let (a, b) = p.vars();
            let u = a.clone() - num(shift);
            let poly = Expr::sum((0..4).map(|i| num(c[i + 3]) * u.powi(i as i64)));
            let mut law = num(c[0]) + num(c[1]) * a.clone() + num(c[2]) * b.clone() + poly * b.pow(&a);
            if clear {
                law = law / b;
            }
            if inv {
                law = law.recip();
            }
            if let Some(e) = p.replay(law) {
                return Some(e);
            }
        }
    }
    None
}

fn sidebands(p: &Pair<'_>) -> Option<Expr> {
    let l: Vec<_> = p.a.iter().map(|a| a.ln()).collect();
    let mut best = 0.02;
    let mut seed = None;
    for trend in [0., 1., -1.] {
        if p.a.iter().zip(p.y).any(|(&a, &y)| y <= trend * a) {
            continue;
        }
        let z: Vec<_> = p.a.iter().zip(p.y).map(|(&a, &y)| (y - trend * a).ln()).collect();
        for power in 1..=4 {
            let phase: Vec<_> = p.a.iter().map(|a| a.powi(power).sin_cos()).collect();
            let Some(([u, v, r, s, t, w], loss)) = project(z.len(), |i| {
                let (f, g) = phase[i];
                let l = l[i];
                (z[i], [1., l, f, g, l * f, l * g])
            }) else {
                continue;
            };
            if loss < best {
                best = loss;
                seed = Some((power, [u, v, r, s, t, w, 1., trend]));
            }
        }
    }
    let (power, state) = seed?;
    let [u, v, r, s, t, w, omega, trend] = fit(p.y.len(), 9, state, |i, [u, v, r, s, t, w, omega, trend]| {
        let a = p.a[i];
        let h = a.powi(power);
        let (f, g) = (omega * h).sin_cos();
        let l = l[i];
        let rem = p.y[i] - trend * a;
        let (b, c) = (r + t * l, s + w * l);
        (rem.ln() - u - v * l - b * f - c * g, [1., l, f, g, l * f, l * g, h * (b * g - c * f), a / rem])
    })?;
    let a = Expr::sym(p.axis);
    let h = num(omega) * a.powi(i64::from(power));
    let base = num(u) + num(r) * h.sin() + num(s) * h.cos();
    let expo = num(v) + num(t) * h.sin() + num(w) * h.cos();
    p.replay(num(trend) * a.clone() + (base + expo * a.log()).exp())
}

fn reject(z: &mut [f64], q: &[f64]) {
    let v = dot(q, z);
    for (t, u) in z.iter_mut().zip(q) {
        *t -= v * u;
    }
}

fn normalize(z: &mut [f64]) -> Option<()> {
    let v = norm(z);
    if !v.is_normal() {
        return None;
    }
    for t in z {
        *t /= v;
    }
    Some(())
}

fn quadratic(p: &Pair<'_>) -> Option<Expr> {
    if p.b.contains(&0.) || p.y.iter().any(|&y| y <= 0. || y == 1.) {
        return None;
    }
    let n = p.y.len();
    let e: Vec<_> = p.a.iter().zip(p.y).map(|(a, y)| a.ln() / y.ln()).collect();
    let w: Vec<_> = e.iter().map(|&v| 1. / (1. + v * v)).collect();
    let mut q = w.clone();
    normalize(&mut q)?;
    let mut r: Vec<_> = w.iter().zip(&e).map(|(w, t)| w * t).collect();
    reject(&mut r, &q);
    normalize(&mut r)?;
    let mut z: Vec<_> = w.iter().zip(&e).map(|(w, t)| w * t * t).collect();
    reject(&mut z, &q);
    reject(&mut z, &r);
    let mut best = vec![0.; n];
    let mut tmp = vec![0.; n];
    let mut selected = vec![0.; n];
    let mut indices = [(0, 0); 2];
    for k in 0..2 {
        let mut score = 0.;
        for i in -2..=8 {
            for j in -4..=4 {
                if (i, j) == (0, 0) || (i, j) == indices[0] {
                    continue;
                }
                for (m, t) in tmp.iter_mut().enumerate() {
                    *t = w[m] * p.a[m].powi(i) * p.b[m].powi(j);
                }
                reject(&mut tmp, &q);
                reject(&mut tmp, &r);
                if k != 0 {
                    reject(&mut tmp, &selected);
                }
                let value = dot(&z, &tmp).abs() / norm(&tmp);
                if value > score {
                    score = value;
                    std::mem::swap(&mut tmp, &mut best);
                    indices[k] = (i, j);
                }
            }
        }
        if score < 0.5 * norm(&z) {
            return None;
        }
        if k == 0 {
            std::mem::swap(&mut best, &mut selected);
            normalize(&mut selected)?;
            reject(&mut z, &selected);
            if norm(&z) < 1e-10 * score {
                break;
            }
        }
    }
    let [(i, j), (k, l)] = indices;
    let ([c, h, u, v], loss) = if (k, l) == (0, 0) {
        let ([c, h, u], loss) = project(n, |m| {
            let (w, t, a, b) = (w[m], e[m], p.a[m], p.b[m]);
            (w * t * t, [w, w * t, w * a.powi(i) * b.powi(j)])
        })?;
        ([c, h, u, 0.], loss)
    } else {
        project(n, |m| {
            let (w, t, a, b) = (w[m], e[m], p.a[m], p.b[m]);
            (w * t * t, [w, w * t, w * a.powi(i) * b.powi(j), w * a.powi(k) * b.powi(l)])
        })?
    };
    if loss > 1e-20 {
        return None;
    }
    let (a, b) = p.vars();
    let term = |i, j| a.powi(i64::from(i)) * b.powi(i64::from(j));
    let shift = h / 2.;
    let root = (num(c + shift * shift) + num(u) * term(i, j) + num(v) * term(k, l)).sqrt();
    [1., -1.].into_iter().find_map(|sign| p.replay(a.pow(&(num(shift) + num(sign) * root.clone()).recip())))
}

pub(super) fn propose(p: &Pair<'_>, smooth: bool) -> Option<Expr> {
    module(p).or_else(|| {
        if p.a.iter().any(|&a| a <= 0.) {
            return None;
        }
        if smooth && let Some(e) = sidebands(p) {
            return Some(e);
        }
        quadratic(p)
    })
}
