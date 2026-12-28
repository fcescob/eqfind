use super::*;

fn polynomial(axes: &[Expr], degree: usize) -> Vec<Expr> {
    let mut basis = vec![Expr::one()];
    for (i, u) in axes.iter().enumerate() {
        basis.push(u.clone());
        for (j, v) in axes[..=i].iter().enumerate() {
            basis.push(u * v);
            if degree == 3 {
                basis.extend(axes[..=j].iter().map(|w| u * v * w));
            }
        }
    }
    basis
}

fn bracket(s: &Solver, y: &[f64], roots: &[(usize, Expr)]) -> Option<Expr> {
    let d = s.axes.len();
    if !(3..=6).contains(&d) {
        return None;
    }
    let mut values = vec![0.; y.len()];
    for (i, u) in s.axes.iter().enumerate() {
        for (j, v) in s.axes.iter().enumerate() {
            for (k, root) in roots {
                let a = s.cols.col(*k);
                for sign in [1i64, -1] {
                    for (r, t) in values.iter_mut().enumerate() {
                        *t = (y[r] * s.x[(r, i)] + sign as f64 * s.x[(r, j)]) / a[r].sqrt();
                    }
                    for (l, w) in s.axes.iter().enumerate() {
                        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
                        for (z, t) in values.iter().zip(s.cols.col(l)) {
                            if *t > 0. {
                                lo = lo.max(*z);
                            } else {
                                hi = hi.min(*z);
                            }
                            if hi <= lo {
                                break;
                            }
                        }
                        if !(hi - lo > 0. && hi - lo < 0.08 && lo > 0.) {
                            continue;
                        }
                        let Some((p, q)) = (1..=16i128).find_map(|q| {
                            let p = (lo * lo * q as f64).ceil();
                            (p < hi * hi * q as f64 && p < 1000.).then_some((p as i128, q))
                        }) else {
                            continue;
                        };
                        let gain = Expr::rat(p, q).sqrt();
                        let base = &gain * root - sign * v;
                        let z: Vec<_> = s.cols.eval(&base).into_iter().enumerate().map(|(r, b)| (s.x[(r, l)] / (b - y[r] * s.x[(r, i)])).powi(2)).collect();
                        let h = polynomial(&s.axes, 3);
                        let mut extra = Vec::new();
                        for x in &s.axes {
                            for (j, a) in s.axes.iter().enumerate() {
                                for b in &s.axes[..=j] {
                                    extra.push(x.powi(2) * a * b);
                                }
                            }
                        }
                        if let Some(den) = span::hidden_pair(s, &z, &h, extra) {
                            let law = (base - w / den.sqrt()) / u;
                            if accepts(&s.cols, y, &law) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn scale_join(s: &Solver, y: &[f64], roots: &[(usize, Expr)]) -> Option<Expr> {
    let d = s.axes.len();
    if roots.is_empty() || d > 7 || y.len() < 80 {
        return None;
    }
    for inverse in [false, true] {
        let mut targets = Vec::new();
        for (i, a) in s.axes.iter().enumerate() {
            for (j, b) in s.axes[..i].iter().enumerate() {
                let mut t: Vec<_> = (0..y.len()).map(|r| y[r] - s.x[(r, i)] - s.x[(r, j)]).collect();
                if inverse {
                    if t.iter().any(|v| *v <= 0.) {
                        continue;
                    }
                    for v in &mut t {
                        *v = 1. / (*v * *v);
                    }
                } else {
                    if max_abs(&t) > 40. {
                        continue;
                    }
                    for v in &mut t {
                        *v = v.exp();
                    }
                }
                targets.push((a + b, t));
            }
        }
        if targets.is_empty() {
            continue;
        }
        let mut h = polynomial(&s.axes, 2);
        if inverse {
            h.extend(roots.iter().map(|(_, x)| x.clone()));
            for u in &s.axes {
                for v in &s.axes {
                    if u != v {
                        h.push(u / v);
                    }
                }
            }
        }
        if h.len() + 8 >= y.len() {
            continue;
        }
        let a = Mat::from_cols(&h.iter().map(|e| s.cols.eval(e)).collect::<Vec<_>>());
        if !a.is_finite() {
            continue;
        }
        let probe = directions(&a, h.len()..h.len() + 5);
        let mut inner = vec![0.; y.len()];
        for (_, root) in roots {
            for (i, u) in s.axes.iter().enumerate() {
                for v in &s.axes[..=i] {
                    let factor = if inverse { root * (u * v).powi(2) } else { root * u * v };
                    let g = s.cols.eval(&factor);
                    if g.contains(&0.) {
                        continue;
                    }
                    for j in 0..if inverse { d } else { 1 } {
                        for (base, z) in &targets {
                            for r in 0..y.len() {
                                inner[r] = z[r] / g[r] * if inverse { s.x[(r, j)] } else { 1. };
                            }
                            let tol = norm(&inner) * 1e-8;
                            if !probe.row_iter().all(|row| dot(row, &inner).abs() < tol) {
                                continue;
                            }
                            if let Some(lin) = linear(&s.cols, &inner, &h) {
                                let term = if inverse { (&s.axes[j] / (&factor * lin)).sqrt() } else { (&factor * lin).log() };
                                let law = base + term;
                                if accepts(&s.cols, y, &law) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn positive(s: &Solver, y: &[f64]) -> Option<Expr> {
    let x = s.x;
    let axes = &s.axes;
    if axes.len() <= 3 {
        let h = polynomial(axes, 3);
        for (i, u) in axes.iter().enumerate() {
            for (j, v) in axes.iter().enumerate() {
                if i == j {
                    continue;
                }
                let mut z: Vec<_> = (0..y.len()).map(|r| y[r] / (x[(r, i)].powi(2) * x[(r, j)]) - 1.).collect();
                if !z.iter().all(|v| *v >= 0.) {
                    continue;
                }
                for (a, b) in z.iter_mut().zip(s.cols.col(j)) {
                    *a = *a * *a / b;
                }
                if let Some(p) = linear(&s.cols, &z, &h) {
                    let law = u.powi(2) * v * (Expr::one() + (v * p).sqrt());
                    if accepts(&s.cols, y, &law) {
                        return Some(law);
                    }
                }
            }
        }
    }
    for (i, u) in axes.iter().enumerate() {
        for (j, v) in axes.iter().enumerate() {
            for (k, w) in axes.iter().enumerate() {
                if j == k || !(0..y.len()).all(|r| x[(r, i)].powi(2) + x[(r, j)] - x[(r, k)] >= 0.) {
                    continue;
                }
                let root = (u.powi(2) + v - w).sqrt();
                let h: Vec<_> = axes.iter().cloned().chain(axes.iter().map(|a| a * &root)).collect();
                if let Some(law) = linear(&s.cols, y, &h)
                    && accepts(&s.cols, y, &law)
                {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn nested(s: &Solver, y: &[f64]) -> Option<Expr> {
    let x = s.x;
    let axes = &s.axes;
    if axes.len() > 6 || max_abs(x.as_slice()) > 50. {
        return None;
    }
    let mut targets = Vec::new();
    for (i, u) in axes.iter().enumerate() {
        for (j, v) in axes[..i].iter().enumerate() {
            for (k, w) in axes[..j].iter().enumerate() {
                let r = |t: usize| y[t] - x[(t, i)] - x[(t, j)] - x[(t, k)];
                if (0..y.len()).all(|t| r(t) >= 0.) {
                    targets.push((u + v + w, (0..y.len()).map(|t| r(t).powi(2)).collect::<Vec<_>>()));
                }
            }
        }
    }
    if targets.is_empty() {
        return None;
    }
    let mut h = polynomial(axes, 2);
    let screens: Vec<_> = targets.iter().map(|(_, z)| Screen::new(&s.cols, z, &h)).collect();
    for (i, u) in axes.iter().enumerate() {
        for (j, v) in axes.iter().enumerate() {
            if !(0..y.len()).all(|r| x[(r, i)] + x[(r, j)].exp() > 0.) {
                continue;
            }
            let log = (u + v.exp()).log();
            for a in axes {
                let m = a + &log;
                let mv = s.cols.eval(&m);
                for (k, b) in axes.iter().enumerate() {
                    for (l, c) in axes.iter().enumerate() {
                        if l == k || !(0..y.len()).all(|r| mv[r] / (x[(r, k)] - x[(r, l)]) >= 0.) {
                            continue;
                        }
                        h.push((&m / (b - c)).sqrt());
                        let column = || (0..y.len()).map(|r| (mv[r] / (x[(r, k)] - x[(r, l)])).sqrt());
                        for ((base, z), screen) in targets.iter().zip(&screens) {
                            if screen.as_ref().is_some_and(|s| !s.admits(column())) {
                                continue;
                            }
                            if let Some(lin) = linear(&s.cols, z, &h) {
                                let law = base + lin.sqrt();
                                if accepts(&s.cols, y, &law) {
                                    return Some(law);
                                }
                            }
                        }
                        h.pop();
                    }
                }
            }
        }
    }
    None
}

fn logarithm(s: &Solver, y: &[f64]) -> Option<Expr> {
    let x = s.x;
    let axes = &s.axes;
    for (i, u) in axes.iter().enumerate() {
        if !(0..y.len()).all(|r| y[r] >= x[(r, i)]) {
            continue;
        }
        let z: Vec<_> = (0..y.len()).map(|r| (y[r] - x[(r, i)]).powi(2)).collect();
        let r = (0..y.len()).max_by_key(|&i| z[i].to_bits())?;
        for (j, a) in axes.iter().enumerate() {
            for (k, b) in axes[..j].iter().enumerate() {
                let h = a + b;
                if !(0..y.len()).all(|t| x[(t, j)] + x[(t, k)] > 0.) {
                    continue;
                }
                let h = h.log();
                let v = s.cols.eval(&h);
                for (l, c) in axes.iter().enumerate() {
                    for (m, d) in axes[..=l].iter().enumerate() {
                        for (n, e) in axes.iter().enumerate() {
                            let arg = |t: usize| (x[(t, l)] * x[(t, m)] + x[(t, n)] + v[t]).ln();
                            let k = z[r] / arg(r);
                            if !(k > 0. && (0..y.len()).all(|t| (z[t] - k * arg(t)).abs() < 1e-8 * (1. + z[t]))) {
                                continue;
                            }
                            let law = u + rational(k.sqrt()) * (c * d + e + &h).log().sqrt();
                            if accepts(&s.cols, y, &law) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(s: &Solver, y: &[f64]) -> Option<Expr> {
    let roots: Vec<_> = s.axes.iter().enumerate().filter(|&(i, _)| s.cols.col(i).iter().all(|v| *v > 0.)).map(|(i, u)| (i, u.sqrt())).collect();
    positive(s, y).or_else(|| nested(s, y)).or_else(|| logarithm(s, y)).or_else(|| bracket(s, y, &roots)).or_else(|| scale_join(s, y, &roots))
}
