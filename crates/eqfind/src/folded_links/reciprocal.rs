use super::*;

pub(super) struct Trend {
    pub(super) loss: f64,
    axis: usize,
    slope: f64,
    center: f64,
}

pub(super) fn scatter(x: &Mat, y: &[f64], j: usize, order: &[usize]) -> Option<Trend> {
    let n = order.len();
    let mut work = Vec::with_capacity(n);
    for (&a, &b) in order.iter().zip(&order[n.div_ceil(2)..]) {
        let dx = x[(b, j)] - x[(a, j)];
        if dx != 0. {
            work.push((y[b] - y[a]) / dx);
        }
    }
    if work.len() < n / 5 {
        return None;
    }
    let slope = median(&work);
    work.clear();
    work.extend(y.iter().zip(x.row_iter()).map(|(&v, r)| v - slope * r[j]));
    let center = median(&work);
    for t in &mut work {
        *t = (*t - center).abs();
    }
    Some(Trend { loss: median(&work), axis: j, slope, center })
}

pub(super) fn search(x: &Mat, y: &[f64], trend: Trend) -> Option<Expr> {
    let Trend { loss, axis: z, slope, center } = trend;
    let middle = median(y);
    let spread = median(&y.iter().map(|t| (t - middle).abs()).collect::<Vec<_>>());
    if !(loss < 0.42 * spread) {
        return None;
    }
    let n = x.rows();
    let d = x.cols();
    let mut peaks = vec![0f64; d + 1];
    for row in x.row_iter() {
        for (p, t) in peaks.iter_mut().zip(row) {
            *p = p.max(t.abs());
        }
    }
    peaks[d] = 1.;
    let at = |i: usize, j: usize| if j == d { 1. } else { x[(i, j)] / peaks[j] };
    let mut relevance = vec![0.; d + 1];
    let mut axes = Vec::new();
    for j in 0..d {
        if peaks[j] == 0. {
            continue;
        }
        let (mut raw, mut residual) = (0., 0.);
        for (i, &v) in y.iter().enumerate() {
            raw += at(i, j) * (v - middle).signum();
            residual += at(i, j) * (v - center - slope * x[(i, z)]).signum();
        }
        relevance[j] = raw.abs().max(residual.abs()) / n as f64;
        axes.push(j);
    }
    axes.sort_unstable_by(|&a, &b| relevance[b].total_cmp(&relevance[a]));
    let mut domains = Vec::new();
    for u in 0..=d {
        for v in 0..=d {
            if u == v || peaks[u] == 0. || peaks[v] == 0. {
                continue;
            }
            for sign in [1., -1.] {
                let (mut lo, mut hi) = (-1f64, 1f64);
                for i in 0..n {
                    let (p, q) = (sign * at(i, u), at(i, v));
                    if q > 0. {
                        lo = lo.max(-p / q);
                    } else if q < 0. {
                        hi = hi.min(-p / q);
                    } else if p <= 0. {
                        hi = lo;
                    }
                    if lo >= hi {
                        break;
                    }
                }
                if lo < hi {
                    let priority = if u == d || v == d { 3. - relevance[u.min(v)] } else { hi - lo };
                    domains.push((priority, hi - lo, u, v, sign, lo));
                }
            }
        }
    }
    domains.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    let mut design = Mat::zeros(n, 8);
    let mut rhs = vec![0.; n];
    for &(_, width, u, v, sign, lo) in domains.iter().take(6) {
        let arg = |i, r| sign * at(i, u) + r * at(i, v);
        for f in [0.5, 0.12, 0.88] {
            let r = lo + f * width;
            for i in 0..n {
                let l = arg(i, r).ln();
                let t = x[(i, z)];
                design.row_mut(i).copy_from_slice(&[-y[i], 0., 1., 0., l, t, 0., t * l]);
                rhs[i] = y[i] * l;
            }
            for &w in axes.iter().take(6) {
                for i in 0..n {
                    let s = x[(i, w)];
                    let row = design.row_mut(i);
                    row[1] = -y[i] * s;
                    row[3] = s;
                    row[6] = row[5] * s;
                }
                let Ok(fit) = lstsq_gelsy(&design, &rhs, Some(1e-12)) else { continue };
                let &[c, dw, k, _, b, _, _, a] = fit.x.as_slice() else { continue };
                let e = (k - b * c).recip();
                if !e.is_finite() {
                    continue;
                }
                let start = [a, b, c * e, dw * e, e, r];
                let eval = |i: usize, [a, b, c, dw, e, r]: [f64; 6]| {
                    let (t, s) = (x[(i, z)], x[(i, w)]);
                    let num = y[i] - a * t - b;
                    let h = arg(i, r);
                    let l = h.ln();
                    let den = c + dw * s + e * l;
                    (num * den - 1., [-t * den, -den, num, s * num, l * num, e * num * at(i, v) / h])
                };
                if (0..n).filter(|&i| eval(i, start).0.abs() < 1.).count() <= n / 2 {
                    continue;
                }
                let Some([a, b, c, dw, e, r]) = polish(n, start, eval) else { continue };
                if (0..n).any(|i| !(eval(i, [a, b, c, dw, e, r]).0.abs() < 1e-8)) {
                    continue;
                }
                let unit = |j| if j == d { Expr::one() } else { Expr::sym(j) };
                let log = (constant(sign / peaks[u]) * unit(u) + constant(r / peaks[v]) * unit(v)).log();
                let den = constant(c) + constant(dw) * Expr::sym(w) + constant(e) * log;
                let law = constant(a) * Expr::sym(z) + sparse(b, ptp(y)) + den.powi(-1);
                if let Some(e) = accepted(law, x, y) {
                    return Some(e);
                }
            }
        }
    }
    None
}
