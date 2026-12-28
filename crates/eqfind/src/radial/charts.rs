use super::*;

pub(super) fn shifted(panel: &Panel) -> Option<Expr> {
    let y = panel.y;
    let cols = &panel.cols;
    let center = mean(y);
    let unit = y.iter().fold(0_f64, |a, v| a.max((v - center).abs()));
    if !(unit > 0. && unit.is_finite()) {
        return None;
    }
    let z: Vec<_> = y.iter().map(|v| (v - center) / unit).collect();
    let n = y.len().min(32);
    let square: Vec<_> = z[..n].iter().map(|v| v * v).collect();
    let mut basis = Vec::new();
    for i in 0..cols.dimension() {
        let m = mean(cols.col(i));
        let mut a: Vec<_> = cols.col(i).iter().map(|x| x - m).collect();
        let s = max_abs(&a);
        if s > 0. {
            for v in &mut a {
                *v /= s;
            }
            basis.push(Coordinate { index: i, center: m, scale: s, values: a });
        }
    }
    let mut design = Mat::zeros(n, 11);
    for (j, v) in basis.iter().enumerate() {
        for u in &basis[..j] {
            for (k, row) in design.as_mut_slice().as_chunks_mut::<11>().0.iter_mut().enumerate() {
                let a = u.values[k];
                let b = v.values[k];
                let t = z[k];
                row.copy_from_slice(&[1., a, b, a * b, t, t * a, t * b, t * a * b, t * t * a, t * t * b, t * t * a * b]);
            }
            let Some(beta) = solve(&design, &square) else { continue };
            let s = 0.5 * beta[4];
            if design.row_iter().zip(&square).all(|(row, t)| (dot(row, &beta) - t).abs() < 1e-7)
                && let Some(law) = inverse(panel, &z, s, u, v)
            {
                return Some(law);
            }
        }
    }
    None
}

struct Coordinate {
    index: usize,
    center: f64,
    scale: f64,
    values: Vec<f64>,
}

fn inverse(panel: &Panel, z: &[f64], mut s: f64, u: &Coordinate, v: &Coordinate) -> Option<Expr> {
    let mut a = Mat::from_fn(z.len(), 5, |k, j| [1., u.values[k], v.values[k], u.values[k] * v.values[k], 0.][j]);
    let mut b = vec![0.; z.len()];
    let mut c = Vec::new();
    for _ in 0..4 {
        for (i, &t) in z.iter().enumerate() {
            let r = 1. / (t - s);
            b[i] = r * r;
            a[(i, 4)] = r * b[i];
        }
        c = solve(&a, &b)?;
        s -= 0.5 * c[4];
    }
    let cross = c[3] / (u.scale * v.scale);
    let x = c[1] / u.scale - cross * v.center;
    let y = c[2] / v.scale - cross * u.center;
    let terms = [c[0] - x * u.center - y * v.center - cross * u.center * v.center, x, y, cross];
    let size = max_abs(&terms);
    if !(size > 0. && size.is_finite()) {
        return None;
    }
    for simple in [true, false] {
        let [a, b, c, d] = terms.map(|t| {
            let r = t / size;
            if simple
                && let Some(q) = limit_denominator(r, 128)
                && (q.to_f64() - r).abs() < 1e-9
            {
                return Expr::num(Num::Rat(q));
            }
            number(r)
        });
        let x = Expr::sym(u.index);
        let y = Expr::sym(v.index);
        let p = a + b * &x + c * &y + d * x * y;
        if p.is_zero() {
            continue;
        }
        let root = Expr::one() / p.sqrt();
        let Some(values) = predict(&root, &panel.cols) else { continue };
        let design = Mat::from_fn(z.len(), 2, |i, j| if j == 0 { 1. } else { values[i] });
        if let Some(coeff) = solve(&design, panel.y) {
            let law = number(coeff[0]) + number(coeff[1]) * root;
            if panel.accepts(&law) {
                return Some(law);
            }
        }
    }
    None
}

pub(super) fn affine(panel: &Panel, trend: &Trend) -> Option<Expr> {
    let cols = &panel.cols;
    let t = trend.axis.u;
    let s = max_abs(cols.col(t));
    let mut axes: Vec<_> = trend.b.iter().enumerate().filter_map(|(j, &e)| ((e - e.round()).abs() > 0.06).then_some(j)).collect();
    if axes.len() != 2 || (trend.b[axes[0]].abs() - trend.b[axes[1]].abs()).abs() > 0.04 {
        return None;
    }
    let mut exponents = trend.b.clone();
    for &j in &axes {
        exponents[j] = 0.;
    }
    let powers: Vec<_> = exponents.into_iter().map(power).collect::<Option<_>>()?;
    let m = panel.carrier(&powers);
    let mv = predict(&m, cols)?;
    let mut w: Vec<_> = panel.y.iter().zip(mv).map(|(y, x)| y / x).collect();
    let unit = max_abs(&w);
    for v in &mut w {
        *v /= unit;
    }
    for _ in 0..2 {
        axes.reverse();
        let (j, k) = (axes[0], axes[1]);
        let ratio = trend.b[j] * trend.b[k] < 0.;
        let h: Vec<_> = cols.col(j).iter().zip(cols.col(k)).map(|(x, y)| if ratio { x / y } else { x * y }).collect();
        let scale = max_abs(&h);
        let design = Mat::from_fn(w.len(), 7, |i, p| {
            let z = cols.col(t)[i] / s;
            let a = h[i] / scale;
            [1., z, z * z, a, z * a, z * z * a, -w[i] * z][p]
        });
        if let Some(c) = solve(&design, &w)
            && design.row_iter().zip(&w).all(|(r, y)| (dot(r, &c) - y).abs() < 1e-11)
        {
            let x = Expr::sym(t);
            let h = if ratio { Expr::sym(j) / Expr::sym(k) } else { Expr::sym(j) * Expr::sym(k) };
            let factors = [unit, unit / s, unit / (s * s), unit / scale, unit / (scale * s), unit / (scale * s * s), 1. / s];
            let mut coeff = std::array::from_fn::<_, 7, _>(|i| c[i] * factors[i]);
            if !all_finite(&coeff) || !all_finite(&factors) || factors.contains(&0.) {
                continue;
            }
            for sparse in [true, false] {
                if sparse {
                    let mut free = Vec::new();
                    let mut rhs = w.clone();
                    for (i, a) in coeff.iter_mut().enumerate() {
                        if let Some(q) = limit_denominator(*a, 128)
                            && (q.to_f64() - *a).abs() <= 1e-9 * factors[i]
                        {
                            *a = q.to_f64();
                            for (v, row) in rhs.iter_mut().zip(design.row_iter()) {
                                *v -= row[i] * (*a / factors[i]);
                            }
                        } else {
                            free.push(i);
                        }
                    }
                    if !free.is_empty() {
                        let Some(fit) = solve(&design.select_cols(&free), &rhs) else { continue };
                        for (i, g) in free.into_iter().zip(fit) {
                            coeff[i] = g * factors[i];
                        }
                    }
                } else {
                    coeff = std::array::from_fn(|i| c[i] * factors[i]);
                }
                if !all_finite(&coeff) {
                    continue;
                }
                let poly = |k: usize| Expr::sum((0..3).map(|p| number(coeff[k + p]) * x.powi(p as i64)));
                let law = &m * (poly(0) + &h * poly(3)) / (Expr::one() + number(coeff[6]) * &x);
                if panel.accepts(&law) {
                    return Some(law);
                }
            }
        }
        if !ratio {
            break;
        }
    }
    None
}

pub(super) fn binomial(panel: &Panel, logs: &Logs) -> Option<Expr> {
    let (n, d) = (logs.x.rows(), logs.x.cols());
    let unit = max_abs(panel.y);
    let y: Vec<_> = panel.y.iter().map(|v| v / unit).collect();
    let a = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { logs.x[(i, j)] });
    let mut v = solve(&a, &y)?;
    let mut h = vec![0.; d];
    let mut k = 0.;
    let mut jac = Mat::zeros(n, 2 * d + 2);
    let mut rhs = vec![0.; n];
    let mut last = 0.4 * norm(&y);
    for _ in 0..10 {
        for (i, row) in jac.as_mut_slice().chunks_exact_mut(2 * d + 2).enumerate() {
            let t = dot(a.row(i), &v);
            let z: f64 = k * t * t;
            if z.abs() > 100. {
                return None;
            }
            let (s, c, g) = if z.abs() < 1e-4 {
                (1. + z * (1. / 6. + z * (1. / 120. + z / 5040.)), 1. + z * (0.5 + z * (1. / 24. + z / 720.)), 1. / 6. + z * (1. / 60. + z / 1680.))
            } else {
                let u = z.abs().sqrt();
                let (s, c) = if z > 0. { (u.sinh() / u, u.cosh()) } else { (u.sin() / u, u.cos()) };
                (s, c, (c - s) / (2. * z))
            };
            let e = dot(logs.x.row(i), &h).exp();
            let p = e * t * s;
            rhs[i] = y[i] - p;
            for j in 0..d {
                row[j] = e * c * logs.x[(i, j)];
                row[d + 1 + j] = p * logs.x[(i, j)];
            }
            row[d] = e * c;
            row[2 * d + 1] = e * t * t * t * g;
        }
        let err = norm(&rhs);
        if err >= last {
            return None;
        }
        if err < 1e-9 && k > 0. {
            let term = |sign: f64| {
                let powers: Vec<_> = (0..d).map(|j| power((h[j] + sign * k.sqrt() * v[j]) / logs.scale[j])).collect::<Option<_>>()?;
                Some(panel.carrier(&powers))
            };
            let (a, b) = (term(1.)?, term(-1.)?);
            let mut values = [predict(&a, &panel.cols)?, predict(&b, &panel.cols)?];
            let sizes = values.each_ref().map(|v| max_abs(v));
            for (v, s) in values.iter_mut().zip(sizes) {
                for x in v {
                    *x /= s;
                }
            }
            let c = solve(&Mat::from_cols(&values), panel.y)?;
            let gains = [c[0] / sizes[0], c[1] / sizes[1]];
            if !all_finite(&gains) {
                return None;
            }
            let law = number(gains[0]) * a + number(gains[1]) * b;
            return panel.accepts(&law).then_some(law);
        }
        last = err;
        let step = solve(&jac, &rhs)?;
        axpy(1., &step[..=d], &mut v);
        axpy(1., &step[d + 1..=2 * d], &mut h);
        k += step[2 * d + 1];
    }
    None
}
