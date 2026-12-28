use super::{Expr, Mat, dot, max_abs, median, norm, num, project, replay, solve};

fn partition(x: &Mat, z: &[f64]) -> Option<(f64, Vec<f64>)> {
    let clipped: Vec<_> = z.iter().map(|u| u.clamp(-2., 2.)).collect();
    let n = z.len();
    let mut best = 0.5 * norm(&clipped);
    let mut axis = None;
    for i in 0..x.cols() {
        let t = x.col(i);
        let c = t.iter().sum::<f64>() / n as f64;
        let mut v = 0.;
        let mut xx = 0.;
        let mut xv = 0.;
        for &a in &t {
            let h = a - c;
            v += h.abs();
            xx += h * h;
            xv += h * h.abs();
        }
        let slope = xv / xx;
        let mut g = 0.;
        let mut gg = 0.;
        for (&a, &b) in t.iter().zip(&clipped) {
            let h = a - c;
            let f = h.abs() - v / n as f64 - slope * h;
            g += b * f;
            gg += f * f;
        }
        let score = g / gg.sqrt();
        if score.abs() > best {
            best = score.abs();
            axis = Some((i, score.signum()));
        }
    }
    let (i, sign) = axis?;
    let mut rows: Vec<_> = (0..n).collect();
    rows.select_nth_unstable_by(n / 5, |&a, &b| (sign * z[a]).total_cmp(&(sign * z[b])));
    let cut = median(&rows[..n / 5].iter().map(|&j| x[(j, i)]).collect::<Vec<_>>());
    Some((sign, x.col_iter(i).map(|t| (t - cut).signum()).collect()))
}

fn background(row: &[f64], sign: f64, out: &mut [f64]) {
    let d = row.len();
    out[0] = 1.;
    out[1 + 2 * d] = sign;
    for (j, &t) in row.iter().enumerate() {
        out[1 + j] = t;
        out[1 + d + j] = t * t;
        out[2 + 2 * d + j] = sign * t;
    }
}

fn conic(x: &[f64], i: usize, j: usize) -> [f64; 5] {
    let (a, b) = (x[i], x[j]);
    [a, b, a * a, a * b, b * b]
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    let d = x.cols();
    let center = median(y);
    let scale = median(&y.iter().map(|v| (v - center).abs()).collect::<Vec<_>>());
    if !scale.is_normal() || !y.iter().any(|v| (v - center).abs() > 6. * scale) {
        return None;
    }
    let z: Vec<_> = y.iter().map(|v| (v - center) / scale).collect();
    let (sign, mut signs) = partition(x, &z)?;
    let m = 2 + 3 * d;
    let mut design = Mat::zeros(n, m);
    let mut residual = z.clone();
    let mut target = vec![0.; n];
    let mut coeff = Vec::new();
    let mut cutoff = 2.5;
    for _ in 0..5 {
        for (i, row) in x.row_iter().enumerate() {
            let f = design.row_mut(i);
            background(row, signs[i], f);
            let w = cutoff / residual[i].abs().max(cutoff);
            for v in f {
                *v *= w;
            }
            target[i] = w * z[i];
        }
        coeff = solve(&mut design, &target)?;
        for (i, row) in x.row_iter().enumerate() {
            let l = &coeff[1 + 2 * d..];
            signs[i] = sign * (l[0] + dot(row, &l[1..])).signum();
            let f = design.row_mut(i);
            background(row, signs[i], f);
            residual[i] = z[i] - dot(&coeff, f);
            target[i] = residual[i].abs();
        }
        cutoff = 1.5 * median(&target);
        if cutoff < 1e-12 {
            return None;
        }
    }
    if cutoff > 0.4 || max_abs(&residual) < 15. * cutoff {
        return None;
    }

    let count = (n / 10).max(20);
    let mut rows: Vec<_> = (0..n).collect();
    rows.select_nth_unstable_by(count, |&a, &b| residual[b].abs().total_cmp(&residual[a].abs()));
    let mut best = 0.01;
    let mut pole = None;
    for i in 0..d {
        for j in 0..i {
            let Some((q, loss)) = project(count, |k| {
                let m = rows[k];
                let r = residual[m];
                let [a, b, c, d, e] = conic(x.row(m), i, j);
                (r, [r * a, r * b, r * c, r * d, r * e, 1.])
            }) else {
                continue;
            };
            if loss < best {
                best = loss;
                pole = Some((i, j, q));
            }
        }
    }
    let (i, j, mut q) = pole?;
    let mut jac = Mat::zeros(n, m + 6);
    for _ in 0..7 {
        for (k, row) in x.row_iter().enumerate() {
            let t = conic(row, i, j);
            let den = 1. - dot(&q[..5], &t);
            let reg = design.row(k);
            let r = z[k] - dot(reg, &coeff);
            let w = 1. / (1. + den.abs());
            let grad = jac.row_mut(k);
            for l in 0..m {
                grad[l] = w * den * reg[l];
            }
            for l in 0..5 {
                grad[m + l] = w * r * t[l];
            }
            grad[m + 5] = w;
            target[k] = w * (r * den - q[5]);
        }
        let step = solve(&mut jac, &target)?;
        for (v, s) in coeff.iter_mut().chain(&mut q).zip(&step) {
            *v += s;
        }
        if max_abs(&step) < 1e-13 {
            break;
        }
    }
    let term = |c: f64| if c.abs() < 1e-13 { Expr::zero() } else { num(c * scale) };
    let mut trend = num(center + coeff[0] * scale);
    let mut hinge = term(coeff[1 + 2 * d]);
    for l in 0..d {
        let a = Expr::sym(l);
        trend = trend + term(coeff[1 + l]) * a.clone() + term(coeff[1 + d + l]) * a.powi(2);
        hinge = hinge + term(coeff[2 + 2 * d + l]) * a;
    }
    let (a, b) = (Expr::sym(i), Expr::sym(j));
    let den = Expr::one() - num(q[0]) * a.clone() - num(q[1]) * b.clone() - num(q[2]) * a.powi(2) - num(q[3]) * a * b.clone() - num(q[4]) * b.powi(2);
    let law = trend + num(sign) * hinge.abs() + num(scale * q[5]) / den;
    replay(x, y, median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()), law)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Columns;

    #[test]
    fn oblique_valley_and_conic_with_permuted_axes() {
        let sample = |n, offset| {
            let mut state: u64 = offset;
            let x = Mat::from_fn(n, 4, |_, _| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 11) as f64 / (1_u64 << 51) as f64 - 2.
            });
            let y = x
                .row_iter()
                .map(|v| {
                    let (a, b) = (v[2], v[1]);
                    75. + 4. * b * b - (210. * v[0] - 1.7 * v[3] - 15.).abs() + 13. / (1. - 3. * a * a - 0.1 * b * b + 0.27 * a * b + 0.6 * b)
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = sample(379, 67);
        let law = propose(&x, &y).unwrap();
        let (fresh, target) = sample(123, 108);
        for (u, v) in Columns::new(&fresh).eval(&law).iter().zip(target) {
            assert!((u - v).abs() < 1e-10 * (1. + v.abs()), "{law}");
        }
        y[21] *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}
