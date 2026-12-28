use super::{Expr, Mat, Problem, Residual, Word, affine_cauchy, all_finite, axpy, dot, harmonic, max_abs, median, solve};

fn remove(data: &Problem<'_>, t: &[f64], axes: &[usize]) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let x = data.panel.x;
    let mut order: Vec<_> = (0..t.len()).collect();
    order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
    let mut a = Mat::zeros(t.len() - 3, axes.len());
    let mut y = vec![0.; a.rows()];
    for (i, p) in order.windows(4).enumerate() {
        let mut d = [1.; 4];
        for (j, &k) in p.iter().enumerate() {
            for &l in p {
                if k != l {
                    d[j] *= t[k] - t[l];
                }
            }
            if !d[j].is_normal() {
                return None;
            }
            d[j] = d[j].recip();
        }
        let scale = max_abs(&d);
        for (&k, &v) in p.iter().zip(&d) {
            let w = v / scale;
            y[i] += w * data.z[k];
            for (p, &j) in a.row_mut(i).iter_mut().zip(axes) {
                *p += w * x[(k, j)];
            }
        }
    }
    let (mut beta, spread, _) = affine_cauchy::background(&a, &y)?;
    beta.pop();
    let r = data.z.iter().zip(x.row_iter()).map(|(&v, row)| v - axes.iter().zip(&beta).map(|(&j, b)| row[j] * b).sum::<f64>()).collect();
    Some((beta, r, spread))
}

fn slope(t: &[f64], r: &[f64]) -> Option<f64> {
    let mut indices: Vec<_> = (0..t.len()).filter(|&i| t[i] != 0.).collect();
    if indices.len() < 12 {
        return None;
    }
    indices.select_nth_unstable_by(7, |&i, &j| t[i].abs().total_cmp(&t[j].abs()));
    let near = &indices[..7];
    let h = Mat::from_fn(7, 2, |i, j| if j == 0 { t[near[i]].abs().ln() } else { 1. });
    let y: [f64; 7] = std::array::from_fn(|i| r[near[i]]);
    let p = super::super::lstsq_gelsy(&h, &y, Some(1e-12)).ok()?;
    (p.rank == 2 && p.x[0].is_normal() && h.row_iter().zip(y).all(|(q, u)| (dot(q, &p.x) - u).abs() < 0.12 * p.x[0].abs())).then_some(p.x[0])
}

pub(super) fn recover(data: &Problem<'_>, residual: &Residual, word: Word, t: &[f64]) -> Option<Expr> {
    let x = data.panel.x;
    let axes: Vec<_> = (0..x.cols()).filter(|&j| word != Word::axis(j)).collect();
    let (mut beta, r, s) = remove(data, t, &axes)?;
    if s > 0.04 * residual.size {
        return None;
    }
    let mut scale = slope(t, &r)?;
    let center = median(&r);
    let z: Vec<_> = r.iter().map(|u| ((u - center) / scale).exp()).collect();
    if !all_finite(&z) || max_abs(&z) > 1e50 {
        return None;
    }
    let design = Mat::from_vec(t.len(), 1, t.to_vec());
    let (line, mut amp, diff) = affine_cauchy::background(&design, &z)?;
    let [mut rate, mut phase] = harmonic::tangent_seed(t, &diff, amp)?;
    let (mut m, mut b) = (line[0], line[1]);
    let k = axes.len();
    let mut a = Mat::zeros(t.len(), k + 6);
    let mut rhs = vec![0.; t.len()];
    let mut best = f64::INFINITY;
    for iteration in 0..20 {
        for (i, &u) in t.iter().enumerate() {
            let v = data.z[i] - center - axes.iter().zip(&beta).map(|(&j, p)| x[(i, j)] * p).sum::<f64>();
            let g = (v / scale).exp();
            let r = g - m * u - b;
            let (s, c) = (rate * u + phase).sin_cos();
            let w = r.hypot(amp).recip();
            rhs[i] = w * (r * c - amp * s);
            let dz = w * c * g / scale;
            let dp = w * (r * s + amp * c);
            let row = a.row_mut(i);
            for (p, &j) in row.iter_mut().zip(&axes) {
                *p = dz * x[(i, j)];
            }
            row[k..].copy_from_slice(&[dz * v / scale, w * c * u, w * c, w * s, dp * u, dp]);
        }
        let err = max_abs(&rhs);
        if err < 2e-14 || iteration >= 6 && err >= best || iteration == 19 {
            if !(err < 1e-8) {
                return None;
            }
            break;
        }
        best = err;
        let step = solve(&mut a, &rhs)?;
        axpy(1., &step[..k], &mut beta);
        scale += step[k];
        m += step[k + 1];
        b += step[k + 2];
        amp += step[k + 3];
        rate += step[k + 4];
        phase += step[k + 5];
    }
    let mut full = vec![0.; x.cols() + 1];
    for (j, p) in axes.into_iter().zip(beta) {
        full[j] = p;
    }
    full[x.cols()] = center;
    data.finish(&full, 0., |num| {
        let small = |v: f64| if v.abs() < 1e-12 { Expr::zero() } else { num(v) };
        let p = num(rate) * word.expr() + small(phase);
        let inner = num(m) * word.expr() + small(b) + num(amp) * p.tan();
        num(scale) * inner.log()
    })
}
