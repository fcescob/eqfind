//! A common power makes the absolute lifted readings affine after
//! taking roots and removing a scale. One extra independent row gives
//! a scalar consistency condition. Walk reflection patterns in Gray
//! order, changing only one summand. A fit on the resulting packet
//! supplies signs for the full, continuously refitted model.
use super::*;

pub(super) fn powered(x: &Mat, y: &[f64], p: &Exposure, cells: &Cells, hits: &[(usize, f64, f64)]) -> Option<Expr> {
    let d = x.cols();
    let n = d + 2;
    if hits.len() < 2 * n || cells.unit < 4. {
        return None;
    }
    let panel = hits.len().min(2 * n + 12);
    let mut basis = Mat::zeros(d + 1, n);
    let mut order = from_fn::<_, 32, _>(|i| i);
    let mut mix = 0x9e3779b97f4a7c15u64;
    for trial in 0..(4096usize >> d).min(50) {
        if trial > 0 {
            for j in 0..n {
                mix ^= mix >> 12;
                mix ^= mix << 25;
                mix ^= mix >> 27;
                let pos = j + mix.wrapping_mul(2685821657736338717) as usize % (panel - j);
                order.swap(j, pos)
            }
        }
        for (j, row) in basis.as_mut_slice().chunks_exact_mut(n).enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = if j == 0 { 1. } else { x[(hits[order[i]].0, j - 1)] }
            }
        }
        let qr = QrFactor::pivoted_rows(&basis);
        if qr.r_col(d)[d].abs() < 1e-10 {
            continue;
        }
        let mut orth = [0.; 10];
        orth[n - 1] = 1.;
        qr.apply_q(&mut orth[..n]);
        for degree in 2..=6 {
            let signed = cells.fun == Fun::Sin && degree % 2 == 1;
            let mut root = [0.; 10];
            for (i, v) in root[..n].iter_mut().enumerate() {
                let t = hits[order[i]].1;
                *v = t.abs().powf(1. / degree as f64).copysign(if signed { t } else { 1. })
            }
            for id in -(d as i32)..=d as i32 {
                let vals = basis.row(id.unsigned_abs() as usize);
                let mut u = [0.; 10];
                let mut scale = 0.;
                let mut sum = 0.;
                for i in 0..n {
                    u[i] = orth[i] * root[i] * if id < 0 { vals[i] } else { 1. / vals[i] };
                    scale += u[i].abs();
                    sum += u[i]
                }
                if !scale.is_normal() {
                    continue;
                }
                for m in 0usize..if signed { 1 } else { 1usize << (n - 1) } {
                    let mask = m ^ (m >> 1);
                    if m > 0 {
                        let t = m.trailing_zeros() as usize;
                        sum += if mask & (1 << t) != 0 { -2. * u[t] } else { 2. * u[t] }
                    }
                    if sum.abs() > 3e-11 * scale {
                        continue;
                    }
                    let mut rhs = [0.; 10];
                    for i in 0..n {
                        rhs[i] = root[i] * if id < 0 { vals[i] } else { 1. / vals[i] } * if mask & (1 << i) == 0 { 1. } else { -1. }
                    }
                    let Some(fit) = lstsq_gelsy(&basis.t(), &rhs[..n], Some(1e-11)).ok() else { continue };
                    if fit.rank != d + 1 {
                        continue;
                    }
                    let score = |r: usize| {
                        let v = fit.x[0] + dot(&fit.x[1..], x.row(r));
                        let s = if id == 0 {
                            v
                        } else if id > 0 {
                            v * x[(r, id as usize - 1)]
                        } else {
                            v / x[(r, (-id) as usize - 1)]
                        };
                        let z = s.powi(degree);
                        (cells.fun.apply(z) - p.signal[r]).abs() < 1e-5 * (1. + z.abs()).min(1000.)
                    };
                    if !(0..12).all(score) {
                        continue;
                    }

                    let mut a = Mat::zeros(ROWS, d + 1);
                    let mut rhs = [0.; ROWS];
                    let mut len = 0;
                    for row in 0..ROWS {
                        let h = if id == 0 {
                            1.
                        } else if id > 0 {
                            x[(row, id as usize - 1)]
                        } else {
                            x[(row, (-id) as usize - 1)].recip()
                        };
                        let v = h * (fit.x[0] + dot(&fit.x[1..], x.row(row)));
                        let t = v.powi(degree);
                        let t = if cells.fun == Fun::Cos { t.abs() } else { t };
                        if let Some(&(q, _)) = cells.row(row).iter().find(|(q, _)| (*q - t).abs() < 2e-8 * (1. + t.abs())) {
                            let z = q.abs().powf(1. / degree as f64).copysign(v);
                            let weight = 1. / h.abs().max(1.);
                            rhs[len] = z * weight;
                            a[(len, 0)] = h * weight;
                            for j in 0..d {
                                a[(len, j + 1)] = x[(row, j)] * h * weight
                            }
                            len += 1;
                        }
                    }
                    if len < ROWS / 3 {
                        continue;
                    }
                    let Ok(mut full) = lstsq_gelsy(&a, &rhs, Some(1e-11)) else { continue };
                    for _ in 0..2 {
                        let err = from_fn::<_, ROWS, _>(|i| rhs[i] - dot(a.row(i), &full.x));
                        let Ok(delta) = lstsq_gelsy(&a, &err, Some(1e-11)) else { break };
                        axpy(1., &delta.x, &mut full.x)
                    }
                    let h = Expr::sum(full.x.iter().enumerate().filter(|(_, v)| v.abs() > 1e-10).map(|(i, &t)| {
                        let a = coeff(t);
                        if i == 0 { a } else { a * Expr::sym(i - 1) }
                    }));
                    let g = if id == 0 {
                        Expr::one()
                    } else {
                        let t = Expr::sym(id.unsigned_abs() as usize - 1);
                        if id < 0 { t.recip() } else { t }
                    };
                    for real in [false, true] {
                        let power = |u: Expr| {
                            eqfind_core::Expr::raw(eqfind_core::Node::Pow(u, if real { Expr::float(degree as f64) } else { Expr::int(degree as i128) }))
                        };
                        for expr in [power(g.clone() * h.clone()), power(g.clone()) * power(h.clone())] {
                            let out = if cells.fun == Fun::Cos { expr.cos() } else { expr.sin() };
                            if let Some(e) = p.check(x, y, out) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}
