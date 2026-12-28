use super::{Expr, FRAC_PI_2, Fiber, Mat, axpy, dot, max_abs, mean, regress, std};
use eqfind_core::linalg::{median, qr};

fn carrier(x: &Mat, r: &[f64]) -> Option<usize> {
    let mut abs: Vec<_> = r.iter().map(|t| t.abs()).collect();
    let cap = 2. * median(&abs);
    for t in &mut abs {
        *t = t.min(cap);
    }
    let avg = mean(&abs);
    let norm = std(&abs) * (r.len() as f64);
    let mut best = 0.46;
    let mut axis = None;
    let mut u = vec![0.; r.len()];
    for i in 0..x.cols() {
        for (z, t) in u.iter_mut().zip(x.col_iter(i)) {
            *z = t.abs();
        }
        let c = (dot(&u, &abs) - avg * mean(&u) * r.len() as f64) / (norm * std(&u));
        if c > best {
            best = c;
            axis = Some(i);
        }
    }
    axis
}

pub(super) fn recover(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=6).contains(&x.cols()) || y.len() < 144 {
        return None;
    }
    let d = x.cols() + 1;
    let a = Mat::from_fn(x.rows(), d, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
    let trend = regress(&a, y)?;
    let mut r = y.to_vec();
    axpy(-1., &a.matvec(&trend), &mut r);
    let j = carrier(x, &r)?;
    let u = x.col(j);
    let cutoff = 0.26 * max_abs(&u);
    let mut rows: Vec<_> = r.iter().zip(&u).enumerate().filter(|(_, (_, w))| w.abs() > cutoff).map(|(i, (v, w))| (i, v / w)).collect();
    if rows.len() < 80 {
        return None;
    }
    let scale = std(&rows.iter().map(|p| p.1).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    for (_, v) in &mut rows {
        *v /= scale;
    }
    let mut f = Fiber { x, y, a, trend, gain: vec![0.; d], rows };
    let (axis, rate, center) = f.clock()?;
    for offset in [0., center] {
        let mut ids = Vec::new();
        let mut t = Vec::new();
        for (i, v) in x.col_iter(axis).enumerate() {
            let h = (rate * v + offset).tan();
            if h.abs() < 3. {
                ids.push(i);
                t.push(h);
            }
        }
        if ids.len() < 80 {
            continue;
        }
        let h = f.a.select_rows(&ids);
        let q = qr(&h).0.t();
        let project = |v: &mut [f64]| {
            for row in q.row_iter() {
                axpy(-dot(v, row), row, v);
            }
        };
        let mut target: Vec<_> = ids.iter().map(|&i| y[i]).collect();
        project(&mut target);
        let energy = dot(&target, &target);
        let mut v = vec![0.; ids.len()];
        let mut candidates = Vec::new();
        for b in [0.7, 1.5, 2.4, 3.0, 4.] {
            let mut best = (0.8, 0., 0.);
            for k in 1..=48 {
                let freq = k as f64 / 8.;
                for ((z, &w), &i) in v.iter_mut().zip(&t).zip(&ids) {
                    *z = u[i] * (b * (freq * w).cos()).sin();
                }
                project(&mut v);
                let overlap = dot(&v, &target);
                let scale = overlap / dot(&v, &v);
                let power = scale * overlap / energy;
                if power > best.0 {
                    best = (power, freq, scale);
                }
            }
            if best.1 != 0. {
                candidates.push((best.0, b, best.1, best.2));
            }
        }
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        if candidates.is_empty() {
            continue;
        }
        let mut jac = Mat::zeros(4, ids.len());
        'seed: for (_, mut level, mut k, mut amp) in candidates {
            let mut rate = rate;
            for _ in 0..10 {
                for (p, &i) in ids.iter().enumerate() {
                    let a = x[(i, axis)];
                    let h = (rate * a + offset).tan();
                    let (s, c) = (k * h).sin_cos();
                    let (w, g) = (level * c).sin_cos();
                    let dw = -u[i] * g * level * s;
                    jac[(0, p)] = u[i] * w;
                    jac[(1, p)] = dw * k * (1. + h * h) * a;
                    jac[(2, p)] = u[i] * g * c;
                    jac[(3, p)] = dw * h;
                }
                for row in 0..4 {
                    project(jac.row_mut(row));
                }
                let carrier = jac.row(0);
                amp = dot(carrier, &target) / dot(carrier, carrier);
                if !amp.is_normal() {
                    continue 'seed;
                }
                for ((p, z), b) in v.iter_mut().zip(&target).zip(carrier) {
                    *p = z - amp * b;
                }
                if dot(&v, &v) < 1e-23 * energy {
                    break;
                }
                let Some(step) = super::super::solve(&mut jac.t(), &v) else { continue 'seed };
                rate += step[1] / amp;
                level += step[2] / amp;
                k += step[3] / amp;
            }
            for (z, &i) in v.iter_mut().zip(&ids) {
                let w = (rate * x[(i, axis)] + offset).tan();
                *z = y[i] - amp * u[i] * (level * (k * w).cos()).sin();
            }
            f.trend = regress(&h, &v)?;
            f.gain[j + 1] = amp;
            if let Some(law) = f.fit(axis, &[rate, offset, k, 0., level, -FRAC_PI_2], 1., true) {
                return Some(law);
            }
        }
    }
    None
}
