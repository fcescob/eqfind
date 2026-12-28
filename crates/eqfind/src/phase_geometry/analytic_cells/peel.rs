use super::{Mat, N, Trace, all_finite, dot, norm};
use eqfind_core::linalg::qr_r;

fn intervals(r: &Mat, size: f64, scale: &[f64]) -> Option<Vec<(f64, f64)>> {
    let n = scale.len();
    let mut c = vec![0.; n];
    let mut dual = vec![0.; n];
    let mut bounds = vec![(0., 0.); n];
    for i in (0..n).rev() {
        let t = r.row(i);
        if t[i].abs() < 2e-15 {
            return None;
        }
        c[i] = (t[n] - dot(&t[i + 1..n], &c[i + 1..])) / t[i];
        let v = c[i] / scale[i];
        let radius = 1e-14 * size * super::super::dual_norm(r, i, &mut dual) / scale[i];
        if !v.is_finite() || !radius.is_normal() {
            return None;
        }
        bounds[i] = (v, radius);
    }
    Some(bounds)
}

pub(super) fn recover(columns: &[Trace], y: &Trace) -> Option<Vec<(usize, f64, bool)>> {
    let size = norm(y);
    if !size.is_normal() {
        return None;
    }
    let mut left: Vec<_> = (0..columns.len()).collect();
    let lengths: Vec<_> = columns.iter().map(|v| norm(v)).collect();
    if lengths.iter().any(|v| !v.is_normal()) {
        return None;
    }
    let mut residual = *y;
    let mut fixed = Vec::new();
    while !left.is_empty() {
        let n = left.len();
        let mut a = Mat::zeros(N, n + 1);
        for (i, &j) in left.iter().enumerate() {
            a.set_col(i, &columns[j]);
        }
        a.set_col(n, &residual);
        let few = n + 4;
        if 2 * few <= N && qr_r(&a.slice_rows(0, few))[(n, n)].abs() > size * 1e-12 {
            return None;
        }
        let mut r = qr_r(&a);
        if r[(n, n)].abs() > size * 2e-13 {
            return None;
        }
        let scale: Vec<_> = left.iter().map(|&j| lengths[j]).collect();
        for (j, &s) in scale.iter().enumerate() {
            for i in 0..=j {
                r[(i, j)] /= s;
            }
        }
        let box_ = intervals(&r, size, &scale)?;
        let mut discard = None;
        let mut cheapest = 1.;
        let mut kept = 0;
        for (i, &(v, radius)) in box_.iter().enumerate() {
            let j = left[i];
            let value = (4. * v).round() * 0.25;
            if (v - value).abs() <= radius && value.abs() <= 12. && radius < if value == 0. { 0.125 } else { 0.001 } {
                if value != 0. {
                    fixed.push((j, value, false));
                    for (t, a) in residual.iter_mut().zip(&columns[j]) {
                        *t -= value * a;
                    }
                }
            } else {
                let cost = v.abs() / radius;
                if cost < cheapest {
                    cheapest = cost;
                    discard = Some(kept);
                }
                left[kept] = j;
                kept += 1;
            }
        }
        if fixed.len() > 12 {
            return None;
        }
        left.truncate(kept);
        if kept < n {
            continue;
        }
        if let Some(i) = discard {
            left.remove(i);
            continue;
        }
        if kept > 5 || kept + fixed.len() > 12 {
            return None;
        }
        let unstable = box_.iter().any(|(v, width)| *width > 1e-5 * v.abs());
        fixed.extend(left.iter().zip(box_).map(|(&j, (v, _))| (j, v, true)));
        if unstable {
            tie(columns, y, &mut fixed)?;
        }
        break;
    }
    (!fixed.is_empty() && all_finite(&residual)).then_some(fixed)
}

pub(super) fn tie(cols: &[Trace], y: &Trace, terms: &mut [(usize, f64, bool)]) -> Option<()> {
    for (_, v, free) in terms.iter_mut() {
        let rounded = (4. * *v).round() * 0.25;
        if *free && (*v - rounded).abs() <= 1e-4 * v.abs() {
            *v = rounded;
            *free = false;
        }
    }
    if terms.iter().all(|t| !t.2) {
        return Some(());
    }
    let max = terms.iter().filter(|t| t.2).map(|t| t.1.abs()).fold(0., f64::max);
    if max == 0. || terms.iter().filter(|t| t.2).count() < 2 {
        return None;
    }
    let mut target = *y;
    let mut direction = [0.; N];
    for (i, c, free) in terms.iter_mut() {
        if *free {
            let k = 4. * *c / max;
            if k.abs() < 0.5 || (k - k.round()).abs() > 1e-7 {
                return None;
            }
            *c = k.round();
            for (v, t) in direction.iter_mut().zip(&cols[*i]) {
                *v += *c * t;
            }
        } else {
            for (v, t) in target.iter_mut().zip(&cols[*i]) {
                *v -= *c * t;
            }
        }
    }
    let gain = dot(&direction, &target) / dot(&direction, &direction);
    if !gain.is_normal() {
        return None;
    }
    for (_, v, free) in terms {
        if *free {
            *v *= gain;
            *free = false;
        }
    }
    Some(())
}
