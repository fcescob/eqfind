use std::sync::Arc;

use eqfind_core::Mat;
use eqfind_core::linalg::{Complex64, dot, eigvals, hankel, lstsq, mean, norm, ptp, svd, svdvals};

use crate::Failure;
use crate::chart::{Coordinate, Law};
use crate::pencil::read_law;
use crate::support::{cmul, expm1, greater, lesser, polyder, polyval, unique_rows};

fn jet(coeff: &[f64], bandwidth: f64, t: f64) -> (f64, f64) {
    if bandwidth > 0. {
        let z = bandwidth * t;
        let mut v: f64 = 0.;
        let mut d: f64 = 0.;
        for &a in coeff.iter().rev() {
            d = d.mul_add(z, v);
            v = v.mul_add(z, a);
        }
        let s = (-0.5 * z * z).exp();
        return (t + (s.mul_add(v, -coeff[0]) - z * coeff[1]), 1. + bandwidth * (s.mul_add(d - z * v, -coeff[1])));
    }
    let (mut value, mut slope) = (t, 1.);
    for &[a, b, u, v] in coeff.as_chunks::<4>().0 {
        let (sin, cos) = (b * t).sin_cos();
        let exp = (a * t).exp();
        let (re, im) = (exp.mul_add(cos, -1.), exp * sin);
        value += u * (re - a * t) - v * (im - b * t);
        slope += (u * a - v * b) * re - (u * b + v * a) * im;
    }
    (value, slope)
}

fn inverse(c: &[f64], r: f64, mut lo: f64, mut hi: f64, y: f64) -> Option<f64> {
    let mut t = y.clamp(lo, hi);
    for _ in 0..80 {
        let (value, slope) = jet(c, r, t);
        let error = value - y;
        if !error.is_finite() || !(slope > 0.) {
            return None;
        }
        if error.abs() <= 4. * f64::EPSILON * (1. + y.abs()) {
            return Some(t);
        }
        if error > 0. {
            hi = t;
        } else {
            lo = t;
        }
        let trial = t - error / slope;
        if trial == t || hi - lo <= 4. * f64::EPSILON * (1. + t.abs()) {
            return Some(t);
        }
        t = if lo < trial && trial < hi { trial } else { (lo + hi) * 0.5 };
    }
    None
}

#[derive(Clone, Debug)]
pub(crate) struct Germ {
    center: f64,
    scale: f64,
    bandwidth: f64,
    params: Vec<f64>,
    interval: (f64, f64),
}

impl Germ {
    fn new(center: f64, scale: f64, bandwidth: f64, coefficients: Vec<f64>) -> Result<Germ, Failure> {
        let c = &coefficients;
        let finite = center.is_finite() && scale.is_finite() && bandwidth.is_finite() && c.iter().all(|v| v.is_finite());
        if c.len() < 2 || scale <= 0. || bandwidth < 0. || (bandwidth == 0. && !c.len().is_multiple_of(4)) || !finite {
            return Err(Failure::Value("invalid germ"));
        }
        let mut params = coefficients.clone();
        if bandwidth != 0. {
            let mut weight = 1.;
            for (j, p) in params.iter_mut().enumerate().skip(1) {
                weight *= 1. / (j as f64).sqrt();
                *p *= weight;
            }
        }
        let interval = regular_branch(bandwidth, &coefficients, &params)?;
        if interval.0 > -1. || interval.1 < 1. {
            return Err(Failure::Value("no regular branch across the donor"));
        }
        Ok(Germ { center, scale, bandwidth, params, interval })
    }

    fn apply(&self, x: &[f64], invert: bool) -> Result<Vec<f64>, Failure> {
        let (lo, hi) = self.interval;
        let (coeff, r) = (&self.params, self.bandwidth);
        let bounds = if invert { (jet(coeff, r, lo).0, jet(coeff, r, hi).0) } else { (lo, hi) };
        x.iter()
            .map(|&v| {
                let t = if invert { v } else { (v - self.center) / self.scale };
                if !(bounds.0 <= t && t <= bounds.1) {
                    return None;
                }
                let y = if invert { inverse(coeff, r, lo, hi, t)?.mul_add(self.scale, self.center) } else { jet(coeff, r, t).0 };
                y.is_finite().then_some(y)
            })
            .collect::<Option<Vec<f64>>>()
            .ok_or(Failure::Value("outside the regular branch of the learned measurement"))
    }

    pub(crate) fn encode(&self, x: &[f64]) -> Result<Vec<f64>, Failure> {
        self.apply(x, false)
    }

    pub(crate) fn decode(&self, u: &[f64]) -> Result<Vec<f64>, Failure> {
        self.apply(u, true)
    }
}

fn regular_branch(r: f64, coefficients: &[f64], p: &[f64]) -> Result<(f64, f64), Failure> {
    let modes = || p.as_chunks::<4>().0.iter().map(|m| (Complex64::new(m[0], m[1]), Complex64::new(m[2], m[3])));
    let (radius, bound) = if r != 0. {
        let cube = r.powf(3.);
        if cube.is_infinite() {
            return Err(Failure::Arithmetic("bandwidth too large"));
        }
        (2_usize, 15_f64.sqrt() * cube * norm(coefficients))
    } else {
        (4, modes().fold(0., |sum, (w, c)| sum + c.norm() * w.norm().powf(3.) * (4. * w.re.abs()).exp()))
    };
    if !(bound < 1e6) {
        return Err(Failure::Value("ill-conditioned continuation"));
    }
    let density = ((50. * bound).sqrt().ceil() as usize).max(64);
    let n = radius * density;
    let slack = 1e-4 + bound / (8 * density * density) as f64;
    let derivative = polyder(p);
    let good = |i: usize| {
        let t = (i as f64 - n as f64) / density as f64;
        let slope = if r != 0. {
            let z = t * r;
            1. + r * ((-0.5 * z * z).exp() * (polyval(z, &derivative) - z * polyval(z, p)) - p[1])
        } else {
            1. + modes().fold(0., |sum, (w, c)| sum + cmul(cmul(c, w), expm1(Complex64::new(t * w.re, t * w.im))).re)
        };
        slope.is_finite() && slope > slack
    };
    let lo = (0..=n).rev().find(|&i| !good(i)).map_or(-(radius as f64), |i| (i as f64 + 1. - n as f64) / density as f64);
    let hi = (n..=2 * n).find(|&i| !good(i)).map_or(radius as f64, |i| ((i - n) as f64 - 1.) / density as f64);
    Ok((lo, hi))
}

fn features(t: &[f64], r: f64) -> Mat {
    let degree = (30. + 12. * r + r * r) as usize;
    let mut out = Mat::zeros(t.len(), degree + 1);
    for (i, &t) in t.iter().enumerate() {
        let z = r * t;
        let p = out.row_mut(i);
        p[0] = (-0.5 * z * z).exp();
        for j in 1..=degree {
            p[j] = p[j - 1] * (z / (j as f64).sqrt());
        }
        p[0] -= 1.;
        p[1] -= z;
    }
    out
}

fn block(m: &Mat, n: usize, index: usize) -> Mat {
    m.slice_rows(index * n, (index + 1) * n)
}

fn measured(t: &[f64], features: &Mat, d: &[f64]) -> [Vec<f64>; 3] {
    let n = t.len() / 3;
    let h: Vec<f64> = t.iter().zip(features.matvec(d)).map(|(t, f)| t + f).collect();
    [h[..n].to_vec(), h[n..2 * n].to_vec(), h[2 * n..].to_vec()]
}

fn projective_defect(t: &[f64], features: &Mat, d: &[f64]) -> Result<(Vec<f64>, Mat), Failure> {
    let [x, y, z] = measured(t, features, d);
    let m = x.len();
    let a = Mat::from_fn(m, 8, |i, j| {
        let xy = x[i] * y[i];
        match j {
            0 => 1.,
            1 => y[i],
            2 => x[i],
            3 => xy,
            4 => z[i],
            5 => y[i] * z[i],
            6 => x[i] * z[i],
            _ => xy * z[i],
        }
    });
    let f = svd(&a)?;
    if f.s[6] < 1e-10 * f.s[0] {
        return Err(Failure::Value("unidentified nuisance law"));
    }
    let law = f.vt.row(7);
    let (b, c, e, f4, g, h, k) = (law[1], law[2], law[3], law[4], law[5], law[6], law[7]);
    let width = features.cols();
    let mut jacobian = Mat::zeros(m, width);
    for i in 0..m {
        let xy = x[i] * y[i];
        let wx = c + e * y[i] + z[i] * (h + k * y[i]);
        let wy = b + e * x[i] + z[i] * (g + k * x[i]);
        let wz = f4 + g * y[i] + h * x[i] + k * xy;
        let (fx, fy, fz) = (features.row(i), features.row(m + i), features.row(2 * m + i));
        for (j, slot) in jacobian.row_mut(i).iter_mut().enumerate() {
            *slot = wx * fx[j] + wy * fy[j] + wz * fz[j];
        }
    }
    let basis = f.u.select_cols(&[0, 1, 2, 3, 4, 5, 6]);
    let fitted = basis.matmul(&basis.t_matmul(&jacobian));
    for (slot, v) in jacobian.as_mut_slice().iter_mut().zip(fitted.as_slice()) {
        *slot -= v;
    }
    Ok((a.matvec(law), jacobian))
}

type State = (f64, f64, f64, Vec<f64>);

fn solve(t: &[f64], q: &Mat, state: Option<State>, others: &[(Vec<f64>, Mat)]) -> Result<Option<(State, usize, f64)>, Failure> {
    let n = t.len() / 3;
    let width = q.cols();
    let (mut a, mut b, mut c, mut d) = match state {
        Some(state) => state,
        None => {
            let design = Mat::from_fn(n, 3, |i, j| if j < 2 { t[j * n + i] } else { 1. });
            let fit = lstsq(&design, &t[2 * n..], Some(f64::EPSILON))?.x;
            (fit[0], fit[1], fit[2], vec![0.; width])
        }
    };
    let (qx, qy, qz) = (block(q, n, 0), block(q, n, 1), block(q, n, 2));
    let mut rank = 0;
    for iteration in 0..18 {
        let [hx, hy, hz] = measured(t, q, &d);
        let mut residual: Vec<f64> = (0..n).map(|i| hz[i] - a * hx[i] - b * hy[i] - c).collect();
        let extra = others.iter().map(|(panel, features)| projective_defect(panel, features, &d)).collect::<Result<Vec<_>, _>>()?;
        let total = n + extra.iter().map(|(e, _)| e.len()).sum::<usize>();
        let mut jacobian = Mat::zeros(total, 3 + width);
        for i in 0..n {
            let row = jacobian.row_mut(i);
            row[0] = -hx[i];
            row[1] = -hy[i];
            row[2] = -1.;
            for (j, slot) in row[3..].iter_mut().enumerate() {
                *slot = qz[(i, j)] - a * qx[(i, j)] - b * qy[(i, j)];
            }
        }
        let mut at = n;
        for (defect, differential) in &extra {
            residual.extend_from_slice(defect);
            for row in differential.row_iter() {
                jacobian.row_mut(at)[3..].copy_from_slice(row);
                at += 1;
            }
        }
        let rms = norm(&residual) / (total as f64).sqrt();
        let cutoff = greater(3e-16, lesser(0.1 * rms, 0.1_f64.powf(f64::from(iteration) + 2.)));
        let target: Vec<f64> = jacobian.row_iter().zip(&residual).map(|(row, r)| dot(&row[3..], &d) - r).collect();
        let fit = lstsq(&jacobian, &target, Some(cutoff))?;
        rank = fit.rank;
        let (da, db, dc) = (fit.x[0], fit.x[1], fit.x[2]);
        (a, b, c) = (a + da, b + db, c + dc);
        d = fit.x[3..].to_vec();
        if !(norm(&d) < 12.) || !(a.is_finite() && b.is_finite() && c.is_finite()) {
            return Ok(None);
        }
        if cutoff == 3e-16 && da.abs() + db.abs() < 1e-14 {
            break;
        }
    }
    let [hx, hy, hz] = measured(t, q, &d);
    let closure: Vec<f64> = (0..n).map(|i| hz[i] - a * hx[i] - b * hy[i] - c).collect();
    let centre = mean(&hz);
    let error = norm(&closure) / norm(&hz.iter().map(|v| v - centre).collect::<Vec<_>>());
    if lesser(a.abs(), b.abs()) < 1e-6 || !(error < 1e-10) {
        return Ok(None);
    }
    Ok(Some(((a, b, c, d), rank, error)))
}

fn smooth(t: &[f64], tolerance: f64) -> Result<Option<(f64, State, usize)>, Failure> {
    let n = t.len() / 3;
    let mut r = 1.;
    while r <= 12. {
        let f = svd(&features(t, r))?;
        let size = f.s.iter().filter(|&&s| s > 1e-16 * f.s[0]).count();
        if 2 * size > n + 4 {
            return Ok(None);
        }
        let q = Mat::from_fn(3 * n, size, |i, j| f.u[(i, j)] * f.s[j]);
        if let Some(((a, b, c, d), rank, error)) = solve(t, &q, None, &[])?
            && 2 * rank <= n
            && norm(&d) <= 2.
            && error < lesser(1e-12, tolerance / 10.)
        {
            let k = f.s.iter().filter(|&&s| s > 1e-10 * f.s[0]).count();
            let [hx, hy, _] = measured(t, &q, &d);
            let root = (n as f64).sqrt();
            let jacobian = Mat::from_fn(n, 3 + k, |i, j| match j {
                0 => hx[i],
                1 => hy[i],
                2 => 1.,
                j => root * (f.u[(2 * n + i, j - 3)] - a * f.u[(i, j - 3)] - b * f.u[(n + i, j - 3)]),
            });
            let sv = svdvals(&jacobian)?;
            let margin = sv[sv.len() - 1] / sv[0];
            if margin > 1e-5 {
                let lifted = (0..f.vt.cols()).map(|column| (0..size).fold(0., |sum, j| sum + f.vt[(j, column)] * d[j])).collect();
                return Ok(Some((r, (a, b, c, lifted), rank)));
            }
        }
        r *= 1.25;
    }
    Ok(None)
}

fn modes(t: &[f64], w: &[Complex64], amplitudes: Option<&[Complex64]>) -> Mat {
    let m = w.len();
    let pairs: Vec<usize> = (0..m).filter(|&j| w[j].im > 0.).collect();
    let k = m + pairs.len();
    let mut out = Mat::zeros(t.len(), if amplitudes.is_some() { 2 * k } else { k });
    for (i, &t) in t.iter().enumerate() {
        let row = out.row_mut(i);
        let mut pair = 0;
        for j in 0..m {
            let z = Complex64::new(t * w[j].re, t * w[j].im);
            let delta = expm1(z);
            let phi = delta - z;
            row[j] = phi.re;
            let derivative = amplitudes.map(|amplitudes| cmul(Complex64::new(t * delta.re, t * delta.im), amplitudes[j]));
            if let Some(derivative) = derivative {
                row[k + j] = derivative.re;
            }
            if w[j].im > 0. {
                row[m + pair] = -phi.im;
                if let Some(derivative) = derivative {
                    row[k + m + pair] = -derivative.im;
                }
                pair += 1;
            }
        }
    }
    out
}

fn shift(t: &[f64], r: f64, state: &State, rank: usize) -> Result<Option<Vec<f64>>, Failure> {
    let (mut a, mut b, mut c, d) = (state.0, state.1, state.2, &state.3);
    let n = rank;
    let points = 2 * n + 2;
    let step = 1.5 / (points - 1) as f64;
    let grid: Vec<f64> = (0..points).map(|i| if i + 1 == points { 0.75 } else { i as f64 * step + -0.75 }).collect();
    let values: Vec<f64> = grid.iter().zip(features(&grid, r).matvec(d)).map(|(g, f)| g + f).collect();
    let first: Vec<f64> = values.windows(2).map(|v| v[1] - v[0]).collect();
    let seq: Vec<f64> = first.windows(2).map(|v| v[1] - v[0]).collect();
    let h = hankel(&seq[..n], Some(&seq[n - 1..]));
    let columns = |from: usize| h.select_cols(&(from..from + n).collect::<Vec<_>>());
    let f = svd(&columns(0))?;
    let floor = greater(1e-12, 1e-10 * f.s[0]);
    let k = f.s.iter().filter(|&&s| s > floor).count();
    if !(0 < 2 * k && 2 * k < n) || f.s[k] * 100. > f.s[k - 1] {
        return Ok(None);
    }
    let leading: Vec<usize> = (0..k).collect();
    let (u, v) = (f.u.select_cols(&leading), f.vt.select_rows(&leading));
    let mut generator = u.t_matmul(&columns(1)).matmul(&v.t());
    for i in 0..k {
        for j in 0..k {
            generator[(i, j)] /= f.s[j];
        }
    }
    let roots = eigvals(&generator)?;
    if roots.iter().any(|z| z.im == 0. && z.re <= 0.) {
        return Ok(None);
    }
    let reciprocal = 1. / (grid[1] - grid[0]);
    let mut w: Vec<Complex64> = roots
        .iter()
        .filter(|z| z.im >= 0.)
        .map(|z| {
            let log = z.ln();
            Complex64::new((log.re + log.im * 0.) * reciprocal, (log.im - log.re * 0.) * reciprocal)
        })
        .collect();
    if !w.iter().all(|w| w.re.abs() < 4.) {
        return Ok(None);
    }
    let m = w.len();
    let pairs: Vec<usize> = (0..m).filter(|&j| w[j].im > 0.).collect();
    let offsets: Vec<f64> = values.iter().zip(&grid).map(|(v, g)| v - g).collect();
    let mut coeff = lstsq(&modes(&grid, &w, None), &offsets, Some(f64::EPSILON))?.x;
    let rows = t.len() / 3;
    for _ in 0..8 {
        let mut amplitudes: Vec<Complex64> = coeff[..m].iter().map(|&v| Complex64::new(v, 0.)).collect();
        for (&j, &v) in pairs.iter().zip(&coeff[m..]) {
            amplitudes[j].im = v;
        }
        let basis = modes(t, &w, Some(&amplitudes));
        let hs: Vec<f64> = t.iter().zip(basis.row_iter()).map(|(t, row)| t + dot(&row[..k], &coeff)).collect();
        let (hx, hy, hz) = (&hs[..rows], &hs[rows..2 * rows], &hs[2 * rows..]);
        let residual: Vec<f64> = (0..rows).map(|i| hz[i] - a * hx[i] - b * hy[i] - c).collect();
        let jacobian = Mat::from_fn(rows, 3 + 2 * k, |i, j| match j {
            0 => -hx[i],
            1 => -hy[i],
            2 => -1.,
            j => basis[(2 * rows + i, j - 3)] - a * basis[(i, j - 3)] - b * basis[(rows + i, j - 3)],
        });
        let fit = lstsq(&jacobian, &residual.iter().map(|v| -v).collect::<Vec<_>>(), Some(f64::EPSILON))?;
        if fit.sv[fit.sv.len() - 1] < 1e-10 * fit.sv[0] {
            return Ok(None);
        }
        let centre = mean(hz);
        if norm(&residual) < 5e-15 * norm(&hz.iter().map(|v| v - centre).collect::<Vec<_>>()) {
            return Ok(Some(w.iter().zip(&amplitudes).flat_map(|(w, c)| [w.re, w.im, c.re, c.im]).collect()));
        }
        (a, b, c) = (a + fit.x[0], b + fit.x[1], c + fit.x[2]);
        for (value, step) in coeff.iter_mut().zip(&fit.x[3..3 + k]) {
            *value += step;
        }
        for (w, step) in w.iter_mut().zip(&fit.x[3 + k..3 + k + m]) {
            w.re += step;
        }
        for (&j, step) in pairs.iter().zip(&fit.x[3 + k + m..]) {
            w[j].im += step;
        }
        if !w.iter().all(|w| w.re.abs() < 4.) || pairs.iter().any(|&j| w[j].im <= 0.) {
            return Ok(None);
        }
    }
    Ok(None)
}

fn donor(rows: &Mat) -> bool {
    if rows.rows() < 36 {
        return false;
    }
    let columns = rows.columns();
    let lo: Vec<f64> = columns.iter().map(|c| c.iter().copied().fold(f64::INFINITY, f64::min)).collect();
    let hi: Vec<f64> = columns.iter().map(|c| c.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect();
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| lo[i].total_cmp(&lo[j]));
    let mut reach = f64::NEG_INFINITY;
    for pair in order.windows(2) {
        reach = reach.max(hi[pair[0]]);
        if lo[pair[1]] >= reach {
            return false;
        }
    }
    let unit: Vec<Vec<f64>> = (0..3)
        .map(|j| {
            let mut q: Vec<f64> = columns[j].iter().map(|v| (v - lo[j]) / (hi[j] - lo[j])).collect();
            let centre = q.iter().sum::<f64>() / q.len() as f64;
            q.iter_mut().for_each(|v| *v -= centre);
            let length = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            q.iter_mut().for_each(|v| *v /= length);
            q
        })
        .collect();
    let overlaps = [dot(&unit[0], &unit[1]), dot(&unit[0], &unit[2]), dot(&unit[1], &unit[2])];
    let largest = overlaps.iter().fold(0_f64, |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.max(v.abs()) });
    if largest > 1. - 1e-10 {
        return false;
    }
    let block = rows.rows().min(96);
    let mut violated = [false; 4];
    for i in 0..block {
        for j in i + 1..block {
            let sign = |column: usize| {
                let difference = rows[(i, column)] - rows[(j, column)];
                if difference > 0. {
                    1.
                } else if difference < 0. {
                    -1.
                } else {
                    difference
                }
            };
            let (x, y, z) = (sign(0), sign(1), sign(2));
            for (slot, (a, b)) in violated.iter_mut().zip([(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)]) {
                *slot |= (a * x >= 0. && b * y >= 0. && z < 0.) || (a * x <= 0. && b * y <= 0. && z > 0.);
            }
        }
    }
    violated.contains(&false)
}

type Parameters = (f64, f64, f64, Vec<f64>);

fn charts(data: &[Mat], donor: usize, tolerance: f64, sink: &mut dyn FnMut(Parameters) -> bool) -> Result<bool, Failure> {
    let panel = unique_rows(&data[donor]);
    if panel.rows() < 36 {
        return Ok(false);
    }
    let (lo, hi) = panel.as_slice().iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let (center, scale) = (0.5 * lo + 0.5 * hi, 0.5 * hi - 0.5 * lo);
    let stacked = |rows: &Mat| -> Vec<f64> { (0..3).flat_map(|j| rows.col_iter(j).map(|v| (v - center) / scale).collect::<Vec<_>>()).collect() };
    let t = stacked(&panel);
    let Some((r, mut state, rank)) = smooth(&t, tolerance)? else { return Ok(false) };
    if let Some(found) = shift(&t, r, &state, rank)?
        && sink((center, scale, 0., found))
    {
        return Ok(true);
    }
    if data.len() > 1 {
        let mut others = Vec::new();
        for (i, rows) in data.iter().enumerate() {
            if i != donor && rows.rows() > 7 {
                let b = stacked(rows);
                if b.iter().fold(0_f64, |m, v| m.max(v.abs())) > 2. {
                    return Ok(false);
                }
                let kernel = features(&b, r);
                others.push((b, kernel));
            }
        }
        if !others.is_empty()
            && let Some((joint, _, _)) = solve(&t, &features(&t, r), Some(state.clone()), &others)?
        {
            state = joint;
        }
    }
    Ok(sink((center, scale, r, state.3)))
}

fn read(data: &[Mat], parameters: Parameters, tolerance: f64) -> Result<Option<Vec<Law>>, Failure> {
    let (center, scale, bandwidth, coefficients) = parameters;
    let chart = Arc::new(Coordinate::Germ(Germ::new(center, scale, bandwidth, coefficients)?));
    let mut laws = Vec::with_capacity(data.len());
    for panel in data {
        let Some(law) = read_law(&chart, panel, tolerance)? else { return Ok(None) };
        laws.push(law);
    }
    Ok(Some(laws))
}

pub(crate) fn induce(data: &[Mat], tolerance: f64) -> Result<Option<Vec<Law>>, Failure> {
    if !(0. < tolerance && tolerance < 1.) {
        return Err(Failure::Value("expected a relative tolerance in (0,1)"));
    }
    if data.iter().any(|a| a.cols() != 3 || a.rows() < 7 || !a.is_finite() || (0..3).any(|j| ptp(&a.col(j)) == 0.)) {
        return Ok(None);
    }
    let mut candidates: Vec<usize> = (0..data.len()).filter(|&i| donor(&data[i])).collect();
    let weight = |i: usize| ptp(data[i].as_slice()) * (data[i].rows() as f64).sqrt();
    candidates.sort_by(|&i, &j| weight(j).total_cmp(&weight(i)));
    for i in candidates {
        let mut found = None;
        let search = charts(data, i, tolerance, &mut |parameters| {
            found = read(data, parameters, tolerance).ok().flatten();
            found.is_some()
        });
        if let (Ok(true), Some(found)) = (search, found) {
            return Ok(Some(found));
        }
    }
    Ok(None)
}
