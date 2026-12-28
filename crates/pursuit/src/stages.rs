use std::f64::consts::PI;

use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{
    Svd, argmax, argmin, argpartition, cho_factor, dot, max_abs, mean, median, pairwise_sum, ptp, qr, solve_triangular_mat, std as deviation,
};
use eqfind_optimize::{LsqMethod, LsqOptions, MinimizeScalarOptions, ScalarMethod, least_squares, minimize_scalar};

use crate::chart::{Chart, Path, Step, Wave, extended, trim};
use crate::library::{Library, Term, terms};
use crate::support::{
    PursuitError, argmax_abs, col_norms, flatnonzero, lstsq, matmul, max, maximum, min, norm, norm_along, pinv, power, reject, row_norms, sign, svd, svd_full,
};

pub(crate) type Sink<'a> = dyn FnMut(Path, Vec<Term>) -> Result<bool, PursuitError> + 'a;

fn columns(bank: &Mat, ids: &[usize]) -> Mat {
    bank.select_rows(ids).t()
}

fn leading(bank: &Mat, stop: usize) -> Mat {
    bank.slice_rows(0, stop).t()
}

fn normalized(mut a: Mat, norms: &[f64]) -> Mat {
    for i in 0..a.rows() {
        a.row_mut(i).iter_mut().zip(norms).for_each(|(v, s)| *v /= s);
    }
    a
}

fn scaled_fit(lib: &Library, ids: &[usize], target: &[f64], rcond: f64) -> Result<Vec<f64>, PursuitError> {
    let mut squares = Vec::with_capacity(target.len());
    let norms: Vec<f64> = ids.iter().map(|&i| norm_along(lib.bank.row(i), &mut squares)).collect();
    let design = normalized(columns(&lib.bank, ids), &norms);
    let mut beta = lstsq(&design, target, rcond)?;
    beta.iter_mut().zip(&norms).for_each(|(b, s)| *b /= s);
    Ok(beta)
}

fn centered(mut v: Vec<f64>) -> Vec<f64> {
    let middle = mean(&v);
    v.iter_mut().for_each(|x| *x -= middle);
    v
}

fn geomspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let (low, high) = (start.log10(), stop.log10());
    let step = (high - low) / (num - 1) as f64;
    let mut out: Vec<f64> = (0..num).map(|i| 10f64.powf(if i + 1 == num { high } else { i as f64 * step + low })).collect();
    out[0] = start;
    out[num - 1] = stop;
    out
}

pub(crate) struct Space<'a> {
    lib: &'a Library,
    stop: usize,
    q: Mat,
    qt: Mat,
    g: Mat,
    gt: Mat,
    joint_margin: f64,
}

// Bound the effect of replacing the polynomial columns A by their orthogonal
// basis Q before weighting. Column scaling cancels from each space; the error
// of the two QR factorizations is amplified by the inverse of the scaled R.
fn joint_margin(r: Mat, rows: usize) -> f64 {
    let d = r.rows();
    let norms = col_norms(&r);
    if !norms.iter().all(|x| (x * x).is_normal()) {
        return f64::INFINITY;
    }
    let Ok(inverse) = solve_triangular_mat(&normalized(r, &norms), &Mat::identity(d), false, false) else {
        return f64::INFINITY;
    };
    let unit = 128. * f64::EPSILON * rows as f64 * d as f64;
    let amplification = (d as f64).sqrt() * norm(inverse.as_slice());
    1e-8 + 4. * unit + (unit * amplification).powi(2)
}

impl<'a> Space<'a> {
    pub(crate) fn new(lib: &'a Library, stop: usize) -> Space<'a> {
        let (q, r) = qr(&leading(&lib.bank, stop));
        let joint_margin = joint_margin(r, lib.rows());
        let qt = q.t();
        let mut g = lib.design.select_rows(&lib.extras);
        let shadow = matmul(&matmul(&g, &q), &qt);
        g.as_mut_slice().iter_mut().zip(shadow.as_slice()).for_each(|(v, s)| *v -= s);
        let norms = row_norms(&g);
        for (i, &length) in norms.iter().enumerate() {
            let row = g.row_mut(i);
            if length < 1e-7 {
                row.fill(0.);
            }
            let floor = maximum(length, 1e-7);
            row.iter_mut().for_each(|v| *v /= floor);
        }
        let gt = g.t();
        Space { lib, stop, q, qt, g, gt, joint_margin }
    }

    fn separated(&self, w: &[f64], wz: &[f64]) -> bool {
        if !(self.joint_margin < 1.) {
            return false;
        }
        // Both diagonal weights are contractions. Principal directions with
        // cosine >= 1 - delta would give [WQ, WZQ] a squared minimum singular
        // value <= delta. A positive shifted Gram certifies a miss; otherwise
        // keep the original weighted QR/SVD and its coefficient recovery.
        let mut joint = Mat::zeros(w.len(), 2 * self.stop);
        for (i, row) in self.q.row_iter().enumerate() {
            let (left, right) = joint.row_mut(i).split_at_mut(self.stop);
            left.iter_mut().zip(row).for_each(|(v, x)| *v = x * w[i]);
            right.iter_mut().zip(row).for_each(|(v, x)| *v = x * wz[i]);
        }
        let mut gram = joint.gram();
        for i in 0..gram.rows() {
            gram[(i, i)] -= self.joint_margin;
        }
        gram.is_finite() && cho_factor(&gram, false).is_ok()
    }

    fn finish(&self, z: &[f64], r: &mut [f64], overlaps: &[f64], scratch: &mut Vec<f64>) -> (f64, usize) {
        let i = argmax_abs(overlaps);
        let g = self.g.row(i);
        scratch.clear();
        scratch.extend(g.iter().zip(r.iter()).map(|(a, b)| a * b));
        let along = pairwise_sum(scratch);
        r.iter_mut().zip(g).for_each(|(v, &b)| *v -= along * b);
        (norm_along(r, scratch) / norm_along(z, scratch), i)
    }

    pub(crate) fn defect(&self, z: &Mat) -> (Vec<f64>, Vec<usize>) {
        let shadow = matmul(&matmul(z, &self.q), &self.qt);
        let mut r = z.clone();
        r.as_mut_slice().iter_mut().zip(shadow.as_slice()).for_each(|(v, s)| *v -= s);
        let overlaps = matmul(&r, &self.gt);
        let mut scratch = Vec::with_capacity(z.cols());
        let mut loss = Vec::with_capacity(z.rows());
        let mut gate = Vec::with_capacity(z.rows());
        for t in 0..z.rows() {
            let (l, i) = self.finish(z.row(t), r.row_mut(t), overlaps.row(t), &mut scratch);
            loss.push(l);
            gate.push(i);
        }
        (loss, gate)
    }

    fn defect_one(&self, z: &[f64]) -> (f64, usize) {
        let mut r = reject(&self.qt, z);
        let overlaps = self.g.matvec(&r);
        self.finish(z, &mut r, &overlaps, &mut Vec::with_capacity(z.len()))
    }

    pub(crate) fn fit(&self, z: &[f64], i: usize) -> Result<Vec<Term>, PursuitError> {
        let mut ids: Vec<usize> = (0..self.stop).collect();
        ids.push(self.lib.extras[i]);
        let beta = scaled_fit(self.lib, &ids, z, 1e-11)?;
        Ok(trim(self.lib, &ids, &beta, 1e-9))
    }

    pub(crate) fn calibrated(&self, charts: &[&Chart], sink: &mut Sink) -> Result<bool, PursuitError> {
        let mut inputs: Vec<Vec<f64>> = Vec::new();
        let mut descriptors: Vec<(&Chart, i64, i64, f64)> = Vec::new();
        for &c in charts {
            let (lo, hi) = (min(&c.z), max(&c.z));
            let sign: i64 = if hi < 0. { -1 } else { 1 };
            let s = sign as f64;
            let powers: &[i64] = if hi * lo > 0. { &[1, 2, 0] } else { &[1] };
            for &root in powers {
                let v: Vec<f64> =
                    c.z.iter()
                        .map(|&z| match root {
                            0 => (s * z).ln(),
                            1 => s * z,
                            _ => (s * z) * (s * z),
                        })
                        .collect();
                let span = ptp(&v);
                if 1e-90 < span && span < 1e90 && max_abs(&v) < 30. * span {
                    inputs.push(v.iter().map(|x| x / span).collect());
                    descriptors.push((c, sign, root, span));
                }
            }
        }
        if inputs.is_empty() {
            return Ok(false);
        }
        let positive = geomspace(0.04, 25., 28);
        let grid: Vec<f64> = positive.iter().rev().map(|g| -g).chain(positive.iter().copied()).collect();
        let n = self.lib.rows();
        for (batch, vs) in inputs.chunks(10).enumerate() {
            let mut z = Mat::zeros(vs.len() * grid.len(), n);
            for (j, v) in vs.iter().enumerate() {
                for (g, &rate) in grid.iter().enumerate() {
                    let row = z.row_mut(j * grid.len() + g);
                    row.iter_mut().zip(v).for_each(|(o, &x)| *o = (x * rate).exp());
                    let middle = mean(row);
                    row.iter_mut().for_each(|o| *o -= middle);
                }
            }
            let scores = self.defect(&z).0;
            for (j, v) in vs.iter().enumerate() {
                let row = &scores[j * grid.len()..(j + 1) * grid.len()];
                let i = argmin(row);
                if row[i] > 0.035 {
                    continue;
                }
                let (c, sign, root, span) = descriptors[batch * 10 + j];
                let warped = |rate: f64| v.iter().map(|&x| (rate * x).exp()).collect::<Vec<f64>>();
                let loss = |rate: f64| {
                    let defect = self.defect_one(&centered(warped(rate))).0;
                    defect * defect
                };
                let (a, b) = (grid[i] / 1.3, grid[i] * 1.3);
                let options =
                    MinimizeScalarOptions { bounds: Some((a.min(b), a.max(b))), method: Some(ScalarMethod::Bounded), xatol: Some(1e-13), ..Default::default() };
                let fit = minimize_scalar(loss, &options).map_err(|_| PursuitError::Value("invalid bounds of the gain scan"))?;
                if fit.fun < 1e-8 {
                    let t = warped(fit.x);
                    let k = self.defect_one(&centered(t.clone())).1;
                    let step = Step::Scaled { sign, power: root, rate: fit.x / span };
                    if sink(extended(&c.path, step), self.fit(&t, k)?)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
}

pub(crate) fn folds(lib: &Library, charts: &[&Chart], sink: &mut Sink) -> Result<bool, PursuitError> {
    if charts.is_empty() {
        return Ok(false);
    }
    let n = lib.rows();
    let sketches: Vec<Vec<f64>> = (0..lib.carriers).map(|i| lib.bank.row(i).iter().map(|&v| sign(v)).collect()).collect();
    let first: Vec<usize> = (0..sketches.len()).map(|j| (0..=j).find(|&i| sketches[i] == sketches[j]).unwrap_or(j)).collect();
    for stop in [1 + lib.s.len(), lib.carriers, lib.cubic] {
        if stop > n / 3 {
            continue;
        }
        let (q, _) = qr(&leading(&lib.bank, stop));
        let qt = q.t();
        let ids: Vec<usize> = (0..stop).chain(lib.oscillators.iter().copied()).collect();
        let a = columns(&lib.bank, &ids);
        let inverse = pinv(&a)?;
        for c in charts {
            let outer: i64 = if max(&c.z) <= 0. { -1 } else { 1 };
            let t: Vec<f64> = c.z.iter().map(|&v| (outer as f64 * v).sqrt()).collect();
            let mut costs = vec![f64::NAN; sketches.len()];
            let mut sheets: Vec<Vec<f64>> = vec![Vec::new(); sketches.len()];
            for j in 0..sketches.len() {
                if first[j] != j {
                    costs[j] = costs[first[j]];
                    continue;
                }
                let mut y: Vec<f64> = t.iter().zip(&sketches[j]).map(|(a, b)| a * b).collect();
                let mut fit = Vec::new();
                for _ in 0..16 {
                    fit = q.matvec(&qt.matvec(&y));
                    let mut unchanged = true;
                    for ((v, &a), &f) in y.iter_mut().zip(&t).zip(&fit) {
                        let next = a * sign(f);
                        unchanged &= v.to_bits() == next.to_bits();
                        *v = next;
                    }
                    // The same input, including signed zeros, gives the same projection and signs.
                    if unchanged {
                        break;
                    }
                }
                costs[j] = y.iter().zip(&fit).fold(0., |acc, (a, b)| acc + (a - b) * (a - b)).sqrt();
                sheets[j] = y;
            }
            let i = argmin(&costs);
            if costs[i] > 0.4 * norm(&t) {
                continue;
            }
            let mut z = sheets[first[i]].clone();
            let mut beta = Vec::new();
            for _ in 0..10 {
                beta = inverse.matvec(&z);
                let b = a.matvec(&beta);
                let new: Vec<f64> = t.iter().zip(&b).map(|(v, s)| v.copysign(*s)).collect();
                if new == z {
                    break;
                }
                z = new;
            }
            if sink(extended(&c.path, Step::Pow { sign: outer, p: 2, q: 1 }), trim(lib, &ids, &beta, 1e-9))? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn common_direction(p: &Mat, q: &Mat) -> Result<Option<(Mat, Mat, Svd)>, PursuitError> {
    let (u, r) = qr(p);
    let (v, t) = qr(q);
    let product = matmul(&u.t(), &v);
    // Even when the original polynomial basis was ill-conditioned, we can
    // bound the largest singular value of the actual cross product directly.
    let mut gap = product.gram();
    let margin = 1e-9 + 32. * f64::EPSILON * gap.rows() as f64 * gap.cols() as f64;
    for i in 0..gap.rows() {
        let row = gap.row_mut(i);
        row.iter_mut().for_each(|x| *x = -*x);
        row[i] += 1. - margin;
    }
    let apart = gap.is_finite() && cho_factor(&gap, false).is_ok();
    if apart && !cfg!(feature = "audit") {
        return Ok(None);
    }
    let cross = svd_full(&product)?;
    if cross.s[0] < 1. - 1e-10 {
        return Ok(None);
    }
    assert!(!apart, "cross-product bound excluded a common direction");
    Ok(Some((r, t, cross)))
}

pub(crate) fn rational(lib: &Library, spaces: &[Space], c: &Chart, sink: &mut Sink) -> Result<bool, PursuitError> {
    let magnitudes: Vec<f64> = c.z.iter().map(|v| v.abs()).collect();
    let s = median(&magnitudes);
    if s == 0. {
        return Ok(false);
    }
    let n = c.z.len();
    let z: Vec<f64> = c.z.iter().map(|v| v / s).collect();
    let w: Vec<f64> = z.iter().map(|v| 1. / v.hypot(1.)).collect();
    let wz: Vec<f64> = w.iter().zip(&z).map(|(a, b)| a * b).collect();
    for stop in [lib.carriers, lib.cubic] {
        if stop * 3 > n {
            break;
        }
        let gates = stop == lib.carriers && c.path.len() <= 1;
        let apart = spaces.iter().find(|space| space.stop == stop).is_some_and(|space| space.separated(&w, &wz));
        if apart && !gates && !cfg!(feature = "audit") {
            continue;
        }
        let ids: Vec<usize> = (0..stop).collect();
        let a = leading(&lib.bank, stop);
        let weighted = |weight: &[f64]| {
            let mut out = a.clone();
            for (i, &f) in weight.iter().enumerate() {
                out.row_mut(i).iter_mut().for_each(|v| *v *= f);
            }
            out
        };
        let (p, q) = (weighted(&w), weighted(&wz));
        let direction = if apart && !cfg!(feature = "audit") { None } else { common_direction(&p, &q)? };
        let Some((r, t, cross)) = direction else {
            if gates {
                let mut joint = Mat::hstack(&[&p, &q.map(|v| -v)]);
                let norms = col_norms(&joint);
                joint = normalized(joint, &norms);
                let (basis, tri) = qr(&joint);
                let basis_t = basis.t();
                let negated: Vec<f64> = wz.iter().map(|v| -v).collect();
                for (side, weight) in [&w, &negated].into_iter().enumerate() {
                    let mut gates = lib.bank.select_rows(&lib.extras);
                    for i in 0..gates.rows() {
                        gates.row_mut(i).iter_mut().zip(weight.iter()).for_each(|(g, f)| *g *= f);
                    }
                    let proj = matmul(&gates, &basis);
                    let mut rest = matmul(&proj, &basis_t);
                    rest.as_mut_slice().iter_mut().zip(gates.as_slice()).for_each(|(r, g)| *r = g - *r);
                    let residual = row_norms(&rest);
                    let sizes = row_norms(&gates);
                    let inside: Vec<usize> = (0..residual.len()).filter(|&j| residual[j] < 1e-8 * sizes[j]).take(3).collect();
                    for j in inside {
                        let target: Vec<f64> = proj.row(j).iter().map(|v| -v).collect();
                        let mut h = lstsq(&tri, &target, 1e-11)?;
                        h.iter_mut().zip(&norms).for_each(|(b, f)| *b /= f);
                        let (top, bottom) = h.split_at(stop);
                        let scaled: Vec<f64> = top.iter().map(|b| b * s).collect();
                        let mut num = trim(lib, &ids, &scaled, 1e-9);
                        let mut den = trim(lib, &ids, bottom, 1e-9);
                        if side == 1 {
                            den.push((lib.extras[j], 1.));
                        } else {
                            num.push((lib.extras[j], s));
                        }
                        if !num.is_empty() && !den.is_empty() && sink(extended(&c.path, Step::Den(den)), num)? {
                            return Ok(true);
                        }
                    }
                }
            }
            continue;
        };
        assert!(!apart, "weighted space bound excluded a common direction");
        let mut top = lstsq(&r, &cross.u.col(0), 1e-11)?;
        top.iter_mut().for_each(|b| *b *= s);
        let num = trim(lib, &ids, &top, 1e-9);
        let den = trim(lib, &ids, &lstsq(&t, cross.vt.row(0), 1e-11)?, 1e-9);
        if !num.is_empty() && !den.is_empty() && sink(extended(&c.path, Step::Den(den)), num)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn possible_interaction(lib: &Library, space: &Space, residuals: &[Vec<f64>]) -> bool {
    let rank = space.stop + residuals.len();
    let m = rank + 6;
    if lib.mixed.len() * lib.extras.len() < 4096 || m >= lib.rows() || lib.rows() > 32768 {
        return true;
    }
    let column = |j| if j < space.stop { space.qt.row(j) } else { &residuals[j - space.stop][..] };
    const ORTHOGONAL: f64 = 1e-10;
    let lengths: Vec<_> = residuals.iter().map(|r| norm(r)).collect();
    if lengths.iter().any(|v| !(1e-60..=1e60).contains(v)) {
        return true;
    }
    let contrast = |rows: usize| {
        let probes = Mat::from_fn(rows, rank + 1, |i, j| if j == rank { scatter(i as u64) } else { column(j)[i] });
        let w = qr(&probes).0.col(rank);
        if !(0.99..1.01).contains(&norm(&w)) {
            return None;
        }
        for j in 0..rank {
            let length = if j < space.stop { 1. } else { lengths[j - space.stop] };
            let overlap = dot(&column(j)[..rows], &w) / length;
            if !(-ORTHOGONAL..=ORTHOGONAL).contains(&overlap) {
                return None;
            }
        }
        Some(w)
    };
    let Some(w) = contrast(m) else {
        return true;
    };
    let limits = |ids: &[usize]| {
        ids.iter()
            .map(|&i| {
                let row = lib.bank.row(i);
                (max_abs(row), dot(row, row).sqrt())
            })
            .collect::<Vec<_>>()
    };
    let left = limits(&lib.mixed);
    let right = limits(&lib.extras);
    if left.iter().chain(&right).any(|&(_, v)| !(1e-36..=1e36).contains(&v)) {
        return true;
    }
    let a = Mat::from_fn(left.len(), m, |i, k| lib.bank[(lib.mixed[i], k)] * w[k]);
    let b = Mat::from_fn(m, right.len(), |k, j| lib.bank[(lib.extras[j], k)]);
    let moments = a.matmul(&b);
    let full = contrast(lib.rows());
    let projected: Vec<_> = residuals.iter().map(|r| reject(&space.qt, r)).collect();
    let slack = rank as f64 * (ORTHOGONAL + 64. * f64::EPSILON * lib.rows() as f64);
    let mut gate = Vec::with_capacity(lib.rows());
    // The extra gates occur in the same order among the mixed rows.
    let mut extra_rows = Vec::with_capacity(lib.extras.len());
    for (i, row) in moments.row_iter().enumerate() {
        let (peak, size) = left[i];
        let single = lib.extras.get(extra_rows.len()) == Some(&lib.mixed[i]);
        for (j, (&value, &(other, length))) in row.iter().zip(&right).enumerate() {
            let threshold = 2e-6 * (peak * length).min(other * size);
            if value.abs() > threshold {
                continue;
            }
            // The product is symmetric, but its two weighted moments can round
            // differently. Reuse the reverse check only if it passed the screen.
            if single && j < extra_rows.len() && moments[(extra_rows[j], extra_rows.len())].abs() <= threshold {
                continue;
            }
            gate.clear();
            gate.extend(lib.bank.row(lib.mixed[i]).iter().zip(lib.bank.row(lib.extras[j])).map(|(x, y)| x * y));
            let mag = norm(&gate);
            if mag < 1e-80 {
                return true;
            }
            // If h = (I - QQ')g is parallel to r to within 1e-8 in cosine,
            // its component orthogonal to r is at most sqrt(2e-8) ||h||.
            // Estimate ||h|| from <h,r> = <g,(I - QQ')r> in that case, so
            // a single contrast can rule out a full projection of the gate.
            let excluded = full.as_ref().is_some_and(|w| {
                let evidence = dot(w, &gate).abs() - slack * mag;
                evidence > 0. && (evidence > 4e-4 * mag || projected.iter().zip(&lengths).all(|(r, &lr)| evidence > 2e-4 * dot(&gate, r).abs() / lr))
            });
            if excluded && !cfg!(feature = "audit") {
                continue;
            }
            let perp = reject(&space.qt, &gate);
            let len = norm(&perp);
            if len < 0.5e-8 * mag {
                continue;
            }
            if residuals.iter().zip(&lengths).any(|(r, &lr)| dot(&perp, r).abs() >= (1. - 1e-8) * len * lr) {
                assert!(!excluded, "full contrast excluded a parallel interaction");
                return true;
            }
        }
        if single {
            extra_rows.push(i);
        }
    }
    false
}

pub(crate) fn interactions(lib: &Library, space: &Space, charts: &[&Chart], sink: &mut Sink) -> Result<bool, PursuitError> {
    let residuals: Vec<_> = charts.iter().map(|c| reject(&space.qt, &c.z)).collect();
    let possible = possible_interaction(lib, space, &residuals);
    if !possible && !cfg!(feature = "audit") {
        return Ok(false);
    }
    let (a, b) = (lib.bank.select_rows(&lib.mixed), lib.bank.select_rows(&lib.extras));
    let width = b.rows();
    let sizes = matmul(&a.map(|v| v * v), &b.map(|v| v * v).t()).map(f64::sqrt);
    let bt = b.t();
    let ids: Vec<usize> = (0..space.stop).collect();
    for (c, residual) in charts.iter().zip(residuals) {
        let mut weighted = a.clone();
        for i in 0..weighted.rows() {
            weighted.row_mut(i).iter_mut().zip(&residual).for_each(|(v, r)| *v *= r);
        }
        let mut corr = matmul(&weighted, &bt);
        corr.as_mut_slice().iter_mut().zip(sizes.as_slice()).for_each(|(v, &size)| *v = v.abs() / maximum(size, 1e-100));
        let flat = corr.as_slice();
        if flat.len() < 4 {
            return Err(PursuitError::Value("fewer than four gate products to rank"));
        }
        let order = argpartition(flat, flat.len() - 4);
        for &at in &order[flat.len() - 4..] {
            let (i, j) = (at / width, at % width);
            let gate: Vec<f64> = a.row(i).iter().zip(b.row(j)).map(|(p, q)| p * q).collect();
            let perp = reject(&space.qt, &gate);
            let length = norm(&perp);
            if length < 1e-8 * sizes[(i, j)] {
                continue;
            }
            let scale = dot(&residual, &perp) / (length * length);
            let left: Vec<f64> = residual.iter().zip(&perp).map(|(r, p)| r - scale * p).collect();
            if norm(&left) > 1e-6 * norm(&residual) {
                continue;
            }
            assert!(possible, "annihilating contrast excluded a valid interaction");
            let target: Vec<f64> = c.z.iter().zip(&gate).map(|(z, g)| z - scale * g).collect();
            let beta = lstsq(&leading(&lib.bank, space.stop), &target, 1e-11)?;
            let step = Step::Product(lib.mixed[i], lib.extras[j], scale);
            if sink(extended(&c.path, step), trim(lib, &ids, &beta, 1e-9))? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(crate) fn periodic(lib: &Library, c: &Chart, sink: &mut Sink) -> Result<bool, PursuitError> {
    let t = &c.z;
    let n = t.len();
    let mut indices: Vec<usize> = (0..lib.cubic).chain(lib.oscillators.iter().copied()).collect();
    let mut rates = vec![1.; indices.len()];
    let delta = (0.5 + 0.85) - 0.5;
    for i in 0..lib.s.len() {
        let spread = deviation(&lib.x.col(i));
        for g in 0..56 {
            indices.push(i + 1);
            rates.push((0.5 + g as f64 * delta) / spread);
        }
    }
    let count = indices.len();
    let mut s = Mat::zeros(count, n);
    let mut co = Mat::zeros(count, n);
    for (k, (&row, &rate)) in indices.iter().zip(&rates).enumerate() {
        for (r, &v) in lib.bank.row(row).iter().enumerate() {
            let angle = rate * v;
            s[(k, r)] = angle.sin();
            co[(k, r)] = angle.cos();
        }
    }
    let weighted = |m: &Mat| {
        let mut out = m.clone();
        for k in 0..count {
            out.row_mut(k).iter_mut().zip(t).for_each(|(v, w)| *v *= w);
        }
        out
    };
    let (st, ct) = (weighted(&s), weighted(&co));
    let (s_t, co_t) = (s.t(), co.t());
    let sc = matmul(&st, &co_t);
    let ss = matmul(&st, &s_t);
    let cc = matmul(&ct, &co_t);
    for turn in [1., -1.] {
        let re = |i: usize, j: usize| cc[(i, j)] - turn * ss[(i, j)];
        let im = |i: usize, j: usize| sc[(i, j)] + turn * sc[(j, i)];
        let peak: Vec<f64> = (0..count * count).map(|at| re(at / count, at % count).powi(2) + im(at / count, at % count).powi(2)).collect();
        let at = argmax(&peak);
        let (i, j) = (at / count, at % count);
        if peak[at] < (0.2 * n as f64).powi(2) {
            continue;
        }
        let phase = -im(i, j).atan2(re(i, j));
        let mut ids = vec![0usize];
        let mut beta = vec![phase];
        for (row, rate) in [(indices[i], rates[i]), (indices[j], turn * rates[j])] {
            if row == 0 {
                continue;
            }
            match ids.iter().position(|&k| k == row) {
                Some(k) => beta[k] += rate,
                None => {
                    ids.push(row);
                    beta.push(0. + rate);
                }
            }
        }
        for _ in 0..4 {
            let a = columns(&lib.bank, &ids);
            let options = LsqOptions {
                jac: Some(Box::new(|b: &[f64]| {
                    let mut jac = a.clone();
                    for (r, angle) in a.matvec(b).into_iter().enumerate() {
                        let slope = -angle.sin();
                        jac.row_mut(r).iter_mut().for_each(|v| *v *= slope);
                    }
                    jac
                })),
                method: LsqMethod::Lm,
                max_nfev: Some(25),
                ..Default::default()
            };
            let fit = least_squares(|b: &[f64]| a.matvec(b).iter().zip(t).map(|(angle, v)| angle.cos() - v).collect(), &beta, &options)
                .map_err(|_| PursuitError::Value("the phase fit cannot start"))?;
            let mut offset = fit.x[0];
            if fit.cost < 0.02 * n as f64 {
                let quadrant = (offset * 2. / PI).round_ties_even();
                let (mut wave, mut scale) = (Wave::Cos, 1);
                if (offset - quadrant * PI / 2.).abs() < 1e-10 {
                    (wave, scale) = [(Wave::Cos, 1), (Wave::Sin, -1), (Wave::Cos, -1), (Wave::Sin, 1)][quadrant.rem_euclid(4.) as usize];
                    offset = 0.;
                }
                if sink(extended(&c.path, Step::Apply(wave, scale)), terms(&ids[1..], &fit.x[1..], offset))? {
                    return Ok(true);
                }
                if fit.cost < 1e-20 {
                    return Ok(false);
                }
            }
            let slope: Vec<f64> = a.matvec(&fit.x).iter().zip(&fit.fun).map(|(angle, f)| f * angle.sin()).collect();
            let mut improvement: Vec<f64> = lib.design.matvec(&slope).iter().map(|v| v.abs()).collect();
            ids.iter().for_each(|&k| improvement[k] = 0.);
            ids.push(argmax(&improvement));
            beta = fit.x;
            beta.push(0.);
        }
    }
    Ok(false)
}

pub(crate) fn exchange(lib: &Library, c: &Chart, sink: &mut Sink) -> Result<bool, PursuitError> {
    let z = &c.z;
    let norms = row_norms(&lib.bank);
    let mut a = lib.bank.clone();
    for (i, &length) in norms.iter().enumerate() {
        let divisor = if length > 0. { length } else { f64::INFINITY };
        a.row_mut(i).iter_mut().for_each(|v| *v /= divisor);
    }
    let finite = a.is_finite();
    let mut ids = vec![0usize];
    for k in 1..9 {
        ids.push(usize::MAX);
        // A replacement depends only on the ordered support left in place.
        let mut choices: Vec<(Vec<usize>, usize)> = Vec::with_capacity(k + 1);
        for _ in 0..5 {
            let previous = ids.clone();
            for i in (0..=k).rev() {
                let fixed = (&ids[..i], &ids[i + 1..]);
                if let Some(&(_, winner)) = choices.iter().rev().find(|(support, _)| support.split_at(i) == fixed) {
                    ids[i] = winner;
                    continue;
                }
                let fixed: Vec<_> = fixed.0.iter().chain(fixed.1).copied().collect();
                let (q, _) = qr(&columns(&a, &fixed));
                let shadow = q.matvec(&q.tmatvec(z));
                let r: Vec<f64> = z.iter().zip(&shadow).map(|(a, b)| a - b).collect();
                let proj = if finite && q.is_finite() { a.matmul(&q) } else { matmul(&a, &q) };
                let overlap = a.matvec(&r);
                let mut gain: Vec<f64> = proj
                    .row_iter()
                    .zip(&overlap)
                    .map(|(p, o)| {
                        let rest = 1. - dot(p, p);
                        o.abs() / maximum(rest, 1e-14).sqrt()
                    })
                    .collect();
                fixed.iter().for_each(|&f| gain[f] = 0.);
                ids[i] = argmax(&gain);
                choices.push((fixed, ids[i]));
            }
            if previous == ids {
                break;
            }
        }
        let mut beta = lstsq(&columns(&a, &ids), z, 1e-12)?;
        beta.iter_mut().zip(&ids).for_each(|(b, &i)| *b /= norms[i]);
        if sink(c.path.clone(), trim(lib, &ids, &beta, 1e-9))? {
            return Ok(true);
        }
    }
    Ok(false)
}

struct Root<'a> {
    c: &'a Chart,
    ids: &'a [usize],
    h: Mat,
    extra: Mat,
}

fn scatter(index: u64) -> f64 {
    let mut z = index.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.
}

const SKETCHES: usize = 2;

struct Screen {
    lengths: [f64; SKETCHES],
    slack: f64,
}

impl Screen {
    fn new(space: &Space, frame: &Mat, query: usize, columns: &mut Vec<Vec<f64>>) -> Screen {
        let n = frame.cols();
        let mut overlap = 0f64;
        for (i, a) in frame.row_iter().enumerate() {
            overlap = space.qt.matvec(a).iter().fold(overlap, |m, v| m.max(v.abs()));
            for (j, b) in frame.row_iter().enumerate().take(i + 1) {
                overlap = overlap.max((dot(a, b) - if i == j { 1. } else { 0. }).abs());
            }
        }
        let size = (space.stop + frame.rows()) as f64;
        columns.push(frame.row(0).to_vec());
        let mut lengths = [0.; SKETCHES];
        for (l, length) in lengths.iter_mut().enumerate() {
            let mut w: Vec<f64> = (0..n).map(|r| scatter(((query * SKETCHES + l) * n + r) as u64)).collect();
            for _ in 0..2 {
                w = reject(&space.qt, &w);
                w = reject(frame, &w);
            }
            *length = dot(&w, &w);
            columns.push(w);
        }
        Screen { lengths, slack: (100. * size * overlap).max(1e-10) }
    }

    fn admits(&self, norm2: f64, along: &[f64]) -> bool {
        let bound = 1e-6 * along[0] * along[0] + self.slack * norm2;
        !(0..SKETCHES).any(|l| along[1 + l] * along[1 + l] > bound * self.lengths[l])
    }
}

pub(crate) fn mixed_roots(lib: &Library, space: &Space, jobs: &[(&Chart, Vec<usize>)], sink: &mut Sink) -> Result<bool, PursuitError> {
    let stop = space.stop;
    let n = lib.rows();
    let mut queries: Vec<Root> = Vec::new();
    let mut frames: Vec<Mat> = Vec::new();
    for (c, ids) in jobs {
        let z = &c.z;
        let h = columns(&lib.bank, ids);
        let pairs = combinations_with_replacement(ids.len(), 2);
        let extra = Mat::from_fn(n, pairs.len(), |r, k| h[(r, pairs[k][0])] * h[(r, pairs[k][1])]);
        let mut lift = Mat::from_fn(n, pairs.len() + ids.len(), |r, k| if k < pairs.len() { extra[(r, k)] } else { h[(r, k - pairs.len())] * z[r] });
        let sizes: Vec<f64> = col_norms(&lift).iter().map(|&v| maximum(v, 1e-100)).collect();
        lift = normalized(lift, &sizes);
        let shadow = matmul(&space.q, &matmul(&space.qt, &lift));
        lift.as_mut_slice().iter_mut().zip(shadow.as_slice()).for_each(|(v, s)| *v -= s);
        let decomposition = svd(&lift)?;
        let kept: Vec<usize> = (0..decomposition.s.len()).filter(|&k| decomposition.s[k] > 1e-9).collect();
        let ut = decomposition.u.select_cols(&kept).t();
        let mut r: Vec<f64> = z.iter().map(|v| v * v).collect();
        let scale = norm(&r);
        r = reject(&space.qt, &r);
        r = reject(&ut, &r);
        let length = norm(&r);
        let root = Root { c, ids, h, extra };
        if length < 1e-9 * scale {
            if decode_root(lib, stop, &root, None, sink)? {
                return Ok(true);
            }
        } else if kept.len() + stop < n / 2 {
            let mut frame = Mat::zeros(1 + kept.len(), n);
            frame.row_mut(0).iter_mut().zip(&r).for_each(|(o, v)| *o = v / length);
            for k in 0..kept.len() {
                frame.row_mut(1 + k).copy_from_slice(ut.row(k));
            }
            queries.push(root);
            frames.push(frame);
        }
    }
    if queries.is_empty() {
        return Ok(false);
    }
    let mut directions = Vec::with_capacity(queries.len() * (1 + SKETCHES));
    let screens: Vec<Screen> = frames.iter().enumerate().map(|(j, frame)| Screen::new(space, frame, j, &mut directions)).collect();
    let directions = Mat::from_cols(&directions);
    // Batched products are only estimates. Keep the original dot reductions
    // wherever the denominator and alignment tests could both pass.
    let bases: Vec<_> = std::iter::once(&space.qt).chain(&frames).collect();
    let spans = Mat::vstack(&bases).t();
    let shared = dot(space.qt.as_slice(), space.qt.as_slice());
    // Bound the error in sums of squared dot products by the squared
    // Frobenius norms; the frame need not be exactly orthogonal.
    let units: Vec<_> = frames.iter().map(|frame| 16. * f64::EPSILON * (n + 4) as f64 * (1. + shared + dot(frame.as_slice(), frame.as_slice()))).collect();
    let mut squares = Vec::with_capacity(stop.max(n));
    for (block, gates) in lib.extras.chunks(16).enumerate() {
        let width = if block * 16 < lib.unary_count { stop } else { 1 + lib.s.len() };
        let mut mat = Mat::zeros(gates.len() * width, n);
        for (g, &gate) in gates.iter().enumerate() {
            for m in 0..width {
                let row = mat.row_mut(g * width + m);
                row.iter_mut().zip(lib.bank.row(gate)).zip(lib.bank.row(m)).for_each(|((o, a), b)| *o = a * b);
            }
        }
        let norm2: Vec<f64> = mat.row_iter().map(|row| dot(row, row)).collect();
        let screened = matmul(&mat, &directions);
        let admits = |i: usize, j: usize| screens[j].admits(norm2[i], &screened.row(i)[j * (1 + SKETCHES)..(j + 1) * (1 + SKETCHES)]);
        let active: Vec<_> = (0..mat.rows()).filter(|&i| cfg!(feature = "audit") || (0..queries.len()).any(|j| admits(i, j))).collect();
        if active.is_empty() {
            continue;
        }
        let estimates = if active.len() == mat.rows() { mat.matmul(&spans) } else { mat.select_rows(&active).matmul(&spans) };
        let free_est: Vec<_> = estimates.row_iter().zip(&active).map(|(row, &i)| norm2[i] - dot(&row[..stop], &row[..stop])).collect();
        let mut available = vec![None; active.len()];
        let mut start = stop;
        for (j, root) in queries.iter().enumerate() {
            let mut found = 0;
            let end = start + frames[j].rows();
            for (p, &i) in active.iter().enumerate() {
                let admitted = admits(i, j);
                if !admitted && !cfg!(feature = "audit") {
                    continue;
                }
                let row = &estimates.row(p)[start..end];
                let denom_est = free_est[p] - dot(&row[1..], &row[1..]);
                let slack = units[j] * norm2[i];
                let excluded = norm2[i].is_normal()
                    && denom_est.is_finite()
                    && (denom_est + slack <= norm2[i] * 1e-9 || row[0] * row[0] + slack < (1. - 1e-7) * denom_est);
                if excluded && !cfg!(feature = "audit") {
                    continue;
                }
                let probe = mat.row(i);
                let free = *available[p].get_or_insert_with(|| {
                    squares.clear();
                    squares.extend(space.qt.row_iter().map(|q| dot(q, probe).powi(2)));
                    norm2[i] - pairwise_sum(&squares)
                });
                squares.clear();
                squares.extend(frames[j].row_iter().map(|f| dot(f, probe).powi(2)));
                let denom = free - pairwise_sum(&squares[1..]);
                if denom > norm2[i] * 1e-9 && squares[0] >= (1. - 1e-7) * denom {
                    assert!(admitted, "the screen of query {j} excluded a probe that passes its test");
                    assert!(!excluded, "batched projection excluded a matching probe for query {j}");
                    if decode_root(lib, stop, root, Some((gates[i / width], i % width)), sink)? {
                        return Ok(true);
                    }
                    found += 1;
                    if found == 2 {
                        break;
                    }
                }
            }
            start = end;
        }
    }
    Ok(false)
}

fn decode_root(lib: &Library, stop: usize, root: &Root, pair: Option<(usize, usize)>, sink: &mut Sink) -> Result<bool, PursuitError> {
    let (c, ids) = (root.c, root.ids);
    let n = lib.rows();
    let mut d = leading(&lib.bank, stop);
    if let Some((i, j)) = pair {
        let product: Vec<f64> = lib.bank.row(i).iter().zip(lib.bank.row(j)).map(|(a, b)| a * b).collect();
        d = Mat::hstack(&[&d, &Mat::from_cols(&[product])]);
    }
    let bypassed = Mat::from_fn(n, ids.len(), |r, k| root.h[(r, k)] * c.z[r]);
    let a = Mat::hstack(&[&d, &root.extra, &bypassed]);
    let norms = col_norms(&a);
    let squared: Vec<f64> = c.z.iter().map(|v| v * v).collect();
    let mut beta = lstsq(&normalized(a, &norms), &squared, 1e-10)?;
    beta.iter_mut().zip(&norms).for_each(|(b, s)| *b /= s);
    let halves: Vec<f64> = beta[beta.len() - ids.len()..].iter().map(|b| 0.5 * b).collect();
    let bypass = trim(lib, ids, &halves, 1e-9);
    let t: Vec<f64> = c.z.iter().zip(lib.linear(&bypass)).map(|(z, b)| z - b).collect();
    let (lo, hi) = (min(&t), max(&t));
    if lo < 0. && 0. < hi {
        return Ok(false);
    }
    let outer: i64 = if hi <= 0. { -1 } else { 1 };
    let radicand: Vec<f64> = t.iter().map(|v| v * v).collect();
    let norms = &norms[..d.cols()];
    let mut b = lstsq(&normalized(d.clone(), norms), &radicand, 1e-10)?;
    b.iter_mut().zip(norms).for_each(|(v, s)| *v /= s);
    let miss: Vec<f64> = d.matvec(&b).iter().zip(&radicand).map(|(f, v)| f - v).collect();
    if norm(&miss) > 1e-6 * norm(&radicand) {
        return Ok(false);
    }
    let mut path = extended(&c.path, Step::Add(bypass));
    path.push(Step::Pow { sign: outer, p: 1, q: 2 });
    if let Some((i, j)) = pair {
        path.push(Step::Product(i, j, b[b.len() - 1]));
    }
    let polynomial: Vec<usize> = (0..stop).collect();
    sink(path, trim(lib, &polynomial, &b[..stop], 1e-9))
}

pub(crate) fn laurent(lib: &Library, charts: &[&Chart], sink: &mut Sink) -> Result<bool, PursuitError> {
    let x = &lib.x;
    let (n, d) = x.shape();
    if charts.is_empty() || x.as_slice().contains(&0.) || lib.laurent.len() * 2 > n {
        return Ok(false);
    }
    let mut lx = x.map(|v| v.abs().ln());
    let mut middle = vec![0.; d];
    for row in lx.row_iter() {
        middle.iter_mut().zip(row).for_each(|(m, v)| *m += v);
    }
    middle.iter_mut().for_each(|m| *m /= n as f64);
    for i in 0..n {
        lx.row_mut(i).iter_mut().zip(&middle).for_each(|(v, m)| *v -= m);
    }
    let slopes = pinv(&lx)?;
    let mut steps: Vec<Vec<i64>> = vec![vec![0; d]];
    let unit = |j: usize, size: i64| (0..d).map(|k| if k == j { size } else { 0 }).collect::<Vec<i64>>();
    let mut moves: Vec<Vec<i64>> = (0..d).map(|j| unit(j, 2)).collect();
    moves.extend((0..d).filter(|&j| min(&x.col(j)) > 0.).map(|j| unit(j, 1)));
    steps.extend(moves.iter().cloned());
    steps.extend(moves.iter().map(|m| m.iter().map(|v| -v).collect()));
    let gauges = Mat::from_fn(n, steps.len(), |r, k| x.row(r).iter().zip(&steps[k]).fold(1., |acc, (&v, &p)| acc * v.powf(-0.5 * p as f64)));
    let ids = &lib.laurent;
    let mut squares = Vec::with_capacity(n);
    let norms: Vec<f64> = ids.iter().map(|&i| norm_along(lib.bank.row(i), &mut squares)).collect();
    let (q, _) = qr(&normalized(columns(&lib.bank, ids), &norms));
    let qt = q.t();
    for c in charts {
        if c.z.contains(&0.) {
            continue;
        }
        let logz = centered(c.z.iter().map(|v| v.abs().ln()).collect());
        let b = slopes.matvec(&logz);
        if norm(&lx.matvec(&b)) < 0.45 * norm(&logz) {
            continue;
        }
        let (lo, hi) = (min(&c.z), max(&c.z));
        let same = lo * hi > 0.;
        let outer: i64 = if hi < 0. { -1 } else { 1 };
        let powers: &[i64] = if same { &[1, -1, 2, -2, 4, -4] } else { &[1, -1] };
        for &p in powers {
            let center: Vec<i64> = b.iter().map(|v| (p as f64 * v).round_ties_even() as i64).collect();
            if center.iter().any(|v| v.unsigned_abs() > 10) {
                continue;
            }
            let lifted: Vec<f64> =
                c.z.iter()
                    .zip(x.row_iter())
                    .map(|(&z, row)| power(outer as f64 * z, p as f64) / row.iter().zip(&center).fold(1., |acc, (&v, &e)| acc * v.powf(e as f64)))
                    .collect();
            let t = Mat::from_fn(n, steps.len(), |r, k| lifted[r] * gauges[(r, k)]);
            let sizes = col_norms(&t);
            let mut rest = matmul(&q, &matmul(&qt, &t));
            rest.as_mut_slice().iter_mut().zip(t.as_slice()).for_each(|(r, v)| *r = v - *r);
            let loss: Vec<f64> = col_norms(&rest).iter().zip(&sizes).map(|(a, b)| a / b).collect();
            for i in flatnonzero(&loss, |v| v < 1e-8) {
                let target = t.col(i);
                let wide = trim(lib, ids, &scaled_fit(lib, ids, &target, 1e-12)?, 1e-8);
                if wide.is_empty() {
                    continue;
                }
                let support: Vec<usize> = wide.iter().map(|term| term.0).collect();
                let fit = trim(lib, &support, &scaled_fit(lib, &support, &target, 1e-12)?, 1e-9);
                let mut path = extended(&c.path, Step::Pow { sign: outer, p: 1, q: p });
                path.push(Step::Monomial(steps[i].iter().zip(&center).map(|(step, mid)| 2 * mid + step).collect()));
                if sink(path, fit)? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geomspace_pins_its_ends() {
        let grid = geomspace(0.04, 25., 28);
        assert_eq!((grid.len(), grid[0], grid[27]), (28, 0.04, 25.));
        assert!(grid.windows(2).all(|w| w[0] < w[1]));
        let ratio = grid[1] / grid[0];
        assert!(grid.windows(2).all(|w| (w[1] / w[0] / ratio - 1.).abs() < 1e-12));
    }
}
