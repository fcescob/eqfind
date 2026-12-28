use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, dot, lstsq_gelsy, max_abs, norm, std, svd};
use eqfind_core::{Columns, Expr, Mat, Num};

// Change coordinates before fitting the small correction. A tiny wave is
// often visible only after subtracting the entire smooth subspace; a pole
// is much easier to see as a relation between *products* with the response.
struct Data<'a> {
    cols: Columns,
    axes: Vec<usize>,
    full: &'a [f64],
    y: &'a [f64],
    spread: f64,
}

impl Data<'_> {
    fn basis(&self, terms: &[Expr]) -> Option<Mat> {
        let mut a = Mat::zeros(self.y.len(), terms.len());
        for (j, e) in terms.iter().enumerate() {
            a.set_col(j, &predict(e, &self.cols)?[..self.y.len()]);
        }
        Some(a)
    }

    fn finish(&self, make: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        for number in [simple as fn(f64) -> Expr, Expr::float] {
            let e = make(number);
            if let Some(p) = predict(&e, &self.cols)
                && fvu(&p, self.full).is_some_and(|v| v < 1e-23)
                && p.iter().zip(self.full).all(|(p, y)| (p - y).abs() <= 2e-11 * (y.abs() + 1.))
            {
                return Some(e);
            }
        }
        None
    }
}

fn simple(x: f64) -> Expr {
    if let Some(r) = limit_denominator(x, 256)
        && (r.to_f64() - x).abs() < 1e-8 * x.abs()
    {
        Expr::num(Num::Rat(r))
    } else {
        Expr::float(x)
    }
}

fn sum(b: &[f64], terms: &[Expr], number: fn(f64) -> Expr) -> Expr {
    Expr::sum(b.iter().zip(terms).filter(|(v, _)| **v != 0.).map(|(&v, e)| number(v) * e))
}

fn normalize(a: &mut Mat) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if !scales.iter().all(|s| (1e-60..1e60).contains(s)) {
        return None;
    }
    let k = a.cols();
    for row in a.as_mut_slice().chunks_exact_mut(k) {
        for (z, s) in row.iter_mut().zip(&scales) {
            *z /= s;
        }
    }
    Some(scales)
}

struct Fit {
    beta: Vec<f64>,
    residual: Vec<f64>,
    error: f64,
}

fn fit(a: &mut Mat, y: &[f64]) -> Option<Fit> {
    let scales = normalize(a)?;
    let mut beta = lstsq_gelsy(a, y, Some(1e-11)).ok()?.x;
    let mut residual = a.matvec(&beta);
    for (r, t) in residual.iter_mut().zip(y) {
        *r = t - *r;
    }
    let error = norm(&residual);
    for (b, s) in beta.iter_mut().zip(scales) {
        *b /= s;
    }
    error.is_finite().then_some(Fit { beta, residual, error })
}

// In a smooth span H, test the reciprocal envelopes 1/H jointly for
// both quadratures. Keep coefficients by their contribution, not magnitude.
fn envelopes(data: &Data) -> Option<Expr> {
    let x: Vec<_> = data.axes.iter().copied().map(Expr::sym).collect();
    let mut terms = vec![Expr::one()];
    for (j, v) in x.iter().enumerate() {
        terms.push(v.clone());
        if !data.cols.col(data.axes[j]).contains(&0.) {
            terms.push(v * v.abs().log());
        }
        terms.extend(x[..=j].iter().map(|u| v * u));
    }
    let h = data.basis(&terms)?;
    let k = h.cols();
    let gates: Vec<_> = (0..k).filter(|&j| h.col_iter(j).all(|v| v != 0.)).collect();
    let g = gates.len();
    for v in x {
        let wave = [v.sin(), v.cos()];
        let w = data.basis(&wave)?;
        let mut a = Mat::from_fn(h.rows(), k + 2 * g, |i, j| if j < k { h[(i, j)] } else { w[(i, (j - k) / g)] / h[(i, gates[(j - k) % g])] });
        let Some(scales) = normalize(&mut a) else { continue };
        let Ok(ls) = lstsq_gelsy(&a, data.y, Some(1e-12)) else { continue };
        if a.row_iter().zip(data.y).any(|(row, t)| (dot(row, &ls.x) - t).abs() > 1e-11 * data.spread) {
            continue;
        }
        // Nearby envelopes can be nearly collinear over a short interval.
        // Re-estimate on successively smaller supports before thresholding.
        let mut keep: Vec<_> = (0..a.cols()).collect();
        let mut beta = ls.x;
        while keep.len() > 1 {
            let peak = max_abs(&beta);
            let mut ids: Vec<_> = (0..keep.len()).filter(|&j| beta[j].abs() > 1e-10 * peak).collect();
            if ids.len() == keep.len() && ids.len() <= 12 {
                break;
            }
            if ids.len() > 12 {
                ids.sort_unstable_by(|&i, &j| beta[j].abs().total_cmp(&beta[i].abs()));
                ids.truncate(12);
            }
            keep = ids.iter().map(|&j| keep[j]).collect();
            beta = lstsq_gelsy(&a.select_cols(&keep), data.y, Some(1e-12)).ok()?.x;
        }
        if !keep.iter().any(|&j| j >= k) {
            continue;
        }
        let law = data.finish(|number| {
            Expr::sum(keep.iter().zip(&beta).map(|(&j, b)| {
                let c = number(b / scales[j]);
                if j < k { c * &terms[j] } else { c * &wave[(j - k) / g] / &terms[gates[(j - k) % g]] }
            }))
        });
        if law.is_some() {
            return law;
        }
    }
    None
}

// Separate a rank-one product of coordinates and scalar functions.
// In the pure coordinate block, only the symmetric sums u_i v_j + u_j v_i
// are observed. A scalar column fixes u and hence resolves that ambiguity.
fn factors(coeff: &[f64], n: usize, m: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut a = Mat::zeros(n, n + m);
    let mut k = 0;
    for i in 0..n {
        for j in i..n + m {
            a[(i, j)] = coeff[k];
            k += 1;
        }
    }
    let (i, j) = (0..n).flat_map(|i| (n..n + m).map(move |j| (i, j))).max_by(|&p, &q| a[p].abs().total_cmp(&a[q].abs()))?;
    if a[(i, j)] == 0. {
        return None;
    }
    let u: Vec<_> = a.col_iter(j).map(|z| z / a[(i, j)]).collect();
    let mut v = a.row(i).to_vec();
    for l in 0..n {
        if i != l {
            v[l] = a[(i.min(l), i.max(l))] - u[l] * a[(i, i)];
        }
    }
    for p in 0..n {
        for q in p..n + m {
            let value = u[p] * v[q] + if p < q && q < n { u[q] * v[p] } else { 0. };
            if (value - a[(p, q)]).abs() > 1e-10 {
                return None;
            }
        }
    }
    Some((u, v))
}

// A linear trend in v,t is the zero-order chart for a rational surface.
// Find the null space of [y H | v H | t H], where H contains scalar
// functions and their products with the dimensionless coordinates. No
// leading coefficient of the numerator or denominator is assumed known.
fn relation(data: &Data, v: usize, i: usize, j: usize) -> Option<Expr> {
    let x = Expr::sym;
    let mut axes = vec![i, j];
    if !axes.contains(&v) {
        axes.push(v);
    }
    let mut coords = vec![Expr::one()];
    coords.extend(axes.iter().filter(|&&k| k != j).map(|&k| x(k) / x(j)));
    let functions: Vec<_> = axes.iter().flat_map(|&k| [x(k).abs().sqrt(), x(k).abs().log()]).collect();
    let mut terms = Vec::new();
    for (k, u) in coords.iter().enumerate() {
        terms.extend(coords[k..].iter().chain(&functions).map(|w| u * w));
    }
    let h = data.basis(&terms)?;
    let k = h.cols();
    let t = [x(v), x(i) / x(j)];
    let m = data.basis(&t)?;
    let mut a = Mat::from_fn(h.rows(), 3 * k, |r, l| {
        let f = if l < k { -data.y[r] } else { m[(r, l / k - 1)] };
        h[(r, l % k)] * f
    });
    let scales = normalize(&mut a)?;
    let mut ids: Vec<_> = (0..a.cols()).collect();
    let mut coeff = vec![0.; a.cols()];
    for pass in 0..4 {
        let s = svd(&a).ok()?;
        let last = ids.len() - 1;
        if s.s[last] > 1e-12 || s.s[last] > 1e-3 * s.s[last - 1] {
            return None;
        }
        let b = s.vt.row(last);
        let cutoff = max_abs(b) * if pass == 0 || ids.len() > 30 { 1e-6 } else { 1e-9 };
        let keep: Vec<_> = (0..ids.len()).filter(|&l| b[l].abs() > cutoff).collect();
        if keep.len() == ids.len() {
            for (&id, &c) in ids.iter().zip(b) {
                coeff[id] = c / scales[id];
            }
            break;
        }
        if keep.len() < 2 {
            return None;
        }
        ids = keep.iter().map(|&l| ids[l]).collect();
        a = a.select_cols(&keep);
    }
    let pivot = max_abs(&coeff[..k]);
    if pivot == 0. || ids.len() > 30 {
        return None;
    }
    for z in &mut coeff {
        *z /= pivot;
    }
    // Divide out common multiples of the denominator before rendering.
    let (den, num) = coeff.split_at_mut(k);
    let mut trend = [0.; 2];
    for (b, row) in trend.iter_mut().zip(num.chunks_exact_mut(k)) {
        let mut ratios: Vec<_> = row.iter().zip(den.iter()).filter(|(_, s)| **s != 0.).map(|(r, s)| r / s).collect();
        ratios.sort_unstable_by(f64::total_cmp);
        let med = ratios[ratios.len() / 2];
        if ratios.iter().filter(|&&v| (v - med).abs() <= 1e-8 * med.abs()).count() * 2 > ratios.len() {
            *b = med;
            for (r, s) in row.iter_mut().zip(den.iter()) {
                let rem = *r - med * s;
                *r = if rem.abs() < 1e-8 * r.abs() { 0. } else { rem };
            }
        }
    }
    // Clearing the denominator amplifies the dominant trend. Reproject
    // just the surviving numerator and trend columns in response units now
    // that the denominator's support is fixed.
    let active: Vec<_> = num.iter().enumerate().filter(|(_, v)| **v != 0.).map(|(i, _)| i).collect();
    if active.is_empty() {
        return None;
    }
    let offset: Vec<_> = (0..2).filter(|&j| trend[j] != 0.).collect();
    let mut design = Mat::zeros(h.rows(), offset.len() + active.len());
    for r in 0..h.rows() {
        let row = design.row_mut(r);
        let d = dot(h.row(r), den);
        for (u, &j) in row.iter_mut().zip(&offset) {
            *u = m[(r, j)];
        }
        for (u, &j) in row[offset.len()..].iter_mut().zip(&active) {
            *u = m[(r, j / k)] * h[(r, j % k)] / d;
        }
    }
    let next = fit(&mut design, data.y)?;
    for (&j, &v) in offset.iter().zip(&next.beta) {
        trend[j] = v;
    }
    for (&j, &v) in active.iter().zip(&next.beta[offset.len()..]) {
        num[j] = v;
    }
    let split = factors(den, coords.len(), functions.len());
    let render = |factored: bool| {
        data.finish(|number| {
            let rem = Expr::sum(num.chunks_exact(k).zip(&t).map(|(b, e)| e * sum(b, &terms, number)));
            let denominator = if factored && let Some((u, v)) = &split {
                sum(u, &coords, number) * (sum(v, &coords, number) + sum(&v[coords.len()..], &functions, number))
            } else {
                sum(den, &terms, number)
            };
            sum(&trend, &t, number) + rem / denominator
        })
    };
    // Near a pole even a small rank-one truncation can be consequential.
    if split.is_some()
        && let Some(e) = render(true)
    {
        return Some(e);
    }
    render(false)
}

fn rational(data: &Data) -> Option<Expr> {
    // Keep poles from suppressing the ordinary trend in this screening
    // regression. The implicit fit itself includes all the extreme rows.
    let mut ids: Vec<_> = (0..data.y.len()).collect();
    ids.sort_unstable_by(|&i, &j| data.y[i].total_cmp(&data.y[j]));
    let trim = ids.len() / 16;
    let ids = &ids[trim..ids.len() - trim];
    let y: Vec<_> = ids.iter().map(|&i| data.y[i]).collect();
    let spread = std(&y) * (y.len() as f64).sqrt();
    let mut candidates = Vec::new();
    for &i in &data.axes {
        for &j in &data.axes {
            if i == j {
                continue;
            }
            for &v in &data.axes {
                let mut a = Mat::from_fn(ids.len(), 3, |r, k| match k {
                    0 => 1.,
                    1 => data.cols.col(v)[ids[r]],
                    _ => data.cols.col(i)[ids[r]] / data.cols.col(j)[ids[r]],
                });
                if let Some(ls) = fit(&mut a, &y)
                    && ls.error < 0.5 * spread
                {
                    candidates.push((ls.error, v, i, j));
                }
            }
        }
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    candidates.into_iter().take(4).find_map(|(_, v, i, j)| relation(data, v, i, j))
}

// Variable projection on two profiles of a latent scalar p: a power
// correction to a product, or the two quadratures of a phase. Project
// the linear parameters out again after *every* step, including damping.
#[derive(Clone, Copy)]
enum Profile<'a> {
    Product { axis: &'a [f64], twice_power: i32 },
    Phase { base: &'a [f64], direction: &'a [f64] },
}

struct Section<'a> {
    inner: &'a Mat,
    trend: &'a Mat,
    profile: Profile<'a>,
    y: &'a [f64],
}

struct Point {
    lin: Fit,
    design: Mat,
    p: Vec<f64>,
}

impl Section<'_> {
    fn project(&self, w: &[f64]) -> Option<Point> {
        let k = self.inner.cols();
        let mut p = self.inner.matvec(&w[..k]);
        let m = self.trend.cols();
        let mut rhs = std::borrow::Cow::Borrowed(self.y);
        let extra = match self.profile {
            Profile::Product { .. } => 1,
            Profile::Phase { .. } => 2,
        };
        let mut design = Mat::zeros(p.len(), m + extra);
        for (i, z) in p.iter_mut().enumerate() {
            let (trend, rest) = design.row_mut(i).split_at_mut(m);
            match self.profile {
                Profile::Product { axis, twice_power } => {
                    rhs.to_mut()[i] -= *z * axis[i];
                    for (a, v) in trend.iter_mut().zip(self.trend.row(i)) {
                        *a = *z * v;
                    }
                    rest[0] = z.abs().sqrt().powi(twice_power);
                }
                Profile::Phase { base, direction } => {
                    *z /= base[i] + w[k] * direction[i];
                    trend.copy_from_slice(self.trend.row(i));
                    (rest[0], rest[1]) = z.sin_cos();
                }
            }
        }
        let lin = fit(&mut design, &rhs)?;
        Some(Point { lin, design, p })
    }

    fn step(&self, w: &[f64], pt: &Point) -> Option<Vec<f64>> {
        let k = self.inner.cols();
        let m = self.trend.cols();
        let off = pt.design.cols();
        let b = &pt.lin.beta;
        let mut a = Mat::zeros(pt.p.len(), off + w.len());
        for (i, &z) in pt.p.iter().enumerate() {
            let (design, jac) = a.row_mut(i).split_at_mut(off);
            design.copy_from_slice(pt.design.row(i));
            let slope = match self.profile {
                Profile::Product { axis, twice_power } => {
                    axis[i] + dot(self.trend.row(i), &b[..m]) + 0.5 * twice_power as f64 * b[m] * z.abs().sqrt().powi(twice_power) / z
                }
                Profile::Phase { base, direction } => {
                    let (s, c) = z.sin_cos();
                    let g = (b[m] * c - b[m + 1] * s) / (base[i] + w[k] * direction[i]);
                    jac[k] = -g * z * direction[i];
                    g
                }
            };
            for (j, v) in jac.iter_mut().zip(self.inner.row(i)) {
                *j = slope * v;
            }
        }
        let scales = normalize(&mut a)?;
        let mut step = lstsq_gelsy(&a, &pt.lin.residual, Some(1e-11)).ok()?.x;
        for (z, v) in step[off..].iter_mut().zip(&scales[off..]) {
            *z /= v;
        }
        step.drain(..off);
        Some(step)
    }

    fn optimize(&self, w: &mut [f64], tol: f64, steps: usize) -> Option<Fit> {
        let mut pt = self.project(w)?;
        let initial = pt.lin.error;
        let mut trial = vec![0.; w.len()];
        for pass in 0..steps {
            if pt.lin.error <= tol {
                break;
            }
            let delta = self.step(w, &pt)?;
            let next = (0..6).find_map(|power| {
                let factor = 0.5_f64.powi(power);
                for ((t, &v), &g) in trial.iter_mut().zip(w.iter()).zip(&delta) {
                    *t = v + factor * g;
                }
                self.project(&trial).filter(|q| q.lin.error < pt.lin.error * (1. - 1e-8))
            });
            let Some(q) = next else { break };
            // Pay for deep projection only while the residual contracts.
            // A phase fit may follow a curved ridge before entering its
            // local basin, so this test applies to products alone.
            if matches!(self.profile, Profile::Product { .. })
                && q.lin.error > tol * 100.
                && ((pass == 2 && q.lin.error > 0.4 * initial) || (pass > 3 && q.lin.error > 0.999 * pt.lin.error))
            {
                break;
            }
            w.copy_from_slice(&trial);
            pt = q;
        }
        Some(pt.lin)
    }
}

fn support(w: &[f64], h: &Mat, floor: f64) -> Vec<usize> {
    let scales = h.col_norms();
    let peak = scales.iter().zip(w).map(|(s, b)| s * b.abs()).fold(floor, f64::max);
    (0..h.cols()).filter(|&j| scales[j] * w[j].abs() > 1e-8 * peak).collect()
}

// Once the weak directions are identified, refit on the surviving
// subspaces. Simply zeroing coefficients in a nearly dependent span
// can leave a much larger error than the original fit.
fn compact(section: &Section, w: &mut [f64], beta: &mut [f64], scale: f64) -> Option<()> {
    let k = section.inner.cols();
    let m = section.trend.cols();
    let active = support(&w[..k], section.inner, 0.);
    let mut linear = support(&beta[..m], section.trend, if matches!(section.profile, Profile::Phase { .. }) { scale } else { 0. });
    if active.is_empty() {
        return None;
    }
    if linear.is_empty() {
        linear.push(0);
    }
    let inner = section.inner.select_cols(&active);
    let trend = section.trend.select_cols(&linear);
    let mut u: Vec<_> = active.iter().map(|&j| w[j]).chain(w[k..].iter().copied()).collect();
    let reduced = Section { inner: &inner, trend: &trend, ..*section };
    let ls = reduced.optimize(&mut u, 3e-15 * scale, 6)?;
    if ls.error > 1e-12 * scale {
        return None;
    }
    w.fill(0.);
    beta.fill(0.);
    for (j, b) in active.into_iter().chain(k..w.len()).zip(u) {
        w[j] = b;
    }
    for (j, b) in linear.into_iter().chain(m..beta.len()).zip(ls.beta) {
        beta[j] = b;
    }
    Some(())
}

// Conversely, when the nonlinear part dominates, its inverse power is
// already an estimate of the field. Regress the response on its products
// to determine the missing scale in the same gauge as the lifted fit.
fn inverse_seed(section: &Section, basis: &Mat, scales: &[f64], scale: f64) -> Option<Vec<f64>> {
    let Profile::Product { axis, twice_power } = section.profile else { return None };
    let target: Vec<_> = section.y.iter().map(|v| v.abs().powf(2. / twice_power as f64)).collect();
    if !all_finite(&target) {
        return None;
    }
    let mut seed = lstsq_gelsy(basis, &target, Some(1e-11)).ok()?.x;
    let p = basis.matvec(&seed);
    let m = section.trend.cols();
    let mut a = Mat::from_fn(p.len(), m + 2, |i, j| {
        if j < m {
            p[i] * section.trend[(i, j)]
        } else if j == m {
            p[i] * axis[i]
        } else {
            p[i].abs().sqrt().powi(twice_power)
        }
    });
    let ls = fit(&mut a, section.y)?;
    if ls.error > 0.2 * scale {
        return None;
    }
    for (v, s) in seed.iter_mut().zip(scales) {
        *v *= ls.beta[m] / s;
    }
    Some(seed)
}

// In a lifted product [z, 1, x, ...] ⊗ H the z block estimates the
// latent field up to scale, even if the remaining blocks are dependent.
// Absorb that scale into the other coefficients and continue on the
// rank-one manifold, keeping the z coefficient normalized to unity.
fn product(data: &Data, axis: usize) -> Option<Expr> {
    let z = Expr::sym(axis);
    let mut trend = vec![Expr::one()];
    trend.extend(data.axes.iter().copied().filter(|&i| i != axis).map(Expr::sym));
    let mut terms = vec![Expr::one(), z.sin(), z.cos()];
    for &i in &data.axes {
        if i == axis || data.cols.col(i).contains(&0.) {
            continue;
        }
        let u = &Expr::sym(i);
        terms.extend(trend.iter().filter(|&v| v != u).map(|v| v / u));
        terms.extend([z.sin() / u, z.cos() / u]);
    }
    let inner = data.basis(&terms)?;
    let m = data.basis(&trend)?;
    let k = inner.cols();
    let a = data.cols.col(axis);
    let mut lift = Mat::from_fn(data.y.len(), k * (m.cols() + 1), |i, j| {
        let multiplier = if j < k { a[i] } else { m[(i, j / k - 1)] };
        inner[(i, j % k)] * multiplier
    });
    let scales = normalize(&mut lift)?;
    let beta = lstsq_gelsy(&lift, data.y, Some(1e-11)).ok()?.x;
    let error = lift.row_iter().zip(data.y).map(|(r, t)| (t - dot(r, &beta)).powi(2)).sum::<f64>().sqrt() / data.spread;
    let field = |b: &[f64]| b[..k].iter().zip(&scales).map(|(v, s)| v / s).collect::<Vec<_>>();
    // When the high-degree columns are nearly collinear the coefficients
    // of the lifted fit can be huge even at small residual. Also launch from
    // a uniform field and from the identifiable part of the linear system,
    // using the relative lift defect as the singular-value cutoff.
    let mut seeds = Vec::with_capacity(3);
    if error < 0.08 {
        seeds.push(field(&beta));
        if (1e-10..0.04).contains(&error) {
            let mut flat = vec![0.; k];
            flat[0] = 1.;
            seeds.push(flat);
            if error < 0.005
                && let Ok(ls) = lstsq_gelsy(&lift, data.y, Some((4. * error).max(1e-5)))
            {
                seeds.push(field(&ls.x));
            }
        }
    }
    let mut basis = inner.clone();
    let scales = normalize(&mut basis)?;
    let recover = |section: &Section, w: &mut [f64], twice_power: i32| {
        let mut out = section.optimize(w, 1e-14 * data.spread, 24)?;
        if out.error > 1e-12 * data.spread {
            return None;
        }
        compact(section, w, &mut out.beta, data.spread)?;
        let gamma = out.beta.pop()?;
        data.finish(|number| {
            let p = sum(w, &terms, number);
            (&z + sum(&out.beta, &trend, number)) * &p + number(gamma) * p.abs().powr(twice_power.into(), 2)
        })
    };
    let mut w = Vec::with_capacity(k);
    for twice_power in [1, 3, 4, 6, -2] {
        let section = Section { inner: &inner, trend: &m, profile: Profile::Product { axis: a, twice_power }, y: data.y };
        for start in &seeds {
            w.clone_from(start);
            if let Some(law) = recover(&section, &mut w, twice_power) {
                return Some(law);
            }
        }
        if let Some(mut w) = inverse_seed(&section, &basis, &scales, data.spread)
            && let Some(law) = recover(&section, &mut w, twice_power)
        {
            return Some(law);
        }
    }
    None
}

// Scan harmonics by rotating one phasor per observation. The centered
// two-column Gram solve includes a free offset even for partial cycles.
fn frequency(h: &[f64], y: &[f64], spread: f64) -> Option<f64> {
    let step = 0.25 / std(h);
    let n = h.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let mut sums = [[0.; 6]; 40];
    for (&x, &t) in h.iter().zip(y) {
        let (a, b) = (x * step).sin_cos();
        let (mut s, mut c) = (a, b);
        for row in &mut sums {
            for (p, value) in row.iter_mut().zip([s, c, s * s, s * c, (t - mean) * s, (t - mean) * c]) {
                *p += value;
            }
            (s, c) = (s * b + c * a, c * b - s * a);
        }
    }
    let mut best = 0.25 * spread * spread;
    let mut freq = None;
    for (i, [s, c, ss, sc, ys, yc]) in sums.into_iter().enumerate() {
        let (u, v, w) = (ss - s * s / n, n - ss - c * c / n, sc - s * c / n);
        let det = u * v - w * w;
        if det > 1e-10 * n * n {
            let captured = (ys * ys * v + yc * yc * u - 2. * ys * yc * w) / det;
            if captured > best {
                best = captured;
                freq = Some((i + 1) as f64 * step);
            }
        }
    }
    freq
}

// Launch a phase from its one-dimensional spectrum. Continue the
// denominator one direction at a time; only then open the full numerator
// and baseline spans. A constant phase shift is already accounted for by
// the two quadratures, so the base denominator is omitted from the top.
fn angular(data: &Data, i: usize) -> Option<Expr> {
    let a = Expr::sym(i);
    let root = a.abs().sqrt();
    let log = a.abs().log();
    let one = Expr::one();
    let n = data.y.len();
    for (head, base) in [(&a, &root), (&a, &one), (&root, &one), (&log, &one), (&one, &a)] {
        let den = predict(base, &data.cols)?;
        let h = data.basis(std::slice::from_ref(head))?;
        for &j in &data.axes {
            if i == j {
                continue;
            }
            let b = Expr::sym(j);
            let dirs = [&b / &a, &a / &b, b.clone(), b.abs().sqrt(), b.abs().log()];
            let mut terms: Vec<_> = [&a, &root, &log, &one].into_iter().filter(|&t| t != base && t != head).cloned().collect();
            terms.insert(0, head.clone());
            terms.extend(dirs.iter().cloned());
            let baseline = [one.clone(), a.powi(-1), b.powi(-1), a.clone(), b.clone()];
            for dir in &dirs {
                let Some(v) = predict(dir, &data.cols) else { continue };
                // Initialize away from possible poles, on rows where
                // deformation of the chosen base is smallest.
                let mut ids: Vec<_> = (0..n).collect();
                let distance = |r: usize| (v[r] / den[r]).abs();
                let count = (n / 2).max(72);
                ids.select_nth_unstable_by(count, |&r, &s| distance(r).total_cmp(&distance(s)));
                let ids = &ids[..count];
                let y: Vec<_> = ids.iter().map(|&r| data.y[r]).collect();
                let carrier: Vec<_> = ids.iter().map(|&r| h[(r, 0)] / den[r]).collect();
                let spread = std(&y) * (count as f64).sqrt();
                let Some(freq) = frequency(&carrier, &y, spread) else { continue };
                let d0: Vec<_> = ids.iter().map(|&r| den[r]).collect();
                let d1: Vec<_> = ids.iter().map(|&r| v[r]).collect();
                let profile = Profile::Phase { base: &d0, direction: &d1 };
                let bias = Mat::filled(count, 1, 1.);
                let start = h.select_rows(ids);
                let coarse = Section { inner: &start, trend: &bias, profile, y: &y };
                let mut pair = [freq, 0.];
                if !coarse.optimize(&mut pair, 1e-4 * spread, 6).is_some_and(|s| s.error < 0.08 * spread) {
                    continue;
                }
                let Some(inner) = data.basis(&terms) else { continue };
                let Some(trend) = data.basis(&baseline) else { continue };
                let section = Section { inner: &inner, trend: &trend, profile: Profile::Phase { base: &den, direction: &v }, y: data.y };
                let small_inner = inner.select_rows(ids);
                let small_trend = trend.select_rows(ids);
                let local = Section { inner: &small_inner, trend: &small_trend, profile, y: &y };
                let k = terms.len();
                let mut w = vec![0.; k + 1];
                w[0] = pair[0];
                w[k] = pair[1];
                let Some(mut out) = local.optimize(&mut w, 2e-14 * spread, 14) else { continue };
                if out.error > 1e-11 * spread || compact(&section, &mut w, &mut out.beta, data.spread).is_none() {
                    continue;
                }
                let (lin, wave) = out.beta.split_at_mut(baseline.len());
                let peak = max_abs(wave);
                for v in wave.iter_mut() {
                    if v.abs() < 1e-9 * peak {
                        *v = 0.;
                    }
                }
                if let Some(e) = data.finish(|number| {
                    let angle = sum(&w[..k], &terms, number) / (base + number(w[k]) * dir);
                    sum(lin, &baseline, number) + number(wave[0]) * angle.sin() + number(wave[1]) * angle.cos()
                }) {
                    return Some(e);
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(2..=4).contains(&d) || x.rows() != y.len() || y.len() < 96 || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let sample = &y[..160.min(y.len())];
    let spread = std(sample) * (sample.len() as f64).sqrt();
    if !(1e-40..1e40).contains(&spread) {
        return None;
    }
    let cols = Columns::new(x);
    let axes: Vec<_> = (0..d).filter(|&i| cols.col(i).iter().any(|&v| v != cols.col(i)[0])).collect();
    if axes.len() < 2 {
        return None;
    }
    let data = Data { cols, axes, y: sample, full: y, spread };
    envelopes(&data)
        .or_else(|| rational(&data))
        .or_else(|| data.axes.iter().find_map(|&i| product(&data, i)))
        .or_else(|| data.axes.iter().find_map(|&i| angular(&data, i)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_weak_reciprocal_envelope_transfers_when_the_dominant_trend_falls() {
        let mut rng = Generator::new(784126);
        let mut draw = |lo, hi| {
            let x =
                Mat::from_cols(&[rng.uniform_vec(lo, hi, 380), rng.uniform_vec(-18., 21., 380), rng.uniform_vec(2., 7., 380), rng.uniform_vec(0.1, 4., 380)]);
            let y = x
                .row_iter()
                .map(|r| {
                    let (u, v, t) = (r[1], r[2], r[0] * r[0].ln());
                    1.4 * u * v - 0.85 * t + 0.7 * v + (1.35 * u.sin() + 0.95 * u.cos()) / t
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(18., 45.);
        let law = propose(&x, &y).unwrap();
        let (other, truth) = draw(1.05, 2.4);
        assert!(fvu(&eqfind_core::values(&law, &other), &truth).unwrap() < 1e-18, "{law}");
        y[317] += 0.05;
        assert!(propose(&x, &y).is_none());
    }
}
