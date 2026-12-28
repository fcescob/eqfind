use eqfind_core::Mat;
use eqfind_core::linalg::{all_finite, dot, lstsq_gelsy, mean, norm, pairwise_sum, ptp, std, svd, svdvals};

use crate::Failure;
use crate::chart::{Curve, Interaction, Mixed, ScatteredCross, interval, regular};
use crate::chebyshev::{derivative, value, vander};
use crate::support::{
    column_means, column_means_pairwise, column_spreads, consistent, greater, greatest, least, lesser, maximum, minimum, peak, row_norms, unique_rows,
};

struct Rows {
    x: Mat,
    t: Vec<f64>,
    center: Vec<f64>,
    radius: Vec<f64>,
}

fn prepare(x: &Mat, y: &[f64], tolerance: f64) -> Option<Rows> {
    let d = x.cols();
    if !(2..=6).contains(&d) || y.len() != x.rows() {
        return None;
    }
    if !(x.is_finite() && all_finite(y) && 0. < tolerance && tolerance < 1.) {
        return None;
    }
    let unique = unique_rows(x);
    let n = unique.first.len();
    if n < 80.max(24 * d + 32) || !consistent(&unique, y) {
        return None;
    }
    let rows = x.select_rows(&unique.first);
    let y: Vec<f64> = unique.first.iter().map(|&i| y[i]).collect();
    let (mut center, mut radius) = (Vec::with_capacity(d + 1), Vec::with_capacity(d + 1));
    for column in (0..d).map(|j| rows.col(j)).chain([y.clone()]) {
        let (low, high) = (least(&column), greatest(&column));
        center.push(0.5 * low + 0.5 * high);
        radius.push(0.5 * high - 0.5 * low);
    }
    if !radius.iter().all(|r| *r > 0.) {
        return None;
    }
    let x = Mat::from_fn(n, d, |i, j| (rows[(i, j)] - center[j]) / radius[j]);
    let t: Vec<f64> = y.iter().map(|v| (v - center[d]) / radius[d]).collect();
    (x.is_finite() && all_finite(&t)).then_some(Rows { x, t, center, radius })
}

fn series(x: &Mat, k: usize) -> Mat {
    let (n, d) = x.shape();
    let mut out = Mat::zeros(n, d * k);
    let mut row = vec![0.; k + 1];
    for i in 0..n {
        for j in 0..d {
            vander(x[(i, j)], &mut row);
            out.row_mut(i)[j * k..(j + 1) * k].copy_from_slice(&row[1..]);
        }
    }
    out
}

fn origin(k: usize) -> Vec<f64> {
    let mut row = vec![0.; k + 1];
    vander(0., &mut row);
    row.split_off(1)
}

fn powers_of(t: &[f64], first: usize, last: usize) -> Mat {
    let mut out = Mat::zeros(t.len(), last + 1 - first);
    let mut row = vec![0.; last + 1];
    for (i, v) in t.iter().enumerate() {
        vander(*v, &mut row);
        out.row_mut(i).copy_from_slice(&row[first..]);
    }
    out
}

fn deflate(b: &mut Mat, y: &[f64]) {
    let scale = dot(y, y);
    let weights: Vec<f64> = b.tmatvec(y).iter().map(|v| v / scale).collect();
    for (i, yi) in y.iter().enumerate() {
        b.row_mut(i).iter_mut().zip(&weights).for_each(|(v, w)| *v -= yi * w);
    }
}

fn excitation(x: &Mat, t: &[f64]) -> Result<f64, Failure> {
    let (n, d) = x.shape();
    let a = series(x, 7);
    let mut b = powers_of(t, 2, 7);
    let center = mean(t);
    let y: Vec<f64> = t.iter().map(|v| v - center).collect();
    deflate(&mut b, &y);
    let pairs: Vec<(usize, usize)> = (0..d).flat_map(|i| (i + 1..d).map(move |j| (i, j))).collect();
    let products = Mat::from_fn(n, pairs.len(), |r, c| x[(r, pairs[c].0)] * x[(r, pairs[c].1)]);
    let ones = Mat::filled(n, 1, 1.);
    let mut margin = 1.;
    for extra in [&products, &b] {
        let s = svdvals(&Mat::hstack(&[&ones, &a, extra]))?;
        margin = lesser(margin, s[s.len() - 1] / s[0]);
    }
    Ok(margin)
}

struct Pencil {
    a: Mat,
    b: Mat,
    y: Vec<f64>,
    center: Vec<f64>,
    k: usize,
}

fn closure_pencil(x: &Mat, t: &[f64]) -> Pencil {
    let (n, d) = x.shape();
    let k = 12.min((n / 2 - 12) / d);
    let mut a = series(x, k);
    let center = column_means(&a);
    for i in 0..n {
        a.row_mut(i).iter_mut().zip(&center).for_each(|(v, c)| *v -= c);
    }
    let middle = mean(t);
    let y: Vec<f64> = t.iter().map(|v| v - middle).collect();
    let mut b = powers_of(t, 2, (n / 5).min(22));
    let means = column_means_pairwise(&b);
    for i in 0..n {
        b.row_mut(i).iter_mut().zip(&means).for_each(|(v, c)| *v -= c);
    }
    deflate(&mut b, &y);
    for i in 0..n {
        b.row_mut(i).iter_mut().enumerate().for_each(|(c, v)| *v *= 2f64.powi(-(c as i32 + 2)));
    }
    Pencil { a, b, y, center, k }
}

struct Seed {
    coeff: Vec<f64>,
    k: usize,
    anchor: (usize, usize),
    offset: f64,
    error: f64,
    beta: Vec<f64>,
}

fn second_largest(v: &[f64]) -> f64 {
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())));
    sorted[sorted.len() - 2]
}

fn first_guess(x: &Mat, pencil: &Pencil, mix: &Mat, pair: Option<(usize, usize)>) -> Result<Option<Seed>, Failure> {
    let (n, d) = x.shape();
    let k = pencil.k;
    let means = column_means_pairwise(mix);
    let mut mixed = mix.clone();
    for i in 0..n {
        mixed.row_mut(i).iter_mut().zip(&means).for_each(|(v, c)| *v -= c);
    }
    let start = d * k + mix.cols();
    let mut c = lstsq_gelsy(&Mat::hstack(&[&pencil.a, &mixed, &pencil.b]), &pencil.y, Some(1e-10))?.x;
    let mut h = Mat::from_fn(n, d, |i, j| dot(&pencil.a.row(i)[j * k..(j + 1) * k], &c[j * k..(j + 1) * k]));
    let mut z: Vec<f64> = h.row_iter().map(pairwise_sum).collect();
    let product = pair.map(|_| mixed.matvec(&c[d * k..start]));
    if let Some(product) = &product {
        z.iter_mut().zip(product).for_each(|(z, p)| *z += p);
    }
    let tail = pencil.b.matvec(&c[start..]);
    let miss: Vec<f64> = pencil.y.iter().zip(&z).zip(&tail).map(|((y, z), b)| y - z - b).collect();
    let error = norm(&miss) / norm(&z);
    let mut amp = column_spreads(&h);
    match (pair, &product) {
        (Some((i, j)), Some(product)) => {
            amp[i] = 0.;
            amp[j] = 0.;
            if lesser(greatest(&amp), std(product)) < 1e-5 * std(&z) {
                return Ok(None);
            }
        }
        _ => {
            if second_largest(&amp) < 1e-5 * greatest(&amp) {
                return Ok(None);
            }
        }
    }
    if !(error < 0.045) {
        return Ok(None);
    }
    let radius = ptp(&z) / 2.;
    c[..start].iter_mut().for_each(|v| *v /= radius);
    let zero = origin(k);
    let mut terms = vec![0.; k];
    let shift: Vec<f64> = (0..d)
        .map(|j| {
            for l in 0..k {
                terms[l] = (pencil.center[j * k + l] - zero[l]) * c[j * k + l];
            }
            pairwise_sum(&terms)
        })
        .collect();
    for i in 0..n {
        h.row_mut(i).iter_mut().zip(&shift).for_each(|(v, s)| *v = *v / radius + s);
        if let Some((a, b)) = pair {
            h[(i, a)] = 0.;
            h[(i, b)] = 0.;
        }
    }
    let at = peak(h.as_slice());
    let offset = -0.5 * (least(&z) + greatest(&z)) / radius - pairwise_sum(&shift) - dot(&means, &c[d * k..start]);
    let beta = c[d * k..start].to_vec();
    c.truncate(d * k);
    Ok(Some(Seed { coeff: c, k, anchor: (at / d, at % d), offset, error, beta }))
}

struct Structure {
    pair: Option<(usize, usize)>,
    degree: usize,
    mix: Mat,
    seed: Seed,
}

fn structures(x: &Mat, t: &[f64], sink: &mut dyn FnMut(&Structure) -> Result<bool, Failure>) -> Result<bool, Failure> {
    let (n, d) = x.shape();
    let pencil = closure_pencil(x, t);
    let mix = Mat::zeros(n, 0);
    if let Some(seed) = first_guess(x, &pencil, &mix, None)?
        && sink(&Structure { pair: None, degree: 0, mix, seed })?
    {
        return Ok(true);
    }
    if d < 3 {
        return Ok(false);
    }
    let (mut first, mut second) = (f64::INFINITY, f64::INFINITY);
    let mut winner = None;
    for i in 0..d {
        for j in i + 1..d {
            let mix = Mixed::new(5).table(x, i, j);
            let Some(seed) = first_guess(x, &pencil, &mix, Some((i, j)))? else {
                continue;
            };
            if seed.error < first {
                second = first;
                first = seed.error;
                winner = Some(Structure { pair: Some((i, j)), degree: 5, mix, seed });
            } else {
                second = lesser(second, seed.error);
            }
        }
    }
    if first >= 0.75 * second {
        return Ok(false);
    }
    let Some(winner) = winner else {
        return Ok(false);
    };
    if sink(&winner)? {
        return Ok(true);
    }
    let Some((i, j)) = winner.pair else {
        return Ok(false);
    };
    for degree in [8, 11] {
        if n < 24 * d + 32 + degree * (degree - 1) / 2 {
            break;
        }
        let mix = Mixed::new(degree).table(x, i, j);
        if let Some(seed) = first_guess(x, &pencil, &mix, winner.pair)?
            && sink(&Structure { pair: winner.pair, degree, mix, seed })?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

struct Basis {
    a: Mat,
    b: Mat,
    k: usize,
}

fn axis_basis(x: &Mat, k: usize) -> Basis {
    let b = series(x, k);
    let zero = origin(k);
    let mut a = b.clone();
    for i in 0..x.rows() {
        for block in a.row_mut(i).chunks_exact_mut(k) {
            block.iter_mut().zip(&zero).for_each(|(v, z)| *v -= z);
        }
    }
    Basis { a, b, k }
}

struct Fit {
    h: Vec<f64>,
    beta: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    offset: f64,
    rank: usize,
    mat: Mat,
    scales: Vec<f64>,
}

fn quotients(basis: &Basis, h: &[f64], d: usize, den: &mut Mat, values: &mut Mat) {
    let k = basis.k;
    let (numer, denom) = h.split_at(d * k);
    for i in 0..den.rows() {
        for j in 0..d {
            let span = j * k..(j + 1) * k;
            den[(i, j)] = 1. + dot(&basis.b.row(i)[span.clone()], &denom[span.clone()]);
            values[(i, j)] = dot(&basis.a.row(i)[span.clone()], &numer[span]) / den[(i, j)];
        }
    }
}

struct Resolution<'a> {
    basis: &'a Basis,
    m: usize,
    rho: f64,
    inverse: bool,
}

fn fit(rows: &Rows, structure: &Structure, resolution: &Resolution) -> Result<Option<Fit>, Failure> {
    let (x, t, mix, seed) = (&rows.x, &rows.t[..], &structure.mix, &structure.seed);
    let Resolution { basis, m, rho, inverse } = *resolution;
    let (n, d) = x.shape();
    let k = basis.k;
    let size = 2 * d * k;
    let mut h = vec![0.; size];
    let width = k.min(seed.k);
    for j in 0..d {
        h[j * k..j * k + width].copy_from_slice(&seed.coeff[j * seed.k..j * seed.k + width]);
    }
    let offset = seed.offset;
    let mut beta = seed.beta.clone();
    let start = size + beta.len();
    let mut p = vec![0.; m + 1];
    p[1] = 1.;
    let mut q = vec![0.; m + 1];
    q[0] = 1.;
    let mut scales = Vec::with_capacity(start + 2 * m + 1);
    for _ in 0..2 * d {
        scales.extend((1..=k).map(|l| rho.powf(-(l as f64))));
    }
    scales.extend(std::iter::repeat_n(1., beta.len()));
    scales.extend((0..=m).map(|l| rho.powf(-(l as f64))));
    scales.extend((1..=m).map(|l| rho.powf(-(l as f64))));
    scales[d * k..size].iter_mut().for_each(|s| *s *= 0.08);
    scales[start + m + 1..].iter_mut().for_each(|s| *s *= 0.05);
    let mut mat = Mat::zeros(n + 1, scales.len());
    let mut rhs = vec![0.; n + 1];
    let mut v = if inverse { powers_of(t, 0, m) } else { Mat::zeros(n, m + 1) };
    let (mut den, mut values) = (Mat::zeros(n, d), Mat::zeros(n, d));
    let mut z = vec![0.; n];
    let mut product = vec![0.; n];
    let mut residual = vec![0.; n];
    let mut rank = 0;
    let mut best: Option<Fit> = None;
    let mut loss = f64::INFINITY;
    for step in 0..13 {
        quotients(basis, &h, d, &mut den, &mut values);
        if !(least(den.as_slice()) > 1e-3) {
            break;
        }
        for i in 0..n {
            z[i] = offset + pairwise_sum(values.row(i));
            if !beta.is_empty() {
                product[i] = dot(mix.row(i), &beta);
                z[i] += product[i];
            }
        }
        let target = if inverse { &z[..] } else { t };
        if !inverse {
            for (i, sum) in z.iter().enumerate() {
                vander(*sum, v.row_mut(i));
            }
        }
        let outer = v.matvec(&q);
        if !(least(&outer) > 1e-3) {
            break;
        }
        for i in 0..n {
            residual[i] = dot(v.row(i), &p) / outer[i] - target[i];
        }
        let error = norm(&residual) / (n as f64).sqrt();
        if !(error < 1.) {
            break;
        }
        let (dp, dq) = (derivative(&p, 1), derivative(&q, 1));
        for i in 0..n {
            let slope = if inverse { -1. } else { (value(z[i], &dp) - t[i] * value(z[i], &dq)) / outer[i] };
            let row = mat.row_mut(i);
            let mut inner = 0.;
            for j in 0..d {
                let (numer, denom) = (slope / den[(i, j)], slope * values[(i, j)] / den[(i, j)]);
                let span = j * k..(j + 1) * k;
                row[span.clone()].iter_mut().zip(&basis.a.row(i)[span.clone()]).for_each(|(o, a)| *o = a * numer);
                row[d * k + j * k..d * k + (j + 1) * k].iter_mut().zip(&basis.b.row(i)[span]).for_each(|(o, b)| *o = -b * denom);
                inner += values[(i, j)] / den[(i, j)];
            }
            row[size..start].iter_mut().zip(mix.row(i)).for_each(|(o, c)| *o = c * slope);
            row[start..start + m + 1].iter_mut().zip(v.row(i)).for_each(|(o, c)| *o = c / outer[i]);
            let ratio = target[i] / outer[i];
            row[start + m + 1..].iter_mut().zip(&v.row(i)[1..]).for_each(|(o, c)| *o = -c * ratio);
            rhs[i] = ratio + slope * inner;
            if !beta.is_empty() {
                rhs[i] += slope * product[i];
            }
        }
        let (i, j) = seed.anchor;
        let gain = mat.row_mut(n);
        gain.fill(0.);
        let span = j * k..(j + 1) * k;
        gain[span.clone()].copy_from_slice(&basis.a.row(i)[span.clone()]);
        gain[d * k + j * k..d * k + (j + 1) * k].iter_mut().zip(&basis.b.row(i)[span]).for_each(|(o, b)| *o = -b * values[(i, j)]);
        rhs[n] = values[(i, j)];
        for r in 0..=n {
            mat.row_mut(r).iter_mut().zip(&scales).for_each(|(v, s)| *v *= s);
        }
        if step > 0 && error < loss && error < 1e-9 {
            match &mut best {
                Some(kept) => {
                    kept.h.copy_from_slice(&h);
                    kept.beta.copy_from_slice(&beta);
                    kept.p.copy_from_slice(&p);
                    kept.q.copy_from_slice(&q);
                    kept.mat.as_mut_slice().copy_from_slice(mat.as_slice());
                    kept.rank = rank;
                }
                None => best = Some(Fit { h: h.clone(), beta: beta.clone(), p: p.clone(), q: q.clone(), offset, rank, mat: mat.clone(), scales: Vec::new() }),
            }
            loss = error;
        }
        if (error < 3e-15 && step > 0) || step >= 12 {
            break;
        }
        let cutoff = greater(3e-16, lesser(0.002 * error, 10f64.powf(-(step as f64) - 7.)));
        let solved = lstsq_gelsy(&mat, &rhs, Some(cutoff))?;
        rank = solved.rank;
        let mut sol = solved.x;
        sol.iter_mut().zip(&scales).for_each(|(v, s)| *v *= s);
        h.copy_from_slice(&sol[..size]);
        beta.copy_from_slice(&sol[size..start]);
        p.copy_from_slice(&sol[start..start + m + 1]);
        q[1..].copy_from_slice(&sol[start + m + 1..]);
    }
    if let Some(kept) = &mut best {
        kept.scales = scales;
    }
    Ok(best)
}

fn sums(basis: &Basis, structure: &Structure, fit: &Fit, d: usize, den: &mut Mat, values: &mut Mat) -> (Vec<f64>, Option<Vec<f64>>) {
    quotients(basis, &fit.h, d, den, values);
    let mut z: Vec<f64> = values.row_iter().map(|row| fit.offset + pairwise_sum(row)).collect();
    let product = structure.pair.map(|_| structure.mix.matvec(&fit.beta));
    if let Some(product) = &product {
        z.iter_mut().zip(product).for_each(|(z, p)| *z += p);
    }
    (z, product)
}

fn reach(mut numer: Mat, denom: &Mat, val: &[f64]) -> Vec<f64> {
    let width = numer.cols();
    for ((moved, turned), v) in numer.as_mut_slice().chunks_exact_mut(width).zip(denom.row_iter()).zip(val) {
        moved.iter_mut().zip(turned).for_each(|(m, c)| *m -= v * c);
    }
    row_norms(&numer)
}

fn lattice() -> Vec<f64> {
    (-448..=448).map(|i| f64::from(i) / 256.).collect()
}

fn seal(rows: &Rows, structure: &Structure, basis: &Basis, fit: Fit, inverse: bool, tolerance: f64) -> Result<Option<(ScatteredCross, f64)>, Failure> {
    let (x, t) = (&rows.x, &rows.t[..]);
    let (n, d) = x.shape();
    let k = basis.k;
    let size = 2 * d * k;
    let start = size + fit.beta.len();
    if fit.rank as f64 > 0.86 * n as f64 {
        return Ok(None);
    }
    let (mut den, mut values) = (Mat::zeros(n, d), Mat::zeros(n, d));
    let (z, product) = sums(basis, structure, &fit, d, &mut den, &mut values);
    let Fit { h, beta, p, q, offset, rank, mut mat, scales } = fit;
    let mut interaction = None;
    let mut amp = column_spreads(&values);
    if let (Some((i, j)), Some(product)) = (structure.pair, &product) {
        amp[i] = 0.;
        amp[j] = 0.;
        if lesser(greatest(&amp), std(product)) < 1e-5 * std(&z) {
            return Ok(None);
        }
        interaction = Some(Interaction { first: i, second: j, degree: structure.degree, beta: beta.clone(), mean: mean(product) });
    } else if second_largest(&amp) < 1e-5 * greatest(&amp) {
        return Ok(None);
    }
    let (arg, target) = if inverse { (t, &z[..]) } else { (&z[..], t) };
    let (dp, dq) = (derivative(&p, 1), derivative(&q, 1));
    let mut err = vec![0.; n];
    let mut slope = vec![0.; n];
    for i in 0..n {
        let outer = value(arg[i], &q);
        let out = value(arg[i], &p) / outer;
        err[i] = out - target[i];
        slope[i] = (value(arg[i], &dp) - out * value(arg[i], &dq)) / outer;
    }
    if !slope.iter().all(|s| *s > 1e-5) {
        return Ok(None);
    }
    if inverse {
        for i in 0..n {
            err[i] /= slope[i];
            mat.row_mut(i).iter_mut().for_each(|v| *v /= slope[i]);
        }
    }
    let rms = norm(&err) / (n as f64).sqrt();
    let spread = std(t);
    if !(rms < tolerance * spread / 30.) {
        return Ok(None);
    }
    let tangent = svd(&mat)?;
    let sigma = greater(2e-15, rms * (n as f64 / (n - rank) as f64).sqrt());
    let state: Vec<f64> = h.iter().chain(&beta).chain(&p).chain(&q[1..]).zip(&scales).map(|(v, s)| v / s).collect();
    let prior = norm(&state);
    let widths: Vec<f64> = tangent.s.iter().map(|s| minimum(prior, sigma / maximum(*s, 1e-300))).collect();
    let uncertainty = Mat::from_fn(scales.len(), widths.len(), |c, i| scales[c] * tangent.vt[(i, c)] * widths[i]);
    let grid = lattice();
    let pair_safe: Vec<bool> = match structure.pair {
        Some(_) => {
            let reach = row_norms(&uncertainty.slice_rows(size, start));
            let mut mixed = Mixed::new(structure.degree);
            let mut row = vec![0.; mixed.len()];
            grid.iter()
                .map(|g| {
                    let r = maximum(1., g.abs());
                    mixed.row(r, r, &mut row);
                    dot(&row, &reach) < tolerance
                })
                .collect()
        }
        None => Vec::new(),
    };
    let means = column_means(&values);
    let v = powers_of(&grid, 0, k);
    let zero = origin(k);
    let tail = Mat::from_fn(grid.len(), k, |g, l| v[(g, l + 1)]);
    let a = Mat::from_fn(grid.len(), k, |g, l| v[(g, l + 1)] - zero[l]);
    let mut axes = Vec::with_capacity(d);
    for j in 0..d {
        let (numer, denom) = (&h[j * k..(j + 1) * k], &h[d * k + j * k..d * k + (j + 1) * k]);
        let mut num = Vec::with_capacity(k + 1);
        num.push(-dot(&zero, numer));
        num.extend_from_slice(numer);
        let mut bottom_series = Vec::with_capacity(k + 1);
        bottom_series.push(1.);
        bottom_series.extend_from_slice(denom);
        let bottom = v.matvec(&bottom_series);
        let val: Vec<f64> = v.matvec(&num).iter().zip(&bottom).map(|(top, b)| top / b).collect();
        let moved = reach(a.matmul(&uncertainty.slice_rows(j * k, (j + 1) * k)), &tail.matmul(&uncertainty.slice_rows((d + j) * k, (d + j + 1) * k)), &val);
        let mut safe: Vec<bool> = moved.iter().zip(&bottom).map(|(w, b)| w / b.abs() < tolerance).collect();
        if structure.pair.is_some_and(|(a, b)| j == a || j == b) {
            safe.iter_mut().zip(&pair_safe).for_each(|(s, p)| *s &= p);
        }
        let mut valid = regular(&num, &bottom_series, &grid, false);
        valid.iter_mut().zip(safe.windows(2)).for_each(|(v, s)| *v &= s[0] & s[1]);
        let Some((lo, hi)) = interval(&valid, &grid) else {
            return Ok(None);
        };
        let centered: Vec<f64> = num.iter().zip(&bottom_series).map(|(top, b)| top - means[j] * b).collect();
        axes.push(Curve { lo, hi, p: centered, q: bottom_series });
    }
    let v = powers_of(&grid, 0, p.len() - 1);
    let tail = Mat::from_fn(grid.len(), p.len() - 1, |g, l| v[(g, l + 1)]);
    let bottom = v.matvec(&q);
    let val: Vec<f64> = v.matvec(&p).iter().zip(&bottom).map(|(top, b)| top / b).collect();
    let moved = reach(v.matmul(&uncertainty.slice_rows(start, start + p.len())), &tail.matmul(&uncertainty.slice_rows(start + p.len(), scales.len())), &val);
    let mut width: Vec<f64> = moved.iter().zip(&bottom).map(|(w, b)| w / b.abs()).collect();
    if inverse {
        for g in 0..grid.len() {
            width[g] /= ((value(grid[g], &dp) - val[g] * value(grid[g], &dq)) / bottom[g]).abs();
        }
    }
    let safe: Vec<bool> = width.iter().map(|w| *w < tolerance).collect();
    let mut valid = regular(&p, &q, &grid, true);
    valid.iter_mut().zip(safe.windows(2)).for_each(|(v, s)| *v &= s[0] & s[1]);
    let Some((lo, hi)) = interval(&valid, &grid) else {
        return Ok(None);
    };
    let response = Curve { lo, hi, p, q };
    let offset = offset + pairwise_sum(&means) + interaction.as_ref().map_or(0., |m| m.mean);
    let Ok(predicted) = response.evaluate(&z, inverse) else {
        return Ok(None);
    };
    let worst = greatest(&predicted.iter().zip(t).map(|(p, t)| (p - t).abs()).collect::<Vec<_>>());
    let residual = worst / spread;
    if !(residual < tolerance) {
        return Ok(None);
    }
    Ok(Some((ScatteredCross { center: rows.center.clone(), radius: rows.radius.clone(), axes, interaction, offset, response, inverse }, residual)))
}

const LADDER: [(usize, usize, f64); 4] = [(10, 8, 2.4), (13, 10, 2.1), (16, 14, 1.85), (19, 18, 1.7)];

fn axis_degree(rows: &Rows, structure: &Structure, limit: usize, m: usize) -> Option<usize> {
    let (n, d) = rows.x.shape();
    let room = n as i64 - structure.mix.cols() as i64 - 2 * m as i64 - 12;
    let k = (limit as i64).min(room.div_euclid(2 * d as i64));
    (k >= 8).then_some(k as usize)
}

fn resolve(rows: &Rows, structure: &Structure, tolerance: f64) -> Result<Option<ScatteredCross>, Failure> {
    let mut best = None;
    let mut loss = f64::INFINITY;
    for (limit, m, rho) in LADDER {
        let Some(k) = axis_degree(rows, structure, limit, m) else {
            continue;
        };
        let basis = axis_basis(&rows.x, k);
        for inverse in [false, true] {
            let Some(state) = fit(rows, structure, &Resolution { basis: &basis, m, rho, inverse })? else {
                continue;
            };
            if let Some((model, error)) = seal(rows, structure, &basis, state, inverse, tolerance)? {
                if error < tolerance / 500. {
                    return Ok(Some(model));
                }
                if error < loss {
                    best = Some(model);
                    loss = error;
                }
            }
        }
    }
    Ok(best)
}

pub(crate) fn learn(x: &Mat, y: &[f64], tolerance: f64) -> Result<Option<ScatteredCross>, Failure> {
    let Some(rows) = prepare(x, y, tolerance) else {
        return Ok(None);
    };
    let margin = excitation(&rows.x, &rows.t)?;
    if margin < 1e-5 {
        return Ok(None);
    }
    let mut found = None;
    structures(&rows.x, &rows.t, &mut |structure| {
        found = resolve(&rows, structure, tolerance)?;
        Ok(found.is_some())
    })?;
    Ok(found)
}
