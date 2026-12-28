use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{dot, lstsq, mean, norm, qr, solve, svd};

use crate::base::{Abort, Base, Scratch, fit};
use crate::chart::{Op, Start, arity};
use crate::frontier::rank_component;
use crate::support::{argsort, chebder, chebval, chebvander, column_means, max_left, min_left, min_max, nan_max, nan_min, quantile, right_singular};

struct Bank {
    f: Mat,
    offset: Vec<f64>,
    radius: Vec<f64>,
    terms: Vec<Vec<usize>>,
    d: Option<Mat>,
}

impl Bank {
    fn base(&self, idx: &[usize], initial: Vec<f64>, branches: Vec<Op>, quotient: bool) -> Base {
        let columns: Vec<Vec<f64>> = idx.iter().map(|&i| self.f.col(i)).collect();
        Base {
            features: Mat::from_rows(&columns),
            offset: idx.iter().map(|&i| self.offset[i]).collect(),
            radius: idx.iter().map(|&i| self.radius[i]).collect(),
            terms: idx.iter().map(|&i| self.terms[i].clone()).collect(),
            initial,
            branches,
            product: false,
            quotient,
        }
    }
}

fn polynomials(x: &Mat, jets: Option<&Mat>, degree: usize) -> Bank {
    let (n, d) = x.shape();
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let (mut offset, mut radius, mut terms) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..d {
        let mut column = x.col(j);
        let (center, half) = crate::chart::unit(&mut column);
        columns.push(column);
        offset.push(center);
        radius.push(half);
        terms.push(vec![j]);
    }
    let mut jacobians: Vec<Vec<f64>> = Vec::new();
    if let Some(jets) = jets {
        let count = jets.rows();
        for j in 0..d {
            let mut block = vec![0.; count * d];
            (0..count).for_each(|jet| block[jet * d + j] = 1.);
            jacobians.push(block);
        }
    }
    for k in 2..=degree {
        for key in combinations_with_replacement(d, k) {
            let mut column: Vec<f64> = (0..n).map(|r| x[(r, key[0])] * x[(r, key[1])]).collect();
            for &axis in &key[2..] {
                column.iter_mut().enumerate().for_each(|(r, v)| *v *= x[(r, axis)]);
            }
            let (lo, hi) = min_max(column.iter().copied());
            let varies = hi - lo > 0.;
            if !varies {
                continue;
            }
            let (center, half) = crate::chart::unit(&mut column);
            if let Some(jets) = jets {
                let count = jets.rows();
                let mut block = vec![0.; count * d];
                for (j, &axis) in key.iter().enumerate() {
                    for jet in 0..count {
                        let mut product = None;
                        for (other, &a) in key.iter().enumerate() {
                            if other != j {
                                product = Some(product.map_or(jets[(jet, a)], |p: f64| p * jets[(jet, a)]));
                            }
                        }
                        block[jet * d + axis] += product.unwrap_or(1.) * radius[axis] / half;
                    }
                }
                jacobians.push(block);
            }
            columns.push(column);
            offset.push(center);
            radius.push(half);
            terms.push(key);
        }
    }
    let differentials = jets.map(|_| Mat::from_cols(&jacobians));
    Bank { f: Mat::from_cols(&columns), offset, radius, terms, d: differentials }
}

fn annihilator(f: &Mat, d: Option<&Mat>, normal: Option<&Mat>, order: &[usize], t: &[f64]) -> Result<Option<(f64, Vec<f64>)>, Abort> {
    let (n, m) = f.shape();
    if m > n / 3 {
        return Ok(None);
    }
    let (r, defect) = match normal {
        None => {
            let means = column_means(f);
            let centered = Mat::from_fn(n, m, |i, j| f[(i, j)] - means[j]);
            let (q, r) = qr(&centered);
            let mut defect = Mat::zeros(n - 2, m);
            for (at, &weight) in t.iter().enumerate() {
                let (a, b, c) = (q.row(order[at]), q.row(order[at + 1]), q.row(order[at + 2]));
                for (j, out) in defect.row_mut(at).iter_mut().enumerate() {
                    *out = b[j] - a[j] - weight * (c[j] - a[j]);
                }
            }
            (r, defect)
        }
        Some(normal) => {
            let (count, dim) = normal.shape();
            if m as i64 > (dim as i64 - 1) * count as i64 - 3 {
                return Ok(None);
            }
            let Some(d) = d else { return Ok(None) };
            let (q, r) = qr(d);
            let mut defect = q.clone();
            let mut along = vec![0.; m];
            for jet in 0..count {
                along.fill(0.);
                for a in 0..dim {
                    for (sum, x) in along.iter_mut().zip(q.row(jet * dim + a)) {
                        *sum += normal[(jet, a)] * x;
                    }
                }
                for a in 0..dim {
                    for (out, sum) in defect.row_mut(jet * dim + a).iter_mut().zip(&along) {
                        *out -= normal[(jet, a)] * sum;
                    }
                }
            }
            (r, defect)
        }
    };
    let smallest = (0..m).fold(f64::INFINITY, |lo, i| nan_min(lo, r[(i, i)].abs()));
    let largest = r.as_slice().iter().fold(0., |hi, x| nan_max(hi, x.abs()));
    if smallest <= largest * 1e-11 {
        return Ok(None);
    }
    let (s, vt) = right_singular(&defect)?;
    let last = s.len() - 1;
    let b = solve(&r, vt.row(last))?;
    Ok(Some((s[last], b)))
}

fn base_of(bank: &Bank, coeff: &[f64], active: Option<&[usize]>, shapes: Option<&[(Op, Vec<f64>)]>) -> Result<Base, Abort> {
    let active: Vec<usize> = match active {
        Some(active) => active.to_vec(),
        None => {
            let peak = coeff.iter().fold(0., |m, x| nan_max(m, x.abs()));
            (0..coeff.len()).filter(|&i| coeff[i].abs() > 1e-8 * peak).collect()
        }
    };
    let Some(&first) = active.first() else { return Err(Abort) };
    let mut pivot = first;
    for &i in &active {
        if coeff[i].is_nan() {
            pivot = i;
            break;
        }
        if coeff[i].abs() > coeff[pivot].abs() {
            pivot = i;
        }
    }
    let idx: Vec<usize> = std::iter::once(pivot).chain(active.iter().copied().filter(|&i| i != pivot)).collect();
    let mut params: Vec<f64> = idx[1..].iter().map(|&i| coeff[i] / coeff[pivot]).collect();
    let mut branches = Vec::new();
    if let Some(shapes) = shapes {
        for &i in &idx {
            branches.push(shapes[i].0);
        }
        for &i in &idx {
            params.extend_from_slice(&shapes[i].1);
        }
    }
    Ok(bank.base(&idx, params, branches, false))
}

fn quotient(bank: &Bank, order: &[usize], y: &[f64]) -> Result<Option<Base>, Abort> {
    let f = &bank.f;
    let m = f.cols() + 1;
    if m > 10 {
        return Ok(None);
    }
    let pairs: Vec<(usize, usize)> = (0..m).flat_map(|i| (i + 1..m).map(move |j| (i, j))).collect();
    let lifted = |row: &[f64], k: usize| if k == 0 { 1. } else { row[k - 1] };
    let n = f.rows();
    let gaps: Vec<f64> = (1..n).map(|r| y[order[r]] - y[order[r - 1]]).collect();
    let floor = max_left(quantile(&gaps, 0.05), 1e-12);
    let h = Mat::from_fn(n - 1, pairs.len(), |r, c| {
        let (i, j) = pairs[c];
        let (g, next) = (f.row(order[r]), f.row(order[r + 1]));
        (lifted(g, i) * lifted(next, j) - lifted(g, j) * lifted(next, i)) / nan_max(gaps[r], floor)
    });
    let (s, vt) = right_singular(&h)?;
    let threshold = if m == 3 { 0.06 } else { 0.55 };
    let last = s.len() - 1;
    if s[last] > threshold * s[last - 1] {
        return Ok(None);
    }
    let mut form = Mat::zeros(m, m);
    for (&(i, j), &value) in pairs.iter().zip(vt.row(last)) {
        form[(i, j)] = value;
        form[(j, i)] = -value;
    }
    let p: Vec<f64> = form.row(0)[1..].to_vec();
    let mut k = 0;
    for (i, value) in p.iter().enumerate() {
        if value.is_nan() {
            k = i;
            break;
        }
        if value.abs() > p[k].abs() {
            k = i;
        }
    }
    if p[k].abs() < 1e-4 {
        return Ok(None);
    }
    let q: Vec<f64> = (1..m).map(|i| form[(i, k + 1)] / p[k]).collect();
    let mut defect = Vec::with_capacity((m - 1) * (m - 1));
    for i in 0..m - 1 {
        for j in 0..m - 1 {
            defect.push(form[(i + 1, j + 1)] - q[i] * p[j] + p[i] * q[j]);
        }
    }
    if norm(&defect) > 0.09 || norm(&q) < 1e-4 {
        return Ok(None);
    }
    let idx: Vec<usize> = std::iter::once(k).chain((0..m - 1).filter(|&i| i != k)).collect();
    let mut initial: Vec<f64> = idx[1..].iter().map(|&i| p[i] / p[k]).collect();
    initial.extend(idx.iter().map(|&i| q[i]));
    Ok(Some(bank.base(&idx, initial, Vec::new(), true)))
}

fn surrogate(x: &Mat, y: &[f64]) -> Result<(Option<Vec<f64>>, Mat), Abort> {
    let (n, d) = x.shape();
    let degree = if d <= 3 {
        4
    } else if d <= 5 {
        3
    } else {
        2
    };
    let bank = polynomials(x, Some(x), degree);
    let means = column_means(&bank.f);
    let centered = Mat::from_fn(n, bank.f.cols(), |i, j| bank.f[(i, j)] - means[j]);
    let coeff = lstsq(&centered, y, Some(1e-10))?.x;
    let Some(differentials) = &bank.d else { return Err(Abort) };
    let mut gradient = Mat::from_vec(n, d, differentials.matvec(&coeff));
    let (s, vt) = right_singular(&gradient)?;
    let direction = (s[1] < 0.65 * s[0]).then(|| vt.row(0).to_vec());
    let norms: Vec<f64> = gradient.row_iter().map(|g| g.iter().map(|v| v * v).sum::<f64>().sqrt()).collect();
    let floor = 1e-14 * norms.iter().fold(f64::NEG_INFINITY, |m, &v| nan_max(m, v));
    for (row, &size) in norms.iter().enumerate() {
        let scale = nan_max(size, floor);
        gradient.row_mut(row).iter_mut().for_each(|v| *v /= scale);
    }
    Ok((direction, gradient))
}

#[derive(Clone, Debug)]
struct Choice {
    loss: f64,
    op: Op,
    p: Vec<f64>,
    slope: f64,
    offset: f64,
}

fn component(scratch: &mut Scratch, bank: &Bank, i: usize, v: &[f64], deep: bool) -> Result<Vec<Choice>, Abort> {
    let base = base_of(bank, &vec![1.; bank.f.cols()], Some(&[i]), None)?;
    let center = mean(v);
    let mut target: Vec<f64> = v.iter().map(|x| x - center).collect();
    let size = dot(&target, &target).sqrt();
    target.iter_mut().for_each(|x| *x /= size);
    let Some(original) = fit(scratch, &base, &[], &[], &target, 1, false)? else { return Err(Abort) };
    let mut choices = vec![Choice { loss: original.loss, op: b'I', p: Vec::new(), slope: original.slope * size, offset: original.center }];
    if original.loss < 1e-12 {
        return Ok(choices);
    }
    let mut ranking = rank_component(base.features.row(0), &target);
    let key = |score: f64, op: Op| score + 0.004 * (arity(op) as f64 - 1.);
    ranking.sort_by(|a, b| key(a.0, a.1.op).partial_cmp(&key(b.0, b.1.op)).unwrap_or(std::cmp::Ordering::Equal));
    let limit = if deep || bank.terms.len() == 2 { 9 } else { 4 };
    for (j, &(error, Start { op, p })) in ranking.iter().enumerate() {
        if j >= limit || error > 0.2 {
            break;
        }
        let Some(result) = fit(scratch, &base, &[op], &p[..arity(op)], &target, 14, false)? else { continue };
        choices.push(Choice { loss: result.loss, op, p: result.p, slope: result.slope * size, offset: result.center });
        if result.loss < 1e-12 {
            break;
        }
    }
    choices.sort_by(|a, b| a.loss.partial_cmp(&b.loss).unwrap_or(std::cmp::Ordering::Equal));
    if choices[0].loss < 1e-12 {
        choices.truncate(1);
        return Ok(choices);
    }
    let bound = min_left(0.006, max_left(0.0001, 25. * choices[0].loss));
    Ok(choices.into_iter().filter(|c| c.loss <= bound).take(3).collect())
}

fn profile_score(scratch: &mut Scratch, base: &mut Base, y: &[f64]) -> Result<f64, Abort> {
    let n = base.rows();
    let count = base.initial.len();
    let mut p = base.initial.clone();
    let mut best = f64::INFINITY;
    let mut vander = Mat::zeros(n, 7);
    for _ in 0..8 {
        if !scratch.primitive(base, &p, true) {
            break;
        }
        for (row, &u) in scratch.u.iter().enumerate() {
            chebvander(u, vander.row_mut(row));
        }
        let (q, r) = qr(&vander);
        let mut smallest = r[(0, 0)].abs();
        for i in 1..7 {
            smallest = min_left(smallest, r[(i, i)].abs());
        }
        if smallest < 1e-9 {
            break;
        }
        let beta = solve(&r, &q.tmatvec(y))?;
        let fitted = vander.matvec(&beta);
        let residual: Vec<f64> = y.iter().zip(&fitted).map(|(y, f)| y - f).collect();
        let loss = dot(&residual, &residual);
        let improved = loss < best;
        if !improved {
            p.iter_mut().zip(&base.initial).for_each(|(p, start)| *p = (start + *p) * 0.5);
            continue;
        }
        base.initial.clone_from(&p);
        best = loss;
        if count == 0 || loss < 1e-18 || !scratch.tangent_is_finite() {
            break;
        }
        let derivative = chebder(&beta);
        let mut tangent = scratch.tangent();
        for (row, &u) in scratch.u.iter().enumerate() {
            let slope = chebval(u, &derivative);
            tangent.row_mut(row).iter_mut().for_each(|x| *x *= slope);
        }
        let inside = q.matmul(&q.t().matmul(&tangent));
        tangent.as_mut_slice().iter_mut().zip(inside.as_slice()).for_each(|(x, y)| *x -= y);
        let delta = lstsq(&tangent, &residual, Some(1e-9))?.x;
        let mut largest = delta[0].abs();
        for x in &delta[1..] {
            largest = max_left(largest, x.abs());
        }
        let scale = max_left(1., largest);
        p.iter_mut().zip(&delta).for_each(|(p, d)| *p += d / scale);
    }
    Ok(best)
}

fn additive(scratch: &mut Scratch, bank: &Bank, order: &[usize], t: &[f64], deep: bool, y: &[f64]) -> Result<Option<Base>, Abort> {
    let (n, d) = bank.f.shape();
    let degree = (if deep { 10 } else { 7 }).min((n / (4 * d)) as i64);
    if degree < 4 {
        return Ok(None);
    }
    let degree = degree as usize;
    let mut series = vec![0.; degree + 1];
    let mut c = Mat::zeros(n, d * degree);
    for row in 0..n {
        for a in 0..d {
            chebvander(bank.f[(row, a)], &mut series);
            c.row_mut(row)[a * degree..(a + 1) * degree].copy_from_slice(&series[1..]);
        }
    }
    let Some((defect, relation)) = annihilator(&c, None, None, order, t)? else { return Ok(None) };
    if defect > if deep { 0.085 } else { 0.012 } {
        return Ok(None);
    }
    let parts = Mat::from_fn(n, d, |row, a| dot(&c.row(row)[a * degree..(a + 1) * degree], &relation[a * degree..(a + 1) * degree]));
    let means = column_means(&parts);
    let mut weights = vec![0.; d];
    for row in parts.row_iter() {
        for ((sum, x), mean) in weights.iter_mut().zip(row).zip(&means) {
            *sum += (x - mean) * (x - mean);
        }
    }
    weights.iter_mut().for_each(|w| *w = (*w / n as f64).sqrt());
    let peak = weights.iter().fold(f64::NEG_INFINITY, |m, &w| nan_max(m, w));
    let floor = peak * max_left(5e-5, defect * 0.15);
    let active: Vec<usize> = (0..d).filter(|&i| weights[i] > floor).collect();
    if active.len() < 2 {
        return Ok(None);
    }
    let mut choices = Vec::with_capacity(active.len());
    for &i in &active {
        choices.push(component(scratch, bank, i, &parts.col(i), deep)?);
    }
    if choices.iter().any(Vec::is_empty) {
        return Ok(None);
    }
    let unambiguous = choices.iter().all(|c| c.len() == 1);
    let (mut best, mut score) = (None, f64::INFINITY);
    let mut pick = vec![0usize; active.len()];
    for _ in 0..if deep { 12 } else { 6 } {
        let mut shapes = vec![(b'I', Vec::new()); d];
        let mut coeff = vec![0.; d];
        for ((&i, options), &at) in active.iter().zip(&choices).zip(&pick) {
            shapes[i] = (options[at].op, options[at].p.clone());
            coeff[i] = options[at].slope;
        }
        let mut base = base_of(bank, &coeff, Some(&active), Some(&shapes))?;
        if unambiguous {
            return Ok(Some(base));
        }
        let loss = profile_score(scratch, &mut base, y)?;
        if loss < score {
            (best, score) = (Some(base), loss);
        }
        let Some(at) = (0..pick.len()).rev().find(|&at| pick[at] + 1 < choices[at].len()) else { break };
        pick[at] += 1;
        pick[at + 1..].fill(0);
    }
    Ok(best)
}

fn interaction(scratch: &mut Scratch, bank: &Bank, order: &[usize], t: &[f64], deep: bool, y: &[f64]) -> Result<Option<Base>, Abort> {
    let n = bank.f.rows();
    let limit = n as i64 / 3;
    let degree = (if deep { 6 } else { 5 }).min((limit.max(0) as u64).isqrt() as i64 - 1);
    if degree < 3 {
        return Ok(None);
    }
    let degree = degree as usize;
    let side = degree + 1;
    let mut t0 = Mat::zeros(n, side);
    let mut t1 = Mat::zeros(n, side);
    let mut a = Mat::zeros(n, side * side - 1);
    for row in 0..n {
        chebvander(bank.f[(row, 0)], t0.row_mut(row));
        chebvander(bank.f[(row, 1)], t1.row_mut(row));
        for (c, out) in a.row_mut(row).iter_mut().enumerate() {
            *out = t0[(row, (c + 1) / side)] * t1[(row, (c + 1) % side)];
        }
    }
    let Some((defect, relation)) = annihilator(&a, None, None, order, t)? else { return Ok(None) };
    if defect > 0.025 {
        return Ok(None);
    }
    let block = Mat::from_fn(side, side, |i, j| if i + j == 0 { 0. } else { relation[i * side + j - 1] });
    let inner = Mat::from_fn(degree, degree, |i, j| block[(i + 1, j + 1)]);
    let decomposition = svd(&inner)?;
    let s = &decomposition.s;
    if s[0] < 0.01 * norm(block.as_slice()) || s[1] > 0.07 * s[0] {
        return Ok(None);
    }
    let left = decomposition.u.col(0);
    let right = decomposition.vt.row(0);
    let shift0 = dot(right, &block.row(0)[1..]) / s[0];
    let shift1 = (0..degree).map(|i| left[i] * block[(i + 1, 0)]).sum::<f64>() / s[0];
    let parts = [
        t0.row_iter().map(|row| dot(&row[1..], &left) + shift0).collect::<Vec<f64>>(),
        t1.row_iter().map(|row| dot(&row[1..], right) + shift1).collect::<Vec<f64>>(),
    ];
    let choices = [component(scratch, bank, 0, &parts[0], deep)?, component(scratch, bank, 1, &parts[1], deep)?];
    let (mut best, mut score) = (None, f64::INFINITY);
    for first in &choices[0] {
        for second in &choices[1] {
            let mut initial = Vec::new();
            for (v, choice) in parts.iter().zip([first, second]) {
                initial.push(mean(v) / choice.slope - choice.offset);
            }
            initial.extend_from_slice(&first.p);
            initial.extend_from_slice(&second.p);
            let mut base = bank.base(&[0, 1], initial, vec![first.op, second.op], false);
            base.product = true;
            let loss = profile_score(scratch, &mut base, y)?;
            if loss < score {
                (best, score) = (Some(base), loss);
            }
        }
    }
    Ok(best)
}

pub(crate) fn bases(x: &Mat, y: &[f64], deep: bool, each: &mut dyn FnMut(Base) -> Result<bool, Abort>) -> Result<bool, Abort> {
    let (n, d) = x.shape();
    let linear = polynomials(x, None, 1);
    if d == 1 {
        return each(base_of(&linear, &[1.], None, None)?);
    }
    let scratch = &mut Scratch::default();
    let order = argsort(y);
    let z: Vec<f64> = order.iter().map(|&i| y[i]).collect();
    let t: Vec<f64> = (0..n - 2)
        .map(|i| {
            let gap = z[i + 2] - z[i];
            if gap > 0. { (z[i + 1] - z[i]) / gap } else { 0.5 }
        })
        .collect();
    let top = if deep && d <= 3 { 3 } else { 2 };
    for degree in 1..=top {
        let built;
        let bank = if degree == 1 {
            &linear
        } else {
            built = polynomials(x, None, degree);
            &built
        };
        if let Some((defect, relation)) = annihilator(&bank.f, None, None, &order, &t)?
            && defect < 0.018
        {
            if each(base_of(bank, &relation, None, None)?)? {
                return Ok(true);
            }
            if defect < 1e-7 {
                return Ok(false);
            }
        }
        if degree < 3
            && (deep || d <= 3)
            && let Some(mut rational) = quotient(bank, &order, y)?
            && profile_score(scratch, &mut rational, y)? < 0.001
        {
            let m = rational.terms.len();
            let (numerator, denominator) = rational.initial.split_at_mut(m - 1);
            let shear = denominator[0];
            denominator[0] -= shear;
            for (q, p) in denominator[1..].iter_mut().zip(numerator.iter()) {
                *q -= shear * p;
            }
            if each(rational)? {
                return Ok(true);
            }
        }
    }
    if let Some(mixed) = additive(scratch, &linear, &order, &t, deep, y)?
        && each(mixed)?
    {
        return Ok(true);
    }
    if d == 2
        && let Some(pair) = interaction(scratch, &linear, &order, &t, deep, y)?
        && each(pair)?
    {
        return Ok(true);
    }
    let (direction, approximate) = surrogate(x, y)?;
    let mut candidates: Vec<(f64, Base)> = Vec::new();
    if let Some(direction) = direction {
        let mut base = base_of(&linear, &direction, None, None)?;
        let loss = profile_score(scratch, &mut base, y)?;
        if loss < 0.15 {
            candidates.push((loss, base));
        }
    }
    if deep || d == 2 {
        let quad = polynomials(x, Some(x), 2);
        if let Some((_, relation)) = annihilator(&quad.f, quad.d.as_ref(), Some(&approximate), &order, &t)? {
            let mut base = base_of(&quad, &relation, None, None)?;
            let loss = profile_score(scratch, &mut base, y)?;
            if loss < 0.08 {
                candidates.push((2. * loss, base));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    for (_, base) in candidates {
        if each(base)? {
            return Ok(true);
        }
    }
    Ok(false)
}
