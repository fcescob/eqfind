use eqfind_core::Mat;
use eqfind_core::linalg::{
    LinAlgError, NormOrd, Svd, cho_factor, cholesky_upper, cond, eigh, matrix_norm, pairwise_sum, pocon, qr, qr_pivot_r, solve, solve_mat, solve_triangular,
    svd, svdvals,
};

use crate::support::{frexp, greater, ldexp, row_square_sums, submatrix};

const EPS: f64 = f64::EPSILON;

#[derive(Clone, PartialEq)]
struct Mask {
    rows: usize,
    cols: usize,
    data: Vec<bool>,
}

impl Mask {
    fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> bool) -> Mask {
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }
        Mask { rows, cols, data }
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> bool {
        self.data[i * self.cols + j]
    }

    fn t(&self) -> Mask {
        Mask::from_fn(self.cols, self.rows, |i, j| self.at(j, i))
    }

    fn row_counts(&self) -> Vec<usize> {
        (0..self.rows).map(|i| (0..self.cols).filter(|&j| self.at(i, j)).count()).collect()
    }

    fn col_counts(&self) -> Vec<usize> {
        (0..self.cols).map(|j| (0..self.rows).filter(|&i| self.at(i, j)).count()).collect()
    }

    fn count(&self) -> usize {
        self.data.iter().filter(|v| **v).count()
    }
}

fn equilibrate(y: &Mat, mask: &Mask) -> Result<(Mat, Vec<i64>), LinAlgError> {
    let (n, m) = y.shape();
    let mut power = vec![0i64; n * m];
    let mut nz = Mask::from_fn(n, m, |_, _| false);
    for i in 0..n {
        for j in 0..m {
            let (mantissa, exponent) = frexp(if mask.at(i, j) { y[(i, j)] } else { 0. });
            power[i * m + j] = exponent as i64;
            nz.data[i * m + j] = mantissa != 0.;
        }
    }
    let weight = |i: usize, j: usize| if nz.at(i, j) { 1. } else { 0. };
    let col_weight: Vec<f64> = nz.col_counts().iter().map(|&c| c as f64).collect();
    let row_weight: Vec<f64> = nz.row_counts().iter().map(|&c| c as f64).collect();
    let degree: Vec<f64> = col_weight.iter().map(|c| c.max(1.)).collect();
    let mean: Vec<f64> = (0..m).map(|j| (0..n).map(|i| power[i * m + j]).sum::<i64>() as f64 / degree[j]).collect();
    let weights = Mat::from_fn(n, m, weight);
    let scaled = Mat::from_fn(n, m, |i, j| weight(i, j) / degree[j]);
    let mut lap = scaled.matmul(&weights.t());
    lap.as_mut_slice().iter_mut().for_each(|v| *v = -*v);
    for i in 0..n {
        lap[(i, i)] += row_weight[i];
    }
    let rhs: Vec<f64> = (0..n)
        .map(|i| {
            let total = (0..m).map(|j| power[i * m + j]).sum::<i64>() as f64;
            total - eqfind_core::linalg::dot(weights.row(i), &mean)
        })
        .collect();
    let (s, u) = eigh(&lap)?;
    let mut row_offset = vec![0.; n];
    for (k, &value) in s.iter().enumerate() {
        if value > EPS * (n * m) as f64 {
            let coefficient = (0..n).map(|i| u[(i, k)] * rhs[i]).sum::<f64>() / value;
            for i in 0..n {
                row_offset[i] += u[(i, k)] * coefficient;
            }
        }
    }
    let back = weights.tmatvec(&row_offset);
    let col: Vec<i64> = (0..m).map(|j| (mean[j] - back[j] / degree[j]).round_ties_even() as i64).collect();
    let floor = i32::MIN as i64;
    let row: Vec<i64> = (0..n)
        .map(|i| {
            if row_weight[i] == 0. {
                return 0;
            }
            (0..m).filter(|&j| nz.at(i, j)).map(|j| power[i * m + j] - col[j]).fold(floor, i64::max)
        })
        .collect();
    let col: Vec<i64> = (0..m)
        .map(|j| {
            if col_weight[j] == 0. {
                return 0;
            }
            (0..n).filter(|&i| nz.at(i, j)).map(|i| power[i * m + j] - row[i]).fold(floor, i64::max)
        })
        .collect();
    let scale: Vec<i64> = (0..n * m).map(|at| row[at / m] + col[at % m]).collect();
    let z = Mat::from_fn(n, m, |i, j| {
        let v = y[(i, j)];
        if v.is_nan() { 0. } else { ldexp(v, -scale[i * m + j]) }
    });
    Ok((z, scale))
}

type Pivots = (Vec<usize>, Vec<usize>);

fn pivots(basis: &Mat, rank: usize) -> Vec<usize> {
    let mut order = qr_pivot_r(basis).1;
    order.truncate(rank);
    order
}

fn rectangle(z: &Mat, rows: &[usize], cols: &[usize], tol: f64) -> Result<Option<Pivots>, LinAlgError> {
    let Svd { u, s, vt } = svd(&submatrix(z, rows, cols))?;
    let r = s.iter().filter(|v| **v > tol * s[0]).count();
    if r == 0 {
        return Ok(None);
    }
    let left = Mat::from_fn(r, rows.len(), |l, i| u[(i, l)]);
    let right = Mat::from_fn(r, cols.len(), |l, j| vt[(l, j)]);
    let i = pivots(&left, r).into_iter().map(|p| rows[p]).collect();
    let j = pivots(&right, r).into_iter().map(|p| cols[p]).collect();
    Ok(Some((i, j)))
}

fn seed(z: &Mat, mask: &Mask, limit: usize, tol: f64) -> Result<Option<Pivots>, LinAlgError> {
    let mut best = None;
    let mut rank = 0;
    for transpose in [false, true] {
        let a = if transpose { mask.t() } else { mask.clone() };
        let counts = a.row_counts();
        let mut order: Vec<usize> = (0..a.rows).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
        let mut common = vec![true; a.cols];
        for k in 1..=order.len() {
            let i = order[k - 1];
            for (c, flag) in common.iter_mut().enumerate() {
                *flag &= a.at(i, c);
            }
            if common.iter().filter(|c| **c).count() <= rank {
                break;
            }
            if k <= rank || (k < order.len() && (0..a.cols).all(|c| !common[c] || a.at(order[k], c))) {
                continue;
            }
            let prefix = order[..k].to_vec();
            let shared: Vec<usize> = (0..a.cols).filter(|&c| common[c]).collect();
            let (rows, cols) = if transpose { (shared, prefix) } else { (prefix, shared) };
            if let Some(found) = rectangle(z, &rows, &cols, tol)?
                && found.0.len() > rank
            {
                rank = found.0.len();
                best = Some(found);
                if rank > limit {
                    return Ok(best);
                }
            }
        }
    }
    Ok(best)
}

fn extend(z: &Mat, mask: &Mask, transposed: bool, left: &mut Mat, right: &Mat, known: &mut [bool], other: &[bool]) -> Result<(), LinAlgError> {
    let r = right.cols();
    let seen = |i: usize, j: usize| if transposed { mask.at(j, i) } else { mask.at(i, j) };
    let value = |i: usize, j: usize| if transposed { z[(j, i)] } else { z[(i, j)] };
    let pending: Vec<usize> = (0..known.len()).filter(|&i| !known[i]).collect();
    for i in pending {
        let js: Vec<usize> = (0..other.len()).filter(|&j| seen(i, j) && other[j]).collect();
        if js.len() < r {
            continue;
        }
        let candidates = Mat::from_fn(r, js.len(), |l, c| right[(js[c], l)]);
        let chosen: Vec<usize> = pivots(&candidates, r).into_iter().map(|p| js[p]).collect();
        let a = right.select_rows(&chosen);
        if cond(&a)? > 1. / EPS.sqrt() {
            continue;
        }
        let target: Vec<f64> = chosen.iter().map(|&j| value(i, j)).collect();
        left.row_mut(i).copy_from_slice(&solve(&a, &target)?);
        known[i] = true;
    }
    Ok(())
}

type Chart = (Mat, Mat, Option<f64>);

fn chart(z: &Mat, mask: &Mask, seed: &Pivots) -> Result<Option<Chart>, LinAlgError> {
    let (i, j) = seed;
    let (n, m) = z.shape();
    let a = submatrix(z, i, j);
    let mut left = z.select_cols(j);
    let mut right = solve_mat(&a, &z.select_rows(i))?.t();
    let mut rows: Vec<bool> = (0..n).map(|r| j.iter().all(|&c| mask.at(r, c))).collect();
    let mut cols: Vec<bool> = (0..m).map(|c| i.iter().all(|&r| mask.at(r, c))).collect();
    let complete = |rows: &[bool], cols: &[bool]| rows.iter().all(|v| *v) && cols.iter().all(|v| *v);
    if complete(&rows, &cols) {
        let p = solve_mat(&a.t(), &left.t())?.t();
        let gain = (1. + matrix_norm(&p, NormOrd::Inf)?) * (1. + matrix_norm(&right, NormOrd::Inf)?) - 1.;
        return Ok(Some((left, right, Some(greater(cond(&a)?, gain)))));
    }
    for (l, &column) in j.iter().enumerate() {
        for c in 0..j.len() {
            right[(column, c)] = if c == l { 1. } else { 0. };
        }
    }
    let known = |v: &[bool]| v.iter().filter(|x| **x).count();
    while !complete(&rows, &cols) {
        let before = known(&rows) + known(&cols);
        extend(z, mask, false, &mut left, &right, &mut rows, &cols)?;
        extend(z, mask, true, &mut right, &left, &mut cols, &rows)?;
        if known(&rows) + known(&cols) == before {
            return Ok(None);
        }
    }
    Ok(Some((left, right, None)))
}

struct State {
    u: Mat,
    v: Mat,
    q: Vec<Mat>,
    error: Mat,
    cost: f64,
}

fn fit(u: Mat, mask: &Mask, z: &Mat) -> Result<State, LinAlgError> {
    let (n, r) = u.shape();
    let m = mask.cols;
    let mut frames = Vec::with_capacity(m);
    let mut v = Mat::zeros(m, r);
    let mut smallest = f64::INFINITY;
    let mut solves = Vec::with_capacity(m);
    for j in 0..m {
        let sampled = Mat::from_fn(n, r, |i, c| if mask.at(i, j) { u[(i, c)] } else { 0. });
        let (q, tri) = qr(&sampled);
        for c in 0..r {
            let d = tri[(c, c)].abs();
            if d.is_nan() || smallest.is_nan() {
                smallest = f64::NAN;
            } else if d < smallest {
                smallest = d;
            }
        }
        solves.push(tri);
        frames.push(q);
    }
    if smallest <= EPS * n as f64 {
        return Err(LinAlgError::Singular);
    }
    let column: Vec<Vec<f64>> = (0..m).map(|j| z.col(j)).collect();
    for j in 0..m {
        let rhs = frames[j].tmatvec(&column[j]);
        v.row_mut(j).copy_from_slice(&solve_triangular(&solves[j], &rhs, false, false)?);
    }
    let fitted = u.matmul(&v.t());
    let error = Mat::from_fn(n, m, |i, j| z[(i, j)] - f64::from(u8::from(mask.at(i, j))) * fitted[(i, j)]);
    let squares: Vec<f64> = error.as_slice().iter().map(|e| e * e).collect();
    let cost = pairwise_sum(&squares);
    Ok(State { u, v, q: frames, error, cost })
}

fn normal(u: &Mat, b: &Mat, q: &[Mat], mask: &Mask) -> Mat {
    let (n, r) = u.shape();
    let m = b.rows();
    let mut projectors = Mat::zeros(m, n * n);
    let mut outers = Mat::zeros(m, r * r);
    for (j, frame) in q.iter().enumerate() {
        let gram = frame.matmul(&frame.t());
        let row = projectors.row_mut(j);
        row.iter_mut().zip(gram.as_slice()).for_each(|(p, g)| *p = -g);
        for i in (0..n).filter(|&i| mask.at(i, j)) {
            row[i * n + i] += 1.;
        }
        let bj = b.row(j);
        let outer = outers.row_mut(j);
        for a in 0..r {
            for c in 0..r {
                outer[a * r + c] = bj[a] * bj[c];
            }
        }
    }
    let paired = projectors.t_matmul(&outers);
    let gauge = u.matmul(&u.t());
    let mut h = Mat::zeros(n * r, n * r);
    for i in 0..n {
        for k in 0..n {
            let block = paired.row(i * n + k);
            for a in 0..r {
                h.row_mut(i * r + a)[k * r..(k + 1) * r].copy_from_slice(&block[a * r..(a + 1) * r]);
                h[(i * r + a, k * r + a)] += gauge[(i, k)];
            }
        }
    }
    h
}

fn condition(left: &Mat, right: &Mat, mask: &Mask, chart: Option<f64>) -> Result<f64, LinAlgError> {
    let (u, l) = qr(left);
    let (b, t) = qr(right);
    let one = 1. - 32. * EPS * mask.rows.max(mask.cols) as f64;
    let leverage = |a: &Mat| {
        let mut peak = f64::NEG_INFINITY;
        for v in row_square_sums(a) {
            if v.is_nan() {
                return f64::NAN;
            }
            peak = peak.max(v);
        }
        peak
    };
    if leverage(&u) >= one && leverage(&b) >= one {
        return Ok(f64::INFINITY);
    }
    if let Some(value) = chart {
        return Ok(value);
    }
    let (n, r) = u.shape();
    let mut frames = Vec::with_capacity(mask.cols);
    let mut sigma = f64::INFINITY;
    for j in 0..mask.cols {
        let sampled = Mat::from_fn(n, r, |i, c| if mask.at(i, j) { u[(i, c)] } else { 0. });
        let (q, tri) = qr(&sampled);
        let smallest = *svdvals(&tri)?.last().expect("a positive rank");
        if smallest.is_nan() || sigma.is_nan() {
            sigma = f64::NAN;
        } else if smallest < sigma {
            sigma = smallest;
        }
        frames.push(q);
    }
    if sigma <= EPS {
        return Ok(f64::INFINITY);
    }
    let h = normal(&u, &b, &frames, mask);
    let factor = cholesky_upper(&h)?;
    let reciprocal = pocon(&factor, false, 1.)?;
    if reciprocal <= EPS * h.rows() as f64 {
        return Ok(f64::INFINITY);
    }
    let gain = 1. / reciprocal.sqrt();
    Ok(greater(cond(&l.matmul(&t.t()))?, gain + (1. + gain) / sigma))
}

fn ridge_solve(u: &Mat, observed: impl Fn(usize) -> bool, values: impl Fn(usize) -> f64, penalty: f64) -> Result<Vec<f64>, LinAlgError> {
    let (n, r) = u.shape();
    let mut gram = Mat::zeros(r, r);
    let mut rhs = vec![0.; r];
    for i in 0..n {
        let row = u.row(i);
        let value = values(i);
        if value != 0. {
            rhs.iter_mut().zip(row).for_each(|(o, x)| *o += value * x);
        }
        if observed(i) {
            for a in 0..r {
                let scaled = row[a];
                gram.row_mut(a).iter_mut().zip(row).for_each(|(o, x)| *o += scaled * x);
            }
        }
    }
    for a in 0..r {
        gram[(a, a)] += penalty;
    }
    solve(&gram, &rhs)
}

fn initialize(u: &Mat, mask: &Mask, data: &Mat, ridges: &[f64]) -> Result<State, LinAlgError> {
    let (n, m) = data.shape();
    let r = u.cols();
    let mut u = u.clone();
    for &penalty in ridges {
        let mut v = Mat::zeros(m, r);
        for j in 0..m {
            v.row_mut(j).copy_from_slice(&ridge_solve(&u, |i| mask.at(i, j), |i| data[(i, j)], penalty)?);
        }
        u = qr(&v).0;
        let mut w = Mat::zeros(n, r);
        for i in 0..n {
            w.row_mut(i).copy_from_slice(&ridge_solve(&u, |j| mask.at(i, j), |j| data[(i, j)], penalty)?);
        }
        u = qr(&w).0;
    }
    fit(u, mask, data)
}

fn refine(mut state: State, mask: &Mask, z: &Mat, target: f64) -> Result<State, LinAlgError> {
    let squares: Vec<f64> = z.as_slice().iter().map(|v| v * v).collect();
    let energy = pairwise_sum(&squares);
    for _ in 0..24 {
        let cost = state.cost;
        let mut peak = f64::NEG_INFINITY;
        for e in state.error.as_slice() {
            if e.is_nan() {
                peak = f64::NAN;
                break;
            }
            peak = peak.max(e.abs());
        }
        if peak <= target {
            break;
        }
        let (n, r) = state.u.shape();
        let (b, t) = qr(&state.v);
        let rhs = state.error.matmul(&b);
        let mut h = normal(&state.u, &b, &state.q, mask);
        let damping = greater(1e-14, 0.02 * cost / energy);
        for i in 0..h.rows() {
            h[(i, i)] += damping;
        }
        let factor = cho_factor(&h, false)?;
        let delta = Mat::from_vec(n, r, factor.solve(rhs.as_slice()));
        let mut step = solve_mat(&t, &delta.t())?.t();
        for _ in 0..8 {
            let moved = Mat::from_fn(n, r, |i, c| state.u[(i, c)] + step[(i, c)]);
            let trial = fit(qr(&moved).0, mask, z)?;
            if trial.cost < cost {
                state = trial;
                break;
            }
            step.scale(0.5);
        }
        if state.cost >= cost * (1. - 1e-6) {
            break;
        }
    }
    Ok(state)
}

fn holdback(mask: &Mask, limit: usize) -> Mask {
    let (n, m) = (mask.rows, mask.cols);
    let mut train = mask.clone();
    let slack = mask.count() as i64 - (limit * (n + m - limit)) as i64;
    let mut rows: Vec<i64> = mask.row_counts().iter().map(|&c| c as i64 - limit as i64).collect();
    let mut cols: Vec<i64> = mask.col_counts().iter().map(|&c| c as i64 - limit as i64).collect();
    for _ in 0..12.min(1 + slack.div_euclid(10)) {
        let (mut best, mut at) = (i64::MIN, (0, 0));
        for (i, row) in rows.iter().enumerate() {
            for (j, col) in cols.iter().enumerate() {
                let score = if mask.at(i, j) { row * col } else { 0 };
                if score > best {
                    best = score;
                    at = (i, j);
                }
            }
        }
        if best == 0 {
            break;
        }
        train.data[at.0 * m + at.1] = false;
        rows[at.0] = 0;
        cols[at.1] = 0;
    }
    train
}

fn geomspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let (lo, hi) = (start.log10(), stop.log10());
    let step = (hi - lo) / (count - 1) as f64;
    let mut out: Vec<f64> = (0..count).map(|i| 10f64.powf(i as f64 * step + lo)).collect();
    out[0] = start;
    out[count - 1] = stop;
    out
}

struct Problem<'a> {
    y: &'a Mat,
    mask: &'a Mask,
    tolerance: f64,
    transpose: bool,
}

impl Problem<'_> {
    fn witness(&self, z: &Mat, scale: &[i64], left: &Mat, right: &Mat, train: &Mask, chart: Option<f64>) -> Result<Option<Mat>, LinAlgError> {
        let (n, m) = z.shape();
        let mut peak = 0f64;
        for (at, v) in z.as_slice().iter().enumerate() {
            if train.data[at] {
                peak = peak.max(v.abs());
            }
        }
        if peak == 0. {
            return Ok(None);
        }
        let prediction = left.matmul(&right.t());
        let mut worst = 0f64;
        for ((p, v), _) in prediction.as_slice().iter().zip(z.as_slice()).zip(&self.mask.data).filter(|(_, seen)| **seen) {
            let gap = (p - v).abs();
            if gap.is_nan() {
                worst = f64::NAN;
                break;
            }
            worst = worst.max(gap);
        }
        let defect = worst / peak;
        if defect > self.tolerance || defect.is_nan() {
            return Ok(None);
        }
        let condition = condition(left, right, train, chart)?;
        if EPS * condition > self.tolerance || condition.is_nan() {
            return Ok(None);
        }
        let mut values = Mat::from_fn(n, m, |i, j| if self.mask.at(i, j) { self.y[(i, j)] } else { ldexp(prediction[(i, j)], scale[i * m + j]) });
        if !values.is_finite() {
            return Ok(None);
        }
        if self.transpose {
            values = values.t();
        }
        Ok(Some(values))
    }
}

pub(crate) fn complete(table: &Mat, tolerance: f64, max_rank: usize) -> Option<Mat> {
    if !(0. < tolerance && tolerance < 1.) || max_rank < 1 {
        return None;
    }
    if table.rows().min(table.cols()) < 2 || table.as_slice().iter().any(|v| v.is_infinite()) {
        return None;
    }
    let transpose = table.rows() > table.cols();
    let transposed;
    let y = if transpose {
        transposed = table.t();
        &transposed
    } else {
        table
    };
    let (n, m) = y.shape();
    let mask = Mask::from_fn(n, m, |i, j| !y[(i, j)].is_nan());
    let count = mask.count();
    let row_counts = mask.row_counts();
    let col_counts = mask.col_counts();
    let min_row = *row_counts.iter().min().expect("at least two rows");
    let min_col = *col_counts.iter().min().expect("at least two columns");
    let mut limit = max_rank.min(min_col).min(min_row);
    while limit > 0 && count <= limit * (n + m - limit) {
        limit -= 1;
    }
    if limit == 0 {
        return None;
    }
    let mut seen: Vec<bool> = (0..n).map(|i| mask.at(i, 0)).collect();
    while !seen.iter().all(|v| *v) {
        let touched: Vec<bool> = (0..m).map(|j| (0..n).any(|i| seen[i] && mask.at(i, j))).collect();
        let reached: Vec<bool> = (0..n).map(|i| (0..m).any(|j| touched[j] && mask.at(i, j))).collect();
        if reached == seen {
            return None;
        }
        seen = reached;
    }
    let rows: Vec<usize> = (0..n).filter(|&i| row_counts[i] == m).collect();
    let cols: Vec<usize> = (0..m).filter(|&j| col_counts[j] == n).collect();
    let has_cross = !rows.is_empty() && !cols.is_empty();
    let cross = if has_cross { Mask::from_fn(n, m, |i, j| row_counts[i] == m || col_counts[j] == n) } else { mask.clone() };
    let (mut z, mut scale) = equilibrate(y, &cross).ok()?;
    if z.as_slice().iter().all(|v| *v == 0.) {
        return None;
    }
    let problem = Problem { y, mask: &mask, tolerance, transpose };
    let mut lower = 1;
    if has_cross {
        if let Some(found) = rectangle(&z, &rows, &cols, tolerance).ok()? {
            lower = found.0.len();
            if lower > limit {
                return None;
            }
            let attempt = chart(&z, &mask, &found).and_then(|charted| match charted {
                Some((left, right, condition)) => problem.witness(&z, &scale, &left, &right, &cross, condition),
                None => Ok(None),
            });
            if let Ok(Some(answer)) = attempt {
                return Some(answer);
            }
        }
        if min_row == cols.len() && min_col == rows.len() {
            return None;
        }
        (z, scale) = equilibrate(y, &mask).ok()?;
    }
    if let Some(found) = seed(&z, &mask, limit, tolerance).ok()? {
        lower = lower.max(found.0.len());
        if lower > limit {
            return None;
        }
        let attempt = chart(&z, &mask, &found).and_then(|charted| match charted {
            Some((left, right, condition)) => problem.witness(&z, &scale, &left, &right, &mask, condition),
            None => Ok(None),
        });
        if let Ok(Some(answer)) = attempt {
            return Some(answer);
        }
    }
    let train = holdback(&mask, limit);
    if train == mask {
        return None;
    }
    (z, scale) = equilibrate(y, &train).ok()?;
    let target = tolerance * 0.001;
    let data = Mat::from_fn(n, m, |i, j| if train.at(i, j) { z[(i, j)] } else { 0. });
    let density = train.count() as f64 / (n * m) as f64;
    let ridges: Vec<f64> = geomspace(0.4, 0.0025, 18).into_iter().map(|g| density * g).collect();
    let spectral = svd(&data).ok()?.u;
    let mut warm: Option<Mat> = None;
    for rank in lower..=limit {
        let mut best: Option<State> = None;
        let starts = [warm.take(), Some(crate::support::col_range(&spectral, 0, rank.min(spectral.cols())))];
        for u in starts.into_iter().flatten() {
            if let Ok(state) = initialize(&u, &train, &data, &ridges)
                && best.as_ref().is_none_or(|b| state.cost < b.cost)
            {
                best = Some(state);
            }
        }
        let Some(best) = best else { continue };
        let Ok(state) = refine(best, &train, &data, target) else { continue };
        if let Ok(Some(answer)) = problem.witness(&z, &scale, &state.u, &state.v, &train, None) {
            return Some(answer);
        }
        if rank < limit {
            let direction = svd(&state.error).ok()?.u.col(0);
            let widened = Mat::from_fn(n, state.u.cols() + 1, |i, c| if c < state.u.cols() { state.u[(i, c)] } else { direction[i] });
            warm = Some(qr(&widened).0);
        }
    }
    None
}
