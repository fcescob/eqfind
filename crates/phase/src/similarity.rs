use eqfind_core::expr::{Rat, limit_denominator};
use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::{argmax, dot, lstsq, lstsq_mat, mean, norm, ptp, qr, qr_pivot_r, solve, solve_triangular, std, svd};
use eqfind_core::{Columns, Expr, Fun, Mat, Num};

use crate::PhaseError;
use crate::support::{argsort, py_max, py_min, sign};

pub fn number(v: f64, atol: f64) -> Result<Expr, PhaseError> {
    if !v.is_finite() {
        return Err(PhaseError::not_finite(v));
    }
    if let Some(f) = limit_denominator(v, 12)
        && !f.is_zero()
        && f.numer().abs() < 1 << 53
        && (f.to_f64() - v).abs() < py_max(atol, 2e-10 * py_min(1., v.abs()))
    {
        return Ok(Expr::num(Num::Rat(f)));
    }
    Ok(Expr::float(v))
}

fn pattern(v: &[f64]) -> Vec<u64> {
    let mut bits = vec![0u64; v.len().div_ceil(64)];
    let first = v[0] < 0.;
    for (k, a) in v.iter().enumerate() {
        if (*a < 0.) != first {
            let at = 8 * (k / 8) + 7 - k % 8;
            bits[at / 64] |= 1 << (at % 64);
        }
    }
    bits
}

fn bit_length(bits: &[u64]) -> usize {
    bits.iter().rposition(|w| *w != 0).map_or(0, |i| 64 * i + 64 - bits[i].leading_zeros() as usize)
}

fn sign_span(values: &[&[f64]], target: &[f64]) -> Option<u64> {
    let mut pivots: Vec<(usize, Vec<u64>, u64)> = Vec::new();
    let mut last = (Vec::new(), 0);
    for (i, v) in values.iter().copied().chain(std::iter::once(target)).enumerate() {
        let mut bits = pattern(v);
        let mut mask = 1u64 << i;
        loop {
            let h = bit_length(&bits);
            if h == 0 {
                break;
            }
            match pivots.iter().find(|p| p.0 == h) {
                None => {
                    pivots.push((h, bits.clone(), mask));
                    break;
                }
                Some((_, b, m)) => {
                    bits.iter_mut().zip(b).for_each(|(x, y)| *x ^= y);
                    mask ^= m;
                }
            }
        }
        last = (bits, mask);
    }
    (bit_length(&last.0) == 0).then_some(last.1)
}

type State = Option<(Vec<f64>, Mat)>;

fn refine(model: &dyn Fn(&[f64]) -> Result<State, PhaseError>, start: &[f64]) -> Result<Option<Vec<f64>>, PhaseError> {
    let mut w = start.to_vec();
    let Some(mut state) = model(&w)? else { return Ok(None) };
    let mut damping = 1.0;
    for _ in 0..32 {
        let (r, jac) = &state;
        let err = dot(r, r);
        if err < 1e-22 {
            return Ok(Some(w));
        }
        if !err.is_finite() || !jac.is_finite() {
            return Ok(None);
        }
        let mut gram = jac.t_matmul(jac);
        let peak = crate::support::max(&(0..gram.rows()).map(|i| gram[(i, i)]).collect::<Vec<_>>());
        let ridge = py_max(damping, 1e-14 * peak);
        for i in 0..gram.rows() {
            gram[(i, i)] += ridge;
        }
        let step = solve(&gram, &jac.tmatvec(r))?;
        let moved: Vec<f64> = w.iter().zip(&step).map(|(a, b)| a - b).collect();
        match model(&moved)? {
            Some(trial) if dot(&trial.0, &trial.0) < err => {
                w = moved;
                state = trial;
                damping *= 0.25;
            }
            _ => damping *= 5.,
        }
    }
    Ok((norm(&state.0) < 1e-7).then_some(w))
}

fn standardize(m: &mut Mat) -> Vec<f64> {
    let (n, k) = m.shape();
    let first = m.row(0).to_vec();
    let mut sums = vec![0.; k];
    for i in 0..n {
        for (j, a) in m.row_mut(i).iter_mut().enumerate() {
            *a -= first[j];
            sums[j] += *a;
        }
    }
    let mut squares = vec![0.; k];
    for i in 0..n {
        for (j, a) in m.row_mut(i).iter_mut().enumerate() {
            *a -= sums[j] / n as f64;
            squares[j] += *a * *a;
        }
    }
    squares.iter().map(|s| s.sqrt()).collect()
}

fn column_norms(m: &Mat) -> Vec<f64> {
    let mut squares = vec![0.; m.cols()];
    for row in m.row_iter() {
        for (s, a) in squares.iter_mut().zip(row) {
            *s += a * a;
        }
    }
    squares.iter().map(|s| s.sqrt()).collect()
}

fn scale_columns(m: &mut Mat, by: &[f64]) {
    for i in 0..m.rows() {
        for (a, s) in m.row_mut(i).iter_mut().zip(by) {
            *a /= s;
        }
    }
}

fn residual(a: &Mat, b: &[f64], target: &[f64]) -> Vec<f64> {
    a.matvec(b).iter().zip(target).map(|(p, t)| t - p).collect()
}

#[derive(Clone, Copy)]
enum Power {
    Zero,
    Exact(Rat),
    Float(f64),
}

type Factor = (Vec<f64>, Box<dyn Fn() -> Expr>);

struct Products<'a> {
    x: Mat,
    y: Vec<f64>,
    symbols: &'a [Expr],
    scale: Vec<f64>,
    z: Mat,
    logs: Mat,
    ly: Vec<f64>,
    basis: Mat,
    target: Vec<f64>,
}

impl<'a> Products<'a> {
    fn new(x: Mat, y: Vec<f64>, symbols: &'a [Expr]) -> Result<Products<'a>, PhaseError> {
        let (n, d) = x.shape();
        let mut scale = vec![0f64; d];
        for row in x.row_iter() {
            for (s, a) in scale.iter_mut().zip(row) {
                if a.is_nan() || s.is_nan() {
                    *s = f64::NAN;
                } else if a.abs() > *s {
                    *s = a.abs();
                }
            }
        }
        let z = Mat::from_fn(n, d, |i, j| x[(i, j)] / scale[j]);
        let logs = Mat::from_fn(n, d, |i, j| if z[(i, j)] == 0. { x[(i, j)].abs().ln() - scale[j].ln() } else { z[(i, j)].abs().ln() });
        let ly: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
        let mut base = Mat::from_fn(n, 2 * d, |i, j| if j < d { logs[(i, j)] } else { z[(i, j - d)] });
        let norms = standardize(&mut base);
        scale_columns(&mut base, &norms.iter().map(|s| if *s > 0. { *s } else { 1. }).collect::<Vec<_>>());
        let level = (n as f64).powf(-0.5);
        let full = Mat::from_fn(n, 2 * d + 1, |i, j| if j == 0 { level } else { base[(i, j - 1)] });
        let decomposition = svd(&full)?;
        let keep: Vec<usize> = (0..decomposition.s.len()).filter(|&k| decomposition.s[k] > 1e-11).collect();
        let basis = decomposition.u.select_cols(&keep);
        let mut products = Products { x, y, symbols, scale, z, logs, ly, basis, target: Vec::new() };
        products.target = products.project(&products.ly);
        Ok(products)
    }

    fn project(&self, a: &[f64]) -> Vec<f64> {
        let along = self.basis.matvec(&self.basis.tmatvec(a));
        a.iter().zip(&along).map(|(p, q)| p - q).collect()
    }

    fn project_mat(&self, a: &Mat) -> Mat {
        let along = self.basis.matmul(&self.basis.t_matmul(a));
        Mat::from_vec(a.rows(), a.cols(), a.as_slice().iter().zip(along.as_slice()).map(|(p, q)| p - q).collect())
    }

    fn recover(&self, extras: &[(Vec<f64>, Expr)]) -> Result<Option<Expr>, PhaseError> {
        let (n, d) = self.x.shape();
        let k = d + extras.len();
        let columns = self.x.columns();
        let values: Vec<&[f64]> = columns.iter().map(Vec::as_slice).chain(extras.iter().map(|e| e.0.as_slice())).collect();
        let logs = Mat::from_fn(n, k, |i, j| if j < d { self.logs[(i, j)] } else { extras[j - d].0[i].abs().ln() });
        if !logs.is_finite() {
            return Ok(None);
        }
        let mut design = Mat::from_fn(n, k + d, |i, j| if j < k { logs[(i, j)] } else { self.z[(i, j - k)] });
        let mut scales = standardize(&mut design);
        scales.iter_mut().filter(|s| **s == 0.).for_each(|s| *s = 1.);
        scale_columns(&mut design, &scales);
        let center = mean(&self.ly);
        let t: Vec<f64> = self.ly.iter().map(|v| v - center).collect();
        let lean = design.select_cols(&(0..k).collect::<Vec<_>>());
        let mut b = lstsq(&lean, &t, Some(1e-11))?.x;
        b.resize(k + d, 0.);
        if norm(&residual(&lean, &b[..k], &t)) > 1e-11 {
            b = lstsq(&design, &t, Some(1e-11))?.x;
        }
        for (v, s) in b.iter_mut().zip(&scales) {
            if v.abs() < 1e-11 {
                *v = 0.;
            }
            *v /= s;
        }
        let mut powers = Vec::with_capacity(k);
        for (v, s) in b[..k].iter().zip(&scales) {
            powers.push(if *v == 0. {
                Power::Zero
            } else {
                match number(*v, 1e-13 / s)?.as_num() {
                    Some(Num::Rat(r)) => Power::Exact(r),
                    _ => Power::Float(*v),
                }
            });
        }
        let slopes = &b[k..];
        let exponents: Vec<f64> = powers
            .iter()
            .map(|p| match p {
                Power::Zero => 0.,
                Power::Exact(r) => r.to_f64(),
                Power::Float(v) => *v,
            })
            .collect();
        let shift = dot(&self.scale.iter().map(|s| s.ln()).collect::<Vec<_>>(), &exponents[..d]);
        let offset: Vec<f64> = (0..n).map(|i| self.ly[i] - dot(logs.row(i), &exponents) - dot(self.z.row(i), slopes) - shift).collect();
        if std(&offset) > 1e-8 {
            return Ok(None);
        }
        let odd: Vec<usize> = (0..k).filter(|&i| matches!(powers[i], Power::Exact(r) if r.is_integer() && r.numer() % 2 != 0)).collect();
        let mut signs: Vec<f64> = self.y.iter().map(|v| sign(*v)).collect();
        for &i in &odd {
            signs.iter_mut().zip(values[i]).for_each(|(s, v)| *s *= sign(*v));
        }
        let Some(flips) = sign_span(&odd.iter().map(|&i| values[i]).collect::<Vec<_>>(), &signs) else { return Ok(None) };
        let unsigned: Vec<usize> = odd.iter().enumerate().filter(|(j, _)| flips & (1 << j) != 0).map(|(_, &i)| i).collect();
        for &i in &unsigned {
            signs.iter_mut().zip(values[i]).for_each(|(s, v)| *s *= sign(*v));
        }
        let mut out = Expr::one();
        for (i, p) in powers.iter().enumerate() {
            let (exponent, integral) = match p {
                Power::Zero => continue,
                Power::Exact(r) => (Expr::num(Num::Rat(*r)), r.is_integer()),
                Power::Float(v) => (Expr::float(*v), false),
            };
            let mut term = if i < d { self.symbols[i].clone() } else { extras[i - d].1.clone() };
            if unsigned.contains(&i) || (!integral && values[i].iter().any(|v| *v < 0.)) {
                term = term.abs();
            }
            out = &out * &term.pow(&exponent);
        }
        let mut tilt = Expr::zero();
        for ((slope, s), x) in slopes.iter().zip(&self.scale).zip(self.symbols) {
            if *slope != 0. {
                tilt = &tilt + &(&number(slope / s, 0.)? * x);
            }
        }
        let level = mean(&offset);
        Ok(Some(if level.abs() > 600. {
            &(&Expr::float(signs[0]) * &out) * &(&tilt + &number(level, 0.)?).exp()
        } else {
            &(&number(signs[0] * level.exp(), 0.)? * &out) * &tilt.exp()
        }))
    }

    fn contrasts(&self) -> Result<Option<Expr>, PhaseError> {
        let candidates = contrasts(&self.x, self.symbols);
        let n = self.x.rows();
        let valid: Vec<usize> = (0..candidates.len()).filter(|&c| candidates[c].0.iter().all(|v| v.abs().ln().is_finite())).collect();
        if valid.is_empty() {
            return Ok(None);
        }
        let mut a = self.project_mat(&Mat::from_fn(n, valid.len(), |i, c| candidates[valid[c]].0[i].abs().ln()));
        let norms = column_norms(&a);
        scale_columns(&mut a, &norms.iter().map(|s| if *s > 1e-9 { *s } else { f64::INFINITY }).collect::<Vec<_>>());
        let size = norm(&self.target);
        let mut r = self.target.clone();
        let mut active: Vec<usize> = Vec::new();
        for _ in 0..7 {
            let mut score: Vec<f64> = a.tmatvec(&r).iter().map(|v| v.abs()).collect();
            for &j in &active {
                score[j] = 0.;
            }
            let j = argmax(&score);
            if score[j] < 0.25 * norm(&r) {
                break;
            }
            active.push(j);
            let mut basis = a.select_cols(&active);
            let mut b = lstsq(&basis, &self.target, None)?.x;
            r = residual(&basis, &b, &self.target);
            let left = norm(&r);
            if active.len() > 1 && 1e-7 < left && left < 0.15 * size {
                for k in 0..active.len() {
                    let others: Vec<usize> = (0..active.len()).filter(|&c| c != k).collect();
                    let (q, _) = qr(&basis.select_cols(&others));
                    let along = q.matvec(&q.tmatvec(&self.target));
                    let rest: Vec<f64> = self.target.iter().zip(&along).map(|(t, p)| t - p).collect();
                    let shadow = q.t_matmul(&a);
                    let numerator = a.tmatvec(&rest);
                    let gain: Vec<f64> = (0..a.cols())
                        .map(|c| {
                            let mut covered = 0.;
                            for row in 0..shadow.rows() {
                                covered += shadow[(row, c)] * shadow[(row, c)];
                            }
                            let norm2 = 1. - covered;
                            numerator[c] * numerator[c] / if norm2 > 1e-10 { norm2 } else { f64::INFINITY }
                        })
                        .collect();
                    active[k] = argmax(&gain);
                    for i in 0..n {
                        basis[(i, k)] = a[(i, active[k])];
                    }
                }
                b = lstsq(&basis, &self.target, None)?.x;
                r = residual(&basis, &b, &self.target);
            }
            if norm(&r) < 1e-7 {
                let extras: Vec<(Vec<f64>, Expr)> = active
                    .iter()
                    .zip(&b)
                    .filter(|(_, weight)| weight.abs() > 1e-8)
                    .map(|(&c, _)| (candidates[valid[c]].0.clone(), (candidates[valid[c]].1)()))
                    .collect();
                return self.recover(&extras);
            }
        }
        Ok(None)
    }

    fn shifted(&self) -> Result<Option<Expr>, PhaseError> {
        let candidates = directions(&self.z, &self.x, self.symbols, &self.scale);
        let (n, m) = (self.x.rows(), candidates.len());
        let mut scale: Vec<f64> = candidates.iter().map(|c| crate::support::max(&c.0.iter().map(|v| v.abs()).collect::<Vec<_>>())).collect();
        scale.iter_mut().filter(|s| **s == 0.).for_each(|s| *s = 1.);
        let v = Mat::from_fn(n, m, |i, c| candidates[c].0[i] / scale[c]);
        let grid = [0.2, 0.5, 0.8, 0.9, 0.99, 0.9999, -0.2, -0.5, -0.8, -0.9, -0.99, -0.9999];
        let mut a = self.project_mat(&Mat::from_fn(n, grid.len() * m, |i, c| (-grid[c / m] * v[(i, c % m)]).ln_1p()));
        let norms = column_norms(&a);
        scale_columns(&mut a, &norms.iter().map(|s| if *s > 1e-9 { *s } else { f64::INFINITY }).collect::<Vec<_>>());
        let size = norm(&self.target);
        let (mut active, mut initial): (Vec<usize>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut r = self.target.clone();
        for _ in 0..4 {
            let mut scores: Vec<f64> = a.tmatvec(&r).iter().map(|s| s.abs()).collect();
            for h in 0..grid.len() {
                for &j in &active {
                    scores[h * m + j] = 0.;
                }
            }
            let best = argmax(&scores);
            let (h, j) = (best / m, best % m);
            if scores[best] < 0.45 * norm(&r) {
                break;
            }
            active.push(j);
            initial.push(grid[h]);
            let cols = self.project_mat(&Mat::from_fn(n, active.len(), |i, c| (-v[(i, active[c])] * initial[c]).ln_1p()));
            let fit = lstsq(&cols, &self.target, None)?.x;
            r = cols.matvec(&fit).iter().zip(&self.target).map(|(p, t)| p - t).collect();
            if norm(&r) > 0.45 * size {
                continue;
            }
            let peaks: Vec<f64> = (0..m).map(|c| crate::support::max(&(0..grid.len()).map(|h| scores[h * m + c]).collect::<Vec<_>>())).collect();
            let order = argsort(&peaks.iter().map(|p| -p).collect::<Vec<_>>());
            for &alternative in order.iter().take(3) {
                if peaks[alternative] < 0.97 * peaks[j] {
                    break;
                }
                let mut chosen = active[..active.len() - 1].to_vec();
                chosen.push(alternative);
                let u = v.select_cols(&chosen);
                let mut start = initial[..initial.len() - 1].to_vec();
                start.push(grid[argmax(&(0..grid.len()).map(|h| scores[h * m + alternative]).collect::<Vec<_>>())]);
                let model = |w: &[f64]| -> Result<State, PhaseError> {
                    let k: Vec<f64> = w.iter().map(|a| a.tanh()).collect();
                    if k.iter().any(|a| a.abs() == 1.) {
                        return Ok(None);
                    }
                    let c = self.project_mat(&Mat::from_fn(n, k.len(), |i, col| (-u[(i, col)] * k[col]).ln_1p()));
                    let coeff = lstsq(&c, &self.target, None)?.x;
                    let mut jac =
                        self.project_mat(&Mat::from_fn(n, k.len(), |i, col| u[(i, col)] * ((k[col] * k[col] - 1.) * coeff[col]) / (1. - u[(i, col)] * k[col])));
                    let along = c.matmul(&lstsq_mat(&c, &jac, None)?.x);
                    jac.as_mut_slice().iter_mut().zip(along.as_slice()).for_each(|(p, q)| *p -= q);
                    let miss = c.matvec(&coeff).iter().zip(&self.target).map(|(p, t)| p - t).collect();
                    Ok(Some((miss, jac)))
                };
                let begin: Vec<f64> = start.iter().map(|a| a.atanh()).collect();
                if let Some(fit) = refine(&model, &begin)? {
                    let mut extras = Vec::with_capacity(chosen.len());
                    for (w, &i) in fit.iter().zip(&chosen) {
                        let k = w.tanh();
                        let values: Vec<f64> = (0..n).map(|row| 1. - k * v[(row, i)]).collect();
                        extras.push((values, &Expr::one() - &(&number(k / scale[i], 0.)? * &(candidates[i].1)())));
                    }
                    if let Some(expr) = self.recover(&extras)? {
                        return Ok(Some(expr));
                    }
                }
            }
        }
        Ok(None)
    }

    fn reflected(&self) -> Result<Option<Expr>, PhaseError> {
        let (n, d) = self.x.shape();
        let x = self.symbols;
        for pair in combinations(d, 2) {
            let (i, j) = (pair[0], pair[1]);
            let (a, b) = (self.z.col(i), self.z.col(j));
            let rest: Vec<usize> = (0..d).filter(|k| *k != i && *k != j).collect();
            let pairs: Vec<(usize, usize)> = combinations_with_replacement(rest.len(), 2).iter().map(|p| (rest[p[0]], rest[p[1]])).collect();
            if pairs.len() + self.basis.cols() + 2 >= n / 2 {
                continue;
            }
            let c = Mat::from_fn(n, pairs.len(), |row, k| self.z[(row, pairs[k].0)] * self.z[(row, pairs[k].1)]);
            for parity in [-1., 1.] {
                let model = |w: &[f64]| -> Result<State, PhaseError> {
                    let (p, ratio) = (w[0], w[1]);
                    if ratio <= 0. || p.abs() > 24. {
                        return Ok(None);
                    }
                    let q = c.matvec(&w[2..]);
                    let u: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a + ratio * b).collect();
                    let v: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a - ratio * b).collect();
                    let left: Vec<f64> = u.iter().zip(&q).map(|(u, q)| u * u + q).collect();
                    let right: Vec<f64> = v.iter().zip(&q).map(|(v, q)| v * v + q).collect();
                    if py_min(crate::support::min(&left), crate::support::min(&right)) <= 0. {
                        return Ok(None);
                    }
                    let h: Vec<f64> = left.iter().map(|l| p * l.ln()).collect();
                    let k: Vec<f64> = right.iter().map(|r| p * r.ln()).collect();
                    let blend: Vec<f64> = h.iter().zip(&k).map(|(h, k)| 1. + parity * (-(h - k).abs()).exp()).collect();
                    if crate::support::min(&blend) <= 0. || p == 0. {
                        return Ok(None);
                    }
                    let z: Vec<f64> = (0..n).map(|r| (if h[r].is_nan() || h[r] >= k[r] { h[r] } else { k[r] }) + blend[r].ln()).collect();
                    let mut jac = Mat::zeros(n, 2 + pairs.len());
                    for r in 0..n {
                        let t = if h[r] >= k[r] { 1. / blend[r] } else { 1. - 1. / blend[r] };
                        let (dl, dr) = (p * t / left[r], p * (1. - t) / right[r]);
                        let row = jac.row_mut(r);
                        row[0] = (k[r] + t * (h[r] - k[r])) / p;
                        row[1] = 2. * b[r] * (dl * u[r] - dr * v[r]);
                        for (slot, cell) in row[2..].iter_mut().zip(c.row(r)) {
                            *slot = cell * (dl + dr);
                        }
                    }
                    let miss = self.project(&z).iter().zip(&self.target).map(|(p, t)| p - t).collect();
                    Ok(Some((miss, self.project_mat(&jac))))
                };
                let mut start = vec![-1., 1.];
                start.extend(pairs.iter().map(|(l, m)| f64::from(u8::from(l == m))));
                let Some(fit) = refine(&model, &start)? else { continue };
                let p = number(fit[0], 0.)?;
                let scale = &self.scale;
                let ratio = number(fit[1] * scale[i] / scale[j], 0.)?;
                let mut form = Expr::zero();
                for (w, (l, m)) in fit[2..].iter().zip(&pairs) {
                    if w.abs() > 1e-9 {
                        form = &form + &(&(&number(w * scale[i] / scale[*l] * scale[i] / scale[*m], 0.)? * &x[*l]) * &x[*m]);
                    }
                }
                let branch = |orientation: i64| (&(&x[i] + &(&(&ratio * &x[j]) * orientation)).powi(2) + &form).pow(&p);
                let second = if parity > 0. { branch(-1) } else { -&branch(-1) };
                let expr = &branch(1) + &second;
                let values = Columns::new(&self.x).eval(&expr);
                return self.recover(&[(values, expr)]);
            }
        }
        Ok(None)
    }
}

fn directions(z: &Mat, x: &Mat, symbols: &[Expr], scale: &[f64]) -> Vec<Factor> {
    let d = symbols.len();
    let scaled: Vec<Expr> = symbols.iter().zip(scale).map(|(x, s)| x / &Expr::float(*s)).collect();
    let columns = z.columns();
    let mut out: Vec<Factor> = Vec::new();
    for i in 0..d {
        let a = &columns[i];
        let e = scaled[i].clone();
        out.push((a.clone(), Box::new(move || e.clone())));
        let e = scaled[i].clone();
        out.push((a.iter().map(|v| v * v).collect(), Box::new(move || e.powi(2))));
        for j in 0..i {
            let (e, f) = (scaled[i].clone(), scaled[j].clone());
            out.push((a.iter().zip(&columns[j]).map(|(p, q)| p * q).collect(), Box::new(move || &e * &f)));
        }
    }
    for g in [Fun::Cos, Fun::Sin] {
        for j in 0..d {
            let phase: Vec<f64> = x.col_iter(j).map(|v| g.apply(v)).collect();
            for i in (0..d).filter(|i| *i != j) {
                let (e, t) = (scaled[i].clone(), symbols[j].clone());
                out.push((columns[i].iter().zip(&phase).map(|(p, q)| p * q).collect(), Box::new(move || &e * &t.apply(g))));
            }
        }
    }
    out
}

fn contrasts(x: &Mat, symbols: &[Expr]) -> Vec<Factor> {
    let d = symbols.len();
    let columns = x.columns();
    let pairs = combinations(d, 2);
    type Chart = (Box<dyn Fn(f64) -> f64>, Box<dyn Fn(&Expr) -> Expr>);
    let mut charts: Vec<Chart> = Vec::new();
    for p in 1..=4i32 {
        let value: Box<dyn Fn(f64) -> f64> = match p {
            1 => Box::new(|v| v),
            2 => Box::new(|v| v * v),
            _ => Box::new(move |v: f64| v.powf(f64::from(p))),
        };
        charts.push((value, Box::new(move |e: &Expr| e.powi(i64::from(p)))));
    }
    charts.push((Box::new(f64::ln), Box::new(|e: &Expr| e.log())));
    charts.push((Box::new(f64::sqrt), Box::new(|e: &Expr| e.sqrt())));
    for f in [Fun::Atan, Fun::Asinh, Fun::Sin, Fun::Cos] {
        charts.push((Box::new(move |v| f.apply(v)), Box::new(move |e: &Expr| e.apply(f))));
    }
    for f in [Fun::Sin, Fun::Cos] {
        charts.push((Box::new(move |v| f.apply(v).atanh()), Box::new(move |e: &Expr| e.apply(f).atanh())));
    }
    let charts: Vec<std::rc::Rc<Chart>> = charts.into_iter().map(std::rc::Rc::new).collect();
    let mut out: Vec<Factor> = Vec::new();
    for chart in &charts {
        let mapped: Vec<Vec<f64>> = columns.iter().map(|c| c.iter().map(|v| (chart.0)(*v)).collect()).collect();
        for pair in &pairs {
            let (i, j) = (pair[0], pair[1]);
            let (a, b, chart) = (symbols[i].clone(), symbols[j].clone(), chart.clone());
            out.push((mapped[i].iter().zip(&mapped[j]).map(|(p, q)| p - q).collect(), Box::new(move || &(chart.1)(&a) - &(chart.1)(&b))));
        }
    }
    for g in [Fun::Sin, Fun::Cos] {
        for k in 0..d {
            let t: Vec<f64> = columns[k].iter().map(|v| g.apply(*v)).collect();
            for pair in &pairs {
                let (i, j) = (pair[0], pair[1]);
                if k == i || k == j {
                    continue;
                }
                let (a, b) = (&columns[i], &columns[j]);
                for s in [-1., 1.] {
                    let wave = symbols[k].apply(g);
                    let h = if s > 0. { wave } else { -&wave };
                    let (x, y) = (symbols[i].clone(), symbols[j].clone());
                    let (x1, y1, h1) = (x.clone(), y.clone(), h.clone());
                    out.push(((0..a.len()).map(|r| a[r] + s * b[r] * t[r]).collect(), Box::new(move || &x1 + &(&y1 * &h1))));
                    let (x2, y2, h2) = (x.clone(), y.clone(), h.clone());
                    out.push(((0..a.len()).map(|r| b[r] + s * a[r] * t[r]).collect(), Box::new(move || &y2 + &(&x2 * &h2))));
                    out.push((
                        (0..a.len()).map(|r| a[r] * a[r] + b[r] * b[r] + 2. * s * a[r] * b[r] * t[r]).collect(),
                        Box::new(move || &(&(&x * &x) + &(&y * &y)) + &(&(&(&x * 2) * &y) * &h)),
                    ));
                }
            }
        }
    }
    out
}

fn harmonics(x: &Mat, y: &[f64], symbols: &[Expr]) -> Result<Option<Expr>, PhaseError> {
    let (n, d) = x.shape();
    let mut signs: Vec<f64> = y.iter().map(|v| sign(*v)).collect();
    let center = mean(&signs);
    signs.iter_mut().for_each(|s| *s -= center);
    let size = norm(&signs);
    if size == 0. {
        return Ok(None);
    }
    let columns = x.columns();
    let mut choices: Vec<(f64, usize, usize, bool)> = Vec::new();
    for pair in combinations(d, 2) {
        let (i, j) = (pair[0], pair[1]);
        for (odd, f) in [(true, Fun::Sin), (false, Fun::Cos)] {
            let mut score = f64::NAN;
            for (which, orientation) in [1., -1.].into_iter().enumerate() {
                let mut wave: Vec<f64> = (0..n).map(|r| f.apply(columns[i][r] + columns[j][r] * orientation)).collect();
                let mut total = 0.;
                wave.iter().for_each(|w| total += w);
                wave.iter_mut().for_each(|w| *w -= total / n as f64);
                let mut squares = 0.;
                wave.iter().for_each(|w| squares += w * w);
                let extent = squares.sqrt();
                let value = dot(&signs, &wave).abs() / (size * if extent > 0. { extent } else { f64::INFINITY });
                if which == 0 || value > score {
                    score = value;
                }
            }
            if score > py_max(0.25, 4. / (n as f64).sqrt()) {
                choices.push((score, i, j, odd));
            }
        }
    }
    let units: Vec<f64> = (0..d)
        .map(|j| {
            let peak = crate::support::max(&columns[j].iter().map(|v| v.abs()).collect::<Vec<_>>());
            if peak.is_nan() || peak >= f64::MIN_POSITIVE { peak } else { f64::MIN_POSITIVE }
        })
        .collect();
    let z = Mat::from_fn(n, d, |r, j| x[(r, j)] / units[j]);
    choices.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)).then(b.3.cmp(&a.3)));
    let mut yscale = y[0].abs();
    for v in &y[1..] {
        if v.abs() > yscale {
            yscale = v.abs();
        }
    }
    for &(_, i, j, odd) in choices.iter().take(2) {
        for order in [1i64, 2] {
            let modes: Vec<(i64, i64)> = (0..=order).flat_map(|p| (-order..=order).map(move |q| (p, q))).filter(|(p, q)| *p != 0 || *q > 0).collect();
            let angle = |r: usize, mode: usize| modes[mode].0 as f64 * columns[i][r] + modes[mode].1 as f64 * columns[j][r];
            let even = Mat::from_fn(n, modes.len() + 1, |r, h| if h == 0 { 1. } else { angle(r, h - 1).cos() });
            let waves = if odd { Mat::from_fn(n, modes.len(), |r, h| angle(r, h).sin()) } else { even.clone() };
            let other: Vec<usize> = (0..d).filter(|k| *k != i && *k != j).collect();
            let mut powers: Vec<Vec<usize>> = Vec::new();
            for degree in 0..4 {
                for inds in combinations_with_replacement(other.len(), degree) {
                    let mut distinct = inds.clone();
                    distinct.dedup();
                    if distinct.len() <= 2 {
                        powers.push(inds.iter().map(|&k| other[k]).collect());
                    }
                }
            }
            let mut den = other.len() + 1;
            let room = (0.9 * n as f64) as i64 - (den * even.cols()) as i64;
            let limit = room.div_euclid(waves.cols() as i64);
            if limit < 1 {
                continue;
            }
            powers.truncate(limit as usize);
            let poly = Mat::from_fn(n, powers.len(), |r, m| powers[m].iter().fold(1., |acc, &l| acc * z[(r, l)]));
            den = den.min(powers.len());
            let split = powers.len() * waves.cols();
            let mut a = Mat::from_fn(n, split + den * even.cols(), |r, c| {
                if c < split {
                    poly[(r, c / waves.cols())] * waves[(r, c % waves.cols())]
                } else {
                    let c = c - split;
                    poly[(r, c / even.cols())] * even[(r, c % even.cols())] * (y[r] / yscale)
                }
            });
            let scale = column_norms(&a);
            if crate::support::min(&scale) == 0. {
                continue;
            }
            scale_columns(&mut a, &scale);
            let (r, perm) = qr_pivot_r(&a);
            let rank = (0..r.rows().min(r.cols())).filter(|&k| r[(k, k)].abs() > 1e-10).count();
            let corner = Mat::from_fn(rank, rank, |p, q| r[(p, q)]);
            for k in rank..perm.len().min(rank + 6) {
                let rhs: Vec<f64> = (0..rank).map(|p| -r[(p, k)]).collect();
                let coeff = solve_triangular(&corner, &rhs, false, false)?;
                let mut active: Vec<usize> = (0..rank).filter(|&p| coeff[p].abs() > 1e-8).map(|p| perm[p]).collect();
                active.push(perm[k]);
                let (lowest, highest) = (*active.iter().min().unwrap(), *active.iter().max().unwrap());
                if active.len() > 20 || highest < split || lowest >= split {
                    continue;
                }
                let decomposition = svd(&a.select_cols(&active))?;
                let last = decomposition.s.len() - 1;
                if decomposition.s[last] > 1e-10 {
                    continue;
                }
                let mut terms = [Expr::zero(), Expr::zero()];
                for (&col, v) in active.iter().zip(decomposition.vt.row(last)) {
                    let w = v / scale[col];
                    let side = usize::from(col >= split);
                    let width = if side == 1 { even.cols() } else { waves.cols() };
                    let (m, mut h) = ((col - side * split) / width, ((col - side * split) % width) as i64);
                    let mut amp = Expr::product(powers[m].iter().map(|&l| &symbols[l] / &Expr::float(units[l])));
                    let cosine = side == 1 || !odd;
                    if cosine {
                        h -= 1;
                    }
                    if h >= 0 {
                        let (p, q) = modes[h as usize];
                        let phase = &(&symbols[i] * p) + &(&symbols[j] * q);
                        amp = &amp * &(if cosine { phase.cos() } else { phase.sin() });
                    }
                    terms[side] = &terms[side] + &(&amp * &number(w, 0.)?);
                }
                return Ok(Some(&(&Expr::float(-yscale) * &terms[0]) / &terms[1]));
            }
        }
    }
    Ok(None)
}

fn search(x: &Mat, y: &[f64]) -> Result<Vec<Expr>, PhaseError> {
    let (n, d) = x.shape();
    let floor = 32.max(4 * d + 8);
    if n != y.len() || n < floor || d == 0 || ptp(y) == 0. {
        return Ok(Vec::new());
    }
    let symbols = Expr::inputs(d);
    let complete: Vec<usize> = (0..n).filter(|&i| y[i] != 0. && x.row(i).iter().all(|v| *v != 0.)).collect();
    let mut result = None;
    if complete.len() >= floor {
        let whole = complete.len() == n;
        let table = if whole { x.clone() } else { x.select_rows(&complete) };
        let response = if whole { y.to_vec() } else { complete.iter().map(|&i| y[i]).collect() };
        let product = Products::new(table, response, &symbols)?;
        if norm(&product.target) < 1e-7 {
            result = product.recover(&[])?;
        }
        if result.is_none() && d >= 2 {
            result = product.contrasts()?;
        }
        let columns = product.x.columns();
        if result.is_none() && sign_span(&columns.iter().map(Vec::as_slice).collect::<Vec<_>>(), &product.y).is_some() {
            result = product.shifted()?;
            if result.is_none() && d >= 3 {
                result = product.reflected()?;
            }
        }
    }
    if result.is_none() && d >= 2 {
        result = harmonics(x, y, &symbols)?;
    }
    if let Some(result) = result
        && !result.has_special()
    {
        let pred = Columns::new(x).eval(&result);
        let scale = crate::support::max(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let center = mean(y);
        let miss: Vec<f64> = pred.iter().zip(y).map(|(p, v)| (p - v) / scale).collect();
        let spread: Vec<f64> = y.iter().map(|v| (v - center) / scale).collect();
        if norm(&miss) < 1e-7 * norm(&spread) {
            return Ok(vec![result]);
        }
    }
    Ok(Vec::new())
}

pub fn propose(x: &Mat, y: &[f64], _seeds: &[Expr]) -> Result<Vec<Expr>, PhaseError> {
    search(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_span_finds_the_factors_of_a_sign() {
        let a = [1., -1., 1., -1., 1., 1., -1., 1., 1.];
        let b = [1., 1., -1., -1., 1., -1., 1., 1., -1.];
        let c = [-1., 1., 1., 1., -1., 1., 1., -1., 1.];
        let target: Vec<f64> = a.iter().zip(&c).map(|(p, q)| p * q).collect();
        assert_eq!(sign_span(&[&a, &b, &c], &target), Some(0b1101));
        let outside = [1., 1., 1., 1., 1., 1., 1., 1., -1.];
        assert_eq!(sign_span(&[&a, &b, &c], &outside), None);
    }

    #[test]
    fn number_keeps_small_fractions_only() {
        assert_eq!(number(0.5, 0.), Ok(Expr::half()));
        assert_eq!(number(-1.75, 0.), Ok(Expr::rat(-7, 4)));
        assert_eq!(number(0.123456, 0.), Ok(Expr::float(0.123456)));
        assert_eq!(number(1e-12, 0.), Ok(Expr::float(1e-12)));
        assert_eq!(number(0.3333333, 1e-6), Ok(Expr::rat(1, 3)));
        assert!(matches!(number(f64::NAN, 0.), Err(PhaseError::Value(_))));
        assert!(matches!(number(f64::INFINITY, 0.), Err(PhaseError::Arithmetic(_))));
    }
}
