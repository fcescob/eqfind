use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::{
    all_finite, argmax, argmin, cho_factor, dot, eigh, eigvalsh, inv, lstsq, lstsq_mat, max_abs, mean, norm, pairwise_sum, ptp, qr, solve, solve_triangular,
    std, svd,
};
use eqfind_core::{Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub(crate) struct Proposal {
    pub(crate) axes: (usize, usize),
    pub(crate) expression: Expr,
    pub(crate) values: Vec<f64>,
    pub(crate) defect: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kind {
    Line,
    Log,
    Poly,
    Power,
    Sum,
}

#[derive(Clone, Copy)]
struct Restore {
    sign: f64,
    reciprocal: bool,
    mu: f64,
    sd: f64,
    center: f64,
    scale: f64,
}

impl Restore {
    fn apply(&self, prediction: f64) -> f64 {
        let t = prediction * self.sd + self.mu;
        let inverse = if self.reciprocal { 1. / t } else { t.exp() };
        (self.sign * inverse - self.center) / self.scale
    }
}

fn signum(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        x
    }
}

fn column_moments(x: &Mat) -> (Vec<f64>, Vec<f64>) {
    let (n, d) = x.shape();
    let mut center = vec![0.; d];
    for row in x.row_iter() {
        center.iter_mut().zip(row).for_each(|(s, v)| *s += v);
    }
    center.iter_mut().for_each(|s| *s /= n as f64);
    let mut spread = vec![0.; d];
    for row in x.row_iter() {
        for ((s, v), c) in spread.iter_mut().zip(row).zip(&center) {
            *s += (v - c) * (v - c);
        }
    }
    spread.iter_mut().for_each(|s| *s = (*s / n as f64).sqrt());
    (center, spread)
}

fn response(u: &Mat, y: &[f64], n: usize) -> (Vec<f64>, Option<Restore>) {
    let train = &y[..n];
    let (center, scale) = (mean(train), std(train));
    let mut target: Vec<f64> = y.iter().map(|v| (v - center) / scale).collect();
    let d = u.cols();
    let low = train.iter().copied().fold(f64::INFINITY, f64::min);
    let high = train.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (low <= 0. && 0. <= high) || d * (d + 3) > n {
        return (target, None);
    }
    let smallest = train.iter().fold(f64::INFINITY, |m, v| m.min(v.abs()));
    if smallest < 1e-10 * max_abs(train) {
        return (target, None);
    }
    let links = Mat::from_fn(n, 2, |r, c| if c == 0 { train[r].abs().ln() } else { 1. / train[r].abs() });
    let (mu, sd) = column_moments(&links);
    if sd[0].min(sd[1]) == 0. {
        return (target, None);
    }
    let outputs = Mat::from_fn(n, 3, |r, c| if c == 0 { target[r] } else { (links[(r, c - 1)] - mu[c - 1]) / sd[c - 1] });
    let pairs: Vec<(usize, usize)> = (0..d).flat_map(|i| (i..d).map(move |j| (i, j))).collect();
    let a = Mat::from_fn(n, 1 + d + pairs.len(), |r, c| match c {
        0 => 1.,
        c if c <= d => u[(r, c - 1)],
        c => u[(r, pairs[c - d - 1].0)] * u[(r, pairs[c - d - 1].1)],
    });
    let Ok(solved) = lstsq_mat(&a, &outputs, Some(1e-8)) else { return (target, None) };
    let fit = a.matmul(&solved.x);
    let err: Vec<f64> = (0..3).map(|c| (0..n).fold(0., |s, r| s + (outputs[(r, c)] - fit[(r, c)]).powi(2)) / n as f64).collect();
    let k = argmin(&err[1..]);
    let tenth = 0.1 * err[0];
    if err[k + 1] >= if tenth < 0.01 { tenth } else { 0.01 } {
        return (target, None);
    }
    for r in 0..n {
        target[r] = outputs[(r, k + 1)];
    }
    let restore = Restore { sign: signum(train[0]), reciprocal: k == 1, mu: mu[k], sd: sd[k], center, scale };
    (target, Some(restore))
}

fn gradients(x: &Mat, y: &[f64]) -> Option<Mat> {
    let (n, d) = x.shape();
    let updates = if d > 3 { 3 } else { 0 };
    let mut weights = vec![if updates > 0 { 0.25 } else { 0.4 }; d];
    for iteration in 0..=updates {
        let a = Mat::from_fn(n, d, |r, c| x[(r, c)] * weights[c]);
        let mut k = a.t().gram();
        let q: Vec<f64> = (0..n).map(|r| k[(r, r)] * 0.5).collect();
        for r in 0..n {
            let row = k.row_mut(r);
            for (v, half) in row.iter_mut().zip(&q) {
                *v = (*v - q[r] - half).exp();
            }
            row[r] += 1e-8;
        }
        let factor = cho_factor(&k, false).ok()?;
        let alpha = factor.solve(y);
        if iteration == updates {
            let scaled = Mat::from_fn(n, d, |r, c| a[(r, c)] * alpha[r]);
            let smooth = k.matmul(&scaled);
            return Some(Mat::from_fn(n, d, |r, c| (smooth[(r, c)] - y[r] * a[(r, c)]) * weights[c]));
        }
        let mut m = factor.inverse();
        let amplitude = n as f64 / dot(y, &alpha);
        let mut totals = vec![0.; n];
        for r in 0..n {
            let (row, kernel) = (m.row_mut(r), k.row(r));
            for ((v, other), w) in row.iter_mut().zip(&alpha).zip(kernel) {
                *v = (*v - alpha[r] * other * amplitude) * w;
            }
            totals[r] = pairwise_sum(row);
        }
        let product = m.matmul(&a);
        let mut grad = vec![0.; d];
        for r in 0..n {
            for c in 0..d {
                grad[c] += (product[(r, c)] - totals[r] * a[(r, c)]) * a[(r, c)];
            }
        }
        for (w, g) in weights.iter_mut().zip(&grad) {
            *w = (*w * (-10. * g / n as f64).clamp(-1.6, 0.5).exp()).clamp(0.02, 0.5);
        }
    }
    unreachable!("the last iteration returns")
}

type Seed = (f64, Kind, Vec<f64>);

fn power_sum(s: &[f64], t: &[f64], log_x: &[f64], log_y: &[f64]) -> Option<Seed> {
    let sign = signum(dot(s, t));
    let keep: Vec<usize> = (0..s.len()).filter(|&r| s[r] * t[r] * sign > 0.).collect();
    if (keep.len() as f64) < 0.7 * s.len() as f64 {
        return None;
    }
    let (norm_s, norm_t) = (norm(s), norm(t));
    let w: Vec<f64> = keep.iter().map(|&r| (s[r].abs() / norm_s).min(t[r].abs() / norm_t)).collect();
    let design = Mat::from_fn(keep.len(), 3, |row, c| match c {
        0 => w[row],
        1 => -w[row] * log_x[keep[row]],
        _ => w[row] * log_y[keep[row]],
    });
    let rhs: Vec<f64> = keep.iter().zip(&w).map(|(&r, w)| w * (t[r] / s[r]).abs().ln()).collect();
    let solved = lstsq(&design, &rhs, Some(1e-6)).ok()?;
    let (gain, p, q) = (solved.x[0], solved.x[1], solved.x[2]);
    if solved.rank < 3 || p.abs().min(q.abs()) < 1e-3 || gain.abs() > 40. {
        return None;
    }
    let exponent: Vec<f64> = log_x.iter().zip(log_y).map(|(x, y)| gain + q * y - p * x).collect();
    if max_abs(&exponent) > 40. {
        return None;
    }
    let residual: Vec<f64> = (0..s.len()).map(|r| t[r] - sign * exponent[r].exp() * s[r]).collect();
    let loss = norm(&residual) / norm_t;
    (loss < 0.45).then(|| (loss, Kind::Sum, vec![sign * gain.exp() * p / q, p, q]))
}

fn seeds(u: &Mat, g: &Mat, strength: &[f64], offset: &[f64], fixed_sign: &[bool], logs: &Mat) -> Vec<(f64, (usize, usize), Vec<Seed>)> {
    let n = g.rows();
    let d = u.cols();
    let head = u.slice_rows(0, n);
    let Ok(decomposition) = svd(&head) else { return Vec::new() };
    let s = &decomposition.s;
    let aliases: Vec<f64> =
        (0..d).map(|c| (0..s.len()).filter(|&k| s[k] < 0.01 * s[0]).fold(0., |total, k| total + decomposition.vt[(k, c)].powi(2)).sqrt()).collect();
    let strongest = strength.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let column = |m: &Mat, c: usize| -> Vec<f64> { (0..n).map(|r| m[(r, c)]).collect() };
    let inputs: Vec<usize> = (0..d)
        .filter(|&i| strength[i] > 0.005 * strongest && aliases[i] < 0.01)
        .filter(|&i| {
            let mut levels = column(u, i);
            levels.sort_by(f64::total_cmp);
            levels.dedup();
            levels.len() >= 6
        })
        .collect();
    let mut pairs = Vec::new();
    for pair in combinations(inputs.len(), 2) {
        let (i, j) = (inputs[pair[0]], inputs[pair[1]]);
        let (u_i, v_j) = (column(u, i), column(u, j));
        if dot(&u_i, &v_j).abs() > 0.99 * norm(&u_i) * norm(&v_j) {
            continue;
        }
        let (a, b) = (column(g, i), column(g, j));
        let (x, y) = (strength[i], strength[j]);
        let scale = [y, x, x.hypot(y), y, x];
        let tangents = Mat::from_fn(5, n, |k, r| {
            (match k {
                0 => -b[r],
                1 => a[r],
                2 => u_i[r] * a[r] - v_j[r] * b[r],
                3 => -u_i[r] * b[r],
                _ => v_j[r] * a[r],
            }) / scale[k]
        });
        let gram = tangents.matmul(&tangents.t());
        let mut found: Vec<Seed> = Vec::new();
        for (k, penalty) in [(2, 1.), (3, 1.15), (5, 1.4)] {
            let Ok((vals, vecs)) = eigh(&Mat::from_fn(k, k, |r, c| gram[(r, c)])) else { continue };
            let loss = if vals[0] > 0. {
                vals[0].sqrt()
            } else if vals[0].is_nan() {
                f64::NAN
            } else {
                0.
            };
            if loss * penalty > 0.55 || vals[1] < (2. * vals[0]).max(1e-5) {
                continue;
            }
            let mut c: Vec<f64> = (0..k).map(|r| vecs[(r, 0)] / scale[r]).collect();
            c.iter_mut().skip(3).for_each(|v| *v *= 0.5);
            found.push((loss * penalty, Kind::Poly, c));
        }

        if fixed_sign[i] || fixed_sign[j] {
            let mut s: Vec<f64> = (0..n).map(|r| a[r] * (u_i[r] + offset[i])).collect();
            let mut t: Vec<f64> = (0..n).map(|r| b[r] * (v_j[r] + offset[j])).collect();
            if !fixed_sign[j] {
                std::mem::swap(&mut s, &mut t);
            }
            let (ss, tt, st) = (dot(&s, &s), dot(&t, &t), dot(&s, &t));
            if ss > 0. && tt > 0. {
                let inside = 1. - st.abs() / (ss * tt).sqrt();
                let loss = if inside > 0. { inside.sqrt() } else { 0. };
                if loss < 0.55 {
                    let p = vec![(tt / ss).sqrt().copysign(st)];
                    found.push((loss, Kind::Power, p.clone()));
                    if fixed_sign[i] && fixed_sign[j] {
                        found.push((loss, Kind::Log, p));
                    }
                }
                if fixed_sign[i]
                    && fixed_sign[j]
                    && let Some(seed) = power_sum(&s, &t, &column(logs, i), &column(logs, j))
                {
                    found.push(seed);
                }
            }
        }
        if !found.is_empty() {
            found.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
            pairs.push((found[0].0, (i, j), found));
        }
    }
    pairs.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
    pairs
}

fn comb(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    (0..k.min(n - k)).fold(1usize, |c, i| c * (n - i) / (i + 1))
}

struct Fit {
    errors: [f64; 2],
    normal: Option<(Vec<f64>, Mat)>,
}

struct Profile<'a> {
    y: &'a [f64],
    n: usize,
    restore: Option<Restore>,
    counts: Vec<usize>,
    b: Mat,
    k: Vec<f64>,
    prev: Vec<usize>,
    ridge: Vec<f64>,
}

impl<'a> Profile<'a> {
    fn new(rest: &Mat, y: &'a [f64], n: usize, restore: Option<Restore>) -> Profile<'a> {
        let d = rest.cols() + 1;
        let mut degree = 1;
        while degree < 14 && comb(degree + 1 + d, d) <= (n / 3).min(110) {
            degree += 1;
        }
        let mut counts: Vec<usize> = (0..=degree).rev().map(|k| comb(k + d - 1, d - 1)).collect();
        while counts.len() < 12 && counts.iter().sum::<usize>() + d < n / 2 {
            *counts.last_mut().unwrap() = if counts.len() <= 8 { d } else { 1 };
            counts.push(1);
        }
        let rows = y.len();
        let peak: Vec<f64> = (0..d - 1).map(|c| rest.col_iter(c).fold(0f64, |m, v| m.max(v.abs()))).collect();
        let mut b = Mat::filled(rows, counts[0], 1.);
        let mut orders = vec![0usize; counts[0]];
        let mut index: Vec<Vec<usize>> = vec![Vec::new()];
        for k in 1..=degree {
            for term in combinations_with_replacement(d - 1, k) {
                let at = index.len();
                let parent = index.iter().position(|t| t[..] == term[..k - 1]).unwrap();
                let last = term[k - 1];
                let twice = k > 1 && term[k - 2] == last;
                let grand = if twice { index.iter().position(|t| t[..] == term[..k - 2]).unwrap() } else { 0 };
                for r in 0..rows {
                    let row = b.row_mut(r);
                    let value = row[parent] * (rest[(r, last)] / peak[last]);
                    row[at] = if twice { 2. * value - row[grand] } else { value };
                }
                orders[at] = k;
                index.push(term);
            }
        }
        let total: usize = counts.iter().sum();
        let mut k = Vec::with_capacity(total);
        let mut prev = Vec::with_capacity(total);
        let mut ridge = Vec::with_capacity(total);
        let mut start = 0;
        for (block, &m) in counts.iter().enumerate() {
            let shift = if block == 0 { 0 } else { counts[block - 1] };
            for (t, order) in orders[..m].iter().enumerate() {
                k.push(block as f64);
                prev.push(if block == 0 { 0 } else { start + t - shift });
                ridge.push(1e-11 + 0.002 * ((order + block) as f64 / 10.).powf(16.));
            }
            start += m;
        }
        Profile { y, n, restore, counts, b, k, prev, ridge }
    }

    fn terms(&self) -> usize {
        self.k.len()
    }

    fn fit(&self, z: &[f64], jacobian: Option<&Mat>) -> Fit {
        let n = self.n;
        let rows = z.len();
        let width = self.terms();
        let low = z.iter().copied().fold(f64::INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.min(v) });
        let high = z.iter().copied().fold(f64::NEG_INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) });
        let scale = 1.94 / (high - low);
        let z: Vec<f64> = z.iter().map(|v| (v - (high + low) / 2.) * scale).collect();
        let mut a = Mat::zeros(rows, width);
        let first = self.counts[0];
        for (r, &zr) in z.iter().enumerate() {
            let (row, rest) = (a.row_mut(r), self.b.row(r));
            row[..first].copy_from_slice(rest);
            let (mut prev, mut cur) = (1., zr);
            let mut at = first;
            for &m in &self.counts[1..] {
                for (o, v) in row[at..at + m].iter_mut().zip(rest) {
                    *o = v * cur;
                }
                at += m;
                (prev, cur) = (cur, 2. * zr * cur - prev);
            }
        }
        let train = a.slice_rows(0, n);
        let mut gram = train.gram();
        for (t, ridge) in self.ridge.iter().enumerate() {
            gram[(t, t)] += ridge;
        }
        let rhs = train.tmatvec(&self.y[..n]);
        let factor = cho_factor(&gram, false);
        let mut orthonormal = None;
        let beta = match &factor {
            Ok(factor) => factor.solve(&rhs),
            Err(_) => {
                let stacked = Mat::from_fn(n + width, width, |r, c| match r.checked_sub(n) {
                    None => train[(r, c)],
                    Some(t) if t == c => self.ridge[t].sqrt(),
                    Some(_) => 0.,
                });
                let (q, r) = qr(&stacked);
                let q = q.slice_rows(0, n);
                let beta = solve_triangular(&r, &q.tmatvec(&self.y[..n]), false, false).unwrap_or_else(|_| vec![f64::NAN; width]);
                orthonormal = Some(q);
                beta
            }
        };
        let mut prediction = a.matvec(&beta);
        if let Some(restore) = &self.restore {
            prediction[n..].iter_mut().for_each(|v| *v = restore.apply(*v));
        }
        let residual: Vec<f64> = self.y.iter().zip(&prediction).map(|(y, p)| y - p).collect();
        let errors = [dot(&residual[..n], &residual[..n]), dot(&residual[n..], &residual[n..])];
        let Some(jacobian) = jacobian else { return Fit { errors, normal: None } };

        let w: Vec<f64> = beta.iter().zip(&self.k).map(|(b, k)| b * k).collect();
        let mut back = vec![0.; width];
        for (&at, v) in self.prev.iter().zip(&w) {
            back[at] += v;
        }
        let (lower, same) = (train.matvec(&back), train.matvec(&w));
        let dz: Vec<f64> = (0..n).map(|r| scale * (lower[r] - z[r] * same[r]) / (1. - z[r] * z[r])).collect();
        let p = jacobian.cols();
        let d = Mat::from_fn(n, p, |r, c| jacobian[(r, c)] * dz[r]);
        let own = d.gram();
        let info = match (&factor, &orthonormal) {
            (Ok(factor), _) => {
                let v = train.t_matmul(&d);
                let projected = v.t_matmul(&factor.solve_mat(&v));
                Mat::from_fn(p, p, |r, c| own[(r, c)] - projected[(r, c)])
            }
            (_, Some(q)) => {
                let v = q.t_matmul(&d);
                let projected = v.gram();
                Mat::from_fn(p, p, |r, c| own[(r, c)] - projected[(r, c)])
            }
            _ => unreachable!("one of the two solves ran"),
        };
        Fit { errors, normal: Some((d.tmatvec(&residual[..n]), info)) }
    }
}

enum Chart<'a> {
    Sum(&'a [f64], &'a [f64]),
    Power(&'a [f64], &'a Mat),
    Linear(&'a [f64], &'a Mat),
}

fn refine(profile: &Profile, chart: &Chart, theta: &[f64]) -> Option<([f64; 2], Vec<f64>, Mat)> {
    let mut theta = theta.to_vec();
    let mut best: Option<([f64; 2], Vec<f64>, Mat)> = None;
    for _ in 0..8 {
        let (z, jacobian): (Vec<f64>, Mat) = match chart {
            Chart::Sum(log_x, log_y) => {
                let c = theta[0];
                let rows = log_x.len();
                let exponents: Vec<[f64; 2]> = (0..rows).map(|r| [log_x[r] * theta[1], log_y[r] * theta[2]]).collect();
                if exponents.iter().flatten().fold(0f64, |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.max(v.abs()) }) > 40. {
                    break;
                }
                let powers: Vec<[f64; 2]> = exponents.iter().map(|e| [e[0].exp(), e[1].exp()]).collect();
                let z = powers.iter().map(|p| p[0] + c * p[1]).collect();
                let jacobian = Mat::from_fn(rows, 3, |r, k| match k {
                    0 => powers[r][1],
                    1 => powers[r][0] * log_x[r],
                    _ => c * powers[r][1] * log_y[r],
                });
                (z, jacobian)
            }
            Chart::Power(base, basis) => {
                let step = basis.matvec(&theta);
                if max_abs(&step) > 40. {
                    break;
                }
                let z: Vec<f64> = base.iter().zip(&step).map(|(b, s)| b * s.exp()).collect();
                let jacobian = Mat::from_fn(basis.rows(), basis.cols(), |r, c| basis[(r, c)] * z[r]);
                (z, jacobian)
            }
            Chart::Linear(base, basis) => {
                let step = basis.matvec(&theta);
                (base.iter().zip(&step).map(|(b, s)| b + s).collect(), (*basis).clone())
            }
        };
        if ptp(&z) == 0. {
            break;
        }
        let fit = profile.fit(&z, Some(&jacobian));
        let (g, info) = fit.normal.expect("a Jacobian was supplied");
        if best.as_ref().is_some_and(|b| fit.errors[0] >= b.0[0]) {
            break;
        }
        let eig = eigvalsh(&info).ok()?;
        if eig[0] <= 1e-9 * eig[eig.len() - 1] {
            break;
        }
        let delta = solve(&info, &g).ok()?;
        let done = dot(&delta, &delta) < 1e-22 * (1. + dot(&theta, &theta));
        let next: Vec<f64> = theta.iter().zip(&delta).map(|(t, d)| t + d).collect();
        best = Some((fit.errors, theta, info));
        if done {
            break;
        }
        theta = next;
    }
    let (errors, theta, info) = best?;
    let df = profile.n as f64 - profile.terms() as f64 - theta.len() as f64;
    let mut cov = inv(&info).ok()?;
    cov.scale(errors[0] / df);
    let trace = (0..theta.len()).fold(0., |s, k| s + cov[(k, k)]);
    if trace > 0.01 * (1. + dot(&theta, &theta)) {
        return None;
    }
    Some((errors, theta, cov))
}

fn unscale(c: &[f64], cov: &Mat, mean: [f64; 2], std: [f64; 2]) -> Option<Vec<f64>> {
    let (a, b) = (mean[0] / std[0], mean[1] / std[1]);
    let (x, y) = (std[0], std[1]);
    let full = [
        [1. / x, 0., -b / x, -2. * a / x, 0.],
        [0., 1. / y, -a / y, 0., -2. * b / y],
        [0., 0., 1. / (x * y), 0., 0.],
        [0., 0., 0., 1. / (x * x), 0.],
        [0., 0., 0., 0., 1. / (y * y)],
    ];
    let k = c.len();
    let t = Mat::from_fn(k, k, |r, col| full[r][col]);
    let mut raw = t.matvec(c);
    let spread = t.matmul(cov).matmul(&t.t());
    for r in 0..k {
        let variance = spread[(r, r)];
        let std_err = if variance > 0. {
            variance.sqrt()
        } else if variance.is_nan() {
            f64::NAN
        } else {
            0.
        };
        if raw[r].abs() < 2. * std_err + 1e-10 * t[(r, r)].abs() {
            raw[r] = 0.;
        }
    }
    let pivot = argmax(&(0..k).map(|r| (raw[r] / t[(r, r)]).abs()).collect::<Vec<_>>());
    if raw[pivot] == 0. {
        return None;
    }
    let scale = raw[pivot];
    Some(raw.into_iter().map(|v| v / scale).collect())
}

fn polynomial_values(c: &[f64], u: &[f64], v: &[f64]) -> Vec<f64> {
    (0..u.len())
        .map(|r| {
            let mut total = c[0] * u[r] + c[1] * v[r];
            if c.len() >= 3 && c[2] != 0. {
                total += c[2] * u[r] * v[r];
            }
            if c.len() == 5 {
                if c[3] != 0. {
                    total += c[3] * (u[r] * u[r]);
                }
                if c[4] != 0. {
                    total += c[4] * (v[r] * v[r]);
                }
            }
            total
        })
        .collect()
}

fn polynomial_expr(c: &[f64], u: &Expr, v: &Expr) -> Expr {
    let number = |x: f64| if x == 1. { Expr::one() } else { Expr::float(x) };
    let mut total = number(c[0]) * u + number(c[1]) * v;
    if c.len() >= 3 && c[2] != 0. {
        total = total + number(c[2]) * u * v;
    }
    if c.len() == 5 {
        if c[3] != 0. {
            total = total + number(c[3]) * u.powi(2);
        }
        if c[4] != 0. {
            total = total + number(c[4]) * v.powi(2);
        }
    }
    total
}

type Winner = (f64, (usize, usize), Kind, Vec<f64>);

struct Panel<'a> {
    sample: &'a Mat,
    u: &'a Mat,
    mean: &'a [f64],
    std: &'a [f64],
    fixed_sign: &'a [bool],
    logs: &'a Mat,
    full_test: f64,
}

fn fit_pair(panel: &Panel, axes: (usize, usize), seeds: &[Seed], profile: &Profile) -> Option<(f64, f64, Kind, Vec<f64>)> {
    let (i, j) = axes;
    let rows = panel.u.rows();
    let (u, v) = (panel.u.col(i), panel.u.col(j));
    let n = profile.n;
    let (alone_u, alone_v) = (profile.fit(&u, None).errors, profile.fit(&v, None).errors);
    let minimum = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) };
    let reference = [minimum(minimum(alone_u[0], alone_v[0]), n as f64), minimum(minimum(alone_u[1], alone_v[1]), (rows - n) as f64)];
    if minimum(reference[0], reference[1]) < 1e-12 {
        return None;
    }
    let features: [Vec<f64>; 5] =
        [u.clone(), v.clone(), u.iter().zip(&v).map(|(a, b)| a * b).collect(), u.iter().map(|a| a * a).collect(), v.iter().map(|b| b * b).collect()];
    let (log_i, log_j) = (panel.logs.col(i), panel.logs.col(j));
    let mut best: Option<(f64, f64, Kind, Vec<f64>)> = None;
    for (_, kind, seed) in seeds {
        let mut kind = *kind;
        let (errors, coeff, parameters);
        if kind == Kind::Poly {
            let k = seed.len();
            let pivot = argmax(&seed.iter().map(|v| v.abs()).collect::<Vec<_>>());
            let free: Vec<usize> = (0..k).filter(|&t| t != pivot).collect();
            let mut c: Vec<f64> = seed.iter().map(|v| v / seed[pivot]).collect();
            let basis = Mat::from_fn(rows, free.len(), |r, t| features[free[t]][r]);
            let start: Vec<f64> = free.iter().map(|&t| c[t]).collect();
            let Some((refined, theta, cov)) = refine(profile, &Chart::Linear(&features[pivot], &basis), &start) else { continue };
            let mut errors_now = refined;
            for (&t, value) in free.iter().zip(&theta) {
                c[t] = *value;
            }
            let mut spread = Mat::zeros(k, k);
            for (r, &a) in free.iter().enumerate() {
                for (col, &b) in free.iter().enumerate() {
                    spread[(a, b)] = cov[(r, col)];
                }
            }
            if k == 5 {
                let partials = Mat::from_rows(&[[c[0], c[1]], [2. * c[3], c[2]], [c[2], 2. * c[4]]]);
                let Ok(decomposition) = svd(&partials) else { continue };
                let trace = (0..cov.rows()).fold(0., |s, t| s + cov[(t, t)]);
                if decomposition.s[1] < (3. * trace.sqrt()).max(1e-5) {
                    let direction = [decomposition.vt[(0, 0)], decomposition.vt[(0, 1)]];
                    let linear = direction[0] * c[0] + direction[1] * c[1];
                    let along = [direction[0] * (2. * c[3]) + direction[1] * c[2], direction[0] * c[2] + direction[1] * (2. * c[4])];
                    let square = (along[0] * direction[0] + along[1] * direction[1]) / 2.;
                    let warped: Vec<f64> = (0..rows)
                        .map(|r| {
                            let line = direction[0] * u[r] + direction[1] * v[r];
                            line * (linear + square * line)
                        })
                        .collect();
                    errors_now = profile.fit(&warped, None).errors;
                    c = direction.to_vec();
                    spread = Mat::zeros(2, 2);
                    kind = Kind::Line;
                }
            }
            let Some(raw) = unscale(&c, &spread, [panel.mean[i], panel.mean[j]], [panel.std[i], panel.std[j]]) else { continue };
            if kind != Kind::Line {
                let z = polynomial_values(&raw, &panel.sample.col(i), &panel.sample.col(j));
                if ptp(&z) == 0. {
                    continue;
                }
                errors_now = profile.fit(&z, None).errors;
            }
            kind = Kind::Poly;
            parameters = raw.iter().filter(|v| **v != 0.).count() as f64 - 1.;
            (errors, coeff) = (errors_now, raw);
        } else {
            let refined = if kind == Kind::Sum {
                refine(profile, &Chart::Sum(&log_i, &log_j), seed)
            } else {
                let (a, b) = if panel.fixed_sign[j] { (i, j) } else { (j, i) };
                let log_b = panel.logs.col(b);
                let center = mean(&log_b);
                let basis = Mat::from_fn(rows, 1, |r, _| log_b[r] - center);
                if kind == Kind::Log {
                    refine(profile, &Chart::Linear(&panel.logs.col(a), &basis), seed)
                } else {
                    let base: Vec<f64> = panel.sample.col_iter(a).map(|v| v / panel.std[a]).collect();
                    refine(profile, &Chart::Power(&base, &basis), seed)
                }
            };
            let Some((refined, theta, cov)) = refined else { continue };
            if (0..theta.len()).any(|t| theta[t].abs() <= 3. * cov[(t, t)].sqrt()) {
                continue;
            }
            parameters = theta.len() as f64;
            (errors, coeff) = (refined, theta);
        }
        let relative = [errors[0] / reference[0], errors[1] / reference[1]];
        let worst = if relative[0].is_nan() || relative[1].is_nan() { f64::NAN } else { relative[0].max(relative[1]) };
        if worst > 0.18f64.powf(2.) || errors[1] > 9. * panel.full_test + 1e-6 * reference[1] {
            continue;
        }
        let defect = ((relative[0] + relative[1]) / 2.).sqrt();
        let cost = defect * (1. + 0.15 * parameters);
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, defect, kind, coeff));
            if defect < 1e-8 {
                break;
            }
        }
    }
    best
}

pub(crate) fn induce(x: &Mat, y: &[f64], limit: usize) -> Vec<Proposal> {
    let (n, d) = x.shape();
    if limit == 0 || d < 2 || n.min(448) < 48.max(4 * d) || y.len() != n {
        return Vec::new();
    }
    if !x.is_finite() || !all_finite(y) || ptp(y) == 0. {
        return Vec::new();
    }
    let peak: Vec<f64> = (0..d).map(|c| x.col_iter(c).fold(0f64, |m, v| m.max(v.abs()))).collect();
    let extreme: Vec<bool> = peak.iter().map(|&p| p > 0. && !(1e-60..=1e60).contains(&p)).collect();
    let rescaled;
    let x = if extreme.iter().any(|&e| e) {
        rescaled = Mat::from_fn(n, d, |r, c| if extreme[c] { x[(r, c)] / peak[c] } else { x[(r, c)] });
        &rescaled
    } else {
        x
    };
    let unit = max_abs(y);
    let shrunk: Vec<f64>;
    let y = if !(1e-60..=1e60).contains(&unit) {
        shrunk = y.iter().map(|v| v / unit).collect();
        &shrunk[..]
    } else {
        y
    };
    let rows = Generator::new(0).choice(n, n.min(448), false);
    let sample = x.select_rows(&rows);
    let target: Vec<f64> = rows.iter().map(|&r| y[r]).collect();
    let m = 4 * rows.len() / 5;
    let (mean, mut std) = column_moments(&sample);
    let constant: Vec<bool> = (0..d).map(|c| ptp(&sample.col(c)) == 0.).collect();
    if constant.iter().filter(|c| !**c).count() < 2 || ptp(&target[..m]) == 0. {
        return Vec::new();
    }
    for c in 0..d {
        if constant[c] {
            std[c] = 1.;
        }
    }
    let u = Mat::from_fn(rows.len(), d, |r, c| if constant[c] { 0. } else { (sample[(r, c)] - mean[c]) / std[c] });
    let (target, restore) = response(&u, &target, m);
    let head = u.slice_rows(0, m);
    let Some(g) = gradients(&head, &target[..m]) else { return Vec::new() };
    let strength: Vec<f64> = (0..d).map(|c| norm(&g.col(c))).collect();
    let fixed_sign: Vec<bool> = (0..d)
        .map(|c| {
            let (low, high) = x.col_iter(c).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
            low > 0. || high < 0.
        })
        .collect();
    let logs = Mat::from_fn(rows.len(), d, |r, c| if fixed_sign[c] { sample[(r, c)].abs().ln() } else { f64::NAN });
    let offset: Vec<f64> = mean.iter().zip(&std).map(|(m, s)| m / s).collect();
    let pairs = seeds(&u, &g, &strength, &offset, &fixed_sign, &logs);
    if pairs.is_empty() {
        return Vec::new();
    }
    let top = strength.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut active: Vec<bool> = strength.iter().map(|s| *s > 0.03 * top).collect();
    let strongest = argmax(&strength);
    let columns = |keep: &[bool]| -> Mat {
        let ids: Vec<usize> = (0..d).filter(|&c| keep[c]).collect();
        u.select_cols(&ids)
    };
    active[strongest] = false;
    let full_test = Profile::new(&columns(&active), &target, m, restore).fit(&u.col(strongest), None).errors[1];
    active[strongest] = true;
    let panel = Panel { sample: &sample, u: &u, mean: &mean, std: &std, fixed_sign: &fixed_sign, logs: &logs, full_test };
    let shortlist = &pairs[..pairs.len().min(limit.max(4))];
    let mut winners: Vec<Winner> = shortlist
        .par_iter()
        .filter_map(|(_, axes, found)| {
            let mut rest = active.clone();
            rest[axes.0] = false;
            rest[axes.1] = false;
            let profile = Profile::new(&columns(&rest), &target, m, restore);
            fit_pair(&panel, *axes, found, &profile).map(|(_, defect, kind, coeff)| (defect, *axes, kind, coeff))
        })
        .collect();
    let symbols: Vec<Expr> = (0..d).map(|k| if extreme[k] { Expr::sym(k) / Expr::float(peak[k]) } else { Expr::sym(k) }).collect();
    winners.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut proposals = Vec::new();
    for (defect, axes, kind, coeff) in winners {
        let (mut i, mut j) = axes;
        let signed = |k: usize| if x[(0, k)] > 0. { symbols[k].clone() } else { -&symbols[k] };
        let (expression, values): (Expr, Vec<f64>) = match kind {
            Kind::Poly | Kind::Line => {
                let expression = polynomial_expr(&coeff, &symbols[i], &symbols[j]);
                if expression.free_symbols().len() != 2 {
                    continue;
                }
                (expression, polynomial_values(&coeff, &x.col(i), &x.col(j)))
            }
            Kind::Sum => {
                let (c, p, q) = (coeff[0], coeff[1], coeff[2]);
                let expression = signed(i).pow(&Expr::float(p)) + Expr::float(c) * signed(j).pow(&Expr::float(q));
                (expression, (0..n).map(|r| x[(r, i)].abs().powf(p) + c * x[(r, j)].abs().powf(q)).collect())
            }
            Kind::Power | Kind::Log => {
                if !fixed_sign[j] {
                    (i, j) = (j, i);
                }
                let exponent = coeff[0];
                let expression = &symbols[i] * signed(j).pow(&Expr::float(exponent));
                (expression, (0..n).map(|r| x[(r, i)] * x[(r, j)].abs().powf(exponent)).collect())
            }
        };
        if !all_finite(&values) || ptp(&values) == 0. {
            continue;
        }
        proposals.push(Proposal { axes, expression, values, defect });
        if proposals.len() == limit {
            break;
        }
    }
    proposals
}
