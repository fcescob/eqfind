use super::{Expr, Mat, Word, all_finite, axpy, dot, finish, max_abs, median, norm, ptp, solve, with_trend};
use eqfind_core::{Num, expr::limit_denominator};

fn short(v: f64) -> Expr {
    if let Some(q) = limit_denominator(v, 100_000)
        && (q.to_f64() - v).abs() <= 5e-13 * v.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(v)
    }
}

fn plateau(x: &Mat, y: &[f64], m: Word) -> Option<(f64, f64, Vec<usize>, Vec<f64>)> {
    let mut ratios: Vec<_> = x.row_iter().zip(y).map(|(r, t)| t / m.value(r)).filter(|u| u.is_finite()).collect();
    ratios.sort_unstable_by(f64::total_cmp);
    let count = (y.len() / 12).max(8);
    let part = ratios.windows(count).find(|u| u[0].is_normal() && (u[count - 1] - u[0]).abs() < 1e-12 * u[0].abs())?;
    let baseline = part[count / 2];
    let mut rows = Vec::new();
    let mut z = Vec::new();
    let mut sign = 0.;
    for (i, row) in x.row_iter().enumerate() {
        let w = m.value(row);
        let r = y[i] - baseline * w;
        if w == 0. || !r.is_normal() || r.abs() < 0.05 * (baseline * w).abs() {
            continue;
        }
        let s = r.signum() * w.signum();
        if sign * s < 0. {
            return None;
        }
        sign = s;
        rows.push(i);
        z.push(r.abs().ln() - w.abs().ln());
    }
    (rows.len() >= 32 && ptp(&z) > 8.).then_some((baseline, sign, rows, z))
}

fn polynomial(x: &Mat, rows: &[usize], z: &[f64], words: &[Word], axis: usize, k: i32) -> Option<(f64, Expr)> {
    let m = words.len();
    let lifted: Vec<_> = (0..m)
        .filter(|&j| match k {
            0 => false,
            1 => words[j].right.is_some(),
            2 => j > 0,
            _ => true,
        })
        .collect();
    let p = m + lifted.len();
    if p + 16 > rows.len() {
        return None;
    }
    let mut a = Mat::zeros(rows.len(), p);
    for (i, &j) in rows.iter().enumerate() {
        let t = x.row(j);
        let h = t[axis].powi(k);
        let row = a.row_mut(i);
        for (u, &w) in row.iter_mut().zip(words) {
            *u = w.value(t);
        }
        for (l, &col) in lifted.iter().enumerate() {
            row[m + l] = h * row[col];
        }
    }
    let lengths = a.col_norms();
    let beta = solve(&mut a, z)?;
    let size = norm(z);
    let support: Vec<_> = (0..p).filter(|&j| lengths[j] * beta[j].abs() > 1e-11 * size).collect();
    if support.is_empty() || support.len() > 16 {
        return None;
    }
    let mut b = a.select_cols(&support);
    let c = solve(&mut b, z)?;
    if b.row_iter().zip(z).any(|(r, &t)| (dot(r, &c) - t).abs() > 1e-9 * (1. + t.abs())) {
        return None;
    }
    let mut offset = 0.;
    let mut f = Expr::zero();
    for (&j, &u) in support.iter().zip(&c) {
        let v = u / lengths[j];
        if j == 0 {
            offset = v;
            continue;
        }
        let term = if j < m { words[j].expr() } else { Expr::sym(axis).powi(i64::from(k)) * words[lifted[j - m]].expr() };
        f = f + short(v) * term;
    }
    Some((offset, f))
}

pub(super) fn displaced(x: &Mat, y: &[f64]) -> Option<Expr> {
    let words: Vec<_> = Word::weights(x.cols()).into_iter().filter(|w| w.under.is_none()).collect();
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    for &m in &words {
        let Some((b, s, rows, z)) = plateau(x, y, m) else { continue };
        let terms = std::iter::once((0, 0)).chain((1..=5).flat_map(|k| (0..x.cols()).map(move |j| (j, k))));
        for (axis, k) in terms {
            let Some((offset, f)) = polynomial(x, &rows, &z, &words, axis, k) else { continue };
            let gain = s * offset.exp();
            if gain.is_normal()
                && let Some(law) = finish(x, y, scale, |num| m.expr() * (num(b) + num(gain) * f.exp()))
            {
                return Some(law);
            }
        }
    }
    None
}

struct Ramp<'a> {
    x: &'a Mat,
    y: &'a [f64],
    plane: Vec<f64>,
    sibling: Mat,
    logs: Vec<usize>,
}

impl Ramp<'_> {
    fn fit(&self, mut lambda: f64) -> Option<Expr> {
        let (n, d) = self.x.shape();
        let m = self.sibling.cols();
        let mut l = self.plane.clone();
        let mut beta = vec![0.; m];
        let mut rhs = vec![0.; n];
        let mut a = Mat::zeros(n, m + d + 2);
        let mut h = Mat::zeros(n, m);
        let mut prev = f64::INFINITY;
        for i in 0..12 {
            let mut size = 0.;
            for (j, &y) in self.y.iter().enumerate() {
                let ramp = dot(self.x.row(j), &l[..d]) + l[d];
                let u = y / lambda;
                let v = ramp / lambda;
                let peak = u.max(v).max(0.);
                let (p, q, w) = ((u - peak).exp(), (v - peak).exp(), (-peak).exp());
                let row = a.row_mut(j);
                for (col, &t) in row.iter_mut().zip(self.sibling.row(j)) {
                    *col = w * t;
                }
                h.row_mut(j).copy_from_slice(&row[..m]);
                rhs[j] = p - q;
                size += (p - q).powi(2);
                for (col, &t) in row[m..].iter_mut().zip(self.x.row(j)) {
                    *col = q * t;
                }
                row[m + d] = q;
                row[m + d + 1] = p * u - q * v;
            }
            beta = solve(&mut h, &rhs)?;
            for (r, row) in rhs.iter_mut().zip(a.row_iter()) {
                *r -= dot(&row[..m], &beta);
            }
            let rel = norm(&rhs) / size.sqrt();
            if rel < 1e-12 {
                break;
            }
            if !rel.is_finite() || rel >= prev || (i == 0 && rel > 0.15) {
                return None;
            }
            prev = rel;
            let step = solve(&mut a, &rhs)?;
            axpy(lambda, &step[m..=m + d], &mut l);
            lambda *= 1. + step[m + d + 1].clamp(-0.4, 0.6);
        }
        if !all_finite(&beta) {
            return None;
        }
        let scale = median(&self.y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let bsize = max_abs(&beta);
        for v in &mut l {
            *v /= lambda;
        }
        finish(self.x, self.y, scale, |num| {
            let g = with_trend(Expr::zero(), self.x, &l, max_abs(&l), num).exp();
            let mut h = with_trend(g, self.x, &beta[..=d], bsize, num);
            for (&j, &a) in self.logs.iter().zip(&beta[d + 1..]) {
                if a.abs() > 1e-12 * bsize {
                    h = h + num(a) * Expr::sym(j).abs().log();
                }
            }
            num(lambda) * h.log()
        })
    }
}

pub(super) fn ramp(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    let width = ptp(y);
    let take = (n / 7).max(3 * (d + 1));
    let mut order: Vec<_> = (0..n).collect();
    for sign in [1., -1.] {
        order.select_nth_unstable_by(take, |&i, &j| (sign * y[j]).total_cmp(&(sign * y[i])));
        let tail = &order[..take];
        let mut a = Mat::from_fn(take, d + 1, |i, j| if j == d { 1. } else { x[(tail[i], j)] });
        let values: Vec<_> = tail.iter().map(|&j| y[j]).collect();
        let Some(plane) = solve(&mut a, &values) else { continue };
        let diff = |i: usize| (dot(x.row(i), &plane[..d]) + plane[d] - y[i]).abs();
        if tail.iter().any(|&i| diff(i) > 1e-6 * width) || (0..n).all(|i| diff(i) < 1e-4 * width) {
            continue;
        }
        let logs: Vec<_> = (0..d).filter(|&j| x.col_iter(j).all(|v| v != 0.)).collect();
        let sibling = Mat::from_fn(n, d + 1 + logs.len(), |i, j| {
            if j < d {
                x[(i, j)]
            } else if j == d {
                1.
            } else {
                x[(i, logs[j - d - 1])].abs().ln()
            }
        });
        let model = Ramp { x, y, plane, sibling, logs };
        for k in 2..=10 {
            if let Some(f) = model.fit(sign * width * 0.5_f64.powi(k)) {
                return Some(f);
            }
        }
    }
    None
}
