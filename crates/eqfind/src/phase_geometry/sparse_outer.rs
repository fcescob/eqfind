use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::{fun, limit_denominator};
use eqfind_core::linalg::{dot, lstsq_gelsy, lstsq_gelsy_mat, max_abs, median};
use eqfind_core::{Columns, Expr, Fun, Mat, Num};

#[derive(Clone, Copy)]
enum Atom {
    One,
    Axis(usize),
    Wave(Fun, usize),
}

impl Atom {
    fn value(self, row: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Axis(i) => row[i],
            Self::Wave(Fun::Sin, i) => row[i].sin(),
            Self::Wave(Fun::Cos, i) => row[i].cos(),
            Self::Wave(Fun::Tan, i) => row[i].tan(),
            _ => unreachable!(),
        }
    }

    fn expr(self) -> Expr {
        match self {
            Self::One => Expr::one(),
            Self::Axis(i) => Expr::sym(i),
            Self::Wave(f, i) => fun(f, &Expr::sym(i)),
        }
    }
}

fn coefficient(v: f64) -> Expr {
    if let Some(q) = limit_denominator(v, 10_000)
        && (q.numer() as f64 / q.denom() as f64 - v).abs() < 1e-8
    {
        return Expr::num(Num::Rat(q));
    }
    Expr::float(v)
}

fn sum(terms: &[[Atom; 3]], coefficients: &[f64]) -> Expr {
    terms.iter().zip(coefficients).fold(Expr::zero(), |s, (term, &b)| s + term.iter().fold(coefficient(b), |p, a| p * a.expr()))
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
}

impl Panel<'_> {
    fn verify(&self, law: Expr) -> Option<Expr> {
        let p = predict(&law, &Columns::new(self.x))?;
        let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        (p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) && fvu(&p, self.y)? <= 1e-22).then_some(law)
    }

    fn pole(&self, base: &Mat, weights: &[f64], wy: &[f64]) -> Option<usize> {
        let mut r = vec![0.; wy.len()];
        let y2 = dot(wy, wy);
        let norms: Vec<_> = base.row_iter().map(|v| v.iter().zip(weights).map(|(x, w)| (x * w).powi(2)).sum::<f64>()).collect();
        let mut best = None;
        let mut score = 0.4_f64.powi(2);
        for j in 0..self.x.cols() {
            for (i, v) in r.iter_mut().enumerate() {
                *v = wy[i] * self.x[(i, j)];
            }
            let p = dot(&r, wy) / y2;
            for (v, &y) in r.iter_mut().zip(wy) {
                *v -= p * y;
            }
            let energy = dot(&r, &r);
            for (v, &w) in r.iter_mut().zip(weights) {
                *v *= w;
            }
            for (col, norm) in base.row_iter().zip(&norms) {
                let power = dot(&r, col).powi(2) / (energy * norm);
                if power > score {
                    best = Some(j);
                    score = power;
                }
            }
        }
        best
    }

    fn pursue(&self, quotient: bool) -> Option<Expr> {
        let d = self.x.cols();
        let m = self.y.len().min(128);
        let mut atoms = vec![Atom::One];
        atoms.extend((0..d).map(Atom::Axis));
        if quotient {
            for f in [Fun::Sin, Fun::Cos, Fun::Tan] {
                atoms.extend((0..d).map(|j| Atom::Wave(f, j)));
            }
        }
        let base = Mat::from_fn(atoms.len(), m, |j, i| atoms[j].value(self.x.row(i)));
        let mut target = self.y[..m].to_vec();
        let mut weights = vec![1.; m];
        let mut wy = Vec::new();
        let pole = if quotient {
            let scale = median(&target.iter().map(|t| t.abs()).collect::<Vec<_>>());
            if scale == 0. {
                return None;
            }
            for (w, &v) in weights.iter_mut().zip(&target) {
                *w = 1. / (scale + v.abs());
            }
            wy.extend(target.iter().zip(&weights).map(|(t, w)| t * w));
            let j = self.pole(&base, &weights, &wy)?;
            for (i, t) in target.iter_mut().enumerate() {
                *t = wy[i] * self.x[(i, j)];
            }
            Some(j)
        } else {
            None
        };

        let mut words = Vec::new();
        for i in 0..atoms.len() {
            for j in (if i <= d { i } else { 0 })..=d {
                for k in j..=d {
                    words.push([i, j, k]);
                }
            }
        }
        let bank = Mat::from_fn(words.len(), m, |t, i| {
            let [a, b, c] = words[t];
            weights[i] * base[(a, i)] * base[(b, i)] * base[(c, i)]
        });
        let norm: Vec<_> = bank.row_iter().map(|v| dot(v, v)).collect();
        let mut active = Vec::new();
        let mut r = target.clone();
        if quotient {
            let p = dot(&r, &wy) / dot(&wy, &wy);
            for (t, &y) in r.iter_mut().zip(&wy) {
                *t -= p * y;
            }
        }
        let initial = dot(&r, &r);
        let mut energy = initial;
        for _ in 0..6 {
            let mut score = 0.12 * energy;
            let mut next = None;
            for (j, v) in bank.row_iter().enumerate() {
                let power = dot(&r, v).powi(2) / norm[j];
                if power > score {
                    next = Some(j);
                    score = power;
                }
            }
            active.push(next?);
            let a = Mat::from_fn(m, active.len() + usize::from(quotient), |i, j| if j == active.len() { wy[i] } else { bank[(active[j], i)] });
            let fit = lstsq_gelsy(&a, &target, Some(1e-12)).ok()?;
            if fit.rank != a.cols() {
                return None;
            }
            for (i, v) in r.iter_mut().enumerate() {
                *v = target[i] - dot(a.row(i), &fit.x);
            }
            energy = dot(&r, &r);
            let terms = || active.iter().map(|&j| words[j].map(|idx| atoms[idx])).collect::<Vec<_>>();
            if let Some(axis) = pole {
                if energy <= 1e-20 * initial {
                    return self.verify(sum(&terms(), &fit.x) / (Expr::sym(axis) - coefficient(fit.x[active.len()])));
                }
            } else if (0.12..0.8).contains(&(energy / m as f64))
                && max_abs(&r) < 2.
                && let Some(law) = self.bounded(&terms(), fit.x)
            {
                return Some(law);
            }
        }
        None
    }

    fn bounded(&self, terms: &[[Atom; 3]], mut b: Vec<f64>) -> Option<Expr> {
        let a = Mat::from_fn(self.y.len(), terms.len(), |i, j| terms[j].iter().map(|v| v.value(self.x.row(i))).product());
        let inv: Vec<_> = (0..a.cols()).map(|j| 1. / a.col_iter(j).map(|v| v * v).sum::<f64>()).collect();
        for _ in 0..10 {
            let mut max_excess = 0_f64;
            for (row, &y) in a.row_iter().zip(self.y) {
                let v = y - dot(row, &b);
                if v.abs() > 1. {
                    max_excess = max_excess.max(v.abs() - 1.);
                    let step = (v - v.signum()) / row.iter().zip(&inv).map(|(x, w)| x * x * w).sum::<f64>();
                    if !step.is_finite() {
                        return None;
                    }
                    for j in 0..b.len() {
                        b[j] += step * row[j] * inv[j];
                    }
                }
            }
            if max_excess < 1e-8 {
                break;
            }
        }
        let mut z = vec![0.; self.y.len()];
        let mut rounded = vec![0.; b.len()];
        for k in 0..=5 {
            let unit = 10_f64.powi(k);
            let mut changed = false;
            for (v, &t) in rounded.iter_mut().zip(&b) {
                let value = (t * unit).round() / unit;
                changed |= value != *v;
                *v = value;
            }
            if changed
                && z.iter_mut().enumerate().all(|(i, v)| {
                    *v = self.y[i] - dot(a.row(i), &rounded);
                    v.abs() <= 1. + 1e-9
                })
                && let Some(law) = self.phase(&z, &sum(terms, &rounded))
            {
                return Some(law);
            }
        }
        None
    }

    fn phase(&self, z: &[f64], trend: &Expr) -> Option<Expr> {
        let d = self.x.cols();
        let mut rows = Vec::with_capacity(z.len());
        for u in 0..d {
            rows.clear();
            rows.extend((0..z.len()).filter(|&i| self.x[(i, u)] != 0.));
            let take = 3 * d;
            if rows.len() <= take {
                continue;
            }
            let order = |&a: &usize, &b: &usize| self.x[(a, u)].abs().total_cmp(&self.x[(b, u)].abs());
            rows.select_nth_unstable_by(take, order);
            rows[..take].sort_unstable_by(order);
            let section = &mut rows[..take];
            for (f, sign) in [(Fun::Sin, 1.), (Fun::Cos, 1.), (Fun::Cos, -1.)] {
                let q = [0, 1, 2, 3].map(|k| {
                    let i = section[k];
                    let v = (z[i] * sign).clamp(-1., 1.);
                    (if f == Fun::Sin { v.asin() } else { v.acos() }) / self.x[(i, u)]
                });
                for j in 0..d {
                    for a in 0..q.len() {
                        let x0 = self.x[(section[a], j)];
                        for b in a + 1..q.len() {
                            let dx = self.x[(section[b], j)] - x0;
                            for flip in 0..=usize::from(f == Fun::Cos) {
                                let slope = ((if flip == 0 { q[b] } else { -q[b] }) - q[a]) / dx;
                                let shift = q[a] - slope * x0;
                                if z.iter().take(8).enumerate().all(|(i, &v)| {
                                    let phase = self.x[(i, u)] * (shift + slope * self.x[(i, j)]);
                                    let wave = if f == Fun::Sin { phase.sin() } else { sign * phase.cos() };
                                    (wave - v).abs() < 1e-5
                                }) {
                                    let phase = Expr::sym(u) * (coefficient(shift) + coefficient(slope) * Expr::sym(j));
                                    if let Some(law) = self.verify(trend + coefficient(sign) * fun(f, &phase)) {
                                        return Some(law);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(law) = self.ratio(z, trend, u, section) {
                return Some(law);
            }
        }
        None
    }

    fn ratio(&self, z: &[f64], trend: &Expr, u: usize, section: &mut [usize]) -> Option<Expr> {
        let d = self.x.cols();
        let vars: Vec<_> = (0..d).filter(|&j| j != u).collect();
        for joint in [false, true] {
            if joint {
                let distance = |i| (self.x[(i, u)] * z[i]).abs();
                section.sort_unstable_by(|&a, &b| distance(a).total_cmp(&distance(b)));
            }
            let rows = &section[..d + 2];
            let mut a = Mat::zeros(rows.len(), d + 1);
            for (k, &i) in rows.iter().enumerate() {
                let q = z[i].clamp(-1., 1.).asin() / self.x[(i, u)];
                a[(k, 0)] = -1.;
                a[(k, 1)] = q;
                for (l, &j) in vars.iter().enumerate() {
                    a[(k, l + 2)] = q * self.x[(i, j)];
                }
            }
            if !a.is_finite() {
                continue;
            }
            let rhs = Mat::from_fn(rows.len(), d, |k, j| self.x[(rows[k], j)]);
            let fit = lstsq_gelsy_mat(&a, &rhs, Some(1e-11)).ok()?;
            if fit.rank != a.cols() {
                continue;
            }
            for j in 0..d {
                let b = fit.x.col(j);
                if !a.row_iter().enumerate().all(|(k, row)| (dot(row, &b) - rhs[(k, j)]).abs() < 1e-8) {
                    continue;
                }
                let scale = max_abs(&b[2..]);
                if scale == 0. {
                    continue;
                }
                let mut den = coefficient(b[1] / scale);
                for (&v, &axis) in b[2..].iter().zip(&vars) {
                    den = den + coefficient(v / scale) * Expr::sym(axis);
                }
                let num = coefficient(b[0] / scale) + coefficient(1. / scale) * Expr::sym(j);
                if let Some(law) = self.verify(trend + fun(Fun::Sin, &(Expr::sym(u) * num / den))) {
                    return Some(law);
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=9).contains(&x.cols()) || y.len() < 48 || x.rows() != y.len() || !x.is_finite() || !max_abs(y).is_normal() {
        return None;
    }
    let panel = Panel { x, y };
    panel.pursue(false).or_else(|| panel.pursue(true))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(mut state: u64, n: usize, extent: f64) -> Mat {
        Mat::from_fn(n, 7, |_, _| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            extent * ((state >> 11) as f64 / 4503599627370496. - 1.)
        })
    }

    fn transfers(law: fn(&[f64]) -> f64) {
        let x = sample(1, 512, 4.);
        let mut y: Vec<_> = x.row_iter().map(law).collect();
        let expr = propose(&x, &y).unwrap();
        let other = sample(41, 128, 5.5);
        let p = predict(&expr, &Columns::new(&other)).unwrap();
        for (v, t) in p.iter().zip(other.row_iter().map(law)) {
            assert!((v - t).abs() <= 1e-10 * t.abs() + 1e-12);
        }
        *y.last_mut().unwrap() *= -1.;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn independent_pole_and_tangent_modulator() {
        transfers(|x| (2.7 * x[5] - 1.32 * x[4].cos() + 0.125 * x[3] * x[1] * x[6].tan()) / (x[2] + 1.723));
    }

    #[test]
    fn shared_coordinate_in_phase_numerator_and_pole() {
        transfers(|x| 1.5 * x[3] - 1.275 + (x[6] * (0.441 - 2.5 * x[1]) / (x[2] + 0.75 * x[1] - x[0] + 0.875)).sin());
    }

    #[test]
    fn cosine_above_sparse_cubic_background() {
        transfers(|x| -0.625 * x[6] * x[1] * x[5] + 2.337 * x[6] * x[5] + 1.5 * x[0] + (x[4] * (-1.33 * x[2] + 3.625)).cos());
    }
}
