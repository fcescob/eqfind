use super::screen::directions;
use super::{Join, State, rational};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, lstsq, median, norm};
use eqfind_core::{Expr, Mat, Num};

struct Letters {
    values: Vec<Vec<f64>>,
    terms: Vec<Expr>,
}
impl Letters {
    fn new(join: &Join, rows: &[usize]) -> Self {
        let d = join.cols.dimension();
        let mut terms = vec![Expr::one()];
        let axes = Expr::inputs(d);
        terms.extend(axes.iter().cloned());
        for (i, u) in axes.iter().enumerate() {
            for v in &axes[..=i] {
                terms.push(u * v);
            }
        }
        for u in &axes {
            terms.extend([u.sin(), u.cos(), (2i64 * u).sin(), (2i64 * u).cos()]);
        }
        let values = terms
            .iter()
            .map(|e| {
                let v = join.cols.eval(e);
                rows.iter().map(|&i| v[i]).collect()
            })
            .collect();
        Self { values, terms }
    }
    fn push(&mut self, values: Vec<f64>, term: Expr) {
        let length = norm(&values);
        if (1e-40..1e40).contains(&length) {
            self.terms.push(term);
            self.values.push(values);
        }
    }
    fn pursue(&self, y: &[f64], finish: &mut impl FnMut(&[(usize, f64)]) -> Option<Expr>) -> Option<Expr> {
        let size = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if !(1e-30..1e40).contains(&size) {
            return None;
        }
        let mut mags: Vec<_> = y.iter().map(|t| t.abs()).collect();
        let quarter = y.len() / 4;
        let pivot = mags.select_nth_unstable_by(quarter, f64::total_cmp).1.max(1e-8 * size);
        let w: Vec<_> = y.iter().map(|v| (pivot / pivot.max(v.abs())).powf(1.5)).collect();
        let target: Vec<_> = y.iter().zip(&w).map(|(a, b)| a * b).collect();
        let total = norm(&target);
        let lengths: Vec<f64> = self.values.iter().map(|v| v.iter().zip(&w).map(|(a, b)| (a * b).powi(2)).sum()).collect();
        let mut energy = lengths.clone();
        let mut ids = Vec::new();
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let mut r = target.clone();
        let mut z = vec![0.; y.len()];
        for _ in 0..8 {
            for i in 0..y.len() {
                z[i] = r[i] * w[i];
            }
            let mut best = None;
            let mut high = 0.08 * dot(&r, &r);
            for (id, v) in self.values.iter().enumerate() {
                if energy[id] <= 1e-12 * lengths[id] || ids.contains(&id) {
                    continue;
                }
                let a = dot(v, &z);
                if a * a > high * energy[id] {
                    best = Some(id);
                    high = a * a / energy[id];
                }
            }
            let id = best?;
            ids.push(id);
            let mut q: Vec<_> = self.values[id].iter().zip(&w).map(|(a, b)| a * b).collect();
            for b in &basis {
                axpy(-dot(b, &q), b, &mut q);
            }
            let magnitude = norm(&q);
            if !(magnitude > 1e-9 * lengths[id].sqrt()) {
                return None;
            }
            for v in &mut q {
                *v /= magnitude;
            }
            axpy(-dot(&r, &q), &q, &mut r);
            if norm(&r) < 1e-6 * total {
                let a = Mat::from_fn(y.len(), ids.len(), |i, j| w[i] * self.values[ids[j]][i] / lengths[ids[j]].sqrt());
                let fit = lstsq(&a, &target, Some(1e-11)).ok()?;
                if fit.rank < ids.len() {
                    return None;
                }
                let coeff = ids.iter().zip(fit.x).filter_map(|(&k, c)| (c.abs() > 1e-9 * total).then_some((k, c / lengths[k].sqrt()))).collect::<Vec<_>>();
                return finish(&coeff);
            }
            for i in 0..y.len() {
                z[i] = q[i] * w[i];
            }
            for (a, v) in energy.iter_mut().zip(&self.values) {
                *a -= dot(v, &z).powi(2);
            }
            basis.push(q);
        }
        None
    }
}

fn restore(join: &Join, state: &State, bank: &Letters, m: &Expr, coeff: &[(usize, f64)]) -> Option<Expr> {
    let simple = |v: f64| limit_denominator(v, 512).map(|r| Expr::num(Num::Rat(r)));
    for scale in std::iter::once(1.).chain(coeff.iter().map(|t| t.1)) {
        let Some(gain) = simple(1. / scale) else { continue };
        let Some(terms) = coeff.iter().map(|&(i, c)| Some(simple(c / scale)? * &bank.terms[i])).collect::<Option<Vec<_>>>() else { continue };
        let den = Expr::sum(terms);
        if den.is_zero() {
            continue;
        }
        let expr = state.restore(&join.pool, gain * m / den);
        if join.accepts(&expr) {
            return Some(expr);
        }
    }
    let den = Expr::sum(coeff.iter().map(|&(i, c)| rational(c) * &bank.terms[i]));
    if den.is_zero() {
        return None;
    }
    let expr = state.restore(&join.pool, m / den);
    join.accepts(&expr).then_some(expr)
}

impl Join<'_> {
    pub(super) fn factor(&self, state: &State) -> Option<Expr> {
        let d = self.cols.dimension();
        let r = &state.target;
        let rows: Vec<_> = (0..r.len()).filter(|&i| r[i].abs() > 1e-10 * state.original_scale(&self.pool, self.y, i).max(1.)).collect();
        if rows.len() < 48 {
            return None;
        }
        let n = rows.len();
        let axes = Expr::inputs(d);
        let mut bank = Letters::new(self, &rows);
        let coord = |i: usize, j: usize| self.cols.col(j)[rows[i]];
        let recip: Vec<_> = rows.iter().map(|&i| 1. / r[i]).collect();
        if n < r.len() - 4 {
            let polynomial = (d + 1) * (d + 2) / 2;
            bank.terms.truncate(polynomial);
            bank.values.truncate(polynomial);
            let log: Vec<_> = recip.iter().map(|v| v.abs().ln()).collect();
            let max = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let tail: Vec<_> = (0..n).filter(|&i| log[i] > max - 10.).collect();
            if tail.len() >= 6 {
                for j in 0..d {
                    let a = Mat::from_fn(tail.len(), 2, |i, k| if k == 0 { 1. } else { coord(tail[i], j) });
                    let b = tail.iter().map(|&i| log[i]).collect::<Vec<_>>();
                    let fit = lstsq(&a, &b, Some(1e-11)).ok()?;
                    if fit.residual_ss.is_some_and(|s| s > 3. * tail.len() as f64) {
                        continue;
                    }
                    for rate in [fit.x[1].floor(), fit.x[1].ceil()] {
                        if rate == 0. || rate.abs() > 15. {
                            continue;
                        }
                        let e = (rational(rate) * &axes[j]).exp();
                        let values = (0..n).map(|i| (rate * coord(i, j)).exp()).collect::<Vec<_>>();
                        for (k, axis) in axes.iter().enumerate() {
                            bank.push((0..n).map(|i| values[i] * coord(i, k)).collect(), axis * &e);
                        }
                    }
                }
            }
            for j in 0..d {
                if self.cols.col(j).iter().all(|v| *v > 0.) {
                    for k in 0..d {
                        bank.push((0..n).map(|i| coord(i, k) / coord(i, j).sqrt()).collect(), &axes[k] / axes[j].sqrt());
                    }
                }
            }
            if bank.terms.len() + 6 <= n {
                let weights: Vec<_> = rows.iter().map(|&i| r[i].abs().min(1.).powf(1.5)).collect();
                let mut a = Mat::from_fn(n, bank.terms.len(), |i, j| weights[i] * bank.values[j][i]);
                let scales = a.col_norms();
                for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
                    for (v, s) in row.iter_mut().zip(&scales) {
                        *v /= s;
                    }
                }
                if a.is_finite() {
                    for (j, m) in bank.terms.iter().take(d + 1).enumerate() {
                        let rhs: Vec<_> = (0..n).map(|i| weights[i] * recip[i] * bank.values[j][i]).collect();
                        let Ok(fit) = lstsq(&a, &rhs, Some(1e-12)) else { continue };
                        let threshold = norm(&rhs) * 1e-7;
                        let support: Vec<_> = fit.x.iter().enumerate().filter_map(|(id, c)| (c.abs() > threshold).then_some(id)).collect();
                        if !(1..=9).contains(&support.len()) {
                            continue;
                        }
                        let Ok(small) = lstsq(&a.select_cols(&support), &rhs, Some(1e-12)) else { continue };
                        let coeff: Vec<_> = support.into_iter().zip(small.x).map(|(id, c)| (id, c / scales[id])).collect();
                        if let Some(law) = restore(self, state, &bank, m, &coeff) {
                            return Some(law);
                        }
                    }
                }
            }
            for (j, m) in bank.terms.iter().take(d + 1).enumerate() {
                let y: Vec<_> = bank.values[j].iter().zip(&recip).map(|(b, a)| a * b).collect();
                if let Some(e) = bank.pursue(&y, &mut |c| restore(self, state, &bank, m, c)) {
                    return Some(e);
                }
            }
            return None;
        }
        let p = bank.terms.len();
        if p + 6 >= n {
            return None;
        }
        let a = Mat::from_fn(n, p, |i, j| bank.values[j][i]);
        let projection = directions(&a, (n - 6..n).rev());
        let mut z = vec![0.; n];
        let check = |m: &dyn Fn() -> Expr, z: &[f64]| {
            let size = norm(z);
            if !(size > 0. && size.is_finite()) || projection.row_iter().any(|u| dot(u, z).abs() > 1e-6 * size) {
                return None;
            }
            bank.pursue(z, &mut |c| restore(self, state, &bank, &m(), c))
        };
        let logs = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { coord(i, j).abs().ln() });
        if !logs.is_finite() {
            return None;
        }
        let slope = lstsq(&logs, &recip.iter().map(|v| -v.abs().ln()).collect::<Vec<_>>(), Some(1e-10)).ok()?.x;
        let mut powers = [0i32; 8];
        for j in 0..d {
            let step = if self.cols.col(j).iter().all(|v| *v > 0.) { 1 } else { 2 };
            if slope[j].abs() > 9. {
                return None;
            }
            powers[j] = (slope[j] * 2. / step as f64).round() as i32 * step;
        }
        if powers.iter().filter(|v| **v != 0).count() >= 2 {
            let mut base = recip.clone();
            for (j, &p) in powers[..d].iter().enumerate() {
                for (i, b) in base.iter_mut().enumerate() {
                    let u = coord(i, j);
                    *b *= if p % 2 == 0 { u.powi(p / 2) } else { u.sqrt().powi(p) };
                }
            }
            for j in 0..=d {
                for k in j..=d {
                    for s in [-1, 1] {
                        for t in [-1, 1] {
                            if (j == d && s < 0) || (k == d && t < 0) {
                                continue;
                            }
                            let factor = |i, l, sign| {
                                if l == d {
                                    1.
                                } else if sign > 0 {
                                    coord(i, l)
                                } else {
                                    coord(i, l).recip()
                                }
                            };
                            for i in 0..n {
                                z[i] = base[i] * factor(i, j, s) * factor(i, k, t);
                            }
                            if let Some(law) = check(
                                &|| {
                                    Expr::product((0..d).map(|i| {
                                        let exponent = powers[i] + if i == j { 2 * s } else { 0 } + if i == k { 2 * t } else { 0 };
                                        axes[i].powr(exponent.into(), 2)
                                    }))
                                },
                                &z,
                            ) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        for j in 0..d {
            if self.cols.col(j).iter().any(|a| *a <= 0.) {
                continue;
            }
            for k in 0..d {
                for cosine in [false, true] {
                    let mut divided = Vec::with_capacity(n);
                    for (i, &v) in recip.iter().enumerate() {
                        let t = coord(i, k) + coord(i, j).ln();
                        divided.push(v / if cosine { t.cos() } else { t.sin() });
                    }
                    for l in 0..d {
                        for h in 0..d {
                            for i in 0..n {
                                z[i] = divided[i] * coord(i, l) / coord(i, h);
                            }
                            if let Some(e) = check(
                                &|| {
                                    let t = &axes[k] + axes[j].log();
                                    let wave = if cosine { t.cos() } else { t.sin() };
                                    &axes[l] / (&axes[h] * wave)
                                },
                                &z,
                            ) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}
