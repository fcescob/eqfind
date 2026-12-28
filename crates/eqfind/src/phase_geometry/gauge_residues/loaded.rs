use super::super::dual_norm;
use super::super::trial::{Effort, Normal, Stop, rehearsed};
use super::{Columns, Expr, Mat, Term, axis, dot, fvu, horner, max_abs, monomial, norm, powers, replay, solve};
use eqfind_core::linalg::{lstsq_gelsy, qr, qr_r, std};

fn exclude(d: usize, degree: usize, j: usize) -> Vec<Term> {
    let mut terms = powers(d, degree);
    terms.retain(|t| t & (15 * axis(j)) == 0);
    terms
}

fn bank(x: &Mat, terms: &[Term]) -> Mat {
    Mat::from_fn(x.rows(), terms.len(), |i, j| monomial(terms[j], x.row(i)))
}

struct Carrier<'a> {
    x: &'a Mat,
    y: &'a [f64],
    axis: usize,
    freq: f64,
    phase: f64,
    size: f64,
}

impl<'a> Carrier<'a> {
    fn screen(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let (n, d) = x.shape();
        if !(3..=9).contains(&d) || n < 156 || max_abs(x.as_slice()) > 24. || !crate::ordinary_unit(y) {
            return None;
        }
        let size = std(y) * (n as f64).sqrt();
        let mut r = y.to_vec();
        let q = qr(&bank(x, &powers(d, 2))).0;
        let prediction = q.matvec(&q.tmatvec(y));
        for (t, p) in r.iter_mut().zip(prediction) {
            *t -= p;
        }
        let energy = dot(&r, &r);
        if energy <= 1e-16 * size * size || max_abs(&r).powi(2) > 0.21 * energy {
            return None;
        }
        let mut top = 0.;
        let mut next = 0.;
        let mut leader = None;
        let mut grid = Mat::zeros(84, n);
        for j in 0..d {
            let coord = x.col(j);
            let step = 0.5 / std(&coord);
            if !step.is_normal() {
                continue;
            }
            let terms = exclude(d, 2, j);
            let q = qr(&bank(x, &terms)).0;
            for i in 0..n {
                let (s, c) = (coord[i] * step).sin_cos();
                let (mut a, mut b) = (s * r[i], c * r[i]);
                for k in 0..grid.rows() / 2 {
                    (a, b) = (a * c + b * s, b * c - a * s);
                    grid[(2 * k, i)] = a;
                    grid[(2 * k + 1, i)] = b;
                }
            }
            let p = grid.matmul(&q);
            let (mut value, mut at) = (0., 0);
            for k in 0..p.rows() / 2 {
                let a = p.row(2 * k);
                let b = p.row(2 * k + 1);
                let score = dot(a, a) + dot(b, b);
                if score > value {
                    at = k;
                    value = score;
                }
            }
            if value > top {
                next = top;
                top = value;
                leader = Some((j, at, step));
            } else if value > next {
                next = value;
            }
        }
        let (j, k, step) = leader?;
        if k < 3 || top < 0.24 * energy || top < 1.38 * next {
            return None;
        }
        let mut wave = Self { x, y, axis: j, freq: (k + 2) as f64 * step, phase: 0., size };
        wave.orient()?;
        Some(wave)
    }

    fn orient(&mut self) -> Option<()> {
        let u = self.x.col(self.axis);
        let a = bank(self.x, &exclude(self.x.cols(), 2, self.axis));
        let (n, m) = a.shape();
        let width = 3 * m;
        if 2 * width > n {
            return None;
        }
        let mut design = Mat::zeros(n, width);
        let mut jac = Mat::zeros(n, width + 1);
        let mut err = vec![0.; n];
        for step in 0..7 {
            for (i, p) in a.row_iter().enumerate() {
                let (s, c) = (self.freq * u[i]).sin_cos();
                let row = design.row_mut(i);
                row[..m].copy_from_slice(p);
                for j in 0..m {
                    row[m + j] = p[j] * s;
                    row[2 * m + j] = p[j] * c;
                }
            }
            let fit = lstsq_gelsy(&design, self.y, Some(1e-11)).ok()?;
            if fit.rank != width {
                return None;
            }
            let (s, c) = fit.x[m..].split_at(m);
            for (i, row) in design.row_iter().enumerate() {
                err[i] = self.y[i] - dot(row, &fit.x);
                let g = jac.row_mut(i);
                g[..width].copy_from_slice(row);
                g[width] = u[i] * (dot(&row[2 * m..], s) - dot(&row[m..2 * m], c));
            }
            let error = norm(&err) / self.size;
            if step >= 1 && error > 0.38 {
                return None;
            }
            let update = solve(&mut jac, &err)?[width];
            self.freq += update;
            if step == 6 || update.abs() <= 1e-8 * self.freq.abs() {
                let (aa, bb, ab) = (dot(s, s), dot(c, c), dot(s, c));
                let gap = (bb - aa).hypot(2. * ab);
                if gap < 0.80 * (aa + bb) || !gap.is_normal() {
                    return None;
                }
                self.phase = 0.5 * (-2. * ab).atan2(bb - aa);
                return Some(());
            }
        }
        None
    }

    fn project(&self, degree: usize, amplitude: usize, pole: bool, tolerance: f64) -> Option<(f64, Expr)> {
        let (n, d) = self.x.shape();
        let p = exclude(d, degree, self.axis);
        let a = exclude(d, amplitude, self.axis);
        let den = if pole { exclude(d, 1, self.axis)[1..].to_vec() } else { Vec::new() };
        let (m, k) = (p.len(), a.len());
        let width = m + k + den.len();
        if 2 * (width + 2) > n {
            return None;
        }
        let terms = [&p[..], &a, &den].concat();
        let mut design = bank(self.x, &terms);
        let mut jac = Mat::zeros(n, width + 2);
        let mut err = vec![0.; n];
        let mut normal = vec![1.; n];
        let (mut w, mut phase) = (self.freq, self.phase);
        let mut beta = vec![0.; width];
        for step in 0..10 {
            for (i, t) in self.x.row_iter().enumerate() {
                let g = design.row_mut(i);
                let c = (w * t[self.axis] + phase).cos();
                for j in 0..k {
                    g[m + j] = c * g[j];
                }
                for (v, &index) in g[m + k..].iter_mut().zip(&den) {
                    *v = -self.y[i] * monomial(index, t);
                }
                let row = jac.row_mut(i);
                for (b, &v) in row.iter_mut().zip(g.iter()) {
                    *b = v / normal[i];
                }
                err[i] = (self.y[i] - dot(g, &beta)) / normal[i];
                let slope = -(w * t[self.axis] + phase).sin() * dot(&g[..k], &beta[m..m + k]) / normal[i];
                row[width] = slope;
                row[width + 1] = slope * t[self.axis];
            }
            if step == 0 {
                beta = lstsq_gelsy(&design, self.y, Some(1e-11)).ok()?.x;
                continue;
            }
            let error = norm(&err) / self.size;
            if step == 3 && error > 0.01 {
                return None;
            }
            let stepvec = solve(&mut jac, &err)?;
            if error < 1e-13 || step == 9 || norm(&stepvec[width..]) < 1e-13 && step > 4 {
                if error > tolerance {
                    return None;
                }
                let r = qr_r(&jac);
                let mut work = vec![0.; width + 2];
                let floor = 1e-14 * self.size;
                let lengths = design.col_norms();
                let keep: Vec<_> = (0..width).filter(|&j| beta[j].abs() * lengths[j] > floor * dual_norm(&r, j, &mut work)).collect();
                if keep.len() < width && !keep.is_empty() {
                    let fit = lstsq_gelsy(&design.select_cols(&keep), self.y, Some(1e-12)).ok()?;
                    beta.fill(0.);
                    for (j, b) in keep.into_iter().zip(fit.x) {
                        beta[j] = b;
                    }
                }
                let vars = Expr::inputs(d);
                let poly = |ids: &[Term], co: &[f64]| {
                    let mut entries: Vec<_> = ids.iter().copied().zip(co.iter().copied()).filter(|(_, c)| *c != 0.).collect();
                    entries.sort_unstable_by_key(|t| t.0);
                    horner(&entries, &vars)
                };
                let angle = Expr::float(w) * &vars[self.axis] + Expr::float(phase);
                let law = (poly(&p, &beta[..m]) + poly(&a, &beta[m..m + k]) * angle.cos()) / (Expr::one() + poly(&den, &beta[m + k..]));
                let loss = fvu(&replay(&law, &Columns::new(self.x))?, self.y)?;
                return (loss <= tolerance * tolerance).then_some((loss, law));
            }
            for (v, s) in beta.iter_mut().zip(&stepvec) {
                *v += s;
            }
            phase += stepvec[width];
            w += stepvec[width + 1];
            if pole {
                for (i, t) in self.x.row_iter().enumerate() {
                    let q = 1. + den.iter().zip(&beta[m + k..]).map(|(&term, c)| c * monomial(term, t)).sum::<f64>();
                    if q.abs() < 0.01 {
                        return None;
                    }
                    normal[i] = q.abs();
                }
            }
        }
        None
    }
}

fn transverse(x: &Mat, y: &[f64], pole: usize, initial: f64, clock: usize) -> Option<Expr> {
    rehearsed(|effort| divide(x, y, pole, initial, clock, effort))
}

fn divide(x: &Mat, y: &[f64], pole: usize, initial: f64, clock: usize, effort: Effort) -> Result<Expr, Stop> {
    let columns: Vec<_> = (0..x.cols()).filter(|&j| j != clock && j != pole).collect();
    let terms = exclude(x.cols(), 2, clock).into_iter().filter(|t| t & (15 * axis(pole)) == 0).collect::<Vec<_>>();
    let n = y.len();
    let m = terms.len();
    let width = 1 + 3 * m;
    let base = bank(x, &terms);
    let mut design = Mat::zeros(n, width);
    let mut jac = Mat::zeros(n, width + 2 + columns.len());
    let mut residual = vec![0.; n];
    let mut den = vec![0.; columns.len()];
    let size = std(y) * (n as f64).sqrt();
    let mut t = initial;
    let mut w = 1. / std(&x.col(clock));
    for step in 0..14 {
        for (i, u) in x.row_iter().enumerate() {
            let d = 1. + columns.iter().zip(&den).map(|(&j, c)| u[j] * c).sum::<f64>();
            if d.abs() < 1e-5 || u[pole] == t {
                return Err(Stop::Reject);
            }
            let (s, c) = (w * u[clock]).sin_cos();
            let row = design.row_mut(i);
            row[0] = 1. / (u[pole] - t);
            for j in 0..m {
                let z = base[(i, j)] / d;
                row[1 + j] = z;
                row[1 + m + j] = z * s;
                row[1 + 2 * m + j] = z * c;
            }
            for (p, &j) in jac.row_mut(i)[width + 2..].iter_mut().zip(&columns) {
                *p = -u[j] / d;
            }
        }
        let b = if effort == Effort::Trial {
            Normal::new(&design)?.fit(&design, y)
        } else {
            let fit = lstsq_gelsy(&design, y, Some(1e-12)).map_err(|_| Stop::Reject)?;
            if fit.rank != width {
                return Err(Stop::Reject);
            }
            fit.x
        };
        for (i, row) in design.row_iter().enumerate() {
            let g = jac.row_mut(i);
            g[..width].copy_from_slice(row);
            let regular = dot(&row[1..], &b[1..]);
            residual[i] = y[i] - b[0] * row[0] - regular;
            g[width] = b[0] * row[0] * row[0];
            g[width + 1] = x[(i, clock)] * (dot(&row[1 + 2 * m..], &b[1 + m..1 + 2 * m]) - dot(&row[1 + m..1 + 2 * m], &b[1 + 2 * m..]));
            for p in &mut g[width + 2..] {
                *p *= regular;
            }
        }
        let error = norm(&residual) / size;
        if effort == Effort::Trial && error < 1e-6 {
            return Err(Stop::Unsure);
        }
        if error < 1e-13 {
            let vars = Expr::inputs(x.cols());
            let poly = |co: &[f64]| {
                let mut entries: Vec<_> = terms.iter().copied().zip(co.iter().copied()).collect();
                entries.sort_unstable_by_key(|t| t.0);
                horner(&entries, &vars)
            };
            let angle = Expr::float(w) * &vars[clock];
            let numerator = poly(&b[1..1 + m]) + poly(&b[1 + m..1 + 2 * m]) * angle.sin() + poly(&b[1 + 2 * m..]) * angle.cos();
            let divisor = Expr::one() + Expr::sum(columns.iter().zip(&den).map(|(&j, c)| Expr::float(*c) * &vars[j]));
            let law = Expr::float(b[0]) / (&vars[pole] - Expr::float(t)) + numerator / divisor;
            let exact = replay(&law, &Columns::new(x)).and_then(|v| fvu(&v, y)).is_some_and(|e| e < 1e-22);
            return if exact { Ok(law) } else { Err(Stop::Reject) };
        }
        if step >= 4 && effort.above(error, 0.02)? {
            return Err(Stop::Reject);
        }
        let delta = effort.solve(&mut jac, &residual)?;
        t += delta[width];
        w += delta[width + 1];
        for (p, c) in den.iter_mut().zip(&delta[width + 2..]) {
            *p += c;
        }
        if norm(&delta[width..]) < 1e-13 {
            break;
        }
    }
    Err(Stop::Reject)
}

pub(in crate::phase_geometry) fn separated(x: &Mat, y: &[f64], pole: usize, t: f64) -> Option<Expr> {
    if !(3..=6).contains(&x.cols()) || max_abs(x.as_slice()) > 20. {
        return None;
    }
    (0..x.cols()).filter(|&j| j != pole).find_map(|j| transverse(x, y, pole, t, j))
}

pub(in crate::phase_geometry) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let carrier = Carrier::screen(x, y)?;
    for (p, a, pole) in [(2, 2, false), (3, 2, true), (4, 4, false)] {
        if let Some((_, law)) = carrier.project(p, a, pole, 1e-11) {
            return Some(law);
        }
    }
    None
}

pub(in crate::phase_geometry) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    let carrier = Carrier::screen(x, y)?;
    carrier.project(2, 2, false, 1e-4).or_else(|| carrier.project(3, 2, true, 1e-4)).map(|(_, e)| e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn zero_marginal_quartic_wave_under_a_separate_drift() {
        let mut rng = Generator::new(736082);
        let law = |r: &[f64]| r[1] * r[2] * (1. + 0.08 * r[3] * r[4]) * (8.17 * r[0] + 0.83).cos() + 0.12 * r[4] - 0.073 * r[1] * r[1] * r[3];
        let x = Mat::from_vec(380, 5, rng.uniform_vec(-1.7, 1.7, 380 * 5));
        let mut y: Vec<_> = x.row_iter().map(law).collect();
        let wave = propose(&x, &y).unwrap();
        let test = Mat::from_vec(175, 5, rng.uniform_vec(-3.2, 3.2, 175 * 5));
        let expected: Vec<_> = test.row_iter().map(law).collect();
        assert!(fvu(&Columns::new(&test).eval(&wave), &expected).unwrap() < 1e-22, "{wave}");
        y[257] *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}
