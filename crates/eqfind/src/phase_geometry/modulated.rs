use super::trial::{Normal, Stop, above};
use super::{Columns, Expr, Mat, dot, dual_norm, fvu, max_abs, norm, predict, solve};
use eqfind_core::linalg::{lstsq_gelsy, qr_r, std};

struct Clock {
    axis: usize,
    expr: Expr,
    values: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Seed {
    score: f64,
    axes: [usize; 2],
    rate: [f64; 2],
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    clocks: Vec<Clock>,
    drift: Mat,
    scale: f64,
}

impl<'a> Data<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let n = y.len();
        let d = x.cols();
        if !(144..=1024).contains(&n) || !(2..=6).contains(&d) || max_abs(x.as_slice()) > 64. || !(1e-30..1e30).contains(&max_abs(y)) {
            return None;
        }
        let scale = std(y) * (n as f64).sqrt();
        if !scale.is_normal() {
            return None;
        }
        let mut drift = Mat::filled(n, (d + 1) * (d + 2) / 2, 1.);
        for (i, t) in x.row_iter().enumerate() {
            let row = drift.row_mut(i);
            row[1..=d].copy_from_slice(t);
            let mut j = d + 1;
            for k in 0..d {
                for h in 0..=k {
                    row[j] = t[k] * t[h];
                    j += 1;
                }
            }
        }
        let cols = Columns::new(x);
        let mut clocks = Vec::new();
        for (axis, z) in Expr::inputs(d).into_iter().enumerate() {
            for expr in [z.clone(), z.sin(), z.cos(), z.powi(2)] {
                let values = cols.eval(&expr);
                if std(&values) > 1e-5 {
                    clocks.push(Clock { axis, expr, values });
                }
            }
        }
        Some(Self { x, y, clocks, drift, scale })
    }

    fn nominate(&self) -> Option<Vec<Seed>> {
        let n = self.y.len().min(192);
        let target = &self.y[..n];
        let basis = self.drift.slice_rows(0, n);
        let fit = lstsq_gelsy(&basis, target, Some(1e-11)).ok()?;
        let r: Vec<_> = basis.row_iter().zip(target).map(|(row, v)| v - dot(row, &fit.x)).collect();
        let size = norm(&r);
        if size < 1e-10 * self.scale || max_abs(&r) > 0.42 * size {
            return None;
        }
        let mut modes = Vec::new();
        for (j, h) in self.clocks.iter().enumerate() {
            let width = std(&h.values[..n]);
            if width < 1e-5 {
                continue;
            }
            let rates: &[f64] = if h.expr == Expr::sym(h.axis) { &[0.65, 1.4, 2.4, 4., 6., 8.5, 11.] } else { &[0.55, 1.25, 2.4] };
            modes.extend(rates.iter().map(|w| (j, w / width)));
        }
        if modes.len() < 2 {
            return None;
        }
        let mut bank = Mat::zeros(2 * modes.len(), n);
        for (k, &(j, w)) in modes.iter().enumerate() {
            for (i, &v) in self.clocks[j].values[..n].iter().enumerate() {
                let (s, c) = (w * v).sin_cos();
                bank[(2 * k, i)] = c;
                bank[(2 * k + 1, i)] = s;
            }
        }
        let mut left = Mat::zeros(bank.rows(), n);
        let right = bank.t();
        let mut weighted = vec![0.; n];
        let mut seeds = vec![None::<Seed>; self.clocks.len().pow(2)];
        for load in 0..=self.x.cols() {
            let mut weight = 0.;
            for (i, h) in weighted.iter_mut().enumerate() {
                let v = basis[(i, load)];
                *h = v * r[i];
                weight += v * v;
            }
            if weight == 0. {
                continue;
            }
            for (dst, src) in left.as_mut_slice().chunks_exact_mut(n).zip(bank.row_iter()) {
                for ((t, u), w) in dst.iter_mut().zip(src).zip(&weighted) {
                    *t = u * w;
                }
            }
            let cross = left.matmul(&right);
            for (i, &(p, a)) in modes.iter().enumerate() {
                let co = cross.row(2 * i);
                let si = cross.row(2 * i + 1);
                for (j, &(q, b)) in modes[..i].iter().enumerate() {
                    if self.clocks[p].axis == self.clocks[q].axis {
                        continue;
                    }
                    let slot = &mut seeds[p * self.clocks.len() + q];
                    for sign in [1., -1.] {
                        let score = ((co[2 * j] - sign * si[2 * j + 1]).powi(2) + (si[2 * j] + sign * co[2 * j + 1]).powi(2)) / weight;
                        if score > 0.08 * size * size && slot.is_none_or(|s| score > s.score) {
                            *slot = Some(Seed { score, axes: [p, q], rate: [a, sign * b] });
                        }
                    }
                }
            }
        }
        let mut seeds: Vec<_> = seeds.into_iter().flatten().collect();
        seeds.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        seeds.truncate(5);
        Some(seeds)
    }

    fn design(&self, clocks: [&Clock; 2], rate: [f64; 2], design: &mut Mat) {
        let m = self.drift.cols();
        let k = 1 + self.x.cols();
        for (i, row) in design.as_mut_slice().chunks_exact_mut(m + 2 * k).enumerate() {
            let (s, c) = (rate[0] * clocks[0].values[i] + rate[1] * clocks[1].values[i]).sin_cos();
            row[..m].copy_from_slice(self.drift.row(i));
            for j in 0..k {
                row[m + j] = c * row[j];
                row[m + k + j] = s * row[j];
            }
        }
    }

    fn rehearse(&self, seed: Seed) -> Result<(), Stop> {
        let clocks = seed.axes.map(|j| &self.clocks[j]);
        let mut rate = seed.rate;
        let n = self.y.len();
        let m = self.drift.cols();
        let k = 1 + self.x.cols();
        let mut design = Mat::zeros(n, m + 2 * k);
        let mut slopes = Mat::zeros(2, n);
        let mut last = f64::INFINITY;
        for iter in 0..18 {
            self.design(clocks, rate, &mut design);
            let normal = Normal::new(&design)?;
            let coef = normal.fit(&design, self.y);
            let mut err = design.matvec(&coef);
            for (e, y) in err.iter_mut().zip(self.y) {
                *e = y - *e;
            }
            let error = norm(&err);
            if (iter == 3 && above(error, 0.4 * self.scale)?) || (iter == 9 && above(error, 0.12 * self.scale)?) {
                return Err(Stop::Reject);
            }
            if error < 1e-6 * self.scale {
                return Err(Stop::Unsure);
            }
            for (i, row) in design.row_iter().enumerate() {
                let partial = dot(&coef[m + k..], &row[m..m + k]) - dot(&coef[m..m + k], &row[m + k..]);
                for (h, clock) in clocks.iter().enumerate() {
                    slopes[(h, i)] = clock.values[i] * partial;
                }
            }
            let mut left = [0, 1].map(|h| design.tmatvec(slopes.row(h)));
            for v in &mut left {
                normal.reduce(v);
            }
            let square = Mat::from_fn(2, 2, |i, j| dot(slopes.row(i), slopes.row(j)) - dot(&left[i], &left[j]));
            if (0..2).any(|h| !(square[(h, h)] > 1e-8 * dot(slopes.row(h), slopes.row(h)))) {
                return Err(Stop::Unsure);
            }
            let step = Normal::from_gram(square)?.solve(slopes.matvec(&err));
            if iter > 3 && norm(&step) < 1e-5 * norm(&rate).max(1.) && (last - error).abs() < 1e-5 * error {
                return Err(Stop::Reject);
            }
            last = error;
            rate[0] += step[0];
            rate[1] += step[1];
        }
        Err(if last > 0.01 * self.scale { Stop::Reject } else { Stop::Unsure })
    }

    fn refine(&self, seed: Seed, best: f64) -> Option<(f64, Expr)> {
        let [a, b] = seed.axes.map(|j| &self.clocks[j]);
        let mut rate = seed.rate;
        let n = self.y.len();
        let m = self.drift.cols();
        let k = 1 + self.x.cols();
        let width = m + 2 * k;
        let mut design = Mat::zeros(n, width);
        let mut err = vec![0.; n];
        let mut partial = vec![0.; n];
        let mut active: Vec<_> = (0..width).collect();
        let mut scales = vec![0.; width + 2];
        let mut sparse = false;
        let mut jac = Mat::zeros(n, width + 2);
        for iter in 0..18 {
            self.design([a, b], rate, &mut design);
            let reduced;
            let phi = if sparse {
                reduced = design.select_cols(&active);
                &reduced
            } else {
                &design
            };
            let result = lstsq_gelsy(phi, self.y, Some(1e-10)).ok()?;
            if result.rank != active.len() {
                return None;
            }
            let mut coef = vec![0.; width];
            for (&j, &c) in active.iter().zip(&result.x) {
                coef[j] = c;
            }
            for (i, row) in design.row_iter().enumerate() {
                err[i] = self.y[i] - dot(row, &coef);
                partial[i] = dot(&coef[m + k..], &row[m..m + k]) - dot(&coef[m..m + k], &row[m + k..]);
                let z = jac.row_mut(i);
                let (terms, direction) = z.split_at_mut(active.len());
                terms.copy_from_slice(phi.row(i));
                direction.copy_from_slice(&[a.values[i] * partial[i], b.values[i] * partial[i]]);
            }
            let error = norm(&err);
            if iter == 3 && error > 0.4 * self.scale {
                return None;
            }
            let step = solve(&mut jac, &err)?;
            let w = &step[active.len()..];
            let close = norm(w) < 1e-9 * norm(&rate).max(1.);
            if !sparse && (iter == 9 || close) {
                if error > 0.12 * self.scale {
                    return None;
                }
                let r = qr_r(&jac);
                let lengths = design.col_norms();
                let floor = (error * (2. * (width as f64).ln() / (n - width - 2) as f64).sqrt()).max(1e-13 * self.scale);
                active.retain(|&j| coef[j].abs() * lengths[j] > floor * dual_norm(&r, j, &mut scales));
                if !active.iter().any(|&j| j >= m) {
                    return None;
                }
                jac = Mat::zeros(n, active.len() + 2);
                sparse = true;
            } else if sparse && (close || iter == 17) {
                if error >= best {
                    return None;
                }
                let angle = Expr::float(rate[0]) * &a.expr + Expr::float(rate[1]) * &b.expr;
                let vars = Expr::inputs(k - 1);
                let mut terms = vec![Expr::one()];
                terms.extend(vars.iter().cloned());
                for (i, x) in vars.iter().enumerate() {
                    terms.extend(vars[..=i].iter().map(|y| x * y));
                }
                let linear = |co: &[f64]| Expr::sum(terms.iter().zip(co).filter(|(_, c)| **c != 0.).map(|(t, c)| Expr::float(*c) * t));
                let law = linear(&coef[..m]) + linear(&coef[m..m + k]) * angle.cos() + linear(&coef[m + k..]) * angle.sin();
                return Some((error, law));
            }
            rate[0] += w[0];
            rate[1] += w[1];
        }
        None
    }
}

pub(crate) fn denoise(x: &Mat, y: &[f64]) -> Option<Expr> {
    search(x, y, false)
}

fn search(x: &Mat, y: &[f64], exact: bool) -> Option<Expr> {
    let data = Data::new(x, y)?;
    let mut best = 0.1 * data.scale;
    let mut winner = None;
    for seed in data.nominate()? {
        if exact && data.rehearse(seed) == Err(Stop::Reject) {
            continue;
        }
        if let Some((score, law)) = data.refine(seed, best) {
            best = score;
            winner = Some(law);
            if best < 1e-13 * data.scale {
                break;
            }
        }
    }
    winner
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let e = search(x, y, true)?;
    (fvu(&predict(&e, &Columns::new(x))?, y)? <= 1e-22).then_some(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn separate_a_changing_sign_from_a_changing_phase() {
        let mut rng = Generator::new(7377);
        let law = |r: &[f64]| {
            1.44 + r[3] * r[4] + 0.7 * r[2] + r[1] - 1.6 * r[0] * r[0] + (1.4 - 2. * r[0] + 0.35 * r[4]) * (0.71 + 1.52 * r[1] + 1.1 * r[3].cos()).sin()
        };
        let x = Mat::from_vec(380, 5, rng.uniform_vec(-2.2, 2.3, 380 * 5));
        let mut y: Vec<_> = x.row_iter().map(law).collect();
        let u = Mat::from_vec(167, 5, rng.uniform_vec(-3.3, 3.8, 167 * 5));
        let truth: Vec<_> = u.row_iter().map(law).collect();
        let e = propose(&x, &y).unwrap();
        assert!(fvu(&Columns::new(&u).eval(&e), &truth).unwrap() < 1e-21, "{e}");
        for (t, w) in y.iter_mut().zip(rng.uniform_vec(-0.02, 0.02, 380)) {
            *t += w;
        }
        assert!(propose(&x, &y).is_none());
        let e = denoise(&x, &y).unwrap();
        assert!(fvu(&Columns::new(&u).eval(&e), &truth).unwrap() < 1e-5, "{e}");
    }
}
