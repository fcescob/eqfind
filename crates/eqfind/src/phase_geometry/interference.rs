use super::{Columns, Expr, Mat, axpy, dot, fvu, max_abs, median, norm, predict, solve};
use eqfind_core::linalg::mean;
use std::ops::Range;

struct Leaf {
    expr: Expr,
    axis: usize,
    z: Vec<f64>,
}

fn innovation(mut v: Vec<f64>, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let size = norm(&v);
    for _ in 0..2 {
        for q in basis {
            axpy(-dot(&v, q), q, &mut v);
        }
    }
    let n = norm(&v);
    if n <= 1e-9 * size {
        return None;
    }
    for u in &mut v {
        *u /= n;
    }
    Some(v)
}

fn product(out: &mut [f64], a: &[f64], b: &[f64]) {
    for ((z, x), y) in out.iter_mut().zip(a).zip(b) {
        *z = x * y;
    }
}

struct Space {
    leaves: Vec<Leaf>,
    groups: Vec<Range<usize>>,
    basis: Vec<Vec<f64>>,
    residual: Vec<f64>,
    size: f64,
}

impl Space {
    fn new(cols: &Columns, y: &[f64]) -> Option<Self> {
        let n = y.len();
        let mut basis = vec![vec![(n as f64).sqrt().recip(); n]];
        let mut leaves = Vec::new();
        let mut groups = Vec::new();
        for (axis, x) in Expr::inputs(cols.dimension()).into_iter().enumerate() {
            let start = leaves.len();
            for expr in [x.clone(), x.sin(), x.cos(), x.powi(-1), x.powi(2), x.abs().log(), x.sqrt()] {
                let Some(mut z) = predict(&expr, cols) else { continue };
                let center = mean(&z);
                for t in &mut z {
                    *t -= center;
                }
                let scale = norm(&z);
                if !(1e-40..1e40).contains(&scale) {
                    continue;
                }
                for t in &mut z {
                    *t /= scale;
                }
                if let Some(q) = innovation(z.clone(), &basis) {
                    basis.push(q);
                    leaves.push(Leaf { expr, axis, z });
                }
            }
            groups.push(start..leaves.len());
        }
        if basis.len() * 3 > n {
            return None;
        }
        let center = mean(y);
        let mut residual: Vec<_> = y.iter().map(|t| t - center).collect();
        let size = norm(&residual);
        if !size.is_normal() {
            return None;
        }
        for q in &basis {
            axpy(-dot(&residual, q), q, &mut residual);
        }
        Some(Self { leaves, groups, basis, residual, size })
    }

    fn fold(&self, cols: &Columns, work: &mut [f64], mut best: f64) -> Option<(Expr, Vec<f64>)> {
        let d = cols.dimension();
        let mut pick = None;
        let mut gate = vec![0.; work.len()];
        for i in 1..d {
            for j in 0..i {
                for sign in [-1., 1.] {
                    for ((v, x), y) in gate.iter_mut().zip(cols.col(i)).zip(cols.col(j)) {
                        *v = (x + sign * y).abs();
                    }
                    for root in [false, true] {
                        if root {
                            gate.iter_mut().for_each(|x| *x = x.sqrt());
                        }
                        let center = mean(&gate);
                        for k in 0..=d {
                            if k == d {
                                for (v, t) in work.iter_mut().zip(&gate) {
                                    *v = t - center;
                                }
                            } else {
                                for ((v, t), z) in work.iter_mut().zip(&gate).zip(cols.col(k)) {
                                    *v = (t - center) * z;
                                }
                            }
                            let len = dot(work, work);
                            let cross = dot(work, &self.residual);
                            if len > 0. && cross * cross > best * len {
                                best = cross * cross / len;
                                pick = Some((i, j, sign, root, k));
                            }
                        }
                    }
                }
            }
        }
        let (i, j, sign, root, k) = pick?;
        let x = Expr::sym;
        let mut term = if sign > 0. { x(i) + x(j) } else { x(i) - x(j) }.abs();
        if root {
            term = term.sqrt();
        }
        if k < d {
            term = term * x(k);
        }
        let q = innovation(predict(&term, cols)?, &self.basis)?;
        Some((term, q))
    }

    fn pursue(mut self, cols: &Columns) -> Option<Vec<Expr>> {
        let n = self.residual.len();
        let p = self.leaves.len();
        let mut pairs = Vec::new();
        let mut work = vec![0.; n];
        let rows = Mat::from_rows(&self.leaves.iter().map(|a| &a.z).collect::<Vec<_>>());
        let columns = rows.t();
        let squares = rows.map(|z| z * z);
        let mut energy = squares.matmul(&squares.t());
        let mut weighted = Mat::zeros(p, n);
        for _ in 0..24 {
            let error = dot(&self.residual, &self.residual);
            if error <= 1e-24 * self.size * self.size {
                break;
            }
            let mut best = 5. * (p as f64).ln() * error / (n - self.basis.len()) as f64;
            let mut edge = None;
            for (dst, a) in weighted.as_mut_slice().chunks_exact_mut(n).zip(&self.leaves) {
                product(dst, &a.z, &self.residual);
            }
            let cross = weighted.matmul(&columns);
            for (i, a) in self.leaves.iter().enumerate() {
                for (j, b) in self.leaves[..self.groups[a.axis].start].iter().enumerate() {
                    let len = energy[(i, j)];
                    if len <= 0. {
                        continue;
                    }
                    let score = cross[(i, j)].powi(2);
                    if score > best * len {
                        best = score / len;
                        edge = Some((a.axis, b.axis));
                    }
                }
            }
            let Some((left, right)) = edge else {
                if pairs.is_empty() || error > 0.25 * self.size * self.size {
                    return None;
                }
                let (term, q) = self.fold(cols, &mut work, 0.24 * error)?;
                axpy(-dot(&self.residual, &q), &q, &mut self.residual);
                self.basis.push(q);
                pairs.push(term);
                continue;
            };
            let rows = self.groups[left].clone();
            let cols = self.groups[right].clone();
            let mut chosen = None;
            let mut gain = 0.;
            let pairs_of = || rows.clone().flat_map(|i| cols.clone().map(move |j| (i, j)));
            let mut waves = Mat::zeros(rows.len() * cols.len(), n);
            for ((i, j), wave) in pairs_of().zip(waves.as_mut_slice().chunks_exact_mut(n)) {
                product(wave, &self.leaves[i].z, &self.leaves[j].z);
            }
            let shadow = waves.matmul(&Mat::from_rows(&self.basis).t());
            for (k, (i, j)) in pairs_of().enumerate() {
                if energy[(i, j)] <= 0. {
                    continue;
                }
                let full = dot(waves.row(k), waves.row(k));
                let len = full - dot(shadow.row(k), shadow.row(k));
                if len < 1e-12 * full {
                    energy[(i, j)] = 0.;
                    continue;
                }
                energy[(i, j)] = len;
                let c = dot(&self.residual, waves.row(k)).powi(2);
                if c > gain * len {
                    gain = c / len;
                    chosen = Some((i, j));
                }
            }
            let (i, j) = chosen?;
            let mut v = vec![0.; n];
            product(&mut v, &self.leaves[i].z, &self.leaves[j].z);
            let q = innovation(v, &self.basis)?;
            axpy(-dot(&self.residual, &q), &q, &mut self.residual);
            energy[(i, j)] = 0.;
            for ((k, l), p) in pairs_of().zip(waves.matvec(&q)) {
                if energy[(k, l)] > 0. {
                    energy[(k, l)] -= p * p;
                }
            }
            self.basis.push(q);
            pairs.push(&self.leaves[i].expr * &self.leaves[j].expr);
        }
        if norm(&self.residual) > 1e-12 * self.size {
            return None;
        }
        let terms = std::iter::once(Expr::one()).chain(self.leaves.into_iter().map(|f| f.expr)).chain(pairs);
        Some(terms.collect())
    }
}

fn number(x: f64) -> Expr {
    let mut power = 1.;
    for _ in 0..=9 {
        let z = (x * power).round() / power;
        if (x - z).abs() <= 2e-12 * x.abs() {
            if power == 1. && z.abs() < 1e6 {
                return Expr::int(z as i128);
            }
            return Expr::float(z);
        }
        power *= 10.;
    }
    Expr::float(x)
}

fn recover(cols: &Columns, y: &[f64], terms: &[Expr]) -> Option<Expr> {
    let mut a = Mat::zeros(y.len(), terms.len());
    for (j, term) in terms.iter().enumerate() {
        for (i, value) in predict(term, cols)?.into_iter().enumerate() {
            a[(i, j)] = value;
        }
    }
    let sizes = a.col_norms();
    let beta = solve(&mut a, y)?;
    let cutoff = 1e-10 * norm(y);
    let mut ids: Vec<_> = (0..terms.len()).filter(|&j| beta[j].abs() * sizes[j] > cutoff).collect();
    if ids.is_empty() {
        return None;
    }
    let budget = 1e-13 * norm(y);
    let mut dual = vec![0.; ids.len()];
    let c = loop {
        let mut active = a.select_cols(&ids);
        let b = solve(&mut active, y)?;
        let r = eqfind_core::linalg::qr_r(&active);
        let costs = b.iter().enumerate().map(|(i, c)| (i, c.abs() / super::dual_norm(&r, i, &mut dual[..b.len()])));
        let (j, loss) = costs.min_by(|a, b| a.1.total_cmp(&b.1))?;
        if loss > budget || ids.len() == 1 {
            break b;
        }
        ids.remove(j);
    };
    let floor = 1e-12 * median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
    for num in [number as fn(f64) -> Expr, Expr::float] {
        let law = Expr::sum(ids.iter().zip(&c).map(|(&j, v)| num(v / sizes[j]) * &terms[j]));
        let Some(p) = predict(&law, cols) else { continue };
        if p.iter().zip(y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + floor) && fvu(&p, y)? <= 1e-22 {
            return Some(law);
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(3..=10).contains(&x.cols()) || y.len() < 128 || !(1e-40..1e40).contains(&max_abs(y)) || max_abs(x.as_slice()) > 1e8 {
        return None;
    }
    let cols = Columns::new(x);
    let terms = Space::new(&cols, y)?.pursue(&cols)?;
    recover(&cols, y, &terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64, n: usize, d: usize, width: f64) -> Mat {
        Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-width, width, n * d))
    }

    fn transfer(x: Mat, test: Mat, f: impl Fn(&[f64]) -> f64) {
        let mut y: Vec<_> = x.row_iter().map(&f).collect();
        let law = propose(&x, &y).expect("missed interaction");
        let p = predict(&law, &Columns::new(&test)).unwrap();
        for (r, v) in test.row_iter().zip(p) {
            let t = f(r);
            assert!((v - t).abs() <= 1e-10 * t.abs() + 1e-12, "{law}: {v} != {t}");
        }
        let weak = y.iter_mut().min_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap();
        *weak -= 0.031;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_fold_is_visible_only_through_a_signed_load() {
        transfer(panel(213, 358, 5, 2.), panel(781, 175, 5, 3.), |x| {
            3.2 * x[2] * x[3] + (x[0] + x[4]).sin() + 1.8 * x[4] * (x[3] + x[1]).abs().sqrt() - 0.7 * x[2] * x[4].cos()
        });
    }

    #[test]
    fn marginal_aliases_cannot_introduce_a_new_domain_cut() {
        let mut x = panel(830, 324, 4, 1.);
        for i in 0..x.rows() {
            x[(i, 1)] = 670. + 49. * x[(i, 1)];
            x[(i, 3)] = 315. + 95. * x[(i, 3)];
        }
        let mut test = panel(394, 120, 4, 1.);
        for i in 0..test.rows() {
            test[(i, 1)] -= 2.;
            test[(i, 3)] += 3.;
        }
        transfer(x, test, |r| r[0].cos() * (r[3].ln() - 3.831 / r[1]));
    }

    #[test]
    fn cancelling_marginals_and_nuisance_axes() {
        let x = panel(940, 387, 9, 2.3).map(f64::exp);
        let test = panel(172, 117, 9, 3.1).map(f64::exp);
        transfer(x, test, |r| {
            (r[8] - 2.13) * (r[1].sqrt() - 1.31) + (1. / r[3] - 2.1) * (0.28 - 1.4 * r[5].sin()) + 0.83 * r[4].ln() * r[1].cos()
                - 0.91 * r[8].sin() * r[3].cos()
                + 0.43 * r[4] * r[5]
                - 0.17 * r[4].cos() * r[8]
                + 0.61 * r[1].sin() / r[5]
                - 0.37 * r[3].ln()
        });
    }

    #[test]
    fn distinct_weak_interactions_on_shared_axes() {
        let x = panel(19, 356, 6, 4.5);
        let test = panel(191, 129, 6, 7.);
        transfer(x, test, |r| {
            27.8 * r[1] - 14.3 * r[5].sin() + 2.7 + 1.167 * r[4] * r[3].cos() - 0.34 * r[2].powi(2) * r[4].sin() - 0.76 * r[2].sin() * r[4]
                + 0.038 * r[0] * r[1]
                - 0.0015 * r[3].sin() * r[4].cos()
        });
    }
}
