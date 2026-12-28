use eqfind_core::Mat;
use eqfind_core::linalg::{all_finite, dot, lstsq_gelsy, lstsq_gelsy_mat, max_abs};

mod roots;
mod search;

pub(crate) use roots::real_roots;
pub(crate) use search::propose;

const RCOND: f64 = 1e-12;
const MAX_DEGREE: usize = 12;

#[derive(Clone, Debug)]
struct Fit {
    parameter: f64,
    coefficients: Vec<f64>,
    residual_ss: f64,
    rank: usize,
}

fn fit_power(terms: &Mat, nuisance: &Mat, y: &[f64]) -> Option<Fit> {
    if !(1..=MAX_DEGREE + 1).contains(&terms.cols()) || nuisance.cols() > 12 || terms.rows() != y.len() || nuisance.rows() != y.len() {
        return None;
    }
    let mut columns = Vec::with_capacity(nuisance.cols() + 1);
    columns.push(terms.columns());
    columns.extend((0..nuisance.cols()).map(|j| vec![nuisance.col(j)]));
    Family::new(columns, y)?.optimize(true)
}

fn fit_design(terms: &[Mat], y: &[f64]) -> Option<Fit> {
    let width = terms.first()?.cols();
    if !(1..=6).contains(&width) || terms.len() > MAX_DEGREE + 1 || terms.iter().any(|a| a.shape() != (y.len(), width)) {
        return None;
    }
    let columns = (0..width).map(|j| terms.iter().map(|a| a.col(j)).collect()).collect();
    Family::new(columns, y)?.optimize(false)
}

type Poly = Vec<f64>;
type Column = Vec<Vec<f64>>;

struct Family<'a> {
    columns: Vec<Column>,
    y: &'a [f64],
    target: Vec<f64>,
    unit: f64,
    degree: usize,
}

struct Trial {
    fit: Fit,
    loss: f64,
}

fn scale(x: f64) -> f64 {
    if x == 0. { 1. } else { x }
}

impl<'a> Family<'a> {
    fn new(mut columns: Vec<Column>, y: &'a [f64]) -> Option<Self> {
        if y.is_empty() || !all_finite(y) || columns.iter().flatten().any(|v| !all_finite(v)) {
            return None;
        }
        let mut degree = 0;
        for col in &mut columns {
            while col.len() > 1 && max_abs(col.last()?) == 0. {
                col.pop();
            }
            degree += col.len() - 1;
        }
        let unit = scale(max_abs(y));
        (degree <= MAX_DEGREE).then(|| Self { columns, y, target: y.iter().map(|v| v / unit).collect(), unit, degree })
    }

    fn design(&self, t: f64) -> Mat {
        Mat::from_fn(self.y.len(), self.columns.len(), |i, j| {
            let col = &self.columns[j];
            if t.is_infinite() { col[col.len() - 1][i] } else { col.iter().rev().fold(0_f64, |v, a| v.mul_add(t, a[i])) }
        })
    }

    fn replay(&self, t: f64) -> Option<Trial> {
        let a = self.design(t);
        let (coefficients, rank) = solve(&a, &self.target, self.unit)?;
        let loss: f64 = a.row_iter().zip(self.y).map(|(row, y)| ((dot(row, &coefficients) - y) / self.unit).powi(2)).sum();
        let residual_ss = (loss.sqrt() * self.unit).powi(2);
        residual_ss.is_finite().then_some(Trial { fit: Fit { parameter: t, coefficients, residual_ss, rank }, loss })
    }

    fn polish(&self, best: &mut Trial) {
        let p = self.columns.len();
        for _ in 0..8 {
            let t = best.fit.parameter;
            if !t.is_finite() || best.loss == 0. {
                break;
            }
            let a = self.design(t);
            let rhs: Vec<_> = a.row_iter().zip(self.y).map(|(row, y)| (y - dot(row, &best.fit.coefficients)) / self.unit).collect();
            let jac = Mat::from_fn(self.y.len(), p + 1, |i, j| {
                if j < p {
                    return a[(i, j)];
                }
                self.columns
                    .iter()
                    .zip(&best.fit.coefficients)
                    .map(|(col, c)| {
                        let slope = col.iter().enumerate().skip(1).rev().fold(0_f64, |v, (k, u)| v.mul_add(t, k as f64 * u[i]));
                        slope * c
                    })
                    .sum()
            });
            let Some((step, rank)) = solve(&jac, &rhs, self.unit) else { break };
            let next = t + step[p];
            if rank <= best.fit.rank || !next.is_finite() || next == t {
                break;
            }
            let Some(trial) = self.replay(next) else { break };
            if trial.loss >= best.loss {
                break;
            }
            *best = trial;
        }
    }

    fn optimize(&self, scalar: bool) -> Option<Fit> {
        let mut best = None;
        let mut consider = |t| {
            let Some(trial) = self.replay(t) else { return 0 };
            let rank = trial.fit.rank;
            if best.as_ref().is_none_or(|b: &Trial| trial.loss < b.loss) {
                best = Some(trial);
            }
            rank
        };
        let mut rank = consider(0.);
        if self.degree == 0 {
            return best.map(|b| b.fit);
        }
        let endpoint = consider(f64::INFINITY);
        rank = rank.max(endpoint).max(consider(1.)).max(consider(-1.));
        if !scalar && rank < self.columns.len() {
            for i in 0..=self.degree {
                rank = rank.max(consider((2. * i as f64 + 1.) / (self.degree + 1) as f64 - 1.));
                if rank == self.columns.len() {
                    break;
                }
            }
        }
        let mut scaled = Vec::with_capacity(self.columns.len() + 1);
        for col in &self.columns {
            let s = scale(col.iter().map(|v| max_abs(v)).fold(0., f64::max));
            scaled.push(col.iter().map(|v| v.iter().map(|x| x / s).collect()).collect::<Column>());
        }
        let profile = if scalar {
            scalar_profile(scaled, &self.target)
        } else if rank != 0 {
            scaled.push(vec![self.target.clone()]);
            Some(matrix_profile(&scaled, rank))
        } else {
            None
        };
        if let Some((critical, denominator)) = profile {
            for t in real_roots(&critical) {
                consider(t);
            }
            for t in real_roots(&denominator) {
                consider(t);
                let delta = 1e-6 * t.abs().max(1.);
                for s in [t - delta, t + delta] {
                    if s.is_finite() {
                        consider(s);
                    }
                }
            }
            if endpoint < rank {
                consider(-1e6);
                consider(1e6);
            }
        }
        let mut best = best?;
        self.polish(&mut best);
        Some(best.fit)
    }
}

fn solve(a: &Mat, target: &[f64], unit: f64) -> Option<(Vec<f64>, usize)> {
    if !a.is_finite() {
        return None;
    }
    let scales: Vec<_> = (0..a.cols()).map(|j| scale(a.col_iter(j).map(f64::abs).fold(0., f64::max))).collect();
    let scaled = Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] / scales[j]);
    let mut fit = lstsq_gelsy(&scaled, target, Some(RCOND)).ok()?;
    for (c, s) in fit.x.iter_mut().zip(scales) {
        let ratio = unit / s;
        *c = if ratio.is_normal() { *c * ratio } else { *c * unit / s };
    }
    all_finite(&fit.x).then_some((fit.x, fit.rank))
}

fn gram(a: &Column, b: &Column) -> Poly {
    let mut p = vec![0.; a.len() + b.len() - 1];
    for (i, u) in a.iter().enumerate() {
        for (j, v) in b.iter().enumerate() {
            p[i + j] += dot(u, v);
        }
    }
    p
}

pub(super) fn stationary(b: &[f64], a: &[f64], m: usize) -> Poly {
    let mut p = vec![0.; b.len() + a.len() - 2];
    for (i, u) in b.iter().enumerate() {
        for (j, v) in a.iter().enumerate() {
            if m * i != j {
                p[i + j - 1] += ((m * i) as f64 - j as f64) * u * v;
            }
        }
    }
    p
}

fn scalar_profile(mut columns: Vec<Column>, target: &[f64]) -> Option<(Poly, Poly)> {
    let mut residual = std::mem::take(&mut columns[0]);
    residual.push(target.to_vec());
    if columns.len() > 1 {
        let fixed = Mat::from_fn(target.len(), columns.len() - 1, |i, j| columns[j + 1][0][i]);
        let fit = lstsq_gelsy_mat(&fixed, &Mat::from_cols(&residual), Some(RCOND)).ok()?;
        for (j, v) in residual.iter_mut().enumerate() {
            let c = fit.x.col(j);
            for (x, row) in v.iter_mut().zip(fixed.row_iter()) {
                *x -= dot(row, &c);
            }
        }
    }
    let z = residual.pop()?;
    let a = gram(&residual, &residual);
    let b: Vec<_> = residual.iter().map(|u| dot(u, &z)).collect();
    Some((stationary(&b, &a, 2), a))
}

fn add_product(to: &mut Poly, a: &[f64], b: &[f64], sign: f64) {
    let n = a.len() + b.len() - 1;
    if to.len() < n {
        to.resize(n, 0.);
    }
    for (i, u) in a.iter().enumerate() {
        for (j, v) in b.iter().enumerate() {
            to[i + j] += sign * u * v;
        }
    }
}

fn determinant(g: &[Vec<Poly>], indices: &[usize]) -> Poly {
    let end = 1 << indices.len();
    let mut minors = Vec::with_capacity(end);
    minors.push(vec![1.]);
    for mask in 1usize..end {
        let row = indices[mask.count_ones() as usize - 1];
        let mut det = Vec::new();
        for (j, &col) in indices.iter().enumerate() {
            if mask & (1 << j) == 0 {
                continue;
            }
            let sign = if (mask >> (j + 1)).count_ones() % 2 == 0 { 1. } else { -1. };
            add_product(&mut det, &minors[mask ^ (1 << j)], &g[row.max(col)][row.min(col)], sign);
        }
        minors.push(det);
    }
    minors.pop().unwrap()
}

fn matrix_profile(augmented: &[Column], rank: usize) -> (Poly, Poly) {
    let p = augmented.len() - 1;
    let g: Vec<Vec<_>> = augmented.iter().enumerate().map(|(i, a)| augmented[..=i].iter().map(|b| gram(a, b)).collect()).collect();
    let mut numerator = Vec::new();
    let mut denominator = Vec::new();
    for mask in 1usize..1 << p {
        if mask.count_ones() as usize != rank {
            continue;
        }
        let mut indices: Vec<_> = (0..p).filter(|j| mask & (1 << j) != 0).collect();
        add_product(&mut denominator, &determinant(&g, &indices), &[1.], 1.);
        indices.push(p);
        add_product(&mut numerator, &determinant(&g, &indices), &[1.], 1.);
    }
    (stationary(&numerator, &denominator, 1), denominator)
}

#[cfg(test)]
mod tests;
