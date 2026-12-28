use eqfind_core::Mat;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq, norm, qr_r, solve_triangular, solve_triangular_mat, trcon};

mod fieller;
mod fractions;
mod search;

pub use fieller::FiellerSet;
pub(crate) use search::simplify;

#[derive(Clone, Debug)]
pub struct Fit {
    pub coefficients: Vec<f64>,
    pub sse: f64,
    pub increment: f64,
}

#[derive(Debug)]
pub struct FixedDesign {
    beta: Vec<f64>,
    basis: Mat,
    sse: f64,
    roundoff: f64,
    residual_df: usize,
}

fn augmented(x: &Mat, y: &[f64], rows: impl ExactSizeIterator<Item = usize>) -> Mat {
    let p = x.cols();
    let mut block = Mat::zeros(rows.len(), p + 1);
    for (out, i) in rows.enumerate() {
        block.row_mut(out)[..p].copy_from_slice(x.row(i));
        block[(out, p)] = y[i];
    }
    qr_r(&block)
}

fn valid(x: &Mat, y: &[f64]) -> bool {
    x.rows() == y.len() && x.cols() > 0 && x.rows() >= x.cols() && x.is_finite() && all_finite(y)
}

impl FixedDesign {
    pub fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        if !valid(x, y) {
            return None;
        }
        Self::from_qr(&augmented(x, y, 0..x.rows()), x.rows())
    }

    fn from_qr(block: &Mat, observations: usize) -> Option<Self> {
        let p = block.cols() - 1;
        if block.rows() < p || !block.is_finite() {
            return None;
        }
        let mut r = Mat::from_fn(p, p, |i, j| block[(i, j)]);
        let mut scales = Vec::with_capacity(p);
        for j in 0..p {
            let size = r.col_iter(j).take(j + 1).map(f64::abs).fold(0., f64::max);
            if size == 0. {
                return None;
            }
            scales.push(size);
            for i in 0..=j {
                r[(i, j)] /= size;
            }
        }
        if trcon(&r, false).ok()? <= 1e-11 {
            return None;
        }
        let target = block.col(p);
        let mut beta = solve_triangular(&r, &target[..p], false, false).ok()?;
        let mut basis = solve_triangular_mat(&r, &Mat::identity(p), false, false).ok()?;
        for i in 0..p {
            beta[i] /= scales[i];
            for v in basis.row_mut(i) {
                *v /= scales[i];
            }
        }
        let sse = target.get(p).copied().unwrap_or(0.).powi(2);
        let roundoff = (8. * f64::EPSILON * p as f64) * norm(&target);
        (basis.is_finite() && all_finite(&beta) && sse.is_finite()).then_some(Self { beta, basis, sse, roundoff, residual_df: observations - p })
    }

    pub fn coefficients(&self) -> &[f64] {
        &self.beta
    }

    pub fn sse(&self) -> f64 {
        self.sse
    }

    pub fn residual_df(&self) -> usize {
        self.residual_df
    }

    pub fn prediction_range(&self, row: &[f64], max_sse: f64) -> Option<(f64, f64)> {
        if row.len() != self.beta.len() || !all_finite(row) || !max_sse.is_finite() || max_sse < self.sse {
            return None;
        }
        let center = dot(row, &self.beta);
        let radius = norm(&self.basis.tmatvec(row)) * (max_sse - self.sse).sqrt();
        let (lo, hi) = (center - radius, center + radius);
        (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
    }

    pub fn mean_band(&self, row: &[f64], alpha: f64) -> Option<(f64, f64)> {
        let radius = crate::robust::multiplier(self.beta.len(), self.residual_df, alpha)?;
        self.prediction_range(row, self.sse * (1. + radius * radius))
    }

    pub fn solve(&self, c: &Mat, d: &[f64]) -> Option<Fit> {
        if c.shape() != (d.len(), self.beta.len()) || !c.is_finite() || !all_finite(d) {
            return None;
        }
        if d.is_empty() {
            return Some(Fit { coefficients: self.beta.clone(), sse: self.sse, increment: 0. });
        }
        let mut a = c.matmul(&self.basis);
        let mut rhs = Vec::with_capacity(d.len());
        for (i, &target) in d.iter().enumerate() {
            let size = norm(a.row(i));
            if size == 0. {
                if target != 0. || c.row(i).iter().any(|&v| v != 0.) {
                    return None;
                }
                rhs.push(0.);
                continue;
            }
            for v in a.row_mut(i) {
                *v /= size;
            }
            rhs.push((target - dot(c.row(i), &self.beta)) / size);
        }
        if !a.is_finite() || !all_finite(&rhs) {
            return None;
        }
        let step = lstsq(&a, &rhs, Some(1e-12)).ok()?.x;
        let increment = dot(&step, &step);
        let mut coefficients = self.basis.matvec(&step);
        axpy(1., &self.beta, &mut coefficients);
        let sse = self.sse + increment;
        if !sse.is_finite() || !all_finite(&coefficients) {
            return None;
        }
        for (row, &target) in c.row_iter().zip(d) {
            let scale = row.iter().enumerate().fold(target.abs(), |s, (i, v)| s + v.abs() * (coefficients[i].abs() + self.beta[i].abs()));
            let error = (dot(row, &coefficients) - target).abs();
            if !error.is_finite() || error > 1e-10 * scale {
                return None;
            }
        }
        Some(Fit { coefficients, sse, increment })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    Fixed { column: usize, value: f64 },
    Tie { left: usize, right: usize, ratio: f64 },
}

impl Constraint {
    pub fn delete(column: usize) -> Self {
        Self::Fixed { column, value: 0. }
    }

    pub fn equal(left: usize, right: usize) -> Self {
        Self::Tie { left, right, ratio: 1. }
    }

    fn parts(self) -> (usize, Option<usize>, f64) {
        match self {
            Self::Fixed { column, value } => (column, None, value),
            Self::Tie { left, right, ratio } => (left, Some(right), ratio),
        }
    }

    fn from_parts(i: usize, j: Option<usize>, t: f64) -> Self {
        match j {
            None => Self::Fixed { column: i, value: t },
            Some(right) => Self::Tie { left: i, right, ratio: t },
        }
    }
}

#[derive(Debug)]
struct Fold {
    train: FixedDesign,
    holdout: Mat,
}

fn residual(row: &[f64], coefficients: &[f64]) -> f64 {
    let p = coefficients.len();
    dot(&row[..p], coefficients) - row[p]
}

impl Fold {
    fn loss(&self, coefficients: &[f64]) -> f64 {
        self.holdout.row_iter().map(|row| residual(row, coefficients).powi(2)).sum()
    }
}

#[derive(Debug)]
pub struct ValidatedFit {
    pub training: Fit,
    pub validation_sse: f64,
}

#[derive(Debug)]
pub struct CrossValidation {
    full: FixedDesign,
    folds: Vec<Fold>,
}

impl CrossValidation {
    pub fn new(x: &Mat, y: &[f64], k: usize) -> Option<Self> {
        if !(2..=8).contains(&k) || k > x.rows() {
            return None;
        }
        Self::partition(x, y, k, |i| i % k)
    }

    pub fn with_folds(x: &Mat, y: &[f64], labels: &[usize]) -> Option<Self> {
        if labels.len() != x.rows() {
            return None;
        }
        let k = labels.iter().max()?.checked_add(1)?;
        if !(2..=8).contains(&k) {
            return None;
        }
        Self::partition(x, y, k, |i| labels[i])
    }

    fn partition(x: &Mat, y: &[f64], k: usize, label: impl Fn(usize) -> usize) -> Option<Self> {
        if !valid(x, y) {
            return None;
        }
        let mut groups = vec![Vec::new(); k];
        for i in 0..x.rows() {
            groups[label(i)].push(i);
        }
        if groups.iter().any(|g| g.is_empty() || x.rows() - g.len() < x.cols()) {
            return None;
        }
        let blocks: Vec<_> = groups.iter().map(|g| augmented(x, y, g.iter().copied())).collect();
        let fit = |omit: Option<usize>, n| {
            let parts: Vec<_> = blocks.iter().enumerate().filter_map(|(i, b)| (Some(i) != omit).then_some(b)).collect();
            if parts.len() == 1 { FixedDesign::from_qr(parts[0], n) } else { FixedDesign::from_qr(&qr_r(&Mat::vstack(&parts)), n) }
        };
        let full = fit(None, y.len())?;
        let training = groups.iter().enumerate().map(|(i, g)| fit(Some(i), y.len() - g.len())).collect::<Option<Vec<_>>>()?;
        let folds = training.into_iter().zip(blocks).map(|(train, holdout)| Fold { train, holdout }).collect();
        Some(Self { full, folds })
    }

    pub fn validation_sse(&self) -> f64 {
        self.folds.iter().map(|f| f.loss(&f.train.beta)).sum()
    }

    pub fn solve(&self, c: &Mat, d: &[f64]) -> Option<ValidatedFit> {
        let training = self.full.solve(c, d)?;
        let mut validation_sse = 0.;
        for fold in &self.folds {
            validation_sse += fold.loss(&fold.train.solve(c, d)?.coefficients);
        }
        validation_sse.is_finite().then_some(ValidatedFit { training, validation_sse })
    }
}

#[cfg(test)]
mod tests;
