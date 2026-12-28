use eqfind_core::Mat;
use eqfind_core::linalg::{dot, pairwise_sum};

use crate::Failure;
use crate::chebyshev::{derivative, multiply, scaled, subtract, value, vander};
use crate::support::{maximum, minimum};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Curve {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    pub(crate) p: Vec<f64>,
    pub(crate) q: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Interaction {
    pub(crate) first: usize,
    pub(crate) second: usize,
    pub(crate) degree: usize,
    pub(crate) beta: Vec<f64>,
    pub(crate) mean: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScatteredCross {
    pub(crate) center: Vec<f64>,
    pub(crate) radius: Vec<f64>,
    pub(crate) axes: Vec<Curve>,
    pub(crate) interaction: Option<Interaction>,
    pub(crate) offset: f64,
    pub(crate) response: Curve,
    pub(crate) inverse: bool,
}

fn powers(degree: usize) -> Vec<(usize, usize)> {
    (2..=degree).flat_map(|k| (1..k).map(move |i| (i, k - i))).collect()
}

pub(crate) struct Mixed {
    powers: Vec<(usize, usize)>,
    left: Vec<f64>,
    right: Vec<f64>,
}

impl Mixed {
    pub(crate) fn new(degree: usize) -> Mixed {
        Mixed { powers: powers(degree), left: vec![0.; degree], right: vec![0.; degree] }
    }

    pub(crate) fn len(&self) -> usize {
        self.powers.len()
    }

    pub(crate) fn row(&mut self, x: f64, y: f64, out: &mut [f64]) {
        vander(x, &mut self.left);
        vander(y, &mut self.right);
        for (o, &(i, j)) in out.iter_mut().zip(&self.powers) {
            *o = self.left[i] * self.right[j];
        }
    }

    pub(crate) fn table(&mut self, x: &Mat, first: usize, second: usize) -> Mat {
        let mut out = Mat::zeros(x.rows(), self.len());
        for i in 0..x.rows() {
            self.row(x[(i, first)], x[(i, second)], out.row_mut(i));
        }
        out
    }
}

fn positive(p: &[f64], grid: &[f64]) -> Vec<bool> {
    let curvature: Vec<f64> = derivative(p, 2).iter().map(|c| c.abs()).collect();
    grid.windows(2)
        .map(|w| {
            let radius = maximum(1., maximum(w[0].abs(), w[1].abs()));
            let step = w[1] - w[0];
            minimum(value(w[0], p), value(w[1], p)) > value(radius, &curvature) * (step * step) / 8.
        })
        .collect()
}

pub(crate) fn regular(p: &[f64], q: &[f64], grid: &[f64], monotone: bool) -> Vec<bool> {
    let mut valid = positive(&subtract(q, &[1e-4]), grid);
    if monotone {
        let wronskian = subtract(&multiply(&derivative(p, 1), q), &multiply(p, &derivative(q, 1)));
        let rising = positive(&subtract(&wronskian, &scaled(1e-5, &multiply(q, q))), grid);
        valid.iter_mut().zip(rising).for_each(|(v, r)| *v &= r);
    }
    valid
}

pub(crate) fn interval(valid: &[bool], grid: &[f64]) -> Option<(f64, f64)> {
    let mid = grid.len() / 2;
    let lo = valid[..mid].iter().rposition(|v| !v).map_or(grid[0], |i| grid[i + 1]);
    let hi = valid[mid..].iter().position(|v| !v).map_or(grid[grid.len() - 1], |i| grid[mid + i]);
    if lo > -1. || hi < 1. { None } else { Some((lo, hi)) }
}

impl Curve {
    fn quotient(&self, x: f64) -> f64 {
        value(x, &self.p) / value(x, &self.q)
    }

    pub(crate) fn evaluate(&self, x: &[f64], inverse: bool) -> Result<Vec<f64>, Failure> {
        if inverse {
            let (low, high) = (self.quotient(self.lo), self.quotient(self.hi));
            if !x.iter().all(|&v| v >= low && v <= high) {
                return Err(Failure::Value("outside the resolved inverse branch"));
            }
            return Ok(x.iter().map(|&v| self.preimage(v)).collect());
        }
        if !x.iter().all(|&v| v >= self.lo && v <= self.hi) {
            return Err(Failure::Value("outside the resolved continuation"));
        }
        Ok(x.iter().map(|&v| self.quotient(v)).collect())
    }

    fn preimage(&self, x: f64) -> f64 {
        let (mut lo, mut hi) = (self.lo, self.hi);
        for _ in 0..55 {
            let mid = 0.5 * (lo + hi);
            if value(mid, &self.p) < x * value(mid, &self.q) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

impl ScatteredCross {
    fn assembled(&self) -> Result<(), Failure> {
        let d = self.axes.len();
        if self.center.len() != d + 1 || self.radius.len() != d + 1 {
            return Err(Failure::Value("invalid axis calibration"));
        }
        if self.axes.iter().chain([&self.response]).any(|c| c.p.is_empty() || c.q.is_empty()) {
            return Err(Failure::Value("invalid quotient branch"));
        }
        match &self.interaction {
            Some(m) if !(m.first < d && m.second < d && m.degree >= 2 && m.beta.len() == m.degree * (m.degree - 1) / 2) => {
                Err(Failure::Value("invalid mixed coordinates"))
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn coordinates(&self, x: &Mat) -> Result<Mat, Failure> {
        if x.cols() != self.axes.len() {
            return Err(Failure::Value("expected a row matrix in the fitted axes"));
        }
        self.assembled()?;
        Ok(Mat::from_fn(x.rows(), x.cols(), |i, j| (x[(i, j)] - self.center[j]) / self.radius[j]))
    }

    fn effects(&self, x: &Mat) -> Result<Mat, Failure> {
        let u = self.coordinates(x)?;
        let mut out = Mat::zeros(x.rows(), self.axes.len() + usize::from(self.interaction.is_some()));
        for (j, curve) in self.axes.iter().enumerate() {
            out.set_col(j, &curve.evaluate(&u.col(j), false)?);
        }
        if let Some(mixed) = &self.interaction {
            let mut block = Mixed::new(mixed.degree);
            let mut row = vec![0.; block.len()];
            for i in 0..x.rows() {
                block.row(u[(i, mixed.first)], u[(i, mixed.second)], &mut row);
                out[(i, self.axes.len())] = dot(&row, &mixed.beta) - mixed.mean;
            }
        }
        Ok(out)
    }

    fn sums(&self, effects: &Mat) -> Vec<f64> {
        effects.row_iter().map(|row| self.offset + pairwise_sum(row)).collect()
    }

    pub fn predict(&self, x: &Mat) -> Result<Vec<f64>, Failure> {
        let z = self.sums(&self.effects(x)?);
        self.decode(&z)
    }

    pub(crate) fn decode(&self, z: &[f64]) -> Result<Vec<f64>, Failure> {
        self.assembled()?;
        let d = self.axes.len();
        Ok(self.response.evaluate(z, self.inverse)?.into_iter().map(|v| self.center[d] + self.radius[d] * v).collect())
    }

    pub(crate) fn encode(&self, y: &[f64]) -> Result<Vec<f64>, Failure> {
        self.assembled()?;
        let d = self.axes.len();
        let t: Vec<f64> = y.iter().map(|v| (v - self.center[d]) / self.radius[d]).collect();
        self.response.evaluate(&t, !self.inverse)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_block_has_no_pure_terms() {
        assert_eq!(powers(4), [(1, 1), (1, 2), (2, 1), (1, 3), (2, 2), (3, 1)]);
        assert_eq!((powers(5).len(), powers(8).len(), powers(11).len()), (10, 28, 55));
    }

    #[test]
    fn only_the_component_around_the_centre_is_usable() {
        let grid: Vec<f64> = (-4..=4).map(|i| i as f64 / 2.).collect();
        let mut valid = vec![true; 8];
        assert_eq!(interval(&valid, &grid), Some((-2., 2.)));
        valid[0] = false;
        valid[7] = false;
        assert_eq!(interval(&valid, &grid), Some((-1.5, 1.5)));
        valid[2] = false;
        assert_eq!(interval(&valid, &grid), None);
    }

    #[test]
    fn inverse_branch_is_the_preimage_of_an_increasing_quotient() {
        let curve = Curve { lo: -1.5, hi: 1.5, p: vec![0.1, 1., 0., 0.05], q: vec![1., 0.1, 0., 0.] };
        let x = [-1., -0.3, 0., 0.7, 1.];
        let y = curve.evaluate(&x, false).unwrap();
        let back = curve.evaluate(&y, true).unwrap();
        assert!(x.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-15), "{back:?}");
        assert_eq!(curve.evaluate(&[1.6], false), Err(Failure::Value("outside the resolved continuation")));
        assert_eq!(curve.evaluate(&[f64::NAN], true), Err(Failure::Value("outside the resolved inverse branch")));
    }
}
