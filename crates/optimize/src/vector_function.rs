use eqfind_linalg::Mat;

use crate::least_squares::{JacobianFn, LsqError};
use crate::util::np_maximum;

#[derive(Debug)]
pub(crate) enum Failure<E> {
    User(E),
    Invalid(LsqError),
}

impl<E> From<LsqError> for Failure<E> {
    fn from(e: LsqError) -> Self {
        Failure::Invalid(e)
    }
}

fn two_point_jacobian<E>(fun: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>, x0: &[f64], f0: &[f64], lb: &[f64], ub: &[f64]) -> Result<Mat, Failure<E>> {
    const RSTEP: f64 = 1.4901161193847656e-8;
    let n = x0.len();
    let m = f0.len();

    if x0.iter().zip(lb.iter().zip(ub)).any(|(&x, (&l, &u))| x < l || x > u) {
        return Err(LsqError::InfeasibleX0.into());
    }

    let mut h: Vec<f64> = x0.iter().map(|&x| RSTEP * if x >= 0. { 1. } else { -1. } * np_maximum(1., x.abs())).collect();
    let unbounded = lb.iter().zip(ub).all(|(&l, &u)| l == f64::NEG_INFINITY && u == f64::INFINITY);
    if !unbounded {
        for i in 0..n {
            let step = h[i];
            let lower_dist = x0[i] - lb[i];
            let upper_dist = ub[i] - x0[i];
            let x = x0[i] + step;
            let violated = x < lb[i] || x > ub[i];
            let fitting = step.abs() <= np_maximum(lower_dist, upper_dist);
            if violated && fitting {
                h[i] = -step;
            }
            if !fitting {
                if upper_dist >= lower_dist {
                    h[i] = upper_dist;
                } else if upper_dist < lower_dist {
                    h[i] = -lower_dist;
                }
            }
        }
    }

    let mut jac = Mat::zeros(m, n);
    let mut x1 = x0.to_vec();
    for i in 0..n {
        x1[i] = x0[i] + h[i];
        let f1 = fun(&x1).map_err(Failure::User)?;
        if f1.len() != m {
            return Err(LsqError::ResidualSizeChanged.into());
        }
        let dx = x1[i] - x0[i];
        x1[i] = x0[i];
        for r in 0..m {
            jac[(r, i)] = (f1[r] - f0[r]) / dx;
        }
    }
    Ok(jac)
}

pub(crate) struct VectorFunction<'a, F> {
    fun: F,
    jac: Option<&'a JacobianFn<'a>>,
    lb: &'a [f64],
    ub: &'a [f64],
    x: Vec<f64>,
    f: Vec<f64>,
    j: Mat,
    f_updated: bool,
    j_updated: bool,
}

impl<'a, F, E> VectorFunction<'a, F>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    pub(crate) fn new(mut fun: F, x0: &[f64], jac: Option<&'a JacobianFn<'a>>, lb: &'a [f64], ub: &'a [f64]) -> Result<Self, Failure<E>> {
        let f = fun(x0).map_err(Failure::User)?;
        let j = match jac {
            Some(jac) => jac(x0),
            None => two_point_jacobian(&mut fun, x0, &f, lb, ub)?,
        };
        Ok(Self { fun, jac, lb, ub, x: x0.to_vec(), f, j, f_updated: true, j_updated: true })
    }

    pub(crate) fn m(&self) -> usize {
        self.f.len()
    }

    fn update_x(&mut self, x: &[f64]) {
        if x != self.x.as_slice() {
            self.x.copy_from_slice(x);
            self.f_updated = false;
            self.j_updated = false;
        }
    }

    fn update_fun(&mut self) -> Result<(), Failure<E>> {
        if !self.f_updated {
            let f = (self.fun)(&self.x).map_err(Failure::User)?;
            if f.len() != self.f.len() {
                return Err(LsqError::ResidualSizeChanged.into());
            }
            self.f = f;
            self.f_updated = true;
        }
        Ok(())
    }

    pub(crate) fn fun(&mut self, x: &[f64]) -> Result<&[f64], Failure<E>> {
        self.update_x(x);
        self.update_fun()?;
        Ok(&self.f)
    }

    pub(crate) fn jac(&mut self, x: &[f64]) -> Result<&Mat, Failure<E>> {
        self.update_x(x);
        if !self.j_updated {
            let (m, n) = (self.f.len(), self.x.len());
            let j = match self.jac {
                Some(jac) => jac(&self.x),
                None => {
                    self.update_fun()?;
                    two_point_jacobian(&mut self.fun, &self.x, &self.f, self.lb, self.ub)?
                }
            };
            if j.shape() != (m, n) {
                return Err(LsqError::JacobianShape { expected: (m, n), actual: j.shape() }.into());
            }
            self.j = j;
            self.j_updated = true;
        }
        Ok(&self.j)
    }
}
