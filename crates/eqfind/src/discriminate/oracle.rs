use super::{DesignError, Family, Result, interval::I};
use eqfind_linalg::{Mat, all_finite, eigh, norm};

pub(super) struct Response {
    pub values: Vec<I>,
    pub parameter: Option<Vec<f64>>,
}

fn centered(y: &[f64], origin: &[f64]) -> Vec<I> {
    y.iter().zip(origin).map(|(&a, &b)| I::at(a) - I::at(b)).collect()
}

fn project(x: &mut [f64]) -> Result<()> {
    let length = |u: &[f64]| u.iter().fold(I::default(), |s, &v| s + I::at(v) * v).sqrt().hi;
    let r = length(x);
    if !r.is_finite() {
        return Err(DesignError::Numerical);
    }
    if r > 1. {
        let shrink = (1. - 8. * (x.len() + 1) as f64 * f64::EPSILON) / r;
        x.iter_mut().for_each(|v| *v *= shrink);
        if length(x) > 1. {
            return Err(DesignError::Numerical);
        }
    }
    Ok(())
}

impl<'a> Family<'a> {
    pub(super) fn validate(self, n: usize) -> Result<()> {
        let valid = |v: &[f64]| v.len() == n && all_finite(v);
        let ok = match self {
            Self::Point(y) => valid(y),
            Self::Hull(ys) => !ys.is_empty() && ys.iter().all(|y| valid(y)),
            Self::Quadratic { center, linear, quadratic } => {
                let p = linear.cols();
                valid(center)
                    && linear.rows() == n
                    && linear.is_finite()
                    && quadratic.len() == n
                    && quadratic.iter().all(|q| q.shape() == (p, p) && q.is_finite())
            }
        };
        ok.then_some(()).ok_or(DesignError::Family)
    }

    pub(super) fn origin(self) -> &'a [f64] {
        match self {
            Self::Point(y) => y,
            Self::Hull(ys) => &ys[0],
            Self::Quadratic { center, .. } => center,
        }
    }

    pub(super) fn initial(self, origin: &[f64]) -> Response {
        Response {
            values: centered(self.origin(), origin),
            parameter: match self {
                Self::Quadratic { linear, .. } => Some(vec![0.; linear.cols()]),
                _ => None,
            },
        }
    }

    pub(super) fn at_parameter(self, origin: &[f64], mut x: Vec<f64>) -> Result<Response> {
        let Self::Quadratic { center, linear, quadratic } = self else { unreachable!() };
        project(&mut x)?;
        let mut values = centered(center, origin);
        for (i, y) in values.iter_mut().enumerate() {
            for (j, &u) in x.iter().enumerate() {
                if u != 0. {
                    let mut row = I::at(linear[(i, j)]);
                    for (k, &v) in x.iter().enumerate() {
                        row = row + I::at(quadratic[i][(j, k)]) * v;
                    }
                    *y = *y + row * u;
                }
            }
        }
        Ok(Response { values, parameter: Some(x) })
    }

    pub(super) fn minimize(self, origin: &[f64], w: &[f64], sign: f64) -> Result<(Response, f64)> {
        let value = |y: &[f64]| y.iter().zip(origin).zip(w).fold(I::default(), |s, ((&a, &b), &c)| s + (I::at(a) - I::at(b)) * (sign * c));
        let mut best = self.origin();
        let mut bound = value(best);
        match self {
            Self::Point(_) => (),
            Self::Hull(ys) => {
                for y in &ys[1..] {
                    let v = value(y);
                    if !v.finite() {
                        return Err(DesignError::Numerical);
                    }
                    if v.lo < bound.lo {
                        bound = v;
                        best = y;
                    }
                }
            }
            Self::Quadratic { linear, quadratic, .. } => {
                let p = linear.cols();
                let mut g = vec![I::default(); p];
                let mut a = vec![I::default(); p * p];
                for (i, &weight) in w.iter().enumerate() {
                    if weight == 0. {
                        continue;
                    }
                    let c = sign * weight;
                    for j in 0..p {
                        g[j] = g[j] + I::at(linear[(i, j)]) * c;
                        for k in 0..=j {
                            let q = quadratic[i][(j, k)];
                            let entry = if j == k { I::at(q) } else { I::at(q) * 0.5 + I::at(quadratic[i][(k, j)]) * 0.5 };
                            a[j * p + k] = a[j * p + k] + entry * c;
                        }
                    }
                }
                for j in 0..p {
                    for k in 0..j {
                        a[k * p + j] = a[j * p + k];
                    }
                }
                let (x, lower) = trust(&a, &g)?;
                let support = bound + I::at(lower);
                if !support.finite() {
                    return Err(DesignError::Numerical);
                }
                return Ok((self.at_parameter(origin, x)?, support.lo));
            }
        }
        if !bound.finite() {
            return Err(DesignError::Numerical);
        }
        Ok((Response { values: centered(best, origin), parameter: None }, bound.lo))
    }
}

fn trust(a: &[I], g: &[I]) -> Result<(Vec<f64>, f64)> {
    let p = g.len();
    if !g.iter().chain(a).all(|v| v.finite()) {
        return Err(DesignError::Numerical);
    }
    let linear: Vec<_> = g.iter().map(|v| v.mid()).collect();
    if a.iter().all(|e| e.magnitude() == 0.) {
        let len = norm(&linear);
        let x = if len > 0. { linear.iter().map(|v| -v / len).collect() } else { linear };
        let sq = g.iter().fold(I::default(), |s, &v| s + v * v);
        return Ok((x, -sq.sqrt().hi));
    }
    let matrix = Mat::from_fn(p, p, |i, j| a[i * p + j].mid());
    let (d, q) = eigh(&matrix).map_err(|_| DesignError::Numerical)?;
    if !all_finite(&d) || !q.is_finite() {
        return Err(DesignError::Numerical);
    }
    let mut h = q.tmatvec(&linear);
    h.iter_mut().for_each(|v| *v *= -0.5);
    let base = (-d[0]).max(0.);
    let scale = d[0].abs().max(d[p - 1].abs()).max(norm(&h));
    let tol = 16. * f64::EPSILON * p as f64 * scale;
    let mut y = vec![0.; p];
    let mut singular = false;
    for i in 0..p {
        if d[i] + base <= tol {
            singular |= h[i].abs() > tol;
        } else {
            y[i] = h[i] / (d[i] + base);
        }
    }
    let radius = norm(&y);
    let mut shift = base;
    if singular || radius > 1. {
        let (mut lo, mut hi) = (0_f64, norm(&h));
        for _ in 0..96 {
            let mid = lo.midpoint(hi);
            if mid == lo || mid == hi {
                break;
            }
            for i in 0..p {
                y[i] = h[i] / ((d[i] + base) + mid);
            }
            if norm(&y) > 1. {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        for i in 0..p {
            y[i] = h[i] / ((d[i] + base) + hi);
        }
        shift += hi;
    } else if base > 0. {
        y[0] = (1. - radius * radius).max(0.).sqrt().copysign(h[0]);
    }
    let x = q.matvec(&y);

    let mut residual = 0_f64;
    for i in 0..p {
        let mut row = I::default();
        for j in 0..p {
            let mut r = a[i * p + j];
            if i == j {
                r = r + I::at(shift);
            }
            for k in 0..p {
                r = r - I::at(q[(i, k)]) * (d[k] + shift).max(0.) * q[(j, k)];
            }
            row = row + I::at(r.magnitude());
        }
        if !row.finite() {
            return Err(DesignError::Numerical);
        }
        residual = residual.max(row.hi);
    }
    let tau = (I::at(shift) + I::at(residual)).hi;
    let mut constant = I::at(tau);
    let mut error = I::default();
    for i in 0..p {
        let mut kx = I::at(tau) * x[i];
        for j in 0..p {
            kx = kx + a[i * p + j] * x[j];
        }
        constant = constant + kx * x[i];
        let r = g[i] + kx * 2.;
        error = error + r * r;
    }
    let loss = constant + error.sqrt();
    if !loss.finite() {
        return Err(DesignError::Numerical);
    }
    Ok((x, -loss.hi))
}
