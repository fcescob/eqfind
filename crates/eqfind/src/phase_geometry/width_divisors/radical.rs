use super::super::trial::{Effort, Stop, rehearsed};
use super::{Data, Expr, Mat, dot, linear, median, norm, num};

fn index(i: usize, j: usize) -> usize {
    let hi = i.max(j);
    hi * (hi + 1) / 2 + i.min(j)
}

fn root(q: &[f64], d: usize) -> Option<Vec<f64>> {
    let j = (0..d).max_by(|&a, &b| q[index(a, a)].total_cmp(&q[index(b, b)]))?;
    let v = q[index(j, j)].sqrt();
    if !v.is_normal() {
        return None;
    }
    Some((0..d).map(|i| if i == j { v } else { q[index(i, j)] / (2. * v) }).collect())
}

struct Lift<'a> {
    basis: &'a [usize],
    t: usize,
    shift: f64,
    top: Vec<f64>,
    cross: Vec<f64>,
    bot: Vec<f64>,
}

impl Lift<'_> {
    fn expr(&self) -> Expr {
        let form = |c: &[f64]| linear(c, |i| if i == 0 { Expr::one() } else { Expr::sym(self.basis[i - 1]) });
        (form(&self.top) + (Expr::sym(self.t) + num(self.shift)).sqrt() * form(&self.cross)) / form(&self.bot)
    }
}

fn recover<'a>(x: &Mat, z: &[f64], scale: f64, basis: &'a [usize], t: usize) -> Option<Lift<'a>> {
    rehearsed(|effort| profile(x, z, scale, basis, t, effort))
}

fn profile<'a>(x: &Mat, z: &[f64], scale: f64, basis: &'a [usize], t: usize, effort: Effort) -> Result<Lift<'a>, Stop> {
    let d = basis.len() + 1;
    let m = d * (d + 1) / 2;
    let n = x.rows();
    if n < 3 * 4 * m {
        return Err(Stop::Reject);
    }
    let (lo, hi) = x.col_iter(t).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let mut shift = -lo + 0.01 * (hi - lo);
    let mut q = Mat::zeros(n, m);
    let mut b = Vec::with_capacity(n);
    for i in 0..n {
        let r = x.row(i);
        let w = (z[i] + scale).recip();
        b.push(w * z[i]);
        q[(i, 0)] = w;
        for (j, &axis) in basis.iter().enumerate() {
            q[(i, index(j + 1, 0))] = w * r[axis];
            for (k, &other) in basis[..=j].iter().enumerate() {
                q[(i, index(j + 1, k + 1))] = w * r[axis] * r[other];
            }
        }
    }
    let mut p = vec![0.; 4 * m];
    let mut a = Mat::zeros(n, 4 * m - 1);
    let mut err = vec![0.; n];
    let size = norm(&b);
    for step in 0..12 {
        if step == 1 {
            a = Mat::zeros(n, 4 * m);
        }
        for i in 0..n {
            let s = (x[(i, t)] + shift).sqrt();
            let row = a.row_mut(i);
            let mut grad = 0.;
            for (j, &v) in q.row(i).iter().enumerate() {
                row[j] = v;
                row[m + j] = s * v;
                row[2 * m + j] = s * s * v;
                if j > 0 {
                    row[3 * m + j - 1] = -z[i] * v;
                }
                grad += v * (p[m + j] / (2. * s) + p[2 * m + j]);
            }
            err[i] = b[i] - dot(&row[..4 * m - 1], &p[..4 * m - 1]);
            if step > 0 {
                row[4 * m - 1] = grad;
            }
        }
        let loss = norm(&err) / size;
        if effort == Effort::Trial && loss < 1e-6 {
            return Err(Stop::Unsure);
        }
        if loss < 1e-10 {
            break;
        }
        if step > 0 && effort.above(loss, 0.15)? || step == 11 {
            return Err(Stop::Reject);
        }
        let delta = effort.solve(&mut a, &err)?;
        let mut gain = 1.;
        if step > 0 {
            let h = delta[4 * m - 1];
            if h < -0.9 * (lo + shift) {
                gain = -0.9 * (lo + shift) / h;
            }
            shift += gain * h;
            if effort.above(shift + lo, 4. * (hi - lo))? {
                return Err(Stop::Reject);
            }
        }
        for (a, v) in p.iter_mut().zip(delta) {
            *a += gain * v;
        }
    }
    split(&mut p, shift, basis, t).ok_or(Stop::Reject)
}

fn split<'a>(p: &mut [f64], shift: f64, basis: &'a [usize], t: usize) -> Option<Lift<'a>> {
    let d = basis.len() + 1;
    let m = d * (d + 1) / 2;
    let mut top = root(&p[..m], d)?;
    let mut cross = root(&p[2 * m..3 * m], d)?;
    p[3 * m - 1] = 1.;
    let mut bot = root(&p[3 * m - 1..], d)?;
    let mut agreement = 0.;
    for i in 0..d {
        for j in 0..=i {
            agreement += p[m + index(i, j)] * (top[i] * cross[j] + top[j] * cross[i]);
        }
    }
    let unit = bot[1..].iter().map(|v| v.abs()).fold(0., f64::max);
    if unit < 1e-6 {
        return None;
    }
    for c in top.iter_mut().chain(&mut bot) {
        *c /= unit;
    }
    for c in &mut cross {
        *c *= agreement.signum() / unit;
    }
    Some(Lift { basis, t, shift, top, cross, bot })
}

fn exterior(x: &Mat, j: usize, residual: &[f64]) -> bool {
    let (mut n, mut u, mut v, mut uu, mut uv) = (0., 0., 0., 0., 0.);
    for (t, &r) in x.col_iter(j).zip(residual) {
        if t == 0. {
            return false;
        }
        if r == 0. {
            continue;
        }
        let a = t.abs().ln();
        let b = r.abs().ln();
        n += 1.;
        u += a;
        v += b;
        uu += a * a;
        uv += a * b;
    }
    let slope = (n * uv - u * v) / (n * uu - u * u);
    (0.6..3.4).contains(&slope)
}

pub(super) fn search(data: &Data<'_>) -> Option<Expr> {
    let x = data.x;
    let d = x.cols();
    let mut residual = vec![0.; x.rows()];
    for trend in (0..d).map(Some).chain([None]) {
        for sign in [1., -1.] {
            if trend.is_none() && sign < 0. {
                continue;
            }
            let mut side = 0.;
            for (i, v) in residual.iter_mut().enumerate() {
                *v = data.y[i] - sign * trend.map_or(0., |j| x[(i, j)]);
                if side == 0. && *v != 0. {
                    side = v.signum();
                }
            }
            if side == 0. || residual.iter().any(|v| side * v < 0.) {
                continue;
            }
            for gain in 0..d {
                if Some(gain) == trend || !exterior(x, gain, &residual) {
                    continue;
                }
                let z: Vec<_> = residual.iter().zip(x.col_iter(gain)).map(|(v, a)| side * v / a.powi(2)).collect();
                let scale = median(&z);
                if !scale.is_normal() {
                    continue;
                }
                for t in 0..d {
                    if t == gain || Some(t) == trend {
                        continue;
                    }
                    let basis: Vec<_> = (0..d).filter(|&j| j != gain && Some(j) != trend && j != t).collect();
                    if let Some(lift) = recover(x, &z, scale, &basis, t)
                        && let Some(law) =
                            data.check(num(sign) * trend.map_or_else(Expr::zero, Expr::sym) + num(side) * (Expr::sym(gain) * lift.expr()).powi(2))
                    {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}
