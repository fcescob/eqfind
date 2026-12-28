use super::super::{Expr, Mat, dot, finish, max_abs, median, solve};
use super::{PERIOD, Rotation, angles};
use eqfind_core::linalg::qr_complete;

#[derive(Clone, Copy)]
struct Frame {
    axis: usize,
    divide: bool,
    sine: bool,
}

impl Frame {
    fn angle(self, rot: &[Rotation], gain: f64, value: f64, normalized: f64) -> Option<[f64; 2]> {
        let mut found = [0.; 2];
        let mut len = 0;
        for [lo, hi] in angles(normalized, 1., 1.) {
            let arc = if self.sine { [PERIOD / 4 - hi, PERIOD / 4 - lo] } else { [lo, hi] };
            for bin in rot {
                let mut hit = |t: f64| {
                    let y = if self.sine { t.sin() } else { t.cos() };
                    let pred = if self.divide { y / gain } else { y * gain };
                    if pred != value {
                        return false;
                    }
                    if len == 2 {
                        return true;
                    }
                    found[len] = t;
                    len += 1;
                    false
                };
                if bin.sweep(arc, |t, _| hit(t)) || self.sine && bin.sweep([-arc[1], -arc[0]], |t, _| hit(-t)) {
                    return None;
                }
            }
        }
        (len > 0).then_some(found)
    }

    fn read(self, x: &Mat, y: &[f64], z: &[f64], rot: &[Rotation], rows: &[usize]) -> Option<Expr> {
        let d = x.cols();
        let m = 2 * d + 3;
        let mut hits = Vec::with_capacity(m);
        let mut pairs = Vec::new();
        for &i in rows {
            if let Some(t) = self.angle(rot, x.row(i).get(self.axis).copied().unwrap_or(1.), y[i], z[i]) {
                if t[1] == 0. {
                    hits.push((i, t));
                    if hits.len() == m {
                        break;
                    }
                } else {
                    pairs.push((i, t));
                }
            }
        }
        let count = m - hits.len();
        if count > 12 || pairs.len() < count {
            return None;
        }
        hits.extend_from_slice(&pairs[..count]);
        let mut choices = vec![[0.; 2]; m];
        let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        let symbol = |j| if j == d { Expr::one() } else { Expr::sym(j) };
        for (transform, link) in [
            ((|t: f64| t.abs().ln()) as fn(f64) -> f64, (|x: Expr| x.abs().log()) as fn(Expr) -> Expr),
            (|t| t.abs().sqrt(), |x| x.abs().sqrt()),
            (f64::sin, |x| x.sin()),
            (f64::cos, |x| x.cos()),
            (|t| t * t, |x| x.powi(2)),
        ] {
            let mut f = Mat::filled(m, 2 * d + 1, 1.);
            for (p, &(i, _)) in hits.iter().enumerate() {
                let row = f.row_mut(p);
                row[..d].copy_from_slice(x.row(i));
                for (u, &t) in row[d..2 * d].iter_mut().zip(x.row(i)) {
                    *u = transform(t);
                }
            }
            if !f.is_finite() {
                continue;
            }
            let contrast = qr_complete(&f).0.t();
            let test = [contrast.row(f.cols()), contrast.row(f.cols() + 1)];
            for a in 0..=d {
                for b in 0..=d {
                    if a == b && a != d {
                        continue;
                    }
                    let argument = |r: &[f64]| r.get(a).copied().unwrap_or(1.) / r.get(b).copied().unwrap_or(1.);
                    for (dst, &(i, t)) in choices.iter_mut().zip(&hits) {
                        let scale = argument(x.row(i));
                        *dst = t.map(|angle| if self.sine { angle / scale } else { (angle / scale).abs() });
                    }
                    let Some(target) = interpolate(&choices, count, test) else { continue };
                    let tol = 1e-9 * max_abs(&target);
                    let Some(mut beta) = solve(&mut f.clone(), &target) else { continue };
                    if f.row_iter().zip(&target).any(|(r, t)| (dot(r, &beta) - t).abs() > tol) {
                        continue;
                    }
                    let mut jac = Mat::zeros(y.len(), beta.len());
                    let mut residual = vec![0.; y.len()];
                    let mut ready = false;
                    for _ in 0..4 {
                        let mut valid = true;
                        for (i, row) in x.row_iter().enumerate() {
                            let v = jac.row_mut(i);
                            let scale = argument(row);
                            for j in 0..d {
                                v[j] = row[j] * scale;
                                v[j + d] = transform(row[j]) * scale;
                            }
                            v[2 * d] = scale;
                            let (s, c) = dot(v, &beta).sin_cos();
                            let (pred, slope) = if self.sine { (s, c) } else { (c, -s) };
                            residual[i] = z[i] - pred;
                            if residual[i].abs() > 1e-4 {
                                valid = false;
                                break;
                            }
                            for t in v {
                                *t *= slope;
                            }
                        }
                        if !valid {
                            break;
                        }
                        let Some(step) = solve(&mut jac, &residual) else { break };
                        for (c, v) in beta.iter_mut().zip(step) {
                            *c += v;
                        }
                        ready = true;
                        if max_abs(&residual) < 1e-12 {
                            break;
                        }
                    }
                    if !ready {
                        continue;
                    }
                    for snap in [true, false] {
                        let law = finish(x, y, size, |num| {
                            let form = Expr::sum(beta.iter().enumerate().filter_map(|(j, &c)| {
                                let c = if snap && (c - c.round()).abs() < 1e-8 { c.round() } else { c };
                                (c != 0.).then(|| {
                                    num(c)
                                        * if j < d {
                                            symbol(j)
                                        } else if j < 2 * d {
                                            link(symbol(j - d))
                                        } else {
                                            Expr::one()
                                        }
                                })
                            }));
                            let angle = symbol(a) * form / symbol(b);
                            let v = if self.sine { angle.sin() } else { angle.cos() };
                            if self.divide { v / symbol(self.axis) } else { v * symbol(self.axis) }
                        });
                        if law.is_some() {
                            return law;
                        }
                    }
                }
            }
        }
        None
    }
}

fn interpolate(choices: &[[f64; 2]], count: usize, test: [&[f64]; 2]) -> Option<Vec<f64>> {
    let m = choices.len();
    let mut origin = [0.; 2];
    let mut diff = [[0.; 2]; 12];
    let mut size = 0f64;
    for (i, &[a, b]) in choices.iter().enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        size = size.max(a.abs()).max(b.abs());
        for k in 0..2 {
            origin[k] += test[k][i] * a;
            if i >= m - count {
                diff[i - (m - count)][k] = test[k][i] * (b - a);
            }
        }
    }
    for step in 0usize..1 << count {
        let mask = step ^ (step >> 1);
        if step != 0 {
            let j = step.trailing_zeros() as usize;
            let dir = if mask & (1 << j) != 0 { 1. } else { -1. };
            origin[0] += dir * diff[j][0];
            origin[1] += dir * diff[j][1];
        }
        if origin.iter().all(|u| u.abs() <= 1e-9 * size) {
            return Some(choices.iter().enumerate().map(|(i, c)| if i < m - count { c[0] } else { c[(mask >> (i - (m - count))) & 1] }).collect());
        }
    }
    None
}

pub(in super::super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 128 || d > 6 {
        return None;
    }
    let mut z = vec![0.; n];
    let mut rows = Vec::with_capacity(n);
    let mut rot = Vec::new();
    for axis in 0..=d {
        for divide in [true, false] {
            if !divide && axis == d {
                continue;
            }
            let mut peak = 0f64;
            rows.clear();
            let mut mass = 0.;
            for i in 0..n {
                let gain = x.row(i).get(axis).copied().unwrap_or(1.);
                let t = if divide { y[i] * gain } else { y[i] / gain };
                if !(t.abs() <= 1. + 2. * f64::EPSILON) {
                    mass = f64::INFINITY;
                    break;
                }
                z[i] = t;
                peak = peak.max(t.abs());
                mass += t * t;
                if t.abs() < 0.45 && t != 0. {
                    rows.push(i);
                }
            }
            if peak < 0.99 || (mass / n as f64 - 0.5).abs() > 0.12 || rows.len() < 2 * d + 3 {
                continue;
            }
            rows.sort_unstable_by(|&i, &j| z[i].abs().total_cmp(&z[j].abs()));
            rows.truncate(80);
            if rot.is_empty() {
                rot.extend((0..36).map(Rotation::new));
            }
            for end in [13, 23, 36] {
                for sine in [true, false] {
                    if let Some(law) = (Frame { axis, divide, sine }).read(x, y, &z, &rot[..end], &rows) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    #[test]
    fn signed_loads_and_transformed_phases_transfer_to_longer_turns() {
        let draw = |seed, a, b| Mat::from_vec(400, 4, Generator::new(seed).uniform_vec(a, b, 1600));
        let x = draw(715, 86., 460.);
        let outer = Columns::new(&draw(2901, 510., 940.));
        for text in ["sin(x1*(2.3*x0+0.481*log(x1)-1.4*x2+4)/x3)/x2", "x1*cos((x0+2.7*x3-1.6*log(x1)-0.58)*x2/x0)"] {
            let f = parse(text).unwrap();
            let mut y = Columns::new(&x).eval(&f);
            let law = propose(&x, &y).unwrap_or_else(|| panic!("no loaded phase for {f}"));
            assert!(fvu(&outer.eval(&law), &outer.eval(&f)).unwrap() < 1e-16, "{law}");
            y[21] = -y[21];
            assert!(propose(&x, &y).is_none());
        }
    }
}
