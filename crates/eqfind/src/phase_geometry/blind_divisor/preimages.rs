use super::super::{Expr, Mat, PI, dot, finish, solve};

fn short(lo: f64, hi: f64) -> Option<f64> {
    let mut power = 10_f64.powf(-lo.log10().floor());
    for _ in 0..6 {
        let t = (lo * power).ceil() / power;
        if t >= lo && t <= hi {
            return Some(t);
        }
        power *= 10.;
    }
    None
}

struct Lift {
    index: usize,
    values: [f64; 4],
    len: usize,
}

fn inverse(index: usize, y: f64, scale: f64, gain: f64) -> Option<Lift> {
    let s = (y / scale).ln() / gain;
    if s.abs() > 0.85 {
        return None;
    }
    let base = s.asin();
    let mut lift = Lift { index, values: [base; 4], len: 1 };
    for k in 1..=1024 {
        let angle = if k % 2 == 0 { base } else { -base };
        for turn in [k, -k] {
            let t = f64::from(turn);
            let p = t.mul_add(PI, angle + t * 1.2246467991473532e-16);
            if [p, p.next_up(), p.next_down()].into_iter().any(|a| scale * (gain * a.sin()).exp() == y) {
                if lift.len == lift.values.len() {
                    return None;
                }
                lift.values[lift.len] = p;
                lift.len += 1;
            }
        }
    }
    Some(lift)
}

struct Roles {
    bypass: usize,
    carrier: usize,
    split: usize,
}

impl Roles {
    fn free(&self, d: usize) -> impl Iterator<Item = usize> {
        (0..d).filter(|&j| j != self.bypass && j != self.carrier && j != self.split)
    }

    fn features(&self, x: &[f64], row: &mut [f64]) {
        let v = x[self.carrier];
        let w = v * x[self.split];
        row[..4].copy_from_slice(&[1., x[self.bypass], v, w]);
        for (pair, j) in row[4..].as_chunks_mut::<2>().0.iter_mut().zip(self.free(x.len())) {
            pair[0] = v * x[j];
            pair[1] = w * x[j];
        }
    }

    fn expression(&self, d: usize, b: &[f64], num: fn(f64) -> Expr) -> Expr {
        let pairs = b[2..].as_chunks::<2>().0;
        let pivot = pairs.iter().max_by(|a, b| a[1].abs().total_cmp(&b[1].abs())).unwrap();
        let shift = pivot[0] / pivot[1];
        let block = |k: usize| {
            let mut s = num(b[2 + k]);
            for (pair, j) in pairs[1..].iter().zip(self.free(d)) {
                s = s + num(pair[k]) * Expr::sym(j);
            }
            s
        };
        let z = Expr::sym(self.split);
        let product = if shift.is_finite() && pairs.iter().all(|p| (p[0] - shift * p[1]).abs() <= 1e-14 * p[0].abs().max(1.)) {
            (z + num(shift)) * block(1)
        } else {
            block(0) + z * block(1)
        };
        num(b[0]) + num(b[1]) * Expr::sym(self.bypass) + Expr::sym(self.carrier) * product
    }
}

struct Problem<'a> {
    x: &'a Mat,
    y: &'a [f64],
    gain: f64,
    scale: f64,
    lifts: Vec<Lift>,
    choices: Mat,
}

impl Problem<'_> {
    fn polish(&self, roles: &Roles, mut b: Vec<f64>) -> Option<Expr> {
        let mut a = Mat::zeros(self.y.len(), b.len());
        let mut err = vec![0.; self.y.len()];
        for _ in 0..3 {
            for (i, v) in err.iter_mut().enumerate() {
                let r = a.row_mut(i);
                roles.features(self.x.row(i), r);
                let (s, c) = dot(&b, r).sin_cos();
                *v = (self.y[i] / self.scale).ln() / self.gain - s;
                if v.abs() > 1e-3 {
                    return None;
                }
                for t in r {
                    *t *= c;
                }
            }
            for (t, step) in b.iter_mut().zip(solve(&mut a, &err)?) {
                *t += step;
            }
        }
        for t in &mut b {
            if t.abs() < 1e-13 {
                *t = 0.;
            }
        }
        finish(self.x, self.y, self.scale.abs(), |num| num(self.scale) * (num(self.gain) * roles.expression(self.x.cols(), &b, num).sin()).exp())
    }

    fn interpolate(&self, roles: &Roles) -> Option<Expr> {
        let m = self.choices.cols();
        let mut a = Mat::zeros(m, m);
        for (i, row) in self.lifts[..m].iter().enumerate() {
            roles.features(self.x.row(row.index), a.row_mut(i));
        }
        let mut v = vec![0.; m];
        let test = &self.lifts[m];
        roles.features(self.x.row(test.index), &mut v);
        let weights = solve(&mut a.t(), &v)?;
        for b in self.choices.row_iter() {
            let predicted = dot(b, &weights);
            if test.values[..test.len].iter().any(|&t| (predicted - t).abs() < 1e-5)
                && let Some(coef) = solve(&mut a.clone(), b)
                && let Some(expr) = self.polish(roles, coef)
            {
                return Some(expr);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if d < 3 || y.len() < 128 {
        return None;
    }
    let sign = y[0].signum();
    let (lo, hi) = y.iter().fold((f64::INFINITY, 0_f64), |(lo, hi), &v| (lo.min(sign * v), hi.max(sign * v)));
    if lo <= 0. || hi <= lo {
        return None;
    }
    let half = 0.5 * (hi / lo).ln();
    let gain = short(half, half * 1.002)?;
    let scale = sign * short(hi / gain.exp(), lo * gain.exp())?;
    let edge = (0.9 * gain).exp();
    let low = scale.abs() / edge;
    let high = scale.abs() * edge;
    if [y.iter().filter(|v| v.abs() < low).count(), y.iter().filter(|v| v.abs() > high).count()].into_iter().min()? < y.len() / 12 {
        return None;
    }
    let mut lifts: Vec<_> = y.iter().enumerate().filter_map(|(i, &v)| inverse(i, v, scale, gain)).collect();
    let m = 2 * d - 2;
    if lifts.len() <= m {
        return None;
    }
    lifts.sort_unstable_by_key(|r| r.len);
    let count = lifts[..m].iter().map(|r| r.len).product::<usize>();
    if count * d * (d - 1) * (d - 2) > 3_000_000 {
        return None;
    }
    let mut choices = Mat::zeros(count, m);
    for i in 0..count {
        let mut code = i;
        for (t, r) in choices.row_mut(i).iter_mut().zip(&lifts) {
            *t = r.values[code % r.len];
            code /= r.len;
        }
    }
    let problem = Problem { x, y, gain, scale, lifts, choices };
    for bypass in 0..d {
        for carrier in 0..d {
            for split in 0..d {
                if bypass != carrier
                    && bypass != split
                    && split != carrier
                    && let Some(law) = problem.interpolate(&Roles { bypass, carrier, split })
                {
                    return Some(law);
                }
            }
        }
    }
    None
}
