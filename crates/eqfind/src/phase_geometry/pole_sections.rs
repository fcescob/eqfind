use super::affine_cauchy::{background, linear_phases};
use super::trial::{CLOSED, Effort, Stop, rehearsed};
use super::{Atom, Expr, Mat, all_finite, axpy, dot, finish, max_abs, median, solve, with_trend};

struct Table<'a> {
    x: &'a Mat,
    y: &'a [f64],
    size: f64,
}

struct Fit {
    a: Vec<f64>,
    h: Vec<f64>,
    g: f64,
    rates: Vec<f64>,
    clock: Clock,
    level: f64,
}

#[derive(Clone, Copy)]
struct Envelope<'a> {
    bypass: &'a [f64],
    h: &'a [f64],
    power: i32,
    drive: Option<(usize, f64)>,
    gain: f64,
}

#[derive(Clone, Copy)]
enum Clock {
    Lines(Option<Atom>, usize, usize),
    Quotient(Atom, usize, usize),
    Factors(Atom, usize, usize),
}

impl Clock {
    fn phase(self, row: &[f64], p: &[f64]) -> (f64, [f64; 4]) {
        let basis = match self {
            Self::Lines(factor, i, j) => {
                let q = factor.map_or(1., |a| a.value(row));
                [q * row.get(i).copied().unwrap_or(1.), q * row.get(j).copied().unwrap_or(1.), 1., 0.]
            }
            Self::Quotient(den, i, j) => {
                let q = den.value(row).recip();
                [q * row[i], q * row[j], q * row[i] * row[j], q]
            }
            Self::Factors(den, i, j) => {
                let (u, v, d) = (row[i] + p[0], row[j] + p[1], den.value(row));
                return (p[2] * u * v / d, [p[2] * v / d, p[2] * u / d, u * v / d, 0.]);
            }
        };
        (dot(&basis[..p.len()], p), basis)
    }

    fn expr(self, d: usize, p: &[f64], num: fn(f64) -> Expr) -> Expr {
        let x = |i| if i == d { Expr::one() } else { Expr::sym(i) };
        let (a, b, c) = (p[0], p[1], p[2]);
        match self {
            Self::Lines(factor, i, j) => {
                let mut t = num(a) * x(i) + num(b) * x(j);
                if let Some(q) = factor {
                    t = q.expr() * t;
                }
                if c.abs() > 1e-12 {
                    t = t + num(c);
                }
                t
            }
            Self::Quotient(den, i, j) => (num(a) * x(i) + num(b) * x(j) + num(c) * x(i) * x(j) + num(p[3])) / den.expr(),
            Self::Factors(den, i, j) => num(c) * (x(i) + num(a)) * (x(j) + num(b)) / den.expr(),
        }
    }
}

fn affine(row: &[f64], b: &[f64]) -> f64 {
    b.split_last().map_or(0., |(&c, slopes)| c + dot(row, slopes))
}

fn magnitude(v: &[f64]) -> f64 {
    median(&v.iter().map(|t| t.abs()).collect::<Vec<_>>())
}

fn tails(v: &[f64], gain: f64) -> bool {
    let n = v.iter().filter(|t| t.abs() > 6. * gain).count();
    gain.is_normal() && n * 36 >= v.len() && n * 3 <= v.len() && all_finite(v)
}

impl Table<'_> {
    fn refine(&self, env: Envelope<'_>, mut clock: Clock, initial: &[f64], section: &[usize], effort: Effort) -> Result<Fit, Stop> {
        let (x, y) = (self.x, self.y);
        let mut a = env.bypass.to_vec();
        let mut h = env.h.to_vec();
        let mut g = env.gain;
        let mut rates = initial.to_vec();
        let p = env.power;
        let level = if p == 0 { 1. } else { median(&x.row_iter().map(|r| affine(r, &h).abs()).collect::<Vec<_>>()) };
        let floor = 0.1 * g * level.powi(p);
        let m = a.len() + h.len();
        let (mut miss, mut open) = (0_f64, 0_f64);
        for rows in [section, &[][..]].into_iter().skip(usize::from(section.is_empty())) {
            let n = if rows.is_empty() { x.rows() } else { rows.len() };
            let mut jac = Mat::zeros(n, m + 1 + rates.len());
            let mut rhs = vec![0.; n];
            for k in 0..10 {
                (miss, open) = (0., 0.);
                for (j, r) in rhs.iter_mut().enumerate() {
                    let i = rows.get(j).copied().unwrap_or(j);
                    let row = x.row(i);
                    let v = env.drive.map_or(0., |(t, sign)| sign * row[t]);
                    let u = affine(row, &h);
                    let power = u.powi(p);
                    let e = y[i] - affine(row, &a) - power * v;
                    let amp = power * g;
                    let (theta, phi) = clock.phase(row, &rates);
                    let drift = if matches!(clock, Clock::Factors(..)) { 1. + theta.abs() } else { 1. };
                    let w = (drift * e.hypot(amp).max(floor)).recip();
                    let (s, c) = theta.sin_cos();
                    *r = w * (e * c - amp * s);
                    miss = miss.max((r.abs() / w) / (y[i].abs() + self.size));
                    open = open.max(c.abs());
                    let grad = jac.row_mut(j);
                    let line = |out: &mut [f64], mul| {
                        if let Some((bias, slopes)) = out.split_last_mut() {
                            *bias = mul;
                            for (b, t) in slopes.iter_mut().zip(row) {
                                *b = mul * t;
                            }
                        }
                    };
                    line(&mut grad[..a.len()], w * c);
                    if p != 0 {
                        line(&mut grad[a.len()..m], w * f64::from(p) * u.powi(p - 1) * (v * c + g * s));
                    }
                    grad[m] = w * power * s;
                    let slope = w * (e * s + amp * c);
                    for (t, b) in grad[m + 1..].iter_mut().zip(phi) {
                        *t = slope * b;
                    }
                }
                let err = max_abs(&rhs);
                if k > 0 && err < 2e-14 {
                    break;
                }
                if k >= 6 && effort.above(err, 0.1)? {
                    return Err(Stop::Reject);
                }
                let step = effort.solve(&mut jac, &rhs)?;
                axpy(1., &step[..a.len()], &mut a);
                axpy(1., &step[a.len()..m], &mut h);
                g += step[m];
                axpy(1., &step[m + 1..], &mut rates);
            }
            if !rows.is_empty()
                && let Clock::Quotient(den, i, j) = clock
            {
                let (a, b, c, h) = (rates[0], rates[1], rates[2], rates[3]);
                if c.is_normal() && (h - a * b / c).abs() <= 1e-12 * max_abs(&rates) {
                    clock = Clock::Factors(den, i, j);
                    rates.truncate(3);
                    rates.copy_from_slice(&[b / c, a / c, c]);
                }
            }
        }
        if effort == Effort::Trial {
            return Err(if miss > 1e-4 || open < CLOSED { Stop::Reject } else { Stop::Unsure });
        }
        Ok(Fit { a, h, g, rates, clock, level })
    }

    fn recover(&self, env: Envelope<'_>, clock: Clock, initial: &[f64], section: &[usize]) -> Option<Expr> {
        let x = self.x;
        let p = env.power;
        let Fit { a, h, g, rates, clock, level } = rehearsed(|effort| self.refine(env, clock, initial, section, effort))?;
        finish(x, self.y, self.size, |num| {
            let mut signal = num(g) * clock.expr(x.cols(), &rates, num).tan();
            if let Some((j, sign)) = env.drive {
                let line = with_trend(Expr::zero(), x, &h, level, num);
                let v = if sign < 0. { -Expr::sym(j) } else { Expr::sym(j) };
                signal = line.powi(i64::from(p)) * (v + signal);
            }
            with_trend(signal, x, &a, self.size, num)
        })
    }

    fn ridge(&self, drive: usize) -> Option<Expr> {
        let (x, y) = (self.x, self.y);
        let (n, d) = x.shape();
        let design = Mat::from_fn(n, 2 * d, |i, j| {
            let r = x.row(i);
            if j < d { r[j] } else { r[j - d] * r[drive] }
        });
        let (mut a, noise, mut residual) = background(&design, y)?;
        let width: Vec<_> = x.row_iter().map(|r| dot(r, &a[d..2 * d]).abs()).collect();
        let scale = noise / median(&width);
        let mut weighted = Mat::zeros(n, 2 * d + 1);
        for (i, e) in residual.iter_mut().enumerate() {
            let w = e.hypot(scale * width[i]).max(0.1 * noise).recip();
            let row = weighted.row_mut(i);
            row[2 * d] = w;
            for (p, t) in row.iter_mut().zip(design.row(i)) {
                *p = w * t;
            }
            *e *= w;
        }
        axpy(1., &solve(&mut weighted, &residual)?, &mut a);
        let mut h = a.split_off(d);
        a.push(h[d]);
        h[d] = 0.;
        self.divided(&a, &h, 1, (drive, 1.))
    }

    fn power(&self, drive: usize, root: &[f64], axis: usize) -> Option<Expr> {
        let x = self.x;
        let (n, d) = x.shape();
        let (line, noise, _) = background(&Mat::from_fn(n, 1, |i, _| x.row(i)[axis]), root)?;
        if noise > 0.12 * magnitude(root) {
            return None;
        }
        let mut h = vec![0.; d + 1];
        h[axis] = line[0];
        h[d] = line[1];
        self.divided(&[], &h, 3, (drive, 1.))
    }

    fn multiplicity(&self, work: &mut [f64]) -> Option<Expr> {
        let x = self.x;
        let n = x.rows() as f64;
        for (u, t) in work.iter_mut().zip(self.y) {
            *u = t.abs().ln();
        }
        let center = work.iter().sum::<f64>() / n;
        if !center.is_finite() {
            return None;
        }
        for u in &mut *work {
            *u -= center;
        }
        let yy = dot(work, work);
        let mut best = (0.50, 0, 0);
        for i in 0..x.cols() {
            let (mut sx, mut xx, mut xy) = (0., 0., 0.);
            for (v, t) in x.col_iter(i).zip(&*work) {
                let u = v.abs().ln();
                sx += u;
                xx += u * u;
                xy += u * t;
            }
            xx -= sx * sx / n;
            let p = (xy / xx).round();
            let r2 = xy * xy / (xx * yy);
            if (1. ..=8.).contains(&p) && r2 > best.0 {
                best = (r2, i, p as i32);
            }
        }
        let (_, axis, p) = best;
        if p == 0 {
            return None;
        }
        for ((u, t), v) in work.iter_mut().zip(self.y).zip(x.col_iter(axis)) {
            *u = t / v.powi(p);
        }
        if !all_finite(work) {
            return None;
        }
        let limit = 4. * magnitude(work);
        let (drive, _) = (0..x.cols())
            .map(|j| (j, correlation(x, Atom::Axis(j), work, limit)))
            .filter(|&(_, r)| r.is_finite() && r > 0.5)
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        for (u, v) in work.iter_mut().zip(x.col_iter(drive)) {
            *u /= v;
        }
        let scale = median(work);
        if !scale.is_normal() {
            return None;
        }
        let mut h = vec![0.; x.cols() + 1];
        h[axis] = scale.abs().powf(1. / f64::from(p));
        self.divided(&[], &h, p, (drive, scale.signum()))
    }

    fn divided(&self, bypass: &[f64], h: &[f64], power: i32, drive: (usize, f64)) -> Option<Expr> {
        let x = self.x;
        let (n, d) = x.shape();
        let z: Vec<_> = x.row_iter().zip(self.y).map(|(r, t)| (t - affine(r, bypass)) / affine(r, h).powi(power) - drive.1 * r[drive.0]).collect();
        let gain = magnitude(&z);
        if !tails(&z, gain) {
            return None;
        }
        let env = Envelope { bypass, h, power, drive: Some(drive), gain };
        if let Some(law) = linear_phases(x, &z, gain, true, |i, j, p| self.recover(env, Clock::Lines(None, i, j), &p, &[])).or_else(|| self.quotient(env, &z)) {
            return Some(law);
        }
        let mut order: Vec<_> = (0..n).collect();
        let m = (n / 5).clamp(48, 96);
        let mut design = Mat::zeros(m, d + 1);
        let mut values = vec![0.; m];
        let mut heights = vec![0.; n];
        for u in 0..d {
            for v in 0..=u {
                let q = Atom::Product(u, v);
                for (h, row) in heights.iter_mut().zip(x.row_iter()) {
                    *h = q.value(row).abs();
                }
                order.select_nth_unstable_by(m, |&i, &j| heights[i].total_cmp(&heights[j]));
                for (k, &i) in order[..m].iter().enumerate() {
                    let row = x.row(i);
                    let w = q.value(row);
                    values[k] = z[i];
                    let r = design.row_mut(k);
                    r[d] = w;
                    for (t, a) in r[..d].iter_mut().zip(row) {
                        *t = w * a;
                    }
                }
                if let Some(law) = linear_phases(&design, &values, gain, true, |i, j, p| self.recover(env, Clock::Lines(Some(q), i, j), &p, &order[..m])) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn quotient(&self, env: Envelope<'_>, residual: &[f64]) -> Option<Expr> {
        let x = self.x;
        let (n, d) = x.shape();
        if d < 4 {
            return None;
        }
        let angle: Vec<_> = residual.iter().map(|r| (r / env.gain).atan()).collect();
        let scale = x.col_norms();
        let norm = Mat::from_fn(n, d, |i, j| 1. + (x.row(i)[j] / scale[j]).powi(2) * n as f64);
        let m = (n / 6).clamp(48, 128);
        let mut order: Vec<_> = (0..n).collect();
        let mut priority = vec![0.; n];
        let mut den = vec![0.; n];
        let mut design = Mat::zeros(m, 3);
        let mut target = vec![0.; m];
        for i in 0..d {
            for j in 0..i {
                let divisor = Atom::Product(i, j);
                for (z, r) in den.iter_mut().zip(x.row_iter()) {
                    *z = divisor.value(r);
                }
                if den.iter().any(|t| !t.is_normal()) {
                    continue;
                }
                for u in (0..d).filter(|&u| u != i && u != j) {
                    for v in (0..u).filter(|&v| v != i && v != j) {
                        for k in 0..n {
                            let r = norm.row(k);
                            priority[k] = (r[u] * r[v]) / den[k].powi(2);
                        }
                        order.select_nth_unstable_by(m, |&k, &l| priority[k].total_cmp(&priority[l]));
                        let (mut xy, mut xx) = ([0.; 3], [0.; 3]);
                        for (k, &l) in order[..m].iter().enumerate() {
                            let r = x.row(l);
                            let features = [r[u], r[v], r[u] * r[v]];
                            design.row_mut(k).copy_from_slice(&features);
                            target[k] = den[l] * angle[l];
                            for t in 0..3 {
                                xy[t] += target[k] * features[t];
                                xx[t] += features[t] * features[t];
                            }
                        }
                        let score = (0..3).map(|k| xy[k] * xy[k] / xx[k]).sum::<f64>();
                        if score < 0.28 * dot(&target, &target) {
                            continue;
                        }
                        if let Some((rates, _, _)) = background(&design, &target)
                            && let Some(law) = self.recover(env, Clock::Quotient(divisor, u, v), &rates, &order[..m])
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

fn correlation(x: &Mat, feature: Atom, y: &[f64], limit: f64) -> f64 {
    let (mut sx, mut sy, mut xx, mut xy, mut yy) = (0., 0., 0., 0., 0.);
    for (r, t) in x.row_iter().zip(y) {
        let u = feature.value(r);
        let v = t.clamp(-limit, limit);
        sx += u;
        sy += v;
        xx += u * u;
        xy += u * v;
        yy += v * v;
    }
    let n = y.len() as f64;
    (n * xy - sx * sy).abs() / ((n * xx - sx * sx) * (n * yy - sy * sy)).sqrt()
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 96 || !(2..=9).contains(&d) || n != y.len() || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let size = magnitude(y);
    if !size.is_normal() {
        return None;
    }
    let table = Table { x, y, size };
    let mut root = vec![0.; n];
    let mut edge = (0.45, 0, 0);
    for i in 0..d {
        for j in 0..=i {
            let strength = correlation(x, Atom::Product(i, j), y, 4. * size);
            if strength > edge.0 {
                edge = (strength, i, j);
            }
        }
        for ((u, t), v) in root.iter_mut().zip(y).zip(x.col_iter(i)) {
            *u = (t / v).cbrt();
        }
        if !all_finite(&root) {
            continue;
        }
        let limit = 4. * magnitude(&root);
        for j in 0..d {
            if correlation(x, Atom::Axis(j), &root, limit) > 0.85
                && let Some(law) = table.power(i, &root, j)
            {
                return Some(law);
            }
        }
    }
    if edge.0 > 0.45 {
        if let Some(law) = table.ridge(edge.1) {
            return Some(law);
        }
        if edge.2 != edge.1
            && let Some(law) = table.ridge(edge.2)
        {
            return Some(law);
        }
    }
    if let Some(law) = table.multiplicity(&mut root) {
        return Some(law);
    }
    if d < 4 {
        return None;
    }
    let (a, gain, residual) = background(x, y)?;
    if !tails(&residual, gain) {
        return None;
    }
    table.quotient(Envelope { bypass: &a, h: &[], power: 0, drive: None, gain }, &residual)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(formula: &str) {
        let draw = |seed, width: f64| Mat::from_vec(384, 7, Generator::new(seed).uniform_vec(-width, width, 384 * 7));
        let train = draw(182, 7.);
        let truth = parse(formula).unwrap();
        let mut y = Columns::new(&train).eval(&truth);
        let law = propose(&train, &y).unwrap_or_else(|| panic!("lost {formula}"));
        let test = Columns::new(&draw(279, 12.));
        let e = fvu(&test.eval(&law), &test.eval(&truth)).unwrap();
        assert!(e < 1e-17, "{law}: FVU {e}");
        y[245] += 0.3 * magnitude(&y);
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn signed_root_and_compressed_product() {
        transfer("(1.13+0.36*x6)**3*(x2-0.09*tan(x3*x1*(0.62*x4-3.1)+0.4))");
    }

    #[test]
    fn log_multiplicity_with_even_powers_and_reversed_drive() {
        transfer("1.44*x5**2*(x1-0.64*tan(0.73*x0*x2*x4+0.22))");
        transfer("0.81*x0**4*(-x3+0.47*tan(1.36*x1-1.09*x6+0.19))");
    }

    #[test]
    fn crossing_affine_envelope() {
        transfer("2.8-0.8*x4+(1.6*x2-0.9*x6)*(x2+0.72*tan(2.42*x0-1.37*x5+0.23))");
    }

    #[test]
    fn shifted_bilinear_over_a_pole_pair() {
        transfer("1.71*x6-0.39*x2+2.2-0.84*tan(0.61*(x0+2.1)*(x5-1.3)/(x3*x4))");
        transfer("x0+1.4*tan((0.55*x4*x2+0.9*x2-1.6*x4+3.1)/(x5*x1))");
    }

    #[test]
    fn envelope_order_does_not_determine_the_clock() {
        transfer("(0.47*x4-0.8)**3*(x1+0.07*tan(1.38*x5+2.17*x2-0.51))");
        transfer("0.3*x3+(1.95*x0-0.7*x5)*(x0-0.64*tan(x2*x4*(0.39*x1+0.71)))");
    }
}
