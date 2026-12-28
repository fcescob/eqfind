use super::{Atom, Expr, Mat, PI, dot, finish, fit, max_abs, median, solve, with_trend};

fn decimal(t: f64) -> f64 {
    let mut scale = 1.;
    for _ in 0..=9 {
        let v = (t * scale).round() / scale;
        if (v - t).abs() <= 1e-11 * t.abs().max(1.) {
            return v;
        }
        scale *= 10.;
    }
    t
}

fn affine(x: &Mat, rows: &[usize], y: &[f64]) -> Option<Vec<f64>> {
    let d = x.cols();
    let mut a = Mat::zeros(rows.len(), d + 1);
    for (j, &i) in rows.iter().enumerate() {
        a.row_mut(j)[..d].copy_from_slice(x.row(i));
        a[(j, d)] = 1.;
    }
    solve(&mut a, y)
}

fn line(row: &[f64], beta: &[f64]) -> f64 {
    dot(row, &beta[..row.len()]) + beta[row.len()]
}

fn exponential(x: &Mat, y: &[f64], threshold: f64) -> Option<Expr> {
    let sign = y.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()))?.signum();
    let rows: Vec<_> = (0..y.len()).filter(|&i| sign * y[i] > threshold).collect();
    let d = x.cols();
    if rows.len() < d * (3 * d + 3) / 2 + 8 {
        return None;
    }
    let mut terms = Vec::new();
    for i in 0..d {
        terms.push(Atom::Axis(i));
        for j in 0..=i {
            terms.push(Atom::Product(i, j));
        }
        if x.col_iter(i).all(|v| v != 0.) {
            terms.push(Atom::Inverse(i));
            for j in 0..d {
                if j != i {
                    terms.push(Atom::Ratio(j, i));
                }
            }
        }
    }
    let design = |terms: &[Atom]| {
        let mut a = Mat::zeros(rows.len(), terms.len() + 1);
        for (j, &i) in rows.iter().enumerate() {
            for (p, t) in a.row_mut(j).iter_mut().zip(terms) {
                *p = t.value(x.row(i));
            }
            a[(j, terms.len())] = 1.;
        }
        a
    };
    let mut rhs: Vec<_> = rows.iter().map(|&i| y[i].abs().ln()).collect();
    let mut a = design(&terms);
    let norms = a.col_norms();
    let full = solve(&mut a, &rhs)?;
    let cutoff = 1e-7 * (rows.len() as f64).sqrt();
    let mut j = 0;
    terms.retain(|_| {
        let keep = full[j].abs() * norms[j] > cutoff;
        j += 1;
        keep
    });
    if terms.is_empty() || terms.len() > d + 2 {
        return None;
    }
    let at = |row: &[f64], coef: &[f64]| terms.iter().zip(coef).fold(coef[terms.len()], |p, (&t, c)| p + c * t.value(row));
    let seed = solve(&mut design(&terms), &rhs)?;
    let quiet: Vec<_> = (0..y.len()).filter(|&i| at(x.row(i), &seed) <= 0.).collect();
    if quiet.len() < 3 * (d + 1) {
        return None;
    }
    let lower: Vec<_> = quiet.iter().map(|&i| y[i] - sign * at(x.row(i), &seed).exp()).collect();
    let mut beta = affine(x, &quiet, &lower)?;
    for (&i, t) in rows.iter().zip(&mut rhs) {
        *t = (sign * (y[i] - line(x.row(i), &beta))).ln();
    }
    let mut coef = solve(&mut design(&terms), &rhs)?;
    for t in coef.iter_mut().chain(&mut beta) {
        *t = decimal(*t);
    }
    if !x.row_iter().zip(y).all(|(row, &v)| {
        let p = sign * at(row, &coef).exp() + line(row, &beta);
        (p - v).abs() <= 1e-11 * (1. + v.abs())
    }) {
        return None;
    }
    let gain = sign * decimal(coef[terms.len()].exp());
    finish(x, y, max_abs(&lower), |num| {
        let phase = terms.iter().zip(&coef).fold(Expr::zero(), |p, (&t, &c)| p + num(c) * t.expr());
        with_trend(num(gain) * phase.exp(), x, &beta, max_abs(&lower), num)
    })
}

#[derive(Clone, Copy)]
struct Clock {
    axes: [usize; 5],
    base: f64,
}

impl Clock {
    fn vars(self, row: &[f64]) -> [f64; 5] {
        self.axes.map(|i| row[i])
    }

    fn seed(self, x: &Mat, tail: &[usize], rhs: &[f64]) -> Option<[f64; 5]> {
        let mut a = Mat::zeros(tail.len(), 7);
        for (j, &i) in tail.iter().enumerate() {
            let [_, b, c, h, g] = self.vars(x.row(i));
            a.row_mut(j).copy_from_slice(&[1., c, b * c, c / g, b * c / g, h / g, b * h / g]);
        }
        let p = solve(&mut a, rhs)?;
        let (u, v, w, s) = (p[1] / p[2], p[2], p[4] / p[2], p[6]);
        if ![u, v, w, s].iter().all(|t| t.is_finite()) {
            return None;
        }
        for (&i, &z) in tail.iter().zip(rhs) {
            let [_, b, c, h, g] = self.vars(x.row(i));
            if (p[0] + (b + u) * (v * c * (g + w) + s * h) / g - z).abs() > 0.001 {
                return None;
            }
        }
        Some([u, v, w, s, p[0].exp()])
    }

    fn recover(self, x: &Mat, y: &[f64], sign: f64, [u, v, w, s, product]: [f64; 5]) -> Option<Expr> {
        let mut clock = Vec::with_capacity(y.len());
        let mut moving = Vec::new();
        for (i, row) in x.row_iter().enumerate() {
            let [a, b, c, h, g] = self.vars(row);
            let z = a * ((b + u) * (v * c * (g + w) + s * h) / g).exp();
            clock.push(z.abs());
            if z.abs() > 8. {
                moving.push((y[i] - self.base).abs());
            }
        }
        if moving.len() < 24 {
            return None;
        }
        let gain = sign * median(&moving);
        let mut p = [u, v, w, s, gain, product / gain.abs()];
        let mut arc = Vec::new();
        for cap in [0.8, 12., 1024.] {
            arc.clear();
            arc.extend((0..y.len()).filter(|&i| (1e-8..cap).contains(&(p[5] * clock[i]))));
            if arc.len() < 12 {
                return None;
            }
            p = fit(arc.len(), 10, p, |j, [u, v, w, s, gain, m]| {
                let i = arc[j];
                let [a, b, c, h, g] = self.vars(x.row(i));
                let l = v * c * (g + w) + s * h;
                let z = m * a * ((b + u) * l / g).exp();
                let t = z.tan();
                let weight = ((1. + t * t) * z.abs().max(1.)).recip();
                let d = gain * z.clamp(-1., 1.);
                let r = d * (b + u) / g;
                (weight * (y[i] - self.base - gain * t), [d * l / g, r * c * (g + w), r * v * c, r * h, weight * t, d / m])
            })?;
        }
        let [u, v, w, s, gain, m] = p.map(decimal);
        let mut adjacent = 0;
        for (row, &target) in x.row_iter().zip(y) {
            let [a, b, c, h, g] = self.vars(row);
            let e = ((b + u) * (v * c * (g + w) + s * h) / g).exp();
            let agrees = |t: f64| (self.base + gain * (m * a * t).tan() - target).abs() <= 2e-11 * (1. + target.abs());
            if !agrees(e) {
                adjacent += 1;
                if adjacent > y.len() / 100 || !(agrees(e.next_up()) || agrees(e.next_down())) {
                    return None;
                }
            }
        }
        let [a, b, c, h, g] = self.axes.map(Expr::sym);
        let n = |t| if t == 1. { Expr::one() } else { Expr::float(t) };
        let exponent = (b + n(u)) * (n(v) * c * (&g + n(w)) + n(s) * h) / g;
        Some(n(self.base) + n(gain) * (n(m) * a * exponent.exp()).tan())
    }
}

fn plateau(x: &Mat, y: &[f64]) -> Option<Expr> {
    fn other(d: usize, used: &[usize]) -> impl Iterator<Item = usize> + '_ {
        (0..d).filter(move |j| !used.contains(j))
    }

    let mut offsets = y.to_vec();
    offsets.sort_unstable_by(f64::total_cmp);
    let width = y.len() / 8;
    let base = offsets.windows(width).find(|v| v[0] == v[width - 1])?[0];
    offsets.retain(|&t| t != base);
    if offsets.len() < 32 {
        return None;
    }
    for t in &mut offsets {
        *t = (*t - base).abs();
    }
    let scale = median(&offsets);
    let min = 1e-10 * scale.max(base.abs());
    let mut tail: Vec<_> = (0..y.len()).filter(|&i| (min..0.002 * scale).contains(&(y[i] - base).abs())).collect();
    if tail.len() < 14 {
        return None;
    }
    let quiet = |i: usize| (y[i] - base).abs() < 1e-4 * scale;
    if tail.iter().filter(|&&i| quiet(i)).count() >= 14 {
        tail.retain(|&i| quiet(i));
    }
    let d = x.cols();
    for a in 0..d {
        let vote: f64 = tail.iter().map(|&i| ((y[i] - base) * x[(i, a)]).signum()).sum();
        if vote.abs() < 0.85 * tail.len() as f64 {
            continue;
        }
        let sign = vote.signum();
        let rows: Vec<_> = tail.iter().copied().filter(|&i| sign * (y[i] - base) * x[(i, a)] > 0.).collect();
        let rhs: Vec<_> = rows.iter().map(|&i| (sign * (y[i] - base) / x[(i, a)]).ln()).collect();
        for b in other(d, &[a]) {
            for c in other(d, &[a, b]) {
                for g in other(d, &[a, b, c]) {
                    for h in other(d, &[a, b, c, g]) {
                        let clock = Clock { axes: [a, b, c, h, g], base };
                        if let Some(p) = clock.seed(x, &rows, &rhs)
                            && let Some(law) = clock.recover(x, y, sign, p)
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

fn lag(x: &Mat, residual: &[f64], order: &[usize], v: usize, power: f64) -> Option<f64> {
    let span = x.col_iter(v).fold(0., |s: f64, t| s.max(t.abs()));
    let step = PI / (4. * span);
    let mut sums = [0.; 128];
    for pair in order.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let c = (step * (x[(i, v)] - x[(j, v)])).cos();
        let mut a = residual[i] * residual[j];
        let mut b = a * c;
        for s in &mut sums {
            *s += b;
            (a, b) = (b, 2. * c * b - a);
        }
    }
    let (k, &score) = sums.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    (score > 0.24 * power).then_some((k + 1) as f64 * step)
}

fn wave(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    let mean = y.iter().sum::<f64>() / n as f64;
    let total = y.iter().map(|t| (t - mean).powi(2)).sum::<f64>();
    if !(0..d).any(|j| {
        let center = x.col_iter(j).sum::<f64>() / n as f64;
        let (mut cov, mut ss) = (0., 0.);
        for (u, t) in x.col_iter(j).zip(y) {
            cov += (u - center) * (t - mean);
            ss += (u - center).powi(2);
        }
        cov * cov > 0.05 * ss * total
    }) {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    let beta = affine(x, &order, y)?;
    let residual: Vec<_> = x.row_iter().zip(y).map(|(r, t)| t - line(r, &beta)).collect();
    let power = dot(&residual, &residual);
    let variance = power / n as f64;
    if !variance.is_normal() || power > 0.5 * total || max_abs(&residual).powi(2) > 4. * variance {
        return None;
    }
    let fourth = residual.iter().map(|t| t.powi(4)).sum::<f64>();
    if !(1.25..1.9).contains(&(fourth / (power * variance))) {
        return None;
    }
    for i in 0..d - 1 {
        order.sort_unstable_by(|&a, &b| x[(a, i)].total_cmp(&x[(b, i)]));
        for j in i + 1..d {
            let Some(v) = lag(x, &residual, &order, j, power) else { continue };
            let mut rev = order.clone();
            rev.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
            let Some(u) = lag(x, &residual, &rev, i, power) else { continue };
            for v in [v, -v] {
                let (mut s, mut c) = (0., 0.);
                for (row, &r) in x.row_iter().zip(&residual) {
                    let (sn, cs) = (u * row[i] + v * row[j]).sin_cos();
                    s += r * sn;
                    c += r * cs;
                }
                if s * s + c * c < 0.2 * power * n as f64 {
                    continue;
                }
                let mut p = beta.clone();
                p.extend([u, v, c.atan2(s), (2. * variance).sqrt()]);
                let mut a = Mat::zeros(n, p.len());
                let mut error = vec![0.; n];
                for _ in 0..9 {
                    for (k, row) in x.row_iter().enumerate() {
                        let (sn, cs) = (p[d + 1] * row[i] + p[d + 2] * row[j] + p[d + 3]).sin_cos();
                        let slope = p[d + 4] * cs;
                        error[k] = y[k] - line(row, &p) - p[d + 4] * sn;
                        a.row_mut(k)[..d].copy_from_slice(row);
                        a.row_mut(k)[d..].copy_from_slice(&[1., slope * row[i], slope * row[j], slope, sn]);
                    }
                    for (param, step) in p.iter_mut().zip(solve(&mut a, &error)?) {
                        *param += step;
                    }
                }
                let height = max_abs(y);
                if let Some(law) = finish(x, y, height, |num| {
                    let phase = num(p[d + 1]) * Expr::sym(i) + num(p[d + 2]) * Expr::sym(j) + num(decimal(p[d + 3]));
                    with_trend(num(p[d + 4]) * phase.sin(), x, &p[..=d], height, num)
                }) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 128 || !(2..=7).contains(&x.cols()) {
        return None;
    }
    let height = max_abs(y);
    if height > 1e10 {
        let threshold = 1e10 * max_abs(x.as_slice()).max(1.);
        if height > threshold {
            return exponential(x, y, threshold);
        }
    }
    if x.cols() >= 5
        && let Some(law) = plateau(x, y)
    {
        return Some(law);
    }
    wave(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Columns;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64, n: usize, d: usize, width: f64, denominator: Option<usize>) -> Mat {
        let mut x = Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-width, width, n * d));
        if let Some(j) = denominator {
            for i in 0..n {
                x[(i, j)] += 2f64.copysign(x[(i, j)]);
            }
        }
        x
    }

    fn transfer(x: Mat, test: Mat, f: impl Fn(&[f64]) -> f64) {
        let mut y: Vec<_> = x.row_iter().map(&f).collect();
        let law = propose(&x, &y).expect("missed signed chart");
        let pred = Columns::new(&test).eval(&law);
        for (row, &p) in test.row_iter().zip(&pred) {
            let t = f(row);
            assert!((p - t).abs() < 1e-10 * (1. + t.abs()), "{law}: {p} != {t}");
        }
        let weak = y.iter_mut().min_by(|p, q| p.abs().total_cmp(&q.abs())).unwrap();
        *weak = -*weak - 0.1;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn lag_pair_under_an_affine_background() {
        transfer(draw(237, 384, 5, 6.7, None), draw(921, 156, 5, 12.5, None), |r| {
            1.8 * r[2] - 0.42 * r[0] + 1.3 + 2.6 * (3.52 * r[4] - 1.74 * r[1] + 0.48).sin()
        });
    }

    #[test]
    fn opposite_signs_in_the_quiet_and_dominant_regions() {
        transfer(draw(368, 512, 5, 11., Some(1)), draw(198, 128, 5, 14., Some(1)), |r| {
            3.2 - 0.8 * r[2] + 2.16 * r[4] - 1.24 * ((r[4] + 3.6) * r[0] * 1.4 - 0.9 * r[3] / r[1]).exp()
        });
    }

    #[test]
    fn shifted_clock_with_two_gains_and_a_nuisance_axis() {
        transfer(draw(172, 640, 6, 7.4, Some(2)), draw(973, 142, 6, 9.2, Some(2)), |r| {
            let t = (r[5] + 1.6) * (3.07 * r[1] * (r[2] + 0.93) - 0.84 * r[0]) / r[2];
            -0.81 - 0.42 * (1.55 * r[3] * t.exp()).tan()
        });
    }
}
