use std::f64::consts::{FRAC_PI_2, PI};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, max_abs, mean, solve_pos, std};
use eqfind_core::{Columns, Expr, Mat};

mod compressed;
mod lift;

const HARMONICS: usize = 12;

fn regress(a: &Mat, y: &[f64]) -> Option<Vec<f64>> {
    solve_pos(&a.gram(), &a.tmatvec(y)).ok()
}

fn orientation(a: &Mat, residual: &mut [f64]) -> Option<Vec<f64>> {
    let mut sign = vec![1.; a.rows()];
    let mut best = 3.5 / (a.rows() as f64).sqrt();
    let energy = std(residual) * a.rows() as f64;
    let avg = mean(residual);
    for j in 1..a.cols() {
        let mut u = a.col(j);
        let center = mean(&u);
        let width = std(&u);
        for origin in [0., center, center - 0.6 * width, center + 0.6 * width] {
            for (i, t) in u.iter_mut().enumerate() {
                *t = (a[(i, j)] - origin).abs();
            }
            let corr = (dot(&u, residual) - mean(&u) * avg * a.rows() as f64) / (std(&u) * energy);
            if corr > best {
                best = corr;
                for (i, s) in sign.iter_mut().enumerate() {
                    *s = (a[(i, j)] - origin).signum();
                }
            }
        }
    }
    if sign.contains(&-1.) {
        for _ in 0..6 {
            for (r, s) in residual.iter_mut().zip(&sign) {
                *r = r.abs() * s.signum();
            }
            let p = regress(a, residual)?;
            let mut stable = true;
            for (row, s) in a.row_iter().zip(&mut sign) {
                let next = dot(row, &p);
                stable &= s.signum() == next.signum();
                *s = next;
            }
            if stable {
                break;
            }
        }
        let cutoff = 0.12 * max_abs(&sign);
        for s in &mut sign {
            if s.abs() < cutoff {
                *s = 0.;
            }
        }
    }
    Some(sign)
}

struct Fiber<'a> {
    x: &'a Mat,
    y: &'a [f64],
    a: Mat,
    trend: Vec<f64>,
    gain: Vec<f64>,
    rows: Vec<(usize, f64)>,
}

impl<'a> Fiber<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let (n, d) = x.shape();
        if n < 96 || !(1..=9).contains(&d) {
            return None;
        }
        let a = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
        let base = regress(&a, y)?;
        let mut rhs = a.matvec(&base);
        for (r, t) in rhs.iter_mut().zip(y) {
            *r = (*r - t).abs();
        }
        if !(max_abs(&rhs) > 1e-11 * max_abs(y)) {
            return None;
        }
        let sign = orientation(&a, &mut rhs)?;
        let mut lhs = Mat::zeros(n, d + 1);
        let mut support = |side: f64| {
            let mut p = base.clone();
            for _ in 0..14 {
                for (i, row) in a.row_iter().enumerate() {
                    let w = if (y[i] - dot(row, &p)) * sign[i] * side > 0. { 1. } else { 0.003 };
                    for (dst, t) in lhs.row_mut(i).iter_mut().zip(row) {
                        *dst = t * w;
                    }
                    rhs[i] = w * y[i];
                }
                let q = regress(&lhs, &rhs)?;
                if p == q {
                    break;
                }
                p = q;
            }
            Some(p)
        };
        let mut trend = support(1.)?;
        let mut gain = support(-1.)?;
        for (t, g) in trend.iter_mut().zip(&mut gain) {
            (*t, *g) = (0.5 * (*t + *g), 0.5 * (*t - *g));
        }
        let scale = a.matvec(&gain);
        let cutoff = 0.1 * max_abs(&scale);
        let rows: Vec<_> =
            a.row_iter().enumerate().filter(|(i, _)| scale[*i].abs() > cutoff).map(|(i, row)| (i, (y[i] - dot(row, &trend)) / scale[i])).collect();
        if rows.len() < n / 2 || rows.iter().filter(|(_, v)| v.abs() > 0.86).count() * 9 < rows.len() {
            return None;
        }
        Some(Self { x, y, a, trend, gain, rows })
    }

    fn clock(&self) -> Option<(usize, f64, f64)> {
        let n = self.rows.len();
        let avg = self.rows.iter().map(|(_, z)| z).sum::<f64>() / n as f64;
        let energy: f64 = self.rows.iter().map(|(_, z)| (z - avg).powi(2)).sum();
        if !(energy > 0.15 * n as f64) {
            return None;
        }
        let last = (n / 2).min(320);
        let mut peak = None;
        let mut power = energy * (0.025 * n as f64).max(8.);
        for axis in 0..self.x.cols() {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &(i, _) in &self.rows {
                let t = self.x[(i, axis)];
                lo = lo.min(t);
                hi = hi.max(t);
            }
            let trace = super::spectrum::trace(last, self.rows.iter().map(|&(i, z)| (PI * (self.x[(i, axis)] - lo) / (hi - lo), z - avg)));
            for k in 2..=last {
                let (u, v) = trace.bin(k);
                let p = u * u + v * v;
                if p > power {
                    power = p;
                    peak = Some((axis, lo, hi, 0.5 * k as f64));
                }
            }
        }
        let (axis, lo, hi, cycles) = peak?;
        let mut points: Vec<_> = self.rows.iter().map(|&(i, z)| ((self.x[(i, axis)] - lo) / (hi - lo), z)).collect();
        let mut score = 0.46 * energy / n as f64;
        let mut best = 0.;
        for m in 1..=HARMONICS {
            if cycles + 0.36 < 0.9 * m as f64 {
                break;
            }
            for k in -18..=18 {
                let f = (cycles + k as f64 * 0.02) / m as f64;
                if f >= 0.9 {
                    let loss = dispersion(&points, f, 64);
                    if loss < score {
                        score = loss;
                        best = f;
                    }
                }
            }
        }
        if best == 0. {
            return None;
        }
        let center = best;
        score = f64::INFINITY;
        for k in -20..=20 {
            let f = center + k as f64 * 0.001;
            let loss = dispersion(&points, f, 128);
            if loss < score {
                score = loss;
                best = f;
            }
        }
        let rate = best * PI / (hi - lo);
        for ((u, _), &(i, _)) in points.iter_mut().zip(&self.rows) {
            *u = (rate * self.x[(i, axis)]).rem_euclid(PI);
        }
        points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut prev = points[n - 1].1;
        let (mut x, mut y) = (0., 0.);
        for (u, z) in points {
            let (s, c) = (2. * u).sin_cos();
            let mass = (z - prev).powi(2);
            x -= mass * c;
            y += mass * s;
            prev = z;
        }
        Some((axis, rate, 0.5 * y.atan2(x)))
    }

    fn smooth(&self, axis: usize, rate: f64) -> Option<Expr> {
        let mut points = Vec::with_capacity(self.rows.len());
        for w in [2. * rate, rate] {
            points.clear();
            points.extend(self.rows.iter().map(|&(i, z)| (w * self.x[(i, axis)], z)));
            let harmonic = project::<HARMONICS>(&points, 1.);
            if harmonic.power < 0.1 {
                continue;
            }
            for branch in 0..harmonic.rate as usize {
                let phase = (harmonic.phase + PI * branch as f64) / harmonic.rate;
                points.clear();
                points.extend(self.rows.iter().map(|&(i, z)| ((w * self.x[(i, axis)] + phase).cos(), z)));
                let line = project::<64>(&points, 0.25);
                if line.power > 0.7
                    && let Some(law) = self.fit(axis, &[w, phase, line.rate, line.phase], line.amp, false)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn search(&self) -> Option<Expr> {
        let (axis, rate, center) = self.clock()?;
        if let Some(law) = self.smooth(axis, rate) {
            return Some(law);
        }
        let mut best = Line::default();
        let mut offset = center;
        let mut samples = Vec::with_capacity(self.rows.len());
        for j in -6..=6 {
            let b = center + 0.025 * j as f64;
            samples.clear();
            samples.extend(self.rows.iter().filter_map(|&(i, z)| {
                let t = (rate * self.x[(i, axis)] + b).tan();
                (t.abs() < 2.5).then_some((t, z))
            }));
            let line = project::<120>(&samples, 0.2);
            if line.power > best.power {
                best = line;
                offset = b;
            }
        }
        if best.power > 0.89
            && let Some(law) = self.fit(axis, &[rate, offset, best.rate, best.phase], best.amp, true)
        {
            return Some(law);
        }
        if best.power < 0.24 {
            return None;
        }
        let mut link = Line::default();
        let mut params = [rate, offset, 0., 0., 0., 0.];
        let slow: Vec<_> = self
            .rows
            .iter()
            .filter_map(|&(i, z)| {
                let t = (rate * self.x[(i, axis)] + offset).tan();
                (t.abs() < 2.2).then_some((t, z))
            })
            .collect();
        for m in 1..=5 {
            let k = best.rate / m as f64;
            for branch in 0..m {
                let phase = (best.phase + PI * branch as f64) / m as f64;
                samples.clear();
                samples.extend(slow.iter().map(|&(t, z)| ((k * t + phase).cos(), z)));
                let line = project::<32>(&samples, 0.25);
                if line.power > link.power {
                    params = [rate, offset, k, phase, line.rate, line.phase];
                    link = line;
                }
            }
        }
        if link.power < 0.8 {
            return None;
        }
        self.fit(axis, &params, link.amp, true)
    }

    fn fit(&self, axis: usize, angles: &[f64], amp: f64, pole: bool) -> Option<Expr> {
        let h = angles.len();
        let d = self.a.cols();
        let mut p = Vec::with_capacity(h + 2 * d);
        p.extend_from_slice(angles);
        p.extend_from_slice(&self.trend);
        p.extend(self.gain.iter().map(|g| g * amp));
        let mut jac = Mat::zeros(self.y.len(), p.len());
        let mut rhs = vec![0.; self.y.len()];
        let size = max_abs(self.y);
        for step in 0..16 {
            let mut worst: f64 = 0.;
            for (i, a) in self.a.row_iter().enumerate() {
                let x = self.x[(i, axis)];
                let angle = p[0] * x + p[1];
                let (t, w, derivative) = if pole {
                    let t = angle.tan();
                    (t, 1. / (1. + t * t), 1.)
                } else {
                    let (s, c) = angle.sin_cos();
                    (c, 1., -s)
                };
                let row = jac.row_mut(i);
                if step < 5 && t.abs() > 2.5 {
                    row.fill(0.);
                    rhs[i] = 0.;
                    continue;
                }
                let (s, v) = (p[2] * t + p[3]).sin_cos();
                let gain = dot(a, &p[h + d..]);
                let (wave, dv) = if h == 6 {
                    let (u, c) = (p[4] * v + p[5]).sin_cos();
                    row[5] = -w * gain * u;
                    row[4] = row[5] * v;
                    (c, -u * p[4])
                } else {
                    (v, 1.)
                };
                let g = -gain * dv * s;
                row[1] = p[2] * g * derivative;
                row[0] = row[1] * x;
                row[3] = w * g;
                row[2] = row[3] * t;
                for j in 0..d {
                    row[h + j] = w * a[j];
                    row[h + d + j] = row[h + j] * wave;
                }
                rhs[i] = w * (self.y[i] - dot(a, &p[h..h + d]) - gain * wave);
                worst = worst.max(rhs[i].abs());
            }
            if step >= 7 && worst < 2e-15 * size {
                break;
            }
            if step == 8 && worst > 1e-4 * size {
                return None;
            }
            let update = regress(&jac, &rhs)?;
            axpy(1., &update, &mut p);
        }
        if !p.iter().all(|v| v.is_finite()) {
            return None;
        }
        let trend = affine(&p[h..h + d]);
        let gain = affine(&p[h + d..]);
        let cols = Columns::new(self.x);
        let period = if pole { PI } else { 2. * PI };
        [p[1], p[1] - period, p[1] + period].into_iter().find_map(|offset| {
            let t = number(p[0]) * Expr::sym(axis) + number(offset);
            let mut signal = if pole { t.tan() } else { t.cos() };
            for pair in p[2..h].as_chunks::<2>().0 {
                let u = number(pair[0]) * signal;
                let k = (pair[1] / FRAC_PI_2).round();
                signal = if (pair[1] - k * FRAC_PI_2).abs() < 2e-13 {
                    match (k as i64).rem_euclid(4) {
                        0 => u.cos(),
                        1 => -u.sin(),
                        2 => -u.cos(),
                        _ => u.sin(),
                    }
                } else {
                    (u + number(pair[1])).cos()
                };
            }
            let law = &trend + &gain * signal;
            let pred = predict(&law, &cols)?;
            (fvu(&pred, self.y)? < 1e-21 && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + 1e-12)).then_some(law)
        })
    }
}

fn number(x: f64) -> Expr {
    if (x - x.round()).abs() < 2e-13 { constant(x.round()) } else { Expr::float(x) }
}

fn affine(q: &[f64]) -> Expr {
    let mut terms = vec![number(q[0])];
    for (j, &v) in q[1..].iter().enumerate() {
        if v.abs() > 2e-13 {
            terms.push(number(v) * Expr::sym(j));
        }
    }
    Expr::sum(terms)
}

fn dispersion(points: &[(f64, f64)], cycles: f64, count: usize) -> f64 {
    let mut bins = [[0.; 3]; 128];
    let mut den = 0.;
    for &(x, z) in points {
        let u = x * cycles * count as f64;
        let i = u as usize;
        let v = u - i as f64;
        for (j, w) in [(i, 1. - v), (i + 1, v)] {
            let bin = &mut bins[j & (count - 1)];
            bin[0] += w;
            bin[1] += w * z;
            bin[2] += w * z * z;
            den -= w * w;
        }
    }
    let mut num = 0.;
    for &[n, s, q] in &bins[..count] {
        num += n * q - s * s;
        den += n * n;
    }
    num / den
}

#[derive(Default)]
struct Line {
    rate: f64,
    phase: f64,
    amp: f64,
    power: f64,
}

fn project<const N: usize>(samples: &[(f64, f64)], step: f64) -> Line {
    let mut lines = [[0.; 4]; N];
    let mut energy = 0.;
    for &(t, z) in samples {
        let (s, c) = (step * t).sin_cos();
        let (mut u, mut v) = (1., 0.);
        energy += z * z;
        for l in &mut lines {
            (u, v) = (u * c - v * s, u * s + v * c);
            l[0] += u * u;
            l[1] += u * v;
            l[2] += u * z;
            l[3] += v * z;
        }
    }
    let mut best = Line::default();
    for (i, [cc, cs, cz, sz]) in lines.into_iter().enumerate() {
        let ss = samples.len() as f64 - cc;
        let det = cc * ss - cs * cs;
        let a = (ss * cz - cs * sz) / det;
        let b = (cc * sz - cs * cz) / det;
        let power = (a * cz + b * sz) / energy;
        if power > best.power {
            best = Line { rate: step * (i + 1) as f64, phase: (-b).atan2(a), amp: a.hypot(b), power };
        }
    }
    best
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if let Some(f) = Fiber::new(x, y)
        && let Some(law) = f.search().or_else(|| lift::recover(&f))
    {
        return Some(law);
    }
    if let Some(law) = compressed::recover(x, y) {
        return Some(law);
    }
    if x.cols() < 2 || x.cols() > 6 || y.len() < 96 || max_abs(y) > 30. || eqfind_core::linalg::ptp(y) > 8. {
        return None;
    }
    let z: Vec<_> = y.iter().map(|t| t.exp()).collect();
    let center = 0.5 * (z.iter().copied().fold(f64::INFINITY, f64::min) + max_abs(&z));
    let span = max_abs(&z) - center;
    let power = z.iter().map(|v| ((v - center) / span).powi(2)).sum::<f64>() / z.len() as f64;
    if !(0.38..0.62).contains(&power) {
        return None;
    }
    let f = Fiber::new(x, &z)?;
    let law = lift::recover(&f)?.log();
    let p = predict(&law, &Columns::new(x))?;
    (fvu(&p, y)? < 1e-22 && p.iter().zip(y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + 1e-12)).then_some(law)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn shifted_clocks_continue_through_crossings_and_overtone_aliases() {
        for (d, law) in [
            (1, "0.28-1.42*sin(2.83*tan(1.671*x0-0.64)+0.29)"),
            (4, "0.42*x0-0.91*x1+0.73+(1.46*x3-0.2)*cos(3.21*tan(2.126*x2+0.44)-0.36)"),
            (4, "0.91*x1+(x0+x2-0.4)*cos(3.43*tan(2.63*x3-1.3)+0.4)"),
            (2, "0.4-0.65*cos(1.2*tan(-2.2*x0+2.13)+0.3)"),
            (3, "0.15*x2-1.41*x0*sin(4.53*cos(3.19*tan(2.73*x1-0.71)))"),
            (3, "0.91*x1+1.31*sin(4.62*sin(2.27*x0+0.45)+0.81)"),
            (4, "1.37*x0+(0.78*x0-0.31)*sin(x2*(1.12*x3+0.29))"),
            (4, "log(2.4+0.75*cos(1.13*x1-1.6*x2+2.01*sin(x0)))"),
        ] {
            let truth = parse(law).unwrap();
            let x = Mat::from_vec(384, d, Generator::new(518).uniform_vec(-7.3, 6.8, 384 * d));
            let y = Columns::new(&x).eval(&truth);
            let fit = propose(&x, &y).unwrap_or_else(|| panic!("missed {law}"));
            let fresh = Columns::new(&Mat::from_vec(108, d, Generator::new(331).uniform_vec(-11., 12., 108 * d)));
            assert!(fvu(&fresh.eval(&fit), &fresh.eval(&truth)).unwrap() < 1e-19, "{fit}");
        }
    }

    #[test]
    fn one_changed_measurement_at_the_pole_vetoes_the_fit() {
        let mut x = Mat::from_vec(320, 2, Generator::new(235).uniform_vec(-6., 6., 640));
        x[(0, 1)] = (FRAC_PI_2 - 0.003) / 1.77;
        let mut y = Columns::new(&x).eval(&parse("0.41*x0+0.87*cos(2.31*tan(1.77*x1))").unwrap());
        assert!(propose(&x, &y).is_some());
        y[0] += 1e-5;
        assert!(propose(&x, &y).is_none());
    }
}
