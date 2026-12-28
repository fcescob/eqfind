use super::{Columns, Expr, Mat, all_finite, constant, fvu, max_abs, median, predict};
use std::f64::consts::FRAC_PI_2;

const TAIL: f64 = 6.123233995736766e-17;
const ROWS: usize = 16;

struct Octave {
    first: i64,
    last: i64,
    step: f64,
    q: i64,
    inverse: i64,
}

impl Octave {
    fn new(j: i32) -> Self {
        let lo = 2f64.powi(j);
        let step = f64::EPSILON * lo;
        let first = (lo / FRAC_PI_2).floor() as i64;
        let last = (2. * lo / FRAC_PI_2).ceil() as i64;
        let mut r = ((FRAC_PI_2 / step).fract() + TAIL / step).fract();
        let (mut prev, mut q, mut sign) = (0, 1, -1);
        loop {
            r = r.recip();
            if r >= ((last - prev) / q + 1) as f64 {
                break;
            }
            (prev, q) = (q, prev + (r as i64) * q);
            r = r.fract();
            sign = -sign;
        }
        Self { first, last, step, q, inverse: sign * prev }
    }

    fn visit(&self, angle: f64, mut accept: impl FnMut(i64, f64)) {
        let shift = (angle / self.step).fract() * self.q as f64;
        let width = 1.1 + 4. * f64::EPSILON * angle.abs() / self.step * self.q as f64;
        let lo = (-shift - width).ceil() as i64;
        let hi = (-shift + width).floor() as i64;
        for k in lo..=hi {
            let mut n = self.first + (k * self.inverse - self.first).rem_euclid(self.q);
            while n <= self.last {
                let m = n as f64;
                let theta = m.mul_add(FRAC_PI_2, m * TAIL + angle);
                accept(n, theta);
                n += self.q;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Wave {
    axis: Option<usize>,
    gain: f64,
    cosine: bool,
}

impl Wave {
    fn multiplier(self, row: &[f64]) -> f64 {
        self.gain * self.axis.map_or(1., |i| row[i])
    }

    fn flank(self, row: &[f64], y: f64, octaves: &[Octave]) -> Vec<f64> {
        let m = self.multiplier(row);
        let a = (y / m).abs().asin();
        let mut lifts = Vec::new();
        for octave in octaves {
            for angle in [a, -a] {
                octave.visit(angle, |n, t| {
                    if (n % 2 == 1) != self.cosine {
                        return;
                    }
                    let pred = m * if self.cosine { t.cos() } else { t.sin() };
                    if (pred.abs() - y.abs()).abs() <= 2. * f64::EPSILON * y.abs() {
                        lifts.push(t);
                    }
                });
            }
        }
        lifts.sort_unstable_by(f64::total_cmp);
        lifts.dedup();
        lifts
    }
}

fn product(bits: usize, row: &[f64]) -> f64 {
    let mut bits = bits;
    let mut value = 1.;
    while bits != 0 {
        value *= row[bits.trailing_zeros() as usize];
        bits &= bits - 1;
    }
    value
}

fn symbol(bits: usize) -> Expr {
    let mut bits = bits;
    let mut term = Expr::one();
    while bits != 0 {
        term = term * Expr::sym(bits.trailing_zeros() as usize);
        bits &= bits - 1;
    }
    term
}

struct Model {
    wave: Wave,
    power: i32,
    left: usize,
    right: usize,
    scale: f64,
}

impl Model {
    fn expression(&self, b: f64) -> Expr {
        let p = i64::from(self.power);
        let common = self.left & self.right;
        let base = symbol(self.left ^ common) + Expr::float(b) * symbol(self.right ^ common);
        let number = |x: f64| if x.fract() == 0. { constant(x) } else { Expr::float(x) };
        let phase = number(self.scale) * symbol(common).powi(p) * base.powi(p);
        let m = number(self.wave.gain) * self.wave.axis.map_or_else(Expr::one, Expr::sym);
        m * if self.wave.cosine { phase.cos() } else { phase.sin() }
    }

    fn replay(&self, x: &Mat, y: &[f64], b: f64) -> Option<(f64, Expr)> {
        let expr = self.expression(b);
        let val = predict(&expr, &Columns::new(x))?;
        let error = fvu(&val, y)?;
        if error > 1e-22 {
            return None;
        }
        let floor = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        val.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor).then_some((error, expr))
    }

    fn refine(&self, x: &Mat, y: &[f64], b: f64) -> Option<Expr> {
        let common = self.left & self.right;
        let mut terms = Vec::with_capacity(y.len());
        for (row, &target) in x.row_iter().zip(y) {
            let scale = self.scale * product(common, row).powi(self.power);
            let f = product(self.left ^ common, row);
            let g = product(self.right ^ common, row);
            let m = self.wave.multiplier(row);
            let phase = scale * (f + b * g).powi(self.power);
            let v = m * if self.wave.cosine { phase.cos() } else { phase.sin() };
            if (v - target).abs() > 0.01 * m.abs() {
                return None;
            }
            terms.push((scale, f, g, m));
        }
        let radius = 1e-10 * (1. + b.abs());
        let (mut lo, mut hi) = (b - radius, b + radius);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi {
                break;
            }
            let mut score = 0.;
            for (&(scale, f, g, m), &target) in terms.iter().zip(y) {
                let base = f + mid * g;
                let phase = if self.power == 1 && common == 0 { scale * f + (scale * mid) * g } else { scale * base.powi(self.power) };
                let (s, c) = phase.sin_cos();
                let (v, d) = if self.wave.cosine { (c, -s) } else { (s, c) };
                score += (m * v - target) * m * d * scale * g * base.powi(self.power - 1);
            }
            if score < 0. {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        [lo, hi].into_iter().filter_map(|t| self.replay(x, y, t)).min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, law)| law)
    }
}

struct Term {
    bits: usize,
    v: [f64; ROWS],
}

struct Witnesses<'a> {
    x: &'a Mat,
    y: &'a [f64],
    wave: Wave,
    roots: &'a [Vec<f64>],
    power: i32,
}

impl Witnesses<'_> {
    fn continue_from(&self, f: &Term, g: &Term, u: f64, v: f64) -> Option<Expr> {
        for (left, right, u, v) in [(f.bits, g.bits, u, v), (g.bits, f.bits, v, u)] {
            let a = u.abs().powi(self.power);
            let rounded = (a * 1e6).round() / 1e6;
            let scale = if (a - rounded).abs() < 1e-10 * a { rounded } else { a };
            for gain in [self.wave.gain, -self.wave.gain] {
                let model = Model { wave: Wave { gain, ..self.wave }, power: self.power, left, right, scale };
                if let Some(law) = model.refine(self.x, self.y, v / u) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn pair(&self, ids: &[usize], f: &Term, g: &Term) -> Option<Expr> {
        for (s, &i) in ids[..5].iter().enumerate() {
            for &k in &ids[..s] {
                let det = f.v[i] * g.v[k] - f.v[k] * g.v[i];
                if !det.is_normal() {
                    continue;
                }
                for &a in &self.roots[i] {
                    for b in self.roots[k].iter().flat_map(|&v| [v, -v]) {
                        let u = (a * g.v[k] - b * g.v[i]) / det;
                        let v = (b * f.v[i] - a * f.v[k]) / det;
                        if !u.is_normal() || !v.is_normal() {
                            continue;
                        }
                        let mut votes = 0;
                        for &h in ids {
                            if h == i || h == k {
                                continue;
                            }
                            let z = (u * f.v[h] + v * g.v[h]).abs();
                            if self.roots[h].iter().any(|&t| (t - z).abs() < 1e-9 * t) {
                                votes += 1;
                                if votes == 3 {
                                    return self.continue_from(f, g, u, v);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

fn intersect(terms: &[Term], witness: Witnesses<'_>) -> Option<Expr> {
    let roots = witness.roots;
    let mut ids: Vec<_> = (0..roots.len()).filter(|&i| !roots[i].is_empty()).collect();
    if ids.len() < 5 {
        return None;
    }
    ids.sort_by_key(|&i| roots[i].len());
    if roots[ids[4]].len() > 8 {
        return None;
    }
    for (j, f) in terms.iter().enumerate() {
        for g in &terms[..j] {
            if let Some(law) = witness.pair(&ids, f, g) {
                return Some(law);
            }
        }
    }
    None
}

fn chart(x: &Mat, y: &[f64], axis: Option<usize>) -> Option<Expr> {
    let mut wave = Wave { axis, gain: 1., cosine: true };
    let mut z: Vec<_> = x.row_iter().zip(y).map(|(r, &v)| if v == 0. { 0. } else { v / wave.multiplier(r) }).collect();
    if !all_finite(&z) {
        return None;
    }
    let peak = max_abs(&z);
    let gain = (1..=16).map(|d| (peak * f64::from(d)).round() / f64::from(d)).find(|&v| v >= peak && v - peak < 0.0005 * peak)?;
    wave.gain = gain;
    let mut exact = 0;
    for (i, v) in z.iter_mut().enumerate() {
        if *v == 0. {
            exact += 1;
            continue;
        }
        let m = wave.multiplier(x.row(i));
        *v = y[i] / m;
        exact += usize::from(*v * m == y[i]);
    }
    if exact * 100 < y.len() * 96 || !(0.38..0.62).contains(&(super::dot(&z, &z) / z.len() as f64)) {
        return None;
    }
    let mut order: Vec<_> = (0..z.len()).filter(|&i| z[i] != 0. && z[i].abs() < 0.25).collect();
    if order.len() < ROWS {
        return None;
    }
    order.sort_unstable_by(|&i, &j| z[i].abs().total_cmp(&z[j].abs()));
    order.truncate(ROWS);
    let octaves: Vec<_> = (1..=23).map(Octave::new).collect();
    let terms: Vec<_> =
        (0usize..1 << x.cols()).filter(|t| t.count_ones() <= 3).map(|bits| Term { bits, v: std::array::from_fn(|j| product(bits, x.row(order[j]))) }).collect();
    for cosine in [true, false] {
        wave.cosine = cosine;
        let lifts: Vec<_> = order.iter().map(|&i| wave.flank(x.row(i), y[i], &octaves)).collect();
        for power in [2, 1, 3] {
            let roots: Vec<Vec<_>> = lifts
                .iter()
                .map(|ts| {
                    ts.iter()
                        .map(|&t| match power {
                            1 => t,
                            2 => t.sqrt(),
                            _ => t.cbrt(),
                        })
                        .collect()
                })
                .collect();
            let witness = Witnesses { x, y, wave, roots: &roots, power };
            if let Some(law) = intersect(&terms, witness) {
                return Some(law);
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=6).contains(&x.cols()) || x.rows() != y.len() || y.len() < 96 {
        return None;
    }
    (0..x.cols()).map(Some).chain([None]).find_map(|axis| chart(x, y, axis))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, law: &str, width: f64) {
        let truth = parse(law).unwrap();
        let draw = |seed, n, w: f64| Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-w, w, n * d));
        let x = draw(404, 380, width);
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap_or_else(|| panic!("lost {law}"));
        let test = Columns::new(&draw(235, 113, 1.15 * width));
        let err = fvu(&test.eval(&law), &test.eval(&truth)).unwrap();
        assert!(err < 1e-20, "{law}, FVU {err}");
        y[76] *= -1.;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn shared_factor_survives_large_phase() {
        transfer(5, "2*x1*cos(3.21*x3**2*(x0*x2 + 0.11123679*x4)**2)", 8.6);
        transfer(4, "-3*x2*sin(1.7*x0**2*(x1-0.91341*x3)**2)", 13.4);
    }

    #[test]
    fn constant_envelope_and_signed_cube() {
        transfer(3, "sin(2.31*(x0*x1-1.534*x2)**3)", 7.1);
        transfer(3, "cos(497.23*(x2*x1+0.4231*x0))", 12.5);
    }
}
