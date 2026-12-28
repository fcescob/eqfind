use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eqfind_core::check::predict;
use eqfind_core::constants::constant;
use eqfind_core::{Columns, Expr, Mat};

const K: usize = 6;
type Trace = [f64; K];

#[derive(Clone, Copy)]
enum Term {
    One,
    Axis(usize),
    Sum(usize, usize, i64),
    Tilt(usize, usize, i64),
    Quotient(usize, usize, usize),
    Product(usize, usize, usize, i64, i64),
    Ratio(usize, usize, usize, usize, i64),
}

impl Term {
    fn value(self, x: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Axis(i) => x[i],
            Self::Sum(i, j, s) => x[i] + s as f64 * x[j],
            Self::Tilt(i, j, s) => x[i] * (s as f64 * x[j]).exp(),
            Self::Quotient(i, j, k) => x[i] / (x[j] * x[k]),
            Self::Product(i, j, k, s, p) => x[i] * (x[j] + s as f64 * x[k].powi(p as i32)),
            Self::Ratio(i, j, k, l, s) => x[i] * (x[j] + s as f64 * x[k]) / x[l],
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::One => Expr::one(),
            Self::Axis(i) => x(i),
            Self::Sum(i, j, s) => x(i) + s * &x(j),
            Self::Tilt(i, j, s) => x(i) * (s * &x(j)).exp(),
            Self::Quotient(i, j, k) => x(i) / (x(j) * x(k)),
            Self::Product(i, j, k, s, p) => x(i) * (x(j) + s * &x(k).powi(p)),
            Self::Ratio(i, j, k, l, s) => x(i) * (x(j) + s * &x(k)) / x(l),
        }
    }
}

struct Atom {
    term: Term,
    v: Trace,
}

struct Sample<'a> {
    x: &'a Mat,
    cols: Columns,
    wave: &'a [f64],
    rows: [usize; K],
    observed: Trace,
}

impl Sample<'_> {
    fn atom(&self, term: Term) -> Option<Atom> {
        let v = self.rows.map(|i| term.value(self.x.row(i)));
        v.iter().all(|t| t.is_finite() && t.abs() < 1e12).then_some(Atom { term, v })
    }

    fn matches(&self, expr: &Expr) -> bool {
        predict(expr, &self.cols).is_some_and(|v| v.iter().zip(self.wave).all(|(a, b)| (a - b).abs() <= 2e-8))
    }

    fn shift(&self, phase: &Expr, power: i64, orientation: i64) -> Option<Expr> {
        let frequency = if power == 1 { 1. } else { 2. };
        let values = predict(phase, &self.cols)?;
        let (mut cc, mut ss, mut cs, mut cy, mut sy) = (0., 0., 0., 0., 0.);
        for (u, &r) in values.iter().zip(self.wave) {
            let y = match power {
                1 => r,
                2 => 2. * r.abs() - 1.,
                _ => 2. * r.abs().sqrt() - 1.,
            };
            let (s, c) = (frequency * u).sin_cos();
            cc += c * c;
            ss += s * s;
            cs += s * c;
            cy += c * y;
            sy += s * y;
        }
        if cc * ss - cs * cs < 1e-10 * cc * ss {
            return None;
        }
        let angle = (cs * cy - cc * sy).atan2(ss * cy - cs * sy) / frequency;
        for turn in -3i64..=3 {
            let residue = angle - turn as f64 * FRAC_PI_2;
            let c = if residue.abs() < 1e-10 { Expr::zero() } else { constant(residue) };
            if c.has_float() {
                continue;
            }
            let shifted = phase + &(c + Expr::rat(turn.into(), 2) * Expr::pi());
            let expr = orientation * &shifted.cos().powi(power);
            if self.matches(&expr) {
                return Some(expr);
            }
        }
        let expr = orientation * &(phase + &Expr::float(angle)).cos().powi(power);
        self.matches(&expr).then_some(expr)
    }

    fn join(&self, left: &[Atom], right: &[Atom], divisors: &[Atom], power: i64) -> Option<Expr> {
        let period = if power == 1 { TAU } else { PI };
        let orientation = if power != 1 && self.wave.iter().sum::<f64>() < 0. { -1 } else { 1 };
        let angles = self.observed.map(|r| (r * orientation as f64).clamp(-1., 1.).powf(1. / power as f64).acos());
        let mut index = Vec::with_capacity(left.len() * 2);
        for d in divisors {
            if d.v.iter().any(|v| v.abs() < 1e-10) {
                continue;
            }
            let delta = |a: &Atom| a.v[0] / d.v[0] - a.v[1] / d.v[1];
            index.clear();
            for a in left {
                let t = delta(a);
                for sign in [1i64, -1] {
                    index.push(((sign as f64 * t).rem_euclid(period), a, sign));
                }
            }
            index.sort_unstable_by(|u, v| u.0.total_cmp(&v.0));
            for b in right {
                let db = delta(b);
                for first in [angles[0], -angles[0]] {
                    for second in [angles[1], -angles[1]] {
                        let key = (first - second - db).rem_euclid(period);
                        let lo = (key - 2e-7).rem_euclid(period);
                        let start = index.partition_point(|p| p.0 < lo);
                        for k in 0..index.len() {
                            let (pos, a, sign) = index[(start + k) % index.len()];
                            if (pos - lo).rem_euclid(period) > 4e-7 {
                                break;
                            }
                            let phase = |i: usize| (sign as f64 * a.v[i] + b.v[i]) / d.v[i];
                            let c = first - phase(0);
                            if !(2..K).all(|i| ((phase(i) + c).cos().powi(power as i32) * orientation as f64 - self.observed[i]).abs() < 2e-6) {
                                continue;
                            }
                            let phase = (sign * &a.term.expr() + b.term.expr()) / d.term.expr();
                            if let Some(model) = self.shift(&phase, power, orientation) {
                                return Some(model);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn radical(&self, axes: &[Atom], forms: &[Atom]) -> Option<Expr> {
        let mut left = Vec::new();
        for (i, u) in axes.iter().enumerate() {
            for v in &axes[..=i] {
                for l in forms {
                    let a = (u.v[0] * v.v[0] * l.v[0]).abs();
                    if a > 0. && a.is_finite() {
                        left.push((a, u, v, l));
                    }
                }
            }
        }
        left.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let theta = self.observed[0].abs().min(1.).acos();
        for a in axes {
            for b in axes {
                for h in forms {
                    let ratio = |i: usize| a.v[i] / (b.v[i] * h.v[i]);
                    let scale = ratio(0).sqrt();
                    if !(scale > 0. && scale.is_finite()) || !(1..K).all(|i| ratio(i) >= 0.) {
                        continue;
                    }
                    for turn in -64i32..=64 {
                        let key = (theta + f64::from(turn) * FRAC_PI_2).abs() / scale;
                        let tol = key * 1e-8;
                        let offset = left.partition_point(|entry| entry.0 < key - tol);
                        for &(_, u, v, l) in left[offset..].iter().take_while(|entry| entry.0 <= key + tol) {
                            let sine = turn % 2 != 0;
                            if !(1..K).all(|i| {
                                let t = u.v[i] * v.v[i] * l.v[i] * ratio(i).sqrt();
                                let observed = if sine { t.sin() } else { t.cos() };
                                (observed.abs() - self.observed[i].abs()).abs() < 1e-6
                            }) {
                                continue;
                            }
                            let phase = u.term.expr() * v.term.expr() * l.term.expr() * (a.term.expr() / (b.term.expr() * h.term.expr())).sqrt();
                            let law = if sine { phase.sin() } else { phase.cos() };
                            for expr in [law.clone(), -law] {
                                if self.matches(&expr) {
                                    return Some(expr);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn powered(&self, sums: &[Atom], divisors: &[Atom]) -> Option<Expr> {
        let mut right = Vec::new();
        let d = self.x.cols();
        for i in 0..d {
            for j in 0..d {
                for k in 0..j {
                    for l in 0..d {
                        for s in [-1, 1] {
                            if let Some(b) = self.atom(Term::Ratio(i, j, k, l, s)) {
                                right.push(b);
                            }
                        }
                    }
                }
            }
        }
        let theta = self.observed[0].abs().acos() / PI;
        for divisor in divisors {
            if divisor.v.iter().any(|v| v.abs() < 1e-10) {
                continue;
            }
            let scale = 1. / (divisor.v[0] * PI);
            for a in sums {
                for b in &right {
                    for sign in [1i64, -1] {
                        let u = a.v[0] + sign as f64 * b.v[0];
                        let mut t = scale * u;
                        for power in 2i32..=4 {
                            t *= u;
                            let distance = (t - t.round_ties_even()).abs();
                            let tol = 1e-8 + 8. * f64::EPSILON * t.abs();
                            if !(tol < 0.01) {
                                break;
                            }
                            let sine = (distance + theta - 0.5).abs() <= tol;
                            if !sine && (distance - theta).abs() > tol {
                                continue;
                            }
                            if !(1..K).all(|i| {
                                let v = (a.v[i] + sign as f64 * b.v[i]).powi(power) / divisor.v[i];
                                let w = if sine { v.sin() } else { v.cos() };
                                (w.abs() - self.observed[i].abs()).abs() < 1e-5
                            }) {
                                continue;
                            }
                            let h = (a.term.expr() + sign * &b.term.expr()).powi(power.into()) / divisor.term.expr();
                            let wave = if sine { h.sin() } else { h.cos() };
                            for expr in [wave.clone(), -wave] {
                                if self.matches(&expr) {
                                    return Some(expr);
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

pub(super) fn propose(x: &Mat, wave: &[f64], signed: bool) -> Option<Expr> {
    let mut order: Vec<_> = (0..x.rows()).filter(|&i| (0.08..0.92).contains(&wave[i].abs())).collect();
    if order.len() < K {
        return None;
    }
    let strength = |i: usize| x.row(i).iter().map(|t| t.abs().ln_1p()).sum::<f64>();
    order.sort_by_cached_key(|&i| strength(i).to_bits());
    let mut rows = [0usize; K];
    let mut used = 0;
    for i in order {
        if rows[..used].iter().all(|&j| (wave[j] - wave[i]).abs() > 1e-5) {
            rows[used] = i;
            used += 1;
            if used == K {
                break;
            }
        }
    }
    if used < K {
        return None;
    }
    let sample = Sample { x, cols: Columns::new(x), wave, rows, observed: rows.map(|i| wave[i]) };
    let d = x.cols();
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut divisors = vec![sample.atom(Term::One)?];
    for i in 0..d {
        if let Some(atom) = sample.atom(Term::Axis(i)) {
            divisors.push(atom);
        }
    }
    let simple = divisors.len();
    for i in 0..d {
        left.extend(sample.atom(Term::Axis(i)));
        right.extend(sample.atom(Term::Axis(i)));
        for j in 0..d {
            for s in [1, -1] {
                left.extend(sample.atom(Term::Tilt(i, j, s)));
                if j < i {
                    left.extend(sample.atom(Term::Sum(i, j, s)));
                    divisors.extend(sample.atom(Term::Sum(i, j, s)));
                }
            }
            for k in 0..d {
                if k <= j {
                    right.extend(sample.atom(Term::Quotient(i, j, k)));
                }
                for s in [1, -1] {
                    for power in [1, 2] {
                        if power == 1 && j <= k {
                            continue;
                        }
                        right.extend(sample.atom(Term::Product(i, j, k, s, power)));
                    }
                }
            }
        }
    }
    if signed {
        sample
            .join(&left, &right, &divisors, 1)
            .or_else(|| sample.powered(&divisors[1..], &divisors[..simple]))
            .or_else(|| sample.radical(&divisors[..simple], &divisors))
    } else {
        sample.join(&left, &right, &divisors, 2).or_else(|| sample.join(&left, &right, &divisors, 4))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::fvu;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(128, 6, Generator::new(seed).uniform_vec(0.35, 3.8, 768))
    }

    #[test]
    fn signs_turns_and_unknown_shifts_are_identified_on_new_inputs() {
        let x = draw(514);
        let check = Columns::new(&draw(784));
        for (text, signed) in [
            ("sin((x4*exp(-x3)+x5*(x0-x1**2))/(x2+x3))", true),
            ("cos(x2-x3+x5/(x1*x0)+0.86219)**4", false),
            ("cos((x0-x2+x1*(x2+x4)/x3)**3/x5)", true),
            ("sin(x3*x4*(x5+x1)*sqrt(x0/(x2*(x1+x2))))", true),
        ] {
            let law = parse(text).unwrap();
            let z = Columns::new(&x).eval(&law);
            let model = propose(&x, &z, signed).unwrap_or_else(|| panic!("no phase: {text}"));
            assert!(fvu(&check.eval(&model), &check.eval(&law)).unwrap() < 1e-16, "{text} -> {model}");
        }
    }
}
