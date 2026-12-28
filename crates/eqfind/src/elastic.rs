//! A product of powers is a plane in logarithmic coordinates. Look for an
//! additional generator by its component normal to the coordinate plane.
//! A second, weaker product can then be isolated by dividing out the first.
use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

mod quotient;
mod separation;

const PILOT: usize = 96;
const MAX: usize = 13;
type Slopes = [f64; MAX];

#[derive(Clone, Copy)]
enum Generator {
    Axis(usize),
    Shift(usize, f64),
    Sum(usize, usize, Option<usize>, bool),
    Norm(usize, usize, bool),
    Wave(usize, usize, bool, bool),
}
use Generator::*;

impl Generator {
    fn value(self, x: &[f64]) -> f64 {
        let add = |a: f64, b: f64, sub| if sub { a - b } else { a + b };
        match self {
            Axis(i) => x[i],
            Shift(i, b) => x[i] - b,
            Sum(i, j, k, sub) => add(x[i], x[j] * k.map_or(1., |k| x[k]), sub),
            Norm(i, j, sub) => add(x[i] * x[i], x[j] * x[j], sub),
            Wave(i, j, prod, cos) => {
                let a = if i == j {
                    x[i]
                } else if prod {
                    x[i] * x[j]
                } else {
                    x[i] - x[j]
                };
                if cos { a.cos() } else { a.sin() }
            }
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        let add = |a: Expr, b: Expr, sub| if sub { a - b } else { a + b };
        match self {
            Axis(i) => x(i),
            Shift(i, b) => x(i) - number(b),
            Sum(i, j, k, sub) => add(x(i), x(j) * k.map_or_else(Expr::one, x), sub),
            Norm(i, j, sub) => add(x(i).powi(2), x(j).powi(2), sub),
            Wave(i, j, prod, cos) => {
                let a = if i == j {
                    x(i)
                } else if prod {
                    x(i) * x(j)
                } else {
                    x(i) - x(j)
                };
                if cos { a.cos() } else { a.sin() }
            }
        }
    }
}

struct Sample<'a> {
    x: &'a Mat,
    y: &'a [f64],
    rows: Vec<usize>,
}

impl Sample<'_> {
    fn verify(&self, law: Expr) -> Option<Expr> {
        let pred = predict(&law, &Columns::new(self.x))?;
        if fvu(&pred, self.y)? > 1e-22 {
            return None;
        }
        let floor = 1e-12 * median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        pred.iter().zip(self.y).all(|(&v, &t)| (t == 0. || (v != 0. && v.signum() == t.signum())) && (v - t).abs() <= 1e-10 * t.abs() + floor).then_some(law)
    }
}

// Centering log magnitudes removes the unknown coefficient and the units
// of every input. Keep the signs separately: the magnitude of an exponent
// does not tell us whether the original law used x or |x|.
struct Factor {
    name: Generator,
    raw: Vec<f64>,
    unit: Vec<f64>,
    r: Slopes,
}

struct Plane<'a> {
    data: &'a Sample<'a>,
    columns: Vec<Factor>,
}

fn center(v: &mut [f64]) {
    let m = mean(v);
    for t in v {
        *t -= m;
    }
}

impl Plane<'_> {
    fn project(&self, v: &mut [f64]) -> Slopes {
        let mut b = [0.; MAX];
        for (f, c) in self.columns.iter().zip(&mut b) {
            *c = dot(&f.unit, v);
            axpy(-*c, &f.unit, v);
        }
        b
    }

    fn solve(&self, mut b: Slopes) -> Slopes {
        for (j, f) in self.columns.iter().enumerate().rev() {
            b[j] /= f.r[j];
            axpy(-b[j], &f.r[..j], &mut b[..j]);
        }
        b
    }

    fn factor(&self, name: Generator) -> Option<Factor> {
        let raw: Vec<_> = self.data.rows.iter().map(|&i| name.value(self.data.x.row(i))).collect();
        if raw.iter().any(|a| !a.is_normal()) {
            return None;
        }
        let mut unit: Vec<_> = raw.iter().map(|t| t.abs().ln()).collect();
        center(&mut unit);
        let scale = norm(&unit);
        if scale < 1e-10 {
            return None;
        }
        let mut r = self.project(&mut unit);
        let d = norm(&unit);
        if d < 1e-8 * scale {
            return None;
        }
        r[self.columns.len()] = d;
        for t in &mut unit {
            *t /= d;
        }
        Some(Factor { name, raw, unit, r })
    }

    fn generator(&self, residual: &[f64]) -> Option<Factor> {
        let mut best = 0.68 * norm(residual);
        let mut pick = None;
        let mut logs = [0.; PILOT];
        let mut offer = |g: Generator| {
            let l = &mut logs[..residual.len()];
            for (v, &i) in l.iter_mut().zip(&self.data.rows) {
                let a = g.value(self.data.x.row(i));
                if !a.is_normal() {
                    return;
                }
                *v = a.abs().ln();
            }
            center(l);
            let scale = norm(l);
            self.project(l);
            let d = norm(l);
            let gain = dot(l, residual).abs();
            if d > 1e-8 * scale && gain > best * d {
                best = gain / d;
                pick = Some(g);
            }
        };
        let d = self.data.x.cols();
        let mut units = [0.; MAX];
        for i in 0..d {
            units[i] = self.data.rows.iter().map(|&r| self.data.x[(r, i)].abs().ln()).sum::<f64>() / residual.len() as f64;
            for k in [false, true] {
                offer(Wave(i, i, false, k));
                for j in 0..i {
                    offer(Sum(i, j, None, k));
                    offer(Norm(i, j, k));
                    offer(Wave(i, j, true, k));
                    offer(Wave(i, j, false, k));
                }
            }
        }
        // A sum can compare a coordinate with a product. In log units
        // screen out pairs too far apart to resolve their cancellation.
        for i in 0..d {
            for j in 0..d {
                for k in 0..=j {
                    if (units[i] - units[j] - units[k]).abs() <= 4. && i != j && i != k {
                        offer(Sum(i, j, Some(k), false));
                        offer(Sum(i, j, Some(k), true));
                    }
                }
            }
        }
        self.factor(pick?)
    }

    // Solve the parity of the signed factors over GF(2), with one extra bit
    // for the sign of the coefficient. Use ordinary powers as the default.
    fn parity(&self, p: &Slopes, y: &[f64]) -> Option<u32> {
        let mut rows = [0u32; MAX + 1];
        let mut signs = 0;
        for (j, &a) in p.iter().enumerate() {
            if a.fract() == 0. && a as i64 & 1 != 0 {
                signs |= 1 << j;
            }
        }
        let rhs = 1 << (MAX + 1);
        for (i, &v) in y.iter().enumerate() {
            if v == 0. {
                continue;
            }
            let mut r = 1u32;
            for (j, f) in self.columns.iter().enumerate() {
                if p[j] != 0. && f.raw[i] < 0. {
                    r |= 2 << j;
                }
            }
            if v < 0. {
                r |= rhs;
            }
            while r != 0 {
                if r == rhs {
                    return None;
                }
                let j = r.trailing_zeros() as usize;
                if rows[j] == 0 {
                    rows[j] = r;
                    break;
                }
                r ^= rows[j];
            }
        }
        signs <<= 1;
        for (j, r) in rows.into_iter().enumerate().rev() {
            if (r & (signs | rhs)).count_ones() % 2 != 0 {
                signs ^= 1 << j;
            }
        }
        Some(signs >> 1)
    }

    fn product(&self, p: &Slopes, signs: u32) -> Option<Vec<f64>> {
        let mut v = vec![1.; self.data.rows.len()];
        for (j, f) in self.columns.iter().enumerate() {
            let a = p[j];
            if a == 0. {
                continue;
            }
            if a.abs() > 16. {
                return None;
            }
            let signed = signs & (1 << j) != 0;
            for (out, &t) in v.iter_mut().zip(&f.raw) {
                let m = if a.fract() == 0. { t.abs().powi(a as i32) } else { t.abs().powf(a) };
                *out *= if signed { m.copysign(t) } else { m };
            }
        }
        v.iter().all(|v| v.is_normal()).then_some(v)
    }

    fn expr(&self, p: &Slopes, signs: u32) -> Expr {
        let mut m = Expr::one();
        for (j, f) in self.columns.iter().enumerate() {
            let a = p[j];
            if a == 0. {
                continue;
            }
            let power = if let Some(q) = limit_denominator(a, 32)
                && q.to_f64() == a
            {
                Expr::num(Num::Rat(q))
            } else {
                Expr::float(a)
            };
            let u = f.name.expr();
            let signed = signs & (1 << j) != 0;
            let term = if (a.fract() == 0. && (a as i64 & 1 != 0) == signed) || f.raw.iter().all(|t| *t > 0.) {
                u.pow(&power)
            } else if signed {
                &u * u.abs().pow(&(power - Expr::one()))
            } else {
                u.abs().pow(&power)
            };
            m = m * term;
        }
        m
    }

    fn law(&self, p: Slopes, y: &[f64]) -> Option<Expr> {
        if p.iter().all(|&a| a == 0.) {
            return None;
        }
        let signs = self.parity(&p, y)?;
        let v = self.product(&p, signs)?;
        let r: Vec<_> = y.iter().zip(&v).map(|(y, x)| y / x).collect();
        let c = median(&r);
        if !c.is_normal() || !r.iter().all(|a| (a - c).abs() <= 1e-9 * c.abs()) {
            return None;
        }
        let m = self.expr(&p, signs);
        self.data.verify(constant(c) * &m).or_else(|| self.data.verify(Expr::float(c) * m))
    }

    // Locate an unknown origin without a grid on the original units. The
    // distance to the nearer endpoint is exp(s). Differentiate the *unit*
    // log vector; otherwise pushing the origin to infinity looks like a fit.
    // For an input, project out the existing axes before matching the normal
    // component to the response. For an output, match the plane itself.
    fn origin(&self, x: &[f64], normal: Option<&[f64]>) -> Option<f64> {
        let mid = median(x);
        let mut v = [0.; PILOT];
        let mut dv = [0.; PILOT];
        let (v, dv) = (&mut v[..x.len()], &mut dv[..x.len()]);
        for side in [1., -1.] {
            let edge = x.iter().map(|t| t * side).fold(f64::INFINITY, f64::min);
            let mut delta = mid * side - edge;
            if !delta.is_normal() {
                continue;
            }
            for step in 0..16 {
                for ((&t, u), du) in x.iter().zip(&mut *v).zip(&mut *dv) {
                    let a = (t * side - edge) / delta;
                    *u = a.ln_1p();
                    *du = -a / (1. + a);
                }
                center(v);
                center(dv);
                if normal.is_some() {
                    self.project(v);
                    self.project(dv);
                }
                let ss = dot(v, v);
                if ss < 1e-22 || !ss.is_finite() {
                    break;
                }
                axpy(-dot(v, dv) / ss, v, dv);
                if let Some(q) = normal {
                    let n = dot(q, q);
                    axpy(-dot(v, q) / n, q, v);
                    axpy(-dot(dv, q) / n, q, dv);
                } else {
                    self.project(v);
                    self.project(dv);
                }
                let loss = dot(v, v) / ss;
                if loss < 1e-27 || (step >= 13 && loss < 1e-15) {
                    return Some(side * (edge - delta));
                }
                if loss > 0.45 || (step > 5 && loss > 0.02) {
                    break;
                }
                let ds = -dot(v, dv) / dot(dv, dv);
                if !ds.is_finite() || ds.abs() < 1e-14 {
                    if loss < 1e-15 {
                        return Some(side * (edge - delta));
                    }
                    break;
                }
                delta *= ds.clamp(-4., 4.).exp();
            }
        }
        None
    }

    fn translated(&self, y: &[f64]) -> Option<(Slopes, u32)> {
        let h = self.origin(y, None)?;
        let v: Vec<_> = y.iter().map(|t| t - h).collect();
        let mut l: Vec<_> = v.iter().map(|t| t.abs().ln()).collect();
        center(&mut l);
        let p = round(self.solve(self.project(&mut l)));
        Some((p, self.parity(&p, &v)?))
    }

    fn affine(&self, y: &[f64]) -> Option<Expr> {
        let trial = |r: &[f64], linear: Option<(Generator, f64)>| {
            let (p, s) = self.translated(r)?;
            let v = self.product(&p, s)?;
            let (a, c) = line(&v, r)?;
            let mut law = number(a) + number(c) * self.expr(&p, s);
            if let Some((g, b)) = linear {
                law = law + number(b) * g.expr();
            }
            self.data.verify(law)
        };
        if let Some(e) = trial(y, None) {
            return Some(e);
        }
        // A dominant linear term can hide the origin. Deflate it only
        // when an integer slope explains most of the response variance.
        let my = mean(y);
        let ss = y.iter().map(|v| (v - my).powi(2)).sum::<f64>();
        for f in &self.columns {
            let mx = mean(&f.raw);
            let (mut xx, mut xy) = (0., 0.);
            for (&u, &v) in f.raw.iter().zip(y) {
                xx += (u - mx).powi(2);
                xy += (u - mx) * (v - my);
            }
            let b = (xy / xx).round();
            if b * (2. * xy - b * xx) > 0.9 * ss {
                let r: Vec<_> = f.raw.iter().zip(y).map(|(x, y)| y - b * x).collect();
                if let Some(e) = trial(&r, Some((f.name, b))) {
                    return Some(e);
                }
            }
        }
        None
    }

    fn peel(&self, p: Slopes, y: &[f64]) -> Option<Expr> {
        let signs = self.parity(&p, y)?;
        let m = self.product(&p, signs)?;
        let r: Vec<_> = y.iter().zip(&m).map(|(y, x)| y / x).collect();
        let c = median(&r);
        if !c.is_normal() || r.iter().any(|v| !(0.25..=2.25).contains(&(v / c))) {
            return None;
        }
        let mut residual = vec![0.; r.len()];
        for q in [1, 2, -1, -2] {
            for (z, &a) in residual.iter_mut().zip(&r) {
                *z = (a / c).powi(q);
            }
            let trial = |u: &Slopes, parity: u32| {
                let t = self.product(u, parity)?;
                let (a, b) = line(&t, &residual)?;
                let a = a * c.powi(q);
                let b = b * c.powi(q);
                if !a.is_normal() || !b.is_normal() {
                    return None;
                }
                let powers = p.map(|a| a * f64::from(q));
                let combined = std::array::from_fn(|j| powers[j] + u[j]);
                let s = if q.abs() == 1 { signs } else { 0 };
                let expand = q.abs() == 1 || y.iter().all(|v| v.signum() == y[0].signum());
                for snap in [true, false] {
                    let coef = if snap { simple } else { Expr::float };
                    let mut law = if expand {
                        (coef(a) * self.expr(&powers, s) + coef(b) * self.expr(&combined, s ^ parity)).powr(1, q.into())
                    } else {
                        self.expr(&p, signs) * (coef(a) + coef(b) * self.expr(u, parity)).powr(1, q.into())
                    };
                    if q.abs() == 2 && (if expand { y[0] } else { c }) < 0. {
                        law = -law;
                    }
                    if let Some(e) = self.data.verify(law) {
                        return Some(e);
                    }
                }
                None
            };
            // A shift in the original coordinates becomes the reciprocal
            // carrier after division. This still works for tiny corrections.
            if p.iter().any(|&a| a != 0.)
                && let Some(law) = trial(&p.map(|a| -a * f64::from(q)), if q.abs() == 1 { signs } else { 0 })
            {
                return Some(law);
            }
            if let Some((u, s)) = self.translated(&residual) {
                // Subtraction loses precision in a weak second factor.
                // Refit both amplitudes under a short fractional power
                // before accepting an almost-identical free exponent.
                let short = u.map(|x| (4. * x).round() / 4.);
                if short != u
                    && u.iter().zip(short).all(|(&x, v)| (x - v).abs() <= 1e-5)
                    && let Some(law) = trial(&short, s)
                {
                    return Some(law);
                }
                if let Some(law) = trial(&u, s) {
                    return Some(law);
                }
            }
            for shift in [c, c.signum()] {
                if shift != c && (shift - c).abs() > 0.1 {
                    continue;
                }
                let mut z: Vec<_> = r.iter().map(|a| (a / shift).powi(q) - 1.).collect();
                let peak = z.iter().map(|t| t.abs()).fold(0., f64::max);
                if peak < 1e-13 {
                    continue;
                }
                let mut l: Vec<_> = z.iter().map(|v| v.abs().max(peak * 1e-12).ln()).collect();
                center(&mut l);
                let total = norm(&l);
                let b = self.project(&mut l);
                if norm(&l) > 0.42 * total {
                    continue;
                }
                let u = self.solve(b).map(|a| (2. * a).round() / 2.);
                // The fitted intercept can move the zero of the correction.
                // Only the larger deviations carry reliable sign information.
                let floor = median(&z.iter().map(|v| v.abs()).collect::<Vec<_>>()).max(peak * 1e-5);
                for v in &mut z {
                    if v.abs() < floor {
                        *v = 0.;
                    }
                }
                if let Some(s) = self.parity(&u, &z)
                    && let Some(law) = trial(&u, s)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn recover(&self, b: Slopes, loss: f64, y: &[f64]) -> Option<Expr> {
        let p = self.solve(b);
        if loss < 1e-8 {
            if let Some(e) = self.law(round(p), y) {
                return Some(e);
            }
        }
        if loss > 0.08 * (y.len() as f64).sqrt() {
            return None;
        }
        let snapped = p.map(|a| (2. * a).round() / 2.);
        if p.iter().zip(snapped).any(|(a, b)| (a - b).abs() > 0.21) {
            return None;
        }
        self.peel(snapped, y)
    }
}

fn round(p: Slopes) -> Slopes {
    p.map(|a| {
        if let Some(q) = limit_denominator(a, 512)
            && (q.to_f64() - a).abs() < if q.denom() <= 16 { 1e-8 } else { 1e-10 }
        {
            q.to_f64()
        } else {
            a
        }
    })
}

fn number(a: f64) -> Expr {
    if let Some(q) = limit_denominator(a, 128)
        && (q.to_f64() - a).abs() < 1e-14 * a.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(a)
    }
}

// The slope of a tiny correction has fewer reliable digits than the
// response. Prefer a low-denominator coefficient only if every row agrees.
fn simple(a: f64) -> Expr {
    if let Some(q) = limit_denominator(a, 64)
        && (q.to_f64() - a).abs() < 1e-5 * a.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        constant(a)
    }
}

fn line(x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    let (mx, my) = (mean(x), mean(y));
    let (mut xx, mut xy) = (0., 0.);
    for (&x, &y) in x.iter().zip(y) {
        xx += (x - mx).powi(2);
        xy += (x - mx) * (y - my);
    }
    let b = xy / xx;
    let a = median(&x.iter().zip(y).map(|(x, y)| y - b * x).collect::<Vec<_>>());
    (b.is_normal() && x.iter().zip(y).all(|(x, y)| (a + b * x - y).abs() <= 2e-10 * y.abs())).then_some((a, b))
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..MAX).contains(&x.cols()) || x.rows() != y.len() {
        return None;
    }
    let rows: Vec<_> = (0..y.len()).filter(|&i| y[i].is_normal()).take(PILOT).collect();
    if rows.len() < 32.max(3 * x.cols()) {
        return None;
    }
    let data = Sample { x, y, rows };
    let target: Vec<_> = data.rows.iter().map(|&i| y[i]).collect();
    let mut residual: Vec<_> = target.iter().map(|v| v.abs().ln()).collect();
    center(&mut residual);
    if norm(&residual) < 1e-12 {
        return None;
    }
    let mut plane = Plane { data: &data, columns: Vec::with_capacity(x.cols() + 1) };
    for j in 0..x.cols() {
        if let Some(f) = plane.factor(Axis(j)) {
            plane.columns.push(f);
        }
    }
    let mut b = plane.project(&mut residual);
    if let Some(law) = plane.recover(b, norm(&residual), &target) {
        return Some(law);
    }
    if let Some(law) = plane.affine(&target) {
        return Some(law);
    }
    let shifted = (norm(&residual) > 1e-10)
        .then(|| {
            plane.columns.iter().find_map(|f| {
                let Axis(i) = f.name else {
                    return None;
                };
                let h = plane.origin(&f.raw, Some(&residual))?;
                plane.factor(Shift(i, h))
            })
        })
        .flatten();
    if let Some(f) = shifted.or_else(|| plane.generator(&residual)) {
        let c = dot(&f.unit, &residual);
        b[plane.columns.len()] = c;
        axpy(-c, &f.unit, &mut residual);
        plane.columns.push(f);
        if let Some(law) = plane.recover(b, norm(&residual), &target) {
            return Some(law);
        }
        plane.columns.pop();
    }
    quotient::find(&data).or_else(|| separation::find(&plane, &target))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn signed_fractional_factor_extrapolates_past_shifted_input_range() {
        let mut rng = Generator::new(1094);
        let mut x = Mat::from_vec(192, 8, rng.uniform_vec(-3., 3., 192 * 8));
        for i in 0..192 {
            x[(i, 3)] = x[(i, 3)].exp() * if i < 144 { 1. } else { 90. };
            x[(i, 0)] *= 1e25;
            x[(i, 6)] *= 1e-12;
        }
        let y: Vec<_> = x.row_iter().map(|u| -7.3 * u[6] * u[1].abs().powf(0.73) / (u[3] + 1.7).sqrt()).collect();
        let law = propose(&x.slice_rows(0, 144), &y[..144]).unwrap();
        assert!(fvu(&values(&law, &x.slice_rows(144, 192)), &y[144..]).unwrap() < 1e-22);
    }

    #[test]
    fn shifted_signed_lobes_expose_a_positive_envelope() {
        let mut rng = Generator::new(9421);
        let x = Mat::from_vec(400, 6, rng.uniform_vec(0.3, 4., 2400));
        let f = |u: &[f64]| u[0] * u[1] / (u[2] * u[3]) * (0.6 + (u[4] - u[5]).sin() * (1.7 + 0.38 * u[0] * u[3] / u[1].powi(2)).sqrt());
        let y: Vec<_> = x.row_iter().map(f).collect();
        let law = propose(&x, &y).unwrap();
        let fresh = Mat::from_vec(91, 6, rng.uniform_vec(0.12, 8., 91 * 6));
        let truth: Vec<_> = fresh.row_iter().map(f).collect();
        assert!(fvu(&values(&law, &fresh), &truth).unwrap() < 1e-20, "{law}");
    }

    #[test]
    fn tiny_tail_cannot_change_sign_below_the_absolute_floor() {
        let mut rng = Generator::new(9517);
        let mut x = Mat::from_vec(130, 5, rng.uniform_vec(-2., 2., 650));
        x[(129, 4)] = 1e-30;
        let mut y: Vec<_> = x.row_iter().map(|u| 1e-80 * u[4] * u[0].powi(2)).collect();
        let law = propose(&x, &y).unwrap();
        assert!((values(&law, &x)[129] / y[129] - 1.).abs() < 1e-12);
        y[129] = -y[129];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn diagonal_denominator_with_two_signed_products_and_unused_axes() {
        let mut rng = Generator::new(796);
        let mut x = Mat::from_vec(220, 8, rng.uniform_vec(-2., 2., 220 * 8));
        for i in 165..220 {
            x[(i, 2)] *= 40.;
        }
        let y: Vec<_> = x.row_iter().map(|u| (u[6] * u[1] - 3. * u[3] * u[0]) / (1. + u[2].powi(2))).collect();
        let law = propose(&x.slice_rows(0, 165), &y[..165]).unwrap();
        assert!(fvu(&values(&law, &x.slice_rows(165, 220)), &y[165..]).unwrap() < 1e-22);
    }
}
