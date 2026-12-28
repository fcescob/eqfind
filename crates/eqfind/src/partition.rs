//! A product need not separate into two products. In log coordinates find
//! groups that explain the *curvature* left after fitting all axis powers.
//! Keep only groups whose elasticities agree on a common integer lattice;
//! fit the unresolved part in the original coordinates, not in log space.
use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat};

const N: usize = 128;
const D: usize = 8;
const WIDTH: usize = 1 + D + 4;
type Vector = [f64; N];
type Coeff = [f64; WIDTH];
type Powers = [i32; WIDTH];

#[derive(Clone, Copy)]
enum Term {
    One,
    Axis(usize),
    Sum(usize, usize, bool),
    Square(usize),
    Exp(usize),
    Log(usize),
    Pair(usize, usize),
    Mixed(usize, usize),
}
use Term::*;

impl Term {
    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            One => Expr::one(),
            Axis(i) => x(i),
            Sum(i, j, sub) => {
                if sub {
                    x(i) - x(j)
                } else {
                    x(i) + x(j)
                }
            }
            Square(i) => Expr::one() + x(i).powi(2),
            Exp(i) => x(i).exp(),
            Log(i) => x(i).abs().log(),
            Pair(i, j) => x(i) * x(j),
            Mixed(i, j) => x(i).abs().log() * x(j),
        }
    }
}

struct Sample<'a> {
    x: &'a Mat,
    y: &'a [f64],
    cols: Vec<Vector>,
    log: Vec<Vector>,
    target: Vector,
}

impl Sample<'_> {
    fn column(&self, term: Term) -> Vector {
        let x = &self.cols;
        match term {
            One => [1.; N],
            Axis(i) => x[i],
            Sum(i, j, sub) => std::array::from_fn(|r| if sub { x[i][r] - x[j][r] } else { x[i][r] + x[j][r] }),
            Square(i) => x[i].map(|v| 1. + v * v),
            Exp(i) => x[i].map(f64::exp),
            Log(i) => self.log[i],
            Pair(i, j) => std::array::from_fn(|r| x[i][r] * x[j][r]),
            Mixed(i, j) => std::array::from_fn(|r| self.log[i][r] * x[j][r]),
        }
    }

    fn verify(&self, law: Expr) -> Option<Expr> {
        let pred = predict(&law, &Columns::new(self.x))?;
        let floor = 1e-12 * median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        (fvu(&pred, self.y)? <= 1e-22
            && pred.iter().zip(self.y).all(|(&v, &t)| {
                v.is_finite() && t.is_finite() && (t == 0. || (v != 0. && v.signum() == t.signum())) && (v - t).abs() <= 1e-10 * t.abs() + floor
            }))
        .then_some(law)
    }
}

struct Column {
    term: Term,
    unit: Vector,
    r: Coeff,
}

struct Basis(Vec<Column>);

impl Basis {
    fn project(&self, v: &mut Vector) -> Coeff {
        let mut b = [0.; WIDTH];
        for (c, a) in self.0.iter().zip(&mut b) {
            *a = dot(v, &c.unit);
            axpy(-*a, &c.unit, v);
        }
        b
    }

    fn column(&self, term: Term, mut v: Vector) -> Option<Column> {
        let before = norm(&v);
        let mut r = self.project(&mut v);
        let size = norm(&v);
        if !size.is_normal() || size < 1e-10 * before {
            return None;
        }
        r[self.0.len()] = size;
        let inv = size.recip();
        for t in &mut v {
            *t *= inv;
        }
        Some(Column { term, unit: v, r })
    }

    fn add(&mut self, term: Term, v: Vector) -> Option<()> {
        self.0.push(self.column(term, v)?);
        Some(())
    }

    fn solve(&self, mut b: Coeff) -> Coeff {
        for (i, c) in self.0.iter().enumerate().rev() {
            b[i] /= c.r[i];
            axpy(-b[i], &c.r[..i], &mut b[..i]);
        }
        b
    }

    fn affine(&self, b: Coeff, size: f64, snap: bool) -> Expr {
        let a = self.solve(b);
        Expr::sum(self.0.iter().zip(a).enumerate().filter_map(|(j, (c, t))| {
            if t.abs() * c.r[j] < 2e-12 * size {
                return None;
            }
            Some(if snap { constant(t) } else { Expr::float(t) } * c.term.expr())
        }))
    }

    fn expression(&self, p: Powers) -> Expr {
        Expr::product(self.0.iter().zip(p).filter(|(_, k)| *k != 0).map(|(c, k)| c.term.expr().powi(k.into())))
    }

    fn divide(&self, data: &Sample, p: Powers, mut v: Vector) -> Vector {
        for (c, k) in self.0.iter().zip(p) {
            if k != 0 {
                for (a, x) in v.iter_mut().zip(data.column(c.term)) {
                    *a /= x.powi(k);
                }
            }
        }
        v
    }

    // When the residual is tiny in log space, a second product may have
    // been hidden by the first. On the half furthest from the median its
    // own logarithm is well resolved. Refit in the same learned groups.
    fn companion(&self, data: &Sample, b: Coeff) -> Option<Expr> {
        let mut p = [0; WIDTH];
        for (i, c) in self.0.iter().enumerate().skip(1) {
            if matches!(c.term, Exp(_)) || (b[i] - b[i].round()).abs() > 0.1 || b[i].abs() > 12. {
                return None;
            }
            p[i] = b[i].round() as i32;
        }
        let y = self.divide(data, p, data.target);
        let center = median(&y);
        let dev = y.map(|a| (a - center).abs());
        let cutoff = median(&dev);
        if cutoff > 0.08 * center.abs() || !cutoff.is_finite() {
            return None;
        }
        let mut restricted = Basis(Vec::with_capacity(self.0.len()));
        for c in &self.0 {
            let mut u = match c.term {
                One => [1.; N],
                Axis(j) => data.log[j],
                _ => data.column(c.term).map(|a| a.abs().ln()),
            };
            for (v, a) in u.iter_mut().zip(&dev) {
                if *a <= cutoff {
                    *v = 0.;
                }
            }
            restricted.add(c.term, u)?;
        }
        let mut r = dev.map(|a| if a > cutoff { a.ln() } else { 0. });
        let exponents = restricted.solve(restricted.project(&mut r));
        let mut q = [0; WIDTH];
        for (i, &v) in exponents.iter().enumerate().skip(1) {
            if (v - v.round()).abs() > 0.15 || v.abs() > 12. {
                return None;
            }
            q[i] = v.round() as i32;
        }
        let w = self.divide(data, q.map(|v| -v), [1.; N]);
        let (mx, my) = (mean(&w), mean(&y));
        let z = w.map(|v| v - mx);
        let slope = dot(&z, &y.map(|v| v - my)) / dot(&z, &z);
        let intercept = my - mx * slope;
        if !slope.is_normal() || !intercept.is_normal() {
            return None;
        }
        let combined = std::array::from_fn(|i| p[i] + q[i]);
        data.verify(constant(intercept) * self.expression(p) + constant(slope) * self.expression(combined))
    }
}

// A single projection of the nonlinear columns serves all power partitions
// and both orientations of the fraction. Only extend QR on a strong pivot.
struct Tail {
    base: Basis,
    bank: Vec<Column>,
    seen: Vec<(Powers, i32)>,
}

impl Tail {
    fn new(data: &Sample) -> Option<Self> {
        let mut base = Basis(Vec::with_capacity(WIDTH));
        base.add(One, [1.; N])?;
        let d = data.cols.len();
        for j in 0..d {
            base.add(Axis(j), data.cols[j])?;
        }
        Some(Self { base, bank: Vec::new(), seen: Vec::new() })
    }

    fn prepare(&mut self, data: &Sample) {
        let d = data.cols.len();
        self.bank.reserve(d * (3 * d + 5) / 2);
        let mut add = |t| {
            if let Some(col) = self.base.column(t, data.column(t)) {
                self.bank.push(col);
            }
        };
        for j in 0..d {
            add(Log(j));
            add(Exp(j));
            for i in 0..=j {
                add(Pair(i, j));
            }
            for i in 0..d {
                add(Mixed(i, j));
            }
        }
    }

    fn solve(&mut self, data: &Sample, v: &Vector, finish: impl Fn(Expr) -> Expr) -> Option<Expr> {
        self.base.0.truncate(data.cols.len() + 1);
        let size = norm(v);
        if !size.is_normal() {
            return None;
        }
        let mut residual = *v;
        let mut b = self.base.project(&mut residual);
        for depth in 0..=3 {
            let error = norm(&residual);
            if error < 1e-11 * size {
                return [true, false].into_iter().find_map(|snap| data.verify(finish(self.base.affine(b, size, snap))));
            }
            if depth == 3 {
                break;
            }
            if self.bank.is_empty() {
                self.prepare(data);
            }
            let mut best = 0.5 * error;
            let mut chosen = None;
            for c in &self.bank {
                let mut score = dot(&residual, &c.unit).abs();
                if depth != 0 {
                    let mut left = 1.;
                    for q in &self.base.0[data.cols.len() + 1..] {
                        left -= dot(&c.unit, &q.unit).powi(2);
                    }
                    if left < 1e-12 {
                        continue;
                    }
                    score /= left.sqrt();
                }
                if score > best {
                    best = score;
                    chosen = Some(c.term);
                }
            }
            let t = chosen?;
            let i = self.base.0.len();
            self.base.add(t, data.column(t))?;
            let unit = &self.base.0[i].unit;
            b[i] = dot(unit, &residual);
            axpy(-b[i], unit, &mut residual);
        }
        None
    }

    // Variable projection leaves just two nonlinear coordinates. A shifted
    // denominator H + a is linear in a at fixed exponential rate. Project
    // both derivatives off the free numerator before updating the rate.
    fn shifted(&mut self, data: &Sample, plane: &Basis, b: Coeff, rate_axis: usize, mut rate: f64) -> Option<Expr> {
        self.base.0.truncate(data.cols.len() + 1);
        let x = &data.cols[rate_axis];
        let mut p = [0; WIDTH];
        let mut pole = None;
        for (j, c) in plane.0.iter().enumerate().skip(1) {
            if matches!(c.term, Exp(_)) || b[j].abs() > 12. {
                continue;
            }
            let k = b[j].round();
            if k < 0. && (b[j] - k).abs() < 0.2 && pole.is_none() {
                pole = Some((c.term, -k as i32));
            } else if (b[j] - k).abs() < 0.03 {
                p[j] = k as i32;
            }
        }
        let (term, power) = pole?;
        let pole = data.column(term).map(|a| a.powi(power));
        let target = plane.divide(data, p, data.target);
        let mut shift = 0.;
        let mut previous = f64::INFINITY;
        for _ in 0..8 {
            let mut a: Vector = std::array::from_fn(|i| target[i] * (-rate * x[i]).exp());
            let mut r: Vector = std::array::from_fn(|i| a[i] * (pole[i] + shift));
            let mut g: Vector = std::array::from_fn(|i| -r[i] * x[i]);
            let size = norm(&r);
            let coeff = self.base.project(&mut r);
            let err = norm(&r) / size;
            if !err.is_finite() || err > 0.85 * previous {
                return None;
            }
            if err < 2e-14 {
                let law = plane.expression(p) * (Expr::float(rate) * Expr::sym(rate_axis)).exp() * self.base.affine(coeff, size, true)
                    / (term.expr().powi(power.into()) + constant(shift));
                return data.verify(law);
            }
            previous = err;
            self.base.project(&mut a);
            self.base.project(&mut g);
            let aa = dot(&a, &a);
            let ga = dot(&a, &g) / aa;
            axpy(-ga, &a, &mut g);
            let step = -dot(&g, &r) / dot(&g, &g);
            rate += step;
            shift -= dot(&a, &r) / aa + ga * step;
        }
        None
    }
}

fn trial(data: &Sample, plane: &Basis, tail: &mut Tail, p: Powers, h: i32) -> Option<Expr> {
    // The basis only grows by appending generators. A zero extension of
    // a previously tested lattice point describes exactly the same fit.
    if tail.seen.contains(&(p, h)) {
        return None;
    }
    tail.seen.push((p, h));
    let mut v = plane.divide(data, p, data.target);
    let sign = if h == 2 { v[0].signum() } else { 1. };
    if h == 2 {
        if v.iter().any(|a| *a * sign <= 0.) {
            return None;
        }
        v = v.map(|a| a.abs().sqrt());
    } else if h == 3 {
        v = v.map(f64::cbrt);
    }
    for power in [h, -h] {
        if power < 0 {
            v = v.map(f64::recip);
        }
        if let Some(law) = tail.solve(data, &v, |r| {
            let e = plane.expression(p) * r.powi(power.into());
            if sign < 0. { -e } else { e }
        }) {
            return Some(law);
        }
    }
    None
}

fn partitions(data: &Sample, plane: &Basis, tail: &mut Tail, b: Coeff) -> Option<Expr> {
    for h in [1, 2, 3] {
        let mut last = [0; WIDTH];
        for tol in [0.09, 0.35] {
            let mut p = [0; WIDTH];
            for (j, c) in plane.0.iter().enumerate().skip(1) {
                let k = (b[j] / f64::from(h)).round() * f64::from(h);
                if !matches!(c.term, Exp(_)) && (k - b[j]).abs() < tol && k.abs() <= 12. {
                    p[j] = k as i32;
                }
            }
            let count = p.iter().filter(|&&k| k != 0).count();
            if p == last || count < 2 {
                continue;
            }
            last = p;
            if let Some(law) = trial(data, plane, tail, p, h) {
                return Some(law);
            }
            // A factor can be shared with the unresolved polynomial. Its
            // apparent exponent then includes part of the polynomial's
            // degree. Branch in just one coordinate, not over all subsets.
            if p.iter().filter(|k| k.abs() >= 2).count() < 2 {
                continue;
            }
            for (j, c) in plane.0.iter().enumerate().skip(1) {
                if !matches!(c.term, Axis(_)) {
                    continue;
                }
                if h > 1 && p[j] != 0 && count >= 3 {
                    let mut q = p;
                    q[j] = 0;
                    if let Some(law) = trial(data, plane, tail, q, h) {
                        return Some(law);
                    }
                } else if h == 1 && p[j] == 0 && (1.5..=12.).contains(&b[j].abs()) {
                    let k = b[j].round() as i32;
                    for step in 0..=2 {
                        let mut q = p;
                        q[j] = k - k.signum() * step;
                        if q[j] != 0
                            && let Some(law) = trial(data, plane, tail, q, h)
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

fn generators(data: &Sample, plane: &Basis) -> Vec<Column> {
    let d = data.cols.len();
    let mut bank = Vec::with_capacity(d * (d + 1));
    let mut test = |t| {
        let v = match t {
            Exp(j) => data.cols[j],
            _ => data.column(t).map(|a| a.abs().ln()),
        };
        if let Some(c) = plane.column(t, v) {
            bank.push(c);
        }
    };
    for j in 0..data.cols.len() {
        test(Exp(j));
        test(Square(j));
        for i in 0..j {
            test(Sum(i, j, false));
            test(Sum(i, j, true));
        }
    }
    bank
}

fn grow(bank: &mut Vec<Column>, width: usize, r: &Vector, err: f64) -> Option<Column> {
    let mut best = 0.45 * err;
    let mut choice = None;
    for (j, c) in bank.iter().enumerate() {
        let gain = dot(r, &c.unit).abs();
        if gain > best {
            best = gain;
            choice = Some(j);
        }
    }
    let pivot = bank.swap_remove(choice?);
    // Transport the candidate projections to the next normal space.
    if width + 1 < WIDTH {
        bank.retain_mut(|c| {
            let a = dot(&pivot.unit, &c.unit);
            let length = (1. - a * a).sqrt();
            if !length.is_finite() || length < 1e-6 {
                return false;
            }
            c.r[width + 1] = length * c.r[width];
            c.r[width] *= a;
            let inv = length.recip();
            for (v, q) in c.unit.iter_mut().zip(&pivot.unit) {
                *v = (*v - a * q) * inv;
            }
            true
        });
    }
    Some(pivot)
}

// If the plane alone is weak, require a visible first- or second-order
// interaction before constructing the nonlinear dictionary.
fn interaction(data: &Sample, r: &Vector, err: f64) -> bool {
    let threshold = (0.3 * err).powi(2);
    let mut centered = Vec::with_capacity(data.cols.len());
    for col in &data.cols {
        let mu = mean(col);
        let z = col.map(|v| v - mu);
        if dot(r, &z).powi(2) > threshold * dot(&z, &z) {
            return true;
        }
        centered.push(z);
        for w in &centered {
            let cross: Vector = std::array::from_fn(|i| z[i] * w[i]);
            let variance = dot(&cross, &cross) - (N as f64) * mean(&cross).powi(2);
            if dot(r, &cross).powi(2) > threshold * variance {
                return true;
            }
        }
    }
    false
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(5..=D).contains(&x.cols()) || !(N..=512).contains(&y.len()) || x.rows() != y.len() {
        return None;
    }
    let mut rows = [0; N];
    let mut valid = (0..y.len()).filter(|&i| y[i].is_normal() && x.row(i).iter().all(|v| v.is_normal()));
    for i in &mut rows {
        *i = valid.next()?;
    }
    let target = rows.map(|i| y[i]);
    let mut residual = target.map(|v| v.abs().ln());
    let mut plane = Basis(Vec::with_capacity(WIDTH));
    plane.add(One, [1.; N])?;
    let mut b = plane.project(&mut residual);
    let size = norm(&residual);
    if size < 1e-10 {
        return None;
    }
    let mut data = Sample { x, y, cols: Vec::with_capacity(x.cols()), log: Vec::with_capacity(x.cols()), target };
    for j in 0..x.cols() {
        let xj = rows.map(|i| x[(i, j)]);
        let log = xj.map(|a| a.abs().ln());
        data.cols.push(xj);
        data.log.push(log);
        plane.add(Axis(j), log)?;
        let unit = &plane.0[j + 1].unit;
        b[j + 1] = dot(&residual, unit);
        axpy(-b[j + 1], unit, &mut residual);
    }
    let mut tail = None;
    let mut bank = None;
    loop {
        let err = norm(&residual);
        if bank.is_none() && err > 0.26 * size && !interaction(&data, &residual, err) {
            return None;
        }
        if err < 0.26 * size || (bank.is_some() && err < 0.4 * size) {
            let slopes = plane.solve(b);
            if bank.is_some()
                && err < 0.08 * size
                && let Some(law) = plane.companion(&data, slopes)
            {
                return Some(law);
            }
            let t = match &mut tail {
                Some(t) => t,
                None => tail.insert(Tail::new(&data)?),
            };
            if let Some(law) = partitions(&data, &plane, t, slopes) {
                return Some(law);
            }
            if err < 0.04 * size
                && let Exp(j) = plane.0.last()?.term
                && let Some(law) = t.shifted(&data, &plane, slopes, j, slopes[plane.0.len() - 1])
            {
                return Some(law);
            }
        }
        if plane.0.len() == WIDTH || err < 1e-10 * size {
            return None;
        }
        let candidates = bank.get_or_insert_with(|| generators(&data, &plane));
        let pivot = grow(candidates, plane.0.len(), &residual, err)?;
        let a = dot(&pivot.unit, &residual);
        b[plane.0.len()] = a;
        axpy(-a, &pivot.unit, &mut residual);
        plane.0.push(pivot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn grouped_powers_leave_a_free_interaction() {
        let mut rng = Generator::new(445);
        let mut x = Mat::from_vec(240, 7, rng.uniform_vec(-2., 2., 240 * 7));
        for i in 0..180 {
            x[(i, 4)] *= 0.03;
            x[(i, 6)] *= 0.02;
        }
        let y: Vec<_> = x.row_iter().map(|u| (u[0] - u[1]).powi(2) * u[2] * (1. + u[3].powi(2)) * (2.37 + u[4] * u[5] - 1.41 * u[6])).collect();
        let fit = propose(&x.slice_rows(0, 180), &y[..180]).unwrap();
        let pred = values(&fit, &x.slice_rows(180, 240));
        assert!(fvu(&pred, &y[180..]).unwrap() <= 1e-22);
    }

    #[test]
    fn inverse_root_preserves_signed_factors_and_checks_small_values() {
        let mut rng = Generator::new(4711);
        let mut x = Mat::from_vec(196, 6, rng.uniform_vec(-1.5, 1.5, 196 * 6));
        for i in 0..196 {
            x[(i, 0)] += 2.;
            if i >= 160 {
                x[(i, 3)] *= 5.;
            }
        }
        x[(159, 2)] = 1e-12;
        let mut y: Vec<_> = x.row_iter().map(|u| ((u[1] + u[4]) * u[2] / (60. + u[5] - u[3] * u[0].ln())).powi(3)).collect();
        let cal = x.slice_rows(0, 160);
        let fit = propose(&cal, &y[..160]).unwrap();
        assert!(fvu(&values(&fit, &x.slice_rows(160, 196)), &y[160..]).unwrap() <= 1e-22);
        y[159] = -y[159];
        assert!(propose(&cal, &y[..160]).is_none());
    }

    #[test]
    fn shifted_denominator_and_unknown_exponential_rate() {
        let mut rng = Generator::new(915);
        let mut x = Mat::from_vec(224, 6, rng.uniform_vec(0.5, 2.5, 224 * 6));
        for i in 0..224 {
            if i < 162 {
                x[(i, 3)] += 1.9;
            } else {
                x[(i, 4)] *= 2.;
            }
        }
        let y: Vec<_> = x.row_iter().map(|u| (51.7 + u[0] - u[2] - 0.37 * u[5]) * u[1] * (-1.327 * u[4]).exp() / (0.53 + u[3].powi(2))).collect();
        let fit = propose(&x.slice_rows(0, 162), &y[..162]).unwrap();
        assert!(fvu(&values(&fit, &x.slice_rows(162, 224)), &y[162..]).unwrap() <= 1e-22);
    }

    #[test]
    fn weak_complement_survives_change_of_scale() {
        let mut rng = Generator::new(943);
        let mut x = Mat::from_vec(240, 7, rng.uniform_vec(-1.5, 1.5, 240 * 7));
        for i in 0..240 {
            x[(i, 1)] += 3.5;
            x[(i, 5)] += 2.;
            if i >= 180 {
                x[(i, 6)] *= 1e8;
            }
        }
        let y: Vec<_> = x.row_iter().map(|u| 3.4 * u[4] * (u[2] - u[3]).powi(2) / ((u[0] + u[1]) * u[5]) + 3e-8 * u[6] * u[0].powi(3)).collect();
        let fit = propose(&x.slice_rows(0, 180), &y[..180]).unwrap();
        assert!(fvu(&values(&fit, &x.slice_rows(180, 240)), &y[180..]).unwrap() <= 1e-22);
    }
}
