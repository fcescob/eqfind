//! Inverse angular regression with a moving pole. On the broad side of the
//! pole, consistent lifts satisfy P(x) - angle Q(x) = 0. Fit that relation
//! robustly, then approach the singular set in the original observations:
//! even an excellent approximation of Q need not predict the last turns.
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{axpy, dot, median, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_linalg::QrFactor;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

// Quartics in two variables or quadratics in three, including the unit.
const WIDTH: usize = 15;
const PILOT: usize = 176;
type Poly = [f64; WIDTH];

struct Basis {
    values: Vec<Poly>,
    factors: [[usize; 4]; WIDTH],
    unit: Poly,
    sizes: [usize; 5],
}

impl Basis {
    fn new(x: &Mat) -> Option<Self> {
        let d = x.cols();
        let mut factors = [[0; 4]; WIDTH];
        let mut unit = [1.; WIDTH];
        let mut values = vec![[1.; WIDTH]; x.rows()];
        for j in 1..=d {
            let scale = std(&x.col_iter(j - 1).collect::<Vec<_>>());
            if !(1e-12..1e12).contains(&scale) {
                return None;
            }
            unit[j] = scale;
            factors[j][0] = j;
            for (p, t) in values.iter_mut().zip(x.col_iter(j - 1)) {
                p[j] = t / scale;
            }
        }
        let mut sizes = [1, d + 1, 0, 0, 0];
        let mut k = d + 1;
        for n in 2..=if d == 2 { 4 } else { 2 } {
            for i in sizes[n - 2]..sizes[n - 1] {
                for j in factors[i][n - 2]..=d {
                    factors[k] = factors[i];
                    factors[k][n - 1] = j;
                    unit[k] = unit[i] * unit[j];
                    for p in &mut values {
                        p[k] = p[i] * p[j];
                    }
                    k += 1;
                }
            }
            sizes[n] = k;
        }
        Some(Self { values, factors, unit, sizes })
    }

    fn expr(&self, p: &Poly, divisor: f64) -> Expr {
        Expr::sum((0..WIDTH).filter(|&j| p[j] != 0.).map(|j| {
            let t = p[j] / self.unit[j] / divisor;
            let coefficient = if t == 1. { Expr::one() } else { Expr::float(t) };
            coefficient * Expr::product(self.factors[j].iter().filter(|&&a| a != 0).map(|a| Expr::sym(a - 1)))
        }))
    }
}

fn dominant(c: &[f64]) -> usize {
    (0..c.len()).max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs())).unwrap()
}

fn backsolve(qr: &QrFactor, rhs: &mut [f64], out: &mut [f64], homogeneous: bool) -> Option<()> {
    for (j, &idx) in qr.perm().iter().enumerate().rev() {
        let col = qr.r_col(j);
        let t = if homogeneous && j + 1 == qr.cols() { 1. } else { rhs[j] / col[j] };
        if !t.is_finite() {
            return None;
        }
        out[idx] = t;
        axpy(-t, &col[..j], &mut rhs[..j]);
    }
    Some(())
}

// Of the two families of preimages of sin(angle), take the nearest to t.
fn lift(angle: f64, t: f64) -> f64 {
    let a = angle + TAU * ((t - angle) / TAU).round();
    let b = PI - angle + TAU * ((t - PI + angle) / TAU).round();
    if (a - t).abs() < (b - t).abs() { a } else { b }
}

struct Wave {
    num: Poly,
    den: Poly,
    power: i32,
    phase: f64,
    center: f64,
    height: f64,
    gain: usize,
    inverse: bool,
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    basis: Basis,
    center: f64,
    height: f64,
    z: Vec<f64>,
}

impl Panel<'_> {
    fn chart(&self, angles: &[f64], degree: usize, crest: bool) -> Option<Wave> {
        let n = angles.len();
        let k = self.basis.sizes[degree];
        let mid = median(angles);
        let mut errors: Vec<_> = angles.iter().map(|t| (t - mid).abs()).collect();
        let scale = median(&errors);
        if !(scale > 1e-12) {
            return None;
        }
        let mut z: Vec<_> = angles.iter().map(|t| (t - mid) / scale).collect();
        let weights: Vec<_> = z.iter().map(|t| 1. / (1. + t * t).sqrt()).collect();
        let mut a = Mat::zeros(n, 2 * k);
        let mut co = [0.; 2 * WIDTH];
        let mut defect = 1.;
        for step in 0..13 {
            for (i, row) in a.as_mut_slice().chunks_exact_mut(2 * k).enumerate() {
                let gain = if step == 0 { weights[i].sqrt() } else { 1. / (1. + (errors[i] / (2. * defect)).powi(2)).sqrt() };
                let w = weights[i] * gain;
                for j in 0..k {
                    row[j] = self.basis.values[i][j] * w;
                    row[j + k] = -row[j] * z[i];
                }
            }
            let qr = QrFactor::pivoted(&a);
            let mut rhs = [0.; 2 * WIDTH];
            backsolve(&qr, &mut rhs, &mut co, true)?;
            for (i, err) in errors.iter_mut().enumerate() {
                let p = &self.basis.values[i][..k];
                let t = dot(p, &co[..k]) / dot(p, &co[k..2 * k]);
                if !crest && step > 0 && defect < 0.4 && t.abs() < 15. {
                    z[i] = (lift(angles[i], mid + t * scale) - mid) / scale;
                }
                *err = (t - z[i]).abs();
            }
            let prev = defect;
            defect = median(&errors);
            if defect < 1e-11 {
                break;
            }
            if !(defect < 2.) || (step >= 3 && defect > 0.3 && defect > prev * 0.95) {
                return None;
            }
        }
        if defect > 4e-4 {
            return None;
        }
        // Fix both gauges: one denominator coefficient is unity and the
        // same monomial is absent from P (its contribution is a phase).
        let anchor = dominant(&co[k..2 * k]);
        let gauge = co[k + anchor];
        let bias = co[anchor] / gauge;
        let mut num = [0.; WIDTH];
        let mut den = [0.; WIDTH];
        for j in 0..k {
            den[j] = co[k + j] / gauge;
            num[j] = (co[j] / gauge - bias * den[j]) * scale;
        }
        let mut power = 1;
        let mut phase = mid + scale * bias;
        if crest || degree == 4 {
            let width = self.basis.sizes[degree / 2];
            if self.sign(&den) < 0. {
                for c in &mut num {
                    *c = -*c;
                }
            }
            den = self.root(den, width)?;
            if crest {
                num = self.root(num, width)?;
                phase = FRAC_PI_2.copysign(self.z.iter().sum::<f64>());
            } else {
                power = 2;
            }
        }
        let mut wave = Wave { num, den, power, phase, center: 0., height: 1., gain: 0, inverse: false };
        wave.trim(2e-4);
        Some(wave)
    }

    fn sign(&self, poly: &Poly) -> f64 {
        self.basis.values.iter().take(PILOT).map(|p| dot(poly, p)).sum::<f64>().signum()
    }

    // Recover the missing orientation of an even fold by projecting signed
    // roots onto half-degree polynomials. Also keeps double poles factored.
    fn root(&self, poly: Poly, k: usize) -> Option<Poly> {
        let rows = &self.basis.values[..self.z.len().min(PILOT)];
        let obs: Vec<_> = rows.iter().map(|r| dot(&poly, r).abs().sqrt()).collect();
        let qr = QrFactor::new(&Mat::from_fn(rows.len(), k, |i, j| rows[i][j]));
        let mut error = 0.04 * dot(&obs, &obs);
        let mut y = vec![0.; rows.len()];
        let mut best = None;
        for start in 0..k {
            let mut p = [0.; WIDTH];
            p[start] = 1.;
            for _ in 0..7 {
                for ((t, r), z) in y.iter_mut().zip(rows).zip(&obs) {
                    *t = z.copysign(dot(&p, r));
                }
                qr.apply_qt(&mut y);
                backsolve(&qr, &mut y, &mut p, false)?;
            }
            let cost = rows.iter().zip(&obs).map(|(r, z)| (dot(&p, r).abs() - z).powi(2)).sum();
            if cost < error {
                best = Some(p);
                error = cost;
            }
        }
        best
    }

    // On the broad side of an observed gain g, y*g = b*g + a*g²
    // ± a P²/2 + O(P⁴/g²). The sign distinguishes reciprocal and direct
    // carriers. Allow the divisor to tilt and translate during refinement.
    fn gains(&self) -> Option<Expr> {
        let d = self.x.cols();
        let k = self.basis.sizes[2];
        let n = self.z.len().min(PILOT);
        let mut order: Vec<_> = (0..n).collect();
        let mut rhs = vec![0.; n / 3];
        let mut a = Mat::zeros(n / 3, k);
        for axis in 1..=d {
            let val = |i: usize| self.basis.values[i][axis];
            order.select_nth_unstable_by(n / 3, |&i, &j| val(j).abs().total_cmp(&val(i).abs()));
            for (j, &i) in order[..n / 3].iter().enumerate() {
                rhs[j] = val(i) * self.z[i];
                a.row_mut(j).copy_from_slice(&self.basis.values[i][..k]);
            }
            let qr = QrFactor::new(&a);
            qr.apply_qt(&mut rhs);
            if dot(&rhs[k..], &rhs[k..]) > 1e-4 * dot(&rhs, &rhs) {
                continue;
            }
            let mut c = [0.; WIDTH];
            backsolve(&qr, &mut rhs, &mut c, false)?;
            let square = (d + 1..k).find(|&j| self.basis.factors[j][..2] == [axis, axis])?;
            let height = c[square];
            let center = c[axis];
            for (j, u) in c[..k].iter_mut().enumerate() {
                *u = if self.basis.factors[j].contains(&axis) { 0. } else { *u * (2. / height) };
            }
            let Some(mut num) = self.root(c, d + 1) else { continue };
            num[axis] = 0.;
            let mut den = [0.; WIDTH];
            den[axis] = 1.;
            let wave = Wave { num, den, phase: FRAC_PI_2, power: 1, height, center, gain: axis, inverse: self.sign(&c) > 0. };
            if let Some(law) = wave.fit(self) {
                return Some(law);
            }
        }
        None
    }

    // A regular carrier may supply a better lift than the principal branch
    // when the pole modulates an otherwise coherent wave.
    fn orient(&self, theta: &mut [f64]) -> bool {
        let z = &self.z[..theta.len()];
        let mut best = 0.6 * dot(z, z);
        let mut choice = None;
        for j in 1..=self.x.cols() {
            let mut gram = [[0.; 5]; 30];
            for (r, &v) in self.basis.values.iter().zip(z) {
                let (u, t) = (0.32 * r[j]).sin_cos();
                let (mut s, mut c) = (u, t);
                for [ss, cc, sc, sy, cy] in &mut gram[1..] {
                    (s, c) = (s * t + c * u, c * t - s * u);
                    *ss += s * s;
                    *cc += c * c;
                    *sc += s * c;
                    *sy += s * v;
                    *cy += c * v;
                }
            }
            for (k, [ss, cc, sc, sy, cy]) in gram.iter().copied().enumerate().skip(1) {
                let w = (k + 1) as f64 * 0.32;
                let a = cc * sy - sc * cy;
                let b = ss * cy - sc * sy;
                let score = (a * sy + b * cy) / (ss * cc - sc * sc);
                if score > best {
                    best = score;
                    choice = Some((j, w, b.atan2(a)));
                }
            }
        }
        let Some((j, w, phi)) = choice else { return false };
        for (t, r) in theta.iter_mut().zip(&self.basis.values) {
            *t = lift(*t, w * r[j] + phi);
        }
        true
    }
}

impl Wave {
    fn trim(&mut self, tol: f64) {
        for p in [&mut self.num, &mut self.den] {
            let limit = p[dominant(p)].abs() * tol;
            for a in p {
                if a.abs() < limit {
                    *a = 0.;
                }
            }
        }
    }

    fn fit(mut self, data: &Panel) -> Option<Expr> {
        let anchor = dominant(&self.den);
        let mut order: Vec<_> = data.basis.values.iter().enumerate().map(|(i, p)| (i, dot(&self.den, p).abs())).collect();
        order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut terms = Vec::with_capacity(2 * WIDTH);
        let mut rhs = vec![0.; order.len()];
        for stage in [0.6, 0.82, 0.94, 0.99, 1.] {
            let n = (stage * order.len() as f64) as usize;
            terms.clear();
            for (j, &t) in self.num.iter().chain(&self.den).enumerate() {
                let tilt = self.gain != 0 && (WIDTH..=WIDTH + data.x.cols()).contains(&j);
                if j != WIDTH + anchor && (t != 0. || tilt) {
                    terms.push(j);
                }
            }
            let mut a = Mat::zeros(n, 3 + terms.len());
            let mut last = f64::INFINITY;
            for _ in 0..10 {
                let mut loss = 0.;
                for (j, &(i, _)) in order[..n].iter().enumerate() {
                    let p = &data.basis.values[i];
                    let q = dot(p, &self.den);
                    let inv = q.powi(-self.power);
                    let angle = dot(p, &self.num) * inv;
                    let (s, c) = (angle + self.phase).sin_cos();
                    let g = p[self.gain];
                    let (s, c) = if self.inverse { (g / s, -g * c / (s * s)) } else { (g * s, g * c) };
                    let slope = self.height * c;
                    let row = a.row_mut(j);
                    row[..3].copy_from_slice(&[1., s, slope]);
                    for (dst, &t) in row[3..].iter_mut().zip(&terms) {
                        *dst = if t < WIDTH { p[t] * slope * inv } else { -p[t - WIDTH] * slope * angle * self.power as f64 / q };
                    }
                    rhs[j] = data.z[i] - (self.center + self.height * s);
                    loss += rhs[j] * rhs[j];
                }
                if !loss.is_finite() {
                    return None;
                }
                if loss > last * 0.999 {
                    break;
                }
                last = loss;
                if loss < 1e-26 {
                    break;
                }
                let qr = QrFactor::new(&a);
                qr.apply_qt(&mut rhs[..n]);
                let mut step = [0.; 2 * WIDTH + 3];
                backsolve(&qr, &mut rhs[..n], &mut step, false)?;
                let damp = (0.25 / step[1].abs().max(step[0].abs()).max(step[2].abs())).min(1.);
                self.center += damp * step[0];
                self.height += damp * step[1];
                self.phase += damp * step[2];
                for (&v, &j) in step[3..].iter().zip(&terms) {
                    if j < WIDTH {
                        self.num[j] += damp * v;
                    } else {
                        self.den[j - WIDTH] += damp * v;
                    }
                }
            }
            if last > 1e-3 {
                return None;
            }
            self.trim(1e-10);
        }
        self.finish(data)
    }

    fn finish(&self, data: &Panel) -> Option<Expr> {
        let b = &data.basis;
        let j = dominant(&self.den);
        let scale = self.den[j] / b.unit[j];
        let phase = b.expr(&self.num, scale.powi(self.power)) / b.expr(&self.den, scale).powi(i64::from(self.power));
        let carrier = if (self.phase.abs() - FRAC_PI_2).abs() < 1e-13 {
            if self.phase > 0. { phase.cos() } else { -phase.cos() }
        } else if self.phase.abs() < 1e-13 {
            phase.sin()
        } else {
            (Expr::float(self.phase) + phase).sin()
        };
        let gain = if self.gain == 0 { Expr::one() } else { Expr::sym(self.gain - 1) };
        let h = Expr::float(data.height * self.height / b.unit[self.gain]) * gain;
        let center = data.center + data.height * self.center;
        let offset = if center.abs() < 1e-13 * data.height { Expr::zero() } else { Expr::float(center) };
        let law = offset + if self.inverse { h / carrier } else { h * carrier };
        let pred = predict(&law, &Columns::new(data.x))?;
        (fvu(&pred, data.y)? < 1e-20
            && pred.iter().zip(data.y).all(|(&x, &t)| x == t || x.signum() == t.signum() && (x - t).abs() <= 1e-9 * t.abs() + 1e-12 * data.height.min(1.)))
        .then_some(law)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=3).contains(&x.cols()) || !(112..=512).contains(&y.len()) || x.rows() != y.len() {
        return None;
    }
    let min = y.iter().copied().fold(f64::INFINITY, f64::min);
    let max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let center = 0.5 * (max + min);
    let height = 0.5 * (max - min);
    if !height.is_normal() || height < 1e-12 * center.abs() {
        return None;
    }
    let z: Vec<_> = y.iter().map(|t| (t - center) / height).collect();
    let mut theta: Vec<_> = z.iter().take(PILOT).map(|t| t.clamp(-1., 1.).asin()).collect();
    let data = Panel { x, y, basis: Basis::new(x)?, center, height, z };
    let t = median(&theta);
    let spread = median(&theta.iter().map(|v| (v - t).abs()).collect::<Vec<_>>());
    if t.abs() > 0.95 && spread < 0.36 {
        // Near a crest the inverse changes sign on opposite sides of a
        // pole. Squaring the distance to the crest removes this ambiguity.
        let angles: Vec<_> = theta.iter().map(|v| (v - FRAC_PI_2.copysign(t)).powi(2)).collect();
        if let Some(law) = data.chart(&angles, 2, true).and_then(|w| w.fit(&data)) {
            return Some(law);
        }
    }
    if let Some(law) = data.gains() {
        return Some(law);
    }
    if spread > 0.35 {
        let oriented = data.orient(&mut theta);
        if !oriented && spread > 0.65 {
            return None;
        }
    }
    (1..data.basis.sizes.len()).take_while(|&n| data.basis.sizes[n] != 0).find_map(|degree| data.chart(&theta, degree, false)?.fit(&data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn transports_a_double_pole_without_expanding_its_cancellations() {
        let draw = |seed, n, radius: f64| {
            let x = Mat::from_vec(n, 2, Generator::new(seed).uniform_vec(-radius, radius, 2 * n));
            let y = x
                .row_iter()
                .map(|r| {
                    let q = 1.07 + r[1] * (0.83 * r[0] - 0.57);
                    0.4 + 2.6 * (0.29 + 0.45 / q.powi(2)).sin()
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(8149, 320, 3.9);
        let law = propose(&x, &y).unwrap();
        let (u, t) = draw(12371, 176, 5.2);
        let pred = predict(&law, &Columns::new(&u)).unwrap();
        assert!(fvu(&pred, &t).unwrap() < 1e-16, "{law}");
        y[301] += 0.01;
        assert!(propose(&x, &y).is_none());
    }
}
