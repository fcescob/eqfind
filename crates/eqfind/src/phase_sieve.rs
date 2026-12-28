//! Sparse phase regression by congruence sieving. Amplitude and bias are
//! nuisance parameters: estimates from the distribution of readings are only
//! used to unwrap a short arc. Actual fitting is on the signed observations.

use eqfind_core::{Expr, Mat, check::fvu, values};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

mod determinant;
mod envelope;
mod higher;
mod lattice;
mod modulation;
use lattice::{Row, project};

// Bound cross-products of candidate coordinates. On wider tables retain
// the linear basis and use the measured carrier ranks instead.
const CROSS_LIMIT: usize = 5;
const SHORT_ARC: usize = 22;
const LONG_ARC: usize = 40;

#[derive(Clone, Copy, Default)]
struct Angles {
    theta: f64,
    other: f64,
    signed: bool,
}

impl Angles {
    fn count(self) -> usize {
        if self.other < 0. { 1 } else { 2 }
    }

    fn values(self) -> impl Iterator<Item = f64> {
        [self.theta, self.other].into_iter().take(self.count())
    }

    #[inline]
    fn distance(self, z: f64) -> f64 {
        if self.signed {
            let d = (z - self.theta).abs();
            d.min(1. - d)
        } else {
            (z.abs() - self.theta).abs().min((z.abs() - self.other).abs())
        }
    }
}

#[derive(Clone, Copy)]
enum Link {
    Identity,
    Log(f64),
    Inverse,
    Divide(usize),
    Multiply(usize),
}

impl Link {
    fn apply(self, row: &[f64], y: f64) -> f64 {
        match self {
            Self::Identity => y,
            Self::Log(sign) => (sign * y).ln(),
            Self::Inverse => y.recip(),
            Self::Divide(j) => y / row[j],
            Self::Multiply(j) => y * row[j],
        }
    }

    fn undo(self, e: Expr) -> Expr {
        match self {
            Self::Identity => e,
            Self::Log(sign) => number(sign) * e.exp(),
            Self::Inverse => Expr::int(1) / e,
            Self::Divide(j) => Expr::sym(j) * e,
            Self::Multiply(j) => e / Expr::sym(j),
        }
    }
}

// Parameters shared by the linearized phase and the original nonlinear fit.
const RATE: usize = 4;
const AMP: usize = 5;
const BIAS: usize = 6;
const DEPTH: usize = 7;
const DRIFT: usize = 8;
const DIM: usize = DRIFT + 4;
type Params = [f64; DIM];

#[derive(Clone, Copy)]
struct Atom {
    axes: [usize; 3],
    degree: usize,
    span: f64,
}

impl Atom {
    // Polynomial atoms are generated with axes in descending order.
    // Repeated factors have multiplicity: x^2 is two shared powers.
    fn common(self, b: Self, c: Self) -> usize {
        let mut j = 0;
        let mut k = 0;
        let mut total = 0;
        for &a in &self.axes[..self.degree] {
            while j < b.degree && b.axes[j] > a {
                j += 1
            }
            while k < c.degree && c.axes[k] > a {
                k += 1
            }
            if j < b.degree && k < c.degree && b.axes[j] == a && c.axes[k] == a {
                total += 1;
                j += 1;
                k += 1;
            }
        }
        total
    }

    const ONE: Self = Self { axes: [0; 3], degree: 0, span: 1. };

    fn times(self, j: usize, scale: f64) -> Self {
        let mut a = self;
        a.axes[a.degree] = j;
        a.degree += 1;
        a.span *= scale;
        a
    }

    fn value(self, row: &[f64]) -> f64 {
        self.axes[..self.degree].iter().map(|&j| row[j]).product()
    }

    fn expr(self) -> Expr {
        self.axes[..self.degree].iter().fold(Expr::int(1), |p, &j| p * Expr::sym(j))
    }

    // Prior on total winding, in turns. Higher-degree terms have a much
    // smaller effective support than their bounding box.
    fn extent(self) -> f64 {
        [1.5, 14., 210., 3200.][self.degree] / self.span
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Wave {
    Sin,
    Cos,
    Tan,
}

impl Wave {
    fn value(self, s: f64, c: f64) -> (f64, f64) {
        match self {
            Self::Sin => (s, c),
            Self::Cos => (c, -s),
            Self::Tan => (s / c, 1. / (c * c)),
        }
    }

    fn expr(self, t: Expr) -> Expr {
        match self {
            Self::Sin => t.sin(),
            Self::Cos => t.cos(),
            Self::Tan => t.tan(),
        }
    }
}

#[derive(Clone, Copy)]
struct Clock {
    axis: Atom,
    op: Wave,
    order: usize,
}

#[derive(Clone, Copy)]
struct Phase {
    basis: [Atom; 3],
    size: usize,
    // The last `order` features multiply successive powers of a shared
    // periodic clock. Its speed remains continuous during refinement.
    clock: Option<Clock>,
    power: i32,
}

impl Phase {
    fn jacobian(self, row: &[f64], p: &Params, g: &mut Params) -> f64 {
        g[0] = 1.;
        for (i, &atom) in self.basis[..self.size].iter().enumerate() {
            g[i + 1] = atom.value(row);
        }
        if let Some(clock) = self.clock {
            let v = clock.axis.value(row);
            let (s, c) = (p[RATE] * v).sin_cos();
            let (f, df) = clock.op.value(s, c);
            let mut power = 1.;
            for h in 1..=clock.order {
                let i = self.size - clock.order + h;
                g[RATE] += p[i] * g[i] * h as f64 * power * df * v;
                power *= f;
                g[i] *= power;
            }
        }
        let u = p[0] + p[1] * g[1] + p[2] * g[2] + p[3] * g[3];
        if self.power == 1 {
            return u;
        }
        let du = self.power as f64 * u.powi(self.power - 1);
        for t in &mut g[..=RATE] {
            *t *= du;
        }
        u.powi(self.power)
    }

    fn carrier(self, p: &Params) -> Expr {
        let mut phase = Expr::zero();
        // Factor shared axes before exponentiation. Rounding a difference
        // of two large products can otherwise cost several whole cycles.
        let mut basis = self.basis;
        let mut factor = Expr::int(1);
        if self.size > 1 {
            for &idx in &self.basis[0].axes[..self.basis[0].degree] {
                if basis[..self.size].iter().all(|a| a.axes[..a.degree].contains(&idx)) {
                    factor = factor * Expr::sym(idx);
                    for a in &mut basis[..self.size] {
                        if let Some(pos) = a.axes[..a.degree].iter().position(|&i| i == idx) {
                            a.degree -= 1;
                            a.axes[pos] = a.axes[a.degree];
                        }
                    }
                }
            }
        }
        for (j, &atom) in basis[..self.size].iter().enumerate() {
            if p[j + 1].abs() * self.basis[j].span < 1e-13 {
                continue;
            }
            let mut term = atom.expr();
            if let Some(clock) = self.clock
                && j + clock.order >= self.size
            {
                let power = j + clock.order + 1 - self.size;
                term = term * clock.op.expr(number(p[RATE]) * clock.axis.expr()).powi(power as i64);
            }
            phase = phase + number(p[j + 1]) * term;
        }
        factor * phase
    }

    fn expr(self, p: &Params, pole: bool) -> Expr {
        let mut phase = self.carrier(p);
        if pole {
            let shift = p[0] - PI * (p[0] / PI).round();
            return if shift.abs() < 1e-14 { phase.tan() } else { (phase + number(shift)).tan() };
        }
        if self.power > 1 {
            if p[0].abs() > 1e-14 {
                phase = phase + number(p[0]);
            }
            return phase.powi(self.power as i64).cos();
        }
        let shift = p[0] - TAU * (p[0] / TAU).round();
        let q = (shift / FRAC_PI_2).round();
        if (shift - q * FRAC_PI_2).abs() < 1e-12 {
            match q as i32 {
                0 => phase.cos(),
                1 => -phase.sin(),
                -1 => phase.sin(),
                _ => -phase.cos(),
            }
        } else {
            (phase + number(shift)).cos()
        }
    }
}

fn number(x: f64) -> Expr {
    if (x - x.round()).abs() <= 2e-15 * x.abs() && x.abs() < 1e9 { Expr::int(x.round() as i128) } else { Expr::float(x) }
}

struct Normal<const N: usize> {
    gram: [[f64; N]; N],
    rhs: [f64; N],
}

impl<const N: usize> Normal<N> {
    fn new() -> Self {
        Self { gram: [[0.; N]; N], rhs: [0.; N] }
    }

    fn add(&mut self, g: [f64; N], residual: f64, weight: f64) {
        self.add_prefix::<N>(g, residual, weight);
    }

    fn add_prefix<const M: usize>(&mut self, g: [f64; N], residual: f64, weight: f64) {
        for i in 0..M {
            let t = weight * g[i];
            self.rhs[i] += t * residual;
            for (v, &x) in self.gram[i][..=i].iter_mut().zip(&g) {
                *v += t * x;
            }
        }
    }

    fn update(mut self, p: &mut [f64; N]) -> Option<()> {
        // Inactive columns are identically zero. Reject a near dependent
        // active set rather than letting an undetermined frequency escape.
        for j in 0..N {
            let diag = self.gram[j][j];
            if diag == 0. {
                continue;
            }
            let mut pivot = diag;
            for k in 0..j {
                pivot -= self.gram[j][k].powi(2);
            }
            if !pivot.is_finite() || pivot <= 1e-13 * diag {
                return None;
            }
            let inv = pivot.sqrt().recip();
            self.gram[j][j] = inv;
            self.rhs[j] *= inv;
            for i in j + 1..N {
                let mut a = self.gram[i][j];
                for k in 0..j {
                    a -= self.gram[j][k] * self.gram[i][k];
                }
                self.gram[i][j] = a * inv;
                self.rhs[i] -= self.gram[i][j] * self.rhs[j];
            }
        }
        for j in (0..N).rev() {
            for i in j + 1..N {
                self.rhs[j] -= self.gram[i][j] * self.rhs[i];
            }
            self.rhs[j] *= self.gram[j][j];
            p[j] += self.rhs[j];
        }
        Some(())
    }
}

struct Readout<'a> {
    x: &'a Mat,
    y: &'a [f64],
    link: Link,
    t: &'a [f64],
    initial: Params,
    angles: Vec<Angles>,
    drift: &'a [Atom],
    gain: &'a [Atom],
}

impl Readout<'_> {
    fn limit(&self, profile: bool) -> f64 {
        if self.angles[0].signed {
            0.028
        } else if self.initial[DEPTH] > 0. {
            0.014
        } else if profile || !self.drift.is_empty() || !self.gain.is_empty() {
            0.006
        } else {
            0.0007
        }
    }

    fn fit(&self, phase: Phase, rows: &[Row], mut p: Params) -> Option<Expr> {
        let tangent = self.initial[DEPTH] > 0.;
        let pole = self.angles[0].signed;
        // For shallow tan(b cos u), gain and b are almost collinear.
        // Optimize the peak height instead; switch to circular residuals
        // when close to or across a pole.
        let bounded = tangent && p[DEPTH] < 1.2;
        if bounded {
            p[AMP] *= p[DEPTH].tan();
        }
        let start = DRIFT + self.drift.len();
        let fixed_envelope = self.drift.is_empty() && self.gain.is_empty();
        let mut scale = if (tangent && !bounded) || pole { 1. } else { p[AMP].abs() };
        for (j, a) in self.gain.iter().enumerate() {
            scale += p[start + j].abs() * a.span;
        }
        for full in [false, true] {
            if phase.power == 1 {
                let period = if pole { PI } else { TAU };
                p[0] -= period * (p[0] / period).round();
            }
            let n = if full { self.y.len() } else { rows.len().min(14) };
            let mut last = f64::INFINITY;
            for _ in 0..12 {
                let mut normal = Normal::new();
                let mut loss = 0.;
                let edge = if bounded { p[DEPTH].tan() } else { 1. };
                for j in 0..n {
                    let i = if full { j } else { rows[j].id };
                    let mut g = [0.; DIM];
                    let argument = phase.jacobian(self.x.row(i), &p, &mut g);
                    let mut y = self.t[i];
                    for (j, &a) in self.drift.iter().enumerate() {
                        let f = a.value(self.x.row(i));
                        g[DRIFT + j] = f;
                        y -= f * p[DRIFT + j];
                    }
                    let (res, slope) = if pole {
                        let t = y - p[BIAS];
                        let r = (t / p[AMP]).atan() - argument;
                        let den = p[AMP] * p[AMP] + t * t;
                        g[AMP] = t / den;
                        g[BIAS] = p[AMP] / den;
                        (r - PI * (r / PI).round(), 1.)
                    } else if bounded {
                        let (s, c) = argument.sin_cos();
                        let t = (p[DEPTH] * c).tan();
                        let gain = p[AMP] / edge;
                        g[AMP] = t / edge;
                        g[DEPTH] = gain * (c * (1. + t * t) - t * (1. + edge * edge) / edge);
                        (y - gain * t, -s * gain * (1. + t * t) * p[DEPTH])
                    } else if tangent {
                        let (s, c) = argument.sin_cos();
                        let r = (y / p[AMP]).atan() - p[DEPTH] * c;
                        g[AMP] = y / (p[AMP] * p[AMP] + y * y);
                        g[DEPTH] = c;
                        (r - PI * (r / PI).round(), -p[DEPTH] * s)
                    } else {
                        let (s, c) = argument.sin_cos();
                        g[AMP] = c;
                        g[BIAS] = 1.;
                        let mut amp = p[AMP];
                        for (j, a) in self.gain.iter().enumerate() {
                            let v = a.value(self.x.row(i));
                            amp += p[start + j] * v;
                            g[start + j] = c * v;
                        }
                        (y - p[BIAS] - amp * c, -amp * s)
                    };
                    let weight = if full { (g[0].abs().max(1.) + g[RATE].abs()).recip().powi(2) } else { 1. };
                    for v in &mut g[..=RATE] {
                        *v *= slope;
                    }
                    loss += weight * res * res;
                    // Without a polynomial envelope the trailing Jacobian
                    // columns are identically zero throughout the fit.
                    if fixed_envelope {
                        normal.add_prefix::<DRIFT>(g, res, weight);
                    } else {
                        normal.add(g, res, weight);
                    }
                }
                let loss = loss / (n as f64 * scale * scale);
                if !loss.is_finite() || loss > 0.8 || loss > 1.5 * last + 1e-20 {
                    return None;
                }
                let speed = p[RATE];
                let gain = p[phase.size];
                let linear = p[phase.size - 1];
                normal.update(&mut p)?;
                if !full
                    && let Some(clock) = phase.clock
                    && clock.op != Wave::Cos
                    && (clock.order == 1 || rows[..n].iter().all(|r| (speed * clock.axis.value(self.x.row(r.id))).abs() < 1.))
                {
                    // On a short arc, b*f(c*v) identifies b*c first and
                    // c² through the cubic correction. Take the linearized
                    // update in those coordinates to avoid losing the slope
                    // while the poorly determined speed moves substantially.
                    let change = (p[RATE] - speed) / speed;
                    if change.abs() > 1e-4 {
                        let scale = (1. + 2. * change).max(1. / 16.).sqrt();
                        if clock.order == 1 {
                            p[phase.size] = (p[phase.size] + gain * change) / scale;
                        } else {
                            // Preserve both coefficients of the local jet:
                            // the second harmonic identifies gain * speed².
                            p[phase.size - 1] = (p[phase.size - 1] + linear * change) / scale;
                            p[phase.size] = (p[phase.size] + 2. * gain * change) / (scale * scale);
                        }
                        p[RATE] = speed * scale;
                    }
                }
                last = loss;
                // A tiny weighted residual can still move a clock by
                // several ulps, enough to resolve a near-pole sample.
                if loss < 1e-25 && (!full || p[RATE] == speed) {
                    break;
                }
            }
            if last > 1e-16 {
                return None;
            }
        }
        if bounded {
            p[AMP] /= p[DEPTH].tan();
        }
        let mut wave = phase.expr(&p, pole);
        if tangent {
            wave = (number(p[DEPTH]) * wave).tan();
        }
        let floor = 1e-14 * if self.gain.is_empty() { p[AMP].abs() } else { scale };
        let polynomial = |dc: f64, start: usize, terms: &[Atom]| {
            let mut poly = if dc.abs() < floor { Expr::zero() } else { number(dc) };
            for (j, a) in terms.iter().enumerate() {
                if p[start + j].abs() * a.span >= floor {
                    poly = poly + number(p[start + j]) * a.expr();
                }
            }
            poly
        };
        let expr = polynomial(p[AMP], start, self.gain) * wave + polynomial(p[BIAS], DRIFT, self.drift);
        let mut expr = self.link.undo(expr);
        let mut pred = values(&expr, self.x);
        let mut loss = fvu(&pred, self.y)?;
        if phase.power > 1
            && !tangent
            && !pole
            && fixed_envelope
            && loss > 1e-25
            && let Some((e, err)) = self.balance(phase, p, loss)
        {
            expr = e;
            pred = values(&expr, self.x);
            loss = err;
        }
        if loss > 1e-13 {
            return None;
        }
        pred.iter()
            .zip(self.y)
            .enumerate()
            .all(|(i, (&x, &y))| {
                if !x.is_finite() || (y != 0. && (x == 0. || x.signum() != y.signum())) {
                    return false;
                }
                if (x - y).abs() <= 1e-8 * y.abs() + 1e-10 {
                    return true;
                }
                if phase.power == 1 && phase.clock.is_none() {
                    return false;
                }
                // Estimate forward error in transformed coordinates for chirps
                // and near-pole arguments that wind billions of times.
                let row = self.x.row(i);
                let mut g = [0.; DIM];
                phase.jacobian(row, &p, &mut g);
                let condition: f64 = g[..=RATE].iter().zip(&p).map(|(a, b)| (a * b).abs()).sum();
                let tolerance = (8. * f64::EPSILON * condition).min(1e-4) * p[AMP].abs();
                tolerance.is_finite() && (self.link.apply(row, x) - self.t[i]).abs() <= tolerance
            })
            .then_some(expr)
    }

    // A powered coordinate has a free choice of units. Move a leading
    // coefficient outside the power and fit in the resulting dimensionless
    // chart. A one-ulp change can move a high-winding tail measurably, even
    // after the normal equations have converged.
    fn balance(&self, phase: Phase, mut p: Params, loss: f64) -> Option<(Expr, f64)> {
        let j = (1..=phase.size).max_by(|&i, &j| p[i].abs().total_cmp(&p[j].abs()))?;
        let scale = p[j];
        p[DEPTH] = scale.abs().powi(phase.power);
        if !p[DEPTH].is_normal() {
            return None;
        }
        for v in &mut p[..=phase.size] {
            *v /= scale;
        }
        let columns = eqfind_core::Columns::new(self.x);
        let evaluate = |q: &Params| {
            let mut u = phase.carrier(q);
            if q[0] != 0. {
                u = Expr::raw(eqfind_core::Node::Add(Box::new([u, number(q[0])])));
            }
            let wave = (number(q[DEPTH]) * u.powi(phase.power.into())).cos();
            let mut z = number(q[AMP]) * wave;
            if q[BIAS].abs() > 1e-14 * q[AMP].abs() {
                z = z + number(q[BIAS]);
            }
            let e = self.link.undo(z);
            let err = fvu(&columns.eval(&e), self.y).unwrap_or(f64::INFINITY);
            (e, err)
        };
        let (mut best, mut err) = evaluate(&p);
        for _ in 0..3 {
            let before = err;
            for i in [DEPTH, RATE].into_iter().chain((0..=phase.size).rev()) {
                if i == j || p[i] == 0. {
                    continue;
                }
                let mut selected = p[i];
                let (mut lo, mut hi) = (selected, selected);
                for _ in 0..4 {
                    lo = lo.next_down();
                    hi = hi.next_up();
                    for v in [lo, hi] {
                        p[i] = v;
                        let (e, cost) = evaluate(&p);
                        if cost < err {
                            best = e;
                            err = cost;
                            selected = v;
                        }
                    }
                }
                p[i] = selected;
            }
            if err == before || err < 1e-27 {
                break;
            }
        }
        (err < loss).then_some((best, err))
    }

    fn polynomial<const K: usize>(&self, basis: [Atom; 3], buf: &mut [Row]) -> Option<Expr> {
        let pole = self.angles[0].signed;
        let period = if pole { PI } else { TAU };
        let coupled = K == 3 && basis.iter().map(|a| a.degree).sum::<usize>() > 4;
        let sparse = self.x.cols() == 1;
        let extents = basis.map(|a| {
            a.extent()
                * if sparse {
                    3.
                } else if pole {
                    1.6
                } else {
                    1.
                }
        });
        let mut attempt = |extents: [f64; 3]| {
            for (i, r) in buf.iter_mut().enumerate() {
                let i = if self.gain.is_empty() { i } else { r.id };
                let mut v = [0.; 3];
                for j in 0..K {
                    v[j] = basis[j].value(self.x.row(i)) * extents[j];
                }
                *r = Row::new(i, v);
            }
            let (shift, b) = project::<K>(buf, &self.angles, if sparse { 0.03 } else { self.limit(false) }, sparse)?;
            let mut p = self.initial;
            p[0] = period * shift;
            for j in 0..K {
                p[j + 1] = period * b[j] * extents[j];
            }
            self.fit(Phase { basis, size: K, clock: None, power: 1 }, buf, p)
        };
        // Avoid spending the whole winding budget on high orders
        // when they have only a small effect in the shared chart.
        if coupled && let Some(e) = attempt(std::array::from_fn(|j| extents[j] * 0.25_f64.powi((basis[j].degree - 1) as i32))) {
            return Some(e);
        }
        attempt(extents)
    }

    fn algebraic(&self, atoms: &[Atom], buf: &mut [Row]) -> Option<Expr> {
        // The inverse wave loses all phase information where the two
        // sheets meet. Exclude that neighborhood from the winding pilot,
        // not from the fit or its signed verification.
        let buf = if self.gain.is_empty() {
            buf
        } else {
            let mut count = 0;
            let slopes = &self.initial[DRIFT + self.drift.len()..];
            let reach = self.initial[AMP].abs() + self.gain.iter().zip(slopes).map(|(a, b)| a.span * b.abs()).sum::<f64>();
            for (i, row) in self.x.row_iter().enumerate() {
                let g = self.initial[AMP] + self.gain.iter().zip(slopes).map(|(a, b)| a.value(row) * b).sum::<f64>();
                if g.abs() > 0.06 * reach {
                    buf[count].id = i;
                    count += 1;
                }
            }
            if count < 16 {
                return None;
            }
            &mut buf[..count]
        };
        for (j, &a) in atoms.iter().enumerate() {
            if let Some(e) = self.polynomial::<1>([a, Atom::ONE, Atom::ONE], buf) {
                return Some(e);
            }
            for (k, &b) in atoms[..j].iter().enumerate() {
                // Charge a common scale once, not once per term.
                let pair = a.degree + b.degree;
                let shared = if self.x.cols() <= 4 { a.common(b, b) } else { 0 };
                if pair <= 5 + shared
                    && let Some(e) = self.polynomial::<2>([a, b, Atom::ONE], buf)
                {
                    return Some(e);
                }
                for &c in &atoms[..k] {
                    let cost = pair + c.degree;
                    if cost > 4 + 2 * shared {
                        break;
                    }
                    if cost > 4 + 2 * a.common(b, c) {
                        continue;
                    }
                    if let Some(e) = self.polynomial::<3>([a, b, c], buf) {
                        return Some(e);
                    }
                }
            }
        }
        None
    }

    fn continue_strip(&self, phase: Phase, p: Params) -> Option<Expr> {
        let mut strip = [Row::default(); 14];
        let mut n = 0;
        let radius = 1.8_f64.powi(phase.power);
        for id in 0..self.y.len() {
            let theta = phase.jacobian(self.x.row(id), &p, &mut [0.; DIM]);
            if theta.abs() < radius {
                strip[n].id = id;
                n += 1;
                if n == strip.len() {
                    break;
                }
            }
        }
        if n < 9 {
            return None;
        }
        self.fit(phase, &strip[..n], p)
    }

    // At a curved crest, regress a candidate coordinate on a clock and its
    // rate derivative. After projecting these out, that coordinate must be
    // proportional to the projected signed root. Six readings leave just
    // 32 sign choices irrespective of the number of cycles in the tails.
    fn curved_crest(&self, edge: &[Row], axes: &[Atom], sign: f64) -> Option<Expr> {
        if axes.len() > CROSS_LIMIT {
            return None;
        }
        type V = [f64; 6];
        let dot = |x: V, y: V| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let mean = |x: V| x.iter().sum::<f64>() / 6.;
        let center = |x: V| {
            let a = mean(x);
            x.map(|v| v - a)
        };
        let coord = |a: Atom| -> V { std::array::from_fn(|i| a.value(self.x.row(edge[i + 1].id))) };
        let roots: [V; 5] = std::array::from_fn(|k| std::array::from_fn(|i| (TAU * edge[i + 1].cost).powf(1. / (k + 2) as f64)));
        for &axis in axes {
            let v = coord(axis).map(|x| x / axis.span);
            for tick in 1..=512 {
                let speed = tick as f64 / 8.;
                let rot = v.map(|t| (speed * t).sin_cos());
                for op in [Wave::Sin, Wave::Cos, Wave::Tan] {
                    let f = rot.map(|(s, c)| op.value(s, c).0);
                    let df = std::array::from_fn(|i| op.value(rot[i].0, rot[i].1).1 * v[i]);
                    let u = center(f);
                    let uu = dot(u, u);
                    if uu < 1e-10 {
                        continue;
                    }
                    let a = dot(u, df) / uu;
                    let h = mean(df);
                    let q = std::array::from_fn(|i| df[i] - h - a * u[i]);
                    let qq = dot(q, q);
                    if qq < 1e-10 {
                        continue;
                    }
                    let project = |x: V| -> (f64, f64, V) {
                        let r = dot(x, u) / uu;
                        let s = dot(x, q) / qq;
                        (r - a * s, s, std::array::from_fn(|i| x[i] - r * u[i] - s * q[i]))
                    };
                    for &w in axes {
                        let x = coord(w);
                        let z = center(x);
                        if dot(z, u).powi(2) < 0.7 * dot(z, z) * uu {
                            continue;
                        }
                        let (r, s, dx) = project(z);
                        let xx = dot(dx, dx);
                        if xx < 1e-12 * w.span * w.span {
                            continue;
                        }
                        for (j, root) in roots.iter().enumerate() {
                            for mask in 0..32 {
                                let y = std::array::from_fn(|i| if mask & (1 << i) == 0 { root[i] } else { -root[i] });
                                let (t, l, dy) = project(center(y));
                                let xy = dot(dx, dy);
                                let yy = dot(dy, dy);
                                if yy < 1e-12 || xy * xy < 0.997 * xx * yy {
                                    continue;
                                }
                                let scale = xy / yy;
                                let b = r - scale * t;
                                let delta = (s - scale * l) / b;
                                if !delta.is_finite() || delta.abs() > 0.18 {
                                    continue;
                                }
                                let mut p = self.initial;
                                p[AMP] *= sign;
                                p[0] = mean(y) - (mean(x) - b * (mean(f) + delta * h)) / scale;
                                p[1] = scale.recip();
                                p[2] = -b / scale;
                                p[RATE] = (speed + delta) / axis.span;
                                let clock = Clock { axis, op, order: 1 };
                                let phase = Phase { basis: [w, Atom::ONE, Atom::ONE], size: 2, clock: Some(clock), power: j as i32 + 2 };
                                if let Some(law) = self.continue_strip(phase, p) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    // At a stationary point of order q the gap from the edge of a harmonic
    // falls as |u|^(2q). Locally the winding number is zero: signed roots
    // are affine measurements, with contamination from other crests. Score
    // small simplices by consensus and then continue on the entire strip.
    fn roots(&self, atoms: &[Atom], buf: &mut [Row]) -> Option<Expr> {
        const M: usize = 32;
        let d = atoms.iter().take_while(|a| a.degree == 1).count();
        for sign in [1., -1.] {
            for (i, r) in buf.iter_mut().enumerate() {
                let theta = self.angles[i].theta;
                let cost = if sign > 0. { theta } else { 0.5 - theta };
                *r = Row { id: i, cost, v: [0.; 3] };
            }
            buf.select_nth_unstable_by(M, |a, b| a.cost.total_cmp(&b.cost));
            let edge = &mut buf[..M];
            edge.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
            // A steep ridge may occupy only a narrow strip. Distant crests
            // then contaminate the global order statistics. Look for a
            // concentration of extremal readings in an input coordinate.
            if d <= CROSS_LIMIT && (1e-10..0.006).contains(&edge[8].cost) {
                let mut strip = [Row::default(); 9];
                let mut best = 0.075;
                for &w in &atoms[..d] {
                    let mut order: [Row; M] = std::array::from_fn(|i| edge[i]);
                    for r in &mut order {
                        r.v[0] = w.value(self.x.row(r.id)) / w.span;
                    }
                    order.sort_unstable_by(|a, b| a.v[0].total_cmp(&b.v[0]));
                    for window in order.windows(strip.len()) {
                        let width = window[strip.len() - 1].v[0] - window[0].v[0];
                        if width > 1e-8 && width < best {
                            best = width;
                            strip.copy_from_slice(window);
                        }
                    }
                }
                if best < 0.075 {
                    strip.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
                    if let Some(law) = self.curved_crest(&strip, &atoms[..d], sign) {
                        return Some(law);
                    }
                }
            }
            if edge[3].cost > 0.0015 || edge[1].cost > 0.00015 || edge[8].cost < 1e-10 {
                continue;
            }
            for power in 2..=6 {
                let root: [f64; M] = std::array::from_fn(|i| (TAU * edge[i].cost).powf(1. / power as f64));
                for (u, &a) in atoms.iter().enumerate() {
                    if a.degree > 2 {
                        break;
                    }
                    for &b in &atoms[..u] {
                        let xy: [[f64; 2]; M] = std::array::from_fn(|j| {
                            let row = self.x.row(edge[j].id);
                            [a.value(row), b.value(row)]
                        });
                        let mut best = 5.2;
                        let mut seed = None;
                        for k in 3..14 {
                            for j in 2..k {
                                for i in 1..j {
                                    if root[i] < 1e-5 {
                                        continue;
                                    }
                                    let [x, y] = xy[i];
                                    let (dx, dy) = (xy[j][0] - x, xy[j][1] - y);
                                    let (ex, ey) = (xy[k][0] - x, xy[k][1] - y);
                                    let det = dx * ey - dy * ex;
                                    if det.abs() < 1e-9 * a.span * b.span {
                                        continue;
                                    }
                                    for v in [root[j], -root[j]] {
                                        for w in [root[k], -root[k]] {
                                            let r = ((v - root[i]) * ey - (w - root[i]) * dy) / det;
                                            let s = ((w - root[i]) * dx - (v - root[i]) * ex) / det;
                                            let h = root[i] - r * x - s * y;
                                            if r.abs() * a.span + s.abs() * b.span < 1. {
                                                continue;
                                            }
                                            let mut score = 0.;
                                            for (p, &z) in xy.iter().zip(&root) {
                                                let d = (r * p[0] + s * p[1] + h).abs() - z;
                                                score += (1. + (d * 2500.).powi(2)).recip();
                                            }
                                            if score > best {
                                                best = score;
                                                seed = Some([h, r, s]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let Some([h, r, s]) = seed else { continue };
                        let mut p = self.initial;
                        p[AMP] *= sign;
                        p[..3].copy_from_slice(&[h, r, s]);
                        let phase = Phase { basis: [a, b, Atom::ONE], size: 2, clock: None, power };
                        if let Some(law) = self.continue_strip(phase, p) {
                            return Some(law);
                        }
                    }
                }
            }
            if let Some(law) = self.curved_crest(edge, &atoms[..d], sign) {
                return Some(law);
            }
        }
        None
    }

    fn sweep<const K: usize, const N: usize>(&self, basis: [Atom; 3], clock: Clock, buf: &mut [Row]) -> Option<Expr> {
        let mut ext = basis.map(Atom::extent);
        let m = K - 2;
        let local = basis[m].degree == 0;
        // A short strip resolves high gains without crossing a pole. Its
        // rate is poorly conditioned for slow clocks; those need a longer
        // baseline to separate the slope from the cubic correction.
        let short = N == SHORT_ARC;
        let folded = self.initial[DEPTH] > FRAC_PI_2;
        if short {
            ext[m] *= 2.;
        } else if folded {
            ext[m] *= 1.7;
        }
        let step = match clock.op {
            _ if short => 0.25,
            Wave::Tan if folded => 0.12,
            Wave::Tan => 0.32,
            _ => 0.56,
        };
        let phase = Phase { basis, size: m + 1, clock: Some(clock), power: 1 };
        // All powers of one axis have the same ordering by magnitude.
        // The local strips in `buf` are shared by all of their profiles.
        let scale = if local { clock.axis.value(self.x.row(buf[N].id)).abs() } else { clock.axis.span };
        if scale < 1e-10 * clock.axis.span {
            return None;
        }
        let count = if local { N } else { buf.len() };
        for (i, r) in buf[..count].iter_mut().enumerate() {
            let id = if local { r.id } else { i };
            let row = self.x.row(id);
            let mut v = [0.; 3];
            if m > 0 {
                v[0] = ext[0] * basis[0].value(row);
            }
            v[m] = ext[m] * basis[m].value(row);
            v[m + 1] = clock.axis.value(row) / scale;
            *r = Row::new(id, v);
        }
        if !local {
            buf.select_nth_unstable_by(N, |a, b| a.cost.total_cmp(&b.cost));
        }
        let mut rays = [Row::default(); N];
        let mut rotations = [[0.; 4]; N];
        for (r, rot) in buf.iter().zip(&mut rotations) {
            let (ds, dc) = (step * r.v[m + 1]).sin_cos();
            *rot = [0., 1., ds, dc];
        }
        let bins = (if short {
            4.
        } else if local {
            12.
        } else {
            64.
        } / step) as usize;
        for k in 1..=bins {
            for ((r, rot), out) in buf.iter().zip(&mut rotations).zip(&mut rays) {
                let [s, c, ds, dc] = *rot;
                let (s, c) = (s * dc + c * ds, c * dc - s * ds);
                rot[0] = s;
                rot[1] = c;
                let (f, df) = clock.op.value(s, c);
                let mut v = r.v;
                v[m + 1] *= r.v[m] * df * step * 0.6;
                v[m] *= f;
                *out = Row::new(r.id, v);
            }
            let Some((shift, b)) = project::<K>(&mut rays, &self.angles, self.limit(true), false) else { continue };
            // Profiling adds the local derivative as another linear column.
            // Its coefficient divided by the carrier gain is the rate offset.
            let delta = b[m + 1] * 0.6 / b[m];
            if delta.abs() > 0.85 || !delta.is_finite() {
                continue;
            }
            let mut p = self.initial;
            p[0] = TAU * shift;
            p[RATE] = (k as f64 + delta) * step / scale;
            for j in 0..=m {
                p[j + 1] = TAU * b[j] * ext[j];
            }
            if let Some(e) = self.fit(phase, &rays, p) {
                return Some(e);
            }
        }
        None
    }

    // Estimate a quadratic jet on short sections around a clock's zeros.
    // Both tan(t) and sin(2t)/2 equal t + O(t³) at every multiple of pi.
    // Their local regressions therefore share a single winding search.
    fn stationary(&self, axes: &[Atom], buf: &mut [Row]) -> Option<Expr> {
        if axes.len() > CROSS_LIMIT {
            return None;
        }
        let step = 1. / 16.;
        // The linear and quadratic jets scale by two and four under
        // frequency doubling. Bound the amplitudes in the faster chart.
        const LINEAR: f64 = 3.;
        const QUADRATIC: f64 = 48.;
        let mut orbit = vec![0.; self.y.len()];
        for &axis in axes {
            for (i, rot) in orbit.iter_mut().enumerate() {
                *rot = step * axis.value(self.x.row(i)) / (PI * axis.span);
            }
            for k in 1..=(64. / step) as usize {
                let mut n = 0;
                for (i, &v) in orbit.iter().enumerate() {
                    let turns = k as f64 * v;
                    let d = turns - turns.round();
                    buf[n].id = i;
                    buf[n].v[1] = LINEAR * PI * d;
                    n += usize::from(d.abs() < 1. / 24.);
                }
                if n < 16 {
                    continue;
                }
                for &w in axes {
                    let scale = w.extent();
                    for r in &mut buf[..n] {
                        let t = r.v[1];
                        r.v[0] = scale * w.value(self.x.row(r.id));
                        r.v[2] = (QUADRATIC / LINEAR.powi(2)) * t * t;
                        r.cost = r.v[0].powi(2) + 24. * (r.v[2].powi(2) + t * t);
                    }
                    let Some((shift, b)) = project::<3>(&mut buf[..n], &self.angles, 0.014, false) else { continue };
                    for (op, frequency) in [(Wave::Tan, 1.), (Wave::Sin, 2.)] {
                        let mut p = self.initial;
                        p[0] = TAU * shift;
                        p[1] = TAU * b[0] * scale;
                        p[2] = TAU * b[1] * LINEAR / frequency;
                        p[3] = TAU * b[2] * QUADRATIC / (frequency * frequency);
                        p[RATE] = k as f64 * step * frequency / axis.span;
                        let clock = Clock { op, axis, order: 2 };
                        let phase = Phase { basis: [w, Atom::ONE, Atom::ONE], size: 3, clock: Some(clock), power: 1 };
                        if let Some(e) = self.fit(phase, &buf[..n], p) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }

    // At small modulator magnitude the hidden clock contributes little.
    // Estimate its carrier on this strip without knowing the clock's axis,
    // speed or waveform. Two anchors eliminate the arbitrary phase offset.
    fn carriers(&self, axes: &[Atom], buf: &mut [Row]) -> Vec<(f64, Atom, Atom)> {
        let mut pairs = Vec::with_capacity(axes.len() * axes.len());
        for &u in axes {
            for (i, r) in buf.iter_mut().enumerate() {
                let width = 0.012 + 3. * u.value(self.x.row(i)).abs() / u.span;
                *r = Row { id: i, cost: width, v: [0.; 3] };
            }
            buf.select_nth_unstable_by(14, |a, b| a.cost.total_cmp(&b.cost));
            let near = &mut buf[..14];
            near.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
            for &w in axes {
                let origin = w.value(self.x.row(near[0].id));
                let mut k = 1;
                let mut baseline = 0.;
                for j in 0..near.len() {
                    let v = (w.value(self.x.row(near[j].id)) - origin) / w.span;
                    near[j].v[0] = v;
                    if j < 4 && v.abs() > near[k].v[0].abs() {
                        k = j;
                    }
                    let width = near[j].cost;
                    baseline += 4. * width * (0.25 / width).atan();
                }
                let mut score = 0.;
                let span = near[k].v[0];
                if span.abs() > 1e-8 {
                    for shift in self.angles[near[0].id].values() {
                        let offsets = self.angles[near[k].id].values().flat_map(|t| [t - shift, -t - shift]);
                        for h in offsets {
                            let mut turn = (-14. * span.abs() - h).ceil();
                            while turn + h <= 14. * span.abs() {
                                let rate = (turn + h) / span;
                                let mut value = -baseline;
                                for r in near.iter() {
                                    let z = shift + rate * r.v[0];
                                    let d = self.angles[r.id].distance(z - z.round()) / r.cost;
                                    value += (1. + d * d).recip();
                                }
                                if value > score {
                                    score = value;
                                }
                                turn += 1.;
                            }
                        }
                    }
                }
                pairs.push((score, w, u));
            }
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let budget = if self.initial[DEPTH] > 0. { 27 } else { 12 };
        pairs.truncate((budget / axes.len()).max(3));
        pairs
    }

    fn profiles(&self, axes: &[Atom], buf: &mut [Row]) -> Option<Expr> {
        let ops = if self.initial[DEPTH] > 0. { [Wave::Tan, Wave::Sin, Wave::Cos] } else { [Wave::Sin, Wave::Cos, Wave::Tan] };
        // For highly folded targets the unconditioned clock scan produces
        // too many aliases: first require evidence from a modulating axis.
        let local = if axes.len() <= CROSS_LIMIT && self.initial[DEPTH] <= FRAC_PI_2 { axes } else { &[] };
        for &base in local {
            for (i, r) in buf.iter_mut().enumerate() {
                r.id = i;
                r.cost = base.value(self.x.row(i)).abs();
            }
            buf.select_nth_unstable_by_key(LONG_ARC, |r| r.cost.to_bits());
            buf[..LONG_ARC].select_nth_unstable_by_key(SHORT_ARC, |r| r.cost.to_bits());
            let mut axis = Atom::ONE;
            for _ in 1..=3 {
                axis = axis.times(base.axes[0], base.span);
                for op in ops {
                    let clock = Clock { axis, op, order: 1 };
                    if let Some(e) = self.sweep::<2, LONG_ARC>([Atom::ONE; 3], clock, buf) {
                        return Some(e);
                    }
                    for &w in axes {
                        let basis = [w, Atom::ONE, Atom::ONE];
                        if let Some(e) = self.sweep::<3, SHORT_ARC>(basis, clock, buf).or_else(|| self.sweep::<3, LONG_ARC>(basis, clock, buf)) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        let pairs = self.carriers(axes, buf);
        for op in ops {
            for &axis in axes {
                let clock = Clock { axis, op, order: 1 };
                if axes.len() <= CROSS_LIMIT {
                    for &u in axes {
                        if let Some(e) = self.sweep::<2, LONG_ARC>([u, Atom::ONE, Atom::ONE], clock, buf) {
                            return Some(e);
                        }
                    }
                }
                for &(_, w, u) in &pairs {
                    if let Some(e) = self.sweep::<3, LONG_ARC>([w, u, Atom::ONE], clock, buf) {
                        return Some(e);
                    }
                }
            }
        }
        None
    }
}

fn angles(t: &[f64], p: Params) -> Vec<Angles> {
    t.iter()
        .map(|&y| {
            let arc = |z: f64| z.clamp(-1., 1.).acos() / TAU;
            if p[DEPTH] == 0. {
                Angles { theta: arc((y - p[BIAS]) / p[AMP]), other: -1., signed: false }
            } else {
                let h = (y / p[AMP]).atan();
                let z = (h - PI.copysign(h)) / p[DEPTH];
                Angles { theta: arc(h / p[DEPTH]), other: if z.abs() <= 1. { arc(z) } else { -1. }, signed: false }
            }
        })
        .collect()
}

// A tangent is oriented modulo pi. Under a uniform phase the Cayley
// transform of a centered Cauchy response has zero first circular moment.
// Invert that moment to correct the empirical median and scale jointly.
fn cayley(t: &[f64], sorted: &mut [f64]) -> Option<Params> {
    let n = t.len();
    sorted.copy_from_slice(t);
    sorted.sort_unstable_by(f64::total_cmp);
    let mut loc = sorted[n / 2];
    let mut scale = (sorted[3 * n / 4] - sorted[n / 4]) * 0.5;
    if !scale.is_normal() || sorted[n - 1] - sorted[0] < 15. * scale {
        return None;
    }
    let mut real = 0.;
    let mut imag = 0.;
    for &v in t {
        let z = (v - loc) / scale;
        let q = 2. / (1. + z * z);
        real += q - 1.;
        imag += z * q;
    }
    real /= n as f64;
    imag /= n as f64;
    let d = (1. + real).powi(2) + imag * imag;
    loc += 2. * scale * imag / d;
    scale *= (1. - real * real - imag * imag) / d;
    if !loc.is_finite() || !scale.is_normal() || scale <= 0. {
        return None;
    }
    let tol = 1.2 / (n as f64).sqrt();
    for i in (0..n).step_by(4) {
        let mass = ((sorted[i] - loc) / scale).atan() / PI + 0.5;
        if (mass - (i as f64 + 0.5) / n as f64).abs() > tol {
            return None;
        }
    }
    let mut p = [0.; DIM];
    p[AMP] = scale;
    p[BIAS] = loc;
    Some(p)
}

fn arc_params(t: &[f64]) -> Option<Params> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &y in t {
        lo = lo.min(y);
        hi = hi.max(y);
    }
    let mut p = [0.; DIM];
    p[AMP] = (hi - lo) * 0.5;
    p[BIAS] = lo.midpoint(hi);
    if !p[AMP].is_normal() {
        return None;
    }
    let mut energy = 0.;
    let mut mean = 0.;
    for &y in t {
        let z = (y - p[BIAS]) / p[AMP];
        mean += z;
        energy += z * z;
    }
    let n = t.len() as f64;
    let tol = n.sqrt();
    if mean.abs() > 4. * tol || (energy - 0.5 * n).abs() > 1.6 * tol {
        // A stationary phase overpopulates one endpoint even on noiseless
        // rows. Require direct evidence of this cusp before relaxing the
        // uniform-phase moment test.
        let edge = if mean > 0. { hi } else { lo };
        let mass = t.iter().filter(|&&v| (v - edge).abs() < 2e-5 * p[AMP]).take(8).count();
        if mass < 8 || mean.abs() > 0.4 * n || (energy - 0.5 * n).abs() > 0.13 * n {
            return None;
        }
    }
    Some(p)
}

fn tangent_params(y: &[f64]) -> Option<Params> {
    let mut z: Vec<_> = y.iter().map(|t| t.abs()).collect();
    z.sort_unstable_by(f64::total_cmp);
    let n = z.len();
    let mid = z[n / 2];
    let peak = z[n - 1];
    if !mid.is_normal() || mid > 0.69 * peak {
        return None;
    }
    // An interior caustic at the image of ±1 distinguishes a folded
    // tangent from a simple heavy-tailed response.
    let folded = peak > 12. * mid;
    let edge = if folded {
        let h = n / 20;
        let gap = |i: usize| (z[i + h] / mid).atan() - (z[i] / mid).atan();
        let j = (0..n - h).min_by(|&a, &b| gap(a).total_cmp(&gap(b)))?;
        if j == 0 || gap(j) > 0.025 {
            return None;
        }
        z[j]
    } else {
        if !y.iter().any(|&v| v < -0.99 * peak) || !y.iter().any(|&v| v > 0.99 * peak) {
            return None;
        }
        peak
    };
    let depth = |g: f64| {
        let a = (edge / g).atan();
        if folded { PI - a } else { a }
    };
    let quantile = |z: f64, g: f64| {
        let d = depth(g);
        let a = (z / g).atan();
        ((a / d).min(1.).asin() + ((PI - a) / d).min(1.).acos()) / FRAC_PI_2
    };
    let (mut l, mut r) = (0.05 * mid, 5. * mid);
    for _ in 0..12 {
        let g = l.midpoint(r);
        let mass = (0..32).map(|j| quantile(z[(2 * j + 1) * n / 64], g)).sum::<f64>();
        if mass > 16. {
            l = g;
        } else {
            r = g;
        }
    }
    let mut p = [0.; DIM];
    p[AMP] = l.midpoint(r);
    p[DEPTH] = depth(p[AMP]);
    let tol = 1.4 / (n as f64).sqrt();
    if (0..n).any(|i| (quantile(z[i], p[AMP]) - (i as f64 + 0.5) / n as f64).abs() > tol) {
        return None;
    }
    Some(p)
}

fn spread(angles: &[Angles]) -> bool {
    let mut bins = [0; 32];
    for a in angles {
        bins[((a.theta * 64.) as usize).min(31)] += 1;
    }
    let mut count = 0;
    let n = angles.len() as f64;
    for (i, h) in bins.into_iter().enumerate() {
        count += h;
        if (count as f64 - n * (i + 1) as f64 / 32.).abs() > 1.6 * n.sqrt() {
            return false;
        }
    }
    true
}

pub(super) fn deepen(x: &Mat, y: &[f64]) -> Option<Expr> {
    if let Some(law) = higher::propose(x, y) {
        return Some(law);
    }
    if !(2..=3).contains(&x.cols()) || y.len() < 160 || y.len() != x.rows() {
        return None;
    }
    let initial = arc_params(y)?;
    if initial[BIAS].abs() > 0.0005 * initial[AMP].abs() {
        return None;
    }
    let data = Readout { x, y, link: Link::Identity, t: y, initial, angles: angles(y, initial), drift: &[], gain: &[] };
    if !spread(&data.angles) {
        return None;
    }
    let mut axes = [Atom::ONE; 3];
    let mut n = 0;
    for j in 0..x.cols() {
        let width = x.col_iter(j).map(f64::abs).fold(0., f64::max);
        if width.is_normal() {
            axes[n] = Atom::ONE.times(j, width);
            n += 1;
        }
    }
    if n < 2 {
        return None;
    }
    determinant::recover(&data, &axes[..n], &mut vec![Row::default(); y.len()])
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if d < 2 || y.len() < 64 {
        return None;
    }
    let mut atoms = Vec::with_capacity(if d <= CROSS_LIMIT { (d + 1) * (d + 2) * (d + 3) / 6 - 1 } else { d });
    for j in 0..d {
        let span = x.col_iter(j).map(f64::abs).fold(0., f64::max);
        if (1e-30..1e30).contains(&span) {
            atoms.push(Atom::ONE.times(j, span));
        }
    }
    let axes = atoms.len();
    if axes < 2 {
        return None;
    }
    if axes <= CROSS_LIMIT {
        for j in 0..axes {
            let a = atoms[j];
            for k in 0..=j {
                atoms.push(a.times(atoms[k].axes[0], atoms[k].span));
            }
        }
        for j in axes..atoms.len() {
            let a = atoms[j];
            for k in 0..axes {
                if atoms[k].axes[0] <= a.axes[1] {
                    atoms.push(a.times(atoms[k].axes[0], atoms[k].span));
                }
            }
        }
    }
    let mut buf = vec![Row::default(); y.len()];
    let mut residual = vec![0.; y.len()];
    let mut t = vec![0.; y.len()];
    let mut lift = |x: &Mat, y: &[f64], link: Link| -> Option<Expr> {
        let t = &mut t[..y.len()];
        let residual = &mut residual[..y.len()];
        let buf = &mut buf[..y.len()];
        for (i, &v) in y.iter().enumerate() {
            t[i] = link.apply(x.row(i), v);
        }
        if t.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let Some(initial) = arc_params(t) else {
            if matches!(link, Link::Divide(_) | Link::Multiply(_))
                && let Some((drift, rms)) = envelope::trend(x, t, &atoms, residual)
                && let Some(initial) = envelope::enclose(x, t, &drift, rms, residual)
            {
                let r = Readout { x, y, link, t, initial, angles: angles(residual, initial), drift: &drift, gain: &[] };
                return r.algebraic(&atoms, buf);
            }
            return None;
        };
        let r = Readout { x, y, link, t, initial, angles: angles(t, initial), drift: &[], gain: &[] };
        r.algebraic(&atoms, buf).or_else(|| r.roots(&atoms, buf)).or_else(|| {
            if !spread(&r.angles) {
                return None;
            }
            r.profiles(&atoms[..axes], buf).or_else(|| r.stationary(&atoms[..axes], buf))
        })
    };
    let links = [Link::Identity, Link::Log(y[0].signum()), Link::Inverse].into_iter().chain((0..d).flat_map(|j| [Link::Divide(j), Link::Multiply(j)]));
    for link in links {
        if let Link::Divide(j) = link
            && x.col_iter(j).any(|v| v == 0.)
        {
            // A zero of the envelope constrains the response exactly but
            // carries no phase. Only the inversion omits such readings.
            if x.col_iter(j).zip(y).any(|(v, &t)| v == 0. && t != 0.) {
                continue;
            }
            let ids: Vec<_> = (0..y.len()).filter(|&i| x[(i, j)] != 0.).collect();
            if ids.len() < 64 {
                continue;
            }
            let target: Vec<_> = ids.iter().map(|&i| y[i]).collect();
            if let Some(e) = lift(&x.select_rows(&ids), &target, link)
                && values(&e, x).iter().zip(x.col_iter(j)).all(|(&v, u)| u != 0. || v == 0.)
            {
                return Some(e);
            }
        } else if let Some(e) = lift(x, y, link) {
            return Some(e);
        }
    }
    if let Some(initial) = cayley(y, &mut t) {
        let angles = y.iter().map(|&v| Angles { theta: ((v - initial[BIAS]) / initial[AMP]).atan() / PI, other: -1., signed: true }).collect();
        let r = Readout { x, y, link: Link::Identity, t: y, initial, angles, drift: &[], gain: &[] };
        if let Some(e) = r.algebraic(&atoms, &mut buf) {
            return Some(e);
        }
    }
    if let Some((drift, rms)) = envelope::trend(x, y, &atoms, &mut residual) {
        if let Some(initial) = envelope::enclose(x, y, &drift, rms, &mut t) {
            let r = Readout { x, y, link: Link::Identity, t: y, initial, angles: angles(&t, initial), drift: &drift, gain: &[] };
            if let Some(e) = r.algebraic(&atoms, &mut buf).or_else(|| r.profiles(&atoms[..axes], &mut buf)) {
                return Some(e);
            }
        }
        if let Some(e) = modulation::project(x, y, &atoms, &residual, rms) {
            return Some(e);
        }
    }
    // If leakage gave some quadratic terms spurious support, a
    // lower-degree strip can still recover both bounding sheets.
    if axes <= 4
        && let Some((_, rms)) = envelope::trend(x, y, &atoms[..axes], &mut residual)
        && let Some(initial) = envelope::enclose(x, y, &atoms[..axes], rms, &mut t)
    {
        let r = Readout { x, y, link: Link::Identity, t: y, initial, angles: angles(&t, initial), drift: &atoms[..axes], gain: &[] };
        if let Some(e) = r.algebraic(&atoms, &mut buf) {
            return Some(e);
        }
    }
    if let Some((initial, drift, gain)) = envelope::cone(x, y, &atoms[..axes], &mut t) {
        let mut unit = [0.; DIM];
        unit[AMP] = 1.;
        let r = Readout { x, y, link: Link::Identity, t: y, initial, angles: angles(&t, unit), drift: &drift, gain: &gain };
        if let Some(e) = r.algebraic(&atoms, &mut buf) {
            return Some(e);
        }
    }
    let initial = tangent_params(y)?;
    if initial[DEPTH] < 0.5 {
        return None;
    }
    let r = Readout { x, y, link: Link::Identity, t: y, initial, angles: angles(y, initial), drift: &[], gain: &[] };
    r.algebraic(&atoms, &mut buf).or_else(|| r.profiles(&atoms[..axes], &mut buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn sample(d: usize, n: usize, seed: u64, span: f64) -> Mat {
        Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-span, span, n * d))
    }

    fn transfer(d: usize, text: &str) {
        let truth = parse(text).unwrap();
        let x = sample(d, 408, 3775, 6.7);
        let y = values(&truth, &x);
        let answer = propose(&x, &y).unwrap_or_else(|| panic!("missed {truth}"));
        let fresh = sample(d, 97, 3764, 10.1);
        let fvu = fvu(&values(&answer, &fresh), &values(&truth, &fresh)).unwrap();
        assert!(fvu < 1e-14, "{answer} vs {truth}: {fvu}");
    }

    #[test]
    fn winding_does_not_require_a_known_phase_origin() {
        transfer(4, "0.91+2.17*cos(3.21*x3*x0+1.23*x1-1.6*x2+0.643)");
        transfer(3, "-1.08+0.87*tan(2.07*x0*x2+1.336*x1-0.913)");
        transfer(3, "x2*(0.39+2.97*sin(0.55*x0*x1*x1-3.1*x0*x1-0.277))");
    }

    #[test]
    fn crossing_affine_envelope_and_independent_drift() {
        transfer(3, "0.91*x1-1.6*x2+(1.35*x2-1.81*x0+0.4)*sin(0.57*x0*x1-2.17*x2+0.35)");
    }

    #[test]
    fn short_arc_resolves_high_modulation_gains() {
        transfer(3, "-0.43+1.82*cos(2.55*x2-13.28*sin(2.33*x0**2)+0.137)");
    }

    #[test]
    fn quadratic_clock_keeps_its_origin_across_carrier_axes() {
        transfer(3, "1.37*cos(2.84*x2+3.15*sin(1.09*x1)-13.42*sin(1.09*x1)**2-0.927)");
    }

    #[test]
    fn unknown_carriers_and_inner_frequencies() {
        transfer(3, "x1*(2.149*cos(2.18*x2+1.74*x0*cos(1.59*x1)-0.831)-0.49)");
        transfer(4, "0.81*tan(1.2*sin(1.54*x1+1.067*x2*sin(2.18*x3)+0.41))");
    }

    #[test]
    fn nonlinear_chirps_and_clock_jets() {
        transfer(3, "0.34+1.52*cos((0.853*x2+1.44*x0-0.332)**3)");
        transfer(2, "1.22*sin(1.482*x0+0.3*tan(1.912*x1)-15.2*tan(1.912*x1)**2+1.813)");
    }

    #[test]
    fn polynomial_drift_and_column_permutations() {
        transfer(3, "1.541*x2*x0-2.27*x1+0.79*cos(1.673*x0*x1-0.73*x2+1.141)");
        transfer(3, "1.541*x0*x1-2.27*x2+0.79*cos(1.673*x1*x2-0.73*x0+1.141)");
    }

    #[test]
    fn weak_response_shape_amid_nuisance_axes() {
        let x = sample(9, 408, 4815, 6.2);
        let fresh = sample(9, 112, 8690, 9.5);
        for text in ["1.65*x8*sin(2.17*x2-1.54*x0*tan(1.46*x1))", "2.37*tan(0.82*sin(2.17*x5-1.54*x0*sin(1.46*x1)))"] {
            let truth = parse(text).unwrap();
            let law = propose(&x, &values(&truth, &x)).unwrap_or_else(|| panic!("missed {truth}"));
            assert!(fvu(&values(&law, &fresh), &values(&truth, &fresh)).unwrap() < 1e-14);
        }
    }

    #[test]
    fn independent_quadratures_share_an_unknown_clock() {
        transfer(3, "1.54*x1+(0.84*x2-0.18)*cos(1.982*x0)+(1.92*x0+0.61*x1)*sin(1.982*x0)");
        transfer(2, "-1.096*x0*x1+0.55*x0*sin(1.32*x1*x0)+0.91*x1*cos(1.32*x1*x0)");
    }

    #[test]
    fn nonlinear_crest_continues_outside_the_training_strip() {
        transfer(3, "1.85+1.47*cos((x0+1.83*sin(1.23*x2)-0.483)**3)");
    }

    #[test]
    fn zero_envelope_is_a_constraint_and_small_rates_keep_their_units() {
        let truth = parse("x1*cos(0.0000000000000000017*x0*x1-932000000000000*x2+0.38)").unwrap();
        let draw = |seed| {
            let mut x = sample(3, 384, seed, 5.);
            for i in 0..x.rows() {
                x[(i, 0)] *= 1e18;
                x[(i, 2)] *= 1e-15;
            }
            x[(11, 1)] = 0.;
            x
        };
        let x = draw(1736);
        let mut y = values(&truth, &x);
        let law = propose(&x, &y).unwrap();
        let fresh = draw(9632);
        assert!(fvu(&values(&law, &fresh), &values(&truth, &fresh)).unwrap() < 1e-17);
        y[11] = 0.01;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn one_wrong_sign_or_an_unrelated_signal_is_not_a_law() {
        let x = sample(3, 384, 7718, 8.6);
        let mut y = values(&parse("x1*sin(1.97*x2*x0-0.513*x2+2.61)").unwrap(), &x);
        assert!(propose(&x, &y).is_some());
        y[359] *= -1.;
        assert!(propose(&x, &y).is_none());
        let noise = Generator::new(73).uniform_vec(-2., 2., x.rows());
        assert!(propose(&x, &noise).is_none());
    }
}

#[cfg(test)]
mod modulated {
    use super::*;
    use eqfind_core::{Columns, expr::parse};
    use eqfind_npyrand::Generator;

    fn sample(d: usize, seed: u64, span: f64) -> Mat {
        Mat::from_vec(480, d, Generator::new(seed).uniform_vec(-span, span, 480 * d))
    }

    fn transfer(d: usize, law: &str) {
        let truth = parse(law).unwrap();
        let x = sample(d, 91801, 6.4);
        let y = Columns::new(&x).eval(&truth);
        let fitted = propose(&x, &y).unwrap_or_else(|| panic!("lost {truth}"));
        let test = Columns::new(&sample(d, 94172, 11.7));
        let error = fvu(&test.eval(&fitted), &test.eval(&truth)).unwrap();
        assert!(error < 1e-16, "{fitted} vs {truth}: {error}");
    }

    #[test]
    fn cubic_and_modulated_carriers_with_a_nuisance_axis() {
        transfer(4, "-2.71*x3*cos(5.39*x3*x1*x0-1.17*x1)");
        transfer(4, "1.83*x2*sin(2.17*x0-3.54*x3*sin(1.46*x1))");
    }

    #[test]
    fn response_inversion_on_both_sides_of_a_tangent_pole() {
        transfer(4, "3.92*tan(0.87*sin(2.47*x1+1.63*x0*tan(3.43*x2)))");
        transfer(4, "1.47*tan(2.88*sin(3.32*x0*tan(2.31*x3)-1.53*x1))");
    }

    #[test]
    fn outer_and_inner_contexts_are_independent() {
        transfer(9, "1.79*x5*sin(2.17*x2-1.54*x0*tan(1.46*x1))");
        transfer(9, "1.79*tan(0.82*sin(2.17*x5-1.54*x0*sin(1.46*x1)))");
    }

    #[test]
    fn every_reading_has_a_signed_veto() {
        let x = sample(4, 91801, 6.4);
        let mut y = Columns::new(&x).eval(&parse("1.83*x2*sin(2.17*x0-3.54*x3*sin(1.46*x1))").unwrap());
        *y.last_mut().unwrap() *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}

#[cfg(test)]
mod ridges {
    use super::*;
    use eqfind_core::{Columns, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(text: &str, d: usize, range: f64) {
        let mut rng = Generator::new(91637);
        let x = Mat::from_vec(384, d, rng.uniform_vec(-range, range, 384 * d));
        let truth = parse(text).unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let e = propose(&x, &y).unwrap_or_else(|| panic!("missed {text}"));
        let fresh = Columns::new(&Mat::from_vec(71, d, rng.uniform_vec(-range, range, 71 * d)));
        assert!(fvu(&fresh.eval(&e), &fresh.eval(&truth)).unwrap() < 1e-22, "{text} -> {e}");
        y[339] = -y[339];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_sparse_stationary_region_survives_many_unseen_turns() {
        let mut rng = Generator::new(4381);
        let x = Mat::from_vec(480, 2, rng.uniform_vec(-9., 9., 960));
        let f = |r: &[f64]| 1.73 * (9.7 * r[0] + 1.21 + 1.6 * (2.42 * r[1]).sin()).powi(3).cos();
        let y: Vec<_> = x.row_iter().map(f).collect();
        let e = deepen(&x, &y).unwrap();
        let probe = Mat::from_vec(147, 2, rng.uniform_vec(-10., 10., 294));
        let truth: Vec<_> = probe.row_iter().map(f).collect();
        assert!(fvu(&values(&e, &probe), &truth).unwrap() < 1e-16, "{e}");
    }

    #[test]
    fn different_centres_and_windings() {
        transfer("(x2+0.813)*(x0-1.719)+0.53*x0**2-2.37*sin(2.035*(x0-0.987)*(x2+1.904))", 3, 4.);
        transfer("1.04*x0*x1+0.13+1.4*cos(2.83*x0*x1+1.17*x0-0.82*x1+1.1)", 2, 4.);
        transfer("1.732*cos(1.39*(x1+0.407)*(x0-1.85))", 2, 5.);
    }

    #[test]
    fn nested_and_displaced_ridges() {
        transfer("2.03*exp(-1.7*cos((1.37*x1-1.19*x0+0.733)**4))", 3, 4.);
        transfer("1.85+1.47*cos((x0+1.83*sin(1.23*x2)-0.483)**3)", 3, 4.);
    }

    #[test]
    fn steep_ridge_over_a_local_strip() {
        let mut rng = Generator::new(4312);
        let mut x = Mat::from_vec(384, 3, rng.uniform_vec(-5., 5., 1152));
        for i in 0..10 {
            x[(i, 1)] = 1.06 + 0.026 * i as f64;
        }
        let truth = parse("2.318*cos((7.13*(x1-1.21)+0.263*sin(1.82*x0))**3)").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let e = propose(&x, &y).unwrap();
        let fresh = Columns::new(&Mat::from_vec(64, 3, rng.uniform_vec(-5., 5., 192)));
        assert!(fvu(&fresh.eval(&e), &fresh.eval(&truth)).unwrap() < 1e-22, "{e}");
    }

    #[test]
    fn tangent_scale_and_polynomial_are_both_free() {
        transfer("1.83*cos(2.31*x2+1.97*tan(1.41*x0**3))", 3, 3.);
        transfer("x0*(1.71*x0-0.932*x2)+0.318*x2-1.42*cos(2.63*tan(1.25*x1))", 3, 4.);
    }
}
