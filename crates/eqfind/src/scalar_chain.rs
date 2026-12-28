//! Local charts for scalar compositions. Phase is not globally identifiable by
//! sampling: solve the low-turn part of the trace, then transport the parameters,
//! not a numerical derivative, through the unresolved turns.
use std::f64::consts::PI;

use eqfind_core::{Expr, Fun, Mat, Node};

mod clock;
pub(super) mod pencil;
mod reflection;
mod spectrum;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    Id,
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Square,
}
use Op::*;

impl Op {
    #[inline]
    fn jet(self, x: f64) -> (f64, f64) {
        match self {
            Id => (x, 1.),
            Sin => x.sin_cos(),
            Cos => {
                let (s, c) = x.sin_cos();
                (c, -s)
            }
            Tan => {
                let t = x.tan();
                (t, 1. + t * t)
            }
            Exp => {
                let t = x.exp();
                (t, t)
            }
            Log => (x.ln(), x.recip()),
            Square => (x * x, 2. * x),
        }
    }

    fn expr(self, x: Expr) -> Expr {
        match self {
            Id => x,
            Sin => x.sin(),
            Cos => x.cos(),
            Tan => x.tan(),
            // Do not let constant folding replace exp(t + b) by a rounded
            // factor times exp(t). Another link can magnify the lost ulp.
            Exp => Expr::raw(Node::Fun(Fun::Exp, x)),
            Log => x.log(),
            Square => x.clone() * x,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Term {
    None,
    One,
    X,
    Square,
    Inverse,
    Harmonic(Op, u8),
    Axis,
}

#[derive(Clone, Copy, Default)]
struct Row {
    x: f64,
    y: f64,
    v: f64,
}

impl Term {
    #[inline]
    fn jet(self, r: Row, rate: f64) -> (f64, f64) {
        match self {
            Self::None => (0., 0.),
            Self::One => (1., 0.),
            Self::X => (r.x, 0.),
            Self::Square => (r.x * r.x, 0.),
            Self::Axis => (r.v, 0.),
            Self::Inverse => (r.x.recip(), 0.),
            Self::Harmonic(op, q) => {
                let t = power(r.x, q);
                let (a, b) = op.jet(rate * t);
                (a, b * t)
            }
        }
    }

    fn expr(self, x: Expr, rate: f64, side: usize) -> Expr {
        match self {
            Self::None => Expr::zero(),
            Self::One => Expr::one(),
            Self::X => x,
            Self::Square => x.clone() * x,
            Self::Axis => Expr::sym(side),
            Self::Inverse => Expr::one() / x,
            Self::Harmonic(op, q) => op.expr(number(rate) * monomial(x, q)),
        }
    }
}

fn power(x: f64, degree: u8) -> f64 {
    match degree {
        0 => 1.,
        1 => x,
        2 => x * x,
        _ => x * x * x,
    }
}

fn monomial(x: Expr, degree: u8) -> Expr {
    match degree {
        0 => Expr::one(),
        1 => x,
        2 => x.clone() * x,
        _ => x.clone() * x.clone() * x,
    }
}

// The two parameters of a phase skip can instead describe the argument of
// the carrier itself. Keep the constant *inside* the function: moving it out
// of an exponential can change the branch of a subsequent periodic link.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Drive {
    Power(u8),
    Polynomial(u8, u8),
    Ramified(u8),
    Fraction,
}

impl Drive {
    // Argument and partials with respect to k, c and f.
    fn jet(self, x: f64, k: f64, c: f64, f: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::Power(q) => {
                let t = power(x, q);
                (k * t, t, 0., 0.)
            }
            Self::Polynomial(q, m) => {
                let t = power(x, q);
                let u = if m == 0 { 0. } else { power(x, m) };
                (k * t + c * u + f, t, u, 1.)
            }
            Self::Ramified(q) => {
                let z = x * (k + c * x);
                let u = z.powi(i32::from(q) - 1);
                let v = f64::from(q) * u * x;
                (u * z, v, v * x, 0.)
            }
            Self::Fraction => {
                let t = (x - c).recip();
                (k / (x - c) + f, t, k * t * t, 1.)
            }
        }
    }

    fn expr(self, x: Expr, k: f64, c: f64, f: f64) -> Expr {
        match self {
            Self::Power(q) => number(k) * monomial(x, q),
            Self::Polynomial(q, m) => {
                let t = number(k) * monomial(x.clone(), q);
                if m == 0 { t + number(f) } else { t + number(c) * monomial(x, m) + number(f) }
            }
            Self::Ramified(q) => Expr::raw(Node::Pow(x.clone() * (number(k) + number(c) * x), number(q.into()))),
            Self::Fraction => number(k) / (x - number(c)) + number(f),
        }
    }
}

fn number(x: f64) -> Expr {
    if x.fract() == 0. && x.abs() <= 1e6 { Expr::int(x as i128) } else { Expr::float(x) }
}

// A carrier, two optional links and linear skip connections. Only a nontrivial
// link consumes a gain: avoid the affine gauges of adjacent linear layers.
const N: usize = 8;
type Params = [f64; N];

#[derive(Clone, Copy, Debug)]
struct Chain {
    carrier: Op,
    inner: Op,
    outer: Op,
    // With no outer link its gain slot can translate the inner phase.
    shift: bool,
    drive: Drive,
    gate: Term,
    after: u8,
    scale: bool,
    phase: Term,
    trend: Term,
    offset: bool,
    // carrier rate, inner gain, phase coefficient, harmonic rate,
    // outer gain, amplitude, offset, trend coefficient
    p: Params,
}

impl Chain {
    fn new(carrier: Op, inner: Op, outer: Op) -> Self {
        Self {
            carrier,
            inner,
            outer,
            shift: false,
            drive: Drive::Power(1),
            gate: Term::One,
            after: 0,
            scale: false,
            phase: Term::None,
            trend: Term::None,
            offset: false,
            p: [1., 1., 0., 1., 1., 1., 0., 0.],
        }
    }

    #[inline]
    fn jet(&self, r: Row) -> (f64, Params) {
        let [k, g, c, f, h, a, b, d] = self.p;
        let (gate, dg) = self.gate.jet(r, f);
        let after = power(r.x, self.after);
        let (drive, dk, dc, df) = self.drive.jet(r.x, k, c, f);
        let scale = if self.scale { r.x } else { 1. };
        let (u, du) = self.carrier.jet(drive);
        let (v, dv) = self.phase.jet(r, f);
        let (bias, h) = if self.shift { (h, 1.) } else { (0., h) };
        let (w, dw) = self.inner.jet(g * (gate * u) + c * v + bias);
        let (z, dz) = self.outer.jet(h * (after * w));
        let (t, dt) = self.trend.jet(r, f);
        let base = scale * a * dz * after;
        let slope = base * h * dw;
        let carrier = slope * g * gate * du;
        let j = [
            carrier * dk,
            if self.inner != Id && !(self.carrier == Exp && matches!(self.drive, Drive::Polynomial(..))) { slope * gate * u } else { 0. },
            slope * v + carrier * dc,
            slope * (c * dv + g * dg * u) + d * dt + carrier * df,
            if self.shift {
                slope
            } else if self.inner != Square && matches!(self.outer, Sin | Cos | Tan) {
                base * w
            } else {
                0.
            },
            scale * z,
            if self.offset { scale } else { 0. },
            t,
        ];
        (scale * (a * z + b) + d * t, j)
    }

    fn expr(&self, axis: usize, side: usize) -> Expr {
        let [k, g, c, f, h, a, b, d] = self.p;
        let x = Expr::sym(axis);
        let u = self.gate.expr(x.clone(), f, side) * self.carrier.expr(self.drive.expr(x.clone(), k, c, f));
        let (bias, h) = if self.shift { (h, 1.) } else { (0., h) };
        let mut w = self.inner.expr(number(g) * u + number(c) * self.phase.expr(x.clone(), f, side) + number(bias));
        for _ in 0..self.after {
            w = x.clone() * w;
        }
        let mut z = number(a) * self.outer.expr(number(h) * w) + number(b);
        if self.scale {
            z = x.clone() * z;
        }
        z + number(d) * self.trend.expr(x, f, side)
    }

    fn error(&self, rows: &[Row], cutoff: f64) -> f64 {
        let mut err = 0.;
        for &r in rows.iter().rev() {
            err += (self.jet(r).0 - r.y).powi(2);
            if err >= cutoff {
                break;
            }
        }
        err
    }

    // Solve the small damped normal equations in column units. Zero columns
    // correspond to skipped links or a temporarily unobservable derivative.
    fn fit(&mut self, rows: &[Row], steps: usize) -> f64 {
        // On a nearly linear part of an odd link, individual gains are
        // indistinguishable. Work in log |g|, log |gh|, log |gha| instead:
        // only the last coordinate can change the first-order response.
        let cumulative = if self.phase != Term::None || self.drive != Drive::Power(1) || !matches!(self.inner, Sin | Tan) {
            None
        } else if matches!(self.outer, Sin | Tan) {
            Some([1, 4, 5])
        } else if self.outer == Id && matches!(self.carrier, Sin | Tan) {
            Some([0, 1, 5])
        } else {
            None
        };
        // With additive phase terms keep their leading output coefficients
        // fixed while varying amplitude. Only curvature determines amplitude
        // on the first, almost linear, arc.
        let relative = self.phase != Term::None && self.outer == Id && matches!(self.inner, Sin | Tan);
        let mut lambda = 1e-6;
        let mut cost = f64::INFINITY;
        for _ in 0..steps {
            let mut gram = [[0.; N]; N];
            let mut rhs = [0.; N];
            cost = 0.;
            for &r in rows {
                let (z, mut j) = self.jet(r);
                if let Some([l, m, n]) = cumulative {
                    j[l] = j[l] * self.p[l] - j[m] * self.p[m];
                    j[m] = j[m] * self.p[m] - j[n] * self.p[n];
                    j[n] *= self.p[n];
                } else if relative {
                    j[5] = j[5] * self.p[5] - (j[1] * self.p[1] + j[2] * self.p[2]);
                }
                let e = r.y - z;
                cost += e * e;
                for i in 0..N {
                    rhs[i] += j[i] * e;
                    for l in 0..=i {
                        gram[i][l] += j[i] * j[l];
                    }
                }
            }
            if !cost.is_normal() {
                break;
            }
            loop {
                let mut next = *self;
                if let Some(step) = solve(gram, rhs, lambda) {
                    for (p, s) in next.p.iter_mut().zip(step) {
                        *p += s;
                    }
                    if let Some([l, m, n]) = cumulative {
                        next.p[l] = self.p[l] * step[l].exp();
                        next.p[m] = self.p[m] * (step[m] - step[l]).exp();
                        next.p[n] = self.p[n] * (step[n] - step[m]).exp();
                    } else if relative {
                        let scale = step[5].exp();
                        next.p[1] /= scale;
                        next.p[2] /= scale;
                        next.p[5] = self.p[5] * scale;
                    }
                    let err = next.error(rows, cost);
                    if err < cost {
                        *self = next;
                        if err >= cost * (1. - 1e-12) {
                            return err;
                        }
                        cost = err;
                        lambda = (0.15 * lambda).max(1e-16);
                        break;
                    }
                    if next.p == self.p {
                        return cost;
                    }
                }
                lambda *= 16.;
                if lambda > 10. {
                    return cost;
                }
            }
        }
        cost
    }

    // Never use a global SSE alone to validate a pole. A single extreme value
    // can make an incorrect sign on an entire branch look cheap.
    fn agrees(&self, rows: &[Row], tol: f64, floor: f64) -> bool {
        rows.iter().all(|&r| (self.jet(r).0 - r.y).abs() <= tol * floor + tol * r.y.abs())
    }

    fn transport(mut self, rows: &[Row], start: usize, floor: f64) -> Option<Self> {
        if !self.agrees(&rows[..start], 1e-7, floor) {
            return None;
        }
        let mut n = start;
        while n < rows.len() {
            let end = (n + 1 + n / 6).min(rows.len());
            let mut next = n;
            while next < end && self.agrees(&rows[next..=next], 0.001, floor) {
                next += 1;
            }
            if next == n {
                break;
            }
            n = next;
            if self.agrees(rows, 1e-11, floor) {
                break;
            }
            self.fit(&rows[..n], 6);
        }
        // A single ulp of an exponential rate can move the far end of the
        // chart through many local spacings. Search adjacent representations
        // only after the chart has been independently identified.
        let mut rounded = self;
        for a in &mut rounded.p {
            if (*a - a.round()).abs() < 1e-12 {
                *a = a.round();
            }
        }
        if rounded.agrees(rows, 1e-10, floor) {
            self = rounded;
        }
        if !self.agrees(rows, 1e-9, floor) && n >= rows.len() / 4 {
            let mut best = self.error(rows, f64::INFINITY);
            let seed = self;
            let near = |x: f64| [x, x.next_down(), x.next_up(), x.next_down().next_down(), x.next_up().next_up()];
            for k in near(seed.p[0]) {
                for g in near(seed.p[1]) {
                    let mut trial = seed;
                    trial.p[0] = k;
                    trial.p[1] = g;
                    let err = trial.error(rows, best);
                    if err < best {
                        self = trial;
                        best = err;
                    }
                }
            }
        }
        if self.carrier == Exp && self.phase == Term::None && self.inner != Id && !matches!(self.trend, Term::Harmonic(..)) && n >= rows.len() / 2 {
            // A small rate error and a compensating exponent shift are
            // correlated on a short arc. Refit the identifiable coordinates
            // on the resolved support before comparing representations.
            let mut shifted = self;
            shifted.drive = Drive::Polynomial(1, 0);
            shifted.p[1] = self.p[1].signum();
            shifted.p[3] = self.p[1].abs().ln();
            // Before the first pole the curvature identifies the gain;
            // beyond it a single near-pole sample can dominate the normal
            // equations. Use that early arc to estimate the floating-point
            // coordinates, but rank them on all rows, including the poles.
            let arc = rows[..n].partition_point(|r| self.p[0] * r.x + shifted.p[3] < 0.15);
            let mut best = self.error(rows, f64::INFINITY);
            for end in [arc, n] {
                if end < start || best == 0. {
                    continue;
                }
                let mut seed = shifted;
                seed.fit(&rows[..end], 9);
                let k = seed.p[0];
                let f = seed.p[3];
                let step = f64::EPSILON * f.abs().max(1.);
                for rate in [k, k.next_down(), k.next_up()] {
                    let linked = f + (k - rate) * rows[end - 1].x;
                    for offset in [f, f.round(), f - step, f + step, linked] {
                        let mut trial = seed;
                        trial.p[0] = rate;
                        trial.p[3] = offset;
                        let err = trial.error(rows, best);
                        if err < best {
                            self = trial;
                            best = err;
                        }
                    }
                }
            }
            if matches!(self.drive, Drive::Polynomial(..)) {
                // Reproject only the two linear gains. Another normal
                // equation step could move the phase off the winning ulp.
                let mut reg = Plane::default();
                for &r in rows {
                    let (z, j) = self.jet(r);
                    reg.add(j[5], j[7], r.y - z);
                }
                let (a, b, _) = reg.fit();
                self.p[5] += a;
                self.p[7] += b;
            }
        }
        if !self.agrees(rows, 5e-10, floor) {
            return None;
        }
        // A vanishing odd link and a huge compensating gain are a
        // non-identifiable limit. Remove the link if the reduced law
        // independently explains the entire trace, not just its first arc.
        if self.outer == Id && !self.shift && matches!(self.inner, Sin | Tan) && self.p[1].abs() < 1e-4 && self.phase == Term::None {
            let mut plain = self;
            plain.inner = Id;
            plain.p[5] *= plain.p[1];
            plain.p[1] = 1.;
            plain.fit(rows, 8);
            if plain.agrees(rows, 1e-12, floor) {
                return Some(plain);
            }
        }
        Some(self)
    }
}

fn solve(mut g: [Params; N], mut b: Params, lambda: f64) -> Option<Params> {
    for i in 0..N {
        let mut d = if g[i][i] == 0. { 1. } else { g[i][i] * (1. + lambda) };
        for j in 0..i {
            let mut a = g[i][j];
            for k in 0..j {
                a -= g[i][k] * g[j][k];
            }
            a *= g[j][j];
            g[i][j] = a;
            d -= a * a;
            b[i] -= a * b[j];
        }
        if d <= 0. || !d.is_finite() {
            return None;
        }
        g[i][i] = d.sqrt().recip();
        b[i] *= g[i][i];
    }
    for i in (0..N).rev() {
        for j in i + 1..N {
            b[i] -= b[j] * g[j][i];
        }
        b[i] *= g[i][i];
    }
    Some(b)
}

// Two-column projection used in both the forward (level and amplitude) and
// inverse (phase and carrier) charts.
#[derive(Default, Clone, Copy)]
struct Plane {
    aa: f64,
    ab: f64,
    bb: f64,
    ay: f64,
    by: f64,
    yy: f64,
}

impl Plane {
    #[inline]
    fn add(&mut self, a: f64, b: f64, y: f64) {
        self.aa += a * a;
        self.ab += a * b;
        self.bb += b * b;
        self.ay += a * y;
        self.by += b * y;
        self.yy += y * y;
    }

    fn fit(self) -> (f64, f64, f64) {
        let d = self.aa * self.bb - self.ab * self.ab;
        let (a, b) = if d > 1e-12 * self.aa * self.bb {
            ((self.ay * self.bb - self.by * self.ab) / d, (self.by * self.aa - self.ay * self.ab) / d)
        } else {
            (self.ay / self.aa, 0.)
        };
        (a, b, (self.yy - a * self.ay - b * self.by) / self.yy)
    }
}

fn bounds(rows: &[Row], f: impl Fn(Row) -> f64) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &r in rows {
        let v = f(r);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

// An even inner link acting on a vanishing argument must be stationary.
// Only rule that out when the cubic and quintic jets agree on the slope.
fn stationary(rows: &[Row], range: f64) -> bool {
    let mut a = [0.; 6];
    let (mut value, mut slope, mut cubic, mut full) = (1., 0., 0., 0.);
    for (i, r) in rows[..6].iter().enumerate() {
        a[i] = r.y;
        for j in 0..i {
            a[i] = (a[i] - a[j]) / (r.x - rows[j].x);
        }
        full += slope * a[i];
        slope = value - r.x * slope;
        value *= -r.x;
        if i == 3 {
            cubic = full;
        }
    }
    (full - cubic).abs() > 0.1 * full.abs() || (full * rows[5].x).abs() < 0.0005 * range
}

// Invert bounded output links on the origin chart. For an even link, the
// unknown sign of the recovered angle changes at most once after factoring
// out the input on a monotone segment. Try these branches by prefix sums.
fn folded(rows: &[Row], floor: f64, flat: bool) -> Option<Chain> {
    let (lo, hi) = bounds(rows, |r| r.y);
    let mid = 0.5 * (hi + lo);
    let amp = 0.5 * (hi - lo);
    let bias = if mid.abs() < amp * 0.01 { 0. } else { mid };
    let at_zero = (rows[0].y - bias) / amp;
    let mut lifted = [(Row::default(), 0.); 64];
    let lobe = rows.iter().take(64).position(|r| (r.y - rows[0].y).abs() > 0.8 * amp);
    for n in [10, 26, 8, lobe.unwrap_or(64).min(rows.len())] {
        if n < 8 {
            continue;
        }
        let radius = rows[n - 1].x.abs();
        if radius == 0. || rows[0].x.abs() > 0.55 * radius {
            continue;
        }
        let samples = &mut lifted[..n];
        for (pair, &r) in samples.iter_mut().zip(rows) {
            pair.0 = r;
        }
        samples.sort_unstable_by(|a, b| a.0.x.total_cmp(&b.0.x));
        // All lifts use the same carrier bank, irrespective of branch or
        // skip. Form each multiple by a complex rotation once per chart.
        let mut bank = [[[0.; 64]; 16]; 3];
        for (i, (r, _)) in samples.iter().enumerate() {
            let (s, c) = (4.5 / (16. * radius) * r.x).sin_cos();
            let (u, v) = (1.43 / (16. * radius) * r.x).sin_cos();
            let (mut a, mut b, mut t, mut w) = (s, c, u, v);
            for j in 0..16 {
                bank[0][j][i] = r.x * a;
                bank[1][j][i] = r.x * (t / w);
                bank[2][j][i] = r.x * b;
                (a, b) = (a * c + b * s, b * c - a * s);
                (t, w) = (t * v + w * u, w * v - t * u);
            }
        }
        for inner in [Sin, Cos] {
            // A further periodic link can map the cosine peak anywhere
            // inside the range, including arbitrarily close to its centre.
            if (inner == Sin && at_zero.abs() > 0.4) || (inner == Cos && !flat) {
                continue;
            }
            let sign = if inner == Cos { at_zero.signum() } else { 1. };
            let peak = rows[..5].iter().map(|r| (r.y - bias) * sign / amp).fold(0., f64::max).min(1.);
            let mut charts = [(Id, 1., sign * amp); 9];
            let mut count = 1;
            if inner == Cos {
                if at_zero.abs() > 0.9 {
                    // Across a zero of the inner cosine the outer cosine
                    // attains its unit value. The opposite endpoint gives
                    // its amplitude, even if the outer arc is compressed.
                    if lo < 0. && hi > 0. {
                        let scale = if sign > 0. { lo } else { hi };
                        let h = (rows[0].y / scale).clamp(-1., 1.).acos();
                        charts[count] = (Cos, h, scale);
                        count += 1;
                    }
                    for h in [1_f64, 0.55, 1.4] {
                        charts[count] = (Sin, h, sign * amp / h.sin());
                        count += 1;
                    }
                }
                // A stationary origin supplies a second estimate of the
                // first branch endpoint, even if no sample is at the peak.
                let Row { x, y, .. } = rows[0];
                let mut jet = Plane::default();
                for r in &rows[1..3] {
                    jet.add(r.x * r.x - x * x, r.x.powi(3) - x.powi(3), r.y - y);
                }
                let (a, b, _) = jet.fit();
                let z = ((y - bias - x * x * (a + b * x)) / amp).abs().min(1.);
                if peak < 0.98 {
                    for h in [PI - peak.asin(), PI + peak.asin(), PI - z.asin(), PI + z.asin()] {
                        charts[count] = (Sin, h, if h > PI { -sign * amp } else { sign * amp });
                        count += 1;
                    }
                }
            }
            for &(outer, h, a) in &charts[..count] {
                let bias = if outer == Cos { 0. } else { bias };
                for (r, theta) in samples.iter_mut() {
                    let mut z = (r.y - bias) / a;
                    if outer == Sin {
                        let v = z.clamp(-1., 1.).asin();
                        z = if h < PI / 2. { v / h } else { (PI - v) / h };
                    } else if outer == Cos {
                        z = z.clamp(-1., 1.).acos() / h;
                    }
                    z = z.clamp(-1., 1.);
                    *theta = if inner == Cos { z.acos() } else { z.asin() };
                }
                if !samples.iter().any(|r| r.1.abs() > 0.09) {
                    continue;
                }
                for (carrier, basis) in [Sin, Tan, Cos].into_iter().zip(&bank) {
                    let max = if carrier == Tan { 1.43 } else { 4.5 };
                    for phase in [Term::X, Term::Square] {
                        let mut best = f64::INFINITY;
                        let mut law = Chain::new(carrier, inner, outer);
                        law.phase = phase;
                        law.gate = Term::X;
                        law.offset = bias != 0.;
                        let mut xy = [(0., 0.); 64];
                        for i in 1..=16 {
                            let k = max * (i as f64 / 16.) / radius;
                            let mut reg = Plane::default();
                            for (((r, theta), product), &u) in samples.iter().zip(&mut xy).zip(&basis[i - 1]) {
                                let v = phase.jet(*r, 1.).0;
                                let t = if inner == Cos { theta.copysign(r.x) } else { *theta };
                                reg.add(u, v, t);
                                *product = (u * t, v * t);
                            }
                            for &(ut, vt) in &xy[..if inner == Cos { n } else { 1 }] {
                                let (g, c, score) = reg.fit();
                                if score < best {
                                    best = score;
                                    law.p = [k, g, c, 1., h, a, bias, 0.];
                                }
                                reg.ay -= 2. * ut;
                                reg.by -= 2. * vt;
                            }
                        }
                        if best < 0.009 {
                            law.fit(&rows[..n], 22);
                            if let Some(model) = law.transport(rows, n, floor) {
                                return Some(model);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

// Screen the two possible parities of an inverse link. The transport can
// include a square (invert by signed root), a monomial skip (project two
// columns) or another nonlinear link. Rate and gain one are coordinates for
// screening, not constraints on the continuous fit.
fn lift(rows: &[Row], floor: f64, amp: f64) -> Option<Chain> {
    const M: usize = 24;
    let chart = &rows[..M];
    let mut angles = [[0.; M]; 2];
    for (i, r) in chart.iter().enumerate() {
        let y = (r.y / amp).clamp(-1., 1.);
        angles[0][i] = y.asin();
        angles[1][i] = y.acos();
    }
    const LIMIT: f64 = 1e-6;
    let mut best = [(LIMIT, Chain::new(Id, Id, Id)); 6];
    for carrier in [Sin, Cos, Tan, Exp] {
        for squared in [false, true] {
            let mut u = [0.; M];
            for (v, r) in u.iter_mut().zip(chart) {
                *v = carrier.jet(if squared { r.x * r.x } else { r.x }).0;
            }
            for mid in [Id, Sin, Cos, Tan, Square] {
                let linear = matches!(mid, Id | Square);
                let base = if linear { u } else { u.map(|v| mid.jet(v).0) };
                for (target, link) in angles.iter().zip([Sin, Cos]) {
                    if mid == Square && link == Sin && target.iter().any(|&v| v < 0.) {
                        continue;
                    }
                    for odd in [false, true] {
                        if odd && link == Sin && mid != Square {
                            continue;
                        }
                        let mut rhs = [0.; M];
                        for ((t, &v), r) in rhs.iter_mut().zip(target).zip(chart) {
                            let w = if mid == Square { v.sqrt() } else { v };
                            *t = if odd { w.copysign(r.x) } else { w };
                        }
                        for gate in 0..=2 {
                            let mut reg = [Plane::default(); 3];
                            for ((&u, &v), r) in base.iter().zip(&rhs).zip(chart) {
                                let w = u * power(r.x, gate);
                                if linear {
                                    reg[0].add(w, 1., v);
                                    reg[1].add(w, r.x, v);
                                    reg[2].add(w, r.x * r.x, v);
                                } else {
                                    reg[0].add(w, 0., v);
                                }
                            }
                            let mut law = if mid == Id { Chain::new(carrier, link, Id) } else { Chain::new(carrier, mid, link) };
                            law.p[5] = amp;
                            law.drive = Drive::Power(if squared { 2 } else { 1 });
                            let mut score = best[5].0;
                            if linear {
                                for (p, term) in reg.iter().zip([Term::One, Term::X, Term::Square]) {
                                    let (g, c, e) = p.fit();
                                    if e < score {
                                        score = e;
                                        law.gate = [Term::One, Term::X, Term::Square][gate as usize];
                                        law.phase = term;
                                        law.p[1] = g;
                                        law.p[2] = c;
                                    }
                                }
                            } else {
                                let (g, _, e) = reg[0].fit();
                                score = e;
                                law.after = gate;
                                law.p[4] = g;
                            }
                            if score < best[5].0 {
                                let pos = best.partition_point(|t| t.0 < score);
                                best[pos..].rotate_right(1);
                                best[pos] = (score, law);
                            }
                        }
                    }
                }
            }
        }
    }
    for (score, mut law) in best {
        if score >= LIMIT {
            break;
        }
        law.fit(chart, 24);
        if let Some(model) = law.transport(rows, M, floor) {
            return Some(model);
        }
    }
    None
}

// Find a common scalar envelope by removing a monomial and profiling out
// the outer affine map. The chart ends before the first branch boundary;
// candidates that leave a link's real domain are discarded.
fn profiled(rows: &[Row], floor: f64, squared: bool, log: bool) -> Option<Chain> {
    let mut n;
    let mut points = [Row::default(); 14];
    let (lower, upper) = if log {
        // A log of an odd link has a one-sided origin chart. Follow its
        // connected support until the first sample across the branch cut.
        n = rows.iter().take(24).take_while(|r| r.x.signum() == rows[0].x.signum()).count().max(8);
        bounds(rows, |r| r.y / r.x)
    } else {
        // Back off before large jumps or a reversal in excursion size.
        n = (rows.len() / 10).max(12);
        let mut prev = 0.;
        for i in 1..n {
            let excursion = (rows[i].y - rows[0].y).abs();
            if i > 9 && (excursion < 0.5 * prev || excursion > 6. * prev) {
                n = i - 2;
                break;
            }
            prev = excursion;
        }
        (0., 0.)
    };
    let m = n.min(points.len());
    for (i, p) in points[..m].iter_mut().enumerate() {
        *p = rows[i * (n - 1) / (m - 1)];
    }
    let chart = &points[..m];
    // The projected cost is divided by energy. On a near-constant chart
    // require accuracy relative to the excursion, not the DC component.
    let (lo, high) = bounds(chart, |r| r.y);
    let excursion = ((high - lo) / lo.abs().max(high.abs())).min(1.);
    let radius = rows[n - 1].x.abs();
    if radius <= 0. || rows[0].x.abs() > radius * 0.5 {
        return None;
    }
    let radius = if squared { radius * radius } else { radius };
    for inner in [Id, Sin, Cos, Tan] {
        if log && inner == Id {
            continue;
        }
        for carrier in [Sin, Cos, Tan] {
            let mut best = 1.;
            let mut law = Chain::new(carrier, inner, if log { Log } else { Id });
            law.scale = log;
            law.drive = Drive::Power(if squared { 2 } else { 1 });
            law.offset = log || inner == Id;
            let max = if carrier == Tan { 1.45 } else { 2.8 };
            for i in 1..=if log { 14 } else { 16 } {
                let k = (if log { 0.1 } else { max / 16. }) * i as f64 / radius;
                let mut u = [0.; 14];
                for (slot, r) in u.iter_mut().zip(chart) {
                    *slot = carrier.jet(k * if squared { r.x * r.x } else { r.x }).0;
                }
                // The gains form an arithmetic progression. Rotate the two
                // quadratures and accumulate all projections together; tan
                // is used here only for ranking, never for final evaluation.
                let count = if inner == Id {
                    1
                } else if log {
                    25
                } else {
                    10
                };
                let delta = if log { 0.25_f64.copysign(u[0]) } else { 0.4 };
                let mut bank = [(Plane::default(), true); 25];
                for (&v, r) in u.iter().zip(chart) {
                    if inner == Id {
                        bank[0].0.add(v, 1., r.y);
                        continue;
                    }
                    let (sn, cs) = (delta * v).sin_cos();
                    let (mut s, mut c) = (sn, cs);
                    for (reg, valid) in &mut bank[..count] {
                        let z = if inner == Sin {
                            s
                        } else if inner == Cos {
                            c
                        } else {
                            s / c
                        };
                        if log {
                            *valid &= z > 0.;
                            if *valid {
                                reg.add(r.x * z.ln(), r.x, r.y);
                            }
                        } else {
                            reg.add(z, 0., r.y);
                        }
                        (s, c) = (s * cs + c * sn, c * cs - s * sn);
                    }
                }
                for (idx, &(reg, valid)) in bank[..count].iter().enumerate() {
                    if !valid {
                        continue;
                    }
                    let gain = if inner == Id { 1. } else { delta * (idx + 1) as f64 };
                    let (a, b, score) = reg.fit();
                    // At unit magnitude the log vanishes. A negative
                    // amplitude exchanges the two support endpoints.
                    let edge = if a > 0. { upper } else { lower };
                    if score < best && (!log || (b - edge).abs() < 0.25 * a.abs()) {
                        best = score;
                        law.p = [k, gain, 0., 1., 1., a, b, 0.];
                    }
                }
            }
            if best < 0.004 * excursion * excursion {
                law.fit(chart, if log { 55 } else { 32 });
                if let Some(model) = law.transport(rows, n, floor) {
                    return Some(model);
                }
            }
        }
    }
    None
}

// Project a periodic tail on a short stencil, then let its frequency move.
// The far (unresolvable) half of the trace never enters this projection.
fn harmonic(rows: &[Row], side: bool, nested: bool) -> Chain {
    let m = rows.len().min(24);
    let span = rows[0].x.abs().max(rows.last().unwrap().x.abs());
    let mut scores = [1.; 4];
    let mut candidates = [Chain::new(Sin, Id, Id); 4];
    let mut samples = [Row::default(); 24];
    for (i, r) in samples[..m].iter_mut().enumerate() {
        *r = rows[i * rows.len() / m];
    }
    // Consecutive gains on the second link are rotations of the same
    // carrier, so each frequency needs only one sin_cos per row and link.
    for j in 1..=192 {
        let k = 0.32 * j as f64 / span;
        let mut projections = [[[Plane::default(); 2]; 11]; 2];
        for r in &samples[..m] {
            let (s, c) = (k * r.x).sin_cos();
            for (reg, u) in projections.iter_mut().zip([s, c]) {
                if nested {
                    let (sn, cs) = (u * 0.5).sin_cos();
                    let (mut a, mut b) = (sn, cs);
                    for pair in reg {
                        pair[0].add(a, r.v, r.y);
                        pair[1].add(b, r.v, r.y);
                        (a, b) = (cs * a + sn * b, cs * b - sn * a);
                    }
                } else {
                    reg[0][0].add(u, r.v, r.y);
                }
            }
        }
        for (i, bank) in projections.iter().enumerate() {
            for (l, pair) in bank.iter().take(if nested { 11 } else { 1 }).enumerate() {
                for (j, reg) in pair.iter().take(if nested { 2 } else { 1 }).enumerate() {
                    let (a, d, score) = reg.fit();
                    let index = 2 * i + j;
                    if score < scores[index] {
                        scores[index] = score;
                        let inner = if nested { [Sin, Cos][j] } else { Id };
                        let mut law = Chain::new([Sin, Cos][i], inner, Id);
                        let g = if nested { 0.5 * (l + 1) as f64 } else { 1. };
                        law.p = [k, g, 0., 1., 1., a, 0., d];
                        if side {
                            law.trend = Term::Axis;
                            law.offset = true;
                        }
                        candidates[index] = law;
                    }
                }
            }
        }
    }
    let mut best = f64::INFINITY;
    let mut law = candidates[0];
    for (mut c, score) in candidates.into_iter().zip(scores) {
        if score < 1. {
            let e = c.fit(rows, 14);
            if e < best {
                best = e;
                law = c;
            }
        }
    }
    law
}

// The first nonlinearity of an odd analytic link is cubic. In output units
// its coefficient is the sum of the link coefficients times the squared
// partial gains. Split that budget between adjacent links, then refine on
// the chart where fifth and higher orders become observable.
fn bend(line: Chain, rows: &[Row], start: usize, floor: f64) -> Option<Chain> {
    let mut end = start;
    let [k, _, _, f, _, a, _, d] = line.p;
    let mut curvature = 0.;
    while end < rows.len() {
        let r = rows[end];
        let z = a * (k * r.x).exp();
        let rel = (r.y - d * line.trend.jet(r, f).0) / z - 1.;
        if rel.abs() > 0.55 {
            break;
        }
        curvature = rel / (z * z);
        end += 1;
        if rel.abs() > 0.15 {
            break;
        }
    }
    if end <= start + 2 || !curvature.is_normal() {
        return None;
    }
    let signed = if curvature > 0. { Tan } else { Sin };
    let cubic = |op| if op == Tan { 1. / 3. } else { -1. / 6. };
    let size = (0.85 * curvature / cubic(signed)).sqrt();
    for outer in [Id, Tan, Sin] {
        for inner in [Tan, Sin] {
            if inner != signed && outer != signed {
                continue;
            }
            let splits: &[f64] = if outer == Id { &[1.] } else { &[0.5, 0.1, 0.9] };
            for &split in splits {
                let mut law = line;
                let q = size * split.sqrt();
                let s = if outer == Id { q } else { size * (1. - split).sqrt() };
                law.inner = inner;
                law.outer = outer;
                law.p[1] = a * q;
                law.p[4] = s / q;
                law.p[5] = 1. / s;
                let cost = law.fit(&rows[..end], 38);
                // In the linear limit the two final gains are not
                // identifiable. Refine the reduced law, not a gratuitous
                // near-zero link followed by a huge reciprocal gain.
                if outer != Id && law.p[4].abs() < 1e-5 {
                    law.outer = Id;
                    law.p[5] *= law.p[4];
                    law.p[4] = 1.;
                    law.fit(&rows[..end], 6);
                }
                if cost < 1e-14 * floor * floor
                    && let Some(model) = law.transport(rows, end, floor)
                {
                    return Some(model);
                }
            }
        }
    }
    None
}

fn exponential(rows: &[Row], side: bool, floor: f64) -> Option<Chain> {
    let n = rows.len();
    let chart = &rows[..n / 5];
    let (lo, hi) = bounds(chart, |r| r.y);
    let height = lo.abs().max(hi.abs());
    if !height.is_normal() {
        return None;
    }
    let mut linear = Plane::default();
    for r in chart {
        linear.add(r.x, 0., r.y);
    }
    let (slope, _, score) = linear.fit();
    let mut law = Chain::new(Exp, Id, Id);
    law.p[5] = 0.;
    let mut scale = height;
    if !side && score < 0.0001 {
        law.trend = Term::X;
        law.p[7] = slope;
    } else {
        let mut tail = harmonic(chart, side, side);
        if !side && !tail.agrees(chart, 0.04, tail.p[5].abs()) {
            tail = harmonic(chart, side, true);
        }
        scale = tail.p[5].abs();
        if !scale.is_normal() || !tail.agrees(chart, 0.05, scale) {
            return None;
        }
        let [w, gain, _, _, _, amp, bias, d] = tail.p;
        if tail.inner == Id && !side {
            law.trend = Term::Harmonic(tail.carrier, 1);
            law.p[3] = w;
            law.p[7] = amp;
        } else {
            law.inner = tail.inner;
            law.phase = Term::Harmonic(tail.carrier, 1);
            law.trend = tail.trend;
            law.offset = tail.offset;
            law.p = [1., 0., gain, w, 1., amp, bias, d];
        }
    }
    let start = (chart.len()..3 * n / 4).find(|&i| (rows[i].y - law.jet(rows[i]).0).abs() > 0.018 * scale)?;
    let prefix = &rows[..=start];
    let range = rows[start].x - rows[0].x;
    let inside = law.phase != Term::None;
    let slot = if inside { 1 } else { 5 };
    let mut best = f64::INFINITY;
    let mut guess = law;
    for j in [2., 4., 8., 16., 32., 64.] {
        let rate = j / range;
        let mut reg = Plane::default();
        for &r in prefix {
            let (y, grad) = law.jet(r);
            let derivative = if inside { grad[1] / r.x.exp() } else { 1. };
            reg.add(derivative * (rate * r.x).exp(), 0., r.y - y);
        }
        let (amp, _, score) = reg.fit();
        if score < best {
            best = score;
            guess.p[0] = rate;
            guess.p[slot] = amp;
        }
    }
    guess.fit(prefix, 28);
    if !guess.agrees(prefix, 0.01, scale) || guess.p[0] <= 0. {
        return None;
    }
    if let Some(exact) = guess.transport(rows, prefix.len(), floor) {
        return Some(exact);
    }
    if inside {
        return None;
    }
    bend(guess, rows, prefix.len(), floor)
}

fn roughness(rows: &[Row], d: f64, amp: f64) -> f64 {
    let mut sum = 0.;
    for p in rows.windows(3) {
        let [a, b, c] = [p[0], p[1], p[2]];
        let dx = c.x - a.x;
        if dx == 0. {
            continue;
        }
        let u = a.y - d * a.v;
        let v = c.y - d * c.v;
        let t = (b.x - a.x) / dx;
        let delta = b.y - d * b.v - (u + t * (v - u));
        sum += (delta.abs() / amp).min(1.);
    }
    sum / (rows.len() - 2) as f64
}

// Each ungated, unshifted composition has a definite parity. Two close
// samples across the origin should agree (or cancel) to first order. Only
// discard parity when several independent pairs disagree on a smooth arc.
fn parity(chart: &[Row]) -> bool {
    let (lo, hi) = bounds(chart, |r| r.y);
    let mut odd = 0;
    let mut even = 0;
    for pair in chart.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        if (a.x + b.x).abs() < 0.06 * b.x.abs() {
            let tol = 0.14 * (hi - lo);
            odd += usize::from((a.y + b.y).abs() > tol);
            even += usize::from((a.y - b.y).abs() > tol);
        }
    }
    even < 2 || odd < 2
}

// Screen candidate axes by the normalized fourth divided difference.
// A resolved stretch is sufficient: the rest can contain genuine poles.
fn resolved(rows: &[Row]) -> bool {
    let mut run = 0;
    for arc in rows.windows(5) {
        let (lo, hi) = bounds(arc, |r| r.y);
        let mut diff = 0.;
        let mut norm = 0.;
        for (i, p) in arc.iter().enumerate() {
            let mut product = 1.;
            for (j, q) in arc.iter().enumerate() {
                if i != j {
                    product *= p.x - q.x;
                }
            }
            let w = product.recip();
            diff += w * (p.y - lo);
            norm += w.abs();
        }
        if diff.abs() <= 0.0004 * norm * (hi - lo) {
            run += 1;
            if run == 3 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

fn axis_model(rows: &mut Vec<Row>, d: f64, side: bool, single: bool) -> Option<Chain> {
    rows.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    if !side {
        let mut conflict = false;
        rows.dedup_by(|a, b| {
            if a.x != b.x {
                return false;
            }
            conflict |= a.y != b.y;
            true
        });
        if conflict || rows.len() < 36 {
            return None;
        }
    }
    let n = rows.len();
    let spread = rows[n - 1].x - rows[0].x;
    if spread <= 0. {
        return None;
    }
    let residual = |r: Row| r.y - d * r.v;
    let (lo, hi) = bounds(rows, residual);
    let range = hi - lo;
    // A quantile of evenly spaced ranks keeps a pole out of the tolerance
    // used on the regular part of the trace.
    let mut levels = [0.; 33];
    for (i, v) in levels.iter_mut().enumerate() {
        *v = residual(rows[(n - 1) * i / 32]).abs();
    }
    let floor = *levels.select_nth_unstable_by(20, f64::total_cmp).1;
    if !floor.is_normal() || !range.is_normal() {
        return None;
    }
    let turns = rows
        .windows(3)
        .filter(|p| {
            let b = residual(p[1]);
            (b - residual(p[0])) * (b - residual(p[2])) > 0.
        })
        .count();
    if turns == 0 || (turns < 3 && !single) {
        return None;
    }
    let mut end = [0.; 2];
    for (v, tail) in end.iter_mut().zip([&rows[..n / 4], &rows[n - n / 4..]]) {
        let (l, h) = bounds(tail, residual);
        *v = roughness(tail, d, (h - l).min(5. * floor));
    }
    let pivot = rows.partition_point(|r| r.x < 0.);
    let width = (n / 12).max(12);
    let begin = pivot.saturating_sub(width / 2).min(n - width);
    let centre = &rows[begin..begin + width];
    let (a, b) = bounds(centre, residual);
    let middle = roughness(centre, d, (b - a).min(4. * floor));
    let smooth = end[0].min(end[1]);
    if !side && !single && middle.min(smooth) > 0.0005 && (middle.min(smooth) > 0.035 || !resolved(rows)) {
        return None;
    }
    let rough = end[0].max(end[1]);
    if smooth < (if side { 0.05 } else { 0.019 }) && rough > 0.06 && rough > 4. * smooth {
        let reverse = end[1] < end[0];
        if reverse {
            rows.reverse();
            for r in rows.iter_mut() {
                r.x = -r.x;
            }
        }
        if let Some(mut law) = exponential(rows, side, floor) {
            if reverse {
                law.p[0] = -law.p[0];
                if matches!(law.drive, Drive::Power(_)) {
                    law.p[3] = -law.p[3];
                }
                if law.trend == Term::X {
                    law.p[7] = -law.p[7];
                }
            }
            return Some(law);
        }
        if reverse {
            rows.reverse();
            for r in rows.iter_mut() {
                r.x = -r.x;
            }
        }
    }
    if side {
        return None;
    }
    if (single || turns <= n / 4)
        && turns < 2 * n / 3
        && let Some(law) = spectrum::recover(rows, turns, floor)
    {
        return Some(law);
    }
    if turns < n / 3
        && let Some(law) = reflection::recover(rows, floor)
    {
        return Some(law);
    }
    if turns < 3 || rows[0].x.abs().min(rows[n - 1].x.abs()) > 1.5 * spread {
        return None;
    }
    rows.sort_unstable_by(|a, b| a.x.abs().total_cmp(&b.x.abs()));
    if rows[0].x.abs() > 0.5 * rows[25].x.abs() {
        return None;
    }
    if let Some(law) = clock::recover(rows, lo, hi, floor) {
        return Some(law);
    }
    let symmetric = parity(&rows[..26]);
    let flat = stationary(rows, range);
    if symmetric && let Some(law) = profiled(rows, floor, false, false) {
        return Some(law);
    }
    let amp = hi.abs().max(lo.abs());
    let height = if rows[0].y.abs() > 0.25 * amp { amp.copysign(rows[0].y) } else { amp };
    if (0.18 * floor..7. * floor).contains(&range)
        && let Some(law) = lift(rows, floor, height)
    {
        return Some(law);
    }
    if symmetric
        && flat
        && let Some(law) = profiled(rows, floor, true, false)
    {
        return Some(law);
    }
    let centred = (rows[0].y - 0.5 * (lo + hi)).abs() <= 0.2 * range;
    if (centred || (flat && lo < 0. && hi > 0.))
        && (0.4 * floor..7. * floor).contains(&range)
        && let Some(law) = folded(rows, floor, flat)
    {
        return Some(law);
    }
    if rows[0].x != 0.
        && rows[0].y.abs() < 0.25 * amp
        && (rows[..6].iter().all(|r| r.x.signum() == rows[0].x.signum()) || (symmetric && rows[..8].iter().filter(|r| r.y / r.x > 0.).count() >= 5))
    {
        return profiled(rows, floor, false, true);
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 36 {
        return None;
    }
    let mut rows = Vec::with_capacity(y.len());
    let mut linear = None;
    for axis in 0..x.cols() {
        rows.clear();
        rows.extend(x.col_iter(axis).zip(y).map(|(x, &y)| Row { x, y, v: 0. }));
        if x.cols() > 1 {
            let mut plane = Plane::default();
            for r in &rows {
                plane.add(r.x, 0., r.y);
            }
            let (d, _, err) = plane.fit();
            if err < 0.05 && linear.is_none_or(|(_, _, old)| err < old) {
                linear = Some((axis, d, err));
            }
        }
        if let Some(model) = axis_model(&mut rows, 0., false, x.cols() == 1) {
            return Some(model.expr(axis, axis));
        }
    }
    if let Some((side, d, _)) = linear {
        for axis in 0..x.cols() {
            if axis == side {
                continue;
            }
            rows.clear();
            rows.extend(x.col_iter(axis).zip(y).zip(x.col_iter(side)).map(|((x, &y), v)| Row { x, y, v }));
            if let Some(model) = axis_model(&mut rows, d, true, false) {
                return Some(model.expr(axis, side));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse, values};
    use eqfind_npyrand::Generator;
    use std::f64::consts::FRAC_PI_2;

    fn sample(axis: usize, offset: f64, radius: f64) -> Mat {
        let strides = [0.6180339887498949, 0.414213562373095, 0.7320508075688772];
        Mat::from_fn(400, 3, |i, j| {
            let t = (i as f64 + (0.37 + 0.12 * j as f64) * 17. + offset) * strides[j];
            (2. * t.fract() - 1.) * if j == axis { radius } else { 6. }
        })
    }

    fn check(axis: usize, f: fn(f64) -> f64) {
        let x = sample(axis, 0., 8.);
        let y = x.col_iter(axis).map(f).collect::<Vec<_>>();
        let expr = propose(&x, &y).expect("no transported model");
        let other = sample(axis, 0.256, 8.5);
        for (z, expected) in values(&expr, &other).into_iter().zip(other.col_iter(axis).map(f)) {
            assert!((z - expected).abs() < 1e-7 * (1. + expected.abs()), "{expr}: {z} != {expected}");
        }
    }

    #[test]
    fn transports_reversed_exponential_poles_past_the_chart() {
        check(0, |x| 1.475 * (1.8 * x).sin() + 1.205 * (1.8 * (1.02 * (-1.475 * x).exp()).tan()).tan());
    }

    #[test]
    fn changes_the_link_order_and_ignores_dummy_columns() {
        check(1, |x| -1.975 * (1.4 * (1.22 * (x * x)).sin()).cos());
        check(2, |x| 1.35 * (1.9 * (0.97 * x).tan()).sin());
        check(0, |x| 1.1 * (2.1 * (0.87 * x).sin()).tan());
    }

    #[test]
    fn a_bad_sign_on_a_regular_row_is_not_hidden_by_a_pole() {
        let x = sample(2, 0., 8.);
        let mut y = x.col_iter(2).map(|t| 1.35 * (1.9 * (0.97 * t).sin()).tan()).collect::<Vec<_>>();
        assert!(propose(&x, &y).is_some());
        let i = y.iter().position(|v| (0.1..0.5).contains(&v.abs())).unwrap();
        y[i] = -y[i];
        assert!(propose(&x, &y).is_none());
    }

    fn draw(seed: u64, span: f64) -> Mat {
        Mat::from_vec(320, 1, Generator::new(seed).uniform_vec(-span, span, 320))
    }

    #[test]
    fn compressed_and_folded_carriers_extrapolate_through_new_periods() {
        let train = draw(42, 7.);
        let test = Columns::new(&draw(838, 12.));
        for law in [
            "-1.73*sin(0.73*cos(x0*(1.9-0.8*tan(1.43*x0))))",
            "2.13*sin(2.93*cos(x0*(-1.15+1.23*tan(2.34*x0))))",
            "-0.91*cos(2.17*cos(x0*(1.43-1.11*sin(1.76*x0))))",
        ] {
            let truth = parse(law).unwrap();
            let y = Columns::new(&train).eval(&truth);
            let expr = propose(&train, &y).unwrap_or_else(|| panic!("lost {law}"));
            let error = fvu(&test.eval(&expr), &test.eval(&truth)).unwrap();
            assert!(error < 1e-21, "{law} -> {expr}, FVU {error}");
        }
    }

    #[test]
    fn a_bad_sign_next_to_a_pole_vetoes_a_local_fit() {
        let mut x = draw(42, 7.);
        x[(0, 0)] = FRAC_PI_2 / 1.43 + 1e-5;
        let truth = parse("-1.73*sin(0.73*cos(x0*(1.9-0.8*tan(1.43*x0))))").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        assert!(propose(&x, &y).is_some());
        y[0] = -y[0];
        assert!(propose(&x, &y).is_none());
    }

    fn transfer(width: f64, dims: usize, law: impl Fn(&[f64]) -> f64) {
        let draw = |seed, span: f64| {
            let sample = Generator::new(seed).uniform_vec(-span, span, 1200 * dims);
            let mut rows = Vec::new();
            let mut values = Vec::new();
            for row in sample.chunks_exact(dims) {
                let v = law(row);
                if v.is_finite() {
                    rows.extend_from_slice(row);
                    values.push(v);
                    if values.len() == 480 {
                        break;
                    }
                }
            }
            (Mat::from_vec(values.len(), dims, rows), values)
        };
        let (x, mut y) = draw(731, width);
        let expr = propose(&x, &y).unwrap();
        let (other, truth) = draw(192, 1.8 * width);
        let predicted = Columns::new(&other).eval(&expr);
        let error = fvu(&predicted, &truth).unwrap();
        assert!(error < 1e-19, "{expr}, FVU {error}");
        y[13] += 0.1;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn support_edges_can_be_reversed() {
        transfer(7., 1, |r| r[0] * (1.3 - 0.72 * (-2.43 * (2.31 * r[0]).tan()).sin().ln()));
    }

    #[test]
    fn inner_reversal_before_the_first_outer_turn() {
        transfer(8., 1, |r| 2.4 - 0.83 * (r[0] * (0.67 * r[0] + 1.23 * (3.88 * r[0]).sin())).sin());
    }

    #[test]
    fn unrelated_axes_do_not_change_the_phase_space() {
        transfer(7., 4, |r| r[2] * (1.61 - 1.83 * (1.93 * (1.51 * r[2]).tan()).sin().ln()));
        transfer(9., 4, |r| 1.87 * r[3] + 0.96 * (1.25 * (-1.84 * r[1]).exp() + 2.71 * (1.92 * r[1]).cos()).sin());
    }

    #[test]
    fn decreasing_clock_with_shifted_trend() {
        transfer(9., 2, |r| -1.72 * r[1] + 0.31 + 1.87 * (1.43 * (-1.91 * r[0]).exp() + 2.96 * (1.82 * r[0]).cos()).sin());
    }

    #[test]
    fn odd_modulator_at_exponentially_large_windings() {
        let rate = 7_f64.sqrt();
        let gain = 2_f64.sqrt();
        transfer(9., 2, |r| 2.26 * r[0] - 1.17 * (gain * (rate * r[1]).exp() + 1.94 * (2.31 * r[1]).sin()).sin());
    }

    #[test]
    fn reflected_arcs_extrapolate_through_an_interior_pole() {
        let train = draw(147, 2.8);
        let other = draw(193, 4.5);
        let f = |x: f64| 1.27 * (0.84 * (2.31 / (x + 0.39) - 0.76).cos() + 0.25).sin() - 0.8;
        let y = train.col_iter(0).map(f).collect::<Vec<_>>();
        let law = propose(&train, &y).unwrap();
        let truth = other.col_iter(0).map(f).collect::<Vec<_>>();
        assert!(fvu(&values(&law, &other), &truth).unwrap() < 1e-18, "{law}");
    }

    #[test]
    fn held_shift_survives_new_exponential_windings() {
        let train = draw(139, 7.);
        let other = draw(321, 10.);
        for sign in [1., -1.] {
            let f = |x: f64| 1.35 * x + 1.65 * (sign * 1.83 * x - 0.73).exp().tan();
            let y = train.col_iter(0).map(f).collect::<Vec<_>>();
            let law = propose(&train, &y).unwrap();
            let saved = parse(&format!("{law:#}")).unwrap();
            let truth = other.col_iter(0).map(f).collect::<Vec<_>>();
            assert!(fvu(&values(&saved, &other), &truth).unwrap() < 1e-20, "{law}");
        }
    }

    #[test]
    fn duplicate_samples_are_not_independent_phase_evidence() {
        let x = draw(79, 6.);
        let x = Mat::from_fn(480, 1, |i, _| x[(i % 240, 0)]);
        let f = |x: f64| 1.19 * (0.32 * x * x - 0.75 * x + 0.48).sin() - 0.19;
        let mut y = x.col_iter(0).map(f).collect::<Vec<_>>();
        let law = propose(&x, &y).unwrap();
        let other = draw(226, 11.);
        let truth = other.col_iter(0).map(f).collect::<Vec<_>>();
        assert!(fvu(&values(&law, &other), &truth).unwrap() < 1e-20);
        y[241] += 0.2;
        assert!(propose(&x, &y).is_none());
    }
}

#[cfg(test)]
mod tails {
    use super::*;
    use eqfind_core::{
        Columns,
        check::{fvu, predict},
    };
    use eqfind_npyrand::Generator;

    fn transfer(x: Mat, fresh: Mat, signal: impl Fn(&[f64]) -> f64) {
        let mut y: Vec<_> = x.row_iter().map(&signal).collect();
        let law = propose(&x, &y).unwrap();
        let expected: Vec<_> = fresh.row_iter().map(signal).collect();
        let pred = Columns::new(&fresh).eval(&law);
        assert!(fvu(&pred, &expected).unwrap() < 1e-21, "{law}");
        let saved = eqfind_core::expr::parse(&law.to_string()).unwrap();
        assert_eq!(predict(&saved, &Columns::new(&fresh)).unwrap(), pred);
        let last = y.last_mut().unwrap();
        *last = -*last;
        assert!(propose(&x, &y).is_none());
    }
    #[test]
    fn reverse_clock_with_signed_background_and_irrelevant_axes() {
        let mut rng = Generator::new(73);
        let x = Mat::from_vec(384, 3, rng.uniform_vec(-5.3, 9.5, 384 * 3));
        let fresh = Mat::from_vec(128, 3, rng.uniform_vec(-6.1, 10.7, 128 * 3));
        transfer(x, fresh, |r| {
            let t = r[1];
            -2.17 * (2.4 * t).sin() - 3.11 * (1.35 * (1.04 * (-1.95 * t).exp()).tan()).tan()
        });
    }
}
