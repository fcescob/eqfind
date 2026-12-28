//! Balance a signed response against an exponential trend. On the informative
//! band use log magnitudes for the trend only. The remainder is a signed,
//! projective regression: z = y exp(-r·x),  z D(x) = N(x). In particular a
//! pole, a change of sign, or a zero need not look like noise in log space.
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, norm};
use eqfind_core::{Expr, Fun, Mat, Node, values};

mod ladder;
mod pencil;
mod residual;

// Keep the subtraction inside the product. Distributing r over x - x₀
// would let exp lift exp(-r x₀) out as a constant, even when it rounds
// to zero and exp(r x) overflows.
fn centered_product(r: f64, x: Expr, origin: f64) -> Expr {
    Expr::raw(Node::Mul([constant(r), x - Expr::float(origin)].into()))
}

fn times_exp(amplitude: Expr, index: Expr) -> Expr {
    if let Node::Add(terms) = index.node()
        && terms.first().is_some_and(|c| c.is_num() && c.to_f64().abs() > 100.)
    {
        let exponential = Expr::raw(Node::Fun(Fun::Exp, index));
        if amplitude.is_one() { exponential } else { Expr::raw(Node::Mul([amplitude, exponential].into())) }
    } else {
        amplitude * index.exp()
    }
}

const DIM: usize = 12;
const ROWS: usize = 144;
const WIDTH: usize = 80;
const SPARSE: usize = 6;

type Rate = [f64; DIM];

#[derive(Clone, Copy, PartialEq)]
enum Atom {
    One,
    X(usize),
    Inv(usize),
    Root(usize),
    Log(usize),
    Sin(usize),
    Cos(usize),
    Tan(usize),
    Exp(i8),
    Transport(usize, usize),
    Power([u8; 4]),
}
use Atom::*;

impl Atom {
    fn value(self, x: &[f64], rate: f64) -> f64 {
        match self {
            One => 1.,
            X(j) => x[j],
            Inv(j) => 1. / x[j],
            Root(j) => x[j].sqrt(),
            Log(j) => x[j].abs().ln(),
            Sin(j) => x[j].sin(),
            Cos(j) => x[j].cos(),
            Tan(j) => x[j].tan(),
            Exp(k) => (rate * f64::from(k)).exp(),
            Transport(i, j) => (x[i] / x[j]).exp(),
            Power(p) => p.into_iter().zip(x).map(|(e, x)| x.powi(i32::from(e))).product(),
        }
    }

    fn expr(self, rate: &Expr) -> Expr {
        let x = Expr::sym;
        match self {
            One => Expr::one(),
            X(j) => x(j),
            Inv(j) => x(j).recip(),
            Root(j) => x(j).sqrt(),
            Log(j) => x(j).abs().log(),
            Sin(j) => x(j).sin(),
            Cos(j) => x(j).cos(),
            Tan(j) => x(j).tan(),
            Exp(k) => (Expr::int(k.into()) * rate.clone()).exp(),
            Transport(i, j) => (x(i) / x(j)).exp(),
            Power(p) => p.into_iter().enumerate().filter(|&(_, e)| e > 0).fold(Expr::one(), |a, (i, e)| a * x(i).powi(e.into())),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Channel {
    Main,
    Tilt,
    Response,
}
use Channel::*;

#[derive(Clone, Copy)]
struct Term(Atom, Atom, Channel);

const RHS: Term = Term(One, One, Response);

impl Term {
    fn expr(self, rate: &Expr) -> Expr {
        self.0.expr(rate) * self.1.expr(rate)
    }
}

// Incremental, column-equilibrated QR. The last column can be used as a
// right hand side without disturbing the common subspace. Branches rewind
// only the rank, not the backing storage or the orthogonalization work.
struct Span {
    q: Vec<f64>,
    r: Vec<f64>,
    n: usize,
    rank: usize,
    names: [Term; WIDTH],
    scales: [f64; WIDTH],
}

impl Span {
    fn new(n: usize, width: usize) -> Self {
        let p = width.min(n);
        Self { q: vec![0.; n * p], r: vec![0.; p * WIDTH], n, rank: 0, names: [Term(One, One, Main); WIDTH], scales: [0.; WIDTH] }
    }

    fn room(&self) -> bool {
        self.rank + 1 < self.r.len() / WIDTH && self.rank + 4 < self.n
    }

    fn work(&mut self) -> &mut [f64] {
        &mut self.q[self.n * self.rank..][..self.n]
    }

    fn project(&mut self, term: Term) -> f64 {
        let j = self.rank;
        let (cols, tail) = self.q.split_at_mut(j * self.n);
        let v = &mut tail[..self.n];
        let scale = norm(v);
        if !scale.is_normal() {
            return f64::INFINITY;
        }
        self.names[j] = term;
        self.scales[j] = scale;
        let r = &mut self.r[j * WIDTH..][..=j];
        for a in v.iter_mut() {
            *a /= scale;
        }
        for (c, a) in cols.chunks_exact(self.n).zip(r.iter_mut()) {
            *a = dot(c, v);
            axpy(-*a, c, v);
        }
        let mut d = norm(v);
        // A narrow range on a large offset loses orthogonality against the
        // intercept. Restore it before normalizing the small difference.
        if (1e-9..1e-3).contains(&d) {
            for (c, a) in cols.chunks_exact(self.n).zip(r.iter_mut()) {
                let correction = dot(c, v);
                *a += correction;
                axpy(-correction, c, v);
            }
            d = norm(v);
        }
        r[j] = d;
        if d > 1e-15 {
            for a in v {
                *a /= d;
            }
        }
        d
    }

    fn insert(&mut self, term: Term) {
        if (1e-9..=1.001).contains(&self.project(term)) {
            self.rank += 1;
        }
    }

    // Solve the triangular system in normalized units before undoing the
    // equilibration. This makes sparsity decisions independent of units.
    fn weights(&self) -> [f64; WIDTH] {
        let p = self.rank;
        let mut b = [0.; WIDTH];
        b[..p].copy_from_slice(&self.r[p * WIDTH..][..p]);
        for j in (0..p).rev() {
            let col = &self.r[j * WIDTH..];
            b[j] /= col[j];
            axpy(-b[j], &col[..j], &mut b[..j]);
        }
        b
    }
}

struct Sample<'a> {
    x: &'a Mat,
    y: &'a [f64],
    rows: Vec<usize>,
    log_y: Vec<f64>,
    spread: [f64; DIM],
    log_ss: f64,
}

impl<'a> Sample<'a> {
    fn power(&self, i: usize, power: Expr, sign: &mut f64) -> Expr {
        let mut base = Expr::sym(i);
        if let Some(k) = power.as_int() {
            if k % 2 != 0 {
                *sign *= self.x[(self.rows[0], i)].signum();
            }
        } else {
            base = base.abs();
        }
        base.pow(&power)
    }

    fn new(x: &'a Mat, y: &'a [f64], min_ratio: f64) -> Option<Self> {
        if !(1..=DIM).contains(&x.cols()) || y.len() != x.rows() {
            return None;
        }
        let mut rows = Vec::with_capacity(y.len());
        let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
        // Logarithms of subnormals carry progressively fewer bits. They
        // still constrain the result, but should not determine its rate.
        for (i, v) in y.iter().enumerate() {
            let a = v.abs();
            if !a.is_finite() {
                return None;
            }
            if a < f64::MIN_POSITIVE {
                continue;
            }
            rows.push(i);
            lo = lo.min(a);
            hi = hi.max(a);
        }
        if rows.len() < 12 || hi <= lo || hi < min_ratio * lo {
            return None;
        }
        if rows.len() > ROWS {
            // Preserve a broad pilot and include the strongly amplified end.
            // A second component can be visible on just a few of these rows.
            rows[ROWS - 16..].select_nth_unstable_by(16, |&i, &j| y[j].abs().total_cmp(&y[i].abs()));
            rows.truncate(ROWS);
        }
        let log_y: Vec<_> = rows.iter().map(|&i| y[i].abs().ln()).collect();
        let mean = log_y.iter().sum::<f64>() / rows.len() as f64;
        let log_ss = log_y.iter().map(|v| (v - mean).powi(2)).sum();
        let mut spread = [0.; DIM];
        for (j, s) in spread.iter_mut().enumerate().take(x.cols()) {
            let (mut l, mut h) = (f64::INFINITY, f64::NEG_INFINITY);
            for &i in &rows {
                l = l.min(x[(i, j)]);
                h = h.max(x[(i, j)]);
            }
            *s = h - l;
        }
        Some(Self { x, y, rows, log_y, spread, log_ss })
    }

    fn verify(&self, expr: Expr) -> Option<Expr> {
        let predicted = values(&expr, self.x);
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for (&p, &y) in predicted.iter().zip(self.y) {
            if !p.is_finite() || (y != 0. && (p == 0. || p.signum() != y.signum())) {
                return None;
            }
            let error = (p - y).abs();
            // Products with a subnormal factor may have rounded to zero
            // before multiplication. Never waive either the sign test or
            // the overall error bound, even in this band.
            let roundoff = if y == 0. { 1e-293 } else { 3e-8 * y.abs().max(f64::MIN_POSITIVE) };
            if error > roundoff {
                return None;
            }
            worst = worst.max(error);
            scale = scale.max(y.abs());
        }
        (worst <= 2e-10 * scale).then_some(expr)
    }

    fn add_logs(&self, qr: &mut Span) {
        for j in 0..self.x.cols() {
            if qr.room() && self.spread[j] > 0. {
                for (u, &i) in qr.work().iter_mut().zip(&self.rows) {
                    *u = self.x[(i, j)].abs().ln();
                }
                qr.insert(Term(Log(j), One, Main));
            }
        }
    }

    fn log_law(&self, qr: &Span, lift: Option<&Rate>) -> Option<Expr> {
        let b = qr.weights();
        let mut index = Vec::new();
        let mut amplitude = Expr::one();
        let mut sign = self.y[self.rows[0]].signum();
        for (j, &v) in b.iter().take(qr.rank).enumerate() {
            if v.abs() < 1e-11 {
                continue;
            }
            let a = v * qr.scales[qr.rank] / qr.scales[j];
            if !a.is_finite() {
                return None;
            }
            match qr.names[j].0 {
                One if j == 0 => index.push(Expr::float(a)),
                One => {
                    let mut m = constant(a);
                    for (i, &e) in lift?.iter().enumerate() {
                        if e != 0. {
                            m = m * Expr::sym(i).abs().pow(&constant(e));
                        }
                    }
                    index.push(m);
                }
                X(i) => index.push(constant(a) * Expr::sym(i)),
                Log(i) => amplitude = amplitude * self.power(i, constant(a), &mut sign),
                _ => unreachable!(),
            }
        }
        if !index.iter().any(Expr::has_symbols) {
            return None;
        }
        self.verify(times_exp(constant(sign) * amplitude, Expr::sum(index)))
    }

    // When one exponential dominates, elasticity of |log |y|| estimates
    // the powers in its argument. Project both log-amplitude and offset out
    // of the estimate before Newton steps on those powers. No product grid.
    fn elasticity(&self, qr: &mut Span) -> Option<Expr> {
        if self.log_ss < 4. * self.rows.len() as f64 {
            return None;
        }
        qr.rank = 0;
        qr.work().fill(1.);
        qr.insert(Term(One, One, Main));
        self.add_logs(qr);
        let base = qr.rank;
        for (u, &w) in qr.work().iter_mut().zip(&self.log_y) {
            *u = w.abs().ln();
        }
        if !qr.room() || qr.project(RHS) > 0.1 {
            return None;
        }
        let mut power = [0.; DIM];
        for (k, &v) in qr.weights().iter().enumerate().take(base).skip(1) {
            let Log(i) = qr.names[k].0 else { unreachable!() };
            let e = v * qr.scales[base] / qr.scales[k];
            let half = (e * 2.).round() * 0.5;
            power[i] = if (e - half).abs() < 0.1 { half } else { e };
        }
        let mut m = [0.; ROWS];
        let mut previous = f64::INFINITY;
        for _ in 0..7 {
            qr.rank = base;
            for (v, &i) in m.iter_mut().zip(&self.rows) {
                let mut t = 0.;
                for (&e, &x) in power.iter().zip(self.x.row(i)) {
                    if e != 0. {
                        t += e * x.abs().ln();
                    }
                }
                *v = t.exp();
            }
            qr.work().copy_from_slice(&m[..self.rows.len()]);
            qr.insert(Term(One, One, Main));
            if qr.rank == base {
                return None;
            }
            qr.work().copy_from_slice(&self.log_y);
            let err = qr.project(RHS);
            if err < 1e-12 {
                return self.log_law(qr, Some(&power));
            }
            if err > 0.04 || err >= 0.85 * previous {
                return None;
            }
            previous = err;
            for (j, &e) in power.iter().enumerate() {
                if e == 0. || !qr.room() {
                    continue;
                }
                for ((u, &v), &i) in qr.work().iter_mut().zip(&m).zip(&self.rows) {
                    *u = v * self.x[(i, j)].abs().ln();
                }
                qr.insert(Term(Log(j), One, Tilt));
            }
            qr.work().copy_from_slice(&self.log_y);
            if qr.project(RHS) > 0.5 * err {
                return None;
            }
            let beta = qr.weights();
            for (j, &v) in beta.iter().enumerate().take(qr.rank).skip(base + 1) {
                let Log(i) = qr.names[j].0 else { unreachable!() };
                let step = v / beta[base] * (qr.scales[base] / qr.scales[j]);
                if step.abs() > 0.75 {
                    return None;
                }
                power[i] += step;
            }
        }
        None
    }

    fn log_seed(qr: &Span) -> (Rate, Atom) {
        let mut rate = [0.; DIM];
        let mut carrier = One;
        let mut best = 0.5;
        for (j, &v) in qr.weights()[..qr.rank].iter().enumerate() {
            let a = v * qr.scales[qr.rank] / qr.scales[j];
            match qr.names[j].0 {
                X(i) => rate[i] = a,
                Log(i) if a > best => {
                    carrier = X(i);
                    best = a;
                }
                _ => {}
            }
        }
        (rate, carrier)
    }

    fn active(&self, mut rate: Rate) -> Option<(Rate, usize)> {
        let mut best = 0;
        let mut strength = 0.;
        for (j, &b) in rate[..self.x.cols()].iter().enumerate() {
            let size = b.abs() * self.spread[j];
            if size > strength {
                best = j;
                strength = size;
            }
        }
        if strength < 1. || !strength.is_finite() {
            return None;
        }
        for (b, &s) in rate.iter_mut().zip(&self.spread) {
            if b.abs() * s < 0.04 * strength {
                *b = 0.;
            }
        }
        Some((rate, best))
    }

    fn trend(&self, qr: &mut Span) -> (Rate, Atom, Option<Expr>) {
        qr.work().fill(1.);
        qr.insert(Term(One, One, Main));
        for j in 0..self.x.cols() {
            if qr.room() && self.spread[j] > 0. {
                for (u, &i) in qr.work().iter_mut().zip(&self.rows) {
                    *u = self.x[(i, j)];
                }
                qr.insert(Term(X(j), One, Main));
            }
        }
        let mut rate = [0.; DIM];
        for lifted in [false, true] {
            if lifted {
                self.add_logs(qr);
            }
            qr.work().copy_from_slice(&self.log_y);
            let miss = qr.project(RHS);
            if !lifted {
                rate = Self::log_seed(qr).0;
            }
            if miss < 1e-12
                && let Some(expr) = self.log_law(qr, None)
            {
                return (rate, One, Some(expr));
            }
        }
        let carrier = if self.log_ss > 4. * self.rows.len() as f64 { Self::log_seed(qr).1 } else { One };
        (rate, carrier, self.elasticity(qr))
    }
}

struct Balance<'a> {
    sample: &'a Sample<'a>,
    rate: Rate,
    centered: bool,
    eta: [f64; ROWS],
    z: [f64; ROWS],
    carrier: Atom,
    tilt: (Atom, f64),
    gain: [f64; ROWS],
    strong: bool,
    n: usize,
}

impl<'a> Balance<'a> {
    fn new(sample: &'a Sample<'a>, rate: Rate) -> Option<Self> {
        let origin = sample.x.row(sample.rows[0]);
        let offset = sample.log_y[0] - dot(origin, &rate[..sample.x.cols()]);
        // Rebase if the raw exponent would exceed the dynamic range. Keep
        // the original scale when possible so that exact prefactors survive.
        let centered = offset.abs() > 100.;
        let mut fit = Self { sample, rate, centered, eta: [0.; ROWS], z: [0.; ROWS], carrier: One, n: 0, tilt: (One, 0.), gain: [1.; ROWS], strong: false };
        let mut ss = 0.;
        let mut sum = 0.;
        for (r, &i) in sample.rows.iter().enumerate() {
            let x = sample.x.row(i);
            let t = if centered {
                sample.log_y[0] + x.iter().zip(origin).zip(&rate).map(|((&a, &b), &r)| (a - b) * r).sum::<f64>()
            } else {
                dot(x, &rate[..sample.x.cols()])
            };
            let v = sample.log_y[r] - t;
            if !(-300.0..300.).contains(&v) {
                return None;
            }
            // Divide by the actual rounded exponential near underflow.
            // For a normal response this can undo a subnormal factor exactly.
            if t < f64::MIN_POSITIVE.ln() - 10. {
                continue;
            }
            fit.n += 1;
            fit.eta[r] = t;
            fit.z[r] = if t < 709. { sample.y[i] / t.exp() } else { v.exp().copysign(sample.y[i]) };
            sum += v;
            ss += v * v;
        }
        let n = fit.n as f64;
        let residual = ss - sum * sum / n;
        fit.strong = residual < 0.5 * sample.log_ss;
        (fit.n >= 10 && residual < (16. * n).min(1.1 * sample.log_ss)).then_some(fit)
    }

    fn fill(&self, qr: &mut Span, term: Term) {
        if matches!(term, Term(One, One, Response)) {
            let n = qr.n;
            qr.work().copy_from_slice(&self.z[..n]);
            return;
        }
        let Term(a, b, channel) = term;
        for (k, (u, &i)) in qr.work().iter_mut().zip(&self.sample.rows).enumerate() {
            if self.z[k] == 0. {
                *u = 0.;
                continue;
            }
            let x = self.sample.x.row(i);
            let t = self.eta[k];
            let lhs = match channel {
                Response => self.z[k],
                Main => self.carrier.value(x, t),
                Tilt => self.gain[k],
            };
            *u = lhs * a.value(x, t) * b.value(x, t);
        }
    }

    fn add(&self, qr: &mut Span, a: Atom, b: Atom) {
        if qr.room() {
            let term = Term(a, b, Main);
            self.fill(qr, term);
            qr.insert(term);
        }
    }

    // All columns in this block share the same nonlinear evaluations.
    fn affine_block(&self, qr: &mut Span, a: Atom, channel: Channel) {
        if !qr.room() {
            return;
        }
        let term = Term(a, One, channel);
        self.fill(qr, term);
        let mut factor = [0.; ROWS];
        factor[..qr.n].copy_from_slice(qr.work());
        qr.insert(term);
        for j in 0..self.sample.x.cols() {
            if !qr.room() {
                break;
            }
            for ((u, &v), &i) in qr.work().iter_mut().zip(&factor).zip(&self.sample.rows) {
                *u = v * self.sample.x[(i, j)];
            }
            qr.insert(Term(a, X(j), channel));
        }
    }

    // A dense solve on a narrow band may contain nearly cancelling nuisance
    // columns. Refit the few contributing columns without their neighbours.
    fn recover(&self, qr: &Span, den: Term) -> Option<Expr> {
        let b = qr.weights();
        let mut order = [0; WIDTH];
        for (i, j) in order[..qr.rank].iter_mut().enumerate() {
            *j = i;
        }
        order[..qr.rank].sort_unstable_by(|&i, &j| b[j].abs().total_cmp(&b[i].abs()));
        let limit = if self.tilt.0 != One { 2 * SPARSE } else { SPARSE };
        let mut reduced = Span::new(qr.n, limit + 1);
        let mut numerator = false;
        let mut err = f64::INFINITY;
        for &j in order[..qr.rank].iter().take(limit.min(self.n / 3)) {
            if b[j].abs() < 1e-12 {
                break;
            }
            let term = qr.names[j];
            numerator |= term.2 != Response;
            self.fill(&mut reduced, term);
            reduced.insert(term);
            self.fill(&mut reduced, den);
            err = reduced.project(den);
            if err < 2e-13 {
                break;
            }
        }
        if !numerator || err > 2e-13 {
            return None;
        }
        // Inspect contributions again after removing the ill-conditioned
        // part of the design. A weak column can precede a genuine small
        // signal in the first ordering.
        let mut beta = reduced.weights();
        let mut size = reduced.rank;
        if beta[..size].iter().any(|a| a.abs() < 1e-7) {
            let mut active = [RHS; 2 * SPARSE];
            active[..size].copy_from_slice(&reduced.names[..size]);
            let mut trial = Span::new(qr.n, size + 1);
            for j in (0..size).rev() {
                if beta[j].abs() >= 1e-7 {
                    continue;
                }
                trial.rank = 0;
                for (i, &t) in active[..size].iter().enumerate() {
                    if i != j {
                        self.fill(&mut trial, t);
                        trial.insert(t);
                    }
                }
                self.fill(&mut trial, den);
                let without = trial.project(den);
                if without < 2e-13 {
                    size -= 1;
                    active.swap(j, size);
                    std::mem::swap(&mut trial, &mut reduced);
                } else if without < err * 8. {
                    // This term is not resolved above the model residual.
                    return None;
                }
            }
            beta = reduced.weights();
        }
        let mut bias = if self.centered { self.sample.log_y[0] } else { 0. };
        let mut terms = Vec::new();
        for (j, &v) in self.rate[..self.sample.x.cols()].iter().enumerate() {
            if v.abs() * self.sample.spread[j] > 1e-13 {
                terms.push(if self.centered { centered_product(v, Expr::sym(j), self.sample.x[(self.sample.rows[0], j)]) } else { constant(v) * Expr::sym(j) });
            } else if v != 0. && !self.centered {
                bias += v * self.sample.x[(self.sample.rows[0], j)];
            }
        }
        if bias.abs() > 1e-13 {
            terms.push(Expr::float(bias));
        }
        let rate = Expr::sum(terms);
        let mut num = Vec::new();
        let mut tilted = Vec::new();
        let mut denom = vec![den.expr(&rate)];
        let coefficient = |j| beta[j] * reduced.scales[reduced.rank] / reduced.scales[j];
        let common = coefficient(0).abs();
        let shared = if common.is_normal() && (0..reduced.rank).all(|j| reduced.names[j].2 == Main && (coefficient(j).abs() - common).abs() < 1e-12 * common) {
            common
        } else {
            1.
        };
        for (j, &v) in beta[..reduced.rank].iter().enumerate() {
            let mut c = coefficient(j) / shared;
            if !c.is_finite() {
                return None;
            }
            // Round a weak coefficient only when its effect in the
            // equilibrated model is below the solve tolerance.
            if c != 0. && (v * (1. - c.round() / c)).abs() < 2e-13 {
                c = c.round();
            }
            let t = reduced.names[j];
            let a = constant(c) * t.expr(&rate);
            match t.2 {
                Main => num.push(a),
                Tilt => tilted.push(a),
                Response => denom.push(-a),
            }
        }
        let mut amp = constant(shared) * self.carrier.expr(&rate) * Expr::sum(num);
        if !tilted.is_empty() {
            let g = constant(self.tilt.1) * self.tilt.0.expr(&rate);
            amp = amp + g.exp() * Expr::sum(tilted);
        }
        self.sample.verify(times_exp(amp / Expr::sum(denom), rate))
    }

    fn relation(&self, qr: &mut Span, divisor: Atom) -> Option<Expr> {
        let den = Term(divisor, One, Response);
        self.fill(qr, den);
        let err = qr.project(den);
        if err < 2e-9 { self.recover(qr, den) } else { None }
    }

    fn rational(&self, qr: &mut Span, lift: fn(usize) -> Atom) -> Option<Expr> {
        let d = self.sample.x.cols();
        let old = qr.rank;
        for a in std::iter::once(One).chain((0..d).map(X)).chain((0..d).map(lift)) {
            if !qr.room() {
                break;
            }
            let den = Term(a, One, Response);
            self.fill(qr, den);
            let err = qr.project(den);
            if err < 2e-9
                && let Some(e) = self.recover(qr, den)
            {
                return Some(e);
            }
            if (1e-9..=1.001).contains(&err) {
                qr.rank += 1;
            }
        }
        qr.rank = old;
        // A transient in the denominator is the dual of an additive
        // background. Fit it with the original z as the right hand side;
        // the transient columns themselves can be nearly zero everywhere.
        self.affine_block(qr, Exp(1), Response);
        if let Some(e) = self.relation(qr, One) {
            return Some(e);
        }
        qr.rank = old;
        None
    }

    // A coherent component of the signed amplitude can hide a second
    // exponential. In z = f P + exp(k g) Q, eliminate both linear blocks,
    // then choose g by the angle of its projected tangent with the residual.
    // There is one nonlinear fit, not a fit per candidate coordinate.
    fn modulate(&mut self, qr: &mut Span) -> Option<Expr> {
        let d = self.sample.x.cols();
        if d > 5 || self.n < 8 * (d + 1) || self.sample.log_ss < self.n as f64 {
            return None;
        }
        let n = qr.n;
        let mean = self.z[..n].iter().sum::<f64>() / self.n as f64;
        let mut centered = [0.; ROWS];
        for (u, &z) in centered.iter_mut().zip(&self.z) {
            if z != 0. {
                *u = z - mean;
            }
        }
        let coordinates = || (0..d).flat_map(|j| [X(j), Inv(j), Log(j), Sin(j), Cos(j)]);
        let mut best = norm(&centered[..n]) * 0.9;
        let mut phase = One;
        for f in coordinates() {
            let mut sum = 0.;
            for (k, (&i, u)) in self.sample.rows.iter().zip(qr.work()).enumerate() {
                *u = if self.z[k] == 0. { 0. } else { f.value(self.sample.x.row(i), self.eta[k]) };
                sum += *u;
            }
            let w = qr.work();
            let len = (dot(w, w) - sum * sum / self.n as f64).sqrt();
            let score = dot(w, &centered[..n]).abs() / len;
            if len.is_normal() && score > best {
                best = score;
                phase = f;
            }
        }
        if phase == One {
            return None;
        }
        self.carrier = phase;
        let mut previous = f64::INFINITY;
        for _ in 0..6 {
            qr.rank = 0;
            for group in [Main, Tilt] {
                let columns = std::iter::once((One, One))
                    .chain(std::iter::once((Exp(-1), One)))
                    .chain((0..d).flat_map(|i| [(X(i), One), (Root(i), One), (Exp(-1), X(i))]));
                for (a, b) in columns {
                    let term = Term(a, b, group);
                    self.fill(qr, term);
                    qr.insert(term);
                }
            }
            self.fill(qr, RHS);
            let miss = qr.project(RHS);
            if miss < 2e-13 {
                return self.recover(qr, RHS);
            }
            if miss > 0.2 || miss >= previous * 0.8 {
                return None;
            }
            previous = miss;
            let mut residual = [0.; ROWS];
            residual[..n].copy_from_slice(qr.work());
            let mut tangent = [0.; ROWS];
            let b = qr.weights();
            for (j, &v) in b.iter().take(qr.rank).enumerate() {
                let term = qr.names[j];
                if term.2 == Tilt {
                    self.fill(qr, term);
                    axpy(v / qr.scales[j], qr.work(), &mut tangent[..n]);
                }
            }
            let mut top = 0.9;
            let mut update = None;
            for g in coordinates().filter(|&g| self.tilt.0 == One || self.tilt.0 == g) {
                for (k, (&i, u)) in self.sample.rows.iter().zip(qr.work()).enumerate() {
                    *u = tangent[k] * g.value(self.sample.x.row(i), self.eta[k]);
                }
                let len = qr.project(RHS);
                if !(1e-9..=1.001).contains(&len) {
                    continue;
                }
                let corr = dot(&residual[..n], qr.work());
                if corr.abs() > top {
                    top = corr.abs();
                    update = Some((g, self.tilt.1 + miss * corr / (len * qr.scales[qr.rank])));
                }
            }
            self.tilt = update?;
            for (k, &i) in self.sample.rows.iter().enumerate() {
                let u = self.tilt.1 * self.tilt.0.value(self.sample.x.row(i), self.eta[k]);
                if !(-40.0..40.).contains(&u) {
                    return None;
                }
                self.gain[k] = u.exp();
            }
        }
        None
    }

    fn solve(&mut self, qr: &mut Span, carrier: Atom) -> Option<Expr> {
        let d = self.sample.x.cols();
        if !self.strong {
            return self.modulate(qr);
        }
        qr.rank = 0;
        self.add(qr, One, One);
        for i in 0..d {
            self.add(qr, X(i), One);
        }
        let affine = qr.rank;
        for f in [Root, Log, Inv] {
            for i in 0..d {
                self.add(qr, f(i), One);
            }
        }
        if let Some(e) = self.rational(qr, Root) {
            return Some(e);
        }
        let base = qr.rank;
        // On a narrow band project the factor directly against the affine
        // span before adding nearly collinear roots and logarithms.
        let short = self.n <= 3 * base;
        for f in [Log, Root, Sin, Cos] {
            for i in 0..d {
                qr.rank = if short { affine } else { base };
                self.affine_block(qr, f(i), Main);
                if let Some(e) = self.relation(qr, One) {
                    return Some(e);
                }
            }
        }
        if short || d > 5 {
            return None;
        }
        // A small unamplified component becomes exp(-r·x) after balancing.
        // Use the same linear basis on each side before extending its degree.
        qr.rank = base;
        for j in 0..base {
            self.add(qr, Exp(-1), qr.names[j].0);
        }
        if let Some(e) = self.relation(qr, One) {
            return Some(e);
        }
        qr.rank = base;
        for i in 0..d {
            for j in 0..=i {
                self.add(qr, X(i), X(j));
                self.add(qr, Inv(i), Inv(j));
            }
        }
        for i in 0..d {
            for j in 0..d {
                if i != j {
                    self.add(qr, X(i), Inv(j));
                }
            }
        }
        if let Some(e) = self.relation(qr, One) {
            return Some(e);
        }
        let common = qr.rank;
        for f in [Log, Sin, Cos, Tan] {
            for i in 0..d {
                qr.rank = common;
                self.affine_block(qr, f(i), Main);
                if let Some(e) = self.relation(qr, One) {
                    return Some(e);
                }
            }
        }
        qr.rank = base;
        for i in 0..d {
            for j in 0..d {
                self.add(qr, Root(i), X(j));
            }
        }
        if let Some(e) = self.relation(qr, One) {
            return Some(e);
        }
        let smooth = qr.rank;
        // A second nearby exponential generally looks like extra curvature
        // in the first. Project its entire affine amplitude off this span.
        for a in [Exp(-1), Exp(1)].into_iter().chain((0..d).flat_map(|i| (0..d).filter(move |&j| i != j).map(move |j| Transport(i, j)))) {
            qr.rank = smooth;
            self.affine_block(qr, a, Main);
            if let Some(e) = self.relation(qr, One) {
                return Some(e);
            }
        }
        // A common amplitude factor can raise the degree of every term
        // in N while leaving D simple. Change the numerator gauge instead
        // of appending the full set of pairwise products to the pencil.
        if carrier != One {
            self.carrier = carrier;
            qr.rank = 0;
            self.add(qr, One, One);
            for j in 0..d {
                self.add(qr, X(j), One);
                self.add(qr, Log(j), One);
            }
            if let Some(e) = self.rational(qr, Log) {
                return Some(e);
            }
            self.carrier = One;
        }
        // Detect a multiplicative phase by its sign, not by extreme values
        // of the amplitude. Retain the original observations in the solve.
        for a in (0..d).flat_map(|i| [Sin(i), Cos(i)]) {
            let agree = self
                .sample
                .rows
                .iter()
                .enumerate()
                .filter(|&(k, &i)| self.z[k] != 0. && self.z[k].signum() == a.value(self.sample.x.row(i), 0.).signum())
                .count();
            if agree.min(self.n - agree) * 8 > self.n {
                continue;
            }
            self.carrier = a;
            qr.rank = 0;
            self.add(qr, One, One);
            for i in 0..d {
                self.add(qr, X(i), One);
                self.add(qr, Root(i), One);
                for j in 0..d {
                    if i != j {
                        self.add(qr, X(i), Inv(j));
                    }
                }
            }
            self.add(qr, Exp(1), One);
            self.add(qr, Exp(-1), One);
            if let Some(e) = self.rational(qr, Root) {
                return Some(e);
            }
        }
        // Complete low-degree subspace in a common half-power gauge.
        if d <= 4 {
            for carrier in std::iter::once(One).chain((0..d).map(Root)) {
                if let Root(j) = carrier
                    && self.sample.rows.iter().any(|&i| self.sample.x[(i, j)] <= 0.)
                {
                    continue;
                }
                self.carrier = carrier;
                qr.rank = 0;
                self.polynomials(qr, [0; 4], 0, 4);
                if let Some(e) = self.relation(qr, One) {
                    return Some(e);
                }
            }
        }
        self.modulate(qr)
    }

    fn polynomials(&self, qr: &mut Span, p: [u8; 4], start: usize, left: usize) {
        self.add(qr, Power(p), One);
        if left > 0 {
            for j in start..self.sample.x.cols() {
                let mut next = p;
                next[j] += 1;
                self.polynomials(qr, next, j, left - 1);
            }
        }
    }

    // Choose one extra factor for a continuous-rate fit. Compare the
    // residualized columns, so a nearly affine factor gets no credit for
    // explaining variation already in the amplitude subspace.
    fn factor(&self, qr: &mut Span) -> Option<Atom> {
        if !self.strong || !qr.room() {
            return None;
        }
        self.fill(qr, RHS);
        if qr.project(RHS) < 1e-7 {
            return None;
        }
        let n = qr.n;
        let mut residual = [0.; ROWS];
        residual[..n].copy_from_slice(qr.work());
        let mut factor = None;
        let mut best = 0.65;
        let d = self.sample.x.cols();
        let mut v = [0.; ROWS];
        for i in 0..d {
            for f in [X(i), Root(i), Log(i), Sin(i), Cos(i)] {
                self.fill(qr, Term(f, One, Main));
                v[..n].copy_from_slice(qr.work());
                if !v[..n].iter().all(|u| u.is_finite()) {
                    continue;
                }
                for j in 0..=d {
                    if j == d {
                        qr.work().copy_from_slice(&v[..n]);
                    } else {
                        for ((u, &a), &r) in qr.work().iter_mut().zip(&v).zip(&self.sample.rows) {
                            *u = a * self.sample.x[(r, j)];
                        }
                    }
                    if !(1e-8..=1.001).contains(&qr.project(RHS)) {
                        continue;
                    }
                    let corr = dot(&residual[..n], qr.work()).abs();
                    if corr > best {
                        best = corr;
                        factor = Some(f);
                    }
                }
            }
        }
        factor
    }
}

enum Model {
    Affine,
    Factored,
    Quotient(Atom),
}

// Variable projection with a signed, linear-in-parameters amplitude. At the
// current rate z(r + dr) = z(r) - diag(z) X dr + O(dr²). Orthogonalizing
// these tangent columns after A eliminates its coefficients at every step.
// Centering the tangent is a change of amplitude scale, not a new parameter.
fn refine(sample: &Sample<'_>, qr: &mut Span, mut rate: Rate, model: Model) -> Option<Expr> {
    let d = sample.x.cols();
    let mut previous = f64::INFINITY;
    let mut factor = One;
    for iteration in 0..10 {
        let mut balanced = Balance::new(sample, rate)?;
        if let Model::Quotient(f) = model {
            balanced.carrier = f;
        }
        qr.rank = 0;
        balanced.add(qr, One, One);
        for i in 0..d {
            balanced.add(qr, X(i), One);
        }
        if matches!(model, Model::Factored) {
            if iteration == 0 {
                factor = balanced.factor(qr)?;
            }
            if matches!(factor, X(_)) && d <= 5 {
                for i in 0..d {
                    for j in 0..=i {
                        balanced.add(qr, X(i), X(j));
                    }
                }
            } else {
                balanced.affine_block(qr, factor, Main);
            }
        }
        let mut numerator = 0;
        if matches!(model, Model::Quotient(_)) {
            for i in 0..d {
                balanced.add(qr, Log(i), One);
            }
            numerator = qr.rank;
            // Fix the *mean* of D to one. No particular atom (including
            // the intercept) needs to have a nonzero coefficient in D.
            for a in (0..d).flat_map(|i| [X(i), Log(i)]) {
                let column = qr.work();
                for (u, &i) in column.iter_mut().zip(&sample.rows) {
                    *u = a.value(sample.x.row(i), 0.);
                }
                let mean = column.iter().sum::<f64>() / column.len() as f64;
                for (u, z) in column.iter_mut().zip(&balanced.z) {
                    *u = (*u - mean) * z;
                }
                qr.insert(Term(a, One, Response));
            }
        }
        let den = RHS;
        balanced.fill(qr, den);
        let miss = qr.project(den);
        let tolerance = if balanced.centered { 2e-15 } else { 2e-13 };
        if miss < tolerance {
            if numerator > 0 {
                qr.rank = numerator;
                return balanced.rational(qr, Log);
            }
            return balanced.recover(qr, den);
        }
        if miss >= previous * 0.95 {
            return None;
        }
        previous = miss;
        let p = qr.rank;
        // For a moving divisor the tangent is z D X, not z X. Reconstruct
        // z D from the fitted numerator plus the current residual.
        let mut projected = [0.; ROWS];
        let tangent = if numerator > 0 {
            let b = qr.weights();
            let n = qr.n;
            axpy(miss * qr.scales[p], qr.work(), &mut projected[..n]);
            for (j, &v) in b[..numerator].iter().enumerate() {
                balanced.fill(qr, qr.names[j]);
                let a = v * qr.scales[p] / qr.scales[j];
                axpy(a, qr.work(), &mut projected[..n]);
            }
            &projected
        } else {
            &balanced.z
        };
        for (j, &r) in rate[..d].iter().enumerate() {
            if r == 0. || !qr.room() {
                continue;
            }
            let center = sample.x[(sample.rows[0], j)];
            for (k, (&i, u)) in sample.rows.iter().zip(qr.work()).enumerate() {
                *u = (sample.x[(i, j)] - center) * tangent[k];
            }
            qr.insert(Term(X(j), One, Tilt));
        }
        balanced.fill(qr, den);
        if qr.project(den) > miss * 0.85 {
            return None;
        }
        let delta = qr.weights();
        for (j, &v) in delta.iter().enumerate().take(qr.rank).skip(p) {
            let X(i) = qr.names[j].0 else { unreachable!() };
            let step = v * qr.scales[qr.rank] / qr.scales[j];
            if step.abs() * sample.spread[i] > 4. {
                return None;
            }
            rate[i] += step;
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let sample = Sample::new(x, y, 1.25)?;
    let mut qr = Span::new(sample.rows.len(), WIDTH);
    let (slopes, carrier, exact) = sample.trend(&mut qr);
    if exact.is_some() {
        return exact;
    }
    let (active, best) = sample.active(slopes)?;
    if let Some(law) = ladder::propose(&sample, &mut qr, best, slopes[best]) {
        return Some(law);
    }
    let rounded = slopes.map(f64::round);
    let mut single = [0.; DIM];
    single[best] = slopes[best].round();
    for rate in [single, rounded] {
        if rate.iter().any(|&v| v != 0.)
            && let Some(mut balanced) = Balance::new(&sample, rate)
            && let Some(expr) = balanced.solve(&mut qr, carrier)
        {
            return Some(expr);
        }
        if single == rounded {
            break;
        }
    }
    refine(&sample, &mut qr, active, Model::Affine).or_else(|| refine(&sample, &mut qr, active, Model::Factored))
}

pub(super) fn deepen(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() > 5 {
        return None;
    }
    // A weak additive transient need not span much of the response scale.
    let sample = Sample::new(x, y, 1.)?;
    residual::project(&sample)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design(n: usize, d: usize, seed: u64) -> Mat {
        Mat::from_vec(n, d, eqfind_npyrand::Generator::new(seed).uniform_vec(-1., 1., n * d))
    }

    fn extrapolate(train: &Mat, probe: &Mat, law: impl Fn(&[f64]) -> f64) {
        let y: Vec<_> = train.row_iter().map(&law).collect();
        let expr = propose(train, &y).expect("no balanced candidate");
        for (&p, row) in values(&expr, probe).iter().zip(probe.row_iter()) {
            let target = law(row);
            assert!((p - target).abs() <= 2e-8 * target.abs() + 1e-305, "{expr}: {p} != {target}");
        }
    }

    #[test]
    fn a_shifted_exponential_divisor_preserves_the_affine_background() {
        let draw = |seed, n| Mat::from_vec(n, 3, eqfind_npyrand::Generator::new(seed).uniform_vec(-4., 4., 3 * n));
        let f = |r: &[f64]| 0.37 * r[1] - 0.51 + r[0] / ((0.82 * r[0]).exp() - 1.);
        let x = draw(730, 340);
        let y: Vec<_> = x.row_iter().map(f).collect();
        let law = deepen(&x, &y).unwrap();
        for r in draw(240, 130).row_iter() {
            assert!((law.eval_at(r) - f(r)).abs() < 1e-10, "{law}");
        }
    }

    #[test]
    fn a_small_decaying_band_survives_the_growing_one() {
        let panel = |seed, center, width| {
            let mut x = design(310, 3, seed);
            for i in 0..x.rows() {
                x[(i, 1)] = center + width * x[(i, 1)];
            }
            x
        };
        let train = panel(2487, 7.4, 2.2);
        let far = panel(6801, 0.9, 0.8);
        for middle in [0., 1.] {
            extrapolate(&train, &far, |row| {
                let t = row[1];
                let u = t.sqrt();
                1.7361 * ((3. * t - 2. * u + 1.) * (2. * t).exp() + middle * (t * t - 1.) + (1. - 4. * t * u) * (-2. * t).exp())
            });
        }
    }

    #[test]
    fn continuous_rates_with_a_signed_affine_factor() {
        let make = |seed, scale: f64| {
            let mut x = design(298, 4, seed);
            for i in 0..x.rows() {
                x[(i, 1)] = 17000. + 16000. * scale * x[(i, 1)];
                x[(i, 3)] *= 1e-9 * scale;
            }
            x
        };
        let law = |x: &[f64]| (7. * x[0] - 3. * x[2] + 0.2) * (-0.0267 * x[1] + 7.43e10 * x[3]).exp();
        let train = make(912, 1.);
        let y: Vec<_> = train.row_iter().map(law).collect();
        assert!(y.contains(&0.));
        extrapolate(&train, &make(314, 1.2), law);
    }

    #[test]
    fn pole_and_phase_survive_column_permutation() {
        let mut x = design(312, 4, 506);
        for i in 0..x.rows() {
            x[(i, 1)] *= 285.;
        }
        let probe = design(59, 4, 48);
        for order in [[0, 1, 2, 3], [3, 0, 2, 1]] {
            let tr = x.select_cols(&order);
            let te = probe.select_cols(&order);
            let locate = |k| order.iter().position(|&j| j == k).unwrap();
            let [u, v, w, t] = [0, 1, 2, 3].map(locate);
            extrapolate(&tr, &te, |r| (r[u] - 1.3 * r[t]) / (r[w] + 0.15) * r[v].exp());
            extrapolate(&tr, &te, |r| (r[u] * r[v].cos() + r[w]) * (-2. * r[v]).exp());
        }
    }

    #[test]
    fn learns_a_modulation_in_the_presence_of_a_stronger_phase() {
        let make = |seed| {
            let mut x = design(260, 4, seed);
            for i in 0..x.rows() {
                x[(i, 0)] *= 35.;
                x[(i, 1)] *= 8.;
                x[(i, 2)] *= 15.;
            }
            x
        };
        extrapolate(&make(23), &make(978), |x| {
            let z = 3. * x[0].sin() + (0.8 + 0.2 * x[3]) * (0.31 * x[2].cos()).exp();
            z * (2. * x[1]).exp()
        });
    }

    #[test]
    fn fractional_decay_and_an_interacting_phase_with_distractors() {
        let make = |seed| {
            let mut x = design(263, 8, seed);
            for i in 0..x.rows() {
                x[(i, 5)] *= 900.;
                x[(i, 6)] *= 20.;
            }
            x
        };
        extrapolate(&make(215), &make(68), |x| (x[7] * x[6].cos() + 0.3 * x[1]) * (-0.1748 * x[5]).exp());
    }

    #[test]
    fn saturation_is_identifiable_only_at_the_amplified_end() {
        let make = |seed, scale: f64| {
            let mut x = design(388, 3, seed);
            for i in 0..x.rows() {
                x[(i, 0)] = scale * (1. + x[(i, 0)]);
            }
            x
        };
        extrapolate(&make(349, 180.), &make(807, 7.), |x| {
            let t = (-x[0]).exp();
            (2. - x[1]) * t / (1. + t * (x[2] + 3.))
        });
    }

    #[test]
    fn mixed_units_and_fractional_elasticity() {
        let make = |seed| {
            let mut x = design(280, 5, seed);
            for i in 0..x.rows() {
                x[(i, 0)] = 2. + x[(i, 0)];
                x[(i, 1)] = 1.3 + 0.4 * x[(i, 1)];
                x[(i, 3)] = 2. + x[(i, 3)];
            }
            x
        };
        extrapolate(&make(817), &make(113), |x| x[0].powi(2) * (-113. * x[1].powf(1.37) / x[3]).exp());
    }

    #[test]
    fn rejects_one_wrong_sign_far_below_the_peak() {
        let mut x = design(340, 2, 372);
        for i in 0..x.rows() {
            x[(i, 0)] *= 300.;
        }
        let mut y: Vec<_> = x.row_iter().map(|r| r[1] * r[0].exp()).collect();
        let i = (ROWS..y.len()).min_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        y[i] = -y[i];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn small_transient_survives_a_large_background() {
        let make = |seed, scale: f64| {
            let mut x = design(302, 3, seed);
            for i in 0..x.rows() {
                x[(i, 0)] = scale * (1.1 + x[(i, 0)]);
                x[(i, 1)] += 2.;
            }
            x
        };
        let law = |r: &[f64]| 10_000. + 650. * r[2] - 93. * r[1] + 0.23 * (-2.41 * r[0] / r[1]).exp();
        let train = make(912, 1.);
        let expr = deepen(&train, &train.row_iter().map(law).collect::<Vec<_>>()).unwrap();
        let probe = make(84, 0.16);
        for (p, row) in values(&expr, &probe).iter().zip(probe.row_iter()) {
            assert!((p - law(row)).abs() < 1e-8, "{expr}");
        }
    }

    #[test]
    fn independent_rates_and_fractional_saturation() {
        let mut x = design(316, 3, 85);
        for i in 0..x.rows() {
            x[(i, 1)] += 1.;
        }
        let law = |r: &[f64]| (12.57 * r[0] - 2. * r[2]).exp() * (1. + 0.21 * (-6.7 * r[1]).exp()).powf(-0.74);
        let expr = deepen(&x, &x.row_iter().map(law).collect::<Vec<_>>()).unwrap();
        let probe = design(122, 3, 455);
        for (p, row) in values(&expr, &probe).iter().zip(probe.row_iter()) {
            assert!((p / law(row) - 1.).abs() < 1e-7, "{expr}");
        }
    }

    #[test]
    fn shifting_a_rate_does_not_split_it_into_zero_times_infinity() {
        let make = |seed| {
            let mut x = design(144, 2, seed);
            for i in 0..x.rows() {
                x[(i, 0)] += 5000.;
            }
            x
        };
        extrapolate(&make(634), &make(833), |r| (0.735 * (r[0] - 5000.) - 0.4 * r[1]).exp());
    }

    #[test]
    fn one_visible_sample_cannot_determine_a_rate() {
        let mut x = design(135, 2, 283);
        for i in 0..x.rows() {
            x[(i, 0)] += 3.;
        }
        x[(0, 0)] = 0.;
        let y: Vec<_> = x.row_iter().map(|r| r[1] + (-45. * r[0]).exp()).collect();
        assert!(deepen(&x, &y).is_none());
    }
}
