//! Recover an affine coordinate across a non-injective response. A triple
//! on a single inverse sheet has a location- and scale-free direction.
//! Index these directions once per triple and probe many pullbacks. No
//! assumption of a common sheet is made across triples or during refit.
use super::{Dictionary, Op::*};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{lstsq_gelsy, median},
};
use std::array::from_fn;
const W: usize = 48;
type Trace = [f64; W];
type Book = Dictionary<W>;
#[derive(Copy, Clone, PartialEq, Debug)]
enum Link {
    Raw,
    Sine,
    Cosine,
    Tangent,
    Exponential,
    Quadratic,
    Cubic,
}
use Link::*;
impl Link {
    fn at(self, x: f64) -> f64 {
        match self {
            Raw => x,
            Sine => x.sin(),
            Cosine => x.cos(),
            Tangent => x.tan(),
            Exponential => x.exp(),
            Quadratic => x * x,
            Cubic => x * x * x,
        }
    }
    fn value(self, x: f64) -> f64 {
        match self {
            Raw => x,
            Sine => x.asin(),
            Cosine => x.acos(),
            Tangent => x.atan(),
            Exponential => x.ln(),
            Quadratic => x.sqrt(),
            Cubic => x.cbrt(),
        }
    }
    fn expr(self, x: Expr) -> Expr {
        match self {
            Raw => x,
            Sine => x.sin(),
            Cosine => x.cos(),
            Tangent => x.tan(),
            Exponential => x.exp(),
            Quadratic => x.powi(2),
            Cubic => x.powi(3),
        }
    }
}
#[derive(Copy, Clone, Debug)]
enum Flow {
    Den,
    Scalar,
    Under,
    Plus,
    Minus,
}
use Flow::*;
impl Flow {
    fn on(self, q: f64, x: f64) -> f64 {
        match self {
            Den => q * x,
            Scalar => q / x,
            Under => x / q,
            Plus => q - x,
            Minus => q + x,
        }
    }
    fn emit(self, q: f64, x: f64) -> f64 {
        match self {
            Den => q / x,
            Scalar => q * x,
            Under => x / q,
            Plus => q + x,
            Minus => q - x,
        }
    }
    fn expr(self, q: Expr, x: Expr) -> Expr {
        match self {
            Den => q / x,
            Scalar => q * x,
            Under => x / q,
            Plus => q + x,
            Minus => q - x,
        }
    }
}
struct Atlas<'a> {
    x: &'a Mat,
    y: &'a [f64],
    b: Book,
    source: Vec<usize>,
    other: Vec<usize>,
    gains: Vec<usize>,
    scale: f64,
}
// Normalize a difference pair up to an overall sign. Compact bins
// eliminate most competitors before testing the unquantized direction.
fn key([x, y, z]: [f64; 3]) -> Option<(usize, f64)> {
    let a = y - x;
    let c = z - x;
    let den = a.abs() + c.abs();
    if !(den > 1e-11 * x.abs() && den.is_finite()) {
        return None;
    }
    let v = c * a.signum() / den;
    let key = ((v * 1e6).round() as i32 as u32).wrapping_mul(0x9e3779b9) >> 20;
    Some((key as usize, v))
}
struct Lift {
    v: Trace,
    link: Link,
    bias: f64,
    sign: f64,
    gain: usize,
}
fn number(x: f64) -> Expr {
    if (x - x.round()).abs() < 1e-12 && x.abs() < 1e9 { Expr::int(x.round() as i128) } else { Expr::float(x) }
}
impl<'a> Atlas<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Self {
        let d = x.cols();
        let mut b = Book::new(x);
        let mut source: Vec<usize> = (1..=d).collect();
        let mut other: Vec<_> = (0..=d).collect();
        let mut gains = vec![0];
        let mut powers = vec![];
        let mut pairs = vec![];
        let mut fields = vec![];
        for i in 1..=d {
            gains.push(i);
            for op in [Square, Cube, Root, Exp, Log, Sin, Cos, Inv] {
                if let Some(h) = b.unary(i, op) {
                    source.push(h);
                    other.push(h);
                    if matches!(op, Sin | Cos | Inv | Root) {
                        gains.push(h)
                    }
                    if matches!(op, Log | Root | Exp | Sin | Cos) {
                        fields.push(h)
                    }
                    if matches!(op, Cube | Square | Sin | Cos | Root | Exp) {
                        powers.push(h)
                    }
                }
            }
            for j in 1..=d {
                if i != j {
                    if let Some(h) = b.append(Div, i, j) {
                        other.push(h);
                        source.push(h);
                        pairs.push(h)
                    }
                }
                if i < j {
                    continue;
                }
                let Some(p) = b.product(i, j) else { continue };
                if i != j {
                    other.push(p);
                    source.push(p);
                } else {
                    pairs.extend(b.append(Sum, i, i))
                }
                pairs.push(p);
                for k in 1..=j {
                    if let Some(h) = b.product(p, k) {
                        other.push(h);
                        source.push(h)
                    }
                }
                if i != j {
                    for op in [Sum, Diff] {
                        if let Some(t) = b.append(op, i, j) {
                            source.push(t);
                            other.push(t);
                            pairs.push(t)
                        }
                    }
                }
            }
        }
        for &h in &powers {
            for i in 1..=d {
                source.extend(b.product(i, h));
                source.extend(b.append(Div, i, h));
                source.extend(b.append(Div, h, i));
            }
        }
        for &h in &pairs {
            for op in [Log, Exp, Sin, Cos, Root, Square, Cube] {
                source.extend(b.unary(h, op));
            }
        }
        for &h in &fields {
            for &j in &other {
                if matches!(b.op(j), Mul) {
                    source.extend(b.append(Div, h, j));
                }
            }
        }
        // Do not treat a unit-sized residual as tiny on a microscopic
        // response. The relative test is also meaningful for quantized zeros.
        let scale = y.iter().take(W).map(|t| t.abs()).fold(0., f64::max).min(1.);
        Self { x, y, b, source, other, gains, scale }
    }
    fn error(&self, e: &Expr) -> Option<f64> {
        let p = predict(e, &Columns::new(self.x))?;
        let loss = fvu(&p, self.y)?;
        if loss >= 1e-18 {
            return None;
        }
        let u = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        p.iter().zip(self.y).all(|(&x, &t)| (x - t).abs() <= 2e-8 * (t.abs() + u)).then_some(loss)
    }

    fn validate(&self, e: Expr) -> Option<Expr> {
        self.error(&e)?;
        Some(e)
    }
    fn recover(&self, c: &Lift, g: Flow, j: usize, h: usize, base: [f64; 3], ids: [usize; 3]) -> Option<Expr> {
        let i = ids[0];
        let u = &self.b.v[h];
        let v = &self.b.v[j];
        let p = (base[1] - base[0]) / (u[ids[1]] - u[i]);
        let q = base[0] - p * u[i];
        if !(p.is_finite() && q.is_finite()) {
            return None;
        }
        for k in 0..W {
            let t = g.emit(p * u[k] + q, v[k]);
            let y = c.sign * c.link.at(t) * self.b.v[c.gain][k];
            if !(y.is_finite() && (y - self.y[k]).abs() < 3e-5 * (self.scale + self.y[k].abs())) {
                return None;
            }
        }
        // Lift each observation to the sheet nearest the proposal.
        // Regress the resulting angular corrections in the two free
        // coefficients. Near turns the inverse loses precision, so
        // scale both columns by the forward derivative.
        let mut params = [(p, q); 4];
        for n in 1..4 {
            let (alpha, beta) = params[n - 1];
            let mut d = Vec::with_capacity(W * 2);
            let mut r = Vec::with_capacity(W);
            for k in 0..W {
                let z = alpha * u[k] + beta;
                let arg = g.emit(z, v[k]);
                let obs = c.v[k] + c.bias;
                let dist = |t: f64, period: f64| t - (t / period).round() * period;
                let small = |a: f64, b: f64| if a.abs() <= b.abs() { a } else { b };
                let turn = std::f64::consts::TAU;
                let half = std::f64::consts::PI;
                let (t, w) = match c.link {
                    Raw | Cubic | Exponential => (obs - arg, 1.),
                    Quadratic => (small(obs - arg, -obs - arg), 1.),
                    Tangent => (dist(obs - arg, half), 1.),
                    Sine => (small(dist(obs - arg, turn), dist(half - obs - arg, turn)), obs.cos()),
                    Cosine => (small(dist(obs - arg, turn), dist(-obs - arg, turn)), obs.sin()),
                };
                let q = match g {
                    Plus | Minus => 1.,
                    Den => v[k].recip(),
                    Scalar => v[k],
                    Under => -arg / z,
                };
                if !(q * w).is_finite() || t.abs() > 1e-3 * (1. + arg.abs()) {
                    continue;
                }
                d.extend([q * w * (u[k] - u[i]), q * w]);
                r.push(w * t);
            }
            if r.len() < 2 {
                break;
            }
            let m = Mat::from_vec(r.len(), 2, d);
            let Some(f) = lstsq_gelsy(&m, &r, Some(1e-13)).ok() else { break };
            let x = alpha + f.x[0];
            let y = beta + (f.x[1] - f.x[0] * u[i]);
            params[n] = (x, y);
        }
        for (p, q) in params.into_iter().rev() {
            if p.is_finite() && q.is_finite() {
                let affine = number(p) * self.b.expr(h) + number(q);
                let e = number(c.sign) * self.b.expr(c.gain) * c.link.expr(g.expr(affine, self.b.expr(j)));
                if let Some(e) = self.validate(e) {
                    return Some(e);
                }
            }
        }
        None
    }
    fn search(&self, rows: &[Lift]) -> Option<Expr> {
        let b = &self.b;
        let mut next = vec![(0u32, 0.); b.len()];
        let mut slots = [0u32; 4096];
        // Low-amplitude coordinates give a second source of locally
        // coherent triples when unrelated rows span many periods.
        let mut triples = vec![];
        for j in 0..4 {
            triples.push([j, j + 4, j + 8])
        }
        let mut ordered = Vec::new();
        for v in b.v[1..=self.x.cols()].iter().chain(std::iter::once(&from_fn(|i| self.y[i]))) {
            let mut ids: [usize; W] = from_fn(|i| i);
            ids.sort_unstable_by(|&a, &b| v[a].abs().total_cmp(&v[b].abs()));
            ordered.push(ids)
        }
        for at in [0, 3, 6, 9, 21, W - 3] {
            if at != 0 && self.other.len() * triples.len() > 4096 {
                break;
            }
            for ids in &ordered {
                triples.push([ids[at], ids[at + 1], ids[at + 2]])
            }
        }
        for (r, ids) in triples.into_iter().enumerate() {
            slots.fill(0);
            for &h in &self.source {
                let v = &b.v[h];
                if let Some((hash, z)) = key(ids.map(|i| v[i])) {
                    next[h] = (slots[hash], z);
                    slots[hash] = h as u32
                }
            }
            for c in rows {
                if r >= 2 && matches!(c.link, Cubic | Exponential | Raw) {
                    continue;
                }
                if r >= 12 && matches!(c.link, Quadratic) {
                    continue;
                }
                let (slice, ops) = if c.gain > 0 {
                    (&self.other[..=self.x.cols()], &[Plus, Minus][..])
                } else {
                    (self.other.as_slice(), &[Den, Scalar, Under, Plus, Minus][..])
                };
                for &j in slice {
                    let v = &b.v[j];
                    for &g in ops {
                        let t = ids.map(|i| {
                            let v = g.on(c.v[i] + c.bias, v[i]);
                            if c.gain > 0 && c.link == Tangent { v - std::f64::consts::PI * (v / std::f64::consts::PI).round() } else { v }
                        });
                        let Some((hash, q)) = key(t) else { continue };
                        let mut h = slots[hash];
                        while h != 0 {
                            let (k, z) = next[h as usize];
                            if (z - q).abs() < 1e-8
                                && let Some(e) = self.recover(c, g, j, h as usize, t, ids)
                            {
                                return Some(e);
                            }
                            h = k
                        }
                    }
                }
            }
        }
        None
    }
    fn run(&self) -> Option<Expr> {
        let mut modes = vec![];
        for &gain in &self.gains {
            let s: Trace = from_fn(|i| self.y[i] / self.b.v[gain][i]);
            let peak = s.iter().map(|v| v.abs()).fold(0., f64::max);
            let lo = s.iter().copied().fold(f64::INFINITY, f64::min);
            for link in [Raw, Sine, Cosine, Tangent, Quadratic, Cubic, Exponential] {
                if matches!(link, Sine | Cosine) && peak > 1. || matches!(link, Quadratic | Exponential) && lo <= 0. {
                    continue;
                }
                if gain > 0 && !(link == Tangent && peak >= 1.6 || matches!(link, Sine | Cosine) && peak > 0.9) {
                    continue;
                }
                if link == Tangent && peak < 1. {
                    continue;
                }
                let v = s.map(|t| link.value(t));
                let turns = if gain != 0 {
                    0
                } else if matches!(link, Sine | Tangent | Cosine) {
                    2
                } else {
                    0
                };
                for k in (0..=turns).flat_map(|k| [k, -k].into_iter().take(1 + usize::from(k > 0))) {
                    let sign = if link == Sine && k % 2 != 0 { -1. } else { 1. };
                    let bias = (k as f64) * std::f64::consts::PI * if link == Cosine { 2. } else { 1. };
                    modes.push(Lift { v, link, bias, sign, gain })
                }
            }
        }
        self.search(&modes)
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=8).contains(&x.cols()) || x.rows() < W {
        return None;
    }
    Atlas::new(x, y).run()
}
