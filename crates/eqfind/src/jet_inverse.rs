//! Scalar products in log coordinates. Differences remove the unknown gain;
//! differentiating the remaining trace with respect to a common dilation
//! lets even very flat tails identify a nonlinear argument.
use eqfind_core::{Expr, Mat, values};
use std::array::from_fn;

const N: usize = 24;
type Trace = [f64; N];

struct Axis<'a> {
    mat: &'a Mat,
    response: &'a [f64],
    col: usize,
    x: Trace,
    y: Trace,
}

fn number(x: f64) -> Expr {
    if x.fract() == 0. && x.abs() < 1e6 { Expr::int(x as i128) } else { Expr::float(x) }
}

impl Axis<'_> {
    fn var(&self) -> Expr {
        Expr::sym(self.col)
    }

    // Always check the emitted expression, including signs, points omitted
    // from a logarithmic chart, duplicates and the unselected axes.
    fn accept(&self, law: Expr) -> Option<Expr> {
        let fitted = values(&law, self.mat);
        let mean = self.response.iter().sum::<f64>() / self.response.len() as f64;
        let level = self.response.iter().map(|y| y.abs()).sum::<f64>() / self.response.len() as f64;
        let (mut diff, mut var) = (0., 0.);
        for (&v, &y) in fitted.iter().zip(self.response) {
            let d = v - y;
            if !d.is_finite() || d.abs() > 5e-14 * y.abs() + 1e-14 * level {
                return None;
            }
            diff += d * d;
            var += (y - mean).powi(2);
        }
        (diff < 1e-22 * var).then_some(law)
    }

    fn gain(&self, law: Expr, gain: f64) -> Option<Expr> {
        if gain != gain.round()
            && (gain - gain.round()).abs() < 1e-11 * gain.abs()
            && let Some(law) = self.accept(number(gain.round()) * law.clone())
        {
            return Some(law);
        }
        self.accept(number(gain) * law)
    }
}

fn dot(a: &Trace, b: &Trace) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Carry the linear combination along with each orthogonalized column.
#[derive(Clone, Copy)]
struct Column {
    v: Trace,
    c: [f64; 4],
}

impl Column {
    fn remove(mut self, basis: &[Column]) -> Self {
        for _ in 0..2 {
            for b in basis {
                let a = dot(&self.v, &b.v);
                for (u, &v) in self.v.iter_mut().zip(&b.v) {
                    *u -= a * v;
                }
                for (u, &v) in self.c.iter_mut().zip(&b.c) {
                    *u -= a * v;
                }
            }
        }
        self
    }

    fn orthogonal(v: Trace, basis: &[Column]) -> Option<Self> {
        let mut col = Self { v, c: [0.; 4] };
        col.c[basis.len()] = 1.;
        col.normalized(basis)
    }

    fn normalized(self, basis: &[Column]) -> Option<Self> {
        let v = self.v;
        let mut col = self.remove(basis);
        let n = dot(&col.v, &col.v).sqrt();
        if !n.is_normal() || n < 1e-10 * dot(&v, &v).sqrt() {
            return None;
        }
        col.v.iter_mut().chain(&mut col.c).for_each(|x| *x /= n);
        Some(col)
    }
}

fn solve<const D: usize>(cols: &[Trace; D], target: Trace) -> Option<([f64; 4], f64)> {
    let mut basis = [Column { v: [0.; N], c: [0.; 4] }; D];
    for (i, &col) in cols.iter().enumerate() {
        basis[i] = Column::orthogonal(col, &basis[..i])?;
    }
    let r = Column { v: target, c: [0.; 4] }.remove(&basis);
    Some((r.c.map(|v| -v), dot(&r.v, &r.v)))
}

impl Axis<'_> {
    // A moving log singularity has derivative -1/(x-p); project this tangent
    // off the same space, including the moving column, before taking a step.
    fn poles(&self) -> Option<Expr> {
        let x = self.x;
        let width = x[N - 1] - x[0];
        let one = Column::orthogonal([1.; N], &[])?;
        let linear = Column::orthogonal(x, &[one])?;
        let log = Column::orthogonal(x.map(|v| v.abs().ln()), &[one, linear])?;
        let fixed = [one, linear, log];
        for weight in [0, 1, -1, 2, -2] {
            let z = from_fn(|i| self.y[i] * x[i].powi(weight));
            let rhs = Column { v: z, c: [0.; 4] }.remove(&fixed);
            let norm = dot(&rhs.v, &rhs.v);
            if !norm.is_normal() || norm < 1e-20 * dot(&z, &z) {
                continue;
            }
            let mut best = 0.25 * norm;
            let mut pole = None;
            for (edge, dir) in [(x[0], -1.), (x[N - 1], 1.)] {
                for j in -18..=2 {
                    let p = edge + dir * width * 2f64.powi(j);
                    if let Some(b) = Column::orthogonal(x.map(|v| (v - p).abs().ln()), &fixed) {
                        let r = rhs.remove(&[b]);
                        let loss = dot(&r.v, &r.v);
                        if loss < best {
                            best = loss;
                            pole = Some(p);
                        }
                    }
                }
            }
            let Some(mut p) = pole else { continue };
            for _ in 0..12 {
                let Some(b) = Column::orthogonal(x.map(|v| (v - p).abs().ln()), &fixed) else { break };
                let r = rhs.remove(&[b]);
                let c = r.c.map(|v| -v);
                let d = Column { v: x.map(|v| c[3] / (p - v)), c: [0.; 4] }.remove(&[one, linear, log, b]);
                let step = dot(&d.v, &r.v) / dot(&d.v, &d.v);
                if step.abs() <= 4. * f64::EPSILON * p.abs() {
                    if dot(&r.v, &r.v) < 1e-25 * dot(&z, &z) {
                        let v = self.var();
                        let base = number(c[0]) + number(c[1]) * v.clone() + number(c[2]) * v.clone().abs().log();
                        let moved = number(c[3]) * (v.clone() - number(p)).abs().log();
                        if let Some(law) = self.accept((base + moved) / v.powi(weight.into())) {
                            return Some(law);
                        }
                    }
                    break;
                }
                p += step;
                if !p.is_finite() || (x[0]..=x[N - 1]).contains(&p) {
                    break;
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    One,
    Id,
    Root,
    Log,
    Exp,
    Sin,
    Cos,
    Tan,
    Square,
    Inv,
}
use Op::*;

const FACTORS: [Op; 8] = [One, Id, Root, Log, Exp, Sin, Cos, Tan];
const BASES: [Op; 10] = [One, Id, Sin, Cos, Tan, Log, Root, Inv, Square, Exp];

impl Op {
    fn value(self, x: f64) -> f64 {
        match self {
            One => 1.,
            Id => x,
            Root => x.abs().sqrt(),
            Log => x.abs().ln(),
            Exp => x.exp(),
            Sin => x.sin(),
            Cos => x.cos(),
            Tan => x.tan(),
            Square => x * x,
            Inv => 1. / x,
        }
    }
    fn jet(self, x: f64) -> (f64, f64) {
        let v = self.value(x);
        let d = match self {
            One => 0.,
            Id => 1.,
            Root => x.signum() / (2. * v),
            Log => x.recip(),
            Exp => v,
            Sin => x.cos(),
            Cos => -x.sin(),
            Tan => 1. + v * v,
            Square => 2. * x,
            Inv => -v * v,
        };
        (v, d)
    }
    fn expr(self, x: Expr) -> Expr {
        match self {
            One => Expr::one(),
            Id => x,
            Root => x.abs().sqrt(),
            Log => x.abs().log(),
            Exp => x.exp(),
            Sin => x.sin(),
            Cos => x.cos(),
            Tan => x.tan(),
            Square => x.powi(2),
            Inv => Expr::one() / x,
        }
    }
}

// If the coefficient of log|x| is a simple pole, multiplying by
// (1+c*u), u=1/|x|, leaves just an analytic germ and g*u*log|x|.
// Annihilate the analytic part with orthogonal polynomials. Neither
// these polynomials nor their fitted coefficients enter the law.
fn isolate_log(u: &Trace, y: Trace) -> Option<(f64, f64)> {
    let empty = Column { v: [0.; N], c: [0.; 4] };
    let mut basis = [empty; 7];
    let mut v = [1.; N];
    for i in 0..basis.len() {
        let q = Column { v, ..empty }.normalized(&basis[..i])?;
        basis[i] = q;
        v = from_fn(|j| u[j] * q.v[j]);
    }
    let residual = |v| Column { v, ..empty }.remove(&basis).v;
    let target = residual(y);
    if dot(&target, &target) < 1e-22 * dot(&y, &y) {
        return None;
    }
    let log = residual(u.map(|t| -t * t.ln()));
    let shift = residual(from_fn(|i| -u[i] * y[i]));
    let ([g, c, _, _], loss) = solve(&[log, shift], target)?;
    (loss < 1e-5 * dot(&target, &target) && c.abs() * u[0].min(u[N - 1]) < 1.).then_some((g, c))
}

struct Lift {
    outer: Op,
    inner: Op,
    degree: i32,
}

impl Lift {
    // Undo an output link on the regular part and select a two-column
    // span. Refine both linear coefficients and the log residue and shift
    // in the original response coordinates, not on the inverse branch.
    fn refine(&self, axis: &Axis<'_>, u: &Trace, power: &Trace, mut p: [f64; 4]) -> Option<Expr> {
        let mut prev = f64::INFINITY;
        for _ in 0..9 {
            let [a, b, g, c] = p;
            let mut j = [[0.; N]; 4];
            let mut error = [0.; N];
            for i in 0..N {
                let z = axis.x[i].abs() + c;
                let log = z.ln();
                let (v, d) = self.inner.jet(1. + c * u[i]);
                let (out, slope) = self.outer.jet(a * v + b * power[i]);
                error[i] = axis.y[i] - out - g * log / z;
                j[0][i] = slope * v;
                j[1][i] = slope * power[i];
                j[2][i] = log / z;
                j[3][i] = slope * a * d * u[i] + g * (1. - log) / (z * z);
            }
            let loss = dot(&error, &error);
            if !loss.is_finite() || loss >= prev {
                return None;
            }
            if loss < 1e-28 * dot(&axis.y, &axis.y) {
                let x = axis.var().abs();
                let shifted = x.clone() + number(c);
                let v = self.inner.expr(Expr::one() + number(c) / x.clone());
                let link = self.outer.expr(number(a) * v + number(b) * x.powi(-i64::from(self.degree)));
                return axis.accept(link + number(g) * shifted.clone().log() / shifted);
            }
            prev = loss;
            let (step, _) = solve(&j, error)?;
            for (param, d) in p.iter_mut().zip(step) {
                *param += d;
            }
        }
        None
    }
}

impl Axis<'_> {
    fn analytic_tail(&self) -> Option<Expr> {
        if self.x[0] * self.x[N - 1] <= 0. {
            return None;
        }
        let u = self.x.map(|x| x.abs().recip());
        let (g, c) = isolate_log(&u, self.y)?;
        let regular: Trace = from_fn(|i| {
            let z = self.x[i].abs() + c;
            self.y[i] - g * z.ln() / z
        });
        let powers = [0, 1, 2, 3, 4].map(|n| u.map(|t| t.powi(n)));
        for (outer, invert) in
            [(Id, std::convert::identity as fn(f64) -> f64), (Sin, f64::asin), (Cos, f64::acos), (Tan, f64::atan), (Exp, f64::ln), (Log, f64::exp)]
        {
            let v = regular.map(invert);
            let norm = dot(&v, &v);
            if !norm.is_normal() {
                continue;
            }
            for inner in [Id, Root, Inv, Square, Log, Exp, Sin, Cos, Tan] {
                let drive = u.map(|t| inner.value(1. + c * t));
                for (n, power) in powers.iter().enumerate() {
                    let Some(([a, b, _, _], loss)) = solve(&[drive, *power], v) else { continue };
                    if loss > 1e-6 * norm {
                        continue;
                    }
                    let lift = Lift { outer, inner, degree: n as i32 };
                    if let Some(law) = lift.refine(self, &u, power, [a, b, g, c]) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
enum Join {
    Add,
    Sub,
    Mul,
    Div,
}
impl Join {
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
            Self::Div => a / b,
        }
    }
    fn expr(self, a: Expr, b: Expr) -> Expr {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
            Self::Div => a / b,
        }
    }
}

// Match a log-product of shallow factors to the complement of a pair
// of functions of one deeper coordinate. Ratios cost no extra search:
// they just reverse the corresponding secants.
const K: usize = 5;
type Key = [f64; K];
fn key(x: Key) -> Key {
    let origin = x[0].abs().ln();
    x.map(|v| v.abs().ln() - origin)
}

#[derive(Clone, Copy)]
struct Factor {
    inner: Op,
    outer: Op,
    denom: bool,
}
impl Factor {
    fn apply(self, x: f64) -> f64 {
        let y = self.outer.value(self.inner.value(x));
        if self.denom { y.recip() } else { y }
    }
    fn expr(self, x: Expr) -> Expr {
        let y = self.outer.expr(self.inner.expr(x));
        if self.denom { Expr::one() / y } else { y }
    }
}

fn factors(x: Key, inner: Op) -> impl Iterator<Item = (Factor, Key)> {
    FACTORS.into_iter().filter(move |&outer| !matches!((inner, outer), (Inv | Square | Root | Exp, Log) | (Log, Exp))).flat_map(move |outer| {
        let y = x.map(|v| outer.value(v));
        let delta = key(y);
        [false, true].into_iter().filter_map(move |denom| {
            if (outer == One && (denom || inner != Id)) || !delta.iter().all(|v| v.is_finite()) {
                return None;
            }
            let s = if denom { -1. } else { 1. };
            Some((Factor { inner, outer, denom }, delta.map(|v| s * v)))
        })
    })
}

struct Product {
    a: Op,
    b: Op,
    join: Join,
    deep: [Factor; 2],
    shallow: [Factor; 2],
}

impl Product {
    fn value(&self, x: f64) -> f64 {
        let t = self.join.apply(self.a.value(x), self.b.value(x));
        self.deep[0].apply(t) * self.deep[1].apply(t) * self.shallow[0].apply(x) * self.shallow[1].apply(x)
    }

    fn expr(&self, x: Expr) -> Expr {
        let z = self.join.expr(self.a.expr(x.clone()), self.b.expr(x.clone()));
        self.deep[0].expr(z.clone()) * self.deep[1].expr(z) * self.shallow[0].expr(x.clone()) * self.shallow[1].expr(x)
    }
}

struct Products {
    shallow: Vec<(Factor, Key)>,
    pairs: Vec<(f64, usize, usize)>,
    target: Key,
    witness: usize,
}

impl Products {
    fn match_group(&mut self, axis: &Axis<'_>, a: Op, b: Op, join: Join, z: Key) -> Option<Expr> {
        let empty = Factor { inner: Id, outer: One, denom: false };
        let mut group = [(empty, [0.; K]); 2 * FACTORS.len()];
        for (n, item) in factors(z, Id).enumerate() {
            let (u, du) = item;
            group[n] = item;
            for &(v, dv) in &group[..=n] {
                if u.outer == v.outer && (u.denom != v.denom || u.outer == One) {
                    continue;
                }
                let wanted = self.target[1] - du[1] - dv[1];
                let first = self.pairs.partition_point(|p| p.0 < wanted - 1e-10);
                for &(delta, g, h) in &self.pairs[first..] {
                    if delta > wanted + 1e-10 {
                        break;
                    }
                    let (f, df) = self.shallow[g];
                    let (w, dw) = self.shallow[h];
                    if !(2..K).all(|k| (self.target[k] - du[k] - dv[k] - df[k] - dw[k]).abs() < 1e-10) {
                        continue;
                    }
                    let product = Product { a, b, join, deep: [u, v], shallow: [f, w] };
                    let gain = axis.y[0] / product.value(axis.x[0]);
                    // A corrupted row can invalidate many algebraically
                    // equivalent matches. Try that row first on the next hit.
                    let matches = |i: usize| {
                        let pred = gain * product.value(axis.mat[(i, axis.col)]);
                        (pred - axis.response[i]).abs() <= 1e-10 * axis.response[i].abs()
                    };
                    if !gain.is_finite() || !matches(self.witness) {
                        continue;
                    }
                    if let Some(i) = (0..axis.response.len()).find(|&i| !matches(i)) {
                        self.witness = i;
                        continue;
                    }
                    if let Some(law) = axis.gain(product.expr(axis.var()), gain) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

impl Axis<'_> {
    fn products(&self) -> Option<Expr> {
        let x = from_fn(|i| self.x[i * (N - 1) / (K - 1)]);
        let y = from_fn(|i| self.y[i * (N - 1) / (K - 1)]);
        let r = key(y);
        if !r.iter().all(|v| v.is_finite()) {
            return None;
        }
        let atoms = BASES.map(|op| x.map(|v| op.value(v)));
        let shallow: Vec<_> = BASES.into_iter().zip(atoms).filter(|(op, _)| *op != One).flat_map(|(op, x)| factors(x, op)).collect();
        let mut pairs = Vec::with_capacity(shallow.len() * (shallow.len() + 1) / 2);
        for (i, &(_, a)) in shallow.iter().enumerate() {
            for (j, &(_, b)) in shallow[..=i].iter().enumerate() {
                pairs.push((a[1] + b[1], i, j));
            }
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut bank = Products { pairs, shallow, target: r, witness: 0 };
        for (i, &a) in atoms.iter().enumerate() {
            for (j, &b) in atoms.iter().enumerate() {
                for join in [Join::Add, Join::Sub, Join::Mul, Join::Div] {
                    if i == j || (j < i && !matches!(join, Join::Div)) {
                        continue;
                    }
                    let z = from_fn(|k| join.apply(a[k], b[k]));
                    if let Some(law) = bank.match_group(self, BASES[i], BASES[j], join, z) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

// A dilation t = k/|x| need not be visible as an output gain. Estimate
// both the limit and the first logarithmic derivative of the tail, then
// transport those scales through products. Expand a sparse correction in
// Laurent monomials of t, 1/|x| and log(t), with either orientation.
#[derive(Clone, Copy)]
enum Term {
    Zero,
    T,
    U,
    T2,
    Mix,
    U2,
    TLog,
    ULog,
    TOverLog,
    UOverLog,
}
use Term::*;
const TERMS: [Term; 10] = [Zero, T, U, T2, Mix, U2, TLog, ULog, TOverLog, UOverLog];

impl Term {
    // Value and derivative with respect to log(k).
    fn jet(self, t: f64, u: f64) -> (f64, f64) {
        match self {
            Zero => (0., 0.),
            T => (t, t),
            U => (u, 0.),
            T2 => (t * t, 2. * t * t),
            Mix => (t * u, t * u),
            U2 => (u * u, 0.),
            TLog => (t * t.ln(), t * (1. + t.ln())),
            ULog => (u * t.ln(), u),
            TOverLog => {
                let v = t / t.ln();
                (v, v - v / t.ln())
            }
            UOverLog => {
                let v = u / t.ln();
                (v, -v / t.ln())
            }
        }
    }
    fn expr(self, t: Expr, u: Expr) -> Expr {
        match self {
            Zero => Expr::zero(),
            T => t,
            U => u,
            T2 => t.powi(2),
            Mix => t * u,
            U2 => u.powi(2),
            TLog => t.clone() * t.log(),
            ULog => u * t.log(),
            TOverLog => t.clone() / t.log(),
            UOverLog => u / t.log(),
        }
    }
}

#[derive(Clone, Copy)]
struct Model {
    carrier: Op,
    side: f64,
    a: Term,
    b: Term,
    sa: f64,
    sb: f64,
}

impl Model {
    fn jet(self, u: f64, k: f64) -> (f64, f64) {
        let t = u * k;
        let (a, da) = self.a.jet(t, u);
        let (b, db) = self.b.jet(t, u);
        let v = 1. + self.sa * a + self.sb * b;
        let d = (self.sa * da + self.sb * db) / v;
        let (f, g) = self.carrier.jet(t);
        (f.abs().ln() + self.side * v.abs().ln(), t * g / f + self.side * d)
    }

    fn fit(&self, axis: &Axis<'_>, u: &Trace, r: &Trace, power: i64, mut k: f64) -> Option<Expr> {
        // The two endpoint equations determine scale and gain. Veto a
        // tangent inconsistent with a third point before iterating it.
        let target = r[N - 1] - r[0];
        for _ in 0..9 {
            let (f, d) = self.jet(u[0], k);
            let (g, e) = self.jet(u[N - 1], k);
            let delta = g - f;
            let orient = if delta * target < 0. { -1. } else { 1. };
            let step = (orient * target - delta) / (e - d);
            if !step.is_finite() || step.abs() > 0.35 {
                return None;
            }
            if step.abs() < 1e-11 {
                k *= step.exp();
                let gain = r[0] - orient * self.jet(u[0], k).0;
                if ![N - 1, N / 2, N / 4, 3 * N / 4].into_iter().all(|j| (r[j] - orient * self.jet(u[j], k).0 - gain).abs() < 2e-14) {
                    return None;
                }
                let t = u[0] * k;
                let corr = 1. + self.sa * self.a.jet(t, u[0]).0 + self.sb * self.b.jet(t, u[0]).0;
                let sign = (axis.y[0] * corr * self.carrier.value(t)).signum();
                let coord = Expr::one() / axis.var().abs();
                let factor = self.expr(coord.clone(), k);
                let amp = if power % 2 == 0 { coord.powi(power / 2) } else { coord.sqrt().powi(power) };
                let law = if orient > 0. { amp * factor } else { amp / factor };
                return axis.gain(law, sign * gain.exp());
            }
            let (h, j) = self.jet(u[N / 2], k);
            let err = orient * (r[N / 2] - r[0]) - (h - f) - step * (j - d);
            if err.abs() > 1e-12 + step.powi(2) * (d.abs() + e.abs()) {
                return None;
            }
            k *= step.exp();
        }
        None
    }

    fn expr(self, u: Expr, k: f64) -> Expr {
        let t = number(k) * u.clone();
        let a = number(self.sa) * self.a.expr(t.clone(), u.clone());
        let b = number(self.sb) * self.b.expr(t.clone(), u);
        let corr = Expr::one() + a + b;
        let f = self.carrier.expr(t);
        if self.side > 0. { f * corr } else { f / corr }
    }
}

impl Axis<'_> {
    fn tails(&self) -> Option<Expr> {
        if self.x[0] * self.x[N - 1] <= 0. || self.y.iter().any(|&v| v * self.y[0] <= 0.) {
            return None;
        }
        let u = self.x.map(|x| x.abs().recip());
        let log_y = self.y.map(|y| y.abs().ln());
        let power = (2. * (log_y[N - 1] - log_y[0]) / (u[N - 1] / u[0]).ln()).round();
        if power.abs() > 6. {
            return None;
        }
        let r: Trace = from_fn(|i| log_y[i] - 0.5 * power * u[i].ln());
        let slope = (r[N - 1] - r[0]) / (u[N - 1] - u[0]);
        let limit = (r[0] - slope * u[0]).exp();
        if !limit.is_normal() || !slope.is_normal() || (r[N - 1] - r[0]).abs() < 1e-10 {
            return None;
        }
        for seed in [slope.abs(), limit, limit.recip()] {
            if seed * u[0].max(u[N - 1]) > 4. {
                continue;
            }
            for carrier in [Exp, Cos, Sin, Tan, Log, One] {
                for (i, &a) in TERMS.iter().enumerate() {
                    for &b in &TERMS[..i] {
                        for (sa, sb) in [(-1., 1.), (1., 1.), (-1., -1.), (1., -1.)] {
                            if matches!(b, Zero) && sb < 0. {
                                continue;
                            }
                            for side in [-1., 1.] {
                                let model = Model { carrier, side, a, b, sa, sb };
                                if let Some(law) = model.fit(self, &u, &r, power as i64, seed) {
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
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 2 * N || x.rows() != y.len() {
        return None;
    }
    let mut ids = Vec::with_capacity(y.len());
    for col in 0..x.cols() {
        ids.clear();
        ids.extend(0..y.len());
        ids.sort_unstable_by(|&i, &j| x[(i, col)].total_cmp(&x[(j, col)]));
        ids.dedup_by_key(|i| x[(*i, col)].to_bits());
        if ids.len() < 2 * N {
            continue;
        }
        let smooth = ids
            .windows(3)
            .filter(|w| {
                let a = (y[w[1]] - y[w[0]]) * (x[(w[2], col)] - x[(w[1], col)]);
                let b = (y[w[2]] - y[w[1]]) * (x[(w[1], col)] - x[(w[0], col)]);
                (a - b).abs() < 0.3 * (a.abs() + b.abs())
            })
            .count();
        if 2 * smooth < ids.len() {
            continue;
        }
        let rows: [usize; N] = from_fn(|i| ids[i * (ids.len() - 1) / (N - 1)]);
        let axis = Axis { mat: x, response: y, col, x: rows.map(|i| x[(i, col)]), y: rows.map(|i| y[i]) };
        if let Some(law) = axis.poles().or_else(|| axis.tails()).or_else(|| axis.analytic_tail()).or_else(|| axis.products()) {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::fvu;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_logarithmic_edge_survives_repeated_coordinates_and_irrelevant_axes() {
        let mut rng = Generator::new(35970);
        let mut draw = |lo, hi| {
            let mut x = Mat::from_vec(380, 3, rng.uniform_vec(lo, hi, 1140));
            for i in (0..380).step_by(2) {
                x[(i + 1, 1)] = x[(i, 1)];
            }
            let y = x.col_iter(1).map(|t| (1.17 * t + 0.52 - 0.7 * t.ln() + 1.3 * (t - 7.3).ln()) / t).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(7.6, 9.3);
        let law = propose(&x, &y).unwrap();
        let (fresh, truth) = draw(11., 23.);
        assert!(fvu(&values(&law, &fresh), &truth).unwrap() < 1e-18, "{law}");
        y[241] += 0.003;
        assert!(propose(&x, &y).is_none());
    }
}
