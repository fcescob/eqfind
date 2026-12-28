//! Two unknown atoms need not be sampled at their correct parameter
//! values. Project out affine terms on both sides of the response. In
//! the quotient each atom traces a curve on the unit sphere; at a true
//! relation the two curves meet, up to sign. Match their tangent planes
//! to nominate parameters, then solve the nonlinear intersection and
//! test a fully reconstructed quotient against the original observations.
use super::{Dictionary, Words};
use eqfind_core::{
    Columns, Expr, Fun, Mat,
    check::{fvu, predict},
    linalg::{QrFactor, lstsq_gelsy, median},
};
use std::array::from_fn;
const K: usize = 16;
const N: usize = 40;
const D: usize = 9;
// Padded to a full reduction block even for the widest input.
const W: usize = D.next_multiple_of(4);
const _: () = assert!(2 * D + K <= N);
type Image = [f64; K];
type Data = [f64; N];
#[inline]
fn dot<const L: usize>(x: &[f64; L], y: &[f64; L]) -> f64 {
    const { assert!(L.is_multiple_of(4)) };
    let mut p = [0.; 4];
    for (v, u) in x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
        for j in 0..4 {
            p[j] = v[j].mul_add(u[j], p[j]);
        }
    }
    p[0] + p[1] + (p[2] + p[3])
}
#[inline]
fn axpy<const L: usize>(x: &mut [f64; L], a: f64, y: &[f64; L]) {
    for (v, w) in x.iter_mut().zip(y) {
        *v = a.mul_add(*w, *v);
    }
}
fn sq<const L: usize>(v: &[f64; L]) -> f64 {
    dot(v, v)
}
struct Lens {
    sample: Mat,
    cols: [Data; 2],
    views: [[Data; K]; 2],
    basis: [[Data; D]; 2],
    d: usize,
    level: f64,
}
impl Lens {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        let d = 1 + x.cols();
        let level = median(&y[..N].iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !level.is_normal() {
            return None;
        }
        let w: Data = from_fn(|i| level / y[i].hypot(level));
        let load: Data = from_fn(|i| -y[i] / y[i].hypot(level));
        let cols = [w, load];
        let sample = Mat::from_fn(N, 2 * d, |i, j| cols[j / d][i] * if j % d == 0 { 1. } else { x[(i, j % d - 1)] });
        let qr = QrFactor::new(&sample);
        if (0..2 * d).any(|i| qr.r_col(i)[i].abs() < 1e-14) {
            return None;
        }
        // The second QR reverses the numerator/denominator roles. The
        // trailing block of each factor measures how much of a sampled
        // atom is explained only once the other side is introduced.
        let mut basis = [[[0.; N]; D]; 2];
        let swap = Mat::from_fn(N, 2 * d, |i, j| sample[(i, (j + d) % (2 * d))]);
        let other = QrFactor::new(&swap);
        for (side, f) in [&qr, &other].into_iter().enumerate() {
            for j in 0..d {
                basis[side][j][d + j] = 1.;
                f.apply_q(&mut basis[side][j]);
                for i in 0..N {
                    basis[side][j][i] *= cols[side][i]
                }
            }
        }
        // Rotate the residual coordinates with a short Walsh matrix
        // and absorb the row scaling into the tests once per fit.
        let mut views = [[[0.; N]; K]; 2];
        for j in 0..K {
            let mut probe = [0.; N];
            for k in 0..K {
                probe[2 * d + k] = if (k & j).count_ones() % 2 == 0 { 0.25 } else { -0.25 }
            }
            qr.apply_q(&mut probe);
            for side in 0..2 {
                views[side][j] = from_fn(|i| probe[i] * cols[side][i]);
            }
        }
        Some(Self { sample, cols, views, basis, d, level })
    }
    fn project(&self, x: &Data, den: bool) -> Image {
        let h = &self.views[den as usize];
        from_fn(|j| dot(&h[j], x))
    }
    fn witness(&self, x: &Data, den: bool) -> [f64; W] {
        from_fn(|i| if i < self.d { dot(x, &self.basis[den as usize][i]) } else { 0. })
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Map {
    Linear,
    Inv,
    Square,
    Log,
    Root,
    Exp,
    Tanh,
    Atan,
    Sin,
    Cos,
    Power,
    Abs,
}
#[derive(Clone, Copy, Debug)]
struct Unit {
    f: Map,
    v: usize,
    k: f64,
    den: bool,
}
impl Unit {
    fn at(&self, b: &Dictionary<N>) -> Data {
        let u = b.v[self.v];
        let k = self.k;
        match self.f {
            Map::Linear => u,
            Map::Inv => u.map(|x| (x + k).recip()),
            Map::Square => u.map(|x| (x + k) * (x + k)),
            Map::Log => u.map(|x| (x + k).abs().ln()),
            Map::Root => u.map(|x| (x + k).abs().sqrt()),
            Map::Exp => u.map(|x| (k * x).exp()),
            Map::Sin => u.map(|x| (k * x).sin()),
            Map::Cos => u.map(|x| (k * x).cos()),
            Map::Tanh => u.map(|x| (k * x).tanh()),
            Map::Atan => u.map(|x| (k * x).atan()),
            Map::Power => u.map(|x| x.abs().powf(k)),
            Map::Abs => u.map(|x| (x + k).abs()),
        }
    }
    fn gradient(&self, b: &Dictionary<N>, v: &Data) -> Data {
        let u = b.v[self.v];
        let k = self.k;
        match self.f {
            Map::Linear => [0.; N],
            Map::Inv => v.map(|x| -x * x),
            Map::Square => u.map(|x| 2. * (x + k)),
            Map::Log => u.map(|x| (x + k).recip()),
            Map::Root => from_fn(|i| 0.5 / v[i].copysign(u[i] + k)),
            Map::Exp => from_fn(|i| u[i] * v[i]),
            Map::Sin => u.map(|x| x * (k * x).cos()),
            Map::Cos => u.map(|x| -x * (k * x).sin()),
            Map::Tanh => from_fn(|i| u[i] * (1. - v[i] * v[i])),
            Map::Atan => u.map(|x| x / (1. + (k * x).powi(2))),
            Map::Power => from_fn(|i| u[i].abs().ln() * v[i]),
            Map::Abs => u.map(|x| (x + k).signum()),
        }
    }
    fn expr(&self, b: &Dictionary<N>) -> Expr {
        let v = b.expr(self.v);
        let k = Expr::float(self.k);
        match self.f {
            Map::Linear => v,
            Map::Inv => (v + k).recip(),
            Map::Square => (v + k).powi(2),
            Map::Log => (v + k).abs().log(),
            Map::Root => (v + k).abs().sqrt(),
            Map::Exp => (k * v).exp(),
            Map::Sin => (k * v).sin(),
            Map::Cos => (k * v).cos(),
            Map::Tanh => (k * v).apply(Fun::Tanh),
            Map::Atan => (k * v).apply(Fun::Atan),
            Map::Power => v.abs().pow(&k),
            Map::Abs => (v + k).abs(),
        }
    }
}
#[derive(Copy, Clone)]
struct Point {
    u: Unit,
    q: Image,
    r: Image,
    inv: f64,
    w: [f64; W],
}
// q is the unit image and r its derivative. Differentiating the
// normalization removes the component parallel to q.
fn point(b: &Dictionary<N>, a: &Lens, u: Unit, v: &Data, raw: Image, s: f64) -> Point {
    let inv = 1. / s.sqrt();
    let q = raw.map(|x| x * inv);
    let g = u.gradient(b, v);
    let mut r = a.project(&g, u.den);
    let h = dot(&q, &r);
    axpy(&mut r, -h, &q);
    for t in &mut r {
        *t *= inv
    }
    Point { u, q, r, inv, w: a.witness(v, u.den).map(|t| t * inv) }
}
fn step(a: &Point, b: &Point) -> Option<(f64, f64, f64)> {
    let corr = dot(&a.q, &b.q);
    let s = corr.signum();
    let mut d = a.q;
    axpy(&mut d, -s, &b.q);
    let x = sq(&a.r);
    let z = -s * dot(&a.r, &b.r);
    let y = sq(&b.r);
    let m = -dot(&d, &a.r);
    let n = s * dot(&d, &b.r);
    let (du, dv) = if x <= 1e-26 {
        if y > 0. { (0., n / y) } else { (0., 0.) }
    } else if y <= 1e-26 {
        (m / x, 0.)
    } else {
        let det = x * y - z * z;
        if !(det > 1e-12 * x * y) {
            return None;
        }
        ((m * y - n * z) / det, (n * x - m * z) / det)
    };
    axpy(&mut d, du, &a.r);
    axpy(&mut d, -s * dv, &b.r);
    Some((sq(&d), du, dv))
}

struct Table<'a> {
    x: &'a Mat,
    y: &'a [f64],
    lens: Lens,
    words: Words<N>,
    rays: Vec<Point>,
}
impl Table<'_> {
    fn recover(&self, a: Unit, other: Option<(Unit, f64)>) -> Option<Expr> {
        let b = &self.words.book;
        let level = self.lens.level;
        let v = a.at(b);
        let lhs = self.lens.cols[a.den as usize];
        let mut rhs: Data = from_fn(|i| -lhs[i] * v[i]);
        let first = sq(&rhs);
        if !first.is_normal() {
            return None;
        }
        if let Some((u, c)) = other {
            let w = u.at(b);
            let col = self.lens.cols[u.den as usize];
            for i in 0..N {
                rhs[i] -= c * w[i] * col[i]
            }
        }
        if sq(&rhs) < 1e-18 * first {
            return None;
        }
        let d = self.lens.d;
        let fit = lstsq_gelsy(&self.lens.sample, &rhs, Some(1e-13)).ok()?;
        let s = &fit.x;
        let basis = |i: usize, j: usize| if j == 0 { 1. } else { self.x[(i, j - 1)] };
        let q = other.map(|(u, c)| (u.at(b), u.den, c));
        for i in 0..N {
            let mut p = [0., 0.];
            for j in 0..2 * d {
                p[j / d] += s[j] * basis(i, j % d)
            }
            p[a.den as usize] += v[i];
            if let Some((w, den, c)) = &q {
                p[*den as usize] += w[i] * *c
            }
            let t = level * p[0] / p[1];
            if !((t - self.y[i]).abs() < 1e-6 * (level + self.y[i].abs())) {
                return None;
            }
        }
        let cols = Columns::new(self.x);
        for drop in [1e-10, 0.] {
            let f = |den: bool| {
                let mut t = Vec::with_capacity(d + 2);
                let c = &s[d * den as usize..d * (den as usize + 1)];
                let peak = c.iter().map(|t| t.abs()).fold(0., f64::max);
                for (j, &k) in c.iter().enumerate() {
                    if k.abs() > peak * drop {
                        t.push(Expr::float(k) * if j == 0 { Expr::one() } else { Expr::sym(j - 1) })
                    }
                }
                if a.den == den {
                    t.push(a.expr(b))
                }
                if let Some((u, k)) = other
                    && u.den == den
                {
                    t.push(Expr::float(k) * u.expr(b))
                }
                Expr::sum(t)
            };
            let e = Expr::float(level) * f(false) / f(true);
            let Some(pred) = predict(&e, &cols) else { continue };
            if fvu(&pred, self.y)? < 1e-20 && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() < 2e-7 * (y.abs() + level)) {
                return Some(e);
            }
        }
        None
    }
    fn refine(&self, mut u: Unit, mut v: Unit) -> Option<Expr> {
        let mut before = f64::INFINITY;
        for _ in 0..11 {
            let a = self.at_point(u)?;
            let b = self.at_point(v)?;
            let c = dot(&a.q, &b.q);
            let d: Image = from_fn(|i| a.q[i] - c.signum() * b.q[i]);
            let e = sq(&d);
            if e < 1e-20 {
                let k = -c * b.inv / a.inv;
                return self.recover(u, Some((v, k)));
            }
            if !(e < 0.999 * before) {
                break;
            }
            let (trial, s, t) = step(&a, &b)?;
            if !(trial < 0.98 * e) {
                break;
            }
            u.k += s;
            v.k += t;
            before = e;
        }
        None
    }

    fn at_point(&self, u: Unit) -> Option<Point> {
        let v = u.at(&self.words.book);
        let raw = self.lens.project(&v, u.den);
        let n = sq(&raw);
        if !(n.is_normal() && n > 1e-22 * sq(&v)) {
            return None;
        }
        Some(point(&self.words.book, &self.lens, u, &v, raw, n))
    }

    // Follow the angle to the target-dependent subspace. The norm in
    // this quotient is divided by the energy remaining after removing
    // just the same-side affine span. Shrinking a constant or approaching
    // a duplicate column cannot by itself create a winner.
    fn track(&self, seed: &Point) -> (Point, Option<Expr>) {
        let mut a = *seed;
        let b = &self.words.book;
        let mut u = a.u;
        for _ in 0..15 {
            let v = u.at(b);
            let g = u.gradient(b, &v);
            let c = self.lens.witness(&g, u.den);
            let mut j = self.lens.project(&g, u.den);
            let scale = 1. + sq(&a.w);
            let grad = (dot(&a.q, &j) + dot(&a.w, &c)) / scale;
            axpy(&mut j, -grad, &a.q);
            let step = -dot(&a.q, &j) / (a.inv * sq(&j));
            if !step.is_finite() {
                break;
            }
            let mut accepted = false;
            for f in [1., 0.33, 0.07] {
                let update = Unit { k: u.k + f * step, ..u };
                let t = update.at(b);
                let p = self.lens.project(&t, u.den);
                let n = sq(&p);
                let c = sq(&self.lens.witness(&t, u.den));
                if !(n.is_finite() && c > n * sq(&a.w) && c > 1e-19 * sq(&t)) {
                    continue;
                }
                if n < 1e-24 * c {
                    return (a, self.recover(update, None));
                }
                let q = point(b, &self.lens, update, &t, p, n);
                if q.r.iter().all(|v| v.is_finite()) {
                    a = q;
                    u = update;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                break;
            }
        }
        (a, None)
    }
    fn insert(&mut self, u: Unit, v: &Data) -> Option<Expr> {
        let raw = self.lens.project(v, u.den);
        let n = sq(&raw);
        let amp = sq(v);
        if !(amp > 1e-100 && amp < 1e100 && n.is_finite()) {
            return None;
        }
        if n < 1e-20 * amp {
            let w = self.lens.witness(v, u.den);
            if sq(&w) > 1e-15 * amp {
                if let Some(e) = self.recover(u, None) {
                    return Some(e);
                }
            }
            return None;
        }
        let p = point(&self.words.book, &self.lens, u, v, raw, n);
        if p.r.iter().all(|v| v.is_finite()) {
            self.rays.push(p);
        }
        None
    }
    fn pairs(&self) -> Option<Expr> {
        let mut ranked = (0..self.rays.len()).map(|i| (sq(&self.rays[i].w), i)).collect::<Vec<_>>();
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut active: Vec<Point> = Vec::new();
        for (_, i) in ranked {
            let p = &self.rays[i];
            if active.iter().any(|a| a.u.f == p.u.f && a.u.v == p.u.v && a.u.den == p.u.den && dot(&a.q, &p.q).abs() > 0.85) {
                continue;
            }
            let (pt, exact) = self.track(p);
            if exact.is_some() {
                return exact;
            }
            if active.iter().any(|a| dot(&a.q, &pt.q).abs() > 0.99999 && (a.u.den == pt.u.den)) {
                continue;
            }
            active.push(pt);
            if active.len() >= 30 {
                break;
            }
        }
        let mut pool = vec![];
        for p in &active {
            let pp = sq(&p.r).sqrt();
            let pr = if pp > 1e-12 { p.r.map(|v| v / pp) } else { [0.; K] };
            for q in &self.rays {
                if p.u.f == q.u.f && p.u.v == q.u.v && p.u.den == q.u.den {
                    continue;
                }
                let c = dot(&p.q, &q.q);
                let b = dot(&pr, &q.q);
                let d0 = c * c + b * b;
                if !(d0 > 0.4) {
                    continue;
                }
                let qq = sq(&q.r).sqrt();
                let (a, d) = if qq > 1e-12 { (dot(&p.q, &q.r) / qq, dot(&pr, &q.r) / qq) } else { (0., 0.) };
                // [c a; b d] is the cross Gram matrix of the two
                // tangent frames. The largest squared singular value
                // is the cosine squared of their smallest angle.
                let aa = c * c + a * a;
                let bb = b * b + d * d;
                let ab = c * b + a * d;
                let eig = 0.5 * (aa + bb + (aa - bb).hypot(2. * ab));
                if eig < 0.978 || eig - bb < 1e-12 {
                    continue;
                }
                // Singular-vector slopes in the two orthonormal
                // planes give the initial displacements in arc length.
                let h = ab / (eig - bb);
                let z = c + b * h;
                let j = (a + d * h) / z;
                if h.abs() > 1.1 || j.abs() > 1.1 {
                    continue;
                }
                let dp = if pp > 1e-12 { h / pp } else { 0. };
                let dq = if qq > 1e-12 { j / qq } else { 0. };
                let mut witness = p.w;
                axpy(&mut witness, -z, &q.w);
                let w = if p.u.den == q.u.den { sq(&witness) } else { sq(&p.w) + sq(&q.w) };
                if !(w > 0.002 && w > 5. * (1. - eig)) {
                    continue;
                }
                let score = ((1. - eig).max(0.) + 1e-12) / (w.min(1.));
                pool.push((score, p.u, q.u, dp, dq));
            }
        }
        pool.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut seen = rustc_hash::FxHashSet::default();
        for (_, a, b, dp, dq) in pool.into_iter().filter(|(_, a, b, _, _)| seen.insert((a.f as u8, a.v, a.den, b.f as u8, b.v, b.den))).take(110) {
            if let Some(e) = self.refine(Unit { k: a.k + dp, ..a }, Unit { k: b.k + dq, ..b }).or_else(|| self.refine(a, b)) {
                return Some(e);
            }
        }
        None
    }
    fn nominate(&self, j: usize) -> f64 {
        let b = &self.words.book;
        let l = &self.lens;
        let x = &b.v[j];
        let size = sq(x).sqrt() / (N as f64).sqrt();
        let mut best: f64 = 0.;
        for &f in &[Map::Linear, Map::Sin, Map::Cos, Map::Log, Map::Root, Map::Exp, Map::Power, Map::Inv, Map::Square, Map::Abs, Map::Tanh] {
            let k = match f {
                Map::Power => 3.,
                Map::Sin | Map::Cos | Map::Tanh | Map::Exp => 1.5 / size,
                _ => 0.,
            };
            let t = Unit { v: j, k, den: false, f };
            let v = t.at(b);
            let n = sq(&v);
            if !(n > 1e-80 && n < 1e80) {
                continue;
            }
            for den in [false, true] {
                let a = sq(&l.witness(&v, den));
                if !(a > 1e-13 * n) {
                    continue;
                }
                let c = sq(&l.project(&v, den));
                best = best.max(a / (a + c));
            }
        }
        best
    }

    fn curve(&mut self, j: usize) -> Option<Expr> {
        let v = self.words.book.v[j];
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = hi - lo;
        if !(1e-18..1e15).contains(&span) {
            return None;
        }
        let d = self.x.cols();
        let mut take = |f: Map, k: f64| {
            let u = Unit { v: j, k, den: false, f };
            let v = u.at(&self.words.book);
            self.insert(u, &v).or_else(|| self.insert(Unit { den: true, ..u }, &v))
        };
        if j > d
            && let Some(e) = take(Map::Linear, 0.)
        {
            return Some(e);
        }
        // Inside and outside each endpoint, in the units of this word.
        for f in [Map::Log, Map::Root, Map::Inv, Map::Abs] {
            for exp in -5..=2 {
                let h = span * 2f64.powi(exp);
                for sign in [1., -1.].into_iter().take(1 + usize::from(exp < 0)) {
                    for k in [-lo + sign * h, -hi - sign * h] {
                        if let Some(e) = take(f, k) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        for k in 1..=16 {
            for f in [Map::Sin, Map::Cos] {
                if let Some(e) = take(f, k as f64 * (std::f64::consts::PI * 0.4) / span) {
                    return Some(e);
                }
            }
        }
        for exp in -3..=4 {
            let t = 2f64.powi(exp);
            let k = t / span;
            for f in [Map::Atan, Map::Tanh, Map::Exp] {
                if let Some(e) = take(f, k) {
                    return Some(e);
                }
            }
            if let Some(e) = take(Map::Exp, -k) {
                return Some(e);
            }
            if (-2..=2).contains(&exp) {
                for p in [t, -t] {
                    if let Some(e) = take(Map::Power, p) {
                        return Some(e);
                    }
                }
            }
        }
        None
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() >= D || y.len() < 96 {
        return None;
    }
    let lens = Lens::new(x, y)?;
    let words = Words::<N>::new(x);
    let mut t = Table { x, y, lens, words, rays: vec![] };
    for i in 1..=x.cols() {
        if let Some(e) = t.curve(i) {
            return Some(e);
        }
    }
    if let Some(e) = t.pairs() {
        return Some(e);
    }
    t.words.grow();
    let mut top = (x.cols() + 1..t.words.book.len()).map(|i| (t.nominate(i), i)).collect::<Vec<_>>();
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (rank, (_, i)) in top.into_iter().enumerate() {
        if rank < 14 {
            if let Some(e) = t.curve(i) {
                return Some(e);
            }
        } else {
            let u = t.words.book.v[i];
            let amp = (sq(&u) / N as f64).sqrt();
            if !amp.is_normal() {
                continue;
            }
            for f in [Map::Linear, Map::Sin, Map::Cos, Map::Log, Map::Root, Map::Inv, Map::Power, Map::Exp, Map::Tanh, Map::Atan, Map::Abs] {
                let k = match f {
                    Map::Power => 2.,
                    Map::Inv | Map::Root | Map::Log => amp,
                    Map::Sin | Map::Cos | Map::Exp | Map::Tanh | Map::Atan => amp.recip(),
                    _ => 0.,
                };
                let unit = Unit { v: i, k, den: false, f };
                let v = unit.at(&t.words.book);
                for den in [false, true] {
                    if let Some(e) = t.insert(Unit { den, ..unit }, &v) {
                        return Some(e);
                    }
                }
            }
        }
    }
    t.pairs()
}
