//! A product of raw powers and up to two nonlinear factors need not look
//! separable in the observed units. In log-magnitude space its linear part
//! vanishes on projection away from the raw powers. The remaining *signed*
//! pair search uses a Gram matrix and a parity word, not a Cartesian grid of
//! all powers of all axes. A small rational correction is fitted afterwards.
use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::{Columns, Expr, Mat};
use std::array::from_fn;

const N: usize = 32;
const D: usize = 4;
type Trace = [f64; N];
type Powers = [i8; D];

#[inline]
fn dot(x: &Trace, y: &Trace) -> f64 {
    let mut lanes = [0.; 4];
    for (x, y) in x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
        for k in 0..4 {
            lanes[k] = x[k].mul_add(y[k], lanes[k]);
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

fn mean(v: &Trace) -> f64 {
    v.iter().sum::<f64>() / N as f64
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Link {
    Id,
    Log,
    Root,
    Sin,
    Cos,
    Exp,
    Inverse,
}
use Link::*;
impl Link {
    fn trace(self, u: Trace) -> Trace {
        match self {
            Id => u,
            Log => u.map(|t| t.abs().ln()),
            Root => u.map(f64::sqrt),
            Sin => u.map(f64::sin),
            Cos => u.map(f64::cos),
            Exp => u.map(f64::exp),
            Inverse => u.map(f64::recip),
        }
    }
    fn expr(self, u: Expr) -> Expr {
        match self {
            Id => u,
            Log => u.abs().log(),
            Root => u.sqrt(),
            Sin => u.sin(),
            Cos => u.cos(),
            Exp => u.exp(),
            Inverse => u.recip(),
        }
    }
}

#[derive(Clone, Copy)]
enum Input {
    Unary(Link, usize),
    Product(usize, usize),
    Ratio(usize, usize),
    Sum(usize, usize, bool),
}
impl Input {
    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::Unary(f, i) => f.expr(x(i)),
            Self::Product(i, j) => x(i) * x(j),
            Self::Ratio(i, j) => x(i) / x(j),
            Self::Sum(i, j, false) => x(i) + x(j),
            Self::Sum(i, j, true) => x(i) - x(j),
        }
    }
}

#[derive(Clone, Copy)]
struct Factor {
    arg: Input,
    outer: Link,
}
impl Factor {
    fn expr(self) -> Expr {
        self.outer.expr(self.arg.expr())
    }
    fn cost(self) -> i32 {
        if matches!(self.arg, Input::Unary(Id, _)) { 1 } else { 2 }
    }
}

fn signs(v: &Trace) -> u32 {
    v.iter().enumerate().fold(0, |w, (k, t)| w | (u32::from(t.is_sign_negative()) << k))
}

struct Plane {
    u: [Trace; D],
    r: [[f64; D]; D],
    masks: [u32; D],
    d: usize,
}

impl Plane {
    fn new(axes: &[Trace]) -> Option<Self> {
        let mut b = Self { u: [[0.; N]; D], r: [[0.; D]; D], masks: [0; D], d: axes.len() };
        for (i, &v) in axes.iter().enumerate() {
            b.masks[i] = signs(&v);
            let mut u = v.map(|v| v.abs().ln());
            let m = mean(&u);
            for t in &mut u {
                *t -= m;
            }
            for j in 0..i {
                let a = dot(&b.u[j], &u);
                b.r[i][j] = a;
                for (u, &w) in u.iter_mut().zip(&b.u[j]) {
                    *u -= a * w;
                }
            }
            let n = dot(&u, &u).sqrt();
            if !(n > 1e-8 && n.is_finite()) {
                return None;
            }
            b.r[i][i] = n;
            b.u[i] = u.map(|t| t / n);
        }
        Some(b)
    }

    fn project(&self, x: Trace) -> Option<Image> {
        let mut v = x.map(|t| t.abs().ln());
        let level = mean(&v);
        if !level.is_finite() {
            return None;
        }
        for z in &mut v {
            *z -= level;
        }
        let mut p = [0.; D];
        for (i, q) in self.u[..self.d].iter().enumerate() {
            p[i] = dot(q, &v);
            for (u, &a) in v.iter_mut().zip(q) {
                *u -= p[i] * a;
            }
        }
        for i in (0..self.d).rev() {
            p[i] /= self.r[i][i];
            for k in 0..i {
                p[k] -= p[i] * self.r[i][k];
            }
        }
        Some(Image { sign: signs(&x), w: dot(&v, &v), v, p })
    }

    fn round(&self, mask: u32, mut a: [f64; D], limit: f64) -> Option<(Powers, f64)> {
        let mut p = [0i8; D];
        let mut parity = mask;
        let mut err = 0.;
        for j in (0..self.d).rev() {
            let step = if matches!(self.masks[j], 0 | u32::MAX) { 1 } else { 2 };
            let q = (a[j] * (2. / step as f64)).round();
            if q.abs() > 12. {
                return None;
            }
            p[j] = q as i8 * step;
            if p[j].unsigned_abs() % 4 == 2 {
                parity ^= self.masks[j];
            }
            let offset = a[j] - 0.5 * f64::from(p[j]);
            err += (offset * self.r[j][j]).powi(2);
            if err >= limit {
                return None;
            }
            for i in 0..j {
                a[i] += offset * self.r[j][i] / self.r[i][i];
            }
        }
        let changes = parity.count_ones();
        (changes.min(N as u32 - changes) <= 1).then_some((p, err))
    }
}

struct Image {
    sign: u32,
    w: f64,
    v: Trace,
    p: [f64; D],
}
struct Field {
    item: Option<Factor>,
    image: Image,
    dot: f64,
}

#[derive(Clone, Copy)]
struct Candidate {
    score: f64,
    powers: Powers,
    fields: [(usize, i8); 2],
}

fn shortlist(plane: &Plane, atoms: &[Field], y: &Image) -> Vec<Candidate> {
    const KEEP: usize = 10;
    let mut out: Vec<Candidate> = Vec::with_capacity(KEEP + 1);
    let mut cut = 0.02 * N as f64;
    for (j, b) in atoms.iter().enumerate() {
        for (i, a) in atoms[..=j].iter().enumerate() {
            let scale = a.image.w + b.image.w + y.w;
            let distance = dot(&a.image.v, &b.image.v);
            let pair = a.item.map_or(0, Factor::cost) + b.item.map_or(0, Factor::cost);
            let price = (1 << pair) as f64;
            for s in [1i8, -1] {
                if i == 0 && s < 0 {
                    break;
                }
                let left = scale - 2. * a.dot * f64::from(s);
                let cross = 2. * (distance * f64::from(s) - b.dot);
                for t in [1i8, -1] {
                    if (i == j && s != t) || (j == 0 && t < 0) {
                        continue;
                    }
                    let err = (left + f64::from(t) * cross).max(0.);
                    if err * price >= cut {
                        continue;
                    }
                    let p = from_fn(|k| y.p[k] - f64::from(s) * a.image.p[k] - f64::from(t) * b.image.p[k]);
                    let Some((powers, drift)) = plane.round(y.sign ^ a.image.sign ^ b.image.sign, p, cut / price - err) else { continue };
                    let score = price * (err + drift + 1e-14);
                    if score >= cut {
                        continue;
                    }
                    let at = out.partition_point(|c| c.score < score);
                    out.insert(at, Candidate { score, powers, fields: [(i, s), (j, t)] });
                    if out.len() >= KEEP {
                        out.truncate(KEEP);
                        cut = out[KEEP - 1].score;
                    }
                }
            }
        }
    }
    out
}

impl Candidate {
    fn expr(self, axes: &[Trace], bank: &[Field]) -> Expr {
        let mut e = Expr::one();
        for (i, &p) in self.powers.iter().enumerate() {
            if p == 0 {
                continue;
            }
            let x = Expr::sym(i);
            let u = if p % 2 != 0 && axes[i][0] < 0. { -x } else { x };
            e = e * u.powr(i128::from(p), 2);
        }
        for (i, p) in self.fields {
            if let Some(f) = bank[i].item {
                e = e * f.expr().powi(p.into());
            }
        }
        e
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(2..=D).contains(&d) || n < 80 {
        return None;
    }
    let ids: [usize; N] = from_fn(|i| i * n / N);
    let axes = (0..d).map(|j| ids.map(|i| x[(i, j)])).collect::<Vec<_>>();
    let plane = Plane::new(&axes)?;
    let target = plane.project(ids.map(|i| y[i]))?;
    let mut fields = vec![Field { item: None, image: plane.project([1.; N])?, dot: 0. }];
    let mut add = |arg: Input, v: Trace, links: &[Link]| {
        for &outer in links {
            let Some(image) = plane.project(outer.trace(v)) else { continue };
            if image.w <= 1e-11 || image.w > 1e5 {
                continue;
            }
            let item = Some(Factor { arg, outer });
            fields.push(Field { item, dot: dot(&image.v, &target.v), image });
        }
    };
    for (i, &a) in axes.iter().enumerate() {
        add(Input::Unary(Id, i), a, &[Sin, Cos, Log, Exp]);
        for f in [Root, Log, Sin, Cos, Inverse] {
            add(Input::Unary(f, i), f.trace(a), &[Sin, Cos, Log, Root, Exp]);
        }
        for (j, &b) in axes.iter().enumerate() {
            if j <= i {
                add(Input::Product(i, j), from_fn(|k| a[k] * b[k]), &[Sin, Cos, Exp]);
            }
            if i == j {
                continue;
            }
            add(Input::Ratio(i, j), from_fn(|k| a[k] / b[k]), &[Sin, Cos, Exp]);
            if j < i {
                for minus in [false, true] {
                    add(Input::Sum(i, j, minus), from_fn(|k| a[k] + if minus { -b[k] } else { b[k] }), &[Id, Log, Root, Sin, Cos]);
                }
            }
        }
    }
    let best = shortlist(&plane, &fields, &target);
    if best.is_empty() {
        return None;
    }
    let cols = Columns::new(x);
    let mut z = Vec::with_capacity(n);
    for c in best {
        let envelope = c.expr(&axes, &fields);
        if envelope.is_constant() {
            continue;
        }
        let Some(m) = predict(&envelope, &cols) else { continue };
        z.clear();
        z.extend(y.iter().zip(&m).map(|(y, w)| y / w));
        if !z.iter().all(|v| v.is_finite()) {
            continue;
        }
        let mean = z.iter().sum::<f64>() / n as f64;
        let factor = if mean.is_normal() && z.iter().all(|v| (v - mean).abs() <= 1e-13 * mean.abs()) {
            constant(mean)
        } else {
            let Some(e) = super::propose(x, &z).or_else(|| crate::implicit_basis::correction(x, &z)) else { continue };
            e
        };
        let law = envelope * factor;
        if let Some(p) = predict(&law, &cols)
            && fvu(&p, y).is_some_and(|e| e < 1e-22)
            && p.iter().zip(y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs())
        {
            return Some(law);
        }
    }
    None
}
