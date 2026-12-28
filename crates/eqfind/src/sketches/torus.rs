//! Search freely composed operator words modulo a period. Neither the
//! rate nor the offset has to appear in a lookup table. Select a few
//! anchor rows, eliminate the real coefficients, then intersect masks of
//! the winding numbers that remain. These bits are only a rejection
//! screen. Recover continuous coefficients and replay the uncovered
//! expression against every original row before accepting it.
mod support;
use super::{Dictionary, Op, Op::*, Words};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::lstsq_gelsy,
};
use std::{
    array::from_fn,
    f64::consts::{FRAC_PI_2, PI, TAU},
};

const W: usize = 24;
type Trace = [f64; W];
type Book = Dictionary<W>;
#[inline]
fn frac(t: f64) -> f64 {
    t - t.round()
}
#[derive(Copy, Clone)]
struct Wave {
    z: Trace,
    q: Trace,
    a: f64,
    m: f64,
    tan: bool,
    sharp: bool,
}
impl Wave {
    fn period(&self) -> f64 {
        if self.tan { PI } else { TAU }
    }
    fn err(&self) -> f64 {
        if self.sharp { 2e-8 } else { 0.0015 }
    }
    fn new(y: &[f64], a: f64, m: f64, tan: bool, sharp: bool) -> Option<(Self, [usize; W])> {
        if !m.is_normal() {
            return None;
        }
        let p = if tan { PI } else { TAU };
        let mut order: Vec<usize> = (0..y.len()).filter(|&j| tan || sharp || ((y[j] - a) / m).abs() < 0.96).collect();
        if order.len() < W {
            return None;
        }
        order.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
        let mut ids = from_fn(|i| order[((i * 7 + 5) % (W - 4) * order.len() + order.len() / 2) / (W - 4)]);
        let row = |sign: f64| (0..y.len()).max_by(|&i, &j| (sign * y[i]).total_cmp(&(sign * y[j]))).unwrap();
        ids[W - 4] = row(-1.);
        ids[W - 3] = row(1.);
        ids[W - 2] = order[0];
        ids[W - 1] = order[order.len() - 1];
        let z = from_fn(|i| (y[ids[i]] - a) / m);
        let q = z.map(|v| if tan { v.atan() / p } else { v.clamp(-1., 1.).acos() / p });
        let mut t = q;
        t.sort_unstable_by(f64::total_cmp);
        if t[W - 5] - t[4] < 0.025 {
            return None;
        }
        Some((Self { z, q, a, m, tan, sharp }, ids))
    }
}
#[derive(Copy, Clone)]
struct Match {
    u: usize,
    v: usize,
    k: f64,
    phase: f64,
    sign: f64,
    dual: bool,
}
struct Problem<'a> {
    x: &'a Mat,
    y: &'a [f64],
    wave: Wave,
    b: &'a Book,
    readout: Option<&'a support::Readout<'a>>,
}
// Try removing insignificant tail digits, then the unrounded fit.
fn near(v: f64) -> f64 {
    let mut step = 1.;
    for _ in 0..14 {
        let w = (v * step).round() / step;
        if (w - v).abs() <= 3e-12 * (1. + v.abs()) {
            return w;
        }
        step *= 10.
    }
    v
}

impl Problem<'_> {
    fn finish(&self, h: Match) -> Option<Expr> {
        if let Some(view) = self.readout {
            return view.dual(self.b, h);
        }
        let w = &self.wave;
        let b = self.b;
        let u = &b.v[h.u];
        let v = &b.v[h.v];
        let per = w.period();
        let mut k = h.k;
        let mut c = h.phase * per;
        let mut gain = w.m;
        let mut bias = w.a;
        let mut l = h.sign;
        let nc = 2 + usize::from(h.dual);
        let cols = nc + if w.sharp { 0 } else { 2 };
        let mut a = Mat::filled(W, cols, 1.);
        let mut rhs = [0.; W];
        let mut last = f64::INFINITY;
        for _ in 0..7 {
            let mut mag = 0.;
            for i in 0..W {
                let t = k * u[i] + l * v[i] + c;
                let der = if w.tan {
                    let r = frac(w.q[i] - t / per) * per;
                    rhs[i] = r;
                    mag += r * r;
                    1.
                } else {
                    let (s, r) = t.sin_cos();
                    let y = w.z[i] * w.m + w.a;
                    rhs[i] = (y - bias) - gain * r;
                    mag += (rhs[i] / w.m).powi(2);
                    if !w.sharp {
                        a[(i, nc)] = r;
                    }
                    -gain * s
                };
                a[(i, 0)] = der * u[i];
                a[(i, 1)] = der;
                if h.dual {
                    a[(i, 2)] = der * v[i]
                }
            }
            if mag < 1e-27 {
                break;
            }
            if !(mag < 0.2 && mag < last * 0.99) {
                return None;
            }
            last = mag;
            let solved = lstsq_gelsy(&a, &rhs, Some(1e-13)).ok()?;
            if solved.rank < cols {
                return None;
            }
            let val = solved.x;
            k += val[0];
            c += val[1];
            if h.dual {
                l += val[2];
            }
            if !w.sharp {
                gain += val[nc];
                bias += val[nc + 1];
            }
        }
        if !k.is_finite() || !c.is_finite() || !(gain > 0.) {
            return None;
        }
        for j in 0..W {
            let t = k * u[j] + l * v[j] + c;
            let err = if w.tan { frac(w.q[j] - t / per) } else { (bias + gain * t.cos() - w.a) / w.m - w.z[j] };
            if !(err.abs() < 2e-8) {
                return None;
            }
        }
        for simple in [true, false] {
            let scalar = |x: f64| {
                let v = if simple { near(x) } else { x };
                if v.abs() < 1e6 && v.fract() == 0. { Expr::int(v as i128) } else { Expr::float(v) }
            };
            let mut t = scalar(k) * b.expr(h.u);
            if l != 0. {
                t = t + scalar(l) * b.expr(h.v)
            }
            let law = if w.tan {
                (t + scalar(c)).tan()
            } else {
                let q = (c / FRAC_PI_2).round();
                let arg = t + scalar(c - q * FRAC_PI_2);
                let z = match (q as i32).rem_euclid(4) {
                    0 => arg.cos(),
                    1 => -arg.sin(),
                    2 => -arg.cos(),
                    _ => arg.sin(),
                };
                scalar(bias) + scalar(gain) * z
            };
            let Some(pred) = predict(&law, &Columns::new(self.x)) else { continue };
            if fvu(&pred, self.y).is_some_and(|e| e < 1e-18) && pred.iter().zip(self.y).all(|(&p, &v)| (p - v).abs() <= 1e-7 * (w.m + v.abs())) {
                return Some(law);
            }
        }
        None
    }
    #[inline]
    fn confirm(&self, h: Match) -> Option<Expr> {
        let w = &self.wave;
        let a = &self.b.v[h.u];
        let b = &self.b.v[h.v];
        let inv = 1. / w.period();
        let tol = w.err() * 10.;
        let test = |j: usize| {
            let f = frac((h.k * a[j] + h.sign * b[j]) * inv + h.phase);
            let t = if w.tan { frac(f - w.q[j]) } else { f.abs() - w.q[j] };
            t.abs() < tol
        };
        if (0..W - 4).all(test) { self.finish(h) } else { None }
    }
}

// Endpoints of the tolerance interval suffice: its diameter is
// smaller than one bin. The radius also covers roundoff accumulated
// over the 63 steps of the 32-bit recurrence.
const BINS: usize = 64;
#[derive(Copy, Clone)]
struct Turn(u32);
impl Turn {
    #[inline(always)]
    fn of(t: f64) -> Self {
        Self(((t - t.round()) * 4294967296.).round() as i32 as u32)
    }
    #[inline(always)]
    fn slot(self) -> usize {
        (self.0 >> 26) as usize
    }
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        Self(self.0.wrapping_add(other.0))
    }
    #[inline(always)]
    fn minus(self, other: Self) -> Self {
        Self(self.0.wrapping_sub(other.0))
    }
}
struct Grid {
    left: [u64; BINS],
    right: [u64; BINS],
}
impl Grid {
    fn new() -> Self {
        Self { left: [0; BINS], right: [0; BINS] }
    }
    #[inline]
    fn hash(x: f64) -> usize {
        Turn::of(x).slot()
    }
    #[inline]
    fn fill(&mut self, p: &Pivot, tol: f64) {
        self.left.fill(0);
        self.right.fill(0);
        let radius = Turn::of(tol + 4e-8);
        let r = Turn::of(p.r);
        let s = Turn::of(p.s);
        let mut a = Turn::of(-p.r * p.n as f64);
        let mut b = Turn::of(-p.s * p.n as f64);
        for n in 0..=2 * p.n {
            let bit = 1u64 << n;
            self.left[a.minus(radius).slot()] |= bit;
            self.left[a.plus(radius).slot()] |= bit;
            self.right[b.minus(radius).slot()] |= bit;
            self.right[b.plus(radius).slot()] |= bit;
            a = a.plus(r);
            b = b.plus(s);
        }
    }
}
// With reference i and baseline j, the other anchors have coordinates
// r and s in units of that baseline. For a known second word v, the
// difference of the lifted angles minus v is linear in the first word.
// Multiplying the integer turn at j by r and s thus predicts its two
// remaining residues, irrespective of the rate and common intercept.
struct Pivot {
    i: usize,
    j: usize,
    k: usize,
    l: usize,
    p: f64,
    r: f64,
    s: f64,
    n: i32,
}
impl Pivot {
    fn choose(t: &Trace, w: &Wave) -> Option<Self> {
        let mut ids = from_fn::<_, { W - 4 }, _>(|i| i);
        ids.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        let mut best = f64::INFINITY;
        let mut pick = None;
        for v in ids.windows(9) {
            let i = v[0];
            let j = v[8];
            let width = t[j] - t[i];
            if !(width > 1e-10 && width < 1e10) {
                continue;
            }
            let k = v[3];
            let l = v[6];
            let r = (t[k] - t[i]) / width;
            let s = (t[l] - t[i]) / width;
            let marks = (r - 0.31).abs() + (s - 0.72).abs();
            let loss = marks + 0.07 * ((width / 3.).ln()).abs();
            if loss < best {
                best = loss;
                pick = Some(Self { i, j, k, l, p: width, r, s, n: ((width * 19. / w.period()).ceil() as i32).clamp(2, 30) + 1 });
            }
        }
        pick
    }
}
impl Problem<'_> {
    fn sweep(&self, u: usize, end: usize, grid: &mut Grid) -> Option<Expr> {
        let w = &self.wave;
        let t = &self.b.v[u];
        let pv = Pivot::choose(t, w)?;
        let i = pv.i;
        let inv = w.period().recip();
        let tol = 4. * w.err();
        grid.fill(&pv, tol);
        let q = &w.q;
        for v in 0..end {
            if v == u {
                continue;
            }
            let h = &self.b.v[v];
            let rel = |j| frac((h[j] - h[i]) * inv);
            let d = rel(pv.j);
            let r = rel(pv.k);
            let s = rel(pv.l);
            for &sign in if v == 0 { &[0.][..] } else { &[1., -1.][..] } {
                let anchor = q[i] + sign * d;
                let tk = q[i] + sign * r;
                let tl = q[i] + sign * s;
                for &edge in if w.tan { &[1.][..] } else { &[1., -1.][..] } {
                    let drift = edge * q[pv.j] - anchor;
                    let a = tk + pv.r * drift;
                    let hit = |slots: &[u64; BINS], z: f64, theta: f64| slots[Grid::hash(theta - z)] | if w.tan { 0 } else { slots[Grid::hash(-theta - z)] };
                    let first = hit(&grid.left, a, q[pv.k]);
                    if first == 0 {
                        continue;
                    }
                    let mut mask = first & hit(&grid.right, tl + pv.s * drift, q[pv.l]);
                    while mask != 0 {
                        let n = mask.trailing_zeros() as i32 - pv.n;
                        mask &= mask - 1;
                        let f = drift + n as f64;
                        let k = f / (pv.p * inv);
                        let phase = frac(q[i] - (k * t[i] + sign * h[i]) * inv);
                        if let Some(e) = self.confirm(Match { u, v, k, sign, phase, dual: false }) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }

    // Two free rates require two independent integer windings. Translate
    // the target cells along one winding and intersect the masks of the
    // other; materialize just the surviving pairs of real rates.
    fn pair(&self, u: usize, v: usize, grid: &mut Grid) -> Option<Expr> {
        let a = &self.b.v[u];
        let b = &self.b.v[v];
        let w = &self.wave;
        let per = w.period();
        let scale = per.recip();
        let q = &w.q;
        // A low-diameter simplex in the plane of the two words. Pick the
        // other two corners by volume, then use their barycentric coordinates
        // to eliminate both real coefficients from the winding equations.
        let mut ids = from_fn::<_, 10, _>(|i| i);
        let size = |i: usize| a[i].abs().max(b[i].abs());
        let mut i = 0;
        let mut mx = size(i);
        for h in 1..10 {
            if size(h) < mx {
                mx = size(h);
                i = h
            }
        }
        let dx = |j: usize| (a[j] - a[i]) * scale;
        let dy = |j: usize| (b[j] - b[i]) * scale;
        let width = |j: usize| dx(j).abs() + dy(j).abs();
        let mut j = i;
        let mut usable = 0;
        let mut spread = 0.;
        for h in 0..10 {
            let r = width(h);
            if r < 2.1 {
                ids[usable] = h;
                usable += 1;
                if r > spread {
                    j = h;
                    spread = r;
                }
            }
        }
        let span = if usable >= 6 {
            &ids[..usable]
        } else {
            ids = from_fn(|z| z);
            j = *ids.iter().max_by(|&&i, &&j| width(i).total_cmp(&width(j)))?;
            &ids[..]
        };
        let x = dx(j);
        let y = dy(j);
        let height = |r: usize| x * dy(r) - y * dx(r);
        let k = *span.iter().max_by(|&&i, &&j| height(i).abs().total_cmp(&height(j).abs()))?;
        let det = height(k);
        if !(det.abs() > 1e-10 * width(j).powi(2)) {
            return None;
        }
        let inv = det.recip();
        let z = dx(k);
        let t = dy(k);
        let coeff = |r: usize| {
            let a = (t * dx(r) - z * dy(r)) * inv;
            let b = height(r) * inv;
            (a, b)
        };
        let mut best = [(0., 0usize, 0., 0.); 2];
        for &h in span {
            if h == i || h == j || h == k {
                continue;
            }
            let (r, s) = coeff(h);
            let value = frac(r).abs().min(frac(s).abs());
            let point = (value, h, r, s);
            if value > best[0].0 {
                best[1] = best[0];
                best[0] = point
            } else if value > best[1].0 {
                best[1] = point
            }
        }
        let [(_, h, r, rr), (score, g, s, ss)] = best;
        if score < 1e-9 {
            return None;
        }
        let count = |j: usize| ((width(j) * 13.).ceil() as i32).clamp(2, 30) + 1;
        let np = count(j);
        let nq = count(k);
        let tol = 4. * w.err();
        grid.fill(&Pivot { i, j, k, l: g, p: 0., r, s, n: np }, tol);
        let p0 = Turn::of(q[h]);
        let p1 = Turn::of(-q[h]);
        let u0 = Turn::of(q[g]);
        let u1 = Turn::of(-q[g]);
        let dr = Turn::of(rr);
        let ds = Turn::of(ss);
        let options = if w.tan { &[1.][..] } else { &[1., -1.][..] };
        for &sj in options {
            let dj = sj * q[j] - q[i];
            for &sk in options {
                let dk = sk * q[k] - q[i];
                let ax = q[i] + dj * r + dk * rr;
                let ay = q[i] + dj * s + dk * ss;
                let mut a0 = Turn::of(ax - rr * nq as f64);
                let mut a1 = Turn::of(ay - ss * nq as f64);
                for m in -nq..=nq {
                    let m = m as f64;
                    let first = grid.left[p0.minus(a0).slot()] | if w.tan { 0 } else { grid.left[p1.minus(a0).slot()] };
                    a0 = a0.plus(dr);
                    let mut mask = first & (grid.right[u0.minus(a1).slot()] | if w.tan { 0 } else { grid.right[u1.minus(a1).slot()] });
                    a1 = a1.plus(ds);
                    while mask != 0 {
                        let n = mask.trailing_zeros() as i32 - np;
                        mask &= mask - 1;
                        let p = dj + n as f64;
                        let l = dk + m;
                        let rate = (p * t - l * y) * inv;
                        let factor = (l * x - p * z) * inv;
                        let phase = frac(q[i] - (rate * a[i] + factor * b[i]) * scale);
                        if let Some(e) = self.confirm(Match { u, v, k: rate, sign: factor, phase, dual: true }) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }
    fn solve(&self, edges: &[usize]) -> Option<Expr> {
        let mut grid = Grid::new();
        for i in 0..edges.len() - 1 {
            let end = edges[edges.len() - 1 - i];
            for u in edges[i].max(1)..edges[i + 1] {
                if let Some(e) = self.sweep(u, end, &mut grid) {
                    return Some(e);
                }
            }
        }
        for u in 2..edges[2] {
            for v in 1..u {
                if let Some(e) = self.pair(u, v, &mut grid) {
                    return Some(e);
                }
            }
        }
        None
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 80 || x.cols() > 9 {
        return None;
    }
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let m = (hi - lo) * 0.5;
    let a = lo.midpoint(hi);
    if !m.is_normal() {
        return None;
    }
    let mut views = vec![];
    let peak = lo.abs().max(hi.abs());
    if peak <= 1. + 1e-14 {
        views.push((0., 1., false))
    }
    if hi - lo > 0.1 && peak > 1.0 && coherence(y, 0., 1., true) < 0.18 {
        views.push((0., 1., true))
    }
    let energy = y.iter().map(|t| ((t - a) / m).powi(2)).sum::<f64>() / y.len() as f64;
    if (0.25..0.8).contains(&energy) && coherence(y, a, m, false) < 0.22 && (a.abs() > 1e-12 || (m - 1.).abs() > 1e-12) {
        views.push((a, m, false))
    }
    for (a, m, tan) in views {
        if let Some(e) = search(x, y, a, m, tan) {
            return Some(e);
        }
    }
    contextual(x, y).or_else(|| support::propose(x, y))
}
fn search(x: &Mat, y: &[f64], a: f64, m: f64, tan: bool) -> Option<Expr> {
    let (wave, ids) = Wave::new(y, a, m, tan, a == 0. && m == 1.)?;
    let mut words = Words::<W>::new(&x.select_rows(&ids));
    words.grow();
    words.grow();
    let p = Problem { x, y, wave, b: &words.book, readout: None };
    p.solve(&words.ends)
}

// Circular moments on the original rows. A rapidly winding angle
// should not remain confined to a narrow part of its phase circle.
fn coherence(y: &[f64], a: f64, m: f64, tan: bool) -> f64 {
    let mut sums = [0.; 6];
    let mut tails = 0;
    let mut count = 0.;
    for &v in y {
        let t = (v - a) / m;
        if !t.is_finite() {
            return f64::INFINITY;
        }
        if tan {
            let s = 2. * t / (1. + t * t);
            let c = (1. - t * t) / (1. + t * t);
            let mut p = s;
            let mut q = c;
            for pair in sums.chunks_exact_mut(2) {
                pair[0] += p;
                pair[1] += q;
                (p, q) = (p * c + q * s, q * c - p * s)
            }
            tails += usize::from(t.abs() > 2.);
        } else {
            if t.abs() > 1. + 8e-12 {
                return f64::INFINITY;
            }
            let mut b = 1.;
            let mut f = t;
            for q in &mut sums {
                *q += f;
                (b, f) = (f, 2. * t * f - b);
            }
            tails += usize::from(t.abs() > 0.961);
        }
        count += 1.;
    }
    if (tails as f64) < count * 0.04 {
        return f64::INFINITY;
    }
    sums.iter().map(|z| z * z).sum::<f64>() / (count * count)
}

#[derive(Copy, Clone)]
struct Action {
    op: Op,
    word: usize,
}
impl Action {
    fn apply(&self, y: f64, v: f64) -> f64 {
        match self.op {
            Sum => y - v,
            Diff => y + v,
            Mul => y / v,
            Div => y * v,
            Inv => y.recip(),
            Log => y.exp(),
            Exp => y.ln(),
            Square => y.sqrt(),
            Cube => y.cbrt(),
            Root => y * y,
            Sin => y.asin(),
            Cos => y.acos(),
            Tan => y.atan(),
            One => y,
            _ => unreachable!(),
        }
    }
    fn output(&self, t: Expr, b: &Dictionary<SCREEN>) -> Expr {
        match self.op {
            Sum => t + b.expr(self.word),
            Diff => t - b.expr(self.word),
            Div => t / b.expr(self.word),
            Mul => t * b.expr(self.word),
            Inv => t.recip(),
            Log => t.abs().log(),
            Exp => t.exp(),
            Square => t.powi(2),
            Cube => t.powi(3),
            Root => t.abs().sqrt(),
            Sin => t.sin(),
            Cos => t.cos(),
            Tan => t.tan(),
            One => t,
            _ => unreachable!(),
        }
    }
}
const SCREEN: usize = 64;
#[derive(Copy, Clone)]
struct Chart {
    action: Action,
    tan: bool,
    unit: bool,
    score: f64,
}
fn envelope(y: &[f64]) -> (f64, f64) {
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lo.midpoint(hi), (hi - lo) * 0.5)
}
fn assess(op: Action, trace: &[f64; SCREEN]) -> Option<Chart> {
    let (a, m) = envelope(trace);
    if !(m > 1e-12 && a.is_finite() && m.is_finite()) {
        return None;
    }
    let peak = m + a.abs();
    let unit = peak <= 1. + 5e-14 && m > 0.95;
    let mut hits = 0;
    let mut sums = [0.; 4];
    let scale = if unit { 1. } else { m };
    let base = if unit { 0. } else { a };
    for &v in trace {
        let z = (v - base) / scale;
        let z2 = z * z;
        let c2 = 2. * z2 - 1.;
        sums[0] += z;
        sums[1] += c2;
        sums[2] += z * (2. * c2 - 1.);
        sums[3] += 2. * c2 * c2 - 1.;
        hits += usize::from(z2 > 0.97)
    }
    let mut score = sums.iter().map(|x| x * x).sum::<f64>() / (SCREEN as f64);
    if score < 24. && hits >= 2 {
        score += if unit { -14. + 1e3 * (1. - peak) } else { 0. };
        return Some(Chart { action: op, tan: false, unit, score });
    }
    if m > 6. && m - a.abs() > 1. {
        let mut h = [0.; 4];
        for &v in trace {
            let c = (1. - v * v) / (1. + v * v);
            let s = 2. * v / (1. + v * v);
            h[0] += c;
            h[1] += s;
            h[2] += c * c - s * s;
            h[3] += 2. * s * c;
        }
        score = h.iter().map(|x| x * x).sum::<f64>() / (SCREEN as f64);
        if score < 16. {
            return Some(Chart { action: op, tan: true, unit: true, score });
        }
    }
    None
}
fn charts(b: &Dictionary<SCREEN>, y: &[f64; SCREEN]) -> Vec<Chart> {
    let mut charts = vec![];
    let mut take = |op, word| {
        let a = Action { op, word };
        let v = from_fn(|i| a.apply(y[i], b.v[word][i]));
        if let Some(c) = assess(a, &v) {
            charts.push(c)
        }
    };
    for op in [Inv, Root, Log, Exp, Square, Cube, Sin, Cos, Tan] {
        take(op, 0)
    }
    for word in 1..b.len() {
        for op in [Mul, Div, Sum, Diff] {
            take(op, word)
        }
    }
    charts.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
    charts
}
fn contextual(x: &Mat, y: &[f64]) -> Option<Expr> {
    let rows = from_fn::<_, SCREEN, _>(|i| i * y.len() / SCREEN);
    let mut words = Words::<SCREEN>::new(&x.select_rows(&rows));
    words.grow();
    let b = words.book;
    let cols = Columns::new(x);
    let mut tried = 0;
    let mut data = vec![0.; y.len()];
    let mut prev = Vec::<[f64; 4]>::new();
    let radius = envelope(y).1;
    for view in charts(&b, &rows.map(|i| y[i])) {
        let a = view.action;
        let w = if a.word == 0 {
            None
        } else {
            {
                let Some(v) = predict(&b.expr(a.word), &cols) else { continue };
                Some(v)
            }
        };
        if y.iter().enumerate().any(|(i, &t)| {
            let r = a.apply(t, w.as_ref().map_or(1., |v| v[i]));
            data[i] = r;
            !r.is_finite()
        }) {
            continue;
        }
        let (offset, spread) = envelope(&data);
        if matches!(a.op, Sum | Diff) && spread * 1e-4 > radius {
            continue;
        }
        let unit = view.unit && (view.tan || offset.abs() + spread <= 1. + 5e-13);
        let (c, m) = if unit { (0., 1.) } else { (offset, spread) };
        if !(m > 0.) {
            continue;
        }
        if !view.tan {
            let mut moment = [0.; 2];
            let mut edges = 0;
            for v in &data {
                let z = (v - c) / m;
                moment[0] += z;
                moment[1] += z * z;
                edges += usize::from(z.abs() > 0.98);
            }
            let n = y.len() as f64;
            if moment[0].abs() > n * 0.25 || (moment[1] / n - 0.5).abs() > 0.22 || (edges as f64) < n * 0.04 {
                continue;
            }
        }
        if coherence(&data, c, m, view.tan) > 0.030 {
            continue;
        }
        let signature = from_fn(|i| ((data[i] - c) / m).atan());
        if prev.iter().any(|q| q.iter().zip(&signature).all(|(x, y)| (x - y).abs() < 1e-7)) {
            continue;
        }
        prev.push(signature);
        if let Some(t) = search(x, &data, c, m, view.tan) {
            let law = a.output(t, &b);
            if let Some(pred) = predict(&law, &cols)
                && fvu(&pred, y).is_some_and(|s| s < 1e-17)
            {
                return Some(law);
            }
        }
        tried += 1;
        if tried == 3 {
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn free_rates_transfer_with_reordered_axes_and_repeated_rows() {
        let mut rng = Generator::new(41038);
        for [a, b, c] in [[0, 1, 3], [2, 3, 1]] {
            let signal = |x: &[f64]| (3.23 * x[a] * x[b] - 4.93 * x[c].sin() + 0.74).cos();
            // Flat first block; neither that block nor any one fixed
            // coordinate contains enough evidence for the two rates.
            let mut v = rng.uniform_vec(-1.73, 2.1, 384 * 4);
            v[..32 * 4].fill(0.25);
            let x = Mat::from_vec(384, 4, v);
            let y = x.row_iter().map(signal).collect::<Vec<_>>();
            let law = propose(&x, &y).unwrap();
            let t = Mat::from_vec(97, 4, rng.uniform_vec(-3.4, 2.9, 97 * 4));
            let pred = predict(&law, &Columns::new(&t)).unwrap();
            let truth = t.row_iter().map(signal).collect::<Vec<_>>();
            assert!(fvu(&pred, &truth).unwrap() < 1e-19);
        }
    }
}
