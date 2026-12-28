//! Recover a bounded coordinate before estimating a period. A hidden
//! oscillation can have a moving centre, a changing scale and poles.
//! None of its extrema have to be among the observations. On a given
//! word u, seek a section of the graph inside the slabs
//!
//! `|(a + b u)y + c + d u| <= 1 + e u`.
//!
//! A second chart takes the same support problem into log magnitude.
//! The inferred boundaries are initial estimates only. Refit the field
//! and frequencies together and check the original observations.
use super::super::{Dictionary, Words};
use super::{Book, Match, Problem, TAU, W, Wave, frac, near};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{lstsq_gelsy, median},
};
use std::array::from_fn;

const SCREEN: usize = 96;
const SAMPLE: usize = 16;
const DIM: usize = 5;
type Normal = [f64; DIM];

// Rank moments screen for dependence of location or dispersion on a
// word. The rational section is unchanged by a linear fraction of u,
// so keep one representative of each pair of cross-ratio witnesses.
fn candidates(book: &Dictionary<SCREEN>, y: &[f64; SCREEN], d: usize) -> Vec<usize> {
    let mut ids = from_fn::<_, SCREEN, _>(|i| i);
    ids.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
    let mut rank = [[0.; 2]; SCREEN];
    let n = SCREEN as f64;
    let center = y[ids[SCREEN / 2]];
    for (r, &i) in ids.iter().enumerate() {
        rank[i][0] = (r as f64 + 0.5) / n - 0.5;
    }
    ids.sort_unstable_by(|&i, &j| (y[i] - center).abs().total_cmp(&(y[j] - center).abs()));
    for (r, &i) in ids.iter().enumerate() {
        rank[i][1] = (r as f64 + 0.5) / n - 0.5;
    }
    let mut best = Vec::new();
    let mut known = rustc_hash::FxHashSet::default();
    for j in 1..book.len() {
        let t = &book.v[j];
        let ratio = |i: usize| {
            let v = (t[0] - t[2]) * (t[1] - t[i]);
            let b = (t[0] - t[i]) * (t[1] - t[2]);
            (v / b).atan()
        };
        let signature = [ratio(3), ratio(5)];
        if signature.iter().all(|v| v.is_finite()) && !known.insert(signature.map(|v| (v * 1e5).round() as i32)) {
            continue;
        }
        let mut linear = [0.; 2];
        let mut quadratic = [0.; 2];
        let (mut a, mut b, mut c) = (0., 0., 0.);
        let mut p = from_fn::<_, 12, _>(|k| t[k * SCREEN / 12]);
        p.sort_unstable_by(f64::total_cmp);
        let s = (p[9] - p[2]).recip();
        let m = p[6];
        if !s.is_normal() {
            continue;
        }
        for (&w, r) in t.iter().zip(&rank) {
            let v = ((w - m) * s).clamp(-1.5, 1.5);
            let q = v * v;
            for h in 0..2 {
                linear[h] += v * r[h];
                quadratic[h] += q * r[h];
            }
            a += v;
            b += q;
            c += q * q;
        }
        let energy = |[x, y]: [f64; 2]| x * x + y * y;
        let gain = energy(linear) / (b - a * a / n) + energy(quadratic) / (c - b * b / n);
        if gain.is_finite() {
            best.push((if j <= d { f64::INFINITY } else { gain }, j));
        }
    }
    let limit = d + 16;
    if best.len() > limit {
        best.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
        best.truncate(limit)
    }
    best.into_iter().map(|t| t.1).collect()
}

fn inner(a: &Normal, b: &Normal) -> f64 {
    let mut h = 0.;
    for i in 0..DIM {
        h = a[i].mul_add(b[i], h)
    }
    h
}

// Maximize one projection of the normal subject to all the slabs.
// Start from a box in standardized coordinates. A violated face enters
// the active basis, the dual ratio test chooses the leaving face. Only
// the small inverse is updated; neither signed design matrix is stored.
fn section(x: &[f64], y: &[f64], axis: usize, tilted: bool) -> Option<Normal> {
    let mut inv: [[f64; DIM]; DIM] = from_fn(|i| from_fn(|j| if i == j { 64. } else { 0. }));
    if !tilted {
        inv[4] = [0.; DIM]
    }
    let mut active = [(usize::MAX, 0.); DIM];
    for _ in 0..48 {
        let mut w = [0.; DIM];
        for a in &inv {
            for j in 0..DIM {
                w[j] += a[j]
            }
        }
        let mut peak = 0.;
        let mut at = 0;
        let mut s = 0.;
        for (i, (&u, &v)) in x.iter().zip(y).enumerate() {
            let v = v.mul_add(w[1].mul_add(u, w[0]), w[3].mul_add(u, w[2]));
            let d = v.abs() - w[4] * u;
            if d > peak {
                peak = d;
                at = i;
                s = v.signum()
            }
        }
        if peak <= 1. + 2e-10 {
            return Some(w);
        }
        let t = x[at];
        let y = s * y[at];
        let point = [y, y * t, s, s * t, -t];
        let mut low = f64::INFINITY;
        let mut pivot = DIM;
        for j in 0..DIM {
            if active[j] == (at, s) {
                return None;
            }
            let cost = inner(&point, &inv[j]);
            if cost > 1e-14 {
                let step = inv[j][axis].max(0.) / cost;
                if step < low {
                    low = step;
                    pivot = j
                }
            }
        }
        if pivot == DIM {
            return None;
        }
        active[pivot] = (at, s);
        let inv_p = inner(&point, &inv[pivot]).recip();
        let h = inv[pivot].map(|v| v * inv_p);
        for (j, column) in inv.iter_mut().enumerate() {
            if j == pivot {
                continue;
            }
            let weight = -inner(&point, column);
            for k in 0..DIM {
                column[k] = weight.mul_add(h[k], column[k])
            }
        }
        inv[pivot] = h;
    }
    None
}

// Lowest upper support line at an interior abscissa. Each exchange
// moves an endpoint to the furthest point above the current secant.
fn majorant(u: &[f64], y: &[f64], level: f64) -> Option<(f64, f64)> {
    let (mut low, mut hi) = (0, 0);
    for i in 1..u.len() {
        if u[i] > u[hi] {
            hi = i
        } else if u[i] < u[low] {
            low = i
        }
    }
    for _ in 0..18 {
        let a = (y[hi] - y[low]) / (u[hi] - u[low]);
        if !a.is_finite() {
            return None;
        }
        let mut peak = f64::NEG_INFINITY;
        let mut j = low;
        for i in 0..u.len() {
            let t = (-a).mul_add(u[i], y[i]);
            if t > peak {
                peak = t;
                j = i
            }
        }
        if j == low || j == hi || u[j] == level {
            return Some((a, peak));
        }
        if u[j] < level { low = j } else { hi = j }
    }
    None
}

// A signed linear envelope with its zero inside the observations. For
// a split in sorted coordinate order, the minimum slope is a common
// supporting line of the two oppositely reflected point sets.
fn folded(u: &[f64], p: &[f64], mut emit: impl FnMut(f64, f64)) {
    let mut ids = (0..u.len()).collect::<Vec<_>>();
    ids.sort_unstable_by(|&i, &j| u[i].total_cmp(&u[j]));
    let n = u.len();
    let peak = p.iter().copied().fold(0., f64::max);
    let span = u[ids[n - 1]] - u[ids[0]];
    let limit = 8. * peak / span;
    let mut calls = 0;
    for k in 1..n {
        let (left, right) = ids.split_at(k);
        let mut i = ids[k - 1];
        let mut j = ids[k];
        if p[i] + p[j] > limit * (u[j] - u[i]) {
            continue;
        }
        for _ in 0..12 {
            let a = (p[i] + p[j]) / (u[j] - u[i]);
            if !(a <= limit) {
                break;
            }
            let mut max = f64::NEG_INFINITY;
            let mut l = i;
            for &h in left {
                let q = a.mul_add(u[h], p[h]);
                if q > max {
                    l = h;
                    max = q
                }
            }
            let mut min = f64::INFINITY;
            let mut r = j;
            for &h in right {
                let q = a.mul_add(u[h], -p[h]);
                if q < min {
                    r = h;
                    min = q
                }
            }
            if (l == i && r == j) || max - min < peak * 1e-12 {
                emit(a, -max.midpoint(min));
                break;
            }
            i = l;
            j = r;
        }
        calls += 1;
        if calls >= 6 {
            break;
        }
    }
}

struct Profile {
    c: f64,
    s: f64,
    z: Vec<f64>,
}
impl Profile {
    fn new(u: &[f64]) -> Option<Self> {
        let c = median(u);
        let s = median(&u.iter().map(|t| (t - c).abs()).collect::<Vec<_>>());
        if !s.is_normal() || s < 1e-13 * c.abs() {
            return None;
        }
        let z = u.iter().map(|t| (t - c) / s).collect();
        Some(Self { c, s, z })
    }
}
#[derive(Copy, Clone)]
enum Field {
    Rational(Normal),
    Log([f64; 2]),
}
impl Field {
    fn eval(self, t: f64, y: f64) -> f64 {
        match self {
            Self::Log([a, b]) => y * (-a - b * t).exp(),
            Self::Rational(w) => y.mul_add(w[1].mul_add(t, w[0]), w[3].mul_add(t, w[2])) / w[4].mul_add(t, 1.),
        }
    }
    // Low circular moments should be small for a fully sampled cycle.
    // Reject apparent oscillations explained by the word alone, rather
    // than by the response, using the first two cross moments.
    fn score(self, axis: &[f64], y: &[f64]) -> Option<f64> {
        let mut tr = [0.; 4];
        let mut co = [0.; 2];
        let (mut s, mut r, mut e) = (0., 0., 0.);
        let n = y.len() as f64;
        let mut peak = 0;
        for (&a, &b) in axis.iter().zip(y) {
            let t = self.eval(a, b);
            if !(t.abs() < 1.001) {
                return None;
            }
            let x = a - axis[0];
            let g = t * t;
            let z = 2. * g - 1.;
            tr[0] += t;
            tr[1] += z;
            tr[2] += (2. * z - 1.) * t;
            tr[3] += 2. * z * z - 1.;
            co[0] += x * t;
            co[1] += x * z;
            s += x;
            r += x * x;
            e += 1. / (1. + 60. * (1. - g).abs());
            peak += usize::from(g > 0.96)
        }
        let cov = (0..2).map(|k| (co[k] - tr[k] * s / n).powi(2)).sum::<f64>() / (n * r - s * s).max(1e-50);
        let mass = tr.iter().map(|t| t * t).sum::<f64>() / (n * n);
        let score = e / n - 0.7 * cov - 0.32 * mass;
        (peak * 36 > y.len() && score > 0.055).then_some(score)
    }
}
struct Chart {
    word: usize,
    invert: bool,
    field: Field,
    score: f64,
}
struct Observations<'a> {
    invert: bool,
    y: std::borrow::Cow<'a, [f64]>,
    response: Profile,
    magnitude: Vec<f64>,
    logs: Option<Vec<f64>>,
}
impl<'a> Observations<'a> {
    fn new(raw: &'a [f64], invert: bool) -> Option<Self> {
        let y = if invert { std::borrow::Cow::Owned(raw.iter().map(|t| t.recip()).collect::<Vec<_>>()) } else { std::borrow::Cow::Borrowed(raw) };
        if y.iter().any(|v| !(v.abs() < 1e70)) {
            return None;
        }
        let response = Profile::new(&y)?;
        let magnitude = y.iter().map(|t| t.abs()).collect::<Vec<_>>();
        let logs = (!magnitude.contains(&0.)).then(|| magnitude.iter().map(|t| t.ln()).collect());
        Some(Self { invert, y, response, magnitude, logs })
    }
    fn project(&self, word: usize, u: &[f64], t: &Profile, out: &mut Vec<Chart>) {
        let mut offer = |field: Field| {
            if let Some(score) = field.score(u, &self.y) {
                out.push(Chart { word, invert: self.invert, field, score })
            }
        };
        let mean = u.iter().sum::<f64>() / u.len() as f64;
        if let Some((a, b)) = self.logs.as_ref().and_then(|v| majorant(u, v, mean)) {
            offer(Field::Log([b, a]))
        }
        let mut take = |a: f64, b: f64| {
            if b != 0. {
                offer(Field::Rational([1. / b, 0., 0., 0., a / b]))
            }
        };
        if let Some((a, b)) = majorant(u, &self.magnitude, mean) {
            take(a, b)
        }
        folded(u, &self.magnitude, take);
        let s = &self.response;
        for axis in 0..2 {
            for tilted in [false, true] {
                let Some(k) = section(&t.z, &s.z, axis, tilted) else { continue };
                // Undo both affine normalizations before testing the candidate.
                let b = k[1] / (s.s * t.s);
                let a = k[0] / s.s - b * t.c;
                let d = k[3] / t.s - b * s.c;
                let c = k[2] - k[3] * t.c / t.s - a * s.c;
                let w = k[4] / t.s;
                let z = 1. - w * t.c;
                if z != 0. {
                    offer(Field::Rational([a / z, b / z, c / z, d / z, w / z]))
                }
            }
        }
    }
}

// Solve |a*j + b - k| <= tol on an integer interval. Folding the
// increment first means the inverse problem visits at most half the
// integers. A feasible k is itself a point within tol/|a| of the
// inverse line, so no array of turns and no frequency grid is needed.
fn crossings(lo: i64, hi: i64, a: f64, b: f64, tol: f64, f: &mut dyn FnMut(i64) -> bool) -> bool {
    if hi < lo {
        return false;
    }
    let (mut a, mut b) = (frac(a), frac(b));
    if a < 0. {
        a = -a;
        b = -b;
    }
    if hi - lo < 24 || tol >= 0.5 || a == 0. {
        return (lo..=hi).any(|j| frac(a.mul_add(j as f64, b)).abs() <= tol && f(j));
    }
    let next = (a.mul_add(lo as f64, b) - tol).ceil() as i64;
    let last = (a.mul_add(hi as f64, b) + tol).floor() as i64;
    if next > last {
        return false;
    }
    let mut lift = |k: i64| {
        let low = (((k as f64 - b) - tol) / a).ceil() as i64;
        let high = (((k as f64 - b) + tol) / a).floor() as i64;
        (low.max(lo)..=high.min(hi)).any(&mut *f)
    };
    if last - next < 24 || 2. * tol >= a { (next..=last).any(lift) } else { crossings(next, last, 1. / a, -b / a, tol / a + 1e-10, &mut lift) }
}
struct Anchors {
    rows: [usize; SAMPLE],
    angle: [f64; SAMPLE],
}
impl Anchors {
    fn new(w: &[f64]) -> Option<Self> {
        // The inverse cosine is best conditioned away from the boundary.
        let rows = from_fn(|j| {
            let mut p = j * w.len() / SAMPLE;
            let last = (j + 1) * w.len() / SAMPLE;
            let cost = |i: usize| (w[i].abs() - 0.12).abs();
            for i in p + 1..last {
                if cost(i) < cost(p) {
                    p = i
                }
            }
            p
        });
        if rows.iter().any(|&p| w[p].abs() > 0.85) {
            return None;
        }
        let angle = rows.map(|i| w[i].acos() / TAU);
        Some(Self { rows, angle })
    }
    fn visit(&self, t: &[f64; SAMPLE], emit: &mut dyn FnMut(f64, f64) -> bool) -> bool {
        const TOL: f64 = 0.0006;
        const LIMIT: i64 = 4096;
        let mut order = from_fn::<_, SAMPLE, _>(|i| i);
        order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        let i = order[2];
        let j = order[SAMPLE - 3];
        let p = t[j] - t[i];
        if !(p.is_normal() && p > 1e-10 * t[i].abs()) {
            return false;
        }
        let s = 1. / p;
        let v = t.map(|u| (u - t[i]) * s);
        let mut m = order[SAMPLE / 2];
        let mut best = f64::INFINITY;
        for &k in &order[3..SAMPLE - 3] {
            let h = (v[k] - 0.39).abs() + 1.2 * (self.angle[k] - 0.25).abs();
            if h < best {
                best = h;
                m = k
            }
        }
        if !(0.001..0.999).contains(&v[m]) {
            return false;
        }
        let a = self.angle[i];
        for sign in [1., -1.] {
            let diff = sign * self.angle[j] - a;
            for reflected in [1., -1.] {
                let bias = a + v[m] * diff - reflected * self.angle[m];
                let mut attempt = |n: i64| {
                    let freq = diff + n as f64;
                    let mut failed = false;
                    for &k in &order[1..SAMPLE - 1] {
                        if k == i || k == j || k == m {
                            continue;
                        }
                        let angle = frac(v[k].mul_add(freq, a)).abs();
                        let d = (angle - self.angle[k]).abs();
                        if d >= TOL * 3. * v[k].abs().max(1.) {
                            if failed {
                                return false;
                            }
                            failed = true
                        }
                    }
                    emit(TAU * freq * s, TAU * frac(a - t[i] * (freq * s)))
                };
                if crossings(-LIMIT, LIMIT, v[m], bias, TOL, &mut attempt) {
                    return true;
                }
            }
        }
        false
    }
}

pub(super) struct Readout<'a> {
    x: &'a Mat,
    y: &'a [f64],
    cols: &'a Columns,
    observed: &'a [f64],
    u: &'a [f64],
    axis: Expr,
    field: Field,
    invert: bool,
}
impl Readout<'_> {
    pub(super) fn dual(&self, b: &Book, h: Match) -> Option<Expr> {
        self.fit(b.expr(h.u), h.k, h.phase * TAU, (h.sign != 0.).then(|| (b.expr(h.v), h.sign)))
    }
    fn fit(&self, primary: Expr, mut rate: f64, mut bias: f64, second: Option<(Expr, f64)>) -> Option<Expr> {
        let v = predict(&primary, self.cols)?;
        let mut slope = second.as_ref().map_or(0., |p| p.1);
        let other = match &second {
            Some((e, _)) => Some(predict(e, self.cols)?),
            None => None,
        };
        let mut field = self.field;
        let n = 64;
        let params = match field {
            Field::Log(_) => 2,
            Field::Rational(_) => DIM,
        };
        let width = 2 + params + usize::from(second.is_some());
        let mut a = Mat::zeros(n, width);
        let mut r = vec![0.; n];
        let mut last = f64::INFINITY;
        // Fit the implicit equation in the bounded coordinate, without
        // dividing by the fitted coefficient of the observation.
        for _ in 0..10 {
            let mut err = 0.;
            for (i, row) in a.as_mut_slice().chunks_exact_mut(width).enumerate() {
                let j = i * v.len() / n;
                let t = self.u[j];
                let y = self.observed[j];
                let (s, c) = (v[j] * rate + bias + other.as_ref().map_or(0., |p| p[j] * slope)).sin_cos();
                row[0] = s * v[j];
                row[1] = s;
                if let Some(p) = &other {
                    row[2 + params] = s * p[j]
                }
                let predicted = field.eval(t, y);
                r[i] = c - predicted;
                err += r[i] * r[i];
                match field {
                    Field::Log(_) => {
                        row[2] = -predicted;
                        row[3] = -predicted * t
                    }
                    Field::Rational(coef) => {
                        let inv = (1. + coef[4] * t).recip();
                        row[2] = y * inv;
                        row[3] = y * t * inv;
                        row[4] = inv;
                        row[5] = t * inv;
                        row[6] = -c * t * inv;
                    }
                }
            }
            if err < 1e-25 {
                break;
            }
            if !(err < last * 0.99999 && err < 0.7) {
                if err < 1e-16 { break } else { return None }
            }
            last = err;
            let step = lstsq_gelsy(&a, &r, Some(1e-13)).ok()?.x;
            if second.is_some() {
                slope += step[2 + params]
            }
            rate += step[0];
            bias += step[1];
            let values: &mut [f64] = match &mut field {
                Field::Log(p) => p,
                Field::Rational(p) => p,
            };
            for (v, h) in values.iter_mut().zip(&step[2..]) {
                *v += h
            }
        }
        for simple in [true, false] {
            let scalar = |t: f64| {
                let v = if simple { near(t) } else { t };
                if v.fract() == 0. && v.abs() < 1e6 { Expr::int(v as i128) } else { Expr::float(v) }
            };
            let mut phase = scalar(rate) * primary.clone() + scalar(bias);
            if let Some((ref t, _)) = second {
                phase = phase + scalar(slope) * t.clone()
            }
            let clock = phase.cos();
            let u = &self.axis;
            let mut law = match field {
                Field::Log([a, b]) => clock * (scalar(a) + scalar(b) * u).exp(),
                Field::Rational([a, b, c, d, e]) => (clock * (Expr::one() + scalar(e) * u) - scalar(c) - scalar(d) * u) / (scalar(a) + scalar(b) * u),
            };
            if self.invert {
                law = law.recip()
            }
            let Some(pred) = predict(&law, self.cols) else { continue };
            if fvu(&pred, self.y)? < if simple { 1e-24 } else { 1e-18 } {
                let level = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>());
                if pred.iter().zip(self.y).all(|(&p, &y)| (p - y).abs() <= 1e-7 * (level + y.abs())) {
                    return Some(law);
                }
            }
        }
        None
    }
    fn solve(&self, signal: &[f64]) -> Option<Expr> {
        if let Some(frame) = Anchors::new(signal) {
            let mut phases = Words::<SAMPLE>::new(&self.x.select_rows(&frame.rows));
            phases.grow();
            for i in 1..phases.book.len() {
                let mut attempts = 0;
                let mut solved = None;
                frame.visit(&phases.book.v[i], &mut |k, c| {
                    attempts += 1;
                    solved = self.fit(phases.book.expr(i), k, c, None);
                    solved.is_some() || attempts >= 3
                });
                if solved.is_some() {
                    return solved;
                }
            }
        }
        let (wave, ids) = Wave::new(signal, 0., 1., false, false)?;
        let mut w = Words::<W>::new(&self.x.select_rows(&ids));
        w.grow();
        let p = Problem { x: self.x, y: self.y, wave, b: &w.book, readout: Some(self) };
        p.solve(&w.ends)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < SCREEN {
        return None;
    }
    let ix = from_fn::<_, SCREEN, _>(|i| i * y.len() / SCREEN);
    let mut words = Words::<SCREEN>::new(&x.select_rows(&ix));
    words.grow();
    let book = &words.book;
    let ids = candidates(book, &ix.map(|i| y[i]), x.cols());
    let cols = Columns::new(x);
    let readings = [false, true].map(|invert| Observations::new(y, invert));
    let mut charts = Vec::new();
    for id in ids {
        let Some(u) = predict(&book.expr(id), &cols) else { continue };
        let Some(profile) = Profile::new(&u) else { continue };
        for view in readings.iter().flatten() {
            view.project(id, &u, &profile, &mut charts)
        }
    }
    charts.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut previous: Option<[f64; SAMPLE]> = None;
    for chart in charts {
        let axis = book.expr(chart.word);
        let u = predict(&axis, &cols)?;
        let h = &readings[chart.invert as usize].as_ref()?.y;
        let signal = h.iter().zip(&u).map(|(&t, &v)| chart.field.eval(v, t)).collect::<Vec<_>>();
        let signature: [f64; SAMPLE] = from_fn(|i| signal[i].abs());
        if let Some(v) = previous
            && signature.iter().zip(v).map(|(a, b)| (a - b).abs()).sum::<f64>() < 0.01
        {
            continue;
        }
        let task = Readout { x, y, cols: &cols, observed: h, u: &u, axis, field: chart.field, invert: chart.invert };
        if let Some(law) = task.solve(&signal) {
            return Some(law);
        }
        if previous.is_some() {
            break;
        }
        previous = Some(signature)
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_shifted_pole_can_hide_many_periods() {
        let mut rng = Generator::new(7821843);
        let mut draw = |n: usize, r: f64| Mat::from_vec(n, 3, rng.uniform_vec(-r, r, 3 * n));
        let sample = |m: &Mat| m.row_iter().map(|r| (994.375 * r[1] + 0.72).sin() / (1.3 * r[2] - 0.33) + 2.4).collect::<Vec<_>>();
        let x = draw(448, 1.3);
        let mut y = sample(&x);
        let law = propose(&x, &y).unwrap();
        let u = draw(144, 1.8);
        let z = predict(&law, &Columns::new(&u)).unwrap();
        assert!(fvu(&z, &sample(&u)).unwrap() < 1e-17);
        y[447] += 0.01;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn opposing_support_lines_recover_a_signed_scale() {
        let mut rng = Generator::new(194874);
        let mut draw = |n: usize, r: f64| Mat::from_vec(n, 2, rng.uniform_vec(-r, r, 2 * n));
        let sample = |m: &Mat| m.row_iter().map(|r| (0.18 - 2.27 * r[0]) * (596.3 * r[1] + 0.27).cos()).collect::<Vec<_>>();
        let x = draw(480, 2.);
        let y = sample(&x);
        let law = propose(&x, &y).unwrap();
        let u = draw(127, 3.8);
        let z = predict(&law, &Columns::new(&u)).unwrap();
        assert!(fvu(&z, &sample(&u)).unwrap() < 1e-17);
    }
}
