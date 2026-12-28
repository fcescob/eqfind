//! A sampled binary64 wave can have very few representable inverse images,
//! even across many turns. Use them as scattered observations, not a phase
//! trace: no coordinate ordering, sampling interval or frequency is assumed.

pub(super) mod branches;

use eqfind_core::check::fvu;
use eqfind_core::linalg::lstsq_gelsy;
use eqfind_core::{Expr, Fun, Mat, Node, Program};
use std::f64::consts::TAU;
use std::sync::LazyLock;

// Fixed point in turns rather than radians. The first 1152 fractional
// bits of 1/(2*pi), big endian. Shifting this window by the binade keeps
// the lost fraction below 2^-59 turns after multiplication by a significand,
// including when an increment of one ulp spans many whole periods.
const FRACTION: [u64; 18] = [
    0x28be60db9391054a,
    0x7f09d5f47d4d3770,
    0x36d8a5664f10e410,
    0x7f9458eaf7aef158,
    0x6dc91b8e909374b8,
    0x01924bba82746487,
    0x3f877ac72c4a69cf,
    0xba208d7d4baed121,
    0x3a671c09ad17df90,
    0x4e64758e60d4ce7d,
    0x272117e2ef7e4a0e,
    0xc7fe25fff7816603,
    0xfbcbc462d6829b47,
    0xdb4d9fb3c9f2c26d,
    0xd3d18fd9a797fa8b,
    0x5d49eeb1faf97c5e,
    0xcf41ce7de294a4ba,
    0x9afed7ec47e35742,
];
const CELL: i128 = 1i128 << 112;
const LIMIT: i128 = 1i128 << 53;
struct Bin {
    step: f64,
    stride: i128,
    drift: i128,
    inverse: i128,
}
fn turn(e: usize) -> i128 {
    // The significand contributes 52 fractional bits. Select the
    // 112-bit window ending at bit e+60 of the reciprocal, padding the
    // high word with zeros on ordinary, small arguments.
    let first = (e + 12) / 64;
    let shift = (e + 12) % 64;
    let prev = if first == 0 { 0 } else { FRACTION[first - 1] };
    let pair = (u128::from(prev) << 64) | u128::from(FRACTION[first]);
    let w = if shift == 0 { pair } else { (pair << shift) | (u128::from(FRACTION[first + 1]) >> (64 - shift)) };
    ((w >> 16) as i128) & (CELL - 1)
}
impl Bin {
    fn new(e: usize) -> Self {
        let inc = turn(e); // Maintain (q,h,q*inc-h*CELL) for two consecutive convergents.
        let mut a = (0i128, -1i128, CELL);
        let mut b = (1i128, 0i128, inc);
        while b.0.abs() < LIMIT {
            let h = a.2 / b.2;
            (a, b) = (b, (a.0 - h * b.0, a.1 - h * b.1, a.2 - h * b.2));
        }
        let sign = a.0.signum();
        let stride = a.0 * sign;
        let drift = a.2 * sign;
        let inverse = b.0 * (stride * b.1 - b.0 * (a.1 * sign));
        Self { step: f64::from_bits(((e + 1023 - 52) as u64) << 52), stride, drift, inverse }
    }
    fn lift(&self, angle: i128, tol: i128, f: Fun, y: f64, out: &mut Vec<f64>) {
        // For m * inc = angle (mod 1 turn), the convergent q * inc = h + r
        // implies m*r = q*angle + j, and j = -h*m (mod q).  The tiny drift
        // bounds m as well as j. Never visit all the turns in the binade.
        let Self { step, stride, drift, inverse } = *self;
        let high = ((angle >> 56) * stride + (((angle & ((1 << 56) - 1)) * stride) >> 56)) >> 56;
        let low = angle.wrapping_mul(stride) & (CELL - 1);
        let slack = stride * tol;
        let len = drift.abs();
        let bound = len * LIMIT + slack;
        let mut j = (low + bound) >> 112;
        while low - j * CELL <= bound {
            let center = (low - j * CELL) * drift.signum();
            let lo = ((center - slack) / len - 1).max(1 - LIMIT);
            let hi = ((center + slack) / len + 1).min(LIMIT - 1);
            let mut m = lo + ((-(high + j)) * inverse - lo).rem_euclid(stride);
            while m <= hi {
                if m.abs() >= LIMIT / 2 && (m * len - center).abs() <= slack {
                    let phase = (m as f64) * step;
                    if f.apply(phase) == y {
                        out.push(if f == Fun::Cos { phase.abs() } else { phase });
                    }
                }
                m += stride;
            }
            j -= 1;
        }
    }
}

pub(super) fn neighbours(t: f64) -> [f64; 5] {
    [t, t.next_down(), t.next_up(), t.next_down().next_down(), t.next_up().next_up()]
}

pub(super) fn ranged(y: f64, f: Fun, out: &mut Vec<f64>, range: std::ops::Range<usize>) {
    static BINS: LazyLock<Vec<Bin>> = LazyLock::new(|| (0..1024).map(Bin::new).collect());
    let angle = if f == Fun::Tan { y.atan() } else { y.asin() };
    let theta = (angle * (CELL as f64 / TAU)) as i128;
    // Near a tangent pole, atan has bounded angle error even for an
    // enormous ordinate. The spacing of y is not the spacing in phase.
    let tol = (4. * y.abs().min(2.) * f64::EPSILON * (CELL as f64 / TAU)) as i128 + (1 << 55);
    for bin in &BINS[range] {
        if f == Fun::Cos {
            bin.lift(CELL / 4 - theta, tol, f, y, out);
        } else {
            bin.lift(theta, tol, f, y, out);
            // Tangent repeats after a half turn. Sine reflects instead.
            let other = if f == Fun::Tan { CELL / 2 + theta } else { CELL / 2 - theta };
            bin.lift(other, tol, f, y, out);
        }
    }
}

pub(super) fn short(v: f64, tol: f64) -> f64 {
    let mut unit = 1.;
    for _ in 0..15 {
        let z = (v * unit).round() / unit;
        if (v - z).abs() <= tol * v.abs() {
            return z;
        }
        unit *= 10.;
    }
    v
}

pub(super) fn exact_gain(y: &[f64], peak: f64) -> Option<f64> {
    let hi = peak * (1. + 64. / (y.len() as f64).powi(2));
    decimal_cells(peak, hi, |g| y.iter().all(|v| v / g * g == *v).then_some(g))
}

pub(super) fn decimal_cells<T>(lo: f64, hi: f64, accept: impl Fn(f64) -> Option<T>) -> Option<T> {
    let mut unit = 10f64.powf(-lo.log10().floor());
    for digits in 0..7 {
        let low = (unit * lo).ceil();
        let high = (unit * hi).floor();
        if high - low > 256. {
            break;
        }
        for k in low as i64..=high as i64 {
            if digits > 0 && k % 10 == 0 {
                continue;
            }
            if let Some(v) = accept(k as f64 / unit) {
                return Some(v);
            }
        }
        unit *= 10.;
    }
    None
}

struct Wave<'a> {
    x: &'a Mat,
    y: &'a [f64],
    fun: Fun,
    gain: f64,
}

fn exponent(t: f64) -> usize {
    (t.abs().to_bits() >> 52) as usize - 1023
}

impl Wave<'_> {
    // Count distinct rows supporting each sliding interval. One reading
    // with many aliases must never create a peak in the vote histogram.
    fn samples(&self, rows: &[usize], range: std::ops::Range<usize>) -> Option<(f64, Vec<(usize, f64)>)> {
        const WIDTH: usize = 8;
        let mut votes = vec![0usize; range.len() + 1 - WIDTH];
        let mut lifts = Vec::new();
        let mut phases = Vec::new();
        for &i in rows {
            let y = self.y[i];
            let z = y / self.gain;
            for v in [z, z.next_down(), z.next_up()] {
                if v * self.gain == y {
                    ranged(v, self.fun, &mut phases, range.clone());
                }
            }
            if phases.is_empty() {
                continue;
            }
            phases.sort_unstable_by_key(|&t| exponent(t));
            let mut last = 0;
            for &t in &phases {
                let end = exponent(t) + 1 - range.start;
                let start = last.max(end.saturating_sub(WIDTH));
                last = end.min(votes.len());
                for count in &mut votes[start..last] {
                    *count += 1;
                }
            }
            lifts.push((i, std::mem::take(&mut phases)));
        }
        let (start, &peak) = votes.iter().enumerate().max_by_key(|v| v.1)?;
        let background = votes.iter().sum::<usize>() as f64 / votes.len() as f64;
        let excess = peak as f64 - background;
        if peak < 8 || excess < 3. * background.sqrt() {
            return None;
        }
        let band = range.start + start..range.start + start + WIDTH;
        lifts.sort_by_key(|r| r.1.len());
        let mut samples = Vec::new();
        for (i, angles) in lifts {
            let mut local = angles.into_iter().filter(|&t| band.contains(&exponent(t)));
            if let Some(t) = local.next()
                && local.next().is_none()
            {
                samples.push((i, t));
            }
        }
        (samples.len() >= 8).then_some((excess, samples))
    }

    fn replay(&self, phase: Expr, sign: f64) -> Option<Expr> {
        let expr = scale(sign * self.gain, Expr::raw(Node::Fun(self.fun, phase)));
        let program = Program::new(&expr);
        let mut pred = Vec::new();
        for (&v, row) in self.y.iter().zip(self.x.row_iter()) {
            let p = program.at(row, &[]);
            if (v - p).abs() > 5e-10 * (self.gain.abs() + v.abs()) {
                return None;
            }
            pred.push(p);
        }
        (fvu(&pred, self.y)? < 1e-20).then_some(expr)
    }
}

fn scale(a: f64, b: Expr) -> Expr {
    if a == 1. { b } else { Expr::raw(Node::Mul(Box::new([Expr::float(a), b]))) }
}

fn divide(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Mul(Box::new([a, Expr::raw(Node::Pow(b, Expr::int(-1)))])))
}

// Only associate recovered terms. The low bits of a sum can be whole
// turns, so normalizing the expression algebraically is not safe here.
fn sums(xs: &[Expr], test: &mut dyn FnMut(Expr) -> Option<Expr>) -> Option<Expr> {
    if xs.len() == 1 {
        return test(xs[0].clone());
    }
    for j in 1..xs.len() {
        for k in 0..j {
            let mut next = xs.to_vec();
            let other = next.swap_remove(j);
            next[k] = Expr::raw(Node::Add(Box::new([next[k].clone(), other])));
            if let Some(e) = sums(&next, test) {
                return Some(e);
            }
        }
    }
    None
}

// One primitive operation on input columns, including the complete
// quadratic and directed ratio dictionaries. A wider table still gets
// every axis: bound the interaction cost, not the input dimension.
fn dictionary(d: usize) -> Vec<Expr> {
    let mut terms: Vec<_> = (0..d).map(Expr::sym).collect();
    const BUDGET: usize = 256;
    if d * (3 * d + 1) / 2 <= BUDGET {
        for i in 0..d {
            for j in 0..=i {
                terms.push(Expr::raw(Node::Mul(Box::new([Expr::sym(i), Expr::sym(j)]))));
            }
        }
        for i in 0..d {
            for j in 0..d {
                if i != j {
                    terms.push(divide(Expr::sym(i), Expr::sym(j)));
                }
            }
        }
    }
    if 9 * d <= BUDGET {
        for i in 0..d {
            for f in [Fun::Log, Fun::Exp, Fun::Sin, Fun::Cos, Fun::Tan, Fun::Abs] {
                terms.push(Expr::raw(Node::Fun(f, Expr::sym(i))));
            }
            for n in [Expr::half(), Expr::int(-1)] {
                terms.push(Expr::raw(Node::Pow(Expr::sym(i), n)));
            }
        }
    }
    terms
}

struct Section<'a> {
    wave: &'a Wave<'a>,
    atoms: Vec<Expr>,
    data: Mat,
    target: Vec<f64>,
    power: i32,
    sign: f64,
    unsigned: bool,
}

impl Section<'_> {
    // Normalize the denominator to have unit constant. Moving its other
    // terms to the left puts both dictionaries in the same linear system.
    fn column(&self, i: usize, j: usize, t: f64) -> f64 {
        let n = self.atoms.len();
        if j < n { self.data[(i, j)] } else { -t * self.data[(i, j - n)] }
    }

    fn fit(&self, support: &[usize], rows: &[(usize, f64)]) -> Option<Vec<f64>> {
        let a = Mat::from_fn(rows.len(), support.len() + 1, |i, j| {
            if j == 0 { 1. } else { self.column(rows[i].0, support[j - 1], rows[i].1) }
        });
        let scales: Vec<_> = (0..a.cols()).map(|j| a.col_iter(j).map(f64::abs).fold(0., f64::max)).collect();
        if scales.iter().any(|v| !v.is_normal()) {
            return None;
        }
        let design = Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] / scales[j]);
        let mut b: Vec<_> = rows.iter().map(|r| r.1).collect();
        let mut coef = vec![0.; a.cols()];
        for step in 0..=1 {
            if step > 0 {
                // Compensate both products and additions. A few lost
                // bits in the refined coefficients can be entire turns.
                for (i, v) in b.iter_mut().enumerate() {
                    let mut low = 0.;
                    for (&x, &c) in a.row(i).iter().zip(&coef) {
                        let term = -x * c;
                        let sum = *v + term;
                        let diff = sum - *v;
                        low += (*v - (sum - diff)) + (term - diff) + (-x).mul_add(c, -term);
                        *v = sum;
                    }
                    *v += low;
                }
            }
            let fit = lstsq_gelsy(&design, &b, Some(1e-12)).ok()?;
            if fit.rank != a.cols() {
                return None;
            }
            for ((v, s), dc) in coef.iter_mut().zip(&scales).zip(fit.x) {
                *v += dc / s;
            }
        }
        Some(coef)
    }

    fn predict(&self, i: usize, support: &[usize], c: &[f64]) -> f64 {
        let n = self.atoms.len();
        let (mut num, mut den) = (0., 0.);
        for (&j, &a) in support.iter().zip(&c[1..]) {
            if j < n {
                num += a * self.data[(i, j)];
            } else {
                den += a * self.data[(i, j - n)];
            }
        }
        (num + c[0]) / (den + 1.)
    }

    // The real least-squares minimum and the binary64 minimum need not
    // round to the same point. Descend on neighboring floats in the
    // unwrapped coordinates, where the residual is still meaningful.
    fn polish(&self, support: &[usize], rows: &[(usize, f64)], c: &mut [f64]) {
        let error = |c: &[f64]| {
            rows.iter().map(|&(i, t)| (self.predict(i, support, c) - t).abs() / t.abs().max(1.)).sum::<f64>()
        };
        let mut best = error(c);
        for _ in 0..3 {
            let before = best;
            for j in 0..c.len() {
                let mut value = c[j];
                for v in [value.next_down(), value.next_up()] {
                    c[j] = v;
                    let loss = error(c);
                    if loss < best {
                        value = v;
                        best = loss;
                    }
                }
                c[j] = value;
            }
            if best == before || best == 0. {
                break;
            }
        }
    }

    fn recover(&self, support: &[usize], anchors: &[(usize, f64); 5]) -> Option<Expr> {
        let n = self.atoms.len();
        let c = self.fit(support, anchors)?;
        let mut rows = anchors.to_vec();
        for (i, &t) in self.target.iter().enumerate() {
            if (anchors[0].0..=anchors[4].0).contains(&i) {
                continue;
            }
            let pred = self.predict(i, support, &c);
            let v = if self.unsigned { t.copysign(pred) } else { t };
            if (pred - v).abs() < 1e-7 * v.abs().max(1.) {
                rows.push((i, v));
            }
        }
        if rows.len() < 8 {
            return None;
        }
        let c = self.fit(support, &rows)?;
        let scale_y = rows.iter().map(|r| r.1.abs()).fold(0., f64::max);
        let mut previous = Vec::new();
        for tol in [1e-10, 1e-13, 0.] {
            let mut coeff: Vec<_> = c.iter().map(|&v| short(v, tol)).collect();
            if coeff[0].abs() < scale_y * tol {
                coeff[0] = 0.;
            }
            if tol == 0. {
                self.polish(support, &rows, &mut coeff);
            }
            if coeff == previous {
                continue;
            }
            let mut num = Vec::new();
            let mut den = Vec::new();
            for (&j, &v) in support.iter().zip(&coeff[1..]) {
                let part = scale(v, self.atoms[j % n].clone());
                if j < n { num.push(part) } else { den.push(part) }
            }
            if coeff[0] != 0. || num.is_empty() {
                num.push(Expr::float(coeff[0]));
            }
            den.push(Expr::one());
            if let Some(e) = sums(&num, &mut |p| {
                sums(&den, &mut |q| {
                    let u = if q.is_one() { p.clone() } else { divide(p.clone(), q) };
                    match self.power {
                        0 => self.wave.replay(Expr::raw(Node::Fun(Fun::Exp, u)), self.sign),
                        1 => self.wave.replay(u, self.sign),
                        k => [Expr::int(k.into()), Expr::float(k.into())]
                            .into_iter()
                            .find_map(|e| self.wave.replay(Expr::raw(Node::Pow(u.clone(), e)), self.sign)),
                    }
                })
            }) {
                return Some(e);
            }
            previous = coeff;
        }
        None
    }

    // Five oriented samples. Eliminate the constant and response by
    // pivoting, leaving three coordinates per atom. Any one, two or three
    // terms closing the fit must be linearly dependent in this quotient.
    fn project(&self, anchors: &[(usize, f64); 5], triples: bool) -> Option<Expr> {
        let t = anchors.map(|v| v.1);
        let p = (1..5).max_by(|&a, &b| (t[a] - t[0]).abs().total_cmp(&(t[b] - t[0]).abs()))?;
        if t[p] == t[0] {
            return None;
        }
        let index = [1, 2, 3].map(|i| if i == p { 4 } else { i });
        let ratios = index.map(|i| (t[i] - t[0]) / (t[p] - t[0]));
        let mut projected = Vec::with_capacity(2 * self.atoms.len());
        for j in 0..2 * self.atoms.len() {
            let col = |i: usize| self.column(anchors[i].0, j, t[i]);
            let a = col(0);
            let b = col(p) - a;
            let v = std::array::from_fn::<_, 3, _>(|k| col(index[k]) - a - b * ratios[k]);
            let norm = v.iter().map(|v| v.abs()).fold(0., f64::max);
            if norm <= 1e-10 * b.abs() {
                if !triples && b.is_normal()
                    && let Some(e) = self.recover(&[j], anchors)
                {
                    return Some(e);
                }
            } else if norm.is_normal() && v.iter().all(|x| x.is_finite()) {
                projected.push((j, v.map(|x| x / norm), b.abs() / norm));
            }
        }
        // For three terms, project away each possible first term. Hash
        // lines through the origin in the resulting plane. A collision
        // only nominates a support; refit it on independent observations.
        let width = projected.len();
        let mut head = vec![usize::MAX; (2 * width).next_power_of_two()];
        let mut chain = vec![(0., usize::MAX); width];
        // Under a fixed work bound, prefer pivots that remove a large
        // fraction of the variation, independently of column order.
        let count = if triples { width.min(8192 / width.max(1)) } else { 1 };
        if triples && count < width {
            projected.select_nth_unstable_by(count, |a, b| b.2.total_cmp(&a.2));
        }
        for pivot in 0..count {
            let (first, u, _) = if triples { projected[pivot] } else { (0, [0., 0., 1.], 0.) };
            let k = (0..3).max_by(|&a, &b| u[a].abs().total_cmp(&u[b].abs()))?;
            let (a, b) = ((k + 1) % 3, (k + 2) % 3);
            head.fill(usize::MAX);
            let start = if triples { pivot + 1 } else { 0 };
            for idx in start..width {
                let (j, v, _) = projected[idx];
                let h = v[k] / u[k];
                let x = (v[a] - h * u[a]).abs();
                let y = (v[b] - h * u[b]).abs();
                if x + y < 1e-11 {
                    continue;
                }
                let dir = x / (x + y);
                let bucket = ((dir * 65536.).round() as usize) & (head.len() - 1);
                let mut other = head[bucket];
                while other != usize::MAX {
                    let (key, next) = chain[other];
                    if (dir - key).abs() <= 1e-9 {
                        let (i, w, _) = projected[other];
                        // Do not revisit two-term dependencies with
                        // every possible redundant third column.
                        let pair = (0..3).all(|k| {
                            let l = (k + 1) % 3;
                            (v[k] * w[l] - v[l] * w[k]).abs() < 1e-9
                        });
                        let ids = [first, i, j];
                        if pair != triples
                            && let Some(e) = self.recover(&ids[usize::from(!triples)..], anchors)
                        {
                            return Some(e);
                        }
                    }
                    other = next;
                }
                chain[idx] = (dir, head[bucket]);
                head[bucket] = idx;
            }
        }
        None
    }
}

fn fit(wave: &Wave, samples: &[(usize, f64)]) -> Option<Expr> {
    if samples.iter().filter(|v| v.1.abs() > TAU).count() * 2 < samples.len() {
        return None;
    }
    let atoms = dictionary(wave.x.cols());
    let mut data = Mat::zeros(samples.len(), atoms.len());
    for (j, e) in atoms.iter().enumerate() {
        let op = Program::new(e);
        for (i, &(r, _)) in samples.iter().enumerate() {
            data[(i, j)] = op.at(wave.x.row(r), &[]);
        }
    }
    let mut section = Section { wave, atoms, data, target: Vec::with_capacity(samples.len()), power: 1, sign: 1., unsigned: false };
    // Invert the scalar power family; zero denotes the logarithmic limit.
    // Cosine and even powers lose orientation. Only five anchors need signs:
    // all subsequent signs are predicted, and a global reflection is free.
    for triples in [false, true] {
        for power in (1..=8).chain([0]) {
            section.power = power;
            section.unsigned = power != 0 && (wave.fun == Fun::Cos || power % 2 == 0);
            section.target.clear();
            section.target.extend(samples.iter().map(|&(_, t)| match power {
                0 => t.abs().ln(),
                1 => t,
                _ => {
                    let k = power as f64;
                    let r = t.abs().powf(1. / k);
                    // Correct the rounding of 1/k before fitting the root.
                    let v = r.powf(k);
                    let root = if v.is_finite() { r + (t.abs() - v) / v * (r / k) } else { r };
                    root.copysign(t)
                }
            }));
            let blocks = if triples || samples.len() < 10 { 1 } else { 2 };
            for start in [0, 5].into_iter().take(blocks) {
                section.sign = if power % 2 == 0 { samples[start].1.signum() } else { 1. };
                if power % 2 == 0 && samples[start..start + 5].iter().any(|&(_, t)| t.signum() != section.sign) {
                    continue;
                }
                for mask in 0..if section.unsigned { 16 } else { 1 } {
                    let anchors = std::array::from_fn(|i| {
                        let t = section.target[start + i];
                        (start + i, if (mask << 1) & (1 << i) == 0 { t } else { -t })
                    });
                    if let Some(expr) = section.project(&anchors, triples) {
                        return Some(expr);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() == 0 || y.len() != x.rows() || y.len() < 32 || y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let peak = y.iter().map(|v| v.abs()).fold(0., f64::max);
    if !peak.is_normal() {
        return None;
    }
    let moment = y.iter().map(|v| (v / peak).powi(2)).sum::<f64>() / y.len() as f64;
    let tangent = moment < 0.1 && peak > 1.;
    let gain = if tangent { 1. } else { exact_gain(y, peak)? };
    let mut rows: Vec<_> = (0..y.len()).filter(|&i| y[i] != 0. && y[i].abs() < 0.4 * gain).collect();
    if rows.len() < 8 {
        return None;
    }
    let small = |&a: &usize, &b: &usize| y[a].abs().total_cmp(&y[b].abs());
    if rows.len() > 48 {
        rows.select_nth_unstable_by(48, small);
        rows.truncate(48);
    }
    rows.sort_unstable_by(small);
    let bounded = [(Fun::Sin, gain), (Fun::Cos, gain), (Fun::Cos, -gain)];
    let waves = if tangent { &[(Fun::Tan, gain)][..] } else { &bounded[..] };
    for range in [0..64, 64..1024] {
        // At binary spacings wider than a period a bounded carrier has
        // mean square 1/2 under phase mixing. Do not sweep all 1024
        // binades for tables statistically incompatible with that law.
        if range.start > 0 && !tangent && (moment - 0.5).abs() * (y.len() as f64).sqrt() > 1.5 {
            break;
        }
        let mut candidates = Vec::new();
        for &(fun, gain) in waves {
            let wave = Wave { x, y, fun, gain };
            if let Some((score, samples)) = wave.samples(&rows, range.clone()) {
                candidates.push((score, wave, samples));
            }
        }
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        if !candidates.is_empty() {
            return candidates.iter().find_map(|(_, wave, samples)| fit(wave, samples));
        }
        rows.truncate(16);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn binary64_turn_windows_include_the_actual_argument() {
        // The spacing of these arguments ranges from much less than a
        // turn to vastly greater than one. The inverse may not be unique.
        let mut state = 13u64;
        for exponent in [0, 5, 39, 51, 52, 54, 67, 103, 251, 579, 911, 1023] {
            for f in [Fun::Cos, Fun::Sin, Fun::Tan] {
                let (phase, y) = loop {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let x = f64::from_bits((((exponent + 1023) as u64) << 52) | (state & ((1u64 << 52) - 1)));
                    let t = f.apply(x);
                    // On [1, 2), sine and tangent never approach zero.
                    // Use the well-conditioned left edge of that binade.
                    if t.abs() < 0.22 || (exponent == 0 && x < 1.125) {
                        break (x, t);
                    }
                };
                let mut answers = vec![];
                ranged(y, f, &mut answers, exponent..exponent + 1);
                assert!(answers.contains(&phase));
                assert!(answers.iter().all(|&x| f.apply(x) == y));
            }
        }
    }

    fn draw(seed: u64, n: usize, width: f64) -> Mat {
        Mat::from_vec(n, 4, Generator::new(seed).uniform_vec(-width, width, 4 * n))
    }

    #[test]
    fn signed_mixed_root_keeps_its_rounding_on_larger_arguments() {
        let target = |r: &[f64]| (1.439652071369 * r[2] - 2.37485204715 * r[0] + 0.7325831).powf(5.).cos();
        let x = draw(551389, 409, 8.);
        let y: Vec<_> = x.row_iter().map(target).collect();
        let e = propose(&x, &y).unwrap();
        let test = draw(9928, 125, 36.);
        let truth: Vec<_> = test.row_iter().map(target).collect();
        assert!(fvu(&values(&e, &test), &truth).unwrap() < 1e-20, "{e}");
    }

    #[test]
    fn exponentiated_log_coordinates_are_not_reassociated_before_argument_reduction() {
        let panel = |seed, n, width| Mat::from_vec(n, 4, Generator::new(seed).uniform_vec(0.5, width, 4 * n));
        let law = |r: &[f64]| (1.356752 * r[3].sqrt() - 0.983256 * r[0].ln() + 26.42).exp().cos();
        let x = panel(146821, 409, 8.);
        let y: Vec<_> = x.row_iter().map(law).collect();
        let e = propose(&x, &y).unwrap();
        let test = panel(7583, 103, 23.);
        assert_eq!(values(&e, &test), test.row_iter().map(law).collect::<Vec<_>>());
    }

    #[test]
    fn an_inconsistent_turn_outside_the_inverse_samples_vetoes_a_fit() {
        let x = draw(16451, 409, 6.);
        let mut y: Vec<_> = x.row_iter().map(|r| (2.34785821 * r[3] - 1.846731).powf(4.).cos()).collect();
        let i = (0..y.len()).max_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        let e = propose(&x, &y).unwrap();
        assert!(fvu(&values(&e, &x), &y).unwrap() < 1e-20);
        y[i] = -y[i];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_zero_nuisance_column_does_not_hide_turns_across_a_pole() {
        let target = |r: &[f64]| ((1456. * r[2] - 87.) / (1. + 0.8 * r[0])).sin();
        let mut x = draw(27135, 384, 4.);
        for i in 0..x.rows() {
            x[(i, 1)] = 0.;
        }
        let y: Vec<_> = x.row_iter().map(target).collect();
        let e = propose(&x, &y).unwrap();
        let test = draw(18367, 117, 5.);
        let truth: Vec<_> = test.row_iter().map(target).collect();
        assert!(fvu(&values(&e, &test), &truth).unwrap() < 1e-20, "{e}");
    }
}
