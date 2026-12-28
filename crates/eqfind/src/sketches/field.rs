//! One-sided responses admit two useful changes of coordinate. Subtract
//! a supporting trend before taking logs, or remove a multiplicative field
//! before testing whether an unknown primitive has an affine background.
use super::Dictionary;
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{axpy, dot, lstsq_gelsy, median, norm},
};
use std::array::from_fn;
const N: usize = 160;
type Trace = [f64; N];
type Book = Dictionary<N>;
struct Span(Vec<Trace>);
impl Span {
    fn new(book: &Book, d: usize, w: &Trace) -> Option<Self> {
        let mut basis = Self(Vec::with_capacity(d + 1));
        for v in &book.v[..=d] {
            let mut u = from_fn(|i| v[i] * w[i]);
            let scale = norm(&u);
            for _ in 0..2 {
                basis.clear(&mut u);
            }
            let s = norm(&u);
            if !(s > 1e-13 * scale) {
                return None;
            }
            basis.0.push(u.map(|t| t / s));
        }
        Some(basis)
    }
    fn clear(&self, z: &mut Trace) {
        for q in &self.0 {
            axpy(-dot(z, q), q, z);
        }
    }
    fn matching(&self, raw: &Trace, z: &Trace, w: &Trace) -> f64 {
        let mut x = from_fn(|i| raw[i] * w[i]);
        let c = dot(z, &x);
        let scale = dot(&x, &x);
        if !(c * c > 1e-15 * scale) {
            return 0.;
        }
        self.clear(&mut x);
        let h = dot(&x, &x);
        if !(h > 1e-15 * scale) {
            return 0.;
        }
        c * c / h
    }
}
struct Trial<'a> {
    x: &'a Mat,
    y: &'a [f64],
    cols: Columns,
}
impl Trial<'_> {
    fn check(&self, e: Expr) -> Option<Expr> {
        let p = predict(&e, &self.cols)?;
        let loss = fvu(&p, self.y)?;
        (loss < 1e-19 && p.iter().zip(self.y).all(|(p, y)| (p - y).abs() < 2e-8 * (1. + y.abs()))).then_some(e)
    }
    fn solve(&self, z: &Trace, w: &Trace, extra: &Expr) -> Option<(Vec<f64>, Mat)> {
        let v = predict(extra, &self.cols)?;
        let d = self.x.cols();
        let n = d + 2;
        let full = Mat::from_fn(self.y.len(), n, |i, j| {
            if j == 0 {
                1.
            } else if j == n - 1 {
                v[i]
            } else {
                self.x[(i, j - 1)]
            }
        });
        let input = Mat::from_fn(N, n, |i, j| w[i] * full[(i, j)]);
        let u: Trace = from_fn(|i| z[i] * w[i]);
        let fit = lstsq_gelsy(&input, &u, Some(1e-12)).ok()?;
        (fit.rank == n).then_some((fit.x, full))
    }
    fn emit(&self, v: &[f64], feat: &Expr) -> Expr {
        let peak = v.iter().map(|z| z.abs()).fold(0., f64::max);
        Expr::sum(v.iter().enumerate().filter_map(|(i, &t)| {
            if t.abs() < peak * 1e-10 {
                return None;
            }
            let e = if i == 0 {
                Expr::one()
            } else if i + 1 == v.len() {
                feat.clone()
            } else {
                Expr::sym(i - 1)
            };
            Some(Expr::float(t) * e)
        }))
    }
    fn exponential(&self, a: &Expr, b: &Expr, beta: f64, sigma: f64, z: &Trace, w: &Trace) -> Option<Expr> {
        let (mut h, full) = self.solve(z, w, b)?;
        let mut level = beta;
        let base = predict(a, &self.cols)?;
        let p = h.len();
        let mut jac = Mat::zeros(self.y.len(), p + 1);
        let mut rhs = vec![0.; self.y.len()];
        let peak = eqfind_core::linalg::max_abs(self.y);
        for _ in 0..10 {
            for i in 0..self.y.len() {
                let t = sigma * dot(&h, full.row(i)).exp();
                let gain = 1. / (self.y[i].abs() + peak * 1e-10);
                let err = (self.y[i] - level * base[i] - t) * gain;
                if !err.is_finite() || err.abs() > 1e4 {
                    return None;
                }
                rhs[i] = err;
                for (q, &v) in jac.row_mut(i).iter_mut().zip(full.row(i)) {
                    *q = t * gain * v;
                }
                jac[(i, p)] = gain * base[i];
            }
            let fit = lstsq_gelsy(&jac, &rhs, Some(1e-13)).ok()?;
            axpy(1., &fit.x[..p], &mut h);
            level += fit.x[p];
            if norm(&rhs) < 1e-12 {
                break;
            }
        }
        let gain = sigma * h[0].exp();
        h[0] = 0.;
        let exponent = self.emit(&h, b);
        self.check(Expr::float(level) * a + Expr::float(gain) * exponent.exp())
    }
    fn exposed(&self, book: &Book, first: usize) -> Option<Expr> {
        let d = self.x.cols();
        for axis in 0..=d {
            let x = &book.v[axis];
            for sigma in [1., -1.] {
                let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
                for (&v, &y) in x.iter().zip(self.y) {
                    if sigma * v > 0. {
                        hi = hi.min(y / v);
                    } else if sigma * v < 0. {
                        lo = lo.max(y / v);
                    }
                }
                if lo > hi {
                    continue;
                }
                for beta in [hi, lo] {
                    if !beta.is_finite() {
                        continue;
                    }
                    let r: Trace = from_fn(|i| sigma * (self.y[i] - beta * x[i]));
                    let mid = median(&r);
                    if !(mid > 0.) {
                        continue;
                    }
                    let w = r.map(|t| t.max(0.) / t.hypot(0.1 * mid));
                    let z = r.map(|t| t.max(1e-12 * mid).ln());
                    let mut u = from_fn(|i| w[i] * z[i]);
                    let Some(q) = Span::new(book, d, &w) else {
                        continue;
                    };
                    let before = norm(&u);
                    q.clear(&mut u);
                    let length = norm(&u);
                    if !(length > 1e-9 * before) {
                        continue;
                    }
                    for a in &mut u {
                        *a /= length;
                    }
                    let mut hits: Vec<_> = (first..book.len())
                        .filter_map(|j| {
                            let v = q.matching(&book.v[j], &u, &w);
                            (0.987..=1.00001).contains(&v).then_some((v, j))
                        })
                        .collect();
                    hits.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                    for (_, k) in hits.into_iter().take(4) {
                        if let Some(e) = self.exponential(&book.expr(axis), &book.expr(k), beta, sigma, &z, &w) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }
}
// Free exponential field. Linearize the multiplicative correction before
// looking for a non-affine term: z exp(X·delta) = z + diag(z) X delta.
// A common QR then gives a score for every nonlinear feature after removing
// both the affine component and the uncertainty in all fitted rates.
struct Gradient {
    rates: Vec<f64>,
    offset: Vec<f64>,
    terms: Vec<f64>,
    rhs: Trace,
    weights: Trace,
    polar: bool,
}
struct Rank {
    h: Vec<Trace>,
    r: Trace,
}
impl Rank {
    fn new(cols: impl Iterator<Item = Trace>, mut z: Trace) -> Option<Self> {
        let mut basis = Vec::<Trace>::new();
        for mut v in cols {
            let size = norm(&v);
            for q in &basis {
                axpy(-dot(&v, q), q, &mut v);
            }
            let mag = norm(&v);
            if !(mag > 1e-10 * size) {
                return None;
            }
            for t in &mut v {
                *t /= mag;
            }
            axpy(-dot(&v, &z), &v, &mut z);
            basis.push(v);
        }
        let len = norm(&z);
        if !len.is_normal() {
            return None;
        }
        for t in &mut z {
            *t /= len;
        }
        Some(Self { h: basis, r: z })
    }
    fn score(&self, a: &Trace) -> f64 {
        let mut b = *a;
        let value = dot(&self.r, &b);
        let size = dot(&b, &b);
        if !(value * value > 1e-14 * size) {
            return 0.;
        }
        for t in &self.h {
            axpy(-dot(t, &b), t, &mut b);
        }
        let m = dot(&b, &b);
        if m > 1e-15 * size { value * value / m } else { 0. }
    }
}
impl Gradient {
    fn new(x: &Mat, y: &[f64], invert: bool) -> Option<Self> {
        let d = x.cols();
        let offset: Vec<_> = (0..d).map(|j| x.col_iter(j).take(N).sum::<f64>() / N as f64).collect();
        let a = Mat::from_fn(N, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] - offset[j - 1] });
        let z: Trace = from_fn(|i| if invert { 1. / y[i] } else { y[i] });
        if z.iter().any(|t| !t.is_normal()) {
            return None;
        }
        let c = lstsq_gelsy(&a, &z.map(|t| -t.abs().ln()), Some(1e-10)).ok()?.x;
        Some(Self { rates: c[1..].to_vec(), offset, terms: vec![], rhs: z, weights: [1.; N], polar: invert })
    }
    fn fit(&mut self, book: &Book, feat: Option<&Trace>) -> Option<()> {
        let d = self.rates.len();
        let m = d + 1 + usize::from(feat.is_some());
        let mut a = Mat::zeros(N, d + m);
        let mean = |j| self.offset[j];
        let mut rhs = [0.; N];
        let mut best = f64::INFINITY;
        let mut rates = self.rates.clone();
        for _ in 0..if feat.is_some() { 16 } else { 10 } {
            for i in 0..N {
                let value = (0..d).map(|j| self.rates[j] * (book.v[j + 1][i] - mean(j))).sum::<f64>();
                rhs[i] = self.rhs[i] * value.exp();
            }
            let scale = median(&rhs.map(f64::abs));
            if !scale.is_normal() || rhs.iter().any(|t| !t.is_finite()) {
                return None;
            }
            for i in 0..N {
                let r = rhs[i] / scale;
                let w = 1. / r.hypot(1.25);
                self.weights[i] = w;
                rhs[i] = w * r;
                let t = a.row_mut(i);
                t[0] = w;
                for j in 0..d {
                    let v = book.v[j + 1][i] - mean(j);
                    t[j + 1] = w * v;
                    t[m + j] = rhs[i] * v;
                }
                if let Some(f) = feat {
                    t[d + 1] = w * f[i];
                }
            }
            let c = lstsq_gelsy(&a, &rhs, Some(1e-12)).ok()?.x;
            let e = a.row_iter().zip(rhs).map(|(r, y)| (dot(&r[..m], &c[..m]) - y).powi(2)).sum::<f64>() / dot(&rhs, &rhs);
            if e < best {
                best = e;
                rates.copy_from_slice(&self.rates);
                self.terms.clear();
                self.terms.extend(c[..m].iter().map(|t| t * scale));
            } else if e > best * 1.3 {
                break;
            }
            if e < 1e-26 || norm(&c[m..]) < 1e-13 {
                break;
            }
            axpy(-1., &c[m..], &mut self.rates);
        }
        if (feat.is_some() && best > 1e-16) || best > 0.85 {
            return None;
        }
        self.rates = rates;
        Some(())
    }
    fn rank(&mut self, b: &Book) -> Option<Rank> {
        let d = self.rates.len();
        let z: Trace = from_fn(|i| self.rhs[i] * (0..d).map(|k| self.rates[k] * (b.v[k + 1][i] - self.offset[k])).sum::<f64>().exp());
        let scale = median(&z.map(f64::abs));
        if !scale.is_normal() {
            return None;
        }
        self.weights = z.map(|q| 1. / (q / scale).hypot(1.25));
        let r: Trace = from_fn(|i| z[i] * self.weights[i] / scale);
        Rank::new(
            (0..=2 * d).map(|j| {
                from_fn(|i| {
                    if j == 0 {
                        self.weights[i]
                    } else if j <= d {
                        self.weights[i] * (b.v[j][i] - self.offset[j - 1])
                    } else {
                        r[i] * (b.v[j - d][i] - self.offset[j - d - 1])
                    }
                })
            }),
            r,
        )
    }
    fn emit(&self, term: Expr) -> Expr {
        let d = self.rates.len();
        let mut arg = Expr::zero();
        let mut a = Expr::float(self.terms[0]);
        let scale = self.terms.iter().map(|t| t.abs()).fold(0., f64::max);
        for i in 0..d {
            let z = Expr::sym(i) - Expr::float(self.offset[i]);
            if self.rates[i].abs() > 1e-10 {
                arg = arg + Expr::float(self.rates[i]) * &z;
            }
            if self.terms[i + 1].abs() > 1e-10 * scale {
                a = a + Expr::float(self.terms[i + 1]) * z;
            }
        }
        a = a + Expr::float(self.terms[d + 1]) * term;
        if self.polar { arg.exp() / a } else { a * (-arg).exp() }
    }
}
#[derive(Copy, Clone)]
struct Basis {
    support: usize,
    pos: usize,
    wave: u8,
    log: bool,
}
impl Basis {
    fn expr(&self) -> Expr {
        let mut t = Expr::one();
        for i in 0..=self.support.ilog2() {
            if self.support & (1 << i) == 0 {
                continue;
            }
            let x = Expr::sym(i as usize);
            t = if self.pos & (1 << i) != 0 { t * x } else { t / x };
        }
        let t = match self.wave {
            0 => t,
            1 => t.sin(),
            _ => t.cos(),
        };
        if self.log { t.abs().log() } else { t }
    }
}
impl Trial<'_> {
    fn normalized(&self, bank: &Book) -> Option<Expr> {
        let d = self.x.cols();
        if d < 2 {
            return None;
        }
        for invert in [true, false] {
            let Some(mut view) = Gradient::new(self.x, self.y, invert) else {
                continue;
            };
            let Some(rank) = view.fit(bank, None).and_then(|_| view.rank(bank)) else {
                continue;
            };
            let mut best = 0.76;
            let mut winner = None;
            for support in 1..1usize << d {
                if support.count_ones() > 4 {
                    continue;
                }
                let mut pos = support;
                loop {
                    let mut arg = [1.; N];
                    for i in 0..d {
                        if support & (1 << i) == 0 {
                            continue;
                        }
                        let x = &bank.v[i + 1];
                        let positive = pos & (1 << i) != 0;
                        for k in 0..N {
                            if positive {
                                arg[k] *= x[k];
                            } else {
                                arg[k] /= x[k];
                            }
                        }
                    }
                    let mut test = |q: Trace, wave: u8, log: bool| {
                        let v: Trace = from_fn(|i| q[i] * view.weights[i]);
                        let score = rank.score(&v);
                        if score > best && score < 1.00001 {
                            best = score;
                            winner = Some((Basis { support, pos, wave, log }, q));
                        }
                    };
                    test(arg, 0, false);
                    let s = arg.map(f64::sin_cos);
                    for wave in [1, 2] {
                        let f = s.map(|p| if wave == 1 { p.0 } else { p.1 });
                        test(f, wave, false);
                        test(f.map(|t| t.abs().ln()), wave, true);
                    }
                    if pos == 0 {
                        break;
                    }
                    pos = (pos - 1) & support;
                }
            }
            if let Some((b, v)) = winner
                && view.fit(bank, Some(&v)).is_some()
                && let Some(e) = self.check(view.emit(b.expr()))
            {
                return Some(e);
            }
        }
        None
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(1..=8).contains(&d) || y.len() < N {
        return None;
    }
    let trial = Trial { x, y, cols: Columns::new(x) };
    let mut words = super::Words::<N>::new(x);
    if let Some(e) = trial.normalized(&words.book) {
        return Some(e);
    }
    if d <= 4 {
        words.grow();
        words.grow();
        if let Some(e) = trial.exposed(&words.book, d + 1) {
            return Some(e);
        }
    }
    None
}
