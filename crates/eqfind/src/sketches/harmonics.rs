//! Learn a rational function on a cylinder: polynomial dependence on
//! the measured coordinate and trigonometric dependence on a second,
//! freely selected input word. A single projected derivative updates the
//! rate, eliminating all numerator and denominator coefficients at once.
// On a genuine scalar projection, the closest abscissa pairs should
// retain some local order even if most separations exceed a period.
fn coherent(x: &Mat, y: &[f64]) -> Vec<bool> {
    let n = y.len();
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
    let mut rank = vec![0.; n];
    for (i, &j) in order.iter().enumerate() {
        rank[j] = i as f64 / n as f64
    }
    let mut cost = vec![(0., 0.); n - 1];
    (0..x.cols())
        .map(|g| {
            order.sort_unstable_by(|&l, &r| x[(l, g)].total_cmp(&x[(r, g)]));
            let mut turns = 0;
            let mut prev = 0.;
            for (s, p) in cost.iter_mut().zip(order.windows(2)) {
                let i = p[0];
                let j = p[1];
                let du = rank[j] - rank[i];
                turns += usize::from(du * prev < 0.);
                prev = du;
                *s = (x[(j, g)] - x[(i, g)], du.abs());
            }
            let k = (n / 24).max(10);
            cost.select_nth_unstable_by(k, |(a, _), (b, _)| a.total_cmp(&b));
            let near = cost[..k].iter().map(|t| t.1).sum::<f64>();
            turns >= 6 && near < 0.18 * k as f64
        })
        .collect()
}

use crate::fourier::{Complex, SIDE, pass, reverse};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{QrFactor, dot, median},
};
use std::f64::consts::TAU;
const N: usize = 112;
// Leave at least twice as many observations as fitted coefficients.
const DEGREE: usize = 3;
const ORDER: usize = 3;
const MAX: usize = (DEGREE + 1) * (2 * ORDER + 1);
const _: () = assert!(N >= 4 * MAX);
#[derive(Clone, Copy)]
struct Link {
    atom: usize,
    base: usize,
}
#[derive(Clone, Copy)]
struct Ray {
    link: Link,
    r: f64,
    step: f64,
    score: f64,
}
fn power(x: &mut [f64]) {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let mut norm = 0.;
    for v in x.iter_mut() {
        *v -= mean;
        norm += *v * *v;
    }
    if !norm.is_normal() {
        x.fill(0.);
        return;
    }
    let inv = norm.sqrt().recip();
    for v in x {
        *v *= inv
    }
}
// Pack two real profiles into a complex transform, then separate
// their powers using the conjugate negative bins. A peak only seeds
// the continuous solve: neither bin centres nor samples enter the law.
fn lines(u: &[f64], link: Link, a: &[f64], b: &[f64], out: &mut Vec<Ray>) {
    let mut t = u.to_vec();
    let k = t.len() / 50;
    let upper = t.len() - 1 - k;
    let hi = *t.select_nth_unstable_by(upper, f64::total_cmp).1;
    let lo = *t[..upper].select_nth_unstable_by(k, f64::total_cmp).1;
    let width = SIDE / 2;
    let dt = width as f64 / (hi - lo);
    if !dt.is_normal() {
        return;
    }
    let mut grid = [Complex::default(); SIDE];
    for (i, &v) in u.iter().enumerate() {
        let f = (v - lo) * dt;
        if f.abs() > 1e8 {
            continue;
        }
        let l = f.floor();
        let k = l as i64 as usize;
        let q = f - l;
        let v = &mut grid[reverse(k & (SIDE - 1), SIDE)];
        v.0 += (1. - q) * a[i];
        v.1 += (1. - q) * b[i];
        let v = &mut grid[reverse(k.wrapping_add(1) & (SIDE - 1), SIDE)];
        v.0 += q * a[i];
        v.1 += q * b[i];
    }
    pass(&mut grid, SIDE, 1);
    let rate = TAU * dt / SIDE as f64;
    let mut peak = [(0., 0usize); 3];
    let energy = |i: usize| {
        let v = grid[i];
        let p = grid[SIDE - i];
        let x = (v.0 + p.0).powi(2) + (v.1 - p.1).powi(2);
        let z = (v.0 - p.0).powi(2) + (v.1 + p.1).powi(2);
        0.25 * x.max(z)
    };
    let mut before = energy(5);
    let mut here = energy(6);
    for i in 6..SIDE / 2 - 1 {
        let after = energy(i + 1);
        if here > before && here > after && here > 18. && here > peak[2].0 {
            let j = peak.partition_point(|p| p.0 > here);
            peak.copy_within(j..2, j + 1);
            peak[j] = (here, i)
        }
        before = here;
        here = after
    }
    for (score, i) in peak {
        if i > 0 {
            let a = energy(i - 1);
            let b = energy(i + 1);
            let delta = 0.5 * (b - a) / (2. * score - a - b);
            out.push(Ray { link, r: (i as f64 + delta) * rate, step: rate, score })
        }
    }
}
fn scan(x: &Mat, y: &[f64], words: &super::Words<64>) -> Vec<Ray> {
    let level = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    let mut a = y.iter().map(|t| *t / t.hypot(level)).collect::<Vec<_>>();
    let mut b = y.iter().map(|t| t.abs().max(1e-120).ln()).collect::<Vec<_>>();
    power(&mut a);
    power(&mut b);
    let mut out = vec![];
    let mut c = y.iter().map(|t| t.atan2(level)).collect::<Vec<_>>();
    let mut d = c.iter().map(|z| (2. * z).cos()).collect::<Vec<_>>();
    power(&mut c);
    power(&mut d);
    let cols = Columns::new(x);
    let book = &words.book;
    let ok = coherent(x, y);
    for i in 1..book.len() {
        let n = book.nodes[i];
        let base = if i <= x.cols() {
            i - 1
        } else if n.2 == 0 {
            n.1 - 1
        } else {
            continue;
        };
        if !ok[base] {
            continue;
        }
        let Some(t) = predict(&book.expr(i), &cols) else { continue };
        lines(&t, Link { atom: i, base }, &a, &b, &mut out);
        lines(&t, Link { atom: i, base }, &c, &d, &mut out);
    }
    out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut rays = Vec::new();
    for v in out {
        if !rays.iter().any(|q: &Ray| q.link.atom == v.link.atom && (q.r - v.r).abs() < 0.45 * v.step) {
            rays.push(v)
        }
    }
    rays
}
struct Trace {
    base: Expr,
    arg: Expr,
    scale: f64,
    y: [f64; N],
    weight: [f64; N],
    t: [f64; N],
    other: Option<(Expr, [f64; N])>,
    u: [f64; N],
}
impl Trace {
    fn new(x: &Mat, y: &[f64], words: &super::Words<64>, ray: Ray) -> Option<Self> {
        let arg = words.book.expr(ray.link.atom);
        let idx = ray.link.base;
        let h = x.col(idx);
        let low = h.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let b = low.midpoint(hi);
        let r = hi - b;
        if !r.is_normal() {
            return None;
        }
        let base = (Expr::sym(idx) - Expr::float(b)) / Expr::float(r);
        let v = predict(&arg, &Columns::new(x))?;
        let refp = median(&v);
        let arg = arg - Expr::float(refp);
        let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !scale.is_normal() {
            return None;
        }
        let ids = std::array::from_fn::<_, N, _>(|i| i * y.len() / N);
        let y = ids.map(|i| y[i] / scale);
        let weight = y.map(|v| v.hypot(1.).recip());
        let t = ids.map(|i| v[i] - refp);
        let u = ids.map(|i| (h[i] - b) / r);
        Some(Self { base, arg, scale, y, weight, t, u, other: None })
    }
    fn expand(&self, degree: usize, order: usize, rate: [f64; 2], b: &mut [[f64; N]; MAX], jac: &mut [[f64; N]; MAX]) {
        let pitch = degree + 1;
        for i in 0..N {
            let t = rate[0] * self.t[i];
            let (sn, cs) = if let Some((_, u)) = &self.other { (t + rate[1] * u[i]).sin_cos() } else { t.sin_cos() };
            let (mut s, mut c) = (0., 1.);
            let mut r = 1.;
            for j in 0..pitch {
                b[j][i] = r;
                r *= self.u[i]
            }
            for k in 0..order {
                (s, c) = (s * cs + c * sn, c * cs - s * sn);
                // A pair shares the phase derivative. Apply both chain-rule
                // factors after accumulating the linear combination.
                let t = if self.other.is_some() { (k + 1) as f64 } else { self.t[i] * (k + 1) as f64 };
                let m = (1 + 2 * k) * pitch;
                for j in 0..pitch {
                    let p = b[j][i];
                    b[m + j][i] = c * p;
                    b[m + j + pitch][i] = s * p;
                    jac[m + j][i] = -s * t * p;
                    jac[m + j + pitch][i] = c * t * p;
                }
            }
        }
    }
}

impl Trace {
    // Each row is w [B | -y B*], with B* omitting the constant, since
    // the denominator's constant fixes the projective scale. Apply one
    // pivoted QR to the target and the rate derivatives with the linear
    // coefficients frozen. Their tails are orthogonal to the entire
    // coefficient space, leaving at most two nonlinear directions.
    fn solve(&self, d: usize, h: usize, (mut rate, step): ([f64; 2], f64), x: &Mat, y: &[f64]) -> Option<Expr> {
        let m = (d + 1) * (2 * h + 1);
        let k = 2 * m - 1;
        let mut matrix = Mat::zeros(k, N);
        let mut b = [[0.; N]; MAX];
        let mut jac = [[0.; N]; MAX];
        let mut weights = self.weight;
        let mut prev = f64::INFINITY;
        for iter in 0..15 {
            self.expand(d, h, rate, &mut b, &mut jac);
            let mut rhs = std::array::from_fn::<_, N, _>(|i| weights[i] * self.y[i]);
            for (j, bj) in b[..m].iter().enumerate() {
                for (p, (z, w)) in matrix.row_mut(j).iter_mut().zip(bj.iter().zip(weights)) {
                    *p = z * w;
                }
                if j != 0 {
                    for (p, (z, y)) in matrix.row_mut(j + m - 1).iter_mut().zip(bj.iter().zip(rhs)) {
                        *p = -z * y;
                    }
                }
            }
            let qr = QrFactor::pivoted_rows(&matrix);
            qr.apply_qt(&mut rhs);
            let mut r = rhs;
            let mut coef = [0.; 2 * MAX];
            let residual = dot(&r[k..], &r[k..]);
            if !residual.is_finite() || iter >= 1 && residual >= 0.999 * prev && residual > 1e-10 {
                return None;
            }
            for i in (0..k).rev() {
                let col = qr.r_col(i);
                if col[i].abs() < 1e-13 * qr.r_col(0)[0].abs() {
                    return None;
                }
                let v = r[i] / col[i];
                coef[qr.perm()[i]] = v;
                for j in 0..i {
                    r[j] -= v * col[j];
                }
            }
            let mut mag = 0.;
            let mut der = [0.; N];
            let mut den = [1.; N];
            let mut num = [coef[0]; N];
            for j in 1..m {
                let a = coef[j];
                let c = coef[j + m - 1];
                for i in 0..N {
                    num[i] += a * b[j][i];
                    den[i] += c * b[j][i];
                    der[i] += (a - self.y[i] * c) * jac[j][i];
                }
            }
            for i in 0..N {
                mag += ((num[i] / den[i] - self.y[i]) * self.weight[i]).powi(2);
                der[i] *= weights[i]
            }
            if mag < 1e-22
                && let Some(law) = self.output(rate, &coef[..k], d, h, x, y)
            {
                return Some(law);
            }

            let (dk, dv) = if let Some((_, axis)) = &self.other {
                let mut b = std::array::from_fn::<_, N, _>(|i| axis[i] * der[i]);
                for (i, t) in der.iter_mut().enumerate() {
                    *t *= self.t[i]
                }
                qr.apply_qt(&mut der);
                qr.apply_qt(&mut b);
                let (a, b, t) = (&der[k..], &b[k..], &rhs[k..]);
                let (aa, ab, bb, at, bt) = (dot(a, a), dot(a, b), dot(b, b), dot(a, t), dot(b, t));
                let det = aa * bb - ab * ab;
                if !(det > 1e-10 * aa * bb) {
                    return None;
                }
                ((at * bb - bt * ab) / det, (bt * aa - at * ab) / det)
            } else {
                qr.apply_qt(&mut der);
                (dot(&der[k..], &rhs[k..]) / dot(&der[k..], &der[k..]), 0.)
            };
            let change = dk.abs() + dv.abs();
            if !(change < step * 6. && change > 1e-14 * step) {
                break;
            }
            // Only after localization use the fitted denominator to
            // approximate the error in output units.
            if iter >= 3 && mag < 1e-5 {
                let mid = median(&den.map(f64::abs));
                for i in 0..N {
                    weights[i] = self.weight[i] * mid / den[i].abs().max(0.01 * mid)
                }
                prev = f64::INFINITY
            } else {
                prev = residual
            }
            rate[0] += dk;
            rate[1] += dv;
        }
        None
    }
    fn output(&self, rate: [f64; 2], c: &[f64], d: usize, h: usize, x: &Mat, y: &[f64]) -> Option<Expr> {
        let m = (d + 1) * (2 * h + 1);
        let mut weights = vec![1.];
        weights.extend_from_slice(&c[m..]);
        let cols = Columns::new(x);
        let mut arg = Expr::float(rate[0]) * self.arg.clone();
        if let Some((u, _)) = &self.other {
            arg = arg + Expr::float(rate[1]) * u.clone();
        }
        let pitch = d + 1;
        for drop in [1e-10, 0.] {
            let fold = |a: &[f64]| {
                let norm = a.iter().map(|t| t.abs()).fold(0., f64::max);
                let mut terms = vec![];
                for (i, p) in a.chunks_exact(pitch).enumerate() {
                    let mut poly = Expr::zero();
                    for &v in p.iter().rev() {
                        poly = poly * self.base.clone();
                        if v.abs() > drop * norm {
                            poly = poly + Expr::float(v)
                        }
                    }
                    if poly == Expr::zero() {
                        continue;
                    }
                    if i > 0 {
                        let t = Expr::int(i.div_ceil(2) as i128) * arg.clone();
                        poly = poly * if i % 2 == 1 { t.cos() } else { t.sin() }
                    }
                    terms.push(poly)
                }
                Expr::sum(terms)
            };
            let e = Expr::float(self.scale) * fold(&c[..m]) / fold(&weights);
            let Some(pred) = predict(&e, &cols) else { continue };
            if fvu(&pred, y)? < 1e-19 && pred.iter().zip(y).all(|(&t, &v)| (t - v).abs() <= 1e-7 * (self.scale + v.abs())) {
                return Some(e);
            }
        }
        None
    }
}

// The lift determines both coordinates and the joint rate. Resolve the
// remaining small frequency errors in the same coefficient complement as
// the one-axis scan. Unlike a folded readout, this need not be symmetric.
pub(super) fn orbit(x: &Mat, y: &[f64], arg: Expr, second: Option<Expr>) -> Option<Expr> {
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let cols = Columns::new(x);
    let mut angle = predict(&arg, &cols)?;
    let ids = std::array::from_fn::<_, N, _>(|i| i * y.len() / N);
    let t = ids.map(|i| angle[i]);
    let other = if let Some(axis) = second {
        let v = predict(&axis, &cols)?;
        for (t, q) in angle.iter_mut().zip(&v) {
            *t += q
        }
        Some((axis, ids.map(|i| v[i])))
    } else {
        None
    };
    let center = median(&angle);
    let band = median(&angle.iter().map(|t| (t - center).abs()).collect::<Vec<_>>());
    if !band.is_normal() {
        return None;
    }
    // The largest empty arc of n uniform angles is of order log(n)/n.
    // Do not continue a numerical quotient across a poorly sampled arc.
    for t in &mut angle {
        *t = t.rem_euclid(TAU)
    }
    angle.sort_unstable_by(f64::total_cmp);
    let n = angle.len();
    let gap = angle.windows(2).map(|p| p[1] - p[0]).fold(angle[0] + TAU - angle[n - 1], f64::max);
    if gap > 6. * TAU * (n as f64).ln() / n as f64 {
        return None;
    }
    let local = ids.map(|i| y[i] / scale);
    let weight = local.map(|v| v.hypot(1.).recip());
    let panel = Trace { base: Expr::one(), arg, scale, y: local, weight, t, u: [0.; N], other };
    (1..=10).find_map(|h| panel.solve(0, h, ([1., 1.], 1. / band), x, y))
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < N || x.cols() > 9 {
        return None;
    }
    let mut b = super::Words::new(x);
    b.grow();
    let candidates = scan(x, y, &b);
    for &ray in candidates.iter().take(3) {
        let Some(z) = Trace::new(x, y, &b, ray) else { continue }; // A strong line can be a harmonic of the fundamental. Try the
        // complete lower-order rectangles before fitting higher orders.
        for h in 1..=ORDER {
            for div in 1..=h {
                let r = Ray { r: ray.r / div as f64, ..ray };
                if r.r < 5. * r.step {
                    continue;
                }
                for d in 0..=DEGREE {
                    if let Some(e) = z.solve(d, h, ([r.r, 0.], r.step), x, y) {
                        return Some(e);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;
    #[test]
    fn harmonics_with_drift_transfer_past_the_fitting_interval() {
        let mut rng = Generator::new(49713);
        let mut draw = |n, hi| Mat::from_vec(n, 3, rng.uniform_vec(0.4, hi, n * 3));
        let x = draw(401, 3.8);
        let t = draw(114, 4.6);
        let y = |x: &Mat| {
            x.col_iter(2)
                .map(|z| {
                    let a = 41.72 * z.ln();
                    (0.7 * z + a.cos() - 2.35 * (2. * a).sin()) / (2.4 + 0.12 * z * z + 0.24 * a.sin())
                })
                .collect::<Vec<_>>()
        };
        let law = propose(&x, &y(&x)).unwrap();
        let p = predict(&law, &Columns::new(&t)).unwrap();
        assert!(fvu(&p, &y(&t)).unwrap() < 1e-17);
    }
}
