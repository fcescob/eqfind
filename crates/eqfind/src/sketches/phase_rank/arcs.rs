//! On a short arc an inverse angle equals ±P(x)/Q(x) plus an unknown
//! turn offset. Multiply through by Q: a divided difference of order
//! d+1 kills both polynomials and the unknown multiple of Q. This leaves
//! a linear constraint on Q, even across arcs with different signs and
//! offsets. Estimate P from short increments only after recovering Q.
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{lstsq_gelsy, median},
};
use eqfind_npyrand::Generator;
use std::{
    array::from_fn,
    f64::consts::{PI, TAU},
};
// The degree limits both stencil order and minimal signed system size.
// A single unknown pair of degree-d polynomials uses 2d+1 parameters
// after fixing the homogeneous gauge, plus up to two sensor parameters.
const D: usize = 4;
const L: usize = D + 1;
const S: usize = L + 1;
type Poly = [f64; L];
const COLUMNS: usize = 2 * D + 3;
type Row = [f64; COLUMNS];
#[inline]
fn value(a: &Poly, b: &Poly) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3]) + a[4] * b[4]
}
#[inline]
fn basis(x: f64) -> Poly {
    let mut p = [0.; L];
    p[0] = 1.;
    p[1] = x;
    for i in 2..L {
        p[i] = 2. * x * p[i - 1] - p[i - 2]
    }
    p
}
#[inline]
fn wrap(x: f64, period: f64) -> f64 {
    x - period * (x / period).round()
}
fn poly(coef: Poly, x: Expr) -> Expr {
    // Convert the compact Chebyshev expansion to a linear-size Horner tree.
    let mut powers = [0.; L];
    let mut prev = [0.; L];
    let mut next = [0.; L];
    prev[0] = 1.;
    next[1] = 1.;
    powers[0] = coef[0];
    for i in 1..L {
        for j in 0..=i {
            powers[j] += coef[i] * next[j]
        }
        if i + 1 < L {
            for j in (1..=i + 1).rev() {
                prev[j] = 2. * next[j - 1] - prev[j]
            }
            prev[0] *= -1.;
            std::mem::swap(&mut prev, &mut next)
        }
    }
    powers.iter().rev().fold(Expr::zero(), |t, &v| t * x.clone() + Expr::float(v))
}
#[derive(Copy, Clone)]
struct Profile {
    a: f64,
    b: f64,
    tan: bool,
}
#[derive(Copy, Clone)]
struct Level {
    u: f64,
    da: f64,
    db: f64,
}
impl Profile {
    fn lift(self, t: f64) -> Level {
        let q = (t - self.a) / self.b;
        let (u, da) = if self.tan { (q.atan(), -1. / self.b / (1. + q * q)) } else { (q.clamp(-1., 1.).acos(), 1. / self.b / (1. - q * q).max(1e-14).sqrt()) };
        Level { u, da, db: da * q }
    }
    fn emit(self, t: Expr) -> Expr {
        Expr::float(self.a) + Expr::float(self.b) * if self.tan { t.tan() } else { t.cos() }
    }
    fn period(self) -> f64 {
        if self.tan { PI } else { TAU }
    }
}

// A normalized product of inverse separations. Scaling by the stencil
// diameter keeps the barycentric weights dimensionless.
fn weights<const W: usize>(x: &[f64], i: usize, stride: usize, n: usize) -> [f64; W] {
    let mut w = [1.; W];
    let width = x[i + (n - 1) * stride] - x[i];
    for j in 1..n {
        for k in 0..j {
            let r = width / (x[i + j * stride] - x[i + k * stride]);
            w[k] *= -r;
            w[j] *= r;
        }
    }
    w
}
struct Stencil {
    start: usize,
    stride: usize,
    weight: [f64; S],
}
impl Stencil {
    fn new(z: &[f64], d: usize) -> Vec<Self> {
        let mut out = Vec::with_capacity(z.len() * 3);
        for stride in [1, 2, 4, 8, 16] {
            let end = (d + 1) * stride;
            if z.len() <= end {
                continue;
            }
            for start in (0..z.len() - end).step_by((stride / 2).max(1)) {
                let mut weight = weights::<S>(z, start, stride, d + 2);
                let norm = weight[..d + 2].iter().map(|t| t * t).sum::<f64>().sqrt();
                if !norm.is_normal() {
                    continue;
                }
                for v in &mut weight[..d + 2] {
                    *v /= norm
                }
                out.push(Self { start, stride, weight })
            }
        }
        out
    }
}
#[derive(Copy, Clone)]
struct Direction {
    p: Poly,
    dx: Poly,
    dy: Poly,
    price: f64,
}
impl Direction {
    fn new(s: &Stencil, d: usize, t: &[Level], v: &[Poly], tan: bool) -> Option<Self> {
        let mid = t[s.start + s.stride * ((d + 2) / 2)];
        let (mut p, mut x, mut y) = ([0.; L], [0.; L], [0.; L]);
        let mut mass = 0.;
        for j in 0..d + 2 {
            let h = s.start + s.stride * j;
            let a = t[h];
            let q = a.u - mid.u;
            let q = if tan { wrap(q, PI) } else { q };
            let w = s.weight[j];
            mass += (q * w).abs();
            for i in 0..=d {
                let r = w * v[h][i];
                p[i] += r * q;
                x[i] += r * (a.da - mid.da);
                y[i] += r * (a.db - mid.db)
            }
        }
        let norm = value(&p, &p).sqrt();
        if !(norm > 1e-14 && norm.is_normal()) {
            return None;
        }
        let price = norm / (mass + 1e-16) + 1e-12 / norm;
        for j in 0..=d {
            p[j] /= norm;
            x[j] /= norm;
            y[j] /= norm
        }
        Some(Self { p, dx: x, dy: y, price })
    }
}
fn maximal(h: &Poly) -> usize {
    (0..L).max_by(|&i, &j| h[i].abs().total_cmp(&h[j].abs())).unwrap()
}
fn regress(q: &[Row], b: &[f64], w: &[f64], m: usize) -> Option<Vec<f64>> {
    let a = Mat::from_fn(q.len(), m, |i, j| w[i] * q[i][j]);
    let t = w.iter().zip(b).map(|(x, y)| x * y).collect::<Vec<_>>();
    let f = lstsq_gelsy(&a, &t, Some(1e-13)).ok()?;
    (f.rank == m).then_some(f.x)
}
fn recover(d: usize, list: &[Direction], seed: Option<Poly>, rng: &mut Generator) -> Option<(Poly, f64)> {
    let n = list.len();
    let cut = 2 * n / 5;
    let mut errors = vec![0.; n];
    // A small residual on a fraction of the windows is enough to start;
    // unobserved turns make ordinary least squares unreliable here.
    let mut best = f64::INFINITY;
    let mut root = None;
    let mut test = |h: Poly| {
        for (v, u) in errors.iter_mut().zip(list) {
            *v = value(&h, &u.p).abs()
        }
        let z = *errors.select_nth_unstable_by(cut, f64::total_cmp).1;
        if z < best {
            best = z;
            root = Some(h)
        }
    };
    if let Some(q) = seed {
        test(q)
    } else {
        for _ in 0..104 {
            let mut m = from_fn::<_, D, _>(|i| if i < d { list[rng.integers(0, n as i64) as usize].p } else { [0.; L] });
            if let Some(h) = super::null(&mut m[..d]) {
                let size = value(&h, &h).sqrt();
                test(h.map(|v| v / size))
            }
        }
    }
    let mut h = root?;
    let mut weight = vec![0.; n];
    let mut matrix = vec![[0.; COLUMNS]; n];
    let mut rhs = vec![0.; n];
    for _ in 0..4 {
        let k = maximal(&h);
        for (i, q) in list.iter().enumerate() {
            weight[i] = 1. / value(&q.p, &h).hypot((best * 0.9).max(1e-13));
            for j in 0..d {
                matrix[i][j] = q.p[j + usize::from(j >= k)]
            }
            rhs[i] = -q.p[k]
        }
        let solution = regress(&matrix, &rhs, &weight, d)?;
        h[k] = 1.;
        for j in 0..d {
            h[j + usize::from(j >= k)] = solution[j]
        }
        let mag = 1. / value(&h, &h).sqrt();
        for p in &mut h {
            *p *= mag
        }
        for (v, u) in errors.iter_mut().zip(list) {
            *v = value(&h, &u.p).abs()
        }
        best = *errors.select_nth_unstable_by(cut, f64::total_cmp).1;
    }
    Some((h, best))
}

struct Survey {
    z: Vec<f64>,
    b: Vec<Poly>,
    s: Vec<f64>,
    x: Expr,
}
struct Increment {
    v: Poly,
    t: f64,
}
fn steer(d: usize, c: &[Direction], h: &Poly) -> Option<([f64; 2], Poly)> {
    let k = maximal(h);
    let n = c.len();
    let mut x = vec![[0.; COLUMNS]; n];
    let mut rhs = Vec::with_capacity(n);
    for (r, v) in x.iter_mut().zip(c) {
        for j in 0..d {
            r[j] = v.p[j + usize::from(j >= k)]
        }
        r[d] = value(&v.dx, h);
        r[d + 1] = value(&v.dy, h);
        rhs.push(-value(&v.p, h))
    }
    let mut error = rhs.iter().map(|v| v.abs()).collect::<Vec<_>>();
    let mut w = vec![0.; n];
    let mut solution = None;
    for _ in 0..4 {
        let rad = median(&error).max(2e-13);
        for (target, &e) in w.iter_mut().zip(&error) {
            *target = e.hypot(rad * 0.7).recip()
        }
        let dp = regress(&x, &rhs, &w, d + 2)?;
        for (i, r) in x.iter().enumerate() {
            error[i] = (rhs[i] - r[..d + 2].iter().zip(&dp).map(|(r, t)| r * t).sum::<f64>()).abs()
        }
        solution = Some(dp)
    }
    let dp = solution?;
    let mut q = *h;
    for j in 0..d {
        q[j + usize::from(j >= k)] += dp[j]
    }
    let k = 1. / value(&q, &q).sqrt();
    Some(([dp[d], dp[d + 1]], q.map(|v| v * k)))
}
impl Survey {
    fn new(x: &[f64], y: &[f64], symbol: Expr) -> Option<Self> {
        if x.len() < 96 {
            return None;
        }
        let n = x.len();
        let mut ids = (0..x.len()).collect::<Vec<_>>();
        ids.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]));
        let c = x[ids[0]].midpoint(x[ids[n - 1]]);
        let h = x[ids[n - 1]] - c;
        if !h.is_normal() {
            return None;
        }
        ids.dedup_by(|a, b| x[*a] == x[*b]);
        if ids.len() < 96 {
            return None;
        }
        let z = ids.iter().map(|&i| (x[i] - c) / h).collect::<Vec<_>>();
        let b = z.iter().copied().map(basis).collect();
        let s = ids.iter().map(|&i| y[i]).collect();
        Some(Self { z, b, s, x: (symbol - Expr::float(c)) / Expr::float(h) })
    }
    // A window that crosses an unobserved fold is an outlier. Retain the
    // smoothest directions, solve for a common denominator and update the
    // inverse sensor, while keeping the observed extrema in its domain.
    fn denominator(&self, d: usize, mut fit: Profile, free: bool, stencils: &[Stencil], rng: &mut Generator) -> Option<(Poly, Profile, f64)> {
        let mut seed = None;
        let mut best = f64::INFINITY;
        let mut output = None;
        let hi = self.s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = self.s.iter().copied().fold(f64::INFINITY, f64::min);
        let mut t = Vec::with_capacity(self.s.len());
        let mut votes = Vec::with_capacity(stencils.len());
        for turn in 0..if free { 10 } else { 1 } {
            t.clear();
            t.extend(self.s.iter().map(|&v| fit.lift(v)));
            votes.clear();
            votes.extend(stencils.iter().filter_map(|s| Direction::new(s, d, &t, &self.b, fit.tan)));
            let limit = (t.len() / 3).min(votes.len());
            if limit < 16 {
                return None;
            }
            if limit < votes.len() {
                votes.select_nth_unstable_by(limit, |a, b| a.price.total_cmp(&b.price));
                votes.truncate(limit)
            }
            if turn == 3 || turn == 7 {
                seed = None
            }
            let Some((q, loss)) = recover(d, &votes, seed, rng) else { break };
            if loss < best {
                best = loss;
                output = Some((q, fit, loss))
            }
            if !free || loss < 1e-11 || turn == 0 && loss > 0.015 {
                break;
            }
            let Some(([da, db], h)) = steer(d, &votes, &q) else { break };
            if da.abs() + db.abs() < 1e-12 * fit.b {
                break;
            }
            if fit.tan {
                if db.abs() + da.abs() > fit.b {
                    break;
                }
                fit.a += da;
                fit.b += db;
            } else {
                let a = fit.a + da;
                let b = fit.b + db;
                let x = (a - b).min(lo - fit.b * 1e-15);
                let y = (a + b).max(hi + fit.b * 1e-15);
                fit.a = x.midpoint(y);
                fit.b = y - fit.a
            }
            seed = Some(h)
        }
        output
    }
    // Fix the additive gauge by deleting the term at the largest pivot
    // of Q. A short pair supplies a signed phase increment for a tangent
    // and an unsigned one for a reflected measurement. Test all relative
    // orientations in a minimal set; a global reflection is immaterial.
    fn numerator(&self, d: usize, h: Poly, profile: Profile, rng: &mut Generator) -> Option<(Poly, Poly)> {
        let k = maximal(&h);
        let sel = from_fn::<_, D, _>(|j| j + usize::from(j >= k));
        let n = self.z.len();
        let phi = self.s.iter().map(|&q| profile.lift(q).u).collect::<Vec<_>>();
        let den = self.b.iter().map(|v| value(v, &h)).collect::<Vec<_>>();
        let f = self.b.iter().zip(&den).map(|(p, &t)| from_fn::<_, L, _>(|j| if j < d { p[sel[j]] / t } else { 0. })).collect::<Vec<_>>();
        let mut list = Vec::with_capacity(n - 1);
        for i in 1..n {
            let w = from_fn(|j| f[i][j] - f[i - 1][j]);
            let t = phi[i] - phi[i - 1];
            let t = if profile.tan { wrap(t, PI) } else { t.abs() };
            if t.abs() > 1e-14 && value(&w, &w).is_normal() {
                list.push(Increment { v: w, t })
            }
        }
        if list.len() < 48 {
            return None;
        }
        let mut m = 1.;
        let mut base = None;
        let mut err = [0.; 63];
        for _ in 0..96 {
            let pick = from_fn::<_, D, _>(|_| rng.integers(0, list.len() as i64) as usize);
            let rows = pick.map(|j| list[j].v);
            let rhs = pick.map(|j| list[j].t);
            let count = if profile.tan { 1 } else { 1 << (d - 1) };
            for mask in 0..count {
                let mut sample = rows;
                for j in 0..d {
                    sample[j][d] = if (mask >> j) & 1 == 1 { -rhs[j] } else { rhs[j] };
                }
                let Some(mut q) = super::null(&mut sample[..d]) else { continue };
                let scale = -q[d];
                if !(scale.abs() > 1e-14) {
                    continue;
                }
                q[d] = 0.;
                for x in &mut q[..d] {
                    *x /= scale
                }
                for (i, v) in err.iter_mut().enumerate() {
                    let pair = &list[(2 * i + 1) * list.len() / 126];
                    let r = value(&pair.v, &q);
                    let z = if profile.tan { r } else { r.abs() };
                    *v = (z - pair.t).abs() / (pair.t.abs() + 0.01)
                }
                let score = *err.select_nth_unstable_by(31, f64::total_cmp).1;
                if score < m {
                    m = score;
                    base = Some(q)
                }
            }
            if m < 1e-9 {
                break;
            }
        }
        let mut u = base?;
        if !(m < 0.1) {
            return None;
        }
        let mat = list.iter().map(|r| from_fn(|j| if j < d { r.v[j] } else { 0. })).collect::<Vec<Row>>();
        let mut goal = Vec::with_capacity(list.len());
        let mut residual = Vec::with_capacity(list.len());
        for _ in 0..3 {
            goal.clear();
            residual.clear();
            for row in &list {
                let p = value(&row.v, &u);
                let target = if profile.tan { row.t } else { row.t.copysign(p) };
                goal.push(target);
                residual.push((target - p).abs())
            }
            let floor = median(&residual).max(1e-9);
            for t in &mut residual {
                *t = t.hypot(floor).recip()
            }
            let h = regress(&mat, &goal, &residual, d)?;
            u[..d].copy_from_slice(&h)
        }
        // Fix the remaining global shift, then relabel every measurement
        // against the complete recovered phase, not its neighbours.
        let raw = f.iter().map(|r| value(r, &u));
        let phase = if profile.tan {
            let (mut x, mut y) = (0., 0.);
            for (&v, w) in phi.iter().zip(raw) {
                let (s, c) = (2. * (v - w)).sin_cos();
                x += s;
                y += c
            }
            0.5 * x.atan2(y)
        } else {
            let (mut cc, mut ss, mut cs, mut u0, mut u1) = (0., 0., 0., 0., 0.);
            for (t, &v) in raw.zip(&self.s) {
                let (s, c) = t.sin_cos();
                let y = (v - profile.a) / profile.b;
                cc += c * c;
                ss += s * s;
                cs += s * c;
                u0 += y * c;
                u1 += y * s;
            }
            (cs * u0 - cc * u1).atan2(ss * u0 - cs * u1)
        };
        let mut p = h.map(|v| v * phase);
        for i in 0..d {
            p[sel[i]] += u[i]
        }
        let mut den = h;
        let mut rows = vec![[0.; COLUMNS]; n];
        let mut target = vec![0.; n];
        let mut errors = vec![0.; n];
        let mut weights = vec![0.; n];
        for pass in 0..6 {
            for i in 0..n {
                let v = &self.b[i];
                let q = value(v, &den);
                let z = value(v, &p) / q;
                let step = wrap(phi[i] - z, profile.period());
                let reverse = wrap(-phi[i] - z, TAU);
                let diff = if profile.tan || step.abs() <= reverse.abs() { step } else { reverse };
                let theta = z + diff;
                errors[i] = diff.abs();
                target[i] = theta * v[k];
                weights[i] = 1. / q.abs().max(0.01);
                rows[i][..=d].copy_from_slice(&v[..=d]);
                for j in 0..d {
                    rows[i][d + 1 + j] = -v[sel[j]] * theta
                }
            }
            let floor = median(&errors).max(1e-10);
            if floor > 0.3 {
                return None;
            }
            for i in 0..n {
                weights[i] *= if pass < 3 { 1. / errors[i].hypot(floor) } else { (1e-3 / errors[i]).min(1.) }
            }
            let u = regress(&rows, &target, &weights, 2 * d + 1)?;
            p[..=d].copy_from_slice(&u[..=d]);
            den[k] = 1.;
            for j in 0..d {
                den[sel[j]] = u[d + 1 + j]
            }
        }
        Some((p, den))
    }
}

impl Survey {
    fn fit(&self, d: usize, mut p: Poly, mut q: Poly, mut f: Profile, free: bool) -> Option<Expr> {
        let k = maximal(&q);
        let n = self.b.len();
        let mut mat = vec![[0.; COLUMNS]; n];
        let mut rhs = vec![0.; n];
        let mut weight = vec![0.; n];
        let mut loss = f64::INFINITY;
        let mut best = None;
        for pass in 0..10 {
            let mut cost = 0.;
            for i in 0..n {
                let v = &self.b[i];
                let den = value(&q, v);
                let t = value(&p, v) / den;
                let (z, dz) = if f.tan {
                    let t = t.tan();
                    (t, 1. + t * t)
                } else {
                    let (s, c) = t.sin_cos();
                    (c, -s)
                };
                let y = self.s[i];
                let residual = (y - f.a) / f.b - z;
                rhs[i] = residual;
                let delta = residual / (1. + z.abs());
                cost += delta * delta;
                let jac = dz / den;
                for j in 0..=d {
                    mat[i][j] = v[j] * jac
                }
                for j in 0..d {
                    mat[i][d + 1 + j] = -t * v[j + usize::from(j >= k)] * jac
                }
                mat[i][2 * d + 1] = 1.;
                mat[i][2 * d + 2] = z;
                // Near a pole even a small denominator error can change
                // the winding. Release high-leverage rows gradually.
                let penalty = match pass {
                    0..3 => 1.,
                    3..6 => 0.01,
                    _ => 0.0001,
                };
                weight[i] = 1. / (1. + z.abs()) / (1. + jac.abs() * (1. + t.abs()) * penalty);
            }
            cost /= n as f64;
            if cost < loss {
                best = Some((p, q, f));
                loss = cost
            }
            if loss < 1e-28 || !(cost < 0.01) {
                break;
            }
            let Some(step) = regress(&mat, &rhs, &weight, 2 * d + 1 + 2 * usize::from(free)) else { break };
            for j in 0..=d {
                p[j] += step[j]
            }
            for j in 0..d {
                q[j + usize::from(j >= k)] += step[d + 1 + j]
            }
            if free {
                f.a += f.b * step[2 * d + 1];
                f.b += f.b * step[2 * d + 2];
            }
        }
        let (p, q, f) = best?;
        if !(loss < 1e-17) {
            return None;
        }
        // Short arcs can fit beautifully and still predict an entirely
        // different continuation. Demand evidence around the period.
        let mut bins = 0u32;
        for z in &self.b {
            let t = value(&p, z) / value(&q, z);
            let cell = (16. * (t / f.period()).rem_euclid(1.)) as u32;
            bins |= 1 << cell;
        }
        if bins.count_ones() < 12 {
            return None;
        }
        let v = poly(p, self.x.clone()) / poly(q, self.x.clone());
        Some(f.emit(v))
    }
    fn solve(&self, x: &Mat, y: &[f64]) -> Option<Expr> {
        let n = self.s.len();
        let c = median(&self.s);
        let s = median(&self.s.iter().map(|t| (t - c).abs()).collect::<Vec<_>>());
        let hi = self.s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = self.s.iter().copied().fold(f64::INFINITY, f64::min);
        let mut charts = Vec::with_capacity(4);
        if hi <= 1. + 1e-14 && lo >= -1. - 1e-14 {
            charts.push((Profile { a: 0., b: 1., tan: false }, false))
        }
        charts.push((Profile { a: 0., b: 1., tan: true }, false));
        let offset = lo.midpoint(hi);
        let r = (hi - offset) * (1. + 8. / (n * n) as f64);
        if r.is_normal() {
            charts.push((Profile { a: offset, b: r, tan: false }, true))
        }
        if s.is_normal() {
            charts.push((initial_tangent(self, Profile { a: c, b: s, tan: true }), true))
        }
        let cols = Columns::new(x);
        let mut rng = Generator::new(36617);
        let mut prev = 1e-18;
        let mut result = None;
        for d in 1..=D {
            let stencil = Stencil::new(&self.z, d);
            for &(f, free) in &charts {
                let Some((q, profile, price)) = self.denominator(d, f, free, &stencil, &mut rng) else { continue };
                if !(price < 2e-5) {
                    continue;
                }
                let Some((p, q)) = self.numerator(d, q, profile, &mut rng) else { continue };
                let Some(e) = self.fit(d, p, q, profile, free) else { continue };
                let Some(values) = predict(&e, &cols) else { continue };
                let Some(t) = fvu(&values, y) else { continue };
                if t < prev && values.iter().zip(y).all(|(&v, &target)| (v - target).abs() <= 1e-6 * (s + target.abs())) {
                    prev = t;
                    result = Some(e);
                    if t < 1e-22 {
                        return result;
                    }
                }
            }
        }
        result
    }
}

// A usable coordinate keeps nearby observations in related rank bands,
// even if more distant samples are separated by an unknown turn count.
fn continuity(u: &[f64], r: &[f64]) -> Option<f64> {
    let mut sel = (0..u.len()).collect::<Vec<_>>();
    sel.sort_unstable_by(|&i, &j| u[i].total_cmp(&u[j]));
    let mut pairs = Vec::with_capacity(u.len() - 1);
    let mut turns = 0;
    let mut prev = 0.;
    let mut rough = 0.;
    for p in sel.windows(2) {
        let i = p[0];
        let j = p[1];
        let d = r[i] - r[j];
        let h = u[j] - u[i];
        if h > 0. {
            pairs.push((h, d.abs()));
            rough += d.abs().min(0.2);
            turns += usize::from(prev * d < 0.);
            prev = d;
        }
    }
    if pairs.len() < 72 || turns < 2 {
        return None;
    }
    let k = (pairs.len() / 14).max(10);
    pairs.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
    let s = pairs[..k].iter().map(|q| q.1).sum::<f64>() / k as f64;
    if s >= 0.22 {
        return None;
    }
    Some(s + 0.5 * rough / pairs.len() as f64)
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    const PROBE: usize = 128;
    if y.len() < PROBE {
        return None;
    }
    let mut order = (0..x.rows()).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
    let mut ranks = vec![0.; y.len()];
    let mut start = 0;
    for group in order.chunk_by(|&i, &j| y[i] == y[j]) {
        let value = (start as f64 + 0.5 * group.len() as f64) / y.len() as f64;
        for &j in group {
            ranks[j] = value
        }
        start += group.len()
    }
    let mut best = None;
    let mut cost = 1.;
    for j in 0..x.cols() {
        if let Some(v) = continuity(&x.col(j), &ranks)
            && v < cost
        {
            cost = v;
            best = Some(j)
        }
    }
    if let Some(j) = best
        && let Some(survey) = Survey::new(&x.col(j), y, Expr::sym(j))
        && let Some(e) = survey.solve(x, y)
    {
        return Some(e);
    }
    let ids = from_fn::<_, PROBE, _>(|i| i * y.len() / PROBE);
    let levels = ids.map(|j| ranks[j]);
    let mut words = super::super::Words::<PROBE>::new(&x.select_rows(&ids));
    words.grow();
    let b = &words.book;
    let mut active = Vec::new();
    for i in x.cols() + 1..b.len() {
        let Some(q) = continuity(&b.v[i], &levels) else { continue };
        if q < 0.2 {
            active.push((q, i));
        }
    }
    active.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let cols = Columns::new(x);
    let mut tried = 0;
    let mut seen = rustc_hash::FxHashSet::default();
    for &(_, i) in active.iter().take(12) {
        // The search over P/Q is unchanged by an affine reparameterization of
        // its argument. Only spend a full continuation on distinct traces.
        let v = &b.v[i];
        let a = v.iter().copied().fold(f64::INFINITY, f64::min);
        let h = v.iter().copied().fold(f64::NEG_INFINITY, f64::max) - a;
        if !h.is_normal() {
            continue;
        }
        let key = from_fn::<_, 6, _>(|j| (((v[PROBE * j / 6] - a) / h - 0.5).abs() * 1e6).round() as u32);
        if !seen.insert(key) {
            continue;
        }
        let e = b.expr(i);
        let Some(v) = predict(&e, &cols) else { continue };
        let Some(metric) = continuity(&v, &ranks) else { continue };
        if metric > 0.18 || metric > 0.015 + cost * 2. {
            continue;
        }
        let Some(survey) = Survey::new(&v, y, e) else { continue };
        if let Some(e) = survey.solve(x, y) {
            return Some(e);
        }
        tried += 1;
        if tried == 3 {
            break;
        }
    }
    None
}
// A tangent's extrema do not bound its scale. Use the most nearly
// uniform angular velocities first, then raise the local order as the
// profile improves. This initializer needs no polynomial clock.
fn initial_tangent(q: &Survey, mut fit: Profile) -> Profile {
    let n = q.s.len();
    let mut grades = Vec::new();
    for h in [3usize, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10] {
        let t = q.s.iter().map(|&s| fit.lift(s)).collect::<Vec<_>>();
        grades.clear();
        for stride in [1, 2, 4, 8, 16] {
            if (h - 1) * stride >= n {
                break;
            }
            for i in (0..n - (h - 1) * stride).step_by((stride / 2).max(1)) {
                let mut phi = [0.; 10];
                let center = t[i + (h / 2) * stride];
                let (mut low, mut high, mut slope, mut energy) = (f64::INFINITY, f64::NEG_INFINITY, 0., 0.);
                for j in 0..h {
                    let k = i + j * stride;
                    phi[j] = wrap(t[k].u - center.u, PI);
                    low = low.min(phi[j]);
                    high = high.max(phi[j]);
                    if j > 0 {
                        let a = (phi[j] - phi[j - 1]) / (q.z[k] - q.z[k - stride]);
                        slope += a;
                        energy += a * a;
                    }
                }
                let swing = high - low;
                if !(swing > 0.001 && swing < 1.8) {
                    continue;
                }
                let h1 = (h - 1) as f64;
                let mean = slope / h1;
                let price = (0.02 + (energy / h1 - mean * mean).max(0.).sqrt() / mean.abs()) / (swing / 0.55).min(1.);
                if !(price < 0.7) {
                    continue;
                }
                let w = weights::<10>(&q.z, i, stride, h);
                let (mut r, mut a, mut b) = (0., 0., 0.);
                for j in 0..h {
                    let u = t[i + j * stride];
                    r += w[j] * phi[j];
                    a += w[j] * (u.da - center.da);
                    b += w[j] * (u.db - center.db);
                }
                let m = a.hypot(b);
                if m.is_normal() {
                    grades.push((price, [a / m, b / m, -r / m]))
                }
            }
        }
        if grades.len() < 10 {
            break;
        }
        if grades.len() > 160 {
            grades.select_nth_unstable_by(160, |a, b| a.0.total_cmp(&b.0));
            grades.truncate(160)
        }
        let mut delta = [0., 0.];
        let mut res = vec![0.; grades.len()];
        for _ in 0..5 {
            for (h, (_, v)) in res.iter_mut().zip(&grades) {
                *h = (v[2] - delta[0] * v[0] - delta[1] * v[1]).abs()
            }
            let floor = (median(&res) * 0.7).max(2e-13);
            let (mut aa, mut ab, mut bb, mut ar, mut br) = (0., 0., 0., 0., 0.);
            for (&t, (_, v)) in res.iter().zip(&grades) {
                let w = 1. / (t * t + floor * floor);
                aa += v[0] * v[0] * w;
                ab += v[0] * v[1] * w;
                bb += v[1] * v[1] * w;
                ar += v[0] * v[2] * w;
                br += v[1] * v[2] * w
            }
            let det = aa * bb - ab * ab;
            if !(det > 1e-12 * aa * bb) {
                break;
            }
            delta = [(ar * bb - br * ab) / det, (br * aa - ar * ab) / det];
        }
        if delta[0].hypot(delta[1]) < 0.5 * fit.b {
            fit.a += delta[0];
            fit.b += delta[1];
        }
    }
    fit
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn different_arcs_recover_the_same_hidden_pole() {
        let mut rng = Generator::new(63938211);
        let mut samples = rng.uniform_vec(-1.1, 1.3, 512 * 4);
        for i in 1..19 {
            samples.copy_within(0..4, i * 4)
        }
        let x = Mat::from_vec(512, 4, samples);
        let test = Mat::from_vec(121, 4, rng.uniform_vec(-1.35, 1.55, 121 * 4));
        let sensor = |r: &[f64]| {
            let t = r[2] + r[3];
            let phase = (5. - 13. * t + 7.13 * t * t) / (0.1 + 0.63 * t + 0.24 * t * t * t);
            0.38 - 1.42 * phase.sin()
        };
        let mut y = x.row_iter().map(sensor).collect::<Vec<_>>();
        let e = propose(&x, &y).unwrap();
        let truth = test.row_iter().map(sensor).collect::<Vec<_>>();
        let prediction = predict(&e, &Columns::new(&test)).unwrap();
        assert!(fvu(&prediction, &truth).unwrap() < 1e-12);
        *y.last_mut().unwrap() += 0.213;
        assert!(propose(&x, &y).is_none());
    }
}
