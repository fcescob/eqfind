//! Recover additive nuisance fields and phase corrections in different
//! coordinates. A bounded signal selects a slab with no assumption about
//! how many periods fit in it. A tangent selects a circle rather than an
//! unbounded set of ordinates. Each trial is checked in measurement space.
use super::{Dictionary, Op::*};
use eqfind_core::constants::constant;
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{axpy, dot, lstsq_gelsy, median, norm, ptp},
};
use std::array::from_fn;
use std::f64::consts::PI;
const N: usize = 192;
type Trace = [f64; N];
type Bank = Dictionary<N>;

fn estimate(x: &Mat, y: &[f64]) -> Option<(Vec<f64>, Trace)> {
    let n = y.len();
    let d = x.cols() + 1;
    let mut c = vec![0.; d];
    let mut rhs = vec![0.; n];
    let mut a = Mat::zeros(n, d);
    let mut z = vec![0.; n];
    // Newton steps for successively stronger p norms approach the
    // narrowest affine slab without enumerating its supporting points.
    for k in 1..=11 {
        let p = 1 << k;
        for _ in 0..if k == 1 { 1 } else { 5 } {
            for j in 0..n {
                z[j] = y[j] - c[0] - dot(&c[1..], x.row(j));
            }
            let peak = eqfind_core::linalg::max_abs(&z);
            if !peak.is_normal() {
                return None;
            }
            for j in 0..n {
                let h = (z[j].abs() / peak).powi((p - 2) / 2);
                rhs[j] = z[j] * h;
                a[(j, 0)] = h;
                for (q, v) in a.row_mut(j)[1..].iter_mut().zip(x.row(j)) {
                    *q = h * v;
                }
            }
            let step = lstsq_gelsy(&a, &rhs, Some(1e-10)).ok()?.x;
            axpy(1. / (p - 1) as f64, &step, &mut c);
        }
    }
    let z: Trace = from_fn(|i| y[i] - c[0] - dot(&c[1..], x.row(i)));
    let unit = eqfind_core::linalg::max_abs(&z);
    let moment = dot(&z, &z) / (unit * unit * N as f64);
    (0.36..0.64).contains(&moment).then_some((c, z))
}
struct Atlas {
    book: Bank,
    small: Vec<usize>,
    free: Vec<usize>,
}
impl Atlas {
    fn new(x: &Mat) -> Self {
        let d = x.cols();
        let mut b = Bank::new(x);
        let mut small = vec![];
        for i in 1..=d {
            for j in 1..=d {
                if i != j
                    && let Some(p) = b.append(Div, i, j)
                {
                    small.push(p);
                }
            }
            for j in i..=d {
                if let Some(h) = b.product(i, j) {
                    small.push(h);
                }
            }
            for op in [Inv, Root, Log] {
                if let Some(p) = b.unary(i, op) {
                    small.push(p);
                }
            }
        }
        let mut free = Vec::new();
        for i in 1..=d {
            free.push(i);
        }
        free.extend(&small);
        for i in 1..=d {
            for j in i..=d {
                if let Some(p) = b.product(i, j) {
                    for k in 1..=d {
                        if i != k
                            && j != k
                            && let Some(v) = b.append(Div, p, k)
                        {
                            free.push(v);
                        }
                        if k >= j
                            && let Some(v) = b.product(p, k)
                        {
                            free.push(v);
                        }
                    }
                }
            }
        }
        for &j in &small {
            for f in [Sin, Cos, Exp, Log] {
                b.unary(j, f);
            }
        }
        Self { book: b, small, free }
    }
}
struct Sample<'a> {
    x: &'a Mat,
    y: &'a [f64],
    atlas: &'a Atlas,
}
impl Sample<'_> {
    fn admit(&self, law: Expr) -> Option<Expr> {
        let p = predict(&law, &Columns::new(self.x))?;
        let e = fvu(&p, self.y)?;
        (e < 1e-17).then_some(law)
    }
    fn angle(&self, k: usize) -> Expr {
        self.atlas.book.expr(k)
    }
    fn column(&self, k: usize) -> &Trace {
        &self.atlas.book.v[k]
    }
    fn tangent(&self) -> Option<Expr> {
        let d = self.x.cols();
        let n = d + 2;
        let a: Trace = from_fn(|i| self.y[i].atan());
        // Demodulating a tangent is exact modulo pi. Separate a coherent
        // rotation, then scan its circular residual for a second clock.
        let mut seeds = vec![];
        let mut fits = vec![];
        for i in 0..=d {
            for sign in [1., -1.] {
                if i == 0 && sign < 0. {
                    break;
                }
                let z: Trace = from_fn(|r| a[r] - if i == 0 { 0. } else { sign * self.column(i)[r] });
                let (mut u, mut v) = (0., 0.);
                for t in z {
                    let (s, c) = (2. * t).sin_cos();
                    u += c;
                    v += s;
                }
                seeds.push((u * u + v * v, i, sign, 0.5 * v.atan2(u), z));
            }
        }
        seeds.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, i, sign, center, z) in seeds.into_iter().take(6) {
            let v = z.map(|z| wrap(z - center));
            let unit = dot(&v, &v) * N as f64;
            for &k in self.atlas.free.iter().take(d + self.atlas.small.len()) {
                let t = self.column(k);
                let m = median(t);
                let size = median(&t.map(|x| (x - m).abs()));
                if !(size > 1e-12) {
                    continue;
                }
                let mut bands = [[0.; 48]; 2];
                let step = 0.57 / size;
                for (&q, &x) in v.iter().zip(t) {
                    let (a, b) = (x * step).sin_cos();
                    let (mut s, mut c) = (q * a, q * b);
                    for j in 0..48 {
                        bands[0][j] += s;
                        bands[1][j] += c;
                        (s, c) = (c * a + s * b, c * b - s * a);
                    }
                }
                for j in 1..48 {
                    let power = (bands[0][j].powi(2) + bands[1][j].powi(2)) / unit;
                    if power > 0.047 {
                        fits.push((power, i, sign, center, k, step * (j + 1) as f64));
                    }
                }
            }
        }
        fits.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut system = Mat::zeros(N, n + 3);
        let mut rhs = [0.; N];
        for (_, axis, sign, center, k, rate) in fits.into_iter().take(6) {
            let t = self.column(k);
            let mid = median(t);
            let tick = median(&t.map(|x| (x - mid).abs()));
            for &l in &self.atlas.small {
                let v = self.column(l);
                let origin = median(v);
                let scale = median(&v.map(|u| (u - origin).abs()));
                if !(scale > 0.) {
                    continue;
                }
                let mass: Trace = from_fn(|i| 1. / (1. + ((t[i] - mid) / (2. * tick)).powi(4) + ((v[i] - origin) / (2. * scale)).powi(4)).sqrt());
                let mut p = vec![0.; n + 2];
                p[0] = center;
                if axis > 0 {
                    p[axis] = sign;
                }
                let mut w = rate;
                let mut typical = 1.;
                for iter in 0..13 {
                    for i in 0..N {
                        let r = system.row_mut(i);
                        let (s, c) = (w * t[i]).sin_cos();
                        r[0] = 1.;
                        r[1..=d].copy_from_slice(self.x.row(i));
                        r[d + 1] = v[i];
                        r[n] = c;
                        r[n + 1] = s;
                        r[n + 2] = (c * p[n + 1] - s * p[n]) * t[i];
                        rhs[i] = wrap(a[i] - dot(&p, &r[..n + 2]));
                    }
                    let level = median(&rhs.map(f64::abs));
                    if iter > 0 {
                        typical = level;
                    }
                    if level < 1e-13 {
                        break;
                    }
                    if iter == 3 && level > 0.15 || iter >= 6 && level > 0.02 {
                        break;
                    }
                    for (i, u) in rhs.iter_mut().enumerate() {
                        let h = if iter == 0 { mass[i] } else { mass[i] / u.hypot(level.max(1e-5)) };
                        for t in system.row_mut(i) {
                            *t *= h;
                        }
                        *u *= h;
                    }
                    let Ok(a) = lstsq_gelsy(&system, &rhs, Some(1e-11)) else {
                        break;
                    };
                    w += a.x[n + 2];
                    axpy(1., &a.x[..n + 2], &mut p);
                }
                if typical > 1e-8 {
                    continue;
                }
                let osc = Expr::float(w) * self.angle(k);
                let mut phi = Expr::float(p[0]);
                for (j, &c) in p.iter().enumerate().skip(1) {
                    if c.abs() < 1e-11 {
                        continue;
                    }
                    let term = if j == n {
                        osc.cos()
                    } else if j == n + 1 {
                        osc.sin()
                    } else if j == d + 1 {
                        self.angle(l)
                    } else {
                        self.angle(j)
                    };
                    phi = phi + Expr::float(c) * term;
                }
                if let Some(e) = self.admit(phi.tan()) {
                    return Some(e);
                }
            }
        }
        None
    }
}
fn wrap(t: f64) -> f64 {
    t - PI * (t / PI).round()
}

impl Sample<'_> {
    fn bounded(&self, offset: &[f64], signal: &Trace) -> Option<Expr> {
        let energy = dot(signal, signal) * (N as f64);
        let mut best = vec![];
        for &h in &self.atlas.free {
            let t = self.column(h);
            let low = t.iter().copied().fold(f64::INFINITY, f64::min);
            let high = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if high - low < 0.7 {
                continue;
            }
            let phase = t.map(|a| a.sin_cos());
            for j in 1..=self.x.cols() {
                if h == j {
                    continue;
                }
                let q = self.column(j);
                let step = 2.9 / ptp(q);
                if !step.is_finite() {
                    continue;
                }
                let mut sums = [[0.; 4]; 40];
                for ((&(s, c), &z), &u) in phase.iter().zip(signal).zip(q) {
                    let (a, b) = (u * step).sin_cos();
                    let (mut v, mut w) = (a * z, b * z);
                    for slot in &mut sums {
                        slot[0] += w * c;
                        slot[1] += v * s;
                        slot[2] += w * s;
                        slot[3] += v * c;
                        (v, w) = (v * b + w * a, w * b - v * a);
                    }
                }
                for (i, [cc, ss, cs, sc]) in sums.into_iter().enumerate() {
                    for sign in [1., -1.] {
                        let a = cc - ss * sign;
                        let b = cs + sc * sign;
                        let power = (a * a + b * b) / energy;
                        if power > 0.065 {
                            best.push((power, h, j, step * (i + 1) as f64 * sign, (-b).atan2(a), 2. * a.hypot(b) / N as f64));
                        }
                    }
                }
            }
        }
        best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (_, u, v, w, bias, gain) in best.into_iter().take(6) {
            let mut c = offset.to_vec();
            c.extend([gain, bias, 1., w]);
            let mut support = vec![u, v];
            for _ in 0..3 {
                let Some((e, extra)) = self.coupled(&mut c, &support) else {
                    break;
                };
                if let Some(law) = e {
                    return Some(law);
                }
                let Some(t) = extra else {
                    break;
                };
                support.push(t);
                c.push(0.);
            }
        }
        None
    }
    fn coupled(&self, c: &mut [f64], support: &[usize]) -> Option<(Option<Expr>, Option<usize>)> {
        let d = self.x.cols() + 1;
        let mut a = Mat::zeros(N, c.len());
        let mut r = [0.; N];
        let mut scale = [1.; N];
        for &t in support {
            let v = self.column(t);
            let mid = median(v);
            let cut = median(&v.map(|u| (u - mid).abs())) * 6.;
            if !cut.is_normal() {
                return None;
            }
            for (f, &v) in scale.iter_mut().zip(v) {
                *f *= 1. / (1. + ((v - mid) / cut).powi(4)).sqrt();
            }
        }
        for iter in 0..20 {
            for i in 0..N {
                let row = a.row_mut(i);
                row[0] = 1.;
                row[1..d].copy_from_slice(self.x.row(i));
                let h = c[d + 1] + support.iter().enumerate().map(|(j, &p)| self.column(p)[i] * c[d + 2 + j]).sum::<f64>();
                let (s, co) = h.sin_cos();
                r[i] = self.y[i] - dot(&row[..d], &c[..d]) - c[d] * co;
                row[d] = co;
                row[d + 1] = -s * c[d];
                for (j, &k) in support.iter().enumerate() {
                    row[d + 2 + j] = row[d + 1] * self.column(k)[i];
                }
            }
            let dev = median(&r.map(f64::abs));
            let unit = c[d].abs();
            if !(unit > 0.) || iter == 4 && dev > unit * 0.4 {
                return None;
            }
            if dev < 1e-12 * unit || iter == 19 {
                if dev < 1e-8 * unit {
                    let mut phase = Expr::float(c[d + 1]);
                    for (&k, &t) in support.iter().zip(&c[d + 2..]) {
                        if t.abs() > 1e-10 {
                            phase = phase + if (t - t.round()).abs() < 1e-12 { constant(t.round()) } else { Expr::float(t) } * self.angle(k);
                        }
                    }
                    let law = Expr::sum(c[..d].iter().enumerate().filter_map(|(j, &t)| (t.abs() > 1e-11).then(|| Expr::float(t) * self.angle(j))))
                        + Expr::float(c[d]) * phase.cos();
                    if let Some(e) = self.admit(law) {
                        return Some((Some(e), None));
                    }
                }
                if dev > unit * 0.22 {
                    return None;
                }
                // The closest half keeps a newly discovered weak drive from being
                // outvoted by incorrect branches at high phase leverage.
                let mut q = Vec::<Trace>::new();
                let mask = r.map(|v| if v.abs() <= dev { 1. } else { 0. });
                for j in 0..a.cols() {
                    let mut v = from_fn(|i| a[(i, j)] * mask[i]);
                    for p in &q {
                        axpy(-dot(&v, p), p, &mut v);
                    }
                    let size = norm(&v);
                    if !(size > 1e-11) {
                        return None;
                    }
                    q.push(v.map(|t| t / size));
                }
                for (u, w) in r.iter_mut().zip(mask) {
                    *u *= w;
                }
                for p in &q {
                    axpy(-dot(&r, p), p, &mut r);
                }
                let mut found = None;
                let mut highest = dot(&r, &r) * 0.27;
                for k in 1..self.atlas.book.len() {
                    if support.contains(&k) {
                        continue;
                    }
                    let mut v: Trace = from_fn(|i| a[(i, d + 1)] * mask[i] * self.column(k)[i]);
                    let raw = dot(&v, &v);
                    for p in &q {
                        axpy(-dot(&v, p), p, &mut v);
                    }
                    let len = dot(&v, &v);
                    let score = dot(&v, &r).powi(2) / len;
                    if len > 1e-15 * raw && score > highest {
                        highest = score;
                        found = Some(k);
                    }
                }
                return Some((None, found));
            }
            for (i, v) in r.iter_mut().enumerate() {
                let w = scale[i] / v.hypot(dev.max(1e-6 * unit));
                *v *= w;
                for x in a.row_mut(i) {
                    *x *= w;
                }
            }
            let step = lstsq_gelsy(&a, &r, Some(1e-12)).ok()?.x;
            axpy(1., &step, c);
        }
        None
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=6).contains(&x.cols()) || y.len() < N {
        return None;
    }
    let mid = median(y);
    let mad = median(&y.iter().map(|t| (t - mid).abs()).collect::<Vec<_>>());
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
    if x.cols() <= 4 && (hi - mid).min(mid - lo) > 6. * mad && mad > 0. {
        let atlas = Atlas::new(x);
        let table = Sample { x, y, atlas: &atlas };
        return table.tangent();
    }
    let (trend, z) = estimate(x, y)?;
    let atlas = Atlas::new(x);
    Sample { x, y, atlas: &atlas }.bounded(&trend, &z)
}
