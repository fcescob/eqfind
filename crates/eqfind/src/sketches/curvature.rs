//! Learn local phase jets without sampling on a grid. Three-dimensional
//! Fourier votes give a tangent. First follow it on a narrow slab, then
//! continue its curvature over the cloud. The jet chooses orientations; it
//! is not the final expression and its coefficients are never extrapolated.
use super::{Dictionary, Op::*};
use crate::fourier::{Complex, transform};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{axpy, dot, lstsq_gelsy, mean, norm, std},
};
use std::array::from_fn;
use std::f64::consts::TAU;
#[derive(Copy, Clone)]
struct Vote {
    ids: [usize; 3],
    w: [f64; 3],
    score: f64,
}
// Accumulate a trilinearly distributed vote for each observation, then
// rank directions, not axis-wise frequencies. The negative half of the
// real spectrum gives the opposite orientation of the same plane.
fn spectrum<const B: usize>(x: &Mat, y: &[f64], pitch: f64) -> Vec<Vote> {
    let mut hits = vec![];
    let mut mesh = vec![Complex::default(); B * B * B];
    let d = x.cols();
    let mass = dot(y, y) * y.len() as f64;
    let axes: Vec<Vec<_>> = (0..d)
        .map(|j| {
            x.col_iter(j)
                .map(|v| {
                    let a = v * (B as f64 * pitch / TAU);
                    let b = a.floor();
                    let k = b as i32 as usize & (B - 1);
                    let f = a - b;
                    [(k, 1. - f), ((k + 1) % B, f)]
                })
                .collect()
        })
        .collect();
    for i in 0..d {
        for j in 0..i {
            for k in 0..j {
                mesh.fill(Complex::default());
                for (r, &t) in y.iter().enumerate() {
                    for (a, p) in axes[i][r] {
                        for (b, q) in axes[j][r] {
                            for (c, h) in axes[k][r] {
                                mesh[(a * B + b) * B + c].0 += t * p * q * h;
                            }
                        }
                    }
                }
                transform(&mut mesh, B);
                let mut scores = [0f64; 3];
                let mut candidates = [[0.; 3]; 3];
                for (l, z) in mesh[..mesh.len() / 2].iter().enumerate() {
                    let v = z.power() / mass;
                    if v < scores[2].max(0.021) {
                        continue;
                    }
                    let w = [l / (B * B), (l / B) % B, l % B].map(|i| if i >= B / 2 { (i as f64 - B as f64) * pitch } else { i as f64 * pitch });
                    let index = scores.partition_point(|p| *p > v);
                    for m in (index + 1..3).rev() {
                        scores[m] = scores[m - 1];
                        candidates[m] = candidates[m - 1];
                    }
                    scores[index] = v;
                    candidates[index] = w;
                }
                for (score, w) in scores.into_iter().zip(candidates) {
                    if score > 0. {
                        hits.push(Vote { score, w, ids: [i, j, k] });
                    }
                }
            }
        }
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits
}
fn ladder(x: &Mat) -> (Mat, usize) {
    let d = x.cols();
    let n = x.rows();
    let count = (d + 1) * (d + 2) / 2;
    let mut p = Mat::zeros(n, count * (d + 3) / 3);
    for r in 0..n {
        let row = p.row_mut(r);
        row[0] = 1.;
        row[1..=d].copy_from_slice(x.row(r));
        let mut k = d + 1;
        for i in 0..d {
            for j in 0..=i {
                row[k] = x[(r, i)] * x[(r, j)];
                k += 1;
            }
        }
        for i in 0..d {
            for j in 0..=i {
                for h in 0..=j {
                    row[k] = x[(r, i)] * x[(r, j)] * x[(r, h)];
                    k += 1;
                }
            }
        }
    }
    (p, count)
}
fn follow(p: &Mat, y: &[f64], rank: usize, v: Vote) -> Option<Vec<f64>> {
    let n = y.len();
    let mut c = vec![0.; p.cols()];
    for (j, t) in v.ids.into_iter().zip(v.w) {
        c[j + 1] = t;
    }
    let mut first = Complex::default();
    for (i, &t) in y.iter().enumerate() {
        let z = Complex::rotation(-dot(&c, p.row(i)));
        first.0 += t * z.0;
        first.1 += t * z.1;
    }
    c[0] = first.1.atan2(first.0);
    let axis = 1 + v.ids[(0..3).max_by(|&a, &b| v.w[a].abs().total_cmp(&v.w[b].abs()))?];
    // The flattest central section locks the carrier before the cubic fit.
    for stage in 0..3 {
        let k = if stage < 2 { rank } else { p.cols() };
        let mut a = Mat::zeros(n, k);
        let mut b = vec![0.; n];
        let mut last = f64::INFINITY;
        for iter in 0..16 {
            for i in 0..n {
                let w = if stage == 0 { (-p[(i, axis)].powi(2)).exp() } else { 1. };
                let (s, q) = dot(&c[..k], &p.row(i)[..k]).sin_cos();
                b[i] = w * (q - y[i]);
                for (a, &v) in a.row_mut(i).iter_mut().zip(p.row(i)) {
                    *a = s * w * v;
                }
            }
            let e = dot(&b, &b) / n as f64;
            if iter > 3 && e > if stage == 0 { 0.12 } else { 0.24 } {
                return None;
            }
            if e > last * 0.99999 || e < 1e-25 {
                break;
            }
            last = e;
            let step = lstsq_gelsy(&a, &b, Some(1e-10)).ok()?.x;
            axpy(1., &step, &mut c[..k]);
        }
        if last.is_finite()
            && last
                >= match stage {
                    0 => 0.09,
                    1 => 0.10,
                    _ => 0.0015,
                }
        {
            return None;
        }
    }
    Some(p.row_iter().map(|q| dot(q, &c)).collect())
}
const R: usize = 64;
type Trace = [f64; R];
struct Space {
    b: Dictionary<R>,
    q: Vec<Trace>,
    base: Vec<usize>,
    num: Vec<usize>,
    den: Vec<usize>,
}
impl Space {
    fn new(x: &Mat) -> Option<Self> {
        let d = x.cols();
        let mut b = Dictionary::new(x);
        let mut den: Vec<_> = (0..=d).collect();
        let mut base = den.clone();
        let mut num = base.clone();
        for i in 1..=d {
            for j in 1..=i {
                if let Some(h) = b.product(i, j) {
                    base.push(h);
                    num.push(h);
                    for k in 1..=j {
                        if let Some(z) = b.product(h, k) {
                            num.push(z);
                        }
                    }
                }
            }
        }
        for i in 1..=d {
            for op in [Root, Log, Inv] {
                if let Some(h) = b.unary(i, op) {
                    den.push(h);
                    if matches!(op, Log) {
                        base.push(h);
                    } else {
                        num.push(h);
                    }
                }
            }
        }
        let mut q = Vec::<Trace>::new();
        for &i in &base {
            let mut p = b.v[i];
            let sz = norm(&p);
            for _ in 0..2 {
                for u in &q {
                    axpy(-dot(&p, u), u, &mut p);
                }
            }
            let g = norm(&p);
            if !(g > 1e-13 * sz) {
                return None;
            }
            q.push(p.map(|t| t / g));
        }
        Some(Self { b, base, num, den, q })
    }

    // The denominator ratio is continuous. Differentiate its column after
    // removing the polynomial span and its own change of scale.
    fn ratio(&self, z: &Trace, init: f64, p: usize, q: usize, h: usize) -> Option<(f64, f64)> {
        let mut a = [0.; R];
        let mut g = [0.; R];
        let mut w = init;
        let mut best = (0., w);
        for _ in 0..10 {
            for i in 0..R {
                let v = self.b.v[q][i];
                let d = self.b.v[p][i] + w * v;
                let u = self.b.v[h][i] / d;
                a[i] = u;
                g[i] = -u * v / d;
            }
            for t in &self.q {
                axpy(-dot(t, &a), t, &mut a);
                axpy(-dot(t, &g), t, &mut g);
            }
            let aa = dot(&a, &a);
            let t = dot(z, &a);
            let value = t * t / aa;
            if !(value > best.0) {
                break;
            }
            best = (value, w);
            if value > 1. - 1e-14 {
                break;
            }
            axpy(-dot(&g, &a) / aa, &a, &mut g);
            let step = dot(z, &g) * aa / (t * dot(&g, &g));
            if !step.is_finite() {
                break;
            }
            w += step.clamp(-2. * w.abs() - 0.5, 2. * w.abs() + 0.5);
        }
        (best.0 > 0.7).then_some(best)
    }
    fn decompose(&self, phase: Trace, x: &Mat, y: &[f64], level: f64, scale: f64) -> Option<Expr> {
        // Project out all smooth terms before comparing rational directions.
        let mut z = phase;
        for u in &self.q {
            axpy(-dot(&z, u), u, &mut z);
        }
        let size = norm(&z);
        if !size.is_normal() {
            return None;
        }
        for t in &mut z {
            *t /= size;
        }
        let mut choices = vec![];
        for (i, &p) in self.den.iter().enumerate() {
            for &s in &self.den[..=i] {
                for sign in [1., -1., 0.5, -0.5, 2., -2.] {
                    if p == s && sign != 1. {
                        break;
                    }
                    let inv: Trace = from_fn(|r| 1. / (self.b.v[p][r] + sign * self.b.v[s][r]));
                    if inv.iter().any(|t| !t.is_finite()) {
                        continue;
                    }
                    for &h in &self.num {
                        let mut a: Trace = from_fn(|r| inv[r] * self.b.v[h][r]);
                        let value = dot(&z, &a);
                        let norm2 = dot(&a, &a);
                        if !(value * value > 1e-14 * norm2) {
                            continue;
                        }
                        for u in &self.q {
                            axpy(-dot(&a, u), u, &mut a);
                        }
                        let power = value * value / dot(&a, &a);
                        if power > 0.85 && power < 1.001 {
                            choices.push((power, p, s, sign, h));
                        }
                    }
                }
            }
        }
        choices.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut improved = vec![];
        for &(_, p, s, sign, h) in choices.iter().take(64) {
            if let Some((power, w)) = self.ratio(&z, sign, p, s, h) {
                improved.push((power, p, s, w, h));
            }
        }
        improved.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (_, p, s, sign, h) in improved.into_iter().take(10) {
            if let Some(law) = self.refit(x, y, level, scale, phase, [p, s, h], sign) {
                return Some(law);
            }
        }
        None
    }
    fn refit(&self, x: &Mat, y: &[f64], level: f64, scale: f64, phase: Trace, [p, s, h]: [usize; 3], mut ratio: f64) -> Option<Expr> {
        let mut terms = self.base.clone();
        let mut offset = level;
        let mut gain = scale;
        let seed =
            Mat::from_fn(
                R,
                terms.len() + 1,
                |i, j| if j < terms.len() { self.b.v[terms[j]][i] } else { self.b.v[h][i] / (self.b.v[p][i] + ratio * self.b.v[s][i]) },
            );
        let mut c = lstsq_gelsy(&seed, &phase, Some(1e-12)).ok()?.x;
        for pass in 0..2 {
            if pass == 1 {
                let peak = c[1..].iter().map(|t| t.abs()).fold(0., f64::max);
                let ids: Vec<_> = (0..terms.len()).filter(|&j| c[j].abs() > 1e-6 * peak || j == 0).collect();
                terms = ids.iter().map(|&i| terms[i]).collect();
                c = ids.iter().map(|&i| c[i]).chain(c.last().copied()).collect();
            }
            let k = terms.len();
            let mut b = [0.; R];
            let mut a = Mat::zeros(R, k + 4);
            for _ in 0..15 {
                for i in 0..R {
                    let den = self.b.v[p][i] + ratio * self.b.v[s][i];
                    let q = self.b.v[h][i] / den;
                    let row = a.row_mut(i);
                    let (si, co) = (terms.iter().zip(&c).map(|(&v, &k)| self.b.v[v][i] * k).sum::<f64>() + c[k] * q).sin_cos();
                    b[i] = y[i] - offset - gain * co;
                    for (j, &t) in terms.iter().enumerate() {
                        row[j] = -gain * si * self.b.v[t][i];
                    }
                    row[k] = -gain * si * q;
                    row[k + 1] = gain * si * c[k] * q * self.b.v[s][i] / den;
                    row[k + 2] = 1.;
                    row[k + 3] = co;
                }
                if norm(&b) < 1e-13 * scale {
                    break;
                }
                let st = lstsq_gelsy(&a, &b, Some(1e-13)).ok()?.x;
                axpy(1., &st[..=k], &mut c);
                ratio += st[k + 1];
                offset += st[k + 2];
                gain += st[k + 3];
                if ratio.abs() > 1e5 {
                    return None;
                }
            }
        }
        let phi = Expr::sum(terms.iter().zip(&c).map(|(&j, &a)| Expr::float(a) * self.b.expr(j)))
            + Expr::float(*c.last()?) * self.b.expr(h) / (self.b.expr(p) + Expr::float(ratio) * self.b.expr(s));
        let law = Expr::float(offset) + Expr::float(gain) * phi.cos();
        let pred = predict(&law, &Columns::new(x))?;
        (fvu(&pred, y)? < 1e-18).then_some(law)
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    let n = x.rows();
    if !(3..=5).contains(&d) || n < 192 {
        return None;
    }
    let low = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let level = (low + hi) * 0.5;
    let scale = (hi - low) * 0.5;
    let ys: Vec<_> = y.iter().map(|v| (v - level) / scale).collect();
    let energy = dot(&ys, &ys) / n as f64;
    if !(0.40..0.60).contains(&energy) || mean(&ys).abs() > 0.18 {
        return None;
    }
    let mut panel = Mat::zeros(n, d);
    for j in 0..d {
        let col = x.col(j);
        let m = mean(&col);
        let s = std(&col);
        if !s.is_normal() {
            return None;
        }
        for i in 0..n {
            panel[(i, j)] = (col[i] - m) / s;
        }
    }
    let peaks = spectrum::<64>(&panel, &ys, 0.85);
    if peaks.is_empty() {
        return None;
    }
    let (p, rank) = ladder(&panel);
    for v in peaks.into_iter().take(5) {
        let Some(z) = follow(&p, &ys, rank, v) else {
            continue;
        };
        let keep: Vec<_> = (0..n).filter(|&i| ys[i].abs() < 0.94).collect();
        if keep.len() < R {
            return None;
        }
        let u = x.select_rows(&keep);
        let t: Vec<_> = keep.iter().map(|&i| y[i]).collect();
        let b = Space::new(&u)?;
        for (c, g) in [(0., 1.), (level, scale)] {
            if keep.iter().any(|&i| ((y[i] - c) / g).abs() > 1.) {
                continue;
            }
            let angle = from_fn(|j| {
                let i = keep[j];
                let a = ((y[i] - c) / g).acos().copysign(z[i].sin());
                a + TAU * ((z[i] - a) / TAU).round()
            });
            if let Some(e) = b.decompose(angle, &u, &t, c, g)
                && let Some(pred) = predict(&e, &Columns::new(x))
                && fvu(&pred, y).is_some_and(|s| s < 1e-19)
            {
                return Some(e);
            }
        }
    }
    None
}

// A principal inverse only bounds the true phase magnitude. Dividing a
// candidate gain by that bound gives one-sided observations of a hidden
// divisor. The short end of the gain is most likely on the principal
// branch. Pick a crest there, then fit the originally measured link.
struct Aperture<'a> {
    x: &'a Mat,
    y: &'a [f64],
    axis: usize,
    link: usize,
    origin: f64,
    gain: f64,
    atoms: Vec<Expr>,
    z: Vec<f64>,
    field: Mat,
    unit: f64,
}
impl<'a> Aperture<'a> {
    fn new(x: &'a Mat, y: &'a [f64], axis: usize, link: usize, origin: f64, gain: f64, limit: usize) -> Option<Self> {
        let n = (x.rows() / limit).clamp(44, 100);
        let mut rows: Vec<_> = (0..x.rows()).collect();
        rows.select_nth_unstable_by(n, |&a, &b| x[(a, axis)].abs().total_cmp(&x[(b, axis)].abs()));
        rows.truncate(n);
        let value = |i: usize| {
            let v = ((y[i] - origin) / gain).clamp(-1., 1.);
            match link {
                0 => v.acos(),
                1 => (-v).acos(),
                _ => v.asin(),
            }
        };
        let mut z: Vec<_> = rows.iter().map(|&i| (x[(i, axis)] / value(i)).powi(2)).collect();
        let mut r = z.clone();
        r.sort_unstable_by(f64::total_cmp);
        let unit = r[4 * n / 5];
        if !(unit.is_normal() && r[n * 9 / 10] < 1.8 * unit && r[n / 5] < 0.88 * unit && r[n / 2] > 0.23 * unit) {
            return None;
        }
        for t in &mut z {
            *t = (*t / unit).min(1e6);
        }
        let mut atoms = Expr::inputs(x.cols());
        let mut columns: Vec<Vec<_>> = (0..x.cols()).map(|j| rows.iter().map(|&i| x[(i, j)]).collect()).collect();
        for i in 0..x.cols() {
            if x.col_iter(i).all(|t| t != 0.) {
                atoms.push(Expr::sym(i).abs().log());
                columns.push(rows.iter().map(|&r| x[(r, i)].abs().ln()).collect());
            }
        }
        for i in 0..x.cols() {
            for j in 0..i {
                if x.col_iter(i).chain(x.col_iter(j)).all(|v| v != 0.) {
                    atoms.push((Expr::sym(i) / Expr::sym(j)).abs().log());
                    columns.push(rows.iter().map(|&r| (x[(r, i)] / x[(r, j)]).abs().ln()).collect());
                }
            }
        }
        let field = Mat::from_fn(n, columns.len(), |i, j| columns[j][i]);
        Some(Self { x, y, axis, link, origin, gain, atoms, z, field, unit })
    }
    fn restore(&self, axes: [usize; 3], mut c: [f64; 4], mut scale: f64) -> Option<Expr> {
        let n = self.y.len();
        let mut d = Mat::zeros(n, 4);
        let cols = Columns::new(self.x);
        for i in 0..n {
            d[(i, 0)] = 1.;
        }
        for (j, &k) in axes.iter().enumerate() {
            d.set_col(j + 1, &predict(&self.atoms[k], &cols)?);
        }
        for t in &mut c {
            *t *= 0.5;
        }
        scale = (2. * scale * self.unit).sqrt().recip();
        let mut a = Mat::zeros(n, 7);
        let mut b = vec![0.; n];
        let mut best = None;
        for sign in [1., -1.].into_iter().take(if self.link == 2 { 2 } else { 1 }) {
            let mut gain = scale * sign;
            let mut coef = c;
            let mut alpha = self.origin;
            let mut amplitude = self.gain;
            for it in 0..15 {
                let mut h = 0.;
                for i in 0..n {
                    let (s, t) = dot(d.row(i), &coef).sin_cos();
                    let ph = gain * self.x[(i, self.axis)] / s;
                    let (u, v) = ph.sin_cos();
                    let (pred, slope) = match self.link {
                        0 => (v, -u),
                        1 => (-v, u),
                        _ => (u, v),
                    };
                    let weight = 1. / (1. + (ph / if it < 5 { 12. } else { 200. }).powi(if it < 5 { 4 } else { 2 }));
                    b[i] = weight * (self.y[i] - alpha - amplitude * pred);
                    h += b[i] * b[i];
                    let l = weight * amplitude * slope * ph;
                    for j in 0..4 {
                        a[(i, j)] = -l * t * d[(i, j)] / s;
                    }
                    a[(i, 4)] = l / gain;
                    a[(i, 5)] = weight;
                    a[(i, 6)] = pred * weight;
                }
                if h > 0.1 * n as f64 * self.gain.powi(2) || !h.is_finite() {
                    break;
                }
                if h < 1e-14 {
                    let theta = Expr::float(coef[0]) + Expr::sum(axes.iter().enumerate().map(|(j, &k)| Expr::float(coef[1 + j]) * &self.atoms[k]));
                    let q = Expr::float(gain) * Expr::sym(self.axis) / theta.sin();
                    let e = match self.link {
                        0 => q.cos(),
                        1 => -q.cos(),
                        _ => q.sin(),
                    };
                    let e = Expr::float(alpha) + Expr::float(amplitude) * e;
                    if let Some(pred) = predict(&e, &cols)
                        && let Some(err) = fvu(&pred, self.y)
                        && best.as_ref().is_none_or(|(v, _)| err < *v)
                    {
                        best = Some((err, e));
                    }
                }
                let Ok(delta) = lstsq_gelsy(&a, &b, Some(1e-12)) else {
                    break;
                };
                for (j, t) in coef.iter_mut().enumerate() {
                    *t += delta.x[j];
                }
                gain += delta.x[4];
                alpha += delta.x[5];
                amplitude += delta.x[6];
            }
        }
        best.and_then(|(v, e)| (v < 1e-16).then_some(e))
    }
    fn solve(&self) -> Option<Expr> {
        let mut z: Vec<_> = self.z.iter().map(|t| t.min(1.05)).collect();
        let avg = mean(&z);
        for v in &mut z {
            *v -= avg;
        }
        let mut means = vec![];
        let mut scales = vec![];
        let mut grid = self.field.clone();
        for j in 0..grid.cols() {
            let q = self.field.col(j);
            let c = mean(&q);
            let s = std(&q);
            if !s.is_normal() {
                return None;
            }
            means.push(c);
            scales.push(s);
            for (i, &t) in q.iter().enumerate() {
                grid[(i, j)] = (t - c) / s;
            }
        }
        let peaks = spectrum::<16>(&grid, &z, 0.67);
        let n = z.len();
        let mut a = Mat::zeros(n, 7);
        let mut b = vec![0.; n];
        // Keep distinct support triples instead of multiple directions
        // through the same nearly collinear set of coordinates. Triples
        // arrive in descending index order, so combinatorial ranking is dense.
        let mut seen = [false; 364];
        for p in peaks
            .into_iter()
            .filter(|p| {
                let [i, j, k] = p.ids;
                let key = i * (i - 1) * (i - 2) / 6 + j * (j - 1) / 2 + k;
                p.score > 0.087 && !std::mem::replace(&mut seen[key], true)
            })
            .take(80)
        {
            let mut k = [0.; 4];
            let mut avg = Complex::default();
            for (i, &v) in z.iter().enumerate() {
                let t = (0..3).map(|j| p.w[j] * grid[(i, p.ids[j])]).sum::<f64>();
                let (s, c) = t.sin_cos();
                avg.0 -= v * c;
                avg.1 += v * s;
            }
            k[0] = avg.1.atan2(avg.0);
            k[1..].copy_from_slice(&p.w);
            let mut amp = 0.5;
            for iter in 0..20 {
                for (i, v) in b.iter_mut().enumerate() {
                    let t = k[0] + (0..3).map(|j| k[j + 1] * grid[(i, p.ids[j])]).sum::<f64>();
                    let (s, c) = t.sin_cos();
                    let q = 1. - c;
                    *v = self.z[i] - amp * q;
                    a[(i, 4)] = q;
                    a[(i, 0)] = amp * s;
                    for j in 0..3 {
                        a[(i, j + 1)] = amp * s * grid[(i, p.ids[j])];
                    }
                }
                let dev = eqfind_core::linalg::median(&b.iter().map(|t| t.abs()).collect::<Vec<_>>());
                if dev < 1e-8 || iter >= 10 && dev < 0.007 {
                    let mut v = k;
                    for j in 0..3 {
                        v[1 + j] /= scales[p.ids[j]];
                        v[0] -= v[1 + j] * means[p.ids[j]];
                    }
                    if let Some(e) = self.restore(p.ids, v, amp) {
                        return Some(e);
                    }
                    break;
                }
                if iter >= 5 && dev > 0.07 {
                    break;
                }
                for (i, u) in b.iter_mut().enumerate() {
                    let w = 1. / u.hypot(dev.max(1e-12));
                    for t in a.row_mut(i) {
                        *t *= w;
                    }
                    *u *= w;
                }
                let Ok(fit) = lstsq_gelsy(&a, &b, Some(1e-12)) else {
                    break;
                };
                axpy(1., &fit.x[..4], &mut k);
                amp += fit.x[4];
                if amp < 0.05 {
                    break;
                }
            }
        }
        None
    }
}
pub(crate) fn aperture(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=4).contains(&x.cols()) || y.len() < 200 {
        return None;
    }
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let g = (hi - lo) * 0.5;
    let m = lo + g;
    let normalized = y.iter().map(|t| ((t - m) / g).powi(2)).sum::<f64>() / (y.len() as f64);
    if !(0.33..0.69).contains(&normalized) {
        return None;
    }
    let (offset, gain) = if (lo + 1.).abs() + (hi - 1.).abs() < 0.03 { (0., 1.) } else { (m, g) };
    for limit in [6, 4, 9] {
        for j in 0..x.cols() {
            for link in 0..3 {
                if let Some(view) = Aperture::new(x, y, j, link, offset, gain, limit)
                    && let Some(e) = view.solve()
                {
                    return Some(e);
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
    fn lifting_the_shortest_arcs_does_not_assume_unit_sensor_scale() {
        let mut rng = Generator::new(445783);
        let mut draw = |n, lim: f64| {
            let x = Mat::from_vec(n, 3, rng.uniform_vec(0.13, lim, n * 3));
            let y = x
                .row_iter()
                .map(|t| 1.04 + 1.91 * (0.85 * t[0] / (0.71 * t[1] + 0.37 * t[0] + 1.21 * (t[2] / t[1]).ln() + 0.54).sin()).cos())
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, y) = draw(409, 4.27);
        let (m, t) = draw(205, 4.65);
        let law = aperture(&x, &y).unwrap();
        assert!(fvu(&predict(&law, &Columns::new(&m)).unwrap(), &t).unwrap() < 1e-12);
    }
}
