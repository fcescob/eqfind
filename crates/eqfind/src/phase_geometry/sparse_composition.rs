use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, max_abs, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

fn coefficient(v: f64) -> Expr {
    if let Some(q) = limit_denominator(v, 4096)
        && (q.to_f64() - v).abs() <= 2e-12 * v.abs()
    {
        return Expr::num(Num::Rat(q));
    }
    Expr::float(v)
}

fn check(x: &Mat, y: &[f64], law: Expr) -> Option<Expr> {
    let p = predict(&law, &Columns::new(x))?;
    if fvu(&p, y)? > 1e-21 {
        return None;
    }
    let floor = 1e-12 * median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    p.iter().zip(y).all(|(p, t)| (p - t).abs() <= floor + 1e-10 * t.abs()).then_some(law)
}

fn folded_direction(x: &Mat, y: &[f64], center: f64) -> Option<Expr> {
    let mut rows: Vec<_> = (0..y.len()).collect();
    let k = (y.len() / 16).clamp(10, 32);
    rows.select_nth_unstable_by(k, |&i, &j| (y[j] - center).abs().total_cmp(&(y[i] - center).abs()));
    let mut best = 0.8 * (k * k) as f64;
    let mut hit = None;
    let mut phase = Vec::with_capacity(4);
    for mask in 1usize..(1 << x.cols()) {
        if mask.count_ones() > 4 {
            continue;
        }
        let mut signs = mask;
        while signs > mask / 2 {
            phase.clear();
            phase.extend((0..x.cols()).filter(|j| mask & (1 << j) != 0).map(|j| (j, if signs & (1 << j) != 0 { 1 } else { -1 })));
            let (mut s, mut c) = (0., 0.);
            for &i in &rows[..k] {
                let a = phase.iter().map(|&(j, sign)| x[(i, j)] * sign as f64).sum::<f64>();
                let (u, v) = (2. * a).sin_cos();
                s += u;
                c += v;
            }
            let score = s * s + c * c;
            if score > best {
                best = score;
                hit = Some((mask, signs));
            }
            signs = (signs - 1) & mask;
        }
    }
    let (mask, signs) = hit?;
    Some(Expr::sum((0..x.cols()).filter(|j| mask & (1 << j) != 0).map(|j| if signs & (1 << j) != 0 { Expr::sym(j) } else { -Expr::sym(j) })))
}

fn tangent(x: &Mat, y: &[f64], center: f64) -> Option<Expr> {
    let phase = folded_direction(x, y, center)?;
    let t = predict(&phase, &Columns::new(x))?;
    let m = x.cols() + 1;
    let mut a = Mat::zeros(y.len(), 2 * m + 1);
    let mut rhs = Vec::with_capacity(y.len());
    for (i, &v) in t.iter().enumerate() {
        let (s, c) = v.sin_cos();
        let row = a.row_mut(i);
        for (j, &u) in x.row(i).iter().chain([&1.]).enumerate() {
            row[j] = c * u;
            row[m + j] = s * u;
        }
        row[2 * m] = y[i] * s;
        rhs.push(y[i] * c);
    }
    let beta = lstsq_gelsy(&a, &rhs, Some(1e-12)).ok()?.x;
    let h = beta[2 * m];
    let floor = 1e-12 * max_abs(&beta[..2 * m]);
    let affine = |s, c| {
        Expr::sum((0..m).filter_map(|j| {
            let v: f64 = (s * beta[j] + c * beta[m + j]) / (1. + h * h);
            (v.abs() > floor).then(|| coefficient(v) * if j == x.cols() { Expr::one() } else { Expr::sym(j) })
        }))
    };
    let angle = if h.abs() < 1e-13 { phase } else { phase + coefficient(h.atan()) };
    check(x, y, affine(1., -h) + affine(h, 1.) * angle.tan())
}

const WIDTH: usize = 9;
type Powers = [u8; WIDTH];

fn axes(x: &Mat, y: &[f64], scale: f64) -> Option<(usize, usize)> {
    let mut response: Vec<_> = y.iter().map(|t| (t.abs() / scale).ln().clamp(-12., 12.)).collect();
    let offset = mean(&response);
    for v in &mut response {
        *v -= offset;
    }
    let energy = norm(&response);
    let mut scores = Vec::with_capacity(x.cols());
    for j in 0..x.cols() {
        let mut u = x.col(j);
        let peak = max_abs(&u);
        for v in &mut u {
            *v = (v.abs() / peak).ln().max(-6.);
        }
        let offset = mean(&u);
        for v in &mut u {
            *v -= offset;
        }
        let n = norm(&u);
        if n > 0. {
            let signal = dot(&u, &response) / n;
            scores.push((signal, signal / n, j));
        }
    }
    scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let &(signal, slope, main) = scores.first()?;
    if signal < 0.5 * energy || slope < 2. {
        return None;
    }
    let active = scores.iter().skip(1).take(2).fold(0, |mask, &(_, _, j)| mask | (1 << j));
    Some((main, active))
}

struct Bank {
    columns: Mat,
    powers: Vec<Powers>,
    lengths: Vec<f64>,
    split: usize,
    pivot: usize,
}

impl Bank {
    fn new(x: &Mat, y: &[f64], scale: f64) -> Option<Self> {
        let (main, active) = axes(x, y, scale)?;
        let mut others: Vec<_> = (0..x.cols()).filter(|&j| j != main).collect();
        others.sort_unstable_by_key(|&j| active & (1 << j));
        let mut factors = vec![([0u8; WIDTH], 0)];
        let mut begin = 0;
        for degree in 1..=4 {
            let end = factors.len();
            for i in begin..end {
                let (p, start) = factors[i];
                for (k, &j) in others.iter().enumerate().skip(start) {
                    if p[j] == 2 || (degree > 2 && active & (1 << j) == 0) {
                        continue;
                    }
                    let mut q = p;
                    q[j] += 1;
                    factors.push((q, k));
                }
            }
            begin = end;
        }
        let mut powers = Vec::new();
        let mut probes = Vec::new();
        for &(mut p, _) in &factors {
            let probe = others.iter().all(|&j| p[j] == 0 || active & (1 << j) != 0);
            for k in 0..=8 {
                p[main] = k;
                if probe && k >= 2 {
                    probes.push(powers.len());
                }
                powers.push(p);
            }
        }
        let split = powers.len();
        for (mut p, _) in factors {
            if p.iter().sum::<u8>() <= 2 {
                for k in 0..=2 {
                    p[main] = k;
                    powers.push(p);
                }
            }
        }
        let mut columns = Mat::zeros(powers.len(), y.len());
        let weight: Vec<_> = y.iter().map(|t| 1. / (t.abs() + 1e-5 * scale)).collect();
        let mut lengths = Vec::with_capacity(powers.len());
        for (k, p) in powers.iter().enumerate() {
            if p[main] > 0 {
                for i in 0..y.len() {
                    columns[(k, i)] = columns[(k - 1, i)] * x[(i, main)];
                }
            } else {
                columns.row_mut(k).copy_from_slice(&weight);
                for (j, &power) in p.iter().enumerate().take(x.cols()) {
                    for _ in 0..power {
                        for (v, u) in columns.row_mut(k).iter_mut().zip(x.col_iter(j)) {
                            *v *= u;
                        }
                    }
                }
                if k >= split {
                    for (v, t) in columns.row_mut(k).iter_mut().zip(y) {
                        *v *= t;
                    }
                }
            }
        }
        for row in columns.as_mut_slice().chunks_exact_mut(y.len()) {
            let len = norm(row);
            if !len.is_finite() {
                return None;
            }
            if len > 0. {
                for v in row {
                    *v /= len;
                }
            }
            lengths.push(len);
        }
        let mut best = 0.5;
        let mut pivot = None;
        for &j in &probes {
            for i in split..powers.len() {
                let score = dot(columns.row(j), columns.row(i)).abs();
                if score > best {
                    best = score;
                    pivot = Some(i);
                }
            }
        }
        Some(Self { columns, powers, lengths, split, pivot: pivot? })
    }

    fn relation(&self) -> Option<Vec<usize>> {
        let g = &self.columns;
        let mut residual = g.row(self.pivot).to_vec();
        let mut corr = g.matvec(&residual);
        let mut remaining = vec![1.; g.rows()];
        remaining[self.pivot] = 0.;
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let mut support = Vec::new();
        while support.len() < 14 {
            let mut best = 0.;
            let mut index = None;
            for (j, (&a, &r)) in corr.iter().zip(&remaining).enumerate() {
                if r > 1e-10 && a * a > best * r {
                    best = a * a / r;
                    index = Some(j);
                }
            }
            let j = index?;
            support.push(j);
            let mut q = g.row(j).to_vec();
            for t in &basis {
                axpy(-dot(t, &q), t, &mut q);
            }
            let length = norm(&q);
            for u in &mut q {
                *u /= length;
            }
            let w = dot(&residual, &q);
            axpy(-w, &q, &mut residual);
            if norm(&residual) < 1e-10 {
                return Some(support);
            }
            for (k, a) in g.matvec(&q).into_iter().enumerate() {
                remaining[k] -= a * a;
                corr[k] -= a * w;
            }
            basis.push(q);
        }
        None
    }

    fn law(&self) -> Option<Expr> {
        let support = self.relation()?;
        let design = Mat::from_fn(self.columns.cols(), support.len(), |i, j| self.columns[(support[j], i)]);
        let beta = lstsq_gelsy(&design, self.columns.row(self.pivot), Some(1e-12)).ok()?.x;
        let mut common = self.powers[self.pivot];
        for (&k, &v) in support.iter().zip(&beta) {
            if v.abs() > 1e-12 {
                for (p, &q) in common.iter_mut().zip(&self.powers[k]) {
                    *p = (*p).min(q);
                }
            }
        }
        let powers = |i: usize| std::array::from_fn(|j| self.powers[i][j] - common[j]);
        let mut num = Vec::new();
        let mut den = vec![(powers(self.pivot), 1.)];
        for (&k, &v) in support.iter().zip(&beta) {
            if v.abs() <= 1e-12 {
                continue;
            }
            let gain = v * self.lengths[self.pivot] / self.lengths[k];
            if k >= self.split {
                den.push((powers(k), -gain));
            } else {
                num.push((powers(k), gain));
            }
        }
        Some(polynomial(num) / polynomial(den))
    }
}

fn polynomial(mut terms: Vec<(Powers, f64)>) -> Expr {
    'axis: for j in 0..WIDTH {
        let mut shift = None;
        for &(mut p, gain) in &terms {
            if p[j] > 1 {
                continue 'axis;
            }
            p[j] ^= 1;
            let Some(&(_, partner)) = terms.iter().find(|(q, _)| p == *q) else {
                continue 'axis;
            };
            let ratio = if p[j] == 0 { partner / gain } else { gain / partner };
            if (ratio - *shift.get_or_insert(ratio)).abs() > 1e-12 * ratio.abs() {
                continue 'axis;
            }
        }
        if let Some(s) = shift {
            terms.retain_mut(|(p, _)| std::mem::take(&mut p[j]) == 1);
            return (Expr::sym(j) + coefficient(s)) * polynomial(terms);
        }
    }
    Expr::sum(
        terms.into_iter().map(|(p, gain)| {
            coefficient(gain) * Expr::product(p.into_iter().enumerate().filter(|&(_, e)| e != 0).map(|(j, e)| Expr::sym(j).powi(i64::from(e))))
        }),
    )
}

pub(super) struct Slab {
    pub(super) axis: Option<usize>,
    pub(super) trend: [f64; 3],
    pub(super) z: Vec<f64>,
}

impl Slab {
    pub(super) fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        let cy = mean(y);
        let centered: Vec<_> = y.iter().map(|t| t - cy).collect();
        let mut best = 0.4 * norm(&centered);
        let mut axis = None;
        for j in 0..x.cols() {
            let mut u = x.col(j);
            let cx = mean(&u);
            for v in &mut u {
                *v -= cx;
            }
            let score = dot(&centered, &u).abs() / norm(&u);
            if score > best {
                best = score;
                axis = Some(j);
            }
        }
        let mut slope = 0.;
        if let Some(j) = axis {
            let u = x.col(j);
            let range = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max) - v.iter().copied().fold(f64::INFINITY, f64::min);
            let mut step = range(y) / range(&u);
            for _ in 0..32 {
                let mut low = (f64::INFINITY, 0.);
                let mut high = (f64::NEG_INFINITY, 0.);
                for (&v, &t) in u.iter().zip(y) {
                    let r = t - slope * v;
                    if r < low.0 {
                        low = (r, v);
                    }
                    if r > high.0 {
                        high = (r, v);
                    }
                }
                slope += step.copysign(high.1 - low.1);
                step *= 0.5;
            }
        }
        let mut z: Vec<_> = x.row_iter().zip(y).map(|(r, t)| t - slope * axis.map_or(0., |j| r[j])).collect();
        let lo = z.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (offset, gain) = ((hi + lo) / 2., (hi - lo) / 2.);
        if !gain.is_normal() {
            return None;
        }
        for v in &mut z {
            *v = (*v - offset) / gain;
        }
        if z.iter().filter(|v| v.abs() > 0.95).count() * 10 < y.len() || z.iter().filter(|v| v.abs() < 0.5).count() * 6 < y.len() {
            return None;
        }
        Some(Self { axis, trend: [offset, slope, gain], z })
    }
}

struct Section<'a> {
    g: &'a [f64],
    f: &'a [f64],
    u: &'a [f64],
    v: &'a [f64],
}

impl Section<'_> {
    fn features(&self, i: usize) -> [f64; 5] {
        let (a, b) = (self.g[i] * self.u[i], self.g[i] * self.v[i]);
        [1., a, b, a * self.f[i], b * self.f[i]]
    }

    fn seed(&self, z: &[f64], rows: &[usize]) -> Option<[f64; 5]> {
        const ANCHORS: usize = 8;
        let mut short = [(0., 0); 32];
        for (pair, &i) in short.iter_mut().zip(rows) {
            *pair = (self.g[i].powi(2) * (1. + self.f[i].powi(2)) * (self.u[i].powi(2) + self.v[i].powi(2)), i);
        }
        short[..rows.len()].select_nth_unstable_by(ANCHORS, |a, b| a.0.total_cmp(&b.0));
        let observations = &short[..ANCHORS];
        let avg = observations.iter().map(|&(_, i)| z[i]).sum::<f64>() / ANCHORS as f64;
        if observations.iter().map(|&(_, i)| (z[i] - avg).powi(2)).sum::<f64>() > 0.18 * ANCHORS as f64 {
            return None;
        }
        let mut m = Mat::zeros(ANCHORS, 5);
        let mut rhs = [0.; ANCHORS];
        for (k, &(_, i)) in observations.iter().enumerate() {
            m.row_mut(k).copy_from_slice(&self.features(i));
            rhs[k] = z[i].asin();
        }
        let fit = lstsq_gelsy(&m, &rhs, Some(1e-10)).ok()?;
        if fit.rank != 5 || m.row_iter().zip(rhs).any(|(r, t)| (dot(r, &fit.x) - t).abs() > 0.01) {
            return None;
        }
        let mut misses = 0;
        for (i, &t) in z.iter().take(32).enumerate() {
            if (dot(&self.features(i), &fit.x).sin() - t).abs() > 0.15 {
                misses += 1;
                if misses > 10 {
                    return None;
                }
            }
        }
        fit.x.try_into().ok()
    }

    fn refine(&self, x: &Mat, y: &[f64], slab: &Slab, mut theta: [f64; 5]) -> Option<([f64; 3], [f64; 5])> {
        let mut trend = slab.trend;
        let mut jac = Mat::zeros(y.len(), 8);
        let mut rhs = vec![0.; y.len()];
        let weight: Vec<_> = (0..y.len()).map(|i| 1. / norm(&self.features(i))).collect();
        for _ in 0..6 {
            for i in 0..y.len() {
                let p = self.features(i);
                let (s, c) = dot(&p, &theta).sin_cos();
                let t = slab.axis.map_or(0., |j| x[(i, j)]);
                let w = weight[i];
                rhs[i] = w * (y[i] - trend[0] - trend[1] * t - trend[2] * s);
                let row = jac.row_mut(i);
                row[..3].copy_from_slice(&[w, w * t, w * s]);
                for (u, a) in row[3..].iter_mut().zip(p) {
                    *u = w * trend[2] * c * a;
                }
            }
            let delta = lstsq_gelsy(&jac, &rhs, Some(1e-13)).ok()?.x;
            axpy(1., &delta[..3], &mut trend);
            axpy(1., &delta[3..], &mut theta);
            if max_abs(&delta) < 1e-14 {
                break;
            }
        }
        Some((trend, theta))
    }
}

fn product_phase(x: &Mat, y: &[f64]) -> Option<Expr> {
    use eqfind_core::expr::Fun;
    let slab = Slab::new(x, y)?;
    let mut axes = x.columns();
    axes.push(vec![1.; y.len()]);
    let symbol = |j| if j == x.cols() { Expr::one() } else { Expr::sym(j) };
    let mut near: Vec<_> = (0..y.len()).filter(|&i| slab.z[i].abs() < 0.92).collect();
    if near.len() < 9 {
        return None;
    }
    let count = near.len().min(32);
    let mut magnitude = vec![0.; y.len()];
    let mut modulation = vec![0.; y.len()];
    for j in 0..x.cols() {
        if slab.axis == Some(j) {
            continue;
        }
        for fun in [None, Some(Fun::Sin), Some(Fun::Cos), Some(Fun::Tan)] {
            for (f, &v) in modulation.iter_mut().zip(&axes[j]) {
                *f = fun.map_or(v, |f| f.apply(v));
            }
            for g in 0..axes.len() {
                if g == j || slab.axis == Some(g) {
                    continue;
                }
                for &i in &near {
                    magnitude[i] = axes[g][i].powi(2) * (1. + modulation[i].powi(2));
                }
                near.select_nth_unstable_by(count - 1, |&i, &k| magnitude[i].total_cmp(&magnitude[k]));
                let available = |k| k != j && (k != g || g == x.cols()) && slab.axis != Some(k);
                for v in (1..axes.len()).filter(|&k| available(k)) {
                    for u in (0..v).filter(|&k| available(k)) {
                        let section = Section { g: &axes[g], f: &modulation, u: &axes[u], v: &axes[v] };
                        let Some(seed) = section.seed(&slab.z, &near[..count]) else {
                            continue;
                        };
                        let Some(([offset, slope, gain], [h, a, b, c, d])) = section.refine(x, y, &slab, seed) else {
                            continue;
                        };
                        let f = fun.map_or_else(|| symbol(j), |op| symbol(j).apply(op));
                        let (u, v) = (symbol(u), symbol(v));
                        let number = |t: f64| if t.abs() < 1e-13 { Expr::zero() } else { coefficient(t) };
                        let ratio = if a.abs() > c.abs() { b / a } else { d / c };
                        let form = if ratio.is_finite() && (a * d - b * c).abs() < 1e-12 * (a * d).abs() {
                            (u + number(ratio) * v) * (number(a) + number(c) * f)
                        } else {
                            (number(a) + number(c) * &f) * u + (number(b) + number(d) * f) * v
                        };
                        let wave = (number(h) + symbol(g) * form).sin();
                        let trend = slab.axis.map_or_else(Expr::zero, |k| number(slope) * symbol(k));
                        if let Some(law) = check(x, y, number(offset) + trend + number(gain) * wave) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() > WIDTH || y.len() < 48 {
        return None;
    }
    let center = median(y);
    let deviation: Vec<_> = y.iter().map(|t| (t - center).abs()).collect();
    let scale = median(&deviation);
    if scale > 0. && max_abs(&deviation) > 8. * scale {
        if let Some(law) = tangent(x, y, center) {
            return Some(law);
        }
        return check(x, y, Bank::new(x, y, scale)?.law()?);
    }
    product_phase(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize, d: usize, mut seed: u64) -> Mat {
        Mat::from_fn(n, d, |_, _| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / ((1u64 << 53) as f64) * 10. - 5.
        })
    }

    fn transfer(d: usize, f: impl Fn(&[f64]) -> f64) {
        let x = sample(307, d, 6172927);
        let y: Vec<_> = x.row_iter().map(&f).collect();
        let law = propose(&x, &y).unwrap();
        let mut new = sample(73, d, 23);
        new.scale(1.7);
        for j in 0..d {
            new[(j, j)] = 0.;
        }
        let p = predict(&law, &Columns::new(&new)).unwrap();
        for (u, r) in p.iter().zip(new.row_iter()) {
            let t = f(r);
            assert!((u - t).abs() < 1e-10 * (1. + t.abs()), "{law}");
        }
    }

    #[test]
    fn shifted_phase_with_trend_and_changing_sign() {
        transfer(7, |r| 0.63 - 0.3 * r[2] + (-1.3 * r[0] + 0.9) * (r[0] - r[1] + 0.362).tan());
    }

    #[test]
    fn reject_sign_alias_off_the_poles() {
        let x = sample(307, 6, 12);
        let mut y: Vec<_> = x.row_iter().map(|r| r[3] * (r[2] + r[4]).tan()).collect();
        let law = propose(&x, &y).unwrap();
        let p = Columns::new(&x).eval(&law);
        let i = y.iter().position(|v| (0.1..1.).contains(&v.abs())).unwrap();
        y[i] = -y[i];
        assert!(p[i] * y[i] < 0.);
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn cancel_spurious_monomial_before_extrapolation() {
        transfer(7, |r| (1.736 * r[2].powi(5) * r[1] + r[0] * r[3] - 0.8) / (1.236 * r[3] - r[0]));
    }

    #[test]
    fn full_rank_wave_with_nuisance_axes() {
        transfer(6, |r| {
            let f = r[1].cos();
            let phase = (0.27 + 0.21 * f) * r[5] + (0.17 - 0.13 * f) * r[0];
            1.2 - 0.75 * r[3] + 1.7 * (0.13 + r[2] * phase).sin()
        });
    }
}
