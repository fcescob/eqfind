//! Recover a periodic coordinate even when the observation is an unknown
//! nonlinear function of it. Use the rank spectrum to seed the phase.
//! Fit the response independently: it need not be monotone, sinusoidal,
//! or symmetric.
//!
//! Once close to a period, each angular sample is on a particular fold:
//! `acos(cos(Xb)) = sign * (Xb - k TAU)`. On a short arc this is also a
//! smooth function of the measurement. High-order divided differences in
//! measurement space annihilate that function locally and leave *linear*
//! equations for b. Reassign folds after each step. For a full circle,
//! drop reflection and omit the intercept, which the unknown response
//! can absorb. Verify either result in the original measurement units.
use super::super::Words;
use crate::fourier::{Complex, SIDE, pass, reverse};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{lstsq_gelsy, median},
};
use std::f64::consts::TAU;

const SAMPLE: usize = u128::BITS as usize;
const ORDER: usize = 12;
type Row = [f64; 3];

// A pair of frequencies on two separate coordinates may have no marginal
// spectrum at all. Sample both quadratures of each coordinate as signs.
// Products then cost XOR, and correlation with the upper/lower response
// half costs one popcount. The two angle-addition identities give us the
// positive and negative orientation in a single traversal. These bits
// only propose a coarse basin; fitting uses the original f64 coordinates.
#[derive(Clone, Copy)]
struct Signs {
    c: u128,
    s: u128,
}
struct Grating {
    bits: Vec<Signs>,
}
const SPACING: f64 = 0.5;
impl Grating {
    fn new(lane: &Lane, rows: &[usize; SAMPLE], count: usize) -> Self {
        let ticks = rows.map(|i| {
            let v = lane.z[i] * SPACING;
            ((v - v.round()) * 4294967296.).round() as i64 as u32
        });
        let mut angle = [0u32; SAMPLE];
        let mut bits = Vec::with_capacity(count);
        for _ in 0..count {
            let (mut c, mut s) = (0u128, 0u128);
            for (v, &t) in angle.iter_mut().zip(&ticks) {
                *v = v.wrapping_add(t);
                c = (c << 1) | u128::from(v.wrapping_add(1 << 30) >> 31);
                s = (s << 1) | u128::from(*v >> 31);
            }
            bits.push(Signs { c, s });
        }
        Self { bits }
    }
    fn peak(&self, other: &Self, mask: u128, mut cutoff: i32) -> Option<(i32, f64, f64)> {
        let mut best = None;
        for (i, a) in self.bits.iter().enumerate() {
            let c = a.c ^ mask;
            let s = a.s ^ mask;
            for (j, b) in other.bits.iter().enumerate() {
                let cc = (c ^ b.c).count_ones() as i32;
                let ss = (s ^ b.s).count_ones() as i32;
                let sc = (s ^ b.c).count_ones() as i32;
                let cs = (c ^ b.s).count_ones() as i32;
                let plus = (cc - ss).pow(2) + (sc + cs - SAMPLE as i32).pow(2);
                let minus = (cc + ss - SAMPLE as i32).pow(2) + (sc - cs).pow(2);
                let strength = plus.max(minus);
                if strength > cutoff {
                    let rate = |h: usize| (h + 1) as f64 * TAU * SPACING;
                    cutoff = strength;
                    best = Some((strength, rate(i), if plus >= minus { rate(j) } else { -rate(j) }))
                }
            }
        }
        best
    }
}
struct Direction {
    a: usize,
    b: usize,
    u: f64,
    v: f64,
    strength: i32,
}
struct Harmonic {
    axis: usize,
    rate: f64,
    phase: f64,
    score: f64,
}
struct Lane {
    z: Vec<f64>,
    offset: f64,
    unit: f64,
}
impl Lane {
    fn new(mut t: Vec<f64>) -> Option<Self> {
        if t.iter().any(|t| !t.is_finite()) {
            return None;
        }
        let n = t.len();
        let mut a = t.clone();
        let k = n / 40;
        let hi = *a.select_nth_unstable_by(n - k - 1, f64::total_cmp).1;
        let lo = *a[..n - k - 1].select_nth_unstable_by(k, f64::total_cmp).1;
        let mid = n / 2;
        let c = *a[k + 1..n - k - 1].select_nth_unstable_by(mid - k - 1, f64::total_cmp).1;
        let c = if n.is_multiple_of(2) { c.midpoint(a[k + 1..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max)) } else { c };
        let unit = hi - lo;
        if !(unit > 1e-14 * c.abs() && unit.is_normal()) {
            return None;
        }
        for h in &mut t {
            *h = (*h - c) / unit
        }
        Some(Self { z: t, offset: c, unit })
    }
    fn scan(&self, rank: &[f64], axis: usize, out: &mut Vec<Harmonic>) {
        let mut grid = [Complex::default(); SIDE];
        let scale = 0.625 * SIDE as f64;
        for (&u, &v) in self.z.iter().zip(rank) {
            if u.abs() > 2. {
                continue;
            }
            let at = u * scale;
            let j = at.floor();
            let k = j as i64 as usize;
            let t = at - j;
            grid[reverse(k & (SIDE - 1), SIDE)].0 += v * (1. - t);
            grid[reverse(k.wrapping_add(1) & (SIDE - 1), SIDE)].0 += v * t;
        }
        pass(&mut grid, SIDE, 1);
        let mut peaks = [(0f64, 0usize); 3];
        let energy = |j: usize| grid[j].power() * (1. + 6. * (j as f64 / SIDE as f64).powi(2));
        let mut l = energy(2);
        let mut v = energy(3);
        for j in 3..SIDE / 2 - 2 {
            let r = energy(j + 1);
            if v > l && v > r && v > peaks[2].0 && v > 14. {
                let idx = peaks.partition_point(|p| p.0 > v);
                peaks.copy_within(idx..2, idx + 1);
                peaks[idx] = (v, j);
            }
            l = v;
            v = r;
        }
        let factor = scale * TAU / SIDE as f64;
        for (score, i) in peaks {
            if i == 0 {
                continue;
            }
            let (l, r) = (energy(i - 1), energy(i + 1));
            let delta = 0.5 * (l - r) / (l + r - 2. * score);
            let rate = factor * (i as f64 + delta);
            let phase = grid[i].1.atan2(grid[i].0);
            out.push(Harmonic { axis, score, rate, phase })
        }
    }
}
struct Axis {
    e: Expr,
    lane: Lane,
}
impl Axis {
    fn expression(&self, w: f64) -> Expr {
        Expr::float(w / self.lane.unit) * (self.e.clone() - Expr::float(self.lane.offset))
    }
}

struct Coordinate<'a> {
    first: &'a Axis,
    second: Option<&'a Axis>,
}
impl Coordinate<'_> {
    fn linear(&self, p: Row) -> Expr {
        let a = self.first.expression(p[0]);
        let b = if let Some(axis) = self.second { a + axis.expression(p[2]) } else { a };
        b + Expr::float(p[1])
    }
}

struct Probe {
    w: Row,
    res: f64,
    wt: f64,
}
fn solve(mut a: [Row; 3], mut v: Row, cols: usize) -> Option<Row> {
    for j in 0..cols {
        if !(a[j][j] > 1e-22) {
            return None;
        }
        for i in j + 1..cols {
            let k = a[i][j] / a[j][j];
            for t in j + 1..cols {
                a[i][t] -= k * a[j][t]
            }
            v[i] -= k * v[j]
        }
    }
    for j in (0..cols).rev() {
        for i in j + 1..cols {
            v[j] -= a[j][i] * v[i]
        }
        v[j] /= a[j][j];
    }
    Some(v)
}
fn correct(readings: &mut [Probe], errors: &mut [f64], n: usize) -> Option<(Row, f64)> {
    if readings.len() < 12 {
        return None;
    }
    let mut out = None;
    let errors = &mut errors[..readings.len()];
    // Downweight arcs that cross local extrema of the readout.
    for _ in 0..4 {
        let mut a = [[0.; 3]; 3];
        let mut rhs = [0.; 3];
        for row in &*readings {
            for i in 0..n {
                let x = row.w[i] * row.wt;
                rhs[i] += x * row.res;
                for j in 0..n {
                    a[i][j] += x * row.w[j]
                }
            }
        }
        let step = solve(a, rhs, n)?;
        for (e, r) in errors.iter_mut().zip(&*readings) {
            *e = (r.res - (step[0] * r.w[0] + step[1] * r.w[1] + step[2] * r.w[2])).abs()
        }
        let m = median(errors);
        for (e, r) in errors.iter().zip(&mut *readings) {
            r.wt = 1. / (e * e + (m + 1e-13).powi(2))
        }
        out = Some((step, m))
    }
    out
}
struct Sweep<'a> {
    y: &'a [f64],
    x: &'a Mat,
    rank: Vec<f64>,
    cols: Columns,
    scale: f64,
}
impl<'a> Sweep<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let n = y.len();
        if n < SAMPLE {
            return None;
        }
        let mut order = (0..n).collect::<Vec<_>>();
        order.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
        let mut rank = vec![0.; n];
        let normal = (12. / n as f64).sqrt();
        let mut start = 0;
        for ties in order.chunk_by(|&i, &j| y[i] == y[j]) {
            let value = ((start as f64 + 0.5 * ties.len() as f64) / n as f64 - 0.5) * normal;
            for &i in ties {
                rank[i] = value;
            }
            start += ties.len();
        }
        let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        Some(Sweep { x, y, rank, cols: Columns::new(x), scale: scale * 0.01 })
    }

    // These are estimates for the ranks, not the amplitude or centre of
    // the physical response. Only the phase leaves this initializer.
    fn refine(&self, phi: &[Row], mut p: Row, score: f64, width: usize) -> Option<Row> {
        let n = self.y.len();
        let mut offset = 0.;
        let mut gain = 2. * score.sqrt() / n as f64;
        let mut mat = Mat::zeros(n, width + 2);
        let mut r = vec![0.; n];
        for _ in 0..8 {
            for (j, row) in mat.as_mut_slice().chunks_exact_mut(width + 2).enumerate() {
                let [u, _, v] = phi[j];
                if u.abs() > 1.5 || v.abs() > 1.5 {
                    continue;
                }
                let (s, c) = (p[0] * u + p[1] + p[2] * v).sin_cos();
                row[0] = 1.;
                row[1] = c;
                for i in 0..width {
                    row[i + 2] = -gain * s * phi[j][i]
                }
                r[j] = self.rank[j] - offset - gain * c;
            }
            let dp = lstsq_gelsy(&mat, &r, Some(1e-12)).ok()?.x;
            offset += dp[0];
            gain += dp[1];
            for j in 0..width {
                p[j] += dp[2 + j]
            }
            if dp[2..].iter().map(|t| t.abs()).sum::<f64>() < 1e-11 {
                break;
            }
        }
        (p.iter().all(|v| v.is_finite()) && p[0].abs() + p[2].abs() > 1.5 * TAU && gain.abs() > 0.05 / (n as f64).sqrt()).then_some(p)
    }
    // Alternating folds and small reweighted normal systems correct the
    // rate estimates without fitting a parametric sensor response.
    fn lift(&self, theta: &[Row], mut coeff: Row, width: usize, symmetric: bool) -> (Row, f64) {
        let n = self.y.len();
        let mut ids = Vec::with_capacity(n);
        let mut folded = vec![0.; n];
        let mut side = vec![0.; n];
        let mut tray = Vec::with_capacity(n / 2);
        let mut errors = vec![0.; n / 2];
        let mut score = 1.;
        let at = |row: &Row, c: &Row| row[0] * c[0] + row[1] * c[1] + row[2] * c[2];
        for length in [3, 3, 4, 5, 6, 8, 10, 12] {
            ids.clear();
            for (i, row) in theta.iter().enumerate() {
                let t = at(row, &coeff);
                let s = t - TAU * (t / TAU).round();
                side[i] = if symmetric { s.signum() } else { 1. };
                folded[i] = if symmetric { s.abs() } else { s };
                if s.is_finite() && (!symmetric || (0.08..std::f64::consts::PI - 0.08).contains(&folded[i])) {
                    ids.push(i)
                }
            }
            ids.sort_unstable_by(|&i, &j| folded[i].total_cmp(&folded[j]));
            tray.clear();
            for rows in ids.windows(length).step_by(2) {
                let mut w = [1.; ORDER];
                let mid = rows[length / 2];
                let gain = (self.y[rows[length - 1]] - self.y[rows[0]]).abs();
                if !gain.is_normal() {
                    continue;
                }
                // Each pair contributes opposite signed factors to
                // two barycentric weights. Repeated readings make this
                // local inverse ambiguous; discard just that window.
                let mut norm = 0.;
                for (i, &j) in rows.iter().enumerate() {
                    for (k, &a) in rows[..i].iter().enumerate() {
                        let r = gain / (self.y[j] - self.y[a]);
                        w[i] *= r;
                        w[k] *= -r;
                    }
                }
                for &v in &w[..length] {
                    norm += v * v;
                }
                if !norm.is_normal() {
                    continue;
                }
                let s = 1. / norm.sqrt();
                let mut r = 0.;
                let mut x = [0.; 3];
                for (&j, &a) in rows.iter().zip(&w) {
                    let q = s * a;
                    r += q * (folded[j] - folded[mid]);
                    for c in 0..width {
                        x[c] += q * side[j] * theta[j][c]
                    }
                }
                let energy = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                if energy > 1e-8 {
                    tray.push(Probe { w: x, res: r, wt: 1. / energy.max(0.0025) })
                }
            }
            if let Some((step, err)) = correct(&mut tray, &mut errors, width) {
                let change = step.iter().take(width).map(|t| t.abs()).sum::<f64>();
                if change < 1.6 {
                    for j in 0..width {
                        coeff[j] -= step[j]
                    }
                    score = err;
                }
            }
        }
        (coeff, score)
    }

    fn decode(&self, mut phi: Vec<Row>, initial: Row, score: f64, coordinate: Coordinate<'_>) -> Option<Expr> {
        let width = 2 + usize::from(coordinate.second.is_some());
        let refined = self.refine(&phi, initial, score, width)?;

        let folded = || -> Option<Expr> {
            let (p, precision) = self.lift(&phi, refined, width, true);
            if !(precision < 1e-4) {
                return None;
            }
            let z = phi.iter().map(|t| (t[0] * p[0] + p[1] + t[2] * p[2]).cos()).collect::<Vec<_>>();
            let map = super::rank_fit(&z, self.y, self.scale)?;
            let law = map.expr(coordinate.linear(p).cos());
            let pred = predict(&law, &self.cols)?;
            let loss = fvu(&pred, self.y)?;
            (loss < 1e-14 && pred.iter().zip(self.y).all(|(&x, &t)| (x - t).abs() <= 1e-6 * (self.scale + t.abs()))).then_some(law)
        };
        if let Some(e) = folded() {
            return Some(e);
        }
        for row in &mut phi {
            *row = [row[0], row[2], 0.]
        }
        let (a, precision) = self.lift(&phi, [refined[0], refined[2], 0.], width - 1, false);
        if !(precision < 1e-4) {
            return None;
        }
        let arg = coordinate.first.expression(a[0]);
        let other = coordinate.second.map(|axis| axis.expression(a[1]));
        super::super::harmonics::orbit(self.x, self.y, arg, other)
    }
    fn mixture(&self, axes: &[Axis]) -> Option<Expr> {
        let n = self.y.len();
        let selected = std::array::from_fn::<_, SAMPLE, _>(|i| i * n / SAMPLE);
        let mask = selected.iter().fold(0u128, |b, &i| (b << 1) | u128::from(self.rank[i] < 0.));
        // Bound total packed comparisons, not the arity of a candidate.
        let count = (3600 / axes.len().max(1)).clamp(8, 24);
        let bank = axes.iter().map(|a| Grating::new(&a.lane, &selected, count)).collect::<Vec<_>>();
        const KEEP: usize = 96;
        let mut best: Vec<Direction> = Vec::with_capacity(KEEP);
        let mut cutoff = 500;
        for (a, row) in bank.iter().enumerate() {
            for (b, other) in bank[..a].iter().enumerate() {
                let Some((strength, u, v)) = row.peak(other, mask, cutoff) else { continue };
                let at = best.partition_point(|p| p.strength >= strength);
                if at < KEEP {
                    if best.len() == KEEP {
                        best.pop();
                    }
                    best.insert(at, Direction { a, b, u, v, strength });
                    if best.len() == KEEP {
                        cutoff = best[KEEP - 1].strength
                    }
                }
            }
        }
        let mut candidates = Vec::new();
        for d in best {
            let a = &axes[d.a].lane;
            let b = &axes[d.b].lane;
            let mut c = 0.;
            let mut s = 0.;
            for ((&u, &v), &y) in a.z.iter().zip(&b.z).zip(&self.rank) {
                let (t, g) = (d.u * u + d.v * v).sin_cos();
                c += g * y;
                s += t * y;
            }
            let score = c * c + s * s;
            if score > 15. {
                candidates.push((score, d, (-s).atan2(c)))
            }
        }
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (score, g, phase) in candidates.into_iter().take(8) {
            let a = &axes[g.a];
            let b = &axes[g.b];
            let phi = a.lane.z.iter().zip(&b.lane.z).map(|(&u, &v)| [u, 1., v]).collect::<Vec<_>>();
            if let Some(e) = self.decode(phi, [g.u, phase, g.v], score, Coordinate { first: a, second: Some(b) }) {
                return Some(e);
            }
        }
        None
    }
    fn run(&self) -> Option<Expr> {
        let x = self.x;
        let mut words = Words::<SAMPLE>::new(x);
        words.grow();
        let b = &words.book;
        let mut peaks = Vec::new();
        let mut axes = Vec::with_capacity(b.len());
        let mut seen = rustc_hash::FxHashSet::default();
        for i in 1..b.len() {
            let e = b.expr(i);
            let Some(lane) = predict(&e, &self.cols).and_then(Lane::new) else { continue };
            // Equivalent offset, sign and scale generate the same search.
            let signature = [1, 3, 5, 7].map(|j| ((lane.z[self.y.len() * j / 8] - lane.z[0]).abs() * 1e5).round().to_bits());
            if !seen.insert(signature) {
                continue;
            }
            lane.scan(&self.rank, axes.len(), &mut peaks);
            axes.push(Axis { e, lane });
        }
        peaks.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        for h in peaks.iter().take(7) {
            let t = &axes[h.axis];
            let phi = t.lane.z.iter().map(|&v| [v, 1., 0.]).collect::<Vec<_>>();
            if let Some(law) = self.decode(phi, [h.rate, h.phase, 0.], h.score, Coordinate { first: t, second: None }) {
                return Some(law);
            }
        }
        if x.cols() > 1 { self.mixture(&axes) } else { None }
    }
}
pub(crate) fn periodic(x: &Mat, y: &[f64]) -> Option<Expr> {
    Sweep::new(x, y)?.run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn mixed_clocks_transfer_through_unknown_nonlinear_readouts() {
        let mut rng = Generator::new(55092);
        let mut samples = rng.uniform_vec(-1.75, 1.75, 384 * 4);
        for i in 1..28 {
            samples.copy_within(0..4, 4 * i)
        }
        let x = Mat::from_vec(384, 4, samples);
        let test = Mat::from_vec(151, 4, rng.uniform_vec(-2.75, 2.75, 151 * 4));
        for even in [false, true] {
            let read = |r: &[f64]| {
                if even {
                    let t = 8.13 * r[1].sin() - 5.29 * r[3].powi(2) + 0.37;
                    (0.7 * t.cos() + 0.23).exp().asinh()
                } else {
                    let t = 9.39 * r[1] - 4.77 * r[3] + 0.59;
                    t.sin() / (2.3 + (t + 0.61).cos()) + 0.04 * (2. * t).cos()
                }
            };
            let mut y = x.row_iter().map(read).collect::<Vec<_>>();
            let law = periodic(&x, &y).unwrap();
            let pred = predict(&law, &Columns::new(&test)).unwrap();
            let truth = test.row_iter().map(read).collect::<Vec<_>>();
            assert!(fvu(&pred, &truth).unwrap() < 1e-16);
            // Identical coordinates with contradictory observations must veto.
            y[17] += 0.5;
            assert!(periodic(&x, &y).is_none());
        }
    }
}
