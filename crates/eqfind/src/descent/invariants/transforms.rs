use super::super::screen::log_sum;
use super::super::{Op, Pool};
use super::Chart;
use eqfind_core::linalg::{axpy, lstsq_gelsy, max_abs, median, norm, ptp};
use eqfind_core::{Expr, Mat};

struct Menu<'a> {
    p: Pool,
    y: &'a [f64],
    d: usize,
    charts: Vec<Chart>,
}

fn contrast_term(u: f64, v: f64) -> f64 {
    (u - v) / (u + v).max(1e-300)
}

fn contrast(t: &[f64], r: &[f64]) -> f64 {
    t.iter().zip(r).map(|(a, b)| contrast_term(a.abs(), b.abs())).sum::<f64>() / t.len() as f64
}

const PROBES: usize = 48;

// For v = 2^e (1 + f), concavity gives log2(v) >= e + f. The high
// word stores this lower bound in biased fixed point with 20 fraction
// bits. Drop one more tick from the sum (~6e-7 in log units) to cover
// rounding in log_sum's 48-term mantissa product and exponent sum.
fn log_floor(value: impl Fn(usize) -> f64) -> f64 {
    const UNIT: i64 = 1 << 20;
    let sum: u64 = (0..PROBES).map(|i| value(i).to_bits() >> 32).sum();
    let ticks = sum as i64 - PROBES as i64 * 1023 * UNIT - 1;
    ticks as f64 * (std::f64::consts::LN_2 / (PROBES as f64 * UNIT as f64))
}

impl Menu<'_> {
    fn add(&mut self, values: Vec<f64>, outer: Expr, trend: Expr, scale: Expr, folded: bool, merit: f64) {
        if values.iter().any(|a| !a.is_finite()) || ptp(&values) == 0. || !merit.is_finite() {
            return;
        }
        if self.charts.iter().any(|c| c.folded == folded && c.values == values) {
            return;
        }
        let mut reliable = Vec::new();
        if folded {
            let y = &self.y;
            for bound in [0.03, 0.12, 0.45] {
                reliable.clear();
                reliable.extend((0..y.len()).filter(|&i| values[i].abs() < bound * y[i].sqrt()));
                if reliable.len() >= 80 {
                    break;
                }
            }
            if reliable.len() < 64 {
                return;
            }
            if reliable.len() == y.len() {
                reliable.clear();
            }
        }
        self.charts.push(Chart { values, outer, trend, scale, folded, reliable, merit });
    }

    fn offer(&mut self, r: Vec<f64>, terms: &[(usize, i64)], scale: usize, folded: bool, extra: f64) {
        let progress = if folded {
            self.y
                .iter()
                .zip(&r)
                .map(|(y, v)| {
                    let a = y.sqrt();
                    (a - v.abs()) / (a + v.abs()).max(1e-300)
                })
                .sum::<f64>()
                / r.len() as f64
        } else {
            let m = self.p.row(scale);
            self.y
                .iter()
                .zip(&r)
                .zip(m)
                .map(|((v, r), b)| {
                    let (u, w) = (v.abs(), (r * b).abs());
                    (u - w) / (u + w).max(1e-300)
                })
                .sum::<f64>()
                / r.len() as f64
        };
        let trend = Expr::sum(terms.iter().map(|&(i, n)| Expr::rat(n.into(), 2) * self.p.expr(i)));
        let m = self.p.row(scale);
        let precise = self
            .y
            .iter()
            .zip(&r)
            .zip(m)
            .filter(|&((&y, &v), &a)| {
                let size = if folded { y.sqrt() } else { y.abs() };
                (a * v).abs() < 0.001 * size
            })
            .count() as f64
            / r.len() as f64;
        let short = if terms.len() == 1 && scale == 0 { 0.35 } else { 0. };
        let merit = progress.clamp(-0.2, 0.9) + extra + precise + short - 0.04 * terms.len() as f64;
        let carrier = self.p.expr(scale);
        if !folded && scale == 0 && terms.len() > 1 && progress > 0.35 {
            for id in 1..=self.d {
                if terms.iter().all(|&(j, _)| {
                    let t = &self.p.nodes[j];
                    matches!(t.op, Op::Mul) && (t.a == id || t.b == id)
                }) {
                    let divided = r.iter().zip(self.p.row(id)).map(|(a, b)| a / b).collect();
                    self.add(divided, Expr::one(), trend.clone(), self.p.expr(id), false, merit);
                }
            }
        }
        self.add(r, carrier, trend, Expr::one(), folded, merit);
    }

    fn elementary(&mut self) {
        let n = self.y.len();
        let mut next = Vec::<(f64, usize, i64)>::new();
        let mut r = vec![0.; n];
        for &id in &self.p.shifts {
            let v = self.p.row(id);
            const STEPS: [i64; 4] = [1, -1, 2, -2];
            let mut stable = [0usize; 4];
            let mut unit = [true; 4];
            let mut sums = [0.; 4];
            for (&y, &a) in self.y.iter().zip(v) {
                let size = y.abs();
                for (j, k) in STEPS.into_iter().enumerate() {
                    let residual = (y - k as f64 * a).abs();
                    stable[j] += usize::from(residual < 1e-12 * size && y != 0.);
                    unit[j] &= residual <= 1. + 1e-9;
                    sums[j] += contrast_term(size, residual);
                }
            }
            for (j, k) in STEPS.into_iter().enumerate() {
                let c = sums[j] / n as f64;
                let (stable, unit) = (stable[j], unit[j]);
                if c < 0.08 && stable < 5 && !unit {
                    continue;
                }
                let score = c + f64::from(unit) * 0.45 + (stable as f64 / n as f64).sqrt();
                let pos = next.partition_point(|a| a.0 > score);
                if pos < 9 {
                    next.insert(pos, (score, id, k));
                    next.truncate(9);
                }
            }
        }
        for (_, id, k) in next {
            let v = self.p.row(id);
            let r: Vec<_> = self.y.iter().zip(v).map(|(a, b)| a - k as f64 * b).collect();
            self.offer(r, &[(id, 2 * k)], 0, false, 0.06);
        }
        for i in 1..=self.d {
            for j in 1..i {
                let mut trend = vec![0.; n];
                for (k, v) in trend.iter_mut().enumerate() {
                    *v = (self.p.row(i)[k] + self.p.row(j)[k]).exp();
                }
                if !trend.iter().all(|t| t.is_finite()) {
                    continue;
                }
                for sign in [1i64, -1] {
                    for ((a, y), t) in r.iter_mut().zip(self.y).zip(&trend) {
                        *a = y - sign as f64 * t;
                    }
                    let merit = contrast(self.y, &r);
                    if merit < 0.12 {
                        continue;
                    }
                    let base = sign * &(&self.p.expr(i) + self.p.expr(j)).exp();
                    self.add(r.clone(), Expr::one(), base.clone(), Expr::one(), false, merit);
                    for k in 1..=self.d {
                        let divided = r.iter().zip(self.p.row(k)).map(|(a, b)| a / b).collect();
                        self.add(divided, Expr::one(), base.clone(), self.p.expr(k), false, merit);
                    }
                }
            }
        }
        for id in 1..=self.d {
            for k in [1i64, -1] {
                let r = self.y.iter().zip(self.p.row(id)).map(|(a, b)| a - k as f64 * b).collect();
                self.offer(r, &[(id, 2 * k)], 0, false, 0.);
            }
        }
    }

    fn regression(&mut self) {
        let d = self.d;
        let p = &self.p;
        let mut ids = Vec::new();
        for &id in p.core.iter().chain(&p.extras) {
            let t = &p.nodes[id];
            if matches!(t.op, Op::One | Op::X(_) | Op::Log)
                || (matches!(t.op, Op::Exp) && matches!(p.nodes[t.a].op, Op::X(_)))
                || (matches!(t.op, Op::Mul)
                    && (matches!(p.nodes[t.a].op, Op::X(_)) && matches!(p.nodes[t.b].op, Op::X(_))
                        || d <= 4 && matches!(p.nodes[t.a].op, Op::Mul) && matches!(p.nodes[t.b].op, Op::X(_))))
            {
                ids.push(id);
            }
        }
        let n = self.y.len();
        let sizes: Vec<_> = ids.iter().map(|&id| norm(p.row(id))).collect();
        if sizes.contains(&0.) || ids.len() + 12 > n {
            return;
        }
        let mut weights = vec![1f64; n];
        for j in 1..=d {
            let axis = p.row(j);
            if !axis.iter().any(|a| *a < 0.) || !axis.iter().any(|a| *a > 0.) {
                continue;
            }
            let scale = median(&axis.iter().map(|t| t.abs()).collect::<Vec<_>>());
            if scale > 0. {
                for (w, a) in weights.iter_mut().zip(axis) {
                    *w = w.min((a / scale).powi(2).max(1e-5));
                }
            }
        }
        let mut proposals = Vec::new();
        for pass in 0..8 {
            let design = Mat::from_fn(n, ids.len(), |i, j| weights[i] * p.row(ids[j])[i] / sizes[j]);
            let rhs: Vec<_> = self.y.iter().zip(&weights).map(|(v, w)| v * w).collect();
            let Ok(fit) = lstsq_gelsy(&design, &rhs, Some(1e-11)) else { break };
            let mut r = self.y.to_vec();
            let mut terms = Vec::new();
            for (j, &id) in ids.iter().enumerate() {
                let c = fit.x[j] / sizes[j];
                axpy(-c, p.row(id), &mut r);
                let twice = (2. * c).round();
                if (1.0..=16.).contains(&twice.abs()) && (2. * c - twice).abs() < 0.3 {
                    terms.push((id, twice as i64));
                }
            }
            let cutoff = median(&r.iter().map(|v| v.abs()).collect::<Vec<_>>());
            if !cutoff.is_finite() || cutoff == 0. {
                break;
            }
            for (v, w) in r.iter().zip(&mut weights) {
                *w = (cutoff / v.abs()).min(1.);
            }
            if !matches!(pass, 0 | 3 | 7) || terms.is_empty() || terms.len() > 10 {
                continue;
            }
            terms.sort_by(|&(a, k), &(b, l)| (norm(p.row(b)) * l.abs() as f64).total_cmp(&(norm(p.row(a)) * k.abs() as f64)));
            if !proposals.contains(&terms) {
                proposals.push(terms);
            }
        }
        for terms in proposals {
            let mut r = self.y.to_vec();
            for (k, &(id, c)) in terms.iter().enumerate() {
                axpy(-0.5 * c as f64, self.p.row(id), &mut r);
                if k + 1 == terms.len() || (k >= 1 && contrast(self.y, &r) > 0.42) {
                    self.offer(r.clone(), &terms[..=k], 0, false, 0.1);
                }
            }
        }
    }

    fn sum_paths(&mut self, scale: usize, folded: bool) {
        let n = self.y.len();
        let mut t: Vec<_> = self.y.iter().zip(self.p.row(scale)).map(|(v, c)| v / c).collect();
        if t.iter().any(|v| !v.is_finite()) {
            return;
        }
        if folded {
            for a in &mut t {
                *a = a.sqrt();
            }
        }
        let floor = 1e-13 * median(&t.iter().map(|v| v.abs()).collect::<Vec<_>>()) + 1e-80;
        let size = t.iter().map(|a| (a.abs() + floor).ln()).sum::<f64>() / n as f64;
        let mut states = vec![(vec![0.; n], Vec::<(usize, i64)>::new())];
        let mut bound = size;
        let mut r = vec![0.; n];
        for depth in 0..7 {
            let mut next = Vec::<(f64, usize, usize, i64)>::new();
            for (j, (base, terms)) in states.iter().enumerate() {
                let t = &t[..PROBES];
                let base: &[f64] = &base[..PROBES];
                let residual: [f64; 16] = std::array::from_fn(|i| (t[i] - if folded { base[i].abs() } else { base[i] }).abs());
                for &id in &self.p.shifts {
                    if terms.iter().any(|t| t.0 == id) {
                        continue;
                    }
                    let v = &self.p.row(id)[..PROBES];
                    let error = |i: usize, k: i64| {
                        let estimate = base[i] + (k as f64 * 0.5) * v[i];
                        (t[i] - if folded { estimate.abs() } else { estimate }).abs()
                    };
                    // Score all gains together on the pilot rows, then visit survivors in order.
                    const GAINS: [i64; 6] = [2, -2, 4, -4, 1, -1];
                    let mut improves = [0u32; 6];
                    for (i, &prior) in residual.iter().enumerate() {
                        for (count, k) in improves.iter_mut().zip(GAINS) {
                            *count += u32::from(error(i, k) < prior);
                        }
                    }
                    for (count, k) in improves.into_iter().zip(GAINS) {
                        if count < 6 || (folded && depth == 0 && k < 0) {
                            continue;
                        }
                        let magnitude = |i| error(i, k) + floor;
                        if next.len() == 3 && log_floor(magnitude) > next[2].0 {
                            continue;
                        }
                        let loss = log_sum(PROBES, magnitude) / PROBES as f64;
                        let pos = next.partition_point(|a| a.0 < loss);
                        if pos < 3 && !next.iter().any(|c| (c.0 - loss).abs() < 1e-12) {
                            next.insert(pos, (loss, j, id, k));
                            next.truncate(3);
                        }
                    }
                }
            }
            if next.is_empty() || (depth >= 2 && next[0].0 >= bound - 0.015) {
                break;
            }
            bound = next[0].0;
            let mut keep = Vec::new();
            for (rank, (loss, j, id, k)) in next.into_iter().enumerate() {
                let (mut base, mut terms) = states[j].clone();
                axpy(k as f64 * 0.5, self.p.row(id), &mut base);
                terms.push((id, k));
                if loss < size - 0.55 && (rank == 0 || loss < size - 2.) {
                    for i in 0..n {
                        r[i] = if folded { t[i].copysign(base[i]) } else { t[i] } - base[i];
                    }
                    self.offer(r.clone(), &terms, scale, folded, 0.05 * (size - loss).min(5.));
                }
                keep.push((base, terms));
            }
            states = keep;
        }
    }

    fn folded_sums(&mut self) {
        let t: Vec<_> = self.y.iter().map(|a| a.sqrt()).collect();
        let mut best = Vec::new();
        for i in 1..=self.d {
            for j in 1..i {
                for k in 0..j {
                    for (a, b) in [(1i64, 1i64), (1, -1), (-1, 1), (-1, -1)] {
                        let at = |r: usize| self.p.row(i)[r] + a as f64 * self.p.row(j)[r] + if k == 0 { 0. } else { b as f64 * self.p.row(k)[r] };
                        let close = (0..48).filter(|&r| (at(r).abs() - t[r]).abs() < 0.25 * t[r]).count();
                        if close >= 26 {
                            let mut terms = vec![(i, 2), (j, 2 * a)];
                            if k != 0 {
                                terms.push((k, 2 * b));
                            } else if b < 0 {
                                continue;
                            }
                            best.push((close, terms));
                        }
                    }
                }
            }
        }
        best.sort_by_key(|t| std::cmp::Reverse(t.0));
        for (_, mut terms) in best.into_iter().take(2) {
            let mut base = vec![0.; t.len()];
            for &(id, k) in &terms {
                axpy(k as f64 * 0.5, self.p.row(id), &mut base);
            }
            let r: Vec<_> = t.iter().zip(&base).map(|(v, b)| v.copysign(*b) - b).collect();
            self.offer(r.clone(), &terms, 0, true, 0.12);
            let mut gain = 0.25;
            let mut chosen = None;
            for &id in &self.p.shifts {
                if terms.iter().any(|e| e.0 == id) {
                    continue;
                }
                for sign in [1i64, -1] {
                    let delta: f64 = r
                        .iter()
                        .zip(self.p.row(id))
                        .map(|(v, a)| {
                            let t = (v - sign as f64 * a).abs();
                            (v.abs() - t) / (v.abs() + t + 1e-16)
                        })
                        .sum::<f64>()
                        / t.len() as f64;
                    if delta > gain {
                        gain = delta;
                        chosen = Some((id, sign));
                    }
                }
            }
            if let Some((id, s)) = chosen {
                terms.push((id, 2 * s));
                axpy(s as f64, self.p.row(id), &mut base);
                let r = t.iter().zip(&base).map(|(v, b)| v.copysign(*b) - b).collect();
                self.offer(r, &terms, 0, true, gain);
            }
        }
    }

    fn scaled(&mut self) {
        let n = self.y.len();
        let mut best = Vec::<(f64, usize)>::new();
        let mut r = vec![0.; n];
        for &id in &self.p.factors[1..] {
            for ((v, y), s) in r.iter_mut().zip(self.y).zip(self.p.row(id)) {
                *v = y / s;
            }
            if r.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let mut gain: f64 = 0.;
            for &j in &self.p.core {
                let v = self.p.row(j);
                for sign in [1., -1.] {
                    let fraction = (0..24).filter(|&i| (r[i] - sign * v[i]).abs() < 0.35 * r[i].abs()).count() as f64 / 24.;
                    gain = gain.max(fraction);
                }
            }
            let pos = best.partition_point(|a| a.0 >= gain);
            if pos < 3 && gain > 0.35 {
                best.insert(pos, (gain, id));
                best.truncate(3);
            }
        }
        for (_, id) in best {
            let z = self.y.iter().zip(self.p.row(id)).map(|(v, m)| v / m).collect();
            self.offer(z, &[], id, false, 0.);
            self.sum_paths(id, false);
        }
    }

    fn carriers(&mut self) {
        let count = self.charts.len();
        let n = self.y.len();
        let mut r = vec![0.; n];
        for i in 0..count {
            if self.charts[i].folded || self.charts[i].scale != Expr::one() {
                continue;
            }
            for j in 1..self.p.factors.len() {
                let id = self.p.factors[j];
                let a = self.p.row(id);
                let c = &self.charts[i];
                let mut edges = 0;
                let mut center = 0;
                if !(0..n).all(|k| {
                    r[k] = c.values[k] / a[k];
                    let abs = r[k].abs();
                    edges += usize::from(abs > 0.92);
                    center += usize::from(abs < 0.2);
                    abs <= 1. + 1e-9
                }) || edges < n / 20
                    || center == 0
                {
                    continue;
                }
                self.add(r.clone(), c.outer.clone(), c.trend.clone(), self.p.expr(id), false, c.merit);
            }
        }
    }
}

pub(super) fn enumerate(x: &Mat, y: &[f64]) -> Vec<Chart> {
    let mut m = Menu { p: Pool::new(x), y, d: x.cols(), charts: Vec::new() };
    m.offer(y.to_vec(), &[], 0, false, 0.16);
    m.elementary();
    if max_abs(y) < 1e40 {
        m.regression();
        m.sum_paths(0, false);
        if y.iter().all(|v| *v >= 0.) {
            m.folded_sums();
            m.sum_paths(0, true);
        }
        m.scaled();
        m.carriers();
    }
    m.charts
}
