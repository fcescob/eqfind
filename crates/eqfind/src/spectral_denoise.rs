use eqfind_core::linalg::{dot, mean, solve_pos};
use eqfind_core::{Expr, Mat};
use std::f64::consts::{PI, TAU};

const N: usize = 128;
type Params = [f64; 8];

fn bounds(x: &[f64]) -> (f64, f64) {
    x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &t| (lo.min(t), hi.max(t)))
}

fn profile(y: &[f64], s: &[f64], c: &[f64], g: &[f64]) -> (f64, f64, f64) {
    let (mut a, mut b, mut aa, mut ab, mut bb, mut ay, mut by) = (0., 0., 0., 0., 0., 0., 0.);
    for (((&t, &u), &v), &w) in y.iter().zip(s).zip(c).zip(g) {
        let (p, q) = (u * w, v * w);
        a += p;
        b += q;
        aa += p * p;
        ab += p * q;
        bb += q * q;
        ay += p * t;
        by += q * t;
    }
    let n = y.len() as f64;
    aa -= a * a / n;
    ab -= a * b / n;
    bb -= b * b / n;
    let det = aa * bb - ab * ab;
    if !(det > 1e-8 * aa * bb) {
        return (0., 0., 0.);
    }
    let (u, v) = ((ay * bb - by * ab) / det, (by * aa - ay * ab) / det);
    (u * ay + v * by, u, v)
}

struct Best {
    score: f64,
    expr: Option<Expr>,
}

impl Best {
    fn refine(&mut self, y: &[f64], mut t: Params, d: usize, eval: impl Fn(usize, &Params, &mut [f64; 10]) -> f64, expr: impl Fn(Params) -> Expr) {
        let mut h = Mat::zeros(d + 2, d + 2);
        let mut current = t;
        let mut loss = f64::INFINITY;
        let mut readout = (0., 0.);
        let mut damping = 1e-3;
        for _ in 0..18 {
            h.as_mut_slice().fill(0.);
            let mut rhs = [0.; 10];
            for (i, &v) in y.iter().enumerate() {
                let mut row = [0.; 10];
                row[d] = eval(i, &t, &mut row);
                row[d + 1] = 1.;
                for j in 0..d + 2 {
                    rhs[j] += v * row[j];
                    for (a, &b) in h.row_mut(j)[..=j].iter_mut().zip(&row) {
                        *a += b * row[j];
                    }
                }
            }
            let center = h[(d + 1, d)] / y.len() as f64;
            let var = h[(d, d)] - center * h[(d + 1, d)];
            let scale = rhs[d] / var;
            let next = 1. - scale * rhs[d];
            if !(next < loss && var > h[(d, d)] * 1e-8 && scale.is_finite()) {
                for j in 0..d {
                    t[j] = 0.5 * (current[j] + t[j]);
                }
                damping *= 4.;
                continue;
            }
            let done = next < 1e-12 || loss - next < 1e-7 * loss;
            (current, loss, readout) = (t, next, (-scale * center, scale));
            if done {
                break;
            }
            for j in 0..d + 2 {
                for k in 0..j {
                    h[(k, j)] = h[(j, k)];
                }
                if j < d {
                    h[(j, j)] *= 1. + damping;
                }
            }
            let Ok(step) = solve_pos(&h, &rhs[..d + 2]) else { break };
            for j in 0..d {
                t[j] += step[j] / scale;
            }
            damping *= 0.3;
        }
        let score = loss.max(1e-12) * (d as f64 * (y.len() as f64).ln() / y.len() as f64).exp();
        if score < self.score * (1. - 1e-8) {
            self.score = score;
            self.expr = Some(Expr::float(readout.0) + Expr::float(readout.1) * expr(current));
        }
    }

    fn single(&mut self, y: &[f64], x: &[f64], arg: impl Fn() -> Expr, w: f64, phase: f64) {
        let mut t = [0.; 8];
        (t[0], t[1]) = (w, phase);
        self.refine(
            y,
            t,
            2,
            |i, p, g| {
                let (s, c) = (x[i] * p[0] + p[1]).sin_cos();
                g[0] = x[i] * c;
                g[1] = c;
                s
            },
            |p| wave(arg(), &p),
        );
    }
}

fn wave(x: Expr, p: &[f64]) -> Expr {
    (Expr::float(p[0]) * x + Expr::float(p[1])).sin()
}

fn aliases(strips: &mut [(f64, f64, f64, f64)], baselines: impl Iterator<Item = f64>, mut report: impl FnMut(f64, f64)) {
    strips.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut prev, mut next) = (Vec::new(), Vec::new());
    let (mut work, mut hits) = (0, 0);
    'outer: for e in baselines {
        prev.clear();
        prev.push((-16., 16.));
        for &(s, f, q, p) in strips.iter() {
            if s == 0. {
                continue;
            }
            next.clear();
            work += prev.len();
            if work > 80000 {
                return;
            }
            for &(lo, hi) in &prev {
                for branch in [q, p] {
                    let a = branch - f * e;
                    let start = ((lo * s - 0.46 - a) / TAU).ceil();
                    let end = ((hi * s + 0.46 - a) / TAU).floor();
                    if end - start > 8192. || next.len() > 16384 {
                        return;
                    }
                    for k in start as i64..=end as i64 {
                        let mid = a + TAU * k as f64;
                        next.push((lo.max((mid - 0.46) / s), hi.min((mid + 0.46) / s)));
                    }
                }
            }
            if next.is_empty() {
                continue 'outer;
            }
            std::mem::swap(&mut prev, &mut next);
        }
        prev.sort_unstable_by(|a, b| (a.0 + a.1).abs().total_cmp(&(b.0 + b.1).abs()));
        for &(lo, hi) in &prev {
            report(e, 0.5 * (lo + hi));
            hits += 1;
            if hits == 8 {
                return;
            }
        }
    }
}

fn winding(x: &[f64], rows: &mut [(usize, f64)], y: &[f64], arg: impl Fn() -> Expr, best: &mut Best) {
    if rows.iter().any(|&(i, _)| x[i].abs() > 1e10) {
        return;
    }
    rows.sort_unstable_by(|a, b| x[a.0].total_cmp(&x[b.0]));
    let gap = |p: &[(usize, f64)]| x[p[1].0] - x[p[0].0];
    let Some(pair) = rows.windows(2).filter(|p| gap(p) > 1e-8).min_by(|a, b| gap(a).total_cmp(&gap(b))) else { return };
    let (i, a) = pair[0];
    let mut strips: Vec<_> = rows
        .iter()
        .map(|&(j, b)| {
            let s = x[j] - x[i];
            (s.abs(), 0., (b - a) * s.signum(), (PI - b - a) * s.signum())
        })
        .collect();
    aliases(&mut strips, std::iter::once(0.), |_, w| best.single(y, x, &arg, w, (a - w * x[i]) % TAU));
}

fn plane(a: &Axis, b: &Axis, rows: &[(usize, f64)], y: &[f64], best: &mut Best) {
    let (x, z) = (&a.x, &b.x);
    let n = rows.len();
    let mut merit = f64::INFINITY;
    let mut anchors = None;
    for &(i, u) in &rows[..n / 4] {
        for &(j, v) in &rows[n - n / 4..] {
            let dx = x[j] - x[i];
            if dx < 0.6 * (a.hi - a.lo) {
                continue;
            }
            let slope = (z[j] - z[i]) / dx;
            let mut near = [f64::INFINITY; 3];
            for &(l, _) in rows {
                if l == i || l == j {
                    continue;
                }
                let mut r = (z[l] - z[i] - slope * (x[l] - x[i])).abs();
                for t in &mut near {
                    if r < *t {
                        std::mem::swap(t, &mut r);
                    }
                }
            }
            let cost = near[0] + 0.25 * near[1] + 0.0625 * near[2];
            if cost < merit {
                merit = cost;
                anchors = Some((i, u, j, v));
            }
        }
    }
    let Some((i, u, j, v)) = anchors else { return };
    let (dx, dz) = (x[j] - x[i], z[j] - z[i]);
    let mut strips: Vec<_> = rows
        .iter()
        .filter(|&&(l, _)| l != i && l != j)
        .map(|&(l, q)| {
            let f = (x[l] - x[i]) / dx;
            let s = z[l] - z[i] - f * dz;
            (s.abs(), f * s.signum(), (q - u) * s.signum(), (PI - q - u) * s.signum())
        })
        .collect();
    let turns = (16. * (dx + dz.abs()) / TAU).ceil().min(512.) as i32 + 1;
    let offsets = (-turns..=turns).flat_map(|k| [v, PI - v].map(|p| p - u + TAU * k as f64));
    aliases(&mut strips, offsets, |e, w| {
        let mut t = [0.; 8];
        (t[0], t[1]) = ((e - w * dz) / dx, w);
        t[2] = (u - t[0] * x[i] - w * z[i]) % TAU;
        best.refine(
            y,
            t,
            3,
            |l, p, g| {
                let (s, c) = (p[0] * x[l] + p[1] * z[l] + p[2]).sin_cos();
                (g[0], g[1], g[2]) = (c * x[l], c * z[l], c);
                s
            },
            |p| (Expr::float(p[0]) * Expr::sym(a.id) + Expr::float(p[1]) * Expr::sym(b.id) + Expr::float(p[2])).sin(),
        );
    });
}

struct Axis {
    id: usize,
    x: Vec<f64>,
    lo: f64,
    hi: f64,
    step: f64,
    grid: Vec<f64>,
}

impl Axis {
    fn new(id: usize, x: Vec<f64>) -> Option<Self> {
        let (lo, hi) = bounds(&x);
        if hi.abs().max(lo.abs()) > 1e30 || hi - lo <= 1e-9 * hi.abs().max(lo.abs()) {
            return None;
        }
        let step = 2.4 / (hi - lo);
        Some(Self { id, x, lo, hi, step, grid: Vec::new() })
    }

    fn tabulate(&mut self) {
        let steps = ((24. / self.step) as usize).clamp(24, 1100);
        let n = self.x.len();
        self.grid.resize(2 * n * steps, 0.);
        for (i, v) in self.x.iter().enumerate() {
            let (s, c) = (self.step * v).sin_cos();
            let (mut u, mut w) = (s, c);
            for pair in self.grid.chunks_exact_mut(2 * n) {
                (pair[i], pair[n + i]) = (u, w);
                (u, w) = (c * u + s * w, c * w - s * u);
            }
        }
    }

    fn peaks(&self, y: &[f64], g: &[f64], count: usize) -> impl Iterator<Item = (f64, f64, f64, f64)> {
        self.grid.chunks_exact(2 * y.len()).take(count).enumerate().map(move |(k, pair)| {
            let (s, c) = pair.split_at(y.len());
            let (score, u, v) = profile(y, s, c, g);
            (score, (k + 1) as f64 * self.step, u, v)
        })
    }

    fn peak(&self, y: &[f64], g: &[f64], count: usize) -> (f64, f64, f64, f64) {
        let (score, w, u, v) = self.peaks(y, g, count).fold((0., 0., 0., 0.), |a, b| if b.0 > a.0 { b } else { a });
        (score, w, v.atan2(u), u.hypot(v))
    }
}

fn mixtures(axes: &[Axis], y: &[f64], energy: &[f64], best: &mut Best) {
    let mut peaks = Vec::new();
    let mut leads = Vec::new();
    for a in axes {
        let (score, w, phase, amp) = a.peak(y, &[1.; N], usize::MAX);
        if score > 0.52 {
            best.single(y, &a.x, || Expr::sym(a.id), w, phase);
        }
        if score > 0.30 {
            leads.push((score, a, w, phase, amp));
        }
        for (score, w, u, v) in a.peaks(energy, &[1.; N], usize::MAX) {
            if score > 0.15 {
                peaks.push((score, a, w / 2., 0.5 * u.atan2(-v), 0.));
            }
        }
    }
    leads.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut tried = Vec::new();
    for (score, a, w, phase, amplitude) in leads.into_iter().take(2).chain(peaks) {
        if best.score < 0.004 || tried.len() >= 12 {
            break;
        }
        let sum = amplitude > 0.;
        if !sum {
            if tried.iter().any(|&(i, r): &(usize, f64)| i == a.id && (w - r).abs() < a.step) {
                continue;
            }
            tried.push((a.id, w));
        }
        let mut g = [1.; N];
        let mut residual = [0.; N];
        let target = if sum {
            let r = &mut residual[..y.len()];
            for (i, t) in r.iter_mut().enumerate() {
                *t = y[i] - amplitude * (w * a.x[i] + phase).sin();
            }
            let center = mean(r);
            r.iter_mut().for_each(|t| *t -= center);
            &*r
        } else {
            for (v, t) in g.iter_mut().zip(&a.x) {
                *v = (w * t + phase).sin();
            }
            y
        };
        for b in axes {
            if !sum && a.id == b.id {
                continue;
            }
            let (gain, freq, offset, amp) = b.peak(target, &g, 550);
            if gain < if sum { (0.68 - score).max(0.06) } else { 0.50 } {
                continue;
            }
            let mut t = [0.; 8];
            (t[0], t[1], t[2], t[3]) = (w, phase, freq, offset);
            if sum {
                t[4] = amp / amplitude;
            }
            best.refine(
                y,
                t,
                4 + usize::from(sum),
                |i, p, d| {
                    let (s, c) = (a.x[i] * p[0] + p[1]).sin_cos();
                    let (u, v) = (b.x[i] * p[2] + p[3]).sin_cos();
                    d[1] = if sum { c } else { c * u };
                    d[0] = a.x[i] * d[1];
                    d[3] = if sum { v * p[4] } else { v * s };
                    d[2] = b.x[i] * d[3];
                    d[4] = u;
                    if sum { s + p[4] * u } else { s * u }
                },
                |p| {
                    let (u, v) = (wave(Expr::sym(a.id), &p), wave(Expr::sym(b.id), &p[2..]));
                    if sum { u + Expr::float(p[4]) * v } else { u * v }
                },
            );
        }
    }
}

fn envelopes(axes: &[Axis], y: &[f64], best: &mut Best) {
    for a in axes {
        let span = a.hi - a.lo;
        let peak = a.hi.abs().max(a.lo.abs());
        for b in axes {
            let cross = a.id != b.id;
            let shift = -0.5 * (b.hi + b.lo);
            for power in 0..=if a.lo >= 0. { 4 } else { 0 } {
                let mut top = (0., 0., 0., 0.);
                let mut rate = 0.;
                let rates = if power == 0 { [-4. / span, 0., 2. / span, 6. / span] } else { [1., 2., 3., 5.].map(|z| z * power as f64 / peak) };
                for k in rates {
                    if (k * peak).abs() > 24. {
                        continue;
                    }
                    let mut g = [0.; N];
                    for (i, &x) in a.x.iter().enumerate() {
                        g[i] = x.powi(power) * (-k * x).exp() * if cross { b.x[i] + shift } else { 1. };
                    }
                    let h = a.peak(y, &g, 20);
                    if h.0 > top.0 {
                        (top, rate) = (h, k);
                    }
                }
                if top.0 < 0.65 {
                    continue;
                }
                for (harmonics, order, flip) in [(1, 1, 0.), (5, 1, 0.), (5, 2, 0.), (5, 2, PI)] {
                    let mut t = [0.; 8];
                    t[0] = top.1 / order as f64;
                    t[1] = (top.2 + flip) / order as f64;
                    t[2] = rate;
                    let d = 2 + harmonics + usize::from(cross);
                    if cross {
                        t[d - 1] = shift;
                    }
                    best.refine(
                        y,
                        t,
                        d,
                        |i, p, g| {
                            let x = a.x[i];
                            if (p[2] * peak).abs() > 24. {
                                return f64::NAN;
                            }
                            let factor = x.powi(power) * (-p[2] * x).exp();
                            let gain = factor * if cross { b.x[i] + p[d - 1] } else { 1. };
                            let u = p[0] * x + p[1];
                            let (mut value, mut slope) = (0., 0.);
                            let mut j = 3;
                            for k in 1..=harmonics {
                                let (s, c) = (k as f64 * u).sin_cos();
                                let w = if k == order {
                                    1.
                                } else {
                                    g[j] = s * gain;
                                    j += 1;
                                    p[j - 1]
                                };
                                value += w * s;
                                slope += w * k as f64 * c;
                            }
                            g[0] = x * slope * gain;
                            g[1] = slope * gain;
                            g[2] = -x * value * gain;
                            if cross {
                                g[d - 1] = factor * value;
                            }
                            value * gain
                        },
                        |p| {
                            let x = Expr::sym(a.id);
                            let mut env = (Expr::float(-p[2]) * &x).exp();
                            if power > 0 {
                                env = env * x.powi(power.into());
                            }
                            if cross {
                                env = env * (Expr::sym(b.id) + Expr::float(p[d - 1]));
                            }
                            let u = Expr::float(p[0]) * x + Expr::float(p[1]);
                            let mut j = 3;
                            env * Expr::sum((1..=harmonics).map(|k| {
                                let term = (k as i64 * &u).sin();
                                if k == order {
                                    term
                                } else {
                                    j += 1;
                                    Expr::float(p[j - 1]) * term
                                }
                            }))
                        },
                    );
                }
            }
        }
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    if !(24..=N).contains(&n) || !(1..=6).contains(&x.cols()) || x.rows() != n || !x.is_finite() {
        return None;
    }
    let center = mean(y);
    let mut signal: Vec<_> = y.iter().map(|t| t - center).collect();
    let norm = dot(&signal, &signal).sqrt();
    if !(norm > 0. && norm.is_finite()) {
        return None;
    }
    signal.iter_mut().for_each(|t| *t /= norm);
    let y = &signal[..];
    let (lo, hi) = bounds(y);
    if hi <= lo {
        return None;
    }
    let mut z: Vec<_> = y.iter().map(|t| (2. * t - lo - hi) / (hi - lo)).collect();
    let power = dot(&z, &z) / n as f64;
    let mut axes: Vec<_> = (0..x.cols()).filter_map(|j| Axis::new(j, x.col(j))).collect();
    let mut best = Best { score: 0.16, expr: None };
    if (0.32..0.69).contains(&power) {
        let mut arcs: Vec<_> = z.iter().enumerate().filter(|(_, v)| v.abs() < 0.86).map(|(i, v)| (i, v.asin())).collect();
        if arcs.len() >= 10 {
            let mut col = [0.; N];
            for (j, a) in axes.iter().enumerate() {
                for k in 1..=3 {
                    for (v, t) in col.iter_mut().zip(&a.x) {
                        *v = t.powi(k);
                    }
                    winding(&col, &mut arcs, y, || Expr::sym(a.id).powi(k.into()), &mut best);
                }
                for b in &axes[..j] {
                    for (i, v) in col[..n].iter_mut().enumerate() {
                        *v = a.x[i] * b.x[i];
                    }
                    winding(&col, &mut arcs, y, || Expr::sym(a.id) * Expr::sym(b.id), &mut best);
                }
            }
            if best.score > 0.006 {
                for (i, a) in axes.iter().enumerate() {
                    arcs.sort_unstable_by(|u, v| a.x[u.0].total_cmp(&a.x[v.0]));
                    for b in &axes[..i] {
                        plane(a, b, &arcs, y, &mut best);
                    }
                }
            }
        }
    }
    if best.score > 0.006 {
        for a in &mut axes {
            a.tabulate();
        }
        z.iter_mut().for_each(|t| *t = *t * *t - power);
        let size = dot(&z, &z).sqrt();
        if size > 0. {
            z.iter_mut().for_each(|t| *t /= size);
        }
        mixtures(&axes, y, &z, &mut best);
        if best.score > 0.006 {
            envelopes(&axes, y, &mut best);
        }
    }
    Some(Expr::float(center) + Expr::float(norm) * best.expr?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};

    fn noisy_panel(smooth: bool, f: impl Fn(f64, f64) -> f64) {
        let mut seed = 0x9d07398351236098u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / 4503599627370496. - 1.
        };
        let x = Mat::from_fn(112, 5, |_, _| if smooth { 5. + 4.8 * draw() } else { 50. * draw() });
        let mut y: Vec<_> = x.row_iter().map(|r| f(r[3], r[1])).collect();
        for t in &mut y[..36] {
            *t += 0.03 * (draw() + draw() + draw());
        }
        let formula = propose(&x.slice_rows(0, 36), &y[..36]).unwrap();
        let pred = values(&formula, &x.slice_rows(36, 112));
        assert!(fvu(&pred, &y[36..]).unwrap() < 0.01, "{formula}");
    }

    #[test]
    fn winding_on_sparse_coordinates() {
        noisy_panel(false, |x, z| 3.1 + 1.6 * (2.0367 * x * z + 0.9).sin());
        noisy_panel(false, |x, z| -1.3 + 2.7 * (1.843 * x - 7.11 * z - 0.8).cos());
        noisy_panel(false, |x, _| 0.93 - 1.9 * (4.71231 * x.powi(3) + 0.4).cos());
    }

    #[test]
    fn independent_shifted_carriers() {
        noisy_panel(false, |x, z| 0.7 + 1.7 * (8.23 * x + 0.44).sin() * (3.627 * z - 0.75).cos());
        noisy_panel(false, |x, z| 1.1 - (0.856 * x - 0.95).cos() + 1.2 * (4.14 * z + 0.28).sin());
    }

    #[test]
    fn decaying_signed_envelope() {
        noisy_panel(true, |x, z| 1.9 + x * x * (-0.7 * x).exp() * (z - 4.1) * (2.33 * x + 0.84).cos());
    }
}
