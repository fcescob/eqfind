use super::spectrum::strongest_real;
use super::{Expr, Mat, PI, finish, fit, max_abs, median, solve, wrap};
use std::cell::OnceCell;

#[derive(Clone, Copy, Default)]
struct Projection {
    ss: f64,
    sc: f64,
    cc: f64,
    sy: f64,
    cy: f64,
}

impl Projection {
    fn add(&mut self, s: f64, c: f64, y: f64, sign: f64) {
        self.ss += sign * s * s;
        self.sc += sign * s * c;
        self.cc += sign * c * c;
        self.sy += sign * s * y;
        self.cy += sign * c * y;
    }

    fn resolve(self) -> Option<(f64, f64, f64)> {
        let det = self.ss * self.cc - self.sc * self.sc;
        if det <= 1e-10 * self.ss * self.cc {
            return None;
        }
        let s = (self.cc * self.sy - self.sc * self.cy) / det;
        let c = (self.ss * self.cy - self.sc * self.sy) / det;
        Some((s, c, self.sy * s + self.cy * c))
    }
}

fn harmonics(phase: f64) -> impl Iterator<Item = (f64, f64)> {
    let (s, c) = phase.sin_cos();
    std::iter::successors(Some((s, c)), move |&(u, v)| Some((u * c + v * s, v * c - u * s)))
}

const HALF_WIDTH: f64 = 0.125;
const CARRIERS: usize = 64;
const RATES: usize = 640;

struct Carrier {
    step: f64,
    sin: Vec<[f64; CARRIERS]>,
    cos: Vec<[f64; CARRIERS]>,
}

impl Carrier {
    fn new(u: &[f64]) -> Self {
        let step = (PI / 4.) / max_abs(u);
        let (mut sin, mut cos) = (vec![[0.; CARRIERS]; u.len()], vec![[0.; CARRIERS]; u.len()]);
        for ((s, c), &t) in sin.iter_mut().zip(&mut cos).zip(u) {
            for ((s, c), pair) in s.iter_mut().zip(c).zip(harmonics(step * t)) {
                (*s, *c) = pair;
            }
        }
        Self { step, sin, cos }
    }
}

struct Projections {
    ss: [f64; CARRIERS],
    sc: [f64; CARRIERS],
    cc: [f64; CARRIERS],
    sy: [f64; CARRIERS],
    cy: [f64; CARRIERS],
}

impl Projections {
    fn add(&mut self, s: &[f64; CARRIERS], c: &[f64; CARRIERS], y: f64, sign: f64) {
        for k in 0..CARRIERS {
            let (a, b) = (sign * s[k], sign * c[k]);
            self.ss[k] += a * s[k];
            self.sc[k] += a * c[k];
            self.cc[k] += b * c[k];
            self.sy[k] += a * y;
            self.cy[k] += b * y;
        }
    }

    fn exceed(&self, power: f64) -> [bool; CARRIERS] {
        std::array::from_fn(|k| {
            let (ss, sc, cc, sy, cy) = (self.ss[k], self.sc[k], self.cc[k], self.sy[k], self.cy[k]);
            cc * sy * sy - 2. * sc * sy * cy + ss * cy * cy > 0.999 * power * (ss * cc - sc * sc)
        })
    }

    fn get(&self, k: usize) -> Projection {
        Projection { ss: self.ss[k], sc: self.sc[k], cc: self.cc[k], sy: self.sy[k], cy: self.cy[k] }
    }
}

struct Lattice {
    step: f64,
    events: Vec<Vec<(usize, f64)>>,
}

impl Lattice {
    fn new(z: &[f64]) -> Option<Self> {
        let step = (PI / 40.) / max_abs(z);
        if !step.is_normal() {
            return None;
        }
        let mut events = vec![Vec::new(); RATES + 1];
        for (i, &v) in z.iter().enumerate() {
            let rate = step * v.abs();
            if rate == 0. {
                events[0].push((i, 1.));
                continue;
            }
            let turns = ((RATES as f64 * rate + HALF_WIDTH) / PI).floor() as usize;
            for k in 0..=turns {
                let center = PI * k as f64;
                let enter = ((center - HALF_WIDTH) / rate).ceil() as usize;
                if enter > RATES {
                    break;
                }
                events[enter].push((i, 1.));
                let last = ((center + HALF_WIDTH) / rate).floor() as usize;
                if last < RATES {
                    events[last + 1].push((i, -1.));
                }
            }
        }
        Some(Self { step, events })
    }

    fn seeds(&self, u: &Carrier, y: &[f64], peak: f64) -> Vec<(f64, [f64; 3])> {
        let step = u.step;
        let mut seeds = Vec::new();
        if !step.is_normal() {
            return seeds;
        }
        let zero = [0.; CARRIERS];
        let mut waves = Projections { ss: zero, sc: zero, cc: zero, sy: zero, cy: zero };
        let (mut count, mut energy) = (0., 0.);
        for (j, changes) in self.events.iter().enumerate() {
            for &(i, sign) in changes {
                let v = y[i] / peak;
                count += sign;
                energy += sign * v * v;
                waves.add(&u.sin[i], &u.cos[i], v, sign);
            }
            if j < 20 || changes.is_empty() || count < 18. || energy < 0.1 * count {
                continue;
            }
            let mut best = 0.2;
            let mut seed = None;
            for (k, open) in waves.exceed((1. - best) * energy).into_iter().enumerate() {
                if !open {
                    continue;
                }
                let Some((s, c, power)) = waves.get(k).resolve() else { continue };
                let loss = 1. - power / energy;
                if loss < best {
                    let score = loss + 0.25 * ((s * s + c * c).sqrt() - 1.).powi(2);
                    if score < best {
                        best = score;
                        seed = Some([step * (k + 1) as f64, (-s).atan2(c), self.step * j as f64]);
                    }
                }
            }
            if let Some(seed) = seed {
                seeds.push((best, seed));
            }
        }
        seeds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        seeds
    }
}

fn continue_section(u: &[f64], z: &[f64], y: &[f64], peak: f64, [b, e, d]: [f64; 3]) -> Option<[f64; 6]> {
    let rows: Vec<_> = (0..y.len()).filter(|&i| wrap(d * z[i]).abs() <= HALF_WIDTH).collect();
    let equation = |i: usize, [a, b, e, l, q, d]: [f64; 6], clear: bool| {
        let t = (d * z[i]).tan();
        let r = t * t;
        let (s, c) = (b * u[i] + e + l * t + q * r).sin_cos();
        let weight = if clear { 1. / ((1. + r) * (1. + r).sqrt()) } else { 1. };
        let g = -weight * a * s;
        (weight * (y[i] - a * c), [weight * c, g * u[i], g, g * t, g * r, g * (l + 2. * q * t) * (1. + r) * z[i]])
    };
    let [a, b, e, l, q] = fit(rows.len(), 1, [peak, b, e, 0., 0.], |j, [a, b, e, l, q]| {
        let (r, [v, w, x, y, z, _]) = equation(rows[j], [a, b, e, l, q, d], false);
        (r, [v, w, x, y, z])
    })?;
    let p = fit(rows.len(), 10, [a, b, e, l, q, d], |j, p| equation(rows[j], p, false))?;
    if rows.iter().any(|&i| equation(i, p, false).0.abs() > 1e-8 * peak) {
        return None;
    }
    fit(y.len(), 4, p, |i, p| equation(i, p, true))
}

fn folded(x: &Mat, axes: &[Vec<f64>], y: &[f64], peak: f64, scale: f64) -> Option<Expr> {
    let carriers: Vec<_> = axes.iter().map(|u| Carrier::new(u)).collect();
    for (j, z) in axes.iter().enumerate() {
        let Some(grid) = Lattice::new(z) else { continue };
        for (i, u) in axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for (_, seed) in grid.seeds(&carriers[i], y, peak).into_iter().take(6) {
                let Some([a, b, e, l, q, d]) = continue_section(u, z, y, peak, seed) else { continue };
                if let Some(law) = finish(x, y, scale, |num| {
                    let t = (num(d) * Expr::sym(j)).tan();
                    let mut phase = num(b) * Expr::sym(i);
                    if e.abs() > 1e-13 {
                        phase = phase + num(e);
                    }
                    if l.abs() > 1e-13 {
                        phase = phase + num(l) * &t;
                    }
                    if q.abs() > 1e-13 {
                        phase = phase + num(q) * t.powi(2);
                    }
                    num(a) * phase.cos()
                }) {
                    return Some(law);
                }
            }
        }
    }
    None
}

const CLOCKS: usize = 128;

struct Chords<'a> {
    z: &'a [f64],
    order: &'a [usize],
    step: f64,
    pairs: Vec<[usize; 2]>,
    clocks: OnceCell<Clocks>,
}

struct Clocks {
    sin: Vec<[f64; CLOCKS]>,
    cos: Vec<[f64; CLOCKS]>,
    waves: [Projection; CLOCKS],
}

impl<'a> Chords<'a> {
    fn new(z: &'a [f64], order: &'a [usize]) -> Option<Self> {
        let span = z[*order.last()?] - z[order[0]];
        let step = (PI / 4.) / span;
        let gap = 2. * span / order.len() as f64;
        let pairs = order.windows(2).map(|p| [p[0], p[1]]).filter(|&[i, j]| z[j] - z[i] <= gap).collect();
        step.is_normal().then_some(Self { z, order, step, pairs, clocks: OnceCell::new() })
    }

    fn clocks(&self) -> Clocks {
        let table = |i: usize| -> ([f64; CLOCKS], [f64; CLOCKS]) {
            let (mut sin, mut cos) = ([0.; CLOCKS], [0.; CLOCKS]);
            for ((s, c), pair) in sin.iter_mut().zip(&mut cos).zip(harmonics(self.step * self.z[i])) {
                (*s, *c) = pair;
            }
            (sin, cos)
        };
        let (mut sin, mut cos) = (Vec::with_capacity(self.pairs.len()), Vec::with_capacity(self.pairs.len()));
        let mut waves = [Projection::default(); CLOCKS];
        let mut last = (usize::MAX, ([0.; CLOCKS], [0.; CLOCKS]));
        for &[i, j] in &self.pairs {
            let from = if last.0 == i { last.1 } else { table(i) };
            let to = table(j);
            let ds: [f64; CLOCKS] = std::array::from_fn(|k| to.0[k] - from.0[k]);
            let dc: [f64; CLOCKS] = std::array::from_fn(|k| to.1[k] - from.1[k]);
            for (k, wave) in waves.iter_mut().enumerate() {
                wave.add(ds[k], dc[k], 0., 1.);
            }
            sin.push(ds);
            cos.push(dc);
            last = (j, to);
        }
        Clocks { sin, cos, waves }
    }
}

fn chords(chords: &Chords<'_>, angles: &[f64]) -> Option<[f64; 4]> {
    let &Chords { z, order, step, ref pairs, .. } = chords;
    let turn = |[i, j]: [usize; 2]| wrap(angles[j] - angles[i]);
    let energy = pairs.iter().map(|&p| turn(p).powi(2)).fold(0., |a, b| a + b);
    if !energy.is_normal() || energy > 0.45 * pairs.len() as f64 {
        return None;
    }
    let clocks = chords.clocks.get_or_init(|| chords.clocks());
    let (mut sy, mut cy) = ([0.; CLOCKS], [0.; CLOCKS]);
    for ((&pair, s), c) in pairs.iter().zip(&clocks.sin).zip(&clocks.cos) {
        let diff = turn(pair);
        for k in 0..CLOCKS {
            sy[k] += s[k] * diff;
            cy[k] += c[k] * diff;
        }
    }
    let mut best = 0.15 * energy;
    let mut seed = None;
    for (k, wave) in clocks.waves.iter().enumerate() {
        if let Some((s, c, power)) = (Projection { sy: sy[k], cy: cy[k], ..*wave }).resolve()
            && power > best
        {
            best = power;
            seed = Some([step * (k + 1) as f64, s, c]);
        }
    }
    let [w, s, c] = seed?;
    let (mut re, mut im) = (0., 0.);
    for &k in order {
        let (sn, cs) = (w * z[k]).sin_cos();
        let (b, a) = (2. * (angles[k] - s * sn - c * cs)).sin_cos();
        re += a;
        im += b;
    }
    (re.hypot(im) > 0.5 * order.len() as f64).then(|| [w, s, c, 0.5 * im.atan2(re)])
}

fn observed(x: &Mat, axes: &[Vec<f64>], y: &[f64], scale: f64) -> Option<Expr> {
    let mut orders: Vec<_> = axes
        .iter()
        .map(|z| {
            let mut order: Vec<_> = (0..y.len()).collect();
            order.sort_unstable_by(|&i, &j| z[i].total_cmp(&z[j]));
            order
        })
        .collect();
    let mut angles = vec![0.; y.len()];
    let mut pilot = Vec::with_capacity(y.len());
    for reciprocal in [false, true] {
        if reciprocal && y.contains(&0.) {
            for order in &mut orders {
                order.retain(|&k| y[k] != 0.);
            }
        }
        let rows = &orders[0];
        let lanes: Vec<_> = axes.iter().zip(&orders).map(|(z, order)| Chords::new(z, order)).collect();
        for (i, u) in axes.iter().enumerate() {
            let reading = |k: usize| if reciprocal { u[k] / y[k] } else { y[k] };
            pilot.clear();
            pilot.extend(rows.iter().copied().filter(|&k| u[k] != 0.).map(|k| reading(k) / u[k]));
            if pilot.is_empty() {
                continue;
            }
            let a = median(&pilot);
            pilot.clear();
            pilot.extend(rows.iter().map(|&k| reading(k) - a * u[k]));
            let h = median(&pilot);
            for (&k, t) in rows.iter().zip(&mut pilot) {
                angles[k] = *t - h;
                *t = angles[k].abs();
            }
            let b = median(&pilot);
            if !b.is_normal() {
                continue;
            }
            for &k in rows {
                angles[k] = (angles[k] / b).atan();
            }
            for (j, z) in axes.iter().enumerate() {
                let order = &orders[j];
                let Some([w, s, c, p]) = lanes[j].as_ref().and_then(|lane| chords(lane, &angles)) else { continue };
                let equation = |index: usize, [a, h, b, w, s, c, p]: [f64; 7]| {
                    let k = order[index];
                    let t = reading(k) - a * u[k] - h;
                    let den = b * b + t * t;
                    let (sn, cs) = (w * z[k]).sin_cos();
                    let err = wrap((t / b).atan() - s * sn - c * cs - p);
                    (err, [b * u[k] / den, b / den, t / den, z[k] * (s * cs - c * sn), sn, cs, 1.])
                };
                let n = order.len().min(64);
                let Some(seed) = fit(n, 7, [a, h, b, w, s, c, p], |k, p| equation(k * order.len() / n, p)) else { continue };
                if (0..order.len()).any(|k| equation(k, seed).0.abs() > 0.05) {
                    continue;
                }
                let Some([a, h, b, w, s, c, p]) = fit(order.len(), 5, seed, equation) else { continue };
                if let Some(law) = finish(x, y, scale, |num| {
                    let u = Expr::sym(i);
                    let angle = num(w) * Expr::sym(j);
                    let mut psi = if s.abs() > 1e-13 { num(s) * angle.clone().sin() } else { Expr::zero() };
                    if c.abs() > 1e-13 {
                        psi = psi + num(c) * angle.cos();
                    }
                    if p.abs() > 1e-13 {
                        psi = psi + num(p);
                    }
                    let mut reading = num(a) * &u + num(b) * psi.tan();
                    if h.abs() > 1e-13 * b.abs() {
                        reading = reading + num(h);
                    }
                    if reciprocal { u / reading } else { reading }
                }) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn reciprocal(x: &Mat, axes: &[Vec<f64>], y: &[f64], scale: f64) -> Option<Expr> {
    let height = y.iter().map(|t| t.abs()).fold(f64::INFINITY, f64::min);
    if height < 0.1 * scale || max_abs(y) < 3. * scale || !height.is_normal() {
        return None;
    }
    let z: Vec<_> = y.iter().map(|t| height / t).collect();
    let mean = z.iter().sum::<f64>() / z.len() as f64;
    let rms = (z.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / z.len() as f64).sqrt();
    if rms < 0.25 {
        return None;
    }
    let b = height / scale;
    let mut order: Vec<_> = (0..y.len()).collect();
    let mut t = vec![0.; y.len()];
    for (j, u) in axes.iter().enumerate() {
        order.sort_unstable_by(|&i, &k| u[i].abs().total_cmp(&u[k].abs()));
        for power in 1..=6 {
            for (p, &v) in t.iter_mut().zip(u) {
                *p = v.powi(power);
            }
            for n in [order.len(), 2 * order.len() / 3] {
                let radius = t[order[n - 1]].abs();
                if !radius.is_normal() {
                    continue;
                }
                let samples = order[..n].iter().map(|&i| (t[i], z[i] - mean));
                let Some(peak) = strongest_real::<512>(PI / (4. * radius), 3, samples) else { continue };
                if peak.strength < 0.42 * rms {
                    continue;
                }
                let rate = peak.rate;
                let mut design = Mat::from_fn(n, 3, |i, k| match k {
                    0 => (rate * t[order[i]]).sin(),
                    1 => (rate * t[order[i]]).cos(),
                    _ => 1.,
                });
                let angle: Vec<_> = order[..n].iter().map(|&i| (z[i] / b).atan()).collect();
                let Some(seed) = solve(&mut design, &angle) else { continue };
                let equation = |i: usize, [a, b, w, s, c, p]: [f64; 6]| {
                    let k = order[i];
                    let r = z[k] - a;
                    let den = b * b + r * r;
                    let (sn, cs) = (w * t[k]).sin_cos();
                    let err = wrap((r / b).atan() - s * sn - c * cs - p);
                    (err, [b / den, r / den, t[k] * (s * cs - c * sn), sn, cs, 1.])
                };
                let Some(q) = fit(n, 10, [0., b, rate, seed[0], seed[1], seed[2]], equation) else { continue };
                if (0..order.len()).any(|i| equation(i, q).0.abs() > 0.01) {
                    continue;
                }
                let Some([a, b, w, s, c, p]) = fit(order.len(), 4, q, equation) else { continue };
                if let Some(law) = finish(x, y, scale, |num| {
                    let small = |v: f64| if v.abs() < 1e-13 { Expr::zero() } else { num(v) };
                    let angle = num(w) * Expr::sym(j).powi(power as i64);
                    let phase = small(s) * angle.sin() + small(c) * angle.cos() + small(p);
                    num(height / b) / (small(a / b) + phase.tan())
                }) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() == 0 || y.len() < 64 {
        return None;
    }
    let scale = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let axes: Vec<_> = (0..x.cols()).map(|i| x.col_iter(i).collect::<Vec<_>>()).collect();
    let hi = y.iter().copied().fold(0., f64::max);
    let lo = -y.iter().copied().fold(0., f64::min);
    let peak = hi.max(lo);
    if x.cols() > 1
        && hi.min(lo) > 0.9 * peak
        && y.iter().filter(|v| v.abs() > 0.95 * peak).count() * 12 >= y.len()
        && let Some(law) = folded(x, &axes, y, peak, scale)
    {
        return Some(law);
    }
    observed(x, &axes, y, scale).or_else(|| reciprocal(x, &axes, y, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, formula: &str) {
        let draw = |seed, width: f64| Mat::from_vec(384, d, Generator::new(seed).uniform_vec(-width, width, d * 384));
        let truth = parse(formula).unwrap();
        let mut train = draw(379, 8.5);
        train.row_mut(0)[d - 1] = 0.;
        let mut y = Columns::new(&train).eval(&truth);
        let law = propose(&train, &y).unwrap_or_else(|| panic!("lost {formula}"));
        let test = Columns::new(&draw(578, 14.));
        let error = fvu(&test.eval(&law), &test.eval(&truth)).unwrap();
        assert!(error < 1e-17, "{law}, FVU {error}");
        y[241] += 0.1;
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn simple_and_double_parts_on_permuted_axes() {
        transfer(4, "-2.31*cos(2.42*x3+0.38+1.21*tan(1.71*x1)+24.2*tan(1.71*x1)**2)");
        transfer(3, "0.76*sin(1.75*x0-3.1*tan(2.13*x2))");
    }

    #[test]
    fn short_chords_cross_tangent_poles() {
        transfer(3, "x2/(1.53*x2-0.31+1.28*tan(2.36*cos(1.62*x0)-1.21*sin(1.62*x0)+0.23))");
        transfer(2, "-0.86*x1+1.11*tan(3.42*sin(2.34*x1)-0.25)+0.22");
    }

    #[test]
    fn a_reciprocal_clock_on_a_powered_axis() {
        transfer(2, "2.31/tan(0.74*cos(0.39*x0**3))");
        transfer(3, "0.78/(0.08+tan(0.68*sin(1.37*x1**2)-0.37*cos(1.37*x1**2)+0.05))");
    }
}
