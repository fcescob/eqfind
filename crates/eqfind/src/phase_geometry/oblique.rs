use super::spectrum::{Lanes, groups, product, strongest, strongest_real};
use super::{Atom, Expr, Mat, all_finite, axpy, dot, finish, max_abs, median, solve, with_trend};
use std::cell::OnceCell;

mod detector;
mod gradient;
mod warp;

#[derive(Clone, Copy)]
enum Map {
    Unit,
    Power(Atom),
    HighPower(usize, i32),
    Root(usize),
    Log(usize),
}

impl Map {
    fn expr(self) -> Expr {
        match self {
            Self::Unit => Expr::one(),
            Self::Power(t) => t.expr(),
            Self::HighPower(j, n) => Expr::sym(j).powi(n as i64),
            Self::Root(j) => Expr::sym(j).abs().sqrt(),
            Self::Log(j) => Expr::sym(j).abs().log(),
        }
    }
}

struct Channel {
    map: Map,
    t: Vec<f64>,
    floor: f64,
    radius: f64,
    aperture: f64,
    lane: OnceCell<Vec<usize>>,
}

impl Channel {
    fn lane(&self) -> &[usize] {
        self.lane.get_or_init(|| {
            let mut rows: Vec<_> = (0..self.t.len()).filter(|&i| self.t[i].abs() <= 2. * self.radius).collect();
            rows.sort_unstable_by(|&i, &j| self.t[i].total_cmp(&self.t[j]));
            rows
        })
    }

    fn weight(&self, i: usize) -> f64 {
        self.radius / self.t[i].abs().max(self.floor)
    }

    fn spread(&self, e: &[f64]) -> f64 {
        let (mut sum, mut sq) = (0., 0.);
        for (i, &v) in e.iter().enumerate() {
            let y = self.weight(i) * v;
            sum += y.abs();
            sq += y * y;
        }
        sum * sum / (e.len() as f64 * sq)
    }
}

const SECTION: usize = 48;
const BINS: usize = 96;

fn dictionary(x: &Mat) -> Vec<Channel> {
    let (n, d) = x.shape();
    let mut out = vec![Channel { map: Map::Unit, t: vec![1.; n], floor: 1., radius: 1., aperture: 1., lane: OnceCell::new() }];
    let mut sizes = vec![0.; n];
    let mut add = |map| {
        let t: Vec<_> = x
            .row_iter()
            .map(|r| match map {
                Map::Power(a) => a.value(r),
                Map::HighPower(j, n) => r[j].powi(n),
                Map::Root(j) => r[j].abs().sqrt(),
                Map::Log(j) => r[j].abs().ln(),
                Map::Unit => 1.,
            })
            .collect();
        if !all_finite(&t) {
            return;
        }
        for (a, b) in sizes.iter_mut().zip(&t) {
            *a = b.abs();
        }
        let mut quantile = |k| *sizes.select_nth_unstable_by(k, f64::total_cmp).1;
        let floor = quantile(n / 5);
        let radius = quantile(4 * n / 5);
        let aperture = quantile(SECTION - 1);
        if floor.is_normal() && radius > floor {
            out.push(Channel { map, t, floor, radius, aperture, lane: OnceCell::new() });
        }
    };
    for i in 0..d {
        add(Map::Power(Atom::Axis(i)));
    }
    for i in 0..d {
        add(Map::Power(Atom::Inverse(i)));
        add(Map::Root(i));
        add(Map::Log(i));
        add(Map::HighPower(i, 3));
        add(Map::HighPower(i, 4));
        for j in 0..=i {
            add(Map::Power(Atom::Product(i, j)));
        }
        for j in 0..d {
            if i != j {
                add(Map::Power(Atom::Ratio(i, j)));
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Rate<'a> {
    axis: &'a Channel,
    k: f64,
}

#[derive(Clone, Copy)]
struct Wave<'a> {
    g: &'a Channel,
    u: Option<Rate<'a>>,
    v: Rate<'a>,
}

impl Wave<'_> {
    fn width(&self) -> usize {
        if matches!(self.g.map, Map::Unit) { 2 } else { 4 }
    }

    fn columns(&self, i: usize, dst: &mut [f64]) {
        let angle = self.v.k * self.v.axis.t[i] + self.u.map_or(0., |u| u.k * u.axis.t[i]);
        (dst[0], dst[1]) = angle.sin_cos();
        if self.width() == 4 {
            dst[2] = self.g.t[i] * dst[0];
            dst[3] = self.g.t[i] * dst[1];
        }
    }
}

struct Seed<'a> {
    wave: Wave<'a>,
    score: f64,
    rows: Vec<usize>,
}

struct Edge {
    ends: [usize; 2],
    power: f64,
    energy: f64,
}

struct Trace<'a, 'b> {
    g: &'a Channel,
    z: &'b [f64],
    h: &'b [f64],
}

impl<'a> Trace<'a, '_> {
    fn profile(x: &Mat, err: &[f64], g: &Channel) -> Option<(Vec<f64>, Vec<f64>)> {
        let (n, d) = x.shape();
        let mut a = Mat::from_fn(n, d + 1, |i, j| g.weight(i) * if j == d { 1. } else { x[(i, j)] });
        let mut z: Vec<_> = err.iter().enumerate().map(|(i, &r)| g.weight(i) * r).collect();
        let b = solve(&mut a, &z)?;
        let mut h = Vec::with_capacity(n);
        for (i, y) in z.iter_mut().enumerate() {
            *y -= g.weight(i) * (dot(x.row(i), &b[..d]) + b[d]);
            h.push(g.weight(i) * g.t[i] / g.radius);
        }
        Some((z, h))
    }

    fn coherent(&self, rows: &[usize]) -> bool {
        let (mut power, mut energy) = (0., 0.);
        for pair in rows.windows(2) {
            let [a, b] = [pair[0], pair[1]].map(|i| self.z[i] * self.h[i]);
            power += 2. * a * b;
            energy += a * a + b * b;
        }
        power > 0.12 * energy
    }

    fn local(&self, edges: &[Edge], u: &Channel) -> f64 {
        let scale = 1. / (0.035 * u.radius);
        let mut sums = [0.; 3];
        groups(edges.iter().map(|e| [u.t[e.ends[0]] - u.t[e.ends[1]], e.power, e.energy, 1.]), |[gap, power, energy, one]| {
            let weight: Lanes = std::array::from_fn(|l| (1. - gap[l].abs() * scale).max(0.));
            for (sum, v) in sums.iter_mut().zip([power, energy, one]) {
                *sum += product(&weight, v);
            }
        });
        let [power, energy, count] = sums;
        if count >= 3. && power > 0.46 * energy { power / energy } else { 0. }
    }

    fn edges(&self, rows: &[usize], v: &Channel) -> Vec<Edge> {
        let close = rows.windows(2).filter(|p| v.t[p[1]] - v.t[p[0]] < 0.035 * v.radius);
        close
            .map(|p| {
                let ends = [p[0], p[1]];
                let [a, b] = ends.map(|i| self.z[i] * self.h[i]);
                Edge { ends, power: 2. * a * b, energy: a * a + b * b }
            })
            .collect()
    }

    fn project(&self, rows: &[usize], u: &'a Channel, v: &Channel, narrow: bool) -> Option<Rate<'a>> {
        let step = if narrow { 1.25 / u.aperture } else { 1. / u.radius };
        let mut rays = [[0.; 2]; BINS];
        let mut energy = 0.;
        for (k, &i) in rows.iter().enumerate() {
            for &j in rows[k + 1..].iter().take(if narrow { 3 } else { 1 }) {
                if v.t[j] - v.t[i] > 0.04 * v.radius {
                    break;
                }
                let a = self.z[i] * self.z[j];
                let c = (step * (u.t[i] - u.t[j])).cos();
                let mut prev = self.h[i] * self.h[j];
                let mut cur = prev * c;
                for [sum, sq] in &mut rays {
                    *sum += cur * a;
                    *sq += cur * cur;
                    (prev, cur) = (cur, 2. * c * cur - prev);
                }
                energy += a * a;
            }
        }
        let mut best = 0.1 * energy;
        let mut rate = None;
        for (k, [sum, sq]) in rays.into_iter().enumerate() {
            if sum > 0. && sum * sum > best * sq {
                best = sum * sum / sq;
                rate = Some(Rate { axis: u, k: (k + 1) as f64 * step });
            }
        }
        rate
    }

    fn transfer(&self, rows: &[usize], u: Option<Rate<'a>>, v: &'a Channel, threshold: f64, best: &mut Option<Seed<'a>>) {
        let (mut power, mut mass, mut fourth) = (0., 0., 0.);
        let mut demodulate = |i: usize| {
            let (z, h) = (self.z[i], self.h[i]);
            power += z * z;
            mass += h * h;
            fourth += h.powi(4);
            z * h
        };
        let step = 1. / v.radius;
        let peak = if let Some(t) = u {
            strongest::<BINS>(
                step,
                1,
                rows.iter().map(|&i| {
                    let r = demodulate(i);
                    let (s, c) = (-t.k * t.axis.t[i]).sin_cos();
                    (v.t[i], r * c, r * s)
                }),
            )
        } else {
            let samples = rows.iter().map(|&i| (v.t[i], demodulate(i)));
            if matches!(v.map, Map::Power(Atom::Axis(_))) { strongest_real::<384>(step, 1, samples) } else { strongest_real::<BINS>(step, 1, samples) }
        };
        let Some(peak) = peak else { return };
        let support = (rows.len() as f64 * fourth).sqrt();
        if 2. * (peak.strength * rows.len() as f64).powi(2) < 0.5 * threshold * power * support {
            return;
        }
        let (mut a, mut b, mut ss, mut sc) = (0., 0., 0., 0.);
        for &i in rows {
            let (s, c) = (peak.rate * v.t[i] + u.map_or(0., |t| t.k * t.axis.t[i])).sin_cos();
            let (s, c) = (s * self.h[i], c * self.h[i]);
            a += s * self.z[i];
            b += c * self.z[i];
            ss += s * s;
            sc += s * c;
        }
        let cc = mass - ss;
        let det = ss * cc - sc * sc;
        if det < 1e-10 * mass * mass {
            return;
        }
        let score = (a * a * cc + b * b * ss - 2. * a * b * sc) * mass / (power * det * support);
        if score > threshold && best.as_ref().is_none_or(|b| score > b.score) {
            let wave = Wave { g: self.g, u, v: Rate { axis: v, k: peak.rate } };
            *best = Some(Seed { wave, score, rows: rows.to_vec() });
        }
    }

    fn exposed(&self) -> bool {
        let (mut n, mut second, mut fourth) = (0., 0., 0.);
        for (&z, &h) in self.z.iter().zip(self.h) {
            if h.abs() > 0.95 {
                n += 1.;
                second += z * z;
                fourth += z.powi(4);
            }
        }
        n * fourth < 1.75 * second * second
    }

    fn seed(&self, axes: &'a [Channel], spread: f64, plain: Option<Trace<'a, '_>>) -> Option<Seed<'a>> {
        let mut best = None;
        for v in axes {
            let rows = v.lane();
            if self.coherent(rows) {
                self.transfer(rows, None, v, 0.2, &mut best);
            }
            if let Some(raw) = &plain
                && raw.coherent(rows)
            {
                raw.transfer(rows, None, v, 0.16, &mut best);
            }
        }
        if best.is_some() || spread < 0.63 {
            return best;
        }
        let mut rows = Vec::with_capacity(self.z.len());
        for (narrow, high) in [(false, false), (true, false), (true, true)] {
            if narrow && (spread < 0.69 || !self.exposed()) {
                break;
            }
            let mut candidates = Vec::new();
            for v in axes {
                let lane = v.lane();
                let edges = if narrow { Vec::new() } else { self.edges(lane, v) };
                for u in axes {
                    if std::ptr::eq(u, v) {
                        continue;
                    }
                    let merit = if narrow {
                        if matches!(u.map, Map::HighPower(..)) != high {
                            continue;
                        }
                        if u.aperture <= 0. || u.aperture > 0.05 * u.radius {
                            continue;
                        }
                        u.radius / u.aperture
                    } else {
                        self.local(&edges, u)
                    };
                    if merit > 0. {
                        candidates.push((merit, u, v, lane));
                    }
                }
            }
            let limit = if narrow { 4 * SECTION } else { SECTION };
            if candidates.len() > limit {
                candidates.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
                candidates.truncate(limit);
            }
            for (_, u, v, lane) in candidates {
                let width = if narrow { u.aperture } else { 2. * u.radius };
                rows.clear();
                rows.extend(lane.iter().copied().filter(|&i| u.t[i].abs() <= width));
                if rows.len() < SECTION * 2 / 3 {
                    continue;
                }
                if let Some(rate) = self.project(&rows, u, v, narrow) {
                    self.transfer(&rows, Some(rate), v, if narrow { 0.62 } else { 0.25 }, &mut best);
                    if best.as_ref().is_some_and(|s| s.score > 0.96) {
                        return best;
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        best
    }
}

struct Model<'a> {
    x: &'a Mat,
    y: &'a [f64],
    waves: Vec<Wave<'a>>,
}

impl Model<'_> {
    fn design(&self, i: usize, row: &mut [f64]) {
        let d = self.x.cols();
        row[..d].copy_from_slice(self.x.row(i));
        row[d] = 1.;
        let mut j = d + 1;
        for wave in &self.waves {
            wave.columns(i, &mut row[j..]);
            j += wave.width();
        }
    }

    fn refine(&mut self, rows: &[usize], g: &Channel) -> Option<Vec<f64>> {
        let size = self.x.cols() + 1 + self.waves.iter().map(Wave::width).sum::<usize>();
        let rates = self.waves.len() + self.waves.iter().filter(|w| w.u.is_some()).count();
        let mut a = Mat::zeros(rows.len(), size);
        let mut r = vec![0.; rows.len()];
        for (j, &i) in rows.iter().enumerate() {
            let row = a.row_mut(j);
            self.design(i, row);
            for t in row {
                *t *= g.weight(i);
            }
            r[j] = self.y[i] * g.weight(i);
        }
        let norm = dot(&r, &r);
        let mut b = solve(&mut a, &r)?;
        if rates == 0 {
            return Some(b);
        }
        let mut jac = Mat::zeros(rows.len(), size + rates);
        let mut last = f64::INFINITY;
        for _ in 0..14 {
            for (j, &i) in rows.iter().enumerate() {
                let row = jac.row_mut(j);
                self.design(i, row);
                let mut p = self.x.cols() + 1;
                let mut q = size;
                for wave in &self.waves {
                    let mut slope = 0.;
                    for h in (p..p + wave.width()).step_by(2) {
                        slope += b[h] * row[h + 1] - b[h + 1] * row[h];
                    }
                    for t in [Some(wave.v), wave.u].into_iter().flatten() {
                        row[q] = slope * t.axis.t[i];
                        q += 1;
                    }
                    p += wave.width();
                }
                r[j] = (self.y[i] - dot(&row[..size], &b)) * g.weight(i);
                for t in row {
                    *t *= g.weight(i);
                }
            }
            let loss = dot(&r, &r);
            if loss >= last || loss < 1e-29 * norm {
                break;
            }
            last = loss;
            let delta = solve(&mut jac, &r)?;
            axpy(1., &delta[..size], &mut b);
            let mut q = size;
            for wave in &mut self.waves {
                wave.v.k += delta[q];
                q += 1;
                if let Some(t) = &mut wave.u {
                    t.k += delta[q];
                    q += 1;
                }
            }
        }
        Some(b)
    }

    fn emit(&self, b: &[f64]) -> Option<Expr> {
        let size = median(&self.y.iter().map(|y| y.abs()).collect::<Vec<_>>());
        let trend = self.x.cols() + 1;
        finish(self.x, self.y, size, |num| {
            let mut law = Expr::zero();
            let mut j = trend;
            for w in &self.waves {
                let mut phase = num(w.v.k) * w.v.axis.map.expr();
                if let Some(t) = w.u {
                    phase = phase + num(t.k) * t.axis.map.expr();
                }
                for h in (0..w.width()).step_by(2) {
                    let factor = if h == 0 { 1. } else { max_abs(&w.g.t) };
                    let tiny = |v: f64| if v.abs() * factor < 1e-12 * size { Expr::zero() } else { num(v) };
                    let line = tiny(b[j]) * phase.sin() + tiny(b[j + 1]) * phase.cos();
                    law = law + if h == 0 { line } else { w.g.map.expr() * line };
                    j += 2;
                }
            }
            with_trend(law, self.x, &b[..trend], size, num)
        })
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(2..=6).contains(&d) || n < 128 || n != y.len() || !all_finite(y) {
        return None;
    }
    let axes = dictionary(x);
    separate(x, y, &axes).or_else(|| detector::recover(x, y, &axes))
}

fn separate(x: &Mat, y: &[f64], axes: &[Channel]) -> Option<Expr> {
    let n = y.len();
    let mut model = Model { x, y, waves: Vec::new() };
    let mut e = vec![0.; n];
    let total = dot(y, y);
    let rows: Vec<_> = (0..n).collect();
    let mut b = model.refine(&rows, &axes[0])?;
    loop {
        let mut row = vec![0.; b.len()];
        for (i, r) in e.iter_mut().enumerate() {
            model.design(i, &mut row);
            *r = y[i] - dot(&row, &b);
        }
        let loss = dot(&e, &e);
        if loss < 1e-18 * total {
            if model.waves.is_empty() {
                return None;
            }
            if loss > 1e-28 * total {
                b = model.refine(&rows, &axes[0])?;
            }
            return model.emit(&b);
        }
        if !loss.is_normal() {
            return None;
        }
        if !model.waves.is_empty()
            && let Some(law) = warp::recover(&model, &e, loss).or_else(|| gradient::recover(&model, axes, &b, &e))
        {
            return Some(law);
        }
        if model.waves.len() == 2 {
            return None;
        }
        let mut g = &axes[0];
        let mut spread = g.spread(&e);
        let sampling = 1. / (n as f64).sqrt();
        let mut best = (1. + 2. * sampling) * spread;
        for a in &axes[1..] {
            let score = a.spread(&e);
            let rank = if matches!(a.map, Map::Power(Atom::Axis(_) | Atom::Inverse(_))) { score * (1. + sampling) } else { score };
            if rank > best {
                best = rank;
                spread = score;
                g = a;
            }
        }
        if spread < 0.45 {
            return None;
        }
        let raw = Trace { g: &axes[0], z: &e, h: &axes[0].t };
        let seed = if matches!(g.map, Map::Unit) {
            raw.seed(&axes[1..], spread, None)?
        } else {
            let (z, h) = Trace::profile(x, &e, g)?;
            Trace { g, z: &z, h: &h }.seed(&axes[1..], spread, Some(raw))?
        };
        model.waves.push(seed.wave);
        b = model.refine(&seed.rows, seed.wave.g)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(law: &str) {
        let draw = |seed, width: f64| Mat::from_vec(400, 4, Generator::new(seed).uniform_vec(-width, width, 1600));
        let truth = parse(law).unwrap();
        let x = draw(311, 7.3);
        let mut y = Columns::new(&x).eval(&truth);
        let fitted = propose(&x, &y).unwrap_or_else(|| panic!("lost {law}"));
        let test = Columns::new(&draw(776, 11.7));
        let error = fvu(&test.eval(&fitted), &test.eval(&truth)).unwrap();
        assert!(error < 1e-17, "{fitted}, FVU {error}");
        y[102] += 0.31;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn overlapping_modulation_and_transformed_phases() {
        transfer("-1.42+0.29*x3+(1.8*x0+0.32)*sin(2.84*x2+4.71*sqrt(abs(x0))+0.26)+1.16*cos(1.37*x3-0.2)");
        transfer("-2.4*x3*x1*cos(2.36*x1-31.7*x0*x0+0.62)");
        transfer("x0*sin(1.6*x2*x3-3.1*log(abs(x0)))+0.46*cos(2.4*x1-0.65*x3)");
    }

    #[test]
    fn pole_units_and_interfering_sidebands() {
        transfer("-2.11*x2+0.43+2.7*cos(0.39*x1/x0-0.15)/x3");
        transfer("3.3*sin(1.43*x2)*cos(3.21*x0)");
    }

    #[test]
    fn a_rational_residue_does_not_detune_the_clock() {
        transfer("1.37*x1+0.012/(1.3+0.054*x0-0.007*x0*x2)+0.87*sin(8.7*x2+0.23)");
        transfer("-3.7*x3+0.053/(18+x2-0.13/(x0-12))+0.19/(x0-11)+1.2*cos(5.3*x0+0.8)");
    }

    #[test]
    fn independent_deformations_of_interacting_clocks() {
        transfer("1.1*x1-1.6*sin(3.15*x0-0.007*x2**2+0.013*x0*x1-0.31)+1.4*cos(2.84*x1+0.014*x2*x3-0.28)");
        transfer("1.3*x0+2.42*sin(0.91*x1**2+3.1*x0)+0.41*cos(0.87*x1**2-2.33*x0)+0.71/(3.1+0.12*x0+0.017*x1**2+0.001*x0*x1**2)");
    }

    #[test]
    fn shared_sideband_coordinates_and_changing_signs() {
        transfer("(1.7+1.24*sin(2.11*x2-1.47*x1+0.011*x2*x1+0.42))*(1.54+1.03*sin(2.71*x1+0.004*x0**2))");
        transfer("2.47*sin(2.25*x3+0.01*x0*x1+0.013*x3**2+0.28)*(x0-0.18)+1.39*x2*cos(3.1*x1-0.009*x1*x3-0.2)");
    }

    #[test]
    fn a_new_cubic_direction_survives_extrapolation() {
        transfer("1.37*cos(1.59*x0-0.007*x1*x2+0.0014*x1**3)+0.87*sin(2.42*x2+0.006*x0*x1-0.001*x0*x1*x3)");
    }
}
