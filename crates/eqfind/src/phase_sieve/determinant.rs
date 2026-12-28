//! When the flat part of a stationary phase is narrower than the sampling
//! mesh, most of the largest readings belong to *other* turns. Instead
//! invert four nearby readings. Remove the affine coordinate by divided
//! differences: the remaining two-vector and a sampled clock must be
//! parallel. Each change of orientation brackets a continuous frequency.
//! No winding numbers are needed for the unbounded part of the trace.
use super::{AMP, Atom, BIAS, Clock, Expr, Phase, RATE, Readout, Row, TAU, Wave};
use std::array::from_fn;

const M: usize = 14;
const W: usize = 24;
const STEPS: usize = 48;
const STEP: f64 = 0.75;

// Value, first derivative and half the second derivative in grid units.
#[derive(Clone, Copy, Default)]
struct Tick {
    v: f64,
    d: f64,
    dd: f64,
}

// Store the coefficients in the evaluation order of the Hermite form.
// The clock's cells are shared by every choice of pivots, signs and lifts.
#[derive(Clone, Copy, Default)]
struct Cell {
    start: f64,
    delta: f64,
    m: f64,
    q: f64,
    a: f64,
    b: f64,
}

impl Cell {
    fn at(self, t: f64) -> f64 {
        let core = self.start + t * (self.delta + (1. - t) * (self.m + t * self.q));
        let s = t * (1. - t);
        core + s * s * (self.a + t * self.b)
    }

    // Newton uses the derivative of the cubic part of the interpolant.
    fn derivative(self, t: f64) -> f64 {
        self.delta + (1. - 2. * t) * (self.m + t * self.q) + t * (1. - t) * self.q
    }
}

impl Tick {
    fn cell(self, r: Self) -> Cell {
        let delta = r.v - self.v;
        let m = self.d - delta;
        let a = self.dd - (3. * delta - 2. * self.d - r.d);
        let w = r.dd - (self.d + 2. * r.d - 3. * delta);
        Cell { start: self.v, delta, m, q: delta - r.d - m, a, b: w - a }
    }

    #[inline(always)]
    fn zeros(self, r: Self) -> [f64; 2] {
        let none = [f64::NAN; 2];
        let cell = self.cell(r);
        let solve = |mut t: f64| {
            for _ in 0..3 {
                t -= cell.at(t) / cell.derivative(t);
            }
            t
        };
        if self.v * r.v <= 0. {
            return [solve(-self.v / cell.delta), f64::NAN];
        }
        // Two crossings in a cell need not produce a sign change. Use
        // the stationary point of the cubic interpolant to separate them.
        if self.d * r.d >= 0. || self.v * self.d >= 0. {
            return none;
        }
        let mut t = self.d / (self.d - r.d);
        let curvature = 2. * (cell.q - cell.m) - 6. * cell.q * t;
        t -= cell.derivative(t) / curvature;
        let peak = cell.at(t);
        if peak * self.v > 0. {
            return none;
        }
        let half = (-2. * peak / curvature).sqrt();
        [solve(t - half), solve(t + half)]
    }

    fn remove(self, start: Self, end: Self, t: f64) -> Self {
        Self { v: self.v - start.v - t * (end.v - start.v), d: self.d - start.d - t * (end.d - start.d), dd: self.dd - start.dd - t * (end.dd - start.dd) }
    }
}

struct Strip<'a> {
    x: [f64; W],
    theta: [f64; W],
    grid: &'a [[Tick; W]],
    cells: &'a [[Cell; W]],
    phase: Phase,
    peak: f64,
}

struct Pivots {
    ids: [usize; 4],
    width: f64,
    a: f64,
    b: f64,
    values: [[f64; STEPS]; 2],
    slopes: [[f64; STEPS]; 2],
    accel: [[f64; STEPS]; 2],
}

impl Pivots {
    fn new(grid: &[[Tick; W]], ids: [usize; 4], width: f64, a: f64, b: f64) -> Self {
        let [i, j, k, l] = ids;
        let mut frame = Self { ids, width, a, b, values: [[0.; STEPS]; 2], slopes: [[0.; STEPS]; 2], accel: [[0.; STEPS]; 2] };
        for (t, g) in grid[1..].iter().enumerate() {
            for (p, r) in [g[j].remove(g[i], g[l], a), g[k].remove(g[i], g[l], b)].into_iter().enumerate() {
                frame.values[p][t] = r.v;
                frame.slopes[p][t] = r.d;
                frame.accel[p][t] = r.dd;
            }
        }
        frame
    }

    fn roots(&self, u: f64, z: f64, points: &mut [(usize, f64); 2 * STEPS]) -> usize {
        // The cubic Bernstein controls only need values and slopes. Scan
        // them in parallel, then form the quintics for bracketed cells.
        let project = |r: &[[f64; STEPS]; 2], t: usize| z * r[0][t] - u * r[1][t];
        let v: [f64; STEPS] = from_fn(|t| project(&self.values, t));
        let d: [f64; STEPS] = from_fn(|t| project(&self.slopes, t));
        let mut active = 0u64;
        for t in 0..STEPS - 1 {
            let q = v[t];
            let r = v[t + 1];
            let same = (q * r > 0.) & (q * (3. * q + d[t]) > 0.) & (q * (3. * r - d[t + 1]) > 0.);
            active |= u64::from(!same) << t;
        }
        let tick = |t: usize| Tick { v: v[t], d: d[t], dd: project(&self.accel, t) };
        let mut n = 0;
        while active != 0 {
            let left = active.trailing_zeros() as usize;
            active &= active - 1;
            for t in tick(left).zeros(tick(left + 1)) {
                if (0. ..=1.).contains(&t) {
                    // The determinant starts at grid tick one.
                    points[n] = (left + 1, t);
                    n += 1;
                }
            }
        }
        n
    }
}

impl Strip<'_> {
    fn sweep(&self, data: &Readout, adjacent: bool) -> Option<Expr> {
        // Each cell has at most two crossings. The buffer is reused for
        // every lift; only its prefix contains the current roots.
        let mut points = [(0, 0.); 2 * STEPS];
        let root = |t: f64| match self.phase.power {
            2 => t.sqrt(),
            3 => t.cbrt(),
            4 => t.sqrt().sqrt(),
            _ => unreachable!(),
        };
        let lift: [[f64; 2]; M] = from_fn(|i| [root(TAU * self.theta[i]), root(TAU * (1. - self.theta[i]))]);
        for l in 3..M {
            for i in 0..l - 2 {
                let width = self.x[l] - self.x[i];
                if width.abs() < 1e-8 {
                    continue;
                }
                for k in i + 2..l {
                    for j in i + 1..k {
                        let a = (self.x[j] - self.x[i]) / width;
                        let b = (self.x[k] - self.x[i]) / width;
                        let ids = [i, j, k, l];
                        let frame = Pivots::new(self.grid, ids, width, a, b);
                        // One sample can lie just past a fold. A simultaneous
                        // reflection of all four roots is immaterial.
                        for branch in if adjacent { 1..5 } else { 0..1 } {
                            if branch != 0 && self.theta[ids[branch - 1]] < 0.25 {
                                continue;
                            }
                            let r: [f64; 4] = from_fn(|u| lift[ids[u]][usize::from(u + 1 == branch)]);
                            for mask in 0..8 {
                                let v = from_fn(|u| if (1 << u) & mask == 0 { r[u] } else { -r[u] });
                                if let Some(e) = self.crossings(data, &frame, v, &mut points) {
                                    return Some(e);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn crossings(&self, data: &Readout, frame: &Pivots, v: [f64; 4], points: &mut [(usize, f64); 2 * STEPS]) -> Option<Expr> {
        let Pivots { ids: [i, j, k, l], width, a, b, .. } = *frame;
        let u = v[1] - v[0] - a * (v[3] - v[0]);
        let z = v[2] - v[0] - b * (v[3] - v[0]);
        let n = frame.roots(u, z, points);
        let (pivot, target, ratio) = if u.abs() > z.abs() { (j, u, a) } else { (k, z, b) };
        let ignored = frame.ids.into_iter().fold(0u32, |mask, r| mask | (1 << r));
        // Interleave independent interpolations and divisions. Only the
        // populated lanes enter the witness scan, in original root order.
        const LANES: usize = 4;
        for base in (0..n).step_by(LANES) {
            let mut candidates = [(0., 0., 0., false); LANES];
            for lane in 0..LANES {
                let (tick, t) = points[base + lane];
                let val = |r: usize| self.cells[tick][r].at(t);
                let start = val(i);
                let end = val(l) - start;
                let c = target / (val(pivot) - start - ratio * end);
                let slope = (v[3] - v[0] - c * end) / width;
                let origin = v[0] - slope * self.x[i] - c * start;
                let pass = (c.abs() < 32.) & (origin.abs() < 32.) & (slope.abs() >= 1.) & (slope.abs() < 1024.);
                candidates[lane] = (origin, slope, c, pass);
            }
            for lane in 0..LANES.min(n - base) {
                let (origin, slope, c, pass) = candidates[lane];
                if !pass {
                    continue;
                }
                let (tick, t) = points[base + lane];
                // Extra samples need only fall in the same angular basin,
                // not in the same turn as a pivot. Permit proportionally
                // more interpolation error as the winding grows.
                let mut count = 0;
                for r in 0..W {
                    if ignored & (1 << r) != 0 {
                        continue;
                    }
                    let s = origin + slope * self.x[r] + c * self.cells[tick][r].at(t);
                    let turns = match self.phase.power {
                        2 => s * s,
                        3 => s * s * s,
                        _ => (s * s) * (s * s),
                    } / TAU;
                    if turns.abs() > 10. {
                        continue;
                    }
                    if ((turns - turns.round_ties_even()).abs() - self.theta[r]).abs() > 0.012 + 0.025 * turns.abs() {
                        count = 0;
                        break;
                    }
                    count += 1;
                }
                if count >= 3
                    && let Some(law) = self.refine(data, origin, slope, c, (tick as f64 + t) * STEP)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    #[cold]
    fn refine(&self, data: &Readout, origin: f64, slope: f64, c: f64, rate: f64) -> Option<Expr> {
        let clock = self.phase.clock?;
        let mut params = data.initial;
        params[0] = origin;
        params[1] = slope / self.phase.basis[0].span;
        params[2] = c;
        params[AMP] = self.peak;
        params[BIAS] = 0.;
        params[RATE] = rate / clock.axis.span;
        let mut nearby = [Row { id: 0, cost: f64::INFINITY, v: [0.; 3] }; 8];
        for (id, row) in data.x.row_iter().enumerate() {
            let x = origin + params[1] * self.phase.basis[0].value(row);
            if x.abs() > nearby[7].cost + c.abs() {
                continue;
            }
            let v = params[RATE] * clock.axis.value(row);
            let cost = (x + c * if clock.op == Wave::Sin { v.sin() } else { v.cos() }).abs();
            if cost < nearby[7].cost {
                let at = nearby.partition_point(|r| r.cost < cost);
                nearby[at..].rotate_right(1);
                nearby[at] = Row { id, cost, v: [0.; 3] };
            }
        }
        data.fit(self.phase, &nearby, params)
    }
}

// When every reading admits the same short gain, the inverse ordinates
// carry more information than their arcsines. A pure stationary power
// lands on a sparse subset of the representable arguments. Check small
// readings (few aliases) before opening thousands of frequency cells.
fn stationary(y: &[f64], peak: f64, rows: &mut [Row]) -> bool {
    let Some(g) = crate::winding_rank::exact_gain(y, peak) else { return true };
    for (i, r) in rows.iter_mut().enumerate() {
        r.id = i;
    }
    rows.select_nth_unstable_by_key(W, |r| y[r.id].abs().to_bits());
    let mut candidates = Vec::new();
    for amp in [g, -g] {
        let mut hits = [0usize; 3];
        for (j, r) in rows[..W].iter().enumerate() {
            let t = y[r.id] / amp;
            candidates.clear();
            for v in [t, t.next_up(), t.next_down()] {
                if v * amp == y[r.id] {
                    crate::winding_rank::ranged(v, eqfind_core::Fun::Cos, &mut candidates, 0..46);
                }
            }
            for p in 2..=4 {
                if candidates.iter().any(|t| powered(t.abs(), p)) {
                    hits[p as usize - 2] += 1;
                }
            }
            let most = *hits.iter().max().unwrap();
            if most >= W - W / 6 {
                return true;
            }
            if j + 1 - most > W / 6 {
                break;
            }
        }
    }
    false
}
fn powered(t: f64, p: i32) -> bool {
    let g = if p == 2 {
        t.sqrt()
    } else if p == 3 {
        t.cbrt()
    } else {
        t.sqrt().sqrt()
    };
    [g, g.next_up(), g.next_down()].into_iter().any(|a| a.powi(p) == t || a.powf(p as f64) == t)
}

pub(super) fn recover(data: &Readout, axes: &[Atom], rows: &mut [Row]) -> Option<Expr> {
    let peak = data.t.iter().fold(0f64, |m, v| m.max(v.abs()));
    if !stationary(data.t, peak, rows) {
        return None;
    }
    let mut grid = vec![[Tick::default(); W]; STEPS + 1];
    let mut cells = vec![[Cell::default(); W]; STEPS];
    for adjacent in [false, true] {
        if adjacent && axes.len() > 2 {
            break;
        }
        for &base in axes {
            // A strip can straddle the origin or lie entirely on one side.
            for sign in [-1., 1., 0.] {
                let mut n = 0;
                for (i, row) in data.x.row_iter().enumerate() {
                    let x = base.value(row) / base.span;
                    if sign * x >= 0. {
                        rows[n] = Row { id: i, cost: x.abs(), v: [0.; 3] };
                        n += 1;
                    }
                }
                if n < W {
                    continue;
                }
                if n > W {
                    rows[..n].select_nth_unstable_by_key(W, |r| r.cost.to_bits());
                }
                rows[..W].sort_unstable_by_key(|r| r.cost.to_bits());
                if sign == 0. {
                    rows[..M].sort_unstable_by(|a, b| base.value(data.x.row(a.id)).total_cmp(&base.value(data.x.row(b.id))));
                }
                let x = from_fn(|i| base.value(data.x.row(rows[i].id)) / base.span);
                for &axis in axes {
                    if axis.axes == base.axes {
                        continue;
                    }
                    let freq: [f64; W] = from_fn(|r| STEP * axis.value(data.x.row(rows[r].id)) / axis.span);
                    for op in [Wave::Sin, Wave::Cos] {
                        for (tick, g) in grid.iter_mut().enumerate() {
                            for (dst, &v) in g.iter_mut().zip(&freq) {
                                let (s, c) = (tick as f64 * v).sin_cos();
                                let (f, df) = op.value(s, c);
                                *dst = Tick { v: f, d: v * df, dd: -0.5 * v * v * f };
                            }
                        }
                        for (row, pair) in cells.iter_mut().zip(grid.windows(2)) {
                            *row = from_fn(|r| pair[0][r].cell(pair[1][r]));
                        }
                        for height in [peak, -peak] {
                            let theta = from_fn(|r| (data.t[rows[r].id] / height).clamp(-1., 1.).acos() / TAU);
                            for power in 2..=if adjacent { 3 } else { 4 } {
                                let phase = Phase { basis: [base, Atom::ONE, Atom::ONE], size: 2, clock: Some(Clock { axis, op, order: 1 }), power };
                                if let Some(e) = (Strip { x, theta, grid: &grid, cells: &cells, phase, peak: height }).sweep(data, adjacent) {
                                    return Some(e);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}
