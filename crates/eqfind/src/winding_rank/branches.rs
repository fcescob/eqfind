//! Resolve multiple possible inverse readings by transport on the input
//! cloud, before any symbolic shape is proposed. A spanning tree makes the
//! bounded-variation assignment exact for that tree. Neighbour consensus
//! then ranks the observations used to infer a clock. No phase label or
//! training coordinate is stored in the returned expression.
use super::{exact_gain, neighbours, ranged};
use eqfind_core::{
    Columns, Expr, Fun, Mat, Node,
    check::{fvu, predict},
    linalg::median,
};
use std::f64::consts::PI;
const LINKS: usize = 12;
const OCTAVES: usize = u32::BITS as usize;
fn octave(x: f64) -> usize {
    (x.abs().to_bits() >> 52) as usize - 1023
}

struct Geometry {
    // Parent appears first, so traversing the vector backwards visits
    // both endpoints of every edge in elimination order.
    edges: Vec<(usize, usize)>,
    peers: Vec<[usize; LINKS]>,
}
impl Geometry {
    fn new(x: &Mat) -> Self {
        let n = x.rows();
        let columns = (0..x.cols())
            .filter_map(|j| {
                let mut u = x.col(j);
                let c = median(&u);
                let s = median(&u.iter().map(|t| (t - c).abs()).collect::<Vec<_>>());
                if !s.is_normal() {
                    return None;
                }
                for v in &mut u {
                    *v = ((*v - c) / s).asinh()
                }
                u.iter().all(|v| v.is_finite()).then_some(u)
            })
            .collect::<Vec<_>>();
        // Build the minimum spanning tree and local neighbourhoods in
        // the same scan. No quadratic distance matrix is needed.
        let mut edges = Vec::with_capacity(n);
        let mut peers = vec![[0; LINKS]; n];
        let mut order = (0..n).collect::<Vec<_>>();
        let mut costs = vec![f64::INFINITY; n];
        let mut nearer = vec![0; n];
        let mut distance = vec![0.; n];
        let mut next = 0;
        for _ in 0..n {
            let i = next;
            edges.push((i, nearer[i]));
            costs[i] = -1.;
            distance.fill(0.);
            for u in &columns {
                let v = u[i];
                for (r, d) in u.iter().zip(&mut distance) {
                    let h = r - v;
                    *d += h * h
                }
            }
            distance[i] = f64::INFINITY;
            let cmp = |&j: &usize, &k: &usize| distance[j].total_cmp(&distance[k]).then(j.cmp(&k));
            order.select_nth_unstable_by(LINKS, cmp);
            order[..LINKS].sort_unstable_by(cmp);
            peers[i].copy_from_slice(&order[..LINKS]);
            let mut best = f64::INFINITY;
            for (j, &d) in distance.iter().enumerate() {
                if costs[j] > d {
                    costs[j] = d;
                    nearer[j] = i
                }
                if costs[j] >= 0. && costs[j] < best {
                    best = costs[j];
                    next = j
                }
            }
        }
        Self { edges, peers }
    }
}
#[derive(Copy, Clone)]
struct Point {
    turn: f64,
    phase: f64,
    cost: f64,
}
struct Cloud {
    points: Vec<Point>,
    rows: Vec<usize>,
}
impl Cloud {
    fn new(y: &[f64], op: Fun, gain: f64, accept: &impl Fn(usize, f64) -> bool) -> Self {
        let mut points = Vec::new();
        let mut rows = Vec::with_capacity(y.len() + 1);
        let mut work = vec![];
        for (i, &observed) in y.iter().enumerate() {
            rows.push(points.len());
            let v = observed / gain;
            if op != Fun::Tan && v.abs() > 1. + 64. * f64::EPSILON {
                continue;
            }
            let first = match op {
                Fun::Sin => v.asin(),
                Fun::Cos => v.acos(),
                _ => v.atan(),
            };
            if let Some(t) = [first, first.next_up(), first.next_down()].into_iter().find(|&q| accept(i, op.apply(q) * gain)) {
                work.push(t)
            }
            for t in neighbours(v) {
                if (t.abs() <= 1. || op == Fun::Tan) && accept(i, t * gain) {
                    ranged(t, op, &mut work, 0..OCTAVES);
                }
            }
            work.sort_unstable_by(f64::total_cmp);
            work.dedup();
            // Measure continuity in relative units; keep the two signs
            // distinct even in the outer octaves of a rapidly growing clock.
            for phase in work.drain(..) {
                points.push(Point { turn: phase.abs().ln_1p().copysign(phase), phase, cost: 0. })
            }
        }
        rows.push(points.len());
        Self { points, rows }
    }
    fn row(&self, i: usize) -> std::ops::Range<usize> {
        self.rows[i]..self.rows[i + 1]
    }

    // The local spacing of phase samples grows with their exponent.
    // Near a zero crossing it can span many output cells. Count each
    // reading once, dividing its vote among the compatible octaves.
    fn profile(y: &[f64], rows: &[usize], op: Fun, gain: f64, accept: &impl Fn(usize, f64) -> bool) -> (f64, [f64; OCTAVES]) {
        let mut mass = [0.; OCTAVES];
        let mut trust = 0.;
        let mut steps = Vec::new();
        for &i in rows {
            let z = y[i] / gain;
            for v in neighbours(z) {
                if accept(i, v * gain) {
                    ranged(v, op, &mut steps, 0..OCTAVES)
                }
            }
            let mut bins = 0u32;
            for t in steps.drain(..) {
                bins |= 1u32 << octave(t);
            }
            if bins == 0 {
                continue;
            }
            // Low ordinates have fewer accidental images. When several
            // octaves survive, repeated aliases within one octave must not
            // make that octave more credible than another.
            let weight = 1. / (1. + 40. * z.abs());
            trust += weight;
            let share = weight / bins.count_ones() as f64;
            while bins != 0 {
                mass[bins.trailing_zeros() as usize] += share;
                bins &= bins - 1;
            }
        }
        // A two-sided geometric window lets close observations straddle
        // powers of two. Use its bounded log penalty only for inference.
        let counts = mass;
        let (mut left, mut right) = (0., 0.);
        for i in 0..OCTAVES {
            let j = OCTAVES - 1 - i;
            mass[i] += left;
            mass[j] += right;
            left = 0.68 * (left + counts[i]);
            right = 0.68 * (right + counts[j]);
        }
        let peak = mass.iter().copied().fold(0., f64::max);
        let floor = 0.1 * peak + 0.07;
        (trust + peak, mass.map(|h| 0.12 * ((peak + floor) / (h + floor)).ln()))
    }
    fn solve(&mut self, geometry: &Geometry) -> Vec<usize> {
        let n = geometry.edges.len();
        let mut offsets = vec![0; n];
        let mut choices = Vec::with_capacity(self.points.len());
        let mut sel = vec![usize::MAX; n];
        // Each message is min_s { child_cost(s) + min(c, |s-t|) }.
        // Only differences matter at the parent, so subtract the minimum.
        // A capped cost lets a phase jump through a pole without moving
        // the entire component to a different winding.
        for &(i, j) in geometry.edges.iter().rev() {
            let Some(pick) = self.row(i).min_by(|&u, &v| self.points[u].cost.total_cmp(&self.points[v].cost)) else { continue };
            sel[i] = pick;
            if i == j {
                break;
            }
            let minimum = self.points[pick].cost;
            offsets[i] = choices.len();
            for at in self.row(j) {
                let u = self.points[at].turn;
                let mut top = minimum + 1.8;
                let mut b = pick;
                for k in self.row(i) {
                    let z = &self.points[k];
                    let trial = z.cost + (u - z.turn).abs();
                    if trial < top {
                        b = k;
                        top = trial
                    }
                }
                self.points[at].cost += top - minimum;
                choices.push(b)
            }
        }
        for &(i, j) in &geometry.edges {
            if i != j && sel[i] != usize::MAX && sel[j] != usize::MAX {
                sel[i] = choices[offsets[i] + sel[j] - self.rows[j]]
            }
        }
        sel
    }
    // Rank by separation from the runner-up rather than the absolute
    // phase distance, which varies considerably across one trajectory.
    fn consensus(&self, geometry: &Geometry, mut sel: Vec<usize>) -> Vec<(usize, f64, f64)> {
        let mut next = vec![usize::MAX; sel.len()];
        let mut scored = Vec::with_capacity(sel.len());
        for pass in 0..4 {
            let mut changed = false;
            scored.clear();
            for (i, peers) in geometry.peers.iter().enumerate() {
                let mut top = f64::INFINITY;
                let mut other = f64::INFINITY;
                let mut pick = sel[i];
                for k in self.row(i) {
                    let z = self.points[k].turn;
                    let mut cost = 0.;
                    for (rank, &j) in peers.iter().enumerate() {
                        if sel[j] != usize::MAX {
                            let diff = (self.points[sel[j]].turn - z).abs();
                            cost += diff.min(1.8) * (4. / (4. + rank as f64));
                        }
                    }
                    if cost < top {
                        other = top;
                        top = cost;
                        pick = k
                    } else {
                        other = other.min(cost)
                    }
                }
                if pick != usize::MAX {
                    changed |= pick != sel[i];
                    next[i] = pick;
                    scored.push((i, self.points[pick].phase, (other - top) / (0.02 + top)));
                }
            }
            if !changed || pass == 3 {
                break;
            }
            std::mem::swap(&mut sel, &mut next);
        }
        scored
    }
}

struct Clock {
    link: Fun,
    gain: f64,
    phase: Vec<(usize, f64, f64)>,
}
impl Clock {
    fn elect(x: &Mat, y: &[f64], accept: &impl Fn(usize, f64) -> bool) -> Option<Self> {
        let peak = y.iter().map(|t| t.abs()).fold(0., f64::max);
        if !peak.is_normal() {
            return None;
        }
        let power = y.iter().map(|t| (t / peak).powi(2)).sum::<f64>() / y.len() as f64;
        let tangent = peak > 1. && power < 0.14;
        let gain = if tangent {
            let (mut c, mut s) = (0., 0.);
            for &v in y {
                c += (1. - v * v) / (1. + v * v);
                s += 2. * v / (1. + v * v)
            }
            if c.hypot(s) > 0.37 * y.len() as f64 {
                return None;
            }
            1.
        } else if !(0.18..0.82).contains(&power) {
            return None;
        } else if peak <= 1. + 64. * f64::EPSILON && peak > 0.95 {
            exact_gain(y, peak).unwrap_or(1.)
        } else {
            exact_gain(y, peak)?
        };
        let mut rows = (0..y.len()).filter(|&j| y[j].abs() <= 0.38 * gain && y[j] != 0.).collect::<Vec<_>>();
        if rows.len() > 64 {
            rows.select_nth_unstable_by(64, |&i, &j| y[i].abs().total_cmp(&y[j].abs()));
            rows.truncate(64);
        }
        let waves = if tangent { &[(Fun::Tan, 1.)][..] } else { &[(Fun::Sin, gain), (Fun::Cos, gain), (Fun::Cos, -gain)][..] };
        let mut chosen = None;
        let mut high = 0.;
        for &(link, g) in waves {
            let (likelihood, penalty) = Cloud::profile(y, &rows, link, g, accept);
            if likelihood > high {
                high = likelihood;
                chosen = Some((link, g, penalty));
            }
        }
        let (link, gain, prior) = chosen?;
        let mut cloud = Cloud::new(y, link, gain, accept);
        for p in &mut cloud.points {
            p.cost = if p.phase.abs() >= 1. { prior[octave(p.phase)] } else { prior[OCTAVES - 1] };
        }
        let geometry = Geometry::new(x);
        let selection = cloud.solve(&geometry);
        let phase = cloud.consensus(&geometry, selection);
        let votes = phase.iter().filter(|v| v.2 > 1. && v.1.abs() > PI).count();
        (votes * votes >= 2 * y.len() && phase.len() * 10 >= 9 * y.len()).then_some(Self { link, gain, phase })
    }
    fn fit(mut self, x: &Mat, y: &[f64]) -> Option<Expr> {
        // Fit only the most separated labels. Every input row is later
        // checked in the original measurement space, not in phase units.
        self.phase.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        self.phase.truncate(128);
        let rows = self.phase.iter().map(|p| p.0).collect::<Vec<_>>();
        const SEED: usize = 48;
        const SECTION: usize = 64;
        let section = std::cell::LazyCell::new(|| x.select_rows(&rows[..SECTION]));
        let u = x.select_rows(&rows);
        let train = std::cell::LazyCell::new(|| x.select_rows(&rows[..SEED]));
        let check = std::cell::LazyCell::new(|| Columns::new(&x.select_rows(&rows[SEED..])));
        let z = self.phase.iter().map(|p| p.1).collect::<Vec<_>>();
        let cols = Columns::new(x);
        for folded in [false, true].into_iter().take(1 + usize::from(self.link == Fun::Cos)) {
            let target = if folded { std::borrow::Cow::Owned(z.iter().map(|t| t * t).collect::<Vec<_>>()) } else { std::borrow::Cow::Borrowed(z.as_slice()) };
            let confirm = |candidate: Expr, threshold: f64| {
                let a = if folded { Expr::raw(Node::Pow(Expr::raw(Node::Fun(Fun::Abs, candidate)), Expr::rat(1, 2))) } else { candidate };
                let p = Expr::raw(Node::Fun(self.link, a));
                let law = if self.gain == 1. { p } else { Expr::raw(Node::Mul([Expr::float(self.gain), p].into())) };
                let v = predict(&law, &cols)?;
                (fvu(&v, y)? < threshold && v.iter().zip(y).all(|(p, y)| (p - y).abs() < 2e-6 * (self.gain.abs() + y.abs()))).then_some(law)
            };
            // A few confidently oriented labels can still be wrong. Use
            // redundant agreement across the untransformed readings to
            // identify a fractional field before starting populations.
            if !folded && let Some(e) = crate::sketches::phase_rank::fit(&u, &z, self.link == Fun::Cos, &|e| confirm(e, 1e-18)) {
                return Some(e);
            }
            let verify = |candidate| confirm(candidate, 1e-14);
            if let Some(e) = crate::contraction::propose(&u, &target)
                .and_then(&verify)
                .or_else(|| crate::sketches::rays::propose(&u, &target).and_then(&verify))
                .or_else(|| crate::forest_rank::propose(&u, &target).and_then(&verify))
                // Use a narrower set of the clearest labels for exact
                // identities. The analytical pilot never recurses into
                // branch inference, and every observation still votes.
                .or_else(|| crate::dispatch::attempt(&section, &target[..SECTION], false).and_then(|p| verify(p.expression)))
                .or_else(|| crate::sketches::loewner::propose(&u, &target).and_then(&verify))
            {
                return Some(e);
            }
            // Preserve a second set of high-confidence labels for
            // deciding which programs warrant a larger population.
            let top = &target[..SEED];
            let Some(seeds) = eqfind_reactor::sprint(&train, top, &[], 1639).ok() else { continue };
            if let Some(e) = seeds.iter().cloned().find_map(&verify) {
                return Some(e);
            }
            let plausible = seeds.iter().any(|e| {
                let Some(v) = predict(e, &check) else { return false };
                let other = &target[SEED..];
                let consistent = other.iter().zip(v).filter(|(z, p)| (**z - *p).abs() <= 0.25 * (1. + z.abs())).count();
                consistent * 2 > other.len()
            });
            if plausible
                && let Ok(models) = eqfind_reactor::follow(&train, top, &seeds, 7119)
                && let Some(e) = models.into_iter().find_map(&verify)
            {
                return Some(e);
            }
        }
        None
    }
}

/// Lift a signal obtained by reversing an earlier operation. A rounded
/// quotient can be one or more units off even when the underlying wave
/// reproduces every observed bit. Test the original measurement cell.
pub(crate) fn through(x: &Mat, y: &[f64], accept: impl Fn(usize, f64) -> bool) -> Option<Expr> {
    if y.len() < 128 || x.cols() > 9 {
        return None;
    }
    Clock::elect(x, y, &accept)?.fit(x, y)
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    through(x, y, |i, v| v == y[i])
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;
    #[test]
    fn phase_continuity_can_extend_beyond_its_measured_turns() {
        let mut rng = Generator::new(209341);
        for f in [Fun::Sin, Fun::Cos, Fun::Tan] {
            let x = Mat::from_vec(392, 1, rng.uniform_vec(0.55, 1.9, 392));
            let probe = Mat::from_vec(97, 1, rng.uniform_vec(0.4, 2.4, 97));
            let rate = rng.uniform_vec(1e3, 1e5, 1)[0];
            let sample = |s: &Mat| s.col_iter(0).map(|t| f.apply(rate * t)).collect::<Vec<_>>();
            let e = propose(&x, &sample(&x)).unwrap();
            let pred = predict(&e, &Columns::new(&probe)).unwrap();
            assert!(fvu(&pred, &sample(&probe)).unwrap() < 1e-14);
        }
    }
    #[test]
    fn reflection_is_learned_before_selecting_a_clock() {
        let mut rng = Generator::new(88102);
        let law = |t: f64| -1.573 * (425.893 * t).cos();
        let x = Mat::from_vec(384, 1, rng.uniform_vec(0.35, 3.8, 384));
        let y = x.col_iter(0).map(law).collect::<Vec<_>>();
        let model = propose(&x, &y).unwrap();
        let u = Mat::from_vec(256, 1, rng.uniform_vec(-3.1, 4.7, 256));
        let predicted = predict(&model, &Columns::new(&u)).unwrap();
        assert!(fvu(&predicted, &u.col_iter(0).map(law).collect::<Vec<_>>()).unwrap() < 1e-14);
    }
    #[test]
    fn rounding_a_product_can_displace_its_latent_phase() {
        let mut rng = Generator::new(611470);
        let x = Mat::from_vec(400, 2, rng.uniform_vec(0.25, 3.8, 800));
        let wave = |u: f64| (3947.291 * u).sin();
        let y = x.row_iter().map(|r| r[1] * wave(r[0])).collect::<Vec<_>>();
        let inferred: Vec<_> = y.iter().zip(x.col_iter(1)).map(|(z, v)| z / v).collect();
        let model = through(&x, &inferred, |i, v| x[(i, 1)] * v == y[i]).unwrap();
        let probe = Mat::from_vec(120, 2, rng.uniform_vec(-4.3, 4.1, 240));
        let pred = predict(&model, &Columns::new(&probe)).unwrap();
        let truth = probe.col_iter(0).map(wave).collect::<Vec<_>>();
        assert!(fvu(&pred, &truth).unwrap() < 1e-14);
    }
}
