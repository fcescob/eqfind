use std::ops::RangeInclusive;

use eqfind_core::linalg::eigh;
use eqfind_core::schedule::Schedule;
use eqfind_core::{Fun, Mat};
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::hidden_number::{Link, half_power};
use crate::two_numbers::{Factor, REACH, ROWS, Relation, Response, STEP, Table, Term, Vector, dot};

const RANK: usize = 12;
type Direction = [f64; RANK];
type Short = [f32; RANK];
const PLAIN: usize = 5;
const LINKED: usize = 4;
pub(super) const LONGEST: usize = 4;
const GAP: f64 = 0.16;
const PACE: f64 = 2.;
const TURN: f64 = 0.3;
const SPLITS: usize = 14;
const PIECE: usize = 4;
const LANES: usize = 16;
const NOTHING: f64 = 1e-14;
const CLOSER: f64 = 0.5;
const LEAST: f64 = 0.03;
const MET: f64 = 2e-8;
const SAME: f64 = 1e-10;
const STILL: f64 = 0.1;
const SURE: f64 = 5e-4;

#[derive(Clone, Copy)]
struct Curve {
    link: Link,
    power: i128,
    column: usize,
    response: Response,
}

pub(super) struct Cloud {
    step: i128,
    curves: Vec<Curve>,
    bases: Vec<(Vector, Vector)>,
    points: Vec<(usize, f64, Vector, Vector)>,
    plain: Vec<(Term, Vector)>,
}

pub(super) fn clouds(table: &Table) -> Vec<Cloud> {
    [1, 2, 4].map(|step| Cloud::new(table, step)).into()
}

impl Cloud {
    fn new(table: &Table, step: i128) -> Cloud {
        let respond = |r: Response, y: f64| match r {
            Response::Absent => 1.,
            Response::Whole => y,
            Response::LessOne => y - 1.,
        };
        let vector = |f: &dyn Fn(f64, f64) -> f64| -> Vector { table.rows.map(|(x, y)| f(x, y)) };
        let mut plain: Vec<(Term, Vector)> = Vec::new();
        for response in [Response::Absent, Response::Whole] {
            for power in 0..PLAIN {
                let column = vector(&|x, y| half_power(x, step * power as i128) * respond(response, y));
                plain.push((Term { power, response, factor: Factor::One }, column));
            }
        }
        let peak = |c: &Vector| c.iter().fold(f64::MIN_POSITIVE, |p, v| p.max(v.abs()));
        let peaks: Vec<f64> = plain.iter().map(|(_, c)| peak(c)).collect();
        let scale: Vector = std::array::from_fn(|i| plain.iter().zip(&peaks).map(|((_, c), p)| (c[i] / p).powi(2)).sum::<f64>().sqrt().recip());
        for (_, column) in &mut plain {
            column.iter_mut().zip(&scale).for_each(|(v, s)| *v *= s);
            let size = dot(column, column).sqrt().max(f64::MIN_POSITIVE);
            column.iter_mut().for_each(|v| *v /= size);
        }
        let (mut curves, mut bases, mut points) = (Vec::new(), Vec::new(), Vec::new());
        for link in [Link::Fun(Fun::Log), Link::Fun(Fun::Asinh), Link::Fun(Fun::Exp), Link::Fun(Fun::Atan), Link::Root] {
            for power in [step, 2 * step, -step] {
                if link == Link::Fun(Fun::Atan) && power < 0 {
                    continue;
                }
                let argument = vector(&|x, _| half_power(x / table.middle, power));
                let end = if link == Link::Fun(Fun::Exp) { REACH - 1. } else { REACH };
                for response in [Response::Absent, Response::Whole, Response::LessOne] {
                    for column in 0..LINKED {
                        let mut base = vector(&|x, y| half_power(x, step * column as i128) * respond(response, y));
                        base.iter_mut().zip(&scale).for_each(|(v, s)| *v *= s);
                        let size = dot(&base, &base).sqrt().max(f64::MIN_POSITIVE);
                        base.iter_mut().for_each(|v| *v /= size);
                        for k in 0..=((end + REACH) / STEP) as usize {
                            let at = -REACH + STEP * k as f64;
                            let (value, slope) = follow(link, &base, &argument, at);
                            let size = dot(&value, &value).sqrt();
                            if size > 0. && size.is_finite() {
                                points.push((curves.len(), at, value.map(|v| v / size), slope.map(|v| v / size)));
                            }
                        }
                        curves.push(Curve { link, power, column, response });
                        bases.push((base, argument));
                    }
                }
            }
        }
        Cloud { step, curves, bases, points, plain }
    }

    fn meet(&self, table: &Table, chosen: &[usize]) -> Vec<Relation> {
        let Some(frame) = Frame::new(self, chosen) else { return Vec::new() };
        let correction =
            [Response::Absent, Response::Whole].iter().all(|r| chosen.iter().any(|&j| self.plain[j].0.power == 0 && self.plain[j].0.response == *r));
        let mut arcs = frame.arcs(self, correction);
        let lowest = chosen.iter().any(|&j| self.plain[j].0.power == 0);
        let read = chosen.iter().any(|&j| self.plain[j].0.response != Response::Absent);
        let lawful =
            |a: &Curve, b: &Curve| (lowest || a.column == 0 || b.column == 0) && (read || a.response != Response::Absent || b.response != Response::Absent);
        let mut seen = FxHashSet::default();
        let mut found = Vec::new();
        let mut firsts = arcs.len();
        if chosen.len() == LONGEST {
            arcs.sort_by_key(|a| self.curves[a.curve].response != Response::LessOne);
            firsts = arcs.partition_point(|a| self.curves[a.curve].response == Response::LessOne);
        }
        let balls: Vec<Bundle<LANES>> = arcs.chunks(LANES).map(|arcs| Bundle::new(arcs.iter().map(|a| (a.center, a.radius)))).collect();
        for (n, one) in arcs.iter().enumerate().take(firsts) {
            for (a, (direction, reach)) in one.points.iter().zip(&one.shorts) {
                for (m, ball) in balls.iter().enumerate().skip(n / LANES) {
                    for two in bits(ball.near(direction, *reach)).map(|i| m * LANES + i).filter(|k| *k >= n).filter_map(|k| arcs.get(k)) {
                        if !lawful(&self.curves[one.curve], &self.curves[two.curve]) {
                            continue;
                        }
                        for b in bits(two.bundle.near(direction, *reach)).filter_map(|i| two.points.get(i)) {
                            let same = one.curve == two.curve;
                            if (a.still && b.still) || (same && b.order < a.order + 3) {
                                continue;
                            }
                            let Some(at) = frame.approach(self, (one.curve, a), (two.curve, b)) else { continue };
                            let place = (one.curve, two.curve, at.map(|t| (t * 1e3).round() as i64));
                            if (same && (at[0] - at[1]).abs() < 0.1 * STEP) || !seen.insert(place) {
                                continue;
                            }
                            let mut relation = self.relation(chosen, [one.curve, two.curve], at);
                            if relation.polish(table) {
                                found.push(relation);
                            }
                        }
                    }
                }
            }
        }
        found
    }

    fn relation(&self, chosen: &[usize], curves: [usize; 2], at: [f64; 2]) -> Relation {
        let linked = [0, 1].map(|k| {
            let Curve { link, power, column, response } = self.curves[curves[k]];
            Term { power: column, response, factor: Factor::Single(link, power, k) }
        });
        Relation::between(self.step, chosen.iter().map(|&j| self.plain[j].0).chain(linked).collect(), at)
    }
}

fn bits(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let i = mask.trailing_zeros() as usize;
        mask &= mask.wrapping_sub(1);
        (i < 32).then_some(i)
    })
}

fn follow(link: Link, base: &Vector, argument: &Vector, at: f64) -> (Vector, Vector) {
    let h = at.exp();
    let u = argument.map(|a| h * a);
    // Dispatch once per vector so the slope and the value can share work.
    let (value, slope) = match link {
        Link::Fun(Fun::Log) => (u.map(f64::ln_1p), u.map(|t| t / (1. + t))),
        Link::Fun(Fun::Exp) => {
            let value = u.map(|t| (-t).exp());
            (value, std::array::from_fn(|i| -u[i] * value[i]))
        }
        Link::Fun(Fun::Asinh) => (u.map(f64::asinh), u.map(|t| t / (1. + t * t).sqrt())),
        Link::Fun(Fun::Atan) => (u.map(f64::atan), u.map(|t| t / (1. + t * t))),
        Link::Root => {
            let value = u.map(|t| (1. + t).sqrt());
            (value, std::array::from_fn(|i| 0.5 * u[i] / value[i]))
        }
        _ => (u.map(|t| link.at(t)), [f64::NAN; ROWS]),
    };
    (std::array::from_fn(|i| base[i] * value[i]), std::array::from_fn(|i| base[i] * slope[i]))
}

fn inner(a: &Direction, b: &Direction) -> f64 {
    let mut lanes = [0.; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for k in 0..4 {
            lanes[k] += a[k] * b[k];
        }
    }
    lanes[0] + lanes[1] + (lanes[2] + lanes[3])
}

struct Bundle<const N: usize> {
    directions: [[f32; N]; RANK],
    reach: [f32; N],
}

impl<const N: usize> Bundle<N> {
    fn new(items: impl Iterator<Item = (Short, f32)>) -> Bundle<N> {
        let mut bundle = Bundle { directions: [[0.; N]; RANK], reach: [0.; N] };
        for (i, (direction, reach)) in items.enumerate() {
            bundle.reach[i] = reach;
            (0..RANK).for_each(|k| bundle.directions[k][i] = direction[k]);
        }
        bundle
    }

    fn near(&self, direction: &Short, reach: f32) -> u32 {
        let mut along = [0_f32; N];
        for (a, b) in direction.iter().zip(&self.directions) {
            for i in 0..N {
                along[i] += a * b[i];
            }
        }
        let mut near = 0;
        for i in 0..N {
            let most = reach + self.reach[i];
            near |= u32::from(2. - 2. * along[i].abs() <= most * most) << i;
        }
        near
    }
}

struct Heading {
    at: f64,
    size: f64,
    direction: Direction,
    slope: Direction,
}

impl Heading {
    fn apart(&self, other: &Heading) -> f64 {
        (2. - 2. * inner(&self.direction, &other.direction)).max(0.).sqrt()
    }
}

struct Point {
    at: f64,
    order: usize,
    span: f64,
    direction: Direction,
    slope: Direction,
    speed: f64,
    bend: Direction,
    rough: f64,
    turn: f64,
    still: bool,
}

impl Point {
    fn along(&self, step: f64) -> (Direction, Direction) {
        (
            std::array::from_fn(|k| self.direction[k] + step * (self.slope[k] + step * self.bend[k])),
            std::array::from_fn(|k| self.slope[k] + 2. * step * self.bend[k]),
        )
    }
}

struct Arc {
    curve: usize,
    center: Short,
    radius: f32,
    points: Vec<Point>,
    bundle: Bundle<PIECE>,
    shorts: Vec<(Short, f32)>,
}

struct Frame {
    map: [Direction; ROWS],
    basis: Vec<Vector>,
}

impl Frame {
    fn new(cloud: &Cloud, chosen: &[usize]) -> Option<Frame> {
        let mut basis: Vec<Vector> = Vec::new();
        for &j in chosen {
            let left = without(&cloud.plain[j].1, &basis);
            let size = dot(&left, &left).sqrt();
            if size * size <= NOTHING {
                return None;
            }
            basis.push(left.map(|v| v / size));
        }
        let mut spread = Mat::zeros(ROWS, ROWS);
        for (_, _, value, _) in cloud.points.iter().step_by(3) {
            let left = without(value, &basis);
            let size = dot(&left, &left);
            if size > NOTHING {
                for (i, (row, a)) in spread.as_mut_slice().as_chunks_mut::<ROWS>().0.iter_mut().zip(&left).enumerate() {
                    row[..=i].iter_mut().zip(&left).for_each(|(s, b)| *s += a * b / size);
                }
            }
        }
        for i in 0..ROWS {
            for j in 0..i {
                spread[(j, i)] = spread[(i, j)];
            }
        }
        let (values, vectors) = eigh(&spread).ok()?;
        let top = values[ROWS - 1];
        let axes: [Vector; RANK] = std::array::from_fn(|k| {
            let (value, column) = (values[ROWS - 1 - k], ROWS - 1 - k);
            let unit = if value > 1e-13 * top { value.sqrt().recip() } else { 0. };
            without(&std::array::from_fn(|i| vectors[(i, column)]), &basis).map(|v| v * unit)
        });
        Some(Frame { map: std::array::from_fn(|i| std::array::from_fn(|k| axes[k][i])), basis })
    }

    fn turn(&self, at: f64, value: &Vector, slope: &Vector) -> Heading {
        let (mut direction, mut turned) = ([0.; RANK], [0.; RANK]);
        for ((axes, v), s) in self.map.iter().zip(value).zip(slope) {
            for k in 0..RANK {
                direction[k] += axes[k] * v;
                turned[k] += axes[k] * s;
            }
        }
        let size = inner(&direction, &direction).sqrt();
        let direction = direction.map(|v| v / size);
        let slope = turned.map(|v| v / size);
        let along = inner(&slope, &direction);
        Heading { at, size, direction, slope: std::array::from_fn(|k| slope[k] - along * direction[k]) }
    }

    fn turn_at(&self, cloud: &Cloud, curve: usize, at: f64) -> Heading {
        let (base, argument) = &cloud.bases[curve];
        let (value, slope) = follow(cloud.curves[curve].link, base, argument, at);
        self.turn(at, &value, &slope)
    }

    fn fill(&self, cloud: &Cloud, curve: usize, to: Heading, splits: usize, path: &mut Vec<Heading>) {
        if let Some(from) = path.last()
            && splits > 0
            && from.apart(&to) > TURN
        {
            let at = from.at + (to.at - from.at) * from.size / (from.size + to.size);
            let middle = self.turn_at(cloud, curve, at);
            if at > from.at && at < to.at && middle.size > 0. {
                self.fill(cloud, curve, middle, splits - 1, path);
                self.fill(cloud, curve, to, splits - 1, path);
                return;
            }
        }
        path.push(to);
    }

    fn arcs(&self, cloud: &Cloud, correction: bool) -> Vec<Arc> {
        let mut arcs = Vec::new();
        let mut path = Vec::<Heading>::new();
        let mut kept = Vec::<usize>::new();
        for points in cloud.points.chunk_by(|a, b| a.0 == b.0) {
            let curve = points[0].0;
            if !correction && cloud.curves[curve].response == Response::LessOne {
                continue;
            }
            path.clear();
            for (_, at, value, slope) in points {
                if 1. - self.basis.iter().map(|q| dot(q, value).powi(2)).sum::<f64>() > NOTHING {
                    let to = self.turn(*at, value, slope);
                    if to.size > 0. && to.size.is_finite() {
                        self.fill(cloud, curve, to, SPLITS, &mut path);
                    }
                }
            }
            let last = path.len();
            kept.clear();
            for (order, to) in path.iter().enumerate() {
                if kept.last().is_none_or(|&from| path[from].apart(to) >= GAP || to.at - path[from].at >= PACE || order + 1 == last) {
                    kept.push(order);
                }
            }
            let mut all = (0..kept.len()).map(|k| {
                let order = kept[k];
                let here = &path[order];
                let near = [k.saturating_sub(1), (k + 1).min(kept.len() - 1)].map(|n| &path[kept[n]]);
                let gap = near.map(|n| here.apart(n)).into_iter().fold(0., f64::max);
                let span = near.map(|n| (n.at - here.at).abs()).into_iter().fold(0., f64::max);
                let sides = near.map(|n| {
                    let step = n.at - here.at;
                    let miss = |i: usize| n.direction[i] - here.direction[i] - step * here.slope[i];
                    (step != 0.).then(|| -> Direction { std::array::from_fn(|i| miss(i) / (step * step)) })
                });
                let (bend, off): (Direction, Direction) = match sides {
                    [Some(a), Some(b)] => (std::array::from_fn(|i| 0.5 * (a[i] + b[i])), std::array::from_fn(|i| 0.5 * (a[i] - b[i]))),
                    [Some(a), None] | [None, Some(a)] => (a, a.map(|v| 0.5 * v)),
                    [None, None] => ([0.; RANK], [0.; RANK]),
                };
                let point = Point {
                    at: here.at,
                    order,
                    span: 0.75 * span,
                    bend,
                    rough: inner(&off, &off).sqrt(),
                    turn: inner(&bend, &bend).sqrt() + inner(&off, &off).sqrt(),
                    speed: inner(&here.slope, &here.slope),
                    still: inner(&here.slope, &here.slope) < STILL * STILL,
                    direction: here.direction,
                    slope: here.slope,
                };
                (point, (here.direction.map(|v| v as f32), (0.7 * gap) as f32 + 1e-3))
            });
            while all.len() != 0 {
                let (points, shorts): (Vec<Point>, Vec<(Short, f32)>) = all.by_ref().take(PIECE).unzip();
                let sum: Short = std::array::from_fn(|k| shorts.iter().map(|(p, _)| p[k]).sum());
                let size = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
                let center = sum.map(|v| v / size);
                let away = |p: &Short| p.iter().zip(&center).map(|(p, c)| (p - c).powi(2)).sum::<f32>().sqrt();
                let radius = shorts.iter().map(|(p, reach)| away(p) + reach).fold(0., f32::max);
                arcs.push(Arc { curve, center, radius, points, bundle: Bundle::new(shorts.iter().copied()), shorts });
            }
        }
        arcs
    }

    fn approach(&self, cloud: &Cloud, (one, a): (usize, &Point), (two, b): (usize, &Point)) -> Option<[f64; 2]> {
        let along = inner(&a.direction, &b.direction);
        let sign = along.signum();
        let look = Gap {
            size: 2. - 2. * along.abs(),
            first: -sign * inner(&a.slope, &b.direction),
            second: -sign * inner(&b.slope, &a.direction),
            aa: a.speed,
            ab: -sign * inner(&a.slope, &b.slope),
            bb: b.speed,
        };
        let (first, left) = look.close([a.span, b.span]);
        if left > a.turn * first[0] * first[0] + b.turn * first[1] * first[1] + SURE {
            return None;
        }
        let ((p, dp), (q, dq)) = (a.along(first[0]), b.along(first[1]));
        let gap = |a: &Direction, b: &Direction, sign: f64| -> Direction { std::array::from_fn(|k| a[k] - sign * b[k]) };
        let (second, left) = Gap::new(&gap(&p, &q, sign), &dp, &dq.map(|v| -sign * v)).close([0.5 * a.span, 0.5 * b.span]);
        let step = [first[0] + second[0], first[1] + second[1]];
        let sure = a.rough * step[0] * step[0] + b.rough * step[1] * step[1] + SURE;
        if left > sure {
            return None;
        }
        let mut at = [a.at + step[0], b.at + step[1]];
        let mut last = 3. * sure / CLOSER;
        let mut ratio = CLOSER;
        for k in 0..8 {
            let [p, q] = [self.turn_at(cloud, one, at[0]), self.turn_at(cloud, two, at[1])];
            let sign = inner(&p.direction, &q.direction).signum();
            let gap = Gap::new(&gap(&p.direction, &q.direction, sign), &p.slope, &q.slope.map(|v| -sign * v));
            let size = gap.size.sqrt();
            if size <= SAME || (size <= MET && size > CLOSER * last) {
                return Some(at);
            }
            let (step, left) = gap.close([0.5; 2]);
            if !(size <= ratio * last && (left <= CLOSER * size || size <= MET)) {
                return None;
            }
            if k > 0 {
                ratio = (size / last).max(LEAST);
            }
            last = size;
            at = [at[0] + step[0], at[1] + step[1]];
            if at.iter().any(|t| t.abs() > REACH + 1.) {
                return None;
            }
        }
        None
    }
}

fn without(v: &Vector, basis: &[Vector]) -> Vector {
    let mut left = *v;
    for q in basis {
        let f = dot(q, &left);
        left.iter_mut().zip(q).for_each(|(v, q)| *v -= f * q);
    }
    left
}

struct Gap {
    size: f64,
    first: f64,
    second: f64,
    aa: f64,
    ab: f64,
    bb: f64,
}

impl Gap {
    fn new(gap: &Direction, a: &Direction, b: &Direction) -> Gap {
        Gap { size: inner(gap, gap), first: inner(a, gap), second: inner(b, gap), aa: inner(a, a), ab: inner(a, b), bb: inner(b, b) }
    }

    fn left(&self, s: f64, t: f64) -> f64 {
        (self.size + s * (2. * self.first + s * self.aa) + t * (2. * self.second + t * self.bb + 2. * s * self.ab)).max(0.).sqrt()
    }

    fn close(&self, most: [f64; 2]) -> ([f64; 2], f64) {
        let Gap { first, second, aa, ab, bb, .. } = *self;
        let volume = aa * bb - ab * ab;
        if volume > 1e-12 * aa * bb {
            let (s, t) = ((ab * second - bb * first) / volume, (ab * first - aa * second) / volume);
            if s.abs() <= most[0] && t.abs() <= most[1] {
                return ([s, t], self.left(s, t));
            }
        }
        let along = |g: f64, s: f64, most: f64| if s > 0. { (-g / s).clamp(-most, most) } else { 0. };
        let edges = [
            [-most[0], along(second - most[0] * ab, bb, most[1])],
            [most[0], along(second + most[0] * ab, bb, most[1])],
            [along(first - most[1] * ab, aa, most[0]), -most[1]],
            [along(first + most[1] * ab, aa, most[0]), most[1]],
        ];
        edges.map(|at| (at, self.left(at[0], at[1]))).into_iter().fold(([0.; 2], f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a })
    }
}

pub(super) fn search(table: &Table, clouds: &[Cloud], sizes: RangeInclusive<usize>, schedule: Schedule) -> Vec<Relation> {
    let usual = |m: &u32| {
        let constants = (m & 1) + (m >> PLAIN & 1);
        constants >= if m.count_ones() as usize == LONGEST { 2 } else { 1 }
    };
    let sets = (1_u32..1 << (2 * PLAIN)).filter(|m| sizes.contains(&(m.count_ones() as usize))).filter(usual);
    let jobs: Vec<(&Cloud, Vec<usize>)> = sets.flat_map(|m| clouds.iter().map(move |c| (c, (0..2 * PLAIN).filter(|j| m >> j & 1 == 1).collect()))).collect();
    let meet = |(cloud, chosen): (&Cloud, Vec<usize>)| cloud.meet(table, &chosen);
    match schedule {
        Schedule::Sequential => jobs.into_iter().flat_map(meet).collect(),
        Schedule::Concurrent => jobs.into_par_iter().flat_map_iter(meet).collect(),
    }
}
