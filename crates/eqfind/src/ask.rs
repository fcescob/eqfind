//! Laws of several inputs whose value can be asked for anywhere in a box.
//!
//! Rows picked by someone else rarely share the value of an input, and show no
//! slice. Rows of one's own choosing do: with all inputs but one held, many
//! laws are a quotient of short sums, or the logarithm of one, with at most
//! one hidden number,
//!
//! ```text
//! y (C(x) + D(x) g(h x^p)) = A(x) + B(x) g(h x^p)
//! ```
//!
//! and the terms are the same on every slice. Only the weights move, and
//! sometimes the hidden number, and each is a function of the other inputs:
//! the same question with one input less, whose readings are results with an
//! error of their own. Where no such relation holds, one may hold once a slice
//! with a law of its own is divided out or taken away.
//!
//! What comes out is fitted to all readings and has to reproduce rows that no
//! step has seen.

mod stack;

use std::cell::{Cell, RefCell};
use std::sync::LazyLock;

use eqfind_core::linalg::{lstsq, max_abs, median, ptp};
use eqfind_core::schedule::Schedule;
use eqfind_core::{Columns, Expr, Formula, Fun, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::hidden_number::{self, DEPENDENT, Link, half_power};
use crate::symbolic;
use crate::two_numbers::{self, ROWS, Vector, dot};

/// Slices that relations are looked for on together, and all that a relation
/// has to hold on.
const SOUGHT: usize = 2;
const HELD: usize = 5;
/// Readings of a function of one input.
const SINGLE: usize = 36;
/// Readings of a slice whose own law is looked for, and of any other function
/// of one input that is as good as read, where fewer show no law.
const SLICE: usize = 128;
/// Rows that no step has seen before the answer is checked on them.
const FRESH: usize = 200;
/// Rows that all constants of a law are fitted to at most: four for each.
const FITTED: usize = 600;
/// Readings that putting laws together leaves for the search of the response
/// as it is, or half of them if there are few.
const SPARED: usize = 6000;
/// Functions of one input that are looked at before the search ends, and how
/// many of them a look at the slices of a function counts for.
const PATIENCE: usize = 1500;
const SLICES: usize = 15;
/// Highest power of a sum, in steps of its lattice, where every choice of
/// terms is tried, and where terms are dropped from all of them.
const HIGHEST: usize = 4;
const MANY: usize = 8;
/// Terms that are left of those at most.
const LEFT: usize = 8;
/// Digits of agreement that one more term of an imitation buys on a smooth
/// function, at the least.
const DIGITS: f64 = 1.6;
/// Grid of the logarithm of the hidden number.
const REACH: f64 = 5.;
const GRID: usize = 60;
/// Hidden exponents.
const EXPONENTS: std::ops::RangeInclusive<f64> = 0.1..=12.;
/// Error of the values a relation gives, relative to the largest, that counts
/// as rounding.
const ROUNDING: f64 = 3e-14;
/// Relations that are followed before the slices count as having none, with a
/// hidden number that all slices share, and with one of each.
const FOLLOWED: usize = 4;
const FOLLOWED_OWN: usize = 2;
/// Terms of a relation whose hidden number is different on every slice.
const OWN: usize = 5;
/// Slices divided out or taken away one after the other.
const PEELED: usize = 1;
/// Points a law put together from slices has to hold at, and its relative
/// error there before its constants are fitted together.
const CONFIRMED: usize = 8;
const JOINED: f64 = 1e-8;
/// Results with a larger relative error do not tell laws from imitations.
const BLURRED: f64 = 1e-7;
/// Results with a smaller one are as good as readings.
const SHARP: f64 = 1e-15;
/// Relative error of a law on readings, whatever its own terms make of the
/// rounding of its inputs: a long formula whose terms cancel would otherwise
/// set a tolerance for itself.
const FAITHFUL: f64 = 1e-12;
/// Points a function of one input may turn at, besides those its own laws
/// have a pole at: an input is usually measured in units that make them so.
/// All are halves.
const LANDMARKS: [f64; 5] = [1., 0., 2., 0.5, 2.5];
/// Largest gap between the laws on the two sides of a point, relative to the
/// largest value: a wider one is no law of one function.
const JUMP: f64 = 1e-2;
/// Known functions that the weights are put together from.
const WORDS: usize = 9;

type Sensor<'a> = dyn FnMut(&Mat) -> Option<Vec<f64>> + 'a;
/// The values of a function at some points, and their relative error.
type Function<'f> = dyn Fn(&[Vec<f64>]) -> Option<(Vec<f64>, f64)> + 'f;
/// Two sets of weights at each of some points, whose difference shows how far
/// off they are. The hidden number comes last.
type Track<'f> = dyn Fn(&[Vec<f64>]) -> Option<Vec<[Vec<f64>; 2]>> + 'f;
type Range = (f64, f64);
/// A function that weights may be made of, and its values at some points.
type Word = (Expr, Vec<f64>);
/// A way to make some values, with their relative error, of such functions.
type Compose<'f> = dyn Fn(&[Word], &[f64], f64) -> Option<Expr> + 'f;

struct Readings<'a> {
    sensor: &'a mut Sensor<'a>,
    known: FxHashMap<Vec<u64>, f64>,
    rows: Vec<Vec<f64>>,
    values: Vec<f64>,
    budget: usize,
}

impl Readings<'_> {
    /// The values at some rows. A row costs a reading the first time only.
    fn read(&mut self, rows: &[Vec<f64>]) -> Option<Vec<f64>> {
        let key = |row: &Vec<f64>| row.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
        let mut new: Vec<&Vec<f64>> = rows.iter().filter(|r| !self.known.contains_key(&key(r))).collect();
        new.sort_by_key(|r| key(r));
        new.dedup();
        if self.rows.len() + new.len() > self.budget {
            return None;
        }
        if !new.is_empty() {
            let values = (self.sensor)(&Mat::from_rows(&new)).filter(|v| v.len() == new.len() && v.iter().all(|v| v.is_finite()))?;
            for (row, value) in new.into_iter().zip(values) {
                self.known.insert(key(row), value);
                self.rows.push(row.clone());
                self.values.push(value);
            }
        }
        Some(rows.iter().map(|r| self.known[&key(r)]).collect())
    }
}

/// What a relation may hold besides powers.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Plain,
    /// `log(x)`
    Logarithm,
    /// `g(h x^p)`, the power in halves, or `x^h`
    Linked(Link, i128),
    /// `exp(h y)` in place of the value
    Response,
    /// `|y|^h` in place of the value, which is negative everywhere or positive
    Raised(bool),
}

/// The terms of a relation: powers of the input alone and with the function,
/// above the line and below it.
#[derive(Clone, Debug)]
struct Template {
    shape: Shape,
    step: i128,
    plain: [Vec<usize>; 2],
    linked: [Vec<usize>; 2],
    /// Whether every value counts by its own size and not by the largest.
    relative: bool,
}

/// Slices at the same values of one input.
struct Slices {
    x: Vector,
    y: Vec<Vector>,
}

/// What a relation leaves on one slice, and its weights, the last of them -1.
struct Miss {
    left: Vector,
    size: f64,
    weights: Vec<f64>,
    /// The largest error of the values it gives, relative to the largest
    /// value. Terms that cancel leave next to nothing, but no value either.
    off: f64,
}

impl Template {
    fn len(&self) -> usize {
        self.plain.iter().chain(&self.linked).map(Vec::len).sum()
    }

    /// Each term: whether it is below the line, its power, whether it is linked.
    fn terms(&self) -> Vec<(bool, usize, bool)> {
        let block = |below: usize, linked: bool| {
            let powers = if linked { &self.linked[below] } else { &self.plain[below] };
            powers.iter().map(move |&p| (below == 1, p, linked)).collect::<Vec<_>>()
        };
        [block(0, false), block(0, true), block(1, true), block(1, false)].concat()
    }

    fn function(&self, h: f64, x: f64) -> f64 {
        match self.shape {
            Shape::Linked(Link::Power, _) => x.powf(h),
            Shape::Linked(link, p) => link.at(h * half_power(x, p)),
            Shape::Logarithm => x.ln(),
            Shape::Plain | Shape::Response | Shape::Raised(_) => 1.,
        }
    }

    fn miss(&self, h: f64, x: &[f64], y: &[f64]) -> Option<Miss> {
        let terms = self.terms();
        let mut left: Vec<Vector> = vec![[0.; ROWS]; terms.len()];
        for (i, (&x, &y)) in x.iter().zip(y).enumerate() {
            let g = self.function(h, x);
            let value = match self.shape {
                Shape::Response => (h * y).exp(),
                Shape::Raised(negative) if (y < 0.) == negative => y.abs().powf(h),
                Shape::Raised(_) => return None,
                _ => y,
            };
            for (column, &(below, power, linked)) in left.iter_mut().zip(&terms) {
                column[i] = half_power(x, self.step * power as i128) * if below { value } else { 1. } * if linked { g } else { 1. };
            }
            if self.relative {
                left.iter_mut().for_each(|column| column[i] /= y.abs());
            }
        }
        // The columns below the line hold the value already, or what is in its
        // place.
        let share = |i: usize| match self.shape {
            Shape::Response => 1. / (h * max_abs(y)),
            Shape::Raised(_) => y[i] / (h * max_abs(y)),
            _ if self.relative => 1.,
            _ => y[i] / max_abs(y),
        };
        relation(left, &terms.iter().map(|t| t.0).collect::<Vec<_>>(), y.len(), share)
    }

    /// The largest error of the values on all slices.
    fn worst(&self, h: f64, slices: &Slices) -> f64 {
        slices.y.iter().map(|y| self.miss(h, &slices.x, y).map_or(f64::INFINITY, |m| m.off)).fold(0., f64::max)
    }

    /// The hidden number that all slices agree on, if there is one.
    fn number(&self, slices: &Slices, floor: f64) -> Option<f64> {
        let holds = |h: f64| self.worst(h, slices) <= floor;
        let unit = match self.shape {
            Shape::Plain | Shape::Logarithm => return holds(1.).then_some(1.),
            Shape::Linked(Link::Power, _) | Shape::Raised(_) => 1.,
            Shape::Linked(_, power) => median(&slices.x).powf(-power as f64 / 2.),
            Shape::Response => 1. / slices.y.iter().map(|y| ptp(y)).fold(f64::MIN_POSITIVE, f64::max),
        };
        let sought: Vec<&[f64]> = slices.y.iter().take(SOUGHT).map(|y| &y[..]).collect();
        let at = |k: usize| unit * (REACH * (2. * k as f64 / (GRID - 1) as f64 - 1.)).exp();
        let missed = |h: f64| {
            if matches!(self.shape, Shape::Linked(Link::Power, _) | Shape::Raised(_)) && !EXPONENTS.contains(&h) {
                return f64::INFINITY;
            }
            sought.iter().map(|y| self.miss(h, &slices.x, y).map_or(f64::INFINITY, |m| m.size)).fold(0., f64::max)
        };
        let seen: Vec<f64> = (0..GRID).map(|k| missed(at(k))).collect();
        // Next to the right number the miss is a sharp dip. Elsewhere it can be
        // smaller, where the function comes close to a power, but smooth.
        let dip = |k: usize| 2. * seen[k] / (seen[k - 1] + seen[k + 1]);
        let mut lows: Vec<usize> = (1..GRID - 1).filter(|&k| seen[k] <= seen[k - 1] && seen[k] <= seen[k + 1] && seen[k].is_finite()).collect();
        lows.sort_by(|&a, &b| dip(a).total_cmp(&dip(b)));
        lows.into_iter().take(3).find_map(|k| self.descend(at(k), &slices.x, &sought).filter(|&h| holds(h)))
    }

    /// Newton steps on the misses of some slices together.
    fn descend(&self, mut h: f64, x: &[f64], y: &[&[f64]]) -> Option<f64> {
        const NUDGE: f64 = 1e-6;
        let start = h;
        let stack = |h: f64| y.iter().map(|y| self.miss(h, x, y).map(|m| m.left)).collect::<Option<Vec<_>>>();
        for _ in 0..25 {
            let (here, up, down) = (stack(h)?, stack(h * (1. + NUDGE))?, stack(h * (1. - NUDGE))?);
            let (mut along, mut square) = (0., 0.);
            for ((r, u), d) in here.iter().zip(&up).zip(&down) {
                let slope: Vector = std::array::from_fn(|i| (u[i] - d[i]) / (2. * NUDGE));
                along += dot(&slope, r);
                square += dot(&slope, &slope);
            }
            let step = (-along / square).clamp(-0.3, 0.3);
            h *= 1. + step;
            if !(start / 3. ..=start * 3.).contains(&h) {
                return None;
            }
            if step.abs() < 1e-14 {
                break;
            }
        }
        Some(h)
    }

    /// The formula, with an expression for the hidden number and each weight.
    fn law(&self, h: &Expr, x: &Expr, weights: &[Expr]) -> Expr {
        let g = match self.shape {
            Shape::Linked(Link::Power, _) => x.pow(h),
            Shape::Linked(link, p) => link.of(h.clone() * x.powr(p, 2)),
            Shape::Logarithm => x.log(),
            Shape::Plain | Shape::Response | Shape::Raised(_) => Expr::one(),
        };
        let side = |below: bool| {
            let terms = self.terms().into_iter().zip(weights).filter(|((b, ..), _)| *b == below);
            Expr::sum(terms.map(|((_, power, linked), w)| w.clone() * x.powr(self.step * power as i128, 2) * if linked { g.clone() } else { Expr::one() }))
        };
        let ratio = -side(false) / side(true);
        match self.shape {
            Shape::Response => ratio.log() / h.clone(),
            Shape::Raised(negative) => {
                let root = ratio.pow(&h.powr(-1, 1));
                if negative { -root } else { root }
            }
            _ => ratio,
        }
    }

    /// All templates, the shortest first.
    fn all() -> &'static [Template] {
        static ALL: LazyLock<Vec<Template>> = LazyLock::new(Template::every);
        &ALL
    }

    fn every() -> Vec<Template> {
        let sets = |least: usize, most: usize| -> Vec<Vec<usize>> {
            let sets = (0..1_usize << (HIGHEST + 1)).map(|m| (0..=HIGHEST).filter(|k| m >> k & 1 == 1).collect::<Vec<_>>());
            sets.filter(|s| (least..=most).contains(&s.len())).collect()
        };
        let from_zero = |most: usize| sets(1, most).into_iter().filter(|s| s[0] == 0).collect::<Vec<_>>();
        let mut all = Vec::new();
        for step in [2, 4, 1] {
            for above in sets(1, 4) {
                for below in from_zero(3) {
                    for shape in [Shape::Plain, Shape::Response, Shape::Raised(false), Shape::Raised(true)] {
                        if above.len() + below.len() > 2 {
                            all.push(Template { shape, step, plain: [above.clone(), below.clone()], linked: [vec![], vec![]], relative: false });
                        }
                    }
                }
            }
            let mut shapes = vec![Shape::Logarithm, Shape::Linked(Link::Power, 0)];
            for power in [step, 2 * step, -step, -2 * step] {
                shapes.extend([Fun::Exp, Fun::Log, Fun::Asinh].map(|f| Shape::Linked(Link::Fun(f), power)));
                // The arctangents of u and 1/u add up to a constant.
                shapes.extend((power > 0).then_some(Shape::Linked(Link::Fun(Fun::Atan), power)));
            }
            for shape in shapes {
                for plain in from_zero(3) {
                    for linked in sets(1, 2) {
                        for sides in [[&linked, &linked], [&linked, &vec![]], [&vec![], &linked]] {
                            all.push(Template { shape, step, plain: [plain.clone(), plain.clone()], linked: sides.map(Clone::clone), relative: false });
                        }
                        // One plain term on a side is often all there is.
                        if plain.len() == 1 {
                            continue;
                        }
                        let (one, none) = (vec![0], vec![]);
                        for (plain, linked) in [
                            ([&plain, &one], [&linked, &none]),
                            ([&one, &plain], [&none, &linked]),
                            ([&plain, &one], [&linked, &linked]),
                            ([&one, &plain], [&linked, &linked]),
                        ] {
                            all.push(Template { shape, step, plain: plain.map(Clone::clone), linked: linked.map(Clone::clone), relative: false });
                        }
                    }
                }
            }
        }
        all.sort_by_key(Template::len);
        all
    }

    /// Whether this only adds terms to another relation.
    fn extends(&self, other: &Template) -> bool {
        let terms = |t: &Template| t.terms().iter().map(|&(below, power, linked)| (below, power as i128 * t.step, linked)).collect::<Vec<_>>();
        let mine = terms(self);
        self.shape == other.shape && terms(other).iter().all(|t| mine.contains(t))
    }

    /// The terms a quotient of two sums needs on all slices, found by leaving
    /// out of the lowest sums that will do whatever they do without.
    fn thinned(relative: bool, slices: &Slices, floor: f64) -> Option<Template> {
        [2, 4, 1].into_iter().find_map(|step| {
            let full = |n: usize| Template { shape: Shape::Plain, step, plain: [(0..=n).collect(), (0..=n).collect()], linked: [vec![], vec![]], relative };
            let mut kept = (1..=MANY).map(full).find(|t| t.worst(1., slices) <= floor)?;
            while let Some(less) = (0..kept.len()).rev().find_map(|k| {
                let mut less = kept.clone();
                let above = less.plain[0].len();
                let (side, at) = if k < above { (0, k) } else { (1, k - above) };
                less.plain[side].remove(at);
                (!less.plain[side].is_empty() && less.worst(1., slices) <= floor).then_some(less)
            }) {
                kept = less;
            }
            (kept.len() <= LEFT && kept.tells(floor)).then_some(kept)
        })
    }

    /// Whether agreement down to a floor is more than its terms can imitate.
    fn tells(&self, floor: f64) -> bool {
        self.len() as f64 * DIGITS <= -floor.log10()
    }
}

/// `n` points of a range, denser at its ends, on a logarithmic scale if it
/// spans many times its lower end. Never zero, where powers vanish.
fn points(range: Range, n: usize) -> Vec<f64> {
    let (lo, hi) = range;
    let at = |k: usize| 0.5 - 0.5 * (std::f64::consts::PI * (k as f64 + 0.5) / n as f64).cos();
    if lo > 0. && hi > 30. * lo {
        return (0..n).map(|k| lo * (hi / lo).powf(at(k))).collect();
    }
    let near = if lo == 0. { 0.01 * hi } else { lo };
    (0..n).map(|k| near + (hi - near) * at(k)).collect()
}

/// Random rows of a box, every other one on a logarithmic scale where an input
/// spans many times its lower end: evenly spread ones leave that end empty.
fn anywhere(bounds: &[Range], n: usize, rng: &mut Generator) -> Vec<Vec<f64>> {
    let mut value = |i: usize, &(lo, hi): &Range| {
        if i % 2 == 1 && lo > 0. && hi > 30. * lo { rng.uniform(lo.ln(), hi.ln()).exp().clamp(lo, hi) } else { rng.uniform(lo, hi) }
    };
    (0..n).map(|i| bounds.iter().map(|b| value(i, b)).collect()).collect()
}

/// A row with the value of one input put in between those of the others.
fn with(held: &[f64], spine: usize, x: f64) -> Vec<f64> {
    let mut row = held.to_vec();
    row.insert(spine, x);
    row
}

/// A law of one input for exact readings or for results, about a centre.
fn direct(x: &[f64], y: &[f64], blur: f64) -> Option<Expr> {
    if !(blur <= BLURRED) || y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let size = max_abs(y);
    if ptp(y) <= (16. * blur).max(1e-12) * size {
        let value = median(y);
        return Some(if value == 1. { Expr::one() } else { Expr::float(value) });
    }
    let floor = ROUNDING.max(8. * blur);
    let few = |v: &[f64]| -> Vector { std::array::from_fn(|i| v[i * (v.len() - 1) / (ROWS - 1)]) };
    let quotient = |y: &[f64], floor: f64, relative: bool| -> Option<Expr> {
        let slices = Slices { x: few(x), y: vec![few(y)] };
        let numberless = |t: &&Template| matches!(t.shape, Shape::Plain | Shape::Logarithm) && t.tells(floor);
        let mut short = Template::all().iter().filter(numberless).map(|t| Template { relative, ..t.clone() });
        let template = short.find(|t| t.worst(1., &slices) <= floor).or_else(|| Template::thinned(relative, &slices, floor))?;
        let weights = template.miss(1., &slices.x, &slices.y[0])?.weights;
        let last = weights[weights.len() - 1];
        Some(template.law(&Expr::one(), &Expr::sym(0), &weights.iter().map(|w| Expr::float(w / last)).collect::<Vec<_>>()))
    };
    // A root of a quotient, about zero or one. Its power spans many orders,
    // and has to be right where it is small as well.
    let root = || {
        [(0., 2), (0., 3), (0., 4), (1., 2), (1., 3), (1., 4)].into_iter().find_map(|(c, m)| {
            let gap: Vec<f64> = y.iter().map(|v| v - c).collect();
            let sign = gap[0].signum();
            if gap.iter().any(|v| v * sign <= 0.) {
                return None;
            }
            let raised: Vec<f64> = gap.iter().map(|v| v.abs().powi(m)).collect();
            let least = gap.iter().fold(f64::INFINITY, |a, v| a.min(v.abs()));
            let law = quotient(&raised, floor * f64::from(m) * size / least, true)?.powr(1, i128::from(m));
            Some(Expr::rat(c as i128, 1) + if sign > 0. { law } else { -law }).filter(|law| follows(law, x, y, blur))
        })
    };
    let table = Mat::from_cols(&[x]);
    quotient(y, floor, false)
        .filter(|law| follows(law, x, y, blur))
        .or_else(|| hidden_number::recover_blurred(&table, y, 4. * blur, Schedule::Concurrent).map(|f| f.expression))
        .or_else(root)
        .or_else(|| (blur <= SHARP).then(|| eqfind_recursive::fit(&table, y)).flatten().filter(|law| follows(law, x, y, blur)))
        .or_else(|| (blur <= SHARP).then(|| two_numbers::recover(&table, y, Schedule::Concurrent).map(|f| f.expression)).flatten())
}

/// Whether a law gives all values up to their error.
fn follows(law: &Expr, x: &[f64], y: &[f64], blur: f64) -> bool {
    let tolerance = (16. * blur).max(1e-12) * max_abs(y);
    Columns::new(&Mat::from_cols(&[x])).eval(law).iter().zip(y).all(|(p, v)| (p - v).abs() <= tolerance)
}

/// The input about a landmark: `x - c`, or `c - x` below it. The landmark is
/// exact: no fit may move it, or a side could reach over to the other.
fn centred(c: f64, above: bool) -> Expr {
    let gap = Expr::sym(0) - Expr::rat((2. * c) as i128, 2);
    if above { gap } else { -gap }
}

/// The hidden number of a relation: one for all slices, or one of each.
#[derive(Clone, Copy, Debug)]
enum Number {
    Shared(f64),
    Own,
}

/// A slice with a law of its own, by the input it runs along.
type Known = (usize, Expr);

struct Search<'a> {
    readings: RefCell<Readings<'a>>,
    seed: u64,
    /// Whether laws may differ on the two sides of a point. That takes new
    /// readings for every point, and comes second.
    sides: Cell<bool>,
    /// Whether to leave out what takes many readings.
    quick: Cell<bool>,
    /// Whether the question at hand is part of another.
    nested: Cell<bool>,
    patience: Cell<usize>,
}

impl Search<'_> {
    /// A law of one input. Where none holds on the whole range, one may hold
    /// on either side of a point; both meet there.
    fn single(&self, f: &Function, range: Range) -> Option<Expr> {
        self.patience.set(self.patience.get().checked_sub(1)?);
        let (lo, hi) = range;
        // Looks at some points of a part, and at more if they are cheap.
        type Find<'f> = dyn Fn(&[f64], &[f64], f64) -> Option<(Expr, f64)> + 'f;
        let look = |part: Range, find: &Find| -> Option<(Expr, f64, f64)> {
            for n in [SINGLE, SLICE] {
                let x = points(part, n);
                let (y, blur) = f(&x.iter().map(|v| vec![*v]).collect::<Vec<_>>())?;
                if let Some((law, limit)) = find(&x, &y, blur) {
                    return Some((law, limit, max_abs(&y)));
                }
                if !(blur <= SHARP) {
                    return None;
                }
            }
            None
        };
        let about = |x: &[f64], y: &[f64], blur: f64, c: f64, above: bool| {
            let moved: Vec<f64> = x.iter().map(|v| if above { v - c } else { c - v }).collect();
            direct(&moved, y, blur)
        };
        let inside = LANDMARKS.into_iter().filter(|c| (lo..hi).contains(c) && *c != lo);
        let centres = inside.clone().take(if self.sides.get() { LANDMARKS.len() } else { 1 });
        let whole = look(range, &|x, y, blur| {
            let law = direct(x, y, blur).or_else(|| centres.clone().find_map(|c| Some(about(x, y, blur, c, true)?.subs(&Expr::sym(0), &centred(c, true)))))?;
            Some((law, 0.))
        });
        if let Some((law, ..)) = whole {
            return Some(law);
        }
        if !self.sides.get() {
            return None;
        }
        let margin = 0.03 * (hi - lo);
        for c in inside {
            // The law of one side, in a variable that stays at the point on
            // the other one, with its value there and its largest one.
            let side = |above: bool| {
                let part = if above { (c + margin, hi) } else { (lo, c - margin) };
                if part.0 >= part.1 {
                    return None;
                }
                let gap = centred(c, above);
                let clipped = (gap.clone() + gap.apply(Fun::Abs)) * Expr::half();
                look(part, &|x, y, blur| {
                    let (law, input, at) = match about(x, y, blur, c, above) {
                        Some(law) => (law, clipped.clone(), 1e-12 * (hi - lo)),
                        None => {
                            let point = Expr::rat((2. * c) as i128, 2);
                            (direct(x, y, blur)?, if above { point + clipped.clone() } else { point - clipped.clone() }, c)
                        }
                    };
                    let limit = Columns::new(&Mat::from_cols(&[[at]])).eval(&law)[0];
                    Some((law.subs(&Expr::sym(0), &input), limit))
                })
            };
            let Some((below, a, low)) = side(false) else { continue };
            let Some((above, b, high)) = side(true) else { continue };
            let (gap, size) = ((a - b).abs(), low.max(high));
            if gap <= 1e-7 * size {
                return Some(below + above - Expr::float(a));
            }
            // Two laws that were made to meet may not do so to the last digit.
            if gap <= JUMP * size {
                let jump = Expr::float(0.5 * (a - b)) * centred(c, true).apply(Fun::Sign);
                return Some(below + above - Expr::float(0.5 * (a + b)) - jump);
            }
        }
        None
    }

    /// A law of all inputs of a function: from relations on its slices, or on
    /// those of what is left of it without a slice that has a law. `known` are
    /// the slices already gone.
    fn solve(&self, f: &Function, bounds: &[Range], known: &[Known], peels: usize) -> Option<Expr> {
        if let [range] = bounds {
            return self.single(f, *range);
        }
        let mut rng = Generator::new(self.seed + 13);
        let rows: Vec<Vec<f64>> = (0..CONFIRMED).map(|_| bounds.iter().map(|&(lo, hi)| rng.uniform(lo, hi)).collect()).collect();
        let (y, blur) = f(&rows)?;
        let x = Mat::from_rows(&rows);
        let holds = |law: &Expr| off(law, &x, &y) <= (1e3 * blur).max(JOINED);
        if let Some(law) = (0..bounds.len()).find_map(|spine| self.along(f, spine, bounds, known, &holds)) {
            return Some(law);
        }
        if peels == 0 {
            return None;
        }
        for (axis, slice) in self.slices(f, bounds) {
            let more = [known, &[(axis, slice.clone())]].concat();
            for divide in [true, false] {
                let left = |rows: &[Vec<f64>]| {
                    let (y, blur) = f(rows)?;
                    let gone = Columns::new(&Mat::from_rows(rows)).eval(&slice);
                    let left: Vec<f64> = y.iter().zip(gone).map(|(y, l)| if divide { y / l } else { y - l }).collect();
                    // A small difference keeps the error of what it is one of.
                    let grown = if divide { 1. } else { max_abs(&y) / max_abs(&left) };
                    Some((left, if grown > 4. { (blur + f64::EPSILON) * grown } else { blur }))
                };
                let law = self.solve(&left, bounds, &more, peels - 1).map(|law| if divide { law * slice.clone() } else { law + slice.clone() });
                if let Some(law) = law.filter(holds) {
                    return Some(law);
                }
            }
        }
        None
    }

    /// Slices at special values of the other inputs that have a law, in the
    /// input they run along.
    fn slices(&self, f: &Function, bounds: &[Range]) -> Vec<Known> {
        let special = |&(lo, hi): &Range| [0., 1.].into_iter().filter(|v| (lo..=hi).contains(v)).collect::<Vec<f64>>();
        let mut found: Vec<Known> = Vec::new();
        for axis in 0..bounds.len() {
            let mut corners = vec![vec![]];
            for (_, range) in bounds.iter().enumerate().filter(|(k, _)| *k != axis) {
                corners = corners.into_iter().flat_map(|c: Vec<f64>| special(range).into_iter().map(move |v| [c.clone(), vec![v]].concat())).collect();
            }
            let x = points(bounds[axis], SLICE);
            for held in corners {
                let Some((y, blur)) = f(&x.iter().map(|v| with(&held, axis, *v)).collect::<Vec<_>>()) else { continue };
                let same = found.iter().any(|(a, law)| *a == axis && follows(&law.subs(&Expr::sym(axis), &Expr::sym(0)), &x, &y, blur));
                if same {
                    continue;
                }
                if let Some(law) = direct(&x, &y, blur).filter(Expr::has_symbols) {
                    found.push((axis, law.subs(&Expr::sym(0), &Expr::sym(axis))));
                }
            }
        }
        found
    }

    /// The law from slices along one input.
    fn along(&self, f: &Function, spine: usize, bounds: &[Range], known: &[Known], holds: &dyn Fn(&Expr) -> bool) -> Option<Expr> {
        self.patience.set(self.patience.get().checked_sub(SLICES)?);
        let others: Vec<Range> = bounds.iter().enumerate().filter(|(k, _)| *k != spine).map(|(_, b)| *b).collect();
        let mut rng = Generator::new(self.seed + spine as u64);
        let held: Vec<Vec<f64>> = (0..HELD).map(|_| others.iter().map(|&(lo, hi)| rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo))).collect()).collect();
        let x = points(bounds[spine], ROWS);
        let (y, blur) = f(&held.iter().flat_map(|h| x.iter().map(|v| with(h, spine, *v))).collect::<Vec<_>>())?;
        if !(blur <= BLURRED) || y.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let floor = ROUNDING.max(8. * blur);
        let slices = Slices { x: std::array::from_fn(|i| x[i]), y: y.as_chunks().0.to_vec() };
        // Slices without the input leave a question with one less.
        if slices.y.iter().all(|y| ptp(y) <= floor.max(1e-12) * max_abs(y)) {
            let rest = |rows: &[Vec<f64>]| f(&rows.iter().map(|r| with(r, spine, x[ROWS / 2])).collect::<Vec<_>>());
            return self.solve(&rest, &others, &[], 0).map(|law| lift(law, spine, others.len())).filter(holds);
        }
        let mut followed: Vec<Template> = Vec::new();
        let mut follow = |template: Template, number: Number| {
            let law = self.follow(f, (spine, &x), &others, known, (&template, number), floor).filter(holds);
            followed.push(template);
            (law, followed.clone())
        };
        let own = |template: &Template| {
            let turning = matches!(template.shape, Shape::Linked(link, _) if link != Link::Power);
            let each = |y: &Vector| template.number(&Slices { x: slices.x, y: vec![*y] }, floor).is_some();
            (turning && template.len() <= OWN && slices.y.iter().all(each)).then_some(Number::Own)
        };
        let shared = |template: &Template| template.number(&slices, floor).map(Number::Shared);
        let mut gone: Vec<Template> = Vec::new();
        for (find, most) in [(&shared as &(dyn Fn(&Template) -> Option<Number> + Sync), FOLLOWED), (&own, FOLLOWED_OWN)] {
            let mut from = 0;
            for _ in 0..most {
                let new = |t: &Template| t.tells(floor) && !gone.iter().any(|g| t.extends(g));
                let next = Template::all()[from..].par_iter().enumerate().find_map_first(|(k, t)| if new(t) { Some((k, find(t)?)) } else { None });
                let Some((k, number)) = next else { break };
                let (law, all) = follow(Template::all()[from + k].clone(), number);
                if law.is_some() {
                    return law;
                }
                (gone, from) = (all, from + k + 1);
            }
        }
        let thinned = Template::thinned(false, &slices, floor).filter(|t| !gone.iter().any(|g| t.extends(g)))?;
        follow(thinned, Number::Shared(1.)).0
    }

    /// The law of a relation, if its weights and its hidden number have laws.
    fn follow(
        &self,
        f: &Function,
        (spine, x): (usize, &[f64]),
        others: &[Range],
        known: &[Known],
        (template, number): (&Template, Number),
        floor: f64,
    ) -> Option<Expr> {
        let count = template.len();
        // From all readings of a slice, and from two thirds of them.
        let track = |rows: &[Vec<f64>]| -> Option<Vec<[Vec<f64>; 2]>> {
            let (y, _) = f(&rows.iter().flat_map(|r| x.iter().map(|v| with(r, spine, *v))).collect::<Vec<_>>())?;
            let part: Vec<usize> = (0..ROWS).filter(|i| i % 3 != 1).collect();
            let pick = |v: &[f64]| part.iter().map(|&i| v[i]).collect::<Vec<f64>>();
            let fewer = pick(x);
            let both = |y: &[f64]| {
                let less = pick(y);
                let h = match number {
                    Number::Shared(h) => [h, h],
                    Number::Own => {
                        let slice = Slices { x: std::array::from_fn(|i| x[i]), y: vec![std::array::from_fn(|i| y[i])] };
                        let h = template.number(&slice, 8. * floor)?;
                        [h, template.descend(h, &fewer, &[&less])?]
                    }
                };
                let with_number = |h: f64, x: &[f64], y: &[f64]| Some([template.miss(h, x, y)?.weights, vec![h]].concat());
                Some([with_number(h[0], x, y)?, with_number(h[1], &fewer, &less)?])
            };
            y.par_chunks_exact(ROWS).map(both).collect()
        };
        let h = match number {
            Number::Shared(h) => Expr::float(h),
            Number::Own => self.solve(&|rows| ratio(&track, rows, count, None), others, &[], 0)?,
        };
        // Functions of the other inputs that the weights may be made of: these
        // themselves, and the slices already gone, as the response enters here.
        let place = |k: usize| if k > spine { k - 1 } else { k };
        let mut words: Vec<Expr> = (0..others.len()).map(Expr::sym).collect();
        for (axis, slice) in known.iter().filter(|(axis, _)| *axis != spine) {
            let slice = slice.subs(&Expr::sym(*axis), &Expr::sym(place(*axis)));
            match (template.shape, number) {
                (Shape::Response, Number::Shared(h)) => words.extend([h, -h].map(|h| (Expr::float(h) * slice.clone()).exp())),
                _ => words.push(slice),
            }
        }
        let laws = self.weights(&track, count, others, &words, (template.shape, number))?;
        // The inputs of the weights are those of the question without the spine.
        let lifted = |law: Expr| lift(law, spine, others.len());
        Some(template.law(&lifted(h), &Expr::sym(spine), &laws.into_iter().map(lifted).collect::<Vec<_>>()))
    }

    /// Laws of all weights, up to a common factor: of the ratios of two, which
    /// lose what the weights share, or as sums of products of those found and
    /// of some `words`. Where a function of the response stands in its place,
    /// what it was applied to is tried as well.
    fn weights(&self, track: &Track, count: usize, others: &[Range], words: &[Expr], image: (Shape, Number)) -> Option<Vec<Expr>> {
        let sign = Cell::new(1.);
        let back = |rows: &[Vec<f64>], a: usize, b: usize, h: f64| {
            let (values, blur) = ratio(track, rows, a, Some(b))?;
            sign.set(values[0].signum());
            let least = values.iter().fold(f64::INFINITY, |m, v| m.min(v * sign.get()));
            if !(least > 0.) {
                return None;
            }
            let error = blur * max_abs(&values) / (least * h);
            let raised = image.0 != Shape::Response;
            let inner: Vec<f64> = values.iter().map(|v| if raised { v.abs().powf(1. / h) } else { v.abs().ln() / h }).collect();
            let error = if raised { error } else { error / max_abs(&inner) };
            Some((inner, error))
        };
        let image = |a: usize, b: usize| {
            let (Shape::Response | Shape::Raised(_), Number::Shared(h)) = image else { return None };
            let law = self.solve(&|rows| back(rows, a, b, h), others, &[], 0)?;
            let number = Expr::float(h);
            Some(Expr::float(sign.get()) * if image.0 == Shape::Response { (number * law).exp() } else { law.pow(&number) })
        };
        // Weights with a law of their ratio form groups; each has its own
        // relative to one of its group.
        let mut group: Vec<usize> = (0..count).collect();
        let mut laws = vec![Expr::one(); count];
        let sides = self.sides.replace(false);
        for second in [false, true] {
            // Readings on both sides of a point are for relations of which
            // some ratio already has a law.
            if second && !(sides && (0..count).any(|k| group[k] != k)) {
                break;
            }
            self.sides.set(second);
            for b in (0..count).rev() {
                for a in (0..b).rev() {
                    if group[a] == group[b] {
                        continue;
                    }
                    // The simpler of the two first, where readings are dear.
                    let plain = || self.solve(&|rows| ratio(track, rows, a, Some(b)), others, &[], 0);
                    let law = if second { image(a, b).or_else(plain) } else { plain().or_else(|| image(a, b)) };
                    let Some(law) = law else { continue };
                    let (from, to) = (group[a], group[b]);
                    let factor = law * laws[b].clone() / laws[a].clone();
                    for k in (0..count).filter(|&k| group[k] == from) {
                        laws[k] = laws[k].clone() * factor.clone();
                    }
                    group.iter_mut().filter(|g| **g == from).for_each(|g| *g = to);
                }
            }
        }
        self.sides.set(sides);
        let mut rng = Generator::new(self.seed + 77);
        let rows: Vec<Vec<f64>> = (0..SINGLE).map(|_| others.iter().map(|&(lo, hi)| rng.uniform(lo + 0.02 * (hi - lo), hi)).collect()).collect();
        let columns = Columns::new(&Mat::from_rows(&rows));
        while group.iter().any(|g| *g != group[0]) {
            let pairs = (0..count).rev().flat_map(|b| (0..count).map(move |a| (a, b))).filter(|&(a, b)| group[a] != group[b]);
            let known = |b: usize| -> Vec<Word> {
                let found = (0..count).filter(|&k| k != b && group[k] == group[b]).map(|k| laws[k].clone() / laws[b].clone());
                let known = found.chain(words.iter().cloned()).filter(Expr::has_symbols).map(|law| (law.clone(), columns.eval(&law)));
                known.filter(|(_, v)| v.iter().all(|v| v.is_finite())).take(WORDS).collect()
            };
            let with = |find: &Compose| {
                pairs.clone().find_map(|(a, b)| {
                    let (target, blur) = ratio(track, &rows, a, Some(b)).filter(|(_, blur)| *blur <= BLURRED)?;
                    Some((a, b, find(&known(b), &target, blur)?))
                })
            };
            let (a, b, law) = with(&products).or_else(|| (others.len() == 1).then(|| with(&|known, y, blur| mixed(&rows, y, blur, known))).flatten())?;
            let (from, to) = (group[a], group[b]);
            let factor = law * laws[b].clone() / laws[a].clone();
            for k in (0..count).filter(|&k| group[k] == from) {
                laws[k] = laws[k].clone() * factor.clone();
            }
            group.iter_mut().filter(|g| **g == from).for_each(|g| *g = to);
        }
        Some(laws)
    }
}

/// The ratio of two weights at some points, or one alone, and its error.
fn ratio(track: &Track, rows: &[Vec<f64>], a: usize, b: Option<usize>) -> Option<(Vec<f64>, f64)> {
    let both: Vec<[f64; 2]> = track(rows)?.iter().map(|w| [&w[0], &w[1]].map(|w| w[a] / b.map_or(1., |b| w[b]))).collect();
    let values: Vec<f64> = both.iter().map(|v| v[0]).collect();
    let blur = both.iter().map(|v| (v[0] - v[1]).abs()).fold(0., |m: f64, v| if v.is_nan() { f64::NAN } else { m.max(v) });
    // Every value stands for a slice: none of them is as cheap as a reading.
    let blur = if blur.is_nan() { blur } else { (blur / max_abs(&values)).max(2. * SHARP) };
    Some((values, blur))
}

/// What a vanishing sum of columns leaves of the last of them, with some of the
/// columns below the line of a quotient. An error of the relation is one of the
/// value, by the `share` of a row.
fn relation(mut left: Vec<Vector>, under: &[bool], rows: usize, share: impl Fn(usize) -> f64) -> Option<Miss> {
    let columns = left.clone();
    // Orthogonal columns one by one, with the factor to go back.
    let m = left.len();
    let mut factor = vec![vec![0.; m]; m];
    let mut sizes = vec![1.; m];
    for k in 0..m {
        let size = dot(&left[k], &left[k]).sqrt();
        if !(f64::MIN_POSITIVE..f64::MAX).contains(&size) {
            return None;
        }
        left[k].iter_mut().for_each(|v| *v /= size);
        sizes[k] = size;
    }
    for k in 0..m - 1 {
        let (done, rest) = left.split_at_mut(k + 1);
        let q = &mut done[k];
        let size = dot(q, q).sqrt();
        if size * size <= DEPENDENT {
            return None;
        }
        q.iter_mut().for_each(|v| *v /= size);
        factor[k][k] = size;
        // Twice: smooth columns lose half of their digits the first time.
        for (j, b) in rest.iter_mut().enumerate() {
            for _ in 0..2 {
                let f = dot(q, b);
                factor[k][k + 1 + j] += f;
                b.iter_mut().zip(&*q).for_each(|(b, q)| *b -= f * q);
            }
        }
    }
    let mut weights = vec![-1.; m];
    for k in (0..m - 1).rev() {
        let known: f64 = (k + 1..m - 1).map(|j| factor[k][j] * weights[j]).sum();
        weights[k] = (factor[k][m - 1] - known) / factor[k][k];
    }
    weights.iter_mut().zip(&sizes).for_each(|(w, s)| *w /= s);
    let last = left[m - 1];
    let below = |i: usize| under.iter().zip(&columns).zip(&weights).filter(|((u, _), _)| **u).map(|((_, c), w)| c[i] * w).sum::<f64>();
    let off = (0..rows).map(|i| (last[i] / below(i) * share(i)).abs()).fold(0., |a: f64, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
    Some(Miss { left: last, size: dot(&last, &last).sqrt(), weights, off })
}

/// A function of one input as a short quotient of sums of powers, some of them
/// with one known function.
fn mixed(rows: &[Vec<f64>], y: &[f64], blur: f64, known: &[(Expr, Vec<f64>)]) -> Option<Expr> {
    const POWERS: usize = 3;
    const BLOCK: u32 = (1 << POWERS) - 1;
    // Bits: powers above the line, above with the function, below with it, below.
    static SETS: LazyLock<Vec<u32>> = LazyLock::new(|| {
        let linked = |m: u32| m >> POWERS & (BLOCK << POWERS | BLOCK) != 0;
        let block = |m: u32, k: usize| m >> (k * POWERS) & BLOCK;
        let lawful = |m: &u32| linked(*m) && block(*m, 0) | block(*m, 1) != 0 && block(*m, 2) | block(*m, 3) != 0 && (3..=6).contains(&m.count_ones());
        let mut sets: Vec<u32> = (1..1 << (4 * POWERS)).filter(lawful).collect();
        sets.sort_by_key(|m| m.count_ones());
        sets
    });
    let floor = ROUNDING.max(8. * blur);
    let x: Vec<f64> = rows.iter().map(|r| r[0]).collect();
    let few: Vec<usize> = (0..ROWS).map(|i| i * (y.len() - 1) / (ROWS - 1)).collect();
    known.iter().find_map(|(g, values)| {
        let column = |k: usize| -> Vector {
            let (block, power) = (k / POWERS, (k % POWERS) as i32);
            std::array::from_fn(|i| {
                let i = few[i];
                x[i].powi(power) * if block >= 2 { y[i] } else { 1. } * if block == 1 || block == 2 { values[i] } else { 1. }
            })
        };
        let columns: Vec<Vector> = (0..4 * POWERS).map(column).collect();
        let terms = |set: u32| (0..4 * POWERS).filter(move |k| set >> k & 1 == 1);
        SETS.iter().filter(|m| f64::from(m.count_ones()) * DIGITS <= -floor.log10()).find_map(|&set| {
            let under: Vec<bool> = terms(set).map(|k| k >= 2 * POWERS).collect();
            let miss = relation(terms(set).map(|k| columns[k]).collect(), &under, ROWS, |i| y[few[i]] / max_abs(y)).filter(|m| m.off <= floor)?;
            let unit = miss.weights[miss.weights.len() - 1];
            let side = |below: bool| {
                let terms = terms(set).zip(&miss.weights).filter(|(k, _)| (*k >= 2 * POWERS) == below);
                Expr::sum(terms.map(|(k, w)| {
                    let g = if (POWERS..3 * POWERS).contains(&k) { g.clone() } else { Expr::one() };
                    Expr::float(w / unit) * Expr::sym(0).powr((k % POWERS) as i128, 1) * g
                }))
            };
            Some(-side(false) / side(true)).filter(|law| follows(law, &x, y, blur))
        })
    })
}

/// A law of the inputs without the spine, with the names of all of them.
fn lift(law: Expr, spine: usize, others: usize) -> Expr {
    (spine..others).rev().fold(law, |law, k| law.subs(&Expr::sym(k), &Expr::sym(k + 1)))
}

/// A short sum of products and quotients of two known functions, of these and
/// of a constant.
fn products(known: &[(Expr, Vec<f64>)], target: &[f64], blur: f64) -> Option<Expr> {
    let mut words: Vec<(Expr, Vec<f64>)> = vec![(Expr::one(), vec![1.; target.len()])];
    words.extend(known.iter().cloned());
    words.extend(known.iter().map(|(a, u)| (a.powr(-1, 1), u.iter().map(|u| 1. / u).collect())));
    for (i, (a, u)) in known.iter().enumerate() {
        for (j, (b, v)) in known.iter().enumerate() {
            if j >= i {
                words.push((a.clone() * b.clone(), u.iter().zip(v).map(|(u, v)| u * v).collect()));
            }
            if j != i {
                words.push((a.clone() / b.clone(), u.iter().zip(v).map(|(u, v)| u / v).collect()));
            }
        }
    }
    let tolerance = (32. * blur).max(1e-11) * max_abs(target);
    let fit = |set: &[usize]| -> Option<Expr> {
        let norms: Vec<f64> = set.iter().map(|&j| max_abs(&words[j].1).max(f64::MIN_POSITIVE)).collect();
        let design = Mat::from_fn(target.len(), set.len(), |i, k| words[set[k]].1[i] / norms[k]);
        let c = lstsq(&design, target, Some(1e-13)).ok()?.x;
        let off = (0..target.len()).map(|i| (design.row(i).iter().zip(&c).map(|(v, c)| v * c).sum::<f64>() - target[i]).abs()).fold(0., f64::max);
        (off <= tolerance).then(|| Expr::sum(set.iter().zip(&c).zip(&norms).map(|((&j, c), n)| Expr::float(c / n) * words[j].0.clone())))
    };
    // A first look on a few rows, without a decomposition for every set.
    let rows: Vec<usize> = (0..ROWS).map(|i| i * (target.len() - 1) / (ROWS - 1)).collect();
    let unit = |v: &[f64]| -> Vector {
        let few: Vector = std::array::from_fn(|i| v[rows[i]]);
        let size = dot(&few, &few).sqrt().max(f64::MIN_POSITIVE);
        few.map(|v| v / size)
    };
    let (units, goal) = (words.iter().map(|w| unit(&w.1)).collect::<Vec<_>>(), unit(target));
    let near = |set: &[usize]| {
        let mut left = [goal; 4];
        left.iter_mut().zip(set).for_each(|(l, &j)| *l = units[j]);
        left[set.len()] = goal;
        for k in 0..set.len() {
            let (done, rest) = left.split_at_mut(k + 1);
            let q = &done[k];
            let size = dot(q, q).max(f64::MIN_POSITIVE);
            for b in &mut rest[..set.len() - k] {
                let f = dot(q, b) / size;
                b.iter_mut().zip(q).for_each(|(b, q)| *b -= f * q);
            }
        }
        let last = &left[set.len()];
        dot(last, last).sqrt() <= (100. * blur).max(1e-9)
    };
    let n = words.len();
    (0..n)
        .map(|a| vec![a])
        .chain((0..n).flat_map(|a| (a + 1..n).map(move |b| vec![a, b])))
        .chain((0..n).flat_map(|a| (a + 1..n).flat_map(move |b| (b + 1..n).map(move |c| vec![a, b, c]))))
        .filter(|set| near(set))
        .find_map(|set| fit(&set))
}

/// The largest error of a law, relative to the largest value.
fn off(law: &Expr, x: &Mat, y: &[f64]) -> f64 {
    let error = |(p, v): (&f64, &f64)| if p.is_finite() { (p - v).abs() } else { f64::INFINITY };
    Columns::new(x).eval(law).iter().zip(y).map(error).fold(0., f64::max) / max_abs(y)
}

/// The law with its constants fitted to exact readings, all at once. One that
/// stands in several places stays the same in all of them.
fn polish(mut law: Expr, x: &Mat, y: &[f64]) -> Expr {
    const NUDGE: f64 = 1e-6;
    let mut best = off(&law, x, y);
    for _ in 0..8 {
        let constants = law.floats();
        let columns = Columns::new(x);
        let moved = |to: &dyn Fn(usize, f64) -> f64| law.map_floats(&|v| constants.iter().position(|c| *c == v).map(|k| Expr::float(to(k, v))));
        let slope = |k: usize| {
            let side = |by: f64| columns.eval(&moved(&|j, v| if j == k { v * (1. + by) } else { v }));
            side(NUDGE).iter().zip(side(-NUDGE)).map(|(u, d)| (u - d) / (2. * NUDGE)).collect::<Vec<f64>>()
        };
        let slopes: Vec<Vec<f64>> = (0..constants.len()).into_par_iter().map(slope).collect();
        let missing: Vec<f64> = columns.eval(&law).iter().zip(y).map(|(p, v)| v - p).collect();
        if slopes.iter().flatten().chain(&missing).any(|v| !v.is_finite()) {
            break;
        }
        let Ok(step) = lstsq(&Mat::from_fn(y.len(), slopes.len(), |i, k| slopes[k][i]), &missing, Some(1e-9)) else { break };
        let next = moved(&|k, v| v * (1. + step.x[k]));
        let error = off(&next, x, y);
        if !(error < best) {
            break;
        }
        (law, best) = (next, error);
    }
    law
}

/// Readings asked for where nothing else is said.
pub const BUDGET: usize = 20_000;

/// The law of a function that `sensor` can be asked for anywhere within
/// `bounds`. The readings asked for and the rows `given`, which it has to
/// reproduce as well, come to `budget` at most. Nothing if no law was found
/// that gives rows it was not found on, too, to rounding.
pub fn ask(sensor: &mut Sensor<'_>, bounds: &[Range], given: (&Mat, &[f64]), budget: usize, seed: u64) -> Option<Formula> {
    let budget = budget.checked_sub(given.1.len())?;
    // Room for the rows of the check.
    let room = budget.checked_sub(2 * FRESH)?;
    let several = bounds.len() > 1;
    let readings = Readings { sensor, known: FxHashMap::default(), rows: Vec::new(), values: Vec::new(), budget: if several { room - SPARED.min(room / 2) } else { room } };
    let search = Search { readings: RefCell::new(readings), seed, sides: Cell::new(false), quick: Cell::new(false), nested: Cell::new(false), patience: Cell::new(PATIENCE) };
    let read = |rows: &[Vec<f64>]| search.readings.borrow_mut().read(rows).map(|y| (y, 0.));
    let mut rng = Generator::new(seed + 1);
    // The law fitted to readings of the whole box, if it gives others as well.
    let mut checked = |law: Expr| -> Option<Formula> {
        let mut readings = search.readings.borrow_mut();
        readings.budget = budget;
        let left = (budget - readings.rows.len()).checked_sub(FRESH)?;
        let fitted = anywhere(bounds, (4 * law.floats().len()).clamp(FRESH, FITTED).min(left), &mut rng);
        let y = readings.read(&fitted)?;
        let law = polish(law, &Mat::from_rows(&fitted), &y);
        let fresh = anywhere(bounds, FRESH, &mut rng);
        let (y, x) = (readings.read(&fresh)?, Mat::from_rows(&fresh));
        let faithful = |law: &Expr| off(law, &x, &y) <= FAITHFUL && (given.1.is_empty() || off(law, given.0, given.1) <= FAITHFUL);
        if !faithful(&law) {
            return None;
        }
        let mut formula = symbolic(&law, "ask", &x, &y).filter(|f| faithful(&f.expression)).unwrap_or_else(|| {
            let mut formula = Formula::new(law, bounds.len(), "ask", 0);
            formula.kind = eqfind_core::Kind::Approximate;
            formula
        });
        formula.measurements = readings.rows.len() + given.1.len();
        Some(formula)
    };
    if several {
        if let Some(formula) = search.stack(&read, bounds, &[]).and_then(&mut checked) {
            return Some(formula);
        }
        search.readings.borrow_mut().budget = room;
        search.patience.set(PATIENCE);
    }
    let law = [false, true].into_iter().find_map(|sides| {
        search.sides.set(sides);
        search.solve(&read, bounds, &[], PEELED)
    })?;
    checked(law)
}

#[cfg(test)]
mod tests {
    use eqfind_core::expr::parse;

    use super::*;

    /// The largest relative error of the answer beyond the box it asked in.
    fn beyond(law: &str, bounds: &[Range]) -> f64 {
        let law = parse(law).unwrap();
        let mut sensor = |x: &Mat| Some(Columns::new(x).eval(&law));
        let Some(found) = ask(&mut sensor, bounds, (&Mat::zeros(0, bounds.len()), &[]), 20_000, 1) else { return f64::INFINITY };
        let mut rng = Generator::new(9);
        let x = Mat::from_fn(500, bounds.len(), |_, j| rng.uniform(bounds[j].0, 2. * bounds[j].1));
        let (want, got) = (Columns::new(&x).eval(&law), Columns::new(&x).eval(&found.expression));
        want.iter().zip(got).map(|(t, p)| ((p - t) / t).abs()).fold(0., f64::max)
    }

    #[test]
    fn laws_are_put_together_from_slices() {
        for (law, bounds) in [
            // The weights are laws of the other input.
            ("(1 + 0.7*x1 + 0.31*x0**2)/(1.9 + 0.43*x1**2 + 1.7*x0**2)", vec![(0., 3.), (0., 3.)]),
            // A hidden number shared by all slices.
            ("(0.3 + 0.6*x1**2*exp(-0.41*x0))/(1 + 0.35*x0)", vec![(0.1, 20.), (0., 3.)]),
            // A slice that has to be divided out first.
            ("(1 - exp(-3.7/sqrt(x0)))*(1.2 + 0.5*x1*x0**2/(1.1 + 0.8*x1 + 0.9*x0**2*exp(-0.6*x0**2)))", vec![(0., 3.), (0., 3.)]),
        ] {
            let error = beyond(law, &bounds);
            assert!(error < 1e-9, "{law}: {error:e}");
        }
    }
}
