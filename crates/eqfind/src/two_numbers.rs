use eqfind_core::linalg::median;
use eqfind_core::schedule::Schedule;
use eqfind_core::{Expr, Formula, Fun, Mat};
use rayon::prelude::*;

use crate::hidden_number::{self, DEPENDENT, HIDDEN, Link, PLAIN, Panel, RESPONSE, Supports, WIDTH, half_power, lawful, power};
use crate::meeting;

/// Lowest minima of a relation that a patient search starts from, and the steps
/// it takes from each.
const STARTS: usize = 4;
const PATIENT: usize = 40;
/// Rows that relations are polished on.
pub(super) const ROWS: usize = 24;
pub(super) type Vector = [f64; ROWS];
pub(super) const TERMS: usize = 6;
const FEWEST: usize = 2 * ROWS;
pub(super) const REACH: f64 = 8.;
pub(super) const STEP: f64 = 0.25;
const COARSE: f64 = 0.35;
const NUDGE: f64 = 1e-6;
const FLOOR: f64 = 32. * f64::EPSILON;
const DEEPER: f64 = 0.3;
const CLEAN: f64 = 1e-8;
const WIDE: f64 = 1.25;
const TURNS: usize = 2 * TERMS;
const PROMISING: f64 = 1e-12;
const LOOSE: f64 = 1e-7;
const NEARLY: std::ops::Range<f64> = 1e-9..2e-3;

pub(super) fn dot(a: &Vector, b: &Vector) -> f64 {
    let mut lanes = [0.; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for k in 0..4 {
            lanes[k] += a[k] * b[k];
        }
    }
    lanes[0] + lanes[1] + (lanes[2] + lanes[3])
}

impl Link {
    pub(super) fn at(self, u: f64) -> f64 {
        match self {
            Link::Fun(Fun::Log) => u.ln_1p(),
            Link::Fun(Fun::Exp) => (-u).exp(),
            Link::Fun(f) => f.apply(u),
            Link::Root => (1. + u).sqrt(),
            Link::Power | Link::Response => f64::NAN,
        }
    }

    pub(super) fn of(self, u: Expr) -> Expr {
        match self {
            Link::Fun(Fun::Log) => (Expr::one() + u).log(),
            Link::Fun(Fun::Exp) => (-u).exp(),
            Link::Fun(f) => u.apply(f),
            _ => (Expr::one() + u).sqrt(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Response {
    Absent,
    Whole,
    LessOne,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Image {
    Reading,
    Scaled(i128),
    Exponential,
    Shifted(bool),
    Logarithm(bool),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Factor {
    One,
    Single(Link, i128, usize),
    Raised(i128),
    Double(Link, i128),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Term {
    pub(super) power: usize,
    pub(super) response: Response,
    pub(super) factor: Factor,
}

#[derive(Clone, Debug)]
pub(super) struct Relation {
    pub(super) step: i128,
    image: Image,
    sign: f64,
    pub(super) terms: Vec<Term>,
    pub(super) at: [f64; 2],
}

pub(super) struct Table<'a> {
    x: &'a [f64],
    y: &'a [f64],
    pub(super) rows: [(f64, f64); ROWS],
    others: [(f64, f64); ROWS],
    few: [(f64, f64); hidden_number::ROWS],
    pub(super) middle: f64,
    low: f64,
    high: f64,
    /// Relative error of the readings.
    blur: f64,
    /// Whether to follow the valleys of the miss, however slowly they fall.
    patient: bool,
}

struct Miss {
    left: Vector,
    size: f64,
    length: f64,
    weights: [f64; TERMS + 1],
}

impl Factor {
    fn value(self, h: &[f64; 2], x: f64) -> f64 {
        let u = |p: i128| half_power(x, p);
        match self {
            Factor::One => 1.,
            Factor::Single(link, p, k) => link.at(h[k] * u(p)),
            Factor::Raised(p) => (1. + h[0] * u(p)).powf(h[1]),
            Factor::Double(link, p) => link.at((h[0] + h[1] * u(p)) * u(p)),
        }
    }
}

impl Image {
    fn value(self, h: &[f64; 2], x: f64, y: f64) -> (f64, f64) {
        match self {
            Image::Reading => (y, y),
            Image::Scaled(p) => {
                let rate = h[0] * y / (1. + h[1] * half_power(x, p));
                let value = rate.exp();
                (value, rate * value)
            }
            Image::Exponential => {
                let rate = h[1] * y;
                let value = rate.exp();
                (value, rate * value)
            }
            Image::Shifted(_) => {
                let gap = (y - h[1]).abs();
                (gap.powf(h[0]), h[0] * gap.powf(h[0] - 1.) * y)
            }
            Image::Logarithm(_) => ((y - h[1]).abs().ln(), y / (y - h[1]).abs()),
        }
    }
}

impl Response {
    fn value(self, image: f64) -> f64 {
        match self {
            Response::Absent => 1.,
            Response::Whole => image,
            Response::LessOne => image - 1.,
        }
    }
}

fn powers<const N: usize>(rows: &[(f64, f64); N], step: i128) -> [[f64; N]; BARE] {
    std::array::from_fn(|j| rows.map(|(x, _)| half_power(x, step * j as i128)))
}

struct Scale {
    powers: [Vector; BARE],
    weights: Vector,
}

impl Relation {
    pub(super) fn between(step: i128, terms: Vec<Term>, at: [f64; 2]) -> Relation {
        Relation { step, image: Image::Reading, sign: 1., terms, at }
    }

    fn numbers(&self, table: &Table, at: [f64; 2]) -> [f64; 2] {
        let [a, b] = at.map(f64::exp);
        let unit = |halves: i128| table.middle.powf(-halves as f64 / 2.);
        let spread = table.high - table.low;
        let bound = |above: bool| if above { table.high + spread * b } else { table.low - spread * b };
        match self.image {
            Image::Scaled(p) => return [self.sign * a / spread, b * unit(p)],
            Image::Exponential => return [0., self.sign * b / spread],
            Image::Shifted(above) => return [self.sign * a, bound(above)],
            Image::Logarithm(above) => return [0., bound(above)],
            Image::Reading => {}
        }
        let mut h = [a, b];
        for term in &self.terms {
            match term.factor {
                Factor::One => {}
                Factor::Single(_, p, k) => h[k] = [a, b][k] * unit(p),
                Factor::Raised(p) => h = [a * unit(p), self.sign * b],
                Factor::Double(_, p) => h = [self.sign * a * unit(p), b * unit(2 * p)],
            }
        }
        h
    }

    fn row(&self, h: &[f64; 2], x: f64, y: f64, out: &mut [f64], pull: &mut [f64]) {
        let (image, slope) = self.image.value(h, x, y);
        for ((v, p), term) in out.iter_mut().zip(pull).zip(&self.terms) {
            let plain = half_power(x, self.step * term.power as i128) * term.factor.value(h, x);
            *p = if term.response == Response::Absent { 0. } else { plain * slope };
            *v = plain * term.response.value(image);
        }
    }

    // On a sweep only the image and linked factors change. Evaluate a
    // shared factor once per run of columns, keeping row's product order.
    fn columns<const N: usize>(&self, h: &[f64; 2], rows: &[(f64, f64); N], powers: &[[f64; N]; BARE], out: &mut [[f64; N]]) {
        let image = rows.map(|(x, y)| self.image.value(h, x, y).0);
        let mut last = Factor::One;
        let mut factors = [1.; N];
        for (column, term) in out.iter_mut().zip(&self.terms) {
            if term.factor != last {
                factors = rows.map(|(x, _)| term.factor.value(h, x));
                last = term.factor;
            }
            let power = &powers[term.power];
            *column = std::array::from_fn(|i| power[i] * factors[i] * term.response.value(image[i]));
        }
    }

    fn miss(&self, table: &Table, at: [f64; 2], scale: &Scale) -> Option<Miss> {
        let h = self.numbers(table, at);
        let m = self.terms.len();
        let mut left = [[0.; ROWS]; TERMS + 1];
        let left = &mut left[..m];
        self.columns(&h, &table.rows, &scale.powers, left);
        Self::project(left, scale)
    }

    fn project(left: &mut [Vector], scale: &Scale) -> Option<Miss> {
        let m = left.len();
        for column in &mut *left {
            column.iter_mut().zip(&scale.weights).for_each(|(v, s)| *v *= s);
        }
        let mut factor = [[0.; TERMS + 1]; TERMS + 1];
        let mut sizes = [1.; TERMS + 1];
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
            for (j, b) in rest.iter_mut().enumerate() {
                let f = dot(q, b);
                factor[k][k + 1 + j] = f;
                b.iter_mut().zip(&*q).for_each(|(b, q)| *b -= f * q);
            }
        }
        let mut weights = [0.; TERMS + 1];
        let mut length = 1.;
        for k in (0..m - 1).rev() {
            let known: f64 = (k + 1..m - 1).map(|j| factor[k][j] * weights[j]).sum();
            weights[k] = (factor[k][m - 1] - known) / factor[k][k];
            length += weights[k].abs();
        }
        weights[m - 1] = -1.;
        weights.iter_mut().zip(&sizes).for_each(|(w, s)| *w /= s);
        Some(Miss { left: left[m - 1], size: dot(&left[m - 1], &left[m - 1]).sqrt(), length, weights })
    }

    fn promising(&self, table: &Table, weights: &[f64]) -> bool {
        let h = self.numbers(table, self.at);
        let m = self.terms.len();
        let (mut row, mut pull) = ([0.; TERMS + 1], [0.; TERMS + 1]);
        let off = table.others.iter().filter(|&&(x, y)| {
            self.row(&h, x, y, &mut row[..m], &mut pull[..m]);
            let terms = row[..m].iter().zip(weights).map(|(v, w)| v * w);
            let missed = terms.clone().sum::<f64>().abs() + f64::EPSILON * terms.map(f64::abs).sum::<f64>();
            let response = pull[..m].iter().zip(weights).map(|(v, w)| v * w).sum::<f64>().abs();
            !(missed <= PROMISING.max(8. * table.blur) * response)
        });
        off.count() <= ROWS / 8
    }

    fn slopes(&self, table: &Table, miss: &Miss, scale: &Scale) -> Option<[Vector; 2]> {
        let mut slopes = [[0.; ROWS]; 2];
        for k in 0..2 {
            let mut next = self.at;
            next[k] += NUDGE;
            let moved = self.miss(table, next, scale)?;
            slopes[k] = std::array::from_fn(|i| (moved.left[i] - miss.left[i]) / NUDGE);
        }
        Some(slopes)
    }

    pub(super) fn polish(&mut self, table: &Table) -> bool {
        let Some((scale, mut miss)) = self.start(table) else { return false };
        if table.patient {
            miss = self.settle(table, miss, &scale);
        }
        for _ in 0..30 {
            if miss.size <= f64::EPSILON * miss.length {
                break;
            }
            let Some(slopes) = self.slopes(table, &miss, &scale) else { return false };
            let step = least(&slopes, &miss.left);
            let next = [self.at[0] + step[0], self.at[1] + step[1]];
            let Some(left) = self.miss(table, next, &scale) else { break };
            if !(left.size < 0.5 * miss.size) {
                break;
            }
            (self.at, miss) = (next, left);
        }
        if miss.size > FLOOR.max(table.blur) * miss.length || self.at.iter().any(|t| t.abs() >= REACH + 4.) || !self.promising(table, &miss.weights) {
            return false;
        }
        let Some([a, b]) = self.slopes(table, &miss, &scale) else { return false };
        let (aa, ab, bb) = (dot(&a, &a), dot(&a, &b), dot(&b, &b));
        let slowest = match (aa == 0., bb == 0.) {
            (true, _) => bb,
            (_, true) => aa,
            _ => 0.5 * (aa + bb - (aa - bb).hypot(2. * ab)),
        };
        let loose = f64::EPSILON * miss.length / slowest.max(0.).sqrt();
        let raised = self.terms.iter().any(|t| matches!(t.factor, Factor::Raised(_)));
        let exponent = match self.image {
            Image::Shifted(_) => self.at[0].exp(),
            _ if raised => self.at[1].exp(),
            _ => 1.,
        };
        let off = (exponent / exponent.round().max(1.) - 1.).abs();
        loose <= LOOSE && !NEARLY.contains(&off)
    }

    /// Damped steps down a valley of the miss, to where Newton steps take over.
    fn settle(&mut self, table: &Table, mut miss: Miss, scale: &Scale) -> Miss {
        let mut damping = 1e-3;
        for _ in 0..PATIENT {
            if miss.size <= f64::EPSILON * miss.length {
                break;
            }
            let Some([a, b]) = self.slopes(table, &miss, scale) else { break };
            let (aa, ab, bb) = (dot(&a, &a), dot(&a, &b), dot(&b, &b));
            let (am, bm) = (dot(&a, &miss.left), dot(&b, &miss.left));
            let lower = (0..8).find_map(|_| {
                let (p, q) = (aa * (1. + damping), bb * (1. + damping));
                let volume = p * q - ab * ab;
                let step = match (aa == 0., bb == 0.) {
                    (true, true) => return None,
                    (true, _) => [0., -bm / q],
                    (_, true) => [-am / p, 0.],
                    _ => [(ab * bm - q * am) / volume, (ab * am - p * bm) / volume],
                };
                let next = [self.at[0] + step[0].clamp(-1., 1.), self.at[1] + step[1].clamp(-1., 1.)];
                let left = self.miss(table, next, scale).filter(|left| left.size < miss.size);
                if left.is_none() {
                    damping *= 5.;
                }
                Some((next, left?))
            });
            let Some((at, left)) = lower else { break };
            damping = (damping / 9.).max(1e-12);
            (self.at, miss) = (at, left);
        }
        miss
    }

    /// Scale rows to unit length once the columns have a peak of one:
    /// no row may drown the others. Reuse those columns for the first fit.
    fn start(&self, table: &Table) -> Option<(Scale, Miss)> {
        let h = self.numbers(table, self.at);
        let powers = powers(&table.rows, self.step);
        let mut columns = [[0.; ROWS]; TERMS + 1];
        let columns = &mut columns[..self.terms.len()];
        self.columns(&h, &table.rows, &powers, columns);
        let mut sizes = [0.; ROWS];
        for column in &*columns {
            let peak = column.iter().fold(f64::MIN_POSITIVE, |p, v| p.max(v.abs()));
            sizes.iter_mut().zip(column).for_each(|(s, v)| *s += (v / peak).powi(2));
        }
        let scale = Scale { powers, weights: sizes.map(|s| s.sqrt().recip()) };
        let miss = Self::project(columns, &scale)?;
        Some((scale, miss))
    }

    fn size(&self) -> usize {
        let one = |t: &Term| t.factor == Factor::One || matches!(t.factor, Factor::Single(_, _, 0));
        let alone = matches!(self.image, Image::Exponential | Image::Logarithm(_)) || (self.image == Image::Reading && self.terms.iter().all(one));
        self.terms.len() + if alone { 0 } else { 1 }
    }

    fn law(&self, table: &Table) -> Option<Expr> {
        let h = self.numbers(table, self.at);
        let m = self.terms.len();
        let (mut values, mut pull) = (Mat::zeros(table.x.len(), m), Mat::zeros(table.x.len(), m));
        for (i, (&x, &y)) in table.x.iter().zip(table.y).enumerate() {
            self.row(&h, x, y, values.row_mut(i), pull.row_mut(i));
        }
        if !values.is_finite() || !pull.is_finite() {
            return None;
        }
        let weights = hidden_number::weights(&values, &pull)?;
        let x = Expr::sym(0);
        let part = |k: usize| {
            let u = |p: i128| x.powr(p, 2);
            let factor = match self.terms[k].factor {
                Factor::One => Expr::one(),
                Factor::Single(link, p, i) => link.of(Expr::float(h[i]) * u(p)),
                Factor::Raised(p) => (Expr::one() + Expr::float(h[0]) * u(p)).pow(&Expr::float(h[1])),
                Factor::Double(link, p) => link.of(Expr::float(h[0]) * u(p) + Expr::float(h[1]) * u(2 * p)),
            };
            u(self.step * self.terms[k].power as i128) * factor
        };
        let below = |k: &usize| self.terms[*k].response != Response::Absent;
        let unit = weights[(0..m).filter(below).min_by_key(|&k| (self.terms[k].power, self.terms[k].factor != Factor::One))?];
        let side = |of: &dyn Fn(usize) -> f64| {
            Expr::sum((0..m).filter_map(|k| {
                let c = of(k) / unit;
                (c != 0.).then(|| if c == 1. { part(k) } else { Expr::float(c) * part(k) })
            }))
        };
        let bottom = side(&|k| if below(&k) { weights[k] } else { 0. });
        let less = (0..m).filter(below).all(|k| self.terms[k].response == Response::LessOne);
        let top = side(&|k| match self.terms[k].response {
            Response::Absent => -weights[k],
            Response::LessOne if !less => weights[k],
            _ => 0.,
        });
        let image = if less { Expr::one() + top / bottom } else { top / bottom };
        let up = |above: bool, gap: Expr| Expr::float(h[1]) + if above { -gap } else { gap };
        Some(match self.image {
            Image::Reading => image,
            Image::Scaled(p) => image.log() * (Expr::one() + Expr::float(h[1]) * x.powr(p, 2)) * Expr::float(1. / h[0]),
            Image::Exponential => image.log() * Expr::float(1. / h[1]),
            Image::Shifted(above) => up(above, image.pow(&Expr::float(1. / h[0]))),
            Image::Logarithm(above) => up(above, image.exp()),
        })
    }
}

fn least(slopes: &[Vector; 2], miss: &Vector) -> [f64; 2] {
    let [a, b] = slopes;
    let (aa, am) = (dot(a, a), dot(a, miss));
    if aa == 0. {
        let bb = dot(b, b);
        return [0., if bb > 0. { (-dot(b, miss) / bb).clamp(-1., 1.) } else { 0. }];
    }
    let f = dot(a, b) / aa;
    let rest: Vector = std::array::from_fn(|i| b[i] - f * a[i]);
    let (rr, rm) = (dot(&rest, &rest), dot(&rest, miss));
    let second = if rr > 0. { (-rm / rr).clamp(-1., 1.) } else { 0. };
    [((-am / aa) - f * second).clamp(-1., 1.), second]
}

fn spread(sorted: &[f64]) -> [usize; ROWS] {
    let n = sorted.len();
    let mut taken = vec![false; n];
    (0..ROWS / 2).for_each(|k| taken[k * (n - 1) / (ROWS / 2 - 1)] = true);
    let (lo, hi) = (sorted[0].ln(), sorted[n - 1].ln());
    for k in 1..=ROWS / 2 {
        let goal = (lo + (hi - lo) * k as f64 / (ROWS / 2 + 1) as f64).exp();
        let near = sorted.partition_point(|v| *v < goal).min(n - 1);
        let free = (0..n).filter(|&i| !taken[i]).min_by_key(|&i| i.abs_diff(near)).expect("more readings than rows");
        taken[free] = true;
    }
    let mut picked = (0..n).filter(|&i| taken[i]);
    std::array::from_fn(|_| picked.next().expect("as many as were taken"))
}

fn clean(sorted: &[(f64, f64)], rows: &[usize; ROWS]) -> bool {
    const AROUND: usize = 8;
    let errors: Vec<f64> = rows
        .iter()
        .map(|&i| {
            let first = i.saturating_sub(AROUND / 2).min(sorted.len() - AROUND - 1);
            let near: Vec<(f64, f64)> = (first..=first + AROUND).filter(|&j| j != i).map(|j| sorted[j]).collect();
            let (x, y) = sorted[i];
            let guess: f64 = (0..near.len())
                .map(|j| near[j].1 * (0..near.len()).filter(|&k| k != j).map(|k| (x - near[k].0) / (near[j].0 - near[k].0)).product::<f64>())
                .sum();
            (guess - y).abs()
        })
        .collect();
    let size = median(&sorted.iter().map(|(_, y)| y.abs()).collect::<Vec<_>>());
    median(&errors) <= CLEAN * size
}

fn turns(sorted: &[(f64, f64)]) -> usize {
    let mut last = 0.;
    let steps = sorted.windows(2).map(|w| w[1].1 - w[0].1).filter(|d| *d != 0.).map(f64::signum);
    steps.filter(|s| std::mem::replace(&mut last, *s) == -s).count()
}

#[derive(Clone, Copy)]
struct Family {
    step: i128,
    image: Image,
    factor: Factor,
    sign: f64,
    less: bool,
    ranges: [(f64, f64); 2],
}

impl Family {
    fn all() -> Vec<Family> {
        let mut all = Vec::new();
        let wide = (-REACH, REACH);
        let log = Link::Fun(Fun::Log);
        let exp = Link::Fun(Fun::Exp);
        for step in [1, 2, 4] {
            let plain = Family { step, image: Image::Reading, factor: Factor::One, sign: 1., less: false, ranges: [wide, wide] };
            for sign in [1., -1.] {
                for p in [step, 2 * step, -step] {
                    all.push(Family { factor: Factor::Raised(p), sign, ranges: [wide, (-3., 3.)], ..plain });
                }
                all.push(Family { factor: Factor::Double(exp, step), sign, ranges: [(-6., 4.), (-6., 4.)], ..plain });
                let lessened = if sign > 0. { &[false, true][..] } else { &[true] };
                for less in lessened {
                    all.push(Family { image: Image::Exponential, sign, less: *less, ranges: [(0., 0.), (-4., 6.)], ..plain });
                }
                for p in [step, 2 * step, -step] {
                    for less in lessened {
                        all.push(Family { image: Image::Scaled(p), sign, less: *less, ranges: [(-3., 5.), (-6., 6.)], ..plain });
                    }
                }
                for above in [false, true] {
                    all.push(Family { image: Image::Shifted(above), sign, ranges: [(-3., 3.), (-6., 5.)], ..plain });
                }
            }
            for link in [log, Link::Root] {
                all.push(Family { factor: Factor::Double(link, step), ..plain });
            }
            for above in [false, true] {
                all.push(Family { image: Image::Logarithm(above), ranges: [(0., 0.), (-6., 5.)], ..plain });
            }
        }
        all
    }

    fn relation(&self, mask: u32, at: [f64; 2]) -> Relation {
        let whole = if self.less { Response::LessOne } else { Response::Whole };
        let term = |j: usize| {
            if self.factor == Factor::One {
                return Term { power: j % BARE, response: if j < BARE { Response::Absent } else { whole }, factor: Factor::One };
            }
            let hidden = (HIDDEN..PLAIN).contains(&j);
            Term { power: power(j), response: if j < RESPONSE { Response::Absent } else { whole }, factor: if hidden { self.factor } else { Factor::One } }
        };
        let terms = (0..WIDTH).filter(|j| mask >> j & 1 == 1).map(term).collect();
        Relation { step: self.step, image: self.image, sign: self.sign, terms, at }
    }
}

const BARE: usize = 5;

impl Table<'_> {
    fn scan(&self, family: Family, supports: &Supports) -> Vec<Relation> {
        let fine = if family.ranges[0].0 == family.ranges[0].1 { STEP / 8. } else { COARSE };
        let grid = family.ranges.map(|(lo, hi)| (0..=((hi - lo) / fine) as usize).map(|k| lo + fine * k as f64).collect::<Vec<_>>());
        let count = supports.masks.len();
        let every = family.relation((1 << if family.factor == Factor::One { 2 * BARE } else { WIDTH }) - 1, [0.; 2]);
        let powers = powers(&self.few, family.step);
        let blank = || vec![f64::NAN; count * grid[1].len()];
        let line = |a: f64, out: &mut [f64]| {
            for (out, &b) in out.chunks_exact_mut(count).zip(&grid[1]) {
                let h = every.numbers(self, [a, b]);
                let mut panel: Panel = [[0.; hidden_number::ROWS]; WIDTH];
                every.columns(&h, &self.few, &powers, &mut panel);
                if hidden_number::normalize(&mut panel) {
                    hidden_number::misses(&panel, supports, out);
                } else {
                    out.fill(f64::NAN);
                }
            }
        };
        let mut found = Vec::new();
        let mut keep = |i: usize, at: [f64; 2]| {
            let mut relation = family.relation(supports.masks[i], at);
            if relation.polish(self) {
                found.push(relation);
            }
        };
        let last = grid[1].len() - 1;
        if let [a] = grid[0][..] {
            let mut here = blank();
            line(a, &mut here);
            for (j, b) in grid[1].iter().enumerate().take(last).skip(1) {
                for i in 0..count {
                    let [before, v, after] = [j - 1, j, j + 1].map(|j| here[j * count + i]);
                    let bend = before + after - 2. * v;
                    let slope = 0.5 * (after - before);
                    if v < before && v < after && v - 0.5 * slope * slope / bend <= DEEPER * v {
                        keep(i, [a, b - fine * slope / bend]);
                    }
                }
            }
            return found;
        }
        let mut starts: Vec<(usize, f64, [f64; 2])> = Vec::new();
        let mut lines = [blank(), blank(), blank()];
        line(grid[0][0], &mut lines[0]);
        line(grid[0][1], &mut lines[1]);
        for k in 1..grid[0].len() - 1 {
            line(grid[0][k + 1], &mut lines[2]);
            for j in 1..last {
                let at = |di: usize, dj: usize| &lines[di][(j + dj - 1) * count..][..count];
                let near: [[&[f64]; 3]; 3] = std::array::from_fn(|di| std::array::from_fn(|dj| at(di, dj)));
                for (i, &v) in near[1][1].iter().enumerate() {
                    let f = |di: usize, dj: usize| near[di][dj][i];
                    if !(v < f(0, 1) && v < f(2, 1) && v < f(1, 0) && v < f(1, 2)) {
                        continue;
                    }
                    if self.patient {
                        starts.push((i, v, [grid[0][k], grid[1][j]]));
                        continue;
                    }
                    let slope = [0.5 * (f(2, 1) - f(0, 1)), 0.5 * (f(1, 2) - f(1, 0))];
                    let bend = [f(2, 1) + f(0, 1) - 2. * v, f(1, 2) + f(1, 0) - 2. * v];
                    let twist = 0.25 * (f(2, 2) + f(0, 0) - f(0, 2) - f(2, 0));
                    let volume = bend[0] * bend[1] - twist * twist;
                    let step = [(twist * slope[1] - bend[1] * slope[0]) / volume, (twist * slope[0] - bend[0] * slope[1]) / volume];
                    let deeper = v + 0.5 * (slope[0] * step[0] + slope[1] * step[1]);
                    if deeper <= DEEPER * v || volume <= 0. {
                        let step = step.map(|s| if volume > 0. { s.clamp(-1., 1.) } else { 0. });
                        keep(i, [grid[0][k] + fine * step[0], grid[1][j] + fine * step[1]]);
                    }
                }
            }
            lines.rotate_left(1);
        }
        starts.sort_by(|a, b| (a.0, a.1).partial_cmp(&(b.0, b.1)).expect("a number"));
        for of_one in starts.chunk_by(|a, b| a.0 == b.0) {
            of_one.iter().take(STARTS).for_each(|&(i, _, at)| keep(i, at));
        }
        found
    }
}

pub fn recover(x: &Mat, y: &[f64], schedule: Schedule) -> Option<Formula> {
    search(x, y, 0., false, schedule)
}

/// [`recover`] for readings that are results themselves, each with a relative
/// error of up to `blur`. It takes its time.
pub(super) fn recover_blurred(x: &Mat, y: &[f64], blur: f64, schedule: Schedule) -> Option<Formula> {
    search(x, y, blur, true, schedule)
}

fn search(x: &Mat, y: &[f64], blur: f64, patient: bool, schedule: Schedule) -> Option<Formula> {
    let input = x.col(0);
    if x.cols() != 1 || y.len() < FEWEST || input.iter().any(|v| *v <= 0.) {
        return None;
    }
    let mut sorted: Vec<(f64, f64)> = input.iter().copied().zip(y.iter().copied()).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    sorted.dedup_by_key(|r| r.0);
    if sorted.len() < FEWEST {
        return None;
    }
    let rows = spread(&sorted.iter().map(|r| r.0).collect::<Vec<_>>());
    if sorted[sorted.len() - 1].0 < WIDE * sorted[0].0 || turns(&sorted) > TURNS || !clean(&sorted, &rows) {
        return None;
    }
    let (low, high) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    let few = std::array::from_fn(|k| sorted[rows[k * (ROWS - 1) / (hidden_number::ROWS - 1)]]);
    let between = (0..sorted.len()).filter(|i| !rows.contains(i)).collect::<Vec<_>>();
    let others = std::array::from_fn(|k| sorted[between[k * (between.len() - 1) / (ROWS - 1)]]);
    let table = Table { x: &input, y, rows: rows.map(|i| sorted[i]), others, few, middle: median(&input), low, high, blur, patient };

    let every: Vec<usize> = (0..WIDTH).collect();
    let linked = Supports::new(&every, TERMS - 1, &|m| {
        let constants = (m & 1) + (m >> PLAIN & 1);
        lawful(Link::Root, m) && constants >= if m.count_ones() as usize == TERMS - 1 { 2 } else { 1 }
    });
    let bare = Supports::new(&every[..2 * BARE], TERMS, &|m| {
        let (above, below) = (m & ((1 << BARE) - 1), m >> BARE);
        m.count_ones() >= 3 && above != 0 && below != 0 && (above | below) & 1 == 1
    });
    let scan = |family: Family| table.scan(family, if family.factor == Factor::One { &bare } else { &linked });
    let families = Family::all();
    let mut found: Vec<Relation> = match schedule {
        Schedule::Sequential => families.into_iter().flat_map(scan).collect(),
        Schedule::Concurrent => families.into_par_iter().flat_map_iter(scan).collect(),
    };
    found.extend(hidden_number::far(&input, y, schedule).into_iter().filter_map(|mut r| r.polish(&table).then_some(r)));
    let mut law = |more: Vec<Relation>| {
        found.extend(more);
        found.sort_by_key(Relation::size);
        hidden_number::settle(found.iter().filter_map(|r| Some((r.size(), r.law(&table)?))), "two_numbers", x, y, blur)
    };
    let clouds = meeting::clouds(&table);
    law(meeting::search(&table, &clouds, 1..=meeting::LONGEST - 1, schedule))
        .or_else(|| law(meeting::search(&table, &clouds, meeting::LONGEST..=meeting::LONGEST, schedule)))
}

#[cfg(test)]
mod tests {
    use eqfind_core::Columns;
    use eqfind_core::expr::parse;

    use super::*;

    fn table(law: &str, lo: f64, hi: f64) -> (Mat, Vec<f64>) {
        let x = Mat::from_fn(400, 1, |i, _| lo * (hi / lo).powf(((i * 77) % 400) as f64 / 399.));
        let y = Columns::new(&x).eval(&parse(law).unwrap());
        (x, y)
    }

    #[test]
    fn both_numbers_are_found_wherever_the_rest_is_linear() {
        for (law, lo, hi) in [
            ("(1 + 0.2*x0*asinh(7.3*x0) + (0.27 - 0.15*exp(-90*x0**2))*x0**2)/(1 + 0.2*x0*asinh(7.3*x0) + 0.004*x0**4)", 0.03, 3.),
            ("1 + 0.79*(exp(-0.0027*x0**2) - exp(-0.68*x0**2))", 0.03, 3.),
            ("0.4 - 0.3*x0 + 1.2*log(1 + 0.7*x0) + 0.8*x0*atan(2.3*x0)", 0.1, 20.),
            ("1 + 0.12*x0**2/(1 + 0.21*x0**2)**0.83", 0.03, 3.),
            ("0.7 + 0.31*x0*exp(-0.9*x0 + 0.17*x0**2)", 0.1, 4.),
            ("-0.06*(1 + 0.21*x0)*log(1 + 1/(0.47*sqrt(x0) + 0.22*x0 + 0.1*x0**(3/2) + 0.03*x0**2))", 0.1, 20.),
            ("1.8 - 0.8*exp(-0.016*x0 - 0.23*x0**2 - 0.036*x0**3)", 0.03, 3.),
            ("-0.06 + 0.031*log(1 + (2.1*x0**2 + 1.7*x0**4)/(1 + 0.8*x0**2 + 0.65*x0**4))", 0.03, 3.),
            ("(1 + 0.22*x0**2 + 0.22*x0**2*exp(-0.0028*x0**2))/(1 + 0.22*x0**2)", 0.4, 4.),
            ("2.1/x0**2 - 0.0025*log(1 + 820*x0)/x0**3", 0.1, 20.),
        ] {
            let (x, y) = table(law, lo, hi);
            let model = recover(&x, &y, Schedule::Concurrent).unwrap_or_else(|| panic!("nothing for {law}"));
            let (x, y) = table(law, hi, 1.5 * hi);
            let error = Columns::new(&x).eval(&model.expression).iter().zip(&y).map(|(p, t)| ((p - t) / t).abs()).fold(0., f64::max);
            assert!(error < 1e-8, "{law}: {error:e}");
        }
    }

    #[test]
    fn a_patient_search_follows_the_valleys() {
        for law in [
            "-0.034*(1 + 0.11*x0)*log(1 + 1/(0.35*sqrt(x0) + 0.12*x0 + 0.03*x0**(3/2) + 0.017*x0**2))",
            "-0.4*(1 + 0.6*x0)*log(1 + 1/(1.9*sqrt(x0) + 0.7*x0 + 0.5*x0**(3/2) + 0.2*x0**2))",
        ] {
            let (x, y) = table(law, 0.1, 20.);
            let model = recover_blurred(&x, &y, 0., Schedule::Concurrent).unwrap_or_else(|| panic!("nothing for {law}"));
            let (x, y) = table(law, 20., 30.);
            let error = Columns::new(&x).eval(&model.expression).iter().zip(&y).map(|(p, t)| ((p - t) / t).abs()).fold(0., f64::max);
            assert!(error < 1e-8, "{law}: {error:e}");
        }
    }

    #[test]
    fn nothing_is_claimed_that_the_readings_do_not_decide() {
        for (law, lo, hi) in [
            ("(1 - 1.5*(((0.014/x0)*sqrt(1 + (0.014/x0)**2) - asinh(0.014/x0))/(0.014/x0)**2)**2)/x0", 0.1, 20.),
            ("log(1 + 1.9*x0)*exp(-0.31*x0) + atan(0.17*x0**2)*sqrt(1 + 0.4*x0)", 0.1, 5.),
        ] {
            let (x, y) = table(law, lo, hi);
            assert!(recover(&x, &y, Schedule::Concurrent).is_none(), "{law}");
        }
    }

    #[test]
    fn noise_is_told_from_a_law() {
        let (x, mut y) = table("1 + 0.12*x0**2/(1 + 0.21*x0**2)**0.83", 0.03, 3.);
        assert!(recover(&x, &y, Schedule::Concurrent).is_some());
        y.iter_mut().enumerate().for_each(|(i, v)| *v *= 1. + 1e-6 * ((i * 37) % 11) as f64);
        assert!(recover(&x, &y, Schedule::Concurrent).is_none());
    }
}
