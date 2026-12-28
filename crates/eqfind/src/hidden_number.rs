use eqfind_core::check;
use eqfind_core::linalg::{lstsq, median};
use eqfind_core::schedule::Schedule;
use eqfind_core::{Columns, Expr, Formula, Fun, Mat};
use rayon::prelude::*;

use crate::imitation::{MEASURED, UNITS, rounding};
use crate::symbolic;
use crate::two_numbers::{Factor, Relation, Response, Term};

pub(super) const HIDDEN: usize = 5;
pub(super) const RESPONSE: usize = HIDDEN + 4;
pub(super) const PLAIN: usize = RESPONSE + 4;
pub(super) const WIDTH: usize = PLAIN + 4;
pub(super) const TERMS: usize = 6;
pub(super) const ROWS: usize = 16;
const GRID: i32 = 92;
const REACH: f64 = 7.1875;
const STEP: f64 = 2. * REACH / GRID as f64;
const ORDINARY: i32 = 32;
const FINE: i32 = 8;
pub(super) const DEPENDENT: f64 = 1e-26;
const SINK: f64 = 0.3;
const FITTED: usize = 4000;
const APART: f64 = 1e-6;
const ROUNDING: f64 = 1e-29;
/// What a relation may miss, in units of the error of the readings: that of
/// several columns adds up.
const BLURRED: f64 = 4.;
/// Hidden exponents this near to one of the lattice only repeat a column.
const REPEATED: f64 = 2e-3;

#[derive(Clone, Copy)]
enum Reach {
    Ordinary,
    Far,
}

pub(super) fn power(column: usize) -> usize {
    column - [PLAIN, RESPONSE, HIDDEN, 0].into_iter().find(|&first| first <= column).expect("a block")
}

fn hidden(column: usize) -> bool {
    (HIDDEN..PLAIN).contains(&column)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Link {
    Fun(Fun),
    Root,
    Power,
    Response,
}

#[derive(Clone, Copy, Debug)]
struct Family {
    link: Link,
    step: i128,
    power: i128,
    sign: f64,
}

impl Family {
    fn all() -> Vec<Family> {
        let mut all = Vec::new();
        for step in [1, 2, 4] {
            for link in [Link::Fun(Fun::Log), Link::Fun(Fun::Asinh), Link::Fun(Fun::Exp), Link::Fun(Fun::Atan), Link::Root] {
                for power in [step, 2 * step, -step, -2 * step] {
                    if power > 0 || link != Link::Fun(Fun::Atan) {
                        all.push(Family { link, step, power, sign: 1. });
                    }
                }
            }
            for link in [Link::Power, Link::Response] {
                all.extend([1., -1.].map(|sign| Family { link, step, power: 0, sign }));
            }
        }
        all
    }

    fn hidden(&self, at: f64, middle: f64) -> f64 {
        let unit = if self.power == 0 { 1. } else { middle.powf(-self.power as f64 / 2.) };
        self.sign * unit * at.exp()
    }

    fn pieces(&self, reach: Reach) -> Vec<std::ops::RangeInclusive<i32>> {
        let end = match self.link {
            Link::Fun(Fun::Exp) => (2.5 / STEP) as i32,
            Link::Power => (2. / STEP) as i32,
            _ => GRID / 2,
        };
        let ordinary = -ORDINARY..=end.min(ORDINARY);
        match reach {
            Reach::Ordinary => vec![ordinary],
            Reach::Far => vec![-GRID / 2..=1 - ORDINARY, ORDINARY - 1..=end],
        }
    }

    fn repeats(&self, at: f64) -> bool {
        let halves = 2. * self.hidden(at, 1.);
        self.link == Link::Power && (halves - halves.round()).abs() <= REPEATED * halves.abs()
    }

    fn value(&self, h: f64, x: f64) -> f64 {
        let u = h * half_power(x, self.power);
        match self.link {
            Link::Fun(Fun::Log) => u.ln_1p(),
            Link::Fun(Fun::Exp) => (-u).exp(),
            Link::Fun(f) => f.apply(u),
            Link::Root => (1. + u).sqrt(),
            Link::Power => x.powf(h),
            Link::Response => 0.,
        }
    }

    fn symbol(&self, h: f64) -> Expr {
        let x = Expr::sym(0);
        let u = || Expr::float(h) * x.powr(self.power, 2);
        match self.link {
            Link::Fun(Fun::Log) => (Expr::one() + u()).log(),
            Link::Fun(Fun::Exp) => (-u()).exp(),
            Link::Fun(f) => u().apply(f),
            Link::Root => (Expr::one() + u()).sqrt(),
            Link::Power => x.pow(&Expr::float(h)),
            Link::Response => Expr::zero(),
        }
    }

    fn row(&self, h: f64, x: f64, y: f64, columns: impl Iterator<Item = usize>, out: &mut [f64]) {
        let g = self.value(h, x);
        let y = if self.link == Link::Response { y.abs().powf(h) } else { y };
        let powers: [f64; HIDDEN] = std::array::from_fn(|j| half_power(x, self.step * j as i128));
        for (v, j) in out.iter_mut().zip(columns) {
            *v = powers[power(j)] * if j >= RESPONSE { y } else { 1. } * if hidden(j) { g } else { 1. };
        }
    }
}

pub(super) fn half_power(x: f64, halves: i128) -> f64 {
    let whole = x.powi((halves / 2) as i32);
    if halves % 2 == 0 { whole } else { whole * x.sqrt().powi((halves % 2) as i32) }
}

pub(super) type Column = [f64; ROWS];
pub(super) type Panel = [Column; WIDTH];

fn dot(a: &Column, b: &Column) -> f64 {
    let mut lanes = [0.; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for k in 0..4 {
            lanes[k] += a[k] * b[k];
        }
    }
    lanes[0] + lanes[1] + (lanes[2] + lanes[3])
}

fn without(b: &Column, a: &Column, scale: f64) -> Column {
    let f = dot(a, b) * scale;
    std::array::from_fn(|i| b[i] - f * a[i])
}

pub(super) struct Supports {
    nodes: Vec<Node>,
    width: usize,
    pub(super) masks: Vec<u32>,
}

struct Node {
    depth: usize,
    column: usize,
    leaves: std::ops::Range<usize>,
    next: usize,
}

impl Supports {
    pub(super) fn new(columns: &[usize], terms: usize, lawful: &dyn Fn(u32) -> bool) -> Supports {
        let mut all = Supports { nodes: Vec::new(), width: columns.last().map_or(0, |j| j + 1), masks: Vec::new() };
        all.extend(columns, terms, lawful, 0, 0);
        all
    }

    fn extend(&mut self, columns: &[usize], terms: usize, lawful: &dyn Fn(u32) -> bool, depth: usize, above: u32) {
        for (i, &column) in columns.iter().enumerate() {
            let (set, behind) = (above | 1 << column, &columns[i + 1..]);
            let (at, first) = (self.nodes.len(), self.masks.len());
            self.masks.extend(behind.iter().map(|&b| set | 1 << b).filter(|m| lawful(*m)));
            self.nodes.push(Node { depth, column, leaves: first..self.masks.len(), next: 0 });
            if depth + 2 < terms {
                self.extend(behind, terms, lawful, depth + 1, set);
            }
            // An empty subtree has no scores to compute or invalidate, even
            // when its pivot is dependent. Keep the other subtrees in order.
            if first == self.masks.len() {
                self.nodes.pop();
            } else {
                self.nodes[at].next = self.nodes.len();
            }
        }
    }
}

pub(super) fn lawful(link: Link, mask: u32) -> bool {
    let any = |test: &dyn Fn(usize) -> bool| (0..WIDTH).any(|j| mask >> j & 1 == 1 && test(j));
    mask.count_ones() >= 3 && any(&|j| j < RESPONSE) && any(&|j| j >= RESPONSE) && any(&|j| power(j) == 0) && (link == Link::Response || any(&hidden))
}

pub(super) fn misses(panel: &Panel, supports: &Supports, out: &mut [f64]) {
    let mut left = [[[0.; ROWS]; WIDTH]; TERMS - 1];
    left[0] = *panel;
    let mut at = 0;
    while let Some(node) = supports.nodes.get(at) {
        let (above, below) = left.split_at_mut(node.depth + 1);
        let (done, rest) = above[node.depth].split_at(node.column + 1);
        let q = &done[node.column];
        let size = dot(q, q);
        if size <= DEPENDENT {
            let end = supports.nodes.get(node.next).map_or(supports.masks.len(), |n| n.leaves.start);
            out[node.leaves.start..end].fill(f64::NAN);
            at = node.next;
            continue;
        }
        let scale = 1. / size;
        if node.next > at + 1 {
            for (b, column) in below[0][node.column + 1..supports.width].iter_mut().zip(rest) {
                *b = without(column, q, scale);
            }
            for (v, m) in out[node.leaves.clone()].iter_mut().zip(&supports.masks[node.leaves.clone()]) {
                let b = &below[0][31 - m.leading_zeros() as usize];
                *v = dot(b, b);
            }
        } else {
            for (v, m) in out[node.leaves.clone()].iter_mut().zip(&supports.masks[node.leaves.clone()]) {
                let b = without(&above[node.depth][31 - m.leading_zeros() as usize], q, scale);
                *v = dot(&b, &b);
            }
        }
        at += 1;
    }
}

fn missed(panel: &Panel, columns: &[usize]) -> f64 {
    let mut left: [Column; TERMS] = [[0.; ROWS]; TERMS];
    let left = &mut left[..columns.len()];
    left.iter_mut().zip(columns).for_each(|(c, &j)| *c = panel[j]);
    for k in 1..left.len() {
        let (done, rest) = left.split_at_mut(k);
        let q = &done[k - 1];
        let size = dot(q, q);
        if size <= DEPENDENT {
            return f64::NAN;
        }
        rest.iter_mut().for_each(|b| *b = without(b, q, 1. / size));
    }
    let last = &left[left.len() - 1];
    dot(last, last)
}

fn sinks(before: f64, here: f64, after: f64) -> bool {
    here <= SINK * 0.5 * (before + after) && here <= before && here <= after
}

fn shift(before: f64, here: f64, after: f64) -> f64 {
    0.5 * (before - after) / (before + after - 2. * here)
}

pub(super) fn panel(rows: &[(f64, f64); ROWS], fill: impl Fn(f64, f64, &mut [f64])) -> Option<Box<Panel>> {
    let mut panel = Box::new([[0.; ROWS]; WIDTH]);
    let mut row = [0.; WIDTH];
    for (i, &(x, y)) in rows.iter().enumerate() {
        fill(x, y, &mut row);
        panel.iter_mut().zip(&row).for_each(|(c, v)| c[i] = *v);
    }
    normalize(&mut panel).then_some(panel)
}

pub(super) fn normalize(panel: &mut Panel) -> bool {
    for column in panel.iter_mut() {
        let peak = column.iter().fold(0_f64, |p, v| p.max(v.abs()));
        if !peak.is_finite() {
            return false;
        }
        column.iter_mut().for_each(|v| *v /= peak.max(f64::MIN_POSITIVE));
    }
    for i in 0..ROWS {
        let size = panel.iter().map(|c| c[i] * c[i]).sum::<f64>().sqrt();
        panel.iter_mut().for_each(|c| c[i] /= size);
    }
    for column in panel.iter_mut() {
        let size = dot(column, column).sqrt().max(f64::MIN_POSITIVE);
        column.iter_mut().for_each(|v| *v /= size);
    }
    true
}

struct Candidate {
    family: Family,
    columns: Vec<usize>,
    at: f64,
}

struct Search<'a> {
    x: &'a [f64],
    y: &'a [f64],
    rows: [(f64, f64); ROWS],
    middle: f64,
    /// Squares below this are the error of the readings.
    floor: f64,
}

impl<'a> Search<'a> {
    fn new(x: &'a [f64], y: &'a [f64], blur: f64) -> Search<'a> {
        let mut order: Vec<usize> = (0..y.len()).collect();
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
        let rows = std::array::from_fn(|k| order[k * (y.len() - 1) / (ROWS - 1)]).map(|i: usize| (x[i], y[i]));
        let floor = ROUNDING.max((BLURRED * blur).powi(2));
        Search { x, y, rows, middle: median(&x.iter().map(|v| v.abs()).collect::<Vec<_>>()), floor }
    }

    fn candidates(&self, families: Vec<Family>, reach: Reach, schedule: Schedule) -> Vec<Candidate> {
        let every: Vec<usize> = (0..WIDTH).collect();
        let unlinked: Vec<usize> = (0..WIDTH).filter(|j| !hidden(*j)).collect();
        let linked = Supports::new(&every, TERMS, &|m| lawful(Link::Root, m));
        let bare = Supports::new(&unlinked, TERMS, &|m| lawful(Link::Response, m));
        let explore = |family: Family| {
            let supports = if family.link == Link::Response { &bare } else { &linked };
            let mut found = self.nominate(family, supports, reach);
            found.retain_mut(|c| self.descend(c).inspect(|at| c.at = *at).is_some());
            found
        };
        let mut found: Vec<Candidate> = match schedule {
            Schedule::Sequential => families.into_iter().flat_map(explore).collect(),
            Schedule::Concurrent => families.into_par_iter().flat_map_iter(explore).collect(),
        };
        found.sort_by_key(|c| c.columns.len());
        found
    }

    fn panel(&self, family: &Family, at: f64) -> Option<Box<Panel>> {
        let h = family.hidden(at, self.middle);
        panel(&self.rows, |x, y, row| family.row(h, x, y, 0..WIDTH, row))
    }

    fn nominate(&self, family: Family, supports: &Supports, reach: Reach) -> Vec<Candidate> {
        let blank = || vec![f64::NAN; supports.masks.len()];
        let mut seen = [blank(), blank(), blank()];
        let pieces = family.pieces(reach);
        let end = GRID / 2 * FINE;
        let mut fine: Vec<Option<Option<Box<Panel>>>> = vec![None; 2 * end as usize + 1];
        let place = |j: i32| f64::from(j) * STEP / f64::from(FINE);
        let mut found = Vec::new();
        for (offset, k) in pieces.into_iter().flat_map(|piece| piece.enumerate()) {
            seen.rotate_left(1);
            match self.panel(&family, place(k * FINE)) {
                Some(panel) => misses(&panel, supports, &mut seen[2]),
                None => seen[2].fill(f64::NAN),
            }
            if offset < 2 {
                continue;
            }
            let [before, here, after] = &seen;
            for (i, ((a, b), c)) in before.iter().zip(here).zip(after).enumerate() {
                // A collapsed response column can vanish at every grid
                // point. Three indistinguishable residuals locate no
                // parameter, even when the middle one is exactly zero.
                // Apply the resolution test only to the coarse bracket:
                // a genuine minimum may flatten during refinement.
                if !sinks(*a, *b, *c) || a.max(*c) <= ROUNDING {
                    continue;
                }
                let mut mask = supports.masks[i];
                let mut columns = [0; TERMS];
                let columns = &mut columns[..mask.count_ones() as usize];
                for j in &mut *columns {
                    *j = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                }
                let near: [f64; 2 * FINE as usize + 1] = std::array::from_fn(|j| {
                    // The three coarse scores are the same projections in
                    // the same column order as the corresponding fine fits.
                    if j % FINE as usize == 0 {
                        return [*a, *b, *c][j / FINE as usize];
                    }
                    let j = (k - 2) * FINE + j as i32;
                    let panel = fine[(j + end) as usize].get_or_insert_with(|| self.panel(&family, place(j)));
                    panel.as_ref().map_or(f64::NAN, |panel| missed(panel, columns))
                });
                let low = (1..near.len() - 1).min_by(|&i, &j| near[i].total_cmp(&near[j])).expect("a grid");
                let [a, b, c] = [near[low - 1], near[low], near[low + 1]];
                if sinks(a, b, c) || b.abs() <= self.floor {
                    let shift = Some(shift(a, b, c)).filter(|s| s.abs() <= 1.).unwrap_or(0.);
                    let at = place((k - 2) * FINE + low as i32) + shift * place(1);
                    if !family.repeats(at) {
                        found.push(Candidate { family, columns: columns.to_vec(), at });
                    }
                }
            }
        }
        found
    }

    fn descend(&self, candidate: &Candidate) -> Option<f64> {
        let miss = |at: f64| self.panel(&candidate.family, at).map_or(f64::NAN, |panel| missed(&panel, &candidate.columns));
        let (mut at, mut step) = (candidate.at, STEP / f64::from(2 * FINE));
        while step > 1e-9 {
            if candidate.family.repeats(at) {
                return None;
            }
            let [before, here, after] = [-1., 0., 1.].map(|k| miss(at + k * step));
            if !sinks(before, here, after) {
                return (here < self.floor).then_some(at);
            }
            let steps = [shift(before, here, after), shift(before.sqrt(), here.sqrt(), after.sqrt())];
            let near = steps.map(|s| at + s.clamp(-1., 1.) * step).map(|at| (miss(at), at));
            at = near.into_iter().fold((here, at), |a, b| if b.0 < a.0 { b } else { a }).1;
            step /= 8.;
        }
        Some(at)
    }

    fn law(&self, candidate: &Candidate) -> Option<Expr> {
        let Candidate { family, columns, at } = candidate;
        let h = family.hidden(*at, self.middle);
        let table = Mat::from_rows(
            &self
                .x
                .iter()
                .zip(self.y)
                .map(|(&x, &y)| {
                    let mut row = vec![0.; columns.len()];
                    family.row(h, x, y, columns.iter().copied(), &mut row);
                    row
                })
                .collect::<Vec<_>>(),
        );
        let pull = Mat::from_fn(table.rows(), table.cols(), |i, k| if columns[k] >= RESPONSE { table[(i, k)] } else { 0. });
        let weights = weights(&table, &pull)?;
        let first = (0..columns.len()).filter(|&k| columns[k] >= RESPONSE).min_by_key(|&k| (power(columns[k]), columns[k] < PLAIN))?;
        let unit = weights[first];
        let (g, x) = (family.symbol(h), Expr::sym(0));
        let side = |response: bool| {
            let terms = columns.iter().zip(&weights).filter(|(j, _)| (**j >= RESPONSE) == response).map(|(&j, c)| {
                let c = if *c == unit { Expr::one() } else { Expr::float(c / unit) };
                c * x.powr(family.step * power(j) as i128, 2) * if hidden(j) { g.clone() } else { Expr::one() }
            });
            Expr::sum(terms.collect::<Vec<_>>())
        };
        let ratio = -side(false) / side(true);
        if family.link != Link::Response {
            return Some(ratio);
        }
        let root = ratio.pow(&Expr::float(1. / h));
        Some(if self.y[0] > 0. { root } else { -root })
    }
}

pub(super) fn weights(table: &Mat, pull: &Mat) -> Option<Vec<f64>> {
    let w = table.cols();
    let mut sizes = table.row_norms();
    let mut weights = Vec::new();
    for _ in 0..3 {
        let mut scaled = table.clone();
        for (row, size) in scaled.as_mut_slice().chunks_exact_mut(w).zip(&sizes) {
            row.iter_mut().for_each(|v| *v /= size);
        }
        let norms = scaled.col_norms();
        let design = Mat::from_fn(scaled.rows(), w - 1, |i, j| scaled[(i, j)] / norms[j]);
        let target: Vec<f64> = scaled.col(w - 1).iter().map(|v| v / norms[w - 1]).collect();
        weights = lstsq(&design, &target, Some(1e-15)).ok()?.x;
        weights.push(-1.);
        weights.iter_mut().zip(&norms).for_each(|(c, n)| *c /= n);
        sizes = pull.row_iter().map(|row| row.iter().zip(&weights).map(|(v, w)| v * w).sum::<f64>().abs()).collect();
        let least = 1e-3 * median(&sizes);
        sizes.iter_mut().for_each(|s| *s = s.max(least));
    }
    Some(weights)
}

fn tolerances(x: &[f64], y: &[f64], order: &[usize]) -> Vec<f64> {
    let mut out = rounding(y, 0);
    let steps = rounding(x, MEASURED);
    for k in 0..order.len() {
        let (a, b) = (order[k.saturating_sub(1)], order[(k + 1).min(order.len() - 1)]);
        if x[a] != x[b] {
            out[order[k]] += steps[order[k]] * ((y[b] - y[a]) / (x[b] - x[a])).abs();
        }
    }
    out
}

pub fn recover(x: &Mat, y: &[f64], schedule: Schedule) -> Option<Formula> {
    recover_blurred(x, y, 0., schedule)
}

/// [`recover`] for readings that are results themselves, each with a relative
/// error of up to `blur`.
pub(super) fn recover_blurred(x: &Mat, y: &[f64], blur: f64, schedule: Schedule) -> Option<Formula> {
    let input = x.col(0);
    if x.cols() != 1 || y.len() < 4 * TERMS || input.contains(&0.) {
        return None;
    }
    let positive = input.iter().all(|v| *v > 0.);
    // The inverse of a power of |y| can restore only one strict sign.
    // Exclude impossible inverses before generating and fitting supports.
    let signed = y.iter().all(|v| *v > 0.) || y.iter().all(|v| *v < 0.);
    let families =
        Family::all().into_iter().filter(|f| positive || (f.step > 1 && f.link != Link::Power)).filter(|f| f.link != Link::Response || signed).collect();
    let search = Search::new(&input, y, blur);
    let found = search.candidates(families, Reach::Ordinary, schedule);
    settle(found.iter().filter_map(|c| Some((c.columns.len(), search.law(c)?))), "hidden_number", x, y, blur)
}

pub(super) fn far(x: &[f64], y: &[f64], schedule: Schedule) -> Vec<Relation> {
    let families = Family::all().into_iter().filter(|f| !matches!(f.link, Link::Power | Link::Response)).collect();
    let relation = |Candidate { family, columns, at }: Candidate| {
        let term = |j: usize| Term {
            power: power(j),
            response: if j < RESPONSE { Response::Absent } else { Response::Whole },
            factor: if hidden(j) { Factor::Single(family.link, family.power, 0) } else { Factor::One },
        };
        Relation::between(family.step, columns.into_iter().map(term).collect(), [at, 0.])
    };
    Search::new(x, y, 0.).candidates(families, Reach::Far, schedule).into_iter().map(relation).collect()
}

/// The first of some laws, given with their size and the shortest first, that
/// reproduces the readings to rounding, and to their relative error `blur`, on
/// all but a few rows.
pub(super) fn settle(laws: impl Iterator<Item = (usize, Expr)>, method: &str, x: &Mat, y: &[f64], blur: f64) -> Option<Formula> {
    let input = x.col(0);
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by(|&a, &b| input[a].total_cmp(&input[b]));
    let mut tolerances = tolerances(&input, y, &order);
    tolerances.iter_mut().zip(y).for_each(|(u, v)| *u += blur / UNITS * v.abs());
    // An imitation can match most rows and drift on the others.
    let faithful = |law: &Formula| {
        let missed = Columns::new(x).eval(&law.expression).into_iter().zip(y).zip(&tolerances).filter(|((p, t), u)| !((p - *t).abs() <= UNITS * *u));
        missed.count() <= y.len() / 20
    };
    let mut laws = laws.take(FITTED).filter_map(|(size, law)| Some((size, check::matched(&law, method, x, y).filter(faithful)?)));
    let (size, law) = laws.next()?;
    let (lo, hi) = (input[order[0]], input[order[y.len() - 1]]);
    let outside = |near: f64, far: f64| if lo * hi > 0. { near * (near / far).sqrt() } else { near + 0.5 * (near - far) };
    let beyond = Mat::from_cols(&[[outside(lo, hi), outside(hi, lo)]]);
    let ends = |law: &Formula| Columns::new(&beyond).eval(&law.expression);
    let here = ends(&law);
    if laws.take_while(|(n, _)| *n == size).any(|(_, other)| here.iter().zip(ends(&other)).any(|(a, b)| (a - b).abs() > APART * a.abs())) {
        return None;
    }
    Some(symbolic(&law.expression, method, x, y).filter(faithful).unwrap_or(law))
}

#[cfg(test)]
mod tests {
    use eqfind_core::expr::parse;

    use super::*;

    fn table(law: &str, lo: f64, hi: f64) -> (Mat, Vec<f64>) {
        let x = Mat::from_fn(400, 1, |i, _| lo * (hi / lo).powf(((i * 77) % 400) as f64 / 399.));
        let y = Columns::new(&x).eval(&parse(law).unwrap());
        (x, y)
    }

    fn beyond(law: &str, lo: f64, hi: f64) -> f64 {
        let (x, y) = table(law, lo, hi);
        let Some(model) = recover(&x, &y, Schedule::Concurrent) else { return f64::INFINITY };
        let (x, y) = table(law, hi, 2. * hi);
        Columns::new(&x).eval(&model.expression).iter().zip(&y).map(|(p, t)| ((p - t) / t).abs()).fold(0., f64::max)
    }

    #[test]
    fn a_dependent_pivot_invalidates_only_its_descendants() {
        let mut panel = [[0.; ROWS]; WIDTH];
        let columns = [1, 3, 6, 9, 12];
        for (i, &j) in columns.iter().enumerate() {
            panel[j][i] = 1.;
        }
        panel[6] = panel[3];
        let supports = Supports::new(&columns, 4, &|m| m.count_ones() >= 3 && m & (1 << 1) != 0);
        let mut scores = vec![-1.; supports.masks.len()];
        misses(&panel, &supports, &mut scores);
        let score = |mask| scores[supports.masks.iter().position(|&m| m == mask).unwrap()];
        let pair = (1 << 1) | (1 << 3);
        assert_eq!(score(pair | (1 << 6)), 0.);
        assert!(score(pair | (1 << 6) | (1 << 9)).is_nan());
        assert_eq!(score(pair | (1 << 9) | (1 << 12)), 1.);
    }

    #[test]
    fn isolated_responses_do_not_identify_a_continuous_parameter() {
        let x = Mat::from_fn(128, 1, |i, _| 0.25 + i as f64 / 8.);
        // Include an endpoint (on the screen) and an interior observation
        // that is absent from the initial quantile grid.
        for i in [0, 101] {
            let mut y = vec![0.; x.rows()];
            y[i] = -2.;
            assert!(recover(&x, &y, Schedule::Sequential).is_none());
        }
    }

    #[test]
    fn one_hidden_number_is_found_wherever_the_rest_is_linear() {
        for (law, lo, hi) in [
            ("(1 + 0.37*x0)*log(1 + 1.9/sqrt(x0))", 0.1, 20.),
            ("(0.31 + 1.7*x0**2)/(1 + 0.43*x0*asinh(5.3*x0))", 0.05, 4.),
            ("(1 + 0.8*x0**2 + 2.7*x0**3)**0.137", 0.05, 4.),
            ("0.9 + 1.3*x0 - (0.6 + 0.21*x0**2)*exp(-0.77*x0**2)", 0.05, 4.),
            ("2.3*x0*atan(0.61*x0)/(x0 + 1.4)", 0.1, 20.),
            ("(1.2 + x0)/(0.7 + 2.9*x0**1.83)", 0.1, 20.),
            ("0.03*((1 + (x0/13)**3)*log(1 + 13/x0) + x0/26 - (x0/13)**2 - 1/3)", 0.1, 20.),
        ] {
            let error = beyond(law, lo, hi);
            assert!(error < 1e-9, "{law}: {error:e}");
        }
    }

    #[test]
    fn other_laws_are_not_mistaken_for_this_kind() {
        for (law, lo, hi) in [("log(1 + 1.9*x0)*exp(-0.31*x0) + atan(0.17*x0**2)", 0.1, 5.), ("0.2*cos(x0) - 0.3*exp(sin(0.7*x0))", 113.7, 114.4)] {
            let (x, y) = table(law, lo, hi);
            assert!(recover(&x, &y, Schedule::Concurrent).is_none(), "{law}");
        }
    }
}
