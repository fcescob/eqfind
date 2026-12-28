use rustc_hash::FxHashSet;

use crate::cost;
use crate::law::{Fun, Sum, Term};
use crate::profile::{Profile, profiles};

#[derive(Clone, Copy, Debug)]
enum Recipe {
    Var(usize),
    Power(u32, f32),
    Fun(Fun, f64, u32),
    Product(u32, u32),
    Sum(u32, f64, u32, f64),
    Shift(u32, f64, f64),
    Profile(Profile),
}

const STEP: f64 = 0.25;
const LEVELS: usize = 160;

fn level(cost: f64) -> usize {
    (cost / STEP).round() as usize
}

pub(crate) struct Bank {
    n: usize,
    values: Vec<f32>,
    pub cost: Vec<f32>,
    recipe: Vec<Recipe>,
    pub sum: Vec<bool>,
}

const LANES: usize = 8;

#[inline]
fn total<const K: usize>(values: &[f32], u: &[f32], v: &[f32], f: impl Fn(f32, f32, f32) -> [f32; K]) -> [f32; K] {
    let mut lanes = [[0_f32; LANES]; K];
    let (x, xs) = values.as_chunks::<LANES>();
    let (a, r#as) = u.as_chunks::<LANES>();
    let (b, bs) = v.as_chunks::<LANES>();
    for ((x, a), b) in x.iter().zip(a).zip(b) {
        for i in 0..LANES {
            let t = f(x[i], a[i], b[i]);
            for k in 0..K {
                lanes[k][i] += t[k];
            }
        }
    }
    for ((&x, &a), &b) in xs.iter().zip(r#as).zip(bs) {
        let t = f(x, a, b);
        for k in 0..K {
            lanes[k][0] += t[k];
        }
    }
    lanes.map(|l| l.iter().sum())
}

struct Sieve {
    u: Vec<f32>,
    v: Vec<f32>,
    seen: FxHashSet<(i32, i32, bool)>,
}

impl Sieve {
    fn new(n: usize) -> Sieve {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        Sieve { u: (0..n).map(|_| draw()).collect(), v: (0..n).map(|_| draw()).collect(), seen: FxHashSet::default() }
    }

    fn admit(&mut self, values: &[f32], sum: bool) -> bool {
        const FINE: f32 = 16384.;
        let n = values.len() as f32;
        let [mean, size] = total(values, &self.u, &self.v, |x, _, _| [x, x * x]);
        let mean = mean / n;
        if !(size.is_finite() && size > 1e-30 && size < 1e24) {
            return false;
        }
        let shift = if sum { 0. } else { mean };
        let [square, u, v] = total(values, &self.u, &self.v, |x, a, b| {
            let z = x - mean;
            let w = x - shift;
            [z * z, a * w, b * w]
        });
        if square <= 1e-9 * size {
            return false;
        }
        let unit = if u < 0. { -FINE } else { FINE } / if sum { size.sqrt() } else { square.sqrt() };
        self.seen.insert(((u * unit).round() as i32, (v * unit).round() as i32, sum))
    }
}

const SCALES: [f64; 7] = [1., 2., 0.5, 3., 1. / 3., 1.5, 2. / 3.];

#[derive(Clone, Copy)]
struct Shape {
    base: u32,
    term: u32,
    bare: bool,
    kind: Kind,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Atom,
    Power(f32),
    Product,
    Sum,
}

struct Builder {
    bank: Bank,
    shape: Vec<Shape>,
    sieve: Sieve,
    plain: Vec<Vec<u32>>,
    sums: Vec<Vec<u32>>,
    factors: Vec<Vec<u32>>,
    limit: usize,
    limit_sums: usize,
    count: usize,
    buffer: Vec<f32>,
}

impl Builder {
    fn row(&self, i: u32) -> &[f32] {
        self.bank.row(i as usize)
    }

    fn offer(&mut self, target: usize, recipe: Recipe, shape: Shape) -> bool {
        let sum = shape.kind == Kind::Sum;
        if !self.sieve.admit(&self.buffer, sum) {
            return false;
        }
        let id = self.bank.cost.len() as u32;
        self.bank.values.extend_from_slice(&self.buffer);
        self.bank.cost.push((target as f64 * STEP) as f32);
        self.bank.recipe.push(recipe);
        self.bank.sum.push(sum);
        let own = matches!(shape.kind, Kind::Atom | Kind::Sum);
        self.shape.push(Shape { base: if own { id } else { shape.base }, term: if shape.term == 0 { id } else { shape.term }, ..shape });
        if sum {
            self.sums[target].push(id);
        } else {
            self.plain[target].push(id);
            self.count += 1;
        }
        if shape.kind != Kind::Product {
            self.factors[target].push(id);
        }
        true
    }

    fn map(&mut self, a: u32, f: impl Fn(f32) -> f32) {
        let mut buffer = std::mem::take(&mut self.buffer);
        for (o, &x) in buffer.iter_mut().zip(self.row(a)) {
            *o = f(x);
        }
        self.buffer = buffer;
    }

    fn zip(&mut self, a: u32, b: u32, f: impl Fn(f32, f32) -> f32) {
        let mut buffer = std::mem::take(&mut self.buffer);
        for ((o, &x), &y) in buffer.iter_mut().zip(self.row(a)).zip(self.row(b)) {
            *o = f(x, y);
        }
        self.buffer = buffer;
    }

    fn full(&self) -> bool {
        self.count >= self.limit
    }

    fn room_for_sums(&self) -> bool {
        self.bank.cost.len() - self.count < self.limit_sums
    }

    fn upright(&mut self) -> f64 {
        if self.buffer.iter().all(|v| *v < 0.) {
            self.buffer.iter_mut().for_each(|v| *v = -*v);
            -1.
        } else {
            1.
        }
    }

    fn unary(&mut self, a: u32, gap: usize, target: usize, prices: &Prices) {
        let shape = self.shape[a as usize];
        for &(p, join) in &prices.powers {
            if join != gap {
                continue;
            }
            let whole = p.fract() == 0.;
            let written = match shape.kind {
                Kind::Power(q) => !(p == 0.5 && q == 0.5),
                Kind::Product => whole,
                _ => false,
            };
            if written {
                continue;
            }
            match p {
                2. => self.map(a, |x| x * x),
                0.5 => self.map(a, f32::sqrt),
                -1. => self.map(a, |x| 1. / x),
                3. => self.map(a, |x| x * x * x),
                -2. => self.map(a, |x| 1. / (x * x)),
                -0.5 => self.map(a, |x| 1. / x.sqrt()),
                4. => self.map(a, |x| (x * x) * (x * x)),
                _ => self.map(a, |x| x * x.sqrt()),
            }
            self.offer(target, Recipe::Power(a, p as f32), Shape { base: a, term: 0, bare: p < 0., kind: Kind::Power(p as f32) });
        }
        let range = self.row(a).iter().fold(0_f32, |m, x| m.max(x.abs())) as f64;
        for &(f, scale, join) in &prices.functions {
            if join != gap || range * scale.abs() > if f == Fun::Exp { 40. } else { 60. } {
                continue;
            }
            let c = scale as f32;
            match f {
                Fun::Exp => self.map(a, |x| (c * x).exp()),
                Fun::Log => self.map(a, f32::ln),
                Fun::Sin => self.map(a, |x| (c * x).sin()),
                Fun::Cos => self.map(a, |x| (c * x).cos()),
                Fun::Tan => self.map(a, f32::tan),
                Fun::Asin => self.map(a, f32::asin),
                Fun::Atan => self.map(a, f32::atan),
                Fun::Tanh => self.map(a, f32::tanh),
                Fun::Abs => self.map(a, f32::abs),
            }
            self.offer(target, Recipe::Fun(f, scale, a), Shape { base: 0, term: 0, bare: false, kind: Kind::Atom });
        }
    }

    fn shifts(&mut self, a: u32, gap: usize, target: usize, prices: &Prices) {
        if self.shape[a as usize].term == u32::MAX {
            return;
        }
        for &(shift, join) in &prices.shifts {
            if join == gap && self.room_for_sums() {
                let b = shift as f32;
                self.map(a, |x| x + b);
                let sign = self.upright();
                self.offer(target, Recipe::Shift(a, shift, sign), Shape { base: 0, term: u32::MAX, bare: false, kind: Kind::Sum });
            }
        }
    }

    fn products(&mut self, target: usize) {
        for free in [false, true] {
            let Some(rest) = target.checked_sub(if free { 0 } else { level(cost::TIMES) }) else { continue };
            debug_assert_eq!(cost::TIMES, cost::RECIPROCAL);
            for i in 1..rest {
                let left: Vec<u32> = self.plain[i].iter().chain(&self.sums[i]).copied().collect();
                let right = std::mem::take(&mut self.factors[rest - i]);
                for &a in &left {
                    let s = self.shape[a as usize];
                    for &b in &right {
                        let t = self.shape[b as usize];
                        if t.base <= s.base || (s.bare || t.bare) != free {
                            continue;
                        }
                        if self.full() {
                            self.factors[rest - i] = right;
                            return;
                        }
                        self.zip(a, b, |x, y| x * y);
                        self.offer(target, Recipe::Product(a, b), Shape { base: t.base, term: 0, bare: s.bare && t.bare, kind: Kind::Product });
                    }
                }
                self.factors[rest - i] = right;
            }
        }
    }

    fn additions(&mut self, target: usize, prices: &Prices) {
        for &(c, join) in &prices.terms {
            let Some(rest) = target.checked_sub(join) else { continue };
            for i in 1..rest {
                let left: Vec<u32> = self.plain[i].iter().chain(&self.sums[i]).copied().collect();
                let right = std::mem::take(&mut self.plain[rest - i]);
                for &a in &left {
                    let last = self.shape[a as usize].term;
                    for &b in &right {
                        if b <= last || !self.room_for_sums() {
                            continue;
                        }
                        let s = c as f32;
                        self.zip(a, b, |x, y| x + s * y);
                        let sign = self.upright();
                        self.offer(target, Recipe::Sum(a, c, b, sign), Shape { base: 0, term: b, bare: false, kind: Kind::Sum });
                    }
                }
                self.plain[rest - i] = right;
            }
        }
    }

    fn level(&mut self, target: usize, prices: &Prices) {
        for at in 1..target {
            let gap = target - at;
            for list in [self.plain[at].clone(), self.sums[at].clone()] {
                for a in list {
                    if self.full() {
                        return;
                    }
                    self.unary(a, gap, target, prices);
                    self.shifts(a, gap, target, prices);
                }
            }
        }
        self.products(target);
        self.additions(target, prices);
    }
}

struct Prices {
    powers: Vec<(f64, usize)>,
    functions: Vec<(Fun, f64, usize)>,
    shifts: Vec<(f64, usize)>,
    terms: Vec<(f64, usize)>,
}

impl Prices {
    fn new() -> Prices {
        let written = |v: f64| cost::constant(v).unwrap_or(9.);
        let signed = [(1., 0.), (-1., cost::NEGATIVE)];
        let factor = |c: f64| if c == 1. { 0. } else { cost::TIMES + written(c) };
        let powers = [2., 0.5, -1., 3., -2., -0.5, 4., 1.5];
        let mut functions: Vec<_> = [Fun::Log, Fun::Abs, Fun::Tan, Fun::Asin, Fun::Atan, Fun::Tanh].map(|f| (f, 1., level(cost::function(f)))).into();
        for &c in &SCALES {
            functions.extend(signed.map(|(s, extra)| (Fun::Exp, s * c, level(cost::function(Fun::Exp) + factor(c) + extra))));
            functions.extend([Fun::Sin, Fun::Cos].map(|f| (f, c, level(cost::function(f) + factor(c)))));
        }
        Prices {
            powers: powers.iter().map(|&p| (p, level(cost::power(p) + if p < 0. { cost::RECIPROCAL } else { 0. }))).collect(),
            functions,
            shifts: SCALES.iter().flat_map(|&c| signed.map(|(s, extra)| (s * c, level(cost::PLUS + written(c) + extra)))).collect(),
            terms: SCALES.iter().flat_map(|&c| signed.map(|(s, extra)| (s * c, level(cost::PLUS + factor(c) + extra)))).collect(),
        }
    }
}

impl Bank {
    pub fn new(cols: &[(usize, Vec<f32>)], d: usize, limit: usize, sums: usize) -> Bank {
        let n = cols[0].1.len();
        let lists = || vec![Vec::new(); LEVELS + 1];
        let mut builder = Builder {
            bank: Bank { n, values: Vec::with_capacity((limit + sums) * n), cost: Vec::new(), recipe: Vec::new(), sum: Vec::new() },
            shape: Vec::with_capacity(limit + sums),
            sieve: Sieve::new(n),
            plain: lists(),
            sums: lists(),
            factors: lists(),
            limit,
            limit_sums: sums,
            count: 0,
            buffer: vec![0.; n],
        };
        let leaf = level(cost::variable(d));
        for (i, col) in cols {
            builder.buffer.copy_from_slice(col);
            builder.offer(leaf, Recipe::Var(*i), Shape { base: 0, term: 0, bare: false, kind: Kind::Atom });
        }
        let prices = Prices::new();
        for target in leaf + 1..LEVELS {
            if builder.full() {
                break;
            }
            builder.level(target, &prices);
        }
        builder.bank
    }

    pub fn profile(&mut self, cols: &[(usize, &[f64])], d: usize) -> std::ops::Range<u32> {
        let mut all: Vec<(f64, Profile)> = cols.iter().flat_map(|(j, x)| profiles(*j, x)).map(|p| (p.cost(d), p)).collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let first = self.len() as u32;
        for (cost, p) in all {
            let (_, x) = cols.iter().find(|(j, _)| *j == p.input).expect("a column of the table");
            let start = self.values.len();
            self.values.extend(x.iter().map(|&v| p.apply(v) as f32));
            let size: f32 = self.values[start..].iter().map(|v| v * v).sum();
            if !(size.is_finite() && size > 1e-30 && size < 1e24) {
                self.values.truncate(start);
                continue;
            }
            self.cost.push(cost as f32);
            self.recipe.push(Recipe::Profile(p));
            self.sum.push(false);
        }
        first..self.len() as u32
    }

    pub fn len(&self) -> usize {
        self.cost.len()
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.values[i * self.n..(i + 1) * self.n]
    }

    pub fn term(&self, i: u32) -> Term {
        match self.recipe[i as usize] {
            Recipe::Var(j) => Term::Var(j),
            Recipe::Power(a, p) => Term::Prod(vec![(self.term(a), f64::from(p))]),
            Recipe::Fun(f, scale, a) => {
                let arg = self.term(a);
                Term::Fun(f, Box::new(if scale == 1. { arg } else { Term::Sum(Sum { terms: vec![(scale, arg)], offset: 0. }) }))
            }
            Recipe::Product(a, b) => Term::Prod(vec![(self.term(a), 1.), (self.term(b), 1.)]),
            Recipe::Sum(a, c, b, sign) => Term::Sum(Sum { terms: vec![(sign, self.term(a)), (sign * c, self.term(b))], offset: 0. }),
            Recipe::Shift(a, c, sign) => Term::Sum(Sum { terms: vec![(sign, self.term(a))], offset: sign * c }),
            Recipe::Profile(p) => p.term(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bank(limit: usize) -> (Bank, Vec<Vec<f64>>) {
        let cols: Vec<Vec<f64>> = (0..2).map(|j| (0..48).map(|i| 0.35 + ((i * (7 + 12 * j)) % 47) as f64 / 31.).collect()).collect();
        let single: Vec<_> = cols.iter().enumerate().map(|(j, c)| (j, c.iter().map(|&v| v as f32).collect())).collect();
        (Bank::new(&single, 2, limit, limit / 3), cols)
    }

    #[test]
    fn an_entry_has_the_values_and_the_cost_of_its_term() {
        let (bank, cols) = bank(4000);
        for i in 0..bank.len() {
            let law = bank.term(i as u32).canonical();
            let e = law.expr();
            for r in [0, 17, 40] {
                let (a, b) = (e.eval_at(&[cols[0][r], cols[1][r]]), f64::from(bank.row(i)[r]));
                assert!((a - b).abs() <= 2e-4 * a.abs().max(1e-2), "{e}: {a} {b}");
            }
            assert!(i == 0 || bank.cost[i] >= bank.cost[i - 1]);
        }
    }

    #[test]
    fn short_functions_are_all_there_once() {
        let (bank, _) = bank(6000);
        let mut seen = std::collections::HashMap::new();
        for i in 0..bank.len() {
            *seen.entry(bank.term(i as u32).canonical().expr().to_string()).or_insert(0) += 1;
        }
        for text in [
            "x0*x1",
            "x0/x1",
            "x1/x0",
            "1/(x0*x1)",
            "x0**2/x1",
            "sqrt(x0*x1)",
            "exp(-x0*x1)",
            "log(x0 + x1)",
            "x0*sin(x1)",
            "1/(x0 + 1)",
            "sqrt(x0 + x1)",
            "x0*exp(-x1)",
        ] {
            assert_eq!(seen.get(text), Some(&1), "{text}");
        }
    }
}
