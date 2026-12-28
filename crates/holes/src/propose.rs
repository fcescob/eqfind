use std::cmp::Ordering;

use eqfind_core::linalg::median;
use eqfind_core::{Columns, Expr, Mat, Prior};
use eqfind_npyrand::Generator;

use crate::PROBES;
use crate::branches::{Branch, branches};
use crate::graph::Graph;
use crate::meet::{Split, combine, combine_symbolic, fit, is_float, number, pair_cuts, pairs, projective, splits};
use crate::support::{Column, cheapest, scalar_power, sign};

const ANSWERS: usize = 6;

struct Search<'a> {
    forward: &'a Graph,
    demands: &'a Graph,
    columns: &'a Columns,
    inputs: Vec<&'a [f64]>,
    symbols: Vec<Expr>,
    y: &'a [f64],
    tolerance: Vec<f64>,
    answers: Vec<(Expr, Vec<u64>)>,
}

fn float_identity(constants: &[f64]) -> Vec<u64> {
    let mut bits: Vec<u64> = constants.iter().filter(|c| is_float(**c)).map(|c| c.abs().to_bits()).collect();
    bits.sort_unstable();
    bits
}

impl Search<'_> {
    fn agrees(&self, pred: &[f64]) -> bool {
        pred.iter().zip(self.y).zip(&self.tolerance).all(|((&p, &y), &t)| p.is_finite() && (p - y).abs() <= t && (sign(p) == sign(y) || y == 0.))
    }

    fn full(&self) -> bool {
        self.answers.len() >= ANSWERS
    }

    fn accept(&mut self, row: usize, hole: Option<Vec<f64>>, constants: &[f64], symbolic: impl FnOnce(&Self) -> Expr) {
        let Some(pred) = hole.and_then(|hole| self.demands.replay(self.forward, row, hole, &self.inputs)) else { return };
        if !self.agrees(&pred) {
            return;
        }
        let expr = self.demands.close(self.forward, row, symbolic(self), &self.symbols);
        let identity = float_identity(constants);
        if self.answers.iter().any(|(e, id)| *e == expr && *id == identity) || expr.free_symbols().is_empty() || expr.has_special() {
            return;
        }
        if self.agrees(&self.columns.eval(&expr)) {
            self.answers.push((expr, identity));
        }
    }

    fn solve(&mut self, left: &[usize], right: &[usize], rows: &[usize], kinds: &[u8]) {
        let (f, z) = (self.forward.values(), self.demands.values());
        let cost: Vec<f64> = (0..left.len())
            .map(|t| self.demands.cost(rows[t]) + self.forward.cost(left[t]) + if left[t] == right[t] { 0. } else { self.forward.cost(right[t]) })
            .collect();
        for t in cheapest(&cost, 40) {
            let (i, h, j, kind) = (left[t], right[t], rows[t], kinds[t]);
            let Some(coefficients) = fit(&f[i], &f[h], &z[j], kind) else { continue };
            let hole = self.forward.evaluate(i, &self.inputs).and_then(|a| {
                if i == h {
                    return combine(&a, &a, kind, coefficients);
                }
                combine(&a, &self.forward.evaluate(h, &self.inputs)?, kind, coefficients)
            });
            self.accept(j, hole, &coefficients, |s| {
                let a = s.forward.program(i, &s.symbols);
                let b = if i == h { a.clone() } else { s.forward.program(h, &s.symbols) };
                combine_symbolic(&a, &b, kind, coefficients)
            });
            if self.full() {
                break;
            }
        }
    }

    fn split(&mut self, m: &Split) {
        let finite = |x: f64| x.is_finite().then_some(x);
        let hole = self.forward.evaluate(m.left, &self.inputs).and_then(|x| {
            let side = self.forward.evaluate(m.side, &self.inputs)?;
            x.iter()
                .zip(&side)
                .map(|(&x, &s)| {
                    if m.product {
                        let scaled = finite(m.b * finite(scalar_power(x, m.a))?)?;
                        finite(scaled * if m.negative { finite(1. / s)? } else { s })
                    } else {
                        finite(finite(finite(m.a * x)? + if m.negative { -s } else { s })? + m.b)
                    }
                })
                .collect::<Option<Vec<f64>>>()
        });
        self.accept(m.row, hole, &[m.a, m.b], |s| {
            let x = s.forward.program(m.left, &s.symbols);
            let side = s.forward.program(m.side, &s.symbols);
            let (p, q) = (number(m.a), number(m.b));
            if m.product { q * x.pow(&p) * if m.negative { side.recip() } else { side } } else { p * x + if m.negative { -side } else { side } + q }
        });
    }

    fn branch(&mut self, m: &Branch) {
        let finite = |x: f64| x.is_finite().then_some(x);
        let outer = |arg: f64| match m.op {
            0 => arg.cos(),
            1 => -arg.sin(),
            2 => -arg.cos(),
            3 => arg.sin(),
            _ => arg * arg,
        };
        let hole = self.forward.evaluate(m.left, &self.inputs).and_then(|x| {
            let side = if m.b != 0. { Some(self.forward.evaluate(m.right, &self.inputs)?) } else { None };
            x.iter()
                .enumerate()
                .map(|(r, &x)| {
                    let other = match &side {
                        Some(side) => finite(m.b * side[r])?,
                        None => 0.,
                    };
                    finite(outer(finite(finite(finite(m.a * x)? + other)? + m.c)?))
                })
                .collect::<Option<Vec<f64>>>()
        });
        self.accept(m.row, hole, &[m.a, m.b, m.c], |s| {
            let x = s.forward.program(m.left, &s.symbols);
            let side = if m.b != 0. { s.forward.program(m.right, &s.symbols) } else { Expr::zero() };
            let arg = number(m.a) * x + number(m.b) * side + number(m.c);
            match m.op {
                0 => arg.cos(),
                1 => -arg.sin(),
                2 => -arg.cos(),
                3 => arg.sin(),
                _ => arg.powi(2),
            }
        });
    }
}

fn distinct_rows(x: &Mat) -> Vec<usize> {
    let lexicographic = |a: &usize, b: &usize| {
        x.row(*a).iter().zip(x.row(*b)).map(|(p, q)| p.partial_cmp(q).unwrap_or(Ordering::Equal)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
    };
    let mut order: Vec<usize> = (0..x.rows()).collect();
    order.sort_by(lexicographic);
    order.dedup_by(|later, first| lexicographic(later, first).is_eq());
    order
}

pub fn propose(x: &Mat, y: &[f64], prior: &Prior) -> Vec<Expr> {
    let (n, d) = x.shape();
    let (low, high) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    if n < PROBES || !x.is_finite() || !y.iter().all(|v| v.is_finite()) || low == high {
        return Vec::new();
    }
    let mut rng = Generator::new(81471);
    let mut ids = distinct_rows(x);
    if ids.len() < PROBES {
        return Vec::new();
    }
    rng.shuffle(&mut ids);
    ids.sort_by_key(|&i| x.row(i).iter().filter(|v| **v == 0.).count());
    ids.truncate(PROBES);
    let _load = crate::support::SearchLoad::enter();
    let mut forward = Graph::forward((0..d).map(|c| std::array::from_fn(|p| x[(ids[p], c)])).collect());
    let response: Column = std::array::from_fn(|p| y[ids[p]]);
    let mut demands = Graph::demands(response, prior);
    let depth = if d <= 2 { 4 } else { 3 };
    for k in 1..=depth {
        forward.grow(None, k == depth, 138000, &mut rng);
        demands.grow(Some(&forward), k == depth, 120000, &mut rng);
    }

    let columns = Columns::new(x);
    let magnitudes: Vec<f64> = y.iter().map(|v| v.abs()).collect();
    let floor = 2e-12 * median(&magnitudes);
    let mut search = Search {
        forward: &forward,
        demands: &demands,
        columns: &columns,
        inputs: columns.slices(),
        symbols: Expr::inputs(d),
        y,
        tolerance: magnitudes.iter().map(|m| 2e-8 * m + floor).collect(),
        answers: Vec::new(),
    };
    let (f, z) = (forward.values(), demands.values());

    let (left, rows) = projective(f, z);
    search.solve(&left, &left, &rows, &vec![1; left.len()]);
    if search.answers.is_empty() {
        splits(&forward, &demands, &mut rng, &mut |m| {
            search.split(&m);
            search.full()
        });
    }
    if search.answers.is_empty() {
        let m = forward.offset(3).min(5000);
        let cuts = pair_cuts(&demands, m);
        let meets = pairs(&f[..m], z, &cuts, &mut rng);
        let rows: Vec<usize> = meets.rows.iter().map(|&r| cuts[r]).collect();
        search.solve(&meets.left, &meets.right, &rows, &meets.kinds);
    }
    if search.answers.is_empty() {
        let m = forward.offset(2);
        let count = demands.offset(3).min(220000 / m);
        let cuts: Vec<usize> = (0..count).collect();
        let meets = pairs(&f[..m], z, &cuts, &mut rng);
        search.solve(&meets.left, &meets.right, &meets.rows, &meets.kinds);
    }
    if search.answers.is_empty() {
        branches(f, &z[..demands.offset(3)], forward.offset(2), &mut |m| {
            search.branch(&m);
            search.full()
        });
    }
    let mut answers: Vec<Expr> = search.answers.into_iter().map(|a| a.0).collect();
    answers.sort_by_key(Expr::count_ops);
    answers
}
