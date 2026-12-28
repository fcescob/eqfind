use std::collections::HashSet;

use eqfind_core::constants::coefficient;
use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::{all_finite, argmax, max_abs, mean, ptp, qr_pivot_r, solve_triangular};
use eqfind_core::{Columns, Expr, Mat, Prior};

use crate::support::{bounds, norm};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    Log,
    Sqrt,
    Sin,
    Cos,
    Exp,
    Reciprocal,
}

impl Op {
    fn value(self, x: f64) -> f64 {
        match self {
            Op::Log => x.ln(),
            Op::Sqrt => x.sqrt(),
            Op::Sin => x.sin(),
            Op::Cos => x.cos(),
            Op::Exp => x.exp(),
            Op::Reciprocal => 1. / x,
        }
    }

    fn expr(self, e: &Expr) -> Expr {
        match self {
            Op::Log => e.log(),
            Op::Sqrt => e.sqrt(),
            Op::Sin => e.sin(),
            Op::Cos => e.cos(),
            Op::Exp => e.exp(),
            Op::Reciprocal => e.recip(),
        }
    }
}

#[derive(Clone, Debug)]
enum Label {
    One,
    Word(Vec<usize>),
    Cut(Expr, Option<Op>),
    Unary { op: Op, input: usize, abs: bool, scaled: bool },
    LogSum(usize, usize),
    LogDifference(usize, usize),
    Hypot(usize, usize),
}

impl Label {
    fn expr(&self, s: &[Expr]) -> Expr {
        match self {
            Label::One => Expr::one(),
            Label::Word(word) => Expr::product(word.iter().map(|&i| s[i].clone())),
            Label::Cut(cut, None) => cut.clone(),
            Label::Cut(cut, Some(op)) => op.expr(cut),
            Label::Unary { op, input, abs, scaled } => {
                let t = if *abs { s[*input].abs() } else { s[*input].clone() };
                if *scaled { &t * op.expr(&t) } else { op.expr(&t) }
            }
            Label::LogSum(i, j) => (&s[*i] + &s[*j]).abs().log(),
            Label::LogDifference(i, j) => (&s[*i] - &s[*j]).abs().log(),
            Label::Hypot(i, j) => (&s[*i] * &s[*i] + &s[*j] * &s[*j]).sqrt(),
        }
    }
}

struct Dictionary {
    values: Vec<Vec<f64>>,
    labels: Vec<Label>,
    ends: Vec<usize>,
}

fn binomial(n: usize, k: usize) -> usize {
    (0..k).fold(1usize, |acc, i| acc.saturating_mul(n - i) / (i + 1))
}

impl Dictionary {
    fn new(x: &Mat, cap: usize, cuts: &[Expr]) -> Dictionary {
        let (n, d) = x.shape();
        let cols = x.columns();
        let mut values = vec![vec![1.; n]];
        let mut labels = vec![Label::One];
        let mut ends = vec![1];
        for degree in 1..7 {
            if binomial(d + degree, degree) > cap {
                break;
            }
            for word in combinations_with_replacement(d, degree) {
                let v: Vec<f64> = (0..n).map(|i| word.iter().map(|&c| cols[c][i]).product()).collect();
                if all_finite(&v) {
                    values.push(v);
                    labels.push(Label::Word(word));
                }
            }
            ends.push(labels.len());
        }
        let quadratic = ends[2.min(ends.len() - 1)];
        let mut extra = 0;
        let mut add = |v: Vec<f64>, label: Label| {
            if quadratic + extra < cap && all_finite(&v) && ptp(&v) != 0. {
                values.push(v);
                labels.push(label);
                extra += 1;
            }
        };
        if !cuts.is_empty() {
            let table = Columns::new(x);
            for cut in cuts {
                let v = table.eval(cut);
                let (root, log) = (v.iter().map(|u| u.sqrt()).collect(), v.iter().map(|u| u.ln()).collect());
                add(v, Label::Cut(cut.clone(), None));
                add(root, Label::Cut(cut.clone(), Some(Op::Sqrt)));
                add(log, Label::Cut(cut.clone(), Some(Op::Log)));
            }
        }
        for op in [Op::Log, Op::Sqrt, Op::Sin, Op::Cos, Op::Exp, Op::Reciprocal] {
            for (input, col) in cols.iter().enumerate() {
                let abs = matches!(op, Op::Log | Op::Sqrt) && bounds(col).0 < 0.;
                let base = |v: f64| if abs { v.abs() } else { v };
                let u: Vec<f64> = col.iter().map(|&v| op.value(base(v))).collect();
                let scaled: Vec<f64> = col.iter().zip(&u).map(|(&v, w)| base(v) * w).collect();
                add(u, Label::Unary { op, input, abs, scaled: false });
                add(scaled, Label::Unary { op, input, abs, scaled: true });
            }
        }
        for pair in combinations(d, 2) {
            let (i, j) = (pair[0], pair[1]);
            let both = || cols[i].iter().zip(&cols[j]);
            add(both().map(|(u, v)| (u + v).abs().ln()).collect(), Label::LogSum(i, j));
            add(both().map(|(u, v)| (u - v).abs().ln()).collect(), Label::LogDifference(i, j));
            add(both().map(|(u, v)| (u * u + v * v).sqrt()).collect(), Label::Hypot(i, j));
        }
        Dictionary { values, labels, ends }
    }

    fn polynomials(&self) -> usize {
        self.ends[self.ends.len() - 1]
    }
}

type Space = Vec<usize>;

fn relations(target: &[f64], spaces: &[&Space], dictionary: &Dictionary, symbols: &[Expr], sink: &mut dyn FnMut(Expr) -> bool) -> bool {
    let n = target.len();
    let total: usize = spaces.iter().map(|s| s.len()).sum();
    if total + 3 >= n {
        return false;
    }
    let mut matrix = Mat::zeros(n, total);
    {
        let data = matrix.as_mut_slice();
        let mut power = vec![1.; n];
        let mut at = 0;
        for (i, space) in spaces.iter().enumerate() {
            if i > 0 {
                power.iter_mut().zip(target).for_each(|(p, t)| *p *= t);
            }
            for &c in space.iter() {
                let column = &dictionary.values[c];
                for r in 0..n {
                    data[r * total + at] = if i == 0 { column[r] } else { column[r] * power[r] };
                }
                at += 1;
            }
        }
    }
    if !matrix.is_finite() {
        return false;
    }
    for r in 0..n {
        let row = matrix.row_mut(r);
        let peak = row.iter().fold(0f64, |m, v| m.max(v.abs()));
        if peak > 0. {
            row.iter_mut().for_each(|v| *v /= peak);
        }
    }
    let scales = matrix.col_norms();
    let live: Vec<usize> = (0..total).filter(|&j| scales[j] > 0.).collect();
    if live.is_empty() {
        return false;
    }
    let unit = Mat::from_fn(n, live.len(), |i, j| matrix[(i, live[j])] / scales[live[j]]);
    let (r, pivot) = qr_pivot_r(&unit);
    let rank = (0..r.rows()).filter(|&i| r[(i, i)].abs() > 1e-10).count();
    if rank == live.len() || rank == 0 {
        return false;
    }
    let indices: Vec<usize> = pivot.iter().map(|&p| live[p]).collect();
    let top = total - spaces[spaces.len() - 1].len();
    let leading = Mat::from_fn(rank, rank, |i, j| r[(i, j)]);
    let mut rhs = vec![0.; rank];
    for k in rank..(rank + 16).min(live.len()) {
        for (i, v) in rhs.iter_mut().enumerate() {
            *v = -r[(i, k)];
        }
        let Ok(solution) = solve_triangular(&leading, &rhs, false, false) else { return false };
        let mut b = vec![0.; total];
        b[indices[k]] = 1.;
        for (&at, v) in indices.iter().zip(solution) {
            b[at] = v;
        }
        let floor = 1e-8 * max_abs(&b);
        b.iter_mut().filter(|v| v.abs() < floor).for_each(|v| *v = 0.);
        let ids: Vec<usize> = (0..total).filter(|&i| b[i] != 0.).collect();
        if ids.len() > 24 || !ids.iter().any(|&i| i >= top) {
            continue;
        }
        for &i in &ids {
            b[i] /= scales[i];
        }
        let defect: Vec<f64> = matrix.row_iter().map(|row| ids.iter().map(|&i| row[i] * b[i]).sum()).collect();
        let weights: Vec<f64> = ids.iter().map(|&i| scales[i] * b[i]).collect();
        if norm(&defect) > 1e-7 * norm(&weights) {
            continue;
        }
        let last: Vec<usize> = ids.iter().copied().filter(|&i| i >= top).collect();
        let gauge = b[last[argmax(&last.iter().map(|&i| b[i].abs()).collect::<Vec<_>>())]];
        b.iter_mut().for_each(|v| *v /= gauge);
        if !all_finite(&b) {
            continue;
        }
        let mut start = 0;
        let pieces: Vec<Expr> = spaces
            .iter()
            .map(|space| {
                let coefs = &b[start..start + space.len()];
                start += space.len();
                Expr::sum(
                    coefs
                        .iter()
                        .zip(space.iter())
                        .filter(|(c, _)| **c != 0.)
                        .map(|(&c, &column)| coefficient(c).unwrap_or_else(|| Expr::float(c)) * dictionary.labels[column].expr(symbols)),
                )
            })
            .collect();
        if pieces[pieces.len() - 1].is_zero() {
            continue;
        }
        if let [numerator, denominator] = &pieces[..] {
            if sink(-numerator / denominator) {
                return true;
            }
        } else {
            let (c, b, a) = (&pieces[0], &pieces[1], &pieces[2]);
            let root = (b * b - 4 * a * c).sqrt();
            if sink((-b + &root) / (2 * a)) || sink((-b - &root) / (2 * a)) {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Link {
    Identity,
    Exp { negative: bool },
    Sqrt { negative: bool },
    Log,
    Trig,
}

impl Link {
    fn of(y: &[f64], prior: &Prior) -> Vec<Link> {
        let (lo, hi) = bounds(y);
        let mut options: Vec<(f64, Link)> = Vec::new();
        if lo > 0. || hi < 0. {
            let negative = lo <= 0.;
            options.push((prior.exp, Link::Exp { negative }));
            options.push((prior.sqrt, Link::Sqrt { negative }));
        }
        if lo.abs().max(hi.abs()) < 60. {
            options.push((prior.log, Link::Log));
        }
        if lo >= -1. && hi <= 1. {
            options.push((prior.trig, Link::Trig));
        }
        options.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        std::iter::once(Link::Identity).chain(options.into_iter().take(2).map(|o| o.1)).collect()
    }

    fn apply(self, y: &[f64]) -> Vec<f64> {
        let f: fn(f64) -> f64 = match self {
            Link::Identity => |v| v,
            Link::Exp { .. } => |v| v.abs().ln(),
            Link::Sqrt { .. } => |v| v * v,
            Link::Log => f64::exp,
            Link::Trig => f64::acos,
        };
        y.iter().map(|&v| f(v)).collect()
    }

    fn undo(self, v: Expr) -> Expr {
        let signed = |negative: bool, e: Expr| if negative { -e } else { e };
        match self {
            Link::Identity => v,
            Link::Exp { negative } => signed(negative, v.exp()),
            Link::Sqrt { negative } => signed(negative, v.sqrt()),
            Link::Log => v.log(),
            Link::Trig => v.cos(),
        }
    }
}

pub fn propose(x: &Mat, y: &[f64], prior: &Prior, cuts: &[Expr]) -> Vec<Expr> {
    let n = y.len();
    if n < 36 {
        return Vec::new();
    }
    let symbols = Expr::inputs(x.cols());
    let cap = (n - 6).min(384);
    let dictionary = Dictionary::new(x, cap, cuts);
    let ends = &dictionary.ends;
    let quadratic = ends[2.min(ends.len() - 1)];
    let small: Space = (0..quadratic).collect();
    let basic: Space = (0..ends.iter().copied().filter(|k| 2 * k + 3 < n).max().unwrap_or(1)).collect();
    let full: Space = (0..dictionary.polynomials()).collect();
    let rich: Space = (0..quadratic).chain(dictionary.polynomials()..dictionary.labels.len()).collect();
    let mut pairs: Vec<Vec<&Space>> = vec![vec![&basic, &basic], vec![&rich, &small]];
    if rich.len() * 2 + 3 < n {
        pairs.push(vec![&rich, &rich]);
    }
    if full.len() != basic.len() {
        pairs.push(vec![&full, &small]);
    }
    pairs.push(vec![&full, &small, &small]);
    let table = Columns::new(x);
    let center = mean(y);
    let spread = norm(&y.iter().map(|v| v - center).collect::<Vec<_>>());
    let mut candidates: Vec<(f64, Expr)> = Vec::new();
    let mut seen: HashSet<Expr> = HashSet::new();
    let mut exact = None;
    for link in Link::of(y, prior) {
        let target = link.apply(y);
        if !all_finite(&target) || ptp(&target) == 0. {
            continue;
        }
        for spaces in &pairs {
            let stopped = relations(&target, spaces, &dictionary, &symbols, &mut |latent| {
                let expr = link.undo(latent);
                if seen.contains(&expr) || expr.is_constant() || expr.has_special() {
                    return false;
                }
                seen.insert(expr.clone());
                let pred = table.eval(&expr);
                if all_finite(&pred) {
                    let error = norm(&pred.iter().zip(y).map(|(p, v)| p - v).collect::<Vec<_>>()) / spread;
                    if error <= 1e-9 {
                        exact = Some(expr);
                        return true;
                    }
                    if error < 1e-3 {
                        candidates.push((error, expr));
                    }
                }
                false
            });
            if stopped {
                return exact.into_iter().collect();
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.into_iter().take(3).map(|c| c.1).collect()
}
