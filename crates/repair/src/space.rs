use std::collections::HashSet;

use eqfind_core::linalg::{max_abs, median, std};
use eqfind_core::{Expr, Mat, Node};

use crate::hole::{Hole, Mode, Path, holes};
use crate::numeric::distance;
use crate::values::{Column, Value, Values, eval};

type Key = Vec<i32>;

fn key(v: &[f64]) -> Option<Key> {
    if !v.iter().all(|x| x.is_finite()) || max_abs(v) > 1e90 {
        return None;
    }
    let stride = (v.len() / 16).max(1);
    let first = *v.first()?;
    let mut widest = 0.;
    for d in v.iter().step_by(stride).map(|x| x - first) {
        if d.abs() > f64::abs(widest) {
            widest = d;
        }
    }
    if widest == 0. {
        return None;
    }
    let scale = 1e7 / widest;
    Some(v.iter().step_by(stride).map(|x| ((x - first) * scale).round_ties_even() as i32).collect())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Operator {
    Mul,
    Add,
    Sub,
    Div,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Source {
    Fragment(Expr),
    Pair(Expr, Operator, Expr),
}

impl Source {
    pub fn expression(&self) -> Expr {
        match self {
            Source::Fragment(e) => e.clone(),
            Source::Pair(a, Operator::Add, b) => a + b,
            Source::Pair(a, Operator::Sub, b) => a - b,
            Source::Pair(a, Operator::Mul, b) => a * b,
            Source::Pair(a, Operator::Div, b) => a / b,
        }
    }
}

pub struct Donor {
    pub source: Source,
    pub values: Column,
}

fn larger_than(e: &Expr, limit: usize) -> bool {
    fn count(e: &Expr, left: &mut usize) -> bool {
        if *left == 0 {
            return true;
        }
        *left -= 1;
        match e.node() {
            Node::Add(args) | Node::Mul(args) => args.iter().any(|a| count(a, left)),
            Node::Pow(base, exponent) => count(base, left) || count(exponent, left),
            Node::Fun(_, a) => count(a, left),
            _ => false,
        }
    }
    let mut left = limit;
    count(e, &mut left)
}

struct Pool<T> {
    items: Vec<T>,
    seen: HashSet<Key>,
}

impl<T> Pool<T> {
    fn new() -> Pool<T> {
        Pool { items: Vec::new(), seen: HashSet::new() }
    }

    fn offer(&mut self, trace: &[f64], item: impl FnOnce() -> T) {
        if let Some(k) = key(trace)
            && !self.seen.contains(&k)
        {
            self.seen.insert(k);
            self.items.push(item());
        }
    }
}

fn collect(pool: &mut Pool<Hole>, mut hole: Hole) {
    let finite = hole.target.iter().filter(|v| v.is_finite()).count();
    if finite < hole.target.len() {
        if (finite as f64) / (hole.target.len() as f64) < 0.9 {
            return;
        }
        let valid: Vec<f64> = hole.target.iter().copied().filter(|v| v.is_finite()).collect();
        let fill = median(&valid);
        hole.target = hole.target.iter().map(|&v| if v.is_finite() { v } else { fill }).collect();
    }
    let trace = hole.target.clone();
    pool.offer(&trace, || hole);
}

pub fn spaces(x: &Mat, y: &[f64], seeds: &[Expr]) -> (Vec<Hole>, Vec<Donor>) {
    let d = x.cols();
    let mut values = Values::new(x);
    let mut scratch = Vec::with_capacity(y.len());
    let mut students: Vec<(f64, Expr)> = Vec::new();
    for e in seeds {
        if e.is_constant() || larger_than(e, 1800) {
            continue;
        }
        let Ok(Value::Column(prediction)) = eval(e, &mut values) else {
            continue;
        };
        if key(&prediction).is_none() {
            continue;
        }
        students.push((distance(&prediction, y, &mut scratch), e.clone()));
        if let Node::Add(args) = e.node()
            && args.len() > 5
        {
            let mut terms: Vec<(f64, &Expr)> = args.iter().filter(|a| !a.is_constant()).map(|a| (-values.get(a).map_or(f64::NAN, |v| std(v)), a)).collect();
            terms.sort_by(|a, b| a.0.total_cmp(&b.0));
            let main = Expr::sum(terms.iter().take(3).map(|(_, a)| (*a).clone()));
            let miss = match eval(&main, &mut values) {
                Ok(Value::Column(partial)) => distance(&partial, y, &mut scratch),
                Ok(Value::Scalar(partial)) => {
                    scratch.clear();
                    scratch.extend(y.iter().map(|v| partial - v));
                    crate::numeric::norm(&scratch)
                }
                Err(_) => continue,
            };
            students.push((miss, main));
        }
    }
    students.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut donors: Pool<Donor> = Pool::new();
    let mut found: Pool<Hole> = Pool::new();
    let response: Column = y.into();
    collect(&mut found, Hole::root(response.clone()));
    let inputs: Vec<(Expr, Column)> = values.iter().take(d).map(|(e, v)| (e.clone(), v.clone())).collect();
    for (symbol, column) in &inputs {
        donors.offer(column, || Donor { source: Source::Fragment(symbol.clone()), values: column.clone() });
    }
    for (_, e) in students.iter().take(6) {
        let cap = (found.items.len() + 48).min(120);
        holes(e, &mut values, &response, &Path::default(), &mut |hole: Hole| {
            if let (Some(node), Some(old)) = (hole.node.clone(), hole.old.clone()) {
                collect(&mut found, hole);
                donors.offer(&old, || Donor { source: Source::Fragment(node), values: old.clone() });
            }
            found.items.len() >= cap
        });
        if found.items.len() >= 120 {
            break;
        }
    }
    for (e, v) in values.iter() {
        if donors.items.len() >= 64 {
            break;
        }
        donors.offer(v, || Donor { source: Source::Fragment(e.clone()), values: v.clone() });
    }
    for (i, (a, u)) in inputs.iter().enumerate() {
        for (b, v) in &inputs[..i] {
            let mut pair = |operator: Operator, first: &Expr, second: &Expr, trace: Column| {
                donors.offer(&trace.clone(), || Donor { source: Source::Pair(first.clone(), operator, second.clone()), values: trace });
            };
            pair(Operator::Mul, a, b, u.iter().zip(v.iter()).map(|(p, q)| p * q).collect());
            pair(Operator::Add, a, b, u.iter().zip(v.iter()).map(|(p, q)| p + q).collect());
            pair(Operator::Sub, a, b, u.iter().zip(v.iter()).map(|(p, q)| p - q).collect());
            pair(Operator::Div, a, b, u.iter().zip(v.iter()).map(|(p, q)| p / q).collect());
            pair(Operator::Div, b, a, u.iter().zip(v.iter()).map(|(p, q)| q / p).collect());
        }
    }
    if students.is_empty() {
        for (symbol, column) in &inputs {
            let at = |mode, target: Column| Hole { node: Some(symbol.clone()), old: Some(column.clone()), path: Path::default(), mode, target };
            collect(&mut found, at(Mode::Plus, y.iter().zip(column.iter()).map(|(t, v)| t - v).collect()));
            collect(&mut found, at(Mode::Times, y.iter().zip(column.iter()).map(|(t, v)| t / v).collect()));
        }
    }
    (found.items, donors.items)
}
