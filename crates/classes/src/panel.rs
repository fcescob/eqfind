use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use eqfind_core::expr::{add_all, parse};
use eqfind_core::linalg::{mean, median};
use eqfind_core::{Expr, Fun, Mat, Node};
use eqfind_design::predict;
use eqfind_repair::numeric::norm;
use eqfind_repair::{Value, Values, eval};

use crate::Failure;
use crate::order::Reading;
use crate::support::{all_nonzero, expand_mul_shallow, min_max, round2, round2_decimal, short, signature, snap, square, valid};

pub(crate) type Column = eqfind_repair::Column;

static HOLE: LazyLock<Expr> = LazyLock::new(|| Expr::symbol("_cut"));

pub(crate) fn hole() -> &'static Expr {
    &HOLE
}

#[derive(Clone)]
pub(crate) struct Cut {
    pub t: Column,
    pub frame: Expr,
}

impl Cut {
    fn root(y: &[f64]) -> Cut {
        Cut { t: y.into(), frame: hole().clone() }
    }

    pub fn lift(&self, e: &Expr) -> Expr {
        self.frame.subs(hole(), e)
    }

    pub fn subtract(&self, gain: f64, v: &[f64], e: &Expr) -> Cut {
        Cut { t: self.t.iter().zip(v).map(|(t, v)| t - gain * v).collect(), frame: self.lift(&(hole() + e)) }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Letters {
    order: Vec<(Expr, Column)>,
    index: HashMap<Expr, usize>,
}

impl Letters {
    pub fn set(&mut self, e: Expr, v: Column) {
        match self.index.get(&e) {
            Some(&at) => self.order[at].1 = v,
            None => {
                self.index.insert(e.clone(), self.order.len());
                self.order.push((e, v));
            }
        }
    }

    pub fn contains(&self, e: &Expr) -> bool {
        self.index.contains_key(e)
    }

    pub fn entries(&self) -> &[(Expr, Column)] {
        &self.order
    }
}

pub(crate) struct Panel<'a> {
    pub x: &'a Mat,
    pub y: &'a [f64],
    unit: f64,
    pub best: Option<Expr>,
    pub limit: f64,
    pub symbols: Vec<Expr>,
    pub columns: Vec<Column>,
    cache: Values,
    pub cuts: Vec<Cut>,
    seen: HashSet<Vec<i64>>,
    pub pencils: Vec<(Cut, Column, Expr)>,
    pub letters: Letters,
}

impl<'a> Panel<'a> {
    pub fn new(x: &'a Mat, y: &'a [f64], prior: Option<&str>) -> Result<Panel<'a>, Failure> {
        let center = mean(y);
        let unit = norm(&y.iter().map(|v| v - center).collect::<Vec<_>>());
        let symbols = Expr::inputs(x.cols());
        let cache = Values::new(x);
        let columns: Vec<Column> = symbols.iter().filter_map(|s| cache.get(s).cloned()).collect();
        let mut letters = Letters::default();
        for (s, v) in symbols.iter().zip(&columns) {
            letters.set(s.clone(), v.clone());
        }
        let mut panel = Panel {
            x,
            y,
            unit,
            best: None,
            limit: 2f64.powi(-13),
            symbols,
            columns,
            cache,
            cuts: Vec::new(),
            seen: HashSet::new(),
            pencils: Vec::new(),
            letters,
        };
        panel.add(Cut::root(y));
        if let Some(text) = prior
            && !text.is_empty()
            && text.chars().count() < 8000
        {
            let reading = Reading::new(text);
            let expr = reading.form(&parse(text).map_err(|_| Failure::Value("the prior is not a formula"))?);
            if expr.free_symbols().iter().all(|s| s.input().is_some_and(|i| i < x.cols())) {
                panel.student(&expr, &reading)?;
            }
        }
        Ok(panel)
    }

    pub fn value(&mut self, e: &Expr) -> Option<Column> {
        match eval(e, &mut self.cache) {
            Ok(Value::Column(v)) if valid(&v) => Some(v),
            _ => None,
        }
    }

    pub fn offer(&mut self, expr: &Expr) {
        if expr.has_special() {
            return;
        }
        let Ok(v) = predict(&expr.to_string(), self.x) else { return };
        let loss = norm(&v.iter().zip(self.y).map(|(v, y)| v - y).collect::<Vec<_>>()) / self.unit;
        if loss < self.limit {
            self.best = Some(expr.clone());
            self.limit = loss;
        }
    }

    pub fn add(&mut self, f: Cut) {
        if valid(&f.t)
            && let Some(key) = signature(&f.t)
            && self.seen.insert(key)
        {
            self.cuts.push(f);
        }
    }

    fn anchor(&mut self, expr: &Expr, inner: bool) -> Result<Expr, Failure> {
        let mut terms = Vec::new();
        for term in expr.add_args() {
            let (c, e) = term.as_coeff_mul();
            if !e.has_symbols() || e.has_float() || c.is_zero() || e.count_ops() > 20 {
                continue;
            }
            let a = c.to_f64();
            let Some(v) = self.value(&e) else { continue };
            if !(0.1 < a.abs() && a.abs() < 30.) {
                continue;
            }
            self.letters.set(e.clone(), v);
            let whole = a.round_ties_even();
            if whole != 0. && (a - whole).abs() < 0.055 {
                terms.push(Expr::int(whole as i128) * &e);
            } else if inner && a.abs() > 1. && (a - round2_decimal(a)).abs() < 1e-9 {
                terms.push(short(a)? * &e);
            }
        }
        Ok(add_all(terms))
    }

    fn student(&mut self, expr: &Expr, reading: &Reading) -> Result<(), Failure> {
        if let Some(old) = self.value(expr) {
            let miss = norm(&self.y.iter().zip(old.iter()).map(|(y, v)| y - v).collect::<Vec<_>>()) / (10f64.sqrt() * self.unit);
            if miss < self.limit {
                self.limit = miss;
            }
        }
        let reduced = reading.form(&snap(expr));
        let distribute = |e: &Expr| -> Expr {
            let Node::Mul(args) = e.node() else { return e.clone() };
            let mut size = 1usize;
            for u in args.iter() {
                if let Node::Add(terms) = u.node() {
                    size = size.saturating_mul(terms.len());
                }
            }
            if size <= 24 { expand_mul_shallow(e) } else { e.clone() }
        };
        let total = reading.form(&add_all(reduced.add_args().iter().map(distribute)));
        let root = Cut::root(self.y);
        let mut readings: Vec<&Expr> = Vec::with_capacity(3);
        for e in [expr, &reduced, &total] {
            if !readings.contains(&e) {
                readings.push(e);
            }
        }
        for e in readings {
            let base = self.anchor(e, false)?;
            let f = match self.value(&base) {
                Some(v) => root.subtract(1., &v, &base),
                None => root.clone(),
            };
            self.add(f.clone());
            if e == expr && reduced != *expr {
                continue;
            }
            let (lo, hi) = min_max(&f.t);
            if !(lo >= 0. || hi <= 0.) {
                continue;
            }
            let outer = (if hi > 0. { 1 } else { -1 }) * hole().sqrt();
            let squared = Cut { t: f.t.iter().map(|v| v * v).collect(), frame: f.lift(&outer) };
            self.add(squared.clone());
            for term in e.add_args() {
                let (c, u) = term.as_coeff_mul();
                let Node::Pow(radicand, exponent) = u.node() else { continue };
                if *exponent != Expr::half() {
                    continue;
                }
                let inner = match radicand.node() {
                    Node::Fun(Fun::Abs, a) => a,
                    _ => radicand,
                };
                let h = self.anchor(inner, true)?;
                let Some(values) = self.value(&h) else { continue };
                let c = c.to_f64();
                let mut rate = square(c);
                if rate.is_infinite() && c.is_finite() {
                    return Err(Failure::Arithmetic("the squared rate of a radical overflows"));
                }
                if median(&squared.t.iter().zip(values.iter()).map(|(t, v)| t * v).collect::<Vec<_>>()) < 0. {
                    rate = -rate;
                }
                self.add(squared.subtract(rate, &values, &(short(rate)? * &h)));
                self.pencils.push((squared.clone(), values, h));
            }
        }
        let center = median(&self.y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        for (e, v) in self.letters.entries().to_vec() {
            if !all_nonzero(&v) {
                continue;
            }
            let gain = median(&self.y.iter().zip(v.iter()).map(|(y, v)| y / v).collect::<Vec<_>>());
            if 0.01 < gain.abs() && gain.abs() < 100. {
                let gain = round2(gain);
                if median(&self.y.iter().zip(v.iter()).map(|(y, v)| (y - gain * v).abs()).collect::<Vec<_>>()) < 0.03 * center {
                    self.add(root.subtract(gain, &v, &(short(gain)? * &e)));
                }
            }
        }
        let functions: Vec<(Expr, Column)> =
            self.cache.iter().filter(|(e, v)| e.is_fun() && !e.has_float() && e.has_symbols() && valid(v)).map(|(e, v)| (e.clone(), v.clone())).collect();
        for (e, v) in functions {
            self.letters.set(e, v);
        }
        Ok(())
    }
}
