use std::collections::HashMap;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{mean, median};
use eqfind_core::{Expr, Mat};
use eqfind_design::{Gate, gates, valid};
use eqfind_native::libm::np_tanh;
use eqfind_repair::numeric::{cos, sin};
use eqfind_repair::{Values, eval};

use crate::Failure;
use crate::support::{row_norm, short};

#[derive(Clone, Copy)]
pub(crate) enum Map {
    Sin,
    Cos,
    Tanh,
    Exp,
    LogAbs,
    RootAbs,
    Inverse,
}

const MAPS: [Map; 7] = [Map::Sin, Map::Cos, Map::Tanh, Map::Exp, Map::LogAbs, Map::RootAbs, Map::Inverse];

impl Map {
    fn value(self, t: f64) -> f64 {
        match self {
            Map::Sin => sin(t),
            Map::Cos => cos(t),
            Map::Tanh => np_tanh(t),
            Map::Exp => t.exp(),
            Map::LogAbs => t.abs().ln(),
            Map::RootAbs => t.abs().sqrt(),
            Map::Inverse => 1. / t,
        }
    }

    fn expr(self, x: &Expr) -> Expr {
        match self {
            Map::Sin => x.sin(),
            Map::Cos => x.cos(),
            Map::Tanh => x.tanh(),
            Map::Exp => x.exp(),
            Map::LogAbs => x.abs().log(),
            Map::RootAbs => x.abs().sqrt(),
            Map::Inverse => x.recip(),
        }
    }
}

pub(crate) enum Carrier {
    Input(usize),
    Product(Vec<usize>),
    Gate(Gate),
    Map(Map, usize),
    Times(Map, usize, usize),
    Over(Map, usize, usize),
    Student(Expr),
}

impl Carrier {
    fn expr(&self, s: &[Expr]) -> Expr {
        match self {
            Carrier::Input(i) => s[*i].clone(),
            Carrier::Product(w) => w[1..].iter().fold(s[w[0]].clone(), |product, &i| product * &s[i]),
            Carrier::Gate(gate) => gate.expr(s),
            Carrier::Map(g, x) => g.expr(&s[*x]),
            Carrier::Times(g, x, a) => &s[*a] * g.expr(&s[*x]),
            Carrier::Over(g, x, a) => g.expr(&s[*x]) / &s[*a],
            Carrier::Student(e) => e.clone(),
        }
    }
}

pub(crate) fn unit(rows: &Mat) -> Mat {
    let mut out = rows.clone();
    let mut scratch = Vec::with_capacity(rows.cols());
    for i in 0..out.rows() {
        let row = out.row_mut(i);
        let center = mean(row);
        row.iter_mut().for_each(|v| *v -= center);
        let scale = row_norm(row, &mut scratch);
        if scale > 0. {
            row.iter_mut().for_each(|v| *v /= scale);
        }
    }
    out
}

pub(crate) fn central(rows: &Mat) -> Mat {
    let mut out = rows.clone();
    let mut scratch = Vec::with_capacity(rows.cols());
    for i in 0..out.rows() {
        let row = out.row_mut(i);
        let mid = median(row);
        scratch.clear();
        scratch.extend(row.iter().map(|v| (v - mid).abs()));
        let width = 4. * median(&scratch);
        let (lo, hi) = (mid - width, mid + width);
        row.iter_mut().for_each(|v| *v = min_nan(max_nan(*v, lo), hi));
    }
    out
}

#[inline]
pub(crate) fn max_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

#[inline]
pub(crate) fn min_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

pub(crate) struct Space {
    symbols: Vec<Expr>,
    carriers: Vec<Carrier>,
    pub v: Mat,
    pub cost: Vec<f64>,
    pub discount: Vec<f64>,
    pub log: Mat,
    pub linear_t: Mat,
    pub central_t: Mat,
    pub orders_t: Mat,
}

struct Bank {
    rows: usize,
    values: Vec<f64>,
    carriers: Vec<Carrier>,
    cost: Vec<f64>,
    index: HashMap<[u64; 12], usize>,
}

impl Bank {
    fn offer(&mut self, v: &[f64], cost: f64, carrier: impl FnOnce() -> Carrier) {
        if !valid(v) {
            return;
        }
        let mut key = [0u64; 12];
        for (k, a) in key.iter_mut().zip(v) {
            *k = a.to_bits();
        }
        match self.index.get(&key) {
            None => {
                self.index.insert(key, self.carriers.len());
                self.values.extend_from_slice(v);
                self.carriers.push(carrier());
                self.cost.push(cost);
            }
            Some(&at) if cost < self.cost[at] => {
                self.values[at * self.rows..(at + 1) * self.rows].copy_from_slice(v);
                self.carriers[at] = carrier();
                self.cost[at] = cost;
            }
            Some(_) => {}
        }
    }
}

impl Space {
    pub fn new(x: &Mat, symbols: &[Expr], student: Option<&Expr>) -> Result<Space, Failure> {
        let (n, d) = x.shape();
        let columns = x.columns();
        let mut bank = Bank { rows: n, values: Vec::new(), carriers: Vec::new(), cost: Vec::new(), index: HashMap::new() };
        let mut u = vec![0.; n];
        let mut w = vec![0.; n];
        for (i, column) in columns.iter().enumerate() {
            bank.offer(column, 1., || Carrier::Input(i));
        }
        for pair in combinations_with_replacement(d, 2) {
            for (out, (a, b)) in u.iter_mut().zip(columns[pair[0]].iter().zip(&columns[pair[1]])) {
                *out = a * b;
            }
            bank.offer(&u, 1.5, || Carrier::Product(pair));
        }
        for triple in combinations_with_replacement(d, 3) {
            for (k, out) in u.iter_mut().enumerate() {
                *out = columns[triple[0]][k] * columns[triple[1]][k] * columns[triple[2]][k];
            }
            bank.offer(&u, 2.5, || Carrier::Product(triple));
        }
        for mut gate in gates(x) {
            let values = std::mem::take(&mut gate.values);
            bank.offer(&values, 2., || Carrier::Gate(gate));
        }
        for (x, v) in columns.iter().enumerate() {
            for g in MAPS {
                for (out, &t) in u.iter_mut().zip(v) {
                    *out = g.value(t);
                }
                bank.offer(&u, 1.5, || Carrier::Map(g, x));
                for (a, b) in columns.iter().enumerate() {
                    for (out, (p, q)) in w.iter_mut().zip(b.iter().zip(&u)) {
                        *out = p * q;
                    }
                    bank.offer(&w, 2.5, || Carrier::Times(g, x, a));
                    for (out, (p, q)) in w.iter_mut().zip(u.iter().zip(b)) {
                        *out = p / q;
                    }
                    bank.offer(&w, 3., || Carrier::Over(g, x, a));
                }
            }
        }
        if let Some(student) = student {
            let mut values = Values::new(x);
            if eval(student, &mut values).is_ok() {
                for (e, v) in values.iter() {
                    if !e.is_atom() && !e.has_float() && e.count_ops() <= 10 {
                        bank.offer(v, 2., || Carrier::Student(e.clone()));
                    }
                }
            }
        }
        let m = bank.carriers.len();
        if m == 0 {
            return Err(Failure::Value("no valid carriers".into()));
        }
        let v = Mat::from_vec(m, n, bank.values);
        let mut log = v.map(|a| a.abs().ln());
        for i in 0..m {
            let row = log.row_mut(i);
            if !row.iter().all(|a| a.is_finite()) {
                row.fill(0.);
            }
        }
        let discount = bank.cost.iter().map(|c| 1. - 0.002 * c).collect();
        Ok(Space {
            symbols: symbols.to_vec(),
            carriers: bank.carriers,
            linear_t: unit(&v).t(),
            central_t: unit(&central(&v)).t(),
            orders_t: unit(&log).t(),
            v,
            cost: bank.cost,
            discount,
            log,
        })
    }

    fn expr(&self, j: usize) -> Expr {
        self.carriers[j].expr(&self.symbols)
    }

    pub fn section(&self, c: &[f64], js: &[usize]) -> Result<Expr, Failure> {
        let mut terms = vec![short(c[0])?];
        for (&a, &j) in c[1..].iter().zip(js) {
            if a != 0. {
                terms.push(short(a)? * self.expr(j));
            }
        }
        Ok(Expr::sum(terms))
    }

    pub fn factor(&self, powers: &[f64], js: &[usize]) -> Result<Expr, Failure> {
        let mut factors = Vec::with_capacity(js.len());
        for (&p, &j) in powers.iter().zip(js) {
            if p != 0. {
                let base = if p.fract() == 0. { self.expr(j) } else { self.expr(j).abs() };
                factors.push(base.pow(&short(p)?));
            }
        }
        Ok(Expr::product(factors))
    }
}
