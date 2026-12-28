use std::collections::{HashMap, HashSet};

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{Mat, all_finite, argmax, dot, max_abs, mean, norm, pairwise_sum};
use eqfind_core::{Columns, Expr, Fun};
use eqfind_design::evaluate;
use eqfind_repair::{Value, Values, eval};

use crate::Failure;
use crate::student::Student;
use crate::support::{Layout, divided, key, linear, ls, number, round2, running_sum, scale, scale_column, slice_max, slice_min, valid};

#[derive(Clone)]
pub(crate) struct Reading {
    pub t: Vec<f64>,
    pub frame: Expr,
    hole: Expr,
}

impl Reading {
    fn of(t: Vec<f64>, hole: &Expr) -> Reading {
        Reading { t, frame: hole.clone(), hole: hole.clone() }
    }

    fn framed(&self, t: Vec<f64>, inner: &Expr) -> Reading {
        Reading { t, frame: self.lift(inner), hole: self.hole.clone() }
    }

    pub(crate) fn lift(&self, e: &Expr) -> Expr {
        self.frame.subs(&self.hole, e)
    }

    pub(crate) fn shift(&self, v: impl IntoIterator<Item = f64>, e: &Expr) -> Reading {
        let t = self.t.iter().zip(v).map(|(t, v)| t - v).collect();
        self.framed(t, &(&self.hole + e))
    }

    pub(crate) fn direct(&self) -> bool {
        self.frame == self.hole
    }

    pub(crate) fn squared(&self) -> bool {
        self.frame.has(&self.hole.sqrt())
    }

    pub(crate) fn transcendental(&self) -> bool {
        self.frame.has_fun(Fun::Log) || self.frame.has_fun(Fun::Exp)
    }
}

pub(crate) struct Panel<'a> {
    pub x: &'a Mat,
    pub y: &'a [f64],
    unit: f64,
    pub best: Option<Expr>,
    pub limit: f64,
    pub s: Vec<Expr>,
    pub terms: Vec<Expr>,
    pub a: Vec<Vec<f64>>,
    pub linear: usize,
    pub quad: usize,
    pub simple: usize,
    prefixes: Vec<Reading>,
    directions: Vec<Vec<f64>>,
    columns: Columns,
    hole: Expr,
}

struct Bank {
    rows: usize,
    terms: Vec<Expr>,
    values: Vec<Vec<f64>>,
    seen: HashSet<Vec<i64>>,
}

impl Bank {
    fn add(&mut self, e: impl FnOnce() -> Expr, v: Vec<f64>) {
        if v.len() != self.rows || !valid(&v) {
            return;
        }
        let Some(key) = key(&v) else { return };
        if self.seen.insert(key) {
            self.terms.push(e());
            self.values.push(v);
        }
    }
}

fn zip(a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    a.iter().zip(b).map(|(&p, &q)| f(p, q)).collect()
}

fn map(a: &[f64], f: impl Fn(f64) -> f64) -> Vec<f64> {
    a.iter().map(|&p| f(p)).collect()
}

type Unary = (fn(&Expr) -> Expr, fn(f64) -> f64);

const UNARY: [Unary; 7] = [
    (|z| z.sin(), f64::sin),
    (|z| z.cos(), f64::cos),
    (|z| z.exp(), f64::exp),
    (|z| (-z).exp(), |v| (-v).exp()),
    (|z| z.recip(), |v| 1. / v),
    (|z| z.sqrt(), f64::sqrt),
    (|z| z.log(), f64::ln),
];

impl<'a> Panel<'a> {
    pub(crate) fn new(x: &'a Mat, y: &'a [f64], prior: Option<&str>) -> Result<Panel<'a>, Failure> {
        let (n, d) = x.shape();
        let center = mean(y);
        let s = Expr::inputs(d);
        let cols = x.columns();
        let mut panel = Panel {
            x,
            y,
            unit: norm(&map(y, |v| v - center)),
            best: None,
            limit: 1. / 8192.,
            s: s.clone(),
            terms: Vec::new(),
            a: Vec::new(),
            linear: 0,
            quad: 0,
            simple: 0,
            prefixes: Vec::new(),
            directions: Vec::new(),
            columns: Columns::new(x),
            hole: Expr::symbol("_experiment"),
        };
        let mut bank = Bank { rows: n, terms: vec![Expr::one()], values: vec![vec![1.; n]], seen: HashSet::new() };
        for (e, v) in s.iter().zip(&cols) {
            bank.add(|| e.clone(), v.clone());
        }
        panel.linear = bank.values.len();
        for pair in combinations_with_replacement(d, 2) {
            let (i, j) = (pair[0], pair[1]);
            bank.add(|| &s[i] * &s[j], zip(&cols[i], &cols[j], |a, b| a * b));
        }
        panel.quad = bank.values.len();
        if let Some(text) = prior
            && !text.is_empty()
            && text.chars().count() < 8000
        {
            let student = Student::read(text).map_err(|e| Failure::Student(e.to_string()))?;
            if student.canonical.free_symbols().iter().all(|v| v.input().is_some_and(|i| i < d)) {
                panel.student(&student, &mut bank)?;
            }
        }
        for (e, v) in s.iter().zip(&cols) {
            for (f, g) in UNARY {
                let a = map(v, g);
                if all_finite(&a) {
                    bank.add(|| f(e), a);
                }
            }
        }
        panel.simple = bank.values.len();
        for triple in combinations_with_replacement(d, 3) {
            let (i, j, k) = (triple[0], triple[1], triple[2]);
            bank.add(|| &(&s[i] * &s[j]) * &s[k], (0..n).map(|r| cols[i][r] * cols[j][r] * cols[k][r]).collect());
        }
        for i in 0..d {
            for j in 0..d {
                bank.add(|| &s[i] * s[j].sin(), zip(&cols[i], &cols[j], |a, b| a * b.sin()));
                bank.add(|| &s[i] * s[j].cos(), zip(&cols[i], &cols[j], |a, b| a * b.cos()));
                if i != j {
                    bank.add(|| &s[i] / &s[j], zip(&cols[i], &cols[j], |a, b| a / b));
                }
            }
        }
        let single = bank.values.len() == 2;
        panel.directions = bank.values[1..]
            .iter()
            .map(|v| {
                let total = if single { pairwise_sum(v) } else { running_sum(v.iter().copied()) };
                let center = total / n as f64;
                let centered = map(v, |value| value - center);
                let size = if single { scale_column(&centered) } else { running_sum(centered.iter().map(|c| c * c)).sqrt().max(1e-90) };
                map(&centered, |value| value / size)
            })
            .collect();
        panel.terms = bank.terms;
        panel.a = bank.values;
        Ok(panel)
    }

    pub(crate) fn select(&self, ids: &[usize]) -> Mat {
        Mat::from_cols(&ids.iter().map(|&j| self.a[j].as_slice()).collect::<Vec<_>>())
    }

    pub(crate) fn leading(&self, count: usize) -> Mat {
        Mat::from_cols(&self.a[..count])
    }

    pub(crate) fn sizes(&self, ids: &[usize]) -> Vec<f64> {
        ids.iter().map(|&j| scale_column(&self.a[j])).collect()
    }

    fn student(&mut self, student: &Student, bank: &mut Bank) -> Result<(), Failure> {
        let expr = &student.ordered;
        let mut cache = Values::new(self.x);
        let old = match eval(expr, &mut cache) {
            Ok(Value::Scalar(v)) => Some(vec![v; self.y.len()]),
            Ok(Value::Column(v)) => Some(v.to_vec()),
            Err(_) => evaluate(&student.canonical, self.x).ok(),
        };
        if let Some(old) = old
            && all_finite(&old)
        {
            let error = norm(&zip(self.y, &old, |y, v| y - v)) / (10f64.sqrt() * self.unit);
            if error < self.limit {
                self.limit = error;
            }
        }
        let mut fragments: Vec<(Expr, Vec<f64>)> = Vec::new();
        let mut place: HashMap<Expr, usize> = HashMap::new();
        for (e, v) in cache.iter() {
            if e.is_atom() {
                continue;
            }
            let (c, u) = e.coeff_rest();
            if u.has_float() || c.is_zero() || u.count_ops() > 18 {
                continue;
            }
            let a = c.to_f64();
            if a != 0. && 1e-30 < a.abs() && a.abs() < 1e30 {
                let values = if a == 1. { v.to_vec() } else { map(v, |value| value / a) };
                match place.get(&u) {
                    Some(&at) => fragments[at].1 = values,
                    None => {
                        place.insert(u.clone(), fragments.len());
                        fragments.push((u, values));
                    }
                }
            }
        }
        fragments.sort_by_key(|(e, _)| std::cmp::Reverse(e.free_symbols().len()));
        for (e, v) in fragments.into_iter().take(24) {
            bank.add(|| e, v);
        }
        let mut pieces: Vec<(f64, Vec<f64>, Expr)> = Vec::new();
        for e in expr.add_args() {
            let (c, u) = e.coeff_rest();
            let Some(v) = cache.get(e) else { continue };
            if !u.has_symbols() || u.has_float() {
                continue;
            }
            let c = c.to_f64();
            if !(0.04 < c.abs() && c.abs() < 30.) || !valid(v) {
                continue;
            }
            let whole = c.round_ties_even();
            let k = if whole != 0. && (c - whole).abs() < 0.085 { whole } else { round2(c) };
            let gain = k / c;
            pieces.push((norm(v), map(v, |value| value * gain), number(k)? * u));
        }
        let mut f = Reading::of(self.y.to_vec(), &self.hole);
        pieces.sort_by(|p, q| q.0.total_cmp(&p.0));
        for (_, v, e) in pieces.iter().take(6) {
            f = f.shift(v.iter().copied(), e);
            self.prefixes.push(f.clone());
        }
        if (2..=6).contains(&pieces.len()) {
            for (_, v, e) in &pieces[..pieces.len() - 1] {
                self.prefixes.push(f.shift(v.iter().map(|value| -value), &-e));
            }
        }
        Ok(())
    }

    pub(crate) fn offer(&mut self, expr: Expr) {
        let d = self.s.len();
        if expr.has_special() || !expr.free_symbols().iter().all(|v| v.input().is_some_and(|i| i < d)) {
            return;
        }
        let v = self.columns.eval(&expr);
        let error = norm(&zip(&v, self.y, |v, y| v - y)) / self.unit;
        if error < self.limit {
            self.best = Some(expr);
            self.limit = error;
        }
    }

    pub(crate) fn anchors(&self, t: &[f64], linear: bool) -> Result<Vec<usize>, Failure> {
        let directions = if linear { &self.directions[..self.linear - 1] } else { &self.directions[..] };
        if directions.is_empty() {
            return Err(Failure::NoTerms);
        }
        let center = mean(t);
        let centered = map(t, |v| v - center);
        let mut r = centered.clone();
        let mut used: Vec<usize> = Vec::new();
        for _ in 0..6 {
            let scores: Vec<f64> = directions.iter().map(|direction| dot(&r, direction).abs()).collect();
            let i = argmax(&scores) + 1;
            if used.contains(&i) || scores[i - 1] < 0.14 * norm(&r) {
                break;
            }
            used.push(i);
            let m = Mat::from_cols(&used.iter().map(|&j| self.directions[j - 1].as_slice()).collect::<Vec<_>>());
            let fit = m.matvec(&ls(&m, &centered)?);
            r = zip(&centered, &fit, |c, f| c - f);
        }
        Ok(used)
    }

    pub(crate) fn readings(&self) -> Result<Vec<Reading>, Failure> {
        let mut roots: Vec<Reading> = vec![Reading::of(self.y.to_vec(), &self.hole)];
        roots.extend(self.prefixes.iter().cloned());
        let used = self.anchors(self.y, false)?;
        if !used.is_empty() {
            let ids: Vec<usize> = std::iter::once(0).chain(used.iter().copied()).collect();
            let a = self.select(&ids);
            let d = scale(&a, Layout::Columns);
            let mut c = ls(&divided(&a, &d), self.y)?;
            c.iter_mut().zip(&d).for_each(|(v, s)| *v /= s);
            let m: Vec<f64> = c[1..].iter().map(|v| v.round_ties_even()).collect();
            let mask: Vec<bool> = m.iter().zip(&c[1..]).map(|(&m, &c)| m != 0. && m.abs() <= 8. && (c - m).abs() < 0.16).collect();
            if mask.contains(&true) {
                let kept: Vec<f64> = m.iter().zip(&mask).map(|(&m, &keep)| if keep { m } else { m * 0. }).collect();
                let terms: Vec<&Expr> = used.iter().map(|&j| &self.terms[j]).collect();
                let bypass = (0..self.y.len()).map(|row| used.iter().zip(&kept).fold(0., |sum, (&j, &weight)| self.a[j][row].mul_add(weight, sum)));
                roots.push(roots[0].shift(bypass, &linear(terms, &kept)?));
            }
        }
        let mut seen: HashSet<Vec<i64>> = HashSet::new();
        let mut out = Vec::new();
        for f in roots {
            let t = &f.t;
            if !valid(t) {
                continue;
            }
            let Some(key) = key(t) else { continue };
            if !seen.insert(key) {
                continue;
            }
            let (low, high, peak) = (slice_min(t), slice_max(t), max_abs(t));
            let mut derived = Vec::new();
            if low >= 0. || high <= 0. {
                let sign: i64 = if high > 0. { 1 } else { -1 };
                if peak < 1e30 {
                    derived.push(f.framed(map(t, |v| v * v), &(sign * self.hole.sqrt())));
                }
                if t.iter().all(|&v| v != 0.) {
                    derived.push(f.framed(map(t, |v| v.abs().ln()), &(sign * self.hole.exp())));
                }
            }
            if peak < 62. {
                derived.push(f.framed(map(t, f64::exp), &self.hole.log()));
                derived.push(f.framed(map(t, |v| (-v).exp()), &-self.hole.log()));
            }
            out.push(f);
            out.extend(derived);
        }
        Ok(out)
    }
}
