use std::rc::Rc;

use eqfind_core::linalg::{lstsq, max_abs};
use eqfind_core::{Expr, Mat};
use eqfind_design::{sheet, valid};
use eqfind_native::libm::atanh;
use eqfind_native::preimage::{Context, Options, contexts};
use eqfind_repair::numeric::norm;
use eqfind_repair::{Value, Values, eval};

use crate::Failure;
use crate::grow::{refit, snap};
use crate::lapack::eigh_upper;
use crate::space::Space;
use crate::support::{by_score, round2_decimal, short, std};

pub(crate) enum Undo {
    Base(Expr),
    Preimage(Context),
    Section { c: Vec<f64>, js: Vec<usize> },
    Factor { p: Vec<f64>, js: Vec<usize> },
    Reciprocal,
    Root(Expr),
    Exp(Expr),
    Square(Expr),
    Unfold(Vec<f64>),
    Log,
    NegLog,
    Tanh,
    Sin,
}

struct Step {
    undo: Undo,
    outer: Lift,
}

#[derive(Clone, Default)]
pub(crate) struct Lift(Option<Rc<Step>>);

impl Lift {
    fn then(&self, undo: Undo) -> Lift {
        Lift(Some(Rc::new(Step { undo, outer: self.clone() })))
    }

    pub fn apply(&self, mut z: Expr, space: &Space, symbols: &[Expr]) -> Result<Expr, Failure> {
        let mut at = &self.0;
        while let Some(step) = at {
            z = match &step.undo {
                Undo::Base(base) => z + base,
                Undo::Preimage(context) => context.lift(&z),
                Undo::Section { c, js } => z + space.section(c, js)?,
                Undo::Factor { p, js } => z * space.factor(p, js)?,
                Undo::Reciprocal => z.recip(),
                Undo::Root(sheet) => sheet * z.sqrt(),
                Undo::Exp(sheet) => sheet * z.exp(),
                Undo::Square(sheet) => sheet * z.powi(2),
                Undo::Unfold(weights) => {
                    let mut terms = Vec::with_capacity(symbols.len());
                    for (&k, x) in weights[1..].iter().zip(symbols) {
                        if k != 0. {
                            terms.push(short(k)? * x);
                        }
                    }
                    (short(weights[0])? + Expr::sum(terms) + z).powi(2)
                }
                Undo::Log => z.log(),
                Undo::NegLog => -z.log(),
                Undo::Tanh => z.tanh(),
                Undo::Sin => z.sin(),
            };
            at = &step.outer.0;
        }
        Ok(z)
    }
}

pub(crate) struct Goal {
    pub t: Vec<f64>,
    pub lift: Lift,
    pub cost: f64,
    pub reliable: Option<Rc<[bool]>>,
}

impl Goal {
    pub fn chart(&self, t: Vec<f64>, undo: Undo, cost: f64) -> Goal {
        Goal { t, lift: self.lift.then(undo), cost: self.cost + cost, reliable: self.reliable.clone() }
    }

    pub fn subtract(&self, v: &[f64], c: Vec<f64>, js: Vec<usize>, cost: f64) -> Goal {
        let t = self.t.iter().zip(v).map(|(t, v)| t - v).collect();
        self.chart(t, Undo::Section { c, js }, cost)
    }

    pub fn divide(&self, v: &[f64], p: Vec<f64>, js: Vec<usize>, cost: f64) -> Goal {
        let t = self.t.iter().zip(v).map(|(t, v)| t / v).collect();
        self.chart(t, Undo::Factor { p, js }, cost)
    }

    fn map(&self, f: impl Fn(f64) -> f64, undo: Undo) -> Goal {
        self.chart(self.t.iter().map(|&t| f(t)).collect(), undo, 1.)
    }
}

pub(crate) fn inputs(x: &Mat, y: &[f64], student: Option<&Expr>) -> Result<Vec<Rc<Goal>>, Failure> {
    let root = Goal { t: y.to_vec(), lift: Lift::default(), cost: 0., reliable: None };
    let mut goals = vec![Rc::new(root)];
    if let Some(student) = student.filter(|s| s.is_add()) {
        let mut terms: Vec<(f64, Expr, Rc<[f64]>, f64)> = Vec::new();
        let mut values = Values::new(x);
        for branch in student.add_args() {
            let (a, term) = branch.coeff_rest();
            if !term.has_symbols() || term.count_ops() > 16 {
                continue;
            }
            let c = a.to_f64();
            if !(0.01 <= c.abs() && c.abs() <= 100.) {
                continue;
            }
            let Ok(Value::Column(v)) = eval(&term, &mut values) else {
                continue;
            };
            if valid(&v) {
                terms.push((c.abs() * std(&v), term, v, c));
            }
        }
        terms.sort_by(|a, b| by_score(-a.0, -b.0));
        let mut base = Expr::zero();
        let mut residual = y.to_vec();
        let floor = 0.002 * std(y);
        for (strength, term, v, c) in terms.into_iter().take(7) {
            if strength < floor {
                break;
            }
            let nearest = c.round_ties_even();
            let weight = if (c - nearest).abs() < 0.08 && nearest != 0. { nearest } else { round2_decimal(c) };
            base = base + short(weight)? * term;
            residual.iter_mut().zip(v.iter()).for_each(|(r, v)| *r -= weight * v);
            goals.push(Rc::new(Goal { t: residual.clone(), lift: Lift::default().then(Undo::Base(base.clone())), cost: 1., reliable: None }));
        }
    }
    for mut context in contexts(x, y, &[], &[], Options { depth: 4, beam: 2, limit: 4 }) {
        let t = std::mem::take(&mut context.target);
        goals.push(Rc::new(Goal { t, lift: Lift::default().then(Undo::Preimage(context)), cost: 1., reliable: None }));
    }
    Ok(goals)
}

fn unfold(goal: &Goal, x: &Mat) -> Result<Option<Goal>, Failure> {
    let t = &goal.t;
    let (n, d) = x.shape();
    if t.iter().any(|&v| v < 0.) || n < (d + 1) * (d + 2) {
        return Ok(None);
    }
    let mut scale = vec![1.; d + 1];
    for (j, peak) in scale[1..].iter_mut().enumerate() {
        *peak = max_abs(&x.col(j));
    }
    let a = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] / scale[j] });
    let pairs: Vec<(usize, usize)> = (0..=d).flat_map(|i| (i..=d).map(move |j| (i, j))).collect();
    let b = Mat::from_fn(n, pairs.len(), |row, k| a[(row, pairs[k].0)] * a[(row, pairs[k].1)]);
    let c = lstsq(&b, t, Some(1e-10))?.x;
    let mut q = Mat::zeros(d + 1, d + 1);
    for (&(i, j), &c) in pairs.iter().zip(&c) {
        q[(i, j)] = c * if i == j { 1. } else { 0.5 };
    }
    let (p, u) = eigh_upper(&q)?;
    let top = p[d];
    if top <= 0. || norm(&p[..d]) > 0.35 * top {
        return Ok(None);
    }
    let root: Vec<f64> = t.iter().map(|v| v.sqrt()).collect();
    let mut h = a.matvec(&u.col(d));
    let lowest = h.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if h.iter().any(|v| v.is_nan()) || !(lowest < 0. && 0. < highest) {
        return Ok(None);
    }
    let mut fitted = vec![0.; d + 1];
    let mut signed: Vec<f64> = Vec::with_capacity(n);
    for _ in 0..3 {
        signed.clear();
        signed.extend(root.iter().zip(&h).map(|(r, h)| r.copysign(*h)));
        fitted = refit(&a, &signed)?;
        h = a.matvec(&fitted);
    }
    let unscaled: Vec<f64> = fitted.iter().zip(&scale).map(|(b, s)| b / s).collect();
    let mut weights = snap(&unscaled);
    for (w, b) in weights.iter_mut().zip(&unscaled) {
        if b.abs() < 0.075 {
            *w = 0.;
        }
    }
    if !weights[1..].iter().any(|w| *w != 0.) {
        return Ok(None);
    }
    let rescaled: Vec<f64> = weights.iter().zip(&scale).map(|(w, s)| w * s).collect();
    let h = a.matvec(&rescaled);
    signed.clear();
    signed.extend(root.iter().zip(&h).map(|(r, h)| r.copysign(*h)));
    let defect: Vec<f64> = signed.iter().zip(&h).map(|(s, h)| s - h).collect();
    if norm(&defect) > 0.35 * norm(&root) {
        return Ok(None);
    }
    let reliable: Rc<[bool]> = h.iter().zip(&root).map(|(h, r)| h.abs() + r > 1.).collect();
    Ok(Some(Goal { t: defect, lift: goal.lift.then(Undo::Unfold(weights)), cost: goal.cost + 1., reliable: Some(reliable) }))
}

pub(crate) fn charts(goal: &Rc<Goal>, x: &Mat, symbols: &[Expr]) -> Result<Vec<Rc<Goal>>, Failure> {
    let t = &goal.t;
    let mut out = vec![goal.clone()];
    if t.iter().all(|&v| v != 0.) {
        out.push(Rc::new(goal.map(|v| 1. / v, Undo::Reciprocal)));
    }
    if let Some(sheet) = sheet(x, t, symbols) {
        out.push(Rc::new(goal.map(|v| v * v, Undo::Root(sheet.clone()))));
        out.push(Rc::new(goal.map(|v| v.abs().ln(), Undo::Exp(sheet.clone()))));
        out.push(Rc::new(goal.map(|v| v.abs().sqrt(), Undo::Square(sheet))));
    }
    if goal.cost <= 1. && t.iter().all(|&v| v >= 0.) {
        out.extend(unfold(goal, x)?.map(Rc::new));
    }
    let peak = max_abs(t);
    if peak < 70. {
        out.push(Rc::new(goal.map(f64::exp, Undo::Log)));
        out.push(Rc::new(goal.map(|v| (-v).exp(), Undo::NegLog)));
    }
    if peak < 1. {
        out.push(Rc::new(goal.map(atanh, Undo::Tanh)));
        out.push(Rc::new(goal.map(f64::asin, Undo::Sin)));
    }
    Ok(out)
}
