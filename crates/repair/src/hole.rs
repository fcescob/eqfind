use std::rc::Rc;

use eqfind_core::{Expr, Node};

use crate::numeric::{copysign, pow, power_scalar};
use crate::values::{Column, Value, Values, eval, inverse, unary};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Replace,
    Plus,
    Times,
}

#[derive(Clone)]
enum Apply {
    Add(Column),
    Mul(Column),
    Scale(f64),
    PowBy(f64),
    PowByColumn(Column),
    ExpOf(f64),
    ExpOfColumn(Column),
    Fun(fn(f64) -> f64),
}

pub struct Step {
    pub parent: Expr,
    pub index: usize,
    apply: Apply,
}

struct Link {
    step: Step,
    outer: Path,
}

#[derive(Clone, Default)]
pub struct Path {
    head: Option<Rc<Link>>,
    len: usize,
}

impl Path {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&self, step: Step) -> Path {
        Path { head: Some(Rc::new(Link { step, outer: self.clone() })), len: self.len + 1 }
    }

    pub fn steps(&self) -> impl Iterator<Item = &Step> {
        let mut at = self.head.as_deref();
        std::iter::from_fn(move || {
            let link = at?;
            at = link.outer.head.as_deref();
            Some(&link.step)
        })
    }
}

pub struct Hole {
    pub node: Option<Expr>,
    pub old: Option<Column>,
    pub path: Path,
    pub mode: Mode,
    pub target: Column,
}

impl Hole {
    pub(crate) fn root(y: Column) -> Hole {
        Hole { node: None, old: None, path: Path::default(), mode: Mode::Replace, target: y }
    }

    fn old(&self) -> &[f64] {
        self.old.as_deref().expect("a hole that adds or multiplies sits at a node")
    }

    pub fn restore(&self, z: &mut [f64], delta: f64) {
        match self.mode {
            Mode::Replace => {}
            Mode::Plus => {
                let old = self.old();
                if delta != 0. {
                    let gain = 1. + delta;
                    z.iter_mut().zip(old).for_each(|(z, &o)| *z += gain * o);
                } else {
                    z.iter_mut().zip(old).for_each(|(z, &o)| *z += o);
                }
            }
            Mode::Times => {
                let old = self.old();
                z.iter_mut().zip(old).for_each(|(z, &o)| *z *= o);
                if delta != 0. {
                    z.iter_mut().for_each(|z| *z += delta);
                }
            }
        }
        for step in self.path.steps() {
            match &step.apply {
                Apply::Add(other) => z.iter_mut().zip(other.iter()).for_each(|(z, &o)| *z += o),
                Apply::Mul(other) => z.iter_mut().zip(other.iter()).for_each(|(z, &o)| *z *= o),
                Apply::Scale(other) => z.iter_mut().for_each(|z| *z *= other),
                Apply::PowBy(other) => power_scalar(z, *other),
                Apply::PowByColumn(other) => z.iter_mut().zip(other.iter()).for_each(|(z, &o)| *z = pow(*z, o)),
                Apply::ExpOf(other) => z.iter_mut().for_each(|z| *z = pow(*other, *z)),
                Apply::ExpOfColumn(other) => z.iter_mut().zip(other.iter()).for_each(|(z, &o)| *z = pow(o, *z)),
                Apply::Fun(f) => z.iter_mut().for_each(|z| *z = f(*z)),
            }
        }
    }

    pub fn restore_expr(&self, z: Expr, delta: f64) -> Expr {
        let node = || self.node.clone().expect("a hole that adds or multiplies sits at a node");
        let mut z = match self.mode {
            Mode::Replace => z,
            Mode::Plus => {
                let old = if delta != 0. { &Expr::float(1. + delta) * &node() } else { node() };
                Expr::raw(Node::Add([old, z].into()))
            }
            Mode::Times => {
                let product = Expr::raw(Node::Mul([node(), z].into()));
                if delta != 0. { Expr::raw(Node::Add([product, Expr::float(delta)].into())) } else { product }
            }
        };
        for step in self.path.steps() {
            let replaced =
                |args: &[Expr]| -> Box<[Expr]> { args.iter().enumerate().map(|(i, a)| if i == step.index { z.clone() } else { a.clone() }).collect() };
            z = Expr::raw(match step.parent.node() {
                Node::Add(args) => Node::Add(replaced(args)),
                Node::Mul(args) => Node::Mul(replaced(args)),
                Node::Pow(_, exponent) if step.index == 0 => Node::Pow(z, exponent.clone()),
                Node::Pow(base, _) => Node::Pow(base.clone(), z),
                Node::Fun(f, _) => Node::Fun(*f, z),
                _ => unreachable!("a path leads through sums, products, powers and functions"),
            });
        }
        z
    }
}

fn zip(a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) -> Column {
    a.iter().zip(b).map(|(&p, &q)| f(p, q)).collect()
}

pub fn holes(e: &Expr, values: &mut Values, desired: &Column, path: &Path, sink: &mut dyn FnMut(Hole) -> bool) -> bool {
    let Some(old) = values.get(e).cloned() else {
        return false;
    };
    let hole = |mode, target| Hole { node: Some(e.clone()), old: Some(old.clone()), path: path.clone(), mode, target };
    if sink(hole(Mode::Replace, desired.clone()))
        || sink(hole(Mode::Plus, zip(desired, &old, |d, o| d - o)))
        || sink(hole(Mode::Times, zip(desired, &old, |d, o| d / o)))
    {
        return true;
    }
    if path.len() >= 9 {
        return false;
    }
    let operands: Vec<Expr> = match e.node() {
        Node::Add(args) | Node::Mul(args) => args.to_vec(),
        Node::Pow(base, exponent) => vec![base.clone(), exponent.clone()],
        Node::Fun(_, a) => vec![a.clone()],
        _ => return false,
    };
    for (i, a) in operands.iter().enumerate() {
        if a.is_constant() {
            continue;
        }
        let Some(v) = values.get(a).cloned() else {
            return false;
        };
        let (apply, target) = match e.node() {
            Node::Add(_) => {
                let other = zip(&old, &v, |o, v| o - v);
                let target = zip(desired, &other, |d, o| d - o);
                (Apply::Add(other), target)
            }
            Node::Mul(_) => {
                let quotient = zip(&old, &v, |o, v| o / v);
                let other = if quotient.iter().all(|q| q.is_finite()) {
                    Value::Column(quotient)
                } else {
                    let mut product = Value::Scalar(1.);
                    for (j, b) in operands.iter().enumerate() {
                        if j != i {
                            let Ok(factor) = eval(b, values) else {
                                return false;
                            };
                            product = product.mul(&factor);
                        }
                    }
                    product
                };
                match other {
                    Value::Scalar(other) => (Apply::Scale(other), desired.iter().map(|d| d / other).collect()),
                    Value::Column(other) => {
                        let target = zip(desired, &other, |d, o| d / o);
                        (Apply::Mul(other), target)
                    }
                }
            }
            Node::Pow(..) => {
                let Ok(other) = eval(&operands[1 - i], values) else {
                    return false;
                };
                match (i, other) {
                    (1, Value::Scalar(base)) => {
                        let log_base = base.ln();
                        (Apply::ExpOf(base), desired.iter().map(|d| d.ln() / log_base).collect())
                    }
                    (1, Value::Column(base)) => {
                        let target = zip(desired, &base, |d, b| d.ln() / b.ln());
                        (Apply::ExpOfColumn(base), target)
                    }
                    (_, Value::Scalar(exponent)) => {
                        let root = 1. / exponent;
                        let target: Column = if exponent.fract() == 0. && exponent.is_finite() {
                            let mut magnitude: Vec<f64> = desired.iter().map(|d| d.abs()).collect();
                            power_scalar(&mut magnitude, root);
                            let odd = exponent.rem_euclid(2.) != 0.;
                            let sign = if odd { desired } else { &v };
                            magnitude.iter().zip(sign.iter()).map(|(&m, &s)| copysign(m, s)).collect()
                        } else {
                            let mut target = desired.to_vec();
                            power_scalar(&mut target, root);
                            target.into()
                        };
                        (Apply::PowBy(exponent), target)
                    }
                    (_, Value::Column(exponent)) => {
                        let target = zip(desired, &exponent, |d, x| pow(d, 1. / x));
                        (Apply::PowByColumn(exponent), target)
                    }
                }
            }
            Node::Fun(f, _) => {
                let Some(target) = inverse(*f, desired, &v) else {
                    continue;
                };
                let Some(function) = unary(*f) else {
                    return false;
                };
                (Apply::Fun(function), target)
            }
            _ => unreachable!("operands were listed for sums, products, powers and functions"),
        };
        let below = path.push(Step { parent: e.clone(), index: i, apply });
        if holes(a, values, &target, &below, sink) {
            return true;
        }
    }
    false
}
