mod circuit;
mod eval;
mod tree;

use std::cell::RefCell;
use std::sync::Arc;

use eqfind_core::linalg::{all_finite, allclose, max_abs, median, ptp};
use eqfind_core::{Expr, Mat};
use rustc_hash::{FxHashMap, FxHashSet};

pub use eval::EvalError;
pub(crate) use eval::Symbolic;
use eval::{Numeric, Value};
use tree::{Tree, TreeError};

use crate::libm::{asinh, atanh, np_power, np_sign, round11};
use crate::token::{Token, parse_int};
use circuit::{Columns, Scratch, circuit};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Chart {
    Sum,
    Product,
    Exp,
    Log,
    Inv,
    Neg,
    Tanh,
    Atan,
    Asinh,
    Sinh,
    Root(i8),
    Power(i8),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Action {
    chart: Chart,
    fixed: Option<Tree>,
    reverse: bool,
}

impl Action {
    fn plain(chart: Chart) -> Action {
        Action { chart, fixed: None, reverse: false }
    }

    fn size(&self) -> usize {
        self.fixed.as_ref().map_or(1, Tree::len)
    }

    fn pull(&self, z: &[f64], evaluate: &mut Numeric) -> Result<Option<Vec<f64>>, EvalError> {
        fn map(z: &[f64], f: impl Fn(f64) -> f64) -> Option<Vec<f64>> {
            Some(z.iter().map(|&v| f(v)).collect())
        }
        if let Some(fixed) = &self.fixed {
            let a = evaluate.evaluate(fixed)?;
            let sum = self.chart == Chart::Sum;
            let reverse = self.reverse;
            let step = move |a: f64, z: f64| match (sum, reverse) {
                (true, true) => a - z,
                (true, false) => z - a,
                (false, true) => a / z,
                (false, false) => z / a,
            };
            return Ok(match a {
                Value::Float(a) | Value::Scalar(a) => map(z, |v| step(a, v)),
                Value::Array(a) => Some(a.iter().zip(z).map(|(&a, &v)| step(a, v)).collect()),
                Value::Complex => None,
            });
        }
        Ok(match self.chart {
            Chart::Exp => map(z, f64::ln),
            Chart::Log => map(z, f64::exp),
            Chart::Inv => map(z, |v| 1. / v),
            Chart::Neg => map(z, |v| -v),
            Chart::Tanh => map(z, atanh),
            Chart::Atan => map(z, f64::tan),
            Chart::Asinh => map(z, f64::sinh),
            Chart::Sinh => map(z, asinh),
            Chart::Root(k) => {
                let mut out = Vec::new();
                np_power(z, f64::from(k), &mut out);
                Some(out)
            }
            Chart::Power(k) => {
                let exponent = 1. / f64::from(k);
                let mut out = Vec::new();
                if k % 2 != 0 {
                    let magnitude: Vec<f64> = z.iter().map(|v| v.abs()).collect();
                    np_power(&magnitude, exponent, &mut out);
                    for (value, &v) in out.iter_mut().zip(z) {
                        *value *= np_sign(v);
                    }
                } else {
                    np_power(z, exponent, &mut out);
                }
                Some(out)
            }
            Chart::Sum | Chart::Product => {
                return Err(EvalError::Value("a group step without its members"));
            }
        })
    }

    fn wrap(&self, term: Tree) -> Tree {
        let unary = |op: Token| Tree::new(op, vec![term.clone()], Vec::new());
        let fixed_power = |op: Token, k: i8| Tree::new(op, vec![term.clone(), Tree::leaf(Token::from(k.to_string().as_str()))], Vec::new());
        match (self.chart, &self.fixed) {
            (Chart::Sum | Chart::Product, Some(fixed)) => {
                let op = if self.chart == Chart::Sum { Token::AddOpen } else { Token::MulOpen };
                let (mut pos, mut neg) = (fixed.pos().to_vec(), fixed.neg().to_vec());
                if self.reverse {
                    neg.push(term)
                } else {
                    pos.push(term)
                }
                Tree::new(op, pos, neg)
            }
            (Chart::Sum, None) => Tree::new(Token::AddOpen, vec![term], Vec::new()),
            (Chart::Product, None) => Tree::new(Token::MulOpen, vec![term], Vec::new()),
            (Chart::Exp, _) => unary(Token::Exp),
            (Chart::Log, _) => unary(Token::Log),
            (Chart::Inv, _) => unary(Token::Inv),
            (Chart::Neg, _) => unary(Token::Neg),
            (Chart::Tanh, _) => unary(Token::Tanh),
            (Chart::Atan, _) => unary(Token::Atan),
            (Chart::Asinh, _) => unary(Token::Asinh),
            (Chart::Sinh, _) => unary(Token::Sinh),
            (Chart::Root(k), _) => fixed_power(Token::Rootn, k),
            (Chart::Power(k), _) => fixed_power(Token::Pow, k),
        }
    }
}

fn path(root: &Tree) -> Vec<(Vec<Action>, Vec<usize>)> {
    let mut out = Vec::new();
    let mut steps: Vec<Action> = Vec::new();
    let mut tree = root.clone();
    loop {
        let child = match tree.op() {
            op @ (Token::AddOpen | Token::MulOpen) => {
                let chart = if *op == Token::AddOpen { Chart::Sum } else { Chart::Product };
                let members = tree.pos().len();
                let mut chosen: Option<(usize, &Tree)> = None;
                for (i, member) in tree.pos().iter().chain(tree.neg()).enumerate() {
                    if member.axes().is_empty() {
                        continue;
                    }
                    let better = chosen.is_none_or(|(_, best)| (member.axes().len(), member.len()) > (best.axes().len(), best.len()));
                    if better {
                        chosen = Some((i, member));
                    }
                }
                let Some((at, member)) = chosen else {
                    return out;
                };
                let without = |members: &[Tree], offset: usize, keep: &dyn Fn(&Tree) -> bool| -> Vec<Tree> {
                    members.iter().enumerate().filter(|(i, m)| i + offset != at && keep(m)).map(|(_, m)| m.clone()).collect()
                };
                let mut reverse = at >= members;
                let mut rest = Tree::new(op.clone(), without(tree.pos(), 0, &|_| true), without(tree.neg(), members, &|_| true));
                let mut next = member.clone();
                if rest.free() {
                    let unknown = |members: &[Tree], offset: usize| -> Vec<Tree> {
                        members.iter().enumerate().filter(|(i, m)| m.free() || i + offset == at).map(|(_, m)| m.clone()).collect()
                    };
                    next = Tree::new(op.clone(), unknown(tree.pos(), 0), unknown(tree.neg(), members));
                    rest = Tree::new(op.clone(), without(tree.pos(), 0, &|m| !m.free()), without(tree.neg(), members, &|m| !m.free()));
                    if rest.axes().is_empty() {
                        return out;
                    }
                    reverse = false;
                }
                if !rest.pos().is_empty() || !rest.neg().is_empty() || reverse {
                    steps.push(Action { chart, fixed: Some(rest), reverse });
                }
                next
            }
            op @ (Token::Log | Token::Exp | Token::Inv | Token::Neg | Token::Asinh | Token::Sinh | Token::Tanh | Token::Atan) => {
                steps.push(Action::plain(match op {
                    Token::Log => Chart::Log,
                    Token::Exp => Chart::Exp,
                    Token::Inv => Chart::Inv,
                    Token::Neg => Chart::Neg,
                    Token::Asinh => Chart::Asinh,
                    Token::Sinh => Chart::Sinh,
                    Token::Tanh => Chart::Tanh,
                    _ => Chart::Atan,
                }));
                tree.pos()[0].clone()
            }
            op @ (Token::Pow | Token::Rootn) => {
                let degree = match tree.pos()[1].op() {
                    Token::Literal(literal) => match literal.as_str() {
                        "2" => 2,
                        "3" => 3,
                        "4" => 4,
                        "5" => 5,
                        "-2" => -2,
                        "-3" => -3,
                        _ => return out,
                    },
                    _ => return out,
                };
                steps.push(Action::plain(if *op == Token::Pow { Chart::Power(degree) } else { Chart::Root(degree) }));
                tree.pos()[0].clone()
            }
            _ => return out,
        };
        tree = child;
        if tree.axes().is_empty() || steps.len() > 5 {
            return out;
        }
        if !steps.is_empty() {
            out.push((steps.clone(), tree.axes().to_vec()));
        }
    }
}

#[derive(Clone, Debug)]
pub struct View {
    steps: Vec<Action>,
    pub axes: Vec<usize>,
    pub y: Vec<f64>,
    pub votes: usize,
}

impl View {
    pub fn lift(&self, program: &[Token]) -> Result<Vec<Token>, TreeError> {
        let rename = |index: i64| -> Result<Token, TreeError> {
            let len = self.axes.len() as i64;
            let at = if index >= 1 { index - 1 } else { index - 1 + len };
            if !(0..len).contains(&at) {
                return Err(TreeError::UnboundVariable);
            }
            Ok(Token::Var(u32::try_from(self.axes[at as usize] + 1).map_err(|_| TreeError::UnboundVariable)?))
        };
        let mut tokens = Vec::with_capacity(program.len());
        for token in program {
            tokens.push(match token {
                Token::Var(k) => rename(i64::from(*k))?,
                Token::Literal(literal) => match literal.as_str().strip_prefix('x') {
                    Some(index) => rename(parse_int(index).ok_or(TreeError::UnboundVariable)?.to_i64())?,
                    None => token.clone(),
                },
                other => other.clone(),
            });
        }
        let inputs = self.axes.iter().max().ok_or(TreeError::UnboundVariable)? + 1;
        let mut tree = Tree::parse(&tokens, inputs)?;
        for step in self.steps.iter().rev() {
            tree = step.wrap(tree);
        }
        Ok(tree.tokens())
    }

    pub fn compose(&self, expr: &Expr, symbols: &[Expr]) -> Result<Expr, EvalError> {
        let rename: FxHashMap<Expr, Expr> = symbols
            .iter()
            .zip(&self.axes)
            .map(|(symbol, &axis)| symbols.get(axis).cloned().map(|to| (symbol.clone(), to)))
            .collect::<Option<_>>()
            .ok_or(EvalError::Value("unbound variable"))?;
        wrap_all(&self.steps, expr.xreplace(&rename), symbols)
    }
}

fn wrap_all(steps: &[Action], mut value: Expr, symbols: &[Expr]) -> Result<Expr, EvalError> {
    let hole = u32::try_from(symbols.len() + 1).map_err(|_| EvalError::Value("unbound variable"))?;
    let context = Tree::leaf(Token::Var(hole));
    let mut inputs = symbols.to_vec();
    for action in steps.iter().rev() {
        inputs.push(value);
        let wrapped = Symbolic::new(&inputs).evaluate(&action.wrap(context.clone()));
        inputs.pop();
        value = wrapped?;
    }
    Ok(value)
}

struct Votes {
    keys: Vec<(Vec<Action>, Vec<usize>)>,
    counts: Vec<usize>,
    index: FxHashMap<(Vec<Action>, Vec<usize>), usize>,
}

pub struct Forest {
    x: Mat,
    y: Vec<f64>,
    votes: Votes,
    fragments: Vec<Tree>,
    evaluate: RefCell<Numeric>,
}

impl Forest {
    pub fn new(x: &Mat, y: &[f64], programs: &[Vec<Token>]) -> Forest {
        assert_eq!(x.rows(), y.len(), "one response per row of the table");
        let d = x.cols();
        let mut votes = Votes { keys: Vec::new(), counts: Vec::new(), index: FxHashMap::default() };
        let mut fragments: FxHashMap<Tree, usize> = FxHashMap::default();
        for program in programs {
            let Ok(tree) = Tree::parse(program, d) else {
                continue;
            };
            let mut voted: FxHashSet<usize> = FxHashSet::default();
            for key in path(&tree) {
                let at = match votes.index.get(&key) {
                    Some(&at) => at,
                    None => {
                        votes.keys.push(key.clone());
                        votes.counts.push(0);
                        votes.index.insert(key, votes.keys.len() - 1);
                        votes.keys.len() - 1
                    }
                };
                if voted.insert(at) {
                    votes.counts[at] += 1;
                }
            }
            let mut pending = vec![tree];
            let mut atoms: FxHashSet<Tree> = FxHashSet::default();
            while let Some(node) = pending.pop() {
                let stem = node.unit();
                if !stem.axes().is_empty() && !stem.free() {
                    atoms.insert(stem);
                }
                pending.extend(node.pos().iter().cloned());
                pending.extend(node.neg().iter().cloned());
            }
            for atom in atoms {
                *fragments.entry(atom).or_insert(0) += 1;
            }
        }
        let mut ranked: Vec<(Tree, usize, String)> = fragments
            .into_iter()
            .map(|(tree, count)| {
                let mut text = String::new();
                tree.write_text(&mut text);
                (tree, count, text)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.len().cmp(&b.0.len())).then_with(|| a.2.cmp(&b.2)));
        let fragments = ranked.into_iter().map(|item| item.0).collect();
        let columns = x.columns().into_iter().map(Arc::from).collect();
        Forest { x: x.clone(), y: y.to_vec(), votes, fragments, evaluate: RefCell::new(Numeric::new(columns)) }
    }

    pub fn views(&self, limit: usize) -> Vec<View> {
        let mut evaluate = self.evaluate.borrow_mut();
        let mut order: Vec<usize> = (0..self.votes.keys.len()).collect();
        order.sort_by(|&a, &b| self.votes.counts[b].cmp(&self.votes.counts[a]));
        let mut candidates: Vec<(f64, View)> = Vec::new();
        'votes: for &at in order.iter().take(48) {
            let hits = self.votes.counts[at];
            if hits < 2 {
                break;
            }
            let (steps, axes) = &self.votes.keys[at];
            let mut target = self.y.clone();
            for step in steps {
                match step.pull(&target, &mut evaluate) {
                    Ok(Some(next)) => target = next,
                    Ok(None) | Err(_) => continue 'votes,
                }
            }
            if !all_finite(&target) || ptp(&target) == 0. || max_abs(&target) > 1e90 {
                continue;
            }
            let size: usize = steps.iter().map(Action::size).sum();
            let smaller = self.x.cols() as f64 - axes.len() as f64;
            let score = hits as f64 * (1. + 0.7 * smaller) * (1. + 0.08 * size.min(10) as f64);
            candidates.push((score, View { steps: steps.clone(), axes: axes.clone(), y: target, votes: hits }));
        }
        candidates.sort_by(|a, b| (-a.0).partial_cmp(&-b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut result: Vec<View> = Vec::new();
        for (_, view) in candidates {
            if result.iter().any(|q| view.axes == q.axes && allclose(&view.y, &q.y, 1e-12, 0.)) {
                continue;
            }
            result.push(view);
            if result.len() == limit {
                break;
            }
        }
        result
    }

    pub(crate) fn atoms(&self, cap: usize) -> (Vec<Tree>, Vec<Arc<[f64]>>) {
        let mut evaluate = self.evaluate.borrow_mut();
        let raw: Vec<Tree> = (0..self.x.cols()).map(|j| Tree::leaf(Token::Var(j as u32 + 1))).collect();
        let mut atoms: Vec<Tree> = Vec::new();
        let mut values: Vec<Arc<[f64]>> = Vec::new();
        let mut seen: FxHashSet<Vec<u64>> = FxHashSet::default();
        for term in raw.iter().chain(&self.fragments) {
            let Ok(Value::Array(col)) = evaluate.evaluate(term) else {
                continue;
            };
            if !all_finite(&col) {
                continue;
            }
            let size = max_abs(&col);
            if !(1e-100 < size && size < 1e100) || ptp(&col) < 1e-11 * size {
                continue;
            }
            let key: Vec<u64> = col.iter().take(12).map(|&v| round11(v / size).to_bits()).collect();
            if seen.insert(key) {
                atoms.push(term.clone());
                values.push(col);
            }
            if atoms.len() == cap {
                break;
            }
        }
        (atoms, values)
    }

    pub fn equations(&self, cap: usize, sink: &mut dyn FnMut(Expr) -> bool) -> Result<bool, EvalError> {
        let (atoms, values) = self.atoms(cap);
        let f = Columns { rows: self.y.len(), bank: &values };
        let (mut unit_metric, mut own_metric) = (Scratch::default(), Scratch::default());
        let ones = vec![1.; self.y.len()];
        let d = self.x.cols();
        let symbols = Expr::inputs(d);
        let mut render = Symbolic::new(&symbols);
        let whole = View { steps: Vec::new(), axes: (0..d).collect(), y: self.y.clone(), votes: 0 };
        let mut views = vec![whole];
        views.extend(self.views(4));
        for (at, view) in views.iter().enumerate() {
            let unit = max_abs(&view.y);
            let target: Vec<f64> = view.y.iter().map(|&v| v / unit).collect();
            let magnitude: Vec<f64> = target.iter().map(|v| v.abs()).collect();
            let center = median(&magnitude);
            let floor = if center > 1e-12 { center } else { 1e-12 };
            let relative: Vec<f64> = magnitude.iter().map(|&v| 1. / if v.is_nan() || v >= floor { v } else { floor }).collect();
            for (rows, own) in [(&ones, false), (&relative, true)] {
                for ratio in [false, true] {
                    let (scratch, prepared) = if own { (&mut own_metric, ratio) } else { (&mut unit_metric, at > 0 || ratio) };
                    let Some(best) = circuit(f, &target, rows, ratio, scratch, prepared).map_err(|_| EvalError::Singular)? else {
                        continue;
                    };
                    if best.error > 1e-4 {
                        continue;
                    }
                    let mut expression = |coef: &[f64]| -> Result<Expr, EvalError> {
                        let mut terms = Vec::new();
                        for (i, &c) in coef.iter().enumerate() {
                            if c != 0. {
                                let weight = Expr::float(c);
                                terms.push(if i == 0 { weight * Expr::int(1) } else { weight * render.evaluate(&atoms[i - 1])? });
                            }
                        }
                        Ok(Expr::sum(terms))
                    };
                    let value = Expr::float(unit) * expression(&best.p)? / expression(&best.q)?;
                    let value = wrap_all(&view.steps, value, &symbols)?;
                    if sink(value) {
                        return Ok(true);
                    }
                    if best.error < 1e-20 {
                        break;
                    }
                }
            }
        }
        Ok(false)
    }
}
