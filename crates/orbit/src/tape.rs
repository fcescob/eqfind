use std::collections::HashMap;
use std::rc::Rc;

use eqfind_core::{Columns, Expr, Fun, Mat, Node, Num};

use crate::Failure;
use crate::join::number;
use crate::lambdify::lambdify;
use crate::student::Reader;
use crate::support::{Value, constant, copy_into, derivative, function, map_into, power_into, update, update2, zip_into};

#[derive(Clone)]
pub(crate) struct Edit {
    pub(crate) parameter: usize,
    pub(crate) donor: Expr,
    pub(crate) term: Rc<[f64]>,
}

#[derive(Clone, Default)]
pub(crate) struct Edits(Vec<(usize, Vec<Edit>)>);

impl Edits {
    pub(crate) fn at(&self, node: usize) -> &[Edit] {
        self.0.iter().find(|(i, _)| *i == node).map_or(&[], |(_, edits)| edits)
    }

    pub(crate) fn with(&self, node: usize, edit: Edit) -> Edits {
        let mut out = self.clone();
        match out.0.iter_mut().find(|(i, _)| *i == node) {
            Some((_, edits)) => edits.push(edit),
            None => out.0.push((node, vec![edit])),
        }
        out
    }
}

enum Step {
    Fixed(Vec<f64>),
    Constant,
    Parameter { slot: usize, sign: f64 },
    Add(Vec<usize>),
    Mul(Vec<usize>),
    Pow(usize, usize),
    Function(Fun, fn(f64) -> f64, usize),
}

pub(crate) struct Tape {
    exprs: Vec<Expr>,
    steps: Vec<Step>,
    values: Vec<Value>,
    pub(crate) params: Vec<f64>,
    pub(crate) repeated: bool,
    rows: usize,
}

struct Builder<'a> {
    tape: Tape,
    columns: &'a Columns,
    reader: &'a Reader,
    shared: bool,
    memo: HashMap<Expr, usize>,
}

impl Builder<'_> {
    fn visit(&mut self, e: &Expr) -> Result<usize, Failure> {
        if self.shared
            && let Some(&at) = self.memo.get(e)
        {
            self.tape.repeated |= e.has_symbols() || e.has_float();
            return Ok(at);
        }
        let (step, value) = if let Some(input) = e.as_sym().and_then(|s| s.input()) {
            (Step::Fixed(self.columns.col(input).to_vec()), Value::default())
        } else if !e.has_symbols() {
            let v = match e.node() {
                Node::Num(Num::Float(x)) => self.reader.float(*x),
                _ if e.has_float() => constant(&e.map_floats(&|x| Some(Expr::float(self.reader.float(x))))).ok_or(Failure::Complex)?,
                _ => constant(e).ok_or(Failure::Complex)?,
            };
            if e.has_float() {
                let found = if self.shared { self.tape.params.iter().position(|p| *p == v.abs()) } else { None };
                let slot = match found {
                    Some(slot) => {
                        self.tape.repeated = true;
                        slot
                    }
                    None => {
                        self.tape.params.push(v.abs());
                        self.tape.params.len() - 1
                    }
                };
                (Step::Parameter { slot, sign: if v < 0. { -1. } else { 1. } }, Value::Scalar(v))
            } else {
                (Step::Constant, Value::Scalar(v))
            }
        } else {
            let step = match e.node() {
                Node::Add(args) => Some(Step::Add(args.iter().map(|a| self.visit(a)).collect::<Result<_, _>>()?)),
                Node::Mul(args) => Some(Step::Mul(args.iter().map(|a| self.visit(a)).collect::<Result<_, _>>()?)),
                Node::Pow(base, exponent) => {
                    let base = self.visit(base)?;
                    Some(Step::Pow(base, self.visit(exponent)?))
                }
                Node::Fun(f, argument) => match function(*f) {
                    Some(numeric) => Some(Step::Function(*f, numeric, self.visit(argument)?)),
                    None => None,
                },
                _ => None,
            };
            let step = step.unwrap_or_else(|| {
                Step::Fixed(match lambdify(e, self.columns) {
                    Value::Column(values) => values,
                    Value::Scalar(value) => vec![value; self.columns.rows()],
                })
            });
            (step, Value::default())
        };
        let at = self.tape.steps.len();
        self.memo.insert(e.clone(), at);
        self.tape.exprs.push(e.clone());
        self.tape.steps.push(step);
        self.tape.values.push(value);
        Ok(at)
    }
}

impl Tape {
    pub(crate) fn new(expr: &Expr, columns: &Columns, reader: &Reader, shared: bool) -> Result<Tape, Failure> {
        let tape = Tape { exprs: Vec::new(), steps: Vec::new(), values: Vec::new(), params: Vec::new(), repeated: false, rows: columns.rows() };
        let mut builder = Builder { tape, columns, reader, shared, memo: HashMap::new() };
        builder.visit(expr)?;
        Ok(builder.tape)
    }

    pub(crate) fn len(&self) -> usize {
        self.steps.len()
    }

    pub(crate) fn expr(&self, node: usize) -> &Expr {
        &self.exprs[node]
    }

    pub(crate) fn is_operation(&self, node: usize) -> bool {
        matches!(self.steps[node], Step::Add(_) | Step::Mul(_) | Step::Pow(..) | Step::Function(..))
    }

    pub(crate) fn value(&self, node: usize) -> &Value {
        &self.values[node]
    }

    pub(crate) fn forward(&mut self, p: &[f64], edits: &Edits) -> &Value {
        fn combine(out: &mut Value, v: &[Value], args: &[usize], op: impl Fn(f64, f64) -> f64 + Copy) {
            zip_into(out, &v[args[0]], &v[args[1]], op);
            for &j in &args[2..] {
                update(out, &v[j], op);
            }
        }

        for i in 0..self.steps.len() {
            let mut out = std::mem::take(&mut self.values[i]);
            let v = &self.values;
            match &self.steps[i] {
                Step::Parameter { slot, sign } => out = Value::Scalar(p[*slot] * sign),
                Step::Fixed(fixed) => copy_into(&mut out, fixed),
                Step::Constant => {}
                Step::Add(args) => combine(&mut out, v, args, |a, b| a + b),
                Step::Mul(args) => combine(&mut out, v, args, |a, b| a * b),
                Step::Pow(base, exponent) => power_into(&mut out, &v[*base], &v[*exponent]),
                Step::Function(_, f, argument) => map_into(&mut out, &v[*argument], f),
            }
            for edit in edits.at(i) {
                let scale = p[edit.parameter];
                match &mut out {
                    Value::Column(out) => out.iter_mut().zip(edit.term.iter()).for_each(|(o, a)| *o += scale * a),
                    Value::Scalar(o) => out = Value::Column(edit.term.iter().map(|a| *o + scale * a).collect()),
                }
            }
            self.values[i] = out;
        }
        self.values.last().expect("a tape has a root")
    }

    pub(crate) fn backward(&self, parameters: usize, edits: &Edits) -> (Mat, Vec<Value>) {
        let count = self.steps.len();
        let v = &self.values;
        let mut g: Vec<Value> = vec![Value::Scalar(0.); count];
        g[count - 1] = Value::Column(vec![1.; self.rows]);
        let mut jac = Mat::zeros(parameters, self.rows);
        let mut scratch = Value::default();
        for i in (0..count).rev() {
            let (below, rest) = g.split_at_mut(i);
            let gi = &rest[0];
            for edit in edits.at(i) {
                jac.row_mut(edit.parameter).iter_mut().enumerate().for_each(|(r, o)| *o = gi.get(r) * edit.term[r]);
            }
            match &self.steps[i] {
                Step::Parameter { slot, sign } => jac.row_mut(*slot).iter_mut().enumerate().for_each(|(r, o)| *o += gi.get(r) * sign),
                Step::Fixed(_) | Step::Constant => {}
                Step::Add(args) => {
                    for &j in args {
                        update(&mut below[j], gi, |a, b| a + b);
                    }
                }
                Step::Mul(args) => {
                    for (k, &j) in args.iter().enumerate() {
                        let mut others = args.iter().enumerate().filter(|(h, _)| *h != k).map(|(_, &t)| &v[t]);
                        let first = others.next().expect("a product has two factors");
                        zip_into(&mut scratch, gi, first, |a, b| a * b);
                        for other in others {
                            update(&mut scratch, other, |a, b| a * b);
                        }
                        update(&mut below[j], &scratch, |a, b| a + b);
                    }
                }
                Step::Pow(j, k) => {
                    let (base, exponent) = (&v[*j], &v[*k]);
                    let mut lowered = Value::default();
                    map_into(&mut lowered, exponent, |e| e - 1.);
                    power_into(&mut scratch, base, &lowered);
                    let mut term = Value::default();
                    zip_into(&mut term, gi, exponent, |a, b| a * b);
                    update(&mut term, &scratch, |a, b| a * b);
                    update(&mut below[*j], &term, |a, b| a + b);
                    if matches!(self.steps[*k], Step::Parameter { .. }) || self.is_operation(*k) {
                        power_into(&mut scratch, base, exponent);
                        zip_into(&mut term, gi, &scratch, |a, b| a * b);
                        update(&mut term, base, |a, b| a * b.ln());
                        update(&mut below[*k], &term, |a, b| a + b);
                    }
                }
                Step::Function(f, numeric, j) => {
                    if edits.at(i).is_empty() {
                        zip_into(&mut scratch, &v[*j], &v[i], |x, value| derivative(*f, x, value));
                    } else {
                        map_into(&mut scratch, &v[*j], |x| derivative(*f, x, numeric(x)));
                    }
                    update2(&mut below[*j], gi, &scratch, |a, g, d| a + g * d);
                }
            }
        }
        (jac, g)
    }

    pub(crate) fn expression(&self, p: &[f64], edits: &Edits) -> Expr {
        let mut terms: Vec<Expr> = Vec::with_capacity(self.steps.len());
        for (i, step) in self.steps.iter().enumerate() {
            let mut t = match step {
                Step::Parameter { slot, sign } => number(p[*slot] * sign),
                Step::Fixed(_) | Step::Constant => self.exprs[i].clone(),
                Step::Add(args) => Expr::sum(args.iter().map(|&j| terms[j].clone())),
                Step::Mul(args) => Expr::product(args.iter().map(|&j| terms[j].clone())),
                Step::Pow(base, exponent) => terms[*base].pow(&terms[*exponent]),
                Step::Function(f, _, argument) => terms[*argument].apply(*f),
            };
            for edit in edits.at(i) {
                t = &t + number(p[edit.parameter]) * &edit.donor;
            }
            terms.push(t);
        }
        terms.pop().expect("a tape has a root")
    }
}
