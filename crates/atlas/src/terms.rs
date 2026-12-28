use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, LazyLock, Mutex};

use eqfind_core::Expr;
use eqfind_leaf::numpy::tanh;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Square,
    Cube,
    Sin,
    Cos,
    Exp,
    Logabs,
    Root,
    Oneplus,
    Radial,
    Tanh,
    Atan,
    Inv,
    Log,
    Sqrt,
    Two,
    Reciproot,
}

pub(crate) const BINARY: [Op; 4] = [Op::Add, Op::Sub, Op::Mul, Op::Div];

const UNARY: [Op; 16] = [
    Op::Square,
    Op::Cube,
    Op::Sin,
    Op::Cos,
    Op::Exp,
    Op::Logabs,
    Op::Root,
    Op::Oneplus,
    Op::Radial,
    Op::Tanh,
    Op::Atan,
    Op::Inv,
    Op::Log,
    Op::Sqrt,
    Op::Two,
    Op::Reciproot,
];

const COMPILER_FUNCTIONS: [Op; 10] = [Op::Square, Op::Cube, Op::Sin, Op::Cos, Op::Exp, Op::Logabs, Op::Root, Op::Oneplus, Op::Radial, Op::Tanh];

impl Op {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Op::Add => "+",
            Op::Sub => "-",
            Op::Mul => "*",
            Op::Div => "/",
            Op::Square => "square",
            Op::Cube => "cube",
            Op::Sin => "sin",
            Op::Cos => "cos",
            Op::Exp => "exp",
            Op::Logabs => "logabs",
            Op::Root => "root",
            Op::Oneplus => "oneplus",
            Op::Radial => "radial",
            Op::Tanh => "tanh",
            Op::Atan => "atan",
            Op::Inv => "inv",
            Op::Log => "log",
            Op::Sqrt => "sqrt",
            Op::Two => "two",
            Op::Reciproot => "reciproot",
        }
    }

    fn parse(name: &str) -> Option<Op> {
        BINARY.iter().chain(&UNARY).copied().find(|op| op.name() == name)
    }

    #[inline]
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) fn is_binary(self) -> bool {
        (self as usize) < 4
    }

    #[inline]
    pub(crate) fn binary(self, a: f64, b: f64) -> f64 {
        match self {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            Op::Div => a / b,
            _ => unreachable!("unary operation applied to two arguments"),
        }
    }

    #[inline]
    pub(crate) fn unary(self, x: f64) -> f64 {
        match self {
            Op::Square => x * x,
            Op::Cube => x * x * x,
            Op::Sin => x.sin(),
            Op::Cos => x.cos(),
            Op::Exp => x.exp(),
            Op::Logabs => x.abs().ln(),
            Op::Root => x.abs().sqrt(),
            Op::Oneplus => 1. + x,
            Op::Radial => 1. + x * x,
            Op::Tanh => tanh(x),
            Op::Atan => x.atan(),
            Op::Inv => 1. / x,
            Op::Log => x.ln(),
            Op::Sqrt => x.sqrt(),
            Op::Two => 2. + x,
            Op::Reciproot => 1. / (1. + x * x).sqrt(),
            _ => unreachable!("binary operation applied to one argument"),
        }
    }

    pub(crate) fn binary_into(self, a: &[f64], b: &[f64], out: &mut [f64]) {
        macro_rules! zip {
            ($f:expr) => {
                for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    *o = $f(x, y);
                }
            };
        }
        match self {
            Op::Add => zip!(|x, y| x + y),
            Op::Sub => zip!(|x, y| x - y),
            Op::Mul => zip!(|x, y| x * y),
            Op::Div => zip!(|x, y| x / y),
            _ => unreachable!("unary operation applied to two arguments"),
        }
    }

    pub(crate) fn unary_into(self, a: &[f64], out: &mut [f64]) {
        macro_rules! map {
            ($f:expr) => {
                for (o, &x) in out.iter_mut().zip(a) {
                    *o = $f(x);
                }
            };
        }
        match self {
            Op::Square => map!(|x: f64| x * x),
            Op::Cube => map!(|x: f64| x * x * x),
            Op::Sin => map!(f64::sin),
            Op::Cos => map!(f64::cos),
            Op::Exp => map!(f64::exp),
            Op::Logabs => map!(|x: f64| x.abs().ln()),
            Op::Root => map!(|x: f64| x.abs().sqrt()),
            Op::Oneplus => map!(|x: f64| 1. + x),
            Op::Radial => map!(|x: f64| 1. + x * x),
            Op::Tanh => map!(tanh),
            Op::Atan => map!(f64::atan),
            Op::Inv => map!(|x: f64| 1. / x),
            Op::Log => map!(f64::ln),
            Op::Sqrt => map!(f64::sqrt),
            Op::Two => map!(|x: f64| 2. + x),
            Op::Reciproot => map!(|x: f64| 1. / (1. + x * x).sqrt()),
            _ => unreachable!("binary operation applied to one argument"),
        }
    }

    fn binary_expr(self, a: &Expr, b: &Expr) -> Expr {
        match self {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            Op::Div => a / b,
            _ => unreachable!("unary operation applied to two arguments"),
        }
    }

    fn unary_expr(self, x: &Expr) -> Expr {
        match self {
            Op::Square => x * x,
            Op::Cube => &(x * x) * x,
            Op::Sin => x.sin(),
            Op::Cos => x.cos(),
            Op::Exp => x.exp(),
            Op::Logabs => x.abs().log(),
            Op::Root => x.abs().sqrt(),
            Op::Oneplus => 1 + x,
            Op::Radial => 1 + &(x * x),
            Op::Tanh => x.tanh(),
            Op::Atan => x.atan(),
            Op::Inv => x.recip(),
            Op::Log => x.log(),
            Op::Sqrt => x.sqrt(),
            Op::Two => 2 + x,
            Op::Reciproot => (1 + &(x * x)).sqrt().recip(),
            _ => unreachable!("binary operation applied to one argument"),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Tree {
    Slot(usize),
    Unary(Op, Arc<Tree>),
    Binary(Op, Arc<Tree>, Arc<Tree>),
}

impl Tree {
    pub(crate) fn unary(op: Op, a: Tree) -> Tree {
        Tree::Unary(op, Arc::new(a))
    }

    pub(crate) fn binary(op: Op, a: Tree, b: Tree) -> Tree {
        Tree::Binary(op, Arc::new(a), Arc::new(b))
    }

    pub(crate) fn op(&self) -> Option<Op> {
        match self {
            Tree::Slot(_) => None,
            Tree::Unary(op, _) | Tree::Binary(op, _, _) => Some(*op),
        }
    }

    pub(crate) fn repr(&self) -> String {
        let mut out = String::new();
        self.write_repr(&mut out);
        out
    }

    fn write_repr(&self, out: &mut String) {
        match self {
            Tree::Slot(i) => {
                let _ = write!(out, "{i}");
            }
            Tree::Unary(op, a) => {
                let _ = write!(out, "('{}', ", op.name());
                a.write_repr(out);
                out.push(')');
            }
            Tree::Binary(op, a, b) => {
                let _ = write!(out, "('{}', ", op.name());
                a.write_repr(out);
                out.push_str(", ");
                b.write_repr(out);
                out.push(')');
            }
        }
    }

    fn slots(&self) -> Vec<usize> {
        fn visit(t: &Tree, out: &mut Vec<usize>) {
            match t {
                Tree::Slot(i) => {
                    if !out.contains(i) {
                        out.push(*i);
                    }
                }
                Tree::Unary(_, a) => visit(a, out),
                Tree::Binary(_, a, b) => {
                    visit(a, out);
                    visit(b, out);
                }
            }
        }
        let mut out = Vec::new();
        visit(self, &mut out);
        out.sort_unstable();
        out
    }

    pub(crate) fn nodes(&self) -> Vec<&Tree> {
        fn visit<'a>(t: &'a Tree, out: &mut Vec<&'a Tree>) {
            match t {
                Tree::Slot(_) => return,
                Tree::Unary(_, a) => visit(a, out),
                Tree::Binary(_, a, b) => {
                    visit(a, out);
                    visit(b, out);
                }
            }
            out.push(t);
        }
        let mut out = Vec::new();
        visit(self, &mut out);
        out
    }

    pub(crate) fn distinct_nodes(&self) -> usize {
        let mut seen: Vec<&Tree> = Vec::new();
        for node in self.nodes() {
            if !seen.contains(&node) {
                seen.push(node);
            }
        }
        seen.len()
    }

    pub(crate) fn replace(&self, args: &[usize]) -> Tree {
        match self {
            Tree::Slot(i) => Tree::Slot(args[*i]),
            Tree::Unary(op, a) => Tree::unary(*op, a.replace(args)),
            Tree::Binary(op, a, b) => Tree::binary(*op, a.replace(args), b.replace(args)),
        }
    }

    pub(crate) fn ordered(&self) -> Tree {
        match self {
            Tree::Slot(_) => self.clone(),
            Tree::Unary(op, a) => Tree::unary(*op, a.ordered()),
            Tree::Binary(op, a, b) => {
                let (a, b) = (a.ordered(), b.ordered());
                if matches!(op, Op::Add | Op::Mul) && b.repr() < a.repr() { Tree::binary(*op, b, a) } else { Tree::binary(*op, a, b) }
            }
        }
    }

    pub(crate) fn canonical(&self) -> Tree {
        let renamed;
        let mut t = self;
        if t.slots() == [1] {
            renamed = t.replace(&[0, 0]);
            t = &renamed;
        }
        if !t.slots().contains(&1) {
            return t.ordered();
        }
        let (direct, swapped) = (t.ordered(), t.replace(&[1, 0]).ordered());
        if swapped.repr() < direct.repr() { swapped } else { direct }
    }

    fn expression(&self, args: &[Expr]) -> Expr {
        match self {
            Tree::Slot(i) => args[*i].clone(),
            Tree::Unary(op, a) => op.unary_expr(&a.expression(args)),
            Tree::Binary(op, a, b) => op.binary_expr(&a.expression(args), &b.expression(args)),
        }
    }

    fn values(&self, args: &[&[f64]]) -> Option<Vec<f64>> {
        let n = args.first().map_or(0, |a| a.len());
        let mut cache: Vec<(&Tree, Vec<f64>)> = Vec::new();
        fn lookup<'a>(cache: &'a [(&Tree, Vec<f64>)], args: &'a [&'a [f64]], t: &Tree) -> &'a [f64] {
            match t {
                Tree::Slot(i) => args[*i],
                _ => &cache.iter().find(|(k, _)| *k == t).expect("children precede parents").1,
            }
        }
        for node in self.nodes() {
            if cache.iter().any(|(k, _)| *k == node) {
                continue;
            }
            let mut out = vec![0.; n];
            match node {
                Tree::Unary(op, a) => op.unary_into(lookup(&cache, args, a), &mut out),
                Tree::Binary(op, a, b) => op.binary_into(lookup(&cache, args, a), lookup(&cache, args, b), &mut out),
                Tree::Slot(_) => unreachable!("slots are not operations"),
            }
            if !out.iter().all(|v| v.is_finite()) {
                return None;
            }
            cache.push((node, out));
        }
        match self {
            Tree::Slot(i) => Some(args[*i].to_vec()),
            _ => cache.pop().map(|(_, v)| v),
        }
    }
}

fn decode(raw: &serde_json::Value, depth: usize) -> Result<Tree, &'static str> {
    if let Some(i) = raw.as_u64()
        && i <= 1
    {
        return Ok(Tree::Slot(i as usize));
    }
    let list = raw.as_array().filter(|l| !l.is_empty() && depth <= 8).ok_or("invalid primitive syntax")?;
    let op = list[0].as_str().and_then(Op::parse).ok_or("unknown primitive or wrong arity")?;
    match (op.is_binary(), list.len()) {
        (true, 3) => Ok(Tree::binary(op, decode(&list[1], depth + 1)?, decode(&list[2], depth + 1)?)),
        (false, 2) => Ok(Tree::unary(op, decode(&list[1], depth + 1)?)),
        _ => Err("unknown primitive or wrong arity"),
    }
}

fn fixed() -> &'static [Tree] {
    static FIXED: LazyLock<Vec<Tree>> = LazyLock::new(|| {
        let mut raw: Vec<Tree> = UNARY.iter().map(|&op| Tree::unary(op, Tree::Slot(0))).collect();
        for op in BINARY {
            raw.push(Tree::binary(op, Tree::Slot(0), Tree::Slot(1)));
            for f in COMPILER_FUNCTIONS {
                if matches!(f, Op::Radial | Op::Oneplus) && !matches!(op, Op::Mul | Op::Div) {
                    continue;
                }
                raw.push(Tree::binary(op, Tree::Slot(0), Tree::unary(f, Tree::Slot(1))));
            }
        }
        let mut out: Vec<Tree> = Vec::new();
        for t in raw {
            let t = t.canonical();
            if !out.contains(&t) {
                out.push(t);
            }
        }
        out
    });
    &FIXED
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Binding {
    pub(crate) tree: Tree,
    pub(crate) operands: Vec<usize>,
    pub(crate) parameters: Option<Vec<(f64, f64)>>,
}

impl Binding {
    fn new(tree: Tree, operands: Vec<usize>) -> Binding {
        Binding { tree, operands, parameters: None }
    }

    pub(crate) fn value(&self, columns: &[&[f64]]) -> Option<Vec<f64>> {
        match &self.parameters {
            None => {
                let args: Vec<&[f64]> = self.operands.iter().map(|&i| columns[i]).collect();
                self.tree.values(&args)
            }
            Some(parameters) => {
                let data: Vec<Vec<f64>> = self.operands.iter().zip(parameters).map(|(&i, &(a, b))| columns[i].iter().map(|x| a * x + b).collect()).collect();
                let args: Vec<&[f64]> = data.iter().map(|c| &c[..]).collect();
                self.tree.values(&args)
            }
        }
    }

    pub(crate) fn expression(&self, names: &[Expr]) -> Expr {
        let args: Vec<Expr> = match &self.parameters {
            None => self.operands.iter().map(|&j| names[j].clone()).collect(),
            Some(parameters) => self.operands.iter().zip(parameters).map(|(&i, &(a, b))| &(&Expr::float(a) * &names[i]) + &Expr::float(b)).collect(),
        };
        self.tree.expression(&args)
    }
}

pub(crate) const DESCRIPTORS: usize = 4 + BINARY.len() + UNARY.len();

struct Group {
    arity: usize,
    axes: Vec<Vec<usize>>,
    tape: Vec<(Op, usize, usize)>,
    outputs: Vec<(usize, Vec<usize>, usize)>,
}

pub(crate) struct Layout {
    pub(crate) bindings: Vec<Binding>,
    pub(crate) features: Vec<f32>,
    groups: Vec<Group>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Vocabulary {
    #[cfg(test)]
    Fixed,
    Macros,
}

fn mined() -> Vec<Tree> {
    let raw: serde_json::Value = serde_json::from_str(include_str!("../atlas_vocabulary.json")).expect("embedded vocabulary is valid JSON");
    let mut out = fixed().to_vec();
    for t in raw["macros"].as_array().expect("embedded vocabulary lists recipes") {
        out.push(decode(t, 0).expect("embedded vocabulary holds valid recipes"));
    }
    out
}

impl Vocabulary {
    pub(crate) fn trees(self) -> &'static [Tree] {
        static MACROS: LazyLock<Vec<Tree>> = LazyLock::new(mined);
        match self {
            #[cfg(test)]
            Vocabulary::Fixed => fixed(),
            Vocabulary::Macros => &MACROS,
        }
    }
}

fn build_layout(d: usize, library: &[Tree]) -> Layout {
    let mut bindings = Vec::new();
    let mut features = Vec::new();
    let mut groups = Vec::new();
    for arity in [1usize, 2] {
        let terms: Vec<&Tree> = library.iter().filter(|t| t.slots().len() == arity).collect();
        if terms.is_empty() {
            continue;
        }
        let axes: Vec<Vec<usize>> = if arity == 1 {
            (0..d).map(|i| vec![i]).collect()
        } else {
            (0..d).flat_map(|i| (0..d).filter(move |&j| j != i).map(move |j| vec![i, j])).collect()
        };
        if axes.is_empty() {
            continue;
        }
        let mut positions: HashMap<&Tree, usize> = HashMap::new();
        let mut tape = Vec::new();
        let position = |positions: &HashMap<&Tree, usize>, t: &Tree| match t {
            Tree::Slot(i) => *i,
            _ => positions[t],
        };
        for tree in &terms {
            for node in tree.nodes() {
                if positions.contains_key(node) {
                    continue;
                }
                let entry = match node {
                    Tree::Unary(op, a) => (*op, position(&positions, a), 0),
                    Tree::Binary(op, a, b) => (*op, position(&positions, a), position(&positions, b)),
                    Tree::Slot(_) => unreachable!("slots are not operations"),
                };
                positions.insert(node, arity + tape.len());
                tape.push(entry);
            }
        }
        let mut outputs = Vec::new();
        for t in &terms {
            let symmetric = arity == 2 && t.replace(&[1, 0]).ordered() == **t;
            let take: Vec<usize> = (0..axes.len()).filter(|&i| !symmetric || axes[i][0] < axes[i][1]).collect();
            if take.is_empty() {
                continue;
            }
            let ops: Vec<Op> = t.nodes().iter().filter_map(|node| node.op()).collect();
            let mut desc = [0f32; DESCRIPTORS];
            desc[0] = arity as f32;
            desc[1] = ops.len() as f32;
            desc[2] = t.distinct_nodes() as f32;
            desc[3] = if fixed().contains(t) { 0. } else { 1. };
            for op in &ops {
                desc[4 + op.index()] += 1.;
            }
            let start = bindings.len();
            for &i in &take {
                bindings.push(Binding::new((*t).clone(), axes[i].clone()));
                features.extend_from_slice(&desc);
            }
            outputs.push((position(&positions, t), take, start));
        }
        groups.push(Group { arity, axes, tape, outputs });
    }
    Layout { bindings, features, groups }
}

pub(crate) fn layout(d: usize, vocabulary: Vocabulary) -> Arc<Layout> {
    type Cache = Mutex<HashMap<(usize, Vocabulary), Arc<Layout>>>;
    static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut cache = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.entry((d, vocabulary)).or_insert_with(|| Arc::new(build_layout(d, vocabulary.trees()))).clone()
}

pub(crate) fn visit(x: &[&[f64]], layout: &Layout, slots: std::ops::Range<usize>, mut emit: impl FnMut(usize, &[f64])) {
    let n = x.first().map_or(0, |c| c.len());
    let mut data: Vec<f64> = Vec::new();
    for group in &layout.groups {
        let arity = group.arity;
        let mut rows: Vec<Vec<Option<usize>>> = vec![vec![None; group.outputs.len()]; group.axes.len()];
        for (k, (_, take, start)) in group.outputs.iter().enumerate() {
            for (offset, &axis) in take.iter().enumerate() {
                rows[axis][k] = Some(start + offset);
            }
        }
        data.resize(group.tape.len() * n, 0.);
        for (axis, operands) in group.axes.iter().enumerate() {
            if !slots.contains(operands.iter().max().expect("nonempty substitution")) {
                continue;
            }
            for (k, &(op, a, b)) in group.tape.iter().enumerate() {
                let (done, rest) = data.split_at_mut(k * n);
                let dst = &mut rest[..n];
                let get = |p: usize| if p < arity { x[operands[p]] } else { &done[(p - arity) * n..(p - arity + 1) * n] };
                if op.is_binary() {
                    op.binary_into(get(a), get(b), dst);
                } else {
                    op.unary_into(get(a), dst);
                }
            }
            for (k, (pos, _, _)) in group.outputs.iter().enumerate() {
                if let Some(row) = rows[axis][k] {
                    let src = if *pos < arity { x[operands[*pos]] } else { &data[(*pos - arity) * n..(*pos - arity + 1) * n] };
                    emit(row, src);
                }
            }
        }
    }
}
