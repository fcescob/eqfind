use std::sync::LazyLock;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::{Expr, Mat};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Square,
    Recip,
    Sqrt,
    Abs,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Tanh,
    Atan,
    Asin,
    Cbrt,
}

impl Op {
    fn binary(self) -> bool {
        matches!(self, Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow)
    }

    #[inline]
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            Op::Div => a / b,
            Op::Pow => a.powf(b),
            Op::Square => a * a,
            Op::Recip => 1. / a,
            Op::Sqrt => a.sqrt(),
            Op::Abs => a.abs(),
            Op::Exp => a.exp(),
            Op::Log => a.ln(),
            Op::Sin => a.sin(),
            Op::Cos => a.cos(),
            Op::Tan => a.tan(),
            Op::Tanh => crate::numpy::tanh(a),
            Op::Atan => a.atan(),
            Op::Asin => a.asin(),
            Op::Cbrt => a.cbrt(),
        }
    }

    fn column(self, a: &[f64], b: &[f64], out: &mut [f64]) {
        if self.binary() {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *o = self.apply(x, y);
            }
        } else {
            for (o, &x) in out.iter_mut().zip(a) {
                *o = self.apply(x, 0.);
            }
        }
    }

    fn symbolic(self, a: &Expr, b: Option<&Expr>) -> Expr {
        match (self, b) {
            (Op::Add, Some(b)) => a + b,
            (Op::Sub, Some(b)) => a - b,
            (Op::Mul, Some(b)) => a * b,
            (Op::Div, Some(b)) => a / b,
            (Op::Pow, Some(b)) => a.pow(b),
            (Op::Square, _) => a.powi(2),
            (Op::Recip, _) => a.recip(),
            (Op::Sqrt, _) => a.sqrt(),
            (Op::Abs, _) => a.abs(),
            (Op::Exp, _) => a.exp(),
            (Op::Log, _) => a.log(),
            (Op::Sin, _) => a.sin(),
            (Op::Cos, _) => a.cos(),
            (Op::Tan, _) => a.tan(),
            (Op::Tanh, _) => a.tanh(),
            (Op::Atan, _) => a.atan(),
            (Op::Asin, _) => a.asin(),
            (Op::Cbrt, _) => real_cbrt(a),
            _ => unreachable!("binary operation without a second operand"),
        }
    }
}

pub(crate) fn real_cbrt(a: &Expr) -> Expr {
    a.sign() * a.abs().powr(1, 3)
}

#[derive(Clone, Copy)]
struct Node {
    op: Op,
    a: u32,
    b: u32,
}

pub(crate) struct Library {
    pub d: usize,
    nodes: Vec<Node>,
    pub quadratic: Vec<usize>,
    pub linear: Vec<usize>,
    pub core: usize,
}

impl Library {
    fn emit(&mut self, op: Op, a: &[usize], b: &[usize]) -> Vec<usize> {
        let lo = self.nodes.len();
        for (k, &left) in a.iter().enumerate() {
            let right = if op.binary() { b[k] } else { left };
            self.nodes.push(Node { op, a: left as u32, b: right as u32 });
        }
        (lo..self.nodes.len()).collect()
    }

    fn new(d: usize) -> Library {
        let placeholder = Node { op: Op::Add, a: 0, b: 0 };
        let mut lib = Library { d, nodes: vec![placeholder; d + 1], quadratic: Vec::new(), linear: Vec::new(), core: 0 };
        let cat = |parts: &[&[usize]]| parts.concat();
        let x: Vec<usize> = (1..=d).collect();
        let (i, j): (Vec<usize>, Vec<usize>) = (0..d).flat_map(|i| (i + 1..d).map(move |j| (i, j))).unzip();
        let a: Vec<usize> = i.iter().map(|&k| x[k]).collect();
        let b: Vec<usize> = j.iter().map(|&k| x[k]).collect();
        let sq = lib.emit(Op::Square, &x, &[]);
        let prod = lib.emit(Op::Mul, &a, &b);
        lib.quadratic = cat(&[&[0], &x, &sq, &prod]);
        let mut pair = vec![vec![usize::MAX; d]; d];
        for (k, (&u, &v)) in i.iter().zip(&j).enumerate() {
            pair[u][v] = prod[k];
        }
        for k in 0..d {
            pair[k][k] = sq[k];
        }
        let triples = combinations_with_replacement(d, 3);
        let cubic = lib.emit(Op::Mul, &triples.iter().map(|t| x[t[0]]).collect::<Vec<_>>(), &triples.iter().map(|t| pair[t[1]][t[2]]).collect::<Vec<_>>());
        let quads = combinations_with_replacement(d, 4);
        lib.emit(Op::Mul, &quads.iter().map(|t| pair[t[0]][t[1]]).collect::<Vec<_>>(), &quads.iter().map(|t| pair[t[2]][t[3]]).collect::<Vec<_>>());
        let sums = lib.emit(Op::Add, &a, &b);
        let diffs = lib.emit(Op::Sub, &a, &b);
        let (ab, ba) = (cat(&[&a, &b]), cat(&[&b, &a]));
        let ratios = lib.emit(Op::Div, &ab, &ba);
        lib.emit(Op::Pow, &ab, &ba);
        let sq_i: Vec<usize> = i.iter().map(|&k| sq[k]).collect();
        let sq_j: Vec<usize> = j.iter().map(|&k| sq[k]).collect();
        let radial = lib.emit(Op::Add, &sq_i, &sq_j);
        let signed = lib.emit(Op::Sub, &sq_i, &sq_j);
        let base = cat(&[&x, &sq, &prod, &sums, &diffs, &ratios]);
        let maps: Vec<Vec<usize>> =
            [Op::Sin, Op::Cos, Op::Exp, Op::Log, Op::Sqrt, Op::Tanh, Op::Atan, Op::Tan].into_iter().map(|op| lib.emit(op, &base, &[])).collect();
        let abs_x = lib.emit(Op::Abs, &x, &[]);
        lib.emit(Op::Log, &abs_x, &[]);
        lib.emit(Op::Sqrt, &abs_x, &[]);
        lib.emit(Op::Asin, &x, &[]);
        lib.emit(Op::Cbrt, &x, &[]);
        let shapes = cat(&[&x, &sq, &prod, &sums, &diffs]);
        let one = vec![0; shapes.len()];
        let plus = lib.emit(Op::Add, &one, &shapes);
        let minus = lib.emit(Op::Sub, &one, &shapes);
        let shifted = cat(&[&plus, &minus, &radial, &signed]);
        let roots = lib.emit(Op::Sqrt, &shifted, &[]);
        lib.emit(Op::Log, &shifted, &[]);
        let inv = lib.emit(Op::Recip, &cat(&[&x, &sq, &sums, &diffs, &shifted, &roots]), &[]);
        let single_maps: Vec<usize> = maps[..6].iter().flat_map(|ids| ids[..d].iter().copied()).collect();
        lib.linear = cat(&[&lib.quadratic, &cubic, &inv[..d], &single_maps]);
        lib.core = lib.nodes.len();

        let factors = cat(&[&maps[..6].concat(), &inv[d..], &roots[..2 * d]]);
        let left: Vec<usize> = x.iter().flat_map(|&v| std::iter::repeat_n(v, factors.len())).collect();
        let right: Vec<usize> = (0..d).flat_map(|_| factors.iter().copied()).collect();
        lib.emit(Op::Mul, &left, &right);
        let singles: Vec<usize> = maps[..5].iter().flat_map(|ids| ids[..d].iter().copied()).collect();
        let (p, q): (Vec<usize>, Vec<usize>) =
            (0..singles.len()).flat_map(|p| (p + 1..singles.len()).map(move |q| (p, q))).map(|(p, q)| (singles[p], singles[q])).unzip();
        lib.emit(Op::Mul, &p, &q);
        let tops = cat(&[&sq, &prod, &sums, &diffs]);
        let left: Vec<usize> = tops.iter().flat_map(|&v| std::iter::repeat_n(v, d)).collect();
        let right: Vec<usize> = (0..tops.len()).flat_map(|_| x.iter().copied()).collect();
        lib.emit(Op::Div, &left, &right);
        lib
    }

    pub fn get(d: usize) -> &'static Library {
        static CACHE: [LazyLock<Library>; 4] =
            [LazyLock::new(|| Library::new(1)), LazyLock::new(|| Library::new(2)), LazyLock::new(|| Library::new(3)), LazyLock::new(|| Library::new(4))];
        &CACHE[d - 1]
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn evaluate(&self, x: &Mat, rows: &[usize]) -> Mat {
        let n = rows.len();
        let mut values = Mat::zeros(self.nodes.len(), n);
        let data = values.as_mut_slice();
        data[..n].fill(1.);
        for k in 0..self.d {
            for (o, &r) in data[(k + 1) * n..(k + 2) * n].iter_mut().zip(rows) {
                *o = x[(r, k)];
            }
        }
        for (k, node) in self.nodes.iter().enumerate().skip(self.d + 1) {
            let (done, rest) = data.split_at_mut(k * n);
            let (a, b) = (node.a as usize, node.b as usize);
            node.op.column(&done[a * n..(a + 1) * n], &done[b * n..(b + 1) * n], &mut rest[..n]);
        }
        values
    }

    pub fn symbolic(&self, ids: &[usize]) -> Vec<Expr> {
        let mut memo: Vec<Option<Expr>> = vec![None; self.nodes.len()];
        memo[0] = Some(Expr::one());
        for k in 0..self.d {
            memo[k + 1] = Some(Expr::sym(k));
        }
        ids.iter().map(|&k| self.expression(k, &mut memo)).collect()
    }

    fn expression(&self, k: usize, memo: &mut Vec<Option<Expr>>) -> Expr {
        if let Some(e) = &memo[k] {
            return e.clone();
        }
        let node = self.nodes[k];
        let a = self.expression(node.a as usize, memo);
        let b = node.op.binary().then(|| self.expression(node.b as usize, memo));
        let e = node.op.symbolic(&a, b.as_ref());
        memo[k] = Some(e.clone());
        e
    }
}

pub(crate) struct Table<'a> {
    lib: &'a Library,
    rows: usize,
    cols: Vec<Option<Box<[f64]>>>,
}

impl<'a> Table<'a> {
    pub fn new(lib: &'a Library, x: &Mat) -> Table<'a> {
        let rows = x.rows();
        let mut cols: Vec<Option<Box<[f64]>>> = vec![None; lib.len()];
        cols[0] = Some(vec![1.; rows].into());
        for k in 0..lib.d {
            cols[k + 1] = Some(x.col_iter(k).collect());
        }
        Table { lib, rows, cols }
    }

    pub fn ensure(&mut self, k: usize) {
        if self.cols[k].is_some() {
            return;
        }
        let node = self.lib.nodes[k];
        let (a, b) = (node.a as usize, node.b as usize);
        self.ensure(a);
        self.ensure(b);
        let mut out = vec![0.; self.rows].into_boxed_slice();
        node.op.column(self.cols[a].as_deref().unwrap(), self.cols[b].as_deref().unwrap(), &mut out);
        self.cols[k] = Some(out);
    }

    pub fn col(&self, k: usize) -> &[f64] {
        self.cols[k].as_deref().expect("atom resolved before use")
    }
}
