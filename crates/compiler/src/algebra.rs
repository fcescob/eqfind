use eqfind_core::linalg::{all_finite, max_abs, ptp};
use eqfind_core::{Expr, Mat};
use eqfind_leaf::numpy::tanh;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Function {
    Id,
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
}

pub(crate) const FUNCTIONS: [Function; 11] = [
    Function::Id,
    Function::Square,
    Function::Cube,
    Function::Sin,
    Function::Cos,
    Function::Exp,
    Function::Logabs,
    Function::Root,
    Function::Oneplus,
    Function::Radial,
    Function::Tanh,
];

impl Function {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Function::Id => "id",
            Function::Square => "square",
            Function::Cube => "cube",
            Function::Sin => "sin",
            Function::Cos => "cos",
            Function::Exp => "exp",
            Function::Logabs => "logabs",
            Function::Root => "root",
            Function::Oneplus => "oneplus",
            Function::Radial => "radial",
            Function::Tanh => "tanh",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}

impl Binary {
    pub(crate) const ALL: [Binary; 4] = [Binary::Add, Binary::Sub, Binary::Mul, Binary::Div];

    pub(crate) fn symbol(self) -> char {
        match self {
            Binary::Add => '+',
            Binary::Sub => '-',
            Binary::Mul => '*',
            Binary::Div => '/',
        }
    }
}

pub(crate) const K: usize = 40;

pub(crate) const OPS: [(Binary, Function); K] = {
    let additive =
        [Function::Id, Function::Square, Function::Cube, Function::Sin, Function::Cos, Function::Exp, Function::Logabs, Function::Root, Function::Tanh];
    let mut ops = [(Binary::Add, Function::Id); K];
    let mut at = 0;
    let mut pass = 0;
    while pass < 4 {
        let op = Binary::ALL[pass];
        let mut f = 0;
        if pass < 2 {
            while f < additive.len() {
                ops[at] = (op, additive[f]);
                at += 1;
                f += 1;
            }
        } else {
            while f < FUNCTIONS.len() {
                ops[at] = (op, FUNCTIONS[f]);
                at += 1;
                f += 1;
            }
        }
        pass += 1;
    }
    ops
};

#[inline]
pub(crate) fn unary(f: Function, x: f64) -> f64 {
    match f {
        Function::Id => x,
        Function::Square => x * x,
        Function::Cube => x * x * x,
        Function::Sin => x.sin(),
        Function::Cos => x.cos(),
        Function::Exp => x.exp(),
        Function::Logabs => x.abs().ln(),
        Function::Root => x.abs().sqrt(),
        Function::Oneplus => 1. + x,
        Function::Radial => 1. + x * x,
        Function::Tanh => tanh(x),
    }
}

pub(crate) fn unary_expr(f: Function, x: &Expr) -> Expr {
    match f {
        Function::Id => x.clone(),
        Function::Square => x * x,
        Function::Cube => x * x * x,
        Function::Sin => x.sin(),
        Function::Cos => x.cos(),
        Function::Exp => x.exp(),
        Function::Logabs => x.abs().log(),
        Function::Root => x.abs().sqrt(),
        Function::Oneplus => 1 + x,
        Function::Radial => 1 + x * x,
        Function::Tanh => x.tanh(),
    }
}

#[inline]
pub(crate) fn combine(op: Binary, a: f64, b: f64) -> f64 {
    match op {
        Binary::Add => a + b,
        Binary::Sub => a - b,
        Binary::Mul => a * b,
        Binary::Div => a / b,
    }
}

fn combine_expr(op: Binary, a: &Expr, b: &Expr) -> Expr {
    match op {
        Binary::Add => a + b,
        Binary::Sub => a - b,
        Binary::Mul => a * b,
        Binary::Div => a / b,
    }
}

#[inline]
fn apply(k: usize, a: f64, b: f64) -> f64 {
    let (op, f) = OPS[k];
    combine(op, a, unary(f, b))
}

pub(crate) fn apply_expr(k: usize, a: &Expr, b: &Expr) -> Expr {
    let (op, f) = OPS[k];
    combine_expr(op, a, &unary_expr(f, b))
}

pub(crate) fn pairs(d: usize) -> Vec<(isize, usize)> {
    (-1..d as isize).flat_map(|i| (0..d).filter(move |&j| i != j as isize).map(move |j| (i, j))).collect()
}

pub(crate) struct Arguments {
    pub(crate) terms: [Vec<f64>; 11],
    pub(crate) deriv: [Vec<f64>; 11],
}

impl Arguments {
    pub(crate) fn new(v: &[f64]) -> Arguments {
        let map = |f: &dyn Fn(f64) -> f64| -> Vec<f64> { v.iter().map(|&x| f(x)).collect() };
        let terms = FUNCTIONS.map(|f| map(&|x| unary(f, x)));
        let ones = || vec![1.; v.len()];
        let sign = |x: f64| {
            if x > 0. {
                1.
            } else if x < 0. {
                -1.
            } else {
                x
            }
        };
        let deriv = [
            ones(),
            map(&|x| 2. * x),
            map(&|x| 3. * x * x),
            terms[4].clone(),
            terms[3].iter().map(|s| -s).collect(),
            terms[5].clone(),
            map(&|x| 1. / x),
            v.iter().zip(&terms[7]).map(|(&x, root)| 0.5 * sign(x) / root).collect(),
            ones(),
            map(&|x| 2. * x),
            terms[10].iter().map(|t| 1. - t * t).collect(),
        ];
        Arguments { terms, deriv }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Move {
    pub(crate) i: isize,
    pub(crate) j: usize,
    pub(crate) k: usize,
}

impl Move {
    pub(crate) fn operation(&self) -> (Binary, Function) {
        OPS[self.k]
    }

    pub(crate) fn transform(&self, x: &Mat, y: &[f64]) -> Option<(Mat, Option<Vec<f64>>)> {
        let (n, d) = x.shape();
        let (op, f) = self.operation();
        let demand = self.i < 0;
        let w: Vec<f64> = (0..n)
            .map(|r| {
                let u = if demand { y[r] } else { x[(r, self.i as usize)] };
                apply(self.k, u, x[(r, self.j)])
            })
            .collect();
        if !all_finite(&w) || ptp(&w) == 0. || max_abs(&w) > 1e48 || (demand && op == Binary::Mul && (0..n).any(|r| unary(f, x[(r, self.j)]) == 0.)) {
            return None;
        }
        let keep: Vec<usize> = (0..d).filter(|&c| c != self.j).collect();
        let mut z = x.select_cols(&keep);
        if demand {
            return Some((z, Some(w)));
        }
        let i = self.i as usize;
        z.set_col(i - usize::from(self.j < i), &w);
        Some((z, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocabulary_order_is_canonical() {
        assert_eq!(OPS[0], (Binary::Add, Function::Id));
        assert_eq!(OPS[8], (Binary::Add, Function::Tanh));
        assert_eq!(OPS[9], (Binary::Sub, Function::Id));
        assert_eq!(OPS[18], (Binary::Mul, Function::Id));
        assert_eq!(OPS[26], (Binary::Mul, Function::Oneplus));
        assert_eq!(OPS[29], (Binary::Div, Function::Id));
        assert_eq!(OPS[39], (Binary::Div, Function::Tanh));
        assert_eq!(pairs(2), vec![(-1, 0), (-1, 1), (0, 1), (1, 0)]);
    }
}
