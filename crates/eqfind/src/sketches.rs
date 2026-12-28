//! Keep short numerical traces and a recipe, not an expression per atom.
//! Materialize the tree only after an algebraic or circular join succeeds.
pub(super) mod conservation;
pub(super) mod curvature;
pub(super) mod curves;
pub(super) mod field;
pub(super) mod harmonics;
pub(super) mod hinges;
pub(super) mod loewner;
pub(super) mod phase_rank;
pub(super) mod plane_wave;
pub(super) mod projective;
pub(super) mod rays;
pub(super) mod torus;
pub(super) mod tracker;
pub(super) mod witnesses;

use eqfind_core::{Expr, Mat};
use std::array::from_fn;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    One,
    Var,
    Inv,
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Root,
    Square,
    Cube,
    Mul,
    Div,
    Sum,
    Diff,
}
use Op::*;
impl Op {
    #[inline]
    fn evaluate(self, a: f64, b: f64) -> f64 {
        match self {
            Inv => a.recip(),
            Sin => a.sin(),
            Cos => a.cos(),
            Tan => a.tan(),
            Exp => a.exp(),
            Root => a.abs().sqrt(),
            Log => a.abs().ln(),
            Square => a * a,
            Cube => a * a * a,
            Mul => a * b,
            Div => a / b,
            Sum => a + b,
            Diff => a - b,
            One | Var => unreachable!(),
        }
    }
}
#[derive(Clone, Copy)]
struct Node(Op, usize, usize);
struct Dictionary<const R: usize> {
    nodes: Vec<Node>,
    v: Vec<[f64; R]>,
}
impl<const R: usize> Dictionary<R> {
    fn new(x: &Mat) -> Self {
        let mut bank = Self { nodes: vec![Node(One, 0, 0)], v: vec![[1.; R]] };
        for i in 0..x.cols() {
            bank.nodes.push(Node(Var, i, 0));
            bank.v.push(from_fn(|r| x[(r, i)]));
        }
        bank
    }
    fn len(&self) -> usize {
        self.v.len()
    }
    fn op(&self, i: usize) -> Op {
        self.nodes[i].0
    }
    fn append(&mut self, op: Op, i: usize, j: usize) -> Option<usize> {
        let a = &self.v[i];
        let b = &self.v[j];
        let v = from_fn(|r| op.evaluate(a[r], b[r]));
        if !(1e-120..1e120).contains(&eqfind_core::linalg::dot(&v, &v)) {
            return None;
        }
        let id = self.len();
        self.nodes.push(Node(op, i, j));
        self.v.push(v);
        Some(id)
    }
    fn unary(&mut self, i: usize, op: Op) -> Option<usize> {
        self.append(op, i, 0)
    }
    fn product(&mut self, i: usize, j: usize) -> Option<usize> {
        self.append(Mul, i, j)
    }
    fn expr(&self, k: usize) -> Expr {
        let Node(op, i, j) = self.nodes[k];
        match op {
            One => Expr::one(),
            Var => Expr::sym(i),
            Inv => self.expr(i).recip(),
            Sin => self.expr(i).sin(),
            Cos => self.expr(i).cos(),
            Tan => self.expr(i).tan(),
            Exp => self.expr(i).exp(),
            Root => self.expr(i).abs().sqrt(),
            Log => self.expr(i).abs().log(),
            Square => self.expr(i).powi(2),
            Cube => self.expr(i).powi(3),
            Mul => self.expr(i) * self.expr(j),
            Div => self.expr(i) / self.expr(j),
            Sum => self.expr(i) + self.expr(j),
            Diff => self.expr(i) - self.expr(j),
        }
    }
}

// A word is an expression up to a chosen operation count, not a
// preselected topology. Each level visits every split of the cost
// between its children. The stencil is only a filter: a collision can
// discard a proposal but can never certify a law.
struct Words<const N: usize> {
    book: Dictionary<N>,
    ends: Vec<usize>,
    seen: rustc_hash::FxHashSet<u64>,
}
impl<const N: usize> Words<N> {
    fn new(x: &Mat) -> Self {
        let book = Dictionary::new(x);
        let ends = vec![0, book.len()];
        let seen = book.v.iter().map(Self::key).collect();
        Self { book, ends, seen }
    }
    fn key(a: &[f64; N]) -> u64 {
        let mut h = 0u64;
        // Round away the least significant bits of each witness. Spread
        // the witnesses so repeated initial coordinates do not dominate.
        for i in [0, N / 4, N / 2, 3 * N / 4] {
            let cell = a[i].to_bits().wrapping_add(1 << 14) >> 15;
            h = (h ^ cell).wrapping_mul(0x9e3779b97f4a7c15);
        }
        h
    }
    fn add(&mut self, op: Op, i: usize, j: usize) {
        let b = &mut self.book;
        if let Some(h) = b.append(op, i, j)
            && !self.seen.insert(Self::key(&b.v[h]))
        {
            b.nodes.pop();
            b.v.pop();
        }
    }
    fn grow(&mut self) {
        let c = self.ends.len() - 1;
        for i in self.ends[c - 1].max(1)..self.ends[c] {
            for op in [Square, Cube, Inv, Root, Exp, Log, Sin, Cos, Tan] {
                self.add(op, i, 0)
            }
        }
        for cost in 0..=(c - 1) / 2 {
            let r = c - cost - 1;
            for i in self.ends[r].max(1)..self.ends[r + 1] {
                for j in self.ends[cost]..self.ends[cost + 1] {
                    if cost == r && j >= i {
                        break;
                    }
                    self.add(Sum, i, j);
                    self.add(Diff, i, j);
                    self.add(Diff, j, i);
                    if j > 0 {
                        self.add(Mul, i, j);
                        self.add(Div, i, j);
                        self.add(Div, j, i);
                    }
                }
            }
        }
        self.ends.push(self.book.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;
    fn transfer(seed: u64, d: usize, low: f64, high: f64, fun: fn(&[f64]) -> f64, fit: fn(&Mat, &[f64]) -> Option<Expr>) {
        let mut rng = Generator::new(seed);
        let mut draw = |n, limit| {
            let x = Mat::from_vec(n, d, rng.uniform_vec(low, limit, d * n));
            let y = x.row_iter().map(fun).collect::<Vec<_>>();
            (x, y)
        };
        let (x, y) = draw(409, high);
        let (m, t) = draw(196, high + 0.1 * (high - low));
        let law = fit(&x, &y).unwrap();
        assert!(fvu(&values(&law, &m), &t).unwrap() < 1e-17);
    }
    #[test]
    fn both_sides_of_a_pole_can_share_a_nonlinear_coordinate() {
        transfer(
            2253419,
            4,
            0.28,
            3.8,
            |v| {
                let u = v[2].cos();
                let w = v[0] * v[3];
                (0.63 - 0.913 * u + 0.117 * w + 0.231 * u * w) / (0.714 + u - 0.278 * w + 0.127 * u * w)
            },
            hinges::propose,
        );
    }
    #[test]
    fn free_curve_intersection_separates_terms_on_opposite_sides() {
        transfer(
            96751,
            3,
            -2.37,
            2.37,
            |v| (0.4 + 0.18 * v[2] + 2.7 * (1.71 * v[0]).sin()) / (2.1 - 0.16 * v[0] + 0.87 * (1.36 * v[1]).tanh()),
            curves::propose,
        );
    }
    #[test]
    fn two_nonlinear_operands_transfer_across_poles() {
        transfer(
            5915110,
            4,
            0.31,
            3.8,
            |v| v[2] + 1.814 * v[0] * v[3] - 0.912 / (v[0] + v[1] * v[3]) + 0.771 * (v[0] / (v[1] - v[3] * v[3])).powi(3),
            rays::propose,
        );
    }
    #[test]
    fn nonlinear_ratio_survives_unknown_rate_and_gain() {
        transfer(
            619014,
            4,
            0.3,
            4.7,
            |v| (1.47 * v[0] - 0.638 * v[2]).exp() / (1.31 + 0.087 * v[3] + 0.125 * v[1] + 0.29 * (v[2] * v[1] / v[3]).sin()),
            field::propose,
        );
    }
    #[test]
    fn learn_a_rational_phase_across_many_turns() {
        transfer(
            512758,
            3,
            2.4,
            3.54,
            |t| 1.415 + 0.98 * (7.7 * t[0] * t[0] * t[1] / (t[2] + t[1].sqrt()) - 3.72 * t[1] * t[2] + 4.31 * t[1].ln() - 0.8).cos(),
            curvature::propose,
        );
    }
    #[test]
    fn the_oscillation_is_not_the_affine_background() {
        transfer(
            446597,
            4,
            -4.14,
            4.14,
            |v| 1.274 + 2.88 * v[1] - 0.79 * v[2] + 1.83 * (v[0] * v[2] - 0.782 * v[3] + 0.3 * (v[2] / v[0]).sin() + 1.4).cos(),
            tracker::propose,
        );
    }
}
