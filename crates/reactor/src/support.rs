use eqfind_evolve::{Op, PARAMS, Tree};

const BLOCK: usize = 8;

#[inline]
pub(crate) fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[inline]
pub(crate) fn std_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
pub(crate) fn sum(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |total, &value| total + value)
}

#[inline]
pub(crate) fn min_value(v: &[f64]) -> f64 {
    let mut low = v[0];
    for &value in &v[1..] {
        if value < low {
            low = value;
        }
    }
    low
}

#[inline]
pub(crate) fn head(rows: usize) -> usize {
    rows - rows % BLOCK
}

#[inline]
pub(crate) fn dot_blocked(a: &[f64], b: &[f64]) -> f64 {
    let rows = a.len().min(b.len());
    let (a, b) = (&a[..rows], &b[..rows]);
    let split = head(rows);
    let mut total = 0.0;
    for (&a, &b) in a[..split].iter().zip(&b[..split]) {
        total += a * b;
    }
    for (&a, &b) in a[split..].iter().zip(&b[split..]) {
        total = a.mul_add(b, total);
    }
    total
}

#[inline]
pub(crate) fn dot_fused(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |total, (&a, &b)| a.mul_add(b, total))
}

#[inline]
pub(crate) fn squares_blocked(rows: usize, mut f: impl FnMut(usize) -> f64) -> f64 {
    let split = head(rows);
    let mut total = 0.0;
    for i in 0..split {
        let value = f(i);
        total += value * value;
    }
    for i in split..rows {
        let value = f(i);
        total = value.mul_add(value, total);
    }
    total
}

#[inline]
pub(crate) fn cost(t: &Tree) -> usize {
    t.len() + t.params()
}

#[inline]
pub(crate) fn valid(t: &Tree) -> bool {
    !t.is_empty() && t.params() <= PARAMS
}

#[inline]
pub(crate) fn lhs(t: &Tree, j: usize) -> usize {
    j - 1 - t.genes()[j - 1].span as usize
}

pub(crate) fn trim(t: Tree) -> Tree {
    let genes = t.genes();
    let mut n = genes.len();
    while n > 0 && matches!(genes[n - 1].op, Op::Gain | Op::Shift) {
        n -= 1;
    }
    if n == genes.len() {
        return t;
    }
    let mut out = Tree::new();
    for gene in &genes[..n] {
        out.push(gene.op, gene.k).expect("the start of a well-formed program is well formed");
    }
    out
}

pub(crate) fn map_constants(t: &Tree, mut f: impl FnMut(f64) -> f64) -> Tree {
    let mut out = Tree::new();
    for gene in t.genes() {
        let k = if gene.op.is_parameter() { f(gene.k) } else { gene.k };
        out.push(gene.op, k).expect("a program stays well formed when only its constants change");
    }
    out
}
