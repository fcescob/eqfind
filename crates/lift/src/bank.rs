use std::sync::{Arc, Mutex, PoisonError};

use eqfind_core::iter::{combinations, product};
use eqfind_core::{Expr, Mat};

const WIDTH: usize = 40;

const INTERACTIONS: usize = 17;

#[inline]
fn unary(x: f64) -> [f64; WIDTH] {
    let magnitude = x.abs();
    let root = magnitude.sqrt();
    let cube = x.cbrt();
    let (sine, cosine, log) = (x.sin(), x.cos(), magnitude.ln());
    let square = x * x;
    let decay = (-x).exp();
    [
        x,
        square,
        1. / x,
        root,
        log,
        x.exp(),
        sine,
        cosine,
        decay,
        1. / root,
        x * root,
        cube,
        cube * cube,
        1. / square,
        x.powf(3.),
        x.powf(4.),
        1. / cube,
        1. / (x * root),
        square * root,
        root.sqrt(),
        magnitude,
        (-square).exp(),
        square.exp(),
        (1. + x).ln(),
        (1. + square).ln(),
        (1. + x).sqrt(),
        (1. + square).sqrt(),
        1. / (1. + x),
        1. / (1. + square),
        (2. * x).sin(),
        (2. * x).cos(),
        square.sin(),
        square.cos(),
        x.tanh(),
        sine.abs().ln(),
        cosine.abs().ln(),
        log.abs().ln(),
        log.sin(),
        log.cos(),
        1. / (1. + decay),
    ]
}

#[inline]
fn mixed(x: f64, y: f64) -> [f64; INTERACTIONS] {
    let (p, s) = (x * y, x + y);
    [
        p.sin(),
        p.cos(),
        p.exp(),
        (-p).exp(),
        (1. + p).ln(),
        (1. + p).sqrt(),
        1. / (1. + p),
        s.ln(),
        s.sqrt(),
        1. / s,
        (x * x + y * y).sqrt(),
        s.sin(),
        s.cos(),
        (x - y).sin(),
        (x - y).cos(),
        (x / y).exp(),
        (y / x).exp(),
    ]
}

fn symbolic_function(f: usize, x: &Expr, positive: bool) -> Expr {
    let magnitude = || if positive { x.clone() } else { x.abs() };
    let root = || magnitude().sqrt();
    let cube = || if positive { x.cbrt() } else { x.sign() * magnitude().cbrt() };
    let log = || magnitude().log();
    let square = || x * x;
    match f {
        0 => x.clone(),
        1 => square(),
        2 => x.recip(),
        3 => root(),
        4 => log(),
        5 => x.exp(),
        6 => x.sin(),
        7 => x.cos(),
        8 => (-x).exp(),
        9 => root().recip(),
        10 => x * root(),
        11 => cube(),
        12 => cube() * cube(),
        13 => square().recip(),
        14 => x.powi(3),
        15 => x.powi(4),
        16 => cube().recip(),
        17 => (x * root()).recip(),
        18 => square() * root(),
        19 => magnitude().powr(1, 4),
        20 => magnitude(),
        21 => (-square()).exp(),
        22 => square().exp(),
        23 => (1 + x).log(),
        24 => (1 + square()).log(),
        25 => (1 + x).sqrt(),
        26 => (1 + square()).sqrt(),
        27 => (1 + x).recip(),
        28 => (1 + square()).recip(),
        29 => (2 * x).sin(),
        30 => (2 * x).cos(),
        31 => square().sin(),
        32 => square().cos(),
        33 => x.tanh(),
        34 => x.sin().abs().log(),
        35 => x.cos().abs().log(),
        36 => log().abs().log(),
        37 => log().sin(),
        38 => log().cos(),
        39 => (1 + (-x).exp()).recip(),
        _ => panic!("unary function {f} outside the bank of {WIDTH}"),
    }
}

fn symbolic_interaction(op: usize, x: &Expr, y: &Expr) -> Expr {
    let p = || x * y;
    let s = || x + y;
    match op {
        0 => p().sin(),
        1 => p().cos(),
        2 => p().exp(),
        3 => (-p()).exp(),
        4 => (1 + p()).log(),
        5 => (1 + p()).sqrt(),
        6 => (1 + p()).recip(),
        7 => s().log(),
        8 => s().sqrt(),
        9 => s().recip(),
        10 => (x * x + y * y).sqrt(),
        11 => s().sin(),
        12 => s().cos(),
        13 => (x - y).sin(),
        14 => (x - y).cos(),
        15 => (x / y).exp(),
        16 => (y / x).exp(),
        _ => panic!("interaction {op} outside the bank of {INTERACTIONS}"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Term {
    factors: [usize; 3],
    len: usize,
}

impl Term {
    fn as_slice(&self) -> &[usize] {
        &self.factors[..self.len]
    }
}

#[derive(Clone, Debug)]
pub struct Layout {
    unary: usize,
    pairs: Vec<[usize; 2]>,
    triples: Vec<[usize; 3]>,
}

impl Layout {
    fn new(d: usize, width: usize) -> Layout {
        let core = if d <= 4 { 15 } else { 9 };
        let functions: Vec<usize> = (0..core).collect();
        let mut pairs = Vec::new();
        for axes in combinations(d, 2) {
            for f in product(&functions, 2) {
                pairs.push([f[0] * d + axes[0], f[1] * d + axes[1]]);
            }
        }
        for i in 0..d {
            for j in 0..d {
                for b in (if i != j { core } else { 3 })..width {
                    pairs.push([i, b * d + j]);
                }
            }
        }
        let mut triples = Vec::new();
        for axes in combinations(d, 3) {
            let (i, j, k) = (axes[0], axes[1], axes[2]);
            triples.push([i, j, k]);
            if d <= 5 {
                for (a, b, c) in [(i, j, k), (j, k, i), (k, i, j)] {
                    triples.extend((1..core).map(|f| [a, b, f * d + c]));
                }
            }
        }
        Layout { unary: width * d, pairs, triples }
    }

    fn shared(d: usize, width: usize) -> Arc<Layout> {
        static KEPT: Mutex<Vec<(usize, usize, Arc<Layout>)>> = Mutex::new(Vec::new());
        let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = kept.iter().find(|entry| (entry.0, entry.1) == (d, width)) {
            return entry.2.clone();
        }
        let layout = Arc::new(Layout::new(d, width));
        if kept.len() < 32 {
            kept.push((d, width, layout.clone()));
        }
        layout
    }

    fn unary(&self) -> usize {
        self.unary
    }

    pub fn len(&self) -> usize {
        self.unary + self.pairs.len() + self.triples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn term(&self, index: usize) -> Term {
        if index < self.unary {
            return Term { factors: [index, 0, 0], len: 1 };
        }
        match self.pairs.get(index - self.unary) {
            Some(&[a, b]) => Term { factors: [a, b, 0], len: 2 },
            None => Term { factors: self.triples[index - self.unary - self.pairs.len()], len: 3 },
        }
    }
}

#[derive(Clone, Debug)]
pub struct Dictionary {
    pub values: Mat,
    pub unary: usize,
    layout: Arc<Layout>,
    axes: Vec<Vec<usize>>,
    symbols: Vec<Expr>,
    positive: Vec<bool>,
}

impl Dictionary {
    pub fn new(x: &Mat, symbols: &[Expr], positive: &[bool]) -> Dictionary {
        let (n, d) = x.shape();
        assert!(symbols.len() == d && positive.len() == d, "one symbol and one sign per axis");
        let layout = Layout::shared(d, WIDTH);
        let axes = combinations(d, 2);
        let (unary, terms) = (layout.unary(), layout.len());
        let mut values = Mat::zeros(terms + INTERACTIONS * axes.len(), n);
        let data = values.as_mut_slice();
        for t in 0..n {
            let point = x.row(t);
            for (i, &v) in point.iter().enumerate() {
                for (f, value) in self::unary(v).into_iter().enumerate() {
                    data[(f * d + i) * n + t] = value;
                }
            }
            for (pair, axis) in axes.iter().enumerate() {
                for (op, value) in mixed(point[axis[0]], point[axis[1]]).into_iter().enumerate() {
                    data[(terms + op * axes.len() + pair) * n + t] = value;
                }
            }
        }
        let (single, rest) = data.split_at_mut(unary * n);
        let row = |r: usize| &single[r * n..(r + 1) * n];
        let (double, triple) = rest.split_at_mut(layout.pairs.len() * n);
        for (out, &[a, b]) in double.chunks_exact_mut(n.max(1)).zip(&layout.pairs) {
            for ((o, u), v) in out.iter_mut().zip(row(a)).zip(row(b)) {
                *o = u * v;
            }
        }
        for (out, &[a, b, c]) in triple.chunks_exact_mut(n.max(1)).zip(&layout.triples) {
            for (((o, u), v), w) in out.iter_mut().zip(row(a)).zip(row(b)).zip(row(c)) {
                *o = u * v * w;
            }
        }
        Dictionary { values, unary, layout, axes, symbols: symbols.to_vec(), positive: positive.to_vec() }
    }

    pub fn len(&self) -> usize {
        self.values.rows()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn atom(&self, index: usize) -> Expr {
        let terms = self.layout.len();
        if index >= terms {
            let (op, pair) = ((index - terms) / self.axes.len(), (index - terms) % self.axes.len());
            let axis = &self.axes[pair];
            return symbolic_interaction(op, &self.symbols[axis[0]], &self.symbols[axis[1]]);
        }
        let d = self.symbols.len();
        Expr::product(self.layout.term(index).as_slice().iter().map(|&t| symbolic_function(t / d, &self.symbols[t % d], self.positive[t % d])))
    }
}
