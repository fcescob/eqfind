use eqfind_core::linalg::{self, argmax, mean, ptp};
use eqfind_core::{Expr, Mat, Sym};

use crate::tower::{Diagnostic, Tower, letter};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Exp,
    Sin,
    Inv,
    Sqrt,
    Log,
    Atan,
    Cos,
    Linear,
    Tanh,
}

impl Shape {
    #[inline]
    fn value(self, t: f64) -> f64 {
        match self {
            Shape::Exp => t.exp(),
            Shape::Sin => t.sin(),
            Shape::Inv => 1. / t,
            Shape::Sqrt => t.sqrt(),
            Shape::Log => t.ln(),
            Shape::Atan => t.atan(),
            Shape::Cos => t.cos(),
            Shape::Linear => t,
            Shape::Tanh => t.tanh(),
        }
    }

    fn render(self, t: &Expr) -> Expr {
        match self {
            Shape::Exp => t.exp(),
            Shape::Sin => t.sin(),
            Shape::Inv => t.recip(),
            Shape::Sqrt => t.sqrt(),
            Shape::Log => t.log(),
            Shape::Atan => t.atan(),
            Shape::Cos => t.cos(),
            Shape::Linear => t.clone(),
            Shape::Tanh => t.tanh(),
        }
    }
}

const ACTIONS: [(Shape, &[f64]); 12] = [
    (Shape::Exp, &[-1., 1.]),
    (Shape::Sin, &[1.]),
    (Shape::Inv, &[0.5, -0.5]),
    (Shape::Sqrt, &[0.5, -0.5]),
    (Shape::Log, &[0.5, -0.5]),
    (Shape::Atan, &[1.]),
    (Shape::Cos, &[1.]),
    (Shape::Linear, &[1.]),
    (Shape::Tanh, &[1.]),
    (Shape::Sqrt, &[1.]),
    (Shape::Log, &[1.]),
    (Shape::Inv, &[1.]),
];

#[derive(Clone, Copy, Debug)]
struct Action {
    shape: Shape,
    rate: f64,
    shift: f64,
    center: f64,
    norm: f64,
    axis: usize,
}

#[derive(Clone, Copy, Debug)]
struct Axis {
    first: usize,
    second: Option<(usize, f64)>,
}

impl Axis {
    fn disjoint(&self, other: &Axis) -> bool {
        let mine = [Some(self.first), self.second.map(|s| s.0)];
        let theirs = [Some(other.first), other.second.map(|s| s.0)];
        !mine.iter().flatten().any(|v| theirs.iter().flatten().any(|w| v == w))
    }

    fn weights(&self) -> Vec<(usize, f64)> {
        match self.second {
            None => vec![(self.first, 1.)],
            Some((j, sign)) => vec![(self.first, 0.5), (j, 0.5 * sign)],
        }
    }
}

struct Bank {
    rows: usize,
    data: Vec<f64>,
    actions: Vec<Action>,
    axes: Vec<Axis>,
    groups: Vec<Vec<usize>>,
}

impl Bank {
    fn new(x: &Mat) -> Option<Bank> {
        let (n, d) = x.shape();
        let mut axes: Vec<Axis> = (0..d).map(|i| Axis { first: i, second: None }).collect();
        for sign in [1., -1.] {
            for i in 0..d {
                for j in i + 1..d {
                    axes.push(Axis { first: i, second: Some((j, sign)) });
                }
            }
        }
        let projections: Vec<Vec<f64>> = axes
            .iter()
            .map(|axis| match axis.second {
                None => x.col(axis.first),
                Some((j, sign)) => (0..n).map(|r| 0.5 * x[(r, axis.first)] + 0.5 * sign * x[(r, j)]).collect(),
            })
            .collect();
        let mut data = Vec::new();
        let mut actions = Vec::new();
        let mut values = vec![0.; n];
        for (shape, rates) in ACTIONS {
            for &rate in rates {
                let shift = if rate.abs() < 1. { 1. } else { 0. };
                for (axis, z) in projections.iter().enumerate() {
                    let mut sum = 0.;
                    for (v, &z) in values.iter_mut().zip(z) {
                        *v = shape.value(rate * z + shift);
                        sum += *v;
                    }
                    let center = sum / n as f64;
                    let mut squares = 0.;
                    for v in &mut values {
                        *v -= center;
                        squares += *v * *v;
                    }
                    let norm = squares.sqrt();
                    if norm.is_finite() && norm > 1e-8 * f64::max(1e-10, center.abs()) {
                        data.extend(values.iter().map(|v| v / norm));
                        actions.push(Action { shape, rate, shift, center, norm, axis });
                    }
                }
            }
        }
        if actions.is_empty() {
            return None;
        }
        let mut groups = vec![Vec::new(); axes.len()];
        for (a, action) in actions.iter().enumerate() {
            groups[action.axis].push(a);
        }
        Some(Bank { rows: n, data, actions, axes, groups })
    }

    fn col(&self, a: usize) -> &[f64] {
        &self.data[a * self.rows..(a + 1) * self.rows]
    }

    fn product(&self, a: usize, b: usize) -> Vec<f64> {
        self.col(a).iter().zip(self.col(b)).map(|(u, v)| u * v).collect()
    }

    fn symbol(&self, a: usize) -> Expr {
        let action = self.actions[a];
        let terms = self.axes[action.axis].weights().into_iter().map(|(j, w)| Expr::float(action.rate * w) * Expr::sym(j));
        let mut argument = Expr::sum(terms);
        if action.shift != 0. {
            argument = argument + Expr::float(action.shift);
        }
        (action.shape.render(&argument) - Expr::float(action.center)) / Expr::float(action.norm)
    }
}

fn contract(rows: &[f64], width: usize, column: &[f64], out: &mut [f64]) {
    out.fill(0.);
    for (row, &c) in rows.chunks_exact(width).zip(column) {
        for (o, &v) in out.iter_mut().zip(row) {
            *o += v * c;
        }
    }
}

struct Pairs {
    blocks: Vec<(usize, usize)>,
    inverse: Vec<Vec<f64>>,
}

impl Pairs {
    fn new(bank: &Bank) -> Pairs {
        let n = bank.rows;
        let mut blocks = Vec::new();
        let mut inverse = Vec::new();
        let squares: Vec<f64> = bank.data.iter().map(|v| v * v).collect();
        let mut left = Vec::new();
        let mut out = Vec::new();
        for p in 0..bank.axes.len() {
            let width = bank.groups[p].len();
            if width == 0 {
                continue;
            }
            left.clear();
            left.resize(n * width, 0.);
            for (k, &a) in bank.groups[p].iter().enumerate() {
                for i in 0..n {
                    left[i * width + k] = squares[a * n + i];
                }
            }
            out.resize(width, 0.);
            for q in p + 1..bank.axes.len() {
                if bank.groups[q].is_empty() || !bank.axes[p].disjoint(&bank.axes[q]) {
                    continue;
                }
                let mut block = Vec::with_capacity(width * bank.groups[q].len());
                for &b in &bank.groups[q] {
                    contract(&left, width, &squares[b * n..(b + 1) * n], &mut out);
                    block.extend(out.iter().map(|&s| {
                        let size = s.sqrt();
                        if size > 1e-12 { 1. / size } else { 0. }
                    }));
                }
                blocks.push((p, q));
                inverse.push(block);
            }
        }
        Pairs { blocks, inverse }
    }

    fn best(&self, bank: &Bank, r: &[f64]) -> (usize, usize, f64) {
        let n = bank.rows;
        let m = bank.actions.len();
        let mut best = (0, 0, 0.);
        let mut left = Vec::new();
        let mut out = Vec::new();
        let mut at = 0;
        while at < self.blocks.len() {
            let p = self.blocks[at].0;
            let width = bank.groups[p].len();
            left.clear();
            left.resize(n * width, 0.);
            for (k, &a) in bank.groups[p].iter().enumerate() {
                for (i, (&v, &w)) in bank.col(a).iter().zip(r).enumerate() {
                    left[i * width + k] = v * w;
                }
            }
            out.resize(width, 0.);
            while at < self.blocks.len() && self.blocks[at].0 == p {
                let q = self.blocks[at].1;
                for (&b, inverse) in bank.groups[q].iter().zip(self.inverse[at].chunks_exact(width)) {
                    contract(&left, width, bank.col(b), &mut out);
                    for ((&a, &c), &scale) in bank.groups[p].iter().zip(&out).zip(inverse) {
                        let score = c.abs() * scale;
                        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                        if score > best.2 || (score == best.2 && score > 0. && lo * m + hi < best.0 * m + best.1) {
                            best = (lo, hi, score);
                        }
                    }
                }
                at += 1;
            }
        }
        best
    }
}

fn basis(columns: &Mat) -> Mat {
    let (q, r, _) = linalg::qr_pivot(columns);
    let count = (0..r.rows().min(r.cols())).filter(|&j| r[(j, j)].abs() > 1e-10).count();
    let keep: Vec<usize> = (0..count).collect();
    q.select_cols(&keep)
}

fn outside(q: &Mat, v: &[f64]) -> Vec<f64> {
    let inside = q.matvec(&q.tmatvec(v));
    v.iter().zip(&inside).map(|(a, b)| a - b).collect()
}

fn norm2(v: &[f64]) -> f64 {
    linalg::dot(v, v).sqrt()
}

fn extended(u: &Mat, columns: &[Vec<f64>]) -> Mat {
    let (n, m) = u.shape();
    Mat::from_fn(n, m + columns.len(), |i, j| if j < m { u[(i, j)] } else { columns[j - m][i] })
}

fn choose(bank: &Bank, edges: &mut [(usize, usize)], choices: &[Vec<(usize, usize)>], t: &[f64], u: &Mat) {
    let n = bank.rows;
    for _ in 0..5 {
        let mut changed = false;
        for k in (0..edges.len()).rev() {
            let others: Vec<Vec<f64>> = edges.iter().enumerate().filter(|&(j, _)| j != k).map(|(_, &(a, b))| bank.product(a, b)).collect();
            let owned;
            let b = if others.is_empty() {
                u
            } else {
                owned = basis(&extended(u, &others));
                &owned
            };
            let candidates = &choices[k];
            let g = Mat::from_fn(n, candidates.len(), |i, c| {
                let (a, b) = candidates[c];
                bank.col(a)[i] * bank.col(b)[i]
            });
            let inside = b.matmul(&b.t_matmul(&g));
            let rest = Mat::from_fn(n, candidates.len(), |i, c| g[(i, c)] - inside[(i, c)]);
            let along = rest.tmatvec(t);
            let scores: Vec<f64> =
                along.iter().zip(rest.col_norms()).map(|(a, length)| a.abs() / if length.is_nan() { length } else { length.max(1e-11) }).collect();
            let best = candidates[argmax(&scores)];
            if edges[k] != best {
                changed = true;
                edges[k] = best;
            }
        }
        if !changed {
            break;
        }
    }
}

fn decode(x: &Mat, origin: f64, spread: f64, edges: &[(usize, usize)], bank: &Bank, target: &[f64]) -> Option<Tower> {
    let n = x.rows();
    let mut vertices: Vec<usize> = Vec::new();
    let mut products: Vec<(usize, usize)> = Vec::new();
    for &(a, b) in edges {
        for v in [a, b] {
            if !vertices.contains(&v) {
                vertices.push(v);
            }
        }
        let pair = (a.min(b), a.max(b));
        if !products.contains(&pair) {
            products.push(pair);
        }
    }
    let width = 1 + vertices.len() + products.len();
    let matrix = Mat::from_fn(n, width, |i, j| {
        if j == 0 {
            1.
        } else if j <= vertices.len() {
            bank.col(vertices[j - 1])[i]
        } else {
            let (a, b) = products[j - 1 - vertices.len()];
            bank.col(a)[i] * bank.col(b)[i]
        }
    });
    let c = linalg::lstsq(&matrix, target, Some(1e-10)).ok()?.x;
    let miss: Vec<f64> = matrix.matvec(&c).iter().zip(target).map(|(a, b)| a - b).collect();
    if norm2(&miss) > 1e-10 {
        return None;
    }
    let sizes = matrix.col_norms();
    let keep: Vec<usize> = (0..width).filter(|&j| j == 0 || c[j].abs() * sizes[j] > 1e-10).collect();
    let kept_products = keep.iter().filter(|&&j| j > vertices.len()).count();
    if kept_products == 0 {
        return None;
    }
    let reduced = matrix.select_cols(&keep);
    let c = linalg::lstsq(&reduced, target, Some(1e-10)).ok()?.x;

    let position = |v: usize| vertices.iter().position(|&w| w == v).expect("an endpoint of an edge");
    let z: Vec<Expr> = (0..vertices.len()).map(letter).collect();
    let term = |j: usize| {
        if j == 0 {
            Expr::one()
        } else if j <= vertices.len() {
            z[j - 1].clone()
        } else {
            let (a, b) = products[j - 1 - vertices.len()];
            &z[position(a)] * &z[position(b)]
        }
    };
    let g = Expr::sum(c.iter().zip(&keep).map(|(&a, &j)| Expr::float(a) * term(j)));
    let g = Expr::float(origin) + Expr::float(spread) * g;
    let present = g.free_symbols();
    let symbols: Vec<Sym> = z.iter().filter_map(Expr::as_sym).collect();
    let used: Vec<usize> = (0..vertices.len()).filter(|&k| present.contains(&symbols[k])).collect();
    let coordinates: Vec<Expr> = used.iter().map(|&k| bank.symbol(vertices[k])).collect();
    let g = g.transform(&|node| {
        let s = node.as_sym()?;
        let k = symbols.iter().position(|&l| l == s)?;
        used.iter().position(|&w| w == k).map(letter)
    });
    let expression = g.transform(&|node| {
        let s = node.as_sym()?;
        symbols.iter().position(|&l| l == s).and_then(|k| coordinates.get(k).cloned())
    });
    let rank = linalg::matrix_rank(&reduced, None).ok()?;
    let mut definitions = coordinates.clone();
    definitions.push(g);
    Some(Tower {
        expression,
        coordinates,
        definitions,
        diagnostics: vec![
            ("vertices", Diagnostic::Int(used.len() as i64)),
            ("products", Diagnostic::Int(kept_products as i64)),
            ("rank", Diagnostic::Int(rank as i64)),
        ],
    })
}

pub fn recover(x: &Mat, y: &[f64]) -> Option<Tower> {
    let (n, d) = x.shape();
    if !(2..=8).contains(&d) || n < 96.max(14 * d) || y.len() != n || ptp(y) == 0. {
        return None;
    }
    let mut scale = vec![0f64; d];
    for row in x.row_iter() {
        for (s, &v) in scale.iter_mut().zip(row) {
            *s = s.max(v.abs());
        }
    }
    if scale.contains(&0.) {
        return None;
    }
    let origin = mean(y);
    let centered: Vec<f64> = y.iter().map(|v| v - origin).collect();
    let spread = norm2(&centered);
    let t: Vec<f64> = centered.iter().map(|v| v / spread).collect();
    let powers = Mat::from_fn(n, 1 + 7 * d, |i, j| {
        if j == 0 {
            return 1.;
        }
        let (power, input) = ((j - 1) / d + 1, (j - 1) % d);
        let a = x[(i, input)] / scale[input];
        match power {
            1 => a,
            2 => a * a,
            _ => a.powf(power as f64),
        }
    });
    let u = basis(&powers);
    let mut r = outside(&u, &t);
    if norm2(&r) < 1e-9 {
        return None;
    }
    let bank = Bank::new(x)?;
    let pairs = Pairs::new(&bank);
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut choices: Vec<Vec<(usize, usize)>> = Vec::new();
    for _ in 0..6 {
        let (i, j, score) = pairs.best(&bank, &r);
        if score < 0.15 * norm2(&r) {
            break;
        }
        let (left, right) = (&bank.groups[bank.actions[i].axis], &bank.groups[bank.actions[j].axis]);
        choices.push(right.iter().flat_map(|&b| left.iter().map(move |&a| (a, b))).collect());
        edges.push((i, j));
        choose(&bank, &mut edges, &choices, &t, &u);
        if let Some(result) = decode(x, origin, spread, &edges, &bank, &t) {
            return Some(result);
        }
        let columns: Vec<Vec<f64>> = edges.iter().map(|&(a, b)| bank.product(a, b)).collect();
        let v = basis(&extended(&u, &columns));
        r = outside(&v, &t);
    }
    None
}
