use eqfind_core::iter::combinations;
use eqfind_core::linalg::ptp;
use eqfind_core::{Expr, Mat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    Input(usize),
    Square(usize),
    InverseSquare(usize),
    Next(usize),
    Previous(usize),
    Inverse(usize),
    Decay(usize),
    Product(usize, usize),
    Sum(usize, usize),
    Difference(usize, usize),
    Ratio(usize, usize),
    Squares(usize, usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    Identity,
    Sin,
    Cos,
    Exp,
    Inverse,
    LogAbs,
    RootAbs,
    InverseRootAbs,
}

const LINKS: [Link; 7] = [Link::Sin, Link::Cos, Link::Exp, Link::Inverse, Link::LogAbs, Link::RootAbs, Link::InverseRootAbs];

impl Base {
    fn values(self, x: &[Vec<f64>]) -> Vec<f64> {
        let unary = |i: usize, f: fn(f64) -> f64| x[i].iter().map(|&a| f(a)).collect();
        let binary = |i: usize, j: usize, f: fn(f64, f64) -> f64| x[i].iter().zip(&x[j]).map(|(&a, &b)| f(a, b)).collect();
        match self {
            Base::Input(i) => x[i].clone(),
            Base::Square(i) => unary(i, |a| a * a),
            Base::InverseSquare(i) => unary(i, |a| 1.0 / (a * a)),
            Base::Next(i) => unary(i, |a| a + 1.0),
            Base::Previous(i) => unary(i, |a| a - 1.0),
            Base::Inverse(i) => unary(i, |a| 1.0 / a),
            Base::Decay(i) => unary(i, |a| (-a).exp()),
            Base::Product(i, j) => binary(i, j, |a, b| a * b),
            Base::Sum(i, j) => binary(i, j, |a, b| a + b),
            Base::Difference(i, j) => binary(i, j, |a, b| a - b),
            Base::Ratio(i, j) => binary(i, j, |a, b| a / b),
            Base::Squares(i, j) => binary(i, j, |a, b| a * a + b * b),
        }
    }

    fn expr(self, s: &[Expr]) -> Expr {
        match self {
            Base::Input(i) => s[i].clone(),
            Base::Square(i) => &s[i] * &s[i],
            Base::InverseSquare(i) => s[i].powi(2).recip(),
            Base::Next(i) => &s[i] + 1,
            Base::Previous(i) => &s[i] - 1,
            Base::Inverse(i) => s[i].recip(),
            Base::Decay(i) => (-&s[i]).exp(),
            Base::Product(i, j) => &s[i] * &s[j],
            Base::Sum(i, j) => &s[i] + &s[j],
            Base::Difference(i, j) => &s[i] - &s[j],
            Base::Ratio(i, j) => &s[i] / &s[j],
            Base::Squares(i, j) => s[i].powi(2) + s[j].powi(2),
        }
    }
}

impl Link {
    fn values(self, mut v: Vec<f64>) -> Vec<f64> {
        let f: fn(f64) -> f64 = match self {
            Link::Identity => return v,
            Link::Sin => f64::sin,
            Link::Cos => f64::cos,
            Link::Exp => f64::exp,
            Link::Inverse => |v| 1.0 / v,
            Link::LogAbs => |v| v.abs().ln(),
            Link::RootAbs => |v| v.abs().sqrt(),
            Link::InverseRootAbs => |v| 1.0 / v.abs().sqrt(),
        };
        for value in &mut v {
            *value = f(*value);
        }
        v
    }

    fn expr(self, f: Expr) -> Expr {
        match self {
            Link::Identity => f,
            Link::Sin => f.sin(),
            Link::Cos => f.cos(),
            Link::Exp => f.exp(),
            Link::Inverse => f.recip(),
            Link::LogAbs => f.abs().log(),
            Link::RootAbs => f.abs().sqrt(),
            Link::InverseRootAbs => f.abs().sqrt().recip(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Gate {
    pub values: Vec<f64>,
    base: Base,
    link: Link,
}

impl Gate {
    pub fn expr(&self, symbols: &[Expr]) -> Expr {
        self.link.expr(self.base.expr(symbols))
    }
}

pub fn gates(x: &Mat) -> impl Iterator<Item = Gate> {
    let columns = x.columns();
    let d = columns.len();
    let mut plan: Vec<(Base, Link)> = Vec::new();
    for i in 0..d {
        plan.extend([Base::Input(i), Base::Square(i), Base::InverseSquare(i)].map(|base| (base, Link::Identity)));
        for base in [Base::Input(i), Base::Next(i), Base::Previous(i), Base::Square(i), Base::Inverse(i)] {
            plan.extend(LINKS.map(|link| (base, link)));
        }
        plan.push((Base::Decay(i), Link::Identity));
    }
    for pair in combinations(d, 2) {
        let (i, j) = (pair[0], pair[1]);
        plan.push((Base::Product(i, j), Link::Identity));
        for base in [Base::Product(i, j), Base::Sum(i, j), Base::Difference(i, j), Base::Ratio(i, j), Base::Ratio(j, i), Base::Squares(i, j)] {
            plan.extend(LINKS.map(|link| (base, link)));
        }
    }
    plan.into_iter().map(move |(base, link)| Gate { values: link.values(base.values(&columns)), base, link })
}

pub fn valid(t: &[f64]) -> bool {
    if !t.iter().all(|v| v.is_finite()) {
        return false;
    }
    let peak = t.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    1e-80 < peak && peak < 1e80 && ptp(t) > 1e-12 * peak
}

pub fn sheet(x: &Mat, z: &[f64], symbols: &[Expr]) -> Option<Expr> {
    if z.contains(&0.0) {
        return None;
    }
    let columns = x.columns();
    let mixed: Vec<usize> = (0..columns.len())
        .filter(|&j| {
            let (lo, hi) = columns[j].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            lo < 0.0 && 0.0 < hi
        })
        .collect();
    for size in 0..=mixed.len().min(3) {
        for subset in combinations(mixed.len(), size) {
            let flipped = |row: usize| subset.iter().fold(z[row] < 0.0, |flip, &k| flip ^ (columns[mixed[k]][row] < 0.0));
            let first = flipped(0);
            if (1..z.len()).all(|row| flipped(row) == first) {
                let signs = Expr::product(subset.iter().map(|&k| symbols[mixed[k]].sign()));
                return Some(if first { -signs } else { signs });
            }
        }
    }
    None
}
