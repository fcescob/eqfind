//! Sparse ratio in the original coordinates. Center each denominator
//! feature against the target, not against one: otherwise a large-unit
//! nearly constant feature wins every pivot, giving a vanishing denominator.
use super::{Expr, Generator, Sample, axpy, constant, dot, median, norm};
use eqfind_core::{Mat, linalg::lstsq_gelsy};

const N: usize = 64;
const STEPS: usize = 6;
type Vector = [f64; N];

#[derive(Clone, Copy)]
enum Term {
    Product([usize; 4]),
    Angle(usize, usize, usize, usize),
    Square(usize, usize, usize),
    Ratio(usize, usize),
    Log(usize),
}
use Term::*;

impl Term {
    fn expr(self, d: usize) -> Expr {
        let x = |i| if i == d { Expr::one() } else { Expr::sym(i) };
        match self {
            Product([a, b, c, e]) => x(a) * x(b) * x(c) * x(e),
            Angle(i, j, a, b) => Generator::Wave(i, j, false, true).expr() * x(a) * x(b),
            Square(i, j, k) => (Generator::Wave(i, j, false, true).expr() * x(k)).powi(2),
            Ratio(i, j) => x(i) / x(j),
            Log(i) => x(i).abs().log(),
        }
    }
}

struct Column {
    v: Vector,
    term: Term,
    scale: f64,
    shift: f64,
    den: bool,
    left: f64,
}

struct Fit<'a> {
    data: &'a Sample<'a>,
    scale: f64,
    square: bool,
    target: Vector,
    weight: Vector,
    bank: Vec<Column>,
}

impl Fit<'_> {
    fn add(&mut self, term: Term, v: &Vector, denominator: bool) {
        for den in [false, true] {
            if den && !denominator {
                break;
            }
            let mut u = [0.; N];
            let w = if den { &self.target } else { &self.weight };
            for i in 0..N {
                u[i] = w[i] * v[i];
            }
            let shift = if den { dot(&u, &self.target) } else { 0. };
            if den {
                axpy(-shift, &self.target, &mut u);
            }
            let scale = norm(&u);
            if scale.is_normal() && scale > 1e-8 * shift.abs() {
                for t in &mut u {
                    *t /= scale;
                }
                self.bank.push(Column { v: u, term, scale, shift, den, left: 1. });
            }
        }
    }

    fn base(&mut self, x: &[Vector]) {
        let d = x.len() - 1;
        let mut v = [0.; N];
        self.add(Product([d; 4]), &x[d], false);
        for i in 0..d {
            self.add(Product([i, d, d, d]), &x[i], true);
            for j in 0..=i {
                for r in 0..N {
                    v[r] = x[i][r] * x[j][r];
                }
                self.add(Product([i, j, d, d]), &v, true);
            }
        }
    }

    fn extend(&mut self, x: &[Vector]) {
        let d = x.len() - 1;
        let mut v = [0.; N];
        for i in 0..d {
            self.add(Log(i), &x[i].map(|t| t.abs().ln()), true);
            for j in 0..=d {
                if j < i {
                    for r in 0..N {
                        v[r] = (x[i][r] * x[j][r]).powi(2);
                    }
                    self.add(Product([i, i, j, j]), &v, false);
                }
                if i != j {
                    for r in 0..N {
                        v[r] = x[j][r] / x[i][r];
                    }
                    self.add(Ratio(j, i), &v, true);
                }
            }
            for j in 0..=i {
                for k in 0..=j {
                    for r in 0..N {
                        v[r] = x[i][r] * x[j][r] * x[k][r];
                    }
                    self.add(Product([i, j, k, d]), &v, false);
                }
                let a: Vector = std::array::from_fn(|r| if i == j { x[i][r].cos() } else { (x[i][r] - x[j][r]).cos() });
                if a.iter().all(|t| (t - a[0]).abs() < 1e-10) {
                    continue;
                }
                for k in 0..=d {
                    for h in (0..k).filter(|_| k != d).chain([d]) {
                        for r in 0..N {
                            v[r] = a[r] * x[k][r] * x[h][r];
                        }
                        self.add(Angle(i, j, k, h), &v, h == d);
                    }
                }
            }
        }
    }

    fn recover(&self, ids: &[usize], mut b: [f64; STEPS], r: &[[f64; STEPS]; STEPS]) -> Option<Expr> {
        for j in (0..ids.len()).rev() {
            b[j] /= r[j][j];
            axpy(-b[j], &r[j][..j], &mut b[..j]);
        }
        self.emit(ids, b)
    }

    fn emit(&self, ids: &[usize], mut b: [f64; STEPS]) -> Option<Expr> {
        let mut intercept = 1.;
        for (j, &k) in ids.iter().enumerate() {
            let c = &self.bank[k];
            if b[j].abs() < 1e-12 {
                b[j] = 0.;
                continue;
            }
            b[j] /= c.scale;
            intercept += b[j] * c.shift;
        }
        let homogeneous = intercept.abs() < 1e-10;
        let pivot = if homogeneous {
            ids.iter().enumerate().filter(|&(_, &k)| self.bank[k].den).map(|(j, _)| -b[j]).max_by(|a, b| a.abs().total_cmp(&b.abs()))?
        } else {
            intercept
        };
        if !pivot.is_normal() {
            return None;
        }
        for snap in [true, false] {
            let mut num = Expr::int(0);
            let mut den = if homogeneous { Expr::int(0) } else { Expr::one() };
            for (j, &k) in ids.iter().enumerate() {
                if b[j] == 0. {
                    continue;
                }
                let c = &self.bank[k];
                let a = b[j] / pivot * if c.den { 1. } else { self.scale };
                if !a.is_normal() {
                    return None;
                }
                let term = if snap { constant(a) } else { Expr::float(a) } * c.term.expr(self.data.x.cols());
                if c.den {
                    den = den - term;
                } else {
                    num = num + term;
                }
            }
            let mut law = num / den;
            if self.square {
                law = law.sqrt();
                if self.data.y[self.data.rows[0]] < 0. {
                    law = -law;
                }
            }
            if let Some(e) = self.data.verify(law) {
                return Some(e);
            }
        }
        None
    }

    // Broad denominators can hide every individual marginal. Project
    // jointly on the quadratic coordinates with a diagonal denominator,
    // but accept only a sparse support and refit that support alone.
    fn quadratic(&self) -> Option<Expr> {
        let d = self.data.x.cols();
        let ids: Vec<_> = self
            .bank
            .iter()
            .enumerate()
            .filter_map(|(k, c)| {
                let Product([i, j, _, _]) = c.term else {
                    return None;
                };
                (!c.den || i == j || j == d).then_some(k)
            })
            .collect();
        let mat = Mat::from_fn(N, ids.len(), |i, j| self.bank[ids[j]].v[i]);
        let fit = lstsq_gelsy(&mat, &self.target, Some(1e-10)).ok()?;
        let active: Vec<_> = ids.into_iter().zip(fit.x).filter_map(|(k, c)| (c.abs() > 1e-8).then_some(k)).collect();
        if active.is_empty() || active.len() > STEPS {
            return None;
        }
        let mat = Mat::from_fn(N, active.len(), |i, j| self.bank[active[j]].v[i]);
        let fit = lstsq_gelsy(&mat, &self.target, Some(1e-12)).ok()?;
        let mut b = [0.; STEPS];
        b[..active.len()].copy_from_slice(&fit.x);
        self.emit(&active, b)
    }

    fn solve(&mut self) -> Option<Expr> {
        let mut q = [[0.; N]; STEPS];
        let mut r = [[0.; STEPS]; STEPS];
        let mut ids = [0; STEPS];
        let mut b = [0.; STEPS];
        let mut residual = self.target;
        for j in 0..STEPS {
            let mut best = 0.1 * dot(&residual, &residual);
            let mut pick = None;
            for (k, c) in self.bank.iter().enumerate() {
                if c.left <= 1e-10 {
                    continue;
                }
                let score = dot(&c.v, &residual).powi(2);
                if score > best * c.left {
                    best = score / c.left;
                    pick = Some(k);
                }
            }
            let k = pick?;
            ids[j] = k;
            let mut u = self.bank[k].v;
            for i in 0..j {
                r[j][i] = dot(&u, &q[i]);
                axpy(-r[j][i], &q[i], &mut u);
            }
            r[j][j] = norm(&u);
            for v in &mut u {
                *v /= r[j][j];
            }
            q[j] = u;
            b[j] = dot(&u, &residual);
            axpy(-b[j], &u, &mut residual);
            if norm(&residual) < 1e-12 {
                return self.recover(&ids[..=j], b, &r);
            }
            // Close the selected harmonic under squaring, without adding
            // a second copy of the entire dictionary. Account for the
            // projections the new columns missed before this iteration.
            if self.square
                && let Angle(a, b, axis, last) = self.bank[k].term
                && last == self.data.x.cols()
            {
                let m = Generator::Wave(a, b, false, true);
                let value = std::array::from_fn(|r| {
                    let row = self.data.x.row(self.data.rows[r]);
                    (m.value(row) * row.get(axis).copied().unwrap_or(1.)).powi(2)
                });
                let old = self.bank.len();
                self.add(Square(a, b, axis), &value, true);
                for c in &mut self.bank[old..] {
                    for v in &q[..j] {
                        c.left -= dot(&c.v, v).powi(2);
                    }
                }
            }
            for c in &mut self.bank {
                c.left -= dot(&c.v, &u).powi(2);
            }
        }
        None
    }
}

pub(super) fn find(data: &Sample<'_>) -> Option<Expr> {
    let d = data.x.cols();
    if d > 8 || data.rows.len() < N {
        return None;
    }
    let mut x: Vec<Vector> = (0..d).map(|j| std::array::from_fn(|i| data.x[(data.rows[i], j)])).collect();
    x.push([1.; N]);
    let y: Vector = std::array::from_fn(|i| data.y[data.rows[i]]);
    let m = median(&y.map(f64::abs));
    let mut fit = Fit { data, scale: 0., square: false, target: [0.; N], weight: [0.; N], bank: Vec::new() };
    for square in [false, true] {
        if square && y.iter().any(|a| a.signum() != y[0].signum()) {
            break;
        }
        fit.square = square;
        for i in 0..N {
            let z = if square { (y[i] / m).powi(2) } else { y[i] / m };
            fit.weight[i] = 1. / z.abs().max(1.);
            fit.target[i] = z * fit.weight[i];
        }
        let length = norm(&fit.target);
        fit.scale = length * if square { m * m } else { m };
        if !fit.scale.is_normal() {
            break;
        }
        for v in &mut fit.target {
            *v /= length;
        }
        fit.bank.clear();
        fit.base(&x);
        if let Some(e) = fit.quadratic() {
            return Some(e);
        }
        fit.extend(&x);
        if let Some(e) = fit.solve() {
            return Some(e);
        }
    }
    None
}
