use super::{Expr, Mat, affine_cauchy, all_finite, axpy, dot, finish, max_abs, median, norm, ptp, qr, solve, with_trend};

mod activation;
mod analytic;
mod chords;
mod composed;
mod harmonic;
mod implicit;
mod logarithm;
mod mellin;
mod moving;
mod pencil;
#[cfg(test)]
mod tests;

#[derive(Copy, Clone, PartialEq, Eq)]
struct Word {
    left: Option<usize>,
    right: Option<usize>,
    under: Option<usize>,
}

const ONE: Word = Word { left: None, right: None, under: None };

impl Word {
    fn axis(i: usize) -> Self {
        Self { left: Some(i), ..ONE }
    }

    fn value(self, row: &[f64]) -> f64 {
        let a = self.left.map_or(1., |j| row[j]);
        let v = self.right.map_or(a, |j| a * row[j]);
        self.under.map_or(v, |j| v / row[j])
    }

    fn expr(self) -> Expr {
        let mut p = self.left.map_or_else(Expr::one, Expr::sym);
        if let Some(i) = self.right {
            p = p * Expr::sym(i);
        }
        if let Some(i) = self.under {
            p = p / Expr::sym(i);
        }
        p
    }

    fn weights(d: usize) -> Vec<Self> {
        let mut out = vec![ONE];
        for i in 0..d {
            let a = Self::axis(i);
            out.push(a);
            out.push(Self { under: Some(i), ..ONE });
            for j in 0..d {
                if j != i {
                    out.push(Self { under: Some(j), ..a });
                }
                if i <= j {
                    out.push(Self { right: Some(j), ..a });
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Context {
    word: Word,
    reciprocal: bool,
}

impl Context {
    fn apply(self, row: &[f64], y: f64) -> f64 {
        let m = self.word.value(row);
        if self.reciprocal { m / y } else { m * y }
    }

    fn restore(self, expr: Expr, shift: Expr) -> Expr {
        let m = self.word.expr() - shift;
        if self.reciprocal { m / expr } else { expr / m }
    }
}

const PLAIN: Context = Context { word: ONE, reciprocal: false };

struct Order {
    word: Word,
    rows: Vec<usize>,
}

struct Panel<'a> {
    x: &'a Mat,
    design: Mat,
    projection: Mat,
    weights: Vec<Word>,
    orders: Vec<Order>,
}

impl<'a> Panel<'a> {
    fn new(x: &'a Mat) -> Self {
        let (n, d) = x.shape();
        let design = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { x[(i, j)] });
        let sample = Mat::from_fn(n.min(96), d + 1, |i, j| design[(i, j)]);
        let projection = qr(&sample).0.t();
        let weights = Word::weights(d);
        let mut orders = Vec::new();
        let mut keys = vec![0.; n.min(256)];
        let mut add = |word: Word| {
            for (p, r) in keys.iter_mut().zip(x.row_iter()) {
                *p = word.value(r);
            }
            if !all_finite(&keys) || ptp(&keys) == 0. {
                return;
            }
            let mut rows: Vec<_> = (0..keys.len()).collect();
            rows.sort_unstable_by(|&i, &j| keys[i].total_cmp(&keys[j]));
            orders.push(Order { word, rows });
        };
        for &w in &weights {
            if w.left.is_none() {
                continue;
            }
            add(w);
            if w.right.is_some() && d <= 5 {
                for j in 0..d {
                    if w.left != Some(j) && w.right != Some(j) {
                        add(Word { under: Some(j), ..w });
                    }
                }
            }
        }
        Self { x, design, projection, weights, orders }
    }

    fn nominate(&self, y: &[f64]) -> Vec<Context> {
        let m = self.projection.cols();
        let mut v = vec![0.; m];
        let mut affine = (0.16, PLAIN);
        let mut spread = (f64::INFINITY, PLAIN);
        let log_y: Vec<_> = y.iter().map(|t| t.abs().ln()).collect();
        let allow_inverse = all_finite(&log_y);
        let log_x = Mat::from_fn(self.x.rows(), self.x.cols(), |i, j| self.x[(i, j)].abs().ln());
        for &word in &self.weights {
            if allow_inverse {
                let (mut sum, mut energy) = (0., 0.);
                for (row, &z) in log_x.row_iter().zip(&log_y) {
                    let t = z + word.left.map_or(0., |j| row[j]) + word.right.map_or(0., |j| row[j]) - word.under.map_or(0., |j| row[j]);
                    sum += t;
                    energy += t * t;
                }
                let cost = energy - sum * sum / y.len() as f64;
                if cost < spread.0 {
                    spread = (cost, Context { word, reciprocal: false });
                }
            }
            for reciprocal in [false, true] {
                if reciprocal && !allow_inverse {
                    continue;
                }
                let c = Context { word, reciprocal };
                for ((t, row), &z) in v.iter_mut().zip(self.x.row_iter()).zip(y) {
                    *t = c.apply(row, z);
                }
                let energy = dot(&v, &v);
                if !energy.is_normal() {
                    continue;
                }
                let explained = self.projection.row_iter().map(|q| dot(q, &v).powi(2)).sum::<f64>();
                let cost = 1. - explained / energy;
                if cost > 1e-14 && cost < affine.0 {
                    affine = (cost, c);
                }
            }
        }
        let mut out = Vec::with_capacity(3);
        for c in [affine.1, spread.1, PLAIN] {
            if !out.contains(&c) {
                out.push(c);
            }
        }
        out
    }

    fn coordinates(&self, r: &[f64], size: f64) -> Vec<Word> {
        let mut best = Vec::new();
        for ord in &self.orders {
            let count = ord
                .rows
                .windows(2)
                .filter(|p| {
                    let (u, v) = (r[p[0]], r[p[1]]);
                    (u - v).abs() <= 0.45 * (u.abs() + v.abs() + 0.05 * size)
                })
                .count();
            if count * 2 >= ord.rows.len() {
                best.push((count, ord.word));
            }
        }
        best.sort_by_key(|r| std::cmp::Reverse(r.0));
        best.into_iter().take(3).map(|p| p.1).collect()
    }

    fn solve(&self, y: &[f64], depth: usize, allow_log: bool) -> Option<Expr> {
        if !all_finite(y) || ptp(y) == 0. {
            return None;
        }
        let amplitude = max_abs(y);
        if !(1e-60..=1e60).contains(&amplitude) {
            return None;
        }
        let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !size.is_normal() {
            return None;
        }
        for context in self.nominate(y) {
            let z: Vec<_> = self.x.row_iter().zip(y).map(|(r, &v)| context.apply(r, v)).collect();
            let problem = Problem { panel: self, y, size, context, z };
            if let Some(law) = problem.solve() {
                return Some(law);
            }
        }
        if depth == 0
            && let Some(law) = composed::recover(self, y, size)
        {
            return Some(law);
        }
        if let Some(law) = pencil::search(self, y, size) {
            return Some(law);
        }
        if depth == 2 {
            return None;
        }
        let sign: i64 = if y.iter().all(|&v| v > 0.) {
            1
        } else if y.iter().all(|&v| v < 0.) {
            -1
        } else {
            return None;
        };
        let mut z = vec![0.; y.len()];
        if allow_log {
            for (u, &v) in z.iter_mut().zip(y) {
                *u = v.abs().ln();
            }
            if let Some(f) = self.solve(&z, depth + 1, true) {
                return Some(sign * &f.exp());
            }
        }
        for (u, &v) in z.iter_mut().zip(y) {
            *u = v * v;
        }
        self.solve(&z, depth + 1, false).map(|f| sign * &f.sqrt())
    }
}

struct Problem<'a> {
    panel: &'a Panel<'a>,
    y: &'a [f64],
    size: f64,
    context: Context,
    z: Vec<f64>,
}

struct Residual {
    beta: Vec<f64>,
    values: Vec<f64>,
    size: f64,
    tails: bool,
}

impl Problem<'_> {
    fn estimate(&self) -> Option<Residual> {
        if !all_finite(&self.z) || max_abs(&self.z) > 1e100 {
            return None;
        }
        let mut beta = super::lstsq_gelsy(&self.panel.design, &self.z, Some(1e-13)).ok()?.x;
        let mut values: Vec<_> = self.panel.design.row_iter().zip(&self.z).map(|(r, y)| y - dot(r, &beta)).collect();
        let mut size = median(&values.iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !size.is_normal() || size < 1e-14 * median(&self.z.iter().map(|t| t.abs()).collect::<Vec<_>>()) {
            return None;
        }
        if max_abs(&values) > 7. * size && norm(&values) > 0.42 * norm(&self.z) {
            (beta, size, values) = affine_cauchy::background(self.panel.x, &self.z)?;
        }
        let exceed = values.iter().filter(|v| v.abs() > 6. * size).count();
        let tails = exceed * 32 >= values.len() && exceed * 3 < values.len();
        Some(Residual { beta, values, size, tails })
    }

    fn finish(&self, beta: &[f64], shift: f64, leaf: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        let size = median(&self.z.iter().map(|v| v.abs()).collect::<Vec<_>>());
        finish(self.panel.x, self.y, self.size, |number| {
            let b = if shift.abs() < 1e-12 { Expr::zero() } else { number(shift) };
            let expr = with_trend(leaf(number), self.panel.x, beta, size, number);
            self.context.restore(expr, b)
        })
    }

    fn solve(&self) -> Option<Expr> {
        let r = self.estimate()?;
        let selected = self.panel.coordinates(&r.values, r.size);
        for &field in &selected {
            let t: Vec<_> = self.panel.x.row_iter().map(|row| field.value(row)).collect();
            if !all_finite(&t) {
                continue;
            }
            if let Some(law) =
                analytic::recover(self, field, &t).or_else(|| harmonic::single(self, &r, field, &t)).or_else(|| logarithm::recover(self, &r, field, &t))
            {
                return Some(law);
            }
        }
        harmonic::paired(self, &r)
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=7).contains(&x.cols()) || y.len() < 80 || y.len() != x.rows() || max_abs(x.as_slice()) > 1e8 || ptp(y) == 0. {
        return None;
    }
    let peak = max_abs(y);
    if !(1e-60..=1e60).contains(&peak) {
        return implicit::exponential(x, y).or_else(|| activation::displaced(x, y));
    }
    if x.cols() < 2 {
        return None;
    }
    if (y.iter().all(|v| *v >= 0.) || y.iter().all(|v| *v <= 0.))
        && y.iter().any(|v| v.abs() < peak * 1e-8)
        && let Some(law) = implicit::exponential(x, y)
    {
        return Some(law);
    }
    if peak > 1e8 * median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>())
        && let Some(law) = activation::displaced(x, y)
    {
        return Some(law);
    }
    let panel = Panel::new(x);
    panel
        .solve(y, 0, true)
        .or_else(|| activation::ramp(x, y))
        .or_else(|| mellin::recover(&panel, y))
        .or_else(|| chords::recover(&panel, y))
        .or_else(|| moving::recover(x, y))
}
