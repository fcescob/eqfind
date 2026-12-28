use std::ops::Range;

use eqfind_core::linalg::{axpy, dot, mean};
use eqfind_core::{Expr, Mat};

mod projection;

const ROWS: usize = 128;
const TERMS: usize = 6;
const LITERAL: f64 = 3.5;

#[derive(Clone, Copy)]
struct Span(f64, f64);

impl Span {
    fn bounds(a: f64, b: f64) -> Self {
        Self(a.min(b), a.max(b))
    }

    fn peak(self) -> f64 {
        self.0.abs().max(self.1.abs())
    }

    fn affine(self, k: f64, b: f64) -> Self {
        Self::bounds(k * self.0 + b, k * self.1 + b)
    }

    fn plus(self, other: Self) -> Self {
        Self(self.0 + other.0, self.1 + other.1)
    }

    fn times(self, other: Self) -> Self {
        let a = other.affine(self.0, 0.);
        let b = other.affine(self.1, 0.);
        Self(a.0.min(b.0), a.1.max(b.1))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Square,
    Cube,
    Root,
    Inv,
    Log,
    Exp,
    Sin,
    Cos,
    Tanh,
    Atan,
}

use Shape::*;

impl Shape {
    fn apply(self, t: f64) -> f64 {
        match self {
            Square => t * t,
            Cube => t * t * t,
            Root => t.sqrt(),
            Inv => t.recip(),
            Log => t.ln(),
            Exp => t.exp(),
            Sin => t.sin(),
            Cos => t.cos(),
            Tanh => t.tanh(),
            Atan => t.atan(),
        }
    }

    fn expr(self, t: Expr) -> Expr {
        match self {
            Square => t.powi(2),
            Cube => t.powi(3),
            Root => t.pow(&Expr::half()),
            Inv => t.powi(-1),
            Log => t.log(),
            Exp => t.exp(),
            Sin => t.sin(),
            Cos => t.cos(),
            Tanh => t.tanh(),
            Atan => t.atan(),
        }
    }

    fn range(self, t: Span) -> Option<Span> {
        match self {
            Root if t.0 < 0. => None,
            Log if t.0 <= 0. => None,
            Inv if t.0 <= 0. && t.1 >= 0. || t.0.abs().min(t.1.abs()) < 0.01 * t.peak() => None,
            Exp if t.peak() > 40. || t.1 - t.0 > 16. => None,
            Sin | Cos => (t.1 - t.0 <= 48. && t.peak() < 1e8).then_some(Span(-1., 1.)),
            Square if t.0 <= 0. && t.1 >= 0. => Some(Span(0., t.peak().powi(2))),
            _ => Some(Span::bounds(self.apply(t.0), self.apply(t.1))),
        }
    }
}

#[derive(Clone, Copy)]
enum Rule {
    Input(usize),
    Product(usize, usize),
    Sum(usize, usize, f64),
    Map(usize, Shape, f64, f64),
}

#[derive(Clone, Copy)]
struct Field {
    rule: Rule,
    span: Span,
    center: f64,
    norm: f64,
    cost: f64,
    penalty: f64,
}

struct Bank {
    n: usize,
    fields: Vec<Field>,
    data: Vec<f64>,
    axes: Vec<usize>,
}

fn standardize(z: &mut [f64]) -> Option<(f64, f64)> {
    let center = mean(z);
    for t in &mut *z {
        *t -= center;
    }
    let norm = dot(z, z).sqrt();
    if !(norm.is_finite() && norm > 1e-10 * center.abs()) {
        return None;
    }
    for t in z {
        *t /= norm;
    }
    Some((center, norm))
}

impl Bank {
    fn col(&self, i: usize) -> &[f64] {
        &self.data[i * self.n..(i + 1) * self.n]
    }

    fn raw(&self, i: usize) -> impl Iterator<Item = f64> + '_ {
        let f = self.fields[i];
        self.col(i).iter().map(move |t| t * f.norm + f.center)
    }

    fn expr(&self, i: usize) -> Expr {
        match self.fields[i].rule {
            Rule::Input(j) => Expr::sym(j),
            Rule::Product(a, b) => self.expr(a) * self.expr(b),
            Rule::Sum(a, b, k) => {
                if k > 0. {
                    self.expr(a) + self.expr(b)
                } else {
                    self.expr(a) - self.expr(b)
                }
            }
            Rule::Map(a, f, k, b) => {
                let z = self.expr(a);
                let t = if k == 1. {
                    z
                } else if k == -1. {
                    -z
                } else {
                    Expr::float(k) * z
                };
                f.expr(if b == 0. {
                    t
                } else if b == 1. {
                    t + Expr::one()
                } else {
                    t + Expr::float(b)
                })
            }
        }
    }

    fn linear(&self, ids: &[usize], w: &[f64], mut bias: f64) -> Expr {
        let terms = Expr::sum(ids.iter().zip(w).map(|(&i, &v)| {
            let f = self.fields[i];
            let scale = v / f.norm;
            bias -= scale * f.center;
            Expr::float(scale) * self.expr(i)
        }));
        Expr::float(bias) + terms
    }

    fn push(&mut self, rule: Rule, span: Span, cost: f64, z: &mut [f64]) -> Option<usize> {
        if !(span.peak() < 1e60) {
            return None;
        }
        let (center, norm) = standardize(z)?;
        let i = self.fields.len();
        self.data.extend_from_slice(z);
        let penalty = (2. * cost / self.n as f64).exp();
        self.fields.push(Field { rule, span, center, norm, cost, penalty });
        Some(i)
    }

    fn map(&mut self, i: usize, shape: Shape, k: f64, b: f64) -> Option<usize> {
        let f = self.fields[i];
        let span = shape.range(f.span.affine(k, b))?;
        let mut buf = [0.; ROWS];
        for (t, u) in buf.iter_mut().zip(self.raw(i)) {
            *t = shape.apply(k * u + b);
        }
        let cost = f.cost + 1. + f64::from(k != 1.) + f64::from(b != 0.);
        self.push(Rule::Map(i, shape, k, b), span, cost, &mut buf[..self.n])
    }

    fn join(&mut self, i: usize, j: usize, sum: Option<f64>) -> Option<usize> {
        let (a, b) = (self.fields[i], self.fields[j]);
        let mut buf = [0.; ROWS];
        let pairs = buf.iter_mut().zip(self.raw(i).zip(self.raw(j)));
        let (rule, span) = if let Some(k) = sum {
            for (t, (u, v)) in pairs {
                *t = u + k * v;
            }
            (Rule::Sum(i, j, k), a.span.plus(b.span.affine(k, 0.)))
        } else {
            for (t, (u, v)) in pairs {
                *t = u * v;
            }
            (Rule::Product(i, j), a.span.times(b.span))
        };
        self.push(rule, span, a.cost + b.cost + 1., &mut buf[..self.n])
    }

    fn links(&mut self, i: usize) {
        for f in [Root, Inv, Log, Exp, Sin, Cos, Tanh] {
            self.map(i, f, 1., 0.);
        }
        self.map(i, Exp, -1., 0.);
        for f in [Inv, Log, Root] {
            self.map(i, f, 1., 1.);
        }
    }

    fn compose(&mut self, u: usize, v: usize, y: &[f64]) {
        let Some(k) = self.join(u, v, Some(1.)) else { return };
        let start = self.fields.len();
        self.links(k);
        self.retain(start, y);
        if self.fields.len() == start && dot(self.col(k), y).abs() < 0.55 {
            self.fields.pop();
            self.data.truncate(k * self.n);
        }
    }

    fn retain(&mut self, start: usize, y: &[f64]) {
        let mut next = start;
        for i in start..self.fields.len() {
            if dot(self.col(i), y).abs() >= 0.55 {
                if next != i {
                    self.fields[next] = self.fields[i];
                    self.data.copy_within(i * self.n..(i + 1) * self.n, next * self.n);
                }
                next += 1;
            }
        }
        self.fields.truncate(next);
        self.data.truncate(next * self.n);
    }

    fn cross(&mut self, a: Range<usize>, b: Range<usize>, y: &[f64], nested: bool) {
        let start = self.fields.len();
        let base = self.fields[a.start].cost + self.fields[b.start].cost;
        for u in a.clone() {
            for v in b.clone() {
                if !nested && u == a.start && v == b.start {
                    continue;
                }
                let ops = self.fields[u].cost + self.fields[v].cost - base;
                let bare = u == a.start || v == b.start;
                if ops > 3.5 || (!bare && ops > 2.5) {
                    continue;
                }
                let Some(k) = self.join(u, v, None) else { continue };
                if !nested && bare && ops < 1.5 {
                    let after = self.fields.len();
                    self.links(k);
                    self.retain(after, y);
                    self.compose(u, v, y);
                }
            }
        }
        if nested {
            self.retain(start, y);
        }
    }

    fn pair(&mut self, factors: &[Range<usize>], a: usize, b: usize, y: &[f64]) {
        let (i, j) = (self.axes[a], self.axes[b]);
        self.cross(factors[a].clone(), factors[b].clone(), y, false);
        for op in [None, Some(1.), Some(-1.)] {
            let Some(k) = self.join(i, j, op) else { continue };
            self.links(k);
            let end = self.fields.len();
            for (c, range) in factors.iter().enumerate() {
                if c == a || c == b {
                    continue;
                }
                if op.is_none() {
                    self.compose(k, range.start, y);
                    self.cross(k..end, range.clone(), y, true);
                } else {
                    let start = self.fields.len();
                    for p in k + 1..end {
                        self.join(p, range.start, None);
                    }
                    self.retain(start, y);
                }
            }
        }
    }

    fn build(x: &Mat, y: &[f64]) -> Self {
        let n = x.rows();
        let mut bank = Self { n, fields: Vec::new(), data: Vec::new(), axes: Vec::new() };
        let mut factors = Vec::new();
        let mut squares = Vec::new();
        for j in 0..x.cols() {
            let mut raw = x.col(j);
            let (lo, hi) = raw.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
            let pad = (hi - lo) * 0.1;
            let span = Span(if lo > 0. { (lo - pad).max(lo / 2.) } else { lo - pad }, if hi < 0. { (hi + pad).min(hi / 2.) } else { hi + pad });
            let Some(i) = bank.push(Rule::Input(j), span, (x.cols() as f64).ln(), &mut raw) else { continue };
            bank.axes.push(i);
            bank.links(i);
            if hi < 0. {
                bank.map(i, Root, -1., 0.);
                bank.map(i, Log, -1., 0.);
            }
            bank.map(i, Cube, 1., 0.);
            bank.map(i, Atan, 1., 0.);
            let sq = bank.map(i, Square, 1., 0.);
            squares.push(sq);
            if let Some(s) = sq {
                bank.links(s);
                bank.map(s, Inv, 1., bank.fields[s].center);
            }
            for k in [2., 3., std::f64::consts::TAU / (hi - lo)] {
                for f in [Sin, Cos] {
                    bank.map(i, f, k, 0.);
                }
            }
            factors.push(i..bank.fields.len());
        }
        for a in 0..bank.axes.len() {
            for b in 0..a {
                bank.pair(&factors, a, b, y);
                if let (Some(u), Some(v)) = (squares[a], squares[b])
                    && let Some(k) = bank.join(u, v, Some(1.))
                {
                    bank.links(k);
                }
            }
        }
        bank
    }
}

struct Fit {
    ids: Vec<usize>,
    weights: Vec<f64>,
    q: Mat,
    residual: Vec<f64>,
    loss: f64,
    score: f64,
}

fn press(q: &Mat, residual: &[f64]) -> f64 {
    let intercept = 1. / residual.len() as f64;
    let mut total = 0.;
    for (i, &r) in residual.iter().enumerate() {
        let h = q.row_iter().fold(intercept, |s, row| s + row[i] * row[i]);
        if h >= 0.95 {
            return f64::INFINITY;
        }
        total += (r / (1. - h)).powi(2);
    }
    total
}

impl Bank {
    fn fit(&self, y: &[f64], ids: &[usize]) -> Option<Fit> {
        let p = ids.len();
        let mut r = [[0.; TERMS]; TERMS];
        let mut q = Mat::zeros(p, self.n);
        let mut residual = y.to_vec();
        let mut weights = Vec::with_capacity(p);
        let mut cost = 0.;
        for (j, &id) in ids.iter().enumerate() {
            let (previous, current) = q.as_mut_slice().split_at_mut(j * self.n);
            let col = &mut current[..self.n];
            col.copy_from_slice(self.col(id));
            for (k, u) in previous.chunks_exact(self.n).enumerate() {
                r[k][j] = dot(col, u);
                axpy(-r[k][j], u, col);
            }
            r[j][j] = dot(col, col).sqrt();
            if r[j][j] < 0.05 {
                return None;
            }
            for x in &mut *col {
                *x /= r[j][j];
            }
            let w = dot(&residual, col);
            axpy(-w, col, &mut residual);
            weights.push(w);
            cost += LITERAL + self.fields[id].cost;
        }
        for j in (0..p).rev() {
            weights[j] = (weights[j] - dot(&r[j][j + 1..p], &weights[j + 1..])) / r[j][j];
        }
        let loss = dot(&residual, &residual);
        let score = 0.5 * self.n as f64 * press(&q, &residual).max(1e-24).ln() + cost;
        Some(Fit { ids: ids.to_vec(), weights, q, residual, loss, score })
    }

    fn extend(&self, base: &Fit, y: &[f64]) -> Option<Fit> {
        let mut top = [(f64::INFINITY, 0); 6];
        for (i, z) in self.data.chunks_exact(self.n).enumerate() {
            let corr = dot(&base.residual, z);
            let den = base.q.row_iter().fold(1., |d, q| d - dot(q, z).powi(2));
            if den < 0.0025 {
                continue;
            }
            let key = (base.loss - corr * corr / den) * self.fields[i].penalty;
            if key < top[top.len() - 1].0 {
                let pos = top.partition_point(|t| t.0 <= key);
                top[pos..].rotate_right(1);
                top[pos] = (key, i);
            }
        }
        let mut ids = base.ids.clone();
        ids.push(0);
        top.into_iter()
            .take_while(|t| t.0.is_finite())
            .filter_map(|(_, i)| {
                ids[base.ids.len()] = i;
                self.fit(y, &ids)
            })
            .min_by(|a, b| a.score.total_cmp(&b.score))
    }

    fn short_pair(&self, y: &[f64]) -> Option<[usize; 2]> {
        let mut atoms = Vec::<(usize, f64)>::new();
        let mut best = f64::INFINITY;
        let mut ids = None;
        for (i, field) in self.fields.iter().enumerate() {
            let simple = match field.rule {
                Rule::Input(_) => true,
                Rule::Map(j, _, _, _) => matches!(self.fields[j].rule, Rule::Input(_)),
                Rule::Product(u, v) => self.axes.contains(&u) && self.axes.contains(&v),
                Rule::Sum(..) => false,
            };
            if !simple {
                continue;
            }
            let a = dot(y, self.col(i));
            for &(j, b) in &atoms {
                let c = dot(self.col(i), self.col(j));
                let den = 1. - c * c;
                if den > 0.0025 {
                    let key = (1. - a * a - (b - a * c).powi(2) / den) * field.penalty * self.fields[j].penalty;
                    if key < best {
                        best = key;
                        ids = Some([j, i]);
                    }
                }
            }
            atoms.push((i, a));
        }
        ids
    }

    fn exchange(&self, mut fit: Fit, y: &[f64]) -> Fit {
        for _ in 0..fit.ids.len() {
            if fit.ids.is_empty() {
                break;
            }
            let mut ids = fit.ids.clone();
            ids.remove(0);
            let Some(rest) = self.fit(y, &ids) else { break };
            if let Some(next) = self.extend(&rest, y)
                && next.score < fit.score.min(rest.score)
            {
                fit = next;
            } else if rest.score < fit.score {
                fit = rest;
            } else {
                fit.ids.rotate_left(1);
                fit.weights.rotate_left(1);
            }
        }
        fit
    }

    fn pursuit(&self, y: &[f64], pair: Option<[usize; 2]>) -> Option<Fit> {
        let mut fit = self.fit(y, &[])?;
        if let Some(single) = self.extend(&fit, y)
            && single.score < fit.score
        {
            fit = single;
        }
        if let Some(pair) = pair.and_then(|ids| self.fit(y, &ids))
            && pair.score < fit.score
        {
            fit = self.exchange(pair, y);
        }
        for _ in fit.ids.len()..TERMS.min(self.n / 5) {
            let Some(mut next) = self.extend(&fit, y) else { break };
            if next.ids.len() > 1 {
                next = self.exchange(next, y);
            }
            if next.score >= fit.score {
                break;
            }
            fit = next;
        }
        if self.axes.len() > 1
            && let Some(linear) = self.fit(y, &self.axes)
        {
            let alt = self.exchange(linear, y);
            if alt.score < fit.score {
                fit = alt;
            }
        }
        Some(fit)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(24..=ROWS).contains(&y.len()) || !(1..=6).contains(&x.cols()) || x.rows() != y.len() || !x.is_finite() {
        return None;
    }
    let mut target = y.to_vec();
    let (bias, scale) = standardize(&mut target)?;
    let bank = Bank::build(x, &target);
    if bank.axes.is_empty() {
        return None;
    }
    let pair = bank.short_pair(&target);
    let mut fit = bank.pursuit(&target, pair)?;
    let mut best = fit.score.min(-0.5 * y.len() as f64);
    if let Some(expr) = bank.project(&target, &fit, pair.as_ref().map_or(&[], |p| p.as_slice()), &mut best) {
        return Some(Expr::float(bias) + Expr::float(scale) * expr);
    }
    if fit.score > best {
        return None;
    }
    for w in &mut fit.weights {
        *w *= scale;
    }
    Some(bank.linear(&fit.ids, &fit.weights, bias))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};

    fn signed_panel(f: impl Fn(f64, f64, f64) -> f64) {
        let x = Mat::from_fn(81, 4, |i, j| match j {
            0 => (i % 7) as f64 / 2. - 1.5,
            1 => ((11 * i) % 23) as f64 / 6. - 11. / 6.,
            2 => ((13 * i) % 31) as f64 / 8. - 15. / 8.,
            _ => 1.,
        });
        let mut y: Vec<_> = x.row_iter().map(|r| f(r[0], r[1], r[2])).collect();
        for (i, t) in y[..48].iter_mut().enumerate() {
            *t += 0.012 * (i as f64 * 1.35).sin();
        }
        let formula = propose(&x.slice_rows(0, 48), &y[..48]).unwrap();
        let predicted = values(&formula, &x.slice_rows(48, 81));
        assert!(fvu(&predicted, &y[48..]).unwrap() < 0.001, "{formula}");
    }

    #[test]
    fn signed_gain_across_carrier_zeros() {
        signed_panel(|x, y, z| 1.2 * x * y / (1. + z * z));
    }

    #[test]
    fn shifted_wave_on_a_product() {
        signed_panel(|x, y, _| -1.6 * (2.7 * x * y + 0.41).sin());
    }
}
