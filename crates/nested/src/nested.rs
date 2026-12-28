use std::f64::consts::PI;

use eqfind_core::constants::coefficient;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{
    LinAlgError, all_finite, argmax, dot, lstsq, max_abs, ptp, qr, qr_r, solve_triangular, solve_triangular_mat, std, sub, svd, svdvals,
};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;

use crate::support::{bounds, norm, reject};

type Sink<'a> = dyn FnMut(Expr) -> bool + 'a;

type Search = Result<bool, LinAlgError>;

fn constant(c: f64) -> Expr {
    if let Some(value) = coefficient(c) {
        return value;
    }
    for k in [-2i32, -1, 1, 2] {
        if let Some(value) = coefficient(c - f64::from(k) * PI / 2.) {
            return value + Expr::rat(i128::from(k), 2) * Expr::pi();
        }
    }
    Expr::float(c)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Chart {
    Identity,
    Log { negative: bool },
    Reciprocal,
    Root { negative: bool },
    Square { negative: bool },
    Acos,
    Asin,
    Exp,
    Atan,
    Cbrt,
}

impl Chart {
    fn of(y: &[f64]) -> Vec<Chart> {
        let (lo, hi) = bounds(y);
        let mut charts = vec![Chart::Identity];
        if lo > 0. || hi < 0. {
            let negative = lo <= 0.;
            charts.extend([Chart::Log { negative }, Chart::Reciprocal, Chart::Root { negative }, Chart::Square { negative }]);
        }
        if lo >= -1. && hi <= 1. {
            charts.extend([Chart::Acos, Chart::Asin]);
        }
        if lo.abs().max(hi.abs()) < 80. {
            charts.push(Chart::Exp);
        }
        charts.extend([Chart::Atan, Chart::Cbrt]);
        charts
    }

    fn apply(self, y: &[f64]) -> Vec<f64> {
        let f: fn(f64) -> f64 = match self {
            Chart::Identity => |v| v,
            Chart::Log { .. } => |v| v.abs().ln(),
            Chart::Reciprocal => |v| 1. / v,
            Chart::Root { .. } => |v| v.abs().sqrt(),
            Chart::Square { .. } => |v| v * v,
            Chart::Acos => f64::acos,
            Chart::Asin => f64::asin,
            Chart::Exp => f64::exp,
            Chart::Atan => f64::atan,
            Chart::Cbrt => f64::cbrt,
        };
        y.iter().map(|&v| f(v)).collect()
    }

    fn invert(self, u: Expr) -> Expr {
        let signed = |negative: bool, e: Expr| if negative { -e } else { e };
        match self {
            Chart::Identity => u,
            Chart::Log { negative } => signed(negative, u.exp()),
            Chart::Reciprocal => u.recip(),
            Chart::Root { negative } => signed(negative, u.powi(2)),
            Chart::Square { negative } => signed(negative, u.sqrt()),
            Chart::Acos => u.cos(),
            Chart::Asin => u.sin(),
            Chart::Exp => u.log(),
            Chart::Atan => u.tan(),
            Chart::Cbrt => u.powi(3),
        }
    }
}

enum Solver {
    Triangular(Mat),
    Truncated(Mat),
}

fn inverse_norm(r: &Mat) -> f64 {
    solve_triangular_mat(r, &Mat::identity(r.rows()), false, false).map_or(f64::INFINITY, |inverse| inverse.norm())
}

fn pseudo_inverse(r: &Mat, rcond: f64) -> Result<Mat, LinAlgError> {
    let factor = svd(r)?;
    let floor = rcond * factor.s.first().copied().unwrap_or(0.);
    let (rows, cols) = r.shape();
    let mut inverse = Mat::zeros(cols, rows);
    for (k, &s) in factor.s.iter().enumerate().filter(|(_, s)| **s > floor) {
        for i in 0..cols {
            let scaled = factor.vt[(k, i)] / s;
            for (j, out) in inverse.row_mut(i).iter_mut().enumerate() {
                *out += scaled * factor.u[(j, k)];
            }
        }
    }
    Ok(inverse)
}

struct Basis {
    symbols: Vec<Expr>,
    design: Mat,
    q: Mat,
    span: Mat,
    solver: Solver,
    powers: Vec<Vec<usize>>,
    lengths: Vec<f64>,
}

impl Basis {
    fn new(x: &Mat) -> Result<Basis, LinAlgError> {
        let (n, d) = x.shape();
        let limit = 66.min(n / 2);
        let mut terms: Vec<Vec<usize>> = vec![Vec::new()];
        for degree in 1..6 {
            let block = combinations_with_replacement(d, degree);
            if terms.len() + block.len() > limit {
                let mixed: Vec<Vec<usize>> = block.into_iter().filter(|t| t.windows(2).all(|w| w[0] != w[1])).collect();
                if terms.len() + mixed.len() <= limit {
                    terms.extend(mixed);
                }
                break;
            }
            terms.extend(block);
        }
        let a = Mat::from_fn(n, terms.len(), |i, j| terms[j].iter().map(|&c| x[(i, c)]).product());
        let scale = a.col_norms();
        let mut keep: Vec<usize> = (0..terms.len()).filter(|&j| scale[j] > 0. && scale[j].is_finite()).collect();
        let (design, q, r) = loop {
            let design = Mat::from_fn(n, keep.len(), |i, j| a[(i, keep[j])] / scale[keep[j]]);
            let (q, r) = qr(&design);
            let independent: Vec<bool> = (0..keep.len()).map(|j| r[(j, j)].abs() > 1e-8).collect();
            if independent.iter().all(|&b| b) {
                break (design, q, r);
            }
            keep = keep.iter().zip(&independent).filter(|(_, b)| **b).map(|(&j, _)| j).collect();
        };
        let negligible = !(r.norm() * inverse_norm(&r) < 5e11) && {
            let values = svdvals(&r)?;
            values.last().is_some_and(|s| *s <= 1e-12 * values[0])
        };
        let solver = if negligible { Solver::Truncated(pseudo_inverse(&r, 1e-12)?) } else { Solver::Triangular(r) };
        Ok(Basis {
            symbols: Expr::inputs(d),
            design,
            span: q.t(),
            q,
            solver,
            powers: keep.iter().map(|&j| terms[j].clone()).collect(),
            lengths: keep.iter().map(|&j| scale[j]).collect(),
        })
    }

    fn polynomial(&self, w: &[f64], norm: f64) -> Expr {
        Expr::sum(
            w.iter()
                .enumerate()
                .filter(|(_, v)| v.abs() > 1e-10 * norm)
                .map(|(j, &v)| constant(v / self.lengths[j]) * Expr::product(self.powers[j].iter().map(|&k| self.symbols[k].clone()))),
        )
    }

    fn up_to(&self, k: usize) -> usize {
        self.powers.iter().filter(|p| p.len() <= k).count()
    }

    fn reject(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; v.len()];
        reject(&self.span, v, &mut out);
        out
    }

    fn reject_columns(&self, columns: &Mat) -> Mat {
        let mut out = self.q.matmul(&self.span.matmul(columns));
        for (inside, v) in out.as_mut_slice().iter_mut().zip(columns.as_slice()) {
            *inside = v - *inside;
        }
        out
    }

    fn fit(&self, target: &[f64]) -> Result<Vec<f64>, LinAlgError> {
        let along = self.span.matvec(target);
        match &self.solver {
            Solver::Triangular(r) => solve_triangular(r, &along, false, false),
            Solver::Truncated(inverse) => Ok(inverse.matvec(&along)),
        }
    }
}

fn implicit(w: &[f64], basis: &Basis, sink: &mut Sink) -> Search {
    let a = &basis.design;
    let (n, p) = a.shape();
    let mut cols = basis.up_to(2);
    if (cols + p) as i64 > n as i64 - 6 {
        cols = basis.up_to(1);
    }
    let mut lifted = Mat::from_fn(n, cols + 1, |i, j| w[i] * if j < cols { a[(i, j)] } else { w[i] });
    let mut lengths = lifted.col_norms();
    let size = lengths[cols];
    lengths[cols] = 1.;
    if !lengths.iter().all(|l| *l > 0. && l.is_finite()) {
        return Ok(false);
    }
    for i in 0..n {
        for (v, l) in lifted.row_mut(i).iter_mut().zip(&lengths) {
            *v /= l;
        }
    }
    let outside = basis.reject_columns(&lifted);
    let r = qr_r(&outside);
    let leading = Mat::from_fn(cols, cols, |i, j| r[(i, j)]);
    let reach = inverse_norm(&leading);
    let degenerate = if 1. / reach >= 4e-10 {
        false
    } else if (cols as f64).sqrt() / reach <= 1e-10 {
        true
    } else {
        svdvals(&leading)?.last().is_some_and(|s| *s < 2e-10)
    };
    if degenerate {
        for k in [1, 2] {
            let width = cols.min(basis.up_to(k));
            let part = svd(&Mat::from_fn(width, width, |i, j| r[(i, j)]))?;
            let Some(&last) = part.s.last() else { continue };
            if last > 2e-10 {
                continue;
            }
            let mut den: Vec<f64> = part.vt.row(part.vt.rows() - 1).iter().zip(&lengths).map(|(v, l)| v / l).collect();
            let natural: Vec<f64> = den.iter().zip(&basis.lengths).map(|(v, s)| (v / s).abs()).collect();
            let pivot = den[argmax(&natural)] / basis.lengths[argmax(&natural)];
            den.iter_mut().for_each(|v| *v /= pivot);
            let target: Vec<f64> = (0..n).map(|i| w[i] * dot(&a.row(i)[..width], &den)).collect();
            let beta = basis.fit(&target)?;
            return Ok(sink(basis.polynomial(&beta, norm(&target)) / basis.polynomial(&den, norm(&den))));
        }
        return Ok(false);
    }
    let spread = norm(&outside.col(cols));
    if spread < 1e-11 * size {
        return Ok(false);
    }
    let along: Vec<f64> = (0..cols).map(|i| r[(i, cols)]).collect();
    let center = solve_triangular(&leading, &along, false, false)?;
    let defect: Vec<f64> = outside.row_iter().map(|row| dot(&row[..cols], &center) - row[cols]).collect();
    if norm(&defect) > 1e-9 * spread {
        return Ok(false);
    }
    let rest: Vec<f64> = lifted.row_iter().map(|row| row[cols] - dot(&row[..cols], &center)).collect();
    let b = basis.fit(&rest)?;
    let half: Vec<f64> = center.iter().zip(&lengths).map(|(c, l)| 0.5 * c / l).collect();
    let center = basis.polynomial(&half, norm(w));
    let square = (center.powi(2) + basis.polynomial(&b, size)).expand();
    if square.is_constant() {
        return Ok(false);
    }
    let root = square.sqrt();
    Ok(sink(&center + &root) || sink(center - root))
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    Sqrt,
    Log,
    Exp,
    Sin,
    Cos,
    Reciprocal,
}

const OPS: [Op; 6] = [Op::Sqrt, Op::Log, Op::Exp, Op::Sin, Op::Cos, Op::Reciprocal];

impl Op {
    fn value(self, x: f64) -> f64 {
        match self {
            Op::Sqrt => x.sqrt(),
            Op::Log => x.ln(),
            Op::Exp => x.exp(),
            Op::Sin => x.sin(),
            Op::Cos => x.cos(),
            Op::Reciprocal => 1. / x,
        }
    }

    fn expr(self, e: &Expr) -> Expr {
        match self {
            Op::Sqrt => e.sqrt(),
            Op::Log => e.log(),
            Op::Exp => e.exp(),
            Op::Sin => e.sin(),
            Op::Cos => e.cos(),
            Op::Reciprocal => e.recip(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Inner {
    Input(usize),
    Sum(usize, usize),
    Difference(usize, usize),
    Product(usize, usize),
    Ratio(usize, usize),
    Squares(usize, usize),
}

impl Inner {
    fn expr(self, s: &[Expr]) -> Expr {
        match self {
            Inner::Input(i) => s[i].clone(),
            Inner::Sum(i, j) => &s[i] + &s[j],
            Inner::Difference(i, j) => &s[i] - &s[j],
            Inner::Product(i, j) => &s[i] * &s[j],
            Inner::Ratio(i, j) => &s[i] / &s[j],
            Inner::Squares(i, j) => &s[i] * &s[i] + &s[j] * &s[j],
        }
    }
}

type Combine = fn(f64, f64) -> f64;

#[derive(Clone, Copy, Debug)]
enum Feature {
    Plain(Inner, Op),
    Nested(Inner, Op, Op),
    Scaled(usize, Op, usize),
}

impl Feature {
    fn expr(self, s: &[Expr]) -> Expr {
        match self {
            Feature::Plain(inner, op) => op.expr(&inner.expr(s)),
            Feature::Nested(inner, op, outer) => outer.expr(&op.expr(&inner.expr(s))),
            Feature::Scaled(i, op, j) => &s[j] * op.expr(&s[i]),
        }
    }
}

fn features(x: &Mat) -> (Vec<Feature>, Mat) {
    let (n, d) = x.shape();
    let cols = x.columns();
    let mut kinds: Vec<Feature> = Vec::new();
    let mut data: Vec<f64> = Vec::new();
    let mut u = vec![0.; n];
    let mut value = vec![0.; n];
    for i in 0..d {
        let xi = &cols[i];
        for op in OPS {
            u.iter_mut().zip(xi).for_each(|(o, &v)| *o = op.value(v));
            kinds.push(Feature::Plain(Inner::Input(i), op));
            data.extend_from_slice(&u);
            for outer in OPS {
                kinds.push(Feature::Nested(Inner::Input(i), op, outer));
                data.extend(u.iter().map(|&v| outer.value(v)));
            }
            for (j, xj) in cols.iter().enumerate() {
                kinds.push(Feature::Scaled(i, op, j));
                data.extend(u.iter().zip(xj).map(|(a, b)| a * b));
            }
        }
        for (j, xj) in cols.iter().enumerate().take(i) {
            let pairs: [(Inner, Combine); 6] = [
                (Inner::Sum(i, j), |a, b| a + b),
                (Inner::Difference(i, j), |a, b| a - b),
                (Inner::Product(i, j), |a, b| a * b),
                (Inner::Ratio(i, j), |a, b| a / b),
                (Inner::Ratio(j, i), |a, b| b / a),
                (Inner::Squares(i, j), |a, b| a * a + b * b),
            ];
            for (inner, combine) in pairs {
                u.iter_mut().zip(xi.iter().zip(xj)).for_each(|(o, (&a, &b))| *o = combine(a, b));
                for op in OPS {
                    value.iter_mut().zip(&u).for_each(|(o, &v)| *o = op.value(v));
                    kinds.push(Feature::Plain(inner, op));
                    data.extend_from_slice(&value);
                    if d <= 4 && matches!(op, Op::Log | Op::Sqrt) {
                        for outer in [Op::Exp, Op::Sin, Op::Cos] {
                            kinds.push(Feature::Nested(inner, op, outer));
                            data.extend(value.iter().map(|&v| outer.value(v)));
                        }
                    }
                }
            }
        }
    }
    let rows = kinds.len();
    (kinds, Mat::from_vec(rows, n, data))
}

fn product(x: &Mat, y: &[f64], sink: &mut Sink) -> Search {
    let (n, d) = x.shape();
    if x.as_slice().contains(&0.) || y.contains(&0.) {
        return Ok(false);
    }
    let symbols = Expr::inputs(d);
    let log_y: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
    for width in [d, 2 * d] {
        if n < 2 * (width + 1) {
            continue;
        }
        let data = Mat::from_fn(n, width, |i, j| if j < d { x[(i, j)].abs().ln() } else { x[(i, j - d)] });
        let scale = data.col_norms();
        if !scale.iter().all(|s| *s > 0. && s.is_finite()) {
            continue;
        }
        let a = Mat::from_fn(n, width + 1, |i, j| if j == 0 { 1. } else { data[(i, j - 1)] / scale[j - 1] });
        let beta = lstsq(&a, &log_y, Some(1e-12))?.x;
        if beta[0].abs() > 300. || max_abs(&sub(&a.matvec(&beta), &log_y)) > 1e-9 {
            continue;
        }
        let coeff: Vec<Expr> = beta[1..].iter().zip(&scale).map(|(&v, &s)| if v.abs() > 1e-10 { constant(v / s) } else { Expr::zero() }).collect();
        let index = Expr::sum(coeff[d..].iter().zip(&symbols).map(|(c, t)| c * t));
        let mut expr = constant(beta[0].exp()) * index.exp();
        for (i, t) in symbols.iter().enumerate() {
            let power = &coeff[i];
            let integer = power.as_rat().is_some_and(|r| r.is_integer());
            let base = if integer || x.col_iter(i).all(|v| v > 0.) { t.clone() } else { t.abs() };
            expr = expr * base.pow(power);
        }
        if sink(expr.clone()) || sink(-expr) {
            return Ok(true);
        }
    }
    Ok(false)
}

struct Output {
    w: Vec<f64>,
    chart: Chart,
    residual: Vec<f64>,
}

fn explicit(basis: &Basis, y: &[f64], sink: &mut Sink) -> Result<Option<Vec<Output>>, LinAlgError> {
    let mut outputs = Vec::new();
    for chart in Chart::of(y) {
        let w = chart.apply(y);
        let size = norm(&w);
        if !(0. < size && size < 1e70) || ptp(&w) < 1e-10 * size {
            continue;
        }
        let residual = basis.reject(&w);
        if norm(&residual) < 1e-10 * size {
            let beta = basis.fit(&w)?;
            if sink(chart.invert(basis.polynomial(&beta, size))) {
                return Ok(None);
            }
            continue;
        }
        let links: Vec<Chart> = Chart::of(&w).into_iter().skip(1).collect();
        let inner: Vec<Vec<f64>> = links.iter().map(|link| link.apply(&w)).collect();
        let error = basis.reject_columns(&Mat::from_cols(&inner)).col_norms();
        for ((link, t), error) in links.iter().zip(&inner).zip(error) {
            let length = norm(t);
            if !(length > 0. && length.is_finite() && error < 1e-10 * length) || ptp(t) < 1e-9 * length {
                continue;
            }
            let beta = basis.fit(t)?;
            if sink(chart.invert(link.invert(basis.polynomial(&beta, length)))) {
                return Ok(None);
            }
        }
        if implicit(&w, basis, &mut |hidden| sink(chart.invert(hidden)))? {
            return Ok(None);
        }
        outputs.push(Output { w, chart, residual });
    }
    Ok(Some(outputs))
}

struct Screen {
    probe: Vec<f64>,
    size: f64,
    directions: Vec<(Vec<f64>, f64)>,
}

impl Screen {
    fn new(basis: &Basis, directions: &[Vec<f64>]) -> Option<Screen> {
        let noise = Generator::new(0x5eed).standard_normal_vec(basis.span.cols());
        let probe = basis.reject(&noise);
        let size = norm(&probe);
        if size <= 0.1 * norm(&noise) {
            return None;
        }
        let directions = directions
            .iter()
            .map(|direction| {
                let outside = basis.reject(direction);
                let along = dot(&outside, &probe);
                (outside, along)
            })
            .collect();
        Some(Screen { probe, size, directions })
    }

    fn admits(&self, feature: &[f64], size: f64, open: impl Fn(usize) -> bool) -> bool {
        let seen = dot(feature, &self.probe);
        let slack = 1e-10 * size * self.size;
        self.directions.iter().enumerate().any(|(k, (direction, along))| {
            open(k) && {
                let b = dot(feature, direction);
                !((seen - b * along).abs() > 2e-5 * b.abs() * self.size + slack)
            }
        })
    }
}

fn aligned(basis: &Basis, outputs: &[Output], values: &Mat, screened: bool) -> Vec<Vec<usize>> {
    let directions: Vec<Vec<f64>> = outputs
        .iter()
        .map(|output| {
            let length = norm(&output.residual);
            output.residual.iter().map(|v| v / length).collect()
        })
        .collect();
    let screen = if screened { Screen::new(basis, &directions) } else { None };
    let mut hits: Vec<Vec<usize>> = vec![Vec::new(); outputs.len()];
    let mut outside = vec![0.; values.cols()];
    for (j, feature) in values.row_iter().enumerate() {
        let size = norm(feature);
        if !(size > 0. && size.is_finite()) {
            continue;
        }
        if let Some(screen) = &screen
            && !screen.admits(feature, size, |k| hits[k].len() < 5)
        {
            continue;
        }
        reject(&basis.span, feature, &mut outside);
        let length = norm(&outside);
        if !(length > 1e-9 * size) {
            continue;
        }
        for (direction, found) in directions.iter().zip(&mut hits) {
            if found.len() < 5 && (dot(&outside, direction) / length).abs() > 1. - 1e-11 {
                found.push(j);
            }
        }
    }
    hits
}

fn search(x: &Mat, y: &[f64], sink: &mut Sink) -> Search {
    if product(x, y, sink)? {
        return Ok(true);
    }
    let basis = Basis::new(x)?;
    let Some(outputs) = explicit(&basis, y, sink)? else { return Ok(true) };
    if outputs.is_empty() {
        return Ok(false);
    }
    let (kinds, values) = features(x);
    let hits = aligned(&basis, &outputs, &values, true);
    let width = basis.design.cols();
    for (Output { w, chart, .. }, hits) in outputs.iter().zip(&hits) {
        let scale = norm(w);
        for &j in hits {
            let size = norm(values.row(j));
            let feature: Vec<f64> = values.row(j).iter().map(|v| v / size).collect();
            let design = Mat::hstack(&[&basis.design, &Mat::from_cols(&[&feature])]);
            let mut beta = lstsq(&design, w, Some(1e-12))?.x;
            if !(norm(&sub(&design.matvec(&beta), w)) <= 1e-10 * scale) {
                continue;
            }
            let active: Vec<usize> = (0..=width).filter(|&k| beta[k].abs() > 1e-8 * scale).collect();
            if active.last() == Some(&width) && active.len() <= width {
                let refit = lstsq(&design.select_cols(&active), w, Some(1e-12))?.x;
                beta.fill(0.);
                for (&k, v) in active.iter().zip(refit) {
                    beta[k] = v;
                }
            }
            let hidden = basis.polynomial(&beta[..width], scale) + constant(beta[width] / size) * kinds[j].expr(&basis.symbols);
            if sink(chart.invert(hidden)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn graphs(x: &Mat, y: &[f64], sink: &mut Sink) -> bool {
    !y.is_empty() && search(x, y, sink).unwrap_or(false)
}

pub fn recover(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    let cols = Columns::new(x);
    let tolerance = 1e-9 * std(y);
    let mut found = None;
    let mut sink = |expr: Expr| {
        if expr.is_constant() || expr.has_special() {
            return false;
        }
        let pred = cols.eval(&expr);
        let hit = all_finite(&pred) && pred.iter().zip(y).all(|(p, v)| (p - v).abs() <= tolerance);
        if hit {
            found = Some(expr);
        }
        hit
    };
    if n > 112 {
        let rows = Generator::new(952).choice(n, 112, false);
        let target: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
        graphs(&x.select_rows(&rows), &target, &mut sink);
    } else {
        graphs(x, y, &mut sink);
    }
    found
}

#[cfg(test)]
mod tests {
    use eqfind_core::corpus::Suite;

    use super::*;

    #[test]
    fn screening_keeps_every_aligned_feature() {
        let (mut tables, mut with_hits) = (0, 0);
        for name in ["blind-tensor", "blind-dev", "feynman", "livermore2-sat1", "phybench-sat1"] {
            let suite = Suite::load(name).unwrap();
            for index in 0..suite.len() {
                let table = suite.problem(index);
                let rows: Vec<usize> = if table.y.len() > 112 { Generator::new(952).choice(table.y.len(), 112, false) } else { (0..table.y.len()).collect() };
                let x = table.x.select_rows(&rows);
                let y: Vec<f64> = rows.iter().map(|&i| table.y[i]).collect();
                let Ok(basis) = Basis::new(&x) else { continue };
                let Ok(Some(outputs)) = explicit(&basis, &y, &mut |_| false) else { continue };
                if outputs.is_empty() {
                    continue;
                }
                let (_, values) = features(&x);
                let full = aligned(&basis, &outputs, &values, false);
                assert_eq!(aligned(&basis, &outputs, &values, true), full, "{name} {}", table.meta.id);
                tables += 1;
                with_hits += usize::from(full.iter().any(|hits| !hits.is_empty()));
            }
        }
        assert!(tables > 300 && with_hits > 20, "{tables} tables, {with_hits} with aligned features");
    }
}
