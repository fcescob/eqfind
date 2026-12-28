mod frame;
mod letters;
mod solve;

use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

use eqfind_core::linalg::{self, argmax, argsort, mean, ptp};
use eqfind_core::{Columns, Expr, Mat, Sym};
use eqfind_differential::number;

use frame::{column_means, features, frame, norm2, profile, terms};
pub(crate) use letters::Kind;
use letters::{Letter, image};
use solve::{Chart, Trial, solve};

use crate::observables::{monomials, words};
use crate::tower::{Diagnostic, Tower, letter};

#[derive(Clone, Debug)]
struct Proposal {
    merit: f64,
    letter: Arc<Letter>,
}

struct Axes {
    center: Vec<f64>,
    directions: Mat,
    images: Mat,
}

fn axes(z: &Mat, t: &[f64], degree: usize) -> Option<Axes> {
    let block = if degree == 1 {
        z.clone()
    } else {
        let all = monomials(z, 2);
        Mat::from_fn(all.rows(), all.cols() - 1, |i, j| all[(i, j + 1)])
    };
    let (n, width) = block.shape();
    let center = column_means(&block);
    let h = Mat::from_fn(n, width, |i, j| block[(i, j)] - center[j]);
    let mut radii = vec![0f64; width];
    for row in h.row_iter() {
        for (r, &v) in radii.iter_mut().zip(row) {
            *r = r.max(v.abs());
        }
    }
    if radii.iter().fold(f64::INFINITY, |m, &v| m.min(v)) < 1e-10 || n < width + 16 {
        return None;
    }
    let a = Mat::from_fn(n, width, |i, j| h[(i, j)] / radii[j]);
    let slope = linalg::lstsq(&a, t, Some(1e-9)).ok()?.x;
    let unit = |i: usize, j: usize, sign: f64| {
        let mut row = vec![0.; width];
        row[i] = 1.;
        row[j] += sign;
        row
    };
    let mut starts: Vec<Vec<f64>> = (0..width).map(|i| unit(i, i, 0.)).collect();
    starts.push(slope);
    if degree == 1 {
        let weighted = Mat::from_fn(n, width, |i, j| a[(i, j)] * t[i]);
        let (values, vectors) = linalg::eigh(&weighted.t_matmul(&a)).ok()?;
        let magnitude: Vec<f64> = values.iter().map(|v| -v.abs()).collect();
        for &i in argsort(&magnitude).iter().take(3) {
            starts.push(vectors.col(i));
        }
        for sign in [1., -1.] {
            for i in 0..width {
                for j in i + 1..width {
                    starts.push(unit(i, j, sign));
                }
            }
        }
    }
    let d = Mat::from_fn(starts.len(), width, |i, j| starts[i][j] / radii[j]);
    let images = h.matmul(&d.t());
    let mut size = vec![0f64; starts.len()];
    for row in images.row_iter() {
        for (s, &v) in size.iter_mut().zip(row) {
            *s = s.max(v.abs());
        }
    }
    let keep: Vec<usize> = (0..starts.len()).filter(|&i| size[i] > 1e-10).collect();
    Some(Axes {
        center,
        directions: Mat::from_fn(keep.len(), width, |i, j| d[(keep[i], j)] / size[keep[i]]),
        images: Mat::from_fn(n, keep.len(), |i, j| images[(i, keep[j])] / size[keep[j]]),
    })
}

const RULES: [(Kind, &[f64], &[f64]); 10] = [
    (Kind::Sin, &[1.4, 3.8], &[0., FRAC_PI_2]),
    (Kind::Exp, &[-1., 1.], &[0.]),
    (Kind::Log, &[-0.75, 0.75], &[0.]),
    (Kind::Sqrt, &[-0.8, 0.8], &[0.]),
    (Kind::Inv, &[-0.7, 0.7], &[0.]),
    (Kind::Tanh, &[1.6], &[0.]),
    (Kind::Atan, &[1.8], &[0.]),
    (Kind::Lognorm, &[1.5], &[0.]),
    (Kind::Norm, &[2.], &[0.]),
    (Kind::Asinh, &[2.], &[0.]),
];

fn gains(q: &Mat, r: &[f64], g: &Mat) -> Vec<f64> {
    let mut outside = g.clone();
    let inside = q.matmul(&q.t_matmul(g));
    for (x, y) in outside.as_mut_slice().iter_mut().zip(inside.as_slice()) {
        *x -= y;
    }
    let along = outside.tmatvec(r);
    along.iter().zip(outside.col_norms()).map(|(a, length)| a.abs() / length.max(1e-10)).collect()
}

fn proposals(chart: &Chart, t: &[f64], prior: &Trial, thorough: bool) -> Vec<Proposal> {
    let Some(z) = frame(chart.x(), &prior.nodes, &prior.theta) else { return Vec::new() };
    let base = terms(chart.dimension(), prior.nodes.len(), prior.degree);
    let Some(profile) = profile(&features(&z, &base), t) else { return Vec::new() };
    let length = norm2(&profile.residual);
    if length < 1e-12 {
        return Vec::new();
    }
    let r: Vec<f64> = profile.residual.iter().map(|e| -e / length).collect();
    let q = &profile.basis;
    let (n, m) = z.shape();
    let rules = &RULES[..if thorough { 10 } else { 7 }];
    let degrees: &[usize] = if thorough && prior.nodes.is_empty() && m <= 7 { &[1, 2] } else { &[1] };
    let mut scores = Vec::new();
    for &degree in degrees {
        let Some(seed) = axes(&z, t, degree) else { continue };
        let count = seed.images.cols();
        if count == 0 {
            continue;
        }
        let probes = (prior.degree > 1).then(|| {
            let center = column_means(&z);
            Mat::from_fn(n, m + 1, |i, j| if j == 0 { 1. } else { z[(i, j - 1)] - center[j - 1] })
        });
        for &(kind, rates, offsets) in rules {
            let mut best: Option<(f64, Letter)> = None;
            for &rate in rates {
                for &bias in offsets {
                    let w = seed.images.map(|h| kind.value(rate * h + bias));
                    let gain = match &probes {
                        None => gains(q, &r, &w),
                        Some(probes) => {
                            let width = probes.cols();
                            let mut g = Mat::zeros(n, count * width);
                            for i in 0..n {
                                let (values, probe) = (w.row(i), probes.row(i));
                                for (out, &v) in g.row_mut(i).chunks_exact_mut(width).zip(values) {
                                    for (o, &p) in out.iter_mut().zip(probe) {
                                        *o = v * p;
                                    }
                                }
                            }
                            gains(q, &r, &g)
                        }
                    };
                    let estimate: Vec<f64> = gain
                        .chunks_exact(gain.len() / count)
                        .map(|block| block.iter().fold(f64::NEG_INFINITY, |m, &v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) }))
                        .collect();
                    let j = argmax(&estimate);
                    let merit = estimate[j];
                    if best.as_ref().is_none_or(|b| merit > b.0) {
                        let mut p: Vec<f64> = seed.directions.row(j).iter().map(|v| rate * v).collect();
                        if kind.bias() {
                            p.push(bias);
                        }
                        best = Some((merit, Letter { kind, degree, center: seed.center.clone(), initial: p }));
                    }
                }
            }
            if let Some((merit, letter)) = best {
                scores.push(Proposal { merit, letter: Arc::new(letter) });
            }
        }
    }
    scores.sort_by(|a, b| b.merit.partial_cmp(&a.merit).unwrap_or(std::cmp::Ordering::Equal));
    scores
}

fn weighted_sum(terms: &[Expr], coefficients: &[f64], scale: &[f64], clean: bool) -> Option<Expr> {
    let floor = if clean { 1e-10 } else { 1e-14 };
    let mut parts = Vec::new();
    for ((term, &v), &size) in terms.iter().zip(coefficients).zip(scale) {
        if v.abs() * size > floor {
            let c = if clean { number(v)? } else { Expr::float(v) };
            parts.push(c * term);
        }
    }
    Some(Expr::sum(parts))
}

fn substitute(expr: &Expr, letters: &[Sym], values: &[Expr]) -> Expr {
    expr.transform(&|e| {
        let s = e.as_sym()?;
        letters.iter().position(|&l| l == s).and_then(|i| values.get(i).cloned())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pullback {
    Exp,
    Log,
    Sin,
    Tanh,
    Sqrt,
    NegativeSqrt,
    Reciprocal,
    Atan,
}

impl Pullback {
    fn undo(self, f: &Expr) -> Expr {
        match self {
            Pullback::Exp => f.exp(),
            Pullback::Log => f.log(),
            Pullback::Sin => f.sin(),
            Pullback::Tanh => f.tanh(),
            Pullback::Sqrt => f.sqrt(),
            Pullback::NegativeSqrt => -f.sqrt(),
            Pullback::Reciprocal => f.recip(),
            Pullback::Atan => f.atan(),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Pullback::Exp => "exp(t)",
            Pullback::Log => "log(t)",
            Pullback::Sin => "sin(t)",
            Pullback::Tanh => "tanh(t)",
            Pullback::Sqrt => "sqrt(t)",
            Pullback::NegativeSqrt => "-sqrt(t)",
            Pullback::Reciprocal => "1/t",
            Pullback::Atan => "atan(t)",
        }
    }
}

fn pullbacks(y: &[f64]) -> Vec<(Vec<f64>, Option<Pullback>)> {
    let extreme = |pick: fn(f64, f64) -> f64, map: fn(f64) -> f64| {
        let mut acc = map(y[0]);
        for &v in y {
            let v = map(v);
            if v.is_nan() {
                return f64::NAN;
            }
            acc = pick(acc, v);
        }
        acc
    };
    let (low, high) = (extreme(f64::min, |v| v), extreme(f64::max, |v| v));
    let (near, far) = (extreme(f64::min, f64::abs), extreme(f64::max, f64::abs));
    let map = |f: fn(f64) -> f64| y.iter().map(|&v| f(v)).collect::<Vec<f64>>();
    let mut out = vec![(y.to_vec(), None)];
    if low > 0. {
        out.push((map(f64::ln), Some(Pullback::Exp)));
    }
    if far < 25. {
        out.push((map(f64::exp), Some(Pullback::Log)));
    }
    if far <= 1. {
        out.push((map(f64::asin), Some(Pullback::Sin)));
        if far < 1. {
            out.push((map(f64::atanh), Some(Pullback::Tanh)));
        }
    }
    if low >= 0. {
        out.push((map(|v| v * v), Some(Pullback::Sqrt)));
    }
    if high <= 0. {
        out.push((map(|v| v * v), Some(Pullback::NegativeSqrt)));
    }
    if near > 1e-10 {
        out.push((map(|v| 1. / v), Some(Pullback::Reciprocal)));
    }
    if far < FRAC_PI_2 {
        out.push((map(f64::tan), Some(Pullback::Atan)));
    }
    out
}

fn lift(model: Tower, undo: Option<Pullback>) -> Tower {
    let Some(undo) = undo else { return model };
    let Tower { expression, mut coordinates, mut definitions, mut diagnostics } = model;
    definitions.push(undo.undo(&letter(coordinates.len())));
    let lifted = undo.undo(&expression);
    coordinates.push(expression);
    diagnostics.push(("pullback", Diagnostic::Text(undo.name().to_owned())));
    Tower { expression: lifted, coordinates, definitions, diagnostics }
}

struct Branch {
    defect: f64,
    t: Vec<f64>,
    origin: f64,
    spread: f64,
    undo: Option<Pullback>,
}

struct Search {
    columns: Columns,
    chart: Chart,
    mu: Vec<f64>,
    scale: Vec<f64>,
}

impl Search {
    fn solve(&self, t: &[f64], nodes: &[Arc<Letter>], initial: &[f64], degree: usize, steps: usize) -> Option<Trial> {
        solve(&self.chart, t, nodes, initial, degree, steps)
    }

    fn extend(&self, t: &[f64], old: &Trial, proposal: &Proposal, degree: usize, steps: usize) -> Option<Trial> {
        let mut nodes = old.nodes.clone();
        nodes.push(proposal.letter.clone());
        let initial = [old.theta.as_slice(), &proposal.letter.initial].concat();
        let fit = self.solve(t, &nodes, &initial, degree, steps)?;
        if 2e-10 < fit.loss && fit.loss < 1e-4 {
            return Some(self.solve(t, &nodes, &fit.theta, degree, 64).unwrap_or(fit));
        }
        Some(fit)
    }

    fn insert(&self, t: &[f64], root: &Trial, accept: &mut dyn FnMut(&Search, &Trial) -> Option<Tower>) -> Option<Tower> {
        let (n, d) = self.chart.x().shape();
        for outer in proposals(&self.chart, t, root, false) {
            let outer = outer.letter;
            let Some(trial) = self.solve(t, std::slice::from_ref(&outer), &outer.initial, 0, 45) else { continue };
            if trial.loss > 0.45 {
                continue;
            }
            let p = &trial.theta;
            let offset = if outer.kind.bias() { p[p.len() - 1] } else { 0. };
            let s: Vec<f64> = (0..n)
                .map(|i| {
                    let row = self.chart.x().row(i);
                    (0..d).map(|j| (row[j] - outer.center[j]) * p[j]).sum::<f64>() + offset
                })
                .collect();
            let Some((f, df)) = image(outer.kind, &s) else { continue };
            let readout = Mat::from_fn(n, 2, |i, j| if j == 0 { 1. } else { f[i] });
            let Some(profiled) = profile(&readout, t) else { continue };
            let derivative: Vec<f64> = df.iter().map(|v| profiled.weights[1] * v).collect();
            let squares: Vec<f64> = derivative.iter().map(|v| v * v).collect();
            let damping = 0.01 * mean(&squares);
            if !(damping > 0.) {
                continue;
            }
            let w: Vec<f64> = (0..n).map(|i| s[i] - profiled.residual[i] * derivative[i] / (squares[i] + damping)).collect();
            let middle = mean(&w);
            let delta: Vec<f64> = w.iter().map(|v| v - middle).collect();
            let size = norm2(&delta);
            if !(size > 1e-10) {
                continue;
            }
            let goal: Vec<f64> = delta.iter().map(|v| v / size).collect();
            for inner_proposal in proposals(&self.chart, &goal, root, false) {
                let letter = inner_proposal.letter;
                let Some(inner) = self.solve(&goal, std::slice::from_ref(&letter), &letter.initial, 1, 25) else { continue };
                let Some(z) = frame(self.chart.x(), std::slice::from_ref(&letter), &inner.theta) else { continue };
                let center = column_means(&z);
                let centered = Mat::from_fn(n, d + 1, |i, j| z[(i, j)] - center[j]);
                let Ok(fit) = linalg::lstsq(&centered, &delta, Some(1e-8)) else { continue };
                let mut start = fit.x;
                if outer.kind.bias() {
                    start.push(middle);
                }
                let node = Arc::new(Letter { kind: outer.kind, degree: 1, center, initial: start });
                let initial = [inner.theta.as_slice(), &node.initial].concat();
                let nodes = [letter, node];
                if let Some(fit) = self.solve(t, &nodes, &initial, 0, 120)
                    && fit.loss < 2e-10
                    && let Some(model) = accept(self, &fit)
                {
                    return Some(model);
                }
            }
        }
        None
    }

    fn compile(&self, branch: &Branch, trial: &Trial) -> Option<Tower> {
        let (n, d) = self.chart.x().shape();
        let t = &branch.t;
        let z = frame(self.chart.x(), &trial.nodes, &trial.theta)?;
        let names = Expr::inputs(d);
        let letters: Vec<Expr> = (0..trial.nodes.len()).map(letter).collect();
        let symbols: Vec<Sym> = letters.iter().filter_map(Expr::as_sym).collect();
        let inputs: Vec<Expr> = names.iter().zip(self.mu.iter().zip(&self.scale)).map(|(v, (&a, &b))| (v - Expr::float(a)) / Expr::float(b)).collect();
        let variable = |j: usize| if j < d { inputs[j].clone() } else { letters[j - d].clone() };
        for degree in usize::from(trial.nodes.is_empty())..=trial.degree {
            if trial.nodes.is_empty() && degree == 2 {
                continue;
            }
            let terms = terms(d, trial.nodes.len(), degree);
            if terms.len() + 8 >= n {
                continue;
            }
            let f = features(&z, &terms);
            let Some(data) = profile(&f, t) else { continue };
            let residual = norm2(&data.residual);
            if data.margin < 1e-9 || residual > 2e-10 {
                continue;
            }
            let sizes = f.col_norms();
            'snap: for clean in [true, false] {
                let mut offset = 0;
                let mut definitions = Vec::new();
                let mut values: Vec<Expr> = Vec::new();
                for (i, node) in trial.nodes.iter().enumerate() {
                    let mut block: Vec<Expr> = words(d + i, node.degree)[1..]
                        .iter()
                        .zip(&node.center)
                        .map(|(w, &a)| Expr::product(w.iter().map(|&j| variable(j))) - Expr::float(a))
                        .collect();
                    if node.kind.bias() {
                        block.push(Expr::one());
                    }
                    let p = &trial.theta[offset..offset + block.len()];
                    offset += block.len();
                    let Some(argument) = weighted_sum(&block, p, &vec![1.; p.len()], clean) else { continue 'snap };
                    let definition = node.kind.render(&argument);
                    values.push(substitute(&definition, &symbols, &values));
                    definitions.push(definition);
                }
                let exprs: Vec<Expr> = terms.iter().map(|w| Expr::product(w.iter().map(|&j| variable(j)))).collect();
                let Some(readout) = weighted_sum(&exprs, &data.weights, &sizes, clean) else { continue };
                let output = Expr::float(branch.origin) + Expr::float(branch.spread) * readout;
                let expr = substitute(&output, &symbols, &values);
                if expr.is_constant() || expr.has_special() {
                    continue;
                }
                let pred = self.columns.eval(&expr);
                let miss: Vec<f64> = pred.iter().zip(t).map(|(p, t)| (p - branch.origin) / branch.spread - t).collect();
                if norm2(&miss) < 3e-9 {
                    definitions.push(output);
                    return Some(Tower {
                        expression: expr,
                        coordinates: values,
                        definitions,
                        diagnostics: vec![
                            ("generators", Diagnostic::texts(trial.nodes.iter().map(|l| l.kind.name()))),
                            ("argument_orders", Diagnostic::ints(trial.nodes.iter().map(|l| l.degree))),
                            ("order", Diagnostic::Int(degree as i64)),
                            ("rank", Diagnostic::Int(data.basis.cols() as i64)),
                            ("columns", Diagnostic::Int(terms.len() as i64)),
                            ("margin", Diagnostic::Real(data.margin)),
                            ("residual", Diagnostic::Real(residual)),
                        ],
                    });
                }
            }
        }
        None
    }

    fn run(&self, y: &[f64], thorough: bool, depth: usize) -> Option<Tower> {
        let first = Trial::root(1);
        let q = linalg::qr(&monomials(self.chart.x(), 2)).0;
        let mut charts = Vec::new();
        for (z, undo) in pullbacks(y) {
            let origin = mean(&z);
            let centered: Vec<f64> = z.iter().map(|v| v - origin).collect();
            let spread = norm2(&centered);
            if spread == 0. || !spread.is_finite() {
                continue;
            }
            let t: Vec<f64> = centered.iter().map(|v| v / spread).collect();
            let inside = q.matvec(&q.tmatvec(&t));
            let outside: Vec<f64> = t.iter().zip(&inside).map(|(a, b)| a - b).collect();
            let branch = Branch { defect: norm2(&outside), t, origin, spread, undo };
            if branch.defect < 1e-9
                && let Some(direct) = self.compile(&branch, &Trial::root(3))
            {
                return Some(lift(direct, undo));
            }
            charts.push(branch);
        }
        if charts.is_empty() {
            return None;
        }
        let mut others = charts.split_off(1);
        let direct = charts.pop()?;
        others.sort_by(|a, b| a.defect.partial_cmp(&b.defect).unwrap_or(std::cmp::Ordering::Equal));
        let bound = if direct.defect > 0.4 { direct.defect } else { 0.4 };
        let mut charts = vec![direct];
        charts.extend(others.into_iter().filter(|c| c.defect < bound).take(if thorough { 6 } else { 2 }));

        let mut roots: Vec<Trial> = Vec::new();
        for branch in &charts {
            let ranked = proposals(&self.chart, &branch.t, &first, thorough && branch.undo.is_none());
            for proposal in ranked.iter().take(if thorough { 14 } else { 6 }) {
                let Some(fit) = self.extend(&branch.t, &first, proposal, 1, 25) else { continue };
                if fit.loss < 2e-10
                    && let Some(model) = self.compile(branch, &fit)
                {
                    return Some(lift(model, branch.undo));
                }
                if branch.undo.is_none() && proposal.letter.degree == 1 {
                    roots.push(fit);
                }
            }
        }
        let direct = &charts[0];
        let t = &direct.t;
        if roots.is_empty() {
            return None;
        }
        roots.sort_by(|a, b| a.loss.partial_cmp(&b.loss).unwrap_or(std::cmp::Ordering::Equal));
        for degree in if thorough { &[2, 3][..] } else { &[2][..] } {
            let start = Trial::root(*degree);
            let ranked = proposals(&self.chart, t, &start, thorough && *degree == 3);
            for proposal in ranked.iter().take(if thorough { 20 } else { 5 }) {
                if let Some(fit) = self.extend(t, &start, proposal, *degree, 24)
                    && fit.loss < 2e-10
                    && let Some(model) = self.compile(direct, &fit)
                {
                    return Some(model);
                }
            }
        }
        if roots[0].loss > if thorough { 0.85 } else { 0.3 } {
            return None;
        }
        if thorough && depth >= 2 {
            let found = self.insert(t, &first, &mut |search, fit| search.compile(direct, fit));
            if found.is_some() {
                return found;
            }
        }
        roots.truncate(if thorough { 4 } else { 1 });
        let mut beam = roots;
        for _level in 1..depth {
            let mut trials = Vec::new();
            for old in &beam {
                let ranked = proposals(&self.chart, t, old, false);
                for proposal in ranked.iter().take(if thorough { 7 } else { 4 }) {
                    for degree in if thorough { &[1, 0][..] } else { &[1][..] } {
                        let Some(fit) = self.extend(t, old, proposal, *degree, 36) else { continue };
                        if fit.loss < 2e-10
                            && let Some(model) = self.compile(direct, &fit)
                        {
                            return Some(model);
                        }
                        if fit.loss < old.loss * 0.9 {
                            trials.push(fit);
                        }
                    }
                }
            }
            if trials.is_empty() || !thorough {
                break;
            }
            trials.sort_by(|a, b| a.loss.partial_cmp(&b.loss).unwrap_or(std::cmp::Ordering::Equal));
            trials.truncate(2);
            beam = trials;
        }
        None
    }
}

fn normalize(x: &Mat, y: &[f64]) -> Option<(Mat, Vec<f64>, Vec<f64>, Mat)> {
    let (n, d) = x.shape();
    if n < 40 || d == 0 || d > 8 || ptp(y) == 0. || (0..d).any(|j| ptp(&x.col(j)) == 0.) {
        return None;
    }
    let n = n.min(128.max(24 * d));
    let table = x.slice_rows(0, n);
    let mu = column_means(&table);
    let scale: Vec<f64> = (0..d).map(|j| ptp(&table.col(j)) / 2.).collect();
    let chart = Mat::from_fn(n, d, |i, j| (table[(i, j)] - mu[j]) / scale[j]);
    chart.is_finite().then_some((table, mu, scale, chart))
}

pub fn recover(x: &Mat, y: &[f64], thorough: bool, depth: usize) -> Option<Tower> {
    let (table, mu, scale, chart) = normalize(x, y)?;
    let rows = table.rows();
    let search = Search { columns: Columns::new(&table), chart: Chart::new(chart), mu, scale };
    search.run(&y[..rows], thorough, depth)
}
