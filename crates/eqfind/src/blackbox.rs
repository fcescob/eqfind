use std::f64::consts::{PI, TAU};
use std::ops::Range;

use eqfind_core::linalg::{axpy, dot, mean, solve_pos, solve_pos_mat};
use eqfind_core::{Expr, Formula, Fun, Kind, Mat, Node};

use crate::FitError;

pub(super) mod evidence;

pub const MAX_INPUTS: usize = 128;
const NONLINEAR_AXES: usize = 10;

#[derive(Clone, Copy, PartialEq)]
enum Family {
    Constant,
    Linear(f64),
    Additive(f64),
    Subset(f64),
}

const FAMILIES: [Family; 15] = [
    Family::Constant,
    Family::Linear(0.003),
    Family::Linear(0.03),
    Family::Linear(0.3),
    Family::Linear(1.),
    Family::Linear(3.),
    Family::Additive(0.003),
    Family::Additive(0.03),
    Family::Additive(0.3),
    Family::Additive(1.),
    Family::Additive(3.),
    Family::Subset(2.),
    Family::Subset(1.),
    Family::Subset(0.5),
    Family::Subset(0.2),
];

pub(super) const CV_CHOICES: usize = FAMILIES.len();

impl Family {
    fn method(self) -> String {
        match self {
            Self::Constant => "blackbox:constant".into(),
            Self::Linear(p) => format!("blackbox:linear:{p:?}"),
            Self::Additive(p) => format!("blackbox:additive:{p:?}"),
            Self::Subset(p) => format!("blackbox:subset:{p:?}"),
        }
    }
}

#[derive(Clone, Copy)]
struct Scale {
    unit: f64,
    center: f64,
    sd: f64,
    min: f64,
    max: f64,
}

const TAIL: f64 = 1e48;

impl Scale {
    fn fit(mut z: Vec<f64>) -> (Self, Vec<f64>) {
        let min = z.iter().copied().fold(f64::INFINITY, f64::min);
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let peak = max.abs().max(min.abs());
        let unit = f64::from_bits(peak.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
        for x in &mut z {
            *x /= unit;
        }
        let center = mean(&z).clamp(min / unit, max / unit);
        for x in &mut z {
            *x -= center;
        }
        let sd = (dot(&z, &z) / z.len() as f64).sqrt();
        if sd > 0. {
            for x in &mut z {
                *x /= sd;
            }
        }
        (Self { unit, center, sd, min, max }, z)
    }

    fn standardize(self, x: f64) -> f64 {
        let divisor = self.unit.max(x.abs() / TAIL);
        (x / divisor - self.center) / self.sd
    }

    fn restore(self, scaled: f64) -> f64 {
        if scaled <= self.min / self.unit {
            self.min
        } else if scaled >= self.max / self.unit {
            self.max
        } else {
            self.unit * scaled
        }
    }
}

struct Column {
    raw: Vec<f64>,
    z: Vec<f64>,
    phase: Vec<f64>,
}

impl Column {
    fn new(raw: Vec<f64>, z: Vec<f64>, scale: Scale) -> Self {
        let phase = if scale.sd > 0. {
            let low = scale.standardize(scale.min);
            let span = scale.standardize(scale.max) - low;
            z.iter().map(|x| (x - low) / span).collect()
        } else {
            Vec::new()
        };
        Self { raw, z, phase }
    }
}

#[derive(Clone, Copy)]
enum Op {
    Linear,
    Square,
    Abs,
    Tanh,
    Hinge(f64),
    Level(f64),
    Product(usize),
    Mixed(usize),
    Wave(Fun, Option<usize>, f64),
}

impl Op {
    fn cost(self) -> f64 {
        match self {
            Self::Linear => 1.,
            Self::Square => 1.1,
            Self::Abs | Self::Tanh | Self::Level(_) => 1.25,
            Self::Product(_) => 1.3,
            Self::Hinge(_) => 1.35,
            Self::Mixed(_) | Self::Wave(_, None, _) => 1.5,
            Self::Wave(_, Some(_), _) => 1.6,
        }
    }
}

#[derive(Clone, Copy)]
struct Term {
    i: usize,
    op: Op,
}

impl Term {
    fn values(self, x: &[Column]) -> Vec<f64> {
        let col = &x[self.i];
        let z = &col.z;
        match self.op {
            Op::Linear => z.clone(),
            Op::Square => z.iter().map(|v| v * v).collect(),
            Op::Abs => z.iter().map(|v| v.abs()).collect(),
            Op::Tanh => z.iter().map(|v| v.tanh()).collect(),
            Op::Hinge(k) => z.iter().map(|v| (v - k).max(0.)).collect(),
            Op::Level(k) => col.raw.iter().map(|&v| if v == k { 1. } else { 0. }).collect(),
            Op::Product(j) => z.iter().zip(&x[j].z).map(|(a, b)| a * b).collect(),
            Op::Mixed(j) => z.iter().zip(&x[j].z).map(|(a, b)| a * (b * b)).collect(),
            Op::Wave(fun, None, w) => col.phase.iter().map(|p| fun.apply(w * p)).collect(),
            Op::Wave(fun, Some(j), w) => col.phase.iter().zip(&x[j].phase).map(|(a, b)| fun.apply(w * (a * b))).collect(),
        }
    }
}

struct Feature {
    term: Term,
    values: Vec<f64>,
    mean: f64,
    sd: f64,
    cost: f64,
    rhs: f64,
}

struct Dictionary {
    features: Vec<Feature>,
    linear: usize,
    additive: usize,
    n: usize,
}

impl Dictionary {
    fn add(&mut self, x: &[Column], y: &[f64], i: usize, op: Op) {
        let term = Term { i, op };
        let mut values = term.values(x);
        let mean = mean(&values);
        for v in &mut values {
            *v -= mean;
        }
        let sd = (dot(&values, &values) / self.n as f64).sqrt();
        if sd < 1e-10 {
            return;
        }
        for v in &mut values {
            *v /= sd;
        }
        let rhs = dot(&values, y) / self.n as f64;
        self.features.push(Feature { term, values, mean, sd, cost: op.cost(), rhs });
    }

    fn new(x: &[Column], scales: &[Scale], y: &[f64], choice: Option<Family>) -> Self {
        let mut dict = Self { features: Vec::new(), linear: 0, additive: 0, n: y.len() };
        let mut varying: Vec<_> = (0..x.len()).filter(|&i| scales[i].sd > 0.).collect();
        for &i in &varying {
            dict.add(x, y, i, Op::Linear);
        }
        dict.linear = dict.features.len();
        dict.additive = dict.linear;
        if matches!(choice, Some(Family::Linear(_))) {
            return dict;
        }

        if varying.len() > NONLINEAR_AXES {
            let mut effect = [0.; MAX_INPUTS];
            for f in &dict.features {
                let mut slope = 0.;
                let mut size = 0.;
                for (&v, &target) in f.values.iter().zip(y) {
                    let square = v * v - 1.;
                    slope += square * target;
                    size += square * square;
                }
                let second = if size > 1e-10 { slope.abs() / (size * dict.n as f64).sqrt() } else { 0. };
                effect[f.term.i] = f.rhs.abs().max(second);
            }
            varying.sort_by(|&a, &b| effect[b].total_cmp(&effect[a]));
            varying.truncate(NONLINEAR_AXES);
        }
        let mut continuous = [false; MAX_INPUTS];
        let max_levels = 32.min(y.len() / 6);
        let mut sorted = Vec::with_capacity(y.len());
        for &i in &varying {
            sorted.clear();
            sorted.extend_from_slice(&x[i].raw);
            sorted.sort_unstable_by(f64::total_cmp);
            let levels = || sorted.chunk_by(|a, b| a == b);
            let count = levels().take(max_levels.max(4) + 1).count();
            if count == 2 {
                continue;
            }
            if count <= max_levels {
                for level in levels().filter(|level| level.len() >= 3) {
                    dict.add(x, y, i, Op::Level(level[0]));
                }
            }
            if count < 5 {
                continue;
            }
            continuous[i] = true;
            for op in [Op::Square, Op::Abs, Op::Tanh] {
                dict.add(x, y, i, op);
            }
            for quantile in [0.2, 0.8] {
                let at = (sorted.len() - 1) as f64 * quantile;
                let a = scales[i].standardize(sorted[at.floor() as usize]);
                let b = scales[i].standardize(sorted[at.ceil() as usize]);
                let t = at.fract();
                let knot = if t < 0.5 { a + (b - a) * t } else { b - (b - a) * (1. - t) };
                dict.add(x, y, i, Op::Hinge(knot));
            }
            for fun in [Fun::Sin, Fun::Cos] {
                dict.add(x, y, i, Op::Wave(fun, None, TAU));
            }
        }
        dict.additive = dict.features.len();
        if matches!(choice, Some(Family::Additive(_))) {
            return dict;
        }

        let mut strength = [0_f64; MAX_INPUTS];
        for f in &dict.features {
            let s = &mut strength[f.term.i];
            *s = s.max(f.rhs.abs() / f.cost);
        }
        varying.sort_by(|&a, &b| strength[b].total_cmp(&strength[a]));
        for (k, &i) in varying.iter().enumerate() {
            for &j in &varying[k + 1..] {
                dict.add(x, y, i, Op::Product(j));
                if continuous[j] {
                    dict.add(x, y, i, Op::Mixed(j));
                }
                if continuous[i] {
                    dict.add(x, y, j, Op::Mixed(i));
                }
                if continuous[i] && continuous[j] {
                    for fun in [Fun::Sin, Fun::Cos] {
                        for w in [PI, TAU] {
                            dict.add(x, y, i, Op::Wave(fun, Some(j), w));
                        }
                    }
                }
            }
        }
        dict
    }

    fn gram(&self, i: usize, j: usize) -> f64 {
        dot(&self.features[i].values, &self.features[j].values) / self.n as f64
    }

    fn prefix(&self) -> Mat {
        let mut gram = Mat::zeros(self.additive, self.additive);
        for i in 0..self.additive {
            gram[(i, i)] = 1.;
            for j in 0..i {
                let g = self.gram(i, j);
                gram[(i, j)] = g;
                gram[(j, i)] = g;
            }
        }
        gram
    }

    fn pursuit(&self, prefix: &Mat) -> Vec<Subset> {
        let p = self.features.len();
        let limit = p.min(self.n / 4).min(32);
        let mut diagonal = vec![1.; p];
        let mut corr: Vec<_> = self.features.iter().map(|f| f.rhs).collect();
        let mut active = Vec::with_capacity(limit);
        let mut pivots: Vec<Vec<f64>> = Vec::with_capacity(limit);
        let mut gram = Mat::zeros(limit, limit);
        for k in 0..limit {
            let mut best = 0.;
            let mut pivot = 0;
            for i in 0..p {
                if diagonal[i] > 1e-6 {
                    let gain = corr[i] * corr[i] / diagonal[i] / self.features[i].cost;
                    if gain > best {
                        best = gain;
                        pivot = i;
                    }
                }
            }
            if best * self.features[pivot].cost < 1e-12 {
                break;
            }
            let mut row: Vec<_> = (0..p).map(|j| if pivot < prefix.rows() && j < prefix.cols() { prefix[(pivot, j)] } else { self.gram(pivot, j) }).collect();
            for (i, &j) in active.iter().enumerate() {
                gram[(k, i)] = row[j];
                gram[(i, k)] = row[j];
            }
            gram[(k, k)] = 1.;
            for prior in &pivots {
                axpy(-prior[pivot], prior, &mut row);
            }
            let root = diagonal[pivot].sqrt();
            let scale = corr[pivot] / root;
            for j in 0..p {
                row[j] /= root;
                corr[j] -= scale * row[j];
                diagonal[j] -= row[j] * row[j];
            }
            diagonal[pivot] = 0.;
            active.push(pivot);
            pivots.push(row);
        }
        let k = active.len();
        if k == 0 {
            return Vec::new();
        }
        let sub = if k == limit { gram } else { Mat::from_fn(k, k, |i, j| gram[(i, j)]) };
        let Ok(mut inverse) = solve_pos_mat(&sub, &Mat::identity(k)) else {
            return Vec::new();
        };

        let mut path = Vec::with_capacity(k);
        let mut keep: Vec<_> = (0..k).collect();
        while !keep.is_empty() {
            let mut loss = 1.;
            let mut cost = 0.;
            let mut cheapest = f64::INFINITY;
            let mut drop = 0;
            let mut terms = Vec::with_capacity(keep.len());
            for (pos, &i) in keep.iter().enumerate() {
                let f = &self.features[active[i]];
                let beta: f64 = keep.iter().map(|&j| inverse[(i, j)] * self.features[active[j]].rhs).sum();
                if !beta.is_finite() || !(inverse[(i, i)] > 0.) {
                    return path;
                }
                terms.push((active[i], beta));
                loss -= beta * f.rhs;
                cost += f.cost;
                let price = beta * beta / (inverse[(i, i)] * f.cost);
                if price < cheapest {
                    cheapest = price;
                    drop = pos;
                }
            }
            path.push(Subset { terms, log_mse: loss.max(1e-14).ln(), cost });
            let d = keep.remove(drop);
            for &i in &keep {
                let multiplier = inverse[(i, d)] / inverse[(d, d)];
                for &j in &keep {
                    let update = multiplier * inverse[(j, d)];
                    inverse[(i, j)] -= update;
                }
            }
        }
        path
    }

    fn model(&self, family: usize, target: Scale, coefficients: impl ExactSizeIterator<Item = (usize, f64)>) -> Model {
        let mut bias = target.center;
        let mut weights = Vec::with_capacity(coefficients.len());
        for (i, beta) in coefficients {
            let f = &self.features[i];
            let w = beta * target.sd / f.sd;
            bias -= f.mean * w;
            if w != 0. {
                weights.push((i, w));
            }
        }
        Model { family, bias, weights }
    }
}

struct Subset {
    terms: Vec<(usize, f64)>,
    log_mse: f64,
    cost: f64,
}

struct Model {
    family: usize,
    bias: f64,
    weights: Vec<(usize, f64)>,
}

struct Fits {
    target: Scale,
    inputs: Vec<Scale>,
    terms: Vec<Term>,
    models: Vec<Model>,
}

impl Fits {
    fn train(x: &Mat, y: &[f64], held: Range<usize>, choice: Option<Family>) -> Self {
        let rows = || (0..held.start).chain(held.end..y.len());
        let (target, z_y) = Scale::fit(rows().map(|r| y[r]).collect());
        let mut fits = Self {
            target,
            inputs: Vec::with_capacity(x.cols()),
            terms: Vec::new(),
            models: vec![Model { family: 0, bias: target.center, weights: Vec::new() }],
        };
        if target.sd == 0. || choice == Some(Family::Constant) {
            return fits;
        }
        let columns: Vec<_> = (0..x.cols())
            .map(|i| {
                let raw: Vec<_> = rows().map(|r| x[(r, i)]).collect();
                let (scale, z) = Scale::fit(raw.clone());
                fits.inputs.push(scale);
                Column::new(raw, z, scale)
            })
            .collect();
        let dict = Dictionary::new(&columns, &fits.inputs, &z_y, choice);
        if dict.linear == 0 {
            return fits;
        }
        let mut prefix = if matches!(choice, Some(Family::Subset(_))) { Mat::zeros(0, 0) } else { dict.prefix() };
        let path = if matches!(choice, None | Some(Family::Subset(_))) { dict.pursuit(&prefix) } else { Vec::new() };
        let rhs: Vec<_> = dict.features[..prefix.rows()].iter().map(|f| f.rhs).collect();
        let mut linear = None;
        for (id, &family) in FAMILIES.iter().enumerate() {
            if choice.is_some_and(|c| c != family) {
                continue;
            }
            match family {
                Family::Constant => (),
                Family::Linear(lambda) | Family::Additive(lambda) => {
                    let gram = if matches!(family, Family::Linear(_)) && dict.linear < dict.additive {
                        linear.get_or_insert_with(|| Mat::from_fn(dict.linear, dict.linear, |i, j| prefix[(i, j)]))
                    } else {
                        &mut prefix
                    };
                    for (j, f) in dict.features[..gram.rows()].iter().enumerate() {
                        gram[(j, j)] = 1. + lambda * f.cost.powi(4);
                    }
                    if let Ok(beta) = solve_pos(gram, &rhs[..gram.rows()]) {
                        fits.models.push(dict.model(id, target, beta.into_iter().enumerate()));
                    }
                }
                Family::Subset(penalty) => {
                    let price = penalty * (dict.features.len() as f64 + 1.).ln() / dict.n as f64;
                    let score = |s: &Subset| s.log_mse + price * s.cost;
                    if let Some(best) = path.iter().min_by(|a, b| score(a).total_cmp(&score(b))) {
                        fits.models.push(dict.model(id, target, best.terms.iter().copied()));
                    }
                }
            }
        }
        fits.terms = dict.features.into_iter().map(|f| f.term).collect();
        fits
    }

    fn validate(&self, x: &Mat, y: &[f64], held: Range<usize>, scores: &mut [Score], out: &mut [Vec<f64>]) {
        let labels = &y[held.clone()];
        let (reference, _) = Scale::fit(labels.to_vec());
        let columns: Vec<_> = self
            .inputs
            .iter()
            .enumerate()
            .map(|(i, &scale)| {
                let raw: Vec<_> = held.clone().map(|r| x[(r, i)]).collect();
                let z = if scale.sd == 0. { Vec::new() } else { raw.iter().map(|&v| scale.standardize(v)).collect() };
                Column::new(raw, z, scale)
            })
            .collect();
        let mut cache = vec![None; self.terms.len()];
        let mut pred = vec![0.; labels.len()];
        for model in &self.models {
            pred.fill(model.bias);
            for &(i, w) in &model.weights {
                let col = cache[i].get_or_insert_with(|| self.terms[i].values(&columns));
                axpy(w, col, &mut pred);
            }
            let mut errors = Squares::default();
            for (v, &y) in pred.iter_mut().zip(labels) {
                let p = self.target.restore(*v);
                *v = p;
                let delta = (p - y).abs();
                if delta.is_finite() {
                    errors.add(delta, 1.);
                } else {
                    errors.add((0.5 * p - 0.5 * y).abs(), 4.);
                }
            }
            if let Some(row) = out.get_mut(model.family) {
                row[held.clone()].copy_from_slice(&pred);
            }
            scores[model.family].record(errors, reference, labels.len());
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Squares {
    scale: f64,
    sum: f64,
}

impl Squares {
    fn add(&mut self, scale: f64, sum: f64) {
        if scale > self.scale {
            self.sum = sum + self.sum * (self.scale / scale).powi(2);
            self.scale = scale;
        } else if scale > 0. {
            self.sum += sum * (scale / self.scale).powi(2);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Score {
    folds: usize,
    log_loss: f64,
    errors: Squares,
}

impl Score {
    fn record(&mut self, errors: Squares, reference: Scale, n: usize) {
        self.errors.add(errors.scale, errors.sum);
        let loss = if errors.scale == 0. {
            f64::NEG_INFINITY
        } else if reference.sd == 0. {
            0.
        } else {
            (errors.sum / n as f64).ln() + 2. * (errors.scale.ln() - reference.unit.ln() - reference.sd.ln())
        };
        if self.folds == 0 || self.log_loss == f64::NEG_INFINITY {
            self.log_loss = loss;
        } else {
            let max = self.log_loss.max(loss);
            self.log_loss = max + (self.log_loss.min(loss) - max).exp().ln_1p();
        }
        self.folds += 1;
    }
}

pub fn fit(x: &Mat, y: &[f64]) -> Result<Formula, FitError> {
    validate(x, y)?;
    Ok(train_cv(x, y, None))
}

pub(super) fn validate(x: &Mat, y: &[f64]) -> Result<(), FitError> {
    let (n, d) = x.shape();
    if n < 6 || y.len() != n || !(1..=MAX_INPUTS).contains(&d) {
        return Err(FitError::PredictionShape);
    }
    if !x.is_finite() || y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFinite);
    }
    Ok(())
}

pub(super) fn train_cv(x: &Mat, y: &[f64], out: Option<&mut Vec<f64>>) -> Formula {
    contest(x, y, out, None).expect("an uncapped contest always includes the constant")
}

pub(super) fn contest(x: &Mat, y: &[f64], out: Option<&mut Vec<f64>>, budget: Option<f64>) -> Option<Formula> {
    let (n, d) = x.shape();
    let mut scores = [Score::default(); FAMILIES.len()];
    let mut predictions = if out.is_some() { vec![vec![0.; n]; FAMILIES.len()] } else { Vec::new() };
    let mut start = 0;
    for fold in 0..3 {
        let end = start + n / 3 + usize::from(fold < n % 3);
        let fits = Fits::train(x, y, start..end, None);
        fits.validate(x, y, start..end, &mut scores, &mut predictions);
        if let Some(cap) = budget
            && scores.iter().all(|s| s.folds < fold + 1 || s.errors.scale * (s.errors.sum / n as f64).sqrt() > cap * (1. + 8. * f64::EPSILON))
        {
            return None;
        }
        start = end;
    }
    let mut best = 0;
    for (i, score) in scores.iter().enumerate() {
        if score.folds == 3 && score.log_loss < scores[best].log_loss {
            best = i;
        }
    }
    let fits = Fits::train(x, y, 0..0, Some(FAMILIES[best]));
    let model = fits.models.last().unwrap();
    let mut formula = Formula::new(fits.expression(model), d, FAMILIES[model.family].method(), n);
    formula.kind = Kind::Approximate;
    if let Some(dst) = out {
        *dst = predictions.swap_remove(model.family);
    }
    let errors = scores[model.family].errors;
    let rmse = errors.scale * (errors.sum / n as f64).sqrt();
    formula.estimated_rmse = rmse.is_finite().then_some(rmse);
    Some(formula)
}

fn sum(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Add([a, b].into()))
}

fn mul(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Mul([a, b].into()))
}

fn div(a: Expr, b: Expr) -> Expr {
    mul(a, Expr::raw(Node::Pow(b, Expr::int(-1))))
}

fn shift(a: Expr, by: f64) -> Expr {
    if by == 0. { a } else { sum(Expr::float(by), a) }
}

fn fun(f: Fun, a: Expr) -> Expr {
    Expr::raw(Node::Fun(f, a))
}

fn square(a: Expr) -> Expr {
    Expr::raw(Node::Pow(a, Expr::int(2)))
}

impl Scale {
    fn coordinate(self, i: usize) -> Expr {
        let x = Expr::sym(i);
        let unit = Expr::float(self.unit);
        let divisor = if self.unit >= f64::MAX / TAIL {
            unit
        } else {
            let tail = div(fun(Fun::Abs, x.clone()), Expr::float(TAIL));
            let difference = fun(Fun::Abs, shift(tail.clone(), -self.unit));
            mul(Expr::float(0.5), sum(sum(unit, tail), difference))
        };
        div(shift(div(x, divisor), -self.center), Expr::float(self.sd))
    }

    fn bounded(self, scaled: Expr) -> Expr {
        let low = fun(Fun::Sign, shift(-fun(Fun::Sign, shift(scaled.clone(), -self.min / self.unit)), 1.));
        let high = fun(Fun::Sign, shift(fun(Fun::Sign, shift(scaled.clone(), -self.max / self.unit)), 1.));
        let inside = sum(sum(Expr::one(), -low.clone()), -high.clone());
        let middle = mul(mul(scaled, inside), Expr::float(self.unit));
        let mut result = middle;
        if self.min != 0. {
            result = sum(result, mul(low, Expr::float(self.min)));
        }
        if self.max != 0. {
            result = sum(result, mul(high, Expr::float(self.max)));
        }
        result
    }
}

impl Term {
    fn expression(self, z: &[Expr], inputs: &[Scale]) -> Expr {
        let x = z[self.i].clone();
        let phase = |i: usize| {
            let scale = inputs[i];
            let low = scale.standardize(scale.min);
            div(shift(z[i].clone(), -low), Expr::float(scale.standardize(scale.max) - low))
        };
        match self.op {
            Op::Linear => x,
            Op::Square => square(x),
            Op::Abs => fun(Fun::Abs, x),
            Op::Tanh => fun(Fun::Tanh, x),
            Op::Hinge(k) => {
                let difference = shift(x, -k);
                mul(Expr::float(0.5), sum(difference.clone(), fun(Fun::Abs, difference)))
            }
            Op::Level(k) => sum(Expr::one(), -fun(Fun::Abs, fun(Fun::Sign, shift(Expr::sym(self.i), -k)))),
            Op::Product(j) => mul(x, z[j].clone()),
            Op::Mixed(j) => mul(x, square(z[j].clone())),
            Op::Wave(f, j, w) => {
                let mut angle = phase(self.i);
                if let Some(j) = j {
                    angle = mul(angle, phase(j));
                }
                fun(f, mul(Expr::float(w), angle))
            }
        }
    }
}

impl Fits {
    fn expression(&self, model: &Model) -> Expr {
        if model.weights.is_empty() {
            return Expr::float(self.target.restore(model.bias));
        }
        let z: Vec<_> = self.inputs.iter().enumerate().map(|(i, s)| if s.sd > 0. { s.coordinate(i) } else { Expr::zero() }).collect();
        let mut terms = Vec::with_capacity(model.weights.len() + 1);
        terms.push(Expr::float(model.bias));
        for &(i, w) in &model.weights {
            terms.push(mul(self.terms[i].expression(&z, &self.inputs), Expr::float(w)));
        }
        self.target.bounded(Expr::raw(Node::Add(terms.into_boxed_slice())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Program;

    #[test]
    fn noisy_interaction_predicts_unseen_rows() {
        let point = |i: usize| [((i * 43) % 271) as f64 / 135. - 1., ((i * 73) % 269) as f64 / 134. - 1.];
        let law = |[a, b]: [f64; 2]| 4. * a * b + 1.5 * a;
        let x = Mat::from_fn(270, 2, |i, j| point(i)[j]);
        let y: Vec<_> = (0..270).map(|i| law(point(i)) + 0.04 * (i as f64 * 2.3).sin()).collect();
        let fit = fit(&x, &y).unwrap();
        let program = Program::new(&fit.expression);
        let mse = (270..370).map(|i| (program.at(&point(i), &[]) - law(point(i))).powi(2)).sum::<f64>() / 100.;
        assert!(mse.sqrt() < 0.15);
        assert!(fit.estimated_rmse.is_some_and(|e| e > 0. && e < 0.3));
    }

    #[test]
    fn fold_bound_never_prunes_a_reachable_target() {
        let x = Mat::from_fn(163, 2, |i, j| ((i * (j * 6 + 5)) as f64).cos());
        let y = x.row_iter().enumerate().map(|(i, r)| r[0] * r[1] + 0.13 * ((i + 1) as f64).sin()).collect::<Vec<_>>();
        let full = fit(&x, &y).unwrap();
        let budget = full.estimated_rmse.unwrap();
        let kept = contest(&x, &y, None, Some(budget)).unwrap();
        assert_eq!(kept.expression, full.expression);
        assert!(contest(&x, &y, None, Some(0.01 * budget)).is_none());
    }

    #[test]
    fn wide_screen_preserves_an_even_signal_in_the_last_column() {
        let mut random = eqfind_npyrand::Generator::new(464);
        let make = |rng: &mut eqfind_npyrand::Generator| Mat::from_vec(384, MAX_INPUTS, rng.uniform_vec(-1., 1., 384 * MAX_INPUTS));
        let x = make(&mut random);
        let law = |r: &[f64]| r[MAX_INPUTS - 1].powi(2) - 0.2 * r[23];
        let y = x.row_iter().map(law).collect::<Vec<_>>();
        let got = fit(&x, &y).unwrap();
        let test = make(&mut random);
        let target = test.row_iter().map(law).collect::<Vec<_>>();
        assert!(eqfind_core::check::fvu(&eqfind_core::values(&got.expression, &test), &target).unwrap() < 1e-3);
    }

    #[test]
    fn discrete_levels_and_duplicate_columns() {
        let x = Mat::from_fn(72, 3, |i, j| if j == 2 { 0. } else { [0., 0.3, 5.][i % 3] });
        let y: Vec<_> = (0..72).map(|i| if i % 3 == 1 { -3. } else { 10. }).collect();
        let formula = fit(&x, &y).unwrap();
        for (r, &v) in x.row_iter().zip(&y) {
            assert!((formula.expression.eval_at(r) - v).abs() < 1e-9);
        }
        assert_eq!(formula.kind, Kind::Approximate);
    }

    #[test]
    fn constant_columns_report_held_out_not_training_error() {
        let f = fit(&Mat::zeros(6, 1), &[1., 1., 2., 2., 3., 3.]).unwrap();
        assert_eq!(f.expression.eval_at(&[1.]), 2.);
        assert!((f.estimated_rmse.unwrap() - 1.5_f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn tiny_inputs_and_huge_labels_saturate_at_exact_endpoints() {
        let x = Mat::from_fn(90, 1, |i, _| (i % 9) as f64 * 1e-310);
        let y: Vec<_> = (0..90).map(|i| (i % 9 + 1) as f64 * 1e307).collect();
        let formula = fit(&x, &y).unwrap();
        let e = &formula.expression;
        assert_eq!(e.eval_at(&[-f64::MAX]), y[0]);
        assert_eq!(e.eval_at(&[f64::MAX]), y[8]);
        assert!((e.eval_at(&[x[(3, 0)]]) / y[3] - 1.).abs() < 1e-10);
    }
}
