use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use eqfind_core::iter::combinations;
use eqfind_core::linalg::{LinAlgError, dot, lstsq_gelsy, mean, norm, ptp, qr, qr_complete, solve, std as deviation, svd, svdvals};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use crate::support::{Reflectors, column_means, column_stds, gram, head_columns, max_nan, min_nan, product_into, tail_columns};
use crate::vector::{Diagnostics, Error, VectorState, Word, polynomial, words};
use crate::virtual_state::mat;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proposal {
    pub axes: [Vec<usize>; 2],
    pub dimensions: [usize; 2],
}

struct Frame {
    words: Vec<Word>,
    parents: Vec<usize>,
    last: Vec<usize>,
    derivatives: Vec<Vec<(usize, usize, f64)>>,
}

impl Frame {
    fn new(r: usize, s: usize, order: usize) -> Frame {
        let top = order.min(4);
        let balanced = |w: &Word| w.iter().filter(|&&i| i < r).count().max(w.iter().filter(|&&i| i >= r).count()) <= 2;
        let words: Vec<Word> = std::iter::once(Vec::new()).chain(words(r + s, top).into_iter().filter(|w| order != 4 || balanced(w))).collect();
        let pos: HashMap<&[usize], usize> = words.iter().enumerate().map(|(i, w)| (w.as_slice(), i)).collect();
        let parents = words[1..].iter().map(|w| pos[&w[..w.len() - 1]]).collect();
        let last = words[1..].iter().map(|w| w[w.len() - 1]).collect();
        let derivatives = (0..r + s)
            .map(|i| {
                words
                    .iter()
                    .enumerate()
                    .filter_map(|(j, w)| {
                        let at = w.iter().position(|&v| v == i)?;
                        let rest: Word = w[..at].iter().chain(&w[at + 1..]).copied().collect();
                        Some((j, pos[rest.as_slice()], w.iter().filter(|&&v| v == i).count() as f64))
                    })
                    .collect()
            })
            .collect();
        Frame { words, parents, last, derivatives }
    }

    fn fill(&self, z: &Mat, matrix: &mut Mat) {
        for i in 0..z.rows() {
            let (state, row) = (z.row(i), matrix.row_mut(i));
            row[0] = 1.;
            for (t, (&parent, &last)) in self.parents.iter().zip(&self.last).enumerate() {
                row[t + 1] = row[parent] * state[last];
            }
        }
    }

    fn matrix(&self, z: &Mat) -> Mat {
        let mut matrix = Mat::zeros(z.rows(), self.words.len());
        self.fill(z, &mut matrix);
        matrix
    }

    fn gradients(&self, matrix: &Mat, beta: &[f64], variables: std::ops::Range<usize>) -> Mat {
        let mut grads = Mat::zeros(matrix.rows(), variables.len());
        let mut weights = vec![0.; self.words.len()];
        for (c, i) in variables.enumerate() {
            weights.fill(0.);
            let mut used = 0;
            for &(row, col, power) in &self.derivatives[i] {
                weights[col] = beta[row] * power;
                used = used.max(col + 1);
            }
            for (k, design) in matrix.row_iter().enumerate() {
                grads[(k, c)] = dot(&design[..used], &weights[..used]);
            }
        }
        grads
    }
}

fn shape(y: &[f64], params: &[f64], t: &mut Vec<f64>) -> Option<Mat> {
    t.clear();
    let [k, a] = *params else {
        t.extend_from_slice(y);
        return None;
    };
    let mut derivative = Mat::zeros(y.len(), 2);
    for (i, &v) in y.iter().enumerate() {
        let (sn, cs) = ((k * v).sinh(), (k * v).cosh());
        let value = (sn + a * (cs - 1.)) / k;
        derivative[(i, 0)] = (v * (cs + a * sn) - value) / k;
        derivative[(i, 1)] = (cs - 1.) / k;
        t.push(value);
    }
    Some(derivative)
}

struct State {
    loss: f64,
    design: Mat,
    factor: Reflectors,
    beta: Vec<f64>,
    rotated: Vec<f64>,
    dy: Option<Mat>,
}

impl State {
    fn new() -> State {
        State { loss: f64::NAN, design: Mat::zeros(0, 0), factor: Reflectors::default(), beta: Vec::new(), rotated: Vec::new(), dy: None }
    }
}

struct Descent<'a> {
    blocks: [&'a Mat; 2],
    y: &'a [f64],
    frame: &'a Frame,
    z: Mat,
    jacobian: Mat,
    normal: Mat,
}

impl Descent<'_> {
    fn evaluate(&mut self, bases: &[Mat; 2], params: &[f64], state: &mut State) -> bool {
        let n = self.y.len();
        product_into(self.blocks[0], &bases[0], &mut self.z, 0);
        product_into(self.blocks[1], &bases[1], &mut self.z, bases[0].cols());
        let p = self.frame.words.len();
        if state.design.shape() != (n, p) {
            state.design = Mat::zeros(n, p);
        }
        self.frame.fill(&self.z, &mut state.design);
        state.factor.factor(&state.design);
        if state.factor.weakest_pivot() < 1e-9 {
            return false;
        }
        state.dy = shape(self.y, params, &mut state.rotated);
        state.factor.rotate(&mut state.rotated);
        state.beta = state.factor.solve(&state.rotated);
        state.loss = dot(&state.rotated[p..], &state.rotated[p..]) / n as f64;
        true
    }

    fn linearize(&mut self, bases: &[Mat; 2], state: &mut State) -> Linearized {
        let n = self.y.len();
        let (r, s) = (bases[0].cols(), bases[1].cols());
        let p = self.frame.words.len();
        let grads = [self.frame.gradients(&state.design, &state.beta, 0..r), self.frame.gradients(&state.design, &state.beta, r..r + s)];
        let tangents = [tail_columns(&qr_complete(&bases[0]).0, r), tail_columns(&qr_complete(&bases[1]).0, s)];
        let mut moved = [Mat::zeros(n, tangents[0].cols()), Mat::zeros(n, tangents[1].cols())];
        for side in 0..2 {
            product_into(self.blocks[side], &tangents[side], &mut moved[side], 0);
        }
        let widths = [moved[0].cols() * r, moved[1].cols() * s];
        let shaped = state.dy.as_ref().map_or(0, Mat::cols);
        let c = widths[0] + widths[1] + shaped;
        if self.jacobian.shape() != (n, c) {
            (self.jacobian, self.normal) = (Mat::zeros(n, c), Mat::zeros(n - p, c));
        }
        for i in 0..n {
            let row = self.jacobian.row_mut(i);
            let mut at = 0;
            for side in 0..2 {
                let g = grads[side].row(i);
                for direction in moved[side].row(i) {
                    for partial in g {
                        row[at] = direction * partial;
                        at += 1;
                    }
                }
            }
            if let Some(dy) = &state.dy {
                for v in dy.row(i) {
                    row[at] = -v;
                    at += 1;
                }
            }
        }
        state.factor.complement(&self.jacobian, &mut self.normal);
        let mut hessian = Mat::zeros(c, c);
        gram(&self.normal, &mut hessian);
        let gradient = self.normal.tmatvec(&state.rotated[p..]);
        Linearized { tangents, widths, hessian, gradient }
    }
}

struct Linearized {
    tangents: [Mat; 2],
    widths: [usize; 2],
    hessian: Mat,
    gradient: Vec<f64>,
}

struct Fit {
    loss: f64,
    bases: [Mat; 2],
    params: Vec<f64>,
    beta: Vec<f64>,
}

fn fit(blocks: [&Mat; 2], bases: &[Mat; 2], y: &[f64], frame: &Frame, steps: usize, params: &[f64]) -> Result<Option<Fit>, LinAlgError> {
    let n = y.len();
    let mut descent = Descent { blocks, y, frame, z: Mat::zeros(n, bases[0].cols() + bases[1].cols()), jacobian: Mat::zeros(0, 0), normal: Mat::zeros(0, 0) };
    let mut bases = bases.clone();
    let mut params = params.to_vec();
    let (mut state, mut trial) = (State::new(), State::new());
    if !descent.evaluate(&bases, &params, &mut state) {
        return Ok(None);
    }
    let mut damping: f64 = 0.0001;
    let mut system: Option<Linearized> = None;
    for _ in 0..steps {
        if state.loss < 1e-26 {
            break;
        }
        let local = system.get_or_insert_with(|| descent.linearize(&bases, &mut state));
        let mut damped = local.hessian.clone();
        for i in 0..damped.rows() {
            damped[(i, i)] += damping * n as f64;
        }
        let delta = solve(&damped, &local.gradient)?;
        let mut offset = 0;
        let proposed: [Mat; 2] = std::array::from_fn(|side| {
            let (tangent, width) = (&local.tangents[side], bases[side].cols());
            let step = Mat::from_fn(tangent.cols(), width, |a, b| delta[offset + a * width + b]);
            offset += local.widths[side];
            let moved = tangent.matmul(&step);
            qr(&Mat::from_fn(moved.rows(), width, |i, j| bases[side][(i, j)] + moved[(i, j)])).0
        });
        let mut shaped: Vec<f64> = params.iter().zip(&delta[offset..]).map(|(p, d)| p + d).collect();
        if let [slope, bend] = shaped.as_mut_slice() {
            *slope = clip(*slope, 0.002, 2.);
            *bend = clip(*bend, -0.995, 0.995);
        }
        if descent.evaluate(&proposed, &shaped, &mut trial) && trial.loss < state.loss {
            std::mem::swap(&mut state, &mut trial);
            (bases, params) = (proposed, shaped);
            system = None;
            damping = (damping * 0.16).max(1e-14);
        } else {
            damping *= 10.;
            if damping >= 10. {
                break;
            }
        }
    }
    Ok(Some(Fit { loss: state.loss.sqrt(), bases, params, beta: state.beta }))
}

fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

struct Side {
    features: Mat,
    cols: Vec<usize>,
    center: Vec<f64>,
    scale: Vec<f64>,
}

struct Start {
    tail_cost: f64,
    cut: [Vec<usize>; 2],
    blocks: Arc<[Side; 2]>,
    init: [Mat; 2],
}

fn initializations(x: &Mat, y: &[f64], proposal: Option<&Proposal>) -> Result<Vec<Start>, LinAlgError> {
    let (n, d) = x.shape();
    let quartic = (1..=4).fold(1, |c, i| c * (d + i) / i);
    let degree = if quartic as f64 <= 0.63 * n as f64 { 4 } else { 3 };
    let words: Vec<Word> = std::iter::once(Vec::new()).chain(words(d, degree)).collect();
    let design = mat(x, &words);
    let beta = lstsq_gelsy(&design, y, Some(1e-10))?.x;
    let positions: HashMap<&[usize], usize> = words.iter().enumerate().map(|(i, w)| (w.as_slice(), i)).collect();
    let side = |group: &[usize]| {
        let cols: Vec<usize> = (0..words.len()).filter(|&i| (1..=2).contains(&words[i].len()) && words[i].iter().all(|j| group.contains(j))).collect();
        let raw: Vec<Vec<f64>> = cols.iter().map(|&c| design.col(c)).collect();
        let center: Vec<f64> = raw.iter().map(|c| mean(c)).collect();
        let scale: Vec<f64> = raw.iter().map(|c| deviation(c)).collect();
        let features = Mat::from_fn(n, cols.len(), |i, j| (raw[j][i] - center[j]) / if scale[j] > 0. { scale[j] } else { 1. });
        Side { features, cols, center, scale }
    };
    let mut starts = Vec::new();
    for k in 2..d.saturating_sub(1) {
        for tail in combinations(d - 1, k - 1) {
            let a: Vec<usize> = std::iter::once(0).chain(tail.iter().map(|i| i + 1)).collect();
            let b: Vec<usize> = (0..d).filter(|j| !a.contains(j)).collect();
            if proposal.is_some_and(|p| p.axes[0] != a || p.axes[1] != b) {
                continue;
            }
            let blocks = Arc::new([side(&a), side(&b)]);
            if blocks.iter().any(|block| min_nan(block.scale.iter().copied()) == 0.) {
                continue;
            }
            let [left, right] = &*blocks;
            let index = |cols: &[usize], i: usize| if i == 0 { 0 } else { cols[i - 1] };
            let mut coefficients = Mat::zeros(left.cols.len() + 1, right.cols.len() + 1);
            for i in 0..=left.cols.len() {
                for j in 0..=right.cols.len() {
                    let mut word: Word = words[index(&left.cols, i)].iter().chain(&words[index(&right.cols, j)]).copied().collect();
                    word.sort_unstable();
                    if let Some(&at) = positions.get(word.as_slice()) {
                        coefficients[(i, j)] = beta[at];
                    }
                }
            }
            coefficients[(0, 0)] = 0.;
            for i in 1..=left.cols.len() {
                coefficients.row_mut(i).iter_mut().for_each(|v| *v *= left.scale[i - 1]);
            }
            for i in 0..=left.cols.len() {
                for j in 1..=right.cols.len() {
                    coefficients[(i, j)] *= right.scale[j - 1];
                }
            }
            let across = svd(&coefficients.slice_rows(1, coefficients.rows()))?;
            let back = svd(&tail_columns(&coefficients, 1).t())?;
            let (sl, sr) = (&across.s, &back.s);
            for (r, s) in [(1, 2), (2, 1), (2, 2)] {
                if proposal.is_some_and(|p| p.dimensions != [r, s]) {
                    continue;
                }
                if r >= a.len() || s >= b.len() || sl[r - 1] < 0.001 * sl[0] || sr[s - 1] < 0.001 * sr[0] {
                    continue;
                }
                let tail_cost = norm(&sl[r..]).powi(2) + norm(&sr[s..]).powi(2);
                starts.push(Start {
                    tail_cost,
                    cut: [a.clone(), b.clone()],
                    blocks: blocks.clone(),
                    init: [head_columns(&across.u, r), head_columns(&back.u, s)],
                });
            }
        }
    }
    Ok(starts)
}

fn exposed(z: &Mat, beta: &[f64], frame: &Frame, r: usize) -> Result<bool, LinAlgError> {
    for group in [0..r, r..z.cols()] {
        let mut peak: f64 = 0.;
        for anchor in 0..3 {
            let panel = Mat::from_fn(32, z.cols(), |i, j| if group.contains(&j) { z[(anchor, j)] } else { z[(i, j)] });
            let s = svdvals(&frame.gradients(&frame.matrix(&panel), beta, group.clone()))?;
            if s[0] != 0. {
                peak = peak.max(s[s.len() - 1] / s[0]);
            }
        }
        if peak < 1e-5 {
            return Ok(false);
        }
    }
    Ok(true)
}

type Pilot<'a> = (f64, &'a Start, [Mat; 2]);

pub fn learn(x: &Mat, y: &[f64], fast: bool, proposal: Option<&Proposal>) -> Result<Option<VectorState>, Error> {
    let (n, d) = x.shape();
    if !((5..=8).contains(&d) && n >= 320 && y.len() == n && ptp(y) != 0.) {
        return Ok(None);
    }
    let mut train = Generator::new(4137).permutation(n);
    train.truncate(448.min(7 * n / 8));
    let rows = x.select_rows(&train);
    let labels: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    let c = column_means(&rows);
    let h = column_stds(&rows, &c);
    let (shift, sd) = (mean(&labels), deviation(&labels));
    if !h.iter().all(|v| *v > 0.) || !(sd > 0.) {
        return Ok(None);
    }
    let inputs = Mat::from_fn(rows.rows(), d, |i, j| (rows[(i, j)] - c[j]) / h[j]);
    let response: Vec<f64> = labels.iter().map(|v| (v - shift) / sd).collect();
    let frames: [[OnceLock<Frame>; 3]; 4] = Default::default();
    let frame = |dims: [usize; 2], order: usize| frames[2 * (dims[0] - 1) + dims[1] - 1][order - 2].get_or_init(|| Frame::new(dims[0], dims[1], order));
    let mut starts = initializations(&inputs, &response, proposal)?;
    starts.sort_by(|a, b| a.tail_cost.total_cmp(&b.tail_cost));
    let mut examined: Vec<([usize; 2], usize)> = Vec::new();
    let mut jobs: Vec<(&Start, [usize; 2])> = Vec::new();
    for start in &starts {
        let dims = [start.init[0].cols(), start.init[1].cols()];
        let seen = match examined.iter().position(|(shape, _)| *shape == dims) {
            Some(at) => at,
            None => {
                examined.push((dims, 0));
                examined.len() - 1
            }
        };
        if examined[seen].1 < if fast { 4 } else { 14 } {
            examined[seen].1 += 1;
            jobs.push((start, dims));
        }
    }
    let pilots: Vec<Result<Option<Fit>, LinAlgError>> = jobs
        .par_iter()
        .map(|(start, dims)| fit([&start.blocks[0].features, &start.blocks[1].features], &start.init, &response, frame(*dims, 2), 4, &[]))
        .collect();
    let mut trials: Vec<([usize; 2], Vec<Pilot>)> = Vec::new();
    for ((start, dims), result) in jobs.into_iter().zip(pilots) {
        let Some(result) = result? else { continue };
        if result.loss < if fast { 0.12 } else { 0.32 } {
            let entry = (result.loss, start, result.bases);
            match trials.iter_mut().find(|(shape, _)| *shape == dims) {
                Some((_, fits)) => fits.push(entry),
                None => trials.push((dims, vec![entry])),
            }
        }
    }
    let mut selected = Vec::new();
    for (_, mut fits) in trials {
        fits.sort_by(|a, b| a.0.total_cmp(&b.0));
        selected.extend(fits.into_iter().take(if fast { 1 } else { 3 }));
    }
    selected.sort_by(|a, b| a.0.total_cmp(&b.0));
    let symbols = Expr::inputs(d);
    let columns = Columns::new(x);
    let refine = |start: &Start, init: &[Mat; 2]| -> Result<Option<VectorState>, Error> {
        let blocks = [&start.blocks[0].features, &start.blocks[1].features];
        let mut bases = init.clone();
        let dims = [bases[0].cols(), bases[1].cols()];
        for (order, params) in [(2, &[][..]), (3, &[]), (4, &[]), (4, &[0.3, 0.])] {
            let readout = frame(dims, order);
            let Some(result) = fit(blocks, &bases, &response, readout, 20, params)? else { continue };
            bases = result.bases;
            if result.loss > 1e-8 {
                continue;
            }
            let z = Mat::hstack(&[&blocks[0].matmul(&bases[0]), &blocks[1].matmul(&bases[1])]);
            if !exposed(&z, &result.beta, readout, dims[0])? {
                continue;
            }
            let coordinates: [Vec<Expr>; 2] = std::array::from_fn(|side| {
                let (group, block, basis) = (&start.cut[side], &start.blocks[side], &bases[side]);
                let inputs: Vec<Expr> = group.iter().map(|&j| (&symbols[j] - Expr::float(c[j])) / Expr::float(h[j])).collect();
                let quadratic = words(group.len(), 2);
                let offsets: Vec<f64> = block.center.iter().zip(&block.scale).map(|(m, t)| m / t).collect();
                (0..basis.cols())
                    .map(|b| {
                        let v = basis.col(b);
                        let weights: Vec<f64> = v.iter().zip(&block.scale).map(|(a, t)| a / t).collect();
                        polynomial(&inputs, &quadratic, &weights) - Expr::float(dot(&offsets, &v))
                    })
                    .collect()
            });
            let state: Vec<Expr> = coordinates.iter().flatten().cloned().collect();
            let mut expr = polynomial(&state, &readout.words, &result.beta);
            if let [slope, offset] = *result.params.as_slice() {
                let inside = (Expr::float(slope) * expr + Expr::float(offset)) / Expr::float((1. - offset * offset).sqrt());
                expr = (inside.asinh() - Expr::float(offset.atanh())) / Expr::float(slope);
            }
            let expr = Expr::float(shift) + Expr::float(sd) * expr;
            let predicted = columns.eval(&expr);
            if predicted.iter().all(|v| v.is_finite()) && max_nan(predicted.iter().zip(y).map(|(p, v)| (p - v).abs())) < 1e-7 * sd {
                let diagnostics = Diagnostics::Grassmann { order, loss: result.loss };
                return Ok(Some(VectorState::new(start.cut.clone(), dims, coordinates, Some(expr), diagnostics)));
            }
        }
        Ok(None)
    };
    let ended = AtomicUsize::new(usize::MAX);
    let outcomes: Vec<Option<Result<Option<VectorState>, Error>>> = selected
        .par_iter()
        .enumerate()
        .map(|(rank, (_, start, init))| {
            if ended.load(Ordering::Relaxed) < rank {
                return None;
            }
            let outcome = refine(start, init);
            if !matches!(outcome, Ok(None)) {
                ended.fetch_min(rank, Ordering::Relaxed);
            }
            Some(outcome)
        })
        .collect();
    for outcome in outcomes {
        let state = outcome.expect("only candidates after the end of the search are skipped")?;
        if state.is_some() {
            return Ok(state);
        }
    }
    Ok(None)
}
