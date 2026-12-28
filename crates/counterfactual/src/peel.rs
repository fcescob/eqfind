use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;

use eqfind_core::linalg::{dot, lstsq, max_abs, mean, norm, ptp, qr};
use eqfind_core::{Expr, Mat};
use eqfind_observable::observables::monomials;
use eqfind_ring::lm::{self, Residuals};
use rayon::prelude::*;

use crate::race::{Abandon, race};
use crate::support::{binomial, max_nan, min_nan};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Link {
    Sin,
    Tanh,
    Atan,
    Saturate,
}

impl Link {
    const ALL: [Link; 4] = [Link::Sin, Link::Tanh, Link::Atan, Link::Saturate];

    fn forward(self, t: &Expr) -> Expr {
        match self {
            Link::Sin => t.sin(),
            Link::Tanh => t.tanh(),
            Link::Atan => t.atan(),
            Link::Saturate => t / (1 + t * t).sqrt(),
        }
    }
}

fn inverse(z: &[f64], link: Link, k: f64, u: &mut [f64], du: &mut [f64]) -> bool {
    if !(0.005 < k && k < 100.) {
        return false;
    }
    if link == Link::Atan {
        let mut peak = 0f64;
        let mut nan = false;
        for &v in z {
            let t = (k * v).abs();
            nan |= t.is_nan();
            peak = peak.max(t);
        }
        if !nan && peak >= 1.55 {
            return false;
        }
        for ((o, d), &v) in u.iter_mut().zip(du.iter_mut()).zip(z) {
            let tan = (k * v).tan();
            *o = tan / k;
            *d = 1. + tan * tan;
        }
        return true;
    }
    let mut least = f64::INFINITY;
    let mut nan = false;
    for (d, &v) in du.iter_mut().zip(z) {
        let t = k * v;
        let h = 1. - t * t;
        nan |= h.is_nan();
        least = least.min(h);
        *d = h;
    }
    if !nan && least <= 1e-8 {
        return false;
    }
    match link {
        Link::Sin => {
            for ((o, d), &v) in u.iter_mut().zip(du.iter_mut()).zip(z) {
                *o = (k * v).asin() / k;
                *d = 1. / d.sqrt();
            }
        }
        Link::Tanh => {
            for ((o, d), &v) in u.iter_mut().zip(du.iter_mut()).zip(z) {
                *o = (k * v).atanh() / k;
                *d = 1. / *d;
            }
        }
        _ => {
            for ((o, d), &v) in u.iter_mut().zip(du.iter_mut()).zip(z) {
                *o = v / d.sqrt();
                *d = d.powf(-1.5);
            }
        }
    }
    true
}

#[derive(Clone, Debug)]
struct Path {
    steps: Vec<(usize, Link)>,
    parameters: Vec<f64>,
    remaining: Vec<usize>,
    tail: Vec<f64>,
    loss: f64,
}

fn residual(z: &[f64], q: &Mat) -> Vec<f64> {
    let shadow = q.matvec(&q.tmatvec(z));
    z.iter().zip(&shadow).map(|(a, b)| a - b).collect()
}

#[derive(Clone, Default)]
struct Stage {
    u: Vec<f64>,
    du: Vec<f64>,
    den: Vec<f64>,
    w: Vec<f64>,
    k: f64,
}

struct Chain<'a> {
    columns: &'a [Vec<f64>],
    y: &'a [f64],
    steps: &'a [(usize, Link)],
    stages: Vec<Stage>,
}

impl<'a> Chain<'a> {
    fn new(columns: &'a [Vec<f64>], y: &'a [f64], steps: &'a [(usize, Link)]) -> Chain<'a> {
        let n = y.len();
        let blank = Stage { u: vec![0.; n], du: vec![0.; n], den: vec![0.; n], w: vec![0.; n], k: 0. };
        Chain { columns, y, steps, stages: vec![blank; steps.len()] }
    }

    fn advance(&mut self, p: &[f64]) -> bool {
        for (j, &(i, link)) in self.steps.iter().enumerate() {
            let (done, rest) = self.stages.split_at_mut(j);
            let stage = &mut rest[0];
            let x = &self.columns[i];
            let (k, a, b) = (p[3 * j], p[3 * j + 1], p[3 * j + 2]);
            for (d, &xv) in stage.den.iter_mut().zip(x) {
                *d = 1. + b * xv;
            }
            if min_nan(&stage.den) < 0.05 {
                return false;
            }
            let input: &[f64] = if j == 0 { self.y } else { &done[j - 1].w };
            if !inverse(input, link, k, &mut stage.u, &mut stage.du) {
                return false;
            }
            for (((w, &u), &xv), &d) in stage.w.iter_mut().zip(&stage.u).zip(x).zip(&stage.den) {
                *w = (u - a * xv) / d;
            }
            stage.k = k;
        }
        true
    }

    fn tail(&self) -> &[f64] {
        match self.stages.last() {
            Some(stage) => &stage.w,
            None => self.y,
        }
    }

    fn jacobian(&self, out: &mut Mat) {
        let n = self.y.len();
        for (j, (&(i, _), stage)) in self.steps.iter().zip(&self.stages).enumerate() {
            let x = &self.columns[i];
            let col = 3 * j;
            let input: &[f64] = if j == 0 { self.y } else { &self.stages[j - 1].w };
            for row in 0..n {
                let (z, u, du, den, w) = (input[row], stage.u[row], stage.du[row], stage.den[row], stage.w[row]);
                let line = out.row_mut(row);
                if col > 0 {
                    let factor = du / den;
                    for v in &mut line[..col] {
                        *v *= factor;
                    }
                }
                line[col] = (du * z - u) / (stage.k * den);
                line[col + 1] = -x[row] / den;
                line[col + 2] = w * line[col + 1];
            }
        }
    }
}

struct Defect<'a> {
    chain: Chain<'a>,
    q: &'a Mat,
    v: Vec<f64>,
    size: f64,
    error: Vec<f64>,
    jac: Mat,
    valid: bool,
    at: Vec<f64>,
}

impl Defect<'_> {
    fn current(&self, p: &[f64]) -> bool {
        self.valid && self.at.iter().zip(p).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    fn evaluate(&mut self, p: &[f64]) -> bool {
        if self.current(p) {
            return true;
        }
        self.valid = false;
        if !self.chain.advance(p) {
            return false;
        }
        let tail = self.chain.tail();
        let center = mean(tail);
        for (v, &z) in self.v.iter_mut().zip(tail) {
            *v = z - center;
        }
        self.size = norm(&self.v);
        if !(self.size > 1e-10) {
            return false;
        }
        let shadow = self.q.matvec(&self.q.tmatvec(&self.v));
        for ((e, &v), &s) in self.error.iter_mut().zip(&self.v).zip(&shadow) {
            *e = (v - s) / self.size;
        }
        self.at.copy_from_slice(p);
        self.valid = true;
        true
    }
}

impl Residuals for Defect<'_> {
    fn residuals(&mut self, x: &[f64], out: &mut [f64]) {
        if self.evaluate(x) {
            out.copy_from_slice(&self.error);
        } else {
            out.fill(2.);
        }
    }

    fn jacobian(&mut self, out: &mut [f64]) {
        if !self.valid {
            out.fill(0.);
            return;
        }
        let n = self.v.len();
        self.chain.jacobian(&mut self.jac);
        let cols = self.jac.cols();
        let scaled: Vec<f64> = self.v.iter().map(|v| v / self.size).collect();
        let pull = self.jac.tmatvec(&scaled);
        let shadow = self.q.matmul(&self.q.t_matmul(&self.jac));
        for row in 0..n {
            let (j, s, e) = (self.jac.row(row), shadow.row(row), self.error[row]);
            for c in 0..cols {
                out[row + n * c] = (j[c] - s[c] - e * pull[c]) / self.size;
            }
        }
    }
}

fn solve(columns: &[Vec<f64>], y: &[f64], base: &Path, job: &Refit) -> Option<Path> {
    let n = y.len();
    let mut seq = base.steps.clone();
    seq.push((job.input, job.link));
    let remaining: Vec<usize> = base.remaining.iter().copied().filter(|&j| j != job.input).collect();
    let mut initial = base.parameters.clone();
    initial.extend_from_slice(&job.start);
    let mut problem = Defect {
        chain: Chain::new(columns, y, &seq),
        q: &job.basis,
        v: vec![0.; n],
        size: 0.,
        error: vec![0.; n],
        jac: Mat::zeros(n, initial.len()),
        valid: false,
        at: vec![0.; initial.len()],
    };
    if !problem.evaluate(&initial) {
        return None;
    }
    let options = lm::Options { ftol: 1e-13, xtol: 1e-13, gtol: 1e-13, max_nfev: job.steps };
    let solution = lm::least_squares(&mut problem, &initial, n, &options)?;
    if !problem.current(&solution.x) && !problem.chain.advance(&solution.x) {
        return None;
    }
    let tail = problem.chain.stages.pop()?.w;
    Some(Path { steps: seq, parameters: solution.x, remaining, tail, loss: (2. * solution.cost).sqrt() })
}

fn seeds(images: &[Images], x: &[f64], q: &Mat, dx: &[f64]) -> Vec<(f64, Link, [f64; 3])> {
    let mut out = Vec::new();
    let size = dot(dx, dx);
    if size < 1e-12 {
        return out;
    }
    let bound = 0.7 / max_abs(x);
    let mut signal = vec![0.; x.len()];
    let mut cross = vec![0.; x.len()];
    for Images { link, starts } in images {
        let mut best: Option<(f64, [f64; 3])> = None;
        for &(k, ref u) in starts {
            let mut a = dot(dx, u) / size;
            for (((s, c), &u), &x) in signal.iter_mut().zip(&mut cross).zip(u).zip(x) {
                *s = u - a * x;
                *c = x * *s;
            }
            let beta = dot(dx, &cross) / size;
            let mut delta = residual(&cross, q);
            for (d, &v) in delta.iter_mut().zip(dx) {
                *d -= beta * v;
            }
            let spread = dot(&delta, &delta);
            let mut b = dot(&delta, &signal) / if spread > 1e-12 { spread } else { 1e-12 };
            if b < -bound {
                b = -bound;
            } else if b > bound {
                b = bound;
            }
            a -= beta * b;
            for ((w, &u), &x) in signal.iter_mut().zip(u).zip(x) {
                *w = (u - a * x) / (1. + b * x);
            }
            let center = mean(&signal);
            for (dst, &v) in cross.iter_mut().zip(&signal) {
                *dst = v - center;
            }
            let scale = norm(&cross);
            let loss = norm(&residual(&signal, q)) / if scale > 1e-12 { scale } else { 1e-12 };
            if best.is_none_or(|(least, _)| loss < least) {
                best = Some((loss, [k, a, b]));
            }
        }
        if let Some((loss, p)) = best {
            out.push((loss, *link, p));
        }
    }
    out
}

struct Images {
    link: Link,
    starts: Vec<(f64, Vec<f64>)>,
}

fn images(z: &[f64]) -> Vec<Images> {
    let peak = max_abs(z);
    if peak == 0. {
        return Vec::new();
    }
    let mut du = vec![0.; z.len()];
    let mut out = Vec::with_capacity(Link::ALL.len());
    for link in Link::ALL {
        let limit = (if link == Link::Atan { 1.45 } else { 0.97 }) / peak;
        let mut starts = Vec::with_capacity(2);
        for k in [if limit < 1. { limit } else { 1. }, limit * 0.72] {
            let mut u = vec![0.; z.len()];
            if inverse(z, link, k, &mut u, &mut du) {
                starts.push((k, u));
            }
        }
        out.push(Images { link, starts });
    }
    out
}

fn number(v: f64) -> Expr {
    if v.abs() < 1e-12 { Expr::zero() } else { Expr::float(v) }
}

fn decode(x: &Mat, path: &Path) -> Option<Expr> {
    let n = x.rows();
    let width = path.remaining.len() + 1;
    let mut a = Mat::zeros(n, width);
    for row in 0..n {
        let line = a.row_mut(row);
        line[0] = 1.;
        for (o, &j) in line[1..].iter_mut().zip(&path.remaining) {
            *o = x[(row, j)];
        }
    }
    let co = lstsq(&a, &path.tail, Some(1e-10)).ok()?.x;
    let fitted = a.matvec(&co);
    let miss: Vec<f64> = fitted.iter().zip(&path.tail).map(|(f, t)| f - t).collect();
    let center = mean(&path.tail);
    let centered: Vec<f64> = path.tail.iter().map(|t| t - center).collect();
    if norm(&miss) > 1e-9 * norm(&centered) {
        return None;
    }
    let mut state = number(co[0]) + Expr::sum(path.remaining.iter().zip(&co[1..]).map(|(&i, &k)| number(k) * Expr::sym(i)));
    for (step, (&(i, link), p)) in path.steps.iter().rev().zip(path.parameters.as_chunks::<3>().0.iter().rev()).enumerate() {
        let name = Expr::symbol(&format!("u{step}"));
        let (k, a, b) = (number(p[0]), number(p[1]), number(p[2]));
        let xi = Expr::sym(i);
        let rhs = link.forward(&(&k * (&a * &xi + (1 + &b * &xi) * &name))) / &k;
        state = rhs.subs(&name, &state);
    }
    Some(state)
}

struct Move {
    path: usize,
    input: usize,
    basis: Arc<Mat>,
    quotient: Arc<Vec<f64>>,
}

struct Refit {
    path: usize,
    input: usize,
    link: Link,
    start: [f64; 3],
    basis: Arc<Mat>,
    steps: usize,
}

enum Outcome {
    Nothing,
    Path(Path),
    Model(Box<Expr>),
}

pub(crate) fn recover_within(x: &Mat, y: &[f64], abandoned: &Abandon) -> Option<Expr> {
    let (n, d) = x.shape();
    let peak = max_nan(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let columns = x.columns();
    if !(2..=8).contains(&d) || n < 96 || !(0.01 < peak && peak < 100.) || columns.iter().any(|c| ptp(c) == 0.) {
        return None;
    }
    let affine = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
    let q = qr(&affine).0;
    let center = mean(y);
    let centered: Vec<f64> = y.iter().map(|v| v - center).collect();
    if norm(&residual(y, &q)) > 0.65 * norm(&centered) {
        return None;
    }
    let mut bases: HashMap<Vec<usize>, Arc<Mat>> = HashMap::new();
    let mut basis = |remaining: &[usize]| -> Arc<Mat> {
        bases
            .entry(remaining.to_vec())
            .or_insert_with(|| {
                let count = remaining.len();
                let degree = if count == 1 { 1 } else { (2..=5).rev().find(|&i| 3 * binomial(count + i, i) <= n).unwrap_or(2) };
                let h = monomials(&x.select_cols(remaining), degree);
                Arc::new(qr(&h).0)
            })
            .clone()
    };
    let mut quotients: HashMap<(Vec<usize>, usize), Arc<Vec<f64>>> = HashMap::new();
    let mut paths = vec![Path { steps: Vec::new(), parameters: Vec::new(), remaining: (0..d).collect(), tail: y.to_vec(), loss: 1. }];
    for depth in 0..d - 1 {
        let mut moves: Vec<Move> = Vec::new();
        for (at, path) in paths.iter().enumerate() {
            for &i in &path.remaining {
                let remaining: Vec<usize> = path.remaining.iter().copied().filter(|&k| k != i).collect();
                let basis = basis(&remaining);
                let quotient = quotients.entry((remaining, i)).or_insert_with(|| Arc::new(residual(&columns[i], &basis))).clone();
                moves.push(Move { path: at, input: i, basis, quotient });
            }
        }
        let starts: Vec<_> = paths.iter().map(|path| images(&path.tail)).collect();
        let seeded: Vec<Vec<(f64, Link, [f64; 3])>> = moves.par_iter().map(|m| seeds(&starts[m.path], &columns[m.input], &m.basis, &m.quotient)).collect();
        let limit = if depth == 0 { 12 } else { 8 };
        let mut refits: Vec<Refit> = Vec::new();
        for (at, path) in paths.iter().enumerate() {
            let steps = if path.remaining.len() == 2 { 100 } else { 24 };
            let mut proposals: Vec<(f64, Refit)> = Vec::new();
            for (m, found) in moves.iter().zip(&seeded).filter(|(m, _)| m.path == at) {
                proposals
                    .extend(found.iter().map(|&(loss, link, start)| (loss, Refit { path: at, input: m.input, link, start, basis: m.basis.clone(), steps })));
            }
            proposals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            refits.extend(proposals.into_iter().take(limit).map(|(_, refit)| refit));
        }
        let run = race::<_, Infallible>(refits.len(), abandoned, &|k, _| {
            let job = &refits[k];
            let path = &paths[job.path];
            let Some(trial) = solve(&columns, y, path, job) else { return Ok((Outcome::Nothing, false)) };
            if trial.loss < 0.02
                && let Some(model) = decode(x, &trial)
            {
                return Ok((Outcome::Model(Box::new(model)), true));
            }
            Ok((Outcome::Path(trial), false))
        });
        let (outcomes, _) = match run {
            Ok(done) => done,
            Err(impossible) => match impossible {},
        };
        let mut candidates: Vec<Path> = Vec::new();
        for outcome in outcomes {
            match outcome {
                Outcome::Model(model) => return Some(*model),
                Outcome::Path(trial) if trial.loss < 0.18 => candidates.push(trial),
                _ => {}
            }
        }
        if candidates.is_empty() || abandoned() {
            break;
        }
        candidates.sort_by(|a, b| a.loss.partial_cmp(&b.loss).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(6);
        paths = candidates;
    }
    None
}
