use std::fmt;

use eqfind_linalg::Mat;

use crate::dop853_coefficients::{A, C, D, E3, E5, INTERPOLATOR_POWER, N_STAGES, N_STAGES_EXTENDED};
use crate::util::{EPS, fmadd, nextafter, np_maximum, pow, py_max, py_min};
use crate::zeros::{BrentqError, brentq};

const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.;
const ERROR_ESTIMATOR_ORDER: f64 = 7.;
const TOO_SMALL_STEP: &str = "Required step size is less than spacing between numbers.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IvpMethod {
    Dop853,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Atol {
    Scalar(f64),
    Vector(Vec<f64>),
}

pub type EventFn<'a> = dyn Fn(f64, &[f64]) -> f64 + 'a;

pub struct IvpEvent<'a> {
    pub fun: Box<EventFn<'a>>,
    pub terminal: usize,
    pub direction: f64,
}

impl<'a> IvpEvent<'a> {
    pub fn new(fun: impl Fn(f64, &[f64]) -> f64 + 'a) -> Self {
        Self { fun: Box::new(fun), terminal: 0, direction: 0. }
    }
}

pub struct IvpOptions<'a> {
    pub t_eval: Option<Vec<f64>>,
    pub events: Vec<IvpEvent<'a>>,
    pub rtol: f64,
    pub atol: Atol,
    pub max_step: f64,
    pub first_step: Option<f64>,
}

impl Default for IvpOptions<'_> {
    fn default() -> Self {
        Self { t_eval: None, events: Vec::new(), rtol: 1e-3, atol: Atol::Scalar(1e-6), max_step: f64::INFINITY, first_step: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IvpResult {
    pub t: Vec<f64>,
    pub y: Mat,
    pub t_events: Vec<Vec<f64>>,
    pub y_events: Vec<Vec<Vec<f64>>>,
    pub nfev: usize,
    pub status: i32,
    pub message: &'static str,
    pub success: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IvpError {
    NonFiniteInitialState,
    MaxStepNotPositive,
    FirstStepNotPositive,
    FirstStepTooLarge,
    AtolShape,
    AtolNegative,
    TEvalOutOfSpan,
    TEvalNotSorted,
    RhsSize,
    EventRoot(BrentqError),
}

impl fmt::Display for IvpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInitialState => f.write_str("All components of the initial state `y0` must be finite."),
            Self::MaxStepNotPositive => f.write_str("`max_step` must be positive."),
            Self::FirstStepNotPositive => f.write_str("`first_step` must be positive."),
            Self::FirstStepTooLarge => f.write_str("`first_step` exceeds bounds."),
            Self::AtolShape => f.write_str("`atol` has wrong shape."),
            Self::AtolNegative => f.write_str("`atol` must be positive."),
            Self::TEvalOutOfSpan => f.write_str("Values in `t_eval` are not within `t_span`."),
            Self::TEvalNotSorted => f.write_str("Values in `t_eval` are not properly sorted."),
            Self::RhsSize => f.write_str("`fun` returned a vector whose length differs from `y0`."),
            Self::EventRoot(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for IvpError {}

fn stage_sum(k: &[Vec<f64>], w: &[f64], rows: usize, out: &mut [f64]) {
    out.fill(0.);
    for (stage, &weight) in k[..rows].iter().zip(w) {
        for (acc, &v) in out.iter_mut().zip(stage) {
            *acc = fmadd(v, weight, *acc);
        }
    }
}

fn sum_squares(x: &[f64]) -> f64 {
    if let [a, b, c, d] = *x {
        return (a * a + c * c) + (b * b + d * d);
    }
    let mut acc = 0.;
    for v in x {
        acc += v * v;
    }
    acc
}

fn rms_norm(x: &[f64]) -> f64 {
    sum_squares(x).sqrt() / pow(x.len() as f64, 0.5)
}

struct DenseOutput {
    t_old: f64,
    h: f64,
    y_old: Vec<f64>,
    f: Vec<Vec<f64>>,
}

impl DenseOutput {
    fn eval(&self, t: f64) -> Vec<f64> {
        if self.f.is_empty() {
            return self.y_old.clone();
        }
        let x = (t - self.t_old) / self.h;
        let mut y = vec![0.; self.y_old.len()];
        for (i, f) in self.f.iter().rev().enumerate() {
            let factor = if i % 2 == 0 { x } else { 1. - x };
            for (yi, fi) in y.iter_mut().zip(f) {
                *yi += fi;
                *yi *= factor;
            }
        }
        for (yi, y0) in y.iter_mut().zip(&self.y_old) {
            *yi += y0;
        }
        y
    }
}

struct Dop853<F> {
    fun: F,
    n: usize,
    t: f64,
    y: Vec<f64>,
    t_old: Option<f64>,
    y_old: Vec<f64>,
    t_bound: f64,
    direction: f64,
    max_step: f64,
    rtol: f64,
    atol: Vec<f64>,
    f: Vec<f64>,
    h_abs: f64,
    h_previous: f64,
    k: Vec<Vec<f64>>,
    nfev: usize,
    finished: bool,
}

impl<F: FnMut(f64, &[f64]) -> Vec<f64>> Dop853<F> {
    fn rhs(&mut self, t: f64, y: &[f64]) -> Result<Vec<f64>, IvpError> {
        self.nfev += 1;
        let dy = (self.fun)(t, y);
        if dy.len() != self.n { Err(IvpError::RhsSize) } else { Ok(dy) }
    }

    fn new(fun: F, t0: f64, y0: &[f64], t_bound: f64, opts: &IvpOptions<'_>) -> Result<Self, IvpError> {
        let n = y0.len();
        if !y0.iter().all(|v| v.is_finite()) {
            return Err(IvpError::NonFiniteInitialState);
        }
        if opts.max_step <= 0. {
            return Err(IvpError::MaxStepNotPositive);
        }
        let rtol = if opts.rtol < 100. * EPS { np_maximum(opts.rtol, 100. * EPS) } else { opts.rtol };
        let atol = match &opts.atol {
            Atol::Scalar(a) => vec![*a; n],
            Atol::Vector(a) if a.len() == n => a.clone(),
            Atol::Vector(_) => return Err(IvpError::AtolShape),
        };
        if atol.iter().any(|&a| a < 0.) || matches!(opts.atol, Atol::Scalar(a) if a < 0.) {
            return Err(IvpError::AtolNegative);
        }
        let direction = if t_bound != t0 { crate::util::np_sign(t_bound - t0) } else { 1. };

        let mut solver = Self {
            fun,
            n,
            t: t0,
            y: y0.to_vec(),
            t_old: None,
            y_old: Vec::new(),
            t_bound,
            direction,
            max_step: opts.max_step,
            rtol,
            atol,
            f: Vec::new(),
            h_abs: 0.,
            h_previous: 0.,
            k: vec![vec![0.; n]; N_STAGES_EXTENDED],
            nfev: 0,
            finished: false,
        };
        solver.f = solver.rhs(t0, y0)?;
        solver.h_abs = match opts.first_step {
            None => solver.select_initial_step()?,
            Some(h) if h <= 0. => return Err(IvpError::FirstStepNotPositive),
            Some(h) if h > (t_bound - t0).abs() => return Err(IvpError::FirstStepTooLarge),
            Some(h) => h,
        };
        Ok(solver)
    }

    fn select_initial_step(&mut self) -> Result<f64, IvpError> {
        let n = self.n;
        if n == 0 {
            return Ok(f64::INFINITY);
        }
        let interval_length = (self.t_bound - self.t).abs();
        if interval_length == 0. {
            return Ok(0.);
        }
        let scale: Vec<f64> = (0..n).map(|i| self.atol[i] + self.y[i].abs() * self.rtol).collect();
        let d0 = rms_norm(&(0..n).map(|i| self.y[i] / scale[i]).collect::<Vec<_>>());
        let d1 = rms_norm(&(0..n).map(|i| self.f[i] / scale[i]).collect::<Vec<_>>());
        let h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 };
        let h0 = py_min(h0, interval_length);
        let step = h0 * self.direction;
        let y1: Vec<f64> = (0..n).map(|i| self.y[i] + step * self.f[i]).collect();
        let f1 = self.rhs(self.t + step, &y1)?;
        let d2 = rms_norm(&(0..n).map(|i| (f1[i] - self.f[i]) / scale[i]).collect::<Vec<_>>()) / h0;

        let h1 = if d1 <= 1e-15 && d2 <= 1e-15 { py_max(1e-6, h0 * 1e-3) } else { pow(0.01 / py_max(d1, d2), 1. / (ERROR_ESTIMATOR_ORDER + 1.)) };
        Ok(py_min(py_min(py_min(100. * h0, h1), interval_length), self.max_step))
    }

    fn rk_step(&mut self, t: f64, h: f64) -> Result<(Vec<f64>, Vec<f64>), IvpError> {
        let n = self.n;
        let mut dy = vec![0.; n];
        self.k[0].copy_from_slice(&self.f);
        for s in 1..N_STAGES {
            stage_sum(&self.k, &A[s], s, &mut dy);
            let y_stage: Vec<f64> = (0..n).map(|i| self.y[i] + dy[i] * h).collect();
            self.k[s] = self.rhs(t + C[s] * h, &y_stage)?;
        }
        stage_sum(&self.k, &A[N_STAGES], N_STAGES, &mut dy);
        let y_new: Vec<f64> = (0..n).map(|i| self.y[i] + h * dy[i]).collect();
        let f_new = self.rhs(t + h, &y_new)?;
        self.k[N_STAGES].copy_from_slice(&f_new);
        Ok((y_new, f_new))
    }

    fn estimate_error_norm(&self, h: f64, scale: &[f64]) -> f64 {
        let n = self.n;
        let mut err5 = vec![0.; n];
        let mut err3 = vec![0.; n];
        stage_sum(&self.k, &E5, N_STAGES + 1, &mut err5);
        stage_sum(&self.k, &E3, N_STAGES + 1, &mut err3);
        for i in 0..n {
            err5[i] /= scale[i];
            err3[i] /= scale[i];
        }
        let err5_norm_2 = pow(sum_squares(&err5).sqrt(), 2.);
        let err3_norm_2 = pow(sum_squares(&err3).sqrt(), 2.);
        if err5_norm_2 == 0. && err3_norm_2 == 0. {
            return 0.;
        }
        let denom = err5_norm_2 + 0.01 * err3_norm_2;
        h.abs() * err5_norm_2 / (denom * n as f64).sqrt()
    }

    fn step_impl(&mut self) -> Result<bool, IvpError> {
        let t = self.t;
        let n = self.n;
        let min_step = 10. * (nextafter(t, self.direction * f64::INFINITY) - t).abs();
        let mut h_abs = if self.h_abs > self.max_step {
            self.max_step
        } else if self.h_abs < min_step {
            min_step
        } else {
            self.h_abs
        };

        let mut step_rejected = false;
        loop {
            if h_abs < min_step {
                return Ok(false);
            }
            let mut h = h_abs * self.direction;
            let mut t_new = t + h;
            if self.direction * (t_new - self.t_bound) > 0. {
                t_new = self.t_bound;
            }
            h = t_new - t;
            h_abs = h.abs();

            let (y_new, f_new) = self.rk_step(t, h)?;
            let scale: Vec<f64> = (0..n).map(|i| self.atol[i] + np_maximum(self.y[i].abs(), y_new[i].abs()) * self.rtol).collect();
            let error_norm = self.estimate_error_norm(h, &scale);

            if error_norm < 1. {
                let mut factor = if error_norm == 0. { MAX_FACTOR } else { py_min(MAX_FACTOR, SAFETY * pow(error_norm, -1. / (ERROR_ESTIMATOR_ORDER + 1.))) };
                if step_rejected {
                    factor = py_min(1., factor);
                }
                h_abs *= factor;

                self.h_previous = h;
                self.y_old = std::mem::replace(&mut self.y, y_new);
                self.t = t_new;
                self.h_abs = h_abs;
                self.f = f_new;
                return Ok(true);
            }
            h_abs *= py_max(MIN_FACTOR, SAFETY * pow(error_norm, -1. / (ERROR_ESTIMATOR_ORDER + 1.)));
            step_rejected = true;
        }
    }

    fn step(&mut self) -> Result<bool, IvpError> {
        if self.n == 0 || self.t == self.t_bound {
            self.t_old = Some(self.t);
            self.y_old = self.y.clone();
            self.t = self.t_bound;
            self.finished = true;
            return Ok(true);
        }
        let t = self.t;
        if !self.step_impl()? {
            return Ok(false);
        }
        self.t_old = Some(t);
        if self.direction * (self.t - self.t_bound) >= 0. {
            self.finished = true;
        }
        Ok(true)
    }

    fn dense_output(&mut self) -> Result<DenseOutput, IvpError> {
        let t_old = self.t_old.expect("dense output is requested after a step");
        if self.n == 0 || self.t == t_old {
            return Ok(DenseOutput { t_old, h: 0., y_old: self.y.clone(), f: Vec::new() });
        }
        let n = self.n;
        let h = self.h_previous;
        let mut dy = vec![0.; n];
        for s in N_STAGES + 1..N_STAGES_EXTENDED {
            stage_sum(&self.k, &A[s], s, &mut dy);
            let y_stage: Vec<f64> = (0..n).map(|i| self.y_old[i] + dy[i] * h).collect();
            self.k[s] = self.rhs(t_old + C[s] * h, &y_stage)?;
        }

        let mut f = vec![vec![0.; n]; INTERPOLATOR_POWER];
        let f_old = &self.k[0];
        for i in 0..n {
            let delta_y = self.y[i] - self.y_old[i];
            f[0][i] = delta_y;
            f[1][i] = h * f_old[i] - delta_y;
            f[2][i] = 2. * delta_y - h * (self.f[i] + f_old[i]);
        }
        for (row, weights) in D.iter().enumerate() {
            stage_sum(&self.k, weights, N_STAGES_EXTENDED, &mut dy);
            for i in 0..n {
                f[3 + row][i] = h * dy[i];
            }
        }
        Ok(DenseOutput { t_old, h: self.t - t_old, y_old: self.y_old.clone(), f })
    }
}

fn searchsorted(a: &[f64], v: f64, right: bool) -> usize {
    a.partition_point(|&x| if right { x <= v } else { x < v })
}

pub fn solve_ivp<F>(fun: F, t_span: (f64, f64), y0: &[f64], method: IvpMethod, opts: &IvpOptions<'_>) -> Result<IvpResult, IvpError>
where
    F: FnMut(f64, &[f64]) -> Vec<f64>,
{
    let IvpMethod::Dop853 = method;
    let (t0, tf) = t_span;
    let n = y0.len();

    let mut t_eval = opts.t_eval.clone();
    let mut t_eval_i = 0;
    if let Some(te) = t_eval.as_mut() {
        let (lo, hi) = (py_min(t0, tf), py_max(t0, tf));
        if te.iter().any(|&t| t < lo || t > hi) {
            return Err(IvpError::TEvalOutOfSpan);
        }
        let unsorted = te.windows(2).any(|w| (tf > t0 && w[1] - w[0] <= 0.) || (tf < t0 && w[1] - w[0] >= 0.));
        if unsorted {
            return Err(IvpError::TEvalNotSorted);
        }
        if tf <= t0 {
            te.reverse();
            t_eval_i = te.len();
        }
    }

    let mut solver = Dop853::new(fun, t0, y0, tf, opts)?;

    let mut ts: Vec<f64> = Vec::new();
    let mut ys: Vec<Vec<f64>> = Vec::new();
    if t_eval.is_none() {
        ts.push(t0);
        ys.push(y0.to_vec());
    }

    let events = &opts.events;
    let max_events: Vec<f64> = events.iter().map(|e| if e.terminal == 0 { f64::INFINITY } else { e.terminal as f64 }).collect();
    let mut event_count = vec![0f64; events.len()];
    let mut g: Vec<f64> = events.iter().map(|e| (e.fun)(t0, y0)).collect();
    let mut t_events = vec![Vec::new(); events.len()];
    let mut y_events = vec![Vec::new(); events.len()];

    let mut status = None;
    while status.is_none() {
        if !solver.step()? {
            status = Some(-1);
            break;
        }
        if solver.finished {
            status = Some(0);
        }

        let t_old = solver.t_old.expect("a step was taken");
        let mut t = solver.t;
        let mut y = solver.y.clone();
        let mut sol: Option<DenseOutput> = None;

        if !events.is_empty() {
            let g_new: Vec<f64> = events.iter().map(|e| (e.fun)(t, &y)).collect();
            let mut active: Vec<usize> = (0..events.len())
                .filter(|&i| {
                    let up = g[i] <= 0. && g_new[i] >= 0.;
                    let down = g[i] >= 0. && g_new[i] <= 0.;
                    let direction = events[i].direction;
                    (up && direction > 0.) || (down && direction < 0.) || ((up || down) && direction == 0.)
                })
                .collect();
            if !active.is_empty() {
                let dense = solver.dense_output()?;
                for &i in &active {
                    event_count[i] += 1.;
                }
                let mut roots = Vec::with_capacity(active.len());
                for &i in &active {
                    let root = brentq(|s| (events[i].fun)(s, &dense.eval(s)), t_old, t, 4. * EPS, 4. * EPS, crate::zeros::BRENTQ_MAXITER)
                        .map_err(IvpError::EventRoot)?;
                    roots.push(root.root);
                }
                let terminate = active.iter().any(|&i| event_count[i] >= max_events[i]);
                if terminate {
                    let mut order: Vec<usize> = (0..active.len()).collect();
                    if t > t_old {
                        order.sort_by(|&a, &b| roots[a].total_cmp(&roots[b]));
                    } else {
                        order.sort_by(|&a, &b| roots[b].total_cmp(&roots[a]));
                    }
                    active = order.iter().map(|&k| active[k]).collect();
                    roots = order.iter().map(|&k| roots[k]).collect();
                    let cut = active.iter().position(|&i| event_count[i] >= max_events[i]).expect("a terminal event is active");
                    active.truncate(cut + 1);
                    roots.truncate(cut + 1);
                }
                for (&e, &te) in active.iter().zip(&roots) {
                    t_events[e].push(te);
                    y_events[e].push(dense.eval(te));
                }
                if terminate {
                    status = Some(1);
                    t = *roots.last().expect("a terminal event has a root");
                    y = dense.eval(t);
                }
                sol = Some(dense);
            }
            g = g_new;
        }

        match &t_eval {
            None => {
                ts.push(t);
                ys.push(y);
            }
            Some(te) => {
                let (start, end, new_cursor) = if solver.direction > 0. {
                    let new_i = searchsorted(te, t, true);
                    (t_eval_i, new_i, new_i)
                } else {
                    let new_i = searchsorted(te, t, false);
                    (new_i, t_eval_i, new_i)
                };
                if start < end {
                    let dense = match sol.take() {
                        Some(dense) => dense,
                        None => solver.dense_output()?,
                    };
                    let reached = &te[start..end];
                    if solver.direction > 0. {
                        for &tk in reached {
                            ts.push(tk);
                            ys.push(dense.eval(tk));
                        }
                    } else {
                        for &tk in reached.iter().rev() {
                            ts.push(tk);
                            ys.push(dense.eval(tk));
                        }
                    }
                    t_eval_i = new_cursor;
                }
            }
        }
    }

    let status = status.expect("the loop ends with a status");
    let message = match status {
        0 => "The solver successfully reached the end of the integration interval.",
        1 => "A termination event occurred.",
        _ => TOO_SMALL_STEP,
    };
    let y = Mat::from_fn(n, ts.len(), |i, k| ys[k][i]);
    Ok(IvpResult { t: ts, y, t_events, y_events, nfev: solver.nfev, status, message, success: status >= 0 })
}
