#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod active;
mod angles;
pub mod ask;
pub mod blackbox;
mod blocks;
mod bypass_algebra;
mod carrier;
mod character_closure;
mod closure;
mod cone;
mod conjugates;
pub mod constraints;
mod contact;
mod continuation;
mod continuous_fold;
mod contraction;
mod contrast_profile;
mod covariants;
mod cross_sections;
mod descent;
pub mod discriminate;
mod dispatch;
mod elastic;
mod exp_charts;
mod exp_tower;
mod extinction;
mod factor_denoise;
mod factor_graph;
mod folded_links;
mod forest_rank;
mod fourier;
mod generated_factors;
mod generated_support;
pub mod geometry;
mod graph_cut;
mod hidden_number;
mod imitation;
mod implicit_basis;
mod invariant_exp;
mod invariant_ratio;
mod invariant_wave;
mod inverse;
mod jet_inverse;
mod laurent_lift;
mod local_expert;
mod log_balance;
mod log_pencil;
mod log_tower;
mod meeting;
mod metric_forms;
mod mixed_link;
mod modulation;
mod modulation_rank;
mod moments;
mod order;
mod oscillator;
mod partition;
mod phase_geometry;
mod phase_lifts;
mod phase_sieve;
mod phase_tree;
mod phase_volume;
mod polarization;
mod pole_pencil;
mod pole_profile;
mod polish;
mod poly_waves;
mod product_fields;
mod profiled;
mod quadratic_field;
mod quotient_sum;
mod radial;
mod radical;
mod reduction;
mod remainder;
mod resonances;
pub mod robust;
mod scalar_chain;
mod scalar_wave;
mod secants;
mod shape_expert;
mod sheets;
mod shifted_charts;
mod shortest;
mod sketches;
mod smooth_expert;
mod sparse_products;
mod spectral_denoise;
mod spectral_rates;
mod square_profiles;
mod superposition;
mod surface_links;
mod tangent_charts;
pub mod tensor;
mod tensor_fit;
mod two_numbers;
mod wave_physics;
mod waveforms;
mod wide;
mod wide_physics;
mod wide_rational;
mod wide_tree;
mod winding;
mod winding_rank;

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use eqfind_certify::replay;
use eqfind_core::check::{self, Aside, fvu};
use eqfind_core::constants::{coefficient, constant};
use eqfind_core::linalg::{max_abs, ptp};
pub use eqfind_core::schedule;
use eqfind_core::values;
pub use eqfind_core::{Expr, Formula, Hypothesis, Kind, Mat};
pub use eqfind_extend as extend;
use eqfind_extend::{Decision, Model, Status};
pub use eqfind_frontier::{Proposer, Request};
pub use eqfind_native::{Program, parse_program};
pub use eqfind_neural::LoadError;
use eqfind_npyrand::Generator;
use imitation::matched;
pub use schedule::Schedule;
use schedule::{Pending, Speculation};
use shortest::{Opening, Shortest};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitError {
    Shape,
    PredictionShape,
    NonFinite,
    Degenerate,
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FitError::Shape => "expected >=24 rows, 1-128 inputs and one response vector",
            FitError::PredictionShape => "expected >=6 rows, 1-128 inputs and one response vector",
            FitError::NonFinite => "expected finite observations",
            FitError::Degenerate => "the observations admit no approximation",
        })
    }
}

impl std::error::Error for FitError {}

#[derive(Clone)]
pub struct Options {
    pub schedule: Schedule,
    pub frontier: bool,
    pub proposer: Option<Arc<dyn Proposer + Send + Sync>>,
    pub extend: bool,
}

impl std::fmt::Debug for Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("schedule", &self.schedule)
            .field("frontier", &self.frontier)
            .field("proposer", &self.proposer.as_ref().map(|_| "..."))
            .field("extend", &self.extend)
            .finish()
    }
}

impl Default for Options {
    fn default() -> Options {
        Options { schedule: Schedule::Sequential, frontier: true, proposer: None, extend: true }
    }
}

impl Options {
    pub fn pipeline() -> Options {
        Options { frontier: false, extend: false, ..Options::default() }
    }
}

pub struct Neural {
    path: PathBuf,
    network: OnceLock<Result<eqfind_neural::Proposer, String>>,
}

impl Neural {
    pub fn open(path: impl AsRef<Path>) -> Result<Neural, LoadError> {
        let network = eqfind_neural::Proposer::open(&path)?;
        Ok(Neural { path: path.as_ref().to_path_buf(), network: OnceLock::from(Ok(network)) })
    }

    pub fn deferred(path: impl AsRef<Path>) -> Result<Neural, LoadError> {
        let path = path.as_ref().to_path_buf();
        let file = if path.is_dir() { path.join("model.safetensors") } else { path.clone() };
        std::fs::metadata(file).map_err(LoadError::Io)?;
        Ok(Neural { path, network: OnceLock::new() })
    }

    pub fn failure(&self) -> Option<&str> {
        match self.network.get() {
            Some(Err(why)) => Some(why),
            _ => None,
        }
    }
}

impl Proposer for Neural {
    fn propose(&self, x: &Mat, y: &[f64], request: &Request) -> Result<Vec<Program>, String> {
        let network = self.network.get_or_init(|| eqfind_neural::Proposer::open(&self.path).map_err(|e| e.to_string())).as_ref().map_err(String::clone)?;
        let sampling = eqfind_neural::Sampling {
            draws: request.draws,
            seed: request.seed,
            temperature: request.temperature,
            elementary: request.elementary,
            ..eqfind_neural::Sampling::default()
        };
        let programs = network.propose(x, y, &sampling).map_err(|e| e.to_string())?;
        Ok(programs.iter().map(|tokens| parse_program(tokens)).collect())
    }
}

#[derive(Clone, Debug)]
pub struct Fit {
    pub formula: Formula,
    pub extensions: Vec<Decision>,
}

fn snapped(expr: &Expr) -> Option<Expr> {
    let snap = |v: f64| if v.abs() < 1e-11 { Some(Expr::zero()) } else { coefficient(v) };
    if expr.floats().into_iter().any(|v| snap(v).is_none()) {
        return None;
    }
    let candidate = expr.map_floats(&snap);
    (!candidate.is_constant() && !candidate.has_special()).then_some(candidate)
}

fn symbolic_graph(expr: &Expr, method: &str, x: &Mat, y: &[f64]) -> Option<Formula> {
    matched(&snapped(expr)?, method, x, y)
}

fn symbolic(expr: &Expr, method: &str, x: &Mat, y: &[f64]) -> Option<Formula> {
    symbolic_graph(expr, method, x, y).or_else(|| {
        let gauged = polish::gauge(expr);
        (gauged != *expr).then(|| symbolic_graph(&gauged, method, x, y)).flatten()
    })
}

fn inverse_stage(x: &Mat, y: &[f64], schedule: Schedule) -> Option<Formula> {
    let (expr, method) = inverse::recover(x, y, &[], schedule)?;
    if let Some(compact) = symbolic_graph(&expr, &method, x, y)
        && (expr == compact.expression || replay(&compact.expression, x, y, Some(24)) <= 1e-8)
    {
        return Some(compact);
    }
    matched(&expr, &method, x, y)
}

fn closure_stage(x: &Mat, y: &[f64]) -> Option<Formula> {
    if !((4..=8).contains(&x.cols()) && y.len() >= 320) {
        return None;
    }
    let expr = closure::passive(x, y)?;
    matched(&expr, "closure", x, y).filter(|model| replay(&model.expression, x, y, Some(32)) <= 1e-8)
}

fn guided_stage(x: &Mat, y: &[f64]) -> Option<Formula> {
    let n = y.len();
    if n < 112 || x.cols() < 2 {
        return None;
    }
    let mut train = Generator::new(1807).permutation(n);
    train.truncate(448.min(7 * n / 8));
    let (panel, target) = (x.select_rows(&train), train.iter().map(|&i| y[i]).collect::<Vec<f64>>());
    let accept = |expr: &Expr, method: &str| matched(expr, method, x, y).filter(|_| replay(expr, x, y, Some(32)) <= 1e-8);
    let mut found = None;
    let _ = eqfind_guided::propose(&panel, &target, true, 2, &mut |expr| {
        found = accept(&expr, "attention:annihilator");
        found.is_some()
    });
    found.or_else(|| {
        let state = eqfind_guided::state(&panel, &target, true, 1).ok().flatten()?;
        accept(&state.expression?, "attention:partition")
    })
}

fn hidden_number_stage(x: &Mat, y: &[f64], schedule: Schedule) -> Option<Formula> {
    if x.cols() != 1 || !ordinary_unit(y) {
        return None;
    }
    hidden_number::recover(x, y, schedule)
}

fn two_numbers_stage(x: &Mat, y: &[f64], schedule: Schedule) -> Option<Formula> {
    if x.cols() != 1 || !ordinary_unit(y) {
        return None;
    }
    two_numbers::recover(x, y, schedule)
}

fn graph_stage(x: &Mat, y: &[f64], schedule: Schedule) -> Result<(Option<Formula>, Formula), FitError> {
    let outcome = eqfind_graph::search_with(x, y, schedule).map_err(|_| FitError::Degenerate)?;
    let mut fallback = Formula::new(polish::prune(&outcome.expression, x, y), x.cols(), outcome.method, y.len());
    fallback.kind = Kind::Approximate;
    fallback.estimated_rmse = Some(outcome.error);
    fallback.posterior = outcome.posterior;
    let exact = (!matches!(fallback.method.as_str(), "anova" | "constant")).then(|| symbolic(&fallback.expression, &fallback.method, x, y)).flatten().map(
        |mut exact| {
            exact.estimated_rmse = fallback.estimated_rmse;
            exact.posterior = fallback.posterior.clone();
            exact
        },
    );
    Ok((exact, fallback))
}

fn ordinary_unit(y: &[f64]) -> bool {
    (1e-60..=1e60).contains(&max_abs(y))
}

fn compiler_stage(x: &Mat, y: &[f64]) -> Option<Formula> {
    if y.len() < 112 || x.cols() < 2 || !ordinary_unit(y) {
        return None;
    }
    let program = eqfind_compiler::learn(x, y, true).ok().flatten()?;
    matched(&program.expression, &format!("compiler:{}", program.method), x, y)
}

fn atlas_stage(x: &Mat, y: &[f64]) -> Option<Formula> {
    if y.len() < 112 || x.cols() < 2 || !ordinary_unit(y) {
        return None;
    }
    let program = eqfind_atlas::learn(x, y, false)?;
    matched(&program.expression, &format!("compiler:{}", program.method), x, y)
}

fn observable_stage(x: &Mat, y: &[f64]) -> Option<Formula> {
    if y.len() < 96 || !ordinary_unit(y) {
        return None;
    }
    eqfind_observable::fit(x, y).map(|(model, _)| model)
}

fn counterfactual_stage(x: &Mat, y: &[f64]) -> Option<Formula> {
    if y.len() < 80 {
        return None;
    }
    let report = eqfind_counterfactual::recover(x, y, true).ok()?;
    if report.status != eqfind_counterfactual::Status::Verified {
        return None;
    }
    matched(&report.expression?, &format!("counterfactual:{}", report.method?.name()), x, y)
}

type Search = fn(&Mat, &[f64]) -> Option<Formula>;

const CHALLENGERS: [Search; 4] = [compiler_stage, atlas_stage, observable_stage, counterfactual_stage];

fn compiled(x: &Mat, y: &[f64]) -> Option<Formula> {
    CHALLENGERS[..2].iter().find_map(|challenge| challenge(x, y))
}

struct Base {
    formula: Formula,
    rival: Option<Shortest>,
    settled: bool,
}

impl From<Formula> for Base {
    fn from(formula: Formula) -> Base {
        Base { formula, rival: None, settled: false }
    }
}

impl Base {
    fn settled(formula: Formula) -> Base {
        Base { formula, rival: None, settled: true }
    }
}

fn opening_stage(x: &Mat, y: &[f64], full: bool, schedule: Schedule) -> Option<Result<Formula, Opening>> {
    let mut opening = Opening::new(x, y, full, schedule)?;
    Some(opening.at_once(x, y).ok_or(opening))
}

fn sequential(x: &Mat, y: &[f64], full: bool) -> Result<Base, FitError> {
    let opening = match opening_stage(x, y, full, Schedule::Sequential) {
        Some(Ok(law)) => return Ok(Base::settled(law)),
        opening => opening.and_then(Result::err),
    };
    if let Some(model) = inverse_stage(x, y, Schedule::Sequential)
        .or_else(|| closure_stage(x, y))
        .or_else(|| guided_stage(x, y))
        .or_else(|| hidden_number_stage(x, y, Schedule::Sequential))
    {
        return Ok(model.into());
    }
    if let Some(imitation) = imitation::known(x, y) {
        return Ok(compiled(x, y).unwrap_or(imitation).into());
    }
    let rival = match opening.and_then(|opening| opening.follow(x, y)) {
        Some(law) if law.settled => return Ok(Base::settled(law.formula)),
        rival => rival,
    };
    let (exact, fallback) = graph_stage(x, y, Schedule::Sequential)?;
    if let Some(model) = exact {
        return Ok(model.into());
    }
    if matched(&fallback.expression, &fallback.method, x, y).is_some() {
        return Ok(fallback.into());
    }
    if check::matched(&fallback.expression, &fallback.method, x, y).is_some() {
        return Ok(compiled(x, y).unwrap_or(fallback).into());
    }
    let formula = CHALLENGERS.iter().find_map(|challenge| challenge(x, y)).unwrap_or(fallback);
    Ok(Base { formula, rival, settled: false })
}

fn concurrent(x: &Mat, y: &[f64], full: bool) -> Result<Base, FitError> {
    let table = Arc::new((x.clone(), y.to_vec()));
    let speculation = Speculation::new();
    let start = |search: fn(&Mat, &[f64]) -> Option<Formula>| {
        let table = Arc::clone(&table);
        speculation.spawn(move || search(&table.0, &table.1))
    };
    let opening = {
        let table = Arc::clone(&table);
        speculation.spawn(move || opening_stage(&table.0, &table.1, full, Schedule::Concurrent))
    };
    let identities = [
        start(|x, y| inverse_stage(x, y, Schedule::Concurrent)),
        start(closure_stage),
        start(guided_stage),
        start(|x, y| hidden_number_stage(x, y, Schedule::Concurrent)),
    ];
    let opening = match opening.wait() {
        Some(Ok(law)) => return Ok(Base::settled(law)),
        opening => opening.and_then(Result::err),
    };
    let (short, graph, mut challengers) = check::setting_aside(Some(Aside::default()), || {
        let short = opening.map(|opening| {
            let table = Arc::clone(&table);
            speculation.spawn(move || opening.follow(&table.0, &table.1))
        });
        let graph = {
            let table = Arc::clone(&table);
            speculation.spawn(move || graph_stage(&table.0, &table.1, Schedule::Concurrent))
        };
        (short, graph, CHALLENGERS.map(start).into_iter())
    });
    for identity in identities {
        if let Some(model) = identity.wait() {
            return Ok(model.into());
        }
    }
    let mut compiled = || challengers.by_ref().take(2).find_map(Pending::wait);
    if let Some(imitation) = imitation::known(x, y) {
        return Ok(compiled().unwrap_or(imitation).into());
    }
    let rival = match short.and_then(Pending::wait) {
        Some(law) if law.settled => return Ok(Base::settled(law.formula)),
        rival => rival,
    };
    let (exact, fallback) = graph.wait()?;
    if let Some(model) = exact {
        return Ok(model.into());
    }
    if matched(&fallback.expression, &fallback.method, x, y).is_some() {
        return Ok(fallback.into());
    }
    if check::matched(&fallback.expression, &fallback.method, x, y).is_some() {
        return Ok(compiled().unwrap_or(fallback).into());
    }
    let formula = challengers.find_map(Pending::wait).unwrap_or(fallback);
    Ok(Base { formula, rival, settled: false })
}

fn passive(x: &Mat, y: &[f64], options: &Options, route: impl FnOnce() -> Option<Formula>) -> Result<Base, FitError> {
    if let Some(model) = eqfind_recursive::fit(x, y).and_then(|e| matched(&e, "recursive", x, y)) {
        return Ok(model.into());
    }
    if let Some(model) = eqfind_lift::fit(x, y).ok().flatten().and_then(|e| matched(&e, "lift", x, y)) {
        return Ok(model.into());
    }
    if let Some(model) = eqfind_nested::recover(x, y).and_then(|e| matched(&e, "nested", x, y)) {
        return Ok(model.into());
    }
    if let Some(model) = route() {
        return Ok(model.into());
    }
    match options.schedule {
        Schedule::Sequential => sequential(x, y, options.frontier),
        Schedule::Concurrent => concurrent(x, y, options.frontier),
    }
}

pub fn fit(x: &Mat, y: &[f64]) -> Result<Formula, FitError> {
    fit_with(x, y, &Options::default())
}

pub fn fit_with(x: &Mat, y: &[f64], options: &Options) -> Result<Formula, FitError> {
    fit_traced(x, y, options).map(|fit| fit.formula)
}

pub fn prediction_text(formula: &Formula, robust: bool) -> Option<(String, Option<String>)> {
    let expr = &formula.expression;
    if let Some(source) = &formula.numerical_source {
        let text = eqfind_core::Program::new(expr).numeric_text(250_000)?;
        return Some((text, (source != expr).then(|| source.to_string())));
    }
    Some((if robust { robust::prediction_text(expr)? } else { expr.to_string() }, None))
}

pub fn fit_traced(x: &Mat, y: &[f64], options: &Options) -> Result<Fit, FitError> {
    if x.cols() > wide::NARROW {
        return wide::fit(x, y, options);
    }
    let (mut fit, matches) = check::setting_aside(Some(Aside::default()), || {
        let fit = attempt(x, y, options)?;
        let formula = &fit.formula;
        if formula.numerical_source.is_some() {
            return Ok((fit, false));
        }
        if check::matched(&formula.expression, &formula.method, x, y).is_some() {
            return Ok((fit, true));
        }
        // Replaying the discarded candidates uses high precision. Only pay
        // that cost for a failed match; `known` verifies its return value.
        Ok(match imitation::known(x, y) {
            Some(formula) => (Fit { formula, extensions: Vec::new() }, true),
            None => (fit, false),
        })
    })?;
    let Formula { expression, method, .. } = &fit.formula;
    let law = matches.then(|| imitation::genuine(expression, x, y)).flatten();
    if let Some(law) = law {
        if law != *expression
            && let Some(model) = symbolic(&law, method, x, y).or_else(|| check::matched(&law, method, x, y))
        {
            (fit.formula.expression, fit.formula.kind) = (model.expression, model.kind);
        }
    } else if let Some(formula) = two_numbers_stage(x, y, options.schedule) {
        fit = Fit { formula, extensions: Vec::new() };
    }
    Ok(fit)
}

fn attempt(x: &Mat, y: &[f64], options: &Options) -> Result<Fit, FitError> {
    let mut reserve = None;
    let Base { formula, mut rival, settled } = pipeline(x, y, options, &mut reserve)?;
    if settled {
        return Ok(Fit { formula, extensions: Vec::new() });
    }
    let mut fit = finish(x, y, options, formula);
    let revisable = fit.formula.numerical_source.is_none() && !fit.extensions.iter().any(|e| matches!(e.status, Status::Submitted(_)));
    if revisable
        && let Some(expr) = polish::structural(&fit.formula.expression)
        && let Some(law) = matched(&expr, &fit.formula.method, x, y)
        && fvu(&values(&expr, x), y).is_some_and(|s| s <= 1e-22)
        && replay(&expr, x, y, Some(24)) <= 1e-8
    {
        fit.formula.expression = law.expression;
        fit.formula.kind = law.kind;
    }
    if y.len() >= 240
        && fit.formula.kind == Kind::Approximate
        && revisable
        && let Some(law) = shifted_charts::improve(x, y, &fit.formula.expression)
    {
        let mut model = Formula::new(law, x.cols(), "numeric:transport", y.len());
        model.kind = Kind::Approximate;
        model.numerical_source = Some(model.expression.clone());
        fit.formula = model;
    }
    let loss = |e: &Expr| fvu(&values(e, x), y).unwrap_or(f64::INFINITY);
    if let Some(rival) = &mut rival
        && options.frontier
        && fit.formula.kind == Kind::Approximate
        && (1e-12..1e-3).contains(&loss(&fit.formula.expression).min(loss(&rival.formula.expression)))
    {
        rival.dig(x, y, std::slice::from_ref(&fit.formula.expression));
    }
    let resolved = |e: &Expr| loss(e) <= eqfind_core::check::RECOVERED;
    if let Some(rival) = rival
        && fit.formula.kind == Kind::Approximate
        && fit.formula.numerical_source.is_none()
        && !fit.extensions.iter().any(|e| matches!(&e.status, Status::Submitted(s) if !matches!(s.model, Model::Formula { .. })))
        && (!resolved(&fit.formula.expression) || resolved(&rival.formula.expression))
        && rival.beats(&fit.formula.expression, x, y)
    {
        fit.formula = rival.formula;
    }
    if options.frontier
        && revisable
        && fit.formula.kind == Kind::Approximate
        && fit.formula.numerical_source.is_none()
        && let Some(law) = continuation::improve(x, y, &fit.formula.expression)
    {
        let mut model = Formula::new(law, x.cols(), "numeric:continuation", y.len());
        model.kind = Kind::Approximate;
        model.numerical_source = Some(model.expression.clone());
        fit.formula = model;
    }
    // Keep settled laws and accepted external submissions. A fallback
    // must reduce the remaining error by an order of magnitude in RMS.
    if options.frontier && fit.formula.kind == Kind::Approximate && fit.extensions.iter().all(|e| !matches!(e.status, Status::Submitted(_))) {
        let prior = loss(&fit.formula.expression);
        if prior > 1e-14
            && let Some(candidate) = reserve.or_else(|| check::setting_aside(Some(Aside::default()), || supplement(x, y)))
            && loss(&candidate.expression) < 0.01 * prior
        {
            fit.formula = candidate;
        }
    }
    Ok(fit)
}

fn finish(x: &Mat, y: &[f64], options: &Options, base: Formula) -> Fit {
    if !options.frontier || base.numerical_source.is_some() {
        return Fit { formula: base, extensions: Vec::new() };
    }
    let found = searched(x, y, base, options);
    let mut fit = if options.extend { extended(x, y, found) } else { Fit { formula: found, extensions: Vec::new() } };
    if matches!(fit.formula.kind, Kind::Approximate)
        && let Some(expr) = reduction::repair(&fit.formula.expression, x, y)
    {
        fit.formula = matched(&expr, "repair", x, y).unwrap_or_else(|| {
            let mut model = Formula::new(expr, x.cols(), "repair", y.len());
            model.kind = Kind::Approximate;
            model
        });
    }
    if fit.formula.kind == Kind::Approximate
        && !fit.extensions.iter().any(|e| matches!(e.status, Status::Submitted(_)))
        && let Some(law) = robust::revise(&fit.formula.expression, x, y)
    {
        fit.formula = law;
    }
    fit
}

fn searched(x: &Mat, y: &[f64], base: Formula, options: &Options) -> Formula {
    let proposer = options.proposer.as_deref().map(|p| p as &dyn Proposer);
    let Ok(extended) = eqfind_frontier::extend_with(x, y, &base, &eqfind_frontier::Policy::default(), proposer) else {
        return base;
    };
    let mut found = extended.formula;
    if found.expression != base.expression {
        found.expression = polish::prune(&found.expression, x, y);
        if let Some(exact) = symbolic(&found.expression, &found.method, x, y) {
            found = exact;
        }
    }
    let identity = |model: &Formula| matched(&model.expression, &model.method, x, y).is_some();
    if found.expression != base.expression
        && identity(&base)
        && !(identity(&found) && eqfind_graph::charge(&found.expression) < eqfind_graph::charge(&base.expression))
    {
        return base;
    }
    found
}

fn extended(x: &Mat, y: &[f64], found: Formula) -> Fit {
    let text = found.expression.to_string();
    let train_fvu = if found.expression.has_special() { None } else { fvu(&values(&found.expression, x), y) };
    let extensions = eqfind_extend::extend(x, y, Some(&text), train_fvu);
    let mut formula = found;
    for decision in &extensions {
        if let Status::Submitted(submission) = &decision.status
            && let Model::Formula { expression, .. } = &submission.model
        {
            formula = symbolic(expression, &submission.method, x, y).unwrap_or_else(|| {
                let mut printed = Formula::new(expression.clone(), x.cols(), submission.method.as_str(), y.len());
                printed.kind = Kind::Approximate;
                printed
            });
        }
    }
    Fit { formula, extensions }
}

fn needs_scaling(unit: f64) -> bool {
    unit > 0. && !(1e-60..=1e60).contains(&unit)
}

fn rescaled(model: Formula, unit: f64) -> Formula {
    let rescale = |e| Expr::raw(eqfind_core::Node::Mul(Box::new([Expr::float(unit), e])));
    let expression = if model.numerical_source.is_some() { rescale(model.expression) } else { Expr::float(unit) * model.expression };
    let mut out = Formula::new(expression, model.dimension, model.method, model.measurements);
    out.numerical_source = model.numerical_source.map(rescale);
    out.kind = Kind::Approximate;
    out.estimated_rmse = model.estimated_rmse.map(|e| unit * e);
    out.posterior = model
        .posterior
        .into_iter()
        .map(|h| Hypothesis { expression: Expr::float(unit) * h.expression, method: h.method, probability: h.probability })
        .collect();
    out
}

fn supplement(x: &Mat, y: &[f64]) -> Option<Formula> {
    if y.len() < 100 || x.cols() > 9 {
        return None;
    }
    let unit = max_abs(y);
    if needs_scaling(unit) {
        let scaled = y.iter().map(|t| t / unit).collect::<Vec<_>>();
        let model = dispatch::Pilot::new(x, &scaled).supplement()?;
        return Some(rescaled(model, unit));
    }
    dispatch::Pilot::new(x, y).supplement()
}

fn pipeline(x: &Mat, y: &[f64], options: &Options, reserve: &mut Option<Formula>) -> Result<Base, FitError> {
    let (n, d) = x.shape();
    if !(1..=wide::NARROW).contains(&d) || y.len() != n || n < 24 {
        return Err(FitError::Shape);
    }
    if !x.is_finite() || y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFinite);
    }
    let unit = max_abs(y);
    if needs_scaling(unit) {
        if ptp(y) != 0.
            && let Some(model) = dispatch::attempt(x, y, options.frontier)
        {
            return Ok(model.into());
        }
        let scaled: Vec<f64> = y.iter().map(|v| v / unit).collect();
        let Base { formula: model, settled, .. } = pipeline(x, &scaled, options, reserve)?;
        *reserve = reserve.take().map(|m| rescaled(m, unit));
        return Ok(Base { formula: rescaled(model, unit), rival: None, settled });
    }
    if ptp(y) == 0. {
        let symbolic = constant(y[0]);
        let expr = if symbolic.to_f64() == y[0] { symbolic } else { Expr::float(y[0]) };
        return Ok(Formula::new(expr, d, "constant", n).into());
    }
    let pilot = dispatch::Pilot::new(x, y);
    if let Some(law) = pilot.preflight() {
        return Ok(law.into());
    }
    passive(x, y, options, || pilot.after_preflight(options.frontier, reserve))
}
