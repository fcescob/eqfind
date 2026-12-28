use std::sync::{LazyLock, OnceLock};

use eqfind_certify::replay;
use eqfind_core::check::fvu;
use eqfind_core::linalg::{max_abs, mean, ptp, std};
use eqfind_core::{Columns, Expr, Formula, Mat};
use eqfind_phase::{scale_sum, similarity};
use serde::Deserialize;

use crate::imitation::{law, matched};
use crate::{blocks, polish, symbolic};

mod observables;

#[derive(Clone, Copy)]
enum Action {
    Beam,
    Scale,
    Similarity,
    Blocks,
    Pursuit,
}

const ACTIONS: [Action; 5] = [Action::Beam, Action::Scale, Action::Similarity, Action::Blocks, Action::Pursuit];

type Search = fn(&Mat, &[f64]) -> Option<Expr>;
type Method = (&'static str, Search);

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Plan {
    Leaf { order: Vec<usize> },
    Split { axis: usize, cut: f64, left: Box<Plan>, right: Box<Plan> },
}

#[derive(Deserialize)]
struct Plans {
    fast: Plan,
    full: Plan,
}

static PLANS: LazyLock<Plans> = LazyLock::new(|| serde_json::from_str(include_str!("../dispatch.json")).expect("embedded solver portfolios"));

impl Plan {
    fn order(&self, pilot: &Pilot<'_>) -> Option<&[usize]> {
        let mut node = self;
        if let Self::Leaf { order } = node {
            return Some(order);
        }
        let features = pilot.features()?;
        loop {
            match node {
                Self::Leaf { order } => return Some(order),
                Self::Split { axis, cut, left, right } => node = if features[*axis] <= *cut { left } else { right },
            }
        }
    }
}

fn early_tensor(pilot: &Pilot<'_>) -> Option<Formula> {
    let (x, y) = (pilot.x, pilot.y);
    if y.len() < 80 || x.cols() < 4 || x.cols() < 6 && max_abs(y) > 1. + 8. * f64::EPSILON {
        return None;
    }
    if x.cols() <= 6
        && max_abs(&pilot.target) <= 1. + 8. * f64::EPSILON
        && let Some(model) = pilot.sheets()
    {
        return Some(model);
    }
    if x.cols() < 6 {
        return None;
    }
    if let Some(e) = crate::sparse_products::multilinear(&pilot.panel, &pilot.target)
        && let Some(model) = pilot.verify_sparse("pilot:multilinear", e)
    {
        return Some(model);
    }
    pilot.paired().or_else(|| pilot.sections())
}

fn relative_width(x: &Mat) -> f64 {
    if x.cols() > 4 {
        return f64::INFINITY;
    }
    (0..x.cols())
        .filter_map(|j| {
            let (lo, hi) = x.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| (a.min(t), b.max(t)));
            let distance = lo.max(-hi);
            (hi > lo && distance > 0.).then(|| (hi - lo) / distance)
        })
        .fold(f64::INFINITY, f64::min)
}

fn short_arc(pilot: &Pilot<'_>) -> Option<Formula> {
    let x = pilot.x;
    if !(1..=4).contains(&x.cols()) || x.rows() < 40 {
        return None;
    }
    if x.cols() >= 2
        && (0..x.cols()).any(|j| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in pilot.panel.col_iter(j) {
                lo = lo.min(v);
                hi = hi.max(v);
                if hi - lo > std::f64::consts::FRAC_PI_8 {
                    return false;
                }
            }
            hi > lo
        })
        && let Some(expr) = crate::wave_physics::harmonic(&pilot.panel, &pilot.target)
        && let Some(model) = pilot.verify_sparse("pilot:harmonic", expr)
    {
        return Some(model);
    }
    if relative_width(&pilot.panel) <= 2. { pilot.wave_search(crate::phase_geometry::continuation) } else { None }
}

pub(crate) fn attempt(x: &Mat, y: &[f64], full: bool) -> Option<Formula> {
    let pilot = Pilot::new(x, y);
    let mut reserve = None;
    pilot.preflight().or_else(|| pilot.after_preflight(full, &mut reserve)).or(reserve)
}

fn disparate_units(x: &Mat) -> bool {
    let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
    for j in 0..x.cols() {
        let scale = x.col_iter(j).map(f64::abs).fold(0., f64::max);
        if scale > 0. {
            lo = lo.min(scale);
            hi = hi.max(scale);
        }
    }
    let ratio = if x.cols() >= 4 { f64::EPSILON.sqrt().sqrt().sqrt() } else { f64::EPSILON.sqrt() };
    lo < ratio * hi
}

pub(super) fn wide(x: &Mat, y: &[f64]) -> Option<Formula> {
    if y.len() < 80 || !crate::ordinary_unit(y) || max_abs(x.as_slice()) > 1e20 {
        return None;
    }
    let (panel, target) = blocks::calibration(x, y);
    if ptp(&target) == 0. {
        return None;
    }
    let pilot = Pilot { x, y, panel, target, early_profiles: false, calibration: OnceLock::new() };
    let mut searches: [Method; 5] = [
        ("wide:physics", crate::wide_physics::propose),
        ("wide:rational", crate::wide_rational::propose),
        ("wide:tree", crate::wide_tree::propose),
        ("wide:quadratic", crate::sparse_products::quadratic),
        ("wide:products", crate::sparse_products::propose),
    ];
    if pilot.panel.as_slice().iter().any(|&v| v <= 0.) {
        searches[..3].rotate_left(1);
    }
    searches.into_iter().find_map(|(method, search)| {
        let expr = search(&pilot.panel, &pilot.target)?;
        pilot.verify_sparse(method, expr)
    })
}

fn routed(pilot: &Pilot<'_>, full: bool) -> Option<Formula> {
    if let Some(model) = pilot.product() {
        return Some(model);
    }
    if !crate::ordinary_unit(pilot.y) || !crate::ordinary_unit(&pilot.target) || ptp(&pilot.target) == 0. {
        return None;
    }
    let plan = if full { &PLANS.full } else { &PLANS.fast };
    plan.order(pilot)?.iter().find_map(|&id| pilot.run(ACTIONS[id]))
}

pub(crate) struct Pilot<'a> {
    x: &'a Mat,
    y: &'a [f64],
    panel: Mat,
    target: Vec<f64>,
    early_profiles: bool,
    calibration: OnceLock<(Mat, Vec<f64>)>,
}

impl<'a> Pilot<'a> {
    pub(crate) fn new(x: &'a Mat, y: &'a [f64]) -> Self {
        let (panel, target) = blocks::sample(x, y);
        Self { x, y, panel, target, early_profiles: disparate_units(x), calibration: OnceLock::new() }
    }

    fn calibration(&self) -> (&Mat, &[f64]) {
        let (x, y) = self.calibration.get_or_init(|| blocks::calibration(self.x, self.y));
        (x, y)
    }

    pub(crate) fn preflight(&self) -> Option<Formula> {
        if crate::ordinary_unit(self.y) {
            if let Some(expr) = crate::phase_geometry::log_envelope::polynomial(&self.panel, &self.target)
                && let Some(law) = self.fitted_sparse("pilot:quadratic", expr)
            {
                return Some(law);
            }
            if let Some(law) = self.envelope() {
                return Some(law);
            }
        }
        if self.y.len() >= 40 && max_abs(self.panel.as_slice()) <= 1e8 && ptp(&self.target) > 0. {
            let (x, y) = self.calibration();
            if let Some(expr) = crate::covariants::propose(x, y)
                && let Some(law) = self.verify_sparse("pilot:covariants", expr)
            {
                return Some(self.continue_chart(law));
            }
            if let Some(expr) = crate::graph_cut::correction::propose(x, y)
                && let Some(law) = self.verify_sparse("pilot:correction", expr)
            {
                return Some(self.continue_chart(law));
            }
            if let Some(expr) = crate::log_balance::propose(x, y)
                && let Some(model) = self.verify_sparse("pilot:log-balance", expr)
            {
                return Some(model);
            }
            if let Some(expr) = crate::log_pencil::propose(x, y)
                && let Some(model) = self.verify_sparse("pilot:log-pencil", expr)
            {
                return Some(model);
            }
            if max_abs(x.as_slice()) <= 1e8
                && let Some((name, law)) = crate::phase_geometry::physical(x, y)
                && let Some(model) = self.verified_chart(name, law, x, y)
            {
                return Some(model);
            }
        }
        if self.y.len() >= 80 && (2..=8).contains(&self.x.cols()) && ptp(&self.target) > 0. {
            let (x, y) = self.calibration();
            if let Some(expr) = crate::elastic::propose(x, y)
                && let Some(law) = self.verify_sparse("pilot:elastic", expr)
            {
                // A short arc can give a many-parameter algebraic surrogate
                // for a single smooth coordinate. Prefer a lower-rank fit
                // of that coordinate only if the independent veto agrees.
                let e = &law.expression;
                if e.has_float()
                    && e.free_symbols().len() == 1
                    && e.floats().len() > 1
                    && let Some(scalar) = self.inverse_jet()
                    && scalar.expression.floats().len() < e.floats().len()
                {
                    return Some(scalar);
                }
                return Some(law);
            }
        }
        if self.early_profiles
            && let Some(law) = self.scaled_profiles()
        {
            return Some(law);
        }
        if !crate::ordinary_unit(self.y) {
            return None;
        }
        early_tensor(self).or_else(|| short_arc(self))
    }

    pub(super) fn after_preflight(&self, full: bool, reserve: &mut Option<Formula>) -> Option<Formula> {
        if !self.early_profiles
            && let Some(law) = self.scaled_profiles()
        {
            return Some(law);
        }
        self.remaining(full, reserve).or_else(|| {
            let Some(expr) = crate::geometry::propose(&self.panel, &self.target) else {
                let (x, y) = self.calibration();
                let fit = crate::geometry::quantized::fit(x, y)?;
                let prediction = fit.checked(self.x, self.y)?;
                return Some(self.numerical("numeric:quantized", prediction));
            };
            let name = "pilot:geometry";
            let model = symbolic(&expr, name, &self.panel, &self.target)
                .filter(|exact| crate::geometry::resolved(&exact.expression, &self.panel, &self.target))
                .unwrap_or_else(|| self.numerical("numeric:geometry", expr));
            (crate::geometry::resolved(&model.expression, self.x, self.y)
                && replay(&model.expression, self.x, self.y, Some(24)) <= 1e-8
                && law(&model.expression, name, self.x, self.y).is_some())
            .then_some(model)
        })
    }

    fn envelope(&self) -> Option<Formula> {
        let expr = crate::phase_geometry::log_envelope::propose(&self.panel, &self.target)?;
        // A veto row may change sign or fall outside the domain of a fitted power.
        if self.y.iter().any(|v| *v == 0. || v.signum() != self.target[0].signum()) {
            return None;
        }
        self.verify_sparse("pilot:envelope", expr)
    }

    fn paired(&self) -> Option<Formula> {
        if self.y.len() < 96 || !crate::ordinary_unit(self.y) || !crate::ordinary_unit(&self.target) {
            return None;
        }
        let (x, y) = self.calibration();
        if max_abs(x.as_slice()) > 1e8 || ptp(y) == 0. {
            return None;
        }
        let (name, expr) = crate::phase_geometry::paired(x, y)?;
        self.verify_wave(name, expr)
    }

    fn product(&self) -> Option<Formula> {
        blocks::product(self.x, self.y, &self.panel, &self.target)
    }

    fn features(&self) -> Option<[f64; 16]> {
        let x = &self.panel;
        let y = &self.target;
        if !crate::ordinary_unit(y) || ptp(y) == 0. || x.cols() > 10 {
            return None;
        }
        let stable = (0..x.cols())
            .filter(|&j| {
                let sign = x[(0, j)].signum();
                x.col_iter(j).all(|v| v * sign > 0.)
            })
            .count();
        let peak = max_abs(y);
        let scaled: Vec<_> = y.iter().map(|v| v / peak).collect();
        let positive = scaled.iter().filter(|&&v| v > 0.).count() as f64 / y.len() as f64;
        let magnitude: Vec<_> = scaled.iter().map(|v| v.abs()).collect();
        let prior = eqfind_policy::predict(x, y);
        let mut features = [0.; 16];
        features[..8].copy_from_slice(&[
            x.cols() as f64,
            y.len() as f64,
            stable as f64 / x.cols() as f64,
            positive.min(1. - positive),
            peak.log10().abs(),
            mean(&magnitude),
            std(&scaled),
            magnitude.iter().copied().fold(1., f64::min),
        ]);
        features[8..].copy_from_slice(&prior.values());
        features.iter().all(|v| v.is_finite()).then_some(features)
    }

    fn run(&self, action: Action) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        let (method, proposals) = match action {
            Action::Beam => {
                let mut found = None;
                eqfind_beam::propose(x, y, &mut |expr| {
                    found = matched(&expr, "pilot:beam", x, y);
                    found.is_some()
                });
                return self.verify("pilot:beam", found?.expression);
            }
            Action::Scale => ("pilot:scale", scale_sum::propose(x, y).ok()?),
            Action::Similarity => ("pilot:similarity", similarity::propose(x, y, &[]).ok()?),
            Action::Blocks => return blocks::learned(self.x, self.y, x, y),
            Action::Pursuit => ("pilot:pursuit", eqfind_frontier::pursue(x, y, &[])),
        };
        let expr = proposals.into_iter().find(|expr| matched(expr, method, x, y).is_some())?;
        self.verify(method, expr)
    }

    fn complete(&self) -> Option<Formula> {
        let x = &self.panel;
        let y = self.target.as_slice();
        if x.rows() < 80 || !(2..=8).contains(&x.cols()) || ptp(y) == 0. {
            return None;
        }
        if let Some(expr) = crate::extinction::propose(x, y) {
            let model = matched(&expr, "pilot:extinction", self.x, self.y)?;
            let pred = Columns::new(self.x).eval(&expr);
            return (pred.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-8 * t.abs().max(1e-10)) && replay(&expr, self.x, self.y, Some(24)) <= 1e-8)
                .then_some(model);
        }
        if !crate::ordinary_unit(self.y) || !crate::ordinary_unit(y) {
            return None;
        }
        let searches: [Method; 3] =
            [("pilot:radical", crate::radical::propose), ("pilot:remainder", crate::remainder::propose), ("pilot:modulation", crate::modulation::propose)];
        searches.into_iter().find_map(|(method, search)| {
            let expr = search(x, y)?;
            self.verify(method, expr)
        })
    }

    fn interactions(&self) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if x.rows() < 96 || !(2..=8).contains(&x.cols()) || !crate::ordinary_unit(self.y) || !crate::ordinary_unit(y) || ptp(y) == 0. {
            return None;
        }
        let expr = crate::waveforms::propose(x, y);
        if let Some(candidate) = expr {
            return self.verify("pilot:waves", candidate);
        }
        let expr = crate::conjugates::propose(x, y)?;
        self.verify("pilot:conjugates", expr)
    }

    fn joint(&self) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if x.rows() < 96 || !(2..=8).contains(&x.cols()) || !crate::ordinary_unit(self.y) || !crate::ordinary_unit(y) || ptp(y) == 0. {
            return None;
        }
        let attempts: [Method; 5] = [
            ("pilot:cone", crate::cone::propose),
            ("pilot:mixed", crate::mixed_link::propose),
            ("pilot:quotient", crate::quotient_sum::propose),
            ("pilot:superposition", crate::superposition::propose),
            ("pilot:tensor", crate::tensor_fit::propose),
        ];
        attempts.into_iter().find_map(|(method, search)| {
            let expr = search(x, y)?;
            self.verify(method, expr)
        })
    }

    fn descend(&self) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if x.rows() < 96 || !(2..=8).contains(&x.cols()) || ptp(y) == 0. {
            return None;
        }
        let attempts: [Method; 4] = [
            ("pilot:exp_tower", crate::exp_tower::propose),
            ("pilot:descent", crate::descent::propose),
            ("pilot:phase_tree", crate::waveforms::compose),
            ("pilot:log_tower", crate::log_tower::propose),
        ];
        let count = if crate::ordinary_unit(self.y) && crate::ordinary_unit(y) { attempts.len() } else { 2 };
        attempts[..count].iter().find_map(|&(method, search)| {
            let expr = search(x, y)?;
            self.verify_sparse(method, expr)
        })
    }

    fn inferred(&self, full: bool, learn: bool) -> Option<Formula> {
        let expr = crate::descent::invariants::propose(&self.panel, &self.target, full, learn)?;
        self.verify_sparse(if learn { "pilot:invariants" } else { "pilot:fixed-inverse" }, expr)
    }

    fn generated(&self, full: bool, learned: bool) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if x.rows() < 96 || !(2..=8).contains(&x.cols()) || ptp(y) == 0. || max_abs(x.as_slice()) > 1e10 {
            return None;
        }
        if crate::ordinary_unit(y) && crate::ordinary_unit(self.y) {
            if let Some(expr) = crate::generated_support::propose(x, y, full, learned) {
                return self.verify_sparse(if learned { "pilot:support" } else { "pilot:support-control" }, expr);
            }
            if let Some(expr) = crate::generated_factors::propose(x, y, full, learned) {
                return self.verify_sparse(if learned { "pilot:factors" } else { "pilot:factors-control" }, expr);
            }
        }
        let expr = crate::descent::invariants::program::propose(&self.panel, &self.target, full, learned, || blocks::calibration(self.x, self.y))?;
        self.verify_sparse(if learned { "pilot:program" } else { "pilot:program-control" }, expr)
    }

    fn cascade(&self, full: bool) -> Option<Formula> {
        routed(self, full)
            .or_else(|| self.complete())
            .or_else(|| self.interactions())
            .or_else(|| self.joint())
            .or_else(|| self.descend())
            .or_else(|| self.inferred(full, true))
            .or_else(|| self.generated(full, true))
    }

    pub(crate) fn decomposed(&self, full: bool) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if !(32..=128).contains(&x.rows()) || !(2..=8).contains(&x.cols()) || ptp(y) == 0. {
            return None;
        }
        if max_abs(x.as_slice()) <= 1e6 && max_abs(y) < 1e30 {
            if let Some(expr) = crate::poly_waves::propose(x, y, full) {
                let model = self.fitted_sparse("pilot:polynomial-phase", expr)?;
                if replay(&model.expression, self.x, self.y, Some(24)) <= 1e-8 {
                    return Some(model);
                }
                return crate::contact::sensitive(&model.expression, self.x).then(|| self.numerical("numeric:polynomial-phase", model.expression));
            }
            if let Some(expr) = crate::phase_lifts::propose(x, y, full) {
                return self.verify_sparse("pilot:lifted-phase", expr);
            }
        }
        if let Some(expr) = crate::descent::decompose::propose(x, y, full, || blocks::calibration(self.x, self.y)) {
            return self.verify_sparse("pilot:decompose", expr);
        }
        let (support, target) = self.calibration();
        if let Some(expr) = crate::implicit_basis::propose(support, target)
            && let Some(model) = self.structural("pilot:implicit", expr)
        {
            return Some(model);
        }
        if max_abs(x.as_slice()) > 1e8 {
            let keep: Vec<_> = (0..x.cols()).filter(|&j| x.col_iter(j).all(|t| t.abs() <= 1e8)).collect();
            if keep.len() >= 2
                && let Some(mut law) = crate::wave_physics::propose(&x.select_cols(&keep), y)
            {
                for (i, &j) in keep.iter().enumerate().rev() {
                    if i != j {
                        law = law.subs(&Expr::sym(i), &Expr::sym(j));
                    }
                }
                if let Some(model) = self.verify_sparse("pilot:harmonics", law) {
                    return Some(model);
                }
            }
        }
        let expr = crate::wave_physics::propose(x, y)?;
        self.verify_sparse("pilot:harmonics", expr)
    }

    fn inverse_jet(&self) -> Option<Formula> {
        let (x, y) = self.calibration();
        let expr = crate::jet_inverse::propose(x, y)?;
        self.verify_linked("pilot:inverse-jet", expr)
    }

    fn nonlinear_charts(&self) -> Option<Formula> {
        let (x, y) = self.calibration();
        crate::exp_charts::propose(x, y)
            .and_then(|e| self.verify_linked("pilot:exp-charts", e))
            .or_else(|| crate::cross_sections::propose(x, y).and_then(|e| self.verify_linked("pilot:cross-sections", e)))
    }

    fn ordered_wave(&self, method: &str, search: Search) -> Option<Formula> {
        let law = self.infer_wave(method, search)?;
        // The native tree's arithmetic order is part of the prediction.
        if law.numerical_source.is_none() && (law.expression.has_float() || crate::contact::sensitive(&law.expression, self.x)) {
            return Some(self.numerical(&method.replacen("pilot:", "numeric:", 1), law.expression));
        }
        Some(law)
    }

    fn projected(&self) -> Option<Formula> {
        let (x, y) = self.calibration();
        let attempts: [Method; 6] = [
            ("pilot:transients", crate::log_balance::deepen),
            ("pilot:partition", crate::partition::propose),
            ("pilot:signed-factors", crate::covariants::factors::propose),
            ("pilot:resonances", crate::resonances::propose),
            ("pilot:pole-pencil", crate::pole_pencil::propose),
            ("pilot:factor-graph", crate::factor_graph::propose),
        ];
        for (method, search) in attempts {
            if let Some(expr) = search(x, y)
                && let Some(law) = self.verify_sparse(method, expr)
            {
                return Some(law);
            }
        }
        None
    }

    fn secants(&self, explicit_tried: bool) -> Option<Formula> {
        let (x, y) = self.calibration();
        if let Some(expr) = crate::graph_cut::propose(x, y)
            && let Some(law) = self.verify_wave("pilot:graph-cut", expr)
        {
            return Some(self.continue_chart(law));
        }
        if let Some(expr) = crate::implicit_basis::modules::propose(x, y)
            && let Some(law) = self.verify_linked("pilot:modules", expr)
        {
            return Some(law);
        }
        if explicit_tried { None } else { self.explicit() }
    }

    fn explicit(&self) -> Option<Formula> {
        let (x, y) = self.calibration();
        let law = crate::secants::propose(x, y)?;
        if let Some(program) = crate::contact::stabilize(&law, x, y) {
            return self.compensated(law, program);
        }
        self.structural("pilot:secants", law).map(|model| self.continue_chart(model))
    }

    // These algebraic searches solve on local inverse charts. Keep their
    // original answer unless the simpler continuation also passes every
    // reading and the independent high-precision replay.
    fn continue_chart(&self, model: Formula) -> Formula {
        if model.numerical_source.is_none() {
            let e = polish::continuation(&model.expression, self.x);
            if e != model.expression
                && let Some(regular) = self.verify_sparse(&model.method, e)
            {
                return regular;
            }
        }
        model
    }

    // A fitted phase can cross many turns between two observations.
    // Keep an independently replayed numerical result as such, never as
    // evidence of an exact identity. Older charts keep their own gates.
    fn structural(&self, name: &str, expr: Expr) -> Option<Formula> {
        self.verify_wave(name, expr.clone()).or_else(|| self.structural_program(name, expr))
    }

    fn structural_program(&self, name: &str, expr: Expr) -> Option<Formula> {
        let p = eqfind_core::check::predict(&expr, &Columns::new(self.x))?;
        if fvu(&p, self.y)? > 1e-17 {
            return None;
        }
        let floor = eqfind_core::linalg::median(&self.target.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        let agrees = p.iter().zip(self.y).all(|(p, t)| (*t == 0. || p.signum() == t.signum()) && (p - t).abs() <= 1e-8 * (t.abs() + 0.01 * floor));
        (agrees && replay(&expr, self.x, self.y, Some(24)) <= 1e-8).then(|| self.numerical(&name.replacen("pilot:", "numeric:", 1), expr))
    }

    fn geometry(&self) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if x.rows() < 16 || x.cols() < 2 || !crate::ordinary_unit(y) || ptp(y) == 0. {
            return None;
        }
        crate::order::propose(x, y)
            .and_then(|e| self.verify_sparse("pilot:order", e))
            .or_else(|| crate::profiled::propose(x, y).and_then(|e| self.verify_sparse("pilot:profiled", e)))
    }

    fn sheets(&self) -> Option<Formula> {
        let (support, target) = self.calibration();
        let expr = crate::sheets::propose(support, target)?;
        self.verify_sparse("pilot:sheets", expr)
    }

    fn sections(&self) -> Option<Formula> {
        if self.y.len() < 160 || self.x.cols() < 2 || max_abs(self.x.as_slice()) > 1e3 {
            return None;
        }
        let (support, target) = self.calibration();
        let e = crate::polarization::sections(support, target)?;
        self.verify_sparse("pilot:sections", e)
    }

    fn phase_geometry(&self) -> Option<Formula> {
        self.wave_search(crate::phase_geometry::propose).or_else(|| self.infer_wave("pilot:phase-sieve", crate::phase_sieve::propose))
    }

    fn wave_panel(&self) -> Option<(&Mat, &[f64])> {
        if self.x.cols() > 9 || self.y.len() < 32 || !crate::ordinary_unit(&self.target) || !crate::ordinary_unit(self.y) {
            return None;
        }
        let (x, y) = self.calibration();
        if max_abs(x.as_slice()) > 1e8 || ptp(y) == 0. {
            return None;
        }
        Some((x, y))
    }

    fn infer_wave(&self, name: &str, fit: impl FnOnce(&Mat, &[f64]) -> Option<Expr>) -> Option<Formula> {
        let (x, y) = self.wave_panel()?;
        let law = fit(x, y)?;
        if let Some(compiled) = crate::contact::stabilize(&law, x, y)
            && let Some(model) = self.compensated(law.clone(), compiled)
        {
            return Some(model);
        }
        self.structural(name, law.clone()).or_else(|| {
            let program = crate::contact::rounded_powers(&law)?;
            // Apply the same conditioning and replay checks to both
            // evaluations. The degree is fixed, never another fit parameter.
            let model = self.structural(name, program.clone())?;
            if model.expression != program {
                return None;
            }
            let mut out = self.numerical(&name.replacen("pilot:", "numeric:", 1), law);
            out.expression = program;
            Some(out)
        })
    }

    fn wave_search(&self, search: impl FnOnce(&Mat, &[f64]) -> Option<(&'static str, Expr)>) -> Option<Formula> {
        let (x, y) = self.wave_panel()?;
        let (name, law) = search(x, y)?;
        self.verified_chart(name, law, x, y)
    }

    fn verified_chart(&self, name: &str, law: Expr, x: &Mat, y: &[f64]) -> Option<Formula> {
        if let Some(compiled) = crate::contact::stabilize(&law, x, y) {
            return self.compensated(law, compiled);
        }
        self.verify_wave(name, law)
    }

    fn outer(&self) -> Option<Formula> {
        if self.x.cols() > 7 || self.y.len() < 96 {
            return None;
        }
        let (x, y) = self.calibration();
        let e = crate::phase_geometry::outer::propose(x, y)?;
        self.verify_wave("pilot:outer", e)
    }

    fn analytical(&self, full: bool) -> Option<Formula> {
        if self.y.len() >= 100 && self.x.cols() <= 10 && max_abs(self.panel.as_slice()) <= 1e8 {
            let (support, target) = self.calibration();
            if max_abs(support.as_slice()) <= 1e8
                && let Some((method, expr)) = crate::phase_geometry::envelopes(support, target)
                && let Some(law) = self.verify_sparse(method, expr)
            {
                return Some(law);
            }
        }
        if self.panel.rows() >= 64
            && self.x.cols() < 4
            && max_abs(&self.target) <= 1. + 8. * f64::EPSILON
            && let Some(law) = self.sheets()
        {
            return Some(law);
        }
        if self.x.cols() == 1 && self.panel.rows() >= 48 {
            let (x, y) = self.calibration();
            if let Some((e, field)) = crate::scalar_wave::propose(x, y)
                && let Some(law) = self.verify_sparse("pilot:affine-wave", e)
            {
                return Some(if field { self.numerical("numeric:spherical", law.expression) } else { law });
            }
        }
        let early = self.x.cols() <= 3;
        let width = relative_width(&self.panel);
        let confined = width <= 2.;
        // On this interval a cubic is indistinguishable from its local
        // quadratic at working regression precision. Prefer an explicit
        // expression before fitting free coefficients to the short arc.
        let explicit_first = width.powi(3) < f64::EPSILON.sqrt();
        let decompose_first = (2..=8).contains(&self.x.cols())
            && max_abs(self.panel.as_slice()) <= 24.
            && (0..self.x.cols()).all(|j| {
                let (lo, hi) = self.panel.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| (a.min(t), b.max(t)));
                hi - lo >= 0.2 * lo.abs().max(hi.abs()).max(1.)
            });
        crate::bypass_algebra::propose(&self.panel, &self.target)
            .and_then(|e| self.verify_sparse("pilot:algebra", e))
            .or_else(|| if self.x.cols() < 6 { self.paired() } else { None })
            .or_else(|| if decompose_first { self.decomposed(full) } else { None })
            .or_else(|| {
                if self.y.len() < 96 || self.x.cols() > 10 || !crate::ordinary_unit(self.y) || !crate::ordinary_unit(&self.target) {
                    return None;
                }
                let (support, target) = self.calibration();
                if max_abs(support.as_slice()) > 1e8 || ptp(target) == 0. {
                    return None;
                }
                let (name, expr) = crate::phase_geometry::components(support, target)?;
                self.verify_wave(name, expr)
            })
            .or_else(|| self.inverse_jet())
            .or_else(|| self.outer())
            .or_else(|| self.infer_wave("pilot:scalar-chain", crate::scalar_chain::propose))
            .or_else(|| self.wave_search(crate::phase_geometry::trees))
            .or_else(|| if self.x.cols() <= 4 && !confined { self.wave_search(crate::phase_geometry::continuation) } else { None })
            .or_else(|| self.wave_search(crate::phase_geometry::joint_sections))
            .or_else(|| {
                if self.x.cols() < 4 || !crate::ordinary_unit(self.y) {
                    return None;
                }
                let (support, target) = self.calibration();
                let expr = crate::phase_geometry::factorized(support, target)?;
                self.verify_sparse("pilot:product-jet", expr)
            })
            .or_else(|| if early { self.phase_geometry() } else { None })
            .or_else(|| if explicit_first { self.explicit() } else { None })
            .or_else(|| if decompose_first { None } else { self.decomposed(full) })
            .or_else(|| if self.x.cols() < 6 { self.sections() } else { None })
            .or_else(|| self.ordered_wave("pilot:phase-products", crate::contact::products::propose))
            .or_else(|| self.projected())
            .or_else(|| self.ordered_wave("pilot:orbit", crate::contact::orbit::propose))
            .or_else(|| if confined { self.secants(explicit_first) } else { None })
            .or_else(|| self.contacts())
            .or_else(|| self.nonlinear_charts())
            .or_else(|| self.cascade(full))
            .or_else(|| self.geometry())
            .or_else(|| {
                if self.y.len() < 200 || self.x.cols() < 3 {
                    return None;
                }
                let (support, target) = self.calibration();
                let expr = crate::carrier::propose(support, target)?;
                self.verify_sparse("pilot:carrier", expr)
            })
            .or_else(|| self.lifted())
            .or_else(|| if early { None } else { self.phase_geometry() })
            .or_else(|| if full && !confined { self.secants(false) } else { None })
            .or_else(|| if full { self.infer_wave("pilot:crest", crate::phase_sieve::deepen) } else { None })
            .or_else(|| {
                if self.x.cols() != 2 || self.y.len() < 240 {
                    return None;
                }
                let (support, target) = self.calibration();
                let law = crate::phase_geometry::binary_turns::propose(support, target)?;
                let model = self.verify_wave("pilot:binary-turns", law)?;
                Some(self.numerical("numeric:binary-turns", model.expression))
            })
    }

    fn scaled_profiles(&self) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if y.len() < 24 || ptp(y) == 0. {
            return None;
        }
        if let Some(expr) = crate::moments::propose(x, y)
            && let Some(model) = matched(&expr, "pilot:moments", self.x, self.y)
            && fvu(&Columns::new(self.x).eval(&expr), self.y)? <= 1e-22
            && replay(&expr, self.x, self.y, Some(24)) <= 1e-8
        {
            return Some(model);
        }
        if !crate::ordinary_unit(y) || !crate::ordinary_unit(self.y) {
            return None;
        }
        if let Some(expr) = crate::laurent_lift::propose(x, y)
            && let Some(model) = self.verify_sparse("pilot:laurent", expr)
        {
            return Some(model);
        }
        if let Some(expr) = crate::radial::propose(x, y)
            && let Some(model) = self.verify_sparse("pilot:radial", expr)
        {
            return Some(model);
        }
        if let Some(expr) = crate::quadratic_field::propose(x, y)
            && let Some(model) = self.verify_sparse("pilot:field", expr)
        {
            return Some(model);
        }
        if self.y.len() > 160
            && (0..x.cols()).any(|j| {
                let (lo, hi) = x.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
                hi > lo && hi - lo < f64::EPSILON.sqrt().sqrt() * lo.abs().max(hi.abs())
            })
        {
            let (support, target) = self.calibration();
            if let Some(model) = crate::radial::propose(support, target)
                .and_then(|e| self.verify_sparse("pilot:radial", e))
                .or_else(|| crate::quadratic_field::propose(support, target).and_then(|e| self.verify_sparse("pilot:field", e)))
            {
                return Some(model);
            }
        }
        if let Some(q) = crate::quadratic_field::numerical(x, y)
            && q.agrees(self.x, self.y)
        {
            return Some(self.numerical("numeric:rounding", q.expr));
        }
        let skew = crate::contrast_profile::propose(x, y)?;
        skew.agrees(self.x, self.y).then(|| self.numerical("numeric:contrast", skew.expr))
    }

    fn lifted(&self) -> Option<Formula> {
        let (x, y) = (&self.panel, self.target.as_slice());
        if !crate::ordinary_unit(y) || !crate::ordinary_unit(self.y) || ptp(y) == 0. || max_abs(x.as_slice()) > 1e8 {
            return None;
        }
        let searches: [Method; 6] = [
            ("pilot:characters", crate::character_closure::propose),
            ("pilot:metric", crate::metric_forms::propose),
            ("pilot:polarization", crate::polarization::propose),
            ("pilot:fold", crate::continuous_fold::propose),
            ("pilot:fields", crate::product_fields::propose),
            ("pilot:tangent", crate::tangent_charts::propose),
        ];
        for (method, propose) in searches {
            if let Some(expr) = propose(x, y)
                && let Some(model) = self.verify_sparse(method, expr)
            {
                return Some(model);
            }
        }
        for (method, propose) in [("pilot:rates", crate::spectral_rates::propose as Search), ("pilot:links", crate::folded_links::propose)] {
            if let Some(expr) = propose(x, y)
                && let Some(law) = self.verify_wave(method, expr)
            {
                return Some(law);
            }
        }
        if x.rows() < 48 {
            return None;
        }
        let (support, target) = self.calibration();
        if let Some(e) = crate::surface_links::propose(support, target)
            && let Some(law) = self.verify_sparse("pilot:surface", e)
        {
            return Some(law);
        }
        if let Some(e) = crate::sparse_products::propose(support, target)
            && let Some(law) = self.verify_sparse("pilot:products", e)
        {
            return Some(law);
        }
        if let Some(e) = crate::shifted_charts::propose(support, target)
            && let Some(law) = self.verify_sparse("pilot:shifted", e)
        {
            return Some(law);
        }
        if let Some(expr) = crate::oscillator::propose(support, target)
            && let Some(law) = self.verify_wave("pilot:oscillator", expr)
        {
            return Some(law);
        }
        None
    }

    fn contacts(&self) -> Option<Formula> {
        if self.panel.rows() < 64
            || self.panel.cols() > 9
            || max_abs(self.panel.as_slice()) > 1e8
            || !crate::ordinary_unit(&self.target)
            || !crate::ordinary_unit(self.y)
            || ptp(&self.target) == 0.
        {
            return None;
        }
        let (support, target) = self.calibration();
        let law = crate::contact::propose(support, target)?;
        if let Some(compiled) = crate::contact::stabilize(&law, support, target) {
            return self.compensated(law, compiled);
        }
        crate::contact::agrees(&law, self.x, self.y).then(|| self.numerical("numeric:contacts", law))
    }

    fn compensated(&self, law: Expr, compiled: Expr) -> Option<Formula> {
        if !crate::contact::agrees(&compiled, self.x, self.y) {
            return None;
        }
        let mut model = self.numerical("numeric:compensated", law);
        model.expression = compiled;
        Some(model)
    }

    fn verify_linked(&self, method: &str, expr: Expr) -> Option<Formula> {
        if expr.has_float() {
            let (x, y) = self.calibration();
            if let Some(compact) = polish::linked::reduce(&expr, x, y)
                && let Some(model) = self.verify_sparse(method, compact)
            {
                return Some(model);
            }
        }
        self.verify_sparse(method, expr)
    }

    fn verify_wave(&self, method: &str, expr: Expr) -> Option<Formula> {
        self.verify_linked(method, expr.clone()).or_else(|| {
            (crate::contact::resolved(&expr, self.x, self.y) && law(&expr, method, self.x, self.y).is_some())
                .then(|| self.numerical(&method.replacen("pilot:", "numeric:", 1), expr))
        })
    }

    fn numerical(&self, method: &str, expr: Expr) -> Formula {
        let mut model = Formula::new(expr, self.x.cols(), method, self.y.len());
        model.kind = crate::Kind::Approximate;
        model.numerical_source = Some(model.expression.clone());
        model
    }

    fn fitted_sparse(&self, method: &str, expr: Expr) -> Option<Formula> {
        let model = matched(&expr, method, self.x, self.y)?;
        let pred = Columns::new(self.x).eval(&expr);
        let floor = eqfind_core::linalg::median(&self.target.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        (pred.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) && fvu(&pred, self.y)? <= 1e-22).then_some(model)
    }

    fn verify_sparse(&self, method: &str, expr: Expr) -> Option<Formula> {
        // A log-linear fit can agree in relative variance while placing
        // a plateau on the wrong side of overflow. Use calibration only
        // to rank the evaluation orders; every remaining row has a veto.
        let expr = if self.target.contains(&0.) && expr.any(&|e| matches!(e.node(), eqfind_core::Node::Fun(eqfind_core::Fun::Exp, _))) {
            let (x, y) = self.calibration();
            polish::censored(&expr, x, y).unwrap_or(expr)
        } else {
            expr
        };
        let model = self.fitted_sparse(method, expr)?;
        (replay(&model.expression, self.x, self.y, Some(24)) <= 1e-8).then_some(model)
    }

    fn verify(&self, method: &str, expr: Expr) -> Option<Formula> {
        let compact = polish::prune(&expr, &self.panel, &self.target);
        let frozen = symbolic(&compact, method, &self.panel, &self.target).map_or(compact, |model| model.expression);
        let model = matched(&frozen, method, self.x, self.y)?;
        let pred = Columns::new(self.x).eval(&frozen);
        (fvu(&pred, self.y)? <= 1e-22 && replay(&frozen, self.x, self.y, Some(24)) <= 1e-8).then_some(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_quadratic_ignores_unused_axes_but_not_omitted_rows() {
        let x = Mat::from_vec(200, 4, Generator::new(6023).uniform_vec(-1.5, 2.8, 800));
        let law = parse("7/5 - 2*x2*x3 + x0**2/3").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        let pilot = Pilot::new(&x, &y);
        let fit = pilot.preflight().unwrap();
        assert_eq!(fit.expression, law);
        let outside = (0..x.rows()).find(|&i| !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] += 0.03;
        assert!(Pilot::new(&x, &y).preflight().is_none());
    }

    #[test]
    fn a_log_quadratic_cross_term_extrapolates_and_a_reserved_sign_vetoes_it() {
        let x = Mat::from_vec(240, 3, Generator::new(7491).uniform_vec(0.35, 2.2, 720));
        let law = parse("-1.19*x1**0.41*exp(-0.75*log(x0)*log(x2)-1.2*log(x1)**2-0.8/x1-x2*x0/3)").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        let pilot = Pilot::new(&x, &y);
        let fit = pilot.envelope().unwrap();
        let fresh = Columns::new(&Mat::from_vec(160, 3, Generator::new(1482).uniform_vec(0.09, 4.7, 480)));
        assert!(fvu(&fresh.eval(&fit.expression), &fresh.eval(&law)).unwrap() < 1e-22);
        let outside = (0..x.rows()).find(|&i| !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] = -y[outside];
        assert!(Pilot::new(&x, &y).envelope().is_none());
    }

    #[test]
    fn a_shifted_quadratic_divisor_extrapolates_without_a_pole() {
        let x = Mat::from_vec(176, 3, Generator::new(8931).uniform_vec(0.25, 2.4, 528));
        let law = parse("2.7*exp(-0.875*(x0-0.61)**2+x1)/(x2**2+0.73*x2+1.6)").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        let pilot = Pilot::new(&x, &y);
        let fit = pilot.envelope().unwrap();
        let fresh = Columns::new(&Mat::from_vec(140, 3, Generator::new(765).uniform_vec(-3.1, 3.9, 420)));
        assert!(fvu(&fresh.eval(&fit.expression), &fresh.eval(&law)).unwrap() < 1e-22);
        let outside = (0..x.rows()).find(|&i| !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] *= 1.01;
        assert!(Pilot::new(&x, &y).envelope().is_none());
    }

    #[test]
    fn a_late_disagreement_outside_the_pilot_vetoes_a_modulation() {
        let x = Mat::from_vec(192, 3, Generator::new(837).uniform_vec(0.5, 4., 192 * 3));
        let mut y = Columns::new(&x).eval(&parse("x1*cos(2.175*x0**2)+x0*x2+4").unwrap());
        let pilot = Pilot::new(&x, &y);
        assert!(pilot.complete().is_some());
        let outside = (0..y.len()).find(|&i| !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] += 0.01;
        assert!(Pilot::new(&x, &y).complete().is_none());
    }

    #[test]
    fn a_reserved_sign_change_vetoes_a_folded_phase() {
        let x = Mat::from_vec(448, 3, Generator::new(7891).uniform_vec(-8., 8., 448 * 3));
        let truth = parse("1.56*tan(1.09*x2+0.38/x0-0.18*x1/(x2*x0)+0.3)").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let pilot = Pilot::new(&x, &y);
        let law = pilot.phase_geometry().unwrap();
        let fresh = Columns::new(&Mat::from_vec(128, 3, Generator::new(681).uniform_vec(-13., 13., 128 * 3)));
        assert!(fvu(&fresh.eval(&law.expression), &fresh.eval(&truth)).unwrap() < 1e-18);
        let (fit, _) = pilot.calibration();
        let omitted = (0..x.rows()).find(|&i| !fit.row_iter().any(|r| r == x.row(i))).unwrap();
        y[omitted] = -y[omitted];
        assert!(Pilot::new(&x, &y).phase_geometry().is_none());
    }

    #[test]
    fn one_omitted_row_can_veto_an_entire_nested_tree() {
        let mut x = Mat::from_vec(400, 3, Generator::new(9478).uniform_vec(-7., 7., 1200));
        for i in 0..x.rows() {
            x[(i, 1)] = 1. + x[(i, 1)].abs();
        }
        let g = parse("x0*cos(sqrt(2.42*log(x1)+0.3))+1.31*x2").unwrap();
        let mut y = Columns::new(&x).eval(&g);
        let pilot = Pilot::new(&x, &y);
        let law = pilot.wave_search(crate::phase_geometry::trees).unwrap();
        let new = Mat::from_vec(2, 3, vec![1.4, 1.01, 4., -1.7, 17., -0.3]);
        let fresh = Columns::new(&new);
        assert!(fvu(&fresh.eval(&law.expression), &fresh.eval(&g)).unwrap() < 1e-20);
        let (fit, _) = pilot.calibration();
        let omitted = (0..x.rows()).find(|&i| !fit.row_iter().any(|r| r == x.row(i))).unwrap();
        y[omitted] += 0.1;
        assert!(Pilot::new(&x, &y).wave_search(crate::phase_geometry::trees).is_none());
    }

    #[test]
    fn inferred_outer_denominator_must_predict_a_reserved_sign() {
        let x = Mat::from_vec(480, 4, Generator::new(16736).uniform_vec(-8., 8., 1920));
        let law = parse("x2/(x3*(4.17*x2+1.47*cos(1.29*x0-2.67*x1)))").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        let pilot = Pilot::new(&x, &y);
        let fit = pilot.outer().unwrap();
        let fresh = Columns::new(&Mat::from_vec(196, 4, Generator::new(731).uniform_vec(-11., 11., 784)));
        assert!(fvu(&fresh.eval(&fit.expression), &fresh.eval(&law)).unwrap() < 1e-18);
        let (train, _) = pilot.calibration();
        let outside = (0..x.rows()).find(|&i| !train.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] = -y[outside];
        assert!(Pilot::new(&x, &y).outer().is_none());
    }

    #[test]
    fn a_logarithmic_trend_survives_nested_link_discovery() {
        let draw = |seed| {
            let mut x = Mat::from_vec(400, 3, Generator::new(seed).uniform_vec(-7., 7., 1200));
            for i in 0..x.rows() {
                x[(i, 1)] = 0.1 + x[(i, 1)].abs();
                x[(i, 2)] = 0.21 + x[(i, 2)].abs();
            }
            x
        };
        let x = draw(643);
        let truth = parse("x2/(3.7*x0**4+0.85*x1*x0**2)+x2*x1**2+x2-2*x1+exp(x2)-log(x2)+log(x1)/2").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let model = Pilot::new(&x, &y).inferred(true, true).unwrap();
        let test = Columns::new(&draw(9876));
        assert!(fvu(&test.eval(&model.expression), &test.eval(&truth)).unwrap() < 1e-18);
    }

    #[test]
    fn a_reserved_sign_change_vetoes_a_power_lift() {
        let x = Mat::from_vec(192, 4, Generator::new(737).uniform_vec(0.35, 3.8, 768));
        let law = parse("(1.3576*cos(x1)-(2.851*x3+sqrt(x0)/x2)**(1/4))/x0").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        let pilot = Pilot::new(&x, &y);
        let model = pilot.descend().expect("lifted fourth root");
        let test = Columns::new(&Mat::from_vec(96, 4, Generator::new(619).uniform_vec(0.1, 5., 384)));
        assert!(fvu(&test.eval(&model.expression), &test.eval(&law)).unwrap() < 1e-18);
        let outside = (0..x.rows()).find(|&i| !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] = -y[outside];
        assert!(Pilot::new(&x, &y).descend().is_none());
    }

    #[test]
    fn learning_a_censored_coordinate_does_not_spend_its_veto_rows() {
        let mut x = Mat::from_vec(512, 4, Generator::new(827).uniform_vec(-4., 4., 2048));
        for i in 0..x.rows() {
            x[(i, 1)] = x[(i, 1)].abs() + 0.3;
            x[(i, 3)] = 3. + x[(i, 3)].abs();
        }
        let truth = parse("x2*x1+x2*exp(1.72*x0**2*x1-1.09*x3**2*log(x1))/(9+x0*x2+0.38*x0**2+x3)").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let model = Pilot::new(&x, &y).generated(true, true).expect("mixed-rate coordinate");
        let (support, _) = blocks::calibration(&x, &y);
        let row = (0..x.rows()).find(|&i| y[i].abs() < 10. && !support.row_iter().any(|r| r == x.row(i))).unwrap();
        assert!((model.expression.eval_at(x.row(row)) - y[row]).abs() < 1e-10);
        y[row] += 0.03;
        assert!(Pilot::new(&x, &y).generated(true, true).is_none());
    }

    #[test]
    fn a_large_exponential_cannot_hide_a_missing_linear_term() {
        let draw = |seed| Mat::from_vec(192, 3, Generator::new(seed).uniform_vec(0.7, 3.8, 576));
        let mut x = draw(763);
        for i in (0..192).step_by(17) {
            x[(i, 0)] = 0.011;
            x[(i, 1)] = -2.;
        }
        let truth = parse("x2*(sqrt(x0)+x2*x1)*(x0-x1+1.23*exp(-x1/x0))").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let pilot = Pilot::new(&x, &y);
        let model = pilot.descend().expect("recover the ordinary terms too");
        let test = Columns::new(&draw(172));
        assert!(fvu(&test.eval(&model.expression), &test.eval(&truth)).unwrap() < 1e-18, "{}", model.expression);
        let outside = (0..x.rows()).find(|&i| y[i].abs() < 100. && !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] += 0.2;
        assert!(Pilot::new(&x, &y).descend().is_none());
    }

    #[test]
    fn learned_inversion_is_frozen_before_validation() {
        let draw = |seed| Mat::from_vec(192, 4, Generator::new(seed).uniform_vec(0.35, 6., 768));
        let x = draw(771);
        let truth = parse("x1+sin(log(2.31*x3**3+0.817*x0*x1+1.013*x2))**2").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let pilot = Pilot::new(&x, &y);
        let answer = pilot.inferred(true, true).expect("composed learned inverse");
        let fresh = Columns::new(&draw(733));
        assert!(fvu(&fresh.eval(&answer.expression), &fresh.eval(&truth)).unwrap() < 1e-18);
        let outside = (0..x.rows()).find(|&i| !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[outside] += 0.01;
        assert!(Pilot::new(&x, &y).inferred(true, true).is_none());
    }

    #[test]
    fn a_reserved_observation_can_disprove_a_shared_rate() {
        let x = Mat::from_vec(192, 3, Generator::new(718).uniform_vec(-1.7, 1.7, 576));
        let law = parse("sin(3.2*x0)+0.91*exp(1.05*x1)+0.72*sin(3.2*x0)*exp(1.05*x1)+x2").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        let pilot = Pilot::new(&x, &y);
        let answer = pilot.joint().expect("joint solve");
        let fresh = Mat::from_vec(90, 3, Generator::new(243).uniform_vec(-2.2, 2.2, 270));
        let test = Columns::new(&fresh);
        assert!(fvu(&test.eval(&answer.expression), &test.eval(&law)).unwrap() < 1e-17);
        let row = (0..x.rows()).find(|&i| !pilot.panel.row_iter().any(|r| r == x.row(i))).unwrap();
        y[row] += 0.01;
        assert!(Pilot::new(&x, &y).joint().is_none());
    }

    #[test]
    fn a_plain_radical_does_not_acquire_an_inverse_tail_on_a_short_arc() {
        let x = Mat::from_vec(384, 2, Generator::new(518).uniform_vec(-930., -550., 768));
        let f = parse("-0.417*sqrt(-x1)").unwrap();
        let law = crate::fit(&x, &Columns::new(&x).eval(&f)).unwrap();
        let test = Columns::new(&Mat::from_vec(4, 2, vec![-3., -0.02, -4., -1e-5, -23., -2e-8, -100., -1e-10]));
        let v = test.eval(&law.expression);
        assert!(v.iter().zip(test.eval(&f)).all(|(p, t)| (p - t).abs() < 1e-8 * t.abs()), "{}", law.expression);
    }
}
