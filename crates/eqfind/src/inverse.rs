mod charts;

use std::borrow::Cow;
use std::cell::OnceCell;
use std::sync::Arc;

use eqfind_certify::replay;
use eqfind_core::linalg::{ptp, std};
use eqfind_core::{Columns, Expr, Mat, Prior};
use eqfind_npyrand::Generator;
use eqfind_refine::refine;
use rustc_hash::FxHashSet;

use eqfind_core::schedule::{Pending, Schedule, Speculation};

use crate::imitation::law;
use charts::Scout;

const REFINE_EVALUATIONS: usize = 60;
const REPLAY_ROWS: usize = 24;

fn error(expr: &Expr, cols: &Columns, y: &[f64]) -> f64 {
    if expr.is_constant() || expr.has_special() {
        return f64::INFINITY;
    }
    let pred = cols.eval(expr);
    if pred.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    pred.iter().zip(y).map(|(p, t)| (p - t).abs()).fold(0., f64::max) / std(y)
}

fn admissible(expr: &Expr, x: &Mat, cols: &Columns, y: &[f64]) -> bool {
    !(error(expr, cols, y) > 1e-8) && replay(expr, x, y, Some(REPLAY_ROWS)) <= 1e-8
}

struct Evidence<'a> {
    panel: Mat,
    target: Vec<f64>,
    x: Cow<'a, Mat>,
    y: Cow<'a, [f64]>,
    prior: Prior,
    cuts: Cow<'a, [Expr]>,
}

type Engine = (f64, &'static str, fn(&Evidence) -> Vec<Expr>);

// On a smooth patch, nearby rows have almost identical projective
// fingerprints. Give the tiny hole probes above-average leverage in
// standardized (x,y) coordinates; still certify on the unfiltered data.
fn dispersed(e: &Evidence) -> Vec<Expr> {
    let mut leverage = vec![0.; e.target.len()];
    let mut axes = 0;
    let mut project = |values: &[f64]| {
        let center = eqfind_core::linalg::mean(values);
        let energy = values.iter().map(|v| (v - center).powi(2)).sum::<f64>();
        if energy > 0. {
            let weight = values.len() as f64 / energy;
            for (s, v) in leverage.iter_mut().zip(values) {
                *s += (v - center).powi(2) * weight;
            }
            axes += 1;
        }
    };
    let mut col = vec![0.; e.target.len()];
    for j in 0..e.panel.cols() {
        col.iter_mut().zip(e.panel.col_iter(j)).for_each(|(v, x)| *v = x);
        project(&col);
    }
    project(&e.target);
    let rows: Vec<_> = (0..leverage.len()).filter(|&i| leverage[i] >= axes as f64).collect();
    if rows.len() < REPLAY_ROWS {
        return eqfind_holes::propose(&e.panel, &e.target, &e.prior);
    }
    let y: Vec<_> = rows.iter().map(|&i| e.target[i]).collect();
    eqfind_holes::propose(&e.panel.select_rows(&rows), &y, &e.prior)
}

fn engines(prior: &Prior, cuts: bool, scout: Option<&Scout>) -> Vec<Engine> {
    let links = prior.sqrt + prior.log + prior.exp + prior.trig;
    let mut engines = Vec::with_capacity(12);
    let mut offer = |engine: Engine, applies: fn(&Scout, &Prior) -> bool| {
        // These are ordering hints only. Quiet or poorly modelled inputs
        // must never lose access to a class of inverse problems.
        let preferred = scout.is_some_and(|s| applies(s, prior));
        engines.push((preferred, engine));
    };
    // A pencil either cancels a pole or exposes a weak quotient hidden
    // behind an additive background. Contrast adjacent QR prefixes: small
    // residuals alone are uninformative on a nearly constant smooth patch.
    offer((prior.div + prior.add, "pencil", |e| eqfind_pencil::propose(&e.panel, &e.target)), |s, w| {
        (s.pencil < 0.01 && s.pencil < 0.1 * s.additive && w.div > 0.5) || (s.polynomial > 0.1 && s.additive < 0.1 * s.polynomial)
    });
    offer((links, "holes", |e| eqfind_holes::propose(&e.panel, &e.target, &e.prior)), |s, _| {
        s.additive.min(s.logarithmic).min(s.squared) < std::f64::consts::FRAC_1_SQRT_2
    });
    if scout.is_some_and(|s| s.polynomial < 0.1) {
        offer((links, "dispersed", dispersed), |_, _| true);
    }
    let span = if cuts { 1. } else { prior.power + prior.mul };
    offer((span, "span", |e| eqfind_nested::relations::propose(&e.panel, &e.target, &e.prior, &e.cuts)), |s, _| s.pencil < 0.01);
    offer((prior.sqrt + prior.div, "hidden", |e| eqfind_hidden::propose(&e.panel, &e.target)), |s, w| s.pencil < 1e-4 && w.sqrt + w.div > 0.5);
    offer((prior.exp + prior.log, "differential", |e| eqfind_differential::propose(&e.panel, &e.target)), |s, w| {
        (s.additive < 0.5 && w.exp + w.log > 0.5) || (s.pencil < 1e-6 && s.additive < 0.01)
    });
    offer((links + prior.mul, "coordinates", |e| eqfind_latent::coordinates::propose(&e.panel, &e.target)), |s, _| s.pencil < 1e-6 && s.additive < 0.01);
    offer((prior.div + links / 2., "extension", |e| eqfind_latent::extension::propose(&e.panel, &e.target)), |s, w| {
        s.squared < 0.1 * s.additive && w.sqrt + w.div > 0.5
    });
    offer((prior.trig, "harmonic", |e| eqfind_harmonic::propose(&e.panel, &e.target)), |_, w| w.trig > 0.25);
    offer((links, "tower", |e| eqfind_compositum::propose(&e.panel, &e.target)), |s, w| s.logarithmic < 0.1 * s.additive && w.log + w.exp > 0.5);
    offer((prior.mul + links / 2., "foliation", |e| eqfind_passive::passive::propose(&e.panel, &e.target)), |s, w| {
        s.logarithmic < s.additive && s.logarithmic < 0.5 && w.mul > 0.5
    });
    offer((prior.mul, "virtual", |e| eqfind_vector::virtual_state::propose(&e.x, &e.y).unwrap_or_default()), |s, _| s.polynomial < 0.1);
    engines.sort_by(|(p, a), (q, b)| q.cmp(p).then_with(|| b.0.total_cmp(&a.0)));
    engines.into_iter().map(|(_, e)| e).collect()
}

pub(crate) fn recover(x: &Mat, y: &[f64], cuts: &[Expr], schedule: Schedule) -> Option<(Expr, String)> {
    let rows = y.len();
    let n = rows.min(448).min((7 * rows / 8).max(24));
    let picks = Generator::new(1807).choice(rows, n, false);
    let panel = x.select_rows(&picks);
    let target: Vec<f64> = picks.iter().map(|&i| y[i]).collect();
    if ptp(&target) == 0. {
        return None;
    }
    let scout = Scout::analyze(&panel, &target);
    let prior = eqfind_policy::predict(&panel, &target);
    let input = Evidence { panel, target, x: Cow::Borrowed(x), y: Cow::Borrowed(y), prior, cuts: Cow::Borrowed(cuts) };
    let engines = engines(&prior, !cuts.is_empty(), scout.as_ref());
    let (speculation, shared);
    let mut early: Vec<Pending<Vec<Expr>>> = Vec::new();
    let evidence = match schedule {
        Schedule::Sequential => &input,
        Schedule::Concurrent => {
            speculation = Speculation::new();
            shared = Arc::new(Evidence { x: Cow::Owned(x.clone()), y: Cow::Owned(y.to_vec()), cuts: Cow::Owned(cuts.to_vec()), ..input });
            early.extend(engines.iter().map(|&(_, _, propose)| {
                let evidence = Arc::clone(&shared);
                speculation.spawn(move || propose(&evidence))
            }));
            shared.as_ref()
        }
    };
    let (panel, target) = (&evidence.panel, &evidence.target[..]);
    let panel_cols = OnceCell::new();
    let all_cols = OnceCell::new();
    let mut seen: FxHashSet<Expr> = FxHashSet::default();
    let first = scout.and_then(|s| s.candidate).map(|expr| ("chart", vec![expr]));
    let mut early = early.into_iter();
    let rounds = engines.into_iter().map(|(_, key, propose)| {
        let proposals = match early.next() {
            Some(pending) => pending.wait(),
            None => propose(evidence),
        };
        (key, proposals)
    });
    for (name, proposals) in first.into_iter().chain(rounds) {
        let (mut best, mut loss) = (None, 0.05);
        for expr in proposals {
            if !seen.insert(expr.clone()) {
                continue;
            }
            let deviation = error(&expr, panel_cols.get_or_init(|| Columns::new(panel)), target);
            if deviation <= 1e-8 && admissible(&expr, x, all_cols.get_or_init(|| Columns::new(x)), y) {
                match law(&expr, name, x, y) {
                    Some(law) => return Some((law, name.to_owned())),
                    None => continue,
                }
            }
            if deviation < loss {
                (best, loss) = (Some(expr), deviation);
            }
        }
        if let Some(best) = best
            && loss > 1e-10
            && let Some(fitted) = refine(&best, panel, target, REFINE_EVALUATIONS)
            && admissible(&fitted, x, all_cols.get_or_init(|| Columns::new(x)), y)
            && let method = format!("{name}+fit")
            && let Some(law) = law(&fitted, &method, x, y)
        {
            return Some((law, method));
        }
    }
    None
}
