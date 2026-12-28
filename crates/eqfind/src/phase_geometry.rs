use std::f64::consts::PI;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq_gelsy, max_abs, median, norm, ptp, qr};
use eqfind_core::{Columns, Expr, Mat};

mod affine_cauchy;
mod analytic_cells;
mod angular_pencil;
mod balanced_tail;
mod binary_germs;
pub(super) mod binary_turns;
mod blind_divisor;
mod box_products;
mod branch_atlas;
mod branches;
mod cancellation;
mod channels;
mod chirp_sieve;
pub(super) mod diagonal_sections;
mod displaced_waves;
mod dominant_fiber;
mod envelope_jet;
mod envelope_lift;
mod factor_pursuit;
mod factor_sections;
mod folded_latent;
mod gauge_residues;
mod implicit_sheets;
mod interacting_sheets;
mod interference;
mod local_germs;
pub(super) mod log_envelope;
mod mixed_phases;
pub(super) mod modulated;
mod moving_poles;
mod oblique;
pub(super) mod outer;
mod periodic_fiber;
mod phase;
mod phase_connection;
mod phase_divisor;
mod phase_divisors;
mod phase_intervals;
mod phase_path;
mod phase_profiles;
mod pole_modes;
mod pole_sections;
mod poles;
mod product_jet;
mod product_modules;
mod projective_turns;
mod pullback;
mod ratio_phase;
mod residual_pencil;
mod residue_space;
pub(super) mod residues;
mod resonant_envelope;
mod ridge_fold;
mod scalar_children;
mod scale_branches;
mod scaled_wave;
mod signed_facets;
mod singular_jet;
mod sparse_composition;
mod sparse_outer;
mod sparse_relations;
mod spectrum;
mod square_pencil;
mod transcendental_mix;
mod transverse_germs;
mod trend_jets;
mod trial;
mod warped;
mod weak_sections;
mod wide_children;
mod wide_tail;
mod width_divisors;
mod winding_cells;

type Search = fn(&Mat, &[f64]) -> Option<Expr>;
type Chart = (&'static str, Search);

fn select(x: &Mat, y: &[f64], charts: &[Chart]) -> Option<(&'static str, Expr)> {
    charts.iter().find_map(|&(name, fit)| fit(x, y).map(|law| (name, law)))
}

pub(super) fn envelopes(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    let charts: [Chart; 4] = [
        ("pilot:width-divisors", width_divisors::propose),
        ("pilot:balanced-tail", balanced_tail::propose),
        ("pilot:envelopes", envelope_lift::propose),
        ("pilot:dominant", dominant_fiber::propose),
    ];
    if crate::ordinary_unit(y) {
        select(x, y, &charts)
    } else {
        select(x, y, &charts[..3]).or_else(|| select(x, y, &[("pilot:tail-cell", analytic_cells::propose)]))
    }
}

pub(super) fn physical(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    scale_branches::propose(x, y).map(|law| ("pilot:scale-branches", law))
}

pub(super) fn paired(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    select(x, y, &[("pilot:interference", interference::propose), ("pilot:product-modules", product_modules::propose)])
}

pub(super) fn continuation(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    select(
        x,
        y,
        &[
            ("pilot:local-germs", local_germs::propose),
            ("pilot:displaced-waves", displaced_waves::propose),
            ("pilot:transverse-germs", transverse_germs::propose),
            ("pilot:analytic-cells", analytic_cells::propose),
            ("pilot:singular-jet", singular_jet::propose),
            ("pilot:cancellation", cancellation::propose),
        ],
    )
}

pub(super) fn components(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    select(
        x,
        y,
        &[
            ("pilot:box-products", box_products::propose),
            ("pilot:signed-facets", signed_facets::propose),
            ("pilot:phase-intervals", phase_intervals::propose),
            ("pilot:binary-germs", binary_germs::propose),
            ("pilot:resonant-envelope", resonant_envelope::propose),
            ("pilot:winding-cells", winding_cells::propose),
            ("pilot:residue-space", residue_space::propose),
            ("pilot:factor-pursuit", factor_pursuit::propose),
            ("pilot:warped", warped::propose),
            ("pilot:trend-jets", trend_jets::propose),
            ("pilot:interacting-sheets", interacting_sheets::propose),
            ("pilot:gauge-residues", gauge_residues::propose),
            ("pilot:implicit-sheets", implicit_sheets::propose),
            ("pilot:weak-sections", weak_sections::propose),
        ],
    )
}

pub(super) fn joint_sections(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    select(
        x,
        y,
        &[
            ("pilot:residual-pencil", residual_pencil::propose),
            ("pilot:envelope-jet", envelope_jet::propose),
            ("pilot:phase-connection", phase_connection::propose),
            ("pilot:pole-modes", pole_modes::propose),
            ("pilot:square-pencil", square_pencil::propose),
            ("pilot:loaded", gauge_residues::loaded::propose),
            ("pilot:modulated", modulated::propose),
        ],
    )
}

pub(super) fn factorized(x: &Mat, y: &[f64]) -> Option<Expr> {
    product_jet::propose(x, y)
}

pub(super) fn trees(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    select(
        x,
        y,
        &[
            ("pilot:sparse-outer", sparse_outer::propose),
            ("pilot:divisors", phase_divisors::propose),
            ("pilot:winding", crate::secants::winding::propose),
            ("pilot:ridge-fold", ridge_fold::propose),
            ("pilot:wide-tail", wide_tail::propose),
            ("pilot:transcendental-mix", transcendental_mix::propose),
            ("pilot:branch-atlas", branch_atlas::propose),
            ("pilot:pole-sections", pole_sections::propose),
            ("pilot:pullback", pullback::propose),
            ("pilot:phase-divisor", phase_divisor::propose),
            ("pilot:scaled-wave", scaled_wave::propose),
            ("pilot:blind-divisor", blind_divisor::propose),
            ("pilot:lifted-ratio", binary_turns::quotient::propose),
            ("pilot:confluent", moving_poles::harmonic::propose),
            ("pilot:scalar-children", scalar_children::propose),
            ("pilot:phase-profiles", phase_profiles::propose),
            ("pilot:projective-turns", projective_turns::propose),
            ("pilot:wide-children", wide_children::propose),
            ("pilot:channels", channels::propose),
            ("pilot:phase-path", phase_path::propose),
            ("pilot:branches", branches::propose),
            ("pilot:sparse-composition", sparse_composition::propose),
            ("pilot:sparse-relations", sparse_relations::propose),
            ("pilot:oblique", oblique::propose),
        ],
    )
    .or_else(|| if x.cols() <= 3 { coupled(x, y) } else { None })
    .or_else(|| readout(x, y))
}

// A monotone readout can hide a line or an independent modulation.
// Derive the inner parameters from its inverse; the original observation
// and the normal full-table veto remain the acceptance criteria.
fn readout(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    if !(2..=3).contains(&x.cols()) || y.len() < 96 {
        return None;
    }
    let sign = y[0].signum();
    if !y.iter().all(|t| t * sign > 0.) {
        return None;
    }
    let (lo, hi) = y.iter().map(|v| v.abs()).fold((f64::INFINITY, 0f64), |(a, b), t| (a.min(t), b.max(t)));
    if hi < 1.5 * lo {
        return None;
    }
    let mut t = Vec::with_capacity(y.len());
    for log in [false, true] {
        t.clear();
        t.extend(y.iter().map(|v| if log { v.abs().ln() } else { v.abs().sqrt() }));
        for fit in [modulated::propose as Search, oblique::propose] {
            let Some(pred) = fit(x, &t) else { continue };
            let core = if log { pred.exp() } else { pred.powi(2) };
            let law = if sign > 0. { core } else { -core };
            if let Some(v) = predict(&law, &Columns::new(x))
                && fvu(&v, y).is_some_and(|s| s < 1e-20)
            {
                return Some(("pilot:readout", law));
            }
        }
    }
    None
}

fn coupled(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    select(x, y, &[("pilot:mixed-phases", mixed_phases::propose), ("pilot:folded-latent", folded_latent::propose)])
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<(&'static str, Expr)> {
    select(
        x,
        y,
        &[
            ("pilot:chirp", chirp_sieve::propose),
            ("pilot:angular-pencil", angular_pencil::propose),
            ("pilot:periodic-fiber", periodic_fiber::propose),
            ("pilot:meromorphic", meromorphic),
            ("pilot:cauchy", affine_cauchy::propose),
            ("pilot:factor-sections", factor_sections::propose),
            ("pilot:ratio-phase", ratio_phase::propose),
        ],
    )
    .or_else(|| if x.cols() > 3 { coupled(x, y) } else { None })
}

#[derive(Clone, Copy, PartialEq)]
enum Atom {
    Axis(usize),
    Product(usize, usize),
    Inverse(usize),
    Ratio(usize, usize),
    OverPair(Option<usize>, usize, usize),
}

impl Atom {
    fn value(self, x: &[f64]) -> f64 {
        match self {
            Self::Axis(i) => x[i],
            Self::Product(i, j) => x[i] * x[j],
            Self::Inverse(i) => 1. / x[i],
            Self::Ratio(i, j) => x[i] / x[j],
            Self::OverPair(k, i, j) => k.map_or(1., |h| x[h]) / (x[i] * x[j]),
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::Axis(i) => x(i),
            Self::Product(i, j) => x(i) * x(j),
            Self::Inverse(i) => x(i).powi(-1),
            Self::Ratio(i, j) => x(i) / x(j),
            Self::OverPair(k, i, j) => k.map_or_else(Expr::one, x) / (x(i) * x(j)),
        }
    }
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: f64,
    axes: Vec<Atom>,
}

impl Panel<'_> {
    fn finish(&self, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        finish(self.x, self.y, self.scale, law)
    }
}

fn finish(x: &Mat, y: &[f64], scale: f64, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
    let cols = Columns::new(x);
    let plain = law(Expr::float);
    let rough = predict(&plain, &cols);
    if rough.as_ref().and_then(|v| fvu(v, y)).is_some_and(|e| e > 1e-6) {
        return None;
    }
    let mut fallback = None;
    let mut best = 1e-16;
    let floor = scale.min(1.);
    let named = law(constant);
    let exact = predict(&named, &cols);
    for (expr, v) in [(named, exact), (plain, rough)] {
        let Some(v) = v else { continue };
        let Some(e) = fvu(&v, y) else { continue };
        if e <= 1e-22 && v.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) {
            return Some(expr);
        }
        if e < best && v.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-7 * (t.abs() + floor)) {
            fallback = Some(expr);
            best = e;
        }
    }
    fallback
}

fn with_trend(mut law: Expr, x: &Mat, beta: &[f64], size: f64, number: fn(f64) -> Expr) -> Expr {
    for (i, &b) in beta.iter().enumerate() {
        let scale = if i == x.cols() { 1. } else { x.col_iter(i).map(f64::abs).fold(0., f64::max) };
        if b.abs() * scale > 1e-12 * size {
            law = law + if i == x.cols() { number(b) } else { number(b) * Expr::sym(i) };
        }
    }
    law
}

fn wrap(t: f64) -> f64 {
    t - PI * (t / PI).round()
}

fn dual_norm(r: &Mat, j: usize, work: &mut [f64]) -> f64 {
    work[j] = 1. / r[(j, j)];
    for k in j + 1..work.len() {
        work[k] = -(j..k).map(|i| r[(i, k)] * work[i]).sum::<f64>() / r[(k, k)];
    }
    norm(&work[j..])
}

fn solve(a: &mut Mat, y: &[f64]) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if scales.iter().any(|t| !t.is_normal()) || !all_finite(y) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (t, s) in row.iter_mut().zip(&scales) {
            *t /= s;
        }
    }
    let mut fit = lstsq_gelsy(a, y, Some(1e-11)).ok()?;
    if fit.rank != scales.len() {
        return None;
    }
    for (t, s) in fit.x.iter_mut().zip(scales) {
        *t /= s;
    }
    all_finite(&fit.x).then_some(fit.x)
}

pub(super) fn fit<const P: usize>(n: usize, iterations: usize, mut params: [f64; P], eval: impl Fn(usize, [f64; P]) -> (f64, [f64; P])) -> Option<[f64; P]> {
    let mut jac = Mat::zeros(n, P);
    let mut err = vec![0.; n];
    for _ in 0..iterations {
        for (i, e) in err.iter_mut().enumerate() {
            let (r, grad) = eval(i, params);
            jac.row_mut(i).copy_from_slice(&grad);
            *e = r;
        }
        let mut changed = false;
        for (p, step) in params.iter_mut().zip(solve(&mut jac, &err)?) {
            changed |= *p + step != *p;
            *p += step;
        }
        if !changed {
            break;
        }
    }
    Some(params)
}

fn meromorphic(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 80 || !(1..=8).contains(&x.cols()) {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() || max_abs(y) < 4. * scale {
        return None;
    }
    let mut axes = Vec::new();
    for i in 0..x.cols() {
        axes.push(Atom::Axis(i));
        axes.extend((0..=i).map(|j| Atom::Product(i, j)));
        if !x.col_iter(i).any(|t| t == 0.) {
            axes.push(Atom::Inverse(i));
            axes.extend((0..x.cols()).filter(|&j| i != j).map(|j| Atom::Ratio(j, i)));
        }
    }
    let data = Panel { x, y, scale, axes };
    poles::identify(&data).or_else(|| phase::identify(&data))
}

pub(super) fn prediction_charts(x: &Mat, y: &[f64]) -> impl Iterator<Item = Expr> {
    let charts: &[Search] = if !crate::ordinary_unit(y) || max_abs(x.as_slice()) > 1e8 {
        &[]
    } else if x.cols() == 1 {
        &[displaced_waves::predict, scale_branches::predict, pole_modes::predict]
    } else {
        &[
            dominant_fiber::predict,
            moving_poles::propose,
            product_modules::predict,
            gauge_residues::predict,
            interacting_sheets::predict,
            gauge_residues::loaded::predict,
            factor_pursuit::predict,
            pole_modes::predict,
            implicit_sheets::predict,
        ]
    };
    charts.iter().filter_map(move |fit| fit(x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, law: &str) {
        let draw = |seed, width: f64| Mat::from_vec(380, d, Generator::new(seed).uniform_vec(-width, width, d * 380));
        let truth = parse(law).unwrap();
        let train = draw(7713, 8.6);
        let mut y = Columns::new(&train).eval(&truth);
        let law = meromorphic(&train, &y).unwrap_or_else(|| panic!("lost {law}"));
        let test = Columns::new(&draw(553, 13.));
        let e = fvu(&test.eval(&law), &test.eval(&truth)).unwrap();
        assert!(e < 1e-17, "{law}, FVU {e}");
        y[226] = -y[226];
        assert!(meromorphic(&train, &y).is_none());
    }

    #[test]
    fn independent_windings_and_nuisance_axes() {
        transfer(4, "-2.31*tan(1.72*x3+0.38/x2+0.29*x1/(x2*x0)-0.25)");
        transfer(3, "0.76*tan(2.42*x2/x1*cos(0.82/x0)+0.23)");
    }

    #[test]
    fn shifts_and_modulation_do_not_fix_the_pole_lattice() {
        transfer(4, "(3-1.42*x1+0.7*x2)/sin(4.29*x0*x3-0.31)");
        transfer(3, "(2.73*x0-1.2)*tan(0.97*x1+0.6)*cos(1.31*x2-0.2)");
    }
}
