use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, dot, lstsq_gelsy, max_abs, mean, median, norm, ptp};
use eqfind_core::{Columns, Expr, Mat};
use std::f64::consts::{FRAC_PI_2, PI};

mod decay;
mod diffusion;
mod envelope;
mod sidebands;
#[cfg(test)]
mod tests;
mod turns;

struct Panel<'a> {
    cols: Columns,
    y: &'a [f64],
    peak: f64,
    noisy: bool,
}

fn regress(a: &mut Mat, y: &[f64]) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if scales.iter().any(|t| !t.is_normal()) || !all_finite(y) {
        return None;
    }
    for r in a.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (t, s) in r.iter_mut().zip(&scales) {
            *t /= s;
        }
    }
    let mut fit = lstsq_gelsy(a, y, Some(1e-11)).ok()?;
    if fit.rank != scales.len() {
        return None;
    }
    for (b, s) in fit.x.iter_mut().zip(scales) {
        *b /= s;
    }
    all_finite(&fit.x).then_some(fit.x)
}

impl Panel<'_> {
    fn error(&self, e: &Expr) -> f64 {
        predict(e, &self.cols).and_then(|v| fvu(&v, self.y)).unwrap_or(f64::INFINITY)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(1..=4).contains(&d) || x.rows() != y.len() || y.len() < 160 || max_abs(x.as_slice()) > 1e5 {
        return None;
    }
    let peak = max_abs(y);
    if !(1e-30..1e30).contains(&peak) || ptp(y) < 0.25 * peak {
        return None;
    }
    let panel = Panel { cols: Columns::new(x), y, peak, noisy: false };
    if let Some(law) = panel.modulated().or_else(|| panel.decay()) {
        return Some(law);
    }
    let second = dot(y, y) / (y.len() as f64 * peak * peak);
    if ptp(y) < 1.92 * peak || !(0.35..0.65).contains(&second) || mean(y).abs() > 0.25 * peak {
        return None;
    }
    match d {
        2 => panel.nested(),
        3..=4 => panel.sidebands(),
        _ => None,
    }
}

pub(super) fn denoise(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(160..=1024).contains(&y.len()) || !(1..=4).contains(&x.cols()) || y.len() != x.rows() || max_abs(x.as_slice()) > 1e5 {
        return None;
    }
    let peak = max_abs(y);
    if !(1e-30..1e30).contains(&peak) || ptp(y) < 0.25 * peak {
        return None;
    }
    let mut panel = Panel { cols: Columns::new(x), y, peak, noisy: true };
    if let Some(law) = panel.modulated().or_else(|| panel.decay()) {
        return Some(law);
    }
    let mut a: Vec<_> = y.iter().map(|t| t.abs()).collect();
    let k = 9 * (a.len() - 1) / 10;
    let (_, t, _) = a.select_nth_unstable_by(k, f64::total_cmp);
    let level = *t / (0.45 * PI).sin();
    if !(level > 0.72 * peak && mean(y).abs() < 0.25 * level && ptp(y) > 1.85 * level) {
        return None;
    }
    let second = dot(y, y) / (y.len() as f64 * level * level);
    if !(0.40..0.61).contains(&second) {
        return None;
    }
    match x.cols() {
        2 => panel.nested_with(level),
        3..=4 => {
            panel.peak = level;
            panel.sidebands()
        }
        _ => None,
    }
}
