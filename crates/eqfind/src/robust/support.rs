use super::{rays, rectangles};
use crate::pole_profile;
use eqfind_core::check::predict;
use eqfind_core::linalg::{max_abs, mean, norm};
use eqfind_core::{Columns, Expr, Mat};

struct Energy {
    original: f64,
    deleted: f64,
    center: f64,
}

fn energy(y: &[f64]) -> Option<Energy> {
    let center = mean(y);
    let k = (0..y.len()).max_by(|&i, &j| (y[i] - center).abs().total_cmp(&(y[j] - center).abs()))?;
    let original = y.iter().map(|t| (t - center).powi(2)).sum::<f64>();
    if !original.is_normal() {
        return None;
    }
    let anchor = y[usize::from(k == 0)];
    let rest = || y.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, v)| v - anchor);
    let shift = rest().sum::<f64>() / (y.len() - 1) as f64;
    let deleted = rest().map(|t| (t - shift).powi(2)).sum::<f64>();
    let center = anchor + shift;
    Some(Energy { original, deleted, center })
}

fn log_probability(t: f64, n: usize, rectangle: bool) -> f64 {
    if rectangle {
        let a = (n - 6) as f64 / 2.;
        a * t.ln() + (a * (1. - t)).ln_1p()
    } else {
        (n - 3) as f64 / 2. * t.ln()
    }
}

pub(super) enum Selection {
    Supported(Expr),
    Isolated { center: f64, remaining: f64 },
}

pub(super) fn select(x: &Mat, y: &[f64]) -> Option<Selection> {
    let (n, d) = x.shape();
    if !(32..=128).contains(&n) || !(1..=6).contains(&d) || !(1e-60..=1e60).contains(&max_abs(y)) {
        return None;
    }
    let Energy { original, deleted, center } = energy(y)?;
    if deleted >= 0.875 * original {
        return None;
    }
    let cols = Columns::new(x);
    let region = eqfind_certify::input_box(&super::stress(x));
    let mut best = f64::INFINITY;
    let mut winner = None;
    let mut offer = |law: Expr, count: f64, rectangle: bool| {
        let Some(mut z) = predict(&law, &cols) else { return };
        for (t, v) in z.iter_mut().zip(y) {
            *t -= v;
        }
        let loss = norm(&z).powi(2);
        let t = loss / deleted;
        let ceiling = if deleted < 0.75 * original { 0.025 } else { 0.001 };
        if !(t < 1. && loss < ceiling * original) {
            return;
        }
        let evidence = count.ln() + log_probability(t, n, rectangle);
        if evidence > (0.01_f64 / 3.).ln() {
            return;
        }
        let cost = n as f64 * 0.5 * (loss / original).max(1e-24).ln() + count.ln();
        if cost < best && eqfind_certify::enclose(&law, &region, 24).is_some() {
            best = cost;
            winner = Some(Selection::Supported(law));
        }
    };
    if let Some(law) = rays::propose(x, y) {
        offer(law, 20_f64.powi(d as i32), false);
    }
    if let Some(law) = pole_profile::discrete(x, y) {
        offer(law, ((1 + 4 * d).pow(3) * 512 * 12) as f64, false);
    }
    if deleted < 0.75 * original
        && let Some(law) = rectangles::propose(x, y)
    {
        let atoms = 1 + d + d * (d + 1) / 2;
        offer(law, atoms.pow(4) as f64, true);
    }
    winner.or_else(|| (deleted < 0.01 * original).then_some(Selection::Isolated { center, remaining: deleted / original }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn one_exception_at_an_extreme_coordinate_does_not_authorize_extrapolation() {
        let mut rng = Generator::new(912);
        let x = Mat::from_vec(74, 3, rng.uniform_vec(-4., 4., 222));
        let mut y: Vec<_> = (0..74).map(|_| 2.3 + rng.standard_normal() * 0.02).collect();
        let j = (0..74).max_by(|&i, &j| x[(i, 0)].total_cmp(&x[(j, 0)])).unwrap();
        y[j] += 90.;
        let Some(Selection::Isolated { center: v, .. }) = select(&x, &y) else { panic!("impulse acquired support") };
        assert!((v - 2.3).abs() < 0.01);
        y.fill(1e15 + 0.125);
        y[j] += 1e6;
        let Some(Selection::Isolated { center, .. }) = select(&x, &y) else { panic!("invented a secondary signal") };
        assert_eq!(center, 1e15 + 0.125);
    }

    #[test]
    fn a_product_can_be_supported_after_any_one_row_is_deleted() {
        let mut rng = Generator::new(381);
        let x = Mat::from_vec(320, 4, rng.uniform_vec(-3., 3., 1280));
        let target: Vec<_> = x.row_iter().map(|r| r[2].exp() * r[3].sin() * r[0]).collect();
        let y: Vec<_> = target[..103].iter().map(|v| v + 0.02 * rng.standard_normal()).collect();
        let Some(Selection::Supported(law)) = select(&x.slice_rows(0, 103), &y) else { panic!("lost product") };
        assert!(fvu(&values(&law, &x.slice_rows(103, 320)), &target[103..]).unwrap() < 1e-5);
    }
}
