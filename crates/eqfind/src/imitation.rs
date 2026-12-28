use eqfind_certify::replay;
use eqfind_core::check::{self, aside};
use eqfind_core::linalg::median;
use eqfind_core::{Columns, Expr, Formula, Mat, Program};
use eqfind_refine::refine;

use crate::{polish, snapped};

pub(super) const UNITS: f64 = 50.;
pub(super) const MEASURED: i32 = 6;

pub(super) fn rounding(column: &[f64], fewest: i32) -> Vec<f64> {
    let written = |v: &f64| {
        let text = format!("{v:e}");
        let (digits, exponent) = text.trim_start_matches('-').split_once('e').expect("a finite number");
        (digits.len() as i32 - i32::from(digits.contains('.')), exponent.parse::<i32>().expect("an exponent"))
    };
    let (mut digits, mut decimals) = (0, i32::MIN);
    for v in column.iter().filter(|v| **v != 0.) {
        let (d, e) = written(v);
        (digits, decimals) = (digits.max(d), decimals.max(d - 1 - e));
        if digits > 14 {
            return column.iter().map(|v| f64::EPSILON * v.abs()).collect();
        }
    }
    column
        .iter()
        .map(|v| {
            let last = f64::EPSILON * v.abs();
            if digits < fewest || *v == 0. {
                return last;
            }
            last.max(0.5 * 10_f64.powi((written(v).1 + 1 - digits).max(-decimals)))
        })
        .collect()
}

fn units(expr: &Expr, x: &Mat, y: &[f64]) -> f64 {
    let program = Program::new(expr);
    let cols = Columns::new(x);
    let pred = cols.run(&program, &[]);
    let mut unit = rounding(y, 0);
    // Perturb only columns read by the expression. All other slices and the
    // compiled traversal are shared across finite differences.
    for j in expr.inputs_used() {
        let mut nudged = rounding(cols.col(j), MEASURED);
        for (v, original) in nudged.iter_mut().zip(cols.col(j)) {
            *v += original;
        }
        let mut inputs = cols.slices();
        inputs[j] = &nudged;
        for (u, (moved, p)) in unit.iter_mut().zip(program.run(&inputs, x.rows(), &[]).iter().zip(&pred)) {
            *u += (moved - p).abs();
        }
    }
    for ((u, p), t) in unit.iter_mut().zip(pred).zip(y) {
        *u = if p == *t { 0. } else { (p - t).abs() / u.max(f64::MIN_POSITIVE) };
        if !u.is_finite() {
            return f64::INFINITY;
        }
    }
    median(&unit)
}

pub(super) fn genuine(expr: &Expr, x: &Mat, y: &[f64]) -> Option<Expr> {
    let holds = |e: &Expr| units(e, x, y) <= UNITS;
    if !expr.has_float() || holds(expr) {
        return Some(expr.clone());
    }
    let live = polish::prune(expr, x, y);
    snapped(&live).filter(holds).or_else(|| snapped(&polish::gauge(&live)).filter(holds)).or_else(|| refine(&live, x, y, eqfind_refine::MAX_NFEV).filter(holds))
}

pub(super) fn law(expr: &Expr, method: &str, x: &Mat, y: &[f64]) -> Option<Expr> {
    let Some(aside) = aside() else { return Some(expr.clone()) };
    let law = genuine(expr, x, y);
    if law.is_none() {
        aside.put(expr, method);
    }
    law
}

pub(super) fn matched(expr: &Expr, method: &str, x: &Mat, y: &[f64]) -> Option<Formula> {
    let model = check::matched(expr, method, x, y)?;
    let law = law(expr, method, x, y)?;
    if law == *expr { Some(model) } else { check::matched(&law, method, x, y) }
}

pub(super) fn known(x: &Mat, y: &[f64]) -> Option<Formula> {
    let models = aside()?.all().into_iter().filter_map(|(expr, method)| {
        let model = check::matched(&expr, &method, x, y).filter(|_| replay(&expr, x, y, Some(24)) <= 1e-8)?;
        Some((eqfind_parsimony::score(&expr, x, y).map_or(f64::INFINITY, |s| s.score), expr.to_string(), model))
    });
    models.min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))).map(|(_, _, model)| model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    fn table(law: &str, lo: f64, hi: f64) -> (Mat, Vec<f64>) {
        let x = Mat::from_fn(200, 1, |i, _| lo + (hi - lo) * ((i * 77) % 200) as f64 / 199.);
        let y = Columns::new(&x).eval(&parse(law).unwrap());
        (x, y)
    }

    fn series(x: &Mat, y: &[f64], center: f64) -> Expr {
        let terms: Vec<String> = (0..7).map(|p| format!("{}*(x0 - {center})**{p}", 0.1 + 0.07 * f64::from(p))).collect();
        refine(&parse(&terms.join(" + ")).unwrap(), x, y, 60).unwrap()
    }

    #[test]
    fn a_polynomial_that_follows_a_wave_to_ten_digits_is_no_law() {
        let (x, y) = table("2.17*sin(0.83*x0)", 1., 1.4);
        let series = series(&x, &y, 1.2);
        assert!(check::matched(&series, "test", &x, &y).is_some());
        assert!(genuine(&series, &x, &y).is_none());
    }

    #[test]
    fn a_law_with_loose_constants_gets_them_fitted() {
        let (x, y) = table("2.17*sin(0.83*x0) + 1.31", 0.5, 4.);
        let loose = parse("2.1700000003*sin(0.8299999998*x0) + 1.3100000001").unwrap();
        assert!(units(&loose, &x, &y) > UNITS);
        assert!(units(&genuine(&loose, &x, &y).unwrap(), &x, &y) <= UNITS);
    }

    #[test]
    fn what_a_fit_left_in_a_law_is_not_held_against_it() {
        let x = Mat::from_fn(300, 2, |i, j| 0.3 + 3.4 * ((i * [77, 131][j]) % 300) as f64 / 299.);
        let y = Columns::new(&x).eval(&parse("exp(-(x0 - 1)**2)/((x1 - 5/2)**2 + 6/5)").unwrap());
        let (a, b) = ("(0.952572422989037*x0 - 0.9525724229890342)**2", "((0.9128709291728954*x1 - 2.282177322932094)**2 + 1)");
        let left = parse(&format!("0.8333333333330485*exp(3.505e-16*{a}*log({b}) - 1.1020568313238153*{a})/{b}**1.0000000000028397")).unwrap();
        assert!(units(&left, &x, &y) > UNITS);
        let law = genuine(&left, &x, &y).unwrap();
        assert!(!law.has_float() && units(&law, &x, &y) <= UNITS, "{law}");
    }

    #[test]
    fn rounding_inside_a_law_is_not_held_against_it() {
        let (x, y) = table("1.7*sin(41.3*(x0 - 3)**3 - 0.2)", 2.999, 3.001);
        assert!(genuine(&parse("1.7*sin(41.3*(x0 - 3)**3 - 0.2)").unwrap(), &x, &y).is_some());
    }

    #[test]
    fn a_table_written_with_few_digits_is_held_to_those() {
        let law = "2.17*sin(0.83*x0) + 1.31";
        for form in [|v: f64| format!("{v:.9}"), |v: f64| format!("{v:.9e}")] {
            let short = |v: f64| form(v).parse::<f64>().unwrap();
            let (x, y) = table(law, 0.5, 4.);
            let (x, y) = (Mat::from_fn(200, 1, |i, _| short(x[(i, 0)])), y.iter().map(|v| short(*v)).collect::<Vec<f64>>());
            assert!(units(&parse(law).unwrap(), &x, &y) < 3.);
        }
        assert_eq!(rounding(&[0.25, 1.5, 3.], MEASURED), [0.25, 1.5, 3.].map(|v| v * f64::EPSILON));
    }
}
