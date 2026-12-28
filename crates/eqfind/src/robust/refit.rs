use super::{Expert, kernel, prediction_text, stress};
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{max_abs, mean, std};
use eqfind_core::{Columns, Expr, Mat, Program};

pub(super) fn tensor(x: &Mat, y: &[f64]) -> Option<Expr> {
    kernel::fit(x, y).filter(|(_, r)| *r < std(y)).map(|(e, _)| e)
}

struct Trial {
    fit: Expert,
    pred: Vec<f64>,
    charge: f64,
}

impl Trial {
    fn add(&mut self, law: &Expr, held: &[usize], cols: &Columns) -> Option<()> {
        let values = predict(law, cols)?;
        for (&i, p) in held.iter().zip(values) {
            self.pred[i] = p;
        }
        self.charge += (law.count_ops() as f64).ln_1p();
        Some(())
    }
}

fn stable(law: &Expr, x: &Mat, y: &[f64]) -> bool {
    let p = Program::new(law);
    let center = mean(y);
    let limit = 2. * (y.len() as f64).sqrt() * std(y);
    let mut row = vec![0.; x.cols()];
    for j in 0..x.cols() {
        let (lo, hi) = x.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        for source in x.row_iter() {
            row.copy_from_slice(source);
            for value in [lo, hi] {
                row[j] = value;
                if !((p.at(&row, &[]) - center).abs() <= limit) {
                    return false;
                }
            }
        }
    }
    true
}

pub(super) fn compete(x: &Mat, y: &[f64], order: &[usize], recipes: &[(Expert, Expr)]) -> Option<(Expr, Vec<f64>)> {
    let n = y.len();
    if recipes.is_empty() || !(32..=128).contains(&n) || x.cols() > 8 || max_abs(x.as_slice()) > 1e10 || !(1e-60..=1e60).contains(&max_abs(y)) {
        return None;
    }
    let region = eqfind_certify::input_box(&stress(x));
    let safe = |law: &Expr| eqfind_certify::enclose(law, &region, 24).is_some();
    let initial = &order[..n / 4];
    let cols = Columns::new(&x.select_rows(initial));
    let mut valid: Vec<_> = recipes
        .iter()
        .filter_map(|(fit, law)| {
            let mut trial = Trial { fit: *fit, pred: vec![0.; n], charge: 0. };
            trial.add(law, initial, &cols)?;
            Some(trial)
        })
        .collect();
    for fold in 1..4 {
        if valid.is_empty() {
            return None;
        }
        let (start, end) = (fold * n / 4, (fold + 1) * n / 4);
        let train: Vec<_> = order[..start].iter().chain(&order[end..]).copied().collect();
        let build = x.select_rows(&train);
        let target: Vec<_> = train.iter().map(|&i| y[i]).collect();
        let held = &order[start..end];
        let cols = Columns::new(&x.select_rows(held));
        valid.retain_mut(|trial| (trial.fit)(&build, &target).is_some_and(|law| safe(&law) && trial.add(&law, held, &cols).is_some()));
    }
    let trial = valid
        .into_iter()
        .filter_map(|t| {
            let loss = fvu(&t.pred, y)?;
            let price = loss * (1. + t.charge / (4 * n) as f64);
            (price < 0.25).then_some((price, t))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))?
        .1;
    let law = (trial.fit)(x, y)?;
    if !safe(&law) || !stable(&law, x, y) || prediction_text(&law).is_none() {
        return None;
    }
    predict(&law, &Columns::new(x))?;
    Some((law, trial.pred))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn cancellation_along_the_sample_diagonal_does_not_make_a_quotient_stable() {
        let x = Mat::from_fn(41, 2, |i, _| 0.001 + i as f64 / 40.);
        let y = x.col(0);
        assert!(stable(&Expr::sym(0), &x, &y));
        assert!(!stable(&(Expr::sym(0).powi(2) / Expr::sym(1)), &x, &y));
    }

    #[test]
    fn a_changed_response_cannot_move_its_own_omitted_prediction() {
        let n = 53;
        let order = Generator::new(7823).permutation(n);
        let x = Mat::from_fn(n, 2, |i, j| ((i * (1 + 3 * j)) % n) as f64 / 19. - 1.);
        let mut y: Vec<_> = x.row_iter().map(|r| r[0] * r[1] + r[0] * r[0]).collect();
        let build = &order[n / 4..];
        let run = |target: &[f64]| {
            let seed = tensor(&x.select_rows(build), &build.iter().map(|&i| target[i]).collect::<Vec<_>>()).unwrap();
            compete(&x, target, &order, &[(tensor, seed)]).unwrap()
        };
        let i = order[n / 2];
        let (original, first) = run(&y);
        y[i] += 0.4;
        let (changed, second) = run(&y);
        assert_eq!(first[i], second[i]);
        assert!((values(&original, &x)[i] - values(&changed, &x)[i]).abs() > 0.001);
        assert!(fvu(&second, &y).unwrap() > 0.001);
    }
}
