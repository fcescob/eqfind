use super::*;
use eqfind_core::Rat;

fn design() -> Mat {
    Mat::from_fn(41, 3, |i, j| {
        let t = (i as f64 - 17.) / 13.;
        match j {
            0 => t,
            1 => 0.6 * t + (4.1 * t).cos(),
            _ => 1.,
        }
    })
}

fn noisy(x: &Mat) -> Vec<f64> {
    let mut y = x.matvec(&[-0.791, 1.316, 0.37]);
    for (i, v) in y.iter_mut().enumerate() {
        *v += 0.042 * (i as f64 * 2.351).sin();
    }
    y
}

#[test]
fn reject_aliases_in_one_fold_or_full_design_but_not_different_units() {
    let mut x = Mat::from_fn(18, 2, |i, j| if j == 0 { i as f64 } else { -3. * i as f64 });
    let y = vec![1.; x.rows()];
    assert!(FixedDesign::new(&x, &y).is_none());
    x[(0, 0)] = 1.;
    assert!(FixedDesign::new(&x, &y).is_some());
    assert!(CrossValidation::new(&x, &y, 3).is_none());
    let scaled = Mat::from_fn(18, 2, |i, j| if j == 0 { 1e-14 * i as f64 } else { 1. });
    let y = scaled.matvec(&[-4e13, 0.875]);
    let fit = FixedDesign::new(&scaled, &y).unwrap();
    assert!((fit.coefficients()[0] * 1e-14 + 0.4).abs() < 1e-12);
}

#[test]
fn affine_restrictions_and_increment_match_eliminating_columns() {
    let x = design();
    let y = noisy(&x);
    let model = FixedDesign::new(&x, &y).unwrap();
    let c = Mat::from_rows(&[[1., -2., 0.], [0., 0., 1.], [2., -4., 0.]]);
    let fit = model.solve(&c, &[0.35, -0.6, 0.7]).unwrap();
    let a: Vec<_> = x.row_iter().map(|r| 2. * r[0] + r[1]).collect();
    let b: Vec<_> = x.row_iter().zip(&y).map(|(r, v)| v - 0.35 * r[0] + 0.6).collect();
    let slope = dot(&a, &b) / dot(&a, &a);
    let direct = a.iter().zip(&b).map(|(u, v)| (slope * u - v).powi(2)).sum::<f64>();
    assert!((fit.coefficients[1] - slope).abs() < 1e-12);
    assert!((fit.sse - direct).abs() < 1e-10);
    assert!((direct - model.sse() - fit.increment).abs() < 1e-10);
    assert!(model.solve(&c, &[0.35, -0.6, 0.72]).is_none());
}

fn brute(x: &Mat, y: &[f64], t: f64, tie: bool) -> f64 {
    let feature = |i| x[(i, 1)] + if tie { t * x[(i, 0)] } else { 0. };
    let response = |i: usize| y[i] - if tie { 0. } else { t * x[(i, 0)] };
    let mut sse = 0.;
    for k in 0..3 {
        let rows: Vec<_> = (0..x.rows()).filter(|i| i % 3 != k).collect();
        let a = Mat::from_fn(rows.len(), 2, |i, j| if j == 0 { feature(rows[i]) } else { 1. });
        let b: Vec<_> = rows.iter().copied().map(response).collect();
        let fit = lstsq(&a, &b, None).unwrap();
        for i in (k..x.rows()).step_by(3) {
            sse += (feature(i) * fit.x[0] + fit.x[1] - response(i)).powi(2);
        }
    }
    sse
}

#[test]
fn signed_stationary_and_fixed_search_match_exhaustive_small_order_cv() {
    let x = design();
    let y = noisy(&x);
    let cv = CrossValidation::new(&x, &y, 3).unwrap();
    for (tie, bounds) in [(true, -1.27..=0.84), (false, -1.27..=0.84), (true, -0.42..=0.6)] {
        let (r, fit) = if tie { cv.best_tie(0, 1, bounds.clone(), 7) } else { cv.best_fixed(0, bounds.clone(), 7) }.unwrap();
        let mut min = f64::INFINITY;
        for q in 1..=7 {
            for p in -2 * q..=q {
                let t = p as f64 / q as f64;
                if bounds.contains(&t) {
                    min = min.min(brute(&x, &y, t, tie));
                }
            }
        }
        assert!((brute(&x, &y, r.to_f64(), tie) - min).abs() < 1e-10);
        assert!((fit.validation_sse - min).abs() < 1e-10);
    }
}

#[test]
fn large_order_and_explicit_restrictions_replay_on_all_folds() {
    let x = design();
    let y = x.matvec(&[-2., 3., 1.24]);
    let cv = CrossValidation::new(&x, &y, 3).unwrap();
    let (r, fit) = cv.best_tie(0, 1, -1.0..=1., 1_000_000).unwrap();
    assert_eq!(r, Rat::new(-2, 3).unwrap());
    assert!(fit.validation_sse < 1e-22);
    let fixed = Constraint::Fixed { column: 0, value: -2. };
    let (choice, result) = cv.select(&[Constraint::delete(1), Constraint::equal(0, 1), fixed]).unwrap();
    assert_eq!(choice, fixed);
    assert!(result.validation_sse < 1e-22);
}

#[test]
fn sequential_deletion_and_signed_tie_keep_a_free_intercept() {
    let x = Mat::from_fn(64, 4, |i, j| {
        let t = i as f64 / 7.;
        match j {
            0 => t.sin(),
            1 => t.cos(),
            2 => t,
            _ => 1.,
        }
    });
    let amplitude = 2_f64.sqrt();
    let y = x.matvec(&[-2. * amplitude / 3., amplitude, 0., std::f64::consts::PI]);
    let beta = simplify(&x, &y, 9).unwrap();
    assert_eq!(beta[2], 0.);
    assert_eq!(beta[0], (-2. / 3.) * beta[1]);
    assert!((beta[3] - std::f64::consts::PI).abs() < 1e-13);
}

#[test]
fn fieller_inverts_the_student_contrast_with_correlated_predictors() {
    let x = design();
    let fit = FixedDesign::new(&x, &noisy(&x)).unwrap();
    let set = fit.fieller(0, 1, 2., 2.024).unwrap();
    for k in -330..=-270 {
        let t = k as f64 * 0.001;
        let c = Mat::from_rows(&[[1., -2. * t, 0.]]);
        let contrast = fit.solve(&c, &[0.]).unwrap();
        let student = contrast.increment / (fit.sse() / fit.residual_df() as f64);
        assert_eq!(set.contains(t), student <= 2.024_f64.powi(2));
    }
}

#[test]
fn fieller_distinguishes_identification_ambiguity_and_unbounded_rays() {
    let x = Mat::from_fn(48, 3, |i, j| if j == 2 || i & (1 << j) == 0 { 1. } else { -1. });
    let interval = |a, b| {
        let y: Vec<_> = x.row_iter().map(|r| a * r[0] + b * r[1] + 0.005 * r[0] * r[1]).collect();
        FixedDesign::new(&x, &y).unwrap().fieller(0, 1, 2., 2.014).unwrap()
    };
    let strong = interval(-4., 3.);
    assert_eq!(strong.unique_rational(11), Rat::new(-2, 3));
    assert!(strong.unique_rational(10_000).is_none());
    let weak = interval(4., 0.);
    assert!(matches!(weak, FiellerSet::Outside { .. }));
    assert!(weak.contains(-1e8) && weak.contains(1e8) && !weak.contains(0.));
    assert!(weak.unique_rational(1).is_none());
    assert_eq!(interval(0., 0.), FiellerSet::All);
    let exact = FixedDesign::new(&Mat::identity(2), &[1., 1.]).unwrap();
    assert!(exact.fieller(0, 1, 1., 1.96).is_none());
}
