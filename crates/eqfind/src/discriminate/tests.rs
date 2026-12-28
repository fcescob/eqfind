use super::*;

fn brackets(plan: &Plan, d: f64, tolerance: f64) {
    assert!(plan.lower <= d + 2e-14 && plan.upper >= d - 2e-14, "{plan:?}");
    assert!(plan.converged && plan.gap <= tolerance, "{plan:?}");
}

#[test]
fn fixed_predictions_price_noise_and_centered_test() {
    let left = [1e15, 5., -18.];
    let right = [1e15 + 1., 9., -20.];
    let plan = two(&left, &right, &[0.5, 2., 2.], &[4., 9., 4.], 4.).unwrap();
    brackets(&plan, 2., 1e-12);
    assert_eq!(plan.effort, [4., 0., 0.]);
    assert!((plan.risk - 0.158_655_253_931_457_07).abs() < 1e-13);
    let test = plan.contrast.unwrap();
    assert!(test.score(&[left[0], f64::NAN, f64::NAN]).unwrap() < 0.);
    assert!(test.score(&right).unwrap() > 0.);
}

#[test]
fn mixed_support_not_a_single_greedy_measurement() {
    let ys = [vec![2., 0.], vec![0., 1.], vec![2., 0.]];
    let left = Family::Point(&[0., 0.]);
    let right = Family::Hull(&ys);
    let one = [1.; 2];
    let plan = plan(left, right, &one, &one, &[], 4.).unwrap();
    brackets(&plan, 4. / 3., 1e-8);
    assert!((plan.effort[0] - 4. / 3.).abs() < 1e-7);
    assert!((plan.effort[1] - 8. / 3.).abs() < 1e-7);
    let counts = plan.round_up(&one).unwrap();
    assert_eq!(counts.counts, [2, 3]);
    assert_eq!(counts.cost, 5.);
    let test = plan.contrast.unwrap();
    assert!(ys.iter().all(|y| test.score(y).unwrap() > 0.));
    let limited = plan_with(left, right, &one, &one, &[], 4., Options { max_atoms: 1, ..Options::default() }).unwrap();
    assert!(!limited.converged && limited.lower == 0. && limited.upper >= 4. / 3.);
}

#[test]
fn independent_information_changes_the_allocation() {
    let ys = [vec![2., 0.], vec![0., 1.]];
    let one = [1.; 2];
    let left = Family::Point(&[0., 0.]);
    let right = Family::Hull(&ys);
    let balanced = plan(left, right, &one, &one, &[0.25, 1.], 3.).unwrap();
    brackets(&balanced, 17_f64.sqrt() / 3., 1e-8);
    assert!((balanced.effort[0] - 7. / 6.).abs() < 1e-7);
    let boundary = plan(left, right, &one, &one, &[2., 0.], 1.).unwrap();
    brackets(&boundary, (8_f64 / 9.).sqrt(), 1e-8);
    assert!(boundary.effort[0] < 1e-7);
    let old_only = plan(left, right, &one, &one, &one, 0.).unwrap();
    brackets(&old_only, 0.8_f64.sqrt(), 1e-8);
    assert_eq!(old_only.effort, [0., 0.]);
}

#[test]
fn impossible_is_distinct_from_an_empty_design() {
    let no_data = two(&[2.], &[3.], &[1.], &[1.], 0.).unwrap();
    assert!(!no_data.impossible && no_data.contrast.is_none());
    let same = two(&[2.], &[2.], &[1.], &[1.], 10.).unwrap();
    assert!(same.impossible && same.risk == 0.5);
    let ys = [vec![-1.], vec![1.]];
    let budget = budget_for_error(Family::Hull(&ys), Family::Point(&[0.]), &[1.], &[1.], &[], 0.1).unwrap();
    assert!(budget.impossible && budget.upper.is_none());
}

#[test]
fn tiny_unit_distance_still_yields_a_finite_budget() {
    let left = Family::Point(&[0., 0.]);
    let ys = [vec![2e-12, 0.], vec![0., 1e-12]];
    let right = Family::Hull(&ys);
    let one = [1.; 2];
    let cost = budget_for_error(left, right, &one, &one, &[], 0.05).unwrap();
    let sufficient = cost.upper.unwrap();
    let expected = (3e12 * 1.644_853_626_951_472_2_f64).powi(2);
    assert!(cost.lower <= expected && sufficient >= expected);
    assert!((sufficient / expected - 1.).abs() < 1e-7);
    let purchased = plan(left, right, &one, &one, &[], sufficient).unwrap();
    assert!(purchased.risk <= 0.05 + 1e-9);
}

#[test]
fn target_error_including_old_readings_and_extreme_tails() {
    let budget = |old: &[f64], p: f64| budget_for_error(Family::Point(&[0.]), Family::Point(&[2.]), &[1.], &[1.], old, p).unwrap();
    let target = 1.644_853_626_951_472_2_f64.powi(2);
    let fresh = budget(&[], 0.05);
    assert!(fresh.lower <= target && fresh.upper.unwrap() >= target && fresh.converged);
    let additional = budget(&[1.], 0.05);
    assert!(additional.lower <= target - 1. && additional.upper.unwrap() >= target - 1.);
    assert_eq!(budget(&[3.], 0.05).upper, Some(0.));
    let tail = budget(&[], 1e-20);
    assert!((tail.upper.unwrap().sqrt() - 9.262_340_089_798_409).abs() < 1e-10);
}

#[test]
fn singular_trust_region_and_indefinite_hard_case() {
    let linear = Mat::from_vec(1, 2, vec![0., 2.]);
    let q = [Mat::from_vec(2, 2, vec![-1., 0., 0., 2.])];
    let family = Family::Quadratic { center: &[3.], linear: &linear, quadratic: &q };
    let hard = plan(Family::Point(&[0.]), family, &[1.], &[1.], &[], 1.).unwrap();
    brackets(&hard, 5. / 3., 1e-8);
    let actual = hard.witness.unwrap();
    let x = actual.right_parameter.unwrap();
    assert!(x[0] * x[0] + x[1] * x[1] <= 1.);
    assert!((x[1] + 1. / 3.).abs() < 1e-7);
    assert!((actual.upper - 5. / 3.).abs() < 1e-7);
    let q = [Mat::from_vec(2, 2, vec![0., 0., 0., 2.])];
    let family = Family::Quadratic { center: &[3.], linear: &linear, quadratic: &q };
    let flat = plan(family, Family::Point(&[0.]), &[1.], &[1.], &[], 1.).unwrap();
    brackets(&flat, 2.5, 1e-8);
}

#[test]
fn convexification_can_hide_nonconvex_separation() {
    let linear = Mat::from_vec(2, 1, vec![1., 0.]);
    let q = [Mat::zeros(1, 1), Mat::from_vec(1, 1, vec![1.])];
    let family = Family::Quadratic { center: &[0., 0.], linear: &linear, quadratic: &q };
    let p = plan(Family::Point(&[0., 1.]), family, &[1.; 2], &[1.; 2], &[], 1.).unwrap();
    assert!(p.upper < 1e-8 && p.contrast.is_none(), "{p:?}");
    let actual = p.witness.unwrap();
    let x = actual.right_parameter.unwrap()[0];
    assert!(x.abs() <= 1. && actual.upper > 0.6 && actual.risk_lower < p.risk_lower);
    assert!((actual.right[1] - x * x).abs() < 1e-12);
}

#[test]
fn invalid_measurements_and_malformed_families_are_rejected() {
    let point = Family::Point(&[1.]);
    assert!(two(&[1.], &[0.], &[0.], &[1.], 1.).is_err());
    assert!(plan(point, point, &[1.], &[1.], &[f64::NAN], 1.).is_err());
    let bad = Family::Quadratic { center: &[1.], linear: &Mat::zeros(1, 2), quadratic: &[Mat::zeros(1, 1)] };
    assert!(matches!(plan(point, bad, &[1.], &[1.], &[], 1.), Err(DesignError::Family)));
}
