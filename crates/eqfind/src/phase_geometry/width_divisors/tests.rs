use super::*;
use eqfind_npyrand::Generator;

fn sample(seed: u64, n: usize, d: usize, extent: f64) -> Mat {
    Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-extent, extent, n * d))
}

fn transfer(x: Mat, test: Mat, f: impl Fn(&[f64]) -> f64) {
    let mut y: Vec<_> = x.row_iter().map(&f).collect();
    let law = propose(&x, &y).expect("missing divisor");
    let pred = predict(&law, &Columns::new(&test)).unwrap();
    for (r, v) in test.row_iter().zip(pred) {
        let t = f(r);
        assert!((v - t).abs() <= 1e-10 * t.abs() + 1e-12, "{law}: {v} != {t}");
    }
    let tiny = y.iter_mut().min_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap();
    *tiny += 0.1;
    assert!(propose(&x, &y).is_none());
}

#[test]
fn signed_exponential_with_shared_divisor() {
    let mut x = sample(352, 448, 4, 1.);
    x.row_mut(0).copy_from_slice(&[0.4, 1., 1., 1.]);
    transfer(x, sample(711, 112, 4, 1.01), |r| {
        let q = 660. * r[1] * r[3].powi(2) + 35. * r[2] + 4. * r[3];
        (2.1 - 0.8 * r[2] + 0.5 * r[1] - 3.2 * q.exp()) / r[0]
    });
}

#[test]
fn odd_power_of_oblique_quotient() {
    transfer(sample(940, 324, 4, 4.), sample(931, 127, 4, 8.), |r| ((r[3] + 0.81 * r[0] - 1.) / (1. + 2. * r[1].tan() - 0.4 * r[2].cos() + r[0])).powi(7));
}

#[test]
fn branch_limited_cubic() {
    fn panel(seed: u64, n: usize, extent: f64) -> Mat {
        let mut x = sample(seed, n, 5, extent);
        for i in 0..n {
            let r = x.row_mut(i);
            let z = 0.999 * r[0] / extent;
            r[0] = 0.7 * r[1] * (r[4] + 3.4) - z / (0.25 * (r[4] - 0.5));
        }
        x
    }
    transfer(panel(665, 420, 6.), panel(83, 87, 7.), |r| {
        let q = 0.25 * (r[4] - 0.5) * (0.7 * r[1] * (r[4] + 3.4) - r[0]);
        (0.92 * r[2] + r[3] + 1.4) / q.asin()
    });
}

#[test]
fn cubic_divisor_keeps_its_common_affine_factor_near_a_zero() {
    let (terms, _) = polynomial(3);
    let c: Vec<_> = terms
        .iter()
        .map(|term| match term {
            Term::Cube(2, 1, 1) => -1.,
            Term::Mono(Atom::Product(2, 1)) => 3.13,
            Term::Mono(Atom::Product(1, 0)) => 1.,
            Term::Mono(Atom::Axis(2)) => 0.5958,
            Term::Mono(Atom::Axis(0)) => 0.18,
            _ => 0.,
        })
        .collect();
    let factor = divide_cubic(3, &terms, &c).unwrap();
    for x in [-0.18 + 1e-13, 1.3, -4.5] {
        let t = (x + 0.18) * (0.26 + 0.91 * (3.31 - x));
        assert!((factor.eval_at(&[0.26, x, 0.91]) / t - 1.).abs() < 1e-13);
    }
}

#[test]
fn square_in_a_radical_extension() {
    fn panel(seed: u64, n: usize, extent: f64) -> Mat {
        let mut x = sample(seed, n, 5, extent);
        for i in 0..n {
            x[(i, 1)] = 2.3 + 0.5 * x[(i, 1)].abs();
        }
        x
    }
    transfer(panel(833, 352, 5.5), panel(144, 114, 7.2), |r| {
        let p = 1.6 * r[4] + 0.28 + (r[2] + 0.7 * r[4] - 0.4) * (r[1] - 2.3).sqrt();
        (r[3] * p / (r[2] - 0.2 * r[4] + 1.37)).powi(2) - r[0]
    });
    transfer(panel(440, 367, 4.), panel(983, 100, 8.), |r| {
        let p = r[2] + 1.1 + (0.4 * r[4] + r[0]) * (r[1] - 2.3).sqrt();
        -(r[3] * p / (1.1 + r[0] - 0.2 * r[2])).powi(2)
    });
}

#[test]
fn rotated_poles_with_oblique_affine_gain() {
    fn panel(seed: u64, n: usize, extent: f64) -> Mat {
        let mut x = sample(seed, n, 5, extent);
        for i in 0..n {
            x[(i, 4)] = (x[(i, 4)] / extent - 0.83) / 1.24;
        }
        x
    }
    transfer(panel(114, 335, 4.), panel(333, 119, 8.), |r| 1.27 - 0.72 * r[0] + (r[1] - 2. * r[2]) * (r[3] + (0.83 + 1.24 * r[4]).asin()).tan() / r[2]);
}

#[test]
fn laurent_clock_and_harmonic_fan() {
    transfer(sample(912, 337, 4, 5.), sample(433, 95, 4, 10.), |r| (1.5 * r[2] - 0.3) * (r[3] * r[1] / r[0]).tan() + 0.2 * r[3] + 1.2);
    transfer(sample(317, 347, 5, 6.), sample(27, 119, 5, 8.), |r| (r[0] - 2.2 * r[3]) * (r[4] * (3. * r[1] + 2. * r[2])).tan() + r[2] * 0.3);
}
