use super::*;
use eqfind_npyrand::Generator;

fn extrapolate(f: impl Fn(&[f64]) -> f64) {
    let draw = |seed, n| {
        let x = Mat::from_vec(512, 4, Generator::new(seed).uniform_vec(-7.3, 7.3, 2048));
        let (ids, y): (Vec<_>, Vec<_>) = x.row_iter().map(&f).enumerate().filter(|(_, v)| v.is_finite()).take(n).unzip();
        (x.select_rows(&ids), y)
    };
    let (x, y) = draw(157, 128);
    let law = propose(&x, &y).expect("missing transfer on real branch");
    let (fresh, truth) = draw(193, 80);
    let p = predict(&law, &Columns::new(&fresh)).unwrap();
    assert!(fvu(&p, &truth).unwrap() < 1e-19, "{law}");
}

#[test]
fn shifted_and_reciprocal_waves() {
    extrapolate(|x| 0.63 - 1.77 * ((0.927 / x[2]).sin() / x[2]).ln());
    extrapolate(|x| 1.2 + 0.93 * (1.54 * x[0] + 0.41).cos().ln());
    extrapolate(|x| -1.32 + 3.1 * (0.52 * (2.91 * x[1] - 0.27).sin() / x[1]).asin());
}

#[test]
fn signed_check_includes_excluded_contacts() {
    let x = Mat::from_fn(128, 1, |i, _| if i == 0 { 1e-9 } else { i as f64 / 8. - 7.93 });
    let mut y: Vec<_> = x.row_iter().map(|r| (r[0].sin() / r[0]).asin()).collect();
    assert!(propose(&x, &y).is_some());
    y[1] = PI - y[1];
    assert!(propose(&x, &y).is_none());
}

#[test]
fn plateau_and_winding_on_opposite_sides_of_poles() {
    extrapolate(|x| {
        let t = (1.68 * x[0] + 0.37).cos();
        if (-0.22..0.15).contains(&t) {
            return f64::NAN;
        }
        0.36 - 2.11 * (1.37 * (-0.88 / t).exp()).cos().ln()
    });
}

#[test]
fn shifted_log_denominator_on_permuted_axes() {
    for [z, w, u, v] in [[1, 3, 2, 0], [2, 0, 1, 3]] {
        extrapolate(|x| 1.81 * x[z] - 0.77 + 1. / (1.73 * x[w] + 0.41 - 2.85 * (3.2 * x[u] - 1.6 * x[v]).ln()));
    }
}

#[test]
fn shared_axis_with_offset_and_nuisance_columns() {
    let panel = |seed| {
        let mut x = Mat::from_vec(128, 12, Generator::new(seed).uniform_vec(-3., 3., 128 * 12));
        for i in 0..x.rows() {
            x[(i, 11)] = x[(i, 0)];
            x[(i, 0)] = 0.;
        }
        let y = x
            .row_iter()
            .map(|row| {
                let t = row[11];
                1.87 * t + 1. / (1.43 * t + 0.47 - 1.6 * (1.2 + 0.29 * t).ln())
            })
            .collect::<Vec<_>>();
        (x, y)
    };
    let (x, y) = panel(571);
    let e = propose(&x, &y).unwrap();
    let (fresh, truth) = panel(791);
    let p = predict(&e, &Columns::new(&fresh)).unwrap();
    assert!(fvu(&p, &truth).unwrap() < 1e-19, "{e}");
}
