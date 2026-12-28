use super::*;

fn samples(d: usize) -> Mat {
    let mut state = 177_u64;
    Mat::from_fn(160, d, |_, _| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        4. * (state >> 11) as f64 / (1_u64 << 53) as f64 - 2.
    })
}

fn recover(x: Mat, f: impl Fn(&[f64]) -> f64) {
    let y: Vec<_> = x.row_iter().map(f).collect();
    let law = propose(&x.slice_rows(0, 128), &y[..128]).unwrap();
    let pred = predict(&law, &Columns::new(&x.slice_rows(128, 160))).unwrap();
    assert!(fvu(&pred, &y[128..]).is_some_and(|v| v < 1e-22), "{law}");
}

#[test]
fn signed_radical_under_a_quintic_trend() {
    recover(samples(2), |x| 1.3 * x[0] * x[1].powi(4) - 2.4 * x[0].powi(2) - (0.8 + x[1].powi(8) + 0.4 * x[0].powi(2)).sqrt());
}

#[test]
fn log_denominator_not_on_the_first_axis() {
    let mut x = samples(3);
    for t in x.as_mut_slice() {
        *t += 2.1;
    }
    recover(x, |x| 1.7 * x[2].powi(3) - x[1] + (2.2 * x[2].sqrt() - 0.7 * x[0]) * x[0].ln() / x[2].ln());
}

#[test]
fn nonunit_rates_with_an_overlapping_radical() {
    recover(samples(7), |x| 1.2 * x[3] * x[4] - 0.45 * x[6] + 1.8 * x[0] + (2.7 + 0.83 * x[2]).sqrt() + 0.65 * (0.7 * x[2] + 1.2 * x[5] - 0.85 * x[1]).exp());
}

#[test]
fn logarithm_in_an_unknown_denominator() {
    let mut x = samples(5);
    for r in x.as_mut_slice().as_chunks_mut::<5>().0 {
        r[0] += 2.4;
        r[4] += 2.4;
    }
    recover(x, |x| 0.62 * (x[1] - x[2]).exp() + x[3] * (0.39 * x[2].cos() + 2.1 * x[2].sin()) / ((x[0] + x[4]).ln() - 0.8 * x[1] + 1.2 * x[1].exp()));
}

#[test]
fn squared_identity_cannot_hide_a_branch_change() {
    let x = samples(2);
    let y: Vec<_> = x
        .row_iter()
        .enumerate()
        .map(|(i, r)| {
            let root = (1. + r[0] * r[0]).sqrt();
            r[1] + if i == x.rows() - 1 { -root } else { root }
        })
        .collect();
    assert!(propose(&x, &y).is_none());
}

#[test]
fn sign_changing_gain_on_a_real_product_branch() {
    let mut x = samples(6);
    for r in x.as_mut_slice().as_chunks_mut::<6>().0 {
        r[2] = r[2].copysign(r[4]);
    }
    recover(x, |r| 1.7 * r[0] + (r[1] * r[2] * r[3] - 0.73 * r[5]) * (r[2] * r[4]).sqrt());
}

#[test]
fn denominator_does_not_need_a_constant() {
    let mut x = samples(4);
    for r in x.as_mut_slice().as_chunks_mut::<4>().0 {
        r[0] += 2.6;
        r[1] += 2.8;
    }
    recover(x, |r| (r[2] * r[0] + 0.51 * r[1].powi(2) * r[2] * r[3]) / (r[0] + 1.9 * r[0] * r[1]));
}

#[test]
fn shared_pole_across_two_root_channels() {
    let mut x = samples(3);
    for r in x.as_mut_slice().as_chunks_mut::<3>().0 {
        r[0] += 2.6;
        r[1] += 2.8;
    }
    recover(x, |r| (r[2] * r[0] + r[0].sqrt() * (r[1] * r[1] - 0.73 * r[2])) / (r[0] + r[1] + 0.7));
}

#[test]
fn a_decaying_carrier_cannot_erase_the_far_tail() {
    let mut x = samples(3);
    for r in x.as_mut_slice().as_chunks_mut::<3>().0 {
        r[0] = 47. * r[0] + 146.;
        r[1] += 4.;
    }
    recover(x, |r| (-r[0]).exp() * (r[0] + 0.37).sin() * (r[0].ln() + (r[2] / r[1] + 0.35) / (r[0] + 4.15)));
}
