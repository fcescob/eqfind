use super::{Columns, Expr, Mat, axpy, dot, fvu, max_abs, median, norm, predict as replay, solve};

mod contract;
mod fold;
pub(super) mod loaded;
mod poles;
mod tensor;
mod translated;

type Term = u64;

fn axis(j: usize) -> Term {
    1 << (4 * j)
}

fn exponent(t: Term, j: usize) -> usize {
    ((t >> (4 * j)) & 15) as usize
}

fn monomial(mut t: Term, x: &[f64]) -> f64 {
    let mut v = 1.;
    while t != 0 {
        let j = t.trailing_zeros() as usize / 4;
        v *= x[j];
        t -= axis(j);
    }
    v
}

fn powers(d: usize, order: usize) -> Vec<Term> {
    let mut terms = vec![0_u64];
    let mut start = 0;
    for _ in 0..order {
        let end = terms.len();
        for k in start..end {
            let t = terms[k];
            let last = (t.trailing_zeros() as usize / 4 + 1).min(d);
            terms.extend((0..last).map(|j| t + axis(j)));
        }
        start = end;
    }
    terms
}

fn horner(terms: &[(Term, f64)], x: &[Expr]) -> Expr {
    let Some(&(top, _)) = terms.last() else { return Expr::zero() };
    let Some((v, rest)) = x.split_last() else { return Expr::float(terms[0].1) };
    let mut end = terms.len();
    let mut value = Expr::zero();
    for k in (0..=exponent(top, rest.len())).rev() {
        let start = terms[..end].partition_point(|&(t, _)| exponent(t, rest.len()) < k);
        value = value * v;
        if start < end {
            value = value + horner(&terms[start..end], rest);
        }
        end = start;
    }
    value
}

struct Data<'a> {
    x: &'a Mat,
    raw: &'a [f64],
    scale: f64,
    y: Vec<f64>,
}

impl Data<'_> {
    fn anchor(&self) -> Option<&[f64]> {
        let (i, _) = self.y.iter().enumerate().min_by(|a, b| (a.1.abs() - 1.).abs().total_cmp(&(b.1.abs() - 1.).abs()))?;
        Some(self.x.row(i))
    }

    fn checked(&self, law: Expr) -> Option<Expr> {
        let law = Expr::float(self.scale) * law;
        let v = replay(&law, &Columns::new(self.x))?;
        (fvu(&v, self.raw)? <= 1e-22 && v.iter().zip(self.raw).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * self.scale.min(1.))).then_some(law)
    }
}

fn panel<'a>(x: &'a Mat, y: &'a [f64]) -> Option<Data<'a>> {
    if !(3..=10).contains(&x.cols()) || y.len() < 128 || x.rows() != y.len() {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() || max_abs(y) < 4. * scale {
        return None;
    }
    Some(Data { x, raw: y, scale, y: y.iter().map(|v| v / scale).collect() })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let data = panel(x, y)?;
    if x.cols() <= 5 { poles::identify(&data).or_else(|| translated::identify(&data)) } else { fold::identify(&data).or_else(|| tensor::identify(&data)) }
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    contract::oblique(&panel(x, y)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design(n: usize, d: usize, start: usize, span: f64) -> Mat {
        Mat::from_fn(n, d, |i, j| {
            let k = ((i + start) * d + j + 1) as f64;
            span * ((k.sin() * 7391.3).rem_euclid(2.) - 1.)
        })
    }

    fn check(d: usize, law: fn(&[f64]) -> f64) {
        let x = design(448, d, 0, 1.4);
        let y = x.row_iter().map(law).collect::<Vec<_>>();
        let expr = propose(&x, &y).expect("identified on the inner box");
        let outer = design(97, d, 600, 2.1);
        let pred = Columns::new(&outer).eval(&expr);
        for (row, z) in outer.row_iter().zip(pred) {
            let target = law(row);
            assert!((z - target).abs() < 1e-9 * (1. + target.abs()), "{z} != {target}");
        }
    }

    #[test]
    fn signed_mixed_residues_and_corruption() {
        let law = |x: &[f64]| (2. + x[0] * x[1] + x[2] * x[3] + 0.008 * x[2].powi(2) * x[0]) / ((x[3] + 0.45) * (x[1] - 0.07));
        check(4, law);
        let x = design(448, 4, 0, 1.4);
        let mut y = x.row_iter().map(law).collect::<Vec<_>>();
        y[102] = -y[102];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn ten_inputs_with_affine_remainder() {
        check(10, |x| {
            let load = x[0] + 0.16 * x[1] - 0.12 * x[4].powi(2) + 0.13 * x[8] * x[5] + 0.008 * x[7];
            (x[6] + 0.12) * (x[2] - 0.15) * (1. + 0.28 * x[9]) * load + 0.04 * x[3] - 0.07
        });
    }

    #[test]
    fn folded_envelope_with_a_weak_interaction() {
        check(7, |x| {
            let e = (-4.6 * x[4]).exp();
            let h = (x[1] - 0.45).abs();
            let envelope = (e - 0.38) * (1. + 0.7 * h) + 0.001 * x[3] * (e + h);
            envelope * (x[6] + 0.12 * x[2] + 0.3) * (1. + 0.07 * x[0] * x[5])
        });
    }

    #[test]
    fn weak_double_poles_near_the_measurements() {
        check(4, |x| {
            let u = x[0] + 0.712;
            let v = x[3] - 0.65;
            0.6 + (1. + x[2]) * (1. + 0.07 / u + 0.0001 / u.powi(2)) * (1. - 0.2 / v + 1e-5 / v.powi(2)) + 0.002 * x[1]
        });
    }

    #[test]
    fn negative_exponential_displacement_in_a_coupled_quadric() {
        check(5, |x| {
            let shifted = x[4] - (-58. * x[1] + 0.8).exp();
            0.2 - 0.4 * x[3] + (1. + 0.8 * x[0] - 0.19 * x[1]) / ((x[2] + 0.16) * (shifted - 0.23) + 0.2 * x[0] - 0.4)
        });
    }

    #[test]
    fn distant_cubic_denominator_after_contraction() {
        check(4, |x| {
            let z = x[1];
            let load = x[0] * (1. + 0.14 * x[0] + 0.09 * x[2]) + 0.02 * x[2].powi(4) + 0.004 * x[0] * z.powi(3);
            (x[3].powi(2) + 0.25 * x[3] + 0.1) * load / (1. + 0.12 * z + 0.04 * z * z + 0.004 * z.powi(3)) + 0.008
        });
    }

    #[test]
    fn a_smooth_high_order_load_must_not_move_the_divisor() {
        let f = |r: &[f64]| {
            let d = r[0] + 0.27 * r[3] + 0.09;
            let u = r[5];
            let a = 1. + 0.063 * u + 0.08 * r[2] + 0.000035 * u.powi(5) - 0.000009 * u.powi(6) + 0.000014 * u.powi(4) * r[2];
            a * (d + 0.19 + 0.002 * r[1] + 0.003 * r[4] * r[6]) / d + 0.001 * r[1]
        };
        let train = design(356, 7, 0, 1.3);
        let y: Vec<_> = train.row_iter().map(f).collect();
        let formula = predict(&train, &y).expect("missing promotion");
        let outer = design(167, 7, 1500, 2.1);
        let target: Vec<_> = outer.row_iter().map(f).collect();
        assert!(fvu(&Columns::new(&outer).eval(&formula), &target).unwrap() < 1e-13, "{formula}");
    }

    #[test]
    fn oblique_prediction_on_unseen_rows() {
        let law = |x: &[f64]| {
            let den = x[2] + 0.33 * x[4] - 0.27;
            let amp = 1. + 0.04 * x[5] + 0.05 * x[1].powi(2) + 0.006 * x[5] * x[1];
            amp * (den + 0.16 + 0.002 * x[0] + 0.003 * x[6] * x[3]) / den + 0.001 * x[6]
        };
        let x = design(360, 7, 0, 1.2);
        let y = x.row_iter().map(law).collect::<Vec<_>>();
        let expr = predict(&x, &y).unwrap();
        let outer = design(120, 7, 490, 1.6);
        let pred = Columns::new(&outer).eval(&expr);
        let target = outer.row_iter().map(law).collect::<Vec<_>>();
        assert!(fvu(&pred, &target).unwrap() < 1e-12);
    }
}
