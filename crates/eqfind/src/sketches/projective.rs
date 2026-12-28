//! Learn two-dimensional coordinates from rank loss, not an expression
//! template. A scalar is represented as a line [numerator : denominator].
//! This puts large measurements and finite poles on the same footing and
//! lets a change of basis at any internal edge propagate to its parent.
//!
//! Two ways to infer the lines: a product of feature spaces when all
//! coordinates are known, or local continuity when one is unobserved.
//! Both only propose numerical expressions. All observations still vote.
mod field;
mod tree;

use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::median,
};

type Point = [f64; 2];
#[derive(Copy, Clone)]
struct Chart {
    center: f64,
    unit: f64,
}
impl Chart {
    fn new(v: &[f64]) -> Option<Self> {
        if v.iter().any(|a| !a.is_finite()) {
            return None;
        }
        let center = median(v);
        let unit = median(&v.iter().map(|t| (t - center).abs()).collect::<Vec<_>>());
        (unit.is_normal() && unit > center.abs() * 1e-14).then_some(Self { center, unit })
    }
    fn at(self, x: f64) -> f64 {
        (x - self.center) / self.unit
    }
    fn line(self, t: f64) -> Point {
        let v = self.at(t);
        let d = v.hypot(1.);
        [v / d, 1. / d]
    }
    fn expr(self, x: Expr) -> Expr {
        (x - Expr::float(self.center)) / Expr::float(self.unit)
    }
}
struct Readings<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: Chart,
    cols: std::cell::OnceCell<Columns>,
}
impl Readings<'_> {
    fn loss(&self, e: &Expr) -> Option<f64> {
        let fit = predict(e, self.cols.get_or_init(|| Columns::new(self.x)))?;
        let loss = fvu(&fit, self.y)?;
        (loss < 1e-19 && fit.iter().zip(self.y).all(|(&v, &target)| (v - target).abs() <= 1e-7 * (0.01 * self.scale.unit + target.abs()))).then_some(loss)
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || y.len() < 128 {
        return None;
    }
    let input = Readings { x, y, scale: Chart::new(y)?, cols: std::cell::OnceCell::new() };
    tree::propose(&input).or_else(|| field::propose(&input))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn inferred_subtrees_and_latent_response_transfer_beyond_the_calibration_domain() {
        let mut rng = Generator::new(17262716);
        let mut rows = rng.uniform_vec(-1.35, 1.35, 386 * 4);
        for i in 1..19 {
            rows.copy_within(0..4, i * 4)
        }
        let input = Mat::from_vec(386, 4, rows);
        let test = Mat::from_vec(121, 4, rng.uniform_vec(-2.0, 2.0, 121 * 4));
        for smooth in [false, true] {
            let measure = |r: &[f64]| {
                let [a, b, c, d] = [r[2], r[0], r[3], r[1]];
                if smooth {
                    let t = (0.57 * a + 0.19).atan().exp();
                    (t * (b + 0.9 * c + 1.) + d) / (0.79 + t * (1. + 0.45 * d) + 0.32 * b)
                } else {
                    let u = (a + b.sin() - 0.5 * a * b.sin()) / (0.7 + a + 0.18 * b.sin());
                    let v = (c * c + 0.32 * d) / (1. - 0.12 * c * c * d);
                    (u - 0.41 * v + 0.5) / (2.9 + u * v)
                }
            };
            let mut y = input.row_iter().map(measure).collect::<Vec<_>>();
            let law = propose(&input, &y).unwrap();
            let pred = predict(&law, &Columns::new(&test)).unwrap();
            let truth = test.row_iter().map(measure).collect::<Vec<_>>();
            assert!(fvu(&pred, &truth).unwrap() < 1e-10);
            *y.last_mut().unwrap() += 0.0123;
            assert!(propose(&input, &y).is_none());
        }
    }
}
