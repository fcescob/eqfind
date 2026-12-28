use eqfind_core::Mat;
use eqfind_core::linalg::{dot, eigh, lstsq, null_space};

pub fn power_gram(z: &Mat, degree: i32) -> Option<Mat> {
    if degree <= 0 || !z.is_finite() {
        return None;
    }
    let mut gram = Mat::zeros(z.rows(), z.rows());
    for i in 0..z.rows() {
        for j in 0..=i {
            let v = dot(z.row(i), z.row(j)).powi(degree);
            if !v.is_finite() {
                return None;
            }
            gram[(i, j)] = v;
            gram[(j, i)] = v;
        }
    }
    Some(gram)
}

pub fn project(a: &Mat, residues: &Mat) -> Option<Mat> {
    if a.rows() != a.cols() || a.cols() != residues.cols() || !a.is_finite() || !residues.is_finite() {
        return None;
    }
    if residues.rows() == 0 {
        return Some(a.clone());
    }
    let u = null_space(residues, None).ok()?;
    if u.cols() == 0 {
        return Some(Mat::zeros(a.rows(), a.cols()));
    }
    let p = u.matmul(&u.t());
    let projected = p.matmul(a).matmul(&p);
    projected.is_finite().then_some(projected)
}

pub fn quadratic(z: &Mat, nuisance: &Mat) -> Option<Mat> {
    if z.rows() != nuisance.rows() || z.cols() == 0 || !z.is_finite() || !nuisance.is_finite() {
        return None;
    }
    let d = z.cols();
    let width = d.checked_mul(d.checked_add(1)?)? / 2;
    let mut design = Mat::zeros(z.rows(), width.checked_add(nuisance.cols())?);
    for i in 0..z.rows() {
        let mut col = 0;
        for j in 0..d {
            for k in j..d {
                let a = z[(i, j)] * z[(i, k)];
                design[(i, col)] = if k == j { a } else { 2. * a };
                col += 1;
            }
        }
        design.row_mut(i)[width..].copy_from_slice(nuisance.row(i));
    }
    design.is_finite().then_some(design)
}

#[derive(Clone, Debug)]
pub struct Square {
    pub axis: Vec<f64>,
    pub scale: f64,
    pub linear: Vec<f64>,
}

pub fn confirm_axis(z: &Mat, nuisance: &Mat, y: &[f64], pivot: usize, max_denominator: usize, alpha: f64) -> Option<Vec<eqfind_core::Rat>> {
    let d = z.cols();
    if d < 2 || pivot >= d || !(0. < alpha && alpha < 1.) || d.checked_mul(d + 1)? / 2 + nuisance.cols() >= y.len() {
        return None;
    }
    let fit = crate::constraints::FixedDesign::new(&quadratic(z, nuisance)?, y)?;
    let critical = crate::robust::student_critical(fit.residual_df(), alpha / (d - 1) as f64)?;
    let diagonal = entry(d, pivot, pivot);
    (0..d)
        .map(
            |j| {
                if j == pivot { Some(eqfind_core::Rat::ONE) } else { fit.fieller(entry(d, j, pivot), diagonal, 1., critical)?.unique_rational(max_denominator) }
            },
        )
        .collect()
}

pub fn fit_square(z: &Mat, nuisance: &Mat, y: &[f64]) -> Option<Square> {
    let d = z.cols();
    if z.rows() != y.len() || d == 0 || d.checked_mul(d + 1)? / 2 + nuisance.cols() > y.len() {
        return None;
    }
    let design = quadratic(z, nuisance)?;
    let fit = lstsq(&design, y, Some(1e-11)).ok()?;
    if fit.rank != design.cols() {
        return None;
    }
    let a = Mat::from_fn(d, d, |i, j| fit.x[entry(d, i, j)]);
    let (e, v) = eigh(&a).ok()?;
    let top = if e[0].abs() > e[d - 1].abs() { 0 } else { d - 1 };
    let pivot = (0..d).max_by(|&i, &j| v[(i, top)].abs().total_cmp(&v[(j, top)].abs()))?;
    let axis = (0..d).map(|i| v[(i, top)] / v[(pivot, top)]).collect::<Vec<_>>();
    refit(z, nuisance, y, axis)
}

fn entry(d: usize, i: usize, j: usize) -> usize {
    let (i, j) = (i.min(j), i.max(j));
    i * (2 * d + 1 - i) / 2 + j - i
}

fn refit(z: &Mat, nuisance: &Mat, y: &[f64], axis: Vec<f64>) -> Option<Square> {
    let design = Mat::from_fn(z.rows(), nuisance.cols() + 1, |i, j| if j == 0 { dot(&axis, z.row(i)).powi(2) } else { nuisance[(i, j - 1)] });
    let fit = lstsq(&design, y, Some(1e-11)).ok()?;
    if fit.rank != design.cols() || fit.x[0] == 0. || !fit.x.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(Square { axis, scale: fit.x[0], linear: fit.x[1..].to_vec() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_keeps_joint_cancellations() {
        let a = Mat::from_vec(2, 2, vec![4., 0., 0., 0.]);
        let residues = Mat::from_vec(2, 2, vec![1., 1., -2., -2.]);
        let safe = project(&a, &residues).unwrap();
        assert!(safe.as_slice().iter().zip([1., -1., -1., 1.]).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(residues.matmul(&safe).as_slice().iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn signed_square_with_nuisance_is_recovered_off_grid() {
        let z = Mat::from_fn(30, 2, |i, j| if j == 0 { (i % 5) as f64 / 4. } else { (i / 5) as f64 / 5. });
        let h = Mat::from_fn(30, 2, |i, j| if j == 0 { z[(i, 1)] } else { 1. });
        let law = |a: f64, b: f64| 2. + b - 4. * (a - 0.25 * b).powi(2);
        let y = (0..30).map(|i| law(z[(i, 0)], z[(i, 1)])).collect::<Vec<_>>();
        let sq = fit_square(&z, &h, &y).unwrap();
        let pred = sq.scale * dot(&sq.axis, &[2., -3.]).powi(2) + dot(&sq.linear, &[-3., 1.]);
        assert!((pred - law(2., -3.)).abs() < 1e-10);
        let gram = power_gram(&z, 2).unwrap();
        let (a, b) = (z.row(13), z.row(21));
        assert!((gram[(13, 21)] - (a[0] * b[0]).powi(2) - (a[1] * b[1]).powi(2) - 2. * a[0] * a[1] * b[0] * b[1]).abs() < 1e-13);
    }
}

#[cfg(test)]
#[test]
fn independent_square_confirmation_does_not_double_the_ratio() {
    let z = Mat::from_fn(64, 2, |i, j| if j == 0 { (i % 8) as f64 / 4. } else { (i / 8) as f64 / 5. });
    let y = z.row_iter().map(|r| 2. * (r[0] - 0.5 * r[1]).powi(2) + 3.).collect::<Vec<_>>();
    let nuisance = Mat::filled(64, 1, 1.);
    let axis = confirm_axis(&z, &nuisance, &y, 0, 4, 0.05).unwrap();
    assert_eq!(axis[1].to_f64(), -0.5);
    let design = quadratic(&z, &nuisance).unwrap();
    let fit = crate::constraints::FixedDesign::new(&design, &y).unwrap();
    let (a, b) = fit.prediction_range(&[1., 0., 0., 1.], 1.).unwrap();
    let (far_lo, far_hi) = fit.prediction_range(&[100., 0., 0., 1.], 1.).unwrap();
    assert!(a < 5. && 5. < b && far_lo < 203. && 203. < far_hi && far_hi - far_lo > b - a);
    assert!(fit.mean_band(&[1., 0., 0., 1.], 0.05).is_some_and(|(lo, hi)| hi - lo < 1e-10));
}
