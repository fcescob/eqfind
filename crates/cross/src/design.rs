use eqfind_core::Mat;
use eqfind_core::linalg::{all_finite, dot, svd};
use eqfind_design::{error, partitions};

use crate::Failure;
use crate::chart::{Mixed, ScatteredCross};
use crate::chebyshev::vander;
use crate::learn::learn;
use crate::support::{column_norms, consistent, greater, row_norms, unique_rows};

fn measure(model: &ScatteredCross, x: &Mat) -> Result<Mat, Failure> {
    let u = model.coordinates(x)?;
    for (j, curve) in model.axes.iter().enumerate() {
        if !u.col_iter(j).all(|t| curve.lo <= t && t <= curve.hi) {
            return Err(Failure::Value("unsupported marginal extrapolation"));
        }
    }
    let width = 1 + model.axes.iter().map(|c| c.q.len() - 1).sum::<usize>();
    let mut mixed = model.interaction.as_ref().map(|m| (m.first, m.second, Mixed::new(m.degree)));
    let mut out = Mat::zeros(x.rows(), width + mixed.as_ref().map_or(0, |m| m.2.len()));
    let mut series = vec![0.; model.axes.iter().map(|c| c.q.len()).max().unwrap_or(0)];
    for i in 0..x.rows() {
        let row = out.row_mut(i);
        row[0] = 1.;
        let mut at = 1;
        for (j, curve) in model.axes.iter().enumerate() {
            let series = &mut series[..curve.q.len()];
            vander(u[(i, j)], series);
            let bottom = dot(series, &curve.q);
            row[at..at + series.len() - 1].iter_mut().zip(&series[1..]).for_each(|(o, v)| *o = v / bottom);
            at += series.len() - 1;
        }
        if let Some((first, second, block)) = &mut mixed {
            block.row(u[(i, *first)], u[(i, *second)], &mut row[at..]);
        }
    }
    Ok(out)
}

fn dual_values(model: &ScatteredCross, support: &Mat, readings: &[f64], x: &Mat) -> Result<Vec<f64>, Failure> {
    let mut d = measure(model, support)?;
    let scale = column_norms(&d);
    if scale.contains(&0.) {
        return Err(Failure::Value("unexcited measurement basis"));
    }
    for i in 0..d.rows() {
        d.row_mut(i).iter_mut().zip(&scale).for_each(|(v, s)| *v /= s);
    }
    if !d.is_finite() {
        return Err(Failure::Value("array must not contain infs or NaNs"));
    }
    let f = svd(&d)?;
    let live = f.s.iter().take_while(|s| **s > f.s[0] * 1e-11).count();
    let u = Mat::from_fn(live, d.rows(), |i, r| f.u[(r, i)]);
    let v = f.vt.slice_rows(0, live);
    let mut rows = measure(model, x)?;
    for i in 0..rows.rows() {
        rows.row_mut(i).iter_mut().zip(&scale).for_each(|(v, s)| *v /= s);
    }
    let mut coords = rows.matmul(&v.t());
    let back = coords.matmul(&v);
    let defect = row_norms(&Mat::from_fn(rows.rows(), rows.cols(), |i, j| rows[(i, j)] - back[(i, j)]));
    if !defect.iter().zip(row_norms(&rows)).all(|(d, r)| *d <= 1e-9 * r) {
        return Err(Failure::Value("a requested row is outside the measured span"));
    }
    for i in 0..coords.rows() {
        coords.row_mut(i).iter_mut().zip(&f.s[..live]).for_each(|(c, s)| *c /= s);
    }
    let weights = coords.matmul(&u);
    let encoded = model.encode(readings)?;
    if encoded.len() != weights.cols() {
        return Err(Failure::Value("expected one reading per support row"));
    }
    model.decode(&weights.matvec(&encoded))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Folds {
    pub fit: Vec<usize>,
    pub veto: Vec<usize>,
}

fn folds(x: &Mat, y: &[f64]) -> Result<Option<Folds>, Failure> {
    if y.len() != x.rows() || !x.is_finite() || !all_finite(y) {
        return Err(Failure::Value("expected finite X[n,d], y[n]"));
    }
    let unique = unique_rows(x);
    if unique.first.len() < 100 || !consistent(&unique, y) {
        return Ok(None);
    }
    let mut first = unique.first;
    first.sort_unstable();
    let (fit, veto) = partitions(first.len());
    let pick = |part: Vec<usize>| part.into_iter().map(|i| first[i]).collect();
    Ok(Some(Folds { fit: pick(fit), veto: pick(veto) }))
}

#[derive(Clone, Debug)]
pub enum Recovery {
    Unsplit,
    NoChart(Folds),
    Rejected,
    Verified(Box<ScatteredCross>),
}

pub fn recover(x: &Mat, y: &[f64], tolerance: f64) -> Result<Recovery, Failure> {
    if !(0. < tolerance && tolerance < 1.) {
        return Err(Failure::Value("expected a real table and a small tolerance"));
    }
    let Some(folds) = folds(x, y)? else {
        return Ok(Recovery::Unsplit);
    };
    let support = x.select_rows(&folds.fit);
    let readings: Vec<f64> = folds.fit.iter().map(|&i| y[i]).collect();
    let Some(model) = learn(&support, &readings, tolerance)? else {
        return Ok(Recovery::NoChart(folds));
    };
    let z = x.select_rows(&folds.veto);
    let truth: Vec<f64> = folds.veto.iter().map(|&i| y[i]).collect();
    let audit = model.predict(&z).and_then(|direct| Ok((direct, dual_values(&model, &support, &readings, &z)?)));
    if let Ok((direct, dual)) = audit {
        let worst = greater(error(&direct, &truth), error(&dual, &truth));
        if worst <= tolerance {
            return Ok(Recovery::Verified(Box::new(model)));
        }
    }
    Ok(Recovery::Rejected)
}
