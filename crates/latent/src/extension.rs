use eqfind_core::constants::coefficient;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{argmax, max_abs, ptp, qr_pivot, qr_r, solve_triangular, std, svd, svdvals};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use crate::latent::{Axis, axes};
use crate::support::{Fallible, min, quantile, smallest_singular, smallest_singular_bound};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Transform {
    Sin,
    Cos,
    Exp,
    Atan,
    Sqrt,
    Log,
    Cbrt,
}

impl Transform {
    const ALL: [Transform; 7] = [Transform::Sin, Transform::Cos, Transform::Exp, Transform::Atan, Transform::Sqrt, Transform::Log, Transform::Cbrt];

    fn apply(self, x: f64) -> f64 {
        match self {
            Transform::Sin => x.sin(),
            Transform::Cos => x.cos(),
            Transform::Exp => x.exp(),
            Transform::Atan => x.atan(),
            Transform::Sqrt => x.sqrt(),
            Transform::Log => x.ln(),
            Transform::Cbrt => x.cbrt(),
        }
    }

    fn build(self, x: Expr) -> Expr {
        match self {
            Transform::Sin => x.sin(),
            Transform::Cos => x.cos(),
            Transform::Exp => x.exp(),
            Transform::Atan => x.atan(),
            Transform::Sqrt => x.sqrt(),
            Transform::Log => x.log(),
            Transform::Cbrt => x.sign() * x.abs().powr(1, 3),
        }
    }
}

struct Label {
    axis: Axis,
    transform: Transform,
    magnitude: bool,
    peak: f64,
}

fn generators(x: &Mat, cols: &Columns) -> Option<(Mat, Vec<Label>)> {
    let (n, d) = x.shape();
    let (mut rows, mut labels) = (Vec::new(), Vec::new());
    let indices: Vec<usize> = (0..d).collect();
    for axis in axes(&indices) {
        let v = axis.values(cols);
        if !v.iter().all(|t| t.is_finite()) || ptp(&v) == 0. {
            continue;
        }
        for transform in Transform::ALL {
            let magnitude = matches!(transform, Transform::Log | Transform::Sqrt) && min(&v) < 0.;
            let mut t: Vec<f64> = v.iter().map(|&u| transform.apply(if magnitude { u.abs() } else { u })).collect();
            let peak = max_abs(&t);
            if !peak.is_finite() || peak == 0. || ptp(&t) < 1e-10 * peak {
                continue;
            }
            if let (Transform::Sqrt, Axis::Pair(i, j, _)) = (transform, axis)
                && i == j
                && cols.col(i).iter().all(|u| u * x[(0, i)] >= 0.)
            {
                continue;
            }
            t.iter_mut().for_each(|u| *u /= peak);
            rows.extend(t);
            labels.push(Label { axis, transform, magnitude, peak });
        }
    }
    (!labels.is_empty()).then(|| (Mat::from_vec(labels.len(), n, rows), labels))
}

fn express(beta: &[f64], words: &[Vec<usize>], symbols: &[Expr], unit: f64) -> Expr {
    Expr::sum(beta.iter().zip(words).filter(|(c, _)| **c != 0.).map(|(&c, word)| {
        let v = c * unit;
        coefficient(v).unwrap_or_else(|| Expr::float(v)) * Expr::product(word.iter().map(|&j| symbols[j].clone()))
    }))
}

fn binomial(n: usize, k: usize) -> usize {
    (0..k).fold(1, |acc, i| acc * (n - i) / (i + 1))
}

fn search(x: &Mat, y: &[f64], bank: &Mat, labels: &[Label], sink: &mut dyn FnMut(Expr) -> bool) -> Fallible<bool> {
    let (n, d) = x.shape();
    let degree = if binomial(d + 3, 3) + binomial(d + 2, 2) + 2 * d + 16 < n { 3 } else { 2 };
    let words: Vec<Vec<usize>> = (0..=degree).flat_map(|k| combinations_with_replacement(d, k)).collect();
    let (m, p, l) = (words.len(), binomial(d + 2, 2), d + 1);
    if m + p + 2 * l + 8 >= n {
        return Ok(false);
    }
    let monomials = Mat::from_fn(n, m, |i, w| words[w].iter().map(|&j| x[(i, j)]).product());
    let magnitudes: Vec<f64> = y.iter().map(|v| v.abs()).collect();
    let mut unit = quantile(&magnitudes, 0.75);
    if unit == 0. {
        unit = max_abs(y);
    }
    let t: Vec<f64> = y.iter().map(|v| v / unit).collect();
    let weight: Vec<f64> = t.iter().map(|v| 1. / if v.is_nan() { *v } else { v.abs().max(1.) }).collect();
    let mut base = Mat::from_fn(n, m + p, |i, c| if c < m { weight[i] * monomials[(i, c)] } else { -(weight[i] * t[i]) * monomials[(i, c - m)] });
    let scale = base.col_norms();
    for i in 0..n {
        for (v, s) in base.row_mut(i).iter_mut().zip(&scale) {
            if *s > 0. {
                *v /= s;
            }
        }
    }
    if !base.is_finite() || scale.contains(&0.) {
        return Ok(false);
    }
    let (q, r, pivot) = qr_pivot(&base);
    if r[(m + p - 1, m + p - 1)].abs() < 1e-11 {
        return Ok(false);
    }
    let width = 2 * l;
    let linear = Mat::from_fn(n, width, |i, c| if c < l { base[(i, c)] } else { base[(i, m + c - l)] });
    let count = width + 7;
    let mut probes = Mat::from_vec(n, count, Generator::new(2891).standard_normal_vec(n * count));
    let back = q.matmul(&q.t_matmul(&probes));
    probes.as_mut_slice().iter_mut().zip(back.as_slice()).for_each(|(v, b)| *v -= b);
    let sketch = Mat::from_fn(n, count * width, |i, c| probes[(i, c / width)] * linear[(i, c % width)]);
    let symbols = Expr::inputs(d);
    let column_scale: Vec<f64> = scale.iter().chain(&scale[..l]).chain(&scale[m..m + l]).copied().collect();
    let singular = |row: &[f64]| -> Fallible<bool> {
        let mut c = Mat::from_vec(count, width, row.to_vec());
        let norms = c.col_norms();
        for a in 0..count {
            for (v, s) in c.row_mut(a).iter_mut().zip(&norms) {
                if *s > 0. {
                    *v /= s;
                }
            }
        }
        Ok(smallest_singular_bound(&qr_r(&c), width) <= 4e-8 && svdvals(&c)?[width - 1] < 1e-8)
    };
    let screen = |from: usize, to: usize| -> Fallible<Vec<bool>> {
        let starts: Vec<usize> = (from..to).step_by(32).collect();
        let parts: Vec<Vec<bool>> = starts
            .par_iter()
            .map(|&start| {
                let compressed = bank.slice_rows(start, (start + 32).min(to)).matmul(&sketch);
                compressed.row_iter().map(&singular).collect()
            })
            .collect::<Fallible<_>>()?;
        Ok(parts.into_iter().flatten().collect())
    };
    for start in (0..bank.rows()).step_by(192) {
        let end = (start + 192).min(bank.rows());
        let hits = screen(start, end)?;
        for index in (0..end - start).filter(|&index| hits[index]).take(12) {
            let field = bank.row(start + index);
            let extra = Mat::from_fn(n, width, |i, c| field[i] * linear[(i, c)]);
            let u = q.t_matmul(&extra);
            let along = q.matmul(&u);
            let projected = Mat::from_fn(n, width, |i, c| extra[(i, c)] - along[(i, c)]);
            let dec = svd(&qr_r(&projected))?;
            let rank = dec.s.len();
            for k in 1..=rank.min(2) {
                if dec.s[rank - k] > 1e-9 {
                    break;
                }
                let v = dec.vt.row(rank - k);
                let rhs: Vec<f64> = u.matvec(v).iter().map(|t| -t).collect();
                let solved = solve_triangular(&r, &rhs, false, false)?;
                let mut coef = vec![0.; m + p + width];
                for (at, value) in pivot.iter().zip(&solved) {
                    coef[*at] = *value;
                }
                coef[m + p..].copy_from_slice(v);
                let floor = 1e-7 * max_abs(&coef);
                let selected: Vec<usize> = (0..coef.len()).filter(|&c| coef[c].abs() > floor).collect();
                if selected.len() > 28 || !selected.iter().any(|&c| c >= m + p) {
                    continue;
                }
                let design = Mat::from_fn(n, selected.len(), |i, c| {
                    let at = selected[c];
                    if at < m + p { base[(i, at)] } else { extra[(i, at - m - p)] }
                });
                let (smallest, null) = smallest_singular(&design)?;
                if smallest > 2e-8 {
                    continue;
                }
                coef.fill(0.);
                for (c, &at) in selected.iter().enumerate() {
                    coef[at] = null[c];
                }
                coef.iter_mut().zip(&column_scale).for_each(|(c, s)| *c /= s);
                let (a, rest) = coef.split_at(m);
                let (c, rest) = rest.split_at(p);
                let (b, d0) = rest.split_at(l);
                let poly = |w: &[f64]| -> Vec<f64> { (0..n).map(|i| w.iter().zip(monomials.row(i)).map(|(wi, mi)| wi * mi).sum()).collect() };
                let (pa, pc, pb, pd) = (poly(a), poly(c), poly(b), poly(d0));
                let denominator: Vec<f64> = (0..n).map(|i| pc[i] + pd[i] * field[i]).collect();
                if denominator.contains(&0.) || (0..n).all(|i| pa[i] * pd[i] - pb[i] * pc[i] == 0.) {
                    continue;
                }
                let predicted: Vec<f64> = (0..n).map(|i| (pa[i] + pb[i] * field[i]) / denominator[i]).collect();
                if !predicted.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let miss: Vec<f64> = predicted.iter().zip(&t).map(|(u, v)| u - v).collect();
                if max_abs(&miss) > 2e-7 * std(&t) {
                    continue;
                }
                let label = &labels[start + index];
                let argument = label.axis.expr(&symbols);
                let z = label.transform.build(if label.magnitude { argument.abs() } else { argument });
                let bottom: Vec<f64> = c.iter().copied().chain(d0.iter().map(|v| v / label.peak)).collect();
                let scale0 = bottom[argmax(&bottom.iter().map(|v| v.abs()).collect::<Vec<_>>())];
                if scale0 == 0. {
                    continue;
                }
                let factors = [
                    express(a, &words, &symbols, unit / scale0),
                    express(b, &words, &symbols, unit / scale0 / label.peak),
                    express(c, &words, &symbols, 1. / scale0),
                    express(d0, &words, &symbols, 1. / scale0 / label.peak),
                ];
                let [a0, b0, c0, d1] = &factors;
                if (a0 * d1 - b0 * c0).expand().is_zero() {
                    continue;
                }
                let expression = (a0 + b0 * &z) / (c0 + d1 * &z);
                if !expression.is_constant() && !expression.has_special() && sink(expression) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    if y.len() < 48 || ptp(y) == 0. {
        return Vec::new();
    }
    let cols = Columns::new(x);
    let Some((bank, labels)) = generators(x, &cols) else { return Vec::new() };
    let tolerance = 1e-8 * std(y);
    let mut found = None;
    let _ = search(x, y, &bank, &labels, &mut |expression| {
        let pred = cols.eval(&expression);
        let hit = pred.iter().all(|v| v.is_finite()) && max_abs(&pred.iter().zip(y).map(|(p, v)| v - p).collect::<Vec<_>>()) < tolerance;
        if hit {
            found = Some(expression);
        }
        hit
    });
    found.into_iter().collect()
}
