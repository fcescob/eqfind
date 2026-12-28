use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, dot, lstsq_gelsy, max_abs, mean, median};
use eqfind_core::{Columns, Expr, Mat};

use super::{Fit, RCOND, fit_design, fit_power};

struct Axis {
    expr: Expr,
    unit: f64,
    powers: Vec<[f64; 6]>,
    score: f64,
}

impl Axis {
    fn new(expr: Expr, cols: &Columns, centered: &[f64]) -> Option<Self> {
        let values = cols.eval(&expr);
        let unit = max_abs(&values);
        if unit == 0. || !all_finite(&values) {
            return None;
        }
        let powers: Vec<_> = values
            .iter()
            .map(|x| {
                let a = x / unit;
                let b = a * a;
                [1., a, b, b * a, b * b, b * b * a]
            })
            .collect();
        let mut score = 0_f64;
        for k in 1..=3 {
            let center = powers.iter().map(|v| v[k]).sum::<f64>() / powers.len() as f64;
            let mut norm = 0.;
            let mut corr = 0.;
            for (v, y) in powers.iter().zip(centered) {
                let a = v[k] - center;
                norm += a * a;
                corr += a * y;
            }
            if norm > 0. {
                score = score.max(corr * corr / norm);
            }
        }
        Some(Self { expr, unit, powers, score })
    }
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    unit: f64,
    target: Vec<f64>,
    spread_ss: f64,
}

struct Pair<'a> {
    u: &'a Axis,
    v: &'a Axis,
}

impl Pair<'_> {
    fn term(&self, i: usize, r: usize, k: usize) -> f64 {
        const CHOOSE: [&[f64]; 6] = [&[], &[], &[1., 2., 1.], &[1., 3., 3., 1.], &[1., 4., 6., 4., 1.], &[1., 5., 10., 10., 5., 1.]];
        if k > r { 0. } else { CHOOSE[r][k] * self.u.powers[i][r - k] * self.v.powers[i][k] }
    }

    fn emit(&self, panel: &Panel<'_>, fit: &Fit, powers: &[usize], fixed: &[&Axis]) -> Option<Expr> {
        if fit.residual_ss > 1e-18 * panel.spread_ss {
            return None;
        }
        let cols = Columns::new(panel.x);
        let floor = median(&panel.y.iter().map(|x| x.abs()).collect::<Vec<_>>()).min(1.);
        for clean in [true, false] {
            let number = |x: f64| if clean { constant(x) } else { Expr::float(x) };
            let (base, unit) = if fit.parameter.is_infinite() {
                (self.v.expr.clone(), self.v.unit)
            } else if fit.parameter == 0. || clean && fit.parameter.abs() < 1e-13 {
                (self.u.expr.clone(), self.u.unit)
            } else {
                let t = fit.parameter * self.u.unit / self.v.unit;
                if !t.is_finite() {
                    return None;
                }
                (&self.u.expr + number(t) * &self.v.expr, self.u.unit)
            };
            let mut terms = Vec::new();
            for (&r, &c) in powers.iter().zip(&fit.coefficients) {
                if c == 0. || clean && c.abs() < 1e-13 {
                    continue;
                }
                let gain = c * panel.unit / unit.powi(r as i32);
                if !gain.is_finite() {
                    return None;
                }
                terms.push(number(gain) * base.powi(r as i64));
            }
            if terms.is_empty() {
                continue;
            }
            for (axis, &c) in fixed.iter().zip(&fit.coefficients[powers.len()..]) {
                if c != 0. && (!clean || c.abs() >= 1e-13) {
                    let gain = c * panel.unit / axis.unit;
                    if !gain.is_finite() {
                        return None;
                    }
                    terms.push(number(gain) * &axis.expr);
                }
            }
            let expr = Expr::sum(terms);
            if let Some(pred) = predict(&expr, &cols)
                && fvu(&pred, panel.y).is_some_and(|loss| loss <= 1e-22)
                && pred.iter().zip(panel.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor)
            {
                return Some(expr);
            }
        }
        None
    }

    fn eliminate(&self, panel: &Panel<'_>, powers: &[usize], fixed: &[&Axis]) -> Option<Expr> {
        let n = panel.target.len();
        for &r in powers {
            let terms = Mat::from_fn(n, r + 1, |i, j| self.term(i, r, j));
            for count in [1, fixed.len()].into_iter().take(if fixed.len() == 1 { 1 } else { 2 }) {
                let nuisance = Mat::from_fn(n, count, |i, j| fixed[j].powers[i][1]);
                if let Some(fit) = fit_power(&terms, &nuisance, &panel.target)
                    && let Some(expr) = self.emit(panel, &fit, &[r], &fixed[..count])
                {
                    return Some(expr);
                }
            }
        }
        if powers == [2, 3] {
            for count in [1, fixed.len().min(4)].into_iter().take(if fixed.len() == 1 { 1 } else { 2 }) {
                let terms: Vec<_> = (0..=3)
                    .map(|k| {
                        Mat::from_fn(n, 2 + count, |i, j| {
                            if j < 2 {
                                self.term(i, powers[j], k)
                            } else if k == 0 {
                                fixed[j - 2].powers[i][1]
                            } else {
                                0.
                            }
                        })
                    })
                    .collect();
                if let Some(fit) = fit_design(&terms, &panel.target)
                    && let Some(expr) = self.emit(panel, &fit, powers, &fixed[..count])
                {
                    return Some(expr);
                }
            }
        }
        None
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=8).contains(&x.cols()) || x.rows() < 16 || x.rows() != y.len() || !all_finite(y) || !x.is_finite() {
        return None;
    }
    let n = x.rows().min(32);
    let row = |i: usize| i * (x.rows() - 1) / (n - 1);
    let unit = (0..n).map(|i| y[row(i)].abs()).fold(0., f64::max);
    if unit == 0. {
        return None;
    }
    let target: Vec<_> = (0..n).map(|i| y[row(i)] / unit).collect();
    let center = mean(&target);
    let centered: Vec<_> = target.iter().map(|v| v - center).collect();
    let spread_ss = dot(&centered, &centered);
    if spread_ss == 0. {
        return None;
    }
    let panel = Panel { x, y, unit, target, spread_ss };
    let cols = Columns::new(&Mat::from_fn(n, x.cols(), |i, j| x[(row(i), j)]));
    let axis = |e| Axis::new(e, &cols, &centered);
    let mut axes = vec![axis(Expr::one())?];
    axes.extend(Expr::inputs(x.cols()).into_iter().filter_map(axis));
    let raw = axes.len();
    let mut transforms = Vec::new();
    for a in &axes[1..] {
        let u = &a.expr;
        transforms.extend([u.powi(2), u.sin(), u.cos(), u.abs().log(), u.exp(), u.powi(-1), u.abs().sqrt()].into_iter().filter_map(axis));
    }
    transforms.sort_by(|a, b| b.score.total_cmp(&a.score));
    axes.extend(transforms.into_iter().take(14));
    let mut trends: Vec<_> = axes[1..raw].iter().collect();
    trends.sort_by(|a, b| b.score.total_cmp(&a.score));
    trends.truncate(n - 10);
    trends.insert(0, &axes[0]);
    let mut budget = 12;
    for powers in [&[2, 3][..], &[4], &[5]] {
        let width = powers.iter().map(|r| r + 1).sum::<usize>();
        let mut lift = Mat::from_fn(n, width + trends.len(), |i, j| if j < width { 0. } else { trends[j - width].powers[i][1] });
        for i in 1..axes.len() {
            for j in 0..i {
                let pair = Pair { u: &axes[i], v: &axes[j] };
                let mut col = 0;
                for &r in powers {
                    for k in 0..=r {
                        for row in 0..n {
                            lift[(row, col)] = pair.term(row, r, k);
                        }
                        col += 1;
                    }
                }
                let Ok(relaxed) = lstsq_gelsy(&lift, &panel.target, Some(RCOND)) else { continue };
                let loss: f64 = lift.row_iter().zip(&panel.target).map(|(row, y)| (dot(row, &relaxed.x) - y).powi(2)).sum();
                if !loss.is_finite() || loss > 1e-12 * spread_ss {
                    continue;
                }
                let mut order: Vec<_> = (1..trends.len()).collect();
                order.sort_by(|a, b| relaxed.x[width + b].abs().total_cmp(&relaxed.x[width + a].abs()));
                let fixed: Vec<_> = std::iter::once(trends[0]).chain(order.iter().map(|&k| trends[k])).collect();
                if let Some(expr) = pair.eliminate(&panel, powers, &fixed) {
                    return Some(expr);
                }
                budget -= 1;
                if budget == 0 {
                    return None;
                }
            }
        }
    }
    None
}
