use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{dot, lstsq, max_abs, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};
use eqfind_recursive::factor::product_fit;

use crate::descent::screen::log_sum;
use crate::imitation::matched;

const WIDTH: usize = 4;
const DEPTH: usize = 5;

#[derive(Clone, Copy)]
enum Atom {
    One,
    Power(usize, i64, i128),
    Log(usize, i64),
    Osc(usize, i64),
    Product(usize, usize, i64, i64),
    OverRoot(usize, usize),
    Tilt(usize, usize, i64),
    Gate(usize, usize, usize),
    Fractional(usize, usize, usize),
}

impl Atom {
    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::One => Expr::one(),
            Self::Power(i, power, root) => x(i).powr(i128::from(power), root),
            Self::Log(i, power) => x(i).abs().log().powi(power),
            Self::Osc(i, 1) => x(i).sin(),
            Self::Osc(i, _) => x(i).powi(2).sin() / x(i),
            Self::Product(i, j, a, b) => x(i).powi(a) * x(j).powi(b),
            Self::OverRoot(i, j) => x(i) / x(j).sqrt(),
            Self::Tilt(i, j, rate) => x(i) * (Expr::int(rate.into()) * x(j)).exp(),
            Self::Gate(i, j, k) => x(i) * (x(j) / x(k)).sin(),
            Self::Fractional(i, j, k) => x(i).powr(3, 2) * x(j) * x(k),
        }
    }
}

struct Bank {
    names: Vec<Atom>,
    values: Vec<Vec<f64>>,
}

impl Bank {
    fn new() -> Self {
        Self { names: Vec::new(), values: Vec::new() }
    }

    fn add(&mut self, atom: Atom, values: impl Iterator<Item = f64>) {
        let v: Vec<_> = values.collect();
        if v.iter().all(|t| t.is_finite()) && max_abs(&v) > 0. {
            self.names.push(atom);
            self.values.push(v);
        }
    }

    fn trends(x: &Mat) -> Self {
        let mut bank = Self::new();
        bank.add(Atom::One, std::iter::repeat_n(1., x.rows()));
        for i in 0..x.cols() {
            let axis = || x.col_iter(i);
            bank.add(Atom::Power(i, 1, 1), axis());
            bank.add(Atom::Power(i, 2, 1), axis().map(|t| t * t));
            bank.add(Atom::Power(i, 1, 2), axis().map(f64::sqrt));
            bank.add(Atom::Power(i, 1, 4), axis().map(|t| t.sqrt().sqrt()));
            bank.add(Atom::Log(i, 1), axis().map(|t| t.abs().ln()));
            bank.add(Atom::Log(i, 2), axis().map(|t| t.abs().ln().powi(2)));
            bank.add(Atom::Osc(i, 1), axis().map(f64::sin));
            bank.add(Atom::Osc(i, 2), axis().map(|t| (t * t).sin() / t));
            for j in i + 1..x.cols() {
                bank.add(Atom::Product(i, j, 1, 1), axis().zip(x.col_iter(j)).map(|(a, b)| a * b));
            }
        }
        bank
    }

    fn denominators(x: &Mat) -> Self {
        let mut bank = Self::trends(x);
        let cols = x.columns();
        for (i, a) in cols.iter().enumerate() {
            for (j, b) in cols.iter().enumerate() {
                if i == j {
                    continue;
                }
                bank.add(Atom::OverRoot(i, j), a.iter().zip(b).map(|(u, v)| u / v.sqrt()));
                for (p, q) in [(1, 2), (1, 3), (2, 3), (1, 4), (2, 4)] {
                    bank.add(Atom::Product(i, j, p, q), a.iter().zip(b).map(|(u, v)| u.powi(p as i32) * v.powi(q as i32)));
                }
                for rate in [-4, -3, -2, -1, 1, 2, 3, 4] {
                    bank.add(Atom::Tilt(i, j, rate), a.iter().zip(b).map(|(u, v)| u * (rate as f64 * v).exp()));
                }
                let angle: Vec<_> = a.iter().zip(b).map(|(u, v)| (u / v).sin()).collect();
                for (k, c) in cols.iter().enumerate() {
                    if i == k || j == k {
                        continue;
                    }
                    bank.add(Atom::Gate(k, i, j), c.iter().zip(&angle).map(|(v, s)| v * s));
                    if j < k && a.iter().all(|u| *u >= 0.) {
                        bank.add(Atom::Fractional(i, j, k), a.iter().zip(b).zip(c).map(|((u, v), w)| u.sqrt() * u * v * w));
                    }
                }
            }
        }
        bank
    }
}

struct Trend {
    ids: Vec<(usize, i64)>,
    values: Vec<f64>,
    loss: f64,
}

impl Trend {
    fn expr(&self, bank: &Bank) -> Expr {
        Expr::sum(self.ids.iter().map(|&(i, sign)| Expr::int(sign.into()) * bank.names[i].expr()))
    }
}

fn trends(bank: &Bank, y: &[f64], folded: bool) -> Vec<Trend> {
    let n = y.len().min(64);
    let floor = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()) * 1e-12 + 1e-90;
    let miss = |t: f64, value: f64| floor + (t - if folded { value.abs() } else { value }).abs();
    let start = log_sum(n, |i| miss(y[i], 0.));
    let mut beam = vec![Trend { ids: Vec::new(), values: vec![0.; y.len()], loss: start }];
    let mut finals = Vec::new();
    for depth in 0..DEPTH {
        let mut next = Vec::<Trend>::new();
        if depth == 1 {
            for (i, a) in bank.values.iter().enumerate() {
                for (j, b) in bank.values[..i].iter().enumerate() {
                    for sign in [1i64, -1] {
                        let term = |k: usize| a[k] + sign as f64 * b[k];
                        let close = (0..16).filter(|&k| (y[k].abs() - term(k).abs()).abs() <= 0.2 * y[k].abs()).count();
                        if close < 8 {
                            continue;
                        }
                        for orientation in [1i64, -1] {
                            if folded && orientation < 0 {
                                break;
                            }
                            let at = |k| term(k) * orientation as f64;
                            let loss = log_sum(n, |k| miss(y[k], at(k)));
                            let pos = next.partition_point(|t| t.loss < loss);
                            if pos < WIDTH && loss < start {
                                let ids = vec![(j, sign * orientation), (i, orientation)];
                                next.insert(pos, Trend { ids, values: (0..y.len()).map(at).collect(), loss });
                                next.truncate(WIDTH);
                            }
                        }
                    }
                }
            }
        }
        for parent in beam {
            for (id, v) in bank.values.iter().enumerate() {
                if parent.ids.iter().any(|&(i, _)| i == id) {
                    continue;
                }
                for sign in [1i64, -1] {
                    if folded && parent.ids.is_empty() && sign < 0 {
                        continue;
                    }
                    let loss = log_sum(n, |i| miss(y[i], parent.values[i] + sign as f64 * v[i]));
                    if loss >= parent.loss || (next.len() == WIDTH && loss >= next[WIDTH - 1].loss) {
                        continue;
                    }
                    let mut ids = parent.ids.clone();
                    ids.push((id, sign));
                    ids.sort_unstable();
                    if next.iter().any(|t| t.ids == ids) {
                        continue;
                    }
                    let values = parent.values.iter().zip(v).map(|(a, b)| a + sign as f64 * b).collect();
                    let pos = next.partition_point(|t| t.loss < loss);
                    next.insert(pos, Trend { ids, values, loss });
                    next.truncate(WIDTH);
                }
            }
            if parent.loss < start - 1.8 * n as f64 {
                finals.push(parent);
            }
        }
        if depth > 0 && next.is_empty() {
            return finals;
        }
        beam = next;
    }
    finals.extend(beam.into_iter().filter(|t| t.loss < start - 1.8 * n as f64));
    finals
}

fn contrast(x: &Mat, rem: &[f64]) -> Option<Expr> {
    if x.as_slice().contains(&0.) {
        return None;
    }
    let mut answer = None;
    let mut accept = |expr: Expr| {
        answer = Some(expr);
        true
    };
    if product_fit(x, rem, &[], &mut accept) {
        return answer;
    }
    for i in 0..x.cols() {
        let t = Expr::sym(i);
        for h in [&t + 1, &t - 1, &t - &t.sin(), &t + &t.sin(), &t - &t.cos(), &t + &t.cos()] {
            let log: Vec<_> = x.row_iter().map(|row| h.eval_at(row).abs().ln()).collect();
            if log.iter().all(|v| v.is_finite()) && product_fit(x, rem, &[(&log, h)], &mut accept) {
                return answer;
            }
        }
    }
    None
}

fn reciprocal(bank: &Bank, values: &Mat, numerator: &Expr, target: &[f64], check: &mut impl FnMut(Expr) -> bool) -> bool {
    let size = median(&target.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !size.is_finite() || size == 0. {
        return false;
    }
    let weights: Vec<_> = target.iter().map(|v| 1. / v.abs().max(8. * size)).collect();
    let response: Vec<_> = target.iter().zip(&weights).map(|(t, w)| t * w).collect();
    let energy = norm(&response);
    let lengths: Vec<_> = bank.values.iter().map(|v| v.iter().zip(&weights).map(|(a, w)| (a * w).powi(2)).sum::<f64>().sqrt()).collect();
    let mut remaining: Vec<_> = lengths.iter().map(|s| s * s).collect();
    let mut residual = response.clone();
    let mut ids = Vec::new();
    let mut basis = Vec::<Vec<f64>>::new();
    let mut scratch = vec![0.; target.len()];
    let mut best = 0;
    for _ in 0..7 {
        let mut next: Vec<_> = bank.values[best].iter().zip(&weights).map(|(t, w)| t * w).collect();
        for q in &basis {
            let a = dot(q, &next);
            for (v, u) in next.iter_mut().zip(q) {
                *v -= a * u;
            }
        }
        let scale = norm(&next);
        if !scale.is_finite() || scale <= 1e-10 * lengths[best] {
            break;
        }
        for v in &mut next {
            *v /= scale;
        }
        let a = dot(&next, &residual);
        for (r, q) in residual.iter_mut().zip(&next) {
            *r -= a * q;
        }
        ids.push(best);
        if norm(&residual) <= 1e-5 * energy {
            let design = Mat::from_fn(target.len(), ids.len(), |i, j| bank.values[ids[j]][i] * weights[i] / lengths[ids[j]]);
            let Ok(ls) = lstsq(&design, &response, Some(1e-12)) else { break };
            let beta: Vec<_> = ids.iter().zip(&ls.x).map(|(&i, v)| v / lengths[i]).collect();
            let floor = 1e-10 * max_abs(&beta);
            for &pivot in &beta {
                if pivot.abs() <= floor {
                    continue;
                }
                let snap = |value: f64| limit_denominator(value, 256).map(|q| Expr::num(Num::Rat(q)));
                let Some(gain) = snap(1. / pivot) else { continue };
                let Some(parts) = ids.iter().zip(&beta).map(|(&j, c)| Some(snap(c / pivot)? * bank.names[j].expr())).collect::<Option<Vec<_>>>() else {
                    continue;
                };
                let den = Expr::sum(parts);
                if !den.is_zero() && check(gain * numerator / &den) {
                    return true;
                }
            }
        }
        if ids.len() == 7 {
            break;
        }
        for (s, (v, w)) in scratch.iter_mut().zip(next.iter().zip(&weights)) {
            *s = v * w;
        }
        for (l, along) in remaining.iter_mut().zip(values.matvec(&scratch)) {
            *l -= along * along;
        }
        basis.push(next);
        for ((r, w), a) in scratch.iter_mut().zip(&weights).zip(&residual) {
            *r = w * a;
        }
        let mut gain = 0.;
        for (j, (along, scale)) in values.matvec(&scratch).into_iter().zip(&remaining).enumerate() {
            if *scale <= 1e-12 * lengths[j].powi(2) {
                continue;
            }
            let score = along.abs() / scale.sqrt();
            if score > gain && !ids.contains(&j) {
                gain = score;
                best = j;
            }
        }
        if gain < 0.19 * norm(&residual) || !gain.is_finite() || gain == 0. {
            break;
        }
    }
    false
}

fn complete(x: &Mat, y: &[f64], base: &Trend, folded: bool, bank: &Bank, cols: &Columns) -> Option<Expr> {
    let mut rows = Vec::new();
    let mut rem = Vec::new();
    for (i, (&a, &b)) in y.iter().zip(&base.values).enumerate() {
        let delta = if folded { a.copysign(b) - b } else { a - b };
        if delta.abs() <= 1e-7 * b.abs() || (folded && delta.abs() > 0.5 * b.abs()) {
            continue;
        }
        rows.push(i);
        rem.push(delta);
    }
    if rows.len() < 32 {
        return None;
    }
    let panel = x.select_rows(&rows);
    let trend = base.expr(bank);
    let mut check = |correction: Expr| {
        let signal = &trend + correction;
        let expr = if folded { signal.powi(2) } else { signal };
        let values = cols.eval(&expr);
        let error = values.iter().zip(y).all(|(p, t)| {
            let t = if folded { t * t } else { *t };
            (p - t).abs() <= 1e-9 * (1. + t.abs())
        });
        error.then_some(expr)
    };
    if let Some(law) = contrast(&panel, &rem).and_then(&mut check) {
        return Some(law);
    }
    let den = Bank::denominators(&panel);
    let values = Mat::from_rows(&den.values);
    for num in std::iter::once(Expr::one()).chain(Expr::inputs(x.cols())) {
        let z: Vec<_> = panel.row_iter().zip(&rem).map(|(r, t)| num.eval_at(r) / t).collect();
        if !z.iter().all(|v| v.is_finite()) {
            continue;
        }
        let mut found = None;
        if reciprocal(&den, &values, &num, &z, &mut |e| {
            found = check(e);
            found.is_some()
        }) {
            return found;
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() < 2 || x.rows() < 80 || !(1e-16..1e24).contains(&max_abs(y)) {
        return None;
    }
    let bank = Bank::trends(x);
    let cols = Columns::new(x);
    for folded in [false, true] {
        let roots;
        let obs = if folded {
            if y.iter().any(|t| *t < 0.) {
                continue;
            }
            roots = y.iter().map(|t| t.sqrt()).collect::<Vec<_>>();
            roots.as_slice()
        } else {
            y
        };
        let mut shortlist = trends(&bank, obs, folded);
        shortlist.sort_by(|a, b| a.loss.total_cmp(&b.loss));
        for candidate in shortlist.iter().take(2) {
            if let Some(expr) = complete(x, obs, candidate, folded, &bank, &cols)
                && matched(&expr, "remainder", x, y).is_some()
            {
                return Some(expr);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::fvu;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(0.7, 5., 640))
    }

    #[test]
    fn a_small_correction_survives_reciprocal_scaling_and_folding() {
        let x = draw(173);
        let train = Columns::new(&x);
        let test = Columns::new(&draw(946));
        for law in ["x2*x4-x0+0.37/(x1**2+x3+1)", "x1-x0+(x2-sin(x2))**2/(x3**4*x4**2)", "(x1-x0+0.17*x2/(x4**2+x3))**2"] {
            let truth = parse(law).unwrap();
            let y = train.eval(&truth);
            let got = propose(&x, &y).unwrap_or_else(|| panic!("no law: {law}"));
            assert!(fvu(&test.eval(&got), &test.eval(&truth)).unwrap() < 1e-16, "{got}");
        }
    }

    #[test]
    fn trend_alone_is_not_a_recovery() {
        let x = draw(928);
        let mut y = Columns::new(&x).eval(&parse("x0*x2+0.5/(x1+x3)").unwrap());
        y[116] += 0.05;
        assert!(propose(&x, &y).is_none());
    }
}
