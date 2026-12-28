use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, max_abs, mean, median, norm};
use eqfind_core::{Expr, Mat, Num};

const MAX: usize = 128;
const KEEP: usize = 12;
struct Atom {
    expr: Expr,
    data: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Fit {
    support: [usize; 3],
    ratio: f64,
    width: f64,
    bias: f64,
    slope: f64,
    step: f64,
    loss: f64,
    score: f64,
}

struct Search {
    atoms: Vec<Atom>,
    target: Vec<f64>,
    spread: f64,
    center: f64,
}

impl Search {
    fn fit(&self, support: [usize; 3], t: f64, budget: f64) -> Option<Fit> {
        let n = self.target.len();
        let [m, u, v] = support.map(|i| self.atoms[i].data.as_slice());
        let mut col = [0.; MAX];
        let z = &mut col[..n];
        let mut width = f64::INFINITY;
        let (mut sum, mut energy, mut xy) = (0., 0., 0.);
        for i in 0..n {
            let d = u[i] + t * v[i];
            width = width.min(d.abs());
            z[i] = m[i] / d;
            sum += z[i];
            energy += z[i] * z[i];
            xy += z[i] * self.target[i];
        }
        let mean = sum / n as f64;
        let ss = energy - mean * sum;
        if !(ss > 1e-10 * energy && xy * xy >= (1. - budget) * ss) {
            return None;
        }
        let slope = xy / ss;
        let bias = -mean * slope;
        let (mut d0, mut d1, mut d2, mut grad, mut loss, mut press, mut size) = (0., 0., 0., 0., 0., 0., 0.);
        for i in 0..n {
            let r = self.target[i] - (bias + slope * z[i]);
            let h = (z[i] - mean).powi(2) / ss + 1. / n as f64;
            if !(h < 1. - 1e-12) {
                return None;
            }
            let d = -slope * z[i] * v[i] / (u[i] + t * v[i]);
            d0 += d;
            d1 += d * (z[i] - mean);
            d2 += d * d;
            grad += d * r;
            loss += r * r;
            press += r * r / (1. - h);
            size -= (1. - h).ln();
        }
        let curvature = d2 - d0 * d0 / n as f64 - d1 * d1 / ss;
        let step = if curvature > 1e-12 * d2 { grad / curvature } else { 0. };
        let score = press * (size / n as f64).exp();
        if !all_finite(&[slope, bias, step, score, width]) || !(1e-70..1e70).contains(&width) {
            return None;
        }
        Some(Fit { support, ratio: t, width, bias, slope, step, loss, score })
    }

    fn refine(&self, mut trial: Fit) -> Fit {
        for _ in 0..8 {
            let mut step = trial.step;
            let mut moved = false;
            for _ in 0..4 {
                let t = trial.ratio + step;
                if t == trial.ratio {
                    break;
                }
                if let Some(next) = self.fit(trial.support, t, 0.05)
                    && next.loss < trial.loss
                {
                    trial = next;
                    moved = true;
                    break;
                }
                step *= 0.5;
            }
            if !moved {
                break;
            }
        }
        trial
    }

    fn search(&self, top: &[usize], limit: f64, discrete: bool, rival: bool) -> Option<(Expr, Option<Expr>)> {
        let mut best: Vec<Fit> = Vec::with_capacity(KEEP);
        let baseline = median(&self.target);
        let i = top[0];
        let mut budget = limit;
        for (m, num) in self.atoms.iter().enumerate() {
            if num.data[i] == 0. {
                continue;
            }
            let r = (self.target[i] - baseline) / num.data[i];
            for &j in &top[1..] {
                if num.data[j] == 0. {
                    continue;
                }
                let s = (self.target[j] - baseline) / num.data[j];
                for (u, p) in self.atoms.iter().enumerate() {
                    let a = p.data[j] * s - p.data[i] * r;
                    for (v, q) in self.atoms[..u].iter().enumerate() {
                        let t = a / (q.data[i] * r - q.data[j] * s);
                        if !(1e-16..1e16).contains(&t.abs()) {
                            continue;
                        }
                        let Some(fit) = self.fit([m, u, v], t, budget) else { continue };
                        if fit.score >= budget {
                            continue;
                        }
                        if best.len() == KEEP {
                            best.pop();
                        }
                        let pos = best.partition_point(|prev| prev.score <= fit.score);
                        best.insert(pos, fit);
                        if best.len() == KEEP {
                            budget = best[KEEP - 1].score;
                        }
                    }
                }
            }
        }
        let mut winner = None;
        let mut cost = f64::INFINITY;
        let n = self.target.len() as f64;
        for trial in best {
            let refined = self.refine(trial);
            for candidate in [trial, refined] {
                let literal = 0.5 * n.ln() + 3.;
                let mut offer = |fit: Fit, t: Expr, price: f64| {
                    let complexity = fit.support.iter().map(|&i| self.atoms[i].expr.count_ops()).sum::<usize>();
                    let score = 0.5 * n * fit.score.max(1e-24).ln() + price + complexity as f64 * std::f64::consts::LN_2;
                    if fit.score < limit && score < cost {
                        winner = Some((fit, t));
                        cost = score;
                    }
                };
                if !discrete {
                    offer(candidate, Expr::float(candidate.ratio), literal);
                }
                for bound in [1, 3, 4, 6, 12] {
                    let Some(q) = limit_denominator(candidate.ratio, bound) else { continue };
                    let price = (1. + q.numer().unsigned_abs() as f64).ln() + (q.denom() as f64).ln();
                    if !q.is_zero()
                        && (!discrete || q.numer().unsigned_abs() <= 256)
                        && price < literal
                        && let Some(fit) = self.fit(candidate.support, q.to_f64(), limit)
                    {
                        offer(fit, Expr::num(Num::Rat(q)), price);
                    }
                }
            }
        }
        let (fit, t) = winner?;
        let other = if rival {
            (1..=12)
                .filter_map(|bound| {
                    let q = limit_denominator(fit.ratio, bound)?;
                    if q.is_zero() || (q.to_f64() - fit.ratio).abs() <= 1e-10 * fit.ratio.abs() {
                        return None;
                    }
                    let next = self.fit(fit.support, q.to_f64(), limit)?;
                    (next.score < 2. * fit.score).then_some((next, Expr::num(Num::Rat(q))))
                })
                .min_by(|a, b| a.0.score.total_cmp(&b.0.score))
                .and_then(|(f, t)| self.emit(f, t))
        } else {
            None
        };
        Some((self.emit(fit, t)?, other))
    }

    fn emit(&self, fit: Fit, t: Expr) -> Option<Expr> {
        let [m, u, v] = fit.support.map(|i| &self.atoms[i].expr);
        let denominator = u + t * v;
        let slope = fit.slope * self.spread;
        let bias = self.center + fit.bias * self.spread;
        if !all_finite(&[slope, bias]) {
            return None;
        }
        let soft = Expr::float((fit.width / 1024.).powi(2));
        Some(Expr::float(bias) + Expr::float(slope) * m * &denominator / (denominator.powi(2) + soft))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    fit(x, y, false, false).map(|p| p.0)
}

pub(super) fn nominees(x: &Mat, y: &[f64]) -> Option<(Expr, Option<Expr>)> {
    fit(x, y, false, true)
}

pub(super) fn discrete(x: &Mat, y: &[f64]) -> Option<Expr> {
    fit(x, y, true, false).map(|p| p.0)
}

fn fit(x: &Mat, y: &[f64], discrete: bool, rival: bool) -> Option<(Expr, Option<Expr>)> {
    let (n, d) = x.shape();
    if !(24..=MAX).contains(&n) || !(1..=6).contains(&d) || n != y.len() || max_abs(x.as_slice()) > 1e10 {
        return None;
    }
    let center = mean(y);
    let mut target: Vec<_> = y.iter().map(|v| v - center).collect();
    let spread = norm(&target);
    if !spread.is_normal() {
        return None;
    }
    for t in &mut target {
        *t /= spread;
    }
    let mut ids: Vec<_> = (0..n).collect();
    let base = median(&target);
    ids.sort_unstable_by(|&i, &j| (target[j] - base).abs().total_cmp(&(target[i] - base).abs()));
    let peak = target[ids[0]].powi(2) * n as f64 / (n - 1) as f64;
    if peak < 0.25 {
        return None;
    }
    let limit = if discrete { 0.025 } else { (0.5 * (1. - peak)).min(0.025) };
    if limit <= 1e-14 {
        return None;
    }
    let mut atoms = vec![Atom { expr: Expr::one(), data: vec![1.; n] }];
    for power in 1..=4 {
        for i in 0..d {
            atoms.push(Atom { expr: Expr::sym(i).powi(power), data: x.col_iter(i).map(|t| t.powi(power as i32)).collect() });
        }
    }
    Search { atoms, target, center, spread }.search(&ids[..5], limit, discrete, rival)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn moving_poles_extrapolate_without_an_infinite_prediction() {
        let mut rng = Generator::new(141);
        let x = Mat::from_vec(400, 4, rng.uniform_vec(-2., 2., 1600));
        let target = |r: &[f64]| 0.73 - 1.6 * r[3].powi(2) / (r[2] + 2. * r[0].powi(3) / 3.);
        let y = x.row_iter().map(target).collect::<Vec<_>>();
        let mut train = y[..96].to_vec();
        for (i, t) in train.iter_mut().enumerate() {
            *t += 0.01 * (i as f64 * 2.7).cos();
        }
        let law = propose(&x.slice_rows(0, 96), &train).unwrap();
        let pred = values(&law, &x.slice_rows(96, 400));
        assert!(fvu(&pred, &y[96..]).unwrap() < 0.001, "{law}");
        assert!(law.eval_at(&[0., 0., 0., 1.]).is_finite());
        let mut impulse = [0.; 96];
        impulse[61] = 500.;
        assert!(propose(&x.slice_rows(0, 96), &impulse).is_none());
    }
}
