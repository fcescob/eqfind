use eqfind_core::linalg::{mean, std};
use eqfind_core::{Expr, Fun, Mat, Node};
use eqfind_optimize::{LsqMethod, LsqOptions, least_squares};

use crate::Error;
use crate::basis::{Op, basis, basis_expr, start};
use crate::edits::edits;
use crate::hole::{Hole, Mode};
use crate::numeric::{cos, distance, norm, sin};
use crate::space::{Source, spaces};
use crate::values::{Value, Values, eval};

struct Edit<'a> {
    hole: &'a Hole,
    source: &'a Source,
    op: Op,
    u: Vec<f64>,
    center: f64,
    radius: f64,
    mean: f64,
    scale: f64,
    params: Vec<f64>,
}

#[derive(Default)]
struct Memo {
    slots: [Slot; 2],
    base: usize,
}

#[derive(Default)]
struct Slot {
    key: Option<[u64; 2]>,
    values: Vec<f64>,
    cosine: Vec<f64>,
}

impl Memo {
    fn at(&mut self, key: [u64; 2], fill: impl FnOnce(&mut Vec<f64>, &mut Vec<f64>)) -> &Slot {
        if self.slots[self.base].key == Some(key) {
            return &self.slots[self.base];
        }
        let trial = &mut self.slots[1 - self.base];
        if trial.key == Some(key) {
            self.base = 1 - self.base;
        } else {
            trial.key = Some(key);
            fill(&mut trial.values, &mut trial.cosine);
        }
        trial
    }
}

impl Edit<'_> {
    fn predict(&self, p: &[f64], memo: &mut Memo, out: &mut Vec<f64>) {
        let u = &self.u;
        out.clear();
        let scaled = |v| self.mean + self.scale * v;
        match self.op {
            Op::Linear => out.extend(u.iter().map(|&u| scaled(p[0] + p[1] * u))),
            Op::Wave => {
                let rate = p[3];
                let slot = memo.at([rate.to_bits(), 0], |sine, cosine| {
                    sine.clear();
                    sine.extend(u.iter().map(|&u| sin(rate * u)));
                    cosine.clear();
                    cosine.extend(u.iter().map(|&u| cos(rate * u)));
                });
                out.extend(slot.values.iter().zip(&slot.cosine).map(|(s, c)| scaled(p[0] + p[1] * s + p[2] * c)));
            }
            op => {
                let inner = [p[2], if op.width() == 2 { p[3] } else { 0. }];
                let slot = memo.at([inner[0].to_bits(), inner[1].to_bits()], |values, _| {
                    values.resize(u.len(), 0.);
                    basis(op, u, inner, true, values);
                });
                out.extend(slot.values.iter().map(|b| scaled(p[0] + p[1] * b)));
            }
        }
        self.hole.restore(out, self.delta(p));
    }

    fn delta(&self, p: &[f64]) -> f64 {
        if self.hole.mode == Mode::Replace { 0. } else { p[p.len() - 1] }
    }

    fn expression(&self) -> Expr {
        let p = &self.params;
        let u = &(&self.source.expression() - &Expr::float(self.center)) / &Expr::float(self.radius);
        let bias = Expr::float(self.mean + self.scale * p[0]);
        let z = if self.op == Op::Wave {
            let phase = p[2].atan2(p[1]);
            let amplitude = self.scale * p[1].hypot(p[2]);
            let wave = Expr::raw(Node::Fun(Fun::Sin, &(&Expr::float(p[3]) * &u) + &Expr::float(phase)));
            &(&Expr::float(amplitude) * &wave) + &bias
        } else {
            &(&Expr::float(self.scale * p[1]) * &basis_expr(self.op, &u, &p[2..])) + &bias
        };
        self.hole.restore_expr(z, self.delta(p))
    }
}

pub(crate) fn search(x: &Mat, y: &[f64], seeds: &[Expr], budget: usize, limit: usize) -> Result<Vec<(Expr, f64)>, Error> {
    let (holes, donors) = spaces(x, y, seeds);
    let center = mean(y);
    let mut scratch: Vec<f64> = y.iter().map(|v| v - center).collect();
    let spread = norm(&scratch);
    let mut prediction = Vec::with_capacity(y.len());
    let mut pilots: Vec<(f64, Edit, Memo)> = Vec::new();
    for proposal in edits(&holes, &donors, budget) {
        let (hole, donor) = (&holes[proposal.hole], &donors[proposal.donor]);
        let values = &donor.values;
        let (low, high) = values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let center = (high + low) * 0.5;
        let radius = (high - low) * 0.5;
        let u: Vec<f64> = values.iter().map(|v| (v - center) / radius).collect();
        let delta = proposal.delta;
        scratch.clear();
        match (delta != 0., hole.mode, hole.old.as_deref()) {
            (true, Mode::Plus, Some(old)) => scratch.extend(hole.target.iter().zip(old).map(|(t, o)| t - delta * o)),
            (true, _, Some(old)) => scratch.extend(hole.target.iter().zip(old).map(|(t, o)| t - delta / o)),
            _ => scratch.extend_from_slice(&hole.target),
        }
        let level = mean(&scratch);
        let scale = std(&scratch);
        if scale == 0. {
            continue;
        }
        scratch.iter_mut().for_each(|t| *t = (*t - level) / scale);
        let Some(mut params) = start(proposal.op, &u, &scratch, proposal.guess, radius)? else {
            continue;
        };
        if hole.mode != Mode::Replace {
            params.push(delta);
        }
        let edit = Edit { hole, source: &donor.source, op: proposal.op, u, center, radius, mean: level, scale, params };
        let mut memo = Memo::default();
        edit.predict(&edit.params, &mut memo, &mut prediction);
        let loss = distance(&prediction, y, &mut scratch) / spread;
        if loss.is_finite() {
            let done = loss < 1e-12;
            pilots.push((loss, edit, memo));
            if done {
                break;
            }
        }
    }
    let mut rest = pilots.split_off(pilots.len().min(8));
    rest.sort_by(|a, b| a.0.total_cmp(&b.0));
    rest.truncate(16);
    pilots.extend(rest);
    pilots.sort_by(|a, b| a.0.total_cmp(&b.0));

    let options = LsqOptions { method: LsqMethod::Lm, ftol: Some(1e-12), xtol: Some(1e-12), gtol: Some(1e-12), max_nfev: Some(36), ..LsqOptions::default() };
    let mut result: Vec<(f64, Edit)> = Vec::new();
    for (mut loss, mut edit, mut memo) in pilots {
        if loss > 2e-14 {
            let fit = least_squares(
                |p: &[f64]| {
                    edit.predict(p, &mut memo, &mut prediction);
                    prediction
                        .iter()
                        .zip(y)
                        .map(|(v, t)| {
                            let r = (v - t) / spread;
                            if r.is_finite() { r } else { 1e8 }
                        })
                        .collect()
                },
                &edit.params,
                &options,
            )
            .map_err(Error::Fit)?;
            edit.predict(&fit.x, &mut memo, &mut prediction);
            let refined = distance(&prediction, y, &mut scratch) / spread;
            if refined < loss {
                loss = refined;
                edit.params = fit.x;
            }
        }
        if loss < 1. {
            result.push((loss, edit));
            if loss < 1e-12 {
                break;
            }
        }
    }
    result.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut models: Vec<(Expr, f64)> = Vec::new();
    let mut values = Values::new(x);
    for (_, edit) in &result {
        let e = edit.expression();
        if e.has_special() || models.iter().any(|(m, _)| *m == e) || seeds.contains(&e) {
            continue;
        }
        let actual = match eval(&e, &mut values) {
            Ok(Value::Column(v)) => distance(&v, y, &mut scratch) / spread,
            Ok(Value::Scalar(v)) => {
                scratch.clear();
                scratch.extend(y.iter().map(|t| v - t));
                norm(&scratch) / spread
            }
            Err(_) => continue,
        };
        if !(actual < 1.) {
            continue;
        }
        models.push((e, actual));
        if models.len() >= limit {
            break;
        }
    }
    Ok(models)
}
