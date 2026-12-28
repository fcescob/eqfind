use eqfind_core::check::predict;
use eqfind_core::linalg::{max_abs, mean, median};
use eqfind_core::{Columns, Expr, Formula, Kind, Mat, Node, Num};

use crate::support::{maximum, norm, py_max};

fn charge(expr: &Expr) -> f64 {
    let cost: usize = expr
        .subexpressions()
        .iter()
        .map(|t| match t.node() {
            Node::Num(Num::Float(_)) => 2,
            Node::Add(args) | Node::Mul(args) => args.len() - 1,
            Node::Pow(..) | Node::Fun(..) => 1,
            _ => 0,
        })
        .sum();
    let cost = cost as f64;
    0.25 * cost.sqrt() * (1. + cost).ln()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Score {
    rank: f64,
    pub(crate) loss: f64,
    pub(crate) balanced: f64,
}

impl Score {
    const FAILED: Score = Score { rank: f64::INFINITY, loss: f64::INFINITY, balanced: f64::INFINITY };
}

#[derive(Clone, Debug)]
pub(crate) struct Entry {
    pub(crate) model: Formula,
    pub(crate) score: Score,
}

pub(crate) struct Tournament {
    cols: Columns,
    unit: f64,
    t: Vec<f64>,
    norm: f64,
    weight: Vec<f64>,
    central: f64,
    best: Entry,
    seeds: Vec<(f64, Expr)>,
}

impl Tournament {
    pub(crate) fn new(x: &Mat, y: &[f64], prior: &Formula) -> Tournament {
        let unit = max_abs(y);
        let unit = if unit == 0. { 1. } else { unit };
        let t: Vec<f64> = y.iter().map(|v| v / unit).collect();
        let center = mean(&t);
        let spread: Vec<f64> = t.iter().map(|v| v - center).collect();
        let magnitude: Vec<f64> = t.iter().map(|v| v.abs()).collect();
        let floor = py_max(median(&magnitude), 1e-12);
        let weight: Vec<f64> = magnitude.iter().map(|m| 1. / maximum(*m, floor)).collect();
        let weighted: Vec<f64> = t.iter().zip(&weight).map(|(v, w)| v * w).collect();
        let central = py_max(norm(&weighted), 1e-12);
        let mut contest = Tournament {
            cols: Columns::new(x),
            unit,
            t,
            norm: norm(&spread),
            weight,
            central,
            best: Entry { model: prior.clone(), score: Score::FAILED },
            seeds: Vec::new(),
        };
        contest.best.score = contest.score(&prior.expression);
        contest
    }

    fn score(&self, expr: &Expr) -> Score {
        let Some(mut delta) = predict(expr, &self.cols) else { return Score::FAILED };
        for (z, t) in delta.iter_mut().zip(&self.t) {
            *z = *z / self.unit - t;
        }
        let rms = if self.norm != 0. {
            norm(&delta) / self.norm
        } else if delta.iter().all(|v| *v == 0.) {
            0.
        } else {
            f64::INFINITY
        };
        for (z, w) in delta.iter_mut().zip(&self.weight) {
            *z *= w;
        }
        let relative = norm(&delta) / self.central;
        if !(rms.is_finite() && relative.is_finite()) {
            return Score::FAILED;
        }
        let rank = py_max(rms, 1e-13).ln() + 0.15 * py_max(relative, 1e-13).ln() + charge(expr) / self.t.len() as f64;
        Score { rank, loss: rms * rms, balanced: relative * relative }
    }

    pub(crate) fn best(&self) -> &Entry {
        &self.best
    }

    pub(crate) fn solved(&self) -> bool {
        self.best.score.loss < 1e-20 && self.best.score.balanced < 1e-16
    }

    pub(crate) fn into_best(self) -> Entry {
        self.best
    }

    fn model(&self, expression: Expr, method: &str) -> Formula {
        let mut model = Formula::new(expression, self.cols.dimension(), method, self.t.len());
        model.kind = Kind::Approximate;
        model
    }

    fn consider(&mut self, method: &str, expr: Expr) -> bool {
        if expr.has_special() {
            return false;
        }
        let score = self.score(&expr);
        if !score.loss.is_finite() {
            return false;
        }
        if score.rank < self.best.score.rank {
            self.best = Entry { model: self.model(expr.clone(), method), score };
        }
        if score.loss < 1. {
            self.seeds.push((score.rank, expr));
        }
        self.solved()
    }

    pub(crate) fn offer(&mut self, method: &str, programs: impl IntoIterator<Item = Expr>) {
        for expr in programs {
            if self.consider(method, expr) {
                break;
            }
        }
    }

    pub(crate) fn try_offer<E>(&mut self, method: &str, programs: impl IntoIterator<Item = Result<Expr, E>>) -> Result<(), E> {
        for expr in programs {
            if self.consider(method, expr?) {
                break;
            }
        }
        Ok(())
    }

    pub(crate) fn offer_from<E>(&mut self, method: &str, source: impl FnOnce(&mut dyn FnMut(Expr) -> bool) -> Result<bool, E>) -> Result<(), E> {
        source(&mut |expr| self.consider(method, expr))?;
        Ok(())
    }

    pub(crate) fn leaders(&self, prior: &Formula, limit: usize) -> Vec<Expr> {
        let mut ordered: Vec<&(f64, Expr)> = self.seeds.iter().collect();
        ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let pool = std::iter::once(&prior.expression)
            .chain(ordered.iter().take(limit).map(|seed| &seed.1))
            .chain(prior.posterior.iter().take(6).map(|h| &h.expression));
        let mut out: Vec<Expr> = Vec::new();
        for expr in pool {
            if expr.count_ops() <= 96 && !out.contains(expr) {
                out.push(expr.clone());
            }
        }
        out
    }
}
