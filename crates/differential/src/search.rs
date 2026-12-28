use eqfind_core::linalg::{all_finite, argmax, mean, solve_mat, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;

use crate::dictionary::{Dictionary, Level, Space};
use crate::flow::{Word, forward};
use crate::pencil::{Abort, Pencil, Refined, Start, curvature};
use crate::symbolic::{forward_chart, sum, symbolic};

type Decision = Option<Vec<Expr>>;

#[derive(Clone, Copy)]
struct Axis {
    input: usize,
    mid: f64,
    half: f64,
}

struct Search {
    columns: Columns,
    inputs: Vec<Expr>,
    train: Vec<usize>,
    held: Vec<usize>,
    y_train: Vec<f64>,
    y_held: Vec<f64>,
    mid: f64,
    half: f64,
    spread: f64,
    dictionary: Dictionary,
}

fn valid_prediction(y: &[f64], predicted: &[f64], scale: f64) -> bool {
    if !all_finite(predicted) {
        return false;
    }
    if predicted.iter().zip(y).any(|(p, y)| p.is_sign_negative() != y.is_sign_negative() && y.abs() > scale * 1e-10) {
        return false;
    }
    predicted.iter().zip(y).map(|(p, y)| (p - y).abs()).fold(f64::NEG_INFINITY, f64::max) < scale * 2e-9
}

impl Search {
    fn checked(&self, expression: Expr, coordinates: &[Expr]) -> Decision {
        if expression.has_special() || expression.is_constant() || coordinates.iter().any(|c| c.has_special() || c.is_constant()) {
            return None;
        }
        let predicted = self.columns.eval(&expression);
        let on = |rows: &[usize]| rows.iter().map(|&i| predicted[i]).collect::<Vec<f64>>();
        if !valid_prediction(&self.y_train, &on(&self.train), self.spread) {
            return None;
        }
        if coordinates.iter().any(|c| !all_finite(&self.columns.eval(c))) {
            return Some(Vec::new());
        }
        if !valid_prediction(&self.y_held, &on(&self.held), self.spread) {
            return Some(Vec::new());
        }
        Some(vec![expression])
    }

    fn unscale(space: &Space, refined: &Refined) -> Result<(Vec<f64>, Vec<f64>), Abort> {
        let solved = solve_mat(&space.r, &Mat::from_cols(&[&refined.p, &refined.q]))?;
        let column = |j: usize| solved.col_iter(j).zip(&space.scales).map(|(v, s)| v / s).collect::<Vec<f64>>();
        Ok((column(0), column(1)))
    }

    fn recover(&self, space: &Space, word: Word, refined: &Refined) -> Result<Decision, Abort> {
        let (p, q) = Self::unscale(space, refined)?;
        let predicted = forward(&space.phi.matvec(&p), &space.phi.matvec(&q), word, &refined.ts, self.mid, self.half);
        if !valid_prediction(&self.y_train, &predicted, self.spread) {
            return Ok(None);
        }
        let terms = self.dictionary.monomials(&space.keys, &self.inputs);
        let Some((expression, coordinates)) = symbolic(&p, &q, &terms, word, &refined.ts, self.mid, self.half) else {
            return Ok(None);
        };
        Ok(self.checked(expression, &coordinates))
    }

    fn recover_dual(&self, space: &Space, word: Word, refined: &Refined, axis: Axis) -> Result<Decision, Abort> {
        let (p, q) = Self::unscale(space, refined)?;
        let (p0, p1) = p.split_at(p.len() / 2);
        let (q0, q1) = q.split_at(q.len() / 2);
        let chart = forward_chart(&self.inputs[axis.input], axis.mid, axis.half, word, &refined.ts).ok_or(Abort)?;
        let (a, b, c, d) = (chart.a, chart.b, chart.c, chart.d);
        let combine = |x: f64, u: &[f64], y: f64, v: &[f64]| u.iter().zip(v).map(|(u, v)| x * u - y * v).collect::<Vec<f64>>();
        let (n0, n1) = (combine(c, p0, a, q0), combine(d, p0, b, q0));
        let (d0, d1) = (combine(a, q1, c, p1), combine(b, q1, d, p1));
        let magnitudes: Vec<f64> = d0.iter().chain(&d1).map(|v| v.abs()).collect();
        let at = argmax(&magnitudes);
        let scale = if at < d0.len() { d0[at] } else { d1[at - d0.len()] };
        if scale == 0. {
            return Ok(None);
        }
        let terms = self.dictionary.monomials(&space.keys, &self.inputs);
        let h = &chart.coordinates[chart.coordinates.len() - 1];
        let part = |coefficients: &[f64]| sum(&terms, coefficients.iter().map(|v| v / scale)).ok_or(Abort);
        let expression = (part(&n0)? + h * part(&n1)?) / (part(&d0)? + h * part(&d1)?);
        Ok(self.checked(expression, &chart.coordinates))
    }

    fn search(&mut self, space: &Space, pencil: &mut Pencil, z: &[f64], starts: &[Start], threshold: f64, axis: Option<Axis>) -> Result<Decision, Abort> {
        for start in starts {
            if start.loss > threshold && !start.constant {
                continue;
            }
            let Some(refined) = pencil.refine(z, start.word, &start.ts, start.constant)? else { continue };
            let found = match axis {
                None => self.recover(space, start.word, &refined)?,
                Some(axis) => self.recover_dual(space, start.word, &refined, axis)?,
            };
            if found.is_some() {
                return Ok(found);
            }
        }
        Ok(None)
    }

    fn flows(&mut self, space: &Space, pencil: &mut Pencil, z: &[f64], thresholds: (f64, f64), jets: bool, axis: Option<Axis>) -> Result<Decision, Abort> {
        let starts = pencil.single(z, axis.is_none());
        let found = self.search(space, pencil, z, &starts, thresholds.0, axis)?;
        if found.is_some() || !jets {
            return Ok(found);
        }
        let Some((h, g)) = curvature(&space.v, z)? else { return Ok(None) };
        let starts = pencil.mixed(z, h, g);
        self.search(space, pencil, z, &starts, thresholds.1, axis)
    }

    fn dual(&mut self, spaces: &[Vec<usize>]) -> Result<Decision, Abort> {
        for entries in spaces {
            for input in 0..self.inputs.len() {
                let values: Vec<f64> = self.train.iter().map(|&i| self.columns.col(input)[i]).collect();
                let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let low = values.iter().copied().fold(f64::INFINITY, f64::min);
                let (mid, half) = (0.5 * (high + low), 0.5 * (high - low));
                if !(half.is_finite() && half > 0.) {
                    continue;
                }
                let terms: Vec<usize> = entries.iter().copied().filter(|&id| !self.dictionary.key(id).contains(&input)).collect();
                if 10 * terms.len() > values.len() {
                    continue;
                }
                let Some(space) = self.dictionary.space(&terms, Some(&self.y_train)) else { continue };
                let z: Vec<f64> = values.iter().map(|v| ((v - mid) / half).clamp(-1., 1.)).collect();
                let (center, deviation) = (mean(&z), std(&z));
                let mut pencil = Pencil::new(&space.v);
                let base = pencil.score(&z.iter().map(|z| (z - center) / deviation).collect::<Vec<f64>>());
                if !(1e-10 < base && base < 0.22) {
                    continue;
                }
                let found = self.flows(&space, &mut pencil, &z, (0.065, 0.025), true, Some(Axis { input, mid, half }))?;
                if found.is_some() {
                    return Ok(found);
                }
            }
        }
        Ok(None)
    }

    fn run(&mut self, z: &[f64], z0: &[f64]) -> Result<Vec<Expr>, Abort> {
        let mut polynomial_spaces = Vec::new();
        for (index, level) in self.dictionary.levels().into_iter().enumerate() {
            let entries = self.dictionary.entries(level);
            if index < 2 {
                polynomial_spaces.push(entries.clone());
            } else if level == Level::Fields
                && self.inputs.len() > 1
                && let Some(found) = self.dual(&polynomial_spaces)?
            {
                return Ok(found);
            }
            if entries.len() * 5 > z.len() {
                continue;
            }
            let Some(space) = self.dictionary.space(&entries, None) else { continue };
            let mut pencil = Pencil::new(&space.v);
            let base = pencil.score(z0);
            if base > 0.26 {
                continue;
            }
            if base < 1e-7 && self.dictionary.polynomial(&entries) && pencil.rational(z0)? {
                return Ok(Vec::new());
            }
            if let Some(found) = self.flows(&space, &mut pencil, z, (0.09, 0.03), base < 0.18, None)? {
                return Ok(found);
            }
        }
        Ok(Vec::new())
    }
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    let (n, d) = x.shape();
    if !(1..=7).contains(&d) || y.len() != n || n < 48 {
        return Vec::new();
    }
    if !x.is_finite() || !all_finite(y) {
        return Vec::new();
    }
    let mut mask = vec![true; n];
    for row in Generator::new(32843).choice(n, n / 5, false) {
        mask[row] = false;
    }
    let (train, held): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| mask[i]);
    let y_train: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    let y_held: Vec<f64> = held.iter().map(|&i| y[i]).collect();
    let high = y_train.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let low = y_train.iter().copied().fold(f64::INFINITY, f64::min);
    let (mid, half) = (0.5 * (high + low), 0.5 * (high - low));
    let spread = std(&y_train);
    if !(half.is_finite() && spread.is_finite() && spread > 0. && half > 0.) {
        return Vec::new();
    }
    let z: Vec<f64> = y_train.iter().map(|y| ((y - mid) / half).clamp(-1., 1.)).collect();
    let center = mean(&y_train);
    let z0: Vec<f64> = y_train.iter().map(|y| (y - center) / spread).collect();
    let columns = Columns::new(x);
    let observed: Vec<Vec<f64>> = (0..d).map(|j| train.iter().map(|&i| columns.col(j)[i]).collect()).collect();
    let mut search = Search { columns, inputs: Expr::inputs(d), train, held, y_train, y_held, mid, half, spread, dictionary: Dictionary::new(&observed) };
    search.run(&z, &z0).unwrap_or_default()
}
