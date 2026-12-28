mod fit;
mod seeds;
mod tables;

use std::cell::OnceCell;
use std::rc::Rc;

use eqfind_core::linalg::{LinAlgError, all_finite, matrix_rank, max_abs, mean, std};
use eqfind_core::{Columns, Expr, Mat, Sym};
use eqfind_npyrand::Generator;

use self::fit::{Block, Fit, ascending, characters, distance, misfit, modes, solve};
use self::seeds::seeds;
use self::tables::{Design, Link, Response, Table, monomials, powers, response, responses, sum, translate};
use crate::support::{column_means, column_stds, comb, max, min};
use crate::tall::Tall;

#[derive(Clone, Debug)]
pub struct Witness {
    pub axes: [Vec<usize>; 2],
    pub coordinates: [Expr; 2],
    pub expression: Option<Expr>,
    pub method: String,
}

type Pilot = (Rc<Fit>, Option<[Block; 2]>);

struct Panel<'a> {
    partition: Option<[Vec<usize>; 2]>,
    raw: &'a Mat,
    y: &'a [f64],
    rows: Vec<usize>,
    n: usize,
    target: Vec<f64>,
    response: Rc<Response>,
    limit: f64,
    center: Vec<f64>,
    scale: Vec<f64>,
    x: Mat,
    columns: OnceCell<Columns>,
    charts: OnceCell<Vec<Rc<Response>>>,
}

impl<'a> Panel<'a> {
    fn new(raw: &'a Mat, y: &'a [f64], partition: Option<[Vec<usize>; 2]>) -> Option<Panel<'a>> {
        let rows = Generator::new(413).permutation(y.len());
        let n = 448.min(y.len() - 20.max(y.len() / 6));
        let target: Vec<f64> = rows[..n].iter().map(|&r| y[r]).collect();
        let response = Rc::new(response(&target, Link::Identity)?);
        let (sd, level) = (std(y), mean(y));
        let far = max_abs(&y.iter().map(|v| v - level).collect::<Vec<_>>());
        let limit = if far > 12. * sd { 2e-9 } else { 2e-10 } * sd;
        let mut x = raw.select_rows(&rows);
        let (center, scale) = (column_means(&x, n), column_stds(&x, n));
        for r in 0..x.rows() {
            for ((v, c), s) in x.row_mut(r).iter_mut().zip(&center).zip(&scale) {
                *v = (*v - c) / s;
            }
        }
        Some(Panel { partition, raw, y, rows, n, target, response, limit, center, scale, x, columns: OnceCell::new(), charts: OnceCell::new() })
    }

    fn columns(&self) -> &Columns {
        self.columns.get_or_init(|| Columns::new(self.raw))
    }

    fn charts(&self) -> &[Rc<Response>] {
        self.charts.get_or_init(|| responses(&self.target))
    }

    fn truth(&self) -> impl Iterator<Item = f64> + '_ {
        self.rows[self.n..].iter().map(|&r| (self.y[r] - self.response.shift) / self.response.scale)
    }

    fn validation(&self, fit: &Fit) -> f64 {
        let Table::Pencil(pencil) = &*fit.table else { return f64::INFINITY };
        let [u, v] = fit.values(self.n..self.x.rows());
        let pred = pencil.predict(&u, &v, &fit.beta);
        if !all_finite(&pred) {
            return f64::INFINITY;
        }
        let errors: Vec<f64> = pred.iter().zip(self.truth()).map(|(p, t)| ((p - t) / 1f64.hypot(t)).powi(2)).collect();
        mean(&errors).sqrt()
    }

    fn radical(&self, fit: &Fit, coords: &[Expr; 2], offsets: [f64; 2], factors: [f64; 2], tol: f64) -> Option<Expr> {
        let Table::Pencil(table) = &*fit.table else { return None };
        let [u, v] = fit.values(0..self.n);
        let mut q = vec![1.];
        q.extend_from_slice(&fit.beta[table.width..]);
        let mut den = powers(&u, &v, table.bottom).combine(0, &q);
        if max(&den) < 0. {
            den.iter_mut().chain(q.iter_mut()).for_each(|v| *v = -*v);
        }
        if min(&den) <= 0. {
            return None;
        }
        let k = table.top / 2;
        let lifted: Vec<f64> = self.target.iter().zip(&den).map(|(t, d)| t * d.sqrt()).collect();
        let r = translate(&solve(&powers(&u, &v, k), &lifted, &mut Tall::new())?, k, offsets, factors);
        let q = translate(&q, table.bottom, offsets, factors);
        let pivot = if q[0].abs() > 1e-5 * max_abs(&q) { q[0].abs() } else { max_abs(&q) };
        let terms = monomials(coords, k.max(table.bottom));
        let numerator = sum(&r.iter().map(|v| v / pivot.sqrt()).collect::<Vec<_>>(), &terms, tol);
        Some(numerator / sum(&q.iter().map(|v| v / pivot).collect::<Vec<_>>(), &terms, tol).sqrt())
    }

    fn witness(&self, fit: Option<&Rc<Fit>>, exact: bool) -> Option<Witness> {
        let mut fit = fit?.clone();
        if (exact && fit.loss > 2e-11) || !fit.exposed(if exact { 1e-6 } else { 0.002 }) {
            return None;
        }
        if exact && let Table::Pencil(pencil) = &*fit.table {
            if pencil.top >= 4 && fit.loss > 5e-14 {
                return None;
            }
            while let Table::Pencil(pencil) = &*fit.table {
                if pencil.top <= 1 || pencil.bottom == 0 {
                    break;
                }
                let small = Table::pencil(&pencil.response, pencil.top - 1, pencil.bottom - 1);
                match fit::fit(&fit.blocks, &small, 2, &[]) {
                    None => break,
                    Some(lower) if lower.loss > 5e-13 => break,
                    Some(lower) => fit = Rc::new(lower),
                }
            }
        }
        let symbols = Expr::inputs(self.raw.cols());
        let held = &self.rows[self.n..];
        for &tol in if exact { &[2e-10, 2e-13][..] } else { &[2e-6][..] } {
            let (mut coords, mut axes, mut values) = (Vec::new(), Vec::new(), Vec::new());
            let (mut offsets, mut factors) = ([0.; 2], [0.; 2]);
            for (side, block) in fit.blocks.iter().enumerate() {
                let h = block.physical(&self.center, &self.scale);
                let base = h.iter().fold(h[0], |best, &v| if v.abs() > best.abs() { v } else { best });
                let terms: Vec<Expr> = block.words.iter().map(|w| Expr::product(w.iter().map(|&i| symbols[i].clone()))).collect();
                let expr = sum(&h.iter().map(|v| v / base).collect::<Vec<_>>(), &terms, tol);
                let active = expr.inputs_used();
                if active.len() < 2 {
                    return None;
                }
                let pred = self.columns().eval(&expr);
                factors[side] = base;
                offsets[side] = -base * mean(&self.rows[..self.n].iter().map(|&r| pred[r]).collect::<Vec<_>>());
                axes.push(active);
                coords.push(expr);
                values.push(pred);
            }
            let coords: [Expr; 2] = coords.try_into().expect("two blocks");
            let witness = |expression: Option<Expr>, method: String| Witness {
                axes: [axes[0].clone(), axes[1].clone()],
                coordinates: coords.clone(),
                expression,
                method,
            };
            let mut label = format!("passive wedge / {}", fit.table.method());
            if !exact {
                let Table::Pencil(pencil) = &*fit.table else { return None };
                let uv = [0, 1].map(|s| held.iter().map(|&r| offsets[s] + factors[s] * values[s][r]).collect::<Vec<f64>>());
                let estimate = pencil.predict(&uv[0], &uv[1], &fit.beta);
                if !estimate.iter().zip(self.truth()).all(|(e, t)| (e - t).abs() < 0.001 * 1f64.hypot(t)) {
                    return None;
                }
                return Some(witness(None, label + " chart"));
            }
            let link = fit.table.response().link;
            let expr = if link == Link::SignedRadical {
                self.radical(&fit, &coords, offsets, factors, tol)?
            } else {
                fit.table.express(&coords, offsets, factors, &fit.beta, &fit.rates, tol)
            };
            let mut wanted: Vec<Sym> = coords.iter().flat_map(Expr::free_symbols).collect();
            wanted.sort_unstable();
            wanted.dedup();
            if expr.free_symbols() != wanted || expr.has_special() {
                continue;
            }
            let pred = self.columns().eval(&expr);
            if all_finite(&pred) && max_abs(&pred.iter().zip(self.y).map(|(p, y)| p - y).collect::<Vec<_>>()) <= self.limit {
                if link != Link::Identity {
                    label = format!("{label} / {}", link.name());
                }
                return Some(witness(Some(expr), label));
            }
        }
        None
    }

    fn pilots(&self, fast: bool) -> Result<Vec<Pilot>, LinAlgError> {
        let raw = &self.response;
        let seeds = seeds(&self.x, &raw.y, fast, self.partition.as_ref())?;
        if seeds.is_empty() {
            return Ok(Vec::new());
        }
        let linear = |key: &Rc<[Vec<usize>]>| seeds.iter().rev().find(|s| s.linear && s.blocks[0].words == *key).map(|s| s.blocks.clone());
        let m = if fast { 144.min(self.n) } else { self.n };
        let pilot = Rc::new(Response { y: raw.y[..m].to_vec(), shift: raw.shift, scale: raw.scale, link: raw.link });
        let fields: Vec<[Vec<f64>; 2]> = seeds.iter().map(|s| [s.blocks[0].values(0..m), s.blocks[1].values(0..m)]).collect();
        let mut starts: Vec<(f64, Rc<Fit>)> = Vec::new();
        let (mut work, mut design) = (Tall::new(), Design::default());
        let orders: &[(usize, usize)] = if fast { &[(3, 0), (3, 2)] } else { &[(3, 0), (2, 2), (3, 2)] };
        for &(top, bottom) in orders {
            let sketch = Table::pencil(&pilot, top, bottom);
            let mut trials: Vec<(f64, usize)> = Vec::with_capacity(fields.len());
            for (at, [u, v]) in fields.iter().enumerate() {
                sketch.design(u, v, &[], &mut design);
                let c = solve(&design.a, sketch.rhs(), &mut work).ok_or(LinAlgError::NonFinite)?;
                trials.push((misfit(&design.a, &c, sketch.rhs()).1, at));
            }
            trials.sort_by(|a, b| ascending(a.0, b.0));
            let table = Table::pencil(raw, top, bottom);
            for &(_, at) in trials.iter().take(if fast { 3 } else { 7 }) {
                if let Some(fit) = fit::fit(&seeds[at].blocks, &table, if fast { 6 } else { 9 }, &[]) {
                    starts.push((self.validation(&fit), Rc::new(fit)));
                }
            }
        }
        let mut ranked = starts.clone();
        ranked.sort_by(|a, b| ascending(a.0, b.0));
        let mut restarted: Vec<Rc<[Vec<usize>]>> = Vec::new();
        for (score, trial) in &ranked {
            let key = &trial.blocks[0].words;
            if restarted.contains(key) {
                continue;
            }
            if *score < 0.003 || *score > 0.65 || restarted.len() >= if fast { 1 } else { 3 } {
                break;
            }
            restarted.push(key.clone());
            if let Some(blocks) = linear(key)
                && let Some(fit) = fit::fit(&blocks, &Table::pencil(raw, 4, if *score > 0.25 { 2 } else { 3 }), 9, &[])
            {
                starts.push((self.validation(&fit), Rc::new(fit)));
            }
        }
        starts.sort_by(|a, b| ascending(a.0, b.0));
        let mut chosen: Vec<Pilot> = Vec::new();
        for (loss, fit) in starts {
            if loss > if fast { 0.24 } else { 0.65 } {
                break;
            }
            let key = &fit.blocks[0].words;
            if chosen.iter().any(|other| other.0.blocks[0].words == *key) || (fast && !fit.exposed(2e-5)) {
                continue;
            }
            let restart = linear(key);
            chosen.push((fit, restart));
            if chosen.len() >= if fast { 1 } else { 4 } {
                break;
            }
        }
        Ok(chosen)
    }

    fn unfolded(&self, blocks: &[Block; 2], each: &mut dyn FnMut(Option<Rc<Fit>>) -> bool) -> bool {
        for chart in self.charts() {
            if !matches!(chart.link, Link::Radical | Link::Logarithm | Link::Exponential) {
                continue;
            }
            let table = Table::pencil(chart, 4, 0);
            if fit::fit(blocks, &table, 0, &[]).is_some_and(|first| first.loss < 0.4) && each(fit::fit(blocks, &table, 12, &[]).map(Rc::new)) {
                return true;
            }
        }
        false
    }

    fn readouts(&self, chart: &Fit, fast: bool, each: &mut dyn FnMut(Option<Rc<Fit>>) -> bool) -> bool {
        let mut choices: Vec<(f64, Rc<Table>)> = Vec::new();
        let mut lifted: Vec<&Rc<Response>> = Vec::new();
        for link in self.charts() {
            if matches!(link.link, Link::Exponential | Link::NegativeExponential | Link::Logarithm) {
                lifted.push(link);
            }
            let orders: &[(usize, usize)] = if link.link == Link::SignedRadical { &[(2, 2), (4, 2), (4, 4)] } else { &[(2, 0), (2, 2), (3, 2), (4, 2)] };
            for &(top, bottom) in orders {
                let table = Table::pencil(link, top, bottom);
                if let Some(first) = fit::fit(&chart.blocks, &table, 0, &[])
                    && first.loss < 0.012
                {
                    choices.push((first.loss, table));
                }
            }
        }
        choices.sort_by(|a, b| ascending(a.0, b.0));
        for (_, table) in choices.iter().take(if fast { 3 } else { 7 }) {
            if each(fit::fit(&chart.blocks, table, 12, &[]).map(Rc::new)) {
                return true;
            }
        }
        let limited = |response: &Rc<Response>, fraction: bool, last: Option<usize>, each: &mut dyn FnMut(Option<Rc<Fit>>) -> bool| {
            let (mut found, mut seen) = (false, 0);
            characters(&chart.blocks, response, fraction, &mut |fit| {
                found = each(fit);
                seen += 1;
                found || last.is_some_and(|last| seen > last)
            });
            found
        };
        for fraction in [false, true] {
            if limited(&self.response, fraction, fast.then_some(2), each) {
                return true;
            }
            if !fraction && modes(&chart.blocks, &self.response, each) {
                return true;
            }
        }
        lifted.into_iter().any(|response| limited(response, false, Some(if fast { 1 } else { 3 }), each))
    }

    fn stable(&self, fit: &Fit, score: f64, chart: &Fit, loss: f64, fallback: &Option<(f64, Rc<Fit>)>) -> bool {
        let held = self.n..self.x.rows();
        score < 2e-5 && loss < 0.001 && fallback.as_ref().is_none_or(|f| score < f.0) && distance(&fit.values(held.clone()), &chart.values(held)) < 1e-5
    }

    fn first(&self, run: impl FnOnce(&mut dyn FnMut(Option<Rc<Fit>>) -> bool) -> bool) -> Option<Witness> {
        let mut found = None;
        run(&mut |fit| {
            found = self.witness(fit.as_ref(), true);
            found.is_some()
        });
        found
    }

    fn search(&self, fast: bool) -> Result<Vec<Witness>, LinAlgError> {
        let mut fallback: Option<(f64, Rc<Fit>)> = None;
        for (pilot, linear) in self.pilots(fast)? {
            let mut chart = pilot;
            let mut loss = self.validation(&chart);
            if loss > 0.01
                && let Some(linear) = &linear
                && let Some(candidate) = self.first(|each| self.unfolded(linear, each))
            {
                return Ok(vec![candidate]);
            }
            for (top, bottom) in [(2, 0), (2, 1), (2, 2), (3, 0), (3, 2), (3, 3), (4, 3), (5, 4)] {
                let fit = fit::fit(&chart.blocks, &Table::pencil(&self.response, top, bottom), 9, &[]).map(Rc::new);
                if let Some(candidate) = self.witness(fit.as_ref(), true) {
                    return Ok(vec![candidate]);
                }
                let Some(fit) = fit else { continue };
                let score = self.validation(&fit);
                if score < loss {
                    if !fast && self.stable(&fit, score, &chart, loss, &fallback) {
                        fallback = Some((score, fit.clone()));
                    }
                    (chart, loss) = (fit, score);
                }
                if fast && top >= 3 && bottom == 3 && loss > 0.12 {
                    break;
                }
            }
            if loss < if fast { 0.015 } else { 0.04 }
                && chart.exposed(1e-5)
                && let Some(candidate) = self.first(|each| self.readouts(&chart, fast, each))
            {
                return Ok(vec![candidate]);
            }
            if !fast && self.n >= 320 && loss < 0.01 {
                for degree in [6, 7] {
                    let Some(fit) = fit::fit(&chart.blocks, &Table::pencil(&self.response, degree, degree - 1), 7, &[]).map(Rc::new) else { continue };
                    let score = self.validation(&fit);
                    if score < loss {
                        if self.stable(&fit, score, &chart, loss, &fallback) {
                            fallback = Some((score, fit.clone()));
                        }
                        (chart, loss) = (fit, score);
                    }
                }
            }
        }
        Ok(fallback.and_then(|(_, fit)| self.witness(Some(&fit), false)).into_iter().collect())
    }
}

fn search(x: &Mat, y: &[f64], fast: bool, partition: Option<[&[usize]; 2]>) -> Vec<Witness> {
    let d = x.cols();
    if !(4..=if partition.is_some() { 8 } else { 7 }).contains(&d) || y.len() != x.rows() {
        return Vec::new();
    }
    if y.len() < 112.max(2 * comb(d + 3, 3)) || !x.is_finite() || !all_finite(y) {
        return Vec::new();
    }
    let mut distinct = y.to_vec();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    if distinct.len() < 24 {
        return Vec::new();
    }
    if partition.is_some_and(|sides| sides.iter().any(|side| side.is_empty() || side.windows(2).any(|w| w[0] >= w[1]) || side[side.len() - 1] >= d)) {
        return Vec::new();
    }
    let partition = partition.map(|sides| sides.map(<[usize]>::to_vec));
    let Some(panel) = Panel::new(x, y, partition) else { return Vec::new() };
    if !panel.x.is_finite() || !matrix_rank(&panel.x.slice_rows(0, panel.n), None).is_ok_and(|rank| rank >= d) {
        return Vec::new();
    }
    panel.search(fast).unwrap_or_default()
}

pub fn learn(x: &Mat, y: &[f64], partition: Option<[&[usize]; 2]>) -> Vec<Witness> {
    search(x, y, false, partition)
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    search(x, y, true, None).into_iter().filter_map(|w| w.expression).collect()
}
