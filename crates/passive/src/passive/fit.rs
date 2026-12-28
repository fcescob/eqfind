use std::cmp::Ordering;
use std::ops::Range;
use std::rc::Rc;

use eqfind_core::linalg::{dot, max_abs, mean, std};

use super::tables::{Characters, Design, Kind, Mode, Response, Table, Wave, argmax_abs};
use crate::support::{Cols, norm};
use crate::tall::Tall;

const COND: f64 = 2e-12;

#[derive(Clone)]
pub(super) struct Block {
    pub words: Rc<[Vec<usize>]>,
    pub frame: Rc<Cols>,
    pub weights: Vec<f64>,
}

impl Block {
    pub(super) fn values(&self, rows: Range<usize>) -> Vec<f64> {
        let mut out = vec![0.; rows.len()];
        self.frame.accumulate(0, &self.weights, rows, &mut out);
        out
    }

    pub(super) fn physical(&self, center: &[f64], scale: &[f64]) -> Vec<f64> {
        let linear = |input: usize| self.words.iter().position(|w| w[..] == [input]).expect("a block lists every input it multiplies");
        let mut out = vec![0.; self.words.len()];
        for (at, (word, &c)) in self.words.iter().zip(&self.weights).enumerate() {
            match word[..] {
                [i] => out[at] = c / scale[i],
                [i, j] => {
                    let a = c / (scale[i] * scale[j]);
                    out[at] = a;
                    out[linear(i)] -= a * center[j];
                    out[linear(j)] -= a * center[i];
                }
                _ => unreachable!("words have one or two inputs"),
            }
        }
        out
    }
}

pub(super) fn ascending(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

pub(super) fn solve(a: &Cols, b: &[f64], work: &mut Tall) -> Option<Vec<f64>> {
    work.load(a).then(|| work.solve(b, a.cols(), COND))
}

pub(super) fn misfit(a: &Cols, c: &[f64], y: &[f64]) -> (Vec<f64>, f64) {
    let mut error = a.combine(0, c);
    error.iter_mut().zip(y).for_each(|(e, t)| *e -= t);
    let size = norm(&error);
    (error, size)
}

pub(super) struct Fit {
    pub blocks: [Block; 2],
    pub table: Rc<Table>,
    pub beta: Vec<f64>,
    pub rates: Vec<f64>,
    pub loss: f64,
}

impl Fit {
    pub(super) fn values(&self, rows: Range<usize>) -> [Vec<f64>; 2] {
        [self.blocks[0].values(rows.clone()), self.blocks[1].values(rows)]
    }

    pub(super) fn exposed(&self, tol: f64) -> bool {
        let n = self.table.rhs().len();
        let [u, v] = self.values(0..n);
        let mut design = Design::default();
        self.table.design(&u, &v, &self.rates, &mut design);
        let (slopes, _) = self.table.jac(&design, &u, &v, &self.rates, &self.beta);
        let (mut weakest, mut strongest) = (None::<f64>, None::<f64>);
        for (block, slope) in self.blocks.iter().zip(&slopes) {
            let gain = norm(slope);
            let mut mass: Vec<(usize, f64)> = Vec::new();
            for (word, &c) in block.words.iter().zip(&block.weights) {
                for &input in word {
                    match mass.iter_mut().find(|entry| entry.0 == input) {
                        Some(entry) => entry.1 += c.abs() * gain,
                        None => mass.push((input, c.abs() * gain)),
                    }
                }
            }
            let mut level: Vec<f64> = mass.iter().map(|entry| entry.1).collect();
            level.sort_by(|a, b| b.total_cmp(a));
            if level.len() < 2 {
                return false;
            }
            weakest = Some(weakest.map_or(level[1], |w| if level[1] < w { level[1] } else { w }));
            strongest = Some(strongest.map_or(level[0], |s| if level[0] > s { level[0] } else { s }));
        }
        matches!((weakest, strongest), (Some(w), Some(s)) if w > tol * s)
    }
}

pub(super) fn fit(blocks: &[Block; 2], table: &Rc<Table>, steps: usize, rates: &[f64]) -> Option<Fit> {
    let y = table.rhs();
    let n = y.len();
    let pivots = [0, 1].map(|b| argmax_abs(&blocks[b].weights));
    let mut weights = [0, 1].map(|b| {
        let w = &blocks[b].weights;
        if rates.is_empty() { w.iter().map(|c| c / w[pivots[b]]).collect::<Vec<f64>>() } else { w.clone() }
    });
    let free = [0, 1].map(|b| (0..weights[b].len()).filter(|&c| c != pivots[b]).collect::<Vec<usize>>());
    let cuts = [free[0].len(), free[0].len() + free[1].len()];
    let mut x: Vec<f64> = free.iter().zip(&weights).flat_map(|(cols, w)| cols.iter().map(|&c| w[c])).chain(rates.iter().copied()).collect();
    let field = |b: usize, weights: &[f64]| -> Vec<f64> {
        let mut out = vec![0.; n];
        blocks[b].frame.accumulate(0, weights, 0..n, &mut out);
        out
    };
    let mut best: Option<(f64, Vec<f64>, Vec<f64>)> = None;
    let (mut work, mut design) = (Tall::new(), Design::default());
    let (mut c, mut error) = (Vec::new(), Vec::new());
    let (mut alpha, mut delta) = (0f64, Vec::<f64>::new());
    for iteration in 0..=steps {
        for b in 0..2 {
            let start = if b == 0 { 0 } else { cuts[0] };
            for (&col, &value) in free[b].iter().zip(&x[start..cuts[b]]) {
                weights[b][col] = value;
            }
        }
        let (u, v) = (field(0, &weights[0]), field(1, &weights[1]));
        table.design(&u, &v, &x[cuts[1]..], &mut design);
        let loss;
        if let Some(solution) = solve(&design.a, y, &mut work) {
            c = solution;
            (error, loss) = misfit(&design.a, &c, y);
        } else {
            best.as_ref()?;
            loss = f64::INFINITY;
        }
        if let Some((reached, at, _)) = &best
            && loss >= *reached
        {
            alpha *= 0.3;
            if alpha < 0.01 {
                break;
            }
            x = at.iter().zip(&delta).map(|(x, d)| x + alpha * d).collect();
            continue;
        }
        best = Some((loss, x.clone(), c.clone()));
        if loss < 5e-16 * (n as f64).sqrt() || iteration == steps {
            break;
        }
        let (slopes, extra) = table.jac(&design, &u, &v, &x[cuts[1]..], &c);
        let linear = design.a.cols();
        for side in 0..2 {
            work.stage_scaled(&blocks[side].frame, &free[side], &slopes[side]);
        }
        for column in &extra {
            work.stage(column);
        }
        if !work.commit() {
            break;
        }
        let against: Vec<f64> = error.iter().map(|e| -e).collect();
        delta = work.solve(&against, linear + x.len(), COND).split_off(linear);
        let peak = max_abs(&delta);
        if !peak.is_finite() || peak < 1e-13 {
            break;
        }
        alpha = 1f64.min(1.5 / peak);
        x.iter_mut().zip(&delta).for_each(|(x, d)| *x += alpha * d);
    }
    let (loss, x, c) = best?;
    let updated = [0, 1].map(|b| {
        let start = if b == 0 { 0 } else { cuts[0] };
        let mut w = weights[b].clone();
        for (&col, &value) in free[b].iter().zip(&x[start..cuts[b]]) {
            w[col] = value;
        }
        Block { words: blocks[b].words.clone(), frame: blocks[b].frame.clone(), weights: w }
    });
    Some(Fit { blocks: updated, table: table.clone(), beta: c, rates: x[cuts[1]..].to_vec(), loss: loss / (n as f64).sqrt() })
}

pub(super) fn characters(blocks: &[Block; 2], response: &Rc<Response>, fraction: bool, each: &mut dyn FnMut(Option<Rc<Fit>>) -> bool) -> bool {
    let n = response.y.len();
    let coords = [blocks[0].values(0..n), blocks[1].values(0..n)];
    let mut tables: Vec<Rc<Table>> = Vec::new();
    let mut starts: Vec<(f64, usize, Vec<f64>)> = Vec::new();
    let (mut work, mut design) = (Tall::new(), Design::default());
    let all = [Kind::Poly, Kind::Trig, Kind::Exp];
    for kinds in all.iter().flat_map(|&p| all.iter().map(move |&q| [p, q])) {
        if kinds == [Kind::Poly, Kind::Poly] {
            continue;
        }
        let table = Rc::new(Table::Characters(Characters { response: response.clone(), kinds, fraction }));
        let mut seeds: Vec<Vec<f64>> = vec![Vec::new()];
        for (kind, z) in kinds.iter().zip(&coords) {
            let options: &[f64] = match kind {
                Kind::Poly => continue,
                Kind::Trig => &[0.15, 0.8, 2.],
                Kind::Exp => &[-0.8, -0.15, 0.15, 0.8],
            };
            let unit = std(z);
            seeds = seeds.iter().flat_map(|seed| options.iter().map(move |o| [seed.as_slice(), &[o / unit]].concat())).collect();
        }
        for rates in seeds {
            table.design(&coords[0], &coords[1], &rates, &mut design);
            if let Some(c) = solve(&design.a, &response.y, &mut work) {
                starts.push((misfit(&design.a, &c, &response.y).1, tables.len(), rates));
            }
        }
        tables.push(table);
    }
    starts.sort_by(|a, b| ascending(a.0, b.0));
    let mut tried = vec![false; tables.len()];
    for (_, table, rates) in &starts {
        if std::mem::replace(&mut tried[*table], true) {
            continue;
        }
        if each(fit(blocks, &tables[*table], 22, rates).map(Rc::new)) {
            return true;
        }
    }
    false
}

pub(super) fn modes(blocks: &[Block; 2], response: &Rc<Response>, each: &mut dyn FnMut(Option<Rc<Fit>>) -> bool) -> bool {
    let n = response.y.len();
    let (a, b) = (std(&blocks[0].values(0..n)), std(&blocks[1].values(0..n)));
    let starts = [
        (Wave::Trig, vec![0., 0., 0., 0.9 / (a * b), 0.]),
        (Wave::Exp, vec![0., 0., 0., 0.4 / (a * b), 0.]),
        (Wave::Exp, vec![0., 0., 0., -0.4 / (a * b), 0.]),
        (Wave::Exp, vec![0., 0., -0.3 / (a * a), 0.6 / (a * b), -0.3 / (b * b)]),
        (Wave::Exp, vec![0., 0., -0.3 / (a * a), -0.6 / (a * b), -0.3 / (b * b)]),
        (Wave::Log, vec![0., 0., 0.5 / (a * a), 0., 0.5 / (b * b)]),
        (Wave::Tanh, vec![0., 0., 0., 0.6 / (a * b), 0., 0.]),
    ];
    let mode = |wave: Wave, width: usize| Rc::new(Table::Mode(Mode { response: response.clone(), wave, width }));
    let mut ranked: Vec<(f64, Wave, Rc<Table>, Vec<f64>)> = Vec::new();
    for (wave, seed) in starts {
        let table = mode(wave, 3);
        if let Some(first) = fit(blocks, &table, 0, &seed) {
            ranked.push((first.loss, wave, table, seed));
        }
    }
    ranked.sort_by(|a, b| ascending(a.0, b.0));
    for (_, wave, table, seed) in ranked.iter().filter(|start| start.0 < 0.35) {
        let fitted = fit(blocks, table, 20, seed).map(Rc::new);
        if each(fitted.clone()) {
            return true;
        }
        if let Some(fitted) = fitted.filter(|f| *wave == Wave::Exp && f.loss < 1e-5)
            && each(fit(&fitted.blocks, &mode(Wave::Exp, 1), 10, &fitted.rates).map(Rc::new))
        {
            return true;
        }
    }
    false
}

pub(super) fn distance(first: &[Vec<f64>; 2], second: &[Vec<f64>; 2]) -> f64 {
    let mut err = 0.;
    for (x, y) in first.iter().zip(second) {
        let (cx, cy) = (mean(x), mean(y));
        let x: Vec<f64> = x.iter().map(|v| v - cx).collect();
        let y: Vec<f64> = y.iter().map(|v| v - cy).collect();
        let slope = dot(&x, &y) / dot(&y, &y);
        let apart: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a - b * slope).collect();
        let value = norm(&apart) / norm(&x);
        if value > err {
            err = value;
        }
    }
    err
}
