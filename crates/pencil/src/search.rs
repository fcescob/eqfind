use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use eqfind_core::constants::coefficient;
use eqfind_core::linalg::{argmax, max_abs, ptp, std as deviation};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_lift::Dictionary;
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use crate::backgrounds::{Plan, Trimmer, plans};
use crate::basis::Basis;
use crate::products::Bank;
use crate::qr::{Cols, Pivoted};
use crate::refit::refit;
use crate::support::{axpy, column_norm, column_norm_pairwise, combine, dot, minimum, norm, unique_rows};

const ATTEMPTS: usize = 20;

struct Lift {
    nuisance: Pivoted,
    block: Pivoted,
    divisor: Vec<f64>,
}

impl Lift {
    fn new(m: &Cols, h: &[&[f64]], w: &[f64], weighted_residual: &[f64]) -> Lift {
        let (n, width) = (m.rows(), m.cols());
        let mut squares = Vec::new();
        let mut length = |col: &[f64], single: bool| if single { column_norm_pairwise(col, &mut squares) } else { column_norm(col) };
        let nuisance = if h.is_empty() {
            Pivoted::empty(n)
        } else {
            let mut a = Cols::zeros(n, h.len() * width);
            let single = h.len() * width == 1;
            for (k, atom) in h.iter().enumerate() {
                let weighted: Vec<f64> = w.iter().zip(*atom).map(|(x, y)| x * y).collect();
                for (c, basis) in m.columns().enumerate() {
                    let col = a.col_mut(k * width + c);
                    col.iter_mut().zip(&weighted).zip(basis).for_each(|((o, v), b)| *o = v * b);
                    let scale = length(col, single);
                    if scale > 0. {
                        col.iter_mut().for_each(|v| *v /= scale);
                    }
                }
            }
            Pivoted::new(a)
        };
        let mut block = Cols::zeros(n, width);
        let mut divisor = Vec::with_capacity(width);
        for (c, basis) in m.columns().enumerate() {
            let col = block.col_mut(c);
            col.iter_mut().zip(weighted_residual).zip(basis).for_each(|((o, v), b)| *o = v * b);
            let scale = length(col, width == 1);
            let scale = if scale == 0. { 1. } else { scale };
            col.iter_mut().for_each(|v| *v /= scale);
            divisor.push(scale);
        }
        nuisance.remove_columns(&mut block);
        Lift { nuisance, block: Pivoted::new(block), divisor }
    }
}

enum Frame<'a> {
    Lifted(&'a Lift),
    Null { nuisance: Pivoted, signal: Vec<f64> },
}

impl Frame<'_> {
    fn annihilate(&self, v: &mut [f64]) {
        match self {
            Frame::Lifted(lift) => {
                lift.nuisance.remove(v);
                lift.block.remove(v);
            }
            Frame::Null { nuisance, signal } => {
                nuisance.remove(v);
                for _ in 0..2 {
                    axpy(-dot(signal, v), signal, v);
                }
            }
        }
    }

    fn project(&self, v: &mut [f64]) {
        match self {
            Frame::Lifted(lift) => {
                lift.block.rotate(v);
                v[lift.block.rank..].fill(0.);
                lift.block.restore(v);
            }
            Frame::Null { signal, .. } => {
                let along = dot(signal, v);
                v.iter_mut().zip(signal).for_each(|(o, s)| *o = s * along);
            }
        }
    }
}

type BasisKey = (usize, usize, usize);

struct Table<'a> {
    y: &'a [f64],
    columns: Columns,
    variables: Vec<Expr>,
    dictionary: Dictionary,
    bank: Mat,
    scales: Vec<f64>,
    xscale: Vec<f64>,
    unit: Cols,
    target: Vec<f64>,
    yscale: f64,
    probes: [Vec<f64>; 3],
    core: usize,
    unary: usize,
    mixed: usize,
    bases: Mutex<HashMap<BasisKey, Arc<OnceLock<Arc<Basis>>>>>,
    screen: OnceLock<Bank>,
}

impl Table<'_> {
    fn feature(&self, row: usize) -> Expr {
        if row == 0 { Expr::one() } else { self.dictionary.atom(row - 1) }
    }

    fn basis(&self, key: BasisKey) -> Arc<Basis> {
        let slot = {
            let mut bases = self.bases.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            bases.entry(key).or_default().clone()
        };
        slot.get_or_init(|| Arc::new(Basis::new(&self.unit, key.0, key.1, key.2))).clone()
    }

    fn replay(&self, atoms: &[Expr], beta: &[f64], numerator: &Expr, gain: f64, terms: &[Expr], q: &[f64]) -> Option<Expr> {
        let magnitudes: Vec<f64> = q.iter().map(|v| v.abs()).collect();
        let pivot = q[argmax(&magnitudes)];
        let coefficients: Vec<f64> = beta.iter().copied().chain(std::iter::once(gain / pivot)).chain(q.iter().map(|v| v / pivot)).collect();
        if !coefficients.iter().all(|c| c.is_finite()) || gain == 0. {
            return None;
        }
        let floating: Vec<Expr> = coefficients.iter().map(|&c| Expr::float(c)).collect();
        let snapped: Vec<Expr> = coefficients.iter().zip(&floating).map(|(&c, f)| coefficient(c).unwrap_or_else(|| f.clone())).collect();
        let variants = if snapped != floating { vec![snapped, floating] } else { vec![floating] };
        let scale = max_abs(self.y);
        let actual: Vec<f64> = self.y.iter().map(|v| v / scale).collect();
        let spread = deviation(&actual);
        for values in variants {
            let background = Expr::sum(values.iter().zip(atoms).map(|(c, t)| c * t));
            let denominator = Expr::sum(values[beta.len() + 1..].iter().zip(terms).map(|(c, t)| c * t));
            let expr = background + &values[beta.len()] * numerator / denominator;
            if expr.has_special() {
                continue;
            }
            let pred = self.columns.eval(&expr);
            if !pred.iter().all(|v| v.is_finite()) {
                continue;
            }
            let agrees = pred.iter().zip(self.y).zip(&actual).all(|((&p, &v), &a)| {
                let signed = p.is_sign_negative() == v.is_sign_negative() || v == 0.;
                let tolerance = 2e-8 * minimum(a.abs(), spread) + 2e-11 * spread;
                signed && (p / scale - a).abs() <= tolerance
            });
            if agrees {
                return Some(expr);
            }
        }
        None
    }

    fn attempt(&self, plan: &Plan) -> Option<Expr> {
        let n = self.target.len();
        let h: Vec<&[f64]> = plan.ids.iter().map(|&i| self.bank.row(i)).collect();
        let mut fitted = vec![0.; n];
        combine(h.iter().copied(), &plan.beta, &mut fitted);
        let residual: Vec<f64> = self.target.iter().zip(&fitted).map(|(t, f)| t - f).collect();
        let mut w = Vec::new();
        Trimmer::default().trim(&residual, &mut w);
        let weighted_residual: Vec<f64> = w.iter().zip(&residual).map(|(a, b)| a * b).collect();
        let strength = norm(&weighted_residual);
        let level = norm(&w.iter().zip(&self.target).map(|(a, b)| a * b).collect::<Vec<_>>());
        if strength <= 1e-14 * level {
            return None;
        }
        let tolerance = {
            let t = 5e-7 + 1e-13 * level / strength;
            if t < 1e-3 { t } else { 1e-3 }
        };

        let mut slot = None;
        let mut missing = usize::MAX;
        for degree in [3, 2, 1] {
            let basis = self.basis((plan.width, degree, plan.window));
            let lift = Lift::new(&basis.m, &h, &w, &weighted_residual);
            missing = basis.m.cols() - lift.block.rank;
            slot = Some((basis, lift));
            if missing <= 1 {
                break;
            }
        }
        let (basis, lift) = slot?;
        if missing > 1 {
            return None;
        }

        let mut null = None;
        let frame = if missing == 1 {
            let mut rhs: Vec<f64> = lift.block.r_column(lift.block.cols() - 1).iter().map(|v| -v).collect();
            let mut z = lift.block.backsolve(&mut rhs, 1.);
            z.iter_mut().zip(&lift.divisor).for_each(|(v, d)| *v /= d);
            let mut weighted_q = vec![0.; n];
            combine(basis.m.columns(), &z, &mut weighted_q);
            weighted_q.iter_mut().zip(&w).for_each(|(v, x)| *v *= x);
            let mut lifted = Cols::zeros(n, h.len());
            for (col, atom) in lifted.columns_mut().zip(&h) {
                col.iter_mut().zip(&weighted_q).zip(*atom).for_each(|((o, v), a)| *o = v * a);
            }
            let nuisance = if h.is_empty() { Pivoted::empty(n) } else { Pivoted::new(lifted) };
            let mut signal: Vec<f64> = weighted_q.iter().zip(&residual).map(|(a, b)| a * b).collect();
            nuisance.remove(&mut signal);
            let length = norm(&signal);
            if length == 0. || !length.is_finite() {
                return None;
            }
            signal.iter_mut().for_each(|v| *v /= length);
            null = Some(z);
            Frame::Null { nuisance, signal }
        } else {
            Frame::Lifted(&lift)
        };

        let mut groups = vec![(0, self.core)];
        if plan.ids.is_empty() || (plan.best && strength < 0.25 * level) {
            groups.extend([(self.core, self.unary), (self.mixed, self.bank.rows())]);
        }
        let annihilator = |probe: &[f64]| {
            let mut v = probe.to_vec();
            frame.annihilate(&mut v);
            v.iter_mut().zip(&w).for_each(|(o, x)| *o *= x);
            v
        };
        let (first, second) = (annihilator(&self.probes[0]), annihilator(&self.probes[1]));
        let mut signal = self.probes[2].clone();
        frame.project(&mut signal);
        signal.iter_mut().zip(&w).for_each(|(o, x)| *o *= tolerance * x);

        let screen = self.screen.get_or_init(|| Bank::new(&self.bank));
        let mut found = None;
        let mut attempts = 0;
        let mut numerator = vec![0.; n];
        let mut scratch = vec![0.; n];
        screen.products(&self.bank, &groups, &first, &second, &signal, &mut |a, b| {
            for ((o, x), y) in numerator.iter_mut().zip(self.bank.row(a)).zip(self.bank.row(b)) {
                *o = x * y;
            }
            let mut z = match &null {
                Some(z) => z.clone(),
                None => {
                    scratch.iter_mut().zip(&w).zip(&numerator).for_each(|((o, x), v)| *o = x * v);
                    lift.block.rotate(&mut scratch);
                    let mut z = lift.block.backsolve(&mut scratch[..lift.block.rank], 0.);
                    z.iter_mut().zip(&lift.divisor).for_each(|(v, d)| *v /= d);
                    z
                }
            };
            let weights = basis.transform.backsolve(&mut z, 0.);
            if let Some(fit) = refit(&basis.raw, &weights, &residual, &h, &w, &numerator, missing == 1) {
                let q: Vec<f64> =
                    fit.support.iter().zip(&fit.q).map(|(&j, &v)| v / basis.scale[j] / basis.words[j].iter().fold(1., |p, &k| p * self.xscale[k])).collect();
                let terms: Vec<Expr> = fit.support.iter().map(|&j| Expr::product(basis.words[j].iter().map(|&k| self.variables[k].clone()))).collect();
                let (mut atoms, mut coefficients) = (Vec::new(), Vec::new());
                for (k, &id) in plan.ids.iter().enumerate() {
                    let total = plan.beta[k] + fit.delta[k];
                    if total.abs() > 2e-14 {
                        atoms.push(self.feature(id));
                        coefficients.push(total * self.yscale / self.scales[id]);
                    }
                }
                let gain = fit.gain * (self.yscale / (self.scales[a] * self.scales[b]));
                let product = self.feature(a) * self.feature(b);
                found = self.replay(&atoms, &coefficients, &product, gain, &terms, &q);
            }
            attempts += 1;
            found.is_some() || attempts >= ATTEMPTS
        });
        found
    }
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    let d = x.cols();
    let axes: Vec<usize> = (0..d).filter(|&j| ptp(&x.col(j)) != 0.).collect();
    if axes.is_empty() || ptp(y) == 0. {
        return Vec::new();
    }
    let mut rows = unique_rows(x);
    if rows.len() < 24 {
        return Vec::new();
    }
    if rows.len() > 512 {
        rows = Generator::new(913).choice_from(&rows, 512, false);
    }
    let n = rows.len();
    let yscale = max_abs(y);
    let target: Vec<f64> = rows.iter().map(|&i| y[i] / yscale).collect();
    let distinct = Mat::from_fn(n, axes.len(), |t, j| x[(rows[t], axes[j])]);
    let variables: Vec<Expr> = axes.iter().map(|&j| Expr::sym(j)).collect();
    let positive: Vec<bool> = axes.iter().map(|&j| x.col_iter(j).all(|v| v > 0.)).collect();
    let dictionary = Dictionary::new(&distinct, &variables, &positive);

    let atoms = dictionary.len();
    let mut bank = Mat::zeros(1 + atoms, n);
    bank.row_mut(0).fill(1.);
    bank.as_mut_slice()[n..].copy_from_slice(dictionary.values.as_slice());
    let mut scales = Vec::with_capacity(1 + atoms);
    for i in 0..=atoms {
        let row = bank.row_mut(i);
        let peak = max_abs(row);
        if !peak.is_finite() || peak == 0. {
            row.fill(0.);
            scales.push(1.);
        } else {
            row.iter_mut().for_each(|v| *v /= peak);
            scales.push(peak);
        }
    }
    let core = 1 + 9 * axes.len();
    let unary = 1 + dictionary.unary;
    let mixed = 1 + dictionary.layout().len();
    let xscale = scales[1..=axes.len()].to_vec();
    let mut unit = Cols::zeros(n, axes.len());
    for (j, col) in unit.columns_mut().enumerate() {
        col.iter_mut().enumerate().for_each(|(t, v)| *v = distinct[(t, j)] / xscale[j]);
    }
    let stream = Generator::new(167).standard_normal_vec(3 * n);
    let probes = std::array::from_fn(|c| (0..n).map(|t| stream[3 * t + c]).collect());

    let table = Table {
        y,
        columns: Columns::new(x),
        variables,
        dictionary,
        bank,
        scales,
        xscale,
        unit,
        target,
        yscale,
        probes,
        core,
        unary,
        mixed,
        bases: Mutex::new(HashMap::new()),
        screen: OnceLock::new(),
    };
    let plans = plans(&table.bank, &table.target, table.unary, axes.len());
    plans.par_iter().find_map_first(|plan| table.attempt(plan)).into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(n: usize, law: impl Fn(f64, f64) -> f64) -> (Mat, Vec<f64>) {
        let mut seed = 0x853C49E6748FEA9Bu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            0.5 + 2.5 * ((seed >> 11) as f64 / (1u64 << 53) as f64)
        };
        let x = Mat::from_fn(n, 2, |_, _| next());
        let y = (0..n).map(|t| law(x[(t, 0)], x[(t, 1)])).collect();
        (x, y)
    }

    #[test]
    fn finds_a_quotient() {
        let (x, y) = table(96, |a, b| a / (1. + b));
        let found = propose(&x, &y);
        assert_eq!(found.len(), 1);
        let expected = Expr::sym(0) / (Expr::sym(1) + 1);
        for t in 0..96 {
            let (got, want) = (found[0].eval_at(x.row(t)), expected.eval_at(x.row(t)));
            assert!((got - want).abs() <= 1e-12 * want.abs());
        }
    }

    #[test]
    fn abstains_on_degenerate_tables() {
        let (x, y) = table(96, |a, b| a / (1. + b));
        assert!(propose(&x, &vec![2.; 96]).is_empty());
        assert!(propose(&Mat::filled(96, 2, 1.5), &y).is_empty());
        assert!(propose(&x.slice_rows(0, 20), &y[..20]).is_empty());
        let nan = vec![f64::NAN; 96];
        assert!(propose(&x, &nan).is_empty());
        let mut broken = y.clone();
        broken[7] = f64::INFINITY;
        assert!(propose(&x, &broken).is_empty());
        let mut holes = x.clone();
        holes[(3, 1)] = f64::NAN;
        holes[(40, 0)] = f64::NEG_INFINITY;
        assert!(propose(&holes, &y).is_empty());
    }
}
