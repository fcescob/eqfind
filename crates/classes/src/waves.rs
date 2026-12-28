use std::collections::HashSet;
use std::f64::consts::FRAC_PI_2;

use eqfind_core::iter::combinations;
use eqfind_core::linalg::{max_abs, mean};
use eqfind_core::{Expr, Fun, Mat};
use eqfind_leaf::sort::argsort;
use eqfind_native::libm;
use eqfind_repair::numeric::{cos, sin};

use crate::Failure;
use crate::kernel::{N, folded_relation};
use crate::panel::{Cut, Letters, Panel};
use crate::strata::trim;
use crate::support::{all_nonzero, min_max, short, signature, valid};

fn carriers(panel: &Panel) -> Result<Letters, Failure> {
    let x = panel.x;
    let (n, d) = x.shape();
    let mut letters = panel.letters.clone();
    for (e, v) in panel.symbols.iter().zip(&panel.columns) {
        letters.set(e.sin(), v.iter().map(|v| sin(*v)).collect());
        letters.set(e.cos(), v.iter().map(|v| cos(*v)).collect());
    }
    if !all_nonzero(x.as_slice()) {
        return Ok(letters);
    }
    for f in &panel.cuts {
        let ok: Vec<usize> = (0..n).filter(|&r| f.t[r] != 0.).collect();
        if (ok.len() as f64) < 0.9 * n as f64 {
            continue;
        }
        let m = Mat::from_fn(ok.len(), 1 + d, |r, c| if c == 0 { 1. } else { x[(ok[r], c - 1)].abs().ln() });
        let b: Vec<f64> = ok.iter().map(|&r| f.t[r].abs().ln()).collect();
        let beta = trim(&m, &b)?;
        if !(max_abs(&beta[1..]) < 6.) {
            continue;
        }
        let powers: Vec<i64> = beta[1..].iter().map(|v| v.round_ties_even() as i64).collect();
        if powers.iter().any(|k| *k != 0) {
            let e = monomial(&panel.symbols, &powers);
            if !letters.contains(&e) {
                letters.set(e, monomial_values(x, &powers).into());
            }
        }
    }
    Ok(letters)
}

pub(crate) fn monomial(symbols: &[Expr], powers: &[i64]) -> Expr {
    Expr::product(symbols.iter().zip(powers).filter(|(_, k)| **k != 0).map(|(x, k)| x.powi(*k)))
}

pub(crate) fn monomial_values(x: &Mat, powers: &[i64]) -> Vec<f64> {
    if let [power] = powers {
        let mut out = Vec::new();
        libm::np_power(x.as_slice(), *power as f64, &mut out);
        return out;
    }
    x.row_iter()
        .map(|row| {
            let mut product = libm::pow(row[0], powers[0] as f64);
            for (v, k) in row.iter().zip(powers).skip(1) {
                product *= libm::pow(*v, *k as f64);
            }
            product
        })
        .collect()
}

pub(crate) struct Wave {
    err: f64,
    cut: Cut,
    carrier: Expr,
    power: i64,
    angle: Vec<f64>,
}

pub(crate) fn waves(panel: &Panel) -> Result<Option<Wave>, Failure> {
    let n = panel.y.len();
    let step = FRAC_PI_2 / (n - 1) as f64;
    let mut ideal: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    ideal[n - 1] = FRAC_PI_2;
    let mut best: Option<Wave> = None;
    let unit: [(Expr, crate::panel::Column); 1] = [(Expr::one(), vec![1.; n].into())];
    let carriers = carriers(panel)?;
    let (mut z, mut raised, mut angle, mut sorted) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for (e, v) in unit.iter().chain(carriers.entries()) {
        if !all_nonzero(v) {
            continue;
        }
        for f in &panel.cuts {
            z.clear();
            z.extend(f.t.iter().zip(v.iter()).map(|(t, v)| t / v));
            let peak = max_abs(&z);
            if !(0.98 < peak && peak < 1. + 2e-7) {
                continue;
            }
            let (lo, hi) = min_max(&z);
            let powers: [i64; 2] = if lo < -0.91 && hi > 0.91 {
                [1, 3]
            } else if z.iter().fold(f64::INFINITY, |m, v| m.min(v.abs())) < 0.025 && (lo >= -1e-7 || hi <= 1e-7) {
                [2, 4]
            } else {
                continue;
            };
            z.iter_mut().for_each(|v| *v = v.abs().min(1.));
            for power in powers {
                libm::np_power(&z, 1. / power as f64, &mut raised);
                angle.clear();
                angle.extend(raised.iter().map(|v| v.asin()));
                sorted.clone_from(&angle);
                sorted.sort_by(f64::total_cmp);
                sorted.iter_mut().zip(&ideal).for_each(|(a, i)| *a = (*a - i).abs());
                let err = mean(&sorted);
                if err < 0.18 && best.as_ref().is_none_or(|b| err < b.err) {
                    let folded = angle.iter().map(|a| a.min(FRAC_PI_2 - a)).collect();
                    best = Some(Wave { err, cut: f.clone(), carrier: e.clone(), power, angle: folded });
                }
            }
        }
    }
    Ok(best)
}

enum Name {
    Zero,
    One,
    Whole(Expr),
    Power(usize, i64),
    Sqrt(usize),
    Function(usize, Fun),
    Pair(usize, usize, u8),
    Product(usize, usize),
}

struct Atoms {
    values: Vec<f64>,
    names: Vec<Name>,
    seen: HashSet<Vec<i64>>,
}

impl Atoms {
    fn len(&self) -> usize {
        self.names.len()
    }

    fn add(&mut self, v: &[f64], name: Name) {
        if valid(v)
            && let Some(key) = signature(v)
            && self.seen.insert(key)
        {
            self.values.extend_from_slice(v);
            self.names.push(name);
        }
    }

    fn render(&self, at: usize, symbols: &[Expr]) -> Expr {
        match &self.names[at] {
            Name::Zero => Expr::zero(),
            Name::One => Expr::one(),
            Name::Whole(e) => e.clone(),
            Name::Power(i, k) => symbols[*i].powi(*k),
            Name::Sqrt(i) => symbols[*i].sqrt(),
            Name::Function(i, f) => symbols[*i].apply(*f),
            Name::Pair(i, j, op) => {
                let (a, b) = (&symbols[*i], &symbols[*j]);
                match op {
                    0 => a * b,
                    1 => a + b,
                    2 => a - b,
                    3 => a / b,
                    _ => b / a,
                }
            }
            Name::Product(i, j) => self.render(*i, symbols) * self.render(*j, symbols),
        }
    }
}

fn phase_atoms(panel: &Panel, ix: &[usize]) -> (Atoms, usize) {
    let d = panel.symbols.len();
    let columns: Vec<Vec<f64>> = panel.columns.iter().map(|c| ix.iter().map(|&r| c[r]).collect()).collect();
    let mut atoms = Atoms { values: Vec::with_capacity(1600 * N), names: vec![Name::Zero, Name::One], seen: HashSet::new() };
    atoms.values.extend(std::iter::repeat_n(0., ix.len()));
    atoms.values.extend(std::iter::repeat_n(1., ix.len()));
    atoms.seen.extend(signature(&vec![1.; ix.len()]));
    let mut scratch = Vec::with_capacity(ix.len());
    for (i, v) in columns.iter().enumerate() {
        atoms.add(v, Name::Whole(panel.symbols[i].clone()));
    }
    for (i, v) in columns.iter().enumerate() {
        for k in [2, 3, -1] {
            libm::np_power(v, k as f64, &mut scratch);
            atoms.add(&scratch, Name::Power(i, k));
        }
        scratch.clear();
        scratch.extend(v.iter().map(|v| v.sqrt()));
        atoms.add(&scratch, Name::Sqrt(i));
        for (g, f) in [(f64::ln as fn(f64) -> f64, Fun::Log), (sin, Fun::Sin), (cos, Fun::Cos), (f64::exp, Fun::Exp)] {
            scratch.clear();
            scratch.extend(v.iter().map(|v| g(*v)));
            atoms.add(&scratch, Name::Function(i, f));
        }
    }
    for pair in combinations(d, 2) {
        let (i, j) = (pair[0], pair[1]);
        let (u, v) = (&columns[i], &columns[j]);
        let joins: [fn(f64, f64) -> f64; 5] = [|u, v| u * v, |u, v| u + v, |u, v| u - v, |u, v| u / v, |u, v| v / u];
        for (op, join) in joins.into_iter().enumerate() {
            scratch.clear();
            scratch.extend(u.iter().zip(v).map(|(u, v)| join(*u, *v)));
            atoms.add(&scratch, Name::Pair(i, j, op as u8));
        }
    }
    for (e, v) in panel.letters.entries() {
        if atoms.len() >= 192 {
            break;
        }
        scratch.clear();
        scratch.extend(ix.iter().map(|&r| v[r]));
        atoms.add(&scratch, Name::Whole(e.clone()));
    }
    let base = atoms.len();
    let rows = ix.len();
    'products: for i in 2..base {
        for j in i + 1..base {
            scratch.clear();
            scratch.extend((0..rows).map(|r| atoms.values[i * rows + r] * atoms.values[j * rows + r]));
            atoms.add(&scratch, Name::Product(i, j));
            if atoms.len() >= 1600 {
                break 'products;
            }
        }
    }
    let compact = atoms.len().min(160);
    (atoms, compact)
}

fn quiet_rows(panel: &Panel, angle: &[f64]) -> Vec<usize> {
    let x = panel.x;
    let peaks: Vec<f64> = panel.columns.iter().map(|c| max_abs(c)).collect();
    let size: Vec<f64> = x
        .row_iter()
        .zip(angle)
        .map(|(row, angle)| {
            let mut total = 0.;
            for (v, peak) in row.iter().zip(&peaks) {
                let u = v / peak;
                total += u * u;
            }
            let penalty = if *angle < 0.03 || row.contains(&0.) { 10. } else { 0. };
            total.sqrt() + penalty
        })
        .collect();
    argsort(&size).into_iter().take(N).map(|i| i as usize).collect()
}

fn table(panel: &Panel, wave: &Wave) -> (Atoms, Vec<f64>, usize) {
    let ix = quiet_rows(panel, &wave.angle);
    let (atoms, compact) = phase_atoms(panel, &ix);
    let target = ix.iter().map(|&r| wave.angle[r]).collect();
    (atoms, target, compact)
}

pub(crate) fn phase(panel: &mut Panel, wave: &Wave) -> Result<(), Failure> {
    let (atoms, target, compact) = table(panel, wave);
    let Some(out) = folded_relation(&atoms.values, &target, atoms.len(), compact) else { return Ok(()) };
    let decode = |word: &[f64]| -> Result<Expr, Failure> {
        let (op, gain) = (word[2] as u8, word[3]);
        let (a, b) = (atoms.render(word[0] as usize, &panel.symbols), atoms.render(word[1] as usize, &panel.symbols));
        let a = if op == 0 {
            a
        } else {
            let joined = match if op <= 4 { op } else { [1, 3, 4, 2][usize::from((op - 5) / 2)] } {
                1 => a * b,
                2 => a / b,
                3 => a + b,
                _ => a - b,
            };
            match op {
                0..=4 => joined,
                op if op % 2 == 1 => joined.sin(),
                _ => joined.cos(),
            }
        };
        Ok(short(gain)? * a)
    };
    let phase = decode(&out[..4])? + decode(&out[4..])?;
    for wave_form in [phase.sin(), phase.cos()] {
        let z = &wave.carrier * wave_form.powi(wave.power);
        for v in [z.clone(), -z] {
            panel.offer(&wave.cut.lift(&v));
            if panel.limit < 1e-11 {
                return Ok(());
            }
        }
    }
    Ok(())
}
