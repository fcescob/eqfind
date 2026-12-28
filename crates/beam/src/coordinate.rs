use std::collections::HashSet;

use eqfind_core::constants::coefficient;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{QrFactor, dot, ptp, qr};
use eqfind_core::{Expr, Mat};
use eqfind_lift::Dictionary;
use eqfind_npyrand::Generator;

use crate::kernel::{dots, length, reject, subtract};
use crate::power::power_graphs;
use crate::sparsify::{Fit, Frame, column_lengths};
use crate::supports::{Bank, supports};

const PANEL: usize = 160;

pub(crate) fn number(value: f64, exact: bool) -> Expr {
    exact.then(|| coefficient(value)).flatten().unwrap_or_else(|| Expr::float(value))
}

fn monomial(symbols: &[Expr], word: &[usize]) -> Expr {
    Expr::product(word.iter().map(|&k| symbols[k].clone()))
}

fn power(columns: &[Vec<f64>], word: &[usize], rows: usize) -> Vec<f64> {
    let mut out = vec![1.; rows];
    for &j in word {
        out.iter_mut().zip(&columns[j]).for_each(|(v, x)| *v *= x);
    }
    out
}

struct Extension {
    values: Mat,
    pairs: Vec<Vec<usize>>,
    gated: Vec<usize>,
    words: Vec<Vec<usize>>,
}

struct Atoms<'a> {
    dictionary: &'a Dictionary,
    extension: Option<Extension>,
    symbols: &'a [Expr],
}

impl<'a> Atoms<'a> {
    fn new(dictionary: &'a Dictionary, columns: &[Vec<f64>], symbols: &'a [Expr], degree: usize) -> Atoms<'a> {
        let d = symbols.len();
        let rows = dictionary.values.cols();
        let extension = (2..=7).contains(&d).then(|| {
            let pairs = combinations_with_replacement(d, 2);
            let gated: Vec<usize> = (2 * d..9 * d).collect();
            let words: Vec<Vec<usize>> = (degree + 1..5).flat_map(|k| combinations_with_replacement(d, k)).collect();
            let mut values = Mat::zeros(pairs.len() * gated.len() + words.len(), rows);
            let mut at = 0;
            for pair in &pairs {
                let envelope = power(columns, pair, rows);
                for &id in &gated {
                    let atom = dictionary.values.row(id);
                    values.row_mut(at).iter_mut().zip(&envelope).zip(atom).for_each(|((v, e), a)| *v = e * a);
                    at += 1;
                }
            }
            for word in &words {
                values.row_mut(at).copy_from_slice(&power(columns, word, rows));
                at += 1;
            }
            Extension { values, pairs, gated, words }
        });
        Atoms { dictionary, extension, symbols }
    }

    fn len(&self) -> usize {
        self.dictionary.len() + self.extension.as_ref().map_or(0, |e| e.values.rows())
    }

    fn row(&self, index: usize) -> &[f64] {
        let offset = self.dictionary.len();
        match &self.extension {
            Some(extension) if index >= offset => extension.values.row(index - offset),
            _ => self.dictionary.values.row(index),
        }
    }

    fn atom(&self, index: usize) -> Expr {
        let offset = self.dictionary.len();
        let Some(extension) = self.extension.as_ref().filter(|_| index >= offset) else {
            return self.dictionary.atom(index);
        };
        let end = extension.pairs.len() * extension.gated.len();
        let local = index - offset;
        if local >= end {
            return monomial(self.symbols, &extension.words[local - end]);
        }
        let pair = &extension.pairs[local / extension.gated.len()];
        &self.symbols[pair[0]] * &self.symbols[pair[1]] * self.dictionary.atom(extension.gated[local % extension.gated.len()])
    }
}

#[derive(Clone, Copy, Debug)]
enum Link {
    Identity,
    Reciprocal,
    Exp(i64),
    Root(i64),
    Square(i64),
    Sin,
    Cos,
    Log,
}

impl Link {
    fn inverse(self, z: Expr) -> Expr {
        match self {
            Link::Identity => z,
            Link::Reciprocal => z.recip(),
            Link::Exp(sign) => sign * z.exp(),
            Link::Root(sign) => sign * z.sqrt(),
            Link::Square(sign) => sign * &z * &z,
            Link::Sin => z.sin(),
            Link::Cos => z.cos(),
            Link::Log => z.log(),
        }
    }
}

fn links(y: &[f64]) -> Vec<(Vec<f64>, Link)> {
    let map = |f: &dyn Fn(f64) -> f64| -> Vec<f64> { y.iter().map(|v| f(*v)).collect() };
    let mut out = vec![(y.to_vec(), Link::Identity)];
    let lo = y.iter().fold(f64::INFINITY, |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.min(*v) });
    let hi = y.iter().fold(f64::NEG_INFINITY, |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.max(*v) });
    if y.iter().all(|v| *v != 0.) {
        out.push((map(&|v| 1. / v), Link::Reciprocal));
    }
    if lo > 0. || hi < 0. {
        let sign = if lo > 0. { 1 } else { -1 };
        out.push((map(&|v| v.abs().ln()), Link::Exp(sign)));
        out.push((map(&|v| v * v), Link::Root(sign)));
        out.push((map(&|v| v.abs().sqrt()), Link::Square(sign)));
    }
    if lo >= -1. && hi <= 1. {
        out.push((map(&f64::asin), Link::Sin));
        out.push((map(&f64::acos), Link::Cos));
    }
    let reach = if hi.abs() > lo.abs() { hi.abs() } else { lo.abs() };
    if reach < 60. {
        out.push((map(&f64::exp), Link::Log));
    }
    out
}

struct Prepared {
    index: Vec<usize>,
    scale: Vec<f64>,
    wobble: Vec<f64>,
    loose: Vec<f64>,
}

const BATCH: usize = 64;

fn prepare(atoms: &Atoms, basis: &[&[f64]]) -> Prepared {
    let unit = f64::EPSILON / 2.;
    let (n, k) = (basis.first().map_or(0, |b| b.len()) as f64, basis.len() as f64);
    let energy_bound = unit * (n * (1. + 2. * k.sqrt()) + k);
    let product_bound = unit * (n + 4. * k + 16.);
    let mut out = Prepared { index: Vec::new(), scale: Vec::new(), wobble: Vec::new(), loose: Vec::new() };
    let mut shadow = vec![0.; BATCH * basis.len()];
    let all: Vec<usize> = (0..atoms.len()).collect();
    let mut explicit = Vec::new();
    for batch in all.chunks(BATCH) {
        let rows: Vec<&[f64]> = batch.iter().map(|&i| atoms.row(i)).collect();
        let shadow = &mut shadow[..rows.len() * basis.len()];
        dots(&rows, basis, shadow);
        for ((&i, row), along) in batch.iter().zip(&rows).zip(shadow.chunks_exact(basis.len())) {
            let energy = dot(row, row);
            let size = energy.sqrt();
            if !(size.is_finite() && size > 0.) {
                continue;
            }
            let outside = energy - dot(along, along);
            let (scale, loose) = if outside > 1e-4 * energy {
                (outside.sqrt(), 0.51 * energy_bound * energy / outside)
            } else {
                explicit.clear();
                explicit.extend_from_slice(row);
                subtract(&mut explicit, along, basis);
                (length(&explicit), 0.)
            };
            if scale > 1e-8 * size {
                out.index.push(i);
                out.scale.push(scale);
                out.wobble.push(product_bound * size / scale);
                out.loose.push(loose);
            }
        }
    }
    out
}

struct Fractions {
    count: usize,
    scale: Vec<f64>,
    u: Mat,
    r: Mat,
    screen: Option<Vec<f64>>,
}

impl Fractions {
    fn plan(y: &[f64], base: &[&[f64]], words: &[&Vec<usize>], basis: &[&[f64]]) -> Option<Fractions> {
        let n = y.len();
        let count = words.iter().filter(|w| w.len() <= 2).count();
        if n <= words.len() + count + 5 {
            return None;
        }
        let mut denominator: Vec<Vec<f64>> = base[..count].iter().map(|c| c.iter().zip(y).map(|(v, t)| t * v).collect()).collect();
        let scale = column_lengths(&denominator);
        if !scale.iter().all(|s| *s > 0. && s.is_finite()) {
            return None;
        }
        for (column, s) in denominator.iter_mut().zip(&scale) {
            column.iter_mut().for_each(|v| *v /= s);
            reject(column, basis);
        }
        let (q, r) = qr(&Mat::from_cols(&denominator));
        let least = (0..count).map(|j| r[(j, j)].abs()).fold(f64::INFINITY, |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.min(v) });
        if least < 1e-9 {
            return None;
        }
        let u = q.t();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut screen: Vec<f64> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let inside: Vec<&[f64]> = u.row_iter().collect();
        for _ in 0..2 {
            reject(&mut screen, basis);
            reject(&mut screen, &inside);
        }
        let size = length(&screen);
        let screen = (size > 1e-6).then(|| screen.iter().map(|v| v / size).collect());
        Some(Fractions { count, scale, u, r, screen })
    }
}

struct Panel<'a> {
    y: &'a [f64],
    symbols: &'a [Expr],
    words: Vec<&'a Vec<usize>>,
    base: Vec<&'a [f64]>,
    frame: &'a Frame,
    atoms: &'a Atoms<'a>,
    index: Vec<usize>,
}

impl Panel<'_> {
    fn feature(&self, j: usize, extra: &[usize]) -> Expr {
        match self.words.get(j) {
            Some(word) => monomial(self.symbols, word),
            None => self.atoms.atom(extra[j - self.words.len()]),
        }
    }

    fn fractions(&self, plan: &Fractions, bank: &mut Bank, screened: Option<&[f64]>, emit: &mut dyn FnMut(Expr) -> bool) -> bool {
        let count = plan.count;
        let spanning: Vec<&[f64]> = plan.u.row_iter().collect();
        let mut inside = vec![0.; count];
        let mut found = 0;
        for i in 0..bank.len() {
            if screened.is_some_and(|s| !(s[i].abs() <= 1.5e-4 + bank.slack(i))) {
                continue;
            }
            dots(&spanning, &[&bank.unit(i)], &mut inside);
            if !(length(&inside) > 1. - 1e-10) {
                continue;
            }
            found += 1;
            if found > 5 {
                break;
            }
            let atom = self.index[i];
            let raw = self.atoms.row(atom);
            let mut along = vec![0.; count];
            dots(&spanning, &[raw], &mut along);
            let mut weights = vec![0.; count];
            for j in (0..count).rev() {
                let row = plan.r.row(j);
                weights[j] = (along[j] - dot(&row[j + 1..], &weights[j + 1..])) / row[j];
            }
            weights.iter_mut().zip(&plan.scale).for_each(|(w, s)| *w /= s);
            if !weights.iter().all(|w| w.is_finite()) || weights.iter().all(|w| *w == 0.) {
                continue;
            }
            let impact: Vec<f64> = weights.iter().zip(&plan.scale).map(|(w, s)| w.abs() * s).collect();
            let largest = impact.iter().fold(0f64, |m, v| m.max(*v));
            weights.iter_mut().zip(&impact).for_each(|(w, v)| {
                if *v < 1e-10 * largest {
                    *w = 0.;
                }
            });
            let mut pivot = weights[0];
            for w in &weights {
                if w.abs() > pivot.abs() {
                    pivot = *w;
                }
            }
            weights.iter_mut().for_each(|w| *w /= pivot);
            let mut rhs = vec![0.; self.y.len()];
            for (column, w) in self.base[..count].iter().zip(&weights) {
                rhs.iter_mut().zip(*column).for_each(|(t, v)| *t += v * w);
            }
            rhs.iter_mut().zip(self.y).for_each(|(t, v)| *t *= v);
            let Some(Fit { ids, weights: beta, loss }) = self.frame.sparsify(&[raw], &rhs) else { continue };
            if loss > 1e-12 || !beta.iter().all(|b| b.is_finite()) || ids.len() > 12 {
                continue;
            }
            let branch = |columns: &mut dyn Iterator<Item = (usize, f64)>| {
                Expr::sum(columns.filter(|(_, b)| *b != 0.).map(|(j, b)| number(b, true) * self.feature(j, &[atom])))
            };
            let numerator = branch(&mut ids.iter().copied().zip(beta.iter().copied()));
            let denominator = branch(&mut weights.iter().copied().enumerate());
            if emit(numerator / denominator) {
                return true;
            }
        }
        false
    }
}

fn coordinate(x: &Mat, y: &[f64], symbols: &[Expr], terms: &[Vec<usize>], emit: &mut dyn FnMut(Expr) -> bool) -> bool {
    let n = x.rows();
    let columns = x.columns();
    let design: Vec<Vec<f64>> = terms.iter().map(|word| power(&columns, word, n)).collect();
    let norms = column_lengths(&design);
    let mut keep: Vec<usize> = (0..terms.len()).filter(|&j| norms[j].is_finite() && norms[j] > 0.).collect();
    let (scaled, q, r) = loop {
        let scaled = Mat::from_fn(n, keep.len(), |i, c| design[keep[c]][i] / norms[keep[c]]);
        let factor = QrFactor::new(&scaled);
        let r = factor.r();
        let active: Vec<bool> = (0..keep.len()).map(|c| r[(c, c)].abs() > 1e-8).collect();
        if active.iter().all(|a| *a) {
            break (scaled, factor.q(), r);
        }
        keep = keep.into_iter().zip(active).filter(|(_, a)| *a).map(|(j, _)| j).collect();
    };
    let positive: Vec<bool> = columns.iter().map(|c| c.iter().all(|v| *v >= 0.)).collect();
    let dictionary = Dictionary::new(x, symbols, &positive);
    if power_graphs(&columns, y, symbols, &dictionary, emit) {
        return true;
    }
    let frame = Frame::new(scaled, keep.iter().map(|&j| norms[j]).collect(), &q, r);
    let atoms = Atoms::new(&dictionary, &columns, symbols, terms.last().map_or(0, Vec::len));
    let basis = frame.basis();
    let Prepared { index, scale, wobble, loose } = prepare(&atoms, &basis);
    if index.is_empty() {
        return false;
    }
    let rows: Vec<&[f64]> = index.iter().map(|&i| atoms.row(i)).collect();
    let panel = Panel {
        y,
        symbols,
        words: keep.iter().map(|&j| &terms[j]).collect(),
        base: keep.iter().map(|&j| design[j].as_slice()).collect(),
        frame: &frame,
        atoms: &atoms,
        index,
    };
    let mut bank = Bank::raw(rows, &scale, wobble, loose, basis.clone());

    struct Target {
        link: Link,
        values: Vec<f64>,
        unit: Option<Vec<f64>>,
    }
    let mut targets: Vec<Target> = Vec::new();
    for (values, link) in links(y) {
        let norm = length(&values);
        if !(0. < norm && norm < 1e90) || ptp(&values) < 1e-10 * norm {
            continue;
        }
        let mut residual = values.clone();
        reject(&mut residual, &basis);
        let scale = length(&residual);
        let unit = (!(scale < 1e-11 * norm)).then(|| residual.iter().map(|v| v / scale).collect());
        targets.push(Target { link, values, unit });
    }
    let plan = Fractions::plan(y, &panel.base, &panel.words, &basis);

    let mut directions: Vec<Vec<f64>> = Vec::new();
    let screen = plan.as_ref().and_then(|p| p.screen.as_ref());
    directions.extend(screen.cloned());
    directions.extend(targets.iter().filter_map(|t| t.unit.as_ref()).map(|unit| bank.clean(unit)));
    let views: Vec<&[f64]> = directions.iter().map(Vec::as_slice).collect();
    let mut products = bank.times(&views).into_iter();
    let screened = screen.map(|_| products.next().expect("one product per direction"));

    if let Some(plan) = &plan
        && panel.fractions(plan, &mut bank, screened.as_deref(), emit)
    {
        return true;
    }
    let free = n - panel.words.len();
    for target in &targets {
        let found = match &target.unit {
            None => vec![(Vec::new(), 0.)],
            Some(unit) => supports(&mut bank, unit, products.next().expect("one product per direction"), free),
        };
        for (support, _) in found {
            let chosen: Vec<usize> = support.iter().map(|&b| panel.index[b]).collect();
            let extra: Vec<&[f64]> = chosen.iter().map(|&i| panel.atoms.row(i)).collect();
            let Some(Fit { ids, weights, loss }) = panel.frame.sparsify(&extra, &target.values) else { continue };
            if ids.len() > 16 || !weights.iter().all(|w| w.is_finite()) || loss > 0.25 {
                continue;
            }
            let exact = loss < 1e-17;
            let parts = ids.iter().zip(&weights).map(|(&j, &w)| number(w, exact) * panel.feature(j, &chosen));
            if emit(target.link.inverse(Expr::sum(parts))) {
                return true;
            }
        }
    }
    false
}

pub fn propose(x: &Mat, y: &[f64], sink: &mut dyn FnMut(Expr) -> bool) -> bool {
    if y.is_empty() {
        return false;
    }
    let (panel, response);
    let (x, y) = if y.len() > PANEL {
        let rows = Generator::new(3498).choice(y.len(), PANEL, false);
        panel = x.select_rows(&rows);
        response = rows.iter().map(|&i| y[i]).collect::<Vec<f64>>();
        (&panel, response.as_slice())
    } else {
        (x, y)
    };
    let axes: Vec<usize> = (0..x.cols()).filter(|&j| ptp(&x.col(j)) != 0.).collect();
    if axes.is_empty() || ptp(y) == 0. {
        return false;
    }
    let cap = 70.min(x.rows() / 2);
    let mut terms: Vec<Vec<usize>> = vec![Vec::new()];
    for degree in 1..5 {
        let block = combinations_with_replacement(axes.len(), degree);
        if terms.len() + block.len() > cap {
            break;
        }
        terms.extend(block);
    }
    let symbols: Vec<Expr> = axes.iter().map(|&j| Expr::sym(j)).collect();
    #[allow(clippy::mutable_key_type)]
    let mut seen: HashSet<Expr> = HashSet::new();
    coordinate(&x.select_cols(&axes), y, &symbols, &terms, &mut |expr| seen.insert(expr.clone()) && sink(expr))
}
