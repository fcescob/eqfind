use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, dot, lstsq, max_abs, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

#[derive(Clone, Copy, PartialEq)]
enum Gate {
    Ratio(usize, usize, usize),
    Response,
}

const ONE: Gate = Gate::Ratio(0, 0, 0);

#[derive(Clone, Copy, PartialEq)]
struct Term {
    pair: usize,
    gate: Gate,
}

struct Bank<'a> {
    y: &'a [f64],
    size: f64,
    pairs: Vec<(usize, usize)>,
    p: Mat,
    squares: Mat,
    poles: Vec<(usize, f64, Vec<f64>)>,
}

fn magnitude(v: &[f64]) -> f64 {
    median(&v.iter().map(|t| t.abs()).collect::<Vec<_>>())
}

fn standardize(v: &mut [f64]) -> bool {
    let center = mean(v);
    for t in &mut *v {
        *t -= center;
    }
    let scale = norm(v);
    if scale < 1e-10 {
        return false;
    }
    for t in v {
        *t /= scale;
    }
    true
}

const MAX_POLES: usize = 6;

fn product(d: usize, a: usize, b: usize) -> usize {
    let j = a.max(b);
    d + j * (j - 1) / 2 + a.min(b)
}

impl<'a> Bank<'a> {
    fn new(x: &Mat, y: &'a [f64], size: f64) -> Self {
        let d = x.cols();
        let mut pairs: Vec<_> = (0..=d).map(|j| (0, j)).collect();
        let mut poles = Vec::new();
        let mut p = Mat::filled((d + 1) * (d + 2) / 2, y.len(), 1.);
        for j in 1..=d {
            let axis = p.row_mut(j);
            for (v, row) in axis.iter_mut().zip(x.row_iter()) {
                *v = row[j - 1];
            }
            if axis.iter().all(|v| v.abs() > 1e-20) {
                let m = magnitude(axis);
                let mut log: Vec<_> = axis.iter().map(|v| (m / v.abs()).ln().clamp(-6., 6.)).collect();
                if standardize(&mut log) {
                    poles.push((j, m, log));
                }
            }
            for k in 1..=j {
                for i in 0..y.len() {
                    p[(pairs.len(), i)] = p[(j, i)] * p[(k, i)];
                }
                pairs.push((j, k));
            }
        }
        let squares = Mat::from_fn(p.rows(), p.cols(), |j, i| p[(j, i)].powi(2));
        Self { y, size, pairs, p, squares, poles }
    }

    fn scores(&self, residual: &[f64], upper: bool) -> Vec<(f64, usize)> {
        let m = magnitude(residual);
        if m == 0. {
            return Vec::new();
        }
        let floor = if upper { 0. } else { -3. };
        let mut tail: Vec<_> = residual.iter().map(|t| (t.abs() / m).ln().clamp(floor, 4.)).collect();
        if !standardize(&mut tail) {
            return Vec::new();
        }
        let mut scores: Vec<_> = self.poles.iter().enumerate().map(|(k, (_, _, l))| (dot(l, &tail), k)).collect();
        scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        scores
    }

    fn screen(&self, residual: &[f64], active: &mut Vec<usize>) {
        let floor = 4. / (self.y.len() as f64).sqrt();
        for (score, k) in self.scores(residual, true) {
            if active.len() == MAX_POLES || score <= floor {
                break;
            }
            if !active.contains(&k) {
                active.push(k);
            }
        }
    }

    fn extensions(&self, d: usize, raw: &[f64], active: &[usize]) -> Vec<Gate> {
        let scores = self.scores(raw, false);
        let sigma = 1. / (raw.len() as f64).sqrt();
        let mut top = Vec::new();
        let mut strong = Vec::new();
        for &(s, k) in scores.iter().rev().take(6) {
            if -s < 1.5 * sigma {
                break;
            }
            let j = self.poles[k].0;
            top.push(j);
            if -s > 3. * sigma {
                strong.push(j);
                for &h in &strong {
                    top.push(product(d, j, h));
                }
            }
        }
        let mut bottoms = vec![0];
        for &(s, k) in &scores {
            if s < 2. * sigma || bottoms.len() > 2 {
                break;
            }
            if active.contains(&k) {
                bottoms.push(self.poles[k].0);
            }
        }
        if bottoms.len() == 3 {
            bottoms.push(product(d, bottoms[1], bottoms[2]));
        }
        top.into_iter().flat_map(|j| bottoms.iter().map(move |&h| Gate::Ratio(j, h, 0))).collect()
    }

    fn gate(&self, g: Gate, i: usize) -> f64 {
        match g {
            Gate::Ratio(a, b, c) => self.p[(a, i)] / (self.p[(b, i)] * self.p[(c, i)]),
            Gate::Response => self.y[i],
        }
    }

    fn expression(&self, term: Term) -> Expr {
        let axis = |j| if j == 0 { Expr::one() } else { Expr::sym(j - 1) };
        let atom = |k: usize| {
            let (a, b) = self.pairs[k];
            axis(a) * axis(b)
        };
        let t = atom(term.pair);
        match term.gate {
            Gate::Response => t,
            Gate::Ratio(k, i, j) => t * atom(k) / (atom(i) * atom(j)),
        }
    }

    fn accept(&self, x: &Mat, pivot: Term, support: &[Term], gains: &[f64]) -> Option<Expr> {
        let cols = Columns::new(x);
        for snap in [true, false] {
            let part = |den| {
                Expr::sum(support.iter().zip(gains).filter_map(|(&term, &c)| {
                    if (term.gate == Gate::Response) != den {
                        return None;
                    }
                    let coeff = if snap
                        && let Some(q) = limit_denominator(c, 1024)
                        && (q.to_f64() - c).abs() <= 1e-11 * c.abs()
                    {
                        Expr::num(Num::Rat(q))
                    } else {
                        Expr::float(c)
                    };
                    Some(coeff * self.expression(term))
                }))
            };
            let law = part(false) / (self.expression(pivot) - part(true));
            if let Some(pred) = predict(&law, &cols)
                && pred.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * self.size)
                && fvu(&pred, self.y).is_some_and(|e| e < 1e-22)
            {
                return Some(law);
            }
        }
        None
    }
}

struct Dictionary {
    gates: Vec<Gate>,
    weighted: Mat,
    lengths: Mat,
}

impl Dictionary {
    fn new(bank: &Bank, w: &[f64], gates: Vec<Gate>) -> Self {
        let weighted = Mat::from_fn(w.len(), gates.len(), |i, j| w[i] * bank.gate(gates[j], i));
        let lengths = bank.squares.matmul(&Mat::from_fn(w.len(), gates.len(), |i, j| weighted[(i, j)].powi(2)));
        Self { gates, weighted, lengths }
    }

    fn best(&self, bank: &Bank, r: &[f64], pivot: Term, best: &mut (f64, Term)) {
        let dots = bank.p.matmul(&Mat::from_fn(r.len(), self.gates.len(), |i, j| r[i] * self.weighted[(i, j)]));
        for (pair, row) in dots.row_iter().enumerate() {
            for (j, (&value, &length)) in row.iter().zip(self.lengths.row(pair)).enumerate() {
                let (mut a, mut len) = (value, length);
                let (u, v) = bank.pairs[pair];
                if pivot.pair == 0 && self.gates[j] == Gate::Response && u == v && u != 0 {
                    let shift = self.lengths[(u, j)] / self.lengths[(0, j)];
                    a -= shift * dots[(0, j)];
                    len -= shift * self.lengths[(u, j)];
                }
                if a * a > best.0 * len && len > 0. {
                    let term = Term { pair, gate: self.gates[j] };
                    if term != pivot {
                        *best = (a * a / len, term);
                    }
                }
            }
        }
    }

    fn pivots(&self, b: &Bank, d: usize) -> Vec<usize> {
        let mut probes: Vec<_> = (0..=d).collect();
        let mut hints = b.scores(b.y, false);
        hints.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        for (i, &(_, j)) in hints.iter().take(6).enumerate() {
            for &(_, k) in &hints[..=i] {
                probes.push(product(d, b.poles[j].0, b.poles[k].0));
            }
        }
        let cross = b.p.matmul(&Mat::from_fn(b.y.len(), probes.len(), |i, j| self.weighted[(i, 0)] * self.weighted[(i, 1)] * b.p[(probes[j], i)]));
        let mut scores = vec![0f64; b.p.rows()];
        for (k, row) in cross.row_iter().enumerate() {
            for (&j, &v) in probes.iter().zip(row) {
                for (n, h) in [(j, k), (k, j)] {
                    let corr = v * v / (self.lengths[(n, 0)] * self.lengths[(h, 1)]);
                    scores[h] = scores[h].max(corr);
                }
            }
        }
        let mut ids = Vec::new();
        for range in [1..d + 1, d + 1..scores.len()] {
            let mut candidates: Vec<_> = range.filter(|&j| scores[j] > 0.08).collect();
            candidates.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            ids.extend(candidates.into_iter().take(3));
        }
        if scores[0] > 0.06 {
            ids.insert(0, 0);
        }
        ids
    }
}

struct Chart {
    w: Vec<f64>,
    dict: Dictionary,
    active: Vec<usize>,
}

impl Chart {
    fn new(b: &Bank, d: usize, active: Vec<usize>, implicit: bool) -> Self {
        let mut gates = vec![ONE];
        let mut w: Vec<_> = b.y.iter().map(|t| if implicit { b.size / t.hypot(b.size) } else { 1. }).collect();
        if implicit {
            gates.push(Gate::Response);
        } else {
            for (i, &id) in active.iter().enumerate() {
                let (j, m, _) = b.poles[id];
                for (t, v) in w.iter_mut().zip(b.p.row(j)) {
                    *t *= (1.5 * v.abs() / m).min(1.);
                }
                gates.push(Gate::Ratio(0, j, 0));
                for (h, &k) in active[..=i].iter().enumerate() {
                    if h < i {
                        for &l in &active[..h] {
                            gates.push(Gate::Ratio(0, product(d, j, b.poles[k].0), b.poles[l].0));
                        }
                    }
                    gates.push(Gate::Ratio(0, j, b.poles[k].0));
                }
            }
            for (t, y) in w.iter_mut().zip(b.y) {
                *t = t.min(3. * b.size / y.abs());
            }
        }
        let dict = Dictionary::new(b, &w, gates);
        Self { w, dict, active }
    }

    fn fit(&self, b: &Bank, support: &[Term], rhs: &[f64]) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut a = Mat::from_fn(rhs.len(), support.len(), |i, j| {
            let t = support[j];
            self.w[i] * b.p[(t.pair, i)] * b.gate(t.gate, i)
        });
        let scales = a.col_norms();
        for row in a.as_mut_slice().chunks_exact_mut(support.len()) {
            for (v, scale) in row.iter_mut().zip(&scales) {
                *v /= scale;
            }
        }
        let fit = lstsq(&a, rhs, Some(1e-11)).ok()?;
        if fit.rank != support.len() {
            return None;
        }
        let residual = a.row_iter().zip(rhs).map(|(row, t)| t - dot(row, &fit.x)).collect();
        Some((residual, fit.x, scales))
    }
}

fn pursue(x: &Mat, bank: &Bank, chart: &mut Chart, pivot: Term) -> Option<Expr> {
    let implicit = chart.dict.gates.contains(&Gate::Response);
    let mut support = Vec::new();
    loop {
        let rhs: Vec<_> = chart.w.iter().zip(bank.y).zip(bank.p.row(pivot.pair)).map(|((w, y), p)| w * y * p).collect();
        let energy = dot(&rhs, &rhs);
        let r = if support.is_empty() {
            rhs
        } else {
            let (r, mut coefficients, mut scales) = chart.fit(bank, &support, &rhs)?;
            if dot(&r, &r) < 1e-20 * energy {
                let floor = 1e-11 * energy.sqrt();
                let mut gains = coefficients.iter();
                support.retain(|_| gains.next().unwrap().abs() > floor);
                if support.iter().all(|t| t.gate == Gate::Response) {
                    return None;
                }
                if support.len() < coefficients.len() {
                    (_, coefficients, scales) = chart.fit(bank, &support, &rhs)?;
                }
                for (c, s) in coefficients.iter_mut().zip(scales) {
                    *c /= s;
                }
                return bank.accept(x, pivot, &support, &coefficients);
            }
            r
        };
        if support.len() >= 16 {
            return None;
        }
        let remaining = dot(&r, &r);
        let mut best = (0., pivot);
        if !implicit {
            let raw: Vec<_> = r.iter().zip(&chart.w).map(|(t, w)| t / w).collect();
            if !support.is_empty() && chart.active.len() < MAX_POLES {
                let before = chart.active.len();
                bank.screen(&raw, &mut chart.active);
                if chart.active.len() != before {
                    *chart = Chart::new(bank, x.cols(), std::mem::take(&mut chart.active), false);
                    continue;
                }
            }
            chart.dict.best(bank, &r, pivot, &mut best);
            if best.0 < 0.14 * remaining {
                let gates = bank.extensions(x.cols(), &raw, &chart.active);
                if !gates.is_empty() {
                    Dictionary::new(bank, &chart.w, gates).best(bank, &r, pivot, &mut best);
                }
            }
        } else {
            chart.dict.best(bank, &r, pivot, &mut best);
        }
        if best.0 <= (20. / bank.y.len() as f64).max(0.06) * remaining {
            return None;
        }
        support.push(best.1);
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(11..=64).contains(&x.cols()) || y.len() != x.rows() || y.len() < 96 || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let size = magnitude(y);
    if !(1e-40..1e40).contains(&size) || max_abs(y) > 1e40 || max_abs(x.as_slice()) > 1e20 {
        return None;
    }
    let bank = Bank::new(x, y, size);
    let mut active = Vec::new();
    bank.screen(y, &mut active);
    let pivot = Term { pair: 0, gate: Gate::Response };
    let mut chart = Chart::new(&bank, x.cols(), active, false);
    if let Some(law) = pursue(x, &bank, &mut chart, pivot) {
        return Some(law);
    }
    let mut implicit = Chart::new(&bank, x.cols(), Vec::new(), true);
    for pair in implicit.dict.pivots(&bank, x.cols()) {
        let pivot = Term { pair, gate: Gate::Response };
        if let Some(law) = pursue(x, &bank, &mut implicit, pivot) {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64, n: usize, d: usize, span: f64) -> Mat {
        Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-span, span, n * d))
    }

    #[test]
    fn sparse_fractions_extrapolate_with_unseen_distractors() {
        let x = draw(129, 384, 57, 1.3);
        let train = Columns::new(&x);
        let test = Columns::new(&draw(51, 192, 57, 2.7));
        for s in [
            "2*x13*x40/x19-0.8*x3*x26*x42/x36+x9*x14*x5-1.6*x24+0.7341*x28*x17",
            "-1.45*x56/(x7*x25)+x3*x18/x36+0.9743*x43-0.53*x14*x29+x13/x25",
            "(x8*x30-0.9367*x2+0.5*x45)/(x20+0.35*x38)",
            "(x28+1.5*x33)/(x5*x47-0.4*x19*x40)",
            "(x3*x15+0.625*x42*x18)/(x16*x10-0.125*x5*x50)",
            "(x4+0.25)/(x12/2+x10*x29+x30*0.3)",
            "2*x7*x5*x27*x49-x25*x16*x35+x3*x19",
        ] {
            let law = parse(s).unwrap();
            let got = propose(&x, &train.eval(&law)).unwrap_or_else(|| panic!("no proposal for {s}"));
            let y = test.eval(&law);
            let pred = predict(&got, &test).unwrap();
            assert!(fvu(&pred, &y).unwrap() < 1e-22, "{s}: {got}");
        }
    }

    #[test]
    fn clearing_poles_never_waives_a_signed_observation() {
        let x = draw(488, 300, 41, 1.);
        let mut y = Columns::new(&x).eval(&parse("x31*x14/x20+x12/x29-0.5*x8").unwrap());
        let i = (0..y.len()).max_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        y[i] *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}
