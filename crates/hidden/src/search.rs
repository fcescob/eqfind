use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{LinAlgError, argmax, lstsq, max_abs, norm, pairwise_sum, svd};
use rayon::prelude::*;

use crate::bank::{Bank, Key, Word};
use crate::qr::{Cols, Factor, axpy, dot};
use crate::support::{argsort, average, column_mean, column_norm, column_norm_in_row_order, comb, distinct, power, quantile};

pub(crate) type Verdict<T> = Option<Result<T, LinAlgError>>;

pub(crate) type Pair = (Vec<usize>, Vec<f64>);

pub(crate) struct Recovered {
    pub bypass: Pair,
    pub numerator: Pair,
    pub denominator: Pair,
    pub transmission: Vec<f64>,
}

pub(crate) struct Candidate<'a> {
    pub order: usize,
    pub carriers: &'a [usize],
    pub recovered: Recovered,
    pub coupled: bool,
}

pub(crate) type Judge<'a, T> = dyn Fn(Candidate) -> Verdict<T> + Sync + 'a;

fn products(a: &Cols, degree: usize) -> Cols {
    let words = combinations_with_replacement(a.cols, degree);
    let mut out = Cols::with_capacity(a.rows, words.len());
    for word in words {
        let start = out.data.len();
        out.push(a.col(word[0]).iter().copied());
        for &i in &word[1..] {
            out.data[start..].iter_mut().zip(a.col(i)).for_each(|(v, x)| *v *= x);
        }
    }
    out
}

fn pairs(a: &Cols, b: &Cols) -> Cols {
    let mut out = Cols::with_capacity(a.rows, a.cols * b.cols);
    for left in a.columns() {
        for right in b.columns() {
            out.push(left.iter().zip(right).map(|(x, y)| x * y));
        }
    }
    out
}

fn weigh(mut a: Cols, w: &[f64]) -> Cols {
    for column in a.columns_mut() {
        column.iter_mut().zip(w).for_each(|(v, w)| *v *= w);
    }
    a
}

fn times(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

fn pursuit(data: &[f64], n: usize, y: &[f64], count: usize, weight: Option<&[f64]>, penalty: Option<&[f64]>) -> Vec<usize> {
    let (weighted, target);
    let (data, y) = match weight {
        Some(w) => {
            let mut scaled = Vec::with_capacity(data.len());
            for column in data.chunks_exact(n.max(1)) {
                let start = scaled.len();
                scaled.extend(column.iter().zip(w).map(|(v, w)| v * w));
                let size = column_norm(&scaled[start..]);
                if size > 0. {
                    scaled[start..].iter_mut().for_each(|v| *v /= size);
                }
            }
            weighted = scaled;
            target = times(w, y);
            (&weighted[..], &target[..])
        }
        None => (data, y),
    };
    let tolerance = 1e-11 * norm(y);
    let mut residual = y.to_vec();
    let mut directions: Vec<f64> = Vec::with_capacity(count * n);
    let mut ids = Vec::new();
    let mut score = vec![0.; data.len() / n.max(1)];
    let mut along = vec![0.; n];
    if score.is_empty() {
        return ids;
    }
    for _ in 0..count {
        for (s, column) in score.iter_mut().zip(data.chunks_exact(n)) {
            *s = dot(&residual, column).abs();
        }
        if let Some(penalty) = penalty {
            score.iter_mut().zip(penalty).for_each(|(s, p)| *s *= p);
        }
        for &i in &ids {
            score[i] = 0.;
        }
        let i = argmax(&score);
        if score[i] <= tolerance {
            break;
        }
        let column = &data[i * n..(i + 1) * n];
        along.fill(0.);
        for direction in directions.chunks_exact(n) {
            axpy(dot(direction, column), direction, &mut along);
        }
        let v: Vec<f64> = column.iter().zip(&along).map(|(c, a)| c - a).collect();
        let size = norm(&v);
        if size < 1e-11 {
            break;
        }
        directions.extend(v.iter().map(|x| x / size));
        let step = dot(&v, &residual) / (size * size);
        residual.iter_mut().zip(&v).for_each(|(r, v)| *r -= step * v);
        ids.push(i);
    }
    ids
}

struct Span {
    norms: Vec<f64>,
    factor: Factor,
    u: Cols,
}

impl Span {
    fn new(mut matrix: Cols, parent: Option<&Span>) -> Span {
        let norms = matrix.norms();
        for (column, &size) in matrix.columns_mut().zip(&norms) {
            if size > 0. {
                column.iter_mut().for_each(|v| *v /= size);
            }
        }
        if let Some(parent) = parent {
            matrix.remove(&parent.u);
        }
        let factor = Factor::new(matrix, 2e-10);
        let u = factor.q();
        Span { norms, factor, u }
    }

    fn rank(&self) -> usize {
        self.u.cols
    }

    fn remove(&self, mut a: Cols) -> Cols {
        a.remove(&self.u);
        a
    }

    fn solve(&self, y: &[f64]) -> Option<Vec<f64>> {
        if self.rank() != self.norms.len() {
            return None;
        }
        let solution = self.factor.solve_upper(self.rank(), &self.u.tmatvec(y));
        let mut b = vec![0.; self.rank()];
        for (&p, s) in self.factor.perm().iter().zip(solution) {
            b[p] = s / self.norms[p];
        }
        Some(b)
    }
}

fn kernel(projected: Cols, limit: usize) -> Result<Vec<Vec<f64>>, LinAlgError> {
    let factor = Factor::new(projected, -1.);
    let rank = factor.rank(1e-9);
    let (perm, cols) = (factor.perm(), factor.cols());
    let mut out = Vec::new();
    if rank < cols && (0..rank).any(|i| factor.r(i, i) == 0.) {
        return Err(LinAlgError::Singular);
    }
    for j in rank..(rank + 6).min(cols) {
        let rhs: Vec<f64> = (0..rank).map(|i| -factor.r(i, j)).collect();
        let mut v = vec![0.; cols];
        v[perm[j]] = 1.;
        for (&p, s) in perm.iter().zip(factor.solve_upper(rank, &rhs)) {
            v[p] = s;
        }
        let peak = max_abs(&v);
        v.iter_mut().filter(|x| x.abs() < 1e-7 * peak).for_each(|x| *x = 0.);
        if v.iter().filter(|x| **x != 0.).count() <= limit {
            out.push(v);
        }
    }
    Ok(out)
}

fn gauge(v: &[f64], scales: impl Iterator<Item = f64>) -> Vec<f64> {
    let peak = max_abs(v);
    let v: Vec<f64> = v.iter().map(|&x| if x.abs() < 1e-7 * peak { 0. } else { x }).collect();
    let c: Vec<f64> = v.iter().zip(scales).map(|(x, s)| x / s).collect();
    let magnitude: Vec<f64> = c.iter().map(|x| x.abs()).collect();
    let pivot = if c[0] != 0. { c[0] } else { c[argmax(&magnitude)] };
    v.iter().map(|x| x / pivot).collect()
}

pub(crate) fn decode(bank: &Bank, panel: &[usize], target: &[f64]) -> Result<Option<Pair>, LinAlgError> {
    let size = norm(target);
    let mut pursued = None;
    for attempt in 0..2 {
        let ids: &[usize] = if attempt == 0 { panel } else { pursued.insert(pursuit(bank.data(), bank.n, target, 20.min(target.len() / 3), None, None)) };
        let coef = lstsq(&bank.gather(ids).to_mat(), target, Some(1e-10))?.x;
        let significant: Vec<usize> = ids.iter().zip(&coef).filter(|(_, c)| c.abs() > 1e-7 * size).map(|(&i, _)| i).collect();
        if significant.is_empty() || significant.len() > 14 {
            continue;
        }
        let columns = bank.gather(&significant);
        let b = lstsq(&columns.to_mat(), target, Some(1e-11))?.x;
        let miss: Vec<f64> = columns.matvec(&b).iter().zip(target).map(|(fit, t)| fit - t).collect();
        if norm(&miss) < 2e-7 * size {
            return Ok(Some(significant.into_iter().zip(b).filter(|(_, b)| b.abs() > 1e-9 * size).unzip()));
        }
    }
    Ok(None)
}

struct Screens {
    robust: Vec<usize>,
    raw: Vec<usize>,
    anchors: Vec<usize>,
    ranked: Vec<usize>,
}

struct Envelopes {
    path: Vec<usize>,
    short: Vec<usize>,
    wide: Option<(Vec<usize>, Vec<usize>)>,
}

struct Panel<'a> {
    order: usize,
    ranked: Vec<usize>,
    q: &'a [usize],
    p: &'a [usize],
    offsets: Vec<usize>,
}

const DIRECT: usize = 2;
const PANELS: usize = 10;
const TASKS: usize = DIRECT + PANELS + 4;

pub(crate) struct Search<'a> {
    bank: &'a Bank,
    t: &'a [f64],
    weights: [Vec<f64>; 3],
    powers: [Vec<f64>; 4],
    core: &'a [usize],
    settled: AtomicUsize,
    screens: OnceLock<Screens>,
    envelopes: OnceLock<Envelopes>,
    pilots: [OnceLock<Result<Vec<usize>, LinAlgError>>; 2],
    squares: [OnceLock<Option<Cols>>; 2],
}

impl<'a> Search<'a> {
    pub fn new(bank: &'a Bank, t: &'a [f64]) -> Search<'a> {
        let n = t.len();
        let trim: Vec<f64> = t.iter().map(|v| 1. / v.abs().max(1.)).collect();
        let weights = [trim.clone(), power(&trim, 2), power(&trim, 3)];
        let powers = [power(t, 0), t.to_vec(), power(t, 2), power(t, 3)];
        let core: &[usize] = if bank.poly.len() < n / 3 { &bank.poly } else { &bank.diagonal[..bank.diagonal.len().min(n / 3)] };
        Search {
            bank,
            t,
            weights,
            powers,
            core,
            settled: AtomicUsize::new(usize::MAX),
            screens: OnceLock::new(),
            envelopes: OnceLock::new(),
            pilots: [OnceLock::new(), OnceLock::new()],
            squares: [OnceLock::new(), OnceLock::new()],
        }
    }

    fn trim(&self) -> &[f64] {
        &self.weights[0]
    }

    fn overtaken(&self, task: usize) -> bool {
        self.settled.load(Ordering::Relaxed) < task
    }

    pub fn run<T: Send>(&self, judge: &Judge<T>) -> Verdict<T> {
        for task in 0..DIRECT {
            let verdict = self.direct(task, judge);
            if verdict.is_some() {
                return verdict;
            }
        }
        (0..TASKS - DIRECT).into_par_iter().find_map_first(|later| {
            let task = DIRECT + later;
            if self.overtaken(task) {
                return None;
            }
            let verdict = if task < DIRECT + PANELS { self.screened(task, judge) } else { self.coupled(task, judge) };
            if verdict.is_some() {
                self.settled.fetch_min(task, Ordering::Relaxed);
            }
            verdict
        })
    }

    fn direct<T: Send>(&self, task: usize, judge: &Judge<T>) -> Verdict<T> {
        let bank = self.bank;
        let affine: Vec<usize> = bank.poly.iter().copied().filter(|&i| bank.keys[i].word.len() <= 1).collect();
        for order in 2..=task + 2 {
            if comb(affine.len() + 2 * order - 1, 2 * order).saturating_add(bank.poly.len() + 8) > self.t.len() {
                return None;
            }
        }
        let order = task + 2;
        let powers = products(&bank.gather(&affine), 2 * order);
        self.contract(task, order, &bank.poly, &bank.poly, &[], &[Vec::new()], Some(powers), judge)
    }

    fn screens(&self) -> &Screens {
        self.screens.get_or_init(|| {
            let (bank, n) = (self.bank, self.t.len());
            let robust = pursuit(bank.data(), n, self.t, 20.min(n / 3), Some(self.trim()), None);
            let raw = pursuit(bank.data(), n, self.t, 12.min(n / 3), None, None);
            let anchors = distinct(robust.iter().take(7).chain(raw.iter().take(5)).copied());
            let ranked = distinct(anchors.iter().copied().chain(bank.exchanges(&anchors)).chain(robust.iter().copied()).chain(raw.iter().copied()));
            Screens { robust, raw, anchors, ranked }
        })
    }

    fn envelopes(&self) -> &Envelopes {
        self.envelopes.get_or_init(|| {
            let (bank, t, trim) = (self.bank, self.t, self.trim());
            let n = t.len();
            let anchors = &self.screens().anchors;
            let ids = &bank.envelopes;
            let squared = &self.weights[1];
            let total = pairwise_sum(squared);
            let mut simple = Vec::with_capacity(ids.len() * n);
            for &i in ids {
                let column = bank.col(i);
                let center = pairwise_sum(&times(column, squared)) / total;
                simple.extend(column.iter().map(|v| v - center));
            }
            let center = average(t, squared);
            let centered: Vec<f64> = t.iter().map(|v| v - center).collect();
            let path: Vec<usize> = pursuit(&simple, n, &centered, 12, Some(trim), None).into_iter().map(|i| ids[i]).collect();
            let head = &path[..path.len().min(6)];
            let short = distinct(head.iter().copied().chain(bank.exchanges(head)).chain(anchors.iter().copied()).chain(path.iter().copied()));
            let wide = (path.len() >= 2).then(|| {
                let ids = &bank.rich[1..];
                let centre = |i: usize| -> (Vec<f64>, f64) {
                    let column = bank.col(i);
                    let mean = column_mean(column);
                    let centred: Vec<f64> = column.iter().map(|v| v - mean).collect();
                    let size = column_norm(&centred);
                    (centred, size)
                };
                let probes: Vec<(Vec<f64>, f64)> = ids.iter().map(|&i| centre(i)).collect();
                let near: Vec<Vec<usize>> = path
                    .iter()
                    .take(5)
                    .map(|&i| {
                        let (direction, size) = centre(i);
                        let scores: Vec<f64> = probes.iter().map(|(probe, other)| dot(&direction, probe).abs() / (size * other)).collect();
                        let descending: Vec<f64> = scores.iter().map(|s| -s).collect();
                        argsort(&descending).into_iter().take(3).filter(|&k| ids[k] != i && scores[k] > 0.96).map(|k| ids[k]).collect()
                    })
                    .collect();
                let wide =
                    distinct(path.iter().take(2).copied().chain(near.iter().take(2).filter_map(|ns| ns.last().copied())).chain(path.iter().skip(2).copied()));
                let offsets = distinct(near.iter().skip(2).flatten().copied().chain(anchors.iter().copied()));
                (wide, offsets)
            });
            Envelopes { path, short, wide }
        })
    }

    fn pilot(&self, order: usize) -> Result<&[usize], LinAlgError> {
        let slot = &self.pilots[usize::from(order == 1)];
        let found = slot.get_or_init(|| {
            let (bank, t) = (self.bank, self.t);
            let n = t.len();
            let weight = &self.weights[order - 1];
            let coarse = &bank.direct[..bank.direct.len().min(n / 2)];
            let space = Span::new(weigh(bank.gather(coarse), weight), None);
            let q = bank.gather(self.core);
            let block = space.remove(weigh(q.clone(), &times(&self.powers[order], weight)));
            let vt = svd(&block.to_mat())?.vt;
            if vt.rows() == 0 {
                return Ok(Vec::new());
            }
            let pole = q.matvec(vt.row(vt.rows() - 1));
            let value: Vec<f64> = t.iter().zip(&pole).map(|(t, p)| t * if order == 3 { p.cbrt() } else { *p }).collect();
            let magnitude: Vec<f64> = value.iter().map(|v| v.abs()).collect();
            let scale = quantile(&magnitude, 0.75);
            if scale == 0. {
                return Ok(Vec::new());
            }
            let weights: Vec<f64> = magnitude.iter().map(|m| scale / if m.is_nan() || scale.is_nan() { f64::NAN } else { m.max(scale) }).collect();
            Ok(pursuit(bank.data(), n, &value, 12, Some(&weights), Some(&bank.penalty)))
        });
        found.as_deref().map_err(|e| *e)
    }

    fn panel(&self, task: usize) -> Result<Option<Panel<'a>>, LinAlgError> {
        let bank = self.bank;
        let core = self.core;
        let screens = self.screens();
        if screens.ranked.is_empty() {
            return Ok(None);
        }
        let (ranked, anchors) = (&screens.ranked, &screens.anchors);
        let plain = |order, ranked: &[usize], q, p| Panel { order, ranked: ranked.to_vec(), q, p, offsets: anchors.clone() };
        let rich: &[usize] = &bank.rich;
        Ok(Some(match task - DIRECT {
            0 => plain(2, ranked, core, &[]),
            1 => plain(3, ranked, core, &[]),
            2 => plain(2, &screens.robust, core, core),
            3 => plain(2, ranked, rich, &[]),
            4 => plain(2, &self.envelopes().short, core, &[]),
            5 => plain(2, &self.envelopes().path, core, core),
            6 => match &self.envelopes().wide {
                Some((wide, offsets)) => Panel { order: 2, ranked: wide.clone(), q: core, p: core, offsets: offsets.clone() },
                None => return Ok(None),
            },
            other => {
                let order = if other == 7 { 3 } else { 1 };
                let pilot = self.pilot(order)?;
                let gates = pilot.iter().take(5).filter_map(|&i| bank.find(&Key { gate: bank.keys[i].gate, word: Word::default() }));
                let offsets = distinct(gates.chain(anchors.iter().copied()));
                let wider = |tail: &[usize]| distinct(pilot.iter().chain(ranked).chain(tail).copied());
                match other {
                    7 => Panel { order, ranked: distinct(pilot.iter().take(6).chain(ranked).copied()), q: core, p: &[], offsets },
                    8 => Panel { order, ranked: wider(&bank.envelopes), q: core, p: &[], offsets },
                    _ => Panel { order, ranked: wider(&bank.direct), q: rich, p: &[], offsets },
                }
            }
        }))
    }

    fn screened<T: Send>(&self, task: usize, judge: &Judge<T>) -> Verdict<T> {
        let panel = match self.panel(task) {
            Ok(panel) => panel?,
            Err(error) => return Some(Err(error)),
        };
        let Panel { order, ranked, q, p, offsets } = panel;
        let n = self.t.len();
        if ranked.is_empty() || q.len() >= n / 2 {
            return None;
        }
        let (rows, alphabet, numerators) = (n as i64, q.len() as i64, p.len().max(1));
        let budget = (rows - alphabet - 8).min((rows / 2).max(rows - 7 * alphabet - 12));
        let mut width = 0;
        while budget >= 1 && comb(width + order, order).saturating_mul(numerators) <= budget as usize {
            width += 1;
        }
        if width < 2 {
            return None;
        }
        let f = &ranked[..width.min(ranked.len())];
        let room = rows - 8 - (comb(f.len() + order - 1, order) * numerators) as i64;
        let size = [2usize, 1].into_iter().find(|&k| (comb(k + order, order) as i64) * alphabet <= room).unwrap_or(0);
        let mut groups = vec![Vec::new()];
        if size > 0 {
            let anchors = distinct(std::iter::once(0).chain(offsets.iter().take(8).copied()));
            groups.extend(anchors.chunks(size).map(<[usize]>::to_vec));
        }
        self.contract(task, order, f, q, p, &groups, None, judge)
    }

    #[allow(clippy::too_many_arguments)]
    fn contract<T: Send>(
        &self,
        task: usize,
        order: usize,
        f: &[usize],
        q: &[usize],
        p: &[usize],
        groups: &[Vec<usize>],
        carriers: Option<Cols>,
        judge: &Judge<T>,
    ) -> Verdict<T> {
        let (bank, t) = (self.bank, self.t);
        let n = t.len();
        if self.overtaken(task) {
            return None;
        }
        let weight = &self.weights[order - 1];
        let mut carriers = carriers.unwrap_or_else(|| products(&bank.gather(f), order));
        if !p.is_empty() {
            carriers = pairs(&carriers, &bank.gather(p));
        }
        let width = carriers.cols;
        let space = Span::new(weigh(carriers, weight), None);
        if !p.is_empty() && space.rank() != width {
            return None;
        }
        let base = bank.gather(q);
        let lead = times(weight, &self.powers[order]);
        let mut leading = weigh(base.clone(), &lead);
        let scales = leading.norms();
        if !scales.iter().all(|s| *s > 0.) {
            return None;
        }
        for (column, size) in leading.columns_mut().zip(&scales) {
            column.iter_mut().for_each(|v| *v /= size);
        }
        let a = space.remove(leading);
        if p.is_empty() && norm(a.col(0)) < 1e-9 {
            return None;
        }
        let scale_of = |ids: &[usize]| -> Vec<f64> { ids.iter().map(|&i| bank.scales[i]).collect() };
        let group = |h: &Vec<usize>| -> Result<Option<T>, LinAlgError> {
            let mut mixed = None;
            let projected = if h.is_empty() {
                a.clone()
            } else {
                let anchors = bank.gather(h);
                let mut pieces = Cols::with_capacity(n, 0);
                for j in 1..=order {
                    let part = weigh(products(&anchors, j), &times(weight, &self.powers[order - j]));
                    pieces.data.extend_from_slice(&part.data);
                    pieces.cols += part.cols;
                }
                if pieces.cols * q.len() + q.len() + space.rank() + 8 > n {
                    return Ok(None);
                }
                let nuisance = Span::new(pairs(&pieces, &base), Some(&space));
                mixed = Some(pieces);
                nuisance.remove(a.clone())
            };
            for v in kernel(projected, 12)? {
                let unscaled: Vec<f64> = v.iter().zip(&scales).map(|(v, s)| v / s).collect();
                let mut qcoef = gauge(&unscaled, scale_of(q).into_iter());
                if p.is_empty() && !qcoef[1..].iter().any(|c| *c != 0.) {
                    continue;
                }
                let denominator = base.matvec(&qcoef);
                if denominator.contains(&0.) {
                    continue;
                }
                let mut bypass = Vec::new();
                if let Some(mixed) = &mixed {
                    let fixed = space.remove(weigh(mixed.clone(), &denominator));
                    let rhs = space.remove(Cols::column(times(&lead, &denominator)));
                    let coeff = lstsq(&fixed.to_mat(), &rhs.data, Some(1e-10))?.x;
                    let floor = 1e-7 * norm(t);
                    bypass = coeff[..h.len()].iter().map(|c| c / order as f64).map(|b| if b.abs() < floor { 0. } else { b }).collect();
                    if !bypass.iter().any(|b| *b != 0.) {
                        continue;
                    }
                }
                let along = bank.combine(h, &bypass);
                let residue: Vec<f64> = t.iter().zip(&along).map(|(t, a)| t - a).collect();
                let target = times(&times(weight, &denominator), &power(&residue, order));
                if norm(&space.remove(Cols::column(target.clone())).data) > 2e-7 * norm(&target) {
                    continue;
                }
                let mut pcoef = Vec::new();
                let mut ratio: Vec<f64> = denominator.iter().map(|d| 1. / d).collect();
                if !p.is_empty() {
                    let Some(solved) = space.solve(&target) else { continue };
                    let decomposition = svd(&Mat::from_vec(width / p.len(), p.len(), solved))?;
                    let s = &decomposition.s;
                    if s.len() > 1 && s[1] > 1e-6 * s[0] {
                        continue;
                    }
                    pcoef = gauge(decomposition.vt.row(0), scale_of(p).into_iter());
                    ratio = bank.combine(p, &pcoef).iter().zip(&denominator).map(|(top, d)| top / d).collect();
                }
                if order == 2 && ratio.iter().all(|r| *r < 0.) {
                    qcoef.iter_mut().for_each(|c| *c = -*c);
                    ratio.iter_mut().for_each(|r| *r = -*r);
                }
                if !ratio.iter().all(|r| r.is_finite()) || ratio.contains(&0.) || (order == 2 && ratio.iter().any(|r| *r < 0.)) {
                    continue;
                }
                let transmission = residue
                    .iter()
                    .zip(&ratio)
                    .map(|(r, ratio)| {
                        r / match order {
                            2 => ratio.sqrt(),
                            3 => ratio.cbrt(),
                            _ => *ratio,
                        }
                    })
                    .collect();
                let recovered = Recovered { bypass: (h.clone(), bypass), numerator: (p.to_vec(), pcoef), denominator: (q.to_vec(), qcoef), transmission };
                if let Some(verdict) = judge(Candidate { order, carriers: f, recovered, coupled: false }) {
                    return verdict.map(Some);
                }
            }
            Ok(None)
        };
        (0..groups.len()).into_par_iter().find_map_first(|i| if self.overtaken(task) { None } else { group(&groups[i]).transpose() })
    }

    fn squares(&self, slot: usize, q: &[usize]) -> Option<&Cols> {
        self.squares[slot]
            .get_or_init(|| {
                let bank = self.bank;
                (comb(q.len() + 1, 2) + 8 < bank.n).then(|| Span::new(products(&bank.gather(q), 2), None).u)
            })
            .as_ref()
    }

    fn coupled<T: Send>(&self, task: usize, judge: &Judge<T>) -> Verdict<T> {
        let (bank, t) = (self.bank, self.t);
        let n = t.len();
        let turn = task - DIRECT - PANELS;
        let q: &[usize] = if turn < 2 { &bank.diagonal } else { &bank.poly };
        if self.overtaken(task) {
            return None;
        }
        let screens = self.screens();
        let ranked = if turn.is_multiple_of(2) { &screens.robust } else { &screens.raw };
        if ranked.is_empty() {
            return None;
        }
        let squares = self.squares(turn / 2, q)?;
        let weight = &self.weights[1];
        let base = bank.gather(q);
        let mut width = 0;
        while (comb(width + 2, 2) + width + 1) * q.len() + squares.cols + 8 <= n {
            width += 1;
        }
        if width < 2 {
            return None;
        }
        let f = &ranked[..width.min(ranked.len())];
        let carriers = bank.gather(f);
        let weighted = times(weight, t);
        let space = Span::new(weigh(pairs(&products(&carriers, 2), &base), weight), None);
        let cross = Span::new(weigh(pairs(&carriers, &base), &weighted), Some(&space));
        let mut leading = weigh(squares.clone(), &times(&weighted, t));
        let scales: Vec<f64> = leading.columns().map(column_norm_in_row_order).collect();
        if !scales.iter().all(|s| *s > 0.) {
            return None;
        }
        for (column, size) in leading.columns_mut().zip(&scales) {
            column.iter_mut().for_each(|v| *v /= size);
        }
        let projected = cross.remove(space.remove(leading));
        let scale_of = || q.iter().map(|&i| bank.scales[i]);
        let split = || -> Result<Option<T>, LinAlgError> {
            for v in kernel(projected, scales.len())? {
                let unscaled: Vec<f64> = v.iter().zip(&scales).map(|(v, s)| v / s).collect();
                let mut square = squares.matvec(&unscaled);
                if square.iter().all(|s| *s < 0.) {
                    square.iter_mut().for_each(|s| *s = -*s);
                }
                if !square.iter().all(|s| *s > 0.) {
                    continue;
                }
                let root: Vec<f64> = square.iter().map(|s| s.sqrt()).collect();
                let a = lstsq(&base.to_mat(), &root, Some(1e-10))?.x;
                let miss: Vec<f64> = base.matvec(&a).iter().zip(&root).map(|(fit, r)| fit - r).collect();
                if norm(&miss) > 1e-7 * norm(&root) {
                    continue;
                }
                let mut a = gauge(&a, scale_of());
                if !a[1..].iter().any(|c| *c != 0.) {
                    continue;
                }
                let mut denominator = base.matvec(&a);
                if denominator.iter().all(|d| *d < 0.) {
                    denominator.iter_mut().for_each(|d| *d = -*d);
                    a.iter_mut().for_each(|c| *c = -*c);
                }
                if !denominator.iter().all(|d| *d > 0.) {
                    continue;
                }
                let twice: Vec<f64> = weight.iter().zip(t).zip(&denominator).map(|((w, t), d)| 2. * w * t * d).collect();
                let fixed = space.remove(weigh(carriers.clone(), &twice));
                let lifted: Vec<f64> = weight.iter().zip(t).zip(&denominator).map(|((w, t), d)| w * ((t * d) * (t * d))).collect();
                let rhs = space.remove(Cols::column(lifted));
                let mut c = lstsq(&fixed.to_mat(), &rhs.data, Some(1e-10))?.x;
                let floor = 1e-7 * norm(&c);
                c.iter_mut().filter(|x| x.abs() < floor).for_each(|x| *x = 0.);
                if c.iter().any(|x| *x != 0.) {
                    let branch = carriers.matvec(&c);
                    let signed = t.iter().zip(&denominator).zip(&branch).map(|((t, d), b)| (t * d - b) / d.sqrt()).collect();
                    let recovered =
                        Recovered { bypass: (f.to_vec(), c), numerator: (Vec::new(), Vec::new()), denominator: (q.to_vec(), a), transmission: signed };
                    if let Some(verdict) = judge(Candidate { order: 2, carriers: f, recovered, coupled: true }) {
                        return verdict.map(Some);
                    }
                }
            }
            Ok(None)
        };
        split().transpose()
    }
}
