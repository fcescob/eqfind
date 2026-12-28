use std::cmp::Ordering;

use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{argmax, pinv, qr, svd};

use crate::support::{Ascending, Sorter, argsort, dot, length, matvec};

#[derive(Clone, Debug)]
pub(crate) struct Nuisance {
    pub(crate) design: Mat,
    pub(crate) terms: Vec<Vec<usize>>,
    pub(crate) q: Mat,
}

pub(crate) fn nuisance(x: &Mat) -> Nuisance {
    let (n, d) = x.shape();
    let mut terms: Vec<Vec<usize>> = vec![Vec::new()];
    if d + 5 <= n {
        terms.extend((0..d).map(|i| vec![i]));
    }
    let room = 24.min(n as i64 - 8);
    for degree in [2, 3] {
        let block = combinations_with_replacement(d, degree);
        if (terms.len() + block.len()) as i64 <= room.min(2 * n as i64 / 3) {
            terms.extend(block);
        } else {
            if (terms.len() + d) as i64 <= room {
                terms.extend((0..d).map(|i| vec![i; degree]));
            }
            break;
        }
    }
    let design = Mat::from_fn(n, terms.len(), |t, j| terms[j].iter().fold(1., |product, &i| product * x[(t, i)]));
    let scale: Vec<f64> = (0..terms.len()).map(|j| length(&design.col(j))).collect();
    let pivot = |j: usize| {
        let term = &terms[j];
        if term.windows(2).any(|w| w[0] == w[1]) { 0.003 } else { 1e-10 }
    };
    let mut keep: Vec<usize> = (0..terms.len()).filter(|&j| scale[j].is_finite() && scale[j] > 0.).collect();
    loop {
        let scaled = Mat::from_fn(n, keep.len(), |t, c| design[(t, keep[c])] / scale[keep[c]]);
        let (q, r) = qr(&scaled);
        let independent: Vec<usize> = keep.iter().enumerate().filter(|&(c, &j)| c < r.rows() && r[(c, c)].abs() > pivot(j)).map(|(_, &j)| j).collect();
        if independent.len() == keep.len() {
            return Nuisance { design: design.select_cols(&keep), terms: keep.iter().map(|&j| terms[j].clone()).collect(), q };
        }
        keep = independent;
    }
}

const ROUNDING: f64 = 1e-13;

pub(crate) struct Search<'a> {
    bank: &'a Mat,
    sketch: &'a Mat,
    probes: &'a Mat,
    corr: Vec<f64>,
    asked: Vec<f64>,
    first: Vec<f64>,
    grams: Vec<(usize, Vec<f64>)>,
    overlaps: Vec<f64>,
    weights: Vec<f64>,
    remaining: Vec<f64>,
    conditioned: Vec<f64>,
    plane: Vec<[f64; 2]>,
    keys: Vec<f64>,
    sorter: Sorter,
    basis: Vec<f64>,
    response: Vec<f64>,
    direction: Vec<f64>,
    line: Vec<f64>,
    shadow: Vec<f64>,
    found: Vec<[usize; 2]>,
    selected: Vec<usize>,
    noise: f64,
    blur: Vec<f64>,
    #[cfg(test)]
    fallback_sort: bool,
}

fn peak(scores: impl Iterator<Item = f64>) -> (usize, f64) {
    let (mut best, mut top) = (0, f64::NEG_INFINITY);
    for (i, score) in scores.enumerate() {
        if score > top || (score.is_nan() && !top.is_nan()) {
            (best, top) = (i, score);
        }
    }
    (best, top)
}

impl<'a> Search<'a> {
    pub(crate) fn new(bank: &'a Mat, sketch: &'a Mat, probes: &'a Mat) -> Search<'a> {
        assert!(sketch.shape() == (3, bank.rows()) && probes.shape() == (3, bank.cols()), "sketch of three probes per atom");
        let (atoms, n) = bank.shape();
        Search {
            bank,
            sketch,
            probes,
            corr: vec![0.; atoms],
            asked: Vec::new(),
            first: vec![0.; atoms],
            grams: Vec::new(),
            overlaps: Vec::new(),
            weights: Vec::new(),
            remaining: vec![1.; atoms],
            conditioned: vec![0.; 3 * atoms],
            plane: vec![[0.; 2]; atoms],
            keys: vec![0.; atoms],
            sorter: Sorter::default(),
            basis: Vec::new(),
            response: Vec::with_capacity(n),
            direction: Vec::with_capacity(n),
            line: vec![0.; n],
            shadow: vec![0.; n],
            found: Vec::new(),
            selected: Vec::new(),
            noise: ROUNDING,
            blur: Vec::new(),
            #[cfg(test)]
            fallback_sort: false,
        }
    }

    fn linear(&self) -> bool {
        #[cfg(test)]
        return !self.fallback_sort;
        #[cfg(not(test))]
        true
    }

    fn gram(&mut self, atom: usize) -> usize {
        if let Some(at) = self.grams.iter().position(|kept| kept.0 == atom) {
            return at;
        }
        let mut column = vec![0.; self.bank.rows()];
        matvec(self.bank, self.bank.row(atom), &mut column);
        self.grams.push((atom, column));
        self.grams.len() - 1
    }

    fn condition(&mut self, k: usize, atom: usize, reach: f64, along: f64, size: f64) -> (usize, f64) {
        let (atoms, n) = self.bank.shape();
        let gram = self.gram(atom);
        let through: [f64; 3] = std::array::from_fn(|r| dot(self.probes.row(r), &self.basis[k * n..]));
        self.overlaps.resize((k + 1) * atoms, 0.);
        let (earlier, overlap) = self.overlaps.split_at_mut(k * atoms);
        overlap.copy_from_slice(&self.grams[gram].1);
        for (previous, weight) in earlier.chunks_exact(atoms).zip(&self.weights) {
            for (o, p) in overlap.iter_mut().zip(previous) {
                *o -= weight * p;
            }
        }
        overlap.iter_mut().for_each(|o| *o /= reach);
        for (left, o) in self.remaining.iter_mut().zip(overlap.iter()) {
            let rest = if k == 0 { 1. } else { *left } - o * o;
            *left = if rest < 1e-12 { f64::INFINITY } else { rest };
        }
        for (r, (row, weight)) in self.conditioned.chunks_exact_mut(atoms).zip(through).enumerate() {
            if k == 0 {
                for ((c, s), o) in row.iter_mut().zip(self.sketch.row(r)).zip(overlap.iter()) {
                    *c = s - weight * o;
                }
            } else {
                for (c, o) in row.iter_mut().zip(overlap.iter()) {
                    *c -= weight * o;
                }
            }
        }
        for (c, o) in self.corr.iter_mut().zip(overlap.iter()) {
            *c = (*c - along * o) / size;
        }
        let blur = (ROUNDING + self.weights.iter().zip(&self.blur).map(|(w, e)| w.abs() * e).sum::<f64>()) / reach;
        self.blur.truncate(k);
        self.blur.push(blur);
        self.noise = (self.noise + along.abs() * blur) / size;
        peak(self.corr.iter().zip(&self.remaining).map(|(c, left)| c.abs() / left.sqrt()))
    }

    fn parallel(&mut self, k: usize, i: usize, j: usize, slack: f64) -> bool {
        let n = self.bank.cols();
        let ([ui, vi], [uj, vj]) = (self.plane[i], self.plane[j]);
        let (left, right) = if ui.abs() > vi.abs() { (uj, ui) } else { (vj, vi) };
        let weight = left.abs() + right.abs();
        let quick = left * self.corr[i] - right * self.corr[j];
        if quick.abs() + slack * weight <= 1e-9 * weight {
            return false;
        }
        for ((z, x), y) in self.line.iter_mut().zip(self.bank.row(i)).zip(self.bank.row(j)) {
            *z = left * x - right * y;
        }
        if k > 0 {
            self.shadow.fill(0.);
            for direction in self.basis[..k * n].chunks_exact(n) {
                let part = dot(&self.line, direction);
                for (s, d) in self.shadow.iter_mut().zip(direction) {
                    *s += part * d;
                }
            }
            for (z, s) in self.line.iter_mut().zip(&self.shadow) {
                *z -= s;
            }
        }
        let along = dot(&self.line, &self.response);
        let aligned = along.abs() > 1e-9 * weight;
        if !aligned {
            return false;
        }
        for ((s, z), r) in self.shadow.iter_mut().zip(&self.line).zip(&self.response) {
            *s = z - along * r;
        }
        length(&self.shadow) < 1e-6 * along.abs()
    }

    fn pairs(&mut self, k: usize) {
        self.found.clear();
        let (atoms, n) = self.bank.shape();
        let target: [f64; 3] = std::array::from_fn(|r| dot(self.probes.row(r), &self.response));
        let p = argmax(&target.map(f64::abs));
        let (a, b) = ((p + 1) % 3, (p + 2) % 3);
        let (ratio_a, ratio_b) = (target[a] / target[p], target[b] / target[p]);
        let sketch: &[f64] = if k == 0 { self.sketch.as_slice() } else { &self.conditioned };
        let (sa, sb, sp) = (&sketch[a * atoms..(a + 1) * atoms], &sketch[b * atoms..(b + 1) * atoms], &sketch[p * atoms..(p + 1) * atoms]);
        for (i, (plane, key)) in self.plane.iter_mut().zip(&mut self.keys).enumerate() {
            let (u, v) = (sa[i] - sp[i] * ratio_a, sb[i] - sp[i] * ratio_b);
            *plane = [u, v];
            *key = u.abs() / (u.abs() + v.abs());
        }
        let slack = self.basis[..k * n].chunks_exact(n).map(|direction| dot(direction, &self.response).abs()).sum::<f64>() + self.noise;
        let mut sorter = std::mem::take(&mut self.sorter);
        let settled = self.linear() && sorter.ascending(&self.keys).is_some_and(|sorted| self.adjacent(k, slack, sorted));
        if !settled {
            self.found.clear();
            for neighbours in argsort(&self.keys).windows(2) {
                let (i, j) = (neighbours[0], neighbours[1]);
                let close = self.keys[j] - self.keys[i] < 2e-7;
                if close && self.parallel(k, i, j, slack) {
                    self.found.push([i, j]);
                    if self.found.len() == 4 {
                        break;
                    }
                }
            }
        }
        self.sorter = sorter;
    }

    fn adjacent(&mut self, k: usize, slack: f64, sorted: Ascending) -> bool {
        let order = sorted.order;
        let at = |position: usize| order[position] as usize;
        let mut budget = 16 * order.len();
        let (mut from, mut start) = (0, 0);
        while start < order.len() {
            let cell = sorted.cell(start);
            let alone = start + 1 == order.len() || sorted.cell(start + 1) != cell;
            if alone && (start == 0 || cell - sorted.cell(start - 1) > 1) {
                (from, start) = (start, start + 1);
                continue;
            }
            let key = self.keys[at(start)];
            let mut end = start + 1;
            while end < order.len() && self.keys[at(end)] == key {
                end += 1;
            }
            let tests = (end - start) * (end - from);
            if tests > budget {
                return false;
            }
            budget -= tests;
            if start > 0 && key - self.keys[at(from)] < 2e-7 {
                if start - from == 1 && end - start == 1 {
                    if self.parallel(k, at(from), at(start), slack) {
                        self.found.push([at(from), at(start)]);
                        if self.found.len() == 4 {
                            return true;
                        }
                    }
                } else if (from..start).any(|x| (start..end).any(|y| self.parallel(k, at(x), at(y), slack))) {
                    return false;
                }
            }
            if (start..end).any(|x| (start..end).any(|y| x != y && self.parallel(k, at(x), at(y), slack))) {
                return false;
            }
            (from, start) = (start, end);
        }
        true
    }

    pub(crate) fn supports(&mut self, response: &[f64], depth: usize, anchors: &[usize], each: &mut dyn FnMut(&[usize]) -> bool) -> bool {
        let n = self.bank.cols();
        if self.bank.rows() == 0 {
            return false;
        }
        assert!(response.len() == n && (anchors.is_empty() || anchors.len() >= depth), "response per row and one anchor per level");
        if self.asked.len() != n || self.asked.iter().zip(response).any(|(a, b)| a.to_bits() != b.to_bits()) {
            self.asked.clear();
            self.asked.extend_from_slice(response);
            matvec(self.bank, response, &mut self.first);
        }
        self.corr.copy_from_slice(&self.first);
        self.noise = ROUNDING;
        self.response.clear();
        self.response.extend_from_slice(response);
        self.basis.clear();
        self.selected.clear();
        let (mut best, mut top) = if anchors.is_empty() { peak(self.corr.iter().map(|c| c.abs())) } else { (0, 0.) };
        for k in 0..=depth {
            if k > 0 || anchors.is_empty() {
                if top >= 1. - 1e-10 {
                    self.selected.push(best);
                    let stop = each(&self.selected);
                    self.selected.pop();
                    if stop {
                        return true;
                    }
                }
                self.pairs(k);
                for h in 0..self.found.len() {
                    self.selected.extend(self.found[h]);
                    let stop = each(&self.selected);
                    self.selected.truncate(k);
                    if stop {
                        return true;
                    }
                }
            }
            if k == depth {
                return false;
            }
            if !anchors.is_empty() {
                best = anchors[k];
                if k > 0 && !self.remaining[best].is_finite() {
                    return false;
                }
            } else if top < 0.55 || top >= 1. - 1e-10 {
                return false;
            }
            let atom = self.bank.row(best);
            self.shadow.fill(0.);
            self.weights.clear();
            for direction in self.basis.chunks_exact(n) {
                let weight = dot(direction, atom);
                self.weights.push(weight);
                for (s, d) in self.shadow.iter_mut().zip(direction) {
                    *s += weight * d;
                }
            }
            self.direction.clear();
            self.direction.extend(atom.iter().zip(&self.shadow).map(|(x, s)| x - s));
            let reach = length(&self.direction);
            self.direction.iter_mut().for_each(|v| *v /= reach);
            let along = dot(&self.direction, &self.response);
            for (r, v) in self.response.iter_mut().zip(&self.direction) {
                *r -= along * v;
            }
            let size = length(&self.response);
            if size < 1e-10 {
                return false;
            }
            self.response.iter_mut().for_each(|r| *r /= size);
            self.basis.extend_from_slice(&self.direction);
            self.selected.push(best);
            (best, top) = self.condition(k, best, reach, along, size);
        }
        false
    }
}

#[derive(Clone, Debug)]
pub(crate) struct AxisModel {
    groups: Vec<Vec<usize>>,
    rank: usize,
    directions: Mat,
    solve: Mat,
}

impl AxisModel {
    pub(crate) fn new(bank: &Mat, idx: &[usize], unary: usize, d: usize, free: usize) -> Option<AxisModel> {
        if !(2..=4).contains(&d) || free < 4 {
            return None;
        }
        let rank = 8.min((free - 4) / d);
        if rank < 3 {
            return None;
        }
        let groups: Vec<Vec<usize>> = (0..d).map(|i| (0..idx.len()).filter(|&j| idx[j] < unary && idx[j] % d == i).collect()).collect();
        if groups.iter().any(|g| g.len() < rank) {
            return None;
        }
        let mut directions = Mat::zeros(d * rank, bank.cols());
        for (i, group) in groups.iter().enumerate() {
            let principal = svd(&bank.select_rows(group)).ok()?.vt;
            for r in 0..rank {
                directions.row_mut(i * rank + r).copy_from_slice(principal.row(r));
            }
        }
        let solve = pinv(&directions.t(), Some(1e-9)).ok()?;
        Some(AxisModel { groups, rank, directions, solve })
    }

    pub(crate) fn anchors(&self, bank: &Mat, response: &[f64]) -> Vec<usize> {
        let weights = self.solve.matvec(response);
        let fitted = self.directions.tmatvec(&weights);
        let miss: Vec<f64> = fitted.iter().zip(response).map(|(f, r)| f - r).collect();
        if length(&miss) > 0.05 {
            return Vec::new();
        }
        let mut seeds: Vec<(f64, usize)> = Vec::with_capacity(self.groups.len());
        let mut component = vec![0.; bank.cols()];
        for (i, group) in self.groups.iter().enumerate() {
            component.fill(0.);
            for (r, weight) in weights.iter().enumerate().skip(i * self.rank).take(self.rank) {
                for (c, d) in component.iter_mut().zip(self.directions.row(r)) {
                    *c += weight * d;
                }
            }
            let scores: Vec<f64> = group.iter().map(|&j| dot(bank.row(j), &component).abs()).collect();
            let j = argmax(&scores);
            seeds.push((scores[j], group[j]));
        }
        seeds.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(b.1.cmp(&a.1)));
        seeds.into_iter().take(2).filter(|seed| seed.0 > 0.01).map(|seed| seed.1).collect()
    }
}

#[cfg(test)]
mod tests {
    use eqfind_npyrand::Generator;

    use super::*;

    fn planted(seed: u64, pair: [usize; 2]) -> (Mat, Mat, Mat, Vec<f64>) {
        let (atoms, n) = (160, 24);
        let mut rng = Generator::new(seed);
        let mut bank = Mat::from_vec(atoms, n, rng.standard_normal_vec(atoms * n));
        for i in 0..atoms {
            let size = length(bank.row(i));
            bank.row_mut(i).iter_mut().for_each(|v| *v /= size);
        }
        for i in (0..atoms - 1).step_by(5) {
            let mut copy = bank.row(i).to_vec();
            if i % 2 == 1 {
                copy[i % n] = f64::from_bits(copy[i % n].to_bits() + 1);
            }
            bank.row_mut(i + 1).copy_from_slice(&copy);
        }
        let probes = Mat::from_vec(3, n, rng.standard_normal_vec(3 * n));
        let sketch = Mat::from_fn(3, atoms, |r, j| dot(probes.row(r), bank.row(j)));
        let mut response: Vec<f64> = bank.row(pair[0]).iter().zip(bank.row(pair[1])).map(|(a, b)| 0.6 * a - 0.8 * b).collect();
        let size = length(&response);
        response.iter_mut().for_each(|v| *v /= size);
        (bank, sketch, probes, response)
    }

    #[test]
    fn linear_ordering_matches_argsort_fallback() {
        let mut found = 0;
        for seed in 0..60 {
            let pair = [[2, 7], [0, 13], [5, 22], [10, 11], [15, 3]][seed as usize % 5];
            let (bank, sketch, probes, response) = planted(seed, pair);
            for (depth, anchors) in [(3, &[][..]), (2, &[pair[0], 44][..]), (1, &[pair[1]][..])] {
                let run = |fallback_sort: bool| {
                    let mut search = Search::new(&bank, &sketch, &probes);
                    search.fallback_sort = fallback_sort;
                    let mut out: Vec<Vec<usize>> = Vec::new();
                    search.supports(&response, depth, anchors, &mut |support| {
                        out.push(support.to_vec());
                        false
                    });
                    out
                };
                let (linear, fallback) = (run(false), run(true));
                assert_eq!(linear, fallback, "seed {seed} depth {depth} anchors {anchors:?}");
                found += fallback.len();
            }
        }
        assert!(found > 60, "the planted pairs are found: {found}");
    }

    #[test]
    fn a_search_reused_across_responses_matches_fresh_ones() {
        let (bank, sketch, probes, first) = planted(3, [2, 7]);
        let (_, _, _, second) = planted(3, [0, 13]);
        let run = |search: &mut Search, response: &[f64], depth: usize, anchors: &[usize]| {
            let mut out: Vec<Vec<usize>> = Vec::new();
            search.supports(response, depth, anchors, &mut |support| {
                out.push(support.to_vec());
                false
            });
            out
        };
        let mut shared = Search::new(&bank, &sketch, &probes);
        for (response, depth, anchors) in
            [(&first, 3, &[][..]), (&first, 2, &[7, 2][..]), (&second, 3, &[][..]), (&second, 1, &[13][..]), (&first, 1, &[2][..])]
        {
            let fresh = run(&mut Search::new(&bank, &sketch, &probes), response, depth, anchors);
            assert_eq!(run(&mut shared, response, depth, anchors), fresh, "depth {depth} anchors {anchors:?}");
        }
    }
}
