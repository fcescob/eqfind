use std::cmp::Ordering;

use eqfind_core::Mat;
use eqfind_core::linalg::{dot, pairwise_sum};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::base::Abort;
use crate::chart::{OPS, Op, Start, Word, map_into};
use crate::support::{arange, argsort, max_left, min_max, nan_min, nan_to_num, pairwise_norm, sample_positions};
use crate::tanh::tanh;

#[derive(Clone, Debug)]
pub(crate) struct Seed {
    pub score: f64,
    pub word: Word,
    pub start: Vec<f64>,
    pub row: usize,
}

impl Seed {
    fn exceeds(&self, other: &Seed) -> bool {
        if self.score != other.score {
            return self.score > other.score;
        }
        if self.word != other.word {
            return self.word > other.word;
        }
        if let Some((a, b)) = self.start.iter().zip(&other.start).find(|(a, b)| a != b) {
            return a > b;
        }
        if self.start.len() != other.start.len() {
            return self.start.len() > other.start.len();
        }
        self.row > other.row
    }

    fn order(&self, other: &Seed) -> Ordering {
        if other.exceeds(self) {
            Ordering::Less
        } else if self.exceeds(other) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

impl PartialEq for Seed {
    fn eq(&self, other: &Seed) -> bool {
        self.word == other.word
            && self.row == other.row
            && self.score.to_bits() == other.score.to_bits()
            && self.start.len() == other.start.len()
            && self.start.iter().zip(&other.start).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

fn sorted(mut seeds: Vec<Seed>) -> Vec<Seed> {
    seeds.sort_by(Seed::order);
    seeds
}

fn unique(seeds: Vec<Seed>) -> Vec<Seed> {
    let mut out: Vec<Seed> = Vec::with_capacity(seeds.len());
    for seed in seeds {
        if !out.contains(&seed) {
            out.push(seed);
        }
    }
    out
}

fn unit_row(v: &mut [f64]) {
    let center = pairwise_sum(v) / v.len() as f64;
    v.iter_mut().for_each(|x| *x -= center);
    let norm = pairwise_norm(v);
    v.iter_mut().for_each(|x| *x = nan_to_num(*x / norm));
}

fn units(images: &Mat) -> Mat {
    let mut out = images.clone();
    let n = out.cols();
    out.as_mut_slice().chunks_exact_mut(n).for_each(unit_row);
    out
}

fn images(z: &Mat) -> Mat {
    let (parents, n) = z.shape();
    let mut image = Mat::zeros(parents * OPS.len(), n);
    for (at, start) in OPS.iter().enumerate() {
        for parent in 0..parents {
            let row = image.row_mut(at * parents + parent);
            map_into(z.row(parent), start.op, start.p[0], start.p[1], row);
            let (lo, hi) = min_max(row.iter().copied());
            let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
            for x in row.iter_mut() {
                *x = (*x - mid) / half;
            }
        }
    }
    image
}

struct Words {
    parents: Vec<(Word, Vec<f64>)>,
    expanded: bool,
}

impl Words {
    fn listed(parents: Vec<(Word, Vec<f64>)>) -> Words {
        Words { parents, expanded: false }
    }

    fn word(&self, row: usize) -> Word {
        if !self.expanded {
            return self.parents[row].0;
        }
        self.parents[row % self.parents.len()].0.with(OPS[row / self.parents.len()].op)
    }

    fn params(&self, row: usize) -> Vec<f64> {
        if !self.expanded {
            return self.parents[row].1.clone();
        }
        let start = &OPS[row / self.parents.len()];
        [self.parents[row % self.parents.len()].1.as_slice(), start.params()].concat()
    }

    fn get(&self, row: usize) -> (Word, Vec<f64>) {
        (self.word(row), self.params(row))
    }
}

struct Inverse {
    bank: Mat,
    columns: Mat,
    labels: Vec<(Op, f64)>,
}

fn arctanh(k: f64) -> f64 {
    k.abs().atanh().copysign(k)
}

fn inverse(y: &[f64]) -> Inverse {
    let mut z = y.to_vec();
    crate::chart::unit(&mut z);
    let mut bank = Vec::new();
    let mut labels = Vec::new();
    let mut row = vec![0.; z.len()];
    for start in OPS.iter() {
        let k = start.p[0];
        match start.op {
            b'E' => {
                let t = tanh(k);
                row.iter_mut().zip(&z).for_each(|(v, z)| *v = (t * z).ln_1p());
            }
            b'L' => {
                let t = arctanh(k);
                row.iter_mut().zip(&z).for_each(|(v, z)| *v = (t * z).exp_m1());
            }
            b'R' => row.iter_mut().zip(&z).for_each(|(v, z)| *v = (z - k) / (1. - k * z)),
            _ => continue,
        }
        if !(start.op == b'R' || k > 0.) {
            row.iter_mut().for_each(|v| *v = -*v);
        }
        unit_row(&mut row);
        bank.extend_from_slice(&row);
        labels.push((start.op, k));
    }
    let bank = Mat::from_vec(labels.len(), z.len(), bank);
    Inverse { columns: bank.t(), bank, labels }
}

fn rank(units: &Mat, words: &Words, y: &[f64], inverse: Option<&Inverse>, limit: usize) -> Vec<Seed> {
    let count = units.rows();
    let mut score = vec![0.; count];
    let mut joint = vec![0usize; count];
    let mut products = vec![0.; inverse.map_or(0, |inverse| inverse.labels.len())];
    for (i, row) in units.row_iter().enumerate() {
        match inverse {
            None => score[i] = dot(row, y),
            Some(inverse) => {
                products.fill(0.);
                for (&a, charts) in row.iter().zip(inverse.columns.row_iter()) {
                    for (sum, &b) in products.iter_mut().zip(charts) {
                        *sum = a.mul_add(b, *sum);
                    }
                }
                let mut best = f64::NEG_INFINITY;
                for (j, &s) in products.iter().enumerate() {
                    if s.is_nan() {
                        (score[i], joint[i]) = (s, j);
                        break;
                    }
                    if s.abs() > best {
                        (best, score[i], joint[i]) = (s.abs(), s, j);
                    }
                }
            }
        }
    }
    let key: Vec<f64> = score.iter().map(|s| -s.abs()).collect();
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    for i in argsort(&key) {
        if out.len() == limit {
            break;
        }
        let mut word = words.word(i);
        if let Some(inverse) = inverse {
            word = word.with(inverse.labels[joint[i]].0);
        }
        if seen.insert(word) {
            let mut start = words.params(i);
            if let Some(inverse) = inverse {
                let k = inverse.labels[joint[i]].1;
                start.push(if score[i] >= 0. { k } else { -k });
            }
            out.push(Seed { score: max_left(0., 1. - score[i] * score[i]), word, start, row: i });
        }
    }
    out
}

pub(crate) fn rank_component(z: &[f64], target: &[f64]) -> Vec<(f64, Start)> {
    let frontier = images(&Mat::from_vec(1, z.len(), z.to_vec()));
    let mut words = Words::listed(vec![(Word::default(), Vec::new())]);
    words.expanded = true;
    rank(&units(&frontier), &words, target, None, usize::MAX).into_iter().map(|seed| (seed.score, OPS[seed.row])).collect()
}

fn circular(z: &Mat, words: &Words, y: &[f64], inverse: &Inverse) -> Vec<Seed> {
    let (parents, n) = z.shape();
    let ks = arange(0.5, 18., 0.65);
    let rows = parents * ks.len();
    let columns = 1 + inverse.labels.len();
    let mut cos = Mat::zeros(rows, n);
    let mut sin = Mat::zeros(rows, n);
    let mut x = Mat::zeros(rows, columns);
    let mut w = Mat::zeros(rows, columns);
    let mut score = Mat::zeros(rows, columns);
    for parent in 0..parents {
        for (at, &k) in ks.iter().enumerate() {
            let i = parent * ks.len() + at;
            let (c, s) = (cos.row_mut(i), sin.row_mut(i));
            for ((c, s), &z) in c.iter_mut().zip(s.iter_mut()).zip(z.row(parent)) {
                let phase = z * k;
                (*c, *s) = (phase.cos(), phase.sin());
            }
            let (mc, ms) = (pairwise_sum(c) / n as f64, pairwise_sum(s) / n as f64);
            c.iter_mut().for_each(|v| *v -= mc);
            s.iter_mut().for_each(|v| *v -= ms);
            let (cc, ss, cs) = (dot(c, c), dot(s, s), dot(c, s));
            let det = cc * ss - cs * cs;
            for j in 0..columns {
                let target = if j == 0 { y } else { inverse.bank.row(j - 1) };
                let (pc, ps) = (dot(c, target), dot(s, target));
                let (a, b) = ((ss * pc - cs * ps) / det, (cc * ps - cs * pc) / det);
                x[(i, j)] = a;
                w[(i, j)] = b;
                score[(i, j)] = if det > 1e-12 { pc * a + ps * b } else { 0. };
            }
        }
    }
    let mut peak = vec![0usize; parents * columns];
    for parent in 0..parents {
        for j in 0..columns {
            let mut best = 0;
            for at in 0..ks.len() {
                let value = score[(parent * ks.len() + at, j)];
                if value.is_nan() {
                    best = at;
                    break;
                }
                if value > score[(parent * ks.len() + best, j)] {
                    best = at;
                }
            }
            peak[parent * columns + j] = parent * ks.len() + best;
        }
    }
    let mut u = vec![0.; n];
    let mut image = vec![0.; n];
    for j in 1..columns {
        let (op, k) = inverse.labels[j - 1];
        for parent in 0..parents {
            let i = peak[parent * columns + j];
            let (a, b) = (x[(i, j)], w[(i, j)]);
            for ((u, c), s) in u.iter_mut().zip(cos.row(i)).zip(sin.row(i)) {
                *u = c * a + s * b;
            }
            crate::chart::unit(&mut u);
            map_into(&u, op, k, 0., &mut image);
            unit_row(&mut image);
            let forward = dot(&image, y);
            score[(i, j)] = nan_min(score[(i, j)], forward * forward);
        }
    }
    let mut best: FxHashMap<Word, Seed> = FxHashMap::default();
    for parent in 0..parents {
        for j in 0..columns {
            let i = peak[parent * columns + j];
            let mut word = words.word(parent).with(b'S');
            if j > 0 {
                word = word.with(inverse.labels[j - 1].0);
            }
            let value = max_left(0., 1. - score[(i, j)]);
            if best.get(&word).is_some_and(|seed| seed.score < value) {
                continue;
            }
            let mut start = words.params(parent);
            start.push(ks[i % ks.len()]);
            start.push(x[(i, j)].atan2(w[(i, j)]));
            if j > 0 {
                start.push(inverse.labels[j - 1].1);
            }
            let seed = Seed { score: value, word, start, row: parent };
            if best.get(&word).is_none_or(|held| held.exceeds(&seed)) {
                best.insert(word, seed);
            }
        }
    }
    sorted(best.into_values().collect())
}

fn shortlist(seeds: Vec<Seed>, count: usize) -> Vec<Seed> {
    let seeds = sorted(seeds);
    let mut out: Vec<Seed> = seeds.iter().take(count).cloned().collect();
    out.extend(seeds.iter().filter(|s| s.word.ops().iter().all(|c| b"ELSQR".contains(c))).take(count).cloned());
    out.extend(seeds.iter().filter(|s| s.word.contains(b'S')).take(count).cloned());
    sorted(unique(out))
}

pub(crate) fn frontiers(u: &[f64], y: &[f64], deep: bool, each: &mut dyn FnMut(Vec<Seed>) -> Result<bool, Abort>) -> Result<bool, Abort> {
    let order = argsort(u);
    let take: Vec<usize> = sample_positions(u.len(), 48).into_iter().map(|i| order[i]).collect();
    let z: Vec<f64> = take.iter().map(|&i| u[i]).collect();
    let mut target: Vec<f64> = take.iter().map(|&i| y[i]).collect();
    let charts = inverse(&target);
    unit_row(&mut target);
    let y = target.as_slice();
    let mut frontier = Mat::from_vec(1, z.len(), z);
    let mut words = Words::listed(vec![(Word::default(), Vec::new())]);
    let mut circles = circular(&frontier, &words, y, &charts);
    for depth in 1..if deep { 4 } else { 3 } {
        frontier = images(&frontier);
        words.expanded = true;
        let unit = units(&frontier);
        if depth == 1 {
            let mut level = rank(&unit, &words, y, None, usize::MAX);
            level.extend(circles.iter().filter(|s| s.word.ops() == b"S").cloned());
            if each(sorted(level))? {
                return Ok(true);
            }
            circles.retain(|s| s.word.ops() != b"S");
            circles.extend(circular(&frontier, &words, y, &charts));
            words = Words::listed((0..frontier.rows()).map(|row| words.get(row)).collect());
            continue;
        }
        let starts = rank(&unit, &words, y, None, 44);
        if depth == 2 {
            let mut pool = starts.clone();
            pool.extend(circles.iter().filter(|s| s.word.len() == 2).cloned());
            let mut seeds = shortlist(pool.clone(), 12);
            if deep {
                seeds.extend(sorted(pool));
                seeds = unique(seeds);
            }
            if each(seeds)? {
                return Ok(true);
            }
        }
        if !deep {
            return each(sorted(circles.iter().filter(|s| s.word.len() == 3).cloned().collect()));
        }
        let joined = rank(&unit, &words, y, Some(&charts), 24);
        if depth == 2 {
            let mut pool = joined.clone();
            pool.extend(circles.iter().filter(|s| s.word.len() == 3).cloned());
            let mut seeds = shortlist(pool, 12);
            seeds.extend(joined.iter().cloned());
            if each(unique(seeds))? {
                return Ok(true);
            }
            let mut keep: Vec<usize> = Vec::new();
            for seed in starts.iter().chain(&joined) {
                if !keep.contains(&seed.row) {
                    keep.push(seed.row);
                }
            }
            let cover: Vec<usize> = (0..OPS.len()).filter(|&i| b"ELR".contains(&OPS[i].op) && 0.32 < OPS[i].p[0].abs() && OPS[i].p[0].abs() < 1.1).collect();
            let mut indices = keep.clone();
            for &i in &cover {
                for &j in &cover {
                    indices.push(i + OPS.len() * j);
                }
            }
            let mut named = Words::listed(indices.iter().map(|&i| words.get(i)).collect());
            circles = circular(&frontier.select_rows(&indices), &named, y, &charts);
            frontier = frontier.select_rows(&keep);
            named.parents.truncate(keep.len());
            words = named;
        } else {
            let mut pool = starts;
            pool.extend(joined);
            pool.extend(circles.iter().cloned());
            if each(shortlist(pool, 9))? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_charts_match_expected_arctanh() {
        let wanted = [(0.35, 0x3fd7636e3347e0fb_u64), (0.76, 0x3fefe0fe73ce8885), (0.96, 0x3fff2272ae325a55), (0.998, 0x400ba084531f2626)];
        let grid: Vec<f64> = OPS.iter().filter(|start| start.op == b'L').map(|start| start.p[0]).collect();
        assert_eq!(grid.len(), 8);
        for k in grid {
            let (_, bits) = wanted.iter().find(|(magnitude, _)| *magnitude == k.abs()).expect("a grid value");
            assert_eq!(arctanh(k), f64::from_bits(*bits).copysign(k), "arctanh({k})");
        }
    }

    #[test]
    fn children_are_indexed_parent_fastest() {
        let z = Mat::from_rows(&[[-1., -0.25, 0.5, 1.], [-1., 0., 0.75, 1.]]);
        let image = images(&z);
        assert_eq!(image.shape(), (2 * OPS.len(), 4));
        let mut words = Words::listed(vec![(Word::of(b"E"), vec![0.4]), (Word::of(b"L"), vec![0.35])]);
        words.expanded = true;
        let (word, p) = words.get(2 * 10 + 1);
        assert_eq!(word, Word::of(b"LL"));
        assert_eq!(p, [0.35, 0.35]);
    }
}
