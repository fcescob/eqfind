use std::collections::HashMap;
use std::rc::Rc;

use eqfind_core::linalg::{argmax, argmin, dot};

use crate::evidence::log_evidence;
use crate::kernel::{dots, length, reject};
use crate::select::{WIDTH, gains, leaders, stable_order};

pub(crate) struct Bank<'a> {
    rows: Vec<&'a [f64]>,
    inverse: Vec<f64>,
    wobble: Vec<f64>,
    loose: Vec<f64>,
    span: Vec<&'a [f64]>,
    exact: bool,
    units: Vec<Option<Rc<[f64]>>>,
    products: Vec<Option<Rc<[f64]>>>,
    twins: HashMap<u64, Vec<usize>>,
    shared: HashMap<usize, Rc<[f64]>>,
}

fn digest(row: &[f64]) -> u64 {
    row.iter().fold(0u64, |h, v| (h ^ v.to_bits()).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23))
}

impl<'a> Bank<'a> {
    pub fn explicit(rows: Vec<&'a [f64]>, scale: &[f64]) -> Bank<'a> {
        let none = vec![0.; rows.len()];
        Bank::build(rows, scale, none.clone(), none, Vec::new(), true)
    }

    pub fn raw(rows: Vec<&'a [f64]>, scale: &[f64], wobble: Vec<f64>, loose: Vec<f64>, span: Vec<&'a [f64]>) -> Bank<'a> {
        Bank::build(rows, scale, wobble, loose, span, false)
    }

    fn build(rows: Vec<&'a [f64]>, scale: &[f64], wobble: Vec<f64>, loose: Vec<f64>, span: Vec<&'a [f64]>, exact: bool) -> Bank<'a> {
        let count = rows.len();
        assert!(scale.len() == count && wobble.len() == count && loose.len() == count, "one length and two bounds per row");
        let inverse = scale.iter().map(|s| 1. / s).collect();
        Bank { rows, inverse, wobble, loose, span, exact, units: vec![None; count], products: vec![None; count], twins: HashMap::new(), shared: HashMap::new() }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn slack(&self, i: usize) -> f64 {
        self.wobble[i] + self.loose[i]
    }

    fn twin(&mut self, i: usize) -> Option<usize> {
        let (rows, list) = (&self.rows, self.twins.entry(digest(self.rows[i])).or_default());
        let found = list.iter().copied().find(|&j| rows[j] == rows[i]);
        if found.is_none() {
            list.push(i);
        }
        found
    }

    pub fn unit(&mut self, i: usize) -> Rc<[f64]> {
        if let Some(unit) = &self.units[i] {
            return unit.clone();
        }
        let unit: Rc<[f64]> = match self.twin(i).and_then(|j| self.units[j].clone()) {
            Some(shared) => shared,
            None => {
                let mut v = self.rows[i].to_vec();
                let scale = if self.exact {
                    1. / self.inverse[i]
                } else {
                    reject(&mut v, &self.span);
                    length(&v)
                };
                v.iter_mut().for_each(|x| *x /= scale);
                v.into()
            }
        };
        self.units[i] = Some(unit.clone());
        unit
    }

    pub fn clean(&self, direction: &[f64]) -> Vec<f64> {
        let mut v = direction.to_vec();
        if !self.span.is_empty() {
            reject(&mut v, &self.span);
        }
        v
    }

    pub fn times(&self, directions: &[&[f64]]) -> Vec<Vec<f64>> {
        let q = directions.len();
        let mut flat = vec![0.; self.len() * q];
        dots(&self.rows, directions, &mut flat);
        (0..q).map(|j| flat.chunks_exact(q).zip(&self.inverse).map(|(row, inv)| row[j] * inv).collect()).collect()
    }

    fn prepare(&mut self, atoms: &[usize]) {
        let address = |unit: &Rc<[f64]>| Rc::as_ptr(unit) as *const f64 as usize;
        let mut missing: Vec<Rc<[f64]>> = Vec::new();
        for &i in atoms {
            if self.products[i].is_some() {
                continue;
            }
            let unit = self.unit(i);
            match self.shared.get(&address(&unit)) {
                Some(product) => self.products[i] = Some(product.clone()),
                None if missing.iter().all(|u| !Rc::ptr_eq(u, &unit)) => missing.push(unit),
                None => {}
            }
        }
        if !missing.is_empty() {
            let directions: Vec<Vec<f64>> = missing.iter().map(|unit| self.clean(unit)).collect();
            let views: Vec<&[f64]> = directions.iter().map(Vec::as_slice).collect();
            for (unit, product) in missing.iter().zip(self.times(&views)) {
                self.shared.insert(address(unit), product.into());
            }
        }
        for &i in atoms {
            if self.products[i].is_none() {
                let unit = self.units[i].as_ref().expect("unit made above");
                self.products[i] = self.shared.get(&address(unit)).cloned();
            }
        }
    }

    fn product(&self, i: usize) -> &[f64] {
        self.products[i].as_deref().expect("product prepared before use")
    }
}

struct State {
    support: Vec<usize>,
    basis: Vec<Rc<[f64]>>,
    slopes: Vec<f64>,
    overlaps: Vec<Rc<[f64]>>,
    growth: Vec<f64>,
    norm2: Vec<f64>,
    corr: Vec<f64>,
    residual: Rc<[f64]>,
    rss: f64,
}

impl State {
    fn slacks(&self) -> (f64, f64) {
        let corr = 1. + self.slopes.iter().zip(&self.growth).map(|(s, a)| s.abs() * a).sum::<f64>();
        (corr, 2.1 * self.growth.iter().sum::<f64>())
    }

    fn gain(&self, bank: &mut Bank, target: &[f64], i: usize) -> f64 {
        let unit = bank.unit(i);
        let mut corr = dot(&unit, target);
        let mut norm2 = 1.;
        for (b, slope) in self.basis.iter().zip(&self.slopes) {
            let overlap = dot(&unit, b);
            norm2 -= overlap * overlap;
            corr -= slope * overlap;
        }
        if norm2 > 1e-10 { corr * corr / norm2 } else { 0. }
    }
}

struct Child {
    key: Vec<usize>,
    value: f64,
    parent: usize,
    atom: usize,
}

struct Survivor {
    key: Vec<usize>,
    parent: usize,
    atom: usize,
    basis: Vec<Rc<[f64]>>,
    slopes: Vec<f64>,
    along: Vec<f64>,
    left: f64,
    residual: Rc<[f64]>,
    rss: f64,
}

#[derive(Default)]
struct Scratch {
    gain: Vec<f64>,
    negated: Vec<f64>,
}

const CROWD: usize = 48;

const ROUNDING: f64 = 1e-14;

struct Reach {
    spread: f64,
    fixed: f64,
    scaled: f64,
}

const SCOUTS: usize = 8;

fn open(bank: &Bank, corr: &[f64], norm2: &[f64], gain: &[f64], reach: &Reach, norm_slack: f64) -> Vec<usize> {
    let wide = |wobble: f64, loose: f64| norm_slack * (wobble + loose) + ROUNDING;
    let far = |wobble: f64, loose: f64, c: f64| reach.spread * wobble + loose * (reach.fixed + reach.scaled * c) + ROUNDING * (1. + c);
    let mut scouts = [(f64::NEG_INFINITY, usize::MAX); SCOUTS];
    for (i, &g) in gain.iter().enumerate() {
        if g > scouts[SCOUTS - 1].0 {
            let mut at = SCOUTS - 1;
            while at > 0 && g > scouts[at - 1].0 {
                scouts[at] = scouts[at - 1];
                at -= 1;
            }
            scouts[at] = (g, i);
        }
    }
    let mut certain = [f64::NEG_INFINITY; SCOUTS];
    for (slot, &(_, i)) in certain.iter_mut().zip(&scouts) {
        if i == usize::MAX {
            continue;
        }
        let (c, nu, wide) = (corr[i].abs(), norm2[i], wide(bank.wobble[i], bank.loose[i]));
        *slot = if wide <= 0.05 && nu - wide > 1e-10 {
            let least = (c - far(bank.wobble[i], bank.loose[i], c)).max(0.);
            least * least / (nu + wide)
        } else {
            0.
        };
    }
    certain.sort_by(|a, b| b.total_cmp(a));
    let floor = certain[WIDTH - 1] * (1. - 4. * f64::EPSILON);
    let mut open = Vec::new();
    let errors = bank.wobble.iter().zip(&bank.loose);
    for (i, ((c, nu), (wobble, loose))) in corr.iter().zip(norm2).zip(errors).enumerate() {
        let c = c.abs();
        let wide = wide(*wobble, *loose);
        let most = c + far(*wobble, *loose, c);
        let room = nu - wide;
        if (wide <= 0.05) & (room > 1e-10) & (most * most < floor * room) {
            continue;
        }
        if c.is_nan() || nu.is_nan() || wide > 0.05 || room > 1e-10 || nu + wide > 1e-10 || floor <= 0. {
            open.push(i);
        }
    }
    open
}

fn candidates(bank: &mut Bank, state: &State, target: &[f64], scratch: &mut Scratch) -> Vec<(usize, f64)> {
    let skipped = |i: usize, g: f64| g < 1e-8 * state.rss || state.support.contains(&i);
    gains(&state.corr, &state.norm2, &mut scratch.gain);
    if !bank.exact {
        let (corr_slack, norm_slack) = state.slacks();
        let reach = Reach { spread: corr_slack, fixed: corr_slack, scaled: 0. };
        let mut pending = open(bank, &state.corr, &state.norm2, &scratch.gain, &reach, norm_slack);
        if pending.len() > CROWD && !state.basis.is_empty() {
            let residual = bank.clean(&state.residual);
            let size = length(&residual);
            let fresh = bank.times(&[&residual]).remove(0);
            let reach = Reach { spread: 1.01 * size, fixed: 0., scaled: 1.01 };
            gains(&fresh, &state.norm2, &mut scratch.gain);
            pending = open(bank, &fresh, &state.norm2, &scratch.gain, &reach, norm_slack);
        }
        for &i in &pending {
            scratch.gain[i] = state.gain(bank, target, i);
        }
    }
    let gain = &scratch.gain;
    leaders(gain, &skipped, &|g| state.rss - g, &mut scratch.negated).into_iter().map(|i| (i, gain[i])).collect()
}

pub(crate) fn supports(bank: &mut Bank, target: &[f64], corr: Vec<f64>, n: usize) -> Vec<(Vec<usize>, f64)> {
    let mut scratch = Scratch::default();
    search(bank, target, corr, n, &mut scratch)
}

fn search(bank: &mut Bank, target: &[f64], corr: Vec<f64>, n: usize, scratch: &mut Scratch) -> Vec<(Vec<usize>, f64)> {
    let count = bank.len();
    let depths = (n / 4).min(7);
    let root = State {
        support: Vec::new(),
        basis: Vec::new(),
        slopes: Vec::new(),
        overlaps: Vec::new(),
        growth: Vec::new(),
        norm2: vec![1.; count],
        corr,
        residual: target.into(),
        rss: 1.,
    };
    let mut layer = vec![root];
    let mut best: Vec<(Vec<usize>, f64)> = Vec::new();
    for depth in 1..=depths {
        let mut children: Vec<Child> = Vec::new();
        for (parent, state) in layer.iter().enumerate() {
            for (i, gain) in candidates(bank, state, target, scratch) {
                if gain < 1e-8 * state.rss || state.support.contains(&i) {
                    continue;
                }
                let mut key = state.support.clone();
                key.insert(key.partition_point(|&j| j < i), i);
                if children.iter().all(|c| c.key != key) {
                    children.push(Child { key, value: state.rss - gain, parent, atom: i });
                }
            }
        }
        if children.is_empty() {
            break;
        }
        let values: Vec<f64> = children.iter().map(|c| c.value).collect();
        let mut survivors: Vec<Survivor> = Vec::new();
        for at in stable_order(&values).into_iter().take(WIDTH) {
            let child = &children[at];
            let parent = &layer[child.parent];
            let mut v = bank.unit(child.atom).to_vec();
            let mut along = Vec::with_capacity(parent.basis.len());
            for b in &parent.basis {
                let h = dot(&v, b);
                v.iter_mut().zip(b.iter()).for_each(|(x, y)| *x -= h * y);
                along.push(h);
            }
            let left = length(&v);
            v.iter_mut().for_each(|x| *x /= left);
            let mut slopes = parent.slopes.clone();
            slopes.push(dot(target, &v));
            let mut basis = parent.basis.clone();
            basis.push(v.into());
            let mut residual = target.to_vec();
            for (b, slope) in basis.iter().zip(&slopes) {
                residual.iter_mut().zip(b.iter()).for_each(|(x, y)| *x -= slope * y);
            }
            let rss = dot(&residual, &residual);
            best.push((child.key.clone(), rss));
            if rss < 1e-22 {
                return vec![(child.key.clone(), rss)];
            }
            survivors.push(Survivor {
                key: child.key.clone(),
                parent: child.parent,
                atom: child.atom,
                basis,
                slopes,
                along,
                left,
                residual: residual.into(),
                rss,
            });
        }
        if depth == depths {
            break;
        }
        let atoms: Vec<usize> = survivors.iter().map(|s| s.atom).collect();
        bank.prepare(&atoms);
        let next: Vec<State> = survivors
            .into_iter()
            .map(|s| {
                let parent = &layer[s.parent];
                let mut overlap = bank.product(s.atom).to_vec();
                for (h, o) in s.along.iter().zip(&parent.overlaps) {
                    overlap.iter_mut().zip(o.iter()).for_each(|(x, y)| *x -= h * y);
                }
                overlap.iter_mut().for_each(|x| *x /= s.left);
                let slope = s.slopes[s.slopes.len() - 1];
                let norm2 = parent.norm2.iter().zip(&overlap).map(|(n, o)| n - o * o).collect();
                let corr = parent.corr.iter().zip(&overlap).map(|(c, o)| c - slope * o).collect();
                let mut overlaps = parent.overlaps.clone();
                overlaps.push(overlap.into());
                let mut growth = parent.growth.clone();
                growth.push((1. + s.along.iter().zip(&parent.growth).map(|(h, a)| h.abs() * a).sum::<f64>()) / s.left);
                State { support: s.key, basis: s.basis, slopes: s.slopes, overlaps, growth, norm2, corr, residual: s.residual, rss: s.rss }
            })
            .collect();
        layer = next;
    }
    if best.is_empty() {
        return best;
    }
    let scores: Vec<f64> = best.iter().map(|(key, rss)| log_evidence(n as f64, key.len() as f64, *rss) - key.len() as f64 * (count as f64).ln()).collect();
    let errors: Vec<f64> = best.iter().map(|(_, rss)| *rss).collect();
    let (first, second) = (argmax(&scores), argmin(&errors));
    let mut picks = vec![best[first].clone()];
    if second != first {
        picks.push(best[second].clone());
    }
    picks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::subtract;

    fn noise(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    fn direct_search(bank: &[Vec<f64>], target: &[f64], n: usize) -> Vec<(Vec<usize>, f64)> {
        type Layer = (Vec<usize>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>, f64);
        let times = |v: &[f64]| -> Vec<f64> { bank.iter().map(|row| dot(row, v)).collect() };
        let mut layer: Vec<Layer> = vec![(Vec::new(), Vec::new(), vec![1.; bank.len()], times(target), 1.)];
        let mut best = Vec::new();
        for _ in 1..=(n / 4).min(7) {
            let mut children: Vec<(Vec<usize>, f64, usize, usize)> = Vec::new();
            for (parent, (support, _, norm2, corr, rss)) in layer.iter().enumerate() {
                let gain: Vec<f64> = corr.iter().zip(norm2).map(|(c, n)| if *n > 1e-10 { c * c / n } else { 0. }).collect();
                let negated: Vec<f64> = gain.iter().map(|g| -g).collect();
                let mut ids = eqfind_core::linalg::argpartition(&negated, gain.len().min(4) - 1);
                ids.truncate(4);
                for i in ids {
                    if gain[i] < 1e-8 * rss || support.contains(&i) {
                        continue;
                    }
                    let mut key = support.clone();
                    key.push(i);
                    key.sort_unstable();
                    if children.iter().all(|c| c.0 != key) {
                        children.push((key, rss - gain[i], parent, i));
                    }
                }
            }
            if children.is_empty() {
                break;
            }
            let values: Vec<f64> = children.iter().map(|c| c.1).collect();
            let mut next = Vec::new();
            for at in stable_order(&values).into_iter().take(4) {
                let (key, _, parent, i) = &children[at];
                let (_, basis, norm2, corr, _) = &layer[*parent];
                let mut v = bank[*i].clone();
                for b in basis {
                    let h = dot(&v, b);
                    v.iter_mut().zip(b).for_each(|(x, y)| *x -= h * y);
                }
                let left = length(&v);
                v.iter_mut().for_each(|x| *x /= left);
                let mut basis = basis.clone();
                basis.push(v.clone());
                let mut residual = target.to_vec();
                for b in &basis {
                    let h = dot(target, b);
                    residual.iter_mut().zip(b).for_each(|(x, y)| *x -= h * y);
                }
                let rss = dot(&residual, &residual);
                best.push((key.clone(), rss));
                if rss < 1e-22 {
                    return vec![(key.clone(), rss)];
                }
                let overlap = times(&v);
                let slope = dot(target, &v);
                let norm2 = norm2.iter().zip(&overlap).map(|(n, o)| n - o * o).collect();
                let corr = corr.iter().zip(&overlap).map(|(c, o)| c - slope * o).collect();
                next.push((key.clone(), basis, norm2, corr, rss));
            }
            layer = next;
        }
        if best.is_empty() {
            return best;
        }
        let scores: Vec<f64> = best
            .iter()
            .map(|(key, rss): &(Vec<usize>, f64)| log_evidence(n as f64, key.len() as f64, *rss) - key.len() as f64 * (bank.len() as f64).ln())
            .collect();
        let errors: Vec<f64> = best.iter().map(|(_, rss)| *rss).collect();
        let (first, second) = (argmax(&scores), argmin(&errors));
        let mut picks = vec![best[first].clone()];
        if second != first {
            picks.push(best[second].clone());
        }
        picks
    }

    fn unit(mut v: Vec<f64>) -> Vec<f64> {
        let size = length(&v);
        v.iter_mut().for_each(|x| *x /= size);
        v
    }

    fn agree(found: &[(Vec<usize>, f64)], expected: &[(Vec<usize>, f64)], label: &str) {
        assert_eq!(found.len(), expected.len(), "{label}");
        for ((key, rss), (want, error)) in found.iter().zip(expected) {
            assert_eq!(key, want, "{label}");
            assert!((rss - error).abs() <= 1e-10 * error.abs().max(1e-12), "{label}: {rss} vs {error}");
        }
    }

    #[test]
    fn cached_products_reproduce_the_direct_search() {
        let (rows, n) = (60, 40);
        for seed in 0..12 {
            let mut bank: Vec<Vec<f64>> = (0..rows).map(|i| unit(noise(n, 100 * seed + i as u64))).collect();
            bank[7] = bank[3].clone();
            bank[40] = bank[12].clone();
            let mut target = vec![0.; n];
            for (weight, i) in [(1.0, 3), (-0.7, 12), (0.4, 25), (0.05, 31)] {
                target.iter_mut().zip(&bank[i]).for_each(|(t, b)| *t += weight * b);
            }
            if seed % 2 == 1 {
                target.iter_mut().zip(noise(n, 9000 + seed)).for_each(|(t, e)| *t += 0.3 * e);
            }
            let target = unit(target);
            let expected = direct_search(&bank, &target, n);
            let views: Vec<&[f64]> = bank.iter().map(Vec::as_slice).collect();
            let mut fast = Bank::explicit(views, &vec![1.; rows]);
            let corr = fast.times(&[&target]).remove(0);
            agree(&supports(&mut fast, &target, corr, n), &expected, &format!("seed {seed}"));
        }
    }

    #[test]
    fn unprojected_rows_reach_the_supports_of_projected_ones() {
        let (rows, n, k) = (80, 48, 6);
        for seed in 0..10u64 {
            let mut span: Vec<Vec<f64>> = Vec::new();
            for l in 0..k {
                let mut v = noise(n, 50_000 + 31 * seed + l as u64);
                for b in &span {
                    let h = dot(&v, b);
                    v.iter_mut().zip(b).for_each(|(x, y)| *x -= h * y);
                }
                span.push(unit(v));
            }
            let views: Vec<&[f64]> = span.iter().map(Vec::as_slice).collect();
            let mut raw: Vec<Vec<f64>> = (0..rows)
                .map(|i| {
                    let inside = noise(k, 70_000 + 700 * seed + i as u64);
                    let mut row: Vec<f64> = noise(n, 90_000 + 900 * seed + i as u64).iter().map(|v| v * 10f64.powi(-(i % 5))).collect();
                    for (w, b) in inside.iter().zip(&span) {
                        row.iter_mut().zip(b).for_each(|(x, y)| *x += 3. * w * y);
                    }
                    row
                })
                .collect();
            raw[9] = raw[4].clone();
            let projected: Vec<Vec<f64>> = raw
                .iter()
                .map(|row| {
                    let mut v = row.clone();
                    reject(&mut v, &views);
                    unit(v)
                })
                .collect();
            let (mut scale, mut wobble, mut loose) = (Vec::new(), Vec::new(), Vec::new());
            for row in &raw {
                let mut along = vec![0.; k];
                dots(&views, &[row], &mut along);
                let energy = dot(row, row);
                let outside = energy - dot(&along, &along);
                let mut v = row.clone();
                subtract(&mut v, &along, &views);
                assert!((outside.sqrt() / length(&v) - 1.).abs() < 1e-6);
                scale.push(outside.sqrt());
                wobble.push(1e-13 * (energy / outside).sqrt());
                loose.push(1e-12 * energy / outside);
            }
            let mut target = vec![0.; n];
            for (weight, i) in [(1.0, 4), (0.5, 17), (-0.3, 33), (0.2, 61)] {
                target.iter_mut().zip(&projected[i]).for_each(|(t, b)| *t += weight * b);
            }
            if seed % 2 == 1 {
                let mut extra = noise(n, 4000 + seed);
                reject(&mut extra, &views);
                target.iter_mut().zip(extra).for_each(|(t, e)| *t += 0.2 * e);
            }
            let target = unit(target);
            let expected = direct_search(&projected, &target, n - k);
            let mut bank = Bank::raw(raw.iter().map(Vec::as_slice).collect(), &scale, wobble, loose, views.clone());
            let clean = bank.clean(&target);
            let corr = bank.times(&[&clean]).remove(0);
            agree(&supports(&mut bank, &target, corr, n - k), &expected, &format!("seed {seed}"));
        }
    }
}
