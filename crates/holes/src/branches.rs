use std::f64::consts::{FRAC_PI_2, TAU};
use std::ops::Range;

use rayon::prelude::*;

use crate::PROBES;
use crate::support::{Column, max_abs, round_to};

const RUN: usize = 256;
const PARALLEL: usize = 1 << 16;
const LOOKUP: usize = 16;

// The lookup only consumes the first ratio >= key - 2e-9, and only
// within 4e-9 of key. Index a slightly coarser dyadic grid: at most two
// cells intersect the window. Keep insertion order as the tie-break.
struct Keys {
    heads: Vec<u32>,
    entries: Vec<(f64, u32, u32)>,
    largest: (f64, usize),
}

impl Keys {
    fn bucket(&self, x: f64) -> usize {
        let cell = (x * (1 << 22) as f64).floor() as i64;
        (cell ^ (cell >> 16)) as usize & (self.heads.len() - 1)
    }

    fn new(f: &[Column], width: usize) -> (Self, Vec<usize>) {
        let mut keys = Keys { heads: vec![u32::MAX; f.len().next_power_of_two()], entries: Vec::with_capacity(f.len()), largest: (f64::NEG_INFINITY, 0) };
        let mut small = Vec::new();
        let mut seen = rustc_hash::FxHashSet::default();
        for (i, x) in f.iter().enumerate() {
            let ratio = (x[2] - x[0]) / (x[1] - x[0]);
            if !ratio.is_finite() {
                continue;
            }
            let ratio = round_to(ratio, 1e9) + 0.;
            if i < width && small.len() < 100 && seen.insert(ratio.to_bits()) {
                small.push(i);
            }
            if ratio > keys.largest.0 || keys.entries.is_empty() {
                keys.largest = (ratio, i);
            }
            let bucket = keys.bucket(ratio);
            let head = &mut keys.heads[bucket];
            if *head != u32::MAX && keys.entries[*head as usize].0 == ratio {
                continue;
            }
            keys.entries.push((ratio, i as u32, *head));
            *head = (keys.entries.len() - 1) as u32;
        }
        (keys, small)
    }

    fn find(&self, key: f64) -> Option<usize> {
        let lo = key - 2e-9;
        // The sorted lower bound is clamped to the last distinct key.
        let mut best = self.largest;
        let mut visit = |bucket: usize| {
            let mut entry = self.heads[bucket];
            while entry != u32::MAX {
                let (r, id, next) = self.entries[entry as usize];
                if r >= lo && r <= best.0 {
                    best = (r, id as usize);
                }
                entry = next;
            }
        };
        let (first, last) = (self.bucket(lo), self.bucket(key + 4e-9));
        visit(first);
        if first != last {
            visit(last);
        }
        ((best.0 - key).abs() < 4e-9).then_some(best.1)
    }
}

pub struct Branch {
    pub left: usize,
    pub right: usize,
    pub row: usize,
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub op: u8,
}

fn phase(b: f64, trig: bool) -> (f64, u8) {
    if !trig {
        return (b, 4);
    }
    let quarter = (b / FRAC_PI_2).round_ties_even();
    let rest = b - quarter * FRAC_PI_2;
    (if rest.abs() < 1e-11 { 0. } else { rest }, (quarter as i64).rem_euclid(4) as u8)
}

fn fold(arg: f64, trig: bool) -> f64 {
    if trig { arg.cos() } else { arg * arg }
}

#[inline(always)]
fn may_fold(arg: f64, angle: f64) -> bool {
    let reduced = (arg - (arg * (1. / TAU)).round_ties_even() * TAU).abs();
    let (bounded, near) = (arg.abs() < 1e9, (reduced - angle).abs() <= 1e-3);
    near | !bounded
}

#[inline]
fn folds_to(arg: f64, trig: bool, value: f64, angle: f64, tolerance: f64) -> bool {
    if trig && !may_fold(arg, angle) {
        return false;
    }
    (fold(arg, trig) - value).abs() < tolerance
}

fn phase_pairs(f: &[Column], ids: &[usize], y: &[Column], theta: &[Column], rows: &[usize], trig: bool, each: &mut dyn FnMut(Branch) -> bool) -> bool {
    struct Pair {
        left: usize,
        right: usize,
        det: f64,
        p: f64,
        q: f64,
    }
    let delta = |i: usize| [f[i][1] - f[i][0], f[i][2] - f[i][0], f[i][3] - f[i][0]];
    let mut pairs = Vec::with_capacity(ids.len() * ids.len().saturating_sub(1) / 2);
    for (at, &left) in ids.iter().enumerate() {
        let [xl, ul, vl] = delta(left);
        for &right in &ids[at + 1..] {
            let [xr, ur, vr] = delta(right);
            let det = xl * ur - ul * xr;
            pairs.push(Pair { left, right, det, p: (vl * ur - ul * vr) / det, q: (xl * vr - vl * xr) / det });
        }
    }
    const WIND: i32 = 3;
    const OFFSETS: usize = 2 * (2 * WIND as usize + 1);
    let wind: Vec<f64> = if trig { (-WIND..=WIND).map(|k| TAU * k as f64).collect() } else { vec![0.] };
    let count = rows.len().min(if trig { 6 } else { 24 });
    let parallel = crate::support::parallel();
    let scan = |k: usize| {
        let (y, theta) = (&y[k], &theta[k]);
        let lifts = |anchor: f64| -> Vec<f64> { [1., -1.].iter().flat_map(|s| wind.iter().map(move |w| anchor * s + w)).map(|l| l - theta[0]).collect() };
        let (da, db) = (lifts(theta[1]), lifts(theta[2]));
        let tolerance = 1e-7 * max_abs(y);
        let check = |pair: &Pair, da: f64, db: f64| {
            let (l, r) = (&f[pair.left], &f[pair.right]);
            let a = (da * (r[2] - r[0]) - db * (r[1] - r[0])) / pair.det;
            let b = (db * (l[1] - l[0]) - da * (l[2] - l[0])) / pair.det;
            let c = theta[0] - a * l[0] - b * r[0];
            if !(0..PROBES).all(|t| (fold(a * l[t] + b * r[t] + c, trig) - y[t]).abs() < tolerance) {
                return None;
            }
            let (c, op) = phase(c, trig);
            Some(Branch { left: pair.left, right: pair.right, row: rows[k], a, b, c, op })
        };
        let collisions = |run: Range<usize>| {
            let mut found = Vec::new();
            for pair in &pairs[run] {
                if found.len() >= 6 {
                    break;
                }
                if trig {
                    // Coarsely screen all windings in parallel with 16-bit
                    // turns. Below 1e9 radians, may_fold's 1e-3 window spans
                    // 10.44 ticks; rounding both summands and the angle adds
                    // at most 1.5 ticks (and <0.01 from floating arithmetic).
                    let offsets: [f64; OFFSETS] = std::array::from_fn(|j| pair.q * db[j]);
                    let turns = |x: f64| (x * (65536. / TAU)).round_ties_even() as i64 as u16;
                    let tick = offsets.map(turns);
                    let bounded = offsets.iter().all(|q| q.abs() < 5e8);
                    let angle = turns(theta[3]);
                    for &da in &da {
                        let partial = theta[0] + pair.p * da;
                        if bounded && partial.abs() < 5e8 {
                            let t = turns(partial);
                            let near = tick.iter().fold(false, |any, &q| {
                                let d = t.wrapping_add(q) as i16;
                                any | (d.unsigned_abs().abs_diff(angle) <= 13)
                            });
                            if !near {
                                continue;
                            }
                        }
                        for (j, &q) in offsets.iter().enumerate() {
                            if folds_to(partial + q, true, y[3], theta[3], tolerance)
                                && let Some(hit) = check(pair, da, db[j])
                            {
                                found.push(hit);
                            }
                        }
                    }
                } else {
                    for &da in &da {
                        let partial = theta[0] + pair.p * da;
                        for &db in &db {
                            if folds_to(partial + pair.q * db, false, y[3], theta[3], tolerance)
                                && let Some(hit) = check(pair, da, db)
                            {
                                found.push(hit);
                            }
                        }
                    }
                }
            }
            found
        };
        if pairs.len() * da.len() * db.len() < PARALLEL || !parallel {
            collisions(0..pairs.len())
        } else {
            let parts: Vec<_> = (0..pairs.len().div_ceil(RUN)).into_par_iter().map(|part| collisions(part * RUN..pairs.len().min((part + 1) * RUN))).collect();
            parts.into_iter().flatten().take(6).collect()
        }
    };
    let matches: Vec<_> = if count * pairs.len() * wind.len().pow(2) * 4 < PARALLEL || !parallel {
        (0..count).map(scan).collect()
    } else {
        (0..count).into_par_iter().map(scan).collect()
    };
    matches.into_iter().any(|hits| hits.into_iter().take(6).any(&mut *each))
}

pub fn branches(f: &[Column], z: &[Column], width: usize, each: &mut dyn FnMut(Branch) -> bool) -> bool {
    let (keys, small) = Keys::new(f, width);
    if keys.entries.is_empty() {
        return false;
    }
    let winds: Vec<f64> = (-6..7).map(|k| k as f64 * TAU).collect();
    for trig in [true, false] {
        let rows: Vec<usize> =
            (0..z.len()).filter(|&j| if trig { max_abs(&z[j]) <= 1. } else { z[j].iter().all(|v| *v >= 0.) }).take(if trig { 96 } else { 512 }).collect();
        if rows.is_empty() {
            continue;
        }
        let y: Vec<Column> = rows.iter().map(|&j| z[j]).collect();
        let theta: Vec<Column> = y.iter().map(|c| c.map(|v| if trig { v.acos() } else { v.sqrt() })).collect();
        let matches = |j: usize| {
            let theta = &theta[j];
            let lifts = |anchor: f64| -> Vec<f64> {
                let reflected = [anchor, -anchor];
                if trig {
                    reflected.iter().flat_map(|r| winds.iter().map(move |w| r + w)).map(|l| l - theta[0]).collect()
                } else {
                    reflected.iter().map(|r| r - theta[0]).collect()
                }
            };
            let (u, v) = (lifts(theta[1]), lifts(theta[2]));
            let mut found = Vec::new();
            for &v in &v {
                for &u in &u {
                    let key = v / u;
                    if let Some(id) = keys.find(key) {
                        found.push((id, u));
                    }
                }
            }
            found
        };
        let lookups = rows.len() * if trig { 4 * winds.len() * winds.len() } else { 4 };
        let found: Vec<Vec<(usize, f64)>> = if lookups * LOOKUP < PARALLEL || !crate::support::parallel() {
            (0..rows.len()).map(matches).collect()
        } else {
            (0..rows.len()).into_par_iter().map(matches).collect()
        };
        let mut emitted = 0;
        'rows: for (j, found) in found.iter().enumerate() {
            let (y, theta) = (&y[j], &theta[j]);
            let tolerance = 1e-6 * max_abs(y);
            for &(i, u) in found {
                let x = &f[i];
                let slope = u / (x[1] - x[0]);
                let bias = theta[0] - slope * x[0];
                if (0..PROBES).all(|t| (fold(slope * x[t] + bias, trig) - y[t]).abs() < tolerance) {
                    let (c, op) = phase(bias, trig);
                    if each(Branch { left: i, right: i, row: rows[j], a: slope, b: 0., c, op }) {
                        return true;
                    }
                    emitted += 1;
                    if emitted == 12 {
                        break 'rows;
                    }
                }
            }
        }
        if phase_pairs(f, &small, &y, &theta, &rows, trig, each) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_match_crosses_a_ratio_cell_boundary_and_keeps_the_first_tie() {
        let x: Column = [0., 1., 1., 0.5, 0.75, -0.5, 1.25, 2., 1.5, -0.75];
        let target = x.map(|v| (2. * v + 3.).powi(2));
        // The lower bound is just below 1. Both of the first two ratios
        // round to 1, but only the first column replays on the other probes.
        let mut alias = x;
        alias[2] += 2e-10;
        alias[4] = 5.;
        let mut upper = x;
        upper[2] = 2.;
        let found = branches(&[x, alias, upper], &[target], 3, &mut |m| m.left == m.right && m.op == 4 && ((m.a * 2.5 + m.c).powi(2) - 64.).abs() < 1e-10);
        assert!(found);
    }
}
