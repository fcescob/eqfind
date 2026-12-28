use eqfind_core::linalg::{dot, lstsq};

use crate::Witness;
use crate::base::{Abort, Base, Fit, Scratch, fit};
use crate::chart::{Word, arity};
use crate::frontier::frontiers;
use crate::render::{Panel, recover};

type Extension<'a> = dyn FnMut(&mut Scratch, Word, &[f64]) -> Result<bool, Abort> + 'a;

fn extend(scratch: &mut Scratch, base: &Base, word: Word, p: &[f64], y: &[f64], interior: bool, each: &mut Extension) -> Result<bool, Abort> {
    if scratch.project(base, word.ops(), p, y, true).is_none() || !scratch.tangent_is_finite() {
        return Ok(false);
    }
    let r = scratch.r.clone();
    let tangent = scratch.tangent();
    let mut positions = vec![word.len()];
    if interior && let Some(at) = word.ops().iter().rposition(|&op| op == b'S') {
        positions.push(at);
    }
    for pos in positions {
        let (prefix, suffix) = word.ops().split_at(pos);
        let j = p.len() - suffix.iter().map(|&op| arity(op)).sum::<usize>();
        let mut q = p.to_vec();
        q.insert(j, 0.0002);
        if scratch.project(base, word.inserted(pos, b'E').ops(), &q, y, false).is_none() {
            continue;
        }
        let mut v: Vec<f64> = scratch.r.iter().zip(&r).map(|(moved, held)| (moved - held) * 1e4).collect();
        let along = tangent.matvec(&lstsq(&tangent, &v, Some(1e-10))?.x);
        v.iter_mut().zip(&along).for_each(|(v, a)| *v -= a);
        let norm = dot(&v, &v);
        if norm < 1e-13 {
            continue;
        }
        let c = -dot(&v, &r) / norm;
        if !(1e-5 < c.abs() && c.abs() < 2.) {
            continue;
        }
        for (op, k) in [(b'L', -2. * c), (b'E', 2. * c), (b'R', -c)] {
            if op == b'R' && prefix.last() == Some(&b'R') {
                continue;
            }
            q.copy_from_slice(&p[..j].iter().chain(&[0.]).chain(&p[j..]).copied().collect::<Vec<f64>>());
            q[j] = if op == b'E' { k } else { k.clamp(-0.85, 0.85) };
            if !suffix.is_empty() && (k < 0.) != (op == b'R') {
                q[j + 1] *= -1.;
            }
            if each(scratch, word.inserted(pos, op), &q)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(crate) fn search(panel: &Panel, base: &Base, y: &[f64], center: f64, size: f64, deep: bool) -> Result<Option<Vec<Witness>>, Abort> {
    let scratch = &mut Scratch::default();
    if scratch.project(base, &[], &base.initial, y, false).is_none() {
        return Ok(None);
    }
    if dot(&scratch.r, &scratch.r) < 0.05 {
        let result = fit(scratch, base, &[], &[], y, 18, false)?;
        if let Some(found) = recover(panel, base, Word::default(), result.as_ref(), center, size) {
            return Ok(Some(found));
        }
    }
    if !scratch.primitive(base, &base.initial, false) {
        return Ok(None);
    }
    let u = scratch.u.clone();
    let mut beam: Vec<(Word, Fit)> = Vec::new();
    let mut level = 0;
    let mut found = None;
    frontiers(&u, y, deep, &mut |seeds| {
        let limit = if deep { [10, 40, 30, 24][level] } else { [10, 30, 4][level] };
        for seed in seeds.iter().take(limit) {
            if seed.score > if deep { 0.29 } else { 0.13 } {
                continue;
            }
            let steps = if base.quotient && deep {
                42
            } else if deep {
                25
            } else {
                15
            };
            let result = fit(scratch, base, seed.word.ops(), &seed.start, y, steps, false)?;
            if let Some(witnesses) = recover(panel, base, seed.word, result.as_ref(), center, size) {
                found = Some(witnesses);
                return Ok(true);
            }
            if (level == 1 || level == 2)
                && let Some(result) = result
                && result.loss < 0.001
            {
                match beam.iter_mut().find(|(word, _)| *word == seed.word) {
                    Some((_, held)) => {
                        if result.loss < held.loss {
                            *held = result;
                        }
                    }
                    None => beam.push((seed.word, result)),
                }
            }
        }
        let here = level;
        level += 1;
        if here == 0 || here >= 3 || (!deep && here > 1) {
            return Ok(false);
        }
        let mut parents: Vec<&(Word, Fit)> = beam.iter().collect();
        parents.sort_by(|a, b| a.1.loss.partial_cmp(&b.1.loss).unwrap_or(std::cmp::Ordering::Equal));
        parents.truncate(if deep { 5 } else { 2 });
        let mut children: Vec<(Word, Fit)> = Vec::new();
        for (parent, held) in parents {
            let stopped = extend(scratch, base, *parent, &held.p, y, here == 2, &mut |scratch, word, start| {
                let result = fit(scratch, base, word.ops(), start, y, if deep { 55 } else { 15 }, true)?;
                if let Some(witnesses) = recover(panel, base, word, result.as_ref(), center, size) {
                    found = Some(witnesses);
                    return Ok(true);
                }
                if here == 1
                    && let Some(result) = result
                    && result.loss < held.loss
                {
                    match children.iter_mut().find(|(known, _)| *known == word) {
                        Some((_, child)) => *child = result,
                        None => children.push((word, result)),
                    }
                }
                Ok(false)
            })?;
            if stopped {
                return Ok(true);
            }
        }
        beam = children;
        Ok(false)
    })?;
    Ok(found)
}
