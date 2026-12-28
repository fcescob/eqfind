//! A scalar linear functional turns sparse additive identities into a
//! complement lookup. Keep the signs out of the index: in each split one
//! side can be negated as a whole. A hit must agree on every trace lane,
//! then survive a full replay. The hash never decides equality.
use super::{Expr, N, Path, Search, Step, Trace, dot};

#[derive(Clone, Copy)]
struct Part {
    sum: f64,
    left: i32,
    right: i32,
}

fn signature(v: &Trace) -> f64 {
    let mut h = [0.; 4];
    for (j, row) in v.as_chunks::<4>().0.iter().enumerate() {
        for k in 0..4 {
            h[k] += row[k] * (j + 1) as f64;
        }
    }
    h[0] - 0.37 * h[1] + 0.23 * h[2] + 0.71 * h[3]
}

#[inline]
fn tag(x: f64) -> u32 {
    let bits = (x.abs() * 4294967296.).round() as u64;
    (bits.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as u32
}

struct Table {
    entries: Vec<Part>,
    slots: Vec<u64>,
    mask: usize,
    singles: usize,
}

impl Table {
    #[inline]
    fn find(&self, x: f64) -> Option<Part> {
        let key = tag(x);
        let pos = key as usize & self.mask;
        // No deletions: a matching key cannot occur past an empty
        // slot. Test the entire probe window with one miss branch.
        let &[a, b, c] = self.slots[pos..].first_chunk::<3>()?;
        let slot = if (a >> 32) as u32 == key {
            a
        } else if (b >> 32) as u32 == key {
            b
        } else {
            c
        };
        if slot == 0 || (slot >> 32) as u32 != key {
            return None;
        }
        let part = self.entries[slot as u32 as usize - 1];
        ((part.sum.abs() - x.abs()).abs() <= 5e-12).then_some(part)
    }

    fn new(search: &Search) -> Self {
        const LIMIT: usize = 180;
        let mut entries = Vec::with_capacity(search.basis.words.len() + LIMIT * LIMIT);
        let mut cheap = Vec::new();
        for (i, w) in search.basis.words.iter().enumerate() {
            if w.loaded || !(1e-27..1e5).contains(&search.basis.norms[i]) {
                continue;
            }
            let sum = signature(&search.basis.cols[i]);
            let cost = search.bank.costs[w.id as usize];
            let part = Part { sum, left: i as i32 + 1, right: 0 };
            if cost <= 5 && !matches!(search.bank.ops[w.id as usize], super::Op::Sum(..)) {
                // Prefer a product of short fields to a long unary chain.
                let rank = match search.bank.ops[w.id as usize] {
                    super::Op::Product(a, b) if search.bank.costs[a as usize].min(search.bank.costs[b as usize]) == 1 => 2,
                    super::Op::Product(..) => cost - 2,
                    _ => cost,
                };
                cheap.push((rank, part));
            }
            entries.push(part);
        }
        let singles = entries.len();
        cheap.sort_by_key(|&(cost, _)| cost);
        cheap.truncate(LIMIT);
        for (i, &(_, p)) in cheap.iter().enumerate() {
            for &(_, q) in &cheap[..=i] {
                entries.push(Part { sum: p.sum + q.sum, left: p.left, right: q.left });
                entries.push(Part { sum: p.sum - q.sum, left: p.left, right: -q.left });
            }
        }
        let size = (entries.len() * 2).next_power_of_two();
        let mut table = Table { entries, slots: vec![0; size + 2], mask: size - 1, singles };
        for (i, part) in table.entries.iter().enumerate() {
            let key = tag(part.sum);
            let pos = key as usize & table.mask;
            for v in &mut table.slots[pos..pos + 3] {
                if *v == 0 {
                    *v = (u64::from(key) << 32) | (i as u64 + 1);
                    break;
                }
                if (*v >> 32) as u32 == key {
                    break;
                }
            }
        }
        table
    }

    fn complete(&self, search: &mut Search, path: &Path, depth: usize, singles_only: bool) -> Option<Expr> {
        if self.entries.is_empty() || search.trials == 0 {
            return None;
        }
        let goal = signature(&path.rem);
        let entries = if singles_only { &self.entries[..self.singles] } else { &self.entries };
        for &p in entries {
            for s in [1, -1] {
                let rem = goal - f64::from(s) * p.sum;
                if let Some(q) = self.find(rem) {
                    let sign = if rem.is_sign_negative() == q.sum.is_sign_negative() { 1 } else { -1 };
                    let mut out = path.steps;
                    let mut n = depth;
                    let mut valid = true;
                    for entry in [s * p.left, s * p.right, sign * q.left, sign * q.right] {
                        if entry == 0 {
                            continue;
                        }
                        let index = entry.unsigned_abs() - 1;
                        let coeff = entry.signum();
                        if out[..n].iter().any(|e| e.index == index && e.coeff.signum() != coeff) {
                            valid = false;
                            break;
                        }
                        out[n] = Step { index, coeff };
                        n += 1;
                    }
                    if !valid {
                        continue;
                    }
                    let mut r = path.rem;
                    for step in &out[depth..n] {
                        let w = &search.basis.cols[step.index as usize];
                        for k in 0..N {
                            r[k] -= f64::from(step.coeff) * w[k];
                        }
                    }
                    if dot(&r, &r) < 1e-24
                        && let Some(law) = search.finish(&out[..n], &[])
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

impl Search<'_> {
    pub(super) fn circuits(&mut self, heads: &[(Path, usize)]) -> Option<Expr> {
        if self.trials == 0 {
            return None;
        }
        let pairs = Table::new(self);
        for (path, d) in heads {
            if let Some(law) = pairs.complete(self, path, *d, false) {
                return Some(law);
            }
        }
        // An inexpensive but inaccurate projection can displace an
        // expensive dominant term in the beam. Retain the best absolute
        // fits too. Their complements need at most one pair lookup.
        let (initial, _) = heads.first()?;
        let mut strongest = [(initial.loss * 0.1, 0usize, 1); 6];
        for p in &pairs.entries[..pairs.singles] {
            let i = p.left as usize - 1;
            let norm = self.basis.norms[i];
            if !(0.3 * initial.loss..2. * initial.loss).contains(&norm) {
                continue;
            }
            let corr = dot(&initial.rem, &self.basis.cols[i]);
            let error = initial.loss + norm - 2. * corr.abs();
            if error < strongest[5].0 {
                let slot = strongest.partition_point(|p| p.0 < error);
                strongest[slot..].rotate_right(1);
                strongest[slot] = (error, i, corr.signum() as i32);
            }
        }
        for (error, i, coeff) in strongest {
            if error >= initial.loss * 0.1 {
                break;
            }
            let mut path = *initial;
            path.steps[0] = Step { index: i as u32, coeff };
            for (v, &t) in path.rem.iter_mut().zip(&self.basis.cols[i]) {
                *v -= f64::from(coeff) * t;
            }
            if let Some(law) = pairs.complete(self, &path, 1, true) {
                return Some(law);
            }
        }
        None
    }
}
