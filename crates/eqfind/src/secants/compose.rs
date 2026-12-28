//! Invert alternating products and sums before visiting the large dictionary.
//! One anchor and a rounded floating-point key do the inner-loop work. A hit
//! has to reconstruct the response (not the transformed residual) on every
//! lane, then replay on the complete panel.
use super::joins::{Index, Join, Word};
use super::{Bank, Columns, Expr, N, Op, Search, Trace};
use Join::{Add, Div, Mul};

#[derive(Clone, Copy)]
struct Probe {
    word: Word,
    pivot: f64,
    inv: f64,
}

#[inline(always)]
fn key(x: f64) -> u32 {
    let bits = (x.abs().to_bits() + (1 << 26)) >> 27;
    (bits as u32) ^ ((bits >> 32) as u32).wrapping_mul(0x9e3779b9)
}

struct Lookup<'a> {
    words: &'a [Word],
    slots: Vec<[u32; 2]>,
    mask: u32,
}

impl<'a> Lookup<'a> {
    fn new(index: &'a Index, bank: &Bank) -> Self {
        // Pack a fingerprint above the word index. Bucket address bits are
        // implicit, leaving two candidates in one 64-bit load.
        // An odd multiplier only permutes these power-of-two buckets;
        // the key already contains both the bucket and the fingerprint.
        let n = (index.words.len() + 1).next_power_of_two();
        let mut table = Self { words: &index.words, slots: vec![[0; 2]; n], mask: n as u32 - 1 };
        for (i, &w) in index.words.iter().enumerate() {
            let tag = key(w.at(bank, N / 2));
            for slot in &mut table.slots[(tag & table.mask) as usize] {
                if *slot == 0 {
                    *slot = (tag & !table.mask) | (i as u32 + 1);
                    break;
                }
                if (*slot ^ tag) & !table.mask == 0 {
                    break;
                }
            }
        }
        table
    }

    #[inline(always)]
    fn possible(&self, x: f64) -> bool {
        let tag = key(x);
        let [a, b] = self.slots[(tag & self.mask) as usize];
        ((a ^ tag) & !self.mask == 0) | ((b ^ tag) & !self.mask == 0)
    }

    #[inline(always)]
    fn find(&self, x: f64) -> Option<Word> {
        let tag = key(x);
        let [a, b] = self.slots[(tag & self.mask) as usize];
        let hit = if (a ^ tag) & !self.mask == 0 { a } else { b };
        if hit != 0 && (hit ^ tag) & !self.mask == 0 { Some(self.words[(hit & self.mask) as usize - 1]) } else { None }
    }
}

struct Circuit {
    outer: Join,
    head: Word,
    inner: Join,
    next: Word,
    last: Word,
}

impl Circuit {
    #[inline(never)]
    fn reconstruct(&self, search: &Search, y: &Trace) -> Option<Expr> {
        let b = &search.bank;
        let k = N / 2;
        let r = self.inner.inverse(self.outer.inverse(y[k], self.head.at(b, k)), self.next.at(b, k));
        let sign = (self.last.at(b, k) * r).signum();
        for (i, &obs) in y.iter().enumerate() {
            let t = self.inner.restore(self.next.at(b, i), sign * self.last.at(b, i));
            let value = self.outer.restore(self.head.at(b, i), t);
            if !((value - obs).abs() <= 1e-10 * obs.abs() + search.floor) {
                return None;
            }
        }
        let term = self.last.expr(b);
        let rest = self.inner.expr(self.next.expr(b), if sign < 0. { -term } else { term });
        let law = self.outer.expr(self.head.expr(b), rest);
        search.accept(&law, &Columns::new(search.x)).then_some(law)
    }
}

impl Search<'_> {
    #[inline(never)]
    pub(super) fn compose(&self, index: &Index, y: Trace) -> Option<Expr> {
        let b = &self.bank;
        let mut heads = Vec::new();
        let mut simple = Vec::new();
        let mut pairs = Vec::new();
        let at = N / 2;
        // A shared generator pays for itself only once. This keeps the
        // degree of the search bounded even with many secondary letters.
        let generator = |mut i: u16| {
            while let Op::Map(link, child) = b.ops[i as usize] {
                if matches!(b.ops[child as usize], Op::Axis(_)) {
                    return Some(link);
                }
                i = child;
            }
            None
        };
        for &w in &index.words {
            let l = w.left as usize;
            let cost = b.costs[l];
            if cost > 3 || w.factor.abs() > 1 {
                continue;
            }
            let pivot = w.at(b, at);
            if !pivot.is_normal() {
                continue;
            }
            let probe = Probe { word: w, pivot, inv: pivot.recip() };
            if w.factor == 0 {
                simple.push(probe);
                heads.push(probe);
                continue;
            }
            let other = b.costs[w.right as usize];
            if other > 3 {
                continue;
            }
            let shared = cost >= 2 && other >= 2 && generator(w.left).is_some_and(|g| Some(g) == generator(w.right));
            if cost == 2 && other == 2 && shared || w.right == 0 && cost <= 2 {
                heads.push(probe);
            }
            if w.right == 0 && cost <= 2 {
                simple.push(probe);
            } else if cost + other <= 3 || cost + other == 4 && cost.min(other) == 1 || shared && cost + other <= 5 {
                pairs.push(probe);
            }
        }
        let table = Lookup::new(index, b);
        let singles = simple.len();
        simple.extend(pairs);
        for &a in &heads {
            for outer in [Mul, Div, Add(-1.), Add(1.), Add(2.), Add(-2.)] {
                let additive = matches!(outer, Add(_));
                if !additive && a.word.factor != 0 {
                    continue;
                }
                if matches!(outer,Add(v) if v.abs()>1.) && a.word.factor != 0 {
                    break;
                }
                let v = outer.inverse(y[at], a.pivot);
                if !v.is_normal() || additive && a.pivot.abs() > 1e6 * y[at].abs() {
                    continue;
                }
                let count = if matches!(outer, Add(1. | -1.)) { simple.len() } else { singles };
                for block in simple[..count].chunks(4) {
                    // Issue independent probes together. On a hit, replay
                    // the block in dictionary order, including both signs.
                    if additive && let [p, q, r, s] = block {
                        let hit = |t: &Probe| table.possible(v * t.inv) | table.possible(v * t.pivot);
                        if !(hit(p) | hit(q) | hit(r) | hit(s)) {
                            continue;
                        }
                    }
                    for q in block {
                        if !additive && q.pivot.abs() > 1e6 * v.abs() {
                            continue;
                        }
                        let values = if additive { [(v * q.inv, Mul), (v * q.pivot, Div)] } else { [(v - q.pivot, Add(1.)), (v + q.pivot, Add(-1.))] };
                        for (t, inner) in values {
                            if let Some(last) = table.find(t)
                                && let Some(law) = (Circuit { outer, head: a.word, inner, next: q.word, last }).reconstruct(self, &y)
                            {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}
