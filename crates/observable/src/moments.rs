use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use eqfind_core::Mat;
use eqfind_core::linalg::{axpy, dot, qr_r};

use crate::observables::words;
use crate::support::{comb, positive_prefix, triangular_inverse};

const INDEPENDENT: f64 = 3.2e-5;

const DISTANT: f64 = 3e-8;

const POWERS: usize = 5;

pub(crate) enum Module {
    Independent,
    Open(Option<Mat>),
}

struct Block {
    power: usize,
    start: usize,
    end: usize,
    offset: usize,
}

struct Chain {
    members: Vec<usize>,
    blocks: Vec<Block>,
    scale: Vec<f64>,
}

struct Solved {
    factor: Mat,
    independent: Vec<bool>,
    position: Vec<u32>,
}

pub(crate) struct Screen<'a> {
    h: &'a Mat,
    powers: Vec<Vec<f64>>,
    shapes: Vec<Vec<usize>>,
    width: usize,
    independent: Vec<bool>,
    chain_of: Vec<Option<usize>>,
    chains: Vec<Chain>,
    solved: Vec<OnceLock<Solved>>,
}

fn within(a: &[usize], b: &[usize]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y)
}

type ProductCache = Mutex<HashMap<(usize, usize), Arc<Vec<u32>>>>;

static PRODUCTS: LazyLock<ProductCache> = LazyLock::new(Default::default);

pub(crate) fn products(d: usize, width: usize) -> Arc<Vec<u32>> {
    if let Some(found) = PRODUCTS.lock().expect("product cache").get(&(d, width)) {
        return found.clone();
    }
    let degree = (0..).find(|&o| comb(d + o, d) >= width).expect("a finite width");
    let low = words(d, degree);
    let high = words(d, 2 * degree);
    let position: HashMap<&[usize], u32> = high.iter().enumerate().map(|(i, w)| (w.as_slice(), i as u32)).collect();
    let mut table = vec![0u32; width * width];
    let mut merged = Vec::with_capacity(2 * degree);
    for a in 0..width {
        for b in a..width {
            merged.clear();
            merged.extend_from_slice(&low[a]);
            merged.extend_from_slice(&low[b]);
            merged.sort_unstable();
            let at = position[merged.as_slice()];
            table[a * width + b] = at;
            table[b * width + a] = at;
        }
    }
    let built = Arc::new(table);
    PRODUCTS.lock().expect("product cache").entry((d, width)).or_insert(built).clone()
}

fn degree_of(d: usize, width: usize) -> usize {
    (0..).find(|&o| comb(d + o, d) >= width).expect("a finite width")
}

struct Moments {
    width: usize,
    product: Arc<Vec<u32>>,
    by_power: Vec<Vec<f64>>,
}

impl Moments {
    fn new(scaled: &Mat, target: &[f64], shapes: &[Vec<usize>], width: usize) -> Moments {
        let d = scaled.cols();
        let mut reach: Vec<Option<usize>> = vec![None; 2 * POWERS - 1];
        for shape in shapes {
            for i in (0..POWERS).filter(|&i| shape[i] > 0) {
                for j in (i..POWERS).filter(|&j| shape[j] > 0) {
                    let degree = degree_of(d, shape[i]) + degree_of(d, shape[j]);
                    let slot = &mut reach[i + j];
                    *slot = Some(slot.map_or(degree, |known| known.max(degree)));
                }
            }
        }
        let highest = reach.iter().flatten().copied().max().unwrap_or(0);
        let counts: Vec<usize> = reach.iter().map(|r| r.map_or(0, |degree| comb(d + degree, d))).collect();
        let mut by_power: Vec<Vec<f64>> = counts.iter().map(|&count| vec![0.; count]).collect();
        words(d, highest).for_each_row(scaled, |r, row| {
            let mut weight = 1.;
            for (sums, &count) in by_power.iter_mut().zip(&counts) {
                if count > 0 {
                    axpy(weight, &row[..count], sums);
                }
                weight *= target[r];
            }
        });
        Moments { width, product: products(d, width), by_power }
    }

    #[inline]
    fn get(&self, (i, a): (usize, usize), (j, b): (usize, usize)) -> f64 {
        self.by_power[i + j][self.product[a * self.width + b] as usize]
    }
}

fn chain_blocks(shapes: &[Vec<usize>], chain: &[usize]) -> (Vec<Block>, usize) {
    let mut blocks = Vec::new();
    let mut offset = 0;
    let mut inner = vec![0; POWERS];
    for &member in chain.iter().rev() {
        for (power, (&start, &end)) in inner.iter().zip(&shapes[member]).enumerate() {
            if end > start {
                blocks.push(Block { power, start, end, offset });
                offset += end - start;
            }
        }
        inner.clone_from(&shapes[member]);
    }
    (blocks, offset)
}

fn chain_scale(blocks: &[Block], moments: &Moments) -> Vec<f64> {
    blocks.iter().flat_map(|block| (block.start..block.end).map(|a| moments.get((block.power, a), (block.power, a)).sqrt())).collect()
}

impl Screen<'_> {
    fn solve(&self, chain: &Chain) -> Solved {
        let n = self.h.rows();
        let total = chain.scale.len();
        let mut z = Mat::zeros(n, total);
        for (r, row) in z.as_mut_slice().chunks_exact_mut(total).enumerate() {
            let source = self.h.row(r);
            for block in &chain.blocks {
                let power = self.powers[block.power][r];
                let cells = row[block.offset..].iter_mut().zip(&chain.scale[block.offset..]);
                for ((value, length), monomial) in cells.zip(&source[block.start..block.end]) {
                    *value = monomial * power / length;
                }
            }
        }
        let factor = qr_r(&z);
        let mut position = vec![0u32; POWERS * self.width];
        for block in &chain.blocks {
            let slots = &mut position[block.power * self.width..][block.start..block.end];
            slots.iter_mut().zip(block.offset..).for_each(|(slot, at)| *slot = at as u32);
        }
        let mut independent = vec![false; chain.members.len()];
        if let Some(inverse) = triangular_inverse(&factor) {
            let mut lengths = vec![0.; total];
            let mut done = 0;
            for (slot, &member) in chain.members.iter().enumerate().rev() {
                let prefix: usize = self.shapes[member].iter().sum();
                let mut longest = 0f64;
                for (j, length) in lengths.iter_mut().enumerate().take(prefix) {
                    let from = done.max(j);
                    let fresh = &inverse.row(j)[from..prefix];
                    *length += dot(fresh, fresh);
                    if *length > longest || length.is_nan() {
                        longest = *length;
                    }
                }
                done = prefix;
                independent[slot] = longest.is_finite() && longest > 0. && 1. / longest.sqrt() >= DISTANT;
            }
        }
        Solved { factor, independent, position }
    }

    pub(crate) fn module(&self, index: usize) -> Module {
        if self.independent[index] {
            return Module::Independent;
        }
        let Some(at) = self.chain_of[index] else { return Module::Open(None) };
        let chain = &self.chains[at];
        let solved = self.solved[at].get_or_init(|| self.solve(chain));
        let slot = chain.members.iter().position(|&m| m == index).expect("a member of its chain");
        if solved.independent[slot] {
            return Module::Independent;
        }
        let shape = &self.shapes[index];
        let order: Vec<u32> = (0..POWERS).flat_map(|i| (0..shape[i]).map(move |a| (i, a))).map(|(i, a)| solved.position[i * self.width + a]).collect();
        let size = order.len();
        let mut out = Mat::zeros(size, size);
        for (row, source) in out.as_mut_slice().chunks_exact_mut(size).zip(solved.factor.row_iter()) {
            for (value, &from) in row.iter_mut().zip(&order) {
                *value = source[from as usize];
            }
        }
        Module::Open(Some(out))
    }
}

impl<'a> Screen<'a> {
    pub(crate) fn new<'s>(scaled: &Mat, h: &'a Mat, target: &[f64], shapes: impl Iterator<Item = &'s [usize]>) -> Screen<'a> {
        let shapes: Vec<Vec<usize>> = shapes
            .map(|s| {
                let mut padded = s.to_vec();
                padded.resize(POWERS.max(s.len()), 0);
                padded
            })
            .collect();
        let count = shapes.len();
        let mut independent = vec![false; count];
        let n = scaled.rows();
        let size = |s: &[usize]| s.iter().sum::<usize>();
        let widest = shapes.iter().flat_map(|s| s.iter().copied()).max().unwrap_or(1);
        let bounded = shapes.iter().all(|s| s.len() == POWERS && s[0] >= 1 && size(s) + 12 <= n)
            && widest <= h.cols()
            && target.iter().all(|t| t.abs() <= 1.)
            && scaled.as_slice().iter().all(|v| v.abs() <= 1.);
        let powers = (0..POWERS).map(|i| target.iter().map(|t| t.powi(i as i32)).collect()).collect();
        let mut screen =
            Screen { h, powers, width: widest, independent: Vec::new(), chain_of: vec![None; count], chains: Vec::new(), solved: Vec::new(), shapes };
        if !bounded || count == 0 {
            screen.independent = independent;
            return screen;
        }
        let shapes = &screen.shapes;
        let moments = Moments::new(scaled, target, shapes, widest);
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(size(&shapes[i])));
        let mut status: Vec<Option<bool>> = vec![None; count];
        let mut certified: Vec<usize> = Vec::new();
        let mut failed: Vec<usize> = Vec::new();
        let infer = |index: usize, certified: &[usize], failed: &[usize]| {
            if certified.iter().any(|&c| within(&shapes[index], &shapes[c])) {
                Some(true)
            } else if failed.iter().any(|&f| within(&shapes[f], &shapes[index])) {
                Some(false)
            } else {
                None
            }
        };
        let (mut gram, mut inverse) = (Vec::new(), Vec::new());
        for (at, &top) in order.iter().enumerate() {
            if status[top].is_none() {
                status[top] = infer(top, &certified, &failed);
            }
            if status[top].is_some() {
                continue;
            }
            let mut chain = vec![top];
            for &candidate in &order[at + 1..] {
                if status[candidate].is_none() && within(&shapes[candidate], &shapes[chain[chain.len() - 1]]) {
                    status[candidate] = infer(candidate, &certified, &failed);
                    if status[candidate].is_none() {
                        chain.push(candidate);
                    }
                }
            }
            let (blocks, total) = chain_blocks(shapes, &chain);
            let scale = chain_scale(&blocks, &moments);
            gram.clear();
            gram.resize(total * total, 0.);
            if scale.iter().all(|s| s.is_finite() && *s > 0.) {
                inverse.clear();
                inverse.extend(scale.iter().map(|s| 1. / s));
                for left in &blocks {
                    for a in left.start..left.end {
                        let c = left.offset + a - left.start;
                        let products = &moments.product[a * moments.width..(a + 1) * moments.width];
                        let column = &mut gram[c * total..(c + 1) * total];
                        for right in blocks.iter().filter(|b| b.offset + b.end - b.start > c) {
                            let sums = &moments.by_power[left.power + right.power];
                            let cells = column[right.offset..].iter_mut().zip(&inverse[right.offset..]);
                            for ((entry, other), &at) in cells.zip(&products[right.start..right.end]) {
                                *entry = sums[at as usize] * (inverse[c] * other);
                            }
                        }
                        column[c] = 1. - INDEPENDENT * INDEPENDENT;
                    }
                }
            } else {
                gram[0] = -1.;
            }
            let positive = positive_prefix(&mut gram, total);
            for &member in &chain {
                status[member] = Some(size(&shapes[member]) <= positive);
            }
            if let Some(&largest) = chain.iter().find(|&&m| status[m] == Some(true)) {
                certified.push(largest);
            }
            if let Some(&smallest) = chain.iter().rev().find(|&&m| status[m] == Some(false)) {
                failed.push(smallest);
            }
        }
        for (flag, decided) in independent.iter_mut().zip(&status) {
            *flag = *decided == Some(true);
        }
        let mut pending: Vec<usize> = order.iter().copied().filter(|&i| !independent[i]).collect();
        let mut chains = Vec::new();
        let mut chain_of = vec![None; count];
        while let Some(&top) = pending.first() {
            let mut members = vec![top];
            for &candidate in &pending[1..] {
                if within(&shapes[candidate], &shapes[members[members.len() - 1]]) {
                    members.push(candidate);
                }
            }
            pending.retain(|i| !members.contains(i));
            let (blocks, _) = chain_blocks(shapes, &members);
            let scale = chain_scale(&blocks, &moments);
            if scale.iter().all(|s| s.is_finite() && *s > 0.) {
                for &member in &members {
                    chain_of[member] = Some(chains.len());
                }
                chains.push(Chain { members, blocks, scale });
            }
        }
        screen.solved = chains.iter().map(|_| OnceLock::new()).collect();
        screen.chains = chains;
        screen.chain_of = chain_of;
        screen.independent = independent;
        screen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observables::monomials;
    use eqfind_core::linalg::{qr_pivot_r, svdvals};

    #[test]
    fn products_follow_the_word_order() {
        let table = products(2, 6);
        let high = words(2, 4);
        let low = words(2, 2);
        let a = low.iter().position(|w| w == &[0, 1]).unwrap();
        let b = low.iter().position(|w| w == &[1, 1]).unwrap();
        assert_eq!(high[table[a * 6 + b] as usize], [0, 1, 1, 1]);
        assert_eq!(table[0], 0);
    }

    #[test]
    fn certified_budgets_are_independent() {
        let mut rng = eqfind_npyrand::Generator::new(7);
        let x = Mat::from_vec(96, 2, rng.uniform_vec(-1., 1., 192));
        let smooth: Vec<f64> = x.row_iter().map(|r| (r[0] + 0.5 * r[1]).exp() / 5.).collect();
        let root: Vec<f64> = x.row_iter().map(|r| (2. + r[0] * r[1]).sqrt() / 2.).collect();
        let shapes: [&[usize]; 3] = [&[6, 3, 1], &[3, 3, 3], &[10, 6, 3]];
        let h = monomials(&x, 3);
        for (target, any_relation) in [(&smooth, false), (&root, true)] {
            let screen = Screen::new(&x, &h, target, shapes.iter().copied());
            for (index, shape) in shapes.iter().enumerate() {
                let total: usize = shape.iter().sum();
                let mut z = Mat::zeros(96, total);
                let mut at = 0;
                for (i, &m) in shape.iter().enumerate() {
                    for a in 0..m {
                        for r in 0..96 {
                            z[(r, at)] = h[(r, a)] * target[r].powi(i as i32);
                        }
                        at += 1;
                    }
                }
                let norms = z.col_norms();
                let unit = Mat::from_fn(96, total, |r, c| z[(r, c)] / norms[c]);
                let smallest = *svdvals(&unit).unwrap().last().unwrap();
                let pivot = qr_pivot_r(&unit).0[(total - 1, total - 1)].abs();
                let independent = matches!(screen.module(index), Module::Independent);
                if independent {
                    assert!(pivot > DISTANT * 0.99, "shape {shape:?}: last pivot {pivot}");
                }
                if smallest > 2. * INDEPENDENT {
                    assert!(independent, "shape {shape:?} with {smallest} was not certified");
                }
            }
            assert_eq!(any_relation, !matches!(screen.module(0), Module::Independent));
        }
    }
}
