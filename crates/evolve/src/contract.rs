use std::ops::Range;

use crate::data::{Feature, std_max, whole_blocks};
use crate::search::Pool;
use crate::simd::F2;
use crate::tree::{NODES, Op, PARAMS, Tree};

const BLOCK: usize = u64::BITS as usize;

const GROUP: usize = 8;

const PAIRS: usize = GROUP / 2;
const GROUP_MASK: u64 = (1 << GROUP) - 1;

#[derive(Default)]
pub(crate) struct Mirror {
    data: Vec<[f64; BLOCK]>,
    m: usize,
    projections: Vec<Projection>,
}

impl Mirror {
    pub(crate) fn rebuild(&mut self, bank: &[Feature], sample: &Sample) {
        let m = sample.y.len();
        self.projections = Projection::windows(sample);
        self.m = m;
        self.data.clear();
        self.data.resize(bank.len().div_ceil(BLOCK) * m, [0.0; BLOCK]);
        for (j, feature) in bank.iter().enumerate() {
            let rows = &mut self.data[j / BLOCK * m..][..m];
            for (row, &value) in rows.iter_mut().zip(&feature.values) {
                row[j % BLOCK] = value;
            }
        }
    }

    fn block(&self, index: usize) -> &[[f64; BLOCK]] {
        &self.data[index * self.m..][..self.m]
    }
}

const CHECK: usize = 12;

struct Projection {
    rows: Vec<(usize, f64)>,
    energy: f64,
}

impl Projection {
    const SAFE: std::ops::RangeInclusive<f64> = 1e-200..=1e200;

    fn windows(sample: &Sample) -> Vec<Self> {
        let m = sample.y.len();
        if m < 4 * CHECK || !Self::SAFE.contains(&sample.yy) {
            return Vec::new();
        }
        let mut order: [usize; crate::SAMPLE] = std::array::from_fn(|i| i);
        order[..m].sort_unstable_by(|&a, &b| sample.y[a].total_cmp(&sample.y[b]));
        // Every subset's unconstrained affine residual lower-bounds the full
        // residual. Take both tails of the target so few rows suffice.
        let norm = sample.yy.sqrt();
        let sizes = [CHECK, 20, 32, 48, 64, 80];
        let mut windows = Vec::with_capacity(sizes.len());
        for n in sizes {
            if n * 3 > 2 * m {
                break;
            }
            let picks = order[..n / 2].iter().chain(&order[m - n / 2..m]);
            let mean = picks.clone().map(|&r| sample.y[r]).sum::<f64>() / n as f64;
            let rows: Vec<_> = picks.map(|&r| (r, (sample.y[r] - mean) / norm)).collect();
            let energy = rows.iter().map(|&(_, v)| v * v).sum();
            windows.push(Self { rows, energy });
        }
        windows
    }

    fn required(&self, cutoff: f64) -> f64 {
        self.energy - cutoff.max(1e-5) - 1e-10
    }

    fn screen<const SWAP: bool>(&self, pending: &mut Pending, a: &[f64], samples: &[[f64; BLOCK]], required: f64) {
        let mut groups = pending.mask;
        while groups != 0 {
            let group = groups.trailing_zeros() as usize / GROUP;
            groups &= !(GROUP_MASK << (group * GROUP));
            let shift = group_of::<PAIRS>(&pending.shift, group);
            let values = |r: usize| {
                let b = group_of::<PAIRS>(&samples[r], group);
                let x = F2::splat(a[r]);
                std::array::from_fn::<_, PAIRS, _>(|k| if SWAP { b[k] / (x + shift[k]) } else { x / (b[k] + shift[k]) })
            };
            // Rebase at an observed value, not zero. This also bounds
            // cancellation in the centered sum of squares by the window size.
            let first = values(self.rows[0].0);
            let [mut sum, mut square, mut dot] = [[F2::zero(); PAIRS]; 3];
            for &(r, y) in &self.rows[1..] {
                let q = values(r);
                for k in 0..PAIRS {
                    let x = q[k] - first[k];
                    sum[k] = sum[k] + x;
                    square[k] = x.mul_add(x, square[k]);
                    dot[k] = x.mul_add(F2::splat(y), dot[k]);
                }
            }
            for k in 0..PAIRS {
                let ss = (-sum[k] / F2::splat(self.rows.len() as f64)).mul_add(sum[k], square[k]);
                let dot2 = (dot[k] * dot[k]).array();
                for (lane, ss) in ss.array().into_iter().enumerate() {
                    if dot2[lane] < required * ss && Self::SAFE.contains(&ss) {
                        pending.mask &= !(1 << (group * GROUP + 2 * k + lane));
                    }
                }
            }
        }
    }
}

struct Pending {
    shift: [f64; BLOCK],
    mask: u64,
}

impl Pending {
    const EMPTY: Self = Self { shift: [0.0; BLOCK], mask: 0 };

    fn indices(&self) -> impl Iterator<Item = usize> + use<> {
        let mut remaining = self.mask;
        std::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            let at = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            Some(at)
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Pair {
    product: Option<f64>,
    shifted: [Option<(f64, f64, f64)>; 2],
    sum: Option<(f64, f64, f64)>,
    quotient: [Option<(f64, f64)>; 2],
}

pub(crate) struct Workspace {
    sums: [[f64; BLOCK]; 5],
    pairs: Vec<Pair>,
    pending: [Pending; 2],
    quotients: Quotients,
    mixed: [[f64; BLOCK]; 2],
}

impl Default for Workspace {
    fn default() -> Self {
        Self { sums: [[0.0; BLOCK]; 5], pairs: Vec::new(), pending: [Pending::EMPTY; 2], quotients: Quotients::default(), mixed: [[0.0; BLOCK]; 2] }
    }
}

struct Quotients {
    picks: Vec<usize>,
    picked: Vec<[f64; BLOCK]>,
    columns: Vec<[F2; PAIRS]>,
    loss: [f64; BLOCK],
}

impl Default for Quotients {
    fn default() -> Self {
        Self { picks: Vec::new(), picked: Vec::new(), columns: Vec::new(), loss: [0.0; BLOCK] }
    }
}

pub(crate) struct Sample<'a> {
    pub(crate) y: &'a [f64],
    pub(crate) yy: f64,
}

pub(crate) fn contract(
    pool: &mut Pool,
    work: &mut Workspace,
    sample: &Sample,
    a: &Feature,
    (bank, mirror): (&[Feature], &Mirror),
    range: Range<usize>,
    rational: impl Fn(usize) -> bool,
) {
    if range.is_empty() {
        return;
    }
    let m = sample.y.len();
    let rows = m as f64;
    let yy = sample.yy;
    let (n, p) = (a.tree.len(), a.tree.params());
    let fits = |b: &Feature| n + b.tree.len() < NODES && p + b.tree.params() <= PARAMS;
    assert!(range.start.is_multiple_of(BLOCK), "contraction starts on a block");
    let base = (n + 2) as f64 + 1.5 * (p + 1) as f64;
    for index in range.start / BLOCK..range.end.div_ceil(BLOCK) {
        let block = index * BLOCK..range.end.min((index + 1) * BLOCK);
        let features = &bank[block.clone()];
        if !features.iter().any(fits) {
            continue;
        }
        let samples = mirror.block(index);
        work.sums(sample, a, samples, features.len());
        work.pairs.clear();
        for pending in &mut work.pending {
            pending.mask = 0;
        }
        let mut min_cost = usize::MAX;
        for (at, b) in features.iter().enumerate() {
            let mut pair = Pair::default();
            if fits(b) {
                let [ab, square, dot, aab, abb] = work.sums.each_ref().map(|sums| sums[at]);
                let sums = Sums { ab, square, dot, aab, abb };
                let shifts = profile(&mut pair, a, b, &sums, rows, yy, rational(block.start + at));
                for (k, shift) in shifts.into_iter().enumerate() {
                    let Some(shift) = shift else { continue };
                    min_cost = min_cost.min(2 * b.tree.len() + 3 * b.tree.params());
                    work.pending[k].shift[at] = shift;
                    work.pending[k].mask |= 1 << at;
                }
            }
            work.pairs.push(pair);
        }
        // Use the least penalty of all pending shifts. The pool can only
        // tighten within this block above the residual-recheck floor.
        let check = if min_cost == usize::MAX {
            None
        } else {
            let cutoff = pool.cutoff / 0.02f64.mul_add(base + 0.5 * min_cost as f64, 1.0);
            mirror.projections.iter().find_map(|test| {
                let required = test.required(cutoff);
                // Avoid spending a full pass on a window with little chance
                // of excluding a lane. This only selects the screen size.
                (required > (3.0 / test.rows.len() as f64).min(0.10)).then_some((test, required))
            })
        };
        for swap in [false, true] {
            let pending = &mut work.pending[usize::from(swap)];
            if pending.mask == 0 {
                continue;
            }
            if let Some((test, required)) = check {
                if swap {
                    test.screen::<true>(pending, &a.values, samples, required);
                } else {
                    test.screen::<false>(pending, &a.values, samples, required);
                }
            }
            if pending.mask == 0 {
                continue;
            }
            let fitted = &mut work.quotients;
            fitted.picks.clear();
            let count = pending.mask.count_ones() as usize;
            let whole = 4 * count >= 3 * features.len();
            if !whole {
                // Increasing bit order makes in-place packing safe: lane <= at.
                for (lane, at) in pending.indices().enumerate() {
                    pending.shift[lane] = pending.shift[at];
                    fitted.picks.push(at);
                }
            }
            let lanes = if whole { features.len() } else { count };
            fitted.fit(sample, a, samples, swap, &pending.shift, lanes);
            for (lane, at) in pending.indices().enumerate() {
                let i = if whole { at } else { lane };
                work.pairs[at].quotient[usize::from(swap)] = Some((pending.shift[i], fitted.loss[i]));
            }
        }
        for (pair, b) in work.pairs.iter().zip(features) {
            offer(pool, pair, a, b);
        }
    }
}

struct Sums {
    ab: f64,
    square: f64,
    dot: f64,
    aab: f64,
    abb: f64,
}

#[inline(always)]
fn group_of<const N: usize>(row: &[f64; BLOCK], group: usize) -> [F2; N] {
    let pairs = &row.as_chunks::<2>().0[group * N..][..N];
    std::array::from_fn(|k| F2::load(&pairs[k]))
}

#[inline(always)]
fn spread<const N: usize>(pairs: [F2; N], out: &mut [f64]) {
    for (pair, out) in pairs.into_iter().zip(out.as_chunks_mut::<2>().0) {
        pair.store(out);
    }
}

#[inline(always)]
fn pair_sums<const FUSED: bool>(sums: &mut [[F2; PAIRS]; 5], samples: &[[f64; BLOCK]], group: usize, a: &[f64], y: &[f64]) {
    let [mut ab, mut square, mut dot, mut aab, mut abb] = *sums;
    for ((row, &a), &y) in samples.iter().zip(a).zip(y) {
        let b = group_of::<PAIRS>(row, group);
        let (a, y) = (F2::splat(a), F2::splat(y));
        for k in 0..PAIRS {
            let v = a * b[k];
            ab[k] = ab[k] + v;
            if FUSED {
                square[k] = v.mul_add(v, square[k]);
                dot[k] = y.mul_add(v, dot[k]);
                aab[k] = a.mul_add(v, aab[k]);
                abb[k] = b[k].mul_add(v, abb[k]);
            } else {
                square[k] = square[k] + v * v;
                dot[k] = dot[k] + y * v;
                aab[k] = aab[k] + a * v;
                abb[k] = abb[k] + b[k] * v;
            }
        }
    }
    *sums = [ab, square, dot, aab, abb];
}

impl Workspace {
    fn sums(&mut self, sample: &Sample, a: &Feature, samples: &[[f64; BLOCK]], width: usize) {
        let y = sample.y;
        let m = y.len();
        let (samples, a) = (&samples[..m], &a.values[..m]);
        let head = whole_blocks(m, 2);
        for group in 0..width.div_ceil(GROUP) {
            let mut sums = [[F2::zero(); PAIRS]; 5];
            pair_sums::<false>(&mut sums, &samples[..head], group, &a[..head], &y[..head]);
            pair_sums::<true>(&mut sums, &samples[head..], group, &a[head..], &y[head..]);
            for (all, sums) in self.sums.iter_mut().zip(sums) {
                spread(sums, &mut all[group * GROUP..][..GROUP]);
            }
        }
    }
}

fn profile(pair: &mut Pair, a: &Feature, b: &Feature, sums: &Sums, rows: f64, yy: f64, rational: bool) -> [Option<f64>; 2] {
    let &Sums { ab, square, dot, aab, abb } = sums;
    let params = a.tree.params() + b.tree.params();
    let ss = square - ab * ab / rows;
    if ss > 1e-12 * square {
        let loss = std_max(0.0, 1.0 - dot * dot / (ss * yy));
        pair.product = Some(loss);
        if params < PARAMS {
            let shifted = |f: &Feature, cross: f64| {
                let det = ss.mul_add(f.ss, -(cross * cross));
                if !(det > 1e-10 * ss * f.ss) {
                    return None;
                }
                let u = dot.mul_add(f.ss, -(f.dot * cross));
                let v = f.dot.mul_add(ss, -(dot * cross));
                let shifted = 1.0 - u.mul_add(dot, v * f.dot) / (det * yy);
                (u != 0.0 && shifted < 0.99 * loss).then_some((u, v, shifted))
            };
            pair.shifted = [shifted(a, (-ab).mul_add(a.mean, aab)), shifted(b, (-ab).mul_add(b.mean, abb))];
        }
    }
    let cross = (-(rows * a.mean)).mul_add(b.mean, ab);
    let det = a.ss.mul_add(b.ss, -(cross * cross));
    if !(det > 1e-10 * a.ss * b.ss) {
        return [None; 2];
    }
    let u = a.dot.mul_add(b.ss, -(b.dot * cross));
    let v = b.dot.mul_add(a.ss, -(a.dot * cross));
    let loss = 1.0 - u.mul_add(a.dot, v * b.dot) / (det * yy);
    pair.sum = Some((u, v, loss));
    let roomy = a.tree.len() + b.tree.len() + 1 < NODES && params < PARAMS;
    if !(rational && loss > 1e-10 && roomy) {
        return [None; 2];
    }
    let abias = v.mul_add((-b.mean).mul_add(a.dot, dot), u * (-a.mean).mul_add(a.dot, a.yzz)) / det;
    let bbias = u.mul_add((-a.mean).mul_add(b.dot, dot), v * (-b.mean).mul_add(b.dot, b.yzz)) / det;
    [(bbias - b.yyz) / (yy * loss), (abias - a.yyz) / (yy * loss)].map(|shift| shift.is_finite().then_some(shift))
}

#[inline(always)]
fn quotients<const SWAP: bool>(columns: &mut [[F2; PAIRS]], source: &[[f64; BLOCK]], group: usize, a: &[f64], shift: [F2; PAIRS]) -> [F2; PAIRS] {
    let mut total = [F2::zero(); PAIRS];
    for ((row, bank), &a) in columns.iter_mut().zip(source).zip(a) {
        let b = group_of::<PAIRS>(bank, group);
        let a = F2::splat(a);
        for k in 0..PAIRS {
            let q = if SWAP { b[k] / (a + shift[k]) } else { a / (b[k] + shift[k]) };
            row[k] = q;
            total[k] = total[k] + q;
        }
    }
    total
}

#[inline(always)]
fn moments<const FUSED: bool>(moments: &mut [[F2; PAIRS]; 2], columns: &[[F2; PAIRS]], y: &[f64], mean: [F2; PAIRS]) {
    let [mut ss, mut dot] = *moments;
    for (q, &y) in columns.iter().zip(y) {
        let y = F2::splat(y);
        for k in 0..PAIRS {
            let u = q[k] - mean[k];
            if FUSED {
                ss[k] = u.mul_add(u, ss[k]);
                dot[k] = u.mul_add(y, dot[k]);
            } else {
                ss[k] = ss[k] + u * u;
                dot[k] = dot[k] + u * y;
            }
        }
    }
    *moments = [ss, dot];
}

#[inline(always)]
fn residuals<const FUSED: bool>(residual: &mut [F2; PAIRS], columns: &[[F2; PAIRS]], y: &[f64], (descent, mean): ([F2; PAIRS], [F2; PAIRS])) {
    let mut sum = *residual;
    for (q, &y) in columns.iter().zip(y) {
        let y = F2::splat(y);
        for k in 0..PAIRS {
            let e = descent[k].mul_add(q[k] - mean[k], y);
            sum[k] = if FUSED { e.mul_add(e, sum[k]) } else { sum[k] + e * e };
        }
    }
    *residual = sum;
}

impl Quotients {
    fn fit(&mut self, sample: &Sample, a: &Feature, samples: &[[f64; BLOCK]], swap: bool, shifts: &[f64; BLOCK], lanes: usize) {
        let y = sample.y;
        let m = y.len();
        let rows = m as f64;
        if self.columns.len() < m {
            self.columns.resize(m, [F2::zero(); PAIRS]);
        }
        let source = if self.picks.is_empty() {
            &samples[..m]
        } else {
            self.picked.resize(m, [0.0; BLOCK]);
            for (row, bank) in self.picked.iter_mut().zip(samples) {
                for (value, &at) in row.iter_mut().zip(&self.picks) {
                    *value = bank[at];
                }
            }
            &self.picked[..m]
        };
        let columns = &mut self.columns[..m];
        let a = &a.values[..m];
        let (fourth, eighth) = (whole_blocks(m, 4), whole_blocks(m, 8));
        for group in 0..lanes.div_ceil(GROUP) {
            let shift = group_of::<PAIRS>(shifts, group);
            let total = if swap { quotients::<true>(columns, source, group, a, shift) } else { quotients::<false>(columns, source, group, a, shift) };
            let mean = total.map(|total| total / F2::splat(rows));
            let mut sums = [[F2::zero(); PAIRS]; 2];
            moments::<false>(&mut sums, &columns[..fourth], &y[..fourth], mean);
            moments::<true>(&mut sums, &columns[fourth..], &y[fourth..], mean);
            let (mut ss, mut dot, mut centre) = ([0.0; GROUP], [0.0; GROUP], [0.0; GROUP]);
            spread(sums[0], &mut ss);
            spread(sums[1], &mut dot);
            spread(mean, &mut centre);
            let (mut gain, mut loss) = ([0.0; GROUP], [0.0; GROUP]);
            let mut close = 0;
            for k in 0..GROUP {
                let usable = ss[k] > 1e-28 * rows * centre[k] * centre[k] && ss[k].is_finite();
                gain[k] = dot[k] / ss[k];
                loss[k] = if usable { 1.0 - gain[k] * dot[k] / sample.yy } else { 2.0 };
                close += usize::from(loss[k] < 1e-5);
            }
            if close > 1 {
                let descent = std::array::from_fn(|k| -F2::load(&gain.as_chunks::<2>().0[k]));
                let mut sums = [F2::zero(); PAIRS];
                residuals::<false>(&mut sums, &columns[..eighth], &y[..eighth], (descent, mean));
                residuals::<true>(&mut sums, &columns[eighth..], &y[eighth..], (descent, mean));
                let mut residual = [0.0; GROUP];
                spread(sums, &mut residual);
                for k in 0..GROUP {
                    if loss[k] < 1e-5 {
                        loss[k] = residual[k] / sample.yy;
                    }
                }
            } else if let Some(k) = loss.iter().position(|&loss| loss < 1e-5) {
                let (gain, mean) = (gain[k], centre[k]);
                let mut residual = 0.0;
                for (r, (row, &y)) in columns.iter().zip(y).enumerate() {
                    let e = (-gain).mul_add(row[k / 2].array()[k % 2] - mean, y);
                    residual = if r < eighth { residual + e * e } else { e.mul_add(e, residual) };
                }
                loss[k] = residual / sample.yy;
            }
            self.loss[group * GROUP..][..GROUP].copy_from_slice(&loss);
        }
    }
}

fn offer(pool: &mut Pool, pair: &Pair, a: &Feature, b: &Feature) {
    let (len, params) = (a.tree.len() + b.tree.len(), a.tree.params() + b.tree.params());
    let shifted = if len + 1 < NODES { len + 2 } else { 0 };
    if let Some(loss) = pair.product {
        if loss < pool.cutoff {
            pool.score_lazily(len + 1, params, loss, || a.tree.binary(&b.tree, Op::Mul, 1.0));
        }
        for (case, (f, g)) in [(a, b), (b, a)].into_iter().enumerate() {
            if let Some((u, v, loss)) = pair.shifted[case]
                && loss < pool.cutoff
            {
                pool.score_lazily(shifted, params + 1, std_max(loss, 0.0), || f.tree.binary(&g.tree.unary(Op::Shift, v / u), Op::Mul, 1.0));
            }
        }
    }
    let Some((u, v, loss)) = pair.sum else {
        return;
    };
    if u.abs() > v.abs() {
        pool.score_lazily(len + 1, params + 1, std_max(loss, 0.0), || a.tree.binary(&b.tree, Op::Add, v / u));
    } else if v != 0.0 {
        pool.score_lazily(len + 1, params + 1, std_max(loss, 0.0), || b.tree.binary(&a.tree, Op::Add, u / v));
    }
    for (case, (f, g)) in [(a, b), (b, a)].into_iter().enumerate() {
        if let Some((shift, loss)) = pair.quotient[case]
            && loss < pool.cutoff
        {
            pool.score_lazily(shifted, params + 1, loss, || f.tree.binary(&g.tree.unary(Op::Shift, shift), Op::Div, 1.0));
        }
    }
}

#[derive(Default)]
pub(crate) struct Products(Vec<[[f64; BLOCK]; 3]>);

impl Products {
    pub(crate) fn rebuild(&mut self, mirror: &Mirror, column: &[f64], y: &[f64]) {
        self.0.resize(mirror.data.len() / mirror.m, [[0.0; BLOCK]; 3]);
        for (out, block) in self.0.iter_mut().zip(mirror.data.chunks_exact(mirror.m)) {
            for group in 0..BLOCK / GROUP {
                let [mut sum, mut square, mut dot] = [[F2::zero(); PAIRS]; 3];
                for ((&xi, &yi), row) in column.iter().zip(y).zip(block) {
                    let g = group_of::<PAIRS>(row, group);
                    let (xi, yi) = (F2::splat(xi), F2::splat(yi));
                    for k in 0..PAIRS {
                        let v = xi * g[k];
                        sum[k] = sum[k] + v;
                        square[k] = v.mul_add(v, square[k]);
                        dot[k] = v.mul_add(yi, dot[k]);
                    }
                }
                for (all, sums) in out.iter_mut().zip([sum, square, dot]) {
                    spread(sums, &mut all[group * GROUP..][..GROUP]);
                }
            }
        }
    }
}

pub(crate) fn mixed(
    pool: &mut Pool,
    work: &mut Workspace,
    sample: &Sample,
    (f, fx, fg): (&Feature, &Feature, &Products),
    (x, column, xg): (&Tree, &[f64], &Products),
    bank: &[Feature],
    mirror: &Mirror,
) {
    let y = sample.y;
    let rows = y.len() as f64;
    let (n, p) = (f.tree.len(), f.tree.params());
    let fits = |g: &Feature| n + g.tree.len() + 3 <= NODES && p + g.tree.params() < PARAMS;
    for (index, features) in bank.chunks(BLOCK).enumerate() {
        if !features.iter().any(fits) {
            continue;
        }
        let block = mirror.block(index);
        let samples = || column.iter().zip(&f.values).zip(&fx.values).zip(block);
        for group in 0..features.len().div_ceil(GROUP) {
            let [mut xf, mut xff] = [[F2::zero(); PAIRS]; 2];
            for (((&xi, &fi), &fxi), row) in samples() {
                let g = group_of::<PAIRS>(row, group);
                let (xi, fi, fxi) = (F2::splat(xi), F2::splat(fi), F2::splat(fxi));
                for k in 0..PAIRS {
                    let a = xi * g[k];
                    let b = fi * g[k];
                    xf[k] = fi.mul_add(a, xf[k]);
                    xff[k] = fxi.mul_add(b, xff[k]);
                }
            }
            for (all, sums) in work.mixed.iter_mut().zip([xf, xff]) {
                spread(sums, &mut all[group * GROUP..][..GROUP]);
            }
        }
        let [xf, xff] = &work.mixed;
        let [sx, xx, xy] = &xg.0[index];
        let [sf, ff, fy] = &fg.0[index];
        for (j, g) in features.iter().enumerate() {
            if !fits(g) {
                continue;
            }
            let (len, params) = (n + g.tree.len() + 3, p + g.tree.params() + 1);
            let mut blend = |a: &Feature, ss: f64, dot: f64, cross: f64, factor: bool| {
                let det = a.ss.mul_add(ss, -(cross * cross));
                if !(det > 1e-10 * a.ss * ss) {
                    return;
                }
                let u = a.dot.mul_add(ss, -(dot * cross));
                let v = dot.mul_add(a.ss, -(a.dot * cross));
                let loss = 1.0 - u.mul_add(a.dot, v * dot) / (det * sample.yy);
                if u == 0.0 || !(loss < pool.cutoff) {
                    return;
                }
                pool.score_lazily(len, params, std_max(0.0, loss), || {
                    if factor {
                        f.tree.binary(&x.binary(&g.tree, Op::Add, v / u), Op::Mul, 1.0)
                    } else {
                        f.tree.binary(&x.binary(&g.tree, Op::Mul, 1.0), Op::Add, v / u)
                    }
                });
            };
            blend(f, xx[j] - sx[j] * sx[j] / rows, xy[j], (-sx[j]).mul_add(f.mean, xf[j]), false);
            blend(fx, ff[j] - sf[j] * sf[j] / rows, fy[j], (-sf[j]).mul_add(fx.mean, xff[j]), true);
        }
    }
}

#[test]
fn quotient_screen_keeps_boundary_fits_and_ill_scaled_columns() {
    let mut y = [0.0; 64];
    y[..CHECK / 2].fill(-1.0);
    y[64 - CHECK / 2..].fill(1.0);
    let data = crate::Data::new(&y, &[]);
    let sample = Sample { y: &y, yy: data.target_square() };
    let projections = Projection::windows(&sample);
    assert!(!projections.is_empty());
    let mut z = y.map(|v| 1e12 + v);
    z.swap(0, 63);
    let loss = data.fit(&z, crate::Sums::Blocked).loss;
    for test in &projections {
        let excludes = |a: &[f64; 64], shift, cutoff| {
            let mut forward = Pending { mask: u64::MAX, shift: [shift; BLOCK] };
            let mut reverse = Pending { mask: u64::MAX, shift: [shift; BLOCK] };
            let required = test.required(cutoff);
            test.screen::<false>(&mut forward, a, &[[-1.0; BLOCK]; 64], required);
            test.screen::<true>(&mut reverse, &[-1.0; 64], &a.map(|v| [v; BLOCK]), required);
            assert_eq!(forward.mask, reverse.mask);
            assert!(matches!(forward.mask, 0 | u64::MAX));
            forward.mask == 0
        };
        assert!(!excludes(&z, 2.0, loss.next_up()));
        assert!(!excludes(&z, 2.0, loss.next_down()));
        assert!(excludes(&z, 2.0, loss - 1e-8));
        assert!(!excludes(&z.map(|v| v * 1e-160), 2.0, 0.0));
        assert!(!excludes(&z, 1.0, 0.0));
    }
}
