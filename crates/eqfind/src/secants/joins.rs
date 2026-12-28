//! Index projective points once. A sum, product or ratio of two short
//! expressions becomes the inverse operation between a residual and a
//! point, followed by one lookup. No tolerance on a key authorizes a fit.

use super::{Bank, Columns, Expr, N, Search, Step, Trace, constant, from_fn};

#[derive(Clone, Copy)]
pub(super) struct Word {
    pub(super) left: u16,
    pub(super) right: u16,
    pub(super) factor: i8,
}

impl Word {
    pub(super) fn expr(self, bank: &Bank) -> Expr {
        let e = bank.expr(self.left);
        if self.factor == 0 { e } else { e + Expr::int(self.factor.into()) * bank.expr(self.right) }
    }

    #[inline]
    pub(super) fn at(self, bank: &Bank, k: usize) -> f64 {
        bank.traces[self.left as usize][k] + self.factor as f64 * bank.traces[self.right as usize][k]
    }
}

const ROWS: [usize; 4] = [1, N / 3, 2 * N / 3, N - 2];
type Point = [f64; 4];

#[inline(always)]
fn key([x, y, z, t]: Point) -> u32 {
    // On the projective line only the ratios matter. Round the mantissa
    // in integer registers, retaining relative resolution at both poles.
    let bin = |r: f64| (r.to_bits().wrapping_add(1 << 31) >> 32) as u32;
    bin(x / y).wrapping_mul(0x9e3779b9) ^ bin(z / t).rotate_left(17).wrapping_mul(0x85ebca6b)
}

pub(super) struct Index {
    pub(super) words: Vec<Word>,
    slots: Vec<u64>,
    filter: Vec<u64>,
    pub(super) quick: Vec<Word>,
    pub(super) simple: Vec<Word>,
}

impl Index {
    pub(super) fn new(bank: &Bank) -> Self {
        let mut words = Vec::with_capacity(bank.traces.len() * 2);
        let mut small = Vec::new();
        for (i, &cost) in bank.costs.iter().enumerate() {
            words.push(Word { left: i as u16, right: 0, factor: 0 });
            if cost <= 4 && !matches!(bank.ops[i], super::Op::Sum(..)) && (cost <= 3 || matches!(bank.ops[i], super::Op::Product(..))) {
                small.push(i as u16);
            }
        }
        for (p, &i) in small.iter().enumerate() {
            for &j in &small[..p] {
                let size = bank.costs[i as usize] + bank.costs[j as usize];
                if size <= 5 || size == 6 && bank.costs[i as usize] == 3 {
                    words.push(Word { left: i, right: j, factor: 1 });
                    words.push(Word { left: i, right: j, factor: -1 });
                }
                if size <= 4 {
                    for factor in [-2, 2] {
                        words.push(Word { left: i, right: j, factor });
                        words.push(Word { left: j, right: i, factor });
                    }
                }
            }
        }
        // The index is at most half full. Linear probing is bounded by the
        // first unused slot, not a budget: adding new expressions must not
        // evict existing keys.
        let mut slots = vec![0; (words.len() * 2).next_power_of_two()];
        let mask = slots.len() - 1;
        // A cache-resident bit per fingerprint rejects most misses before
        // linear probing. Include every key, even displaced entries.
        let mut filter = vec![0u64; slots.len().div_ceil(4)];
        let mut quick = Vec::new();
        let mut simple = Vec::new();
        let price = |w: Word| bank.costs[w.left as usize] + u8::from(w.factor != 0) * bank.costs[w.right as usize];
        for (i, &w) in words.iter().enumerate() {
            let h = key(ROWS.map(|k| w.at(bank, k)));
            let mut pos = h as usize & mask;
            filter[pos >> 2] |= 1 << (h >> 26);
            loop {
                let slot = &mut slots[pos];
                if *slot == 0 {
                    *slot = (u64::from(h) << 32) | (i as u64 + 1);
                    let cost = price(w);
                    if cost <= 2 || cost == 3 && w.factor == 0 {
                        simple.push(w);
                    }
                    if cost <= 4 {
                        quick.push(w);
                    }
                    break;
                }
                if (*slot >> 32) as u32 == h {
                    // A stored product may be a more expensive spelling
                    // of a later sum. Do not lose that point from the
                    // short search just because the product arrived first.
                    if price(w) <= 4 && price(words[*slot as u32 as usize - 1]) > 4 {
                        *slot = (u64::from(h) << 32) | (i as u64 + 1);
                        quick.push(w);
                    }
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
        Self { words, slots, filter, quick, simple }
    }

    #[inline]
    fn find(&self, point: Point) -> Option<Word> {
        let h = key(point);
        let mask = self.slots.len() - 1;
        let mut pos = h as usize & mask;
        if self.filter[pos >> 2] & (1 << (h >> 26)) == 0 {
            return None;
        }
        loop {
            let slot = self.slots[pos];
            if slot == 0 {
                break;
            }
            if (slot >> 32) as u32 == h {
                return Some(self.words[slot as u32 as usize - 1]);
            }
            pos = (pos + 1) & mask;
        }
        None
    }
}

#[derive(Clone, Copy)]
enum Undo {
    Root(bool),
    Sin,
    Cos,
    Tan,
    Log,
    Exp(bool),
}

impl Undo {
    fn expr(self, x: Expr) -> Expr {
        match self {
            Self::Root(true) => -x.sqrt(),
            Self::Root(false) => x.sqrt(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Tan => x.tan(),
            Self::Log => x.log(),
            Self::Exp(true) => -x.exp(),
            Self::Exp(false) => x.exp(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Join {
    Add(f64),
    Mul,
    Div,
    Over,
}

impl Join {
    #[inline]
    pub(super) fn restore(self, u: f64, v: f64) -> f64 {
        match self {
            Self::Add(c) => c * u + v,
            Self::Mul => u * v,
            Self::Div => v / u,
            Self::Over => u / v,
        }
    }

    #[inline]
    pub(super) fn inverse(self, t: f64, u: f64) -> f64 {
        match self {
            Self::Add(c) => t - c * u,
            Self::Mul => t / u,
            Self::Div => t * u,
            Self::Over => u / t,
        }
    }

    pub(super) fn expr(self, u: Expr, v: Expr) -> Expr {
        match self {
            Self::Add(c) => Expr::int(c as i128) * u + v,
            Self::Mul => u * v,
            Self::Div => v / u,
            Self::Over => u / v,
        }
    }
}

impl Search<'_> {
    fn join<const M: usize>(&self, index: &Index, goal: Trace, words: &[Word], ops: &[Join; M], render: impl Fn(Expr) -> Expr) -> Option<Expr> {
        let mut attempts = 0;
        let bound = 1e4 * super::max_abs(&goal);
        let target = ROWS.map(|k| goal[k]);
        for &w in words {
            let a = ROWS.map(|k| w.at(&self.bank, k));
            for &op in ops {
                let p = from_fn(|j| op.inverse(target[j], a[j]));
                let Some(v) = index.find(p) else { continue };
                let pivot = (0..4).max_by(|&i, &j| p[i].abs().total_cmp(&p[j].abs()))?;
                let s = p[pivot] / v.at(&self.bank, ROWS[pivot]);
                if !s.is_normal() || !(1e-32..1e32).contains(&s.abs()) {
                    continue;
                }
                let scale = p[pivot].abs();
                if matches!(op, Join::Add(_)) && scale > bound {
                    continue;
                }
                // Check in the original coordinates. Multiplying both
                // sides by a large exponential can hide every other row.
                let valid = (0..N).all(|k| {
                    let value = op.restore(w.at(&self.bank, k), s * v.at(&self.bank, k));
                    (value - goal[k]).abs() <= 2e-10 * goal[k].abs() + self.floor.max(32. * f64::EPSILON * self.center)
                });
                if !valid {
                    continue;
                }
                let gain = if (s - s.round()).abs() < 1e-7 * s.abs() { s.round() } else { s };
                let law = render(op.expr(w.expr(&self.bank), constant(gain) * v.expr(&self.bank)));
                let cols = Columns::new(self.x);
                if self.accept(&law, &cols) {
                    return Some(law);
                }
                attempts += 1;
                if attempts == 5 {
                    return None;
                }
            }
        }
        None
    }

    // Invert the small nonlinear correction to a linear term in a latent
    // variable. The derivative bound certifies that there is only one branch
    // on every row. Discover the latent expression with the same index.
    fn revert(&self, index: &Index, y: Trace) -> Option<Expr> {
        for &a in &index.simple {
            if a.factor != 0 || self.bank.costs[a.left as usize] > 2 {
                continue;
            }
            let slope = self.bank.traces[a.left as usize];
            if slope.iter().any(|v| v.abs() < 1.25) {
                continue;
            }
            for f in [super::Sin, super::Cos] {
                for sign in [1., -1.] {
                    let mut z = from_fn(|k| y[k] / slope[k]);
                    for _ in 0..7 {
                        let mut done = true;
                        for k in 0..N {
                            let (s, c) = z[k].sin_cos();
                            let (u, d) = if matches!(f, super::Sin) { (s, c) } else { (c, -s) };
                            let step = (y[k] - slope[k] * z[k] - sign * u) / (slope[k] + sign * d);
                            z[k] += step;
                            done &= step.abs() <= 1e-13 * (1. + z[k].abs());
                        }
                        if done {
                            break;
                        }
                    }
                    let restore = |x: Expr| a.expr(&self.bank) * &x + Expr::int(sign as i128) * f.apply(x);
                    if let Some(e) = self.join(index, z, &index.simple, &[Join::Div, Join::Mul, Join::Add(1.), Join::Add(-1.)], restore) {
                        return Some(e);
                    }
                }
            }
        }
        None
    }

    // Removing a sign-changing factor should leave the sign of a smooth
    // envelope intact. Test both product and quotient coordinates, then
    // peel a second factor, without committing to a particular waveform.
    fn sign_factors(&self, index: &Index, y: Trace) -> Option<Expr> {
        let neg = y.iter().filter(|v| **v < 0.).count();
        if neg.min(N - neg) < 3 {
            return None;
        }
        let mut budget = 10;
        for (i, &op) in self.bank.ops.iter().enumerate() {
            if !matches!(op, super::Op::Map(super::Sin | super::Cos | super::Tan | super::Log, _)) {
                continue;
            }
            let v = &self.bank.traces[i];
            let sign = (v[0] * y[0]).signum();
            if !v.iter().zip(y).all(|(a, b)| a * b * sign > 0.) {
                continue;
            }
            for &a in &index.simple {
                if a.factor != 0 || self.bank.costs[a.left as usize] > 2 {
                    continue;
                }
                for outer in [Join::Mul, Join::Div] {
                    let t = from_fn::<_, N, _>(|k| outer.inverse(y[k], v[k]));
                    for inner in [Join::Over, Join::Mul] {
                        let z = from_fn(|k| inner.inverse(t[k], a.at(&self.bank, k)));
                        if let Some(e) = self.join(index, z, &index.simple, &[Join::Add(1.), Join::Add(-1.)], |e| {
                            outer.expr(self.bank.expr(i as u16), inner.expr(a.expr(&self.bank), e))
                        }) {
                            return Some(e);
                        }
                    }
                }
            }
            budget -= 1;
            if budget == 0 {
                break;
            }
        }
        None
    }

    // Independent of the integer beam: two inexpensive factors can have
    // a large product even when neither is correlated with the response.
    // Range queries on a common anchor seed a clipped residual fit. The
    // clipping is only for ordering, never used for acceptance.
    fn deflate(&self, index: &Index, y: Trace) -> Option<Expr> {
        let b = &self.bank;
        const P: usize = N / 2;
        let mut factors: Vec<_> = b
            .ops
            .iter()
            .enumerate()
            .filter_map(|(j, op)| {
                let t = b.traces[j][P];
                (t.is_normal()
                    && (matches!(op, super::Op::One | super::Op::Axis(_))
                        || b.costs[j] <= 5 && matches!(op, super::Op::Sum(..) | super::Op::Product(..) | super::Op::Map(super::Power(_), _))))
                .then_some((t.abs(), j))
            })
            .collect();
        factors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        const CUT: f64 = 0.006;
        let scales = y.map(|v| v.abs() + self.center);
        let mut heads = [(CUT, 0usize, 0usize, 1.); 3];
        for (i, &w) in index.quick.iter().enumerate() {
            let a = w.at(b, P);
            if !a.is_normal() {
                continue;
            }
            let center = y[P] / a;
            let delta = 0.02 * center.abs();
            let lo = center.abs() - delta;
            let start = factors.partition_point(|v| v.0 < lo);
            let prefix = from_fn::<_, 4, _>(|k| w.at(b, k));
            for &(size, j) in &factors[start..] {
                if size > center.abs() + delta {
                    break;
                }
                let f = &b.traces[j];
                let sign = (center * f[P]).signum();
                // Nearly constant multipliers can imitate a lower-order
                // correction. Compare products at their description cost.
                let price = if j == 0 { 1. } else { 1. + 0.25 * f64::from(b.costs[j]) };
                let mut err = 0.;
                // Evaluate the first four clipped errors together. All
                // contributions are nonnegative, so a crossed cutoff stays
                // crossed; keep the original accumulation order for ties.
                for k in 0..prefix.len() {
                    let r = (y[k] - sign * f[k] * prefix[k]) / scales[k];
                    err += price * r.powi(2).min(1e-3);
                }
                if err >= heads[2].0 {
                    continue;
                }
                for k in prefix.len()..N {
                    let r = (y[k] - sign * f[k] * w.at(b, k)) / scales[k];
                    err += price * r.powi(2).min(1e-3);
                    if err >= heads[2].0 {
                        break;
                    }
                }
                if err < heads[2].0 {
                    let at = heads.partition_point(|h| h.0 < err);
                    heads[at..].rotate_right(1);
                    heads[at] = (err, i, j, sign);
                }
            }
        }
        for (error, i, m, sign) in heads {
            if !(1e-24..CUT).contains(&error) {
                continue;
            }
            let w = index.quick[i];
            let h: Trace = from_fn(|k| sign * b.traces[m][k] * w.at(b, k));
            let leading = || constant(sign) * w.expr(b) * b.expr(m as u16);
            // Work in either coordinate of the extracted product before
            // trying the full dictionary of multiplicative perturbations.
            if m != 0 {
                for factor in [w, Word { left: m as u16, right: 0, factor: 0 }] {
                    for op in [Join::Mul, Join::Div] {
                        let residual = from_fn(|k| op.inverse(y[k] - h[k], factor.at(b, k)));
                        let restore = |t| leading() + op.expr(factor.expr(b), t);
                        if let Some(tail) = index.find(ROWS.map(|k| residual[k])) {
                            let pivot = ROWS.into_iter().max_by(|&i, &j| residual[i].abs().total_cmp(&residual[j].abs()))?;
                            let a = residual[pivot] / tail.at(b, pivot);
                            if a.is_normal() {
                                let c = if (a - a.round()).abs() < 1e-6 * a.abs() { a.round() } else { a };
                                let law = restore(constant(c) * tail.expr(b));
                                if self.accept(&law, &Columns::new(self.x)) {
                                    return Some(law);
                                }
                            }
                        }
                        // A shared multiplier need not cover the additive
                        // tail. Remove that tail before undoing the scale.
                        if matches!(op, Join::Mul) {
                            for &offset in &index.quick {
                                for s in [1., -1.] {
                                    let query = |k: usize| (y[k] - h[k] - s * offset.at(b, k)) / factor.at(b, k);
                                    let Some(u) = index.find(ROWS.map(query)) else {
                                        continue;
                                    };
                                    let t = query(ROWS[0]) / u.at(b, ROWS[0]);
                                    if !t.is_normal()
                                        || !(0..N).all(|k| ((query(k) - t * u.at(b, k)) * factor.at(b, k)).abs() <= 1e-8 * y[k].abs() + self.floor)
                                    {
                                        continue;
                                    }
                                    let scale = if (t - t.round()).abs() < 1e-7 * t.abs() { t.round() } else { t };
                                    let law = restore(constant(scale) * u.expr(b)) + constant(s) * offset.expr(b);
                                    if self.accept(&law, &Columns::new(self.x)) {
                                        return Some(law);
                                    }
                                }
                            }
                        }
                        if let Some(law) = self.fold_tail(index, &residual, restore) {
                            return Some(law);
                        }
                        if let Some(e) = self.join(index, residual, &index.quick, &[Join::Add(1.), Join::Add(-1.)], restore) {
                            return Some(e);
                        }
                    }
                }
            }
            for (j, v) in self.bank.traces.iter().enumerate() {
                if v[0].abs() > 0.5 {
                    continue;
                }
                for direction in [-1., 1.] {
                    for side in 0..3 {
                        let rem = |k: usize| {
                            let m = 1. + direction * v[k];
                            match side {
                                0 => y[k] / m - h[k],
                                1 => y[k] * m - h[k],
                                _ => y[k] - h[k] * m,
                            }
                        };
                        let Some(tail) = index.find(ROWS.map(rem)) else { continue };
                        let gain = rem(0) / tail.at(&self.bank, 0);
                        if !gain.is_finite() || !(0..N).all(|k| (rem(k) - gain * tail.at(&self.bank, k)).abs() <= 1e-10 * y[k].abs()) {
                            continue;
                        }
                        let scale = if (gain - gain.round()).abs() < 1e-5 * gain.abs() { gain.round() } else { gain };
                        let rest = constant(scale) * tail.expr(&self.bank);
                        let main = leading();
                        let m = Expr::one() + constant(direction) * self.bank.expr(j as u16);
                        let e = match side {
                            0 => (main + rest) * m,
                            1 => (main + rest) / m,
                            _ => main * m + rest,
                        };
                        if self.accept(&e, &Columns::new(self.x)) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }

    // A subgraph used twice can appear on both sides of any cut. Invert
    // its quadratic relation on the trace instead of enumerating pairs
    // of copies. The conjugate form retains the small root near q=0.
    fn quadratic_cut(&self, index: &Index, y: Trace) -> Option<Expr> {
        let b = &self.bank;
        let simple: Vec<_> = index.simple.iter().filter(|q| q.factor == 0 && b.costs[q.left as usize] <= 2).map(|&q| (q, ROWS.map(|k| q.at(b, k)))).collect();
        let solve = |offset: Option<(Word, f64)>| {
            let value = |k| offset.map_or(y[k], |(w, s)| (y[k] - s * w.at(b, k)).exp());
            let z = ROWS.map(value);
            for &(q, sample) in &simple {
                for sign in [1., -1.] {
                    let a = sample.map(|x| sign * x);
                    let d = from_fn::<_, 4, _>(|i| (4. * a[i]).mul_add(z[i], 1.).sqrt() + 1.);
                    if d.iter().any(|x| !x.is_finite()) {
                        continue;
                    }
                    for root in [from_fn(|i| 2. * z[i] / d[i]), from_fn(|i| -0.5 * d[i] / a[i])] {
                        let Some(word) = index.find(root) else {
                            continue;
                        };
                        let scale = root[0] / word.at(b, ROWS[0]);
                        if !scale.is_normal()
                            || !(0..N).all(|k| {
                                let t = scale * word.at(b, k);
                                let goal = value(k);
                                (t * (1. + sign * t * q.at(b, k)) - goal).abs() <= 1e-8 * goal.abs()
                            })
                        {
                            continue;
                        }
                        let gain = if (scale - scale.round()).abs() < 1e-7 * scale.abs() { scale.round() } else { scale };
                        let t = constant(gain) * word.expr(b);
                        let mut e = &t + constant(sign) * q.expr(b) * t.powi(2);
                        if let Some((w, s)) = offset {
                            e = e.log() + constant(s) * w.expr(b);
                        }
                        if self.accept(&e, &Columns::new(self.x)) {
                            return Some(e);
                        }
                    }
                }
            }
            None
        };
        if let Some(e) = solve(None) {
            return Some(e);
        }
        // Use the range of the inverse map to reject incompatible origins
        // before generating any nonlinear candidates.
        if self.center > 8. {
            for &w in &index.words {
                let c = b.costs[w.left as usize] + u8::from(w.factor != 0) * b.costs[w.right as usize];
                if c > 5 {
                    continue;
                }
                let s = (w.at(b, N / 2) * y[N / 2]).signum();
                if !ROWS.iter().all(|&k| (y[k] - s * w.at(b, k)).abs() <= 18.) {
                    continue;
                }
                if let Some(e) = solve(Some((w, s))) {
                    return Some(e);
                }
            }
        }
        None
    }

    pub(super) fn joins(&self, index: &Index, y: Trace, prefix: &[Step]) -> Option<Expr> {
        use Join::*;
        let ops = [Div, Mul, Add(1.), Add(-1.), Over];
        let words = if prefix.is_empty() || prefix.len() == 3 { &index.words } else { &index.quick };
        if let Some(e) = self.join(index, y, words, &ops, |e| {
            let head = Expr::sum(prefix.iter().map(|t| Expr::int(t.coeff.into()) * self.bank.expr(self.basis.words[t.index as usize].id)));
            head + e
        }) {
            return Some(e);
        }
        if !prefix.is_empty() {
            return None;
        }
        let transform = |z, undo: Undo| self.join(index, z, &index.quick, &ops, |e| undo.expr(e));
        if y.iter().all(|v| v.signum() == y[0].signum()) {
            let neg = y[0] < 0.;
            if let Some(e) = transform(y.map(|v| v * v), Undo::Root(neg)).or_else(|| transform(y.map(|v| v.abs().ln()), Undo::Exp(neg))) {
                return Some(e);
            }
        }
        if y.iter().all(|v| v.abs() <= 1.)
            && let Some(e) = transform(y.map(f64::asin), Undo::Sin).or_else(|| transform(y.map(f64::acos), Undo::Cos))
        {
            return Some(e);
        }
        if y.iter().all(|v| v.abs() <= 90.)
            && let Some(e) = transform(y.map(f64::exp), Undo::Log)
        {
            return Some(e);
        }
        if let Some(e) = transform(y.map(f64::atan), Undo::Tan) {
            return Some(e);
        }
        if let Some(e) = self.compose(index, y).or_else(|| self.sign_factors(index, y)).or_else(|| self.deflate(index, y)).or_else(|| self.revert(index, y)) {
            return Some(e);
        }
        if let Some(e) = self.folds(index, y) {
            return Some(e);
        }
        if let Some(e) = self.quadratic_cut(index, y) {
            return Some(e);
        }
        if let Some(e) = self.powers(index, y, y.map(|v| 1. / (v.abs() + self.center))) {
            return Some(e);
        }
        None
    }
}
