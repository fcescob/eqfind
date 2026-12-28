//! Invert an oscillating response without guessing its winding number.
//! Sine and cosine, with either sign, satisfy φ = ±asin(y) mod π/2.
//! Thus two readings give four addresses for the complementary phase. The
//! table stores turns as wrapping integers, not pairs of syntax trees.
use super::joins::{Index, Word};
use super::{Bank, Columns, Expr, N, Search, Trace, from_fn};

// The quantization only selects candidates. Always reconstruct both terms
// in radians and check the same choice of sign and function on all rows.
fn angle(x: f64) -> u32 {
    ((x * std::f64::consts::FRAC_2_PI).fract() * 4294967296.) as i64 as u32
}

fn key(x: u32, y: u32) -> u32 {
    let cell = |v: u32| v.wrapping_add(1 << 15) >> 16;
    (cell(x) << 16) | cell(y)
}

#[derive(Clone, Copy)]
struct Envelope {
    height: u16,
    shift: u16,
    copies: i8,
    reciprocal: bool,
}

impl Envelope {
    fn trace(self, b: &Bank, y: &Trace) -> Trace {
        let u = &b.traces[self.shift as usize];
        let v = &b.traces[self.height as usize];
        from_fn(|k| {
            let t = y[k] - f64::from(self.copies) * u[k];
            if self.reciprocal { t * v[k] } else { t / v[k] }
        })
    }

    fn law(self, b: &Bank, wave: Expr) -> Expr {
        let shift = Expr::int(self.copies.into()) * b.expr(self.shift);
        let v = b.expr(self.height);
        shift + if self.reciprocal { wave / v } else { wave * v }
    }
}

fn envelopes(b: &Bank, y: &Trace) -> Vec<(Envelope, Trace)> {
    let mut list = Vec::new();
    let mut atoms = Vec::new();
    for (i, &op) in b.ops.iter().enumerate() {
        if matches!(op, super::Op::One | super::Op::Axis(_)) || matches!(op,super::Op::Map(_,j) if matches!(b.ops[j as usize],super::Op::Axis(_))) {
            atoms.push(i as u16);
        }
    }
    // The fold tolerance cannot distinguish y from a zero reading if
    // the entire observed waveform vanishes against the proposed shift.
    // Reject that chart before a trivial inverse pair floods the index.
    for &height in &atoms {
        let v = &b.traces[height as usize];
        let observable = [false, true].map(|inv| (0..N).any(|i| if inv { (y[i] * v[i]).abs() > 2e-8 } else { y[i].abs() > 2e-8 * v[i].abs() }));
        if !observable[0] && !observable[1] {
            continue;
        }
        for &shift in &atoms {
            for copies in [0, 1, -1, 2, -2] {
                if copies == 0 && shift != 0 {
                    continue;
                }
                for reciprocal in [false, true] {
                    if !observable[reciprocal as usize] || height == 0 && reciprocal {
                        continue;
                    }
                    let model = Envelope { height, shift, copies, reciprocal };
                    let z = model.trace(b, y);
                    if z.iter().any(|v| !(v.abs() <= 1. + 5e-10)) || !z.iter().any(|v| *v > 0.84) || !z.iter().any(|v| *v < -0.84) {
                        continue;
                    }
                    if list.iter().any(|(_, v): &(_, Trace)| (v[1] - z[1]).abs() < 1e-10 && (v[N / 2] - z[N / 2]).abs() < 1e-10) {
                        continue;
                    }
                    list.push((model, z));
                    if list.len() == 4 {
                        return list;
                    }
                }
            }
        }
    }
    list
}

impl Search<'_> {
    fn fold_candidate(&self, env: Envelope, z: &Trace, scale: u16, u: Word, v: Option<(Word, f64)>) -> Option<Expr> {
        let b = &self.bank;
        let phase = |i| b.traces[scale as usize][i] * u.at(b, i) + v.map_or(0., |(t, s)| s * t.at(b, i));
        self.angle_fit(
            z,
            phase,
            || {
                let t = b.expr(scale) * u.expr(b);
                if let Some((v, d)) = v { t + Expr::int(d as i128) * v.expr(b) } else { t }
            },
            |wave| env.law(b, wave),
        )
    }

    fn angle_fit(&self, z: &Trace, phase: impl Fn(usize) -> f64, argument: impl Fn() -> Expr, restore: impl Fn(Expr) -> Expr) -> Option<Expr> {
        let (s, c) = phase(0).sin_cos();
        for (f, w) in [(super::Sin, s), (super::Cos, c)] {
            let sign = (z[0] * w).signum();
            if (sign * w - z[0]).abs() > 2e-8 || !(1..N).all(|i| (sign * f.trace([phase(i)])[0] - z[i]).abs() < 2e-8) {
                continue;
            }
            let law = restore(Expr::int(sign as i128) * f.apply(argument()));
            if self.accept(&law, &Columns::new(self.x)) {
                return Some(law);
            }
        }
        None
    }

    // Multiplication is not addition on the circle. Screen the products
    // in turns on one informative row before computing a single sine.
    pub(super) fn fold_tail(&self, index: &Index, z: &Trace, restore: impl Fn(Expr) -> Expr) -> Option<Expr> {
        if z.iter().any(|v| !(v.abs() <= 1. + 2e-8)) || !z.iter().any(|v| *v > 0.8) || !z.iter().any(|v| *v < -0.8) {
            return None;
        }
        let b = &self.bank;
        let k = (0..N).min_by(|&i, &j| (z[i].abs() - 0.5).abs().total_cmp(&(z[j].abs() - 0.5).abs()))?;
        let alpha = z[k].abs().asin() * std::f64::consts::FRAC_2_PI;
        let wraps = |turns: f64| ((turns - turns.round_ties_even()).abs() - alpha.min(1. - alpha)).abs() < 1e-7;
        for &u in &index.words {
            if wraps(u.at(b, k) * std::f64::consts::FRAC_2_PI)
                && let Some(law) = self.angle_fit(z, |r| u.at(b, r), || u.expr(b), &restore)
            {
                return Some(law);
            }
        }
        let right: Vec<_> = index.quick.iter().map(|w| w.at(b, k)).collect();
        for &u in &index.simple {
            let a = u.at(b, k) * std::f64::consts::FRAC_2_PI;
            for (chunk, values) in right.chunks(4).enumerate() {
                if let &[p, q, r, s] = values {
                    let mul = wraps(a * p) | wraps(a * q) | wraps(a * r) | wraps(a * s);
                    let div = wraps(a / p) | wraps(a / q) | wraps(a / r) | wraps(a / s);
                    if !(mul | div) {
                        continue;
                    }
                }
                for (offset, &v) in values.iter().enumerate() {
                    for inverse in [false, true] {
                        if !wraps(if inverse { a / v } else { a * v }) {
                            continue;
                        }
                        let w = index.quick[4 * chunk + offset];
                        let phase = |r| if inverse { u.at(b, r) / w.at(b, r) } else { u.at(b, r) * w.at(b, r) };
                        let argument = || if inverse { u.expr(b) / w.expr(b) } else { u.expr(b) * w.expr(b) };
                        if let Some(law) = self.angle_fit(z, phase, argument, &restore) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }

    pub(super) fn folds(&self, index: &Index, y: Trace) -> Option<Expr> {
        let b = &self.bank;
        let frames = envelopes(b, &y);
        if frames.is_empty() {
            return None;
        }
        let words = &index.words;
        let axes: Vec<_> = b.ops.iter().enumerate().filter_map(|(i, op)| matches!(op, super::Op::Axis(_)).then_some(i)).collect();
        let sums: Vec<_> = words
            .iter()
            .enumerate()
            .filter_map(|(i, w)| (w.factor.abs() == 1 && b.costs[w.left as usize] + b.costs[w.right as usize] <= 5).then_some(i))
            .collect();
        let mut table = vec![0u64; (words.len() * 4).next_power_of_two()];
        let shift = 32 - table.len().ilog2();
        let address = |h: u32| (h.wrapping_mul(0x9e3779b9) >> shift) as usize;
        let mut occupied = vec![0u64; table.len() / 4];
        let count = words.len() + axes.len() * sums.len();
        let mut turns = Vec::with_capacity(count);
        for (i, &word) in words.iter().enumerate() {
            let x = angle(word.at(b, N / 4));
            let y = angle(word.at(b, 3 * N / 4));
            turns.push((x, y));
            for (p, q, s) in [(x, y, 0), (x.wrapping_neg(), y.wrapping_neg(), 1)] {
                let h = key(p, q);
                let pos = address(h);
                occupied[pos >> 2] |= 1 << (h & 63);
                for j in [pos, pos ^ 1, pos ^ 2, pos ^ 3] {
                    let slot = &mut table[j];
                    if *slot == 0 {
                        *slot = (u64::from(h) << 32) | ((i as u64 + 1) << 1) | s;
                        break;
                    }
                    if (*slot >> 32) as u32 == h {
                        break;
                    }
                }
            }
        }
        // Distributing a shared input before reduction can lose an
        // entire turn. Compute the scaled sum first, just as on replay.
        for (env, z) in frames {
            let [a, c] = [N / 4, 3 * N / 4].map(|i| angle(z[i].clamp(-1., 1.).asin()));
            for i in 0..count {
                // Generate the amplified suffix only after the plain search
                // misses, then reuse it for every remaining envelope.
                if i == turns.len() {
                    for &p in &axes {
                        for &j in &sums {
                            let [x, y] = [N / 4, 3 * N / 4].map(|r| angle(b.traces[p][r] * words[j].at(b, r)));
                            turns.push((x, y));
                        }
                    }
                }
                let (x, y) = turns[i];
                for u in [a, a.wrapping_neg()] {
                    for v in [c, c.wrapping_neg()] {
                        let h = key(u.wrapping_sub(x), v.wrapping_sub(y));
                        let pos = address(h);
                        if h != 0 && occupied[pos >> 2] & (1 << (h & 63)) == 0 {
                            continue;
                        }
                        let (scale, word) = if i < words.len() {
                            (0, words[i])
                        } else {
                            let j = i - words.len();
                            (axes[j / sums.len()] as u16, words[sums[j % sums.len()]])
                        };
                        if h == 0
                            && let Some(law) = self.fold_candidate(env, &z, scale, word, None)
                        {
                            return Some(law);
                        }
                        for k in [pos, pos ^ 1, pos ^ 2, pos ^ 3] {
                            let slot = table[k];
                            if slot == 0 {
                                break;
                            }
                            if (slot >> 32) as u32 != h {
                                continue;
                            }
                            let j = (slot as u32 >> 1) as usize - 1;
                            let sign = if slot & 1 == 0 { 1. } else { -1. };
                            if let Some(law) = self.fold_candidate(env, &z, scale, word, Some((words[j], sign))) {
                                return Some(law);
                            }
                            break;
                        }
                    }
                }
            }
            if let Some(law) = self.fold_tail(index, &z, |wave| env.law(b, wave)) {
                return Some(law);
            }
        }
        None
    }
}
