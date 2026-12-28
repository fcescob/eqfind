use super::{Expr, Mat, N, QrFactor, Space, Trace, Word, dot, max_abs};

const K: usize = 7;

struct Ray {
    word: Word,
    pivot: usize,
    key: f64,
    direction: [f64; K],
}

impl Space<'_> {
    fn contrasts(&self, base: &[Word]) -> [Trace; K] {
        let n = base.len();
        let mut a = Mat::zeros(N, n + 1);
        for (i, &w) in base.iter().enumerate() {
            a.set_col(i, &self.letters.trace(w));
        }
        a.set_col(n, &self.cell.target);
        let qr = QrFactor::new(&a);
        std::array::from_fn(|i| {
            let mut p = [0.; N];
            p[n + 1 + i] = 1.;
            qr.apply_q(&mut p);
            p
        })
    }

    fn locate(&self, mut base: Vec<Word>, words: &[Word]) -> Option<Expr> {
        let q = self.contrasts(&base);
        let mut rays = Vec::with_capacity(words.len());
        let mut trials = 0;
        for &word in words {
            if base.contains(&word) {
                continue;
            }
            let u = self.letters.trace(word);
            let mut direction: [f64; K] = std::array::from_fn(|i| dot(&q[i], &u));
            let pivot = (0..K).max_by(|&i, &j| direction[i].abs().total_cmp(&direction[j].abs()))?;
            let scale = direction[pivot];
            if scale.abs() <= 1e-13 * max_abs(&u) {
                if trials < 12 {
                    base.push(word);
                    if let Some(law) = self.decode(&base, &[], Word::one(0)) {
                        return Some(law);
                    }
                    base.pop();
                    trials += 1;
                }
                continue;
            }
            for d in &mut direction {
                *d /= scale;
            }
            let key = direction[(pivot + 1) % K];
            rays.push(Ray { word, pivot, key, direction });
        }
        rays.sort_unstable_by(|a, b| a.pivot.cmp(&b.pivot).then_with(|| a.key.total_cmp(&b.key)));
        for (i, a) in rays.iter().enumerate() {
            for b in &rays[i + 1..] {
                if a.pivot != b.pivot || b.key - a.key > 3e-7 {
                    break;
                }
                if !a.direction.iter().zip(b.direction).all(|(u, v)| (u - v).abs() <= 3e-7) {
                    continue;
                }
                base.extend([a.word, b.word]);
                if let Some(law) = self.decode(&base, &[], Word::one(0)) {
                    return Some(law);
                }
                base.truncate(base.len() - 2);
                trials += 1;
                if trials >= 40 {
                    return None;
                }
            }
        }
        None
    }

    pub(super) fn rays(&self) -> Option<Expr> {
        let mut bank = Vec::new();
        let mut ratios: Vec<_> = self.linear.iter().copied().map(Word::one).collect();
        let mut roots = ratios.clone();
        for a in &self.axes {
            for &t in &[a.log, a.inverse_log, a.inverse[0], a.inverse[1]] {
                let w = Word::one(t);
                if self.good(w) {
                    bank.push(w);
                }
            }
            let h = Word::one(a.inverse_log);
            if self.good(h) {
                ratios.push(h);
            }
            for t in [a.sin, a.cos, a.inverse_log].into_iter().chain(a.log_weights[4..].iter().copied()) {
                bank.push(Word::pair(t, a.inverse[0]));
            }
            for b in &self.axes {
                if a.x == b.x {
                    continue;
                }
                ratios.push(Word::pair(a.x, b.inverse[1]));
                roots.push(Word::pair(a.root, b.inverse[0]));
                for t in a.log_weights.into_iter().chain(a.logs).chain([a.fractional[2], a.sin, a.cos, a.lifted[0]]) {
                    for u in [b.x, b.inverse[0], b.inverse[1], b.inverse_log] {
                        bank.push(Word::pair(t, u));
                    }
                }
                for c in &self.axes {
                    if c.x == a.x || c.x == b.x {
                        continue;
                    }
                    for t in a.log_weights {
                        for u in [b.x, b.inverse[1]] {
                            bank.push(Word(t, u, c.inverse_log));
                            if b.x < c.x || u != b.x {
                                bank.push(Word(t, u, c.x));
                            }
                        }
                    }
                }
            }
        }
        bank.retain(|&w| self.good(w));
        bank.sort_unstable_by_key(|w| (w.0, w.1, w.2));
        bank.dedup();
        ratios.retain(|&w| self.good(w));
        roots.retain(|&w| self.good(w));
        self.locate(roots, &bank).or_else(|| self.locate(ratios, &bank))
    }

    pub(super) fn raised(&self) -> Option<Expr> {
        if self.axes.len() < 3 {
            return None;
        }
        let mut basis = Vec::with_capacity(16);
        for a in &self.axes {
            for b in &self.axes {
                if a.x == b.x {
                    continue;
                }
                for c in &self.axes {
                    if c.x == a.x || c.x == b.x {
                        continue;
                    }
                    basis.clear();
                    for p in b.order {
                        for q in [0, c.x, c.powers[1]] {
                            basis.push(Word(a.x, p, q));
                        }
                    }
                    if self.good(Word::one(c.log))
                        && let Some(law) = self.decode(&basis, &[], Word::one(c.log))
                    {
                        return Some(law);
                    }
                    if !self.good(Word::one(b.root)) {
                        continue;
                    }
                    basis.clear();
                    for p in [b.root, b.fractional[2], b.lifted[0], b.lifted[1]] {
                        basis.extend([Word::pair(a.x, p), Word(a.x, p, c.x)]);
                    }
                    for g in [b.exponential, b.lifted[2]] {
                        if self.good(Word::one(g)) {
                            basis.extend([Word::pair(a.x, g), Word(a.x, b.x, g)]);
                        }
                    }
                    if let Some(law) = self.decode(&basis, &[], Word::one(0)) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}
