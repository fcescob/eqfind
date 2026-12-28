use std::f64::consts::FRAC_PI_2;

pub(crate) const N: usize = 10;
const SIZE: usize = 1 << 19;
const TOL: f64 = 2e-8;

fn fold(v: f64) -> f64 {
    (v - (v / FRAC_PI_2).round() * FRAC_PI_2).abs()
}

#[derive(Default, Clone, Copy)]
struct Word {
    i: u16,
    j: u16,
    op: u8,
}

impl Word {
    fn at(self, x: &[f64], row: usize) -> f64 {
        let a = x[N * self.i as usize + row];
        let b = x[N * self.j as usize + row];
        match self.op {
            0 => a,
            1 => a * b,
            2 => a / b,
            3 => a + b,
            4 => a - b,
            5 => (a * b).sin(),
            6 => (a * b).cos(),
            7 => (a + b).sin(),
            8 => (a + b).cos(),
            9 => (a - b).sin(),
            10 => (a - b).cos(),
            11 => (a / b).sin(),
            _ => (a / b).cos(),
        }
    }

    fn write(self, c: f64, out: &mut [f64]) {
        out.copy_from_slice(&[self.i as f64, self.j as f64, self.op as f64, c]);
    }
}

#[derive(Default, Clone, Copy)]
struct Entry {
    v: f64,
    word: Word,
    next: u32,
}

struct Kernel<'a> {
    x: &'a [f64],
    target: &'a [f64],
    entries: Vec<Entry>,
    head: Vec<u32>,
    answer: [f64; 8],
}

fn bin(t: f64) -> usize {
    (t * 20_000_000.) as usize
}

fn line(v: f64) -> usize {
    ((v.to_bits() >> 29).wrapping_mul(0x9e3779b97f4a7c15) >> 45) as usize
}

impl Kernel<'_> {
    fn test(&mut self, a: Word, b: Word, gain: f64) -> bool {
        for row in (0..N).rev() {
            let phase = a.at(self.x, row) + gain * b.at(self.x, row);
            if !((fold(phase) - self.target[row]).abs() < 5e-7) {
                return false;
            }
        }
        a.write(1., &mut self.answer[..4]);
        b.write(gain, &mut self.answer[4..]);
        true
    }

    fn insert(&mut self, h: usize, v: f64, word: Word) {
        let next = self.head[h];
        self.head[h] = self.entries.len() as u32;
        self.entries.push(Entry { v, word, next });
    }

    fn reset(&mut self) {
        self.head.fill(0);
        self.entries.truncate(1);
    }

    fn pairs(&mut self, left: u16, right: u16, angular: bool, mut action: impl FnMut(&mut Self, Word) -> bool) -> bool {
        for i in 0..left {
            if action(self, Word { i, j: 0, op: 0 }) {
                return true;
            }
            for j in 1..right.min(i + 1) {
                for op in 1..=if angular { 12 } else { 4 } {
                    if action(self, Word { i, j, op }) {
                        return true;
                    }
                    if matches!(op, 2 | 11 | 12) && action(self, Word { i: j, j: i, op }) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn translate(&mut self, a: Word) -> bool {
        let x = a.at(self.x, 0);
        if x.abs() < 1e8 {
            for v in [fold(x + self.target[0]), fold(x - self.target[0])] {
                self.insert(bin(v) & (SIZE - 1), v, a);
            }
        }
        false
    }

    fn collision(&mut self, b: Word) -> bool {
        let v = fold(b.at(self.x, 0));
        if !v.is_finite() {
            return false;
        }
        let lo = bin(v - TOL);
        let hi = bin(v + TOL);
        for k in lo..=hi {
            let mut j = self.head[k & (SIZE - 1)];
            while j != 0 {
                let a = self.entries[j as usize];
                if (a.v - v).abs() <= TOL && (self.test(a.word, b, 1.) || self.test(a.word, b, -1.)) {
                    return true;
                }
                j = a.next;
            }
        }
        false
    }

    fn direction(&mut self, b: Word) -> bool {
        let v = b.at(self.x, 0) / b.at(self.x, 1);
        if !(1e-14..1e14).contains(&v.abs()) {
            return false;
        }
        let h = line(v);
        let mut j = self.head[h];
        while j != 0 {
            let e = self.entries[j as usize];
            if (v - e.v).abs() < 1e-12 * v.abs() {
                return false;
            }
            j = e.next;
        }
        self.insert(h, v, b);
        false
    }

    fn calibrate(&mut self, a: Word) -> bool {
        let mut lifts = [[0.; 14]; 2];
        for (row, z) in lifts.iter_mut().enumerate() {
            let offset = a.at(self.x, row);
            if !(offset.abs() < 1e8) {
                return false;
            }
            let x = offset - (offset / FRAC_PI_2).round() * FRAC_PI_2;
            for (k, pair) in z.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let d = (k as f64 - 3.) * FRAC_PI_2 - x;
                pair[0] = d + self.target[row];
                pair[1] = d - self.target[row];
            }
        }
        for u in lifts[0] {
            for v in lifts[1] {
                let r = u / v;
                let lo = line(r * (1. - TOL));
                let hi = line(r * (1. + TOL));
                for k in [lo, hi] {
                    let mut j = self.head[k];
                    while j != 0 {
                        let b = self.entries[j as usize];
                        if (r - b.v).abs() < TOL * r.abs() && self.test(a, b.word, u / b.word.at(self.x, 0)) {
                            return true;
                        }
                        j = b.next;
                    }
                    if lo == hi {
                        break;
                    }
                }
            }
        }
        false
    }
}

pub(crate) fn folded_relation(input: &[f64], target: &[f64], width: usize, compact: usize) -> Option<[f64; 8]> {
    if !(2..=256).contains(&compact) || !(compact..=2400).contains(&width) || input.len() != N * width || target.len() != N {
        return None;
    }
    let (width, compact) = (width as u16, compact as u16);
    let mut k = Kernel { x: input, target, answer: [0.; 8], entries: vec![Entry::default()], head: vec![0; SIZE] };
    k.pairs(compact, compact, false, Kernel::translate);
    if k.pairs(width, width, false, Kernel::collision) || k.pairs(width, compact, true, Kernel::collision) {
        return Some(k.answer);
    }
    k.reset();
    k.pairs(compact, compact, true, Kernel::direction);
    k.pairs(compact, compact, false, Kernel::calibrate).then_some(k.answer)
}
