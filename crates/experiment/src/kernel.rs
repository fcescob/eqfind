use std::f64::consts::FRAC_PI_2;

pub(crate) const VISITS: usize = 10;
const SIZE: usize = 1 << 16;
const TOL: f64 = 2e-8;

#[derive(Clone, Copy)]
pub(crate) enum Op {
    Program,
    Product,
    Ratio,
    Sum,
    Difference,
    Sin,
    Cos,
    SinProduct,
    CosProduct,
}

#[derive(Clone, Copy)]
pub(crate) struct Branch {
    pub a: usize,
    pub b: usize,
    pub op: Op,
    pub gain: f64,
}

#[derive(Clone, Copy)]
pub(crate) enum Clock {
    Direct,
    Reciprocal,
    Root,
    Exponential,
}

#[derive(Clone, Copy)]
pub(crate) struct Phase {
    pub clock: Clock,
    pub left: Branch,
    pub right: Branch,
}

#[derive(Clone, Copy)]
struct Pair {
    a: u16,
    b: u16,
    op: u8,
}

impl Pair {
    fn at(self, x: &[[f64; VISITS]], row: usize) -> f64 {
        let u = x[self.a as usize][row];
        let v = x[self.b as usize][row];
        match self.op {
            0 => u,
            1 => u * v,
            2 => u / v,
            3 => u + v,
            4 => u - v,
            5 => u.sin(),
            6 => u.cos(),
            7 => (u * v).sin(),
            _ => (u * v).cos(),
        }
    }

    fn branch(self, gain: f64) -> Branch {
        let op = match self.op {
            0 => Op::Program,
            1 => Op::Product,
            2 => Op::Ratio,
            3 => Op::Sum,
            4 => Op::Difference,
            5 => Op::Sin,
            6 => Op::Cos,
            7 => Op::SinProduct,
            _ => Op::CosProduct,
        };
        Branch { a: self.a as usize, b: self.b as usize, op, gain }
    }
}

struct Probes<'a> {
    readings: &'a [f64; VISITS],
    x: &'a [[f64; VISITS]],
    pairs: Vec<Pair>,
    triples: Vec<[f64; 3]>,
    heads: Vec<u32>,
    next: Vec<u32>,
    ratios: Vec<f64>,
    found: Option<(Branch, Branch)>,
}

#[inline]
fn key(x: f64) -> usize {
    ((x.to_bits() >> 30).wrapping_mul(0x9e3779b97f4a7c15) >> 48) as usize
}

impl Probes<'_> {
    fn add(&mut self, a: usize, b: usize, op: u8) {
        let pair = Pair { a: a as u16, b: b as u16, op };
        let values = [0, 1, 2].map(|i| pair.at(self.x, i));
        if values.iter().all(|v| v.abs() < 1e12) && values.iter().any(|v| v.abs() > 1e-10) {
            let j = if values[0].abs() > values[1].abs() { 0 } else { 1 };
            if values[j] == 0. {
                return;
            }
            let ratio = values[1 - j] / values[j];
            let h = key(ratio);
            let mut k = self.heads[h];
            while k != 0 {
                let other = self.triples[k as usize];
                let gain = other[j] / values[j];
                if (other[1 - j] - values[1 - j] * gain).abs() < 1e-11 * other[j].abs() && (other[2] - values[2] * gain).abs() < 1e-11 * other[2].abs() {
                    return;
                }
                k = self.next[k as usize];
            }
            self.next.push(self.heads[h]);
            self.heads[h] = self.triples.len() as u32;
            self.triples.push(values);
            self.pairs.push(pair);
        }
    }

    fn check(&mut self, i: usize, j: usize, z: [f64; 3], mode: i32) -> bool {
        let a = self.triples[i];
        let b = self.triples[j];
        let mut pivot = 0.;
        let (mut c, mut d) = (0., 0.);
        for (u, v) in [(0, 1), (0, 2), (1, 2)] {
            let p = a[u] * b[v] - a[v] * b[u];
            if p.abs() > pivot {
                pivot = p.abs();
                c = (z[u] * b[v] - z[v] * b[u]) / p;
                d = (a[u] * z[v] - a[v] * z[u]) / p;
            }
        }
        if !(pivot > 0. && c.abs() < 1e10 && d.abs() < 1e10) {
            return false;
        }
        let left = self.pairs[i];
        let right = self.pairs[j];
        for k in 3..VISITS {
            let t = c * left.at(self.x, k) + d * right.at(self.x, k);
            let t = match mode {
                2 => 1. / t,
                3 => t.sqrt(),
                4 => t.exp(),
                _ => t,
            };
            let w = (t - (t / FRAC_PI_2).round() * FRAC_PI_2).abs();
            if !((w - self.readings[k]).abs() < 4e-7) {
                return false;
            }
        }
        self.found = Some((left.branch(c), right.branch(d)));
        true
    }

    fn experiment(&mut self, z: [f64; 3], count: usize, mode: i32) -> bool {
        let size = (2 * count).next_power_of_two().min(SIZE);
        self.heads[..size].fill(0);
        for i in 1..count {
            let a = self.triples[i];
            let r = (z[0] * a[1] - z[1] * a[0]) / (z[0] * a[2] - z[2] * a[0]);
            if !r.is_finite() {
                continue;
            }
            let lo = key(r * (1. - TOL)) & (size - 1);
            let hi = key(r * (1. + TOL)) & (size - 1);
            for h in [lo, hi] {
                let mut j = self.heads[h] as usize;
                while j != 0 {
                    if (self.ratios[j] - r).abs() <= TOL * r.abs() && self.check(i, j, z, mode) {
                        return true;
                    }
                    j = self.next[j] as usize;
                }
                if lo == hi {
                    break;
                }
            }
            self.ratios[i] = r;
            self.next[i] = self.heads[lo];
            self.heads[lo] = i as u32;
        }
        false
    }

    fn solve(&mut self, width: usize, linear: usize) -> i32 {
        for i in 0..width {
            self.add(i, 0, 0);
        }
        let basic = self.pairs.len();
        for i in 1..width {
            self.add(i, 0, 5);
            self.add(i, 0, 6);
            self.add(0, i, 2);
            for j in 1..linear {
                self.add(i, j, 1);
                self.add(i, j, 2);
                self.add(j, i, 2);
                self.add(i, j, 3);
                self.add(i, j, 4);
                if i < linear * (linear + 1) / 2 {
                    self.add(i, j, 7);
                    self.add(i, j, 8);
                }
            }
        }
        let medium = self.pairs.len();
        let quad = width.min(linear * (linear + 1) / 2);
        for i in 1..width {
            for j in linear..quad {
                for op in 1..=4 {
                    self.add(i, j, op);
                }
                self.add(j, i, 2);
            }
        }
        self.ratios.resize(self.triples.len(), 0.);
        let lift = |k: i32, t: f64| {
            if k % 2 == 0 { (k / 2) as f64 * FRAC_PI_2 + t } else { ((k + 1) / 2) as f64 * FRAC_PI_2 - t }
        };
        for radius in 0i32..=15 {
            let count = if radius <= 3 {
                self.triples.len()
            } else if radius <= 6 {
                medium
            } else {
                basic
            };
            for a in 0..=radius {
                for b in 0..=radius {
                    for c in 0..=radius {
                        if a.max(b).max(c) != radius {
                            continue;
                        }
                        for sign in 0..4 {
                            let v = lift(a, self.readings[0]);
                            let w = lift(b, self.readings[1]) * if sign & 1 == 0 { 1. } else { -1. };
                            let h = lift(c, self.readings[2]) * if sign & 2 == 0 { 1. } else { -1. };
                            let z = [v, w, h];
                            if self.experiment(z, count, 1) {
                                return 1;
                            }
                            if radius <= 5 || (radius <= 13 && count == basic) {
                                let width = if radius <= 2 { medium } else { basic };
                                if self.experiment(z.map(|x| 1. / x), width, 2) {
                                    return 2;
                                }
                                if sign == 0 {
                                    if self.experiment(z.map(|x| x * x), width, 3) {
                                        return 3;
                                    }
                                    if self.experiment(z.map(|x| x.ln()), width, 4) {
                                        return 4;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        0
    }
}

pub(crate) fn intervention(x: &[[f64; VISITS]], t: &[f64; VISITS], linear: usize) -> Option<Phase> {
    let width = x.len();
    if !(2..=8).contains(&linear) || !(linear..=600).contains(&width) {
        return None;
    }
    let mut p = Probes {
        readings: t,
        x,
        pairs: vec![Pair { a: 0, b: 0, op: 0 }],
        triples: vec![[0.; 3]],
        heads: vec![0; SIZE],
        next: vec![0],
        ratios: Vec::new(),
        found: None,
    };
    let clock = match p.solve(width, linear) {
        1 => Clock::Direct,
        2 => Clock::Reciprocal,
        3 => Clock::Root,
        4 => Clock::Exponential,
        _ => return None,
    };
    let (left, right) = p.found?;
    Some(Phase { clock, left, right })
}
