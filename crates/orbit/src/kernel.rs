use std::f64::consts::FRAC_PI_2;

pub(crate) const INPUT: u8 = 0;
pub(crate) const SCALE: u8 = 1;
pub(crate) const NEG: u8 = 2;
pub(crate) const SQ: u8 = 3;
pub(crate) const CUBE: u8 = 4;
pub(crate) const INV: u8 = 5;
pub(crate) const ROOT: u8 = 6;
pub(crate) const LOG: u8 = 7;
pub(crate) const EXP: u8 = 8;
pub(crate) const SIN: u8 = 9;
pub(crate) const COS: u8 = 10;
pub(crate) const ADD: u8 = 11;
pub(crate) const MUL: u8 = 12;
pub(crate) const DIV: u8 = 13;
const OVER: u8 = 14;
pub(crate) const GAIN: u8 = 15;

pub(crate) const ROWS: usize = 10;

fn apply(op: u8, x: f64, y: f64) -> f64 {
    match op {
        NEG => -x,
        SQ => x * x,
        CUBE => x * x * x,
        INV => 1. / x,
        ROOT => x.sqrt(),
        LOG => x.ln(),
        EXP => x.exp(),
        SIN => x.sin(),
        COS => x.cos(),
        ADD => x + y,
        MUL => x * y,
        DIV => x / y,
        OVER => y / x,
        _ => unreachable!("inputs, scales and gains are not applied through a path"),
    }
}

fn fold(x: f64) -> f64 {
    (x - (x / FRAC_PI_2).round() * FRAC_PI_2).abs()
}

#[derive(Clone, Copy, Default)]
struct Node {
    value: f64,
    left: i32,
    right: i32,
    op: u8,
    next: i32,
}

#[derive(Clone, Copy, Default)]
struct Edge {
    op: u8,
    other: i32,
    sign: i32,
}

const SIZE: usize = 1 << 20;
const TOL: f64 = 2e-8;

fn key(x: f64) -> usize {
    let t = (x.abs().to_bits() >> 30) as u32;
    (t.wrapping_mul(2654435761) >> 12) as usize
}

fn buckets(x: f64) -> [usize; 2] {
    [key(x * (1. - TOL)), key(x * (1. + TOL))]
}

fn record(wanted: &mut [u64], x: f64) {
    for k in buckets(x) {
        wanted[k >> 6] |= 1 << (k & 63);
    }
}

#[inline]
fn open<const WAYS: usize>(bits: &[u64], spots: &[[u32; LANES]; WAYS]) -> u64 {
    const { assert!(WAYS * LANES <= 64) };
    let mut open = 0;
    for (way, spots) in spots.iter().enumerate() {
        for (lane, &spot) in spots.iter().enumerate() {
            open |= (bits[spot as usize >> 6] >> (spot & 63) & 1) << (lane * WAYS + way);
        }
    }
    open
}

fn members(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let at = (mask != 0).then_some(mask.trailing_zeros() as usize);
        mask &= mask.wrapping_sub(1);
        at
    })
}

struct Sieve(Vec<u64>);

impl Sieve {
    const BITS: u32 = 25;
    const REACH: f64 = 1.02 * TOL;

    fn new() -> Sieve {
        Sieve(vec![0; 1 << (Self::BITS - 6)])
    }

    #[inline]
    fn spot(x: f64) -> u32 {
        let t = x.abs().to_bits() >> 29;
        (t as u32 ^ (t >> 16) as u32).wrapping_mul(0x9e37_79b1) >> (32 - Self::BITS)
    }

    fn mark(&mut self, x: f64) {
        for end in [x * (1. - Self::REACH), x * (1. + Self::REACH)] {
            let k = Self::spot(end) as usize;
            self.0[k >> 6] |= 1 << (k & 63);
        }
    }

    #[inline]
    fn holds(&self, spot: u32) -> bool {
        self.0[spot as usize >> 6] >> (spot & 63) & 1 != 0
    }
}

const LANES: usize = 8;

const TICKS: f64 = 20_000_000.;
const NOWHERE: u32 = (1 << 24) - 1;

#[inline]
fn slot(t: f64) -> u32 {
    let k = (fold(t) * TICKS) as u64 as u32;
    if t.abs() < 1e10 { k } else { NOWHERE }
}

struct Circle {
    bits: Vec<u64>,
    starts: Vec<u32>,
    branches: Vec<Branch>,
    goal: Goal,
}

#[derive(Clone, Copy, Default)]
struct Branch {
    id: i32,
    phase: Phase,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Phase(u32);

impl Phase {
    const TURN: f64 = 4_294_967_296. / FRAC_PI_2;
    const SLACK: i64 = 256;
    const UNKNOWN: Phase = Phase(u32::MAX);
    const NEVER: Phase = Phase(u32::MAX - 1);

    #[inline]
    fn of(angle: f64) -> Phase {
        let known = Phase(((angle * Self::TURN) as i64 as u32).min(u32::MAX - 2));
        let size = angle.abs();
        if size < 1e8 {
            known
        } else if size < f64::INFINITY {
            Phase::UNKNOWN
        } else {
            Phase::NEVER
        }
    }
}

struct Goal {
    fold: i64,
    reach: i64,
}

impl Goal {
    fn new(target: f64) -> Goal {
        Goal { fold: (target * Phase::TURN) as i64, reach: (2e-7 * (1. + target.abs()) * Phase::TURN) as i64 + Phase::SLACK }
    }

    #[inline]
    fn open(&self, a: Phase, b: Phase) -> bool {
        let near = |angle: u32| (i64::from((angle as i32).unsigned_abs()) - self.fold).abs() <= self.reach;
        near(a.0.wrapping_add(b.0)) || near(a.0.wrapping_sub(b.0)) || a == Phase::UNKNOWN || b == Phase::UNKNOWN
    }
}

impl Circle {
    fn new([target, end]: [f64; 2], values: &[f64], last: &[f64]) -> Self {
        let mut bits = vec![0u64; 1 << 18];
        let mut links: Vec<(u32, u32)> = Vec::with_capacity(9 * values.len() / 4);
        for (id, &value) in values.iter().enumerate().skip(1) {
            if Phase::of(last[id]) == Phase::NEVER {
                continue;
            }
            for angle in [target - fold(value), target + fold(value)] {
                let x = fold(angle);
                let lo = ((x - 2e-9) * TICKS) as usize;
                let hi = ((x + 2e-9) * TICKS) as usize;
                for k in lo..=hi {
                    bits[k >> 6] |= 1 << (k & 63);
                    links.push(((k & (SIZE - 1)) as u32, id as u32));
                }
            }
        }
        let mut starts = vec![0u32; SIZE + 2];
        for &(h, _) in &links {
            starts[h as usize + 2] += 1;
        }
        for h in 2..starts.len() {
            starts[h] += starts[h - 1];
        }
        let mut branches = vec![Branch::default(); links.len()];
        for &(h, id) in links.iter().rev() {
            let next = &mut starts[h as usize + 1];
            branches[*next as usize] = Branch { id: id as i32, phase: Phase::of(last[id as usize]) };
            *next += 1;
        }
        Self { bits, starts, branches, goal: Goal::new(end) }
    }

    #[inline]
    fn holds(&self, slot: u32) -> bool {
        self.bits[slot as usize >> 6] >> (slot & 63) & 1 != 0
    }

    #[inline]
    fn at(&self, slot: u32, phase: Phase) -> impl Iterator<Item = i32> {
        let h = slot as usize & (SIZE - 1);
        let branches = if phase == Phase::NEVER { &[] } else { &self.branches[self.starts[h] as usize..self.starts[h + 1] as usize] };
        branches.iter().filter(move |branch| self.goal.open(phase, branch.phase)).map(|branch| branch.id)
    }
}

#[derive(Clone, Copy)]
enum Way {
    Sum,
    Difference,
    Product,
    Quotient,
    Inverse,
}

impl Way {
    #[inline]
    fn join<const K: usize>(self, a: f64, b: &[f64; K]) -> [f64; K] {
        match self {
            Way::Sum => b.map(|b| a + b),
            Way::Difference => b.map(|b| a - b),
            Way::Product => b.map(|b| a * b),
            Way::Quotient => b.map(|b| a / b),
            Way::Inverse => b.map(|b| b / a),
        }
    }

    fn node(self, a: i32, b: i32) -> (u8, i32, i32) {
        match self {
            Way::Sum => (ADD, a, b),
            Way::Difference => (ADD, a, -b),
            Way::Product => (MUL, a, b),
            Way::Quotient => (DIV, a, b),
            Way::Inverse => (DIV, b, a),
        }
    }
}

struct Join<'a> {
    input: &'a [f64],
    target: &'a [f64],
    folded: bool,
    nodes: Vec<Node>,
    head: Vec<i32>,
    sieve: Sieve,
    wanted: Vec<u64>,
    rows: Vec<[f64; ROWS]>,
    siblings: Vec<[[f64; LANES]; 2]>,
    path: [Edge; 4],
    answer: Vec<i32>,
}

impl Join<'_> {
    fn add(&mut self, value: f64, op: u8, left: i32, right: i32) {
        if !(1e-11..1e10).contains(&value.abs()) {
            return;
        }
        let k = key(value);
        if self.sieve.holds(Sieve::spot(value)) {
            let mut i = self.head[k];
            while i != 0 {
                let n = &self.nodes[i as usize];
                if (n.value.abs() - value.abs()).abs() < 1e-12 * value.abs() {
                    return;
                }
                i = n.next;
            }
        }
        self.nodes.push(Node { value, op, left, right, next: self.head[k] });
        self.head[k] = self.nodes.len() as i32 - 1;
        self.sieve.mark(value);
    }

    fn grow(&mut self, width: i32) -> [i32; 4] {
        for i in 0..width {
            self.add(self.input[i as usize * self.target.len()], INPUT, i, 0);
        }
        let mut ends = [0; 4];
        ends[0] = self.nodes.len() as i32;
        for cost in 1..=3 {
            let first = if cost == 1 { 1 } else { ends[cost - 2] };
            for i in first..ends[cost - 1] {
                let a = self.nodes[i as usize].value;
                for op in SQ..=COS {
                    self.add(apply(op, a, 0.), op, i, 0);
                    if op == EXP || (a < 0. && (op == ROOT || op == LOG)) {
                        self.add(apply(op, -a, 0.), op, -i, 0);
                    }
                }
            }
            for lo in 0..=(cost - 1) / 2 {
                let hi = cost - 1 - lo;
                for i in (if hi == 0 { 1 } else { ends[hi - 1] })..ends[hi] {
                    let a = self.nodes[i as usize].value;
                    for j in (if lo == 0 { 1 } else { ends[lo - 1] })..ends[lo].min(i + 1) {
                        let b = self.nodes[j as usize].value;
                        self.add(a + b, ADD, i, j);
                        self.add(a - b, ADD, i, -j);
                        self.add(a * b, MUL, i, j);
                        self.add(a / b, DIV, i, j);
                        self.add(b / a, DIV, j, i);
                    }
                }
            }
            ends[cost] = self.nodes.len() as i32;
        }
        for id in 0..ends[2] {
            let values = std::array::from_fn(|row| self.operate(id as usize, row));
            self.rows.push(values);
        }
        let cheap: Vec<[f64; 2]> = self.nodes.iter().zip(&self.rows).skip(1).map(|(n, rows)| [n.value, rows[ROWS - 1]]).collect();
        let row = |block: &[[f64; 2]], row: usize| std::array::from_fn(|k| block.get(k).map_or(1., |values| values[row]));
        self.siblings = cheap.chunks(LANES).map(|block| [row(block, 0), row(block, 1)]).collect();
        ends
    }

    fn operate(&self, id: usize, row: usize) -> f64 {
        let n = &self.nodes[id];
        match n.op {
            INPUT => self.input[n.left as usize * self.target.len() + row],
            SCALE => self.value(n.left, row) * (n.right as f64 / 100.),
            GAIN => self.value(n.left, row) * n.value,
            _ => apply(n.op, self.value(n.left, row), if n.right == 0 { 0. } else { self.value(n.right, row) }),
        }
    }

    #[inline(never)]
    fn close(&mut self, t: f64, (op, left, right): (u8, i32, i32), branch: i32) -> bool {
        let v = self.nodes[branch as usize].value;
        for sign in [1, -1] {
            if (fold(t + sign as f64 * v) - self.target[0]).abs() <= TOL {
                self.path[0] = Edge { op: ADD, other: sign * branch, sign: 1 };
                self.nodes.push(Node { value: t, op, left, right, next: 0 });
                if self.check(self.nodes.len() as i32 - 1, 1) {
                    return true;
                }
                self.nodes.pop();
            }
        }
        false
    }

    fn circle(&mut self, ends: [i32; 4]) -> bool {
        let values: Vec<f64> = self.nodes.iter().map(|n| n.value).collect();
        let last: Vec<f64> = (0..self.nodes.len()).map(|id| self.value(id as i32, ROWS - 1)).collect();
        let index = Circle::new([self.target[0], self.target[ROWS - 1]], &values, &last);
        for i in 1..self.nodes.len() {
            let Node { value, op, left, right, .. } = self.nodes[i];
            let k = slot(value);
            if index.holds(k) && index.at(k, Phase::of(last[i])).any(|branch| branch < i as i32 && self.close(value, (op, left, right), branch)) {
                return true;
            }
        }
        for i in 1..ends[1] {
            let (x, end) = (values[i as usize], last[i as usize]);
            for k in 1..=500 {
                let c = k as f64 / 100.;
                let t = (x * c, end * c);
                let a = self.nodes.len() as i32;
                self.nodes.push(Node { value: t.0, op: SCALE, left: i, right: k, next: 0 });
                for op in [SIN, COS, EXP] {
                    let u = apply(op, t.0, 0.);
                    let k = slot(u);
                    if index.holds(k) && index.at(k, Phase::of(apply(op, t.1, 0.))).any(|branch| self.close(u, (op, a, 0), branch)) {
                        return true;
                    }
                }
                if self.sweep(&index, t, a, ends[1], &[Way::Sum, Way::Difference]) {
                    return true;
                }
                self.nodes.pop();
            }
        }
        for i in ends[1]..ends[3] {
            let t = (values[i as usize], last[i as usize]);
            let size = if i < ends[2] { ends[1] } else { ends[0] };
            if self.sweep(&index, t, i, size, &[Way::Sum, Way::Difference, Way::Product, Way::Quotient, Way::Inverse]) {
                return true;
            }
        }
        false
    }

    fn sweep<const WAYS: usize>(&mut self, index: &Circle, t: (f64, f64), a: i32, stop: i32, ways: &[Way; WAYS]) -> bool {
        let count = stop as usize - 1;
        for block in 0..count.div_ceil(LANES) {
            let [row, tail] = &self.siblings[block];
            let slots = ways.map(|way| way.join(t.0, row).map(slot));
            let open = open(&index.bits, &slots);
            if open == 0 {
                continue;
            }
            let phases = ways.map(|way| way.join(t.1, tail).map(Phase::of));
            for at in members(open) {
                let (lane, way) = (at / WAYS, at % WAYS);
                let sibling = block * LANES + lane;
                if sibling >= count {
                    break;
                }
                for branch in index.at(slots[way][lane], phases[way][lane]) {
                    let [value] = ways[way].join(t.0, &[self.siblings[block][0][lane]]);
                    if self.close(value, ways[way].node(a, sibling as i32 + 1), branch) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn scales(&mut self, first: i32, stop: i32) {
        let wanted = std::mem::take(&mut self.wanted);
        if wanted.is_empty() {
            self.nodes.reserve((stop - first).max(0) as usize * 499);
        }
        for i in first..stop {
            let a = self.nodes[i as usize].value;
            for k in 1..=500 {
                let value = a * (k as f64 / 100.);
                let h = key(value);
                if k != 100 && (wanted.is_empty() || wanted[h >> 6] >> (h & 63) & 1 != 0) {
                    self.add(value, SCALE, i, k);
                }
            }
        }
    }

    fn projective(&mut self, ends: [i32; 4]) -> bool {
        self.head.fill(0);
        self.sieve.0.fill(0);
        let mut ratio = vec![0.; ends[3] as usize];
        for i in 1..ends[3] {
            let r = self.nodes[i as usize].value / self.value(i, 1);
            if !r.is_finite() || r == 0. {
                continue;
            }
            ratio[i as usize] = r;
            let h = key(r);
            self.nodes[i as usize].next = self.head[h];
            self.head[h] = i;
            self.sieve.mark(r);
        }
        let mut lifts = [Vec::new(), Vec::new()];
        for (r, row) in lifts.iter_mut().enumerate() {
            let t = self.target[r];
            if self.folded {
                for k in -10..=10 {
                    row.extend([k as f64 * FRAC_PI_2 + t, k as f64 * FRAC_PI_2 - t]);
                }
            } else {
                row.push(t);
            }
        }
        let (mut falls, mut ratios, mut spots) = (vec![0.; lifts[1].len()], vec![0.; lifts[1].len()], vec![0; lifts[1].len()]);
        let stop = if self.folded { ends[2] } else { ends[3] };
        let start = if self.folded { 0 } else { 1 - stop };
        for a in start..stop {
            let center = |row| {
                let mut x = if a == 0 { 0. } else { self.value(a, row) };
                if self.folded {
                    x -= (x / FRAC_PI_2).round() * FRAC_PI_2;
                }
                x
            };
            let (x, y) = (center(0), center(1));
            self.path[0] = Edge { op: ADD, other: a, sign: 1 };
            falls.iter_mut().zip(&lifts[1]).for_each(|(fall, v)| *fall = v - y);
            for u in &lifts[0] {
                let dx = u - x;
                ratios.iter_mut().zip(&falls).for_each(|(r, fall)| *r = dx / fall);
                spots.iter_mut().zip(&ratios).for_each(|(spot, r)| *spot = Sieve::spot(*r));
                for (&r, &spot) in ratios.iter().zip(&spots) {
                    if !self.sieve.holds(spot) || !r.is_finite() || r == 0. {
                        continue;
                    }
                    let [lo, hi] = buckets(r);
                    for &h in &[lo, hi] {
                        let mut b = self.head[h];
                        while b != 0 {
                            let n = self.nodes[b as usize];
                            if (ratio[b as usize] - r).abs() <= TOL * r.abs() {
                                let gain = dx / n.value;
                                self.nodes.push(Node { value: gain, op: GAIN, left: b, right: 0, next: 0 });
                                if self.check(self.nodes.len() as i32 - 1, usize::from(a != 0)) {
                                    return true;
                                }
                                self.nodes.pop();
                            }
                            b = n.next;
                        }
                        if lo == hi {
                            break;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn value(&self, id: i32, row: usize) -> f64 {
        let at = id.unsigned_abs() as usize;
        let v = match self.rows.get(at) {
            Some(values) => values[row],
            None => self.operate(at, row),
        };
        if id < 0 { -v } else { v }
    }

    fn emit(&mut self, id: i32) {
        let n = self.nodes[id.unsigned_abs() as usize];
        if n.op == INPUT {
            self.answer.extend([INPUT as i32, n.left]);
        } else {
            self.emit(n.left);
            if n.op == SCALE {
                self.answer.extend([SCALE as i32, n.right]);
            } else if n.op == GAIN {
                let bits = n.value.to_bits();
                self.answer.extend([GAIN as i32, bits as i32, (bits >> 32) as i32]);
            } else {
                if n.right != 0 {
                    self.emit(n.right);
                }
                self.answer.push(n.op as i32);
            }
        }
        if id < 0 {
            self.answer.push(NEG as i32);
        }
    }

    #[inline]
    fn meets(&self, v: f64, row: usize) -> bool {
        let t = self.target[row];
        (v - t).abs() <= 2e-7 * (1. + t.abs())
    }

    fn check(&mut self, id: i32, depth: usize) -> bool {
        for row in (0..self.target.len()).rev() {
            let mut v = self.value(id, row);
            for e in self.path[..depth].iter().rev() {
                let b = if e.other == 0 { 0. } else { self.value(e.other, row) };
                v = e.sign as f64 * apply(e.op, v, b);
            }
            if self.folded {
                v = fold(v);
            }
            if !self.meets(v, row) {
                return false;
            }
        }
        self.emit(id);
        for j in (0..depth).rev() {
            let e = self.path[j];
            if e.other != 0 {
                self.emit(e.other);
            }
            self.answer.push(e.op as i32);
            if e.sign < 0 {
                self.answer.push(NEG as i32);
            }
        }
        true
    }

    #[inline]
    fn lookup(&mut self, x: f64, depth: usize) -> bool {
        if !self.sieve.holds(Sieve::spot(x)) || !(1e-11..1e10).contains(&x.abs()) {
            return false;
        }
        let [a, b] = buckets(x);
        self.bucket(a, x, depth) || (a != b && self.bucket(b, x, depth))
    }

    fn bucket(&mut self, key: usize, x: f64, depth: usize) -> bool {
        let mut i = self.head[key];
        while i != 0 {
            let Node { value, next, .. } = self.nodes[i as usize];
            if (value.abs() - x.abs()).abs() <= TOL * x.abs() && self.check(if value * x > 0. { i } else { -i }, depth) {
                return true;
            }
            i = next;
        }
        false
    }

    fn cut(&mut self, x: f64, depth: usize, widths: &[i32]) -> bool {
        if !self.wanted.is_empty() {
            record(&mut self.wanted, x);
        }
        if self.lookup(x, depth) {
            return true;
        }
        if widths.is_empty() || !x.is_finite() {
            return false;
        }
        let next = &widths[1..];
        if next.is_empty() {
            if self.scan(x, depth, widths[0]) {
                return true;
            }
        } else {
            for i in 1..widths[0] {
                let b = self.nodes[i as usize].value;
                for (op, other, t) in Self::edges(x, b, i) {
                    self.path[depth] = Edge { op, other, sign: 1 };
                    if self.cut(t, depth + 1, next) {
                        return true;
                    }
                }
            }
        }
        let sign = if x < 0. { -1 } else { 1 };
        for (op, t, s) in
            [(ROOT, x * x, sign), (SQ, x.abs().sqrt(), sign), (CUBE, x.cbrt(), 1), (EXP, x.abs().ln(), sign), (LOG, x.exp(), 1), (LOG, (-x).exp(), -1)]
        {
            self.path[depth] = Edge { op, other: 0, sign: s };
            if self.cut(t, depth + 1, next) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn edges(x: f64, b: f64, i: i32) -> [(u8, i32, f64); 5] {
        [(ADD, i, x - b), (ADD, -i, x + b), (MUL, i, x / b), (DIV, i, x * b), (OVER, i, b / x)]
    }

    fn scan(&mut self, x: f64, depth: usize, stop: i32) -> bool {
        let count = stop as usize - 1;
        for block in 0..count.div_ceil(LANES) {
            let [b, _] = &self.siblings[block];
            let operands = [b.map(|b| x - b), b.map(|b| x + b), b.map(|b| x / b), b.map(|b| x * b), b.map(|b| b / x)];
            if !self.wanted.is_empty() {
                for &t in operands.iter().flatten() {
                    record(&mut self.wanted, t);
                }
            }
            for at in members(open(&self.sieve.0, &operands.map(|t| t.map(Sieve::spot)))) {
                let (lane, way) = (at / 5, at % 5);
                let sibling = block * LANES + lane;
                if sibling < count {
                    let (op, other, t) = Self::edges(x, self.siblings[block][0][lane], sibling as i32 + 1)[way];
                    self.path[depth] = Edge { op, other, sign: 1 };
                    if self.lookup(t, depth + 1) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn search(&mut self, ends: [i32; 4], turns: i32) -> bool {
        let z = self.target[0];
        for j in 0..=2 * turns {
            let k = if j % 2 == 0 { j / 2 } else { -(j + 1) / 2 };
            let t = z + k as f64 * FRAC_PI_2;
            if self.cut(t, 0, &[ends[2]]) || self.cut(t, 0, &[ends[0], ends[1]]) || self.cut(t, 0, &[ends[1], ends[0]]) || self.cut(t, 0, &[ends[0]; 3]) {
                return true;
            }
        }
        false
    }
}

pub(crate) fn orbit_join(input: &[f64], target: &[f64], width: usize, folded: bool, limit: usize) -> Vec<i32> {
    if target.len() != ROWS || !(2..=8).contains(&width) || limit == 0 || input.len() != ROWS * width {
        return Vec::new();
    }
    let mut join = Join {
        input,
        target,
        folded,
        nodes: vec![Node::default()],
        head: vec![0; SIZE],
        sieve: Sieve::new(),
        wanted: Vec::new(),
        rows: Vec::new(),
        siblings: Vec::new(),
        path: [Edge::default(); 4],
        answer: Vec::new(),
    };
    let ends = join.grow(width as i32);
    join.scales(1, ends[1]);
    if join.folded {
        if !join.search(ends, 28) {
            join.scales(ends[1], ends[2].min(360));
            join.circle(ends);
        }
    } else {
        // The retry changes only the scale table, not the cut operands. Record
        // both buckets even for sieve misses, then build just those chains in
        // the original order. Deduplication never crosses a bucket boundary.
        join.wanted.resize(SIZE / 64, 0);
        if !join.search(ends, 0) {
            join.scales(ends[1], ends[2].min(1400));
            join.search(ends, 0);
        }
    }
    if join.answer.is_empty() {
        join.projective(ends);
    }
    if join.answer.len() > limit {
        return Vec::new();
    }
    join.answer
}
