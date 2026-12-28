const QUARTER: f64 = std::f64::consts::FRAC_PI_2;
const HALF_TURN: f64 = 2. * QUARTER;
const TURN: f64 = 4. * QUARTER;
const BUCKETS: u32 = 1 << 19;
const BINS: u32 = 1 << 25;
const BUCKET_SCALE: f64 = BUCKETS as f64 / QUARTER;
const BIN_SCALE: f64 = BINS as f64 / QUARTER;
const SORTED: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Op {
    Sum = 0,
    Product = 1,
    Ratio = 2,
    Root = 3,
    Reciprocal = 4,
    Exp = 5,
    Log = 6,
    PlusExp = 7,
    MinusExp = 8,
    RootPlus = 9,
    InvPlus = 10,
    LogPlus = 11,
    ExpPlus = 12,
}

impl Op {
    pub(crate) fn from_code(code: f64) -> Option<Op> {
        const ALL: [Op; 13] = [
            Op::Sum,
            Op::Product,
            Op::Ratio,
            Op::Root,
            Op::Reciprocal,
            Op::Exp,
            Op::Log,
            Op::PlusExp,
            Op::MinusExp,
            Op::RootPlus,
            Op::InvPlus,
            Op::LogPlus,
            Op::ExpPlus,
        ];
        ALL.iter().copied().find(|op| *op as u8 as f64 == code)
    }
}

pub(crate) type JoinRow = [f64; 7];

type StripRow = [f64; 4];

#[inline(always)]
fn fold(h: f64) -> f64 {
    (-(h / QUARTER).round_ties_even()).mul_add(QUARTER, h)
}

#[inline(always)]
fn circular(t: f64) -> u32 {
    ((t * BUCKET_SCALE).floor() as i32 as u32) & (BUCKETS - 1)
}

#[inline(always)]
fn linear(t: f64) -> u32 {
    ((t.to_bits() >> 34) as u32) & (BUCKETS - 1)
}

#[inline(always)]
fn bin(t: f64) -> u32 {
    ((t * BIN_SCALE).floor() as i32 as u32) & (BINS - 1)
}

fn dictionary(p: i32, scaled: i32, mut add: impl FnMut(i32, i32, i32)) {
    add(0, 0, 100);
    for i in 1..=p {
        add(i, 0, 100);
        for j in 1..i {
            add(i, j, 100);
            add(i, -j, 100);
        }
    }
    for a in 1..=scaled {
        for k in 1..=500 {
            if k != 100 {
                add(a, 0, k);
            }
        }
    }
}

#[inline(always)]
fn joined(op: Op, x: f64, y: f64) -> f64 {
    match op {
        Op::Sum => x + y,
        Op::Product => x * y,
        Op::Ratio => x / y,
        Op::Root => (x + y).sqrt(),
        Op::Reciprocal => 1. / (x + y),
        Op::Exp => (x + y).exp(),
        Op::Log => (x + y).ln(),
        Op::PlusExp => x + y.exp(),
        Op::MinusExp => x - y.exp(),
        Op::RootPlus => x.sqrt() + y,
        Op::InvPlus => 1. / x + y,
        Op::LogPlus => x.ln() + y,
        Op::ExpPlus => x.exp() + y,
    }
}

struct Panel<'a> {
    bank: &'a [f64],
    angle: &'a [f64],
    first: Vec<f64>,
    zero: Vec<f64>,
    n: usize,
    cap: usize,
    tol: f64,
    out: Vec<JoinRow>,
}

impl Panel<'_> {
    #[inline(always)]
    fn full(&self) -> bool {
        self.out.len() >= self.cap
    }

    #[inline(always)]
    fn found(&self) -> bool {
        !self.out.is_empty()
    }

    #[inline(always)]
    fn head(&self, i: i32) -> f64 {
        match i {
            0 => 0.,
            i if i > 0 => self.first[i as usize - 1],
            i => -self.first[(-i) as usize - 1],
        }
    }

    #[inline(always)]
    fn row(&self, i: i32) -> (&[f64], f64) {
        match i {
            0 => (&self.zero, 1.),
            i if i > 0 => {
                let at = (i as usize - 1) * self.n;
                (&self.bank[at..at + self.n], 1.)
            }
            i => {
                let at = ((-i) as usize - 1) * self.n;
                (&self.bank[at..at + self.n], -1.)
            }
        }
    }

    #[inline(always)]
    fn get(&self, i: i32, r: usize) -> f64 {
        let (row, sign) = self.row(i);
        row[r] * sign
    }

    #[allow(clippy::too_many_arguments)]
    fn check(&mut self, op: Op, i: i32, j: i32, w: f64, a: i32, b: i32, c: f64) {
        let (ri, si) = self.row(i);
        let (rj, sj) = self.row(j);
        let (ra, sa) = self.row(a);
        let (rb, sb) = self.row(b);
        let tol = self.tol;
        for r in 1..self.n {
            let x = (ri[r] * si).mul_add(w, rj[r] * sj);
            let y = (ra[r] * sa).mul_add(c, rb[r] * sb);
            if !((fold(joined(op, x, y)).abs() - self.angle[r]).abs() < tol) {
                return;
            }
        }
        if !self.full() {
            self.out.push([f64::from(op as u8), f64::from(i), f64::from(j), w, f64::from(a), f64::from(b), c]);
        }
    }
}

#[derive(Clone, Copy)]
struct Pair {
    i: i16,
    j: i16,
    rate: i16,
    next: i32,
    value: f64,
}

struct Periodic {
    head: Vec<i32>,
    pairs: Vec<Pair>,
    occupied: Vec<u64>,
}

impl Periodic {
    fn new(panel: &Panel, p: i32) -> Periodic {
        let tol = panel.tol;
        let mut head = vec![-1i32; BUCKETS as usize];
        let mut occupied = if 2. * tol * f64::from(BINS) < QUARTER { vec![0u64; (BINS / 64) as usize] } else { Vec::new() };
        let mut pairs: Vec<Pair> = Vec::with_capacity((p * p + p * 500 + 1) as usize);
        dictionary(p, p, |i, j, rate| {
            let t = fold(panel.head(i).mul_add(f64::from(rate) * 0.01, panel.head(j)));
            if !occupied.is_empty() {
                for k in [bin(t - tol), bin(t + tol)] {
                    occupied[(k >> 6) as usize] |= 1u64 << (k & 63);
                }
            }
            let b = circular(t) as usize;
            pairs.push(Pair { i: i as i16, j: j as i16, rate: rate as i16, next: head[b], value: t });
            head[b] = pairs.len() as i32 - 1;
        });
        Periodic { head, pairs, occupied }
    }

    #[inline(always)]
    fn matches(&self, panel: &mut Panel, t: f64, a: i32, b: i32, c: f64, op: Op) {
        let t = fold(t);
        if !self.occupied.is_empty() {
            let k = bin(t);
            if self.occupied[(k >> 6) as usize] & (1u64 << (k & 63)) == 0 {
                return;
            }
        }
        let tol = panel.tol;
        let lo = circular(t - tol);
        let stop = (circular(t + tol) + 1) & (BUCKETS - 1);
        let mut k = lo;
        while k != stop {
            let mut u = self.head[k as usize];
            while u >= 0 {
                let p = self.pairs[u as usize];
                let d = (p.value - t).abs();
                if d < tol || d > QUARTER - tol {
                    panel.check(op, i32::from(p.i), i32::from(p.j), f64::from(p.rate) * 0.01, a, b, c);
                }
                u = p.next;
            }
            k = (k + 1) & (BUCKETS - 1);
        }
    }

    #[inline(always)]
    fn probe(&self, panel: &mut Panel, a: i32, b: i32, c: f64) {
        let s = panel.head(a).mul_add(c, panel.head(b));
        let first = panel.angle[0];
        self.matches(panel, first - s, a, b, c, Op::Sum);
        self.matches(panel, -first - s, a, b, c, Op::Sum);
    }

    fn exponential(&self, panel: &mut Panel, a: i32, c: f64) {
        let p = (panel.head(a) * c).exp();
        if p > 1e8 {
            return;
        }
        for t in [panel.angle[0], -panel.angle[0]] {
            self.matches(panel, t - p, a, 0, c, Op::PlusExp);
            self.matches(panel, t + p, a, 0, c, Op::MinusExp);
        }
    }
}

macro_rules! unswitched {
    ($op:ident, $body:expr) => {
        unswitched!($op, $body, Sum Product Ratio Root Reciprocal Exp Log PlusExp MinusExp RootPlus InvPlus LogPlus ExpPlus)
    };
    ($op:ident, $body:expr, $($name:ident)*) => {
        match $op {
            $(Op::$name => {
                let $op = Op::$name;
                $body
            })*
        }
    };
}

#[inline(always)]
fn sift(op: Op, xs: &[f64], sign: f64, y: f64, target: f64, tol: f64, mut keep: impl FnMut(usize)) {
    let mut flags = [0u8; 64];
    for (c, chunk) in xs.chunks(64).enumerate() {
        for (flag, &x) in flags.iter_mut().zip(chunk) {
            *flag = u8::from((fold(joined(op, x * sign, y)).abs() - target).abs() < tol);
        }
        for (k, _) in flags[..chunk.len()].iter().enumerate().filter(|(_, flag)| **flag != 0) {
            keep(64 * c + k);
        }
    }
}

struct Linear {
    head: Vec<i32>,
    extent: Vec<u32>,
    value: Vec<f64>,
    second: Vec<f64>,
    who: Vec<[i16; 3]>,
    rank: Vec<u32>,
    hits: Vec<(u32, u32)>,
}

impl Linear {
    fn new(panel: &Panel, p: i32, scaled: i32, mut head: Vec<i32>) -> Linear {
        const UNSEEN: u32 = u32::MAX;
        head.fill(-1);
        let size = (p * p + scaled * 500 + 1) as usize;
        let mut values: Vec<f64> = Vec::with_capacity(size);
        let mut seconds: Vec<f64> = Vec::with_capacity(size);
        let mut ids: Vec<[i16; 3]> = Vec::with_capacity(size);
        let mut next: Vec<i32> = Vec::with_capacity(size);
        dictionary(p, scaled, |i, j, rate| {
            let w = f64::from(rate) * 0.01;
            let t = panel.head(i).mul_add(w, panel.head(j));
            let b = linear(1. + t.abs()) as usize;
            next.push(head[b]);
            head[b] = values.len() as i32;
            values.push(t);
            seconds.push(if panel.n > 1 { panel.get(i, 1).mul_add(w, panel.get(j, 1)) } else { 0. });
            ids.push([i as i16, j as i16, rate as i16]);
        });
        let total = values.len();
        let mut place: Vec<u32> = Vec::with_capacity(total);
        let mut chain = vec![UNSEEN; total];
        let mut extent = vec![0u32; total];
        for u in (0..total).rev() {
            if chain[u] != UNSEEN {
                continue;
            }
            let from = place.len();
            let mut v = u as i32;
            while v >= 0 {
                chain[v as usize] = (place.len() - from) as u32;
                place.push(v as u32);
                v = next[v as usize];
            }
            extent[from] = (place.len() - from) as u32;
            head[linear(1. + values[u].abs()) as usize] = from as i32;
            if place.len() - from > SORTED {
                place[from..].sort_by(|&x, &y| {
                    let (a, b) = (values[x as usize], values[y as usize]);
                    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())).then(chain[x as usize].cmp(&chain[y as usize]))
                });
            }
        }
        Linear {
            head,
            extent,
            value: place.iter().map(|&u| values[u as usize]).collect(),
            second: place.iter().map(|&u| seconds[u as usize]).collect(),
            who: place.iter().map(|&u| ids[u as usize]).collect(),
            rank: place.iter().map(|&u| chain[u as usize]).collect(),
            hits: Vec::new(),
        }
    }

    fn real(&mut self, panel: &mut Panel, op: Op, t: f64, beside: f64, a: i32, b: i32) {
        if !t.is_finite() {
            return;
        }
        let x = 1. + t.abs();
        let width = panel.tol * 4.;
        let eps = (if 1e-6 < width { 1e-6 } else { width }) * x;
        let lo = linear(x - eps);
        let stop = (linear(x + eps) + 1) & (BUCKETS - 1);
        let mut k = lo;
        while k != stop {
            let at = self.head[k as usize];
            if at >= 0 {
                let from = at as usize;
                let to = from + self.extent[from] as usize;
                if to - from > SORTED {
                    self.search(panel, op, t, eps, beside, a, b, from, to);
                } else {
                    for at in from..to {
                        self.entry(panel, op, t, eps, a, b, at);
                    }
                }
            }
            k = (k + 1) & (BUCKETS - 1);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn entry(&self, panel: &mut Panel, op: Op, t: f64, eps: f64, a: i32, b: i32, at: usize) {
        let v = self.value[at];
        let near = (v - t).abs() < eps;
        let mirrored = (v + t).abs() < eps;
        if near || mirrored {
            let [i, j, rate] = self.who[at];
            let w = f64::from(rate) * 0.01;
            if near {
                panel.check(op, i32::from(i), i32::from(j), w, a, b, 1.);
            }
            if mirrored {
                panel.check(op, -i32::from(i), -i32::from(j), w, a, b, 1.);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search(&mut self, panel: &mut Panel, op: Op, t: f64, eps: f64, beside: f64, a: i32, b: i32, from: usize, to: usize) {
        let values = &self.value[from..to];
        let run = |shift: f64| {
            let begin = values.partition_point(|v| v + shift <= -eps);
            let end = begin + values[begin..].partition_point(|v| v + shift < eps);
            from + begin..from + end
        };
        let (near, mirrored) = (run(-t), run(t));
        if near.is_empty() && mirrored.is_empty() {
            return;
        }
        let mut hits = std::mem::take(&mut self.hits);
        hits.clear();
        for (run, sign, side) in [(near, 1., 0), (mirrored, -1., 1)] {
            let mut keep = |at: usize| hits.push((self.rank[at] << 1 | side, at as u32));
            if panel.n > 1 {
                let (xs, target, tol) = (&self.second[run.clone()], panel.angle[1], panel.tol);
                unswitched!(op, sift(op, xs, sign, beside, target, tol, |k| keep(run.start + k)));
            } else {
                run.for_each(keep);
            }
        }
        hits.sort_unstable();
        for &(key, at) in &hits {
            let [i, j, rate] = self.who[at as usize];
            let (i, j, w) = (i32::from(i), i32::from(j), f64::from(rate) * 0.01);
            if key & 1 == 0 {
                panel.check(op, i, j, w, a, b, 1.);
            } else {
                panel.check(op, -i, -j, w, a, b, 1.);
            }
        }
        self.hits = hits;
    }

    fn branches(&mut self, panel: &mut Panel, a: i32, b: i32, turns: i32) {
        let y = panel.head(a) + panel.head(b);
        let beside = if panel.n > 1 { panel.get(a, 1).mul_add(1., panel.get(b, 1)) } else { 0. };
        let first = panel.angle[0];
        for k in -turns..=turns {
            let h = f64::from(k).mul_add(QUARTER, first).abs();
            if y != 0. {
                self.real(panel, Op::Ratio, h * y, beside, a, b);
                self.real(panel, Op::Product, h / y, beside, a, b);
            }
            if b == 0 {
                self.real(panel, Op::Root, h.mul_add(h, -y), beside, a, b);
                self.real(panel, Op::Reciprocal, 1. / h - y, beside, a, b);
                self.real(panel, Op::Reciprocal, -1. / h - y, beside, a, b);
                self.real(panel, Op::Exp, h.ln() - y, beside, a, b);
                if h < 20. {
                    self.real(panel, Op::Log, h.exp() - y, beside, a, b);
                    self.real(panel, Op::Log, (-h).exp() - y, beside, a, b);
                }
                if a != 0 {
                    for t in [h - y, -h - y] {
                        if t > 0. {
                            self.real(panel, Op::RootPlus, t * t, beside, a, b);
                            self.real(panel, Op::ExpPlus, t.ln(), beside, a, b);
                        }
                        self.real(panel, Op::InvPlus, 1. / t, beside, a, b);
                        if t.abs() < 20. {
                            self.real(panel, Op::LogPlus, t.exp(), beside, a, b);
                        }
                    }
                }
            }
        }
    }
}

fn calibrate(panel: &mut Panel, p: i32) {
    let n = panel.n;
    let mut b = 1;
    while b <= p && !panel.full() {
        let mut l = 0;
        for r in 1..n {
            if panel.get(b, r).abs() < panel.get(b, l).abs() {
                l = r;
            }
        }
        let anchor = panel.get(b, l);
        if anchor != 0. {
            let inv = 1. / anchor;
            let weight = panel.head(b);
            for a in 0..=p {
                if a == b {
                    continue;
                }
                let q = fold(panel.get(a, l));
                let base = panel.head(a);
                for k in -10..=10 {
                    let v = f64::from(k).mul_add(QUARTER, -q);
                    for s in [v - panel.angle[l], v + panel.angle[l]] {
                        let c = s * inv;
                        if (fold(c.mul_add(weight, base)).abs() - panel.angle[0]).abs() < panel.tol {
                            panel.check(Op::Sum, a, 0, 1., b, 0, c);
                        }
                    }
                }
            }
        }
        b += 1;
    }
}

fn two_weights(panel: &mut Panel, q: i32) {
    let n = panel.n;
    let mut i = 1;
    while i <= q && !panel.found() {
        for j in 1..i {
            let (mut l, mut m) = (0, 0);
            let mut best = 0.;
            {
                let (ri, _) = panel.row(i);
                let (rj, _) = panel.row(j);
                for u in 1..n {
                    let (a, b) = (ri[u], rj[u]);
                    let left = b.mul_add(b, a.mul_add(a, 1.));
                    for v in 0..u {
                        let (c, d) = (ri[v], rj[v]);
                        let score = a.mul_add(d, -(b * c)).abs() / (left * d.mul_add(d, c.mul_add(c, 1.)));
                        if score > best {
                            best = score;
                            l = u;
                            m = v;
                        }
                    }
                }
            }
            let (a, b, c, d) = (panel.get(i, l), panel.get(j, l), panel.get(i, m), panel.get(j, m));
            let det = a.mul_add(d, -(b * c));
            if det.abs() <= 1e-8 * ((a * d).abs() + (b * c).abs()) {
                continue;
            }
            let mut r = 0;
            while r == l || r == m {
                r += 1;
            }
            let (gi, gj, target, tol) = (panel.get(i, r), panel.get(j, r), panel.angle[r], panel.tol);
            let (first, second) = (panel.angle[l], panel.angle[m]);
            for k in -12i32..=12 {
                let x = f64::from(k).mul_add(QUARTER, first);
                for t in -12i32..=12 {
                    let y = f64::from(t).mul_add(QUARTER, second);
                    let near = k.abs() <= 4 && t.abs() <= 4;
                    let trials = [
                        (Op::Sum, x, y, true),
                        (Op::Sum, x, -y, true),
                        (Op::Root, x * x, y * y, true),
                        (Op::Reciprocal, 1. / x, 1. / y, near),
                        (Op::Reciprocal, 1. / x, -1. / y, near),
                    ];
                    for (op, x, y, live) in trials {
                        if !live {
                            continue;
                        }
                        let w = x.mul_add(d, -(b * y)) / det;
                        let v = a.mul_add(y, -(x * c)) / det;
                        let mut z = w.mul_add(gi, v * gj);
                        if op == Op::Root {
                            z = z.sqrt();
                        }
                        if op == Op::Reciprocal {
                            z = 1. / z;
                        }
                        if (fold(z).abs() - target).abs() < tol {
                            panel.check(op, i, 0, w, j, 0, v);
                        }
                    }
                }
            }
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn phase_join(bank: &[f64], angle: &[f64], n: usize, width: usize, p: usize, q: usize, tol: f64, cap: usize) -> Vec<JoinRow> {
    assert!(n > 0 && bank.len() >= width * n && angle.len() >= n, "bank or angle shorter than the stated panel");
    assert!(p <= width && q <= width && p < 1 << 15 && q < 1 << 15, "dictionary larger than the bank");
    let bank = &bank[..width * n];
    let (width, p, q) = (width as i32, p as i32, q as i32);
    let first = bank.chunks_exact(n).map(|row| row[0]).collect();
    let mut panel = Panel { bank, angle, first, zero: vec![0.; n], n, cap, tol, out: Vec::new() };
    let panel = &mut panel;
    let head = {
        let index = Periodic::new(panel, p);
        index.probe(panel, 0, 0, 1.);
        let mut a = 1;
        while a <= width && !panel.full() {
            index.probe(panel, a, 0, 1.);
            index.probe(panel, -a, 0, 1.);
            a += 1;
        }
        let mut a = 1;
        while a <= width && !panel.found() {
            for k in 1..=500 {
                if k != 100 {
                    let c = f64::from(k) * 0.01;
                    index.probe(panel, a, 0, c);
                    index.probe(panel, -a, 0, c);
                }
            }
            a += 1;
        }
        let mut a = 1;
        while a <= q && !panel.found() {
            for k in 1..=500 {
                let c = f64::from(k) * 0.01;
                index.exponential(panel, a, c);
                index.exponential(panel, a, -c);
            }
            a += 1;
        }
        let mut a = 1;
        while a <= p && !panel.found() {
            for b in 1..a {
                index.probe(panel, a, b, 1.);
                index.probe(panel, -a, b, 1.);
                index.probe(panel, a, -b, 1.);
                index.probe(panel, -a, -b, 1.);
            }
            a += 1;
        }
        let mut a = 1;
        while a <= q && !panel.found() {
            for b in 1..=q.min(15) {
                for k in 1..=500 {
                    let c = f64::from(k) * 0.01;
                    index.probe(panel, a, b, c);
                    index.probe(panel, -a, b, c);
                    index.probe(panel, a, -b, c);
                    index.probe(panel, -a, -b, c);
                }
            }
            a += 1;
        }
        index.head
    };
    if !panel.found() {
        let mut index = Linear::new(panel, p, q, head);
        index.branches(panel, 0, 0, 80);
        let mut a = 1;
        while a <= p && !panel.found() {
            index.branches(panel, a, 0, 40);
            index.branches(panel, -a, 0, 40);
            a += 1;
        }
        let mut a = 1;
        while a <= q && !panel.found() {
            for b in 1..a {
                index.branches(panel, a, b, 22);
                index.branches(panel, a, -b, 22);
            }
            a += 1;
        }
    }
    if !panel.found() {
        calibrate(panel, p.min(384));
    }
    if !panel.found() {
        two_weights(panel, q);
    }
    std::mem::take(&mut panel.out)
}

#[inline(always)]
fn admits(h: f64, lo: f64, hi: f64) -> bool {
    let x = (-TURN).mul_add((h / TURN).round_ties_even(), h);
    let y = ((x + QUARTER).abs() - HALF_TURN).abs();
    let inside = |t: f64| (lo <= t) & (t <= hi);
    inside(x.abs()) | inside(HALF_TURN - x.abs()) | inside(y) | inside(HALF_TURN - y)
}

pub(crate) fn phase_strip(bank: &[f64], lo: &[f64], hi: &[f64], n: usize, p: usize, q: usize, cap: usize) -> Vec<StripRow> {
    assert!(n > 0 && bank.len() >= p.max(q) * n && lo.len() >= n && hi.len() >= n, "bank or bounds shorter than the stated panel");
    let (lo, hi) = (&lo[..n], &hi[..n]);
    let first: Vec<f64> = bank.chunks_exact(n).take(p.max(q)).map(|row| row[0]).collect();
    let mut out: Vec<StripRow> = Vec::new();
    let test = |out: &mut Vec<StripRow>, i: usize, j: usize, c: f64| {
        let mut mask = 15u32;
        let a = &bank[n * i..n * i + n];
        let b = &bank[n * j..n * j + n];
        for r in 0..n {
            let h = c.mul_add(a[r], b[r]);
            let x = (-TURN).mul_add((h / TURN).round_ties_even(), h);
            let y = ((x + QUARTER).abs() - HALF_TURN).abs();
            let inside = |t: f64| u32::from(lo[r] <= t && t <= hi[r]);
            mask &= inside(x.abs()) | (inside(HALF_TURN - x.abs()) << 1) | (inside(y) << 2) | (inside(HALF_TURN - y) << 3);
            if mask == 0 {
                return;
            }
        }
        for k in 0..4 {
            if out.len() < cap && mask & (1 << k) != 0 {
                out.push([f64::from(k), i as f64, j as f64, c]);
            }
        }
    };
    let (below, above) = (lo[0], hi[0]);
    let mut plus = vec![false; p.max(500)];
    let mut minus = vec![false; p.max(500)];
    let mut i = 1;
    while i < p && out.len() < cap {
        let a = first[i];
        for ((&b, plus), minus) in first[..i].iter().zip(&mut plus).zip(&mut minus) {
            *plus = admits(a + b, below, above);
            *minus = admits(b - a, below, above);
        }
        for j in 0..i {
            if plus[j] {
                test(&mut out, i, j, 1.);
            }
            if j != 0 && minus[j] {
                test(&mut out, i, j, -1.);
            }
        }
        i += 1;
    }
    if out.is_empty() {
        let weights: Vec<f64> = (1..=500).map(|k| f64::from(k) * 0.01).collect();
        let mut i = 1;
        while i < q && out.len() < cap {
            let a = first[i];
            for (j, &b) in first[..q].iter().enumerate() {
                for ((&c, plus), minus) in weights.iter().zip(&mut plus).zip(&mut minus) {
                    *plus = admits(c.mul_add(a, b), below, above);
                    *minus = admits((-c).mul_add(a, b), below, above);
                }
                for (k, &c) in weights.iter().enumerate() {
                    if plus[k] {
                        test(&mut out, i, j, c);
                    }
                    if j != 0 && minus[k] {
                        test(&mut out, i, j, -c);
                    }
                }
            }
            i += 1;
        }
    }
    out
}
