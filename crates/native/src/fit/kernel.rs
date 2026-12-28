use eqfind_evolve::libcxx::{Mt19937_64, minmax_element_by, partial_sort_scalar_by};

use crate::libm::{acosh, asinh, atanh, sin_cos};

pub(crate) const NODES: usize = 256;
pub(crate) const PARAMS: usize = 24;
const SAMPLE: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum Op {
    Var,
    Param,
    Literal,
    Pi,
    E,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Root,
    Neg,
    Inv,
    Abs,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Log,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Instr {
    pub op: Op,
    pub a: u32,
    pub b: u32,
    pub value: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    pub loss: f64,
    pub params: [f64; PARAMS],
}

#[derive(Clone, Copy)]
struct Node {
    op: Op,
    a: usize,
    b: usize,
    slots: u32,
    linear: u32,
    varying: bool,
    column: Option<usize>,
}

#[inline]
fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[inline]
fn dot(a: &[f64], b: &[f64], group: usize) -> f64 {
    let m = a.len().min(b.len());
    let (a, b) = (&a[..m], &b[..m]);
    let blocks = m / 4;
    let rounded = blocks.checked_div(group).map_or(0, |whole| whole * group);
    let (a4, b4) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    let mut s = [0f64; 4];
    for (x, y) in a4[..rounded].iter().zip(&b4[..rounded]) {
        for l in 0..4 {
            s[l] += x[l] * y[l];
        }
    }
    for (x, y) in a4[rounded..].iter().zip(&b4[rounded..]) {
        for l in 0..4 {
            s[l] = x[l].mul_add(y[l], s[l]);
        }
    }
    for (&x, &y) in a[4 * blocks..].iter().zip(&b[4 * blocks..]) {
        s[0] = x.mul_add(y, s[0]);
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

#[inline]
fn root(x: f64, n: f64) -> f64 {
    if !n.is_finite() || n == 0. || n != n.trunc() {
        return f64::NAN;
    }
    if x >= 0. {
        return x.powf(1. / n);
    }
    if n % 2. != 0. { -(-x).powf(1. / n) } else { f64::NAN }
}

#[inline]
fn values_of<'a>(code: &[Node], x: &'a [f64], values: &'a [f64], n: usize, j: usize, m: usize) -> &'a [f64] {
    match code[j].column {
        Some(column) => &x[column * n..column * n + m],
        None => &values[j * n..j * n + m],
    }
}

fn forward(code: &[Node], x: &[f64], values: &mut [f64], n: usize, j: usize, m: usize) {
    let t = code[j];
    let (below, own) = values.split_at_mut(j * n);
    let z = &mut own[..m];
    let a = values_of(code, x, below, n, t.a, m);
    let b = values_of(code, x, below, n, t.b, m);
    macro_rules! unary {
        (|$v:ident| $e:expr) => {
            for (z, &$v) in z.iter_mut().zip(a) {
                *z = $e;
            }
        };
    }
    macro_rules! binary {
        (|$u:ident, $v:ident| $e:expr) => {
            for ((z, &$u), &$v) in z.iter_mut().zip(a).zip(b) {
                *z = $e;
            }
        };
    }
    match t.op {
        Op::Add => binary!(|u, v| u + v),
        Op::Sub => binary!(|u, v| u - v),
        Op::Mul => binary!(|u, v| u * v),
        Op::Div => binary!(|u, v| u / v),
        Op::Pow => {
            let fixed = if code[t.b].varying { f64::NAN } else { b[0] };
            if fixed == 2. {
                unary!(|u| u * u)
            } else if fixed == 3. {
                unary!(|u| u * u * u)
            } else if fixed == 4. {
                unary!(|u| (u * u) * (u * u))
            } else if fixed == 0.5 {
                unary!(|u| u.sqrt())
            } else {
                binary!(|u, v| u.powf(v))
            }
        }
        Op::Root => {
            let fixed = if code[t.b].varying { f64::NAN } else { b[0] };
            if fixed == 2. {
                unary!(|u| u.sqrt())
            } else if fixed == 3. {
                unary!(|u| u.cbrt())
            } else {
                binary!(|u, v| root(u, v))
            }
        }
        Op::Neg => unary!(|u| -u),
        Op::Inv => unary!(|u| 1. / u),
        Op::Abs => unary!(|u| u.abs()),
        Op::Sin => unary!(|u| u.sin()),
        Op::Cos => unary!(|u| u.cos()),
        Op::Tan => unary!(|u| u.tan()),
        Op::Asin => unary!(|u| u.asin()),
        Op::Acos => unary!(|u| u.acos()),
        Op::Atan => unary!(|u| u.atan()),
        Op::Sinh => unary!(|u| u.sinh()),
        Op::Cosh => unary!(|u| u.cosh()),
        Op::Tanh => unary!(|u| u.tanh()),
        Op::Asinh => unary!(|u| asinh(u)),
        Op::Acosh => unary!(|u| acosh(u)),
        Op::Atanh => unary!(|u| atanh(u)),
        Op::Exp => unary!(|u| u.exp()),
        Op::Log => unary!(|u| u.ln()),
        Op::Var | Op::Param | Op::Literal | Op::Pi | Op::E => {}
    }
}

pub(crate) struct Fitter<'a> {
    x: &'a [f64],
    y: &'a [f64],
    n: usize,
    variance: f64,
    values: Vec<f64>,
    deriv: Vec<f64>,
    residual: Vec<f64>,
    code: Vec<Node>,
    active: Vec<usize>,
    slot: [usize; PARAMS],
    p: usize,
    pole: Option<usize>,
    degrees: u32,
    guarded: bool,
    oscillatory: bool,
    rng: Mt19937_64,
    work: Work,
}

#[derive(Default)]
struct Work {
    normal: Vec<[f64; PARAMS + 1]>,
    h: Vec<[f64; PARAMS + 1]>,
}

impl<'a> Fitter<'a> {
    pub(crate) fn new(x: &'a [f64], y: &'a [f64], width: usize, seed: u64) -> Self {
        let n = y.len();
        let mean = y.iter().fold(0., |sum, &v| sum + v) / n as f64;
        let head = n - n % 4;
        let mut variance = 0.;
        for &v in &y[..head] {
            variance += (v - mean) * (v - mean);
        }
        for &v in &y[head..] {
            variance = (v - mean).mul_add(v - mean, variance);
        }
        if variance == 0. {
            variance = if y[0] != 0. { n as f64 * y[0] * y[0] } else { n as f64 };
        }
        Self {
            x,
            y,
            n,
            variance,
            values: vec![0.; width * n],
            deriv: vec![0.; width * n],
            residual: vec![0.; n],
            code: Vec::with_capacity(width),
            active: Vec::with_capacity(width),
            slot: [0; PARAMS],
            p: 0,
            pole: None,
            degrees: 0,
            guarded: false,
            oscillatory: false,
            rng: Mt19937_64::new(seed),
            work: Work { normal: vec![[0.; PARAMS + 1]; PARAMS], h: vec![[0.; PARAMS + 1]; PARAMS] },
        }
    }

    #[inline]
    fn v(&self, j: usize, m: usize) -> &[f64] {
        values_of(&self.code, self.x, &self.values, self.n, j, m)
    }

    #[inline]
    fn top(&self) -> Node {
        self.code[self.code.len() - 1]
    }

    fn prepare(&mut self, program: &[Instr]) -> bool {
        let n = self.n;
        self.code.clear();
        self.active.clear();
        self.p = 0;
        self.degrees = 0;
        self.pole = None;
        self.guarded = false;
        self.oscillatory = false;
        for (j, row) in program.iter().enumerate() {
            let mut t = Node { op: row.op, a: row.a as usize, b: row.b as usize, slots: 0, linear: 0, varying: false, column: None };
            match t.op {
                Op::Var => {
                    t.column = Some(row.value as usize);
                    t.varying = true;
                    self.code.push(t);
                }
                Op::Param => {
                    self.slot[self.p] = j;
                    t.slots = 1 << self.p;
                    t.linear = t.slots;
                    self.p += 1;
                    self.code.push(t);
                }
                Op::Literal | Op::Pi | Op::E => {
                    self.values[j * n..(j + 1) * n].fill(row.value);
                    self.code.push(t);
                }
                _ => {
                    let a = self.code[t.a];
                    let b = if t.op < Op::Neg { self.code[t.b] } else { a };
                    t.slots = a.slots | b.slots;
                    t.varying = a.varying || b.varying;
                    if t.slots == 0 {
                        self.code.push(t);
                        forward(&self.code, self.x, &mut self.values, n, j, n);
                        if self.values[j * n..(j + 1) * n].iter().any(|v| !v.is_finite()) {
                            return false;
                        }
                        continue;
                    }
                    match t.op {
                        Op::Add | Op::Sub | Op::Neg => t.linear = a.linear | b.linear,
                        Op::Mul => t.linear = if a.linear.count_ones() >= b.linear.count_ones() { a.linear } else { b.linear },
                        Op::Div => t.linear = a.linear,
                        _ => {}
                    }
                    if matches!(t.op, Op::Div | Op::Inv) && b.varying && b.slots != 0 {
                        self.pole = Some(if t.op == Op::Div { t.b } else { t.a });
                    }
                    if matches!(t.op, Op::Pow | Op::Root) {
                        self.degrees |= b.slots;
                    }
                    self.code.push(t);
                    if a.slots != 0
                        && (matches!(t.op, Op::Log | Op::Acosh | Op::Asin | Op::Acos | Op::Atanh)
                            || (t.op == Op::Root && (b.slots != 0 || self.v(t.b, 1)[0] % 2. == 0.)))
                    {
                        self.guarded = true;
                    }
                    if matches!(t.op, Op::Sin | Op::Cos) && a.linear != 0 && a.varying {
                        self.oscillatory = true;
                    }
                    self.active.push(j);
                }
            }
        }
        true
    }

    fn reverse(&mut self, m: usize, denom: Option<usize>) {
        let n = self.n;
        let size = self.code.len();
        let root_row = (size - 1) * n;
        match denom {
            None => self.deriv[root_row..root_row + m].fill(1.),
            Some(pole) => {
                let source = values_of(&self.code, self.x, &self.values, n, pole, m);
                self.deriv[root_row..root_row + m].copy_from_slice(source);
            }
        }
        for k in (0..self.active.len()).rev() {
            let j = self.active[k];
            let t = self.code[j];
            let a = values_of(&self.code, self.x, &self.values, n, t.a, m);
            let b = values_of(&self.code, self.x, &self.values, n, t.b, m);
            let z = values_of(&self.code, self.x, &self.values, n, j, m);
            let (below, own) = self.deriv.split_at_mut(j * n);
            let w = &own[..m];
            let left = self.code[t.a].slots != 0;
            let right = t.op < Op::Neg && self.code[t.b].slots != 0;
            let (da, db): (&mut [f64], &mut [f64]) = if t.a < t.b {
                let (low, high) = below.split_at_mut(t.b * n);
                (&mut low[t.a * n..t.a * n + m], &mut high[..m])
            } else if t.b < t.a {
                let (low, high) = below.split_at_mut(t.a * n);
                (&mut high[..m], &mut low[t.b * n..t.b * n + m])
            } else {
                (&mut below[t.a * n..t.a * n + m], &mut [])
            };
            let (a, b, z, w) = (&a[..m], &b[..m], &z[..m], &w[..m]);
            macro_rules! left {
                (|$i:ident| $e:expr) => {
                    if left {
                        let da = &mut da[..m];
                        for $i in 0..m {
                            da[$i] = $e;
                        }
                    }
                };
            }
            macro_rules! right {
                (|$i:ident| $e:expr) => {
                    if right {
                        let db = &mut db[..m];
                        for $i in 0..m {
                            db[$i] = $e;
                        }
                    }
                };
            }
            match t.op {
                Op::Add => {
                    left!(|i| w[i]);
                    right!(|i| w[i]);
                }
                Op::Sub => {
                    left!(|i| w[i]);
                    right!(|i| -w[i]);
                }
                Op::Mul => {
                    left!(|i| w[i] * b[i]);
                    right!(|i| w[i] * a[i]);
                }
                Op::Div => {
                    left!(|i| w[i] / b[i]);
                    right!(|i| -w[i] * z[i] / b[i]);
                }
                Op::Pow => {
                    left!(|i| if a[i] != 0. {
                        w[i] * z[i] * b[i] / a[i]
                    } else if b[i] == 1. {
                        w[i]
                    } else {
                        0.
                    });
                    if right {
                        let lowest = a[1..].iter().fold(a[0], |lowest, &v| if v < lowest { v } else { lowest });
                        if lowest < 0. {
                            db[..m].fill(0.);
                        } else {
                            right!(|i| if a[i] != 0. { w[i] * z[i] * a[i].ln() } else { 0. });
                        }
                    }
                }
                Op::Root => {
                    left!(|i| if a[i] != 0. { w[i] * z[i] / (a[i] * b[i]) } else { 0. });
                    right!(|_i| 0.);
                }
                Op::Neg => left!(|i| -w[i]),
                Op::Inv => left!(|i| -w[i] * z[i] * z[i]),
                Op::Abs => {
                    left!(|i| w[i] * f64::from(i32::from(a[i] > 0.) - i32::from(a[i] < 0.)))
                }
                Op::Sin => left!(|i| w[i] * a[i].cos()),
                Op::Cos => left!(|i| -w[i] * a[i].sin()),
                Op::Tan => left!(|i| w[i] * z[i].mul_add(z[i], 1.)),
                Op::Asin => left!(|i| w[i] / (-a[i]).mul_add(a[i], 1.).sqrt()),
                Op::Acos => left!(|i| -w[i] / (-a[i]).mul_add(a[i], 1.).sqrt()),
                Op::Atan => left!(|i| w[i] / a[i].mul_add(a[i], 1.)),
                Op::Sinh => left!(|i| w[i] * a[i].cosh()),
                Op::Cosh => left!(|i| w[i] * a[i].sinh()),
                Op::Tanh => left!(|i| w[i] * (-z[i]).mul_add(z[i], 1.)),
                Op::Asinh => left!(|i| w[i] / a[i].mul_add(a[i], 1.).sqrt()),
                Op::Acosh => left!(|i| w[i] / a[i].mul_add(a[i], -1.).sqrt()),
                Op::Atanh => left!(|i| w[i] / (-a[i]).mul_add(a[i], 1.)),
                Op::Exp => left!(|i| w[i] * z[i]),
                Op::Log => left!(|i| w[i] / a[i]),
                Op::Var | Op::Param | Op::Literal | Op::Pi | Op::E => {}
            }
            if let Some(pole) = denom
                && (t.a == pole || t.b == pole)
            {
                let top = values_of(&self.code, self.x, &self.values, n, size - 1, m);
                for ((d, &f), &y) in below[pole * n..pole * n + m].iter_mut().zip(top).zip(self.y) {
                    *d += f - y;
                }
            }
        }
    }

    fn seed_domain(&mut self, c: &mut [f64; PARAMS]) {
        let n = self.n;
        for k in 0..self.p {
            let at = self.slot[k] * n;
            self.values[at..at + n].fill(c[k]);
        }
        for k in 0..self.active.len() {
            let j = self.active[k];
            let t = self.code[j];
            let a = self.code[t.a];
            let bounded = matches!(t.op, Op::Asin | Op::Acos | Op::Atanh);
            let positive = matches!(t.op, Op::Log | Op::Acosh) || (t.op == Op::Root && !self.code[t.b].varying && self.v(t.b, 1)[0] % 2. == 0.);
            if a.slots != 0 && (bounded || positive) && a.op >= Op::Add && a.op <= Op::Div {
                let leaf = if self.code[a.a].op == Op::Param { a.a } else { a.b };
                if self.code[leaf].op == Op::Param {
                    let r = self.code[leaf].slots.trailing_zeros() as usize;
                    let argument = self.v(t.a, n);
                    let (first, last) = minmax_element_by(argument, |u, v| u < v).unwrap_or((0, 0));
                    let (lo, hi) = (argument[first], argument[last]);
                    let floor = if t.op == Op::Acosh { 1. } else { 0. };
                    let peak = std_max(lo.abs(), hi.abs());
                    let mut next = c[r];
                    if bounded && peak >= 1. {
                        if a.op == Op::Mul {
                            next *= 0.8 / peak;
                        }
                        if a.op == Op::Div && leaf == a.b {
                            next *= peak / 0.8;
                        }
                    } else if positive && lo <= floor && matches!(a.op, Op::Add | Op::Sub) {
                        let shift = floor - lo + std_max(0.1, 0.05 * (hi - lo));
                        next += if a.op == Op::Sub && leaf == a.b { -shift } else { shift };
                    }
                    if next.is_finite() && next != c[r] {
                        c[r] = next;
                        self.values[leaf * n..(leaf + 1) * n].fill(next);
                        forward(&self.code, self.x, &mut self.values, n, t.a, n);
                    }
                }
            }
            forward(&self.code, self.x, &mut self.values, n, j, n);
        }
    }

    fn evaluate(&mut self, c: &[f64; PARAMS], m: usize, denom: Option<usize>) -> f64 {
        let n = self.n;
        for k in 0..self.p {
            let at = self.slot[k] * n;
            self.values[at..at + m].fill(c[k]);
        }
        for k in 0..self.active.len() {
            forward(&self.code, self.x, &mut self.values, n, self.active[k], m);
        }
        let z = values_of(&self.code, self.x, &self.values, n, self.code.len() - 1, m);
        let r = &mut self.residual[..m];
        for ((r, &y), &z) in r.iter_mut().zip(self.y).zip(z) {
            *r = y - z;
        }
        if let Some(pole) = denom {
            let weight = values_of(&self.code, self.x, &self.values, n, pole, m);
            for (r, &w) in r.iter_mut().zip(weight) {
                *r *= w;
            }
        }
        dot(r, r, 2)
    }

    fn solve(&mut self, c: &mut [f64; PARAMS], m: usize, steps: usize, denom: Option<usize>) {
        let mut work = std::mem::take(&mut self.work);
        self.descend(&mut work, c, m, steps, denom);
        self.work = work;
    }

    fn descend(&mut self, work: &mut Work, c: &mut [f64; PARAMS], m: usize, steps: usize, denom: Option<usize>) {
        let n = self.n;
        let p = self.p;
        let Work { normal, h } = work;
        let mut scale = [0f64; PARAMS];
        let mut step = [0f64; PARAMS];
        let mut trial = [0f64; PARAMS];
        let top = self.top();
        let linear = top.linear == top.slots;
        let mut warm = top.linear != 0 && !linear;
        let mut loss = self.evaluate(c, m, denom);
        let mut damping = if linear { 1e-11 } else { 1e-3 };
        let mut rebuild = true;
        let mut it = 0;
        while it < steps && loss.is_finite() && loss > 0. {
            if rebuild {
                self.reverse(m, denom);
                for k in 0..p {
                    let g = &self.deriv[self.slot[k] * n..self.slot[k] * n + m];
                    let ss = dot(g, g, 0);
                    if !ss.is_finite() {
                        return;
                    }
                    scale[k] = if ss > 0. && (!warm || top.linear & (1 << k) != 0) { 1. / ss.sqrt() } else { 0. };
                    for l in 0..k {
                        let other = &self.deriv[self.slot[l] * n..self.slot[l] * n + m];
                        let cross = dot(g, other, 4) * scale[k] * scale[l];
                        normal[k][l] = cross;
                        normal[l][k] = cross;
                    }
                    normal[k][k] = 1.;
                    normal[k][p] = dot(g, &self.residual[..m], 4) * scale[k];
                }
            }
            for k in 0..p {
                h[k][..=p].copy_from_slice(&normal[k][..=p]);
                h[k][k] += if warm { 1e-9 } else { damping };
                for l in 0..k {
                    let factor = h[k][l] / h[l][l];
                    let (above, row) = h.split_at_mut(k);
                    for (target, &pivot) in row[0][l + 1..=p].iter_mut().zip(&above[l][l + 1..=p]) {
                        *target = (-factor).mul_add(pivot, *target);
                    }
                }
            }
            let mut moved = false;
            for k in (0..p).rev() {
                let mut s = h[k][p];
                let terms = p - 1 - k;
                let rounded = k + 1 + (terms - terms % 8);
                for l in k + 1..rounded {
                    s -= h[k][l] * step[l];
                }
                for l in rounded..p {
                    s = (-h[k][l]).mul_add(step[l], s);
                }
                step[k] = s / h[k][k];
                trial[k] = step[k].mul_add(scale[k], c[k]);
                if !trial[k].is_finite() {
                    return;
                }
                moved |= trial[k] != c[k];
            }
            if !moved && !warm {
                return;
            }
            let next = self.evaluate(&trial, m, denom);
            rebuild = next < loss;
            if rebuild {
                c[..p].copy_from_slice(&trial[..p]);
                if !warm && next > loss * (1. - 1e-11) {
                    return;
                }
                loss = next;
                if !warm {
                    damping = std_max(1e-13, damping * 0.25);
                }
            } else if warm {
                self.evaluate(c, m, denom);
                rebuild = true;
            } else {
                damping *= 8.;
                if damping > 1e6 || linear {
                    return;
                }
            }
            warm = false;
            it += 1;
        }
    }

    fn score(&mut self, c: &[f64; PARAMS], out: &mut Fitted, snap: bool) -> bool {
        let n = self.n;
        let loss = self.evaluate(c, n, None) / self.variance;
        if !(loss < out.loss || (snap && loss <= 1e-26)) {
            return false;
        }
        for &j in &self.active {
            if self.v(j, n).iter().any(|v| !v.is_finite()) {
                return false;
            }
        }
        out.loss = loss;
        out.params[..self.p].copy_from_slice(&c[..self.p]);
        true
    }

    fn search(&mut self, out: &mut Fitted, start: usize, end: usize) {
        const INIT: [f64; 5] = [1., -1., 0.06, 2.5, 11.];
        const DEGREE: [i32; 16] = [2, 3, 1, 4, 5, -1, -2, -3, 6, 7, -4, -5, 8, 9, -6, -7];
        let top = self.top();
        let linear = top.slots == top.linear;
        let m = if linear { self.n } else { self.n.min(48) };
        for s in start..end {
            let mut c = [0f64; PARAMS];
            for (k, start) in c.iter_mut().enumerate().take(self.p) {
                if self.degrees & (1 << k) != 0 {
                    let mut idx = s % 16;
                    if self.degrees.count_ones() > 1 {
                        let axis = (self.degrees & ((1 << k) - 1)).count_ones() as usize;
                        idx = if s < 16 { (s ^ (axis * (s / 4))) & 3 } else { (self.rng.next_u64() % 16) as usize };
                    }
                    *start = f64::from(DEGREE[idx]);
                } else if let Some(&init) = INIT.get(s) {
                    *start = init;
                } else {
                    let sign = if self.rng.next_u64() & 1 != 0 { 1. } else { -1. };
                    let unit = (self.rng.next_u64() >> 11) as f64 * f64::from_bits(0x3ca0_0000_0000_0000);
                    *start = sign * unit.mul_add(5., -2.5).exp();
                }
            }
            if self.guarded && s < 3 {
                self.seed_domain(&mut c);
                if s == 0 {
                    self.score(&c, out, false);
                }
            }
            if self.p > 0 {
                let denom = if s % 3 == 0 { self.pole } else { None };
                self.solve(&mut c, m, if linear { 3 } else { 12 }, denom);
            }
            if self.score(&c, out, false) && out.loss < 1e-24 {
                return;
            }
            if linear {
                return;
            }
        }
    }

    fn frequencies(&mut self, out: &mut Fitted) {
        let n = self.n;
        let p = self.p;
        let m = n.min(SAMPLE);
        let mut phase = [0f64; SAMPLE];
        let mut weight = [0f64; SAMPLE];
        let mut basis = [[0f64; SAMPLE]; 2];
        let (mut dc, mut ds) = ([0f64; SAMPLE], [0f64; SAMPLE]);
        let (mut re, mut im) = ([0f64; SAMPLE], [0f64; SAMPLE]);
        for k in 0..self.active.len() {
            let j = self.active[k];
            let t = self.code[j];
            let arg = self.code[t.a];
            if !matches!(t.op, Op::Sin | Op::Cos) || !arg.varying || arg.linear == 0 {
                continue;
            }
            let mut c = out.params;
            self.evaluate(&c, m, None);
            self.reverse(m, None);
            phase[..m].copy_from_slice(self.v(t.a, m));
            {
                let g = &self.deriv[j * n..j * n + m];
                let z = self.v(j, m);
                for i in 0..m {
                    weight[i] = g[i] * g[i].mul_add(z[i], self.residual[i]);
                }
            }
            let mut axis = [0usize; 2];
            let mut span = [0f64; 2];
            let mut dims = 0;
            let mut a = 0;
            while a < p && dims < 2 {
                if arg.linear & (1 << a) != 0 {
                    c[a] += 1.;
                    self.evaluate(&c, m, None);
                    c[a] = out.params[a];
                    let shifted = values_of(&self.code, self.x, &self.values, n, t.a, m);
                    for i in 0..m {
                        basis[dims][i] = shifted[i] - phase[i];
                    }
                    let (first, last) = minmax_element_by(&basis[dims][..m], |u, v| u < v).unwrap_or((0, 0));
                    let width = basis[dims][last] - basis[dims][first];
                    if width > 1e-5 && width.is_finite() {
                        span[dims] = width;
                        axis[dims] = a;
                        dims += 1;
                    }
                }
                a += 1;
            }
            if dims == 0 {
                continue;
            }
            for h in 0..dims {
                let gain = -c[axis[h]];
                for i in 0..m {
                    phase[i] = gain.mul_add(basis[h][i], phase[i]);
                }
            }
            let count: i32 = if dims == 2 { 20 } else { (2.5 * span[0]).clamp(32., 320.) as i32 };
            let step = (if dims == 2 { 5. } else { 10. }) / f64::from(count);
            let (mut best, mut u, mut v2) = (0f64, 0f64, 0f64);
            let side = if dims == 2 { count } else { 0 };
            for i in 0..m {
                let (sine, cosine) = sin_cos(step * basis[0][i]);
                dc[i] = cosine;
                ds[i] = sine;
            }
            for l in -side..=side {
                let tilt = step * f64::from(l);
                for i in 0..m {
                    let angle = phase[i] + if l != 0 { tilt * basis[1][i] } else { 0. };
                    let (sine, cosine) = sin_cos(angle);
                    re[i] = weight[i] * cosine;
                    im[i] = weight[i] * sine;
                }
                for r in 0..=count {
                    let (mut cs, mut sn) = (0f64, 0f64);
                    for i in 0..m {
                        cs += re[i];
                        sn += im[i];
                        let next = re[i].mul_add(dc[i], -(im[i] * ds[i]));
                        im[i] = re[i].mul_add(ds[i], im[i] * dc[i]);
                        re[i] = next;
                    }
                    let value = cs.mul_add(cs, sn * sn);
                    if (l != 0 || r != 0) && value > best {
                        best = value;
                        u = step * f64::from(r);
                        v2 = tilt;
                    }
                }
            }
            for sign in [1., -1.] {
                c = out.params;
                c[axis[0]] = sign * u;
                if dims == 2 {
                    c[axis[1]] = sign * v2;
                }
                self.solve(&mut c, m, 30, None);
                if self.score(&c, out, false) && out.loss < 1e-24 {
                    return;
                }
            }
        }
    }

    fn polish(&mut self, out: &mut Fitted) {
        if self.p == 0 {
            return;
        }
        let mut c = out.params;
        self.solve(&mut c, self.n, 48, None);
        self.score(&c, out, false);
        let mut changed = false;
        for k in 0..self.p {
            c[k] = out.params[k];
            let integer = c[k].round();
            if c[k] != integer && (c[k] - integer).abs() < 1e-12 {
                c[k] = integer;
                changed = true;
            }
        }
        if changed {
            self.score(&c, out, true);
        }
    }
}

pub(crate) fn fit_programs(x: &[f64], y: &[f64], programs: &[&[Instr]], seed: u64, limit: usize) -> Vec<Fitted> {
    let mut output = vec![Fitted { loss: f64::INFINITY, params: [0.; PARAMS] }; programs.len()];
    let width = programs.iter().map(|program| program.len()).max().unwrap_or(0);
    let mut fit = Fitter::new(x, y, width, seed);
    let mut order: Vec<usize> = Vec::new();
    for (j, program) in programs.iter().enumerate() {
        if !fit.prepare(program) {
            continue;
        }
        let out = &mut output[j];
        let starts = if fit.degrees != 0 { 16 } else { 8 };
        fit.search(out, 0, starts);
        if fit.oscillatory && out.loss.is_finite() && out.loss > 1e-12 {
            fit.frequencies(out);
        }
        if out.loss < 1e-12 {
            fit.polish(out);
        }
        if out.loss < 1e-24 {
            return output;
        }
        if out.loss.is_finite() {
            order.push(j);
        }
    }
    let keep = order.len().min(24.max(2 * limit));
    partial_sort_scalar_by(&mut order, keep, |&a, &b| output[a].loss < output[b].loss);
    for (rank, &j) in order[..keep].iter().enumerate() {
        fit.prepare(programs[j]);
        let out = &mut output[j];
        fit.polish(out);
        if out.loss < 1e-24 {
            return output;
        }
        let top = fit.top();
        if rank < 12 && top.slots != top.linear {
            let previous = out.loss;
            fit.search(out, if fit.degrees != 0 { 16 } else { 8 }, if rank < 3 { 56 } else { 20 });
            if fit.oscillatory && out.loss < previous && out.loss > 1e-12 {
                fit.frequencies(out);
            }
            fit.polish(out);
            if out.loss < 1e-24 {
                return output;
            }
        }
    }
    output
}
