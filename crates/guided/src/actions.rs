use eqfind_core::Expr;
use eqfind_core::linalg::{max_abs, pairwise_sum};

use crate::support::{asinh_argument, asinh_with, at_least, cube, fourth};

const NAMES: [&str; 9] = ["x", "square", "cube", "root", "log", "sin", "cos", "exp", "reciprocal"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    Keep,
    Add,
    Sub,
    Mul,
    Div,
}

pub(crate) const COUNT: usize = 35;

pub(crate) const ACTIONS: [(Op, usize); COUNT] = {
    let groups = [(Op::Add, NAMES.len()), (Op::Sub, NAMES.len()), (Op::Mul, NAMES.len() - 1), (Op::Div, NAMES.len() - 1)];
    let mut actions = [(Op::Keep, 0); COUNT];
    let (mut at, mut g) = (1, 0);
    while g < groups.len() {
        let mut i = 0;
        while i < groups[g].1 {
            actions[at] = (groups[g].0, i);
            at += 1;
            i += 1;
        }
        g += 1;
    }
    actions
};

const EVIDENCE: usize = 41;

pub(crate) const WIDTH: usize = 2 * EVIDENCE + COUNT;

const BASIS: usize = 5;

#[inline]
fn atoms(x: f64) -> [f64; 9] {
    [x, x * x, x * x * x, x.abs().sqrt(), x.abs().ln(), x.sin(), x.cos(), x.exp(), 1. / x]
}

#[inline]
pub(crate) fn atom(k: usize, x: f64) -> f64 {
    match k {
        0 => x,
        1 => x * x,
        2 => x * x * x,
        3 => x.abs().sqrt(),
        4 => x.abs().ln(),
        5 => x.sin(),
        6 => x.cos(),
        7 => x.exp(),
        _ => 1. / x,
    }
}

pub(crate) fn symbolic(k: usize, x: &Expr) -> Expr {
    match k {
        0 => x.clone(),
        1 => x * x,
        2 => &(x * x) * x,
        3 => x.abs().sqrt(),
        4 => x.abs().log(),
        5 => x.sin(),
        6 => x.cos(),
        7 => x.exp(),
        _ => x.recip(),
    }
}

#[inline]
pub(crate) fn residual(y: f64, term: f64, op: Op) -> f64 {
    match op {
        Op::Add => y - term,
        Op::Sub => y + term,
        Op::Mul => y / term,
        Op::Div => y * term,
        Op::Keep => y,
    }
}

#[inline]
pub(crate) fn heuristic(features: &[f32]) -> f32 {
    -(features[14] + features[12] + features[8] * 0.25)
}

const LANES: usize = COUNT + 1;

type Row = [f64; LANES];

struct Scratch {
    z: Vec<Row>,
    t: Vec<Row>,
    r: Vec<Row>,
    basis: Vec<[f64; BASIS]>,
    dx: Vec<[f64; BASIS]>,
    column: Vec<f64>,
    squared: Vec<f64>,
    gram: Vec<f64>,
    best: Vec<f64>,
    other: Vec<usize>,
}

impl Scratch {
    fn new(n: usize) -> Scratch {
        Scratch {
            z: vec![[0.; LANES]; n],
            t: vec![[0.; LANES]; n],
            r: vec![[0.; LANES]; n],
            basis: vec![[0.; BASIS]; n],
            dx: vec![[0.; BASIS]; n],
            column: vec![0.; n],
            squared: vec![0.; n],
            gram: vec![0.; n],
            best: vec![0.; n],
            other: vec![0; n],
        }
    }
}

fn standardize_context(values: &[f64], out: &mut [f64], squares: &mut [f64]) {
    let n = values.len() as f64;
    let top = at_least(max_abs(values), f64::MIN_POSITIVE);
    for (o, &v) in out.iter_mut().zip(values) {
        *o = v / top;
    }
    let mean = pairwise_sum(out) / n;
    for (o, q) in out.iter_mut().zip(squares.iter_mut()) {
        *o -= mean;
        *q = *o * *o;
    }
    let spread = at_least((pairwise_sum(squares) / n).sqrt(), 1e-14);
    for o in out.iter_mut() {
        *o /= spread;
    }
}

fn standardize_column(values: &mut [f64]) {
    let n = values.len() as f64;
    let mut top = 0f64;
    for &v in values.iter() {
        if v.abs() > top || v.is_nan() {
            top = v.abs();
        }
    }
    let top = at_least(top, f64::MIN_POSITIVE);
    let mut total = 0.;
    for v in values.iter_mut() {
        *v /= top;
        total += *v;
    }
    let mean = total / n;
    let mut square = 0.;
    for v in values.iter_mut() {
        *v -= mean;
        square += *v * *v;
    }
    let spread = at_least((square / n).sqrt(), 1e-14);
    for v in values.iter_mut() {
        *v /= spread;
    }
}

fn standardize(rows: &mut [Row]) {
    let n = rows.len() as f64;
    let mut top = [0f64; LANES];
    for row in rows.iter() {
        for (m, &v) in top.iter_mut().zip(row) {
            let a = v.abs();
            *m = if a > *m || a.is_nan() { a } else { *m };
        }
    }
    let top = top.map(|m| at_least(m, f64::MIN_POSITIVE));
    let mut total = [0f64; LANES];
    for row in rows.iter_mut() {
        for ((v, &m), s) in row.iter_mut().zip(&top).zip(&mut total) {
            *v /= m;
            *s += *v;
        }
    }
    let mean = total.map(|s| s / n);
    let mut square = [0f64; LANES];
    for row in rows.iter_mut() {
        for ((v, &m), s) in row.iter_mut().zip(&mean).zip(&mut square) {
            *v -= m;
            *s += *v * *v;
        }
    }
    let spread = square.map(|s| at_least((s / n).sqrt(), 1e-14));
    for row in rows.iter_mut() {
        for (v, &s) in row.iter_mut().zip(&spread) {
            *v /= s;
        }
    }
}

#[inline]
fn closer(v: f64, best: f64) -> bool {
    v < best || (v.is_nan() && !best.is_nan())
}

fn nearest(context: &[&[f64]], s: &mut Scratch) -> f64 {
    let n = s.other.len();
    s.squared.fill(0.);
    for column in context {
        for (q, &c) in s.squared.iter_mut().zip(*column) {
            *q += c * c;
        }
    }
    s.best.fill(f64::INFINITY);
    s.other.fill(0);
    for i in 0..n {
        let later = i + 1;
        let gram = &mut s.gram[later..];
        gram.fill(0.);
        for column in context {
            let ci = column[i];
            for (g, &c) in gram.iter_mut().zip(&column[later..]) {
                *g = ci.mul_add(c, *g);
            }
        }
        let own = s.squared[i];
        for (g, &q) in gram.iter_mut().zip(&s.squared[later..]) {
            *g = (q + own) - 2. * *g;
        }
        for ((best, other), &v) in s.best[later..].iter_mut().zip(&mut s.other[later..]).zip(gram.iter()) {
            let wins = closer(v, *best);
            *best = if wins { v } else { *best };
            *other = if wins { i } else { *other };
        }
        let (mut low, mut at) = (s.best[i], s.other[i]);
        for (j, &v) in gram.iter().enumerate() {
            if closer(v, low) {
                (low, at) = (v, later + j);
            }
        }
        (s.best[i], s.other[i]) = (low, at);
    }
    for (c, &v) in s.column.iter_mut().zip(&s.best) {
        *c = at_least(v, 0.).sqrt();
    }
    pairwise_sum(&s.column) / n as f64
}

#[inline]
fn larger(value: f64, top: f64) -> f64 {
    if value > top || value.is_nan() { value } else { top }
}

fn contrasts(r: &[Row], other: &[usize], basis: &[[f64; BASIS]], dx: &[[f64; BASIS]], evidence: &mut [Row]) {
    let n = r.len() as f64;
    for a in (0..LANES).step_by(2) {
        let (mut square, mut absolute, mut cross) = ([0f64; 2], [0f64; 2], [0f64; 2]);
        let (mut corr, mut partial) = ([[0f64; 2]; BASIS], [[0f64; 2]; BASIS]);
        for (((row, &near), b), x) in r.iter().zip(other).zip(basis).zip(dx) {
            let (v, near) = ([row[a], row[a + 1]], [r[near][a], r[near][a + 1]]);
            let dz = [v[0] - near[0], v[1] - near[1]];
            let lead = x[0].abs();
            for lane in 0..2 {
                let m = dz[lane].abs();
                square[lane] += dz[lane] * dz[lane];
                absolute[lane] += m;
                cross[lane] += m * lead;
            }
            for ((c, p), (&b, &x)) in corr.iter_mut().zip(&mut partial).zip(b.iter().zip(x)) {
                *c = [v[0].mul_add(b, c[0]), v[1].mul_add(b, c[1])];
                *p = [dz[0].mul_add(x, p[0]), dz[1].mul_add(x, p[1])];
            }
        }
        for lane in 0..2 {
            let rough = (square[lane] / n).sqrt();
            let scale = n * (rough + 1e-8);
            let (mut top, mut top_partial) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for (c, p) in corr.iter().zip(&partial) {
                top = larger(c[lane].abs() / n, top);
                top_partial = larger(p[lane].abs() / scale, top_partial);
            }
            let values = [
                rough,
                absolute[lane] / n,
                (rough + 1e-10).ln(),
                corr[0][lane].abs() / n,
                top,
                partial[0][lane].abs() / scale,
                top_partial,
                (cross[lane] / n).abs(),
            ];
            for (channel, value) in evidence.iter_mut().zip(values) {
                channel[a + lane] = value;
            }
        }
    }
}

fn sequence(x: &[f64], context: &[&[f64]], y: &[f64], s: &mut Scratch, out: &mut [f32]) -> [bool; COUNT] {
    let n = x.len();
    let count = n as f64;
    let radius = nearest(context, s);
    let mut ok = [true; COUNT];
    for ((row, &v), &target) in s.z.iter_mut().zip(x).zip(y) {
        let f = atoms(v);
        for ((z, &(op, k)), fine) in row.iter_mut().zip(&ACTIONS).zip(&mut ok) {
            *z = residual(target, f[k], op);
            *fine &= z.is_finite();
        }
    }
    if ok.contains(&false) {
        for (row, &target) in s.z.iter_mut().zip(y) {
            for (z, &fine) in row.iter_mut().zip(&ok) {
                if !fine {
                    *z = target;
                }
            }
        }
    }
    s.t.copy_from_slice(&s.z);
    standardize(&mut s.t);

    let shapes: [&dyn Fn(f64, f64) -> f64; BASIS] = [&|v, _| v, &|_, u| u * u, &|_, u| u.abs(), &|v, _| v.sin(), &|v, _| v.cos()];
    for (q, shape) in shapes.iter().enumerate() {
        for ((c, &v), row) in s.column.iter_mut().zip(x).zip(&s.basis) {
            *c = shape(v, row[0]);
        }
        standardize_column(&mut s.column);
        for (row, &v) in s.basis.iter_mut().zip(&s.column) {
            row[q] = v;
        }
    }
    for i in 0..n {
        let near = s.basis[s.other[i]];
        for ((d, &a), &b) in s.dx[i].iter_mut().zip(&s.basis[i]).zip(&near) {
            *d = a - b;
        }
    }

    let mut evidence = [[0f64; LANES]; EVIDENCE];
    contrasts(&s.t, &s.other, &s.basis, &s.dx, &mut evidence[..8]);
    let mut argument = [0f64; LANES];
    for (row, t) in s.r.iter_mut().zip(&s.t) {
        for (arg, &t) in argument.iter_mut().zip(t) {
            *arg = asinh_argument((4. * t).abs());
        }
        let null = asinh_with(4. * t[0], argument[0]);
        for (((v, &t), &arg), &fine) in row.iter_mut().zip(t).zip(&argument).zip(&ok) {
            *v = if fine { asinh_with(4. * t, arg) } else { null };
        }
    }
    standardize(&mut s.r);
    contrasts(&s.r, &s.other, &s.basis, &s.dx, &mut evidence[8..16]);
    for (row, z) in s.r.iter_mut().zip(&s.z) {
        let null = at_least(z[0].abs(), 1e-35).ln();
        for ((v, &z), &fine) in row.iter_mut().zip(z).zip(&ok) {
            *v = if fine { at_least(z.abs(), 1e-35).ln() } else { null };
        }
    }
    standardize(&mut s.r);
    contrasts(&s.r, &s.other, &s.basis, &s.dx, &mut evidence[16..24]);
    for (row, z) in s.r.iter_mut().zip(&s.z) {
        for (v, &z) in row.iter_mut().zip(z) {
            *v = if z > 0. {
                1.
            } else if z < 0. {
                -1.
            } else if z == 0. {
                0.
            } else {
                z
            };
        }
    }
    standardize(&mut s.r);
    contrasts(&s.r, &s.other, &s.basis, &s.dx, &mut evidence[24..32]);

    let (mut top, mut absolute, mut third, mut quartic, mut negative) = ([0f64; LANES], [0f64; LANES], [0f64; LANES], [0f64; LANES], [0f64; LANES]);
    for (t, z) in s.t.iter().zip(&s.z) {
        for a in 0..LANES {
            let (v, m) = (t[a], t[a].abs());
            top[a] = larger(m, top[a]);
            absolute[a] += m;
            third[a] += cube(v);
            quartic[a] += fourth(v);
            negative[a] += if z[a] < 0. { 1. } else { 0. };
        }
    }
    let width = context.len() as f64;
    for a in 0..COUNT {
        let skew = negative[a] / count - 0.5;
        evidence[32][a] = top[a];
        evidence[33][a] = absolute[a] / count;
        evidence[34][a] = third[a] / count;
        evidence[35][a] = quartic[a] / count;
        evidence[36][a] = skew * skew;
        evidence[37][a] = count.ln();
        evidence[38][a] = radius;
        evidence[39][a] = width;
        evidence[40][a] = if ok[a] { 1. } else { 0. };
    }
    for (a, token) in out.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let (measured, rest) = token.split_at_mut(EVIDENCE);
        let (relative, flag) = rest.split_at_mut(EVIDENCE);
        for (c, channel) in evidence.iter().enumerate() {
            measured[c] = channel[a] as f32;
            relative[c] = (channel[a] - channel[0]) as f32;
        }
        flag.fill(0.);
        flag[a] = 1.;
    }
    ok
}

pub(crate) fn table(columns: &[&[f64]], y: &[f64]) -> (Vec<f32>, Vec<[bool; COUNT]>) {
    let (d, n) = (columns.len(), y.len());
    let mut standard = vec![0.; n * d];
    let mut squares = vec![0.; n];
    for (column, out) in columns.iter().zip(standard.chunks_exact_mut(n)) {
        standardize_context(column, out, &mut squares);
    }
    let standard: Vec<&[f64]> = standard.chunks_exact(n).collect();
    let mut data = vec![0f32; d * COUNT * WIDTH];
    let mut ok = Vec::with_capacity(d);
    let mut scratch = Scratch::new(n);
    let mut context = Vec::with_capacity(d);
    for (b, out) in data.as_chunks_mut::<{ COUNT * WIDTH }>().0.iter_mut().enumerate() {
        context.clear();
        context.extend(standard.iter().enumerate().filter(|&(j, _)| j != b).map(|(_, c)| *c));
        ok.push(sequence(columns[b], &context, y, &mut scratch, out));
    }
    (data, ok)
}
