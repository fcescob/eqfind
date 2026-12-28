mod asymptote;
mod attenuation;
mod branches;
mod continuous;
pub(super) mod decompose;
mod factors;
pub(super) mod invariants;
mod links;
pub(crate) mod screen;

use eqfind_core::check::agrees;
use eqfind_core::constants::constant;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq, lstsq_gelsy, lstsq_mat, max_abs, median, norm, qr_complete};
use eqfind_core::{Columns, Expr, Mat, Num};
use std::cell::OnceCell;

const K: usize = 9;
const WIDTH: usize = 5;

#[derive(Copy, Clone)]
enum Op {
    One,
    X(usize),
    Pow(i64, i64),
    Log,
    Sin,
    Cos,
    Exp,
    Decay,
    Add,
    Sub,
    Mul,
    Div,
}
struct Node {
    op: Op,
    a: usize,
    b: usize,
    v: Vec<f64>,
}
#[derive(Default)]
struct Pool {
    nodes: Vec<Node>,
    core: Vec<usize>,
    extras: Vec<usize>,
    shifts: Vec<usize>,
    factors: Vec<usize>,
    scales: Vec<usize>,
}

impl Pool {
    fn expr(&self, i: usize) -> Expr {
        let t = &self.nodes[i];
        let a = || self.expr(t.a);
        let b = || self.expr(t.b);
        match t.op {
            Op::One => Expr::one(),
            Op::X(j) => Expr::sym(j),
            Op::Pow(p, q) => a().powr(p.into(), q.into()),
            Op::Log => a().abs().log(),
            Op::Sin => a().sin(),
            Op::Cos => a().cos(),
            Op::Exp => a().exp(),
            Op::Decay => (-a()).exp(),
            Op::Add => a() + b(),
            Op::Sub => a() - b(),
            Op::Mul => a() * b(),
            Op::Div => a() / b(),
        }
    }
    fn row(&self, i: usize) -> &[f64] {
        &self.nodes[i].v
    }
    fn push(&mut self, op: Op, a: usize, b: usize, v: Vec<f64>) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node { op, a, b, v });
        id
    }
    fn make(&mut self, op: Op, a: usize, b: usize) -> Option<usize> {
        let mut v = Vec::with_capacity(self.row(a).len());
        let mut top: f64 = 0.;
        for (&x, &y) in self.row(a).iter().zip(self.row(b)) {
            let t = match op {
                Op::Pow(1, 2) => x.sqrt(),
                Op::Pow(-1, 2) => x.sqrt().recip(),
                Op::Pow(3, 2) => x * x.sqrt(),
                Op::Pow(1, 4) => x.sqrt().sqrt(),
                Op::Pow(p, 1) => x.powi(p as i32),
                Op::Log => x.abs().ln(),
                Op::Exp => x.exp(),
                Op::Decay => (-x).exp(),
                Op::Sin => x.sin(),
                Op::Cos => x.cos(),
                Op::Add => x + y,
                Op::Sub => x - y,
                Op::Mul => x * y,
                Op::Div => x / y,
                _ => unreachable!(),
            };
            if !t.is_finite() || t.abs() > 1e45 {
                return None;
            }
            top = top.max(t.abs());
            v.push(t);
        }
        (top > 1e-35).then(|| self.push(op, a, b, v))
    }
    fn new(x: &Mat) -> Self {
        use Op::*;
        let mut p = Self::default();
        let d = x.cols();
        let one = p.push(One, 0, 0, vec![1.; x.rows()]);
        let axes: Vec<_> = (0..d).map(|i| p.push(X(i), 0, 0, x.col(i))).collect();
        p.core.push(one);
        p.core.extend(&axes);
        p.factors = p.core.clone();
        p.shifts = p.core.clone();
        p.scales = p.core.clone();
        let mut powers = Vec::new();
        let mut gates = Vec::new();
        let mut positive = Vec::new();
        for &u in &axes {
            for &v in &axes[..u] {
                if let Some(id) = p.make(Mul, u, v) {
                    p.core.push(id);
                    p.shifts.push(id);
                    p.factors.push(id);
                }
            }
            for op in [Pow(1, 2), Pow(-1, 1), Log, Sin, Cos, Exp] {
                if let Some(id) = p.make(op, u, one) {
                    p.core.push(id);
                    p.shifts.push(id);
                    if matches!(op, Pow(..) | Log) {
                        p.scales.push(id);
                    }
                    if !matches!(op, Exp) {
                        p.factors.push(id);
                    }
                    if matches!(op, Pow(1, 2)) {
                        positive.push((u, id));
                    }
                    gates.push(id);
                    if matches!(op, Pow(1, 2)) {
                        for &v in &axes {
                            if let Some(q) = p.make(Div, v, id) {
                                p.extras.push(q);
                            }
                            if let Some(q) = p.make(Div, id, v) {
                                p.extras.push(q);
                            }
                        }
                    }
                }
            }
            for op in [Pow(3, 1), Pow(4, 1), Pow(3, 2), Pow(1, 4), Pow(-1, 2), Pow(-2, 1)] {
                if let Some(id) = p.make(op, u, one) {
                    p.shifts.push(id);
                    p.extras.push(id);
                    powers.push(id);
                }
            }
            if let Some(sq) = p.make(Mul, u, u) {
                for op in [Sin, Cos] {
                    if let Some(id) = p.make(op, sq, one) {
                        p.extras.push(id);
                        if let Some(t) = p.make(Div, id, u) {
                            p.shifts.push(t);
                            p.extras.push(t);
                        }
                    }
                }
            }
            for op in [Cos, Sin] {
                if let Some(w) = p.make(op, u, one)
                    && let Some(l) = p.make(Log, w, one)
                {
                    p.extras.push(l);
                    if let Some(t) = p.make(Mul, l, l) {
                        p.extras.push(t);
                    }
                }
            }
            if let Some(l) = p.make(Log, u, one)
                && let Some(s) = p.make(Mul, l, l)
            {
                p.shifts.push(s);
                p.extras.push(s);
            }
        }
        if p.core.len() + K + 6 > x.rows() {
            p.extras.extend(p.core.drain(x.rows() - K - 6..));
        }
        let mut waves = Vec::new();
        for &(u, r) in &positive {
            for op in [Add, Sub] {
                if let Some(t) = p.make(op, u, r) {
                    for fun in [Sin, Cos] {
                        if let Some(w) = p.make(fun, t, one) {
                            p.extras.push(w);
                            waves.push(w);
                        }
                    }
                }
            }
        }
        for &u in &axes {
            for &v in &axes {
                if u != v {
                    if let Some(h) = p.make(Div, u, v) {
                        p.extras.push(h);
                        p.shifts.push(h);
                        p.factors.push(h);
                        if let Some(t) = p.make(Exp, h, one) {
                            p.extras.push(t);
                        }
                        if let Some(t) = p.make(Decay, h, one) {
                            p.extras.push(t);
                        }
                    }
                    if let Some(a) = p.make(Sub, u, v) {
                        if let Some(exp) = p.make(Exp, a, one) {
                            p.scales.push(exp);
                            p.extras.push(exp);
                        }
                        if let Some(r) = p.make(Pow(-1, 2), a, one) {
                            p.extras.push(r);
                            for &(_, h) in &positive {
                                if let Some(num) = p.make(Mul, r, h) {
                                    p.extras.push(num);
                                    for &t in &axes {
                                        if let Some(q) = p.make(Div, num, t) {
                                            p.extras.push(q);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let Some(prod) = p.make(Mul, u, v) else { continue };
                for &w in &axes {
                    if u >= v
                        && v >= w
                        && u != w
                        && let Some(id) = p.make(Mul, prod, w)
                    {
                        p.extras.push(id);
                        p.shifts.push(id);
                    }
                    if u >= v
                        && u != w
                        && v != w
                        && let Some(id) = p.make(Div, prod, w)
                    {
                        p.extras.push(id);
                    }
                    if u >= v
                        && u != w
                        && v != w
                        && let Some(id) = p.make(Div, w, prod)
                    {
                        p.extras.push(id);
                    }
                }
                if u >= v {
                    for &h in &powers {
                        if matches!(p.nodes[h].op, Pow(3, 2))
                            && let Some(id) = p.make(Mul, prod, h)
                        {
                            p.extras.push(id);
                        }
                    }
                    for &wave in &waves {
                        if let Some(id) = p.make(Mul, prod, wave) {
                            p.extras.push(id);
                        }
                    }
                }
            }
            for &g in gates.iter().chain(&powers) {
                if let Some(id) = p.make(Mul, u, g) {
                    p.extras.push(id);
                    if matches!(p.nodes[g].op, Log | Sin | Cos | Pow(1, 2)) {
                        p.shifts.push(id);
                    }
                }
            }
        }
        p
    }
}

struct Ray {
    pivot: usize,
    key: f64,
    v: [f64; K],
    id: usize,
}
impl Ray {
    fn new(mut v: [f64; K], id: usize) -> Option<Self> {
        let mut pivot = 0;
        for j in 1..K {
            if v[j].abs() > v[pivot].abs() {
                pivot = j;
            }
        }
        let a = v[pivot];
        if !(a.abs() > 0. && a.is_finite()) {
            return None;
        }
        for t in &mut v {
            *t /= a;
        }
        Some(Self { pivot, key: v[(pivot + 1) % K], v, id })
    }
}

// Transpose small groups of rays so one projection stays in registers.
const LANES: usize = 8;
struct RayBlock<'a> {
    rays: &'a [Ray],
    components: [[f64; LANES]; K],
}

impl<'a> RayBlock<'a> {
    fn new(rays: &'a [Ray]) -> Self {
        let mut components = [[0.; LANES]; K];
        for (i, ray) in rays.iter().enumerate() {
            for (row, v) in components.iter_mut().zip(ray.v) {
                row[i] = v;
            }
        }
        Self { rays, components }
    }

    fn candidates(&self, normal: &[f64; K]) -> impl Iterator<Item = &'a Ray> {
        let mut leak = [0.; LANES];
        for (&c, row) in normal.iter().zip(&self.components) {
            axpy(c, row, &mut leak);
        }
        let mut mask = 0u32;
        for (j, v) in leak.iter().enumerate() {
            mask |= u32::from(v.abs() < 5e-3) << j;
        }
        mask &= (1 << self.rays.len()) - 1;
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(&self.rays[i])
        })
    }
}

fn outside(basis: &[[f64; K]]) -> [f64; K] {
    let mut best = [0.; K];
    let mut high = 0.;
    for j in 0..K {
        let rest = 1. - basis.iter().map(|b| b[j] * b[j]).sum::<f64>();
        if rest > high {
            high = rest;
            best = [0.; K];
            best[j] = 1.;
        }
    }
    for _ in 0..3 {
        for b in basis {
            axpy(-dot(b, &best), b, &mut best);
        }
        let size = norm(&best);
        best.iter_mut().for_each(|v| *v /= size);
    }
    best
}

fn length(v: &[f64]) -> f64 {
    let square = dot(v, v);
    if (1e-270..1e270).contains(&square) { square.sqrt() } else { norm(v) }
}

fn signature(q: &Mat, t: &[f64]) -> [f64; K] {
    std::array::from_fn(|j| dot(q.row(j), t))
}

struct Queue<T> {
    rows: Vec<f64>,
    tags: Vec<T>,
}

impl<T: Copy> Queue<T> {
    fn new() -> Self {
        Self { rows: Vec::new(), tags: Vec::new() }
    }

    fn push(&mut self, tag: T, values: impl Iterator<Item = f64>) {
        self.rows.extend(values);
        self.tags.push(tag);
    }

    fn drain<R>(&mut self, q: &Mat, mut visit: impl FnMut(T, &[f64], [f64; K]) -> Option<R>) -> Option<R> {
        let rows = Mat::from_vec(self.tags.len(), q.cols(), std::mem::take(&mut self.rows));
        let traces = rows.matmul(&q.t());
        let found = self.tags.iter().enumerate().find_map(|(i, &tag)| visit(tag, rows.row(i), std::array::from_fn(|j| traces[(i, j)])));
        self.tags.clear();
        self.rows = rows.into_vec();
        self.rows.clear();
        found
    }
}

struct Core {
    basis: Mat,
    r: Mat,
    inverse: OnceCell<Mat>,
}

impl Core {
    fn inverse(&self) -> &Mat {
        self.inverse.get_or_init(|| {
            let n = self.r.cols();
            let mut inv = Mat::zeros(n, n);
            for i in (0..n).rev() {
                let pivot = self.r[(i, i)];
                let (row, below) = inv.as_mut_slice()[i * n..].split_at_mut(n);
                for (k, x) in below.chunks_exact(n).enumerate() {
                    let j = i + 1 + k;
                    axpy(-self.r[(i, j)], &x[j..], &mut row[j..]);
                }
                row[i] = 1.;
                for v in &mut row[i..] {
                    *v /= pivot;
                }
            }
            inv
        })
    }

    fn solve(&self, z: &[f64], extra: Option<(&[f64], f64, f64)>) -> Option<Vec<f64>> {
        const CONDITION: f64 = 1e6;
        let inverse = self.inverse();
        let mut target = self.basis.matvec(z);
        let mut size = dot(inverse.as_slice(), inverse.as_slice());
        if let Some((column, c, rest)) = extra {
            let along = self.basis.matvec(column);
            axpy(-c, &along, &mut target);
            let back = inverse.matvec(&along);
            size += (dot(&back, &back) + 1.) / rest;
        }
        if !(size * (inverse.cols() + 1) as f64 <= CONDITION * CONDITION) {
            return None;
        }
        let mut x = inverse.matvec(&target);
        x.extend(extra.map(|e| e.1));
        Some(x)
    }
}

struct Wrapped {
    u: usize,
    v: usize,
    op: Op,
    extra: Option<usize>,
    z: Vec<f64>,
}

struct Join<'a> {
    pool: Pool,
    q: Mat,
    rays: Vec<Ray>,
    core: Core,
    inverse: Mat,
    complement: Mat,
    lengths: Vec<f64>,
    cols: Columns,
    y: &'a [f64],
}
impl<'a> Join<'a> {
    fn new(x: &Mat, y: &'a [f64]) -> Option<Self> {
        let mut pool = Pool::new(x);
        let first = pool.nodes.len();
        for j in 0..pool.core.len() {
            let gate = pool.core[j];
            if matches!(pool.nodes[gate].op, Op::Sin | Op::Cos | Op::Exp | Op::Log | Op::Pow(..)) {
                for op in [Op::Sin, Op::Cos, Op::Log, Op::Exp] {
                    pool.make(op, gate, pool.core[0]);
                }
            }
        }
        let lengths = pool.nodes.iter().map(|t| norm(&t.v)).collect::<Vec<_>>();
        if pool.core.iter().any(|&i| !(lengths[i] > 0. && lengths[i].is_finite())) {
            return None;
        }
        let inverse = Mat::from_fn(y.len(), pool.core.len(), |i, j| {
            let id = pool.core[j];
            pool.row(id)[i] / lengths[id]
        });
        let (basis, r) = qr_complete(&inverse);
        let q = Mat::from_fn(K, y.len(), |i, j| basis[(j, y.len() - 1 - i)]);
        let mut rays = Vec::new();
        for id in pool.extras.iter().copied().chain(first..pool.nodes.len()) {
            let v = signature(&q, pool.row(id));
            if max_abs(&v) > 1e-10 * lengths[id]
                && let Some(ray) = Ray::new(v, id)
            {
                rays.push(ray);
            }
        }
        rays.sort_unstable_by(|a, b| a.key.total_cmp(&b.key));
        let width = inverse.cols();
        let complement = Mat::from_fn(y.len() - width, y.len(), |i, j| basis[(j, width + i)]);
        let core = Core { basis: Mat::from_fn(width, y.len(), |i, j| basis[(j, i)]), r, inverse: OnceCell::new() };
        Some(Self { pool, q, rays, core, inverse, complement, lengths, cols: Columns::new(x), y })
    }

    fn coefficients(&self, z: &[f64], ids: &[usize], fit: impl FnOnce(&[usize]) -> Option<Vec<f64>>) -> Option<Vec<f64>> {
        let extra = match ids[self.pool.core.len()..] {
            [] => None,
            [id] => Some(self.pool.row(id).iter().map(|v| v / self.lengths[id]).collect::<Vec<_>>()),
            _ => return fit(ids),
        };
        let mut rest = self.complement.matvec(z);
        let extra = extra.as_ref().map(|column| {
            let off = self.complement.matvec(column);
            let distance = dot(&off, &off);
            let c = if distance > 0. { dot(&off, &rest) / distance } else { 0. };
            axpy(-c, &off, &mut rest);
            (column.as_slice(), c, distance)
        });
        if !(dot(&rest, &rest) <= 1.01e-16 * dot(z, z)) {
            return None;
        }
        self.core.solve(z, extra).or_else(|| fit(ids))
    }

    fn fit(&self, z: &[f64], ids: &[usize]) -> Option<Vec<f64>> {
        if ids.len() == self.inverse.cols() {
            return Some(lstsq(&self.inverse, z, Some(1e-12)).ok()?.x);
        }
        let design = self.design(ids);
        Some(lstsq(&design, z, Some(1e-12)).ok()?.x)
    }

    fn design(&self, ids: &[usize]) -> Mat {
        Mat::from_fn(self.y.len(), ids.len(), |i, j| self.pool.row(ids[j])[i] / self.lengths[ids[j]])
    }

    fn reconstruct(&self, z: &[f64], extra: &[usize], finish: &impl Fn(Expr) -> Expr) -> Option<Expr> {
        self.reconstruct_with(z, extra, finish, |ids| self.fit(z, ids))
    }

    fn reconstruct_with(&self, z: &[f64], extra: &[usize], finish: &impl Fn(Expr) -> Expr, fit: impl FnOnce(&[usize]) -> Option<Vec<f64>>) -> Option<Expr> {
        let mut ids = self.pool.core.clone();
        ids.extend_from_slice(extra);
        let x = self.coefficients(z, &ids, fit)?;
        let cutoff = 1e-8 * max_abs(&x);
        let mut support: Vec<_> = x.iter().enumerate().filter_map(|(j, c)| (c.abs() > cutoff).then_some(j)).collect();
        if support.is_empty() || support.len() > 14 {
            return None;
        }
        for j in &mut support {
            *j = ids[*j];
        }
        let fit = lstsq(&self.design(&support), z, Some(1e-12)).ok()?;
        if fit.rank < support.len() || fit.residual_ss.is_some_and(|s| s > 1e-16 * dot(z, z)) {
            return None;
        }
        let beta: Vec<_> = support.iter().zip(fit.x).map(|(&id, c)| c / self.lengths[id]).collect();
        for snap in [rational as fn(f64) -> Expr, constant, Expr::float] {
            let inner = Expr::sum(support.iter().zip(&beta).map(|(&id, &c)| snap(c) * self.pool.expr(id)));
            let expr = finish(inner);
            if self.accepts(&expr) {
                return Some(expr);
            }
        }
        None
    }
    fn accepts(&self, expr: &Expr) -> bool {
        agrees(expr, &self.cols, self.y, 5e-12, 1e-12)
    }

    fn lookup(&self, z: &[f64], finish: impl Fn(Expr) -> Expr) -> Option<Expr> {
        self.lookup_signed(z, signature(&self.q, z), finish)
    }

    fn lookup_signed(&self, z: &[f64], trace: [f64; K], finish: impl Fn(Expr) -> Expr) -> Option<Expr> {
        self.matches(z, trace, |extra| self.reconstruct(z, extra.as_slice(), &finish))
    }

    fn matches(&self, z: &[f64], trace: [f64; K], mut visit: impl FnMut(Option<usize>) -> Option<Expr>) -> Option<Expr> {
        let length = length(z);
        if !(1e-40..1e50).contains(&length) {
            return None;
        }
        if max_abs(&trace) <= 2e-10 * length {
            return visit(None);
        }
        let ray = Ray::new(trace, 0)?;
        let start = self.rays.partition_point(|a| a.key < ray.key - 2e-7);
        for a in self.rays[start..].iter().take_while(|a| a.key < ray.key + 2e-7) {
            if a.pivot == ray.pivot
                && a.v.iter().zip(ray.v).all(|(t, u)| (t - u).abs() < 2e-7)
                && let Some(expr) = visit(Some(a.id))
            {
                return Some(expr);
            }
        }
        None
    }

    fn multi_root(&self) -> Option<Expr> {
        let p = &self.pool;
        if self.y.iter().all(|v| *v >= 0.) || self.y.iter().all(|v| *v <= 0.) {
            return None;
        }
        let mut branches = Vec::new();
        for &id in &p.core[1..] {
            if !matches!(p.nodes[id].op, Op::X(_) | Op::Mul) {
                continue;
            }
            for shift in [-1i64, 1] {
                let mut sign = 0;
                let valid = self.y.iter().zip(p.row(id)).all(|(a, b)| {
                    let r = a - shift as f64 * b;
                    if sign == 0 && r != 0. {
                        sign = if r > 0. { 1i64 } else { -1 };
                    }
                    r * sign as f64 >= 0.
                });
                if valid && sign != 0 {
                    branches.push((id, shift, sign));
                }
            }
        }
        if branches.is_empty() {
            return None;
        }
        let ids: Vec<_> = self.rays.iter().map(|r| r.id).collect();
        let cols = Mat::from_fn(ids.len(), self.y.len(), |j, i| p.row(ids[j])[i]);
        let values = cols.matmul(&self.complement.t());
        let lengths: Vec<_> = values.row_iter().map(|v| dot(v, v)).collect();
        for (id, shift, sign) in branches.into_iter().take(8) {
            let z: Vec<_> = self.y.iter().zip(p.row(id)).map(|(a, b)| (a - shift as f64 * b).powi(2)).collect();
            let mut r = self.complement.matvec(&z);
            let energy = norm(&r);
            let mut remaining = lengths.clone();
            let mut support = Vec::new();
            let mut basis: Vec<Vec<f64>> = Vec::new();
            for _ in 0..7 {
                let mut high = 0.15 * dot(&r, &r);
                let mut best = None;
                for (j, v) in values.row_iter().enumerate() {
                    if remaining[j] <= 1e-10 * lengths[j] {
                        continue;
                    }
                    let score = dot(v, &r).powi(2);
                    if score > high * remaining[j] {
                        best = Some(j);
                        high = score / remaining[j];
                    }
                }
                let Some(j) = best else { break };
                let mut u = values.row(j).to_vec();
                for q in &basis {
                    axpy(-dot(&u, q), q, &mut u);
                }
                let size = norm(&u);
                if !(size > 1e-10 * lengths[j].sqrt()) {
                    break;
                }
                for a in &mut u {
                    *a /= size;
                }
                axpy(-dot(&u, &r), &u, &mut r);
                support.push(ids[j]);
                if norm(&r) < 1e-8 * energy {
                    if let Some(law) = self.reconstruct(&z, &support, &|inner| shift * &p.expr(id) + sign * &inner.sqrt()) {
                        return Some(law);
                    }
                    break;
                }
                for (e, v) in remaining.iter_mut().zip(values.row_iter()) {
                    *e -= dot(v, &u).powi(2);
                }
                basis.push(u);
            }
        }
        None
    }

    fn lift_power(&self) -> Option<Expr> {
        let n = self.y.len();
        let mut powers = Mat::filled(5, n, 1.);
        let mut z = vec![0.; n];
        let mut hpower = vec![0.; n];
        let mut terms = Vec::new();
        let mut shifts = Vec::new();
        let blocks: Vec<_> = self.rays.chunks(LANES).map(RayBlock::new).collect();
        for &carrier in self.pool.factors.iter().take(self.cols.dimension() + 1) {
            for ((t, &v), w) in z.iter_mut().zip(self.y).zip(self.pool.row(carrier)) {
                *t = v * w;
            }
            for (k, &v) in z.iter().enumerate() {
                let square = v * v;
                for (p, w) in [v, square, v * square, square * square].into_iter().enumerate() {
                    powers[(p + 1, k)] = w;
                }
            }
            for &shift in &self.pool.core[1..] {
                let h = self.pool.row(shift);
                let mut lower = f64::NEG_INFINITY;
                let mut upper = f64::INFINITY;
                let mut left = lower;
                let mut right = upper;
                for (&a, &b) in z.iter().zip(h) {
                    if b > 0. {
                        upper = upper.min(a / b);
                        left = left.max(a / b);
                    }
                    if b < 0. {
                        lower = lower.max(a / b);
                        right = right.min(a / b);
                    }
                    if lower > upper && left > right {
                        break;
                    }
                }
                if lower > upper && left > right {
                    continue;
                }
                for p in [2, 4] {
                    hpower.fill(1.);
                    for j in 0..=p {
                        terms.extend(powers.row(p - j).iter().zip(&hpower).map(|(z, w)| z * w));
                        for (w, h) in hpower.iter_mut().zip(h) {
                            *w *= h;
                        }
                    }
                }
                shifts.push(shift);
            }
            let rows = Mat::from_vec(8 * shifts.len(), n, std::mem::take(&mut terms));
            let traces = rows.matmul(&self.q.t());
            for (at, shift) in shifts.drain(..).enumerate() {
                for (p, first) in [(2, 8 * at), (4, 8 * at + 3)] {
                    let mut basis = [[0.; K]; 5];
                    let mut transform = [[0.; 5]; 5];
                    let mut count = 0;
                    let mut dependent = false;
                    for j in 0..=p {
                        let scale = length(rows.row(first + j));
                        let mut v: [f64; K] = std::array::from_fn(|k| traces[(first + j, k)]);
                        if norm(&v) < 1e-10 * scale {
                            continue;
                        }
                        let mut span = [0.; 5];
                        span[j] = 1.;
                        for k in 0..count {
                            let alpha = dot(&basis[k], &v);
                            axpy(-alpha, &basis[k], &mut v);
                            axpy(-alpha, &transform[k], &mut span);
                        }
                        let size = norm(&v);
                        if size < 1e-9 * scale {
                            if let Some(e) = self.decode_power(&z, carrier, shift, p, &span, None) {
                                return Some(e);
                            }
                            dependent = true;
                            break;
                        }
                        if !(size > 0. && size.is_finite()) {
                            dependent = true;
                            break;
                        }
                        for a in v.iter_mut().chain(&mut span) {
                            *a /= size;
                        }
                        basis[count] = v;
                        transform[count] = span;
                        count += 1;
                    }
                    if dependent || count < 2 {
                        continue;
                    }
                    let normal = outside(&basis[..count]);
                    for ray in blocks.iter().flat_map(|block| block.candidates(&normal)) {
                        let mut coeff = [0.; 5];
                        for k in 0..count {
                            coeff[k] = dot(&basis[k], &ray.v);
                        }
                        if (dot(&ray.v, &ray.v) - dot(&coeff, &coeff)).abs() > 1e-9 {
                            continue;
                        }
                        let mut span = [0.; 5];
                        for k in 0..count {
                            axpy(coeff[k], &transform[k], &mut span);
                        }
                        if let Some(e) = self.decode_power(&z, carrier, shift, p, &span, Some(ray.id)) {
                            return Some(e);
                        }
                    }
                }
            }
            terms = rows.into_vec();
            terms.clear();
        }
        None
    }

    fn decode_power(&self, z: &[f64], carrier: usize, shift: usize, p: usize, span: &[f64; 5], extra: Option<usize>) -> Option<Expr> {
        let a = -span[1] / (p as f64 * span[0]);
        if !(1e-7..1e6).contains(&a.abs()) {
            return None;
        }
        if p == 4 && (span[2] / span[0] - 6. * a * a).abs() > 1e-5 * (1. + a * a) {
            return None;
        }
        let h = self.pool.row(shift);
        for gain in [rational(a), Expr::float(a)] {
            let scale = gain.to_f64();
            let mut r: Vec<_> = z.iter().zip(h).map(|(x, t)| x - scale * t).collect();
            let sign = if r.iter().all(|v| *v >= 0.) {
                1i64
            } else if r.iter().all(|v| *v <= 0.) {
                -1
            } else {
                continue;
            };
            for v in &mut r {
                *v = v.powi(p as i32);
            }
            if let Some(e) =
                self.reconstruct(&r, extra.as_slice(), &|inside| (&gain * self.pool.expr(shift) + sign * &inside.powr(1, p as i128)) / self.pool.expr(carrier))
            {
                return Some(e);
            }
        }
        None
    }

    fn meet(&self, node: &State, thorough: bool) -> Option<Expr> {
        let t = &node.target;
        let sign = if t.iter().all(|z| *z >= 0.) {
            1i64
        } else if t.iter().all(|z| *z <= 0.) {
            -1
        } else {
            0
        };
        let mut base = vec![0.; t.len()];
        let mut queue = Queue::new();
        for power in [1i32, -1, 2, -2, 4] {
            if (power % 2 == 0 && sign == 0) || (power.abs() > 1 && !thorough) {
                continue;
            }
            for (u, &v) in base.iter_mut().zip(t) {
                *u = v.powi(power);
            }
            if !base.iter().all(|v| v.is_finite()) {
                continue;
            }
            for &id in self.pool.factors.iter().take(if thorough { usize::MAX } else { self.cols.dimension() + 1 }) {
                queue.push(id, base.iter().zip(self.pool.row(id)).map(|(b, w)| b * w));
            }
            let expr = queue.drain(&self.q, |id, z, trace| {
                self.lookup_signed(z, trace, |inner| {
                    let u = inner / self.pool.expr(id);
                    let core = if power % 2 == 0 { sign * &u.powr(power.signum() as i128, power.unsigned_abs() as i128) } else { u.powi(power.into()) };
                    node.restore(&self.pool, core)
                })
            });
            if expr.is_some() {
                return expr;
            }
        }
        None
    }

    fn product(&self) -> Option<Expr> {
        let p = &self.pool;
        let d = self.cols.dimension();
        let mut t = vec![0.; self.y.len()];
        let mut queue = Queue::new();
        for &u in &p.core {
            if !matches!(p.nodes[u].op, Op::Pow(1, 2) | Op::Log | Op::Sin | Op::Cos) {
                continue;
            }
            for &v in &p.core {
                if !matches!(p.nodes[v].op, Op::Mul | Op::X(_)) {
                    continue;
                }
                for sign in [1i64, -1] {
                    for (((t, y), a), b) in t.iter_mut().zip(self.y).zip(p.row(u)).zip(p.row(v)) {
                        *t = y / (a + sign as f64 * b);
                    }
                    if !all_finite(&t) {
                        continue;
                    }
                    for m in 0..=d {
                        if d > 4 && m != 0 && m != p.nodes[v].a && m != p.nodes[v].b {
                            continue;
                        }
                        queue.push((v, sign, m), t.iter().zip(p.row(m)).map(|(t, m)| t / m));
                    }
                }
            }
            let law = queue.drain(&self.q, |(v, sign, m), z, trace| self.lookup_signed(z, trace, |inner| p.expr(m) * (p.expr(u) + sign * &p.expr(v)) * inner));
            if law.is_some() {
                return law;
            }
        }
        None
    }

    fn recover_wrapped(&self, hits: &[Wrapped]) -> Option<Expr> {
        // The slow rank-revealing fit can share a factorization across
        // carriers with the same extra column. Replay in probe order.
        let mut solutions = vec![None; hits.len()];
        let mut same = Vec::new();
        for (i, h) in hits.iter().enumerate() {
            let fit = |ids: &[usize]| {
                if let Some(x) = solutions[i].take() {
                    return Some(x);
                }
                same.clear();
                same.extend((i..hits.len()).filter(|&j| hits[j].extra == h.extra));
                if same.len() > 1 {
                    let rhs = Mat::from_fn(self.y.len(), same.len(), |r, k| hits[same[k]].z[r]);
                    if let Ok(result) = lstsq_mat(&self.design(ids), &rhs, Some(1e-12)) {
                        for (k, &j) in same.iter().enumerate().skip(1) {
                            solutions[j] = Some(result.x.col(k));
                        }
                        return Some(result.x.col(0));
                    }
                }
                self.fit(&h.z, ids)
            };
            let finish = |inner| {
                let t = self.pool.expr(h.u) * self.pool.expr(h.v);
                let carrier = match h.op {
                    Op::Sin => t.sin(),
                    Op::Cos => t.cos(),
                    Op::Exp => t.exp(),
                    _ => unreachable!(),
                };
                carrier * inner
            };
            if let Some(law) = self.reconstruct_with(&h.z, h.extra.as_slice(), &finish, fit) {
                return Some(law);
            }
        }
        None
    }

    fn wrapped_product(&self) -> Option<Expr> {
        let p = &self.pool;
        let mut z = vec![0.; self.y.len()];
        let mut carriers = [z.clone(), z.clone(), z.clone()];
        let mut queue = Queue::new();
        let mut hits = Vec::new();
        for &u in &p.core {
            if !matches!(p.nodes[u].op, Op::X(_) | Op::Mul) {
                continue;
            }
            for &v in &p.core {
                if !matches!(p.nodes[v].op, Op::Pow(..) | Op::Log | Op::Sin | Op::Cos | Op::Exp) {
                    continue;
                }
                for (i, (a, b)) in p.row(u).iter().zip(p.row(v)).enumerate() {
                    let t = a * b;
                    (carriers[0][i], carriers[1][i]) = t.sin_cos();
                    carriers[2][i] = t.exp();
                }
                for (op, carrier) in [Op::Sin, Op::Cos, Op::Exp].into_iter().zip(&carriers) {
                    for ((z, y), c) in z.iter_mut().zip(self.y).zip(carrier) {
                        *z = y / c;
                    }
                    if all_finite(&z) && all_finite(carrier) {
                        queue.push((v, op), z.iter().copied());
                    }
                }
            }
            let law = queue.drain(&self.q, |(v, op), z, trace| {
                self.matches(z, trace, |extra| {
                    hits.push(Wrapped { u, v, op, extra, z: z.to_vec() });
                    if hits.len() < self.y.len() {
                        return None;
                    }
                    let law = self.recover_wrapped(&hits);
                    hits.clear();
                    law
                })
            });
            if law.is_some() {
                return law;
            }
        }
        self.recover_wrapped(&hits)
    }
}

fn rational(c: f64) -> Expr {
    if let Some(q) = limit_denominator(c, 4096)
        && (q.to_f64() - c).abs() < 2e-8 * c.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        constant(c)
    }
}

#[derive(Clone, Copy)]
enum Step {
    Subtract(usize, i8),
    Divide(usize),
    Log(i64),
    Square(i64),
}
struct State {
    target: Vec<f64>,
    path: Vec<Step>,
    score: f64,
}
impl State {
    fn restore(&self, p: &Pool, mut z: Expr) -> Expr {
        for &step in self.path.iter().rev() {
            z = match step {
                Step::Subtract(i, s) => z + Expr::rat(s.into(), 2) * p.expr(i),
                Step::Divide(i) => p.expr(i) * z,
                Step::Log(sign) => sign * &z.exp(),
                Step::Square(sign) => sign * &z.sqrt(),
            }
        }
        z
    }
}

fn progress(t: &[f64], v: &[f64], gain: f64, floor: f64) -> f64 {
    let term = |a: f64, b: f64| {
        let (e, a) = ((a - gain * b).abs(), a.abs());
        (2. * (e - a) / (e + a + 2. * floor)).clamp(-1.9, 1.9)
    };
    let mut lanes = [0.; 8];
    let ((ts, t_rest), (vs, v_rest)) = (t.as_chunks::<8>(), v[..t.len()].as_chunks::<8>());
    for (a, b) in ts.iter().zip(vs) {
        for l in 0..8 {
            lanes[l] += term(a[l], b[l]);
        }
    }
    let rest: f64 = t_rest.iter().zip(v_rest).map(|(&a, &b)| term(a, b)).sum();
    (lanes.iter().sum::<f64>() + rest) / t.len() as f64
}

fn closer(t: &[f64], v: &[f64], gain: f64, part: f64) -> usize {
    t[..12].iter().zip(&v[..12]).filter(|&(a, b)| (a - gain * b).abs() < part * a.abs()).count()
}

struct Move {
    parent: usize,
    step: Step,
    score: f64,
}
impl State {
    fn original_scale(&self, p: &Pool, y: &[f64], i: usize) -> f64 {
        let mut scale = y[i].abs();
        for &s in &self.path {
            if let Step::Divide(j) = s {
                scale /= p.row(j)[i].abs();
            }
        }
        scale
    }
}

fn keep(moves: &mut Vec<Move>, next: Move) {
    let at = moves.partition_point(|a| a.score < next.score);
    if at < WIDTH && !moves.iter().any(|m| (m.score - next.score).abs() < 1e-12) {
        moves.insert(at, next);
        moves.truncate(WIDTH);
    }
}

impl Join<'_> {
    fn advance(&self, from: &State, step: Step, score: f64) -> Option<State> {
        let mut target = from.target.clone();
        match step {
            Step::Subtract(i, s) => axpy(-0.5 * s as f64, self.pool.row(i), &mut target),
            Step::Divide(i) => {
                for (a, b) in target.iter_mut().zip(self.pool.row(i)) {
                    *a /= b;
                }
            }
            Step::Log(_) => {
                for a in &mut target {
                    *a = a.abs().ln();
                }
            }
            Step::Square(_) => {
                for a in &mut target {
                    *a *= *a;
                }
            }
        }
        if target.iter().any(|v| !v.is_finite()) || !(1e-20..1e32).contains(&max_abs(&target)) {
            return None;
        }
        let mut path = from.path.clone();
        path.push(step);
        Some(State { target, path, score })
    }

    fn backgrounds(&self, start: &State) -> Option<Expr> {
        let p = &self.pool;
        let mut tested = Vec::new();
        for logs in [false, true] {
            let ids: Vec<_> =
                p.core.iter().copied().filter(|&j| matches!(p.nodes[j].op, Op::One | Op::X(_) | Op::Mul) || logs && matches!(p.nodes[j].op, Op::Log)).collect();
            let a = Mat::from_fn(self.y.len(), ids.len(), |i, j| p.row(ids[j])[i] / self.lengths[ids[j]]);
            let mut weights = vec![1.; self.y.len()];
            for pass in 0..4 {
                let design = Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] * weights[i]);
                let rhs: Vec<_> = self.y.iter().zip(&weights).map(|(v, w)| v * w).collect();
                let fit = lstsq_gelsy(&design, &rhs, Some(1e-10)).ok()?;
                let residual: Vec<_> = a.row_iter().zip(self.y).map(|(row, y)| (y - dot(row, &fit.x)).abs()).collect();
                let floor = median(&residual).max(1e-16);
                for (w, r) in weights.iter_mut().zip(residual) {
                    *w = (floor / r).min(1.);
                }
                if pass != 0 && pass != 3 {
                    continue;
                }
                let mut terms: Vec<_> = ids
                    .iter()
                    .zip(&fit.x)
                    .filter_map(|(&id, &v)| {
                        let c = v / self.lengths[id];
                        let g = c.round();
                        (id != 0 && g != 0. && g.abs() <= 8. && (g - c).abs() < 0.35).then(|| (id, 2 * g as i8))
                    })
                    .collect();
                terms.sort_by(|&(i, a), &(j, b)| (self.lengths[j] * b.abs() as f64).total_cmp(&(self.lengths[i] * a.abs() as f64)));
                let mut node = State { target: start.target.clone(), path: Vec::new(), score: 0. };
                for (k, &(i, s)) in terms.iter().take(6).enumerate() {
                    let Some(next) = self.advance(&node, Step::Subtract(i, s), 0.) else { break };
                    node = next;
                    if tested.iter().any(|t| t == &terms[..=k]) {
                        continue;
                    }
                    tested.push(terms[..=k].to_vec());
                    if let Some(law) = self.meet(&node, true).or_else(|| self.split_roots(&node)) {
                        return Some(law);
                    }
                    if node.target.iter().filter(|v| v.abs() < 0.5).count() > self.y.len() / 2
                        && let Some(law) = self.factor(&node)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn expand(&self, nodes: &[State], depth: usize) -> Vec<State> {
        let mut moves = Vec::new();
        for (parent, node) in nodes.iter().enumerate() {
            let n = node.target.len().min(64);
            let t = &node.target[..n];
            let floor = 1e-12 * median(&t.iter().map(|v| v.abs()).collect::<Vec<_>>()) + 1e-60;
            let mut first = f64::INFINITY;
            for &id in &self.pool.shifts {
                if node.path.iter().any(|s| matches!(s,Step::Subtract(i,_) if *i==id)) {
                    continue;
                }
                let v = self.pool.row(id);
                for s in [2, -2, 4, -4, 1, -1] {
                    let gain = s as f64 * 0.5;
                    if closer(t, v, gain, 1.) < 5 {
                        continue;
                    }
                    let cost = progress(t, v, gain, floor);
                    if cost >= -0.09 {
                        continue;
                    }
                    first = first.min(cost);
                    keep(&mut moves, Move { parent, step: Step::Subtract(id, s), score: node.score + cost + 0.07 });
                }
            }
            if depth == 0 || (depth <= 2 && first > -0.5 && !node.path.iter().any(|s| matches!(s, Step::Divide(_)))) {
                let mut z = vec![0.; n];
                for &id in &self.pool.scales[1..] {
                    for ((r, a), b) in z.iter_mut().zip(t).zip(self.pool.row(id)) {
                        *r = a / b;
                    }
                    if !z.iter().all(|r| r.is_finite()) {
                        continue;
                    }
                    let mut best: f64 = 0.;
                    for &j in &self.pool.core {
                        for gain in [1., -1.] {
                            let v = self.pool.row(j);
                            if closer(&z, v, gain, 0.5) >= 5 {
                                best = best.min(progress(&z, v, gain, floor));
                            }
                        }
                    }
                    if best < -0.44 && best < first + 0.1 {
                        keep(&mut moves, Move { parent, step: Step::Divide(id), score: node.score + best * 0.62 + 0.13 });
                    }
                }
            }
        }
        moves.into_iter().filter_map(|m| self.advance(&nodes[m.parent], m.step, m.score)).collect()
    }
    fn visit(&self, nodes: Vec<State>, depth: usize) -> Option<Expr> {
        if nodes.is_empty() {
            return None;
        }
        if depth == 0
            && let Some(law) = self.backgrounds(&nodes[0])
        {
            return Some(law);
        }
        for (rank, node) in nodes.iter().enumerate() {
            if let Some(e) = self.meet(node, rank < 2 || node.score < -1.1) {
                return Some(e);
            }
            if rank < 2
                && depth <= 2
                && let Some(law) = self.split_roots(node)
            {
                return Some(law);
            }
            if rank == 0
                && depth > 0
                && node.score < -0.65
                && node.target.iter().filter(|v| v.abs() < 0.5).count() > self.y.len() / 2
                && let Some(law) = self.factor(node)
            {
                return Some(law);
            }
            if rank < 2 && depth < 4 && !node.path.iter().any(|s| matches!(s, Step::Log(_) | Step::Square(_))) {
                let sign = if node.target[0] < 0. { -1 } else { 1 };
                if node.target.iter().all(|v| *v * sign as f64 > 0.) {
                    for step in [Step::Log(sign), Step::Square(sign)] {
                        if let Some(child) = self.advance(node, step, node.score) {
                            if let Some(e) = self.meet(&child, false) {
                                return Some(e);
                            }
                            if depth <= 2 {
                                let children = self.expand(std::slice::from_ref(&child), 3);
                                for tail in children.iter().take(2) {
                                    if let Some(e) = self.meet(tail, true) {
                                        return Some(e);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if depth >= 6 {
            return None;
        }
        self.visit(self.expand(&nodes, depth), depth + 1)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if max_abs(x.as_slice()) > 1e12 {
        return None;
    }
    let typical = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if typical > 0. && max_abs(y) > 1e8 * typical {
        let rows: Vec<_> = (0..y.len()).filter(|&i| y[i].abs() < 1e4 * typical).collect();
        if rows.len() >= 96 && typical < 1e24 {
            let panel = x.select_rows(&rows);
            let response: Vec<_> = rows.iter().map(|&i| y[i]).collect();
            return search(&panel, &response);
        }
        return None;
    }
    search(x, y)
}

fn search(x: &Mat, y: &[f64]) -> Option<Expr> {
    if max_abs(y) > 1e28 {
        return None;
    }
    let join = Join::new(x, y)?;
    join.attenuation()
        .or_else(|| join.asymptote())
        .or_else(|| join.hidden_logs())
        .or_else(|| join.lift_power())
        .or_else(|| join.multi_root())
        .or_else(|| join.product())
        .or_else(|| join.visit(vec![State { target: y.to_vec(), path: vec![], score: 0. }], 0))
        .or_else(|| join.wrapped_product())
        .or_else(|| join.continuous_product())
}

#[cfg(test)]
mod lift_tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn fourth_power_eliminates_an_unknown_nonlinear_trend() {
        let panel = |seed| Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(0.35, 3.8, 512));
        let x = panel(880);
        let truth = parse("(1.3576*cos(x1)-(2.851*x3+sqrt(x0)/x2)**(1/4))/x0").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let result = propose(&x, &y).unwrap();
        let test = Columns::new(&panel(514));
        assert!(agrees(&result, &test, &test.eval(&truth), 1e-11, 1e-12), "{result}");
    }

    #[test]
    fn independent_deep_factors_can_share_a_coordinate_with_the_sum() {
        let draw = |seed| Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(0.1, 2.8, 512));
        let x = draw(3612);
        let test = Columns::new(&draw(1942));
        for text in ["cos(x0*x3*log(x1))*(1.17*x2-0.64*x0+3*sin(exp(x3)))", "sin(sqrt(x1)*x3**2)*(0.27*cos(sin(x2))+x1*x0-1.11)"] {
            let law = parse(text).unwrap();
            let mut y = Columns::new(&x).eval(&law);
            let result = Join::new(&x, &y).unwrap().wrapped_product().unwrap();
            assert!(agrees(&result, &test, &test.eval(&law), 1e-10, 1e-11), "{result}");
            y[31] = -y[31];
            assert!(Join::new(&x, &y).unwrap().wrapped_product().is_none());
        }
    }

    #[test]
    fn product_and_decay_can_depend_on_the_same_ratio() {
        let draw = |seed| Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(0.35, 4., 512));
        let x = draw(332);
        let law = parse("x2*(sqrt(x0)-x2*x1)*(x0-1.7191*x3+0.6154*exp(-x2/x0))").unwrap();
        let y = Columns::new(&x).eval(&law);
        let got = propose(&x, &y).unwrap();
        let test = Columns::new(&draw(480));
        assert!(agrees(&got, &test, &test.eval(&law), 1e-10, 1e-12), "{got}");
    }

    #[test]
    fn multiple_hidden_operators_share_a_radicand() {
        let sample = |seed| {
            let mut x = Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(-6., 6., 640));
            for i in 0..x.rows() {
                x[(i, 3)] = 0.1 + x[(i, 3)].abs();
                x[(i, 0)] = 0.2 + x[(i, 0)].abs();
            }
            x
        };
        let x = sample(941);
        let truth = parse("x2*x4+sqrt(108+x0*x3**2+1.57*x0*x1*sin(x3+sqrt(x3))+x4**2/x0+x4/x3)").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let got = propose(&x, &y).unwrap();
        let test = Columns::new(&sample(632));
        assert!(agrees(&got, &test, &test.eval(&truth), 1e-11, 1e-12), "{got}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(0.7, 4.2, 640))
    }

    #[test]
    fn joins_hidden_columns_across_multiple_inverse_steps() {
        let x = draw(916);
        let fresh = Columns::new(&draw(529));
        for law in [
            "x3*x0 + x1 + x4/(3.15+x1*x2+0.21*x0*exp(x1))",
            "x2*x4 - sqrt(21+x2+0.1791*x1*x3*cos(x0+sqrt(x0)))",
            "x1*x2 + 0.3417*x2*exp(x4)+x0**2+sin(x1)",
            "x0*x2+log(x1)+log(x2)+0.87/(x0*x2+5+x3/sqrt(x1)+x3*exp(8*x0))",
        ] {
            let truth = parse(law).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let result = propose(&x, &y).unwrap_or_else(|| panic!("missed {law}"));
            assert!(agrees(&result, &fresh, &fresh.eval(&truth), 1e-10, 1e-11), "{result}");
        }
    }

    #[test]
    fn inverse_agreement_cannot_hide_a_contradiction() {
        let x = draw(522);
        let mut y = Columns::new(&x).eval(&parse("x0*x2+sqrt(2+x3+exp(x1)*x3)").unwrap());
        y[91] += 0.003;
        assert!(propose(&x, &y).is_none());
    }
}
