use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{lstsq, median, norm, pairwise_sum, qr, qr_complete};
use eqfind_core::{Expr, Mat, Node, Num};
use eqfind_leaf::numpy::tanh;
use eqfind_npyrand::Generator;

use crate::support::{argpartition, argsort, max, min};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Gate {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Recip,
    Square,
    Sqrt,
    Log,
    Exp,
    Abs,
    Sin,
    Cos,
    Tanh,
    Tan,
    Atan,
}

impl Gate {
    #[inline]
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Gate::Add => a + b,
            Gate::Sub => a - b,
            Gate::Mul => a * b,
            Gate::Div => a / b,
            Gate::Neg => -a,
            Gate::Recip => 1. / a,
            Gate::Square => a * a,
            Gate::Sqrt => a.sqrt(),
            Gate::Log => a.ln(),
            Gate::Exp => a.exp(),
            Gate::Abs => a.abs(),
            Gate::Sin => a.sin(),
            Gate::Cos => a.cos(),
            Gate::Tanh => tanh(a),
            Gate::Tan => a.tan(),
            Gate::Atan => a.atan(),
        }
    }

    fn symbolic(self, a: &Expr, b: &Expr) -> Expr {
        match self {
            Gate::Add => a + b,
            Gate::Sub => a - b,
            Gate::Mul => a * b,
            Gate::Div => a / b,
            Gate::Neg => -a,
            Gate::Recip => a.recip(),
            Gate::Square => a.powi(2),
            Gate::Sqrt => a.sqrt(),
            Gate::Log => a.log(),
            Gate::Exp => a.exp(),
            Gate::Abs => a.abs(),
            Gate::Sin => a.sin(),
            Gate::Cos => a.cos(),
            Gate::Tanh => a.tanh(),
            Gate::Tan => a.tan(),
            Gate::Atan => a.atan(),
        }
    }
}

struct Fork {
    d: usize,
    nodes: Vec<(Gate, u32, u32)>,
    first: usize,
    width: usize,
}

impl Fork {
    fn new(d: usize, shared: usize) -> Fork {
        let mut nodes: Vec<(Gate, u32, u32)> = Vec::new();
        let base = d + 1;
        let mut emit = |gate: Gate, a: &[usize], b: &[usize]| -> Vec<usize> {
            let lo = base + nodes.len();
            nodes.extend(a.iter().zip(b).map(|(&a, &b)| (gate, a as u32, b as u32)));
            (lo..base + nodes.len()).collect()
        };
        let cat = |parts: &[&[usize]]| -> Vec<usize> { parts.concat() };
        let x: Vec<usize> = (1..=d).collect();
        let side: Vec<usize> = x.iter().copied().filter(|&i| i != shared + 1).collect();
        let z = vec![shared + 1; side.len()];
        let prod = emit(Gate::Mul, &z, &side);
        let plus = emit(Gate::Add, &z, &side);
        let minus = emit(Gate::Sub, &z, &side);
        let forward = emit(Gate::Div, &z, &side);
        let backward = emit(Gate::Div, &side, &z);
        let core = cat(&[&x, &prod, &plus, &minus, &forward, &backward]);
        let sq = emit(Gate::Square, &core, &core);
        let one = vec![0; core.len()];
        let up = emit(Gate::Add, &one, &core);
        let down = emit(Gate::Sub, &one, &core);
        let radius = emit(Gate::Add, &one, &sq);
        let inner = emit(Gate::Sub, &one, &sq);
        let radicands = cat(&[&up, &down, &radius, &inner]);
        let absolute = emit(Gate::Abs, &core, &core);

        let z2: Vec<usize> = z.iter().map(|&i| sq[i - 1]).collect();
        let s2: Vec<usize> = side.iter().map(|&i| sq[i - 1]).collect();
        let (left, right) = (cat(&[&z2, &z, &z2]), cat(&[&side, &s2, &s2]));
        let sums = emit(Gate::Add, &left, &right);
        let differences = emit(Gate::Sub, &left, &right);
        let mixed = emit(Gate::Mul, &cat(&[&z2, &z]), &cat(&[&side, &s2]));
        let cubes = emit(Gate::Mul, &sq, &core);
        let poly = cat(&[&sums, &differences, &mixed, &cubes]);
        let pick = |values: &[usize]| -> Vec<usize> { values.iter().flat_map(|&v| std::iter::repeat_n(v, d)).collect() };
        let clock: Vec<usize> = (0..side.len()).flat_map(|_| x.iter().copied()).collect();
        let shifted_up = emit(Gate::Add, &pick(&prod), &clock);
        let shifted_down = emit(Gate::Sub, &pick(&prod), &clock);
        let scaled_sum = emit(Gate::Mul, &pick(&plus), &clock);
        let scaled_difference = emit(Gate::Mul, &pick(&minus), &clock);
        let phase = cat(&[&shifted_up, &shifted_down, &scaled_sum, &scaled_difference]);
        let all = cat(&[&core, &sq, &poly, &phase]);
        let decay = emit(Gate::Neg, &all, &all);

        let first = base + nodes.len();
        let mut emit = |gate: Gate, a: &[usize]| {
            nodes.extend(a.iter().map(|&a| (gate, a as u32, a as u32)));
        };
        for gate in [Gate::Sin, Gate::Cos, Gate::Tanh, Gate::Exp, Gate::Log, Gate::Sqrt] {
            emit(gate, &core);
        }
        emit(Gate::Exp, &decay[..core.len()]);
        let width = 7 * core.len();
        for gate in [Gate::Sin, Gate::Cos, Gate::Tanh] {
            emit(gate, &cat(&[&sq, &poly, &up, &down, &phase]));
        }
        emit(Gate::Exp, &cat(&[&sq, &poly, &phase, &decay[core.len()..]]));
        for gate in [Gate::Log, Gate::Sqrt] {
            emit(gate, &cat(&[&radicands, &poly, &absolute]));
        }
        emit(Gate::Recip, &cat(&[&core, &radicands, &poly]));
        emit(Gate::Atan, &cat(&[&core, &poly]));
        emit(Gate::Tan, &core);
        Fork { d, nodes, first, width }
    }

    fn get(d: usize, shared: usize) -> Arc<Fork> {
        type Cache = Mutex<HashMap<(usize, usize), Arc<Fork>>>;
        static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(HashMap::new()));
        let mut cache = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.entry((d, shared)).or_insert_with(|| Arc::new(Fork::new(d, shared))).clone()
    }

    fn len(&self) -> usize {
        self.d + 1 + self.nodes.len()
    }

    fn evaluate(&self, x: &Mat, rows: &[usize]) -> Mat {
        let m = rows.len();
        let mut values = Mat::zeros(self.len(), m);
        values.row_mut(0).fill(1.);
        for i in 0..self.d {
            for (dst, &r) in values.row_mut(i + 1).iter_mut().zip(rows) {
                *dst = x[(r, i)];
            }
        }
        for (k, &(gate, a, b)) in self.nodes.iter().enumerate() {
            let at = self.d + 1 + k;
            let (done, rest) = values.as_mut_slice().split_at_mut(at * m);
            let (a, b) = (&done[a as usize * m..(a as usize + 1) * m], &done[b as usize * m..(b as usize + 1) * m]);
            for ((dst, &a), &b) in rest[..m].iter_mut().zip(a).zip(b) {
                *dst = gate.apply(a, b);
            }
        }
        values
    }
}

type Factor = i64;
type Term = Vec<Factor>;

struct Trace<'a> {
    fork: &'a Fork,
    values: Vec<Option<Vec<f64>>>,
}

impl<'a> Trace<'a> {
    fn new(fork: &'a Fork, x: &Mat, rows: &[usize]) -> Trace<'a> {
        let mut values = vec![None; fork.len()];
        values[0] = Some(vec![1.; rows.len()]);
        for i in 0..fork.d {
            values[i + 1] = Some(rows.iter().map(|&r| x[(r, i)]).collect());
        }
        Trace { fork, values }
    }

    fn ensure(&mut self, node: usize) {
        if self.values[node].is_some() {
            return;
        }
        let (gate, a, b) = self.fork.nodes[node - self.fork.d - 1];
        self.ensure(a as usize);
        self.ensure(b as usize);
        let (a, b) = (self.values[a as usize].as_ref(), self.values[b as usize].as_ref());
        let column = a.into_iter().flatten().zip(b.into_iter().flatten()).map(|(&a, &b)| gate.apply(a, b)).collect();
        self.values[node] = Some(column);
    }

    fn term(&mut self, term: &[Factor], out: &mut [f64]) {
        out.fill(1.);
        for &factor in term {
            let node = factor.unsigned_abs() as usize;
            self.ensure(node);
            let Some(column) = &self.values[node] else { unreachable!("the node was just evaluated") };
            if factor < 0 {
                out.iter_mut().zip(column).for_each(|(o, v)| *o *= 1. / v);
            } else {
                out.iter_mut().zip(column).for_each(|(o, v)| *o *= v);
            }
        }
    }
}

fn symbolic(fork: &Fork, term: &[Factor], symbols: &[Expr], cache: &mut HashMap<usize, Expr>) -> Expr {
    fn node(fork: &Fork, i: usize, symbols: &[Expr], cache: &mut HashMap<usize, Expr>) -> Expr {
        if i == 0 {
            return Expr::one();
        }
        if i <= fork.d {
            return symbols[i - 1].clone();
        }
        if let Some(e) = cache.get(&i) {
            return e.clone();
        }
        let (gate, a, b) = fork.nodes[i - fork.d - 1];
        let a = node(fork, a as usize, symbols, cache);
        let b = node(fork, b as usize, symbols, cache);
        let e = gate.symbolic(&a, &b);
        cache.insert(i, e.clone());
        e
    }
    Expr::product(term.iter().map(|&f| {
        let e = node(fork, f.unsigned_abs() as usize, symbols, cache);
        if f < 0 { e.recip() } else { e }
    }))
}

fn sketch(n: usize, d: usize) -> (Vec<usize>, Mat) {
    let mut rng = Generator::new(10891);
    let m = n.min((2 * d + 15).max(28));
    let rows = rng.choice(n, m, false);
    let probes = Mat::from_vec(m, 4, rng.standard_normal_vec(m * 4));
    (rows, probes)
}

fn support(row: &[f64]) -> usize {
    let peak = row.iter().fold(0f64, |peak, v| crate::support::maximum(peak, v.abs()));
    row.iter().filter(|v| v.abs() > 1e-7 * peak).count()
}

#[inline]
fn inner(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0f64; 4];
    let (xs, x_tail) = a.as_chunks::<4>();
    let (ys, y_tail) = b.as_chunks::<4>();
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..4 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut total = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in x_tail.iter().zip(y_tail) {
        total += x * y;
    }
    total
}

type Support = (Vec<Term>, Vec<Term>);

struct Sketch<'a> {
    fork: &'a Fork,
    f: Mat,
    inv: Mat,
    w: Mat,
    wt: Vec<Vec<f64>>,
    p: Mat,
    yp: Mat,
    weighted: Mat,
    sample: Mat,
    t: Vec<f64>,
}

impl Sketch<'_> {
    fn members(&self) -> usize {
        self.f.rows()
    }

    fn rays(&self, sink: &mut dyn FnMut(Support) -> bool) -> bool {
        let m = self.members();
        let (first, width, d) = (self.fork.first as i64, self.fork.width, self.fork.d);
        let total = 3 * m + d * width;
        let numerator = |k: usize| -> Term {
            if k < m {
                return vec![first + k as i64];
            }
            let (side, branch) = ((k - 3 * m) / width, (k - 3 * m) % width);
            vec![side as i64 + 1, first + branch as i64]
        };
        let denominator = |k: usize| -> Term { vec![(first + (k % m) as i64) * if k < 2 * m { 1 } else { -1 }] };
        let yw: Vec<Vec<f64>> = self.wt.iter().map(|w| w.iter().zip(&self.t).map(|(w, t)| t * w).collect()).collect();
        let mut joined = Mat::zeros(5, total);
        let peak = max(&self.t.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let mut sizes = vec![0.; total];
        for k in 0..m {
            let (f, inv) = (self.f.row(k), self.inv.row(k));
            let size = inner(f, f).sqrt();
            sizes[k] = size;
            sizes[m + k] = peak * size;
            sizes[2 * m + k] = peak * inner(inv, inv).sqrt();
            for a in 0..5 {
                joined[(a, k)] = self.p[(a, k)];
                joined[(a, m + k)] = self.yp[(a, k)];
                joined[(a, 2 * m + k)] = inner(&yw[a], inv);
            }
        }
        for i in 0..d {
            let reach = max(&self.sample.col_iter(i).map(|v| v.abs()).collect::<Vec<_>>());
            for b in 0..width {
                sizes[3 * m + i * width + b] = reach * sizes[b];
                for a in 0..5 {
                    joined[(a, 3 * m + i * width + b)] = self.weighted[(a, i * width + b)];
                }
            }
        }
        let mut signal = joined.row(0).to_vec();
        let (u, v, r, s) = (joined.row(1), joined.row(2), joined.row(3), joined.row(4));
        let size: Vec<f64> = (0..total).map(|k| (u[k].abs() + v[k].abs()).copysign(v[k])).collect();
        for k in 0..total {
            let direct = size[k].abs() + r[k].abs() + s[k].abs() < 1e-9 * signal[k].abs() && signal[k].abs() > 1e-10 * sizes[k];
            if !direct {
                continue;
            }
            if (m..3 * m).contains(&k) {
                let g = if k < 2 * m { self.f.row(k - m) } else { self.inv.row(k - 2 * m) };
                let spread = max(g) - min(g);
                if spread > 1e-10 * max(&g.iter().map(|v| v.abs()).collect::<Vec<_>>()) && sink((Vec::new(), vec![denominator(k)])) {
                    return true;
                }
            } else if sink((vec![numerator(k)], Vec::new())) {
                return true;
            }
        }

        for k in 0..m {
            signal[m + k] = self.f[(k, 0)] - self.f[(k, 1)];
            signal[2 * m + k] = self.inv[(k, 0)] - self.inv[(k, 1)];
        }
        let key: Vec<f64> = (0..total).map(|k| if size[k].abs() > 1e-12 * sizes[k] { u[k] / size[k] } else { f64::NAN }).collect();
        let order = argsort(&key);
        let bank = |k: usize| (m..3 * m).contains(&k);
        for pair in order.windows(2) {
            let (i, j) = (pair[0], pair[1]);
            let near = key[j] - key[i] < 2e-9;
            if !near {
                continue;
            }
            let ratio = size[i] / size[j];
            let delta = (signal[i] - ratio * signal[j]).abs();
            let left = bank(i);
            let mixed = left != bank(j);
            let amplitude = if mixed { size[i].abs() } else { delta };
            let mut good = amplitude > 1e-10 * (size[i].abs() + signal[i].abs());
            for probe in [u, r, s] {
                good &= (probe[i] - ratio * probe[j]).abs() < 2e-7 * amplitude;
            }
            if !good {
                continue;
            }
            if mixed {
                let den = if left { i } else { j };
                let values = if den >= 2 * m { self.inv.row(den % m) } else { self.f.row(den % m) };
                if support(values) < 2 {
                    continue;
                }
            }
            let (mut num, mut den) = (Vec::new(), Vec::new());
            for k in [i, j] {
                if bank(k) { den.push(denominator(k)) } else { num.push(numerator(k)) }
            }
            if !num.is_empty() && !den.is_empty() && den[0][0] < 0 {
                let mut joint = num[0].clone();
                joint.push(-den[0][0]);
                if sink((vec![joint], Vec::new())) {
                    return true;
                }
            }
            if sink((num, den)) {
                return true;
            }
        }
        false
    }

    fn shortlist(&self, bank: &Mat) -> Vec<usize> {
        let size: Vec<f64> = bank.row_iter().map(|r| inner(r, r)).collect();
        let count = self.t.len() as f64;
        let best = |absolute: bool, target: &[f64]| -> Vec<usize> {
            let center = pairwise_sum(target) / count;
            let centered: Vec<f64> = target.iter().map(|v| v - center).collect();
            let mut values = vec![0.; target.len()];
            let score: Vec<f64> = (0..bank.rows())
                .map(|k| {
                    for (dst, v) in values.iter_mut().zip(bank.row(k)) {
                        *dst = if absolute { v.abs() } else { *v };
                    }
                    let total = pairwise_sum(&values);
                    let var = size[k] - total * total / count;
                    let along = inner(&values, &centered);
                    let score = along * along / var;
                    if !score.is_finite() || var <= 1e-12 * size[k] { -1. } else { score }
                })
                .collect();
            let order = argpartition(&score, score.len() - 8);
            order[score.len() - 8..].to_vec()
        };
        let center = median(&self.t);
        let magnitude: Vec<f64> = self.t.iter().map(|v| (v - center).abs()).collect();
        let mut out = best(false, &self.wt[0]);
        out.extend(best(true, &magnitude));
        out.sort_unstable();
        out.dedup();
        out
    }

    fn products(&self, anchors: (&Mat, &[Factor]), members: (&Mat, &[Factor]), p: &Mat, d: usize, sink: &mut dyn FnMut(Support) -> bool) -> bool {
        let (a, ids) = anchors;
        let (f, cols) = members;
        let (anchors, m) = a.shape();
        let members = f.rows();
        let proj = Mat::from_fn(anchors, 5, |r, c| inner(a.row(r), &self.wt[c]));
        let coeff: Vec<[f64; 2]> = (0..anchors).map(|r| if r < d { [0., 0.] } else { [proj[(r, 1)] / proj[(r, 4)], proj[(r, 2)] / proj[(r, 4)]] }).collect();
        let size: Vec<f64> = f.row_iter().map(|r| inner(r, r)).collect();
        let steady = |row: &[f64]| row.iter().all(|v| v.is_finite());
        let tame = |row: &[f64]| row.iter().all(|v| v.abs() <= 1e100);
        let anchor_ok: Vec<bool> = (0..anchors).map(|r| steady(a.row(r)) && coeff[r].iter().all(|c| c.is_finite())).collect();
        let member_ok: Vec<bool> = f.row_iter().map(steady).collect();
        let member_tame: Vec<bool> = f.row_iter().map(tame).collect();
        let mut tests = Mat::zeros(2 * anchors, m);
        let mut anchor_tame = vec![false; anchors];
        for r in (0..anchors).filter(|&r| anchor_ok[r]) {
            for k in 0..2 {
                for (i, dst) in tests.row_mut(2 * r + k).iter_mut().enumerate() {
                    *dst = a[(r, i)] * (self.w[(i, k + 1)] - coeff[r][k] * self.w[(i, 4)]);
                }
            }
            anchor_tame[r] = tame(tests.row(2 * r)) && tame(tests.row(2 * r + 1));
        }
        let mut gentle = std::borrow::Cow::Borrowed(&tests);
        for r in (0..anchors).filter(|&r| anchor_ok[r] && !anchor_tame[r]) {
            gentle.to_mut().row_mut(2 * r).fill(0.);
            gentle.to_mut().row_mut(2 * r + 1).fill(0.);
        }
        let mut transposed = f.t();
        for c in (0..members).filter(|&c| !member_tame[c]) {
            for i in 0..m {
                transposed[(i, c)] = 0.;
            }
        }
        let cross = gentle.matmul(&transposed);
        let mut hits: Vec<(usize, usize)> = Vec::new();
        for r in (0..anchors).filter(|&r| anchor_ok[r]) {
            let scale = norm_plain(a.row(r)) * (1. + (coeff[r][0].abs() + coeff[r][1].abs()));
            let (first, second) = (cross.row(2 * r), cross.row(2 * r + 1));
            for c in (0..members).filter(|&c| member_ok[c]) {
                let (u, v) = if anchor_tame[r] && member_tame[c] {
                    (first[c], second[c])
                } else {
                    (inner(tests.row(2 * r), f.row(c)), inner(tests.row(2 * r + 1), f.row(c)))
                };
                let det = u * (p[(2, c)] - coeff[r][1] * p[(4, c)]) - v * (p[(1, c)] - coeff[r][0] * p[(4, c)]);
                if det.abs() < 1e-11 * scale * size[c] {
                    hits.push((r, c));
                }
            }
        }
        for (r, c) in hits {
            let (anchor, g) = (a.row(r), f.row(c));
            let mut product = [0f64; 5];
            let mut energy = 0.;
            for ((&x, &y), probes) in anchor.iter().zip(g).zip(self.w.row_iter()) {
                let value = x * y;
                energy += value * value;
                for (total, w) in product.iter_mut().zip(probes) {
                    *total += value * w;
                }
            }
            let u = [p[(1, c)] - coeff[r][0] * p[(4, c)], p[(2, c)] - coeff[r][1] * p[(4, c)]];
            let h = [product[1] - coeff[r][0] * product[4], product[2] - coeff[r][1] * product[4]];
            let length = u[0] * u[0] + u[1] * u[1];
            let ratio = if length > 1e-22 * size[c] { (h[0] * u[0] + h[1] * u[1]) / length } else { 0. };
            let mut residual = [0f64; 5];
            for ((&x, &y), probes) in anchor.iter().zip(g).zip(self.w.row_iter()) {
                let value = x * y - ratio * y;
                for (total, w) in residual.iter_mut().zip(probes) {
                    *total += value * w;
                }
            }
            let weight = if r < d { 0. } else { residual[4] / proj[(r, 4)] };
            for (k, e) in residual.iter_mut().enumerate() {
                *e -= weight * proj[(r, k)];
            }
            let strength = residual[0].abs();
            let floor = energy.sqrt() + ratio.abs() * size[c].sqrt();
            let mut rest = 0f64;
            for e in &residual[1..] {
                rest = if e.is_nan() || rest.is_nan() { f64::NAN } else { rest.max(e.abs()) };
            }
            let valid = strength > 1e-10 * floor && rest < 1e-6 * strength;
            if !valid {
                continue;
            }
            let (x, g) = (ids[r], cols[c]);
            let mut num = Vec::with_capacity(3);
            if r >= d {
                num.push(vec![x]);
            }
            num.push(vec![g]);
            num.push(vec![x, g]);
            if sink((num, Vec::new())) {
                return true;
            }
        }
        false
    }

    fn quotients(&self, core: &[usize], sink: &mut dyn FnMut(Support) -> bool) -> bool {
        let m = core.len();
        let (d, width) = (self.fork.d, self.fork.width);
        let first = self.fork.first as i64;
        let ids: Vec<Factor> = core.iter().map(|&c| first + c as i64).collect();
        let sizes: Vec<f64> = core.iter().map(|&c| norm_plain(&[self.p[(1, c)], self.p[(2, c)], self.p[(3, c)], self.p[(4, c)]])).collect();
        let mut signal = Mat::zeros(m, m + d);
        let mut key = Mat::zeros(m, m + d);
        let mut size = Mat::zeros(m, m + d);
        for (g, &cg) in core.iter().enumerate() {
            let chart = Mat::from_fn(4, 2, |r, c| if c == 0 { self.p[(r + 1, cg)] } else { self.yp[(r + 1, cg)] });
            let (q, _) = qr_complete(&chart);
            for j in 0..m + d {
                let mut point = [0f64; 3];
                for r in 0..4 {
                    let entry = if j < m { self.p[(r + 1, core[j])] } else { self.weighted[(r + 1, (j - m) * width + cg)] };
                    for (k, dst) in point.iter_mut().enumerate() {
                        *dst += q[(r, k + 1)] * entry;
                    }
                }
                let [s, u, v] = point;
                let length = (u.abs() + v.abs()).copysign(v);
                signal[(g, j)] = s;
                size[(g, j)] = length;
                key[(g, j)] = u / length;
            }
        }
        for g in 0..m {
            for j in 0..m {
                let s = signal[(g, j)].abs();
                if s > 1e-10 * sizes[j] && size[(g, j)].abs() < 1e-8 * s && sink((vec![vec![ids[j]], vec![ids[g]]], vec![vec![ids[g]]])) {
                    return true;
                }
            }
        }
        for g in 0..m {
            let row = key.row(g);
            let (plain, modulated) = row.split_at(m);
            if !modulated.iter().any(|k| plain.iter().any(|v| (v - k).abs() < 1e-9)) {
                continue;
            }
            let order = argsort(row);
            for pair in order.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                let near = row[b] - row[a] < 1e-9;
                if !near || (a < m) == (b < m) {
                    continue;
                }
                let (j, col) = (a.min(b), a.max(b));
                let ratio = size[(g, j)] / size[(g, col)];
                let delta = (signal[(g, j)] - ratio * signal[(g, col)]).abs();
                if delta > 1e-9 * (size[(g, j)].abs() + signal[(g, j)].abs()) {
                    let x = (col - m + 1) as i64;
                    if sink((vec![vec![ids[j]], vec![ids[g]], vec![x, ids[g]]], vec![vec![ids[g]]])) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn anchored(&self, sink: &mut dyn FnMut(Support) -> bool) -> bool {
        let (first, width, d) = (self.fork.first as i64, self.fork.width, self.fork.d);
        let core: Vec<usize> = (0..width).filter(|&k| support(self.f.row(k)) >= 3 && self.yp[(0, k)].is_finite()).collect();
        if !core.is_empty() {
            let ids: Vec<Factor> = core.iter().map(|&c| first + c as i64).collect();
            let direct = self.f.select_rows(&core);
            let p = self.p.select_cols(&core);
            if self.products((&direct, &ids), (&direct, &ids), &p, 0, sink) || self.quotients(&core, sink) {
                return true;
            }
        }
        let (direct, reverse) = (self.shortlist(&self.f), self.shortlist(&self.inv));
        let mut ids: Vec<Factor> = (1..=d as i64).collect();
        ids.extend(direct.iter().map(|&k| first + k as i64));
        ids.extend(reverse.iter().map(|&k| -(first + k as i64)));
        let m = self.t.len();
        let a = Mat::from_fn(d + direct.len() + reverse.len(), m, |r, i| {
            if r < d {
                self.sample[(i, r)]
            } else if r < d + direct.len() {
                self.f[(direct[r - d], i)]
            } else {
                self.inv[(reverse[r - d - direct.len()], i)]
            }
        });
        let cols: Vec<Factor> = (0..self.members() as i64).map(|k| first + k).collect();
        self.products((&a, &ids), (&self.f, &cols), &self.p, d, sink)
    }
}

fn norm_plain(v: &[f64]) -> f64 {
    inner(v, v).sqrt()
}

fn number(v: f64) -> Expr {
    match limit_denominator(v, 10000) {
        Some(q) if (q.to_f64() - v).abs() <= 2e-11 * v.abs() => Expr::num(Num::Rat(q)),
        _ => Expr::float(v),
    }
}

fn is_polynomial(e: &Expr) -> bool {
    if e.is_constant() {
        return true;
    }
    match e.node() {
        Node::Sym(_) => true,
        Node::Add(args) | Node::Mul(args) => args.iter().all(is_polynomial),
        Node::Pow(base, exponent) => {
            if !exponent.is_constant() {
                false
            } else if base.is_constant() {
                true
            } else {
                is_polynomial(base) && exponent.as_int().is_some_and(|k| k >= 0)
            }
        }
        _ => false,
    }
}

struct Fitter<'a> {
    fork: &'a Fork,
    x: &'a Mat,
    y: &'a [f64],
    shared: usize,
    full: Trace<'a>,
    part: Trace<'a>,
    screen: Option<Screen>,
    floor: f64,
    tol: Vec<f64>,
    basis: Vec<Vec<f64>>,
    balanced: Option<(Mat, Vec<f64>)>,
}

struct Screen {
    rows: Vec<usize>,
    complement: Mat,
    weight: Vec<f64>,
    y: Vec<f64>,
    rho: f64,
    full: Vec<f64>,
    coordinates: Vec<f64>,
}

#[inline]
fn short_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0., |s, (x, y)| s + x * y)
}

fn orthonormalize(vectors: &mut [f64], len: usize, count: usize) -> usize {
    let mut kept = 0;
    for j in 0..count {
        let (done, rest) = vectors.split_at_mut(kept * len);
        let at = (j - kept) * len;
        let v = &mut rest[at..at + len];
        for _ in 0..2 {
            for q in done.chunks_exact(len) {
                let along = short_dot(q, v);
                v.iter_mut().zip(q).for_each(|(x, y)| *x -= along * y);
            }
        }
        let size = short_dot(v, v).sqrt();
        if size == 0. || !size.is_finite() {
            continue;
        }
        v.iter_mut().for_each(|x| *x /= size);
        if at != 0 {
            let (head, tail) = rest.split_at_mut(at);
            head[..len].copy_from_slice(&tail[..len]);
        }
        kept += 1;
    }
    kept
}

impl<'a> Fitter<'a> {
    fn new(fork: &'a Fork, x: &'a Mat, y: &'a [f64], shared: usize) -> Fitter<'a> {
        let (n, d) = x.shape();
        let all: Vec<usize> = (0..n).collect();
        let magnitude: Vec<f64> = y.iter().map(|v| v.abs()).collect();
        let floor = median(&magnitude);
        let center = median(y);
        let deviation: Vec<f64> = y.iter().map(|v| (v - center).abs()).collect();
        let typical = median(&deviation);
        let tol: Vec<f64> = deviation.iter().zip(y).map(|(dev, v)| 2e-10 * (dev + typical) + 1e-14 * v.abs()).collect();
        let mut basis = vec![vec![1.; n]];
        basis.extend((0..d).map(|i| x.col(i)));
        basis.extend((0..d).map(|i| x.col_iter(i).map(|v| v * v).collect()));
        let balance = |i: usize| if floor != 0. { 1. / magnitude[i].max(floor) } else { 1. };
        let count = n.min(basis.len() + 16);
        let ratio = |i: usize| if y[i] != 0. { tol[i] / y[i].abs() } else { f64::INFINITY };
        let mut rows: Vec<usize> = (0..n).collect();
        rows.sort_by(|&a, &b| ratio(a).total_cmp(&ratio(b)));
        rows.truncate(count);
        rows.sort_unstable();
        let rho = rows.iter().map(|&i| ratio(i)).fold(0., f64::max);
        let weight: Vec<f64> = rows.iter().map(|&i| balance(i)).collect();
        let design = Mat::from_fn(count, basis.len(), |r, c| weight[r] * basis[c][rows[r]]);
        let screen = (design.is_finite() && rho.is_finite() && count > basis.len()).then(|| {
            let q = qr_complete(&design).0;
            let complement = Mat::from_fn(count - basis.len(), count, |k, i| q[(i, basis.len() + k)]);
            Screen { complement, y: rows.iter().map(|&i| y[i]).collect(), weight, rows: rows.clone(), rho, full: Vec::new(), coordinates: Vec::new() }
        });
        Fitter { fork, x, y, shared, full: Trace::new(fork, x, &all), part: Trace::new(fork, x, &rows), screen, floor, tol, basis, balanced: None }
    }

    fn plausible(&mut self, num: &[Term], den: &[Term]) -> bool {
        let Some(screen) = &mut self.screen else { return true };
        let m = screen.rows.len();
        let room = screen.complement.rows();
        let (above, below) = (num.len(), 1 + den.len());
        if room < above + below + 8 {
            return true;
        }
        screen.full.resize((below + above) * m, 0.);
        for (k, column) in screen.full.chunks_exact_mut(m).enumerate() {
            let term: &[Factor] = match k {
                0 => &[],
                k if k < below => &den[k - 1],
                k => &num[k - below],
            };
            self.part.term(term, column);
            for (i, v) in column.iter_mut().enumerate() {
                *v *= if k < below { screen.weight[i] * screen.y[i] } else { screen.weight[i] };
            }
            if !column.iter().all(|v| v.is_finite()) {
                return true;
            }
        }
        let (denominator, numerator) = screen.full.split_at_mut(below * m);
        let kept = orthonormalize(denominator, m, below);
        if kept == 0 {
            return true;
        }
        screen.coordinates.resize((above + kept) * room, 0.);
        let (lead, trail) = screen.coordinates.split_at_mut(above * room);
        for (source, target) in [(&*numerator, &mut *lead), (&denominator[..kept * m], &mut *trail)] {
            for (column, dst) in source.chunks_exact(m).zip(target.chunks_exact_mut(room)) {
                for (d, direction) in dst.iter_mut().zip(screen.complement.row_iter()) {
                    *d = short_dot(direction, column);
                }
            }
        }
        let leading = orthonormalize(lead, room, above);
        for v in trail.chunks_exact_mut(room) {
            for _ in 0..2 {
                for q in lead[..leading * room].chunks_exact(room) {
                    let along = short_dot(q, v);
                    v.iter_mut().zip(q).for_each(|(x, y)| *x -= along * y);
                }
            }
        }
        let mut r = [[0f64; 4]; 4];
        if kept > 4 {
            return true;
        }
        for j in 0..kept {
            let (done, rest) = trail.split_at_mut(j * room);
            let v = &mut rest[..room];
            for (i, q) in done.chunks_exact(room).enumerate() {
                r[i][j] = short_dot(q, v);
                let along = r[i][j];
                v.iter_mut().zip(q).for_each(|(x, y)| *x -= along * y);
            }
            r[j][j] = short_dot(v, v).sqrt();
            if r[j][j] == 0. || !r[j][j].is_finite() {
                return true;
            }
            let size = r[j][j];
            v.iter_mut().for_each(|x| *x /= size);
        }
        let mut inverse = [[0f64; 4]; 4];
        let mut total = 0.;
        for j in 0..kept {
            inverse[j][j] = 1. / r[j][j];
            for i in (0..j).rev() {
                let mut sum = 0.;
                for k in i + 1..=j {
                    sum += r[i][k] * inverse[k][j];
                }
                inverse[i][j] = -sum / r[i][i];
            }
            for row in inverse.iter().take(j + 1) {
                total += row[j] * row[j];
            }
        }
        let sine = 1. / total.sqrt();
        let apart = sine > 10. * screen.rho + 1e-12;
        !apart
    }

    fn fit(&mut self, num: &[Term], den: &[Term]) -> Option<Expr> {
        if !self.plausible(num, den) {
            return None;
        }
        let (n, d) = self.x.shape();
        let y = self.y;
        let width = 1 + 2 * d;
        let constant: Term = Vec::new();
        let extras: Vec<&Term> = num.iter().chain(std::iter::once(&constant)).chain(den).collect();
        let terms = width + extras.len();
        let cut = width + num.len();
        let (bypass, lengths) = self.balanced.get_or_insert_with(|| {
            let mut bypass = Mat::zeros(width, n);
            let mut lengths = Vec::with_capacity(width);
            for (k, column) in self.basis.iter().enumerate() {
                let row = bypass.row_mut(k);
                row.copy_from_slice(column);
                if self.floor != 0. {
                    row.iter_mut().zip(y).for_each(|(v, y)| *v /= y.abs().max(self.floor));
                }
                let s = norm_plain(row);
                lengths.push(s);
                row.iter_mut().for_each(|v| *v /= s);
            }
            (bypass, lengths)
        });
        let mut raw = Mat::zeros(extras.len(), n);
        for (k, term) in extras.iter().enumerate() {
            self.full.term(term, raw.row_mut(k));
        }
        let mut mat = raw.clone();
        for k in 0..extras.len() {
            let row = mat.row_mut(k);
            if self.floor != 0. {
                row.iter_mut().zip(y).for_each(|(v, y)| *v /= y.abs().max(self.floor));
            }
            if k >= num.len() {
                row.iter_mut().zip(y).for_each(|(v, y)| *v *= -y);
            }
        }
        let norms: Vec<f64> = lengths.iter().copied().chain(mat.row_iter().map(norm_plain)).collect();
        if !norms.iter().all(|v| v.is_finite()) || norms[terms - 1] == 0. {
            return None;
        }
        for (k, &s) in norms[width..].iter().enumerate() {
            mat.row_mut(k).iter_mut().for_each(|v| *v /= s);
        }
        let mut active: Vec<usize> = (0..terms - 1).filter(|&k| norms[k] != 0.).collect();
        let columns: Vec<&[f64]> = bypass.row_iter().chain(mat.row_iter()).collect();
        let rhs: Vec<f64> = columns[terms - 1].iter().map(|v| -v).collect();
        let solve = |active: &[usize]| -> Option<Vec<f64>> {
            if *active.first()? >= cut || (den.is_empty() && *active.last()? < width) {
                return None;
            }
            let design = Mat::from_fn(n, active.len(), |i, j| columns[active[j]][i]);
            Some(lstsq(&design, &rhs, Some(1e-12)).ok()?.x)
        };
        let mut weights = solve(&active)?;
        if !weights.iter().all(|w| w.abs() > 1e-11) {
            active = active.iter().zip(&weights).filter(|(_, w)| w.abs() > 1e-11).map(|(&k, _)| k).collect();
            weights = solve(&active)?;
        }
        let mut idx = active;
        idx.push(terms - 1);
        weights.push(1.);
        let coeff: Vec<f64> = weights.iter().zip(&idx).map(|(w, &k)| w * (norms[terms - 1] / norms[k])).collect();
        if !coeff.iter().all(|c| c.is_finite()) {
            return None;
        }
        let split = idx.iter().filter(|&&k| k < cut).count();
        let mut numbers: Vec<Expr> = coeff.iter().map(|&c| number(c)).collect();
        for attempt in 0..2 {
            let values: Vec<f64> = numbers.iter().map(|e| e.to_f64()).collect();
            let combine = |range: std::ops::Range<usize>| -> Vec<f64> {
                let mut total = vec![0.; n];
                for k in range {
                    let id = idx[k];
                    let column = if id < width { &self.basis[id][..] } else { raw.row(id - width) };
                    total.iter_mut().zip(column).for_each(|(t, v)| *t += values[k] * v);
                }
                total
            };
            let (top, bottom) = (combine(0..split), combine(split..idx.len()));
            if (0..n).all(|i| (top[i] / bottom[i] - y[i]).abs() <= self.tol[i]) {
                let symbols = Expr::inputs(d);
                let mut cache = HashMap::new();
                let term = |k: usize| -> Expr {
                    if k == 0 {
                        Expr::one()
                    } else if k <= d {
                        symbols[k - 1].clone()
                    } else {
                        &symbols[k - d - 1] * &symbols[k - d - 1]
                    }
                };
                let pieces: Vec<Expr> = idx
                    .iter()
                    .zip(&numbers)
                    .map(|(&k, c)| {
                        let factor = if k < width { term(k) } else { symbolic(self.fork, extras[k - width], &symbols, &mut cache) };
                        c * &factor
                    })
                    .collect();
                let expr = &Expr::sum(pieces[..split].iter().cloned()) / &Expr::sum(pieces[split..].iter().cloned());
                return (expr.inputs_used().contains(&self.shared) && !is_polynomial(&expr)).then_some(expr);
            }
            if attempt == 0 {
                numbers = coeff.iter().map(|&c| if c != 1. { Expr::float(c) } else { Expr::one() }).collect();
            }
        }
        None
    }
}

pub(crate) fn finish(x: &Mat, y: &[f64], shared: isize) -> Option<Expr> {
    let (n, d) = x.shape();
    if n != y.len() {
        return None;
    }
    if d < 2 || !(-(d as isize) <= shared && shared < d as isize) || n < 2 * d + 6 || !x.is_finite() || !y.iter().all(|v| v.is_finite()) || min(y) == max(y) {
        return None;
    }
    let shared = shared.rem_euclid(d as isize) as usize;
    let (rows, probes) = sketch(n, d);
    let m = rows.len();
    let sample = x.select_rows(&rows);
    let t: Vec<f64> = rows.iter().map(|&r| y[r]).collect();
    let column = sample.col(shared);
    if max(&column) - min(&column) == 0. {
        return None;
    }
    let fork = Fork::get(d, shared);
    let design = Mat::from_fn(m, 2 * d + 6, |i, j| match j {
        0 => 1.,
        j if j <= d => sample[(i, j - 1)],
        j if j <= 2 * d => sample[(i, j - d - 1)] * sample[(i, j - d - 1)],
        j if j == 2 * d + 1 => t[i],
        j => probes[(i, j - 2 * d - 2)],
    });
    let (q, r) = qr(&design);
    let center = pairwise_sum(&t) / m as f64;
    let centered: Vec<f64> = t.iter().map(|v| v - center).collect();
    if r[(2 * d + 1, 2 * d + 1)].abs() <= 1e-13 * norm(&centered) {
        return None;
    }
    let w = Mat::from_fn(m, 5, |i, j| q[(i, 2 * d + 1 + j)]);
    let wt: Vec<Vec<f64>> = (0..5).map(|j| w.col(j)).collect();
    let values = fork.evaluate(&sample, &(0..m).collect::<Vec<_>>());
    let f = values.slice_rows(fork.first, fork.len());
    let inv = f.map(|v| 1. / v);
    let members = f.rows();
    let yw: Vec<Vec<f64>> = wt.iter().map(|w| w.iter().zip(&t).map(|(w, t)| t * w).collect()).collect();
    let p = Mat::from_fn(5, members, |a, k| inner(&wt[a], f.row(k)));
    let yp = Mat::from_fn(5, members, |a, k| inner(&yw[a], f.row(k)));
    let mut side = vec![0.; m];
    let mut weighted = Mat::zeros(5, d * fork.width);
    for a in 0..5 {
        for i in 0..d {
            for (r, dst) in side.iter_mut().enumerate() {
                *dst = wt[a][r] * sample[(r, i)];
            }
            for b in 0..fork.width {
                weighted[(a, i * fork.width + b)] = inner(&side, f.row(b));
            }
        }
    }
    let sketch = Sketch { fork: &fork, f, inv, w, wt, p, yp, weighted, sample, t };
    let mut fitter = None;
    let mut found = None;
    let mut try_fit = |(num, den): Support| {
        let fitter = fitter.get_or_insert_with(|| Fitter::new(&fork, x, y, shared));
        found = fitter.fit(&num, &den);
        found.is_some()
    };
    if sketch.rays(&mut try_fit) || sketch.anchored(&mut try_fit) {
        return found;
    }
    None
}
