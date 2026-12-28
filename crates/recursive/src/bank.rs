use std::f64::consts::PI;

use eqfind_core::iter::{combinations, product};
use eqfind_core::linalg::{all_finite, argsort, dot, norm, qr};
use eqfind_core::{Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::factor::{Sink, monomial, product_fit, sample_rows};

const SKETCH: usize = 5;

#[derive(Clone, Copy, Debug)]
enum Scale {
    One,
    Half,
    Two,
    TwoPi,
    InvTwoPi,
    Third,
    PiSquared,
}

impl Scale {
    fn value(self) -> f64 {
        match self {
            Scale::One => 1.,
            Scale::Half => 0.5,
            Scale::Two => 2.,
            Scale::TwoPi => 2. * PI,
            Scale::InvTwoPi => 1. / (2. * PI),
            Scale::Third => 1. / 3.,
            Scale::PiSquared => PI * PI,
        }
    }

    fn expr(self) -> Expr {
        match self {
            Scale::One => Expr::one(),
            Scale::Half => Expr::half(),
            Scale::Two => Expr::int(2),
            Scale::TwoPi => Expr::int(2) * Expr::pi(),
            Scale::InvTwoPi => (Expr::int(2) * Expr::pi()).recip(),
            Scale::Third => Expr::rat(1, 3),
            Scale::PiSquared => Expr::pi().powi(2),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Raw,
    Coordinate,
    Sin(Scale),
    Cos(Scale),
    Expm1(Scale),
    Cosh,
    Tanh,
    Log,
    ExpPow(i32),
    OnePlus(i8, Scale, i32),
}

impl Kind {
    fn fill(self, z: &[f64], out: &mut [f64]) {
        macro_rules! each {
            (|$v:ident| $f:expr) => {
                for (o, &$v) in out.iter_mut().zip(z) {
                    *o = $f;
                }
            };
        }
        match self {
            Kind::Raw => out.copy_from_slice(z),
            Kind::Coordinate => each!(|v| v.abs().ln()),
            Kind::Sin(s) => {
                let s = s.value();
                each!(|v| (s * v).sin().abs().ln())
            }
            Kind::Cos(s) => {
                let s = s.value();
                each!(|v| (s * v).cos().abs().ln())
            }
            Kind::Expm1(s) => {
                let s = s.value();
                each!(|v| (s * v).exp_m1().abs().ln())
            }
            Kind::Cosh => each!(|v| v.cosh().abs().ln()),
            Kind::Tanh => each!(|v| v.tanh().abs().ln()),
            Kind::Log => each!(|v| v.ln().abs().ln()),
            Kind::ExpPow(p) => each!(|v| v.powi(p)),
            Kind::OnePlus(sign, s, p) => {
                let c = f64::from(sign) * s.value();
                each!(|v| (1. + c * v.powi(p)).abs().ln())
            }
        }
    }

    fn expr(self, e: Expr) -> Expr {
        match self {
            Kind::Raw | Kind::Coordinate => e,
            Kind::Sin(s) => (s.expr() * e).sin(),
            Kind::Cos(s) => (s.expr() * e).cos(),
            Kind::Expm1(s) => (s.expr() * e).exp() - 1,
            Kind::Cosh => e.cosh(),
            Kind::Tanh => e.tanh(),
            Kind::Log => e.log(),
            Kind::ExpPow(p) => e.powi(i64::from(p)).exp(),
            Kind::OnePlus(sign, s, p) => 1 + Expr::int(i128::from(sign)) * s.expr() * e.powi(i64::from(p)),
        }
    }
}

fn kinds(wide: bool) -> Vec<Kind> {
    use Scale::*;
    if wide {
        return vec![
            Kind::OnePlus(1, One, 1),
            Kind::OnePlus(-1, One, 1),
            Kind::OnePlus(-1, One, 2),
            Kind::ExpPow(1),
            Kind::Sin(One),
            Kind::Cos(One),
            Kind::Tanh,
            Kind::Cosh,
            Kind::Expm1(One),
            Kind::Expm1(InvTwoPi),
        ];
    }
    let mut out = vec![Kind::Coordinate];
    for s in [One, Half, Two, TwoPi, InvTwoPi] {
        out.extend([Kind::Sin(s), Kind::Cos(s), Kind::Expm1(s)]);
    }
    out.extend([Kind::Cosh, Kind::Tanh, Kind::Log]);
    for p in [1, 2] {
        out.push(Kind::ExpPow(p));
        for sign in [1, -1] {
            out.extend([One, Half, Third, PiSquared].map(|s| Kind::OnePlus(sign, s, p)));
        }
    }
    out
}

fn monomials(d: usize, wide: bool) -> Vec<Vec<i8>> {
    let mut rows = Vec::new();
    for k in 1..=d.min(if wide { 5 } else { 3 }) {
        for cols in combinations(d, k) {
            for signs in product(&[1i8, -1], k) {
                let mut row = vec![0i8; d];
                for (&i, &s) in cols.iter().zip(&signs) {
                    row[i] = s;
                }
                rows.push(row.clone());
                if wide {
                    for &i in &cols {
                        let mut other = row.clone();
                        other[i] *= 2;
                        rows.push(other);
                    }
                }
            }
        }
    }
    rows
}

enum Batch {
    Monomials(Vec<Vec<i8>>),
    Differences(Option<usize>, i64),
    Modulated { exponents: Vec<Vec<i8>>, free: Vec<usize>, indices: Vec<usize>, cosine: bool, wave: Vec<f64> },
}

struct Probe<'a> {
    x: &'a Mat,
    logx: Vec<Vec<f64>>,
    pairs: Vec<Vec<usize>>,
    symbols: Vec<Expr>,
}

impl Batch {
    fn rows(&self, probe: &Probe) -> usize {
        match self {
            Batch::Monomials(rows) => rows.len(),
            Batch::Differences(..) => probe.pairs.len(),
            Batch::Modulated { exponents, .. } => exponents.len(),
        }
    }

    fn coordinate(&self, probe: &Probe, r: usize, out: &mut [f64]) {
        let x = probe.x;
        match self {
            Batch::Monomials(rows) => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = rows[r].iter().zip(&probe.logx).map(|(&e, l)| f64::from(e) * l[i]).sum::<f64>().exp();
                }
            }
            Batch::Differences(k, sign) => {
                let (a, b) = (probe.pairs[r][0], probe.pairs[r][1]);
                for (i, o) in out.iter_mut().enumerate() {
                    let diff = x[(i, a)] - x[(i, b)];
                    *o = match k {
                        None => diff,
                        Some(k) if *sign == 1 => diff * x[(i, *k)],
                        Some(k) => diff * (1. / x[(i, *k)]),
                    };
                }
            }
            Batch::Modulated { exponents, free, wave, .. } => {
                for (i, o) in out.iter_mut().enumerate() {
                    let envelope = exponents[r].iter().zip(free).map(|(&e, &j)| f64::from(e) * probe.logx[j][i]).sum::<f64>().exp();
                    *o = (1. + envelope * wave[i]).abs().ln();
                }
            }
        }
    }

    fn expr(&self, probe: &Probe, r: usize) -> Expr {
        let symbols = &probe.symbols;
        match self {
            Batch::Monomials(rows) => monomial(symbols, rows[r].iter().map(|&e| i64::from(e))),
            Batch::Differences(k, sign) => {
                let diff = &symbols[probe.pairs[r][0]] - &symbols[probe.pairs[r][1]];
                match k {
                    None => diff,
                    Some(k) => diff * symbols[*k].powi(*sign),
                }
            }
            Batch::Modulated { exponents, free, indices, cosine, .. } => {
                let outside = Expr::product(free.iter().zip(&exponents[r]).filter(|(_, e)| **e != 0).map(|(&i, &e)| symbols[i].powi(i64::from(e))));
                let inside = Expr::product(indices.iter().map(|&i| symbols[i].clone()));
                Expr::one() + outside * if *cosine { inside.cos() } else { inside.sin() }
            }
        }
    }
}

fn batches(probe: &Probe, wide: bool) -> Vec<Batch> {
    let (n, d) = probe.x.shape();
    let mut out: Vec<Batch> = monomials(d, wide).chunks(2048).map(|c| Batch::Monomials(c.to_vec())).collect();
    if !wide {
        if !probe.pairs.is_empty() {
            out.push(Batch::Differences(None, 1));
            for k in 0..d {
                out.extend([Batch::Differences(Some(k), 1), Batch::Differences(Some(k), -1)]);
            }
        }
        return out;
    }
    for k in [1usize, 2] {
        for indices in combinations(d, k) {
            let free: Vec<usize> = (0..d).filter(|i| !indices.contains(i)).collect();
            if free.is_empty() {
                continue;
            }
            let limit = if k == 1 { 4 } else { 2 };
            let exponents: Vec<Vec<i8>> =
                product(&[0i8, 1, -1], free.len()).into_iter().skip(1).filter(|p| p.iter().filter(|e| **e != 0).count() <= limit).collect();
            let argument: Vec<f64> = (0..n).map(|i| indices.iter().map(|&j| probe.x[(i, j)]).product()).collect();
            for cosine in [false, true] {
                let wave = argument.iter().map(|&t| if cosine { t.cos() } else { t.sin() }).collect();
                out.push(Batch::Modulated { exponents: exponents.clone(), free: free.clone(), indices: indices.clone(), cosine, wave });
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
enum Stat {
    Skip,
    Single { along: f64, scale: f64 },
    Pooled { unit: [f64; SKETCH], along: f64 },
}

struct Entry {
    unit: [f64; SKETCH],
    along: f64,
    batch: u32,
    kind: u16,
    row: u32,
}

struct View<'a> {
    probe: Probe<'a>,
    batches: Vec<Batch>,
    direction: Vec<f64>,
    size: f64,
    sketch: Vec<Vec<f64>>,
}

impl<'a> View<'a> {
    fn new(x: &'a Mat, y: &[f64], wide: bool) -> Self {
        let (n, d) = x.shape();
        let design = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)].ln() });
        let (q, _) = qr(&design);
        let response: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
        let back = q.matvec(&q.tmatvec(&response));
        let r: Vec<f64> = response.iter().zip(&back).map(|(a, b)| a - b).collect();
        let size = norm(&r);
        let direction: Vec<f64> = r.iter().map(|v| v / size).collect();
        let basis = Mat::hstack(&[&q, &Mat::from_cols(&[&direction])]);
        let raw = Mat::from_vec(n, SKETCH, Generator::new(42).standard_normal_vec(n * SKETCH));
        let removed = basis.matmul(&basis.t().matmul(&raw));
        let sketch = (0..SKETCH).map(|c| (0..n).map(|i| raw[(i, c)] - removed[(i, c)]).collect()).collect();
        let probe = Probe { x, logx: (0..d).map(|j| x.col_iter(j).map(f64::ln).collect()).collect(), pairs: combinations(d, 2), symbols: Expr::inputs(d) };
        let batches = batches(&probe, wide);
        View { probe, batches, direction, size, sketch }
    }

    fn values(&self, batch: usize, kind: Kind, row: usize) -> Vec<f64> {
        let n = self.direction.len();
        let (mut z, mut v) = (vec![0.; n], vec![0.; n]);
        self.batches[batch].coordinate(&self.probe, row, &mut z);
        kind.fill(&z, &mut v);
        v
    }

    fn stat(&self, v: &[f64], floor: f64) -> Stat {
        if !all_finite(v) {
            return Stat::Skip;
        }
        let mut unit = [0.; SKETCH];
        for (u, s) in unit.iter_mut().zip(&self.sketch) {
            *u = dot(v, s);
        }
        let (length, scale, along) = (norm(&unit), norm(v), dot(v, &self.direction));
        if length <= floor * scale {
            Stat::Single { along, scale }
        } else {
            unit.iter_mut().for_each(|u| *u /= length);
            Stat::Pooled { unit, along: along / length }
        }
    }
}

fn spread(a: &Entry, b: &Entry) -> f64 {
    a.unit.iter().zip(&b.unit).map(|(p, q)| (p.abs() - q.abs()).abs()).fold(0., |m: f64, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) })
}

fn contrast(a: &Entry, b: &Entry) -> f64 {
    let overlap: f64 = a.unit.iter().zip(&b.unit).map(|(p, q)| p * q).sum();
    let orientation = if overlap > 0. {
        1.
    } else if overlap < 0. {
        -1.
    } else {
        overlap
    };
    (a.along - orientation * b.along).abs()
}

fn runs(pool: &[Entry], gap: f64) -> Vec<Vec<usize>> {
    let key: Vec<f64> = pool.iter().map(|e| e.unit[0].abs()).collect();
    let order = argsort(&key);
    order.chunk_by(|&a, &b| key[b] - key[a] < gap).filter(|run| run.len() > 1).map(<[usize]>::to_vec).collect()
}

const SCREEN_ROWS: usize = SKETCH + 4;

pub(crate) fn matches(x: &Mat, y: &[f64], wide: bool, sink: &mut Sink) -> bool {
    let (n, d) = x.shape();
    let full = View::new(x, y, wide);
    if full.size < 1e-10 {
        return false;
    }
    let count = d + 2 + SCREEN_ROWS;
    let rows = sample_rows(n, count.min(n));
    let (few_x, few_y) = (x.select_rows(&rows), rows.iter().map(|&i| y[i]).collect::<Vec<f64>>());
    let few = (2 * count <= n).then(|| View::new(&few_x, &few_y, wide)).filter(|few| few.size > 1e-6 * full.size);

    let per_coordinate = kinds(wide);
    let raw_only = [Kind::Raw];
    let kinds_of = |batch: &Batch| -> &[Kind] { if matches!(batch, Batch::Modulated { .. }) { &raw_only } else { &per_coordinate } };

    const CHUNK: usize = 128;
    let (mut pool, mut open): (Vec<Entry>, Vec<Entry>) = (Vec::new(), Vec::new());
    let (screen, floor) = few.as_ref().map_or((&full, 1e-8), |few| (few, 1e-6));
    for (b, batch) in full.batches.iter().enumerate() {
        let (rows, kinds) = (batch.rows(&full.probe), kinds_of(batch));
        let starts: Vec<usize> = (0..rows).step_by(CHUNK).collect();
        let stats: Vec<Vec<Stat>> = starts
            .par_iter()
            .map(|&start| {
                let len = CHUNK.min(rows - start);
                let width = screen.direction.len();
                let (mut z, mut v) = (vec![0.; width], vec![0.; width]);
                let mut out = vec![Stat::Skip; kinds.len() * len];
                for j in 0..len {
                    screen.batches[b].coordinate(&screen.probe, start + j, &mut z);
                    for (k, kind) in kinds.iter().enumerate() {
                        kind.fill(&z, &mut v);
                        out[k * len + j] = screen.stat(&v, floor);
                    }
                }
                out
            })
            .collect();
        for (k, &kind) in kinds.iter().enumerate() {
            for (chunk, &start) in stats.iter().zip(&starts) {
                let len = chunk.len() / kinds.len();
                for j in 0..len {
                    let row = start + j;
                    let entry = |unit, along| Entry { unit, along, batch: b as u32, kind: k as u16, row: row as u32 };
                    let mut stat = chunk[k * len + j];
                    if few.is_some() {
                        match stat {
                            Stat::Pooled { unit, along } => {
                                open.push(entry(unit, along));
                                continue;
                            }
                            Stat::Single { .. } => stat = full.stat(&full.values(b, kind, row), 1e-8),
                            Stat::Skip => {}
                        }
                    }
                    match stat {
                        Stat::Skip => {}
                        Stat::Single { along, scale } => {
                            if along.abs() > 1e-8 * scale {
                                let values = full.values(b, kind, row);
                                if product_fit(x, y, &[(&values, kind.expr(batch.expr(&full.probe, row)))], sink) {
                                    return true;
                                }
                            }
                        }
                        Stat::Pooled { unit, along } => pool.push(entry(unit, along)),
                    }
                }
            }
        }
    }
    let mut kept: Vec<usize> = Vec::new();
    for run in runs(&open, 1e-7) {
        for (at, &i) in run.iter().enumerate() {
            for &j in &run[at + 1..] {
                if !(spread(&open[i], &open[j]) >= 1e-6 || contrast(&open[i], &open[j]) <= 1e-10) {
                    kept.extend([i, j]);
                }
            }
        }
    }
    kept.sort_unstable();
    kept.dedup();
    for i in kept {
        let Entry { batch, kind, row, .. } = open[i];
        let values = full.values(batch as usize, kinds_of(&full.batches[batch as usize])[kind as usize], row as usize);
        if let Stat::Pooled { unit, along } = full.stat(&values, 1e-8) {
            pool.push(Entry { unit, along, batch, kind, row });
        }
    }
    pool.sort_by_key(|e| (e.batch, e.kind, e.row));
    if pool.is_empty() {
        return false;
    }
    let locate = |e: &Entry| {
        let batch = &full.batches[e.batch as usize];
        let kind = kinds_of(batch)[e.kind as usize];
        (full.values(e.batch as usize, kind, e.row as usize), kind.expr(batch.expr(&full.probe, e.row as usize)))
    };
    let related = |a: &Entry, b: &Entry| spread(a, b) < 1e-7 && contrast(a, b) > 1e-8;
    for mut run in runs(&pool, 1e-8) {
        run.sort_unstable();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (at, &i) in run.iter().enumerate() {
            pairs.extend(run[at + 1..].iter().filter(|&&j| related(&pool[i], &pool[j])).map(|&j| (i, j)));
        }
        if pairs.is_empty() {
            continue;
        }
        let factors: FxHashMap<usize, (Vec<f64>, Expr, usize, f64)> = pairs
            .iter()
            .flat_map(|&(i, j)| [i, j])
            .collect::<FxHashSet<usize>>()
            .into_iter()
            .map(|i| {
                let (values, expr) = locate(&pool[i]);
                let (cost, size) = (expr.count_ops(), values.iter().map(|v| v.abs()).sum());
                (i, (values, expr, cost, size))
            })
            .collect();
        let plainness = |&(i, j): &(usize, usize)| (factors[&i].2 + factors[&j].2, factors[&i].3 + factors[&j].3);
        pairs.sort_by(|a, b| {
            let ((cost_a, size_a), (cost_b, size_b)) = (plainness(a), plainness(b));
            cost_a.cmp(&cost_b).then(size_a.total_cmp(&size_b)).then(a.cmp(b))
        });
        for (i, j) in pairs {
            let ((u, f, ..), (v, g, ..)) = (&factors[&i], &factors[&j]);
            if product_fit(x, y, &[(u, f.clone()), (v, g.clone())], sink) {
                return true;
            }
        }
    }
    false
}
