use std::f64::consts::{PI, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{lstsq, median};
use eqfind_core::{Columns, Expr, Mat};
use rustc_hash::FxHashMap;

const ONE: usize = usize::MAX;

fn axis(row: &[f64], i: usize) -> f64 {
    if i == ONE { 1. } else { row[i] }
}

fn symbol(i: usize) -> Expr {
    if i == ONE { Expr::one() } else { Expr::sym(i) }
}

#[derive(Clone, Copy)]
struct Product(usize, usize);

impl Product {
    fn value(self, row: &[f64]) -> f64 {
        axis(row, self.0) * axis(row, self.1)
    }

    fn expr(self) -> Expr {
        symbol(self.0) * symbol(self.1)
    }
}

fn products(d: usize) -> Vec<Product> {
    let mut list = vec![Product(ONE, ONE)];
    for i in 0..d {
        list.push(Product(i, ONE));
        list.extend((0..=i).map(|j| Product(i, j)));
    }
    list
}

#[derive(Clone, Copy)]
struct Sum {
    first: Product,
    other: usize,
    sign: i64,
}

impl Sum {
    fn value(self, x: &[f64]) -> f64 {
        self.first.value(x) + self.sign as f64 * axis(x, self.other)
    }

    fn expr(self) -> Expr {
        self.first.expr() + self.sign * &symbol(self.other)
    }
}

#[derive(Clone, Copy)]
struct Mode {
    sine: bool,
    sign: i64,
}

const MODES: [Mode; 4] = [Mode { sine: false, sign: 1 }, Mode { sine: false, sign: -1 }, Mode { sine: true, sign: 1 }, Mode { sine: true, sign: -1 }];

impl Mode {
    fn angles(self, y: f64) -> [f64; 2] {
        let t = self.sign as f64 * y.clamp(-1., 1.);
        if self.sine {
            let a = t.asin();
            if a < 0. { [PI - a, TAU + a] } else { [a, PI - a] }
        } else {
            let a = t.acos();
            [a, TAU - a]
        }
    }
}

trait Phase<const N: usize> {
    fn angle(&self, x: &[f64], params: [f64; N]) -> (f64, [f64; N]);
    fn expr(&self, params: [Expr; N]) -> Expr;
}

struct Wave<'a> {
    x: &'a Mat,
    y: &'a [f64],
    values: &'a [f64],
    amplitude: Expr,
    background: Expr,
    full: bool,
}

impl Wave<'_> {
    fn finish<const N: usize>(&self, phase: &impl Phase<N>, mode: Mode, mut rates: [f64; N]) -> Option<Expr> {
        for (i, &v) in self.values.iter().enumerate() {
            let t = phase.angle(self.x.row(i), rates).0;
            if !(t.is_finite() && t * f64::EPSILON <= 1e-8) {
                return None;
            }
            let w = if mode.sine { t.sin() } else { t.cos() };
            if (w - mode.sign as f64 * v).abs() > 1e-4 {
                return None;
            }
        }
        let n = self.x.rows();
        let mut jac = Mat::zeros(n, N);
        let mut residual = vec![0.; n];
        for _ in 0..3 {
            for (i, r) in residual.iter_mut().enumerate() {
                let (t, deriv) = phase.angle(self.x.row(i), rates);
                let (s, c) = t.sin_cos();
                let (w, slope) = if mode.sine { (s, c) } else { (c, -s) };
                *r = mode.sign as f64 * self.values[i] - w;
                for (j, d) in jac.row_mut(i).iter_mut().zip(deriv) {
                    *j = slope * d;
                }
            }
            let fit = lstsq(&jac, &residual, Some(1e-13)).ok()?;
            for (a, delta) in rates.iter_mut().zip(fit.x) {
                *a += delta;
            }
        }
        let cols = Columns::new(self.x);
        let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        let verify = |p| {
            let t = phase.expr(p);
            let wave = if mode.sine { t.sin() } else { t.cos() };
            let law = &self.amplitude * (&self.background + mode.sign * &wave);
            let pred = predict(&law, &cols)?;
            (pred.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) && fvu(&pred, self.y)? <= 1e-22).then_some(law)
        };
        let snap = |v: f64| if v.abs() < 1e-12 { Expr::zero() } else { constant(v) };
        verify(rates.map(snap)).or_else(|| verify(rates.map(Expr::float)))
    }
}

#[derive(Clone, Copy)]
struct Root {
    product: Product,
    slope: usize,
    numerator: Sum,
    divisor: usize,
    inner: Sum,
}

impl Phase<3> for Root {
    fn angle(&self, x: &[f64], [a, b, c]: [f64; 3]) -> (f64, [f64; 3]) {
        let m = self.product.value(x);
        let u = a * x[self.slope] + b;
        let l = self.inner.value(x).sqrt();
        let v = self.numerator.value(x) / axis(x, self.divisor) + c * l;
        let t = (m * u * v).sqrt();
        let k = 0.5 * m / t;
        (t, [k * x[self.slope] * v, k * v, k * u * l])
    }

    fn expr(&self, [a, b, c]: [Expr; 3]) -> Expr {
        let u = a * symbol(self.slope) + b;
        let v = self.numerator.expr() / symbol(self.divisor) + c * self.inner.expr().sqrt();
        (self.product.expr() * u * v).sqrt()
    }
}

fn cross([a, b, c]: [f64; 3], [u, v, w]: [f64; 3]) -> [f64; 3] {
    [b * w - c * v, c * u - a * w, a * v - b * u]
}

impl Root {
    fn fit(&self, wave: &Wave<'_>, ratios: &[f64], roots: &[f64], shift: [f64; 2], interval: [f64; 2]) -> Option<Expr> {
        let mut best = [(f64::INFINITY, 0); 3];
        for (i, &v) in wave.values.iter().enumerate() {
            if v.abs() > 1. - 1e-9 {
                continue;
            }
            let row = wave.x.row(i);
            let x = row[self.slope];
            let dx = (x - shift[0]).abs().max((x - shift[1]).abs());
            let dr = (ratios[i] + interval[0]).abs().max((ratios[i] + interval[1]).abs());
            let weight = self.product.value(row).abs() * dx * dr * roots[i];
            if weight > 0. && weight < best[2].0 {
                best[2] = (weight, i);
                if best[1].0 > weight {
                    best.swap(1, 2);
                }
                if best[0].0 > weight {
                    best.swap(0, 1);
                }
            }
        }
        if !best[2].0.is_finite() {
            return None;
        }
        let ids = best.map(|p| p.1);
        let x = ids.map(|i| wave.x[(i, self.slope)]);
        let r = ids.map(|i| ratios[i]);
        let scale = ids.map(|i| 1. / (self.product.value(wave.x.row(i)) * roots[i]));
        let w = cross(x, [1.; 3]);
        let k = (0..3).max_by(|&i, &j| w[i].abs().total_cmp(&w[j].abs()))?;
        let (p, q) = ((k + 1) % 3, (k + 2) % 3);
        let turns = if wave.full { 4 } else { 2 };
        for mode in MODES {
            let lifts: [[f64; 4]; 3] = std::array::from_fn(|j| {
                let pair = mode.angles(wave.values[ids[j]]);
                std::array::from_fn(|i| (pair[i % 2] + TAU * (i / 2) as f64).powi(2) * scale[j])
            });
            for &z0 in &lifts[0][..turns] {
                for &z1 in &lifts[1][..turns] {
                    for &z2 in &lifts[2][..turns] {
                        let z = [z0, z1, z2];
                        let (u, v, t) = (z0 * w[0], z1 * w[1], z2 * w[2]);
                        let a = u + v + t;
                        let b = u * (r[1] + r[2]) + v * (r[0] + r[2]) + t * (r[0] + r[1]);
                        let d = u * r[1] * r[2] + v * r[0] * r[2] + t * r[0] * r[1];
                        let disc = b * b - 4. * a * d;
                        if disc < 0. {
                            continue;
                        }
                        let h = -0.5 * (b + disc.sqrt().copysign(b));
                        for c in [h / a, d / h] {
                            if !(c > interval[0] && c < interval[1]) {
                                continue;
                            }
                            let s = z[p] / (r[p] + c);
                            let slope = (s - z[q] / (r[q] + c)) / w[k];
                            let threshold = x[p] - s / slope;
                            if !(threshold > shift[0] && threshold < shift[1]) {
                                continue;
                            }
                            if let Some(law) = wave.finish(self, mode, [slope, s - slope * x[p], c]) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

struct Signs {
    all: u128,
    index: FxHashMap<u128, usize>,
    links: Vec<(Product, usize, [f64; 2], Option<usize>)>,
}

impl Signs {
    fn new(x: &Mat, factors: &[Product]) -> Self {
        let n = x.rows();
        let all = u128::MAX >> (128 - n);
        let capacity = n * x.cols() * factors.len();
        let mut index = FxHashMap::with_capacity_and_hasher(capacity, Default::default());
        let mut links = Vec::with_capacity(capacity);
        let mut order: Vec<_> = (0..n).collect();
        let parity: Vec<_> = factors.iter().map(|m| (0..n).fold(0u128, |mask, r| mask | (u128::from(m.value(x.row(r)) < 0.) << r))).collect();
        for j in 0..x.cols() {
            order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
            let negative = x.col_iter(j).filter(|v| *v < 0.).count();
            let mut prefix = 0u128;
            for (k, pair) in order.windows(2).enumerate() {
                prefix |= 1 << pair[0];
                if k < 2 || k + 4 > n || negative.abs_diff(k + 1) < 2 || x[(pair[0], j)] == x[(pair[1], j)] {
                    continue;
                }
                for (&factor, &bits) in factors.iter().zip(&parity) {
                    let mask = bits ^ prefix;
                    let count = mask.count_ones() as usize;
                    if (3..=n - 3).contains(&count) {
                        let next = index.insert(mask.min(mask ^ all), links.len());
                        links.push((factor, j, [x[(pair[0], j)], x[(pair[1], j)]], next));
                    }
                }
            }
        }
        Self { all, index, links }
    }
}

fn roots(wave: &Wave<'_>, factors: &[Product]) -> Option<Expr> {
    let x = wave.x;
    let (n, d) = x.shape();
    let mut inner = Vec::new();
    if !(0..d).any(|i| x.col_iter(i).any(|v| v < 0.) && x.col_iter(i).any(|v| v > 0.)) {
        return None;
    }
    for &first in &factors[1..] {
        let low = (0..n).map(|r| first.value(x.row(r))).fold(f64::INFINITY, f64::min);
        for j in 0..d {
            if first.0 == j || first.1 == j {
                continue;
            }
            for sign in [-1, 1] {
                if sign > 0 && first.1 == ONE && first.0 < j {
                    continue;
                }
                let form = Sum { first, other: j, sign };
                if x.col_iter(j).any(|v| low + sign as f64 * v < 0.) && (0..n).all(|r| form.value(x.row(r)) > 0.) {
                    let mut forbidden = 0;
                    for r in 0..n {
                        let u = first.value(x.row(r));
                        forbidden += x.col_iter(j).filter(|v| u + sign as f64 * v < 0.).count();
                    }
                    if forbidden >= 4 * n {
                        inner.push((forbidden, form));
                    }
                }
            }
        }
    }
    if inner.is_empty() {
        return None;
    }
    inner.sort_unstable_by_key(|(count, _)| std::cmp::Reverse(*count));
    let signs = Signs::new(x, factors);
    let mut ratios = vec![0.; n];
    let mut order: Vec<_> = (0..n).collect();
    let mut denominators = vec![0.; n];
    let mut numerators = Vec::new();
    for &first in &factors[1..] {
        numerators.push(Sum { first, other: ONE, sign: 0 });
        for other in (0..d).chain([ONE]) {
            if first.1 == ONE && other <= first.0 {
                continue;
            }
            for sign in [1, -1] {
                numerators.push(Sum { first, other, sign });
            }
        }
    }
    for (_, inner) in inner.into_iter().take(if wave.full { 4 } else { 2 }) {
        let roots: Vec<_> = (0..n).map(|i| inner.value(x.row(i)).sqrt()).collect();
        for divisor in (0..d).chain([ONE]) {
            for (i, v) in denominators.iter_mut().enumerate() {
                *v = 1. / (roots[i] * axis(x.row(i), divisor));
            }
            if denominators.iter().any(|v| !v.is_finite()) {
                continue;
            }
            for &numerator in &numerators {
                for (i, v) in ratios.iter_mut().enumerate() {
                    *v = numerator.value(x.row(i)) * denominators[i];
                }
                order.sort_unstable_by(|&a, &b| ratios[a].total_cmp(&ratios[b]));
                let negative = order.partition_point(|&i| ratios[i] < 0.);
                let mut mask = 0u128;
                for (k, pair) in order.windows(2).enumerate() {
                    mask |= 1 << pair[0];
                    if k < 2 || k + 4 > n || ratios[pair[0]] == ratios[pair[1]] {
                        continue;
                    }
                    let interval = [-ratios[pair[1]], -ratios[pair[0]]];
                    if negative.abs_diff(k + 1) < 2 && ![-1., 1.].iter().any(|&v| interval[0] < v && v < interval[1]) {
                        continue;
                    }
                    let mut link = signs.index.get(&mask.min(signs.all ^ mask)).copied();
                    while let Some(id) = link {
                        let (product, slope, shift, next) = signs.links[id];
                        link = next;
                        let phase = Root { product, slope, numerator, divisor, inner };
                        if let Some(law) = phase.fit(wave, &ratios, &roots, shift, interval) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64], full: bool) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(32..=128).contains(&n) || !(2..=8).contains(&d) || n != y.len() {
        return None;
    }
    let mut scaled = vec![0.; n];
    let mut values = vec![0.; n];
    let mut factors = None;
    for envelope in (0..d).chain([ONE]) {
        let powers: &[i64] = if envelope == ONE { &[0] } else { &[-1, 2, -2, 1] };
        for &power in powers {
            for (i, v) in scaled.iter_mut().enumerate() {
                let z = axis(x.row(i), envelope);
                *v = match power {
                    -1 => y[i] * z.sqrt(),
                    1 => y[i] / z.sqrt(),
                    2 => y[i] / z,
                    -2 => y[i] * z,
                    _ => y[i],
                };
            }
            if !scaled.iter().all(|v| v.is_finite()) {
                continue;
            }
            let mut probe = |first: Product, a: i64, second: usize, b: i64| {
                let mut edges = 0;
                let (mut lo, mut hi) = (1f64, -1f64);
                for (i, w) in values.iter_mut().enumerate() {
                    let row = x.row(i);
                    *w = scaled[i] - (a as f64 * first.value(row) + b as f64 * axis(row, second));
                    if !(w.abs() <= 1. + 1e-10) {
                        return None;
                    }
                    edges += usize::from(w.abs() >= 0.95);
                    lo = lo.min(*w);
                    hi = hi.max(*w);
                }
                if hi - lo < 1.5 {
                    return None;
                }
                let mut bins = [0usize; 12];
                for &w in &values {
                    bins[(((w + 1.) * 6.) as usize).min(11)] += 1;
                }
                let positive = values.iter().filter(|&&w| w > 0.).count();
                let peaked = bins[1..11].iter().any(|&b| 5 * b >= n) || positive.min(n - positive) * 4 <= n;
                if edges * 9 < n && !peaked {
                    return None;
                }
                let wave = Wave {
                    x,
                    y,
                    full,
                    values: &values,
                    amplitude: symbol(envelope).powr(power.into(), 2),
                    background: a * &first.expr() + b * &symbol(second),
                };
                let factors = factors.get_or_insert_with(|| products(d));
                if peaked && let Some(law) = exponential(&wave, factors) {
                    return Some(law);
                }
                if edges * 9 >= n && edges * 4 < 3 * n {
                    return roots(&wave, factors);
                }
                None
            };
            if let Some(law) = probe(Product(ONE, ONE), 0, ONE, 0) {
                return Some(law);
            }
            for i in 0..d {
                for a in [-1, 1] {
                    for j in [ONE, i] {
                        if let Some(law) = probe(Product(i, j), a, ONE, 0) {
                            return Some(law);
                        }
                    }
                    for j in 0..i {
                        for b in [-1, 1] {
                            if let Some(law) = probe(Product(i, ONE), a, j, b) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Exponential {
    m: Product,
    u: usize,
    v: (usize, usize),
    h: Product,
    extra: usize,
}

impl Exponential {
    fn features(&self, x: &[f64]) -> [f64; 4] {
        let m = self.m.value(x);
        let h = self.h.value(x) * axis(x, self.extra);
        let u = m * x[self.u];
        let v = m * x[self.v.0] / axis(x, self.v.1);
        [u, v, u * h, v * h]
    }

    fn fit(&self, wave: &Wave<'_>, mode: Mode, rows: [usize; 6], z: [f64; 6]) -> Option<Expr> {
        let mut matrix = Mat::zeros(6, 5);
        for (i, r) in rows.into_iter().enumerate() {
            matrix.row_mut(i)[..4].copy_from_slice(&self.features(wave.x.row(r)));
            matrix[(i, 4)] = 1.;
        }
        let fit = lstsq(&matrix, &z, Some(1e-12)).ok()?;
        if fit.rank != 5 {
            return None;
        }
        let [a, b, c, d, offset]: [f64; 5] = fit.x.try_into().ok()?;
        wave.finish(self, mode, [a, b, c, d, offset.exp()])
    }
}

impl Phase<5> for Exponential {
    fn angle(&self, x: &[f64], [a, b, c, d, k]: [f64; 5]) -> (f64, [f64; 5]) {
        let [u, v, uh, vh] = self.features(x);
        let e = (a * u + b * v + c * uh + d * vh).exp();
        let t = k * e;
        (t, [u * t, v * t, uh * t, vh * t, e])
    }

    fn expr(&self, [a, b, c, d, k]: [Expr; 5]) -> Expr {
        let h = self.h.expr() * symbol(self.extra);
        let u = symbol(self.u) * (a + c * &h);
        let v = symbol(self.v.0) / symbol(self.v.1) * (b + d * h);
        k * (self.m.expr() * (u + v)).exp()
    }
}

type Trace = [f64; 6];

fn plane(f: Trace, h: Trace, slope: [f64; 4]) -> Trace {
    let project = |x: Trace| -> [f64; 4] { std::array::from_fn(|i| (x[i + 1] - x[0]) - slope[i] * (x[5] - x[0])) };
    let u = project(f);
    let v = project(std::array::from_fn(|i| f[i] * h[i]));
    let det = |i: usize, j: usize| u[i] * v[j] - v[i] * u[j];
    let p = [det(0, 1), det(0, 2), det(0, 3), det(1, 2), det(1, 3), det(2, 3)];
    let inv_norm = p.iter().map(|t| t.abs()).sum::<f64>().recip();
    p.map(|t| t * inv_norm)
}

fn intersect(wave: &Wave<'_>, factors: &[Product], mode: Mode, rows: [usize; 6]) -> Option<Expr> {
    let d = wave.x.cols();
    let z = rows.map(|i| mode.angles(wave.values[i])[0].ln());
    if (z[5] - z[0]).abs() < 1e-4 {
        return None;
    }
    let slope = std::array::from_fn(|i| (z[i + 1] - z[0]) / (z[5] - z[0]));
    let sample = rows.map(|i| wave.x.row(i));
    let mut modifiers = Vec::new();
    for &h in &factors[1..] {
        let mut add = |extra| modifiers.push((h, extra, sample.map(|x| h.value(x) * axis(x, extra))));
        add(ONE);
        if h.1 != ONE {
            add(h.0);
            if h.0 != h.1 {
                add(h.1);
            }
        }
    }
    let mut forms = Vec::with_capacity(d * d);
    let mut planes = vec![[0.; 6]; d];
    let mut budget = 32;
    for &m in factors {
        forms.clear();
        for j in std::iter::once(ONE).chain(0..d) {
            for i in 0..d {
                if i != j {
                    forms.push(((i, j), sample.map(|x| m.value(x) * x[i] / axis(x, j))));
                }
            }
        }
        for &(h, extra, trace) in &modifiers {
            for (dest, f) in planes.iter_mut().zip(&forms) {
                *dest = plane(f.1, trace, slope);
            }
            for &(v, f) in &forms {
                let [a, b, c, e, g, k] = if v.1 == ONE { planes[v.0] } else { plane(f, trace, slope) };
                let count = if v.1 == ONE { v.0 } else { d };
                for (u, &[p, q, r, s, t, w]) in planes[..count].iter().enumerate() {
                    let det = p * k - q * g + r * e + s * c - t * b + w * a;
                    if det.abs() <= 2e-10 {
                        if h.1 == ONE && h.0 == v.1 && u == v.0 {
                            continue;
                        }
                        if budget == 0 {
                            return None;
                        }
                        budget -= 1;
                        let phase = Exponential { m, h, extra, u, v };
                        if let Some(law) = phase.fit(wave, mode, rows, z) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

fn exponential(wave: &Wave<'_>, factors: &[Product]) -> Option<Expr> {
    let n = wave.x.rows();
    let mut size = vec![0.; n];
    for j in 0..wave.x.cols() {
        let scale = wave.x.col_iter(j).map(|v| v * v).sum::<f64>() / n as f64;
        if scale == 0. {
            continue;
        }
        for (s, v) in size.iter_mut().zip(wave.x.col_iter(j)) {
            let t = v * v / scale;
            *s += t + 0.02 / (0.001 + t);
        }
    }
    let sign = if wave.values.iter().sum::<f64>() < 0. { -1 } else { 1 };
    let saturated = wave.values.iter().filter(|&&w| w.abs() >= 1. - 1e-12).count() * 4 > n;
    let mut anchors = Vec::with_capacity(wave.values.len());
    for mut mode in MODES {
        if !wave.full && mode.sign < 0 {
            continue;
        }
        if saturated && (mode.sine || mode.sign < 0) {
            continue;
        }
        mode.sign *= sign;
        anchors.clear();
        for (i, &v) in wave.values.iter().enumerate() {
            let t = mode.angles(v)[0];
            if (0.001..1.3).contains(&t) {
                anchors.push((t, i));
            }
        }
        if anchors.len() < 6 {
            continue;
        }
        anchors.select_nth_unstable_by(5, |a, b| size[a.1].total_cmp(&size[b.1]));
        anchors[..6].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let rows = std::array::from_fn(|i| anchors[i].1);
        if let Some(law) = intersect(wave, factors, mode, rows) {
            return Some(law);
        }
        if wave.full && anchors.len() > 6 {
            anchors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let tail = std::array::from_fn(|i| anchors[i].1);
            if rows == tail {
                continue;
            }
            if let Some(law) = intersect(wave, factors, mode, tail) {
                return Some(law);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(x: &Mat, text: &str) {
        let truth = parse(text).unwrap();
        let y = Columns::new(x).eval(&truth);
        let ids: Vec<_> = (0..x.rows()).filter(|&i| y[i].is_finite()).take(256).collect();
        let train = x.select_rows(&ids[..128]);
        let y: Vec<_> = ids[..128].iter().map(|&i| y[i]).collect();
        let fresh = Columns::new(&x.select_rows(&ids[128..256]));
        let law = propose(&train, &y, false).unwrap_or_else(|| panic!("missed {text}"));
        assert!(fvu(&fresh.eval(&law), &fresh.eval(&truth)).unwrap() <= 1e-22, "{text} -> {law}");
    }

    #[test]
    fn masked_nested_root_transfers_across_turns() {
        let mut data = Generator::new(811).uniform_vec(-6.4, 6.4, 1400 * 7);
        for row in data.chunks_mut(7) {
            row[4] = row[4].abs();
        }
        transfer(&Mat::from_vec(1400, 7, data), "(x3-sin(sqrt(x1*x4*(0.62*x6-1.719)*((x2*x4+x3)/x5+1.175*sqrt(x0-x3)))))/sqrt(x4)");
    }

    #[test]
    fn exponential_planes_transfer_with_shared_coordinates() {
        let mut data = Generator::new(811).uniform_vec(-1.6, 1.6, 256 * 7);
        for row in data.chunks_mut(7) {
            row[5] = row[5].abs() + 0.8;
        }
        let x = Mat::from_vec(256, 7, data);
        for text in [
            "x3**2-cos(1.1217*exp(x2*x0*(0.79*x3-0.53*x4/x5)*(1+0.29*x2**2*x1)))",
            "x6*(x2-x3+cos(exp(x2*x0*(0.84*x3-0.419*(x1+0.51)*x4/x5))))",
            "x1+sin(0.82*exp(x4*x0*(x2*(0.57+0.41*x3)+x1/x5*(0.72-0.18*x3))))",
        ] {
            transfer(&x, text);
        }
    }
}
