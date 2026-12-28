use std::sync::{Arc, LazyLock, Mutex};

use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{mean, pairwise_sum, solve_mat, std};

use crate::algebra::{Arguments, Binary, FUNCTIONS, K, OPS, pairs};

pub(crate) const WIDTH: usize = 73;
const CONTRASTS: usize = 45;
const INFO: usize = 13;
const ROWS: usize = 288;

#[inline]
fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

fn unit(a: &mut [f64], scratch: &mut [f64]) {
    let center = mean(a);
    for (v, s) in a.iter_mut().zip(scratch.iter_mut()) {
        *v -= center;
        *s = *v * *v;
    }
    let size = maximum(mean(&scratch[..a.len()]).sqrt(), 1e-14);
    a.iter_mut().for_each(|v| *v /= size);
}

struct Layout {
    powers: Vec<Vec<usize>>,
    deriv: Vec<Vec<(usize, usize, f64)>>,
    mask: Vec<Vec<bool>>,
    terms: usize,
}

impl Layout {
    fn new(d: usize, degree: usize) -> Layout {
        let terms: Vec<Vec<usize>> = (0..=degree).flat_map(|k| combinations_with_replacement(d, k)).collect();
        let position = |w: &[usize]| terms.iter().position(|t| t == w).expect("monomials are closed under division");
        let deriv = (0..d)
            .map(|i| {
                terms
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.contains(&i))
                    .map(|(at, w)| {
                        let first = w.iter().position(|&v| v == i).unwrap();
                        let rest: Vec<usize> = w.iter().enumerate().filter(|&(k, _)| k != first).map(|(_, &v)| v).collect();
                        (at, position(&rest), w.iter().filter(|&&v| v == i).count() as f64)
                    })
                    .collect()
            })
            .collect();
        let mask = pairs(d).into_iter().map(|(a, b)| terms.iter().map(|w| !w.iter().any(|&v| v as isize == a || v == b)).collect()).collect();
        let powers = terms.iter().filter(|w| w.len() >= 2).cloned().collect();
        Layout { powers, deriv, mask, terms: terms.len() }
    }

    fn get(d: usize, degree: usize) -> Arc<Layout> {
        type Cache = Mutex<Vec<((usize, usize), Arc<Layout>)>>;
        static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(Vec::new()));
        let mut cache = CACHE.lock().unwrap();
        if let Some((_, layout)) = cache.iter().find(|(key, _)| *key == (d, degree)) {
            return layout.clone();
        }
        let layout = Arc::new(Layout::new(d, degree));
        cache.push(((d, degree), layout.clone()));
        layout
    }
}

struct Jet {
    sd: Vec<f64>,
    gradient: [Vec<Vec<f64>>; 2],
    error: [f64; 2],
    partial: Vec<Vec<f64>>,
}

fn column_moments(x: &Mat, c: usize) -> (f64, f64) {
    let n = x.rows() as f64;
    let center = x.col_iter(c).fold(0., |s, v| s + v) / n;
    let spread = x.col_iter(c).fold(0., |s, v| s + (v - center) * (v - center)) / n;
    (center, spread.sqrt())
}

fn jet(x: &Mat, y: &[f64], scratch: &mut [f64], learned: bool) -> Jet {
    let (n, d) = x.shape();
    let moments: Vec<(f64, f64)> = (0..d).map(|c| column_moments(x, c)).collect();
    let mut sd: Vec<f64> = moments.iter().map(|m| m.1).collect();
    sd.push(std(y));
    let center = mean(y);
    let size = if sd[d] > 1e-30 { sd[d] } else { 1e-30 };
    let t: Vec<f64> = y.iter().map(|v| (v - center) / size).collect();
    let degree = if n >= (d + 1) * (d + 2) * (d + 3) / 4 { 3 } else { 2 };
    let layout = Layout::get(d, degree);
    let width = layout.terms;
    let mut a = Mat::zeros(n, width);
    for r in 0..n {
        let row = a.row_mut(r);
        row[0] = 1.;
        for c in 0..d {
            row[1 + c] = (x[(r, c)] - moments[c].0) / maximum(sd[c], 1e-30);
        }
        for (k, w) in layout.powers.iter().enumerate() {
            let mut part = row[1 + w[0]] * row[1 + w[1]];
            if w.len() == 3 {
                part *= row[1 + w[2]];
            }
            row[1 + d + k] = part;
        }
    }
    let mut h: Vec<f64> = t.iter().map(|v| (2. * v).asinh()).collect();
    let spread = std(&h);
    unit(&mut h, scratch);
    let target = Mat::from_fn(n, 2, |r, c| if c == 0 { t[r] } else { h[r] });
    let mut gram = a.gram();
    let ridge = n as f64 * if n >= 2 * width { 1e-6 } else { 0.002 };
    for k in 0..width {
        gram[(k, k)] += ridge;
    }
    let beta = solve_mat(&gram, &a.t_matmul(&target)).unwrap_or_else(|_| Mat::filled(width, 2, f64::NAN));
    let fitted = a.matmul(&beta);
    let error = [0, 1].map(|c| ((0..n).fold(0., |s, r| s + (target[(r, c)] - fitted[(r, c)]).powi(2)) / n as f64).sqrt());
    let mut gradient = [vec![vec![0.; n]; d + 1], vec![vec![0.; n]; d + 1]];
    // Vectorize across rows without changing the order of terms within each dot product.
    let columns = a.t();
    let accumulate = |out: &mut [f64], c: usize, weight: f64| {
        for (total, &v) in out.iter_mut().zip(columns.row(c)) {
            *total += v * weight;
        }
    };
    for (c, chart) in gradient.iter_mut().enumerate() {
        for (j, terms) in layout.deriv.iter().enumerate() {
            for &(at, rest, count) in terms {
                accumulate(&mut chart[j], rest, count * beta[(at, c)]);
            }
        }
    }
    gradient[0][d].fill(-1.);
    let flat = maximum(spread, 1e-14);
    for (out, v) in gradient[1][d].iter_mut().zip(&t) {
        *out = -2. / 1f64.hypot(2. * v) / flat;
    }
    let mut partial = Vec::new();
    if learned {
        partial.reserve(layout.mask.len());
        for mask in &layout.mask {
            let mut rest = vec![0.; n];
            for (w, &keep) in mask.iter().enumerate() {
                accumulate(&mut rest, w, if keep { beta[(w, 0)] } else { 0. });
            }
            for (v, &target) in rest.iter_mut().zip(&t) {
                *v = target - *v;
            }
            unit(&mut rest, scratch);
            partial.push(rest);
        }
    }
    Jet { sd, gradient, error, partial }
}

fn tags() -> &'static [[f32; 15]; K] {
    static TAGS: LazyLock<[[f32; 15]; K]> = LazyLock::new(|| {
        std::array::from_fn(|k| {
            let (op, f) = OPS[k];
            let mut row = [0f32; 15];
            row[Binary::ALL.iter().position(|q| *q == op).unwrap()] = 1.;
            row[4 + FUNCTIONS.iter().position(|q| *q == f).unwrap()] = 1.;
            row
        })
    });
    &TAGS
}

pub(crate) struct Evidence {
    pub(crate) pairs: Vec<(isize, usize)>,
    pub(crate) tokens: Vec<f32>,
    pub(crate) valid: Vec<bool>,
    pub(crate) cost: Vec<f64>,
}

impl Evidence {
    pub(crate) fn token(&self, p: usize, k: usize) -> &[f32] {
        &self.tokens[(p * K + k) * WIDTH..][..WIDTH]
    }
}

#[derive(Clone, Copy)]
struct Rows<const W: usize>([f64; W]);

impl<const W: usize> Rows<W> {
    const ZERO: Self = Rows([0.; W]);

    #[inline(always)]
    fn load(v: &[f64], at: usize) -> Self {
        Rows(v[at..at + W].try_into().expect("a chunk of the lane width"))
    }

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Rows([v; W])
    }

    #[inline(always)]
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Rows(self.0.map(f))
    }

    #[inline(always)]
    fn zip(self, other: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Rows(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.map(f64::abs)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.zip(other, f64::max)
    }

    #[inline(always)]
    fn sum(self) -> f64 {
        self.0.iter().sum()
    }
}

impl<const W: usize> std::ops::Add for Rows<W> {
    type Output = Self;

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.zip(other, |a, b| a + b)
    }
}

impl<const W: usize> std::ops::Sub for Rows<W> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.zip(other, |a, b| a - b)
    }
}

impl<const W: usize> std::ops::Mul for Rows<W> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.zip(other, |a, b| a * b)
    }
}

impl<const W: usize> std::ops::Div for Rows<W> {
    type Output = Self;

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        self.zip(other, |a, b| a / b)
    }
}

impl<const W: usize> std::ops::AddAssign for Rows<W> {
    #[inline(always)]
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

const LANES: usize = 4;

struct Chart<'a> {
    gu: &'a [f64],
    gv: &'a [f64],
    scale: Vec<f64>,
    floor: f64,
    gu2: f64,
    gv2: f64,
}

struct Pair<'a> {
    charts: &'a [Chart<'a>; 2],
    targets: [&'a [f64]; 6],
    centers: [f64; 4],
}

const INCIDENCE: usize = 23;
const MOMENTS: usize = 16;

#[derive(Clone, Copy)]
struct Defect<const W: usize> {
    delta2: Rows<W>,
    angle2: Rows<W>,
    magnitude: Rows<W>,
    angle: Rows<W>,
    angle4: Rows<W>,
    with_du: Rows<W>,
    with_dv: Rows<W>,
    delta_gu: Rows<W>,
    delta_gv: Rows<W>,
}

impl<const W: usize> Defect<W> {
    const ZERO: Self = Defect {
        delta2: Rows::ZERO,
        angle2: Rows::ZERO,
        magnitude: Rows::ZERO,
        angle: Rows::ZERO,
        angle4: Rows::ZERO,
        with_du: Rows::ZERO,
        with_dv: Rows::ZERO,
        delta_gu: Rows::ZERO,
        delta_gv: Rows::ZERO,
    };

    #[inline(always)]
    fn add(&mut self, chart: &Chart, at: usize, a: Rows<W>, b: Rows<W>, x: Rows<W>, y: Rows<W>) {
        let (gu, gv) = (Rows::load(chart.gu, at), Rows::load(chart.gv, at));
        let delta = a * gv - b * gu;
        let angle = delta / Rows::load(&chart.scale, at);
        let square = angle * angle;
        self.delta2 += delta * delta;
        self.angle2 += square;
        self.magnitude += angle.abs();
        self.angle += angle;
        self.angle4 += square * square;
        self.with_du += gu * x;
        self.with_dv += gv * y;
        self.delta_gu += delta * gu;
        self.delta_gv += delta * gv;
    }

    fn sums(&self) -> [f64; 9] {
        [self.delta2, self.angle2, self.magnitude, self.angle, self.angle4, self.with_du, self.with_dv, self.delta_gu, self.delta_gv].map(Rows::sum)
    }
}

fn incidence<const W: usize, const LEARNED: bool>(
    rows: std::ops::Range<usize>,
    z: &[f64],
    center: f64,
    du: &[f64],
    dv: &[f64],
    charts: &[Chart; 2],
    out: &mut [f64; INCIDENCE],
) {
    let center = Rows::<W>::splat(center);
    let (mut spread, mut xx, mut yy, mut aa, mut ab) = (Rows::<W>::ZERO, Rows::ZERO, Rows::ZERO, Rows::ZERO, Rows::ZERO);
    let (mut first, mut second) = (Defect::<W>::ZERO, Defect::<W>::ZERO);
    for at in rows.step_by(W) {
        let (x, y) = (Rows::<W>::load(du, at), Rows::load(dv, at));
        let centered = Rows::load(z, at) - center;
        let (x2, y2) = (x * x, y * y);
        let norm = (x2 + y2).map(|v| v.sqrt().max(1e-20));
        let (a, b) = (x / norm, y / norm);
        spread += centered * centered;
        xx += x2;
        yy += y2;
        aa += a * a;
        ab += a * b;
        first.add(&charts[0], at, a, b, x, y);
        second.add(&charts[1], at, a, b, x, y);
    }
    // Geometry consumes only the two delta squares. Keeping this branch static lets
    // the optimizer drop all other accumulators without a second reduction order.
    if !LEARNED {
        out[5] += first.delta2.sum();
        out[14] += second.delta2.sum();
        return;
    }
    let sums = [spread.sum(), xx.sum(), yy.sum(), aa.sum(), ab.sum()].into_iter().chain(first.sums()).chain(second.sums());
    for (total, sum) in out.iter_mut().zip(sums) {
        *total += sum;
    }
}

fn moments<const W: usize>(rows: std::ops::Range<usize>, z: &[f64], center: f64, inv_size: f64, targets: &[&[f64]; 6], out: &mut [f64; MOMENTS]) {
    let (center, inv_size) = (Rows::<W>::splat(center), Rows::<W>::splat(inv_size));
    let (mut m1, mut m2, mut m3, mut m4, mut peak, mut magnitude) = (Rows::<W>::ZERO, Rows::ZERO, Rows::ZERO, Rows::ZERO, Rows::ZERO, Rows::ZERO);
    let mut with_letter = [Rows::<W>::ZERO; 6];
    let mut with_square = [Rows::<W>::ZERO; 4];
    for at in rows.step_by(W) {
        let t = (Rows::load(z, at) - center) * inv_size;
        let q = t * t;
        m1 += t;
        m2 += q;
        m3 += q * t;
        m4 += q * q;
        peak = peak.max(t.abs());
        magnitude += t.abs();
        let target: [Rows<W>; 6] = std::array::from_fn(|k| Rows::load(targets[k], at));
        for k in 0..6 {
            with_letter[k] += t * target[k];
        }
        for k in 0..4 {
            with_square[k] += q * target[k];
        }
    }
    out[4] = peak.0.iter().fold(out[4], |m, v| m.max(*v));
    let sums = [m1, m2, m3, m4, Rows::ZERO, magnitude].into_iter().chain(with_letter).chain(with_square).map(Rows::sum);
    for (k, (total, sum)) in out.iter_mut().zip(sums).enumerate() {
        if k != 4 {
            *total += sum;
        }
    }
}

struct Scratch {
    letter: Vec<f64>,
    square: Vec<f64>,
    product: Vec<f64>,
    work: Vec<f64>,
}

fn algebra(z: &[f64], pair: &Pair, out: &mut [f64; CONTRASTS], s: &mut Scratch) {
    let n = z.len();
    let (letter, square, product, work) = (&mut s.letter[..n], &mut s.square[..n], &mut s.product[..n], &mut s.work[..n]);
    let mut mean_of = |a: &[f64], b: &[f64]| {
        for ((o, x), y) in product.iter_mut().zip(a).zip(b) {
            *o = x * y;
        }
        pairwise_sum(product) / n as f64
    };
    letter.copy_from_slice(z);
    unit(letter, work);
    for (w, v) in square.iter_mut().zip(letter.iter()) {
        *w = v * v;
    }
    unit(square, work);
    let along = mean_of(letter, square);
    for (w, v) in square.iter_mut().zip(letter.iter()) {
        *w -= along * v;
    }
    unit(square, work);
    let (responses, sides) = pair.targets.split_at(2);
    for (k, target) in responses.iter().enumerate() {
        let p = mean_of(letter, target);
        let q = mean_of(square, target);
        let loss = maximum(0., 1. - p * p - q * q);
        let at = 22 + 4 * k;
        (out[at], out[at + 1], out[at + 2], out[at + 3]) = (p.abs(), q.abs(), loss, (loss + 1e-10).ln());
    }
    for (k, (side, squared)) in sides[..2].iter().zip(&sides[2..]).enumerate() {
        let at = 30 + 3 * k;
        out[at] = mean_of(letter, side).abs();
        out[at + 1] = mean_of(square, side).abs();
        out[at + 2] = mean_of(letter, squared).abs();
    }
    let mut mean_map = |f: &dyn Fn(f64) -> f64| {
        for (o, v) in work.iter_mut().zip(letter.iter()) {
            *o = f(*v);
        }
        pairwise_sum(work) / n as f64
    };
    out[38] = mean_map(&f64::abs);
    out[39] = letter.iter().fold(0., |m, v| maximum(m, v.abs()));
    out[40] = mean_map(&|v| v * v * v);
    out[41] = mean_map(&|v| (v * v) * (v * v)).ln_1p();
}

#[inline]
fn cosine(ab: f64, aa: f64, bb: f64) -> f64 {
    ab / maximum(aa * bb, 1e-28).sqrt()
}

#[inline]
fn mean_incidence<const LEARNED: bool>(z: &[f64], center: f64, du: &[f64], dv: &[f64], charts: &[Chart; 2]) -> [f64; INCIDENCE] {
    let whole = z.len() / LANES * LANES;
    let mut first = [0f64; INCIDENCE];
    incidence::<LANES, LEARNED>(0..whole, z, center, du, dv, charts, &mut first);
    incidence::<1, LEARNED>(whole..z.len(), z, center, du, dv, charts, &mut first);
    first.iter_mut().for_each(|v| *v /= z.len() as f64);
    first
}

fn chart_errors(first: &[f64; INCIDENCE], charts: &[Chart; 2]) -> [f64; 2] {
    [first[5] / charts[0].floor, first[14] / charts[1].floor]
}

fn contrasts(z: &[f64], du: &[f64], dv: &[f64], pair: &Pair, valid: bool, s: &mut Scratch) -> ([f64; CONTRASTS], [f64; 2]) {
    let n = z.len();
    let rows = n as f64;
    let whole = n / LANES * LANES;
    let center = mean(z);
    let first = mean_incidence::<true>(z, center, du, dv, pair.charts);
    let mut out = [0f64; CONTRASTS];
    let errors = chart_errors(&first, pair.charts);
    let (du2, dv2) = (first[1], first[2]);
    for (c, chart) in pair.charts.iter().enumerate() {
        let sums = &first[5 + 9 * c..14 + 9 * c];
        let delta2 = sums[0];
        let err = errors[c];
        let out = &mut out[11 * c..11 * c + 11];
        out[0] = err;
        out[1] = (err + 1e-12).ln();
        out[2] = sums[1];
        out[3] = (sums[1] + 1e-12).ln();
        out[4] = sums[2];
        out[5] = sums[3].abs();
        out[6] = sums[4];
        out[7] = cosine(sums[5], chart.gu2, du2).abs();
        out[8] = cosine(sums[6], chart.gv2, dv2).abs();
        out[9] = cosine(sums[7], delta2, chart.gu2).abs();
        out[10] = cosine(sums[8], delta2, chart.gv2).abs();
    }
    out[36] = first[3];
    out[37] = first[4];
    out[42] = f64::from(u8::from(valid));
    let inv_size = 1. / maximum(first[0].sqrt(), 1e-14);
    let mut second = [0f64; MOMENTS];
    moments::<LANES>(0..whole, z, center, inv_size, &pair.targets, &mut second);
    moments::<1>(whole..n, z, center, inv_size, &pair.targets, &mut second);
    let peak = second[4];
    second.iter_mut().for_each(|v| *v /= rows);
    let (m1, m2, m3, m4) = (second[0], second[1], second[2], second[3]);
    let spread = m4 - m2 * m2;
    let size = maximum(spread.max(0.).sqrt(), 1e-14);
    let along = (m3 - m2 * m1) / size;
    let left = spread / (size * size) - along * along * (2. - m2) - (along * m1) * (along * m1);
    let size_left = maximum(left.max(0.).sqrt(), 1e-14);
    let unexplained =
        |with_letter: f64, with_square: f64, center: f64| ((with_square - m2 * center) / size - along * with_letter + along * m1 * center) / size_left;
    let sound = spread >= 1e-3 * m4 && left >= 1e-3;
    let mut cancels = !sound;
    for k in 0..2 {
        let p = second[6 + k];
        let q = unexplained(p, second[12 + k], pair.centers[k]);
        let loss = maximum(0., 1. - p * p - q * q);
        let sound = loss >= 1e-3;
        cancels |= !sound;
        let at = 22 + 4 * k;
        (out[at], out[at + 1], out[at + 2], out[at + 3]) = (p.abs(), q.abs(), loss, (loss + 1e-10).ln());
    }
    if cancels {
        algebra(z, pair, &mut out, s);
        return (out, errors);
    }
    for k in 0..2 {
        let p = second[8 + k];
        let at = 30 + 3 * k;
        (out[at], out[at + 1], out[at + 2]) = (p.abs(), unexplained(p, second[14 + k], pair.centers[2 + k]).abs(), second[10 + k].abs());
    }
    out[38] = second[5];
    out[39] = peak;
    out[40] = m3;
    out[41] = m4.ln_1p();
    (out, errors)
}

struct Letter {
    z: Vec<f64>,
    du: Vec<f64>,
    dv: Vec<f64>,
}

fn rewrite(op: Binary, u: &[f64], term: &[f64], slope: &[f64], [sd_u, sd_v]: [f64; 2], out: &mut Letter) {
    let rows = out.z.iter_mut().zip(out.du.iter_mut()).zip(out.dv.iter_mut()).zip(u).zip(term).zip(slope);
    match op {
        Binary::Add => rows.for_each(|(((((z, du), dv), a), b), db)| (*z, *du, *dv) = (a + b, sd_u, db * sd_v)),
        Binary::Sub => rows.for_each(|(((((z, du), dv), a), b), db)| (*z, *du, *dv) = (a - b, sd_u, -db * sd_v)),
        Binary::Mul => rows.for_each(|(((((z, du), dv), a), b), db)| (*z, *du, *dv) = (a * b, b * sd_u, (a * db) * sd_v)),
        Binary::Div => rows.for_each(|(((((z, du), dv), a), b), db)| {
            let ratio = a / b;
            (*z, *du, *dv) = (ratio, (1. / b) * sd_u, (-ratio * (db / b)) * sd_v)
        }),
    }
}

fn regular(z: &[f64], du: &[f64], dv: &[f64], demand: bool) -> bool {
    let (mut valid, mut varies) = (true, false);
    for ((&v, &x), &y) in z.iter().zip(du).zip(dv) {
        valid &= (v.abs() < 1e48) & x.is_finite() & y.is_finite() & (!demand | (x != 0.));
        varies |= v != z[0];
    }
    valid && varies
}

pub(crate) fn evidence(x: &Mat, y: &[f64], learned: bool) -> Evidence {
    let n = x.rows().min(ROWS);
    let d = x.cols();
    let head;
    let x = if n == x.rows() {
        x
    } else {
        head = x.slice_rows(0, n);
        &head
    };
    let y = &y[..n];
    let mut scratch = vec![0.; n];
    let jet = jet(x, y, &mut scratch, learned);
    let mut cols: Vec<Vec<f64>> = x.columns();
    cols.push(y.to_vec());
    let arguments: Vec<Arguments> = cols[..d].iter().map(|v| Arguments::new(v)).collect();
    let targets = if learned { cols.as_slice() } else { &[] };
    let units: Vec<(Vec<f64>, Vec<f64>, f64)> = targets
        .iter()
        .map(|column| {
            let mut first = column.clone();
            unit(&mut first, &mut scratch);
            let mut second: Vec<f64> = first.iter().map(|v| v * v).collect();
            unit(&mut second, &mut scratch);
            let center = mean(&first);
            (first, second, center)
        })
        .collect();
    let means: Vec<f64> = targets.iter().map(|column| mean(column)).collect();
    let mean_square = |v: &[f64]| v.iter().fold(0., |s, g| s + g * g) / n as f64;
    let squares: [Vec<f64>; 2] = [0, 1].map(|c| jet.gradient[c].iter().map(|g| mean_square(g)).collect());
    let gradient_size: Vec<(f64, f64)> = jet.gradient[0].iter().zip(&squares[0]).map(|(g, square)| (square.sqrt(), mean(g).abs())).collect();
    let pairs = pairs(d);
    let count = pairs.len();
    let mut tokens = if learned { vec![0f32; count * K * WIDTH] } else { Vec::new() };
    let mut valid = vec![false; count * K];
    let mut cost = vec![0.; count * K];
    let mut features = [[0f64; CONTRASTS]; K];
    let mut letter = Letter { z: vec![0.; n], du: vec![0.; n], dv: vec![0.; n] };
    let buffer = || if learned { vec![0.; n] } else { Vec::new() };
    let zeros = buffer();
    let mut rows = Scratch { letter: buffer(), square: buffer(), product: buffer(), work: buffer() };
    let log_rows = (n as f64).ln();
    for (p, &(i, j)) in pairs.iter().enumerate() {
        let left = if i < 0 { d } else { i as usize };
        let (u, v) = (&cols[left], &arguments[j]);
        let (sd_u, sd_v) = (jet.sd[left], jet.sd[j]);
        let charts: [Chart; 2] = [0, 1].map(|c| {
            let (gu, gv) = (&jet.gradient[c][left][..], &jet.gradient[c][j][..]);
            let scale: Vec<f64> = gu.iter().zip(gv).map(|(a, b)| maximum((a * a + b * b).sqrt(), 1e-15)).collect();
            let floor = maximum(mean_square(&scale), 1e-24);
            Chart { gu, gv, scale, floor, gu2: squares[c][left], gv2: squares[c][j] }
        });
        let pair = learned.then(|| Pair {
            charts: &charts,
            targets: [&jet.partial[p], &units[d].0, &units[left].0, &units[j].0, &units[left].1, &units[j].1],
            centers: [mean(&jet.partial[p]), units[d].2, units[left].2, units[j].2],
        });
        let mut undefined: Option<[f64; CONTRASTS]> = None;
        for (k, &(op, f)) in OPS.iter().enumerate() {
            rewrite(op, u, &v.terms[f as usize], &v.deriv[f as usize], [sd_u, sd_v], &mut letter);
            let Letter { z, du, dv } = &letter;
            let ok = sd_u > 0. && sd_v > 0. && regular(z, du, dv, i < 0);
            valid[p * K + k] = ok;
            if ok {
                let errors = if let Some(pair) = &pair {
                    let (out, errors) = contrasts(z, du, dv, pair, true, &mut rows);
                    features[k] = out;
                    errors
                } else {
                    chart_errors(&mean_incidence::<false>(z, 0., du, dv, &charts), &charts)
                };
                let combined = 0.72 * errors[0] + 0.28 * errors[1];
                cost[p * K + k] = if combined.is_finite() { combined } else { 2. };
            } else {
                if let Some(pair) = &pair {
                    features[k] = *undefined.get_or_insert_with(|| contrasts(&zeros, &zeros, &zeros, pair, false, &mut rows).0);
                }
                cost[p * K + k] = 2.;
            }
        }
        if !learned {
            continue;
        }
        let relative: Vec<f64> = cost[p * K..(p + 1) * K].iter().map(|c| (c + 1e-12).ln()).collect();
        let lowest = relative.iter().fold(f64::INFINITY, |m, &v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.min(v) });
        let center = pairwise_sum(&relative) / K as f64;
        let mut info = [0f64; INFO];
        info[0] = f64::from(u8::from(i < 0));
        info[1] = d as f64;
        info[2] = log_rows;
        info[3] = (jet.error[0] + 1e-10).ln();
        info[4] = (jet.error[1] + 1e-10).ln();
        for (c, register) in [left, j].into_iter().enumerate() {
            let at = 5 + 4 * c;
            let sd = jet.sd[register];
            info[at] = (sd + 1e-10).ln();
            info[at + 1] = means[register] / maximum(sd, 1e-10);
            info[at + 2] = (gradient_size[register].0 + 1e-10).ln();
            info[at + 3] = gradient_size[register].1;
        }
        let narrow = |v: f64| -> f32 { if v.is_nan() { 0. } else { v.clamp(-80., 80.) as f32 } };
        for k in 0..K {
            features[k][43] = relative[k] - lowest;
            features[k][44] = relative[k] - center;
            let token = &mut tokens[(p * K + k) * WIDTH..][..WIDTH];
            for (o, v) in token[..CONTRASTS].iter_mut().zip(&features[k]) {
                *o = narrow(*v);
            }
            for (o, v) in token[CONTRASTS..CONTRASTS + INFO].iter_mut().zip(&info) {
                *o = narrow(*v);
            }
            token[CONTRASTS + INFO..].copy_from_slice(&tags()[k]);
        }
    }
    Evidence { pairs, tokens, valid, cost }
}
