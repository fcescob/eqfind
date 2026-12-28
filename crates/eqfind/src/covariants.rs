//! Low-degree relations in a Laurent chart. A two-term response divided by
//! either of its terms is an affine image of another monomial. Projecting
//! away the offset and gain turns the search over all pairs of exponents
//! into one dictionary pass. Projecting away the response as well handles
//! unknown offsets and denominators in the same index.
use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{lstsq_gelsy, median};
use eqfind_core::{Columns, Expr, Mat};
use std::array::from_fn;
use std::cell::OnceCell;

pub(super) mod factors;

const K: usize = 12;
const D: usize = 8;
type Trace = [f64; K];
pub(super) type Power = [i8; D];

struct Monomial {
    values: Trace,
    powers: Power,
}

impl Monomial {
    fn expr(&self) -> Expr {
        product(&self.powers)
    }
}

pub(super) fn product(powers: &Power) -> Expr {
    Expr::product(powers.iter().enumerate().filter(|&(_, p)| *p != 0).map(|(i, &p)| Expr::sym(i).powi(i64::from(p))))
}

// Stream Laurent coordinates to consumers that only need the matching
// exponents. A high-dimensional table need not materialize the whole bank.
pub(super) fn visit<const N: usize>(x: &Mat, rows: [usize; N], degree: usize, mut take: impl FnMut(&[f64; N], Power) -> Option<Expr>) -> Option<Expr> {
    if x.cols() > D {
        return None;
    }
    let axes: Vec<_> = (0..x.cols())
        .map(|j| {
            let v = rows.map(|i| x[(i, j)]);
            [v, v.map(f64::recip)]
        })
        .collect();
    generate(&axes, 0, &[1.; N], [0; D], degree, &mut take)
}

fn generate<const N: usize>(
    axes: &[[[f64; N]; 2]],
    first: usize,
    base: &[f64; N],
    powers: Power,
    left: usize,
    take: &mut impl FnMut(&[f64; N], Power) -> Option<Expr>,
) -> Option<Expr> {
    for (j, pair) in axes.iter().enumerate().skip(first) {
        for (dir, t) in pair.iter().enumerate() {
            let step = if dir == 0 { 1 } else { -1 };
            if powers[j] * step < 0 {
                continue;
            }
            let values = from_fn(|k| base[k] * t[k]);
            let mut powers = powers;
            powers[j] += step;
            if left > 1
                && let Some(law) = generate(axes, j, &values, powers, left - 1, take)
            {
                return Some(law);
            }
            if let Some(law) = take(&values, powers) {
                return Some(law);
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
enum View {
    Raw,
    Inverse,
    Square,
    InverseSquare,
}
impl View {
    #[inline]
    fn read(self, y: f64) -> f64 {
        match self {
            Self::Raw => y,
            Self::Inverse => 1. / y,
            Self::Square => y * y,
            Self::InverseSquare => 1. / (y * y),
        }
    }
    fn restore(self, v: Expr, negative: bool) -> Expr {
        let z = if matches!(self, Self::Inverse | Self::InverseSquare) { v.recip() } else { v };
        if matches!(self, Self::Square | Self::InverseSquare) { if negative { -z.sqrt() } else { z.sqrt() } } else { z }
    }
}

// A direction on the projective plane. The orientation comes from the
// largest component, so near-zero coordinates never become pivots.
#[inline]
fn key([x, y, z]: [f64; 3]) -> u32 {
    let pivot = if x.abs() >= y.abs() { x } else { y };
    let pivot = if pivot.abs() >= z.abs() { pivot } else { z };
    let h = 65536. / pivot;
    let bin = |t: f64| (h * t).round() as i32 as u32;
    bin(x).wrapping_mul(0x9e3779b9) ^ bin(y).wrapping_mul(0x85ebca6b) ^ bin(z).wrapping_mul(0xc2b2ae35)
}

struct Frame {
    a: usize,
    b: usize,
    tests: [usize; 3],
    fraction: [f64; 3],
}

impl Frame {
    fn new(y: &Trace) -> Option<Frame> {
        let a = (0..K).min_by(|&i, &j| y[i].total_cmp(&y[j]))?;
        let b = (0..K).max_by(|&i, &j| y[i].total_cmp(&y[j]))?;
        let span = y[b] - y[a];
        if !span.is_normal() {
            return None;
        }
        let mut probes = (0..K).filter(|&j| j != a && j != b);
        let tests = from_fn(|_| probes.next().unwrap());
        let fraction = tests.map(|j| (y[j] - y[a]) / span);
        Some(Self { a, b, tests, fraction })
    }
    #[inline]
    fn ray(&self, t: &Trace) -> u32 {
        let origin = t[self.a];
        let slope = t[self.b] - origin;
        key(from_fn(|k| t[self.tests[k]] - origin - slope * self.fraction[k]))
    }

    fn parallel(&self, t: &Trace, v: &Trace, z: &Trace) -> bool {
        let basis = |u: &Trace, i: usize| (u[i] - u[self.a]) - (u[self.b] - u[self.a]) * ((z[i] - z[self.a]) / (z[self.b] - z[self.a]));
        let mut a = 0.;
        let mut b = 0.;
        for i in 0..K {
            let r = basis(t, i);
            if r.abs() > f64::abs(a) {
                a = r;
                b = basis(v, i);
            }
        }
        if !a.is_normal() || !b.is_normal() {
            return false;
        }
        let scale = b / a;
        let offset = v[self.a] - scale * t[self.a];
        let step = (v[self.b] - scale * t[self.b]) - offset;
        let span = z[self.b] - z[self.a];
        (0..K).all(|i| {
            let c = step * ((z[i] - z[self.a]) / span);
            let g = scale * t[i];
            (v[i] - g - offset - c).abs() <= 1e-8 * (v[i].abs() + g.abs() + offset.abs() + c.abs())
        })
    }
}

struct Index {
    slots: Vec<u64>,
    mask: usize,
}
impl Index {
    fn new(count: usize) -> Self {
        let slots = (4 * count).next_power_of_two();
        Self { slots: vec![0; slots + 2], mask: slots - 1 }
    }
    #[inline(always)]
    fn put(&mut self, tag: u32, id: usize) {
        let pos = tag as usize & self.mask;
        for p in &mut self.slots[pos..pos + 3] {
            if *p == 0 {
                *p = (u64::from(tag) << 32) | (id as u64 + 1);
                break;
            }
            if (*p >> 32) as u32 == tag {
                break;
            }
        }
    }
    #[inline(always)]
    fn get(&self, tag: u32) -> Option<usize> {
        let pos = tag as usize & self.mask;
        for &p in &self.slots[pos..pos + 3] {
            if p == 0 {
                break;
            }
            if (p >> 32) as u32 == tag {
                return Some(p as u32 as usize - 1);
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
enum Relation {
    Scale,
    Add,
    Quotient,
}

struct Search<'a> {
    x: &'a Mat,
    cols: OnceCell<Columns>,
    y: &'a [f64],
    bank: Vec<Monomial>,
    negative: bool,
    tries: usize,
}

impl Search<'_> {
    #[inline(never)]
    fn solve(&mut self, view: View, relation: Relation, i: usize, j: usize) -> Option<Expr> {
        if self.tries == 0 {
            return None;
        }
        self.tries -= 1;
        let left = self.bank[i].expr();
        let right = self.bank[j].expr();
        let cols = self.cols.get_or_init(|| Columns::new(self.x));
        let u = predict(&left, cols)?;
        let v = predict(&right, cols)?;
        let n = self.y.len();
        let width = if matches!(relation, Relation::Scale) { 2 } else { 3 };
        let mut a = Mat::zeros(n, width);
        let mut rhs = Vec::with_capacity(n);
        let mut scale = [0f64; 3];
        for (k, row) in a.as_mut_slice().chunks_exact_mut(width).enumerate() {
            let z = view.read(self.y[k]);
            row[0] = 1.;
            row[1] = v[k];
            let t = match relation {
                Relation::Scale => z * u[k],
                Relation::Add => {
                    row[2] = u[k];
                    z
                }
                Relation::Quotient => {
                    row[2] = -z * u[k];
                    z
                }
            };
            if !t.is_finite() {
                return None;
            }
            rhs.push(t);
            for (s, &v) in scale.iter_mut().zip(row.iter()) {
                *s = s.max(v.abs());
            }
        }
        if !a.is_finite() || scale[..width].iter().any(|v| !v.is_normal()) {
            return None;
        }
        for row in a.as_mut_slice().chunks_exact_mut(width) {
            for (v, s) in row.iter_mut().zip(scale) {
                *v /= s;
            }
        }
        let result = lstsq_gelsy(&a, &rhs, Some(1e-12)).ok()?;
        if result.rank != width {
            return None;
        }
        let mut coeff = [0.; 3];
        for (k, v) in result.x.iter().enumerate() {
            coeff[k] = v / scale[k];
        }
        if !coeff.iter().all(|v| v.is_finite()) {
            return None;
        }
        let bound = 64. * f64::EPSILON * result.x.iter().copied().map(f64::abs).fold(0., f64::max);
        let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        for snap in [true, false] {
            let [a, b, c] = from_fn(|i| {
                let v = coeff[i];
                if !snap {
                    Expr::float(v)
                } else if (scale[i] * v).abs() <= bound {
                    Expr::zero()
                } else if (v - v.round()).abs() <= 1e-5 * v.abs() && v.abs() <= 256. {
                    constant(v.round())
                } else {
                    constant(v)
                }
            });
            let top = a + b * &right;
            let z = match relation {
                Relation::Scale => top / &left,
                Relation::Add => top + c * &left,
                Relation::Quotient => top / (Expr::one() + c * &left),
            };
            if z.has_special() {
                continue;
            }
            let law = view.restore(z, self.negative);
            let Some(p) = predict(&law, cols) else { continue };
            if fvu(&p, self.y).is_some_and(|e| e <= 1e-23)
                && p.iter().zip(self.y).all(|(&v, &t)| (v - t).abs() <= 1e-11 * t.abs() + 1e-13 * floor && (t == 0. || t.signum() == v.signum()))
            {
                return Some(law);
            }
        }
        None
    }

    fn find(&mut self, view: View, y: Trace, affine: &Index, projected: &mut Index) -> Option<Expr> {
        let z = y.map(|v| view.read(v));
        if !z.iter().all(|v| v.is_finite()) {
            return None;
        }
        let frame = Frame::new(&z)?;
        projected.slots.fill(0);
        for i in 0..self.bank.len() {
            let t: Trace = from_fn(|k| z[k] * self.bank[i].values[k]);
            if let Some(j) = affine.get(key([t[1] - t[0], t[2] - t[0], t[3] - t[0]])) {
                let a = self.bank[j].values;
                let b = (t[frame.b] - t[frame.a]) / (a[frame.b] - a[frame.a]);
                let offset = t[frame.a] - b * a[frame.a];
                if b.is_finite()
                    && (0..K).all(|k| (t[k] - offset - b * a[k]).abs() <= 1e-9 * (t[k].abs() + offset.abs()))
                    && let Some(law) = self.solve(view, Relation::Scale, i, j)
                {
                    return Some(law);
                }
            }
            if i == 0 {
                continue;
            }
            let tag = frame.ray(&self.bank[i].values);
            if let Some(j) = projected.get(tag) {
                if frame.parallel(&self.bank[i].values, &self.bank[j].values, &z)
                    && let Some(law) = self.solve(view, Relation::Add, i, j)
                {
                    return Some(law);
                }
            } else {
                projected.put(tag, i);
            }
        }
        for i in 1..self.bank.len() {
            let t = from_fn(|k| z[k] * self.bank[i].values[k]);
            if let Some(j) = projected.get(frame.ray(&t))
                && frame.parallel(&t, &self.bank[j].values, &z)
                && let Some(law) = self.solve(view, Relation::Quotient, i, j)
            {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 32 || !(1..=D).contains(&d) {
        return None;
    }
    let rows: [usize; K] = from_fn(|k| k * n / K);
    let response = rows.map(|i| y[i]);
    let mut bank = Vec::with_capacity((2 * d + 1).pow(2) * 3);
    let unit = Monomial { powers: [0; D], values: [1.; K] };
    visit(x, rows, if d <= 4 { 4 } else { 3 }, |values, powers| {
        if values.iter().all(|t| t.abs() < 1e80) && values.iter().any(|t| *t != values[0]) {
            bank.push(Monomial { values: *values, powers });
        }
        None
    });
    bank.push(unit);
    bank.reverse();
    let mut affine = Index::new(bank.len());
    for (i, m) in bank.iter().enumerate().skip(1) {
        let t = &m.values;
        affine.put(key([t[1] - t[0], t[2] - t[0], t[3] - t[0]]), i);
    }
    let mut projected = Index::new(bank.len());
    let sign = y.iter().find(|t| **t != 0.)?.signum();
    let mut search = Search { x, cols: OnceCell::new(), y, bank, negative: sign < 0., tries: 10 };
    let unsigned = y.iter().all(|&t| t * sign >= 0.);
    for view in [View::Raw, View::Inverse, View::Square, View::InverseSquare] {
        if !unsigned && matches!(view, View::Square | View::InverseSquare) {
            break;
        }
        if let Some(law) = search.find(view, response, &affine, &mut projected) {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_small_radical_term_survives_a_change_of_units() {
        let draw = |seed, scale| {
            let mut rng = Generator::new(seed);
            let mut x = Mat::from_vec(203, 4, rng.uniform_vec(1., 2., 812));
            for i in 0..x.rows() {
                x[(i, 3)] *= -scale;
                x[(i, 1)] *= scale;
            }
            let y = x.row_iter().map(|r| -(3. / (r[1] * r[3]) - 2. * r[3]).sqrt()).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(3432, 400.);
        let law = propose(&x, &y).unwrap();
        let (other, expected) = draw(758, 2.);
        assert!(fvu(&values(&law, &other), &expected).unwrap() < 1e-22, "{law}");
        y[117] = -y[117];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_displaced_quotient_transfers_off_the_fitting_interval() {
        let x = Mat::from_fn(170, 1, |j, _| 1.2 + (19 * j % 171) as f64 / 850.);
        let f = |v: f64| (1.4 - 0.7 * v * v) / (1. + 0.625 * v.powi(4));
        let y = x.col_iter(0).map(f).collect::<Vec<_>>();
        let law = propose(&x, &y).unwrap();
        for t in [-8., -2., 0.1, 0.9, 3.8] {
            assert!((law.eval_at(&[t]) - f(t)).abs() < 1e-10, "{law}");
        }
    }
}
