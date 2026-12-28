//! Search for a shared multiplier, rather than greedily selecting terms of
//! its expansion. Eliminate the quadratic background once. In its complement
//! each candidate has only a small affine block and a nonlinear coordinate.
use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};
use std::array::from_fn;

const N: usize = 112;
const W: usize = 11; // At least two contrasts survive any affine block.
const K: usize = 4;
type Vector = [f64; N];
type Ray = [f64; W];

#[derive(Clone, Copy)]
enum Arg {
    One,
    X(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Pair(usize, usize),
}
use Arg::*;

impl Arg {
    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            One => Expr::one(),
            X(i) => x(i),
            Add(i, j) => x(i) + x(j),
            Sub(i, j) => x(i) - x(j),
            Pair(i, j) => x(i) * x(j),
        }
    }
}

#[derive(Clone, Copy)]
enum Op {
    Log,
    Exp,
    Sin,
    Cos,
    Inv,
}
use Op::*;

struct Feature {
    arg: Arg,
    op: Op,
    v: Vector,
}

impl Feature {
    // With f = 1/(u +/- v), uf is already in span(1, vf).
    fn redundant(&self, j: usize) -> bool {
        matches!(self.op, Inv) && matches!(self.arg, X(i) | Add(i, _) | Sub(i, _) if j == i + 1)
    }

    fn expr(&self) -> Expr {
        let t = self.arg.expr();
        match self.op {
            Log => t.abs().log(),
            Exp => t.exp(),
            Sin => t.sin(),
            Cos => t.cos(),
            Inv => t.recip(),
        }
    }
}

struct Space<const R: usize>(Vec<[f64; R]>);

impl<const R: usize> Space<R> {
    fn push(&mut self, mut v: [f64; R]) -> bool {
        let size = norm(&v);
        for q in &self.0 {
            axpy(-dot(&v, q), q, &mut v);
        }
        let n = norm(&v);
        if !n.is_normal() || n < 1e-10 * size {
            return false;
        }
        let inv = n.recip();
        for a in &mut v {
            *a *= inv;
        }
        self.0.push(v);
        true
    }

    // Reproject only the probes. The individual columns can be nearly
    // parallel when an input varies little relative to its units.
    fn probes<const M: usize>(&self) -> [[f64; R]; M] {
        from_fn(|j| {
            let mut v = [0.; R];
            v[R - 1 - j] = 1.;
            for _ in 0..2 {
                for q in &self.0 {
                    axpy(-dot(q, &v), q, &mut v);
                }
            }
            v
        })
    }
}

#[derive(Clone, Copy)]
enum Gain {
    Input(usize),
    Response,
    Scaled { num: usize, den: usize, inverse: bool },
}
use Gain::*;

#[derive(Clone, Copy, PartialEq)]
enum Term {
    Base(usize), // P
    Lift(usize), // g Q
    Link(usize), // f L
    Cross,       // g f
    Target,
}
use Term::*;

fn coefficient(a: f64, snap: bool) -> Expr {
    if snap
        && let Some(q) = limit_denominator(a, 4096)
        && (q.to_f64() - a).abs() < 1e-12 * a.abs()
    {
        return Expr::num(Num::Rat(q));
    }
    Expr::float(a)
}

struct Search<'a> {
    x: &'a Mat,
    y: &'a [f64],
    target: Vector,
    poly: Vec<(Arg, Vector)>,
    bank: Vec<Feature>,
}

impl Search<'_> {
    fn features(&mut self, arg: Arg, v: Vector) {
        for op in [Log, Exp, Sin, Cos, Inv] {
            if matches!(op, Inv) && matches!(arg, Pair(..)) {
                continue;
            }
            let v = match op {
                Log => v.map(|t| t.abs().ln()),
                Exp => v.map(f64::exp),
                Sin => v.map(f64::sin),
                Cos => v.map(f64::cos),
                Inv => v.map(f64::recip),
            };
            // Reject overflow and exponentials supported by too few rows
            // to distinguish a varying multiplier from a constant one.
            let energy = dot(&v, &v);
            if energy.is_normal() && (!matches!(op, Exp) || v.iter().sum::<f64>().powi(2) >= 6. * energy) {
                self.bank.push(Feature { arg, op, v });
            }
        }
    }

    fn verify(&self, law: Expr) -> Option<Expr> {
        let pred = predict(&law, &Columns::new(self.x))?;
        if fvu(&pred, self.y)? > 1e-22 {
            return None;
        }
        let floor = 1e-12 * median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        let close = pred
            .iter()
            .zip(self.y)
            .all(|(&v, &t)| v.is_finite() && (t == 0. || (v != 0. && v.signum() == t.signum())) && (v - t).abs() <= 1e-10 * t.abs() + floor);
        close.then_some(law)
    }

    // Skip columns of gQ already in P. For a scaled response Q is affine.
    fn include(&self, gain: Gain, j: usize) -> bool {
        match gain {
            Input(i) => j != 0 && (matches!(self.poly[i].0, Pair(..)) || j > self.x.cols()),
            Response => true,
            Scaled { .. } => j <= self.x.cols(),
        }
    }

    // Refit in the original coordinates and on the sparse support alone.
    // Fix one coefficient, the pivot, to remove the scale ambiguity.
    fn recover(&self, gain: Gain, g: &Vector, f: Option<&Feature>, pivot: Term) -> Option<Expr> {
        let mut terms = Vec::with_capacity(2 * self.poly.len() + W);
        for j in 0..self.poly.len() {
            terms.push(Base(j));
            if self.include(gain, j) {
                terms.push(Lift(j));
            }
        }
        if let Some(f) = f {
            let last = if let Link(j) = pivot { j } else { 0 };
            terms.extend((0..=last).filter(|&j| !f.redundant(j)).map(Link));
            if !matches!(gain, Scaled { .. }) {
                terms.push(Cross);
            }
        }
        terms.retain(|&t| t != pivot);
        let value = |term: Term, i: usize| match term {
            Base(j) => self.poly[j].1[i],
            Lift(j) => g[i] * self.poly[j].1[i],
            Link(j) => f.unwrap().v[i] * self.poly[j].1[i],
            Cross => g[i] * f.unwrap().v[i],
            Target => self.target[i],
        };
        let rhs: Vector = from_fn(|i| value(pivot, i));
        let size = norm(&rhs);
        let mut m = Mat::from_fn(N, terms.len(), |i, j| value(terms[j], i));
        let scales = m.col_norms();
        if !size.is_normal() || !scales.iter().all(|s| s.is_normal()) {
            return None;
        }
        for row in m.as_mut_slice().chunks_exact_mut(terms.len()) {
            for (v, s) in row.iter_mut().zip(&scales) {
                *v /= s;
            }
        }
        let fit = lstsq_gelsy(&m, &rhs, Some(1e-13)).ok()?;
        let mut previous = 0;
        for tol in [1e-7, 1e-10] {
            let keep: Vec<_> = fit.x.iter().enumerate().filter_map(|(i, a)| (a.abs() > tol * size).then_some(i)).collect();
            if keep.len() == previous || keep.len() > 12 {
                continue;
            }
            previous = keep.len();
            let design = Mat::from_fn(N, keep.len(), |i, j| m[(i, keep[j])]);
            let fit = lstsq_gelsy(&design, &rhs, Some(1e-13)).ok()?;
            if fit.rank != keep.len() {
                continue;
            }
            for snap in [true, false] {
                let [mut p, mut q, mut l, mut b] = from_fn(|_| Expr::zero());
                let coefficients = keep.iter().zip(&fit.x).map(|(&k, &a)| (terms[k], a / scales[k]));
                for (term, a) in coefficients.chain([(pivot, -1.)]) {
                    if !a.is_normal() {
                        return None;
                    }
                    let c = coefficient(a, snap);
                    match term {
                        Base(j) => p = p + c * self.poly[j].0.expr(),
                        Lift(j) => q = q + c * self.poly[j].0.expr(),
                        Link(j) => l = l + c * self.poly[j].0.expr(),
                        Cross => b = c,
                        Target => (),
                    }
                }
                if let Some(f) = f {
                    let t = f.expr();
                    p = p + l * &t;
                    q = q + b * t;
                }
                let law = match gain {
                    Input(i) => p + self.poly[i].0.expr() * q,
                    Response => -p / q,
                    Scaled { num, den, inverse } => {
                        let m = self.poly[num].0.expr() / self.poly[den].0.expr();
                        if inverse { -m * q / p } else { -p / (m * q) }
                    }
                };
                if let Some(e) = self.verify(law) {
                    return Some(e);
                }
            }
        }
        None
    }

    // A quotient satisfies P + y Q + f (L + b y) = 0. Project both
    // polynomial blocks out before looking for the affine coefficients L.
    fn quotient(&self, space: &mut Space<N>) -> Option<Expr> {
        let y = &self.target;
        for (_, v) in &self.poly[1..] {
            if !space.push(from_fn(|r| y[r] * v[r])) {
                return None;
            }
        }
        if !space.push(*y) {
            return self.recover(Response, y, None, Lift(0));
        }
        let tests = space.probes::<W>();
        let project = |v: &Vector| -> Ray { from_fn(|i| dot(v, &tests[i])) };
        let mut span = Space::<W>(Vec::with_capacity(W));
        for f in &self.bank {
            let a = project(&f.v);
            let lifted = from_fn(|r| f.v[r] * y[r]);
            let b = project(&lifted);
            let aa = dot(&a, &a);
            let bb = dot(&b, &b);
            let small = bb < 1e-24 * dot(&lifted, &lifted);
            if small || aa < 1e-24 * dot(&f.v, &f.v) || dot(&a, &b).powi(2) > (1. - 1e-10) * aa * bb {
                let pivot = if small { Cross } else { Link(0) };
                if let Some(law) = self.recover(Response, y, Some(f), pivot) {
                    return Some(law);
                }
                continue;
            }
            span.0.clear();
            if !span.push(a) || !span.push(b) {
                continue;
            }
            for j in 1..=self.x.cols() {
                if f.redundant(j) {
                    continue;
                }
                let column = from_fn(|r| f.v[r] * self.poly[j].1[r]);
                let u = project(&column);
                // A homogeneous numerator may consist of just this term;
                // then its projection vanishes before fitting any siblings.
                if dot(&u, &u) < 1e-24 * dot(&column, &column) || !span.push(u) {
                    if let Some(law) = self.recover(Response, y, Some(f), Link(j)) {
                        return Some(law);
                    }
                    break;
                }
            }
        }
        None
    }

    // A sparse scale can hide a whole affine factor. For each monomial m,
    // test f in span(P, m y L) and span(P, m L/y). The projections of the
    // symmetric cubic tensor are shared by every choice of affine factor.
    fn scaled(&self, space: &Space<N>) -> Option<Expr> {
        let tests = space.probes::<W>();
        let ray = |v: &Vector| -> Ray { from_fn(|i| dot(v, &tests[i])) };
        let features = self
            .bank
            .iter()
            .map(|f| {
                let v = ray(&f.v);
                (v, dot(&v, &v))
            })
            .collect::<Vec<_>>();
        let mut q = Space::<W>(Vec::with_capacity(W));
        let axes = &self.poly[..=self.x.cols()];
        let d = axes.len();
        // Include 1 as axis zero so the tensor covers all lower degrees.
        let mut cubic = vec![[0.; W]; d * (d + 1) * (d + 2) / 6];
        let index = |i: usize, j: usize, k: usize| i * (i + 1) * (i + 2) / 6 + j * (j + 1) / 2 + k;
        for inverse in [true, false] {
            for (den, (_, v)) in axes.iter().enumerate() {
                let m: Vector = if inverse { from_fn(|i| 1. / (v[i] * self.target[i])) } else { from_fn(|i| self.target[i] / v[i]) };
                if !m.iter().all(|z| z.is_finite()) {
                    continue;
                }
                for (i, (_, u)) in axes.iter().enumerate() {
                    for (j, (_, v)) in axes[..=i].iter().enumerate() {
                        let base: Vector = from_fn(|r| m[r] * u[r] * v[r]);
                        for (k, (_, w)) in axes[..=j].iter().enumerate() {
                            cubic[index(i, j, k)] = ray(&from_fn(|r| base[r] * w[r]));
                        }
                    }
                }
                'num: for (num, (arg, u)) in self.poly.iter().enumerate() {
                    let (i, j) = match *arg {
                        One => (0, 0),
                        X(i) => (i + 1, 0),
                        Pair(i, j) => (i + 1, j + 1),
                        _ => unreachable!(),
                    };
                    if den != 0 && (den == i || den == j) {
                        continue;
                    }
                    q.0.clear();
                    for k in 0..d {
                        let id = if k >= i {
                            index(k, i, j)
                        } else if k >= j {
                            index(i, k, j)
                        } else {
                            index(i, j, k)
                        };
                        if !q.push(cubic[id]) {
                            continue 'num;
                        }
                    }
                    let [a, b] = q.probes();
                    for (f, (v, s)) in self.bank.iter().zip(&features) {
                        if dot(v, &a).powi(2) < 1e-15 * s && dot(v, &b).powi(2) < 1e-15 * s {
                            let g = from_fn(|i| m[i] * u[i]);
                            if let Some(e) = self.recover(Scaled { num, den, inverse }, &g, Some(f), Link(0)) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    // For z=P+gQ+(a+bg)f only the last two columns survive projection.
    fn shifted(&self, space: &mut Space<N>, i: usize) -> Option<Expr> {
        space.0.truncate(self.poly.len());
        let g = &self.poly[i].1;
        for (j, (_, v)) in self.poly.iter().enumerate() {
            if self.include(Input(i), j) && !space.push(from_fn(|r| g[r] * v[r])) {
                return None;
            }
        }
        let tests = space.probes::<K>();
        let lifted: [Vector; K] = from_fn(|j| from_fn(|r| g[r] * tests[j][r]));
        let z: [f64; K] = from_fn(|j| dot(&self.target, &tests[j]));
        let w = dot(&z, &z);
        for f in &self.bank {
            let a: [f64; K] = from_fn(|j| dot(&f.v, &tests[j]));
            let b: [f64; K] = from_fn(|j| dot(&f.v, &lifted[j]));
            let (n, m, u) = (dot(&a, &a), dot(&b, &b), dot(&a, &b));
            let (r, s) = (dot(&a, &z), dot(&b, &z));
            // Compare the projection energy to ||z||² without dividing by
            // the Gram determinant. Ignore nearly collinear columns.
            let det = n * m - u * u;
            if det > 1e-8 * n * m
                && m * r * r + n * s * s - 2. * r * s * u > (1. - 1e-10) * w * det
                && let Some(law) = self.recover(Input(i), g, Some(f), Target)
            {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(5..=8).contains(&d) || y.len() < N || y.len() != x.rows() {
        return None;
    }
    let target: Vector = from_fn(|i| y[i]);
    let energy = dot(&target, &target);
    if !energy.is_normal() {
        return None;
    }
    let mut data = Search { x, y, target, poly: Vec::with_capacity((d + 1) * (d + 2) / 2), bank: Vec::with_capacity(7 * d * d) };
    data.poly.push((One, [1.; N]));
    for i in 0..d {
        data.poly.push((X(i), from_fn(|r| x[(r, i)])));
    }
    for i in 0..d {
        let u = data.poly[1 + i].1;
        data.features(X(i), u);
        for j in 0..=i {
            let v = &data.poly[1 + j].1;
            let pair = from_fn(|r| u[r] * v[r]);
            data.poly.push((Pair(i, j), pair));
            if i != j {
                data.features(Pair(i, j), pair);
                data.features(Add(i, j), from_fn(|r| u[r] + x[(r, j)]));
                data.features(Sub(i, j), from_fn(|r| u[r] - x[(r, j)]));
            }
        }
    }
    let mut space = Space(Vec::with_capacity(2 * data.poly.len()));
    let mut r = target;
    for (_, v) in &data.poly {
        if !space.push(*v) {
            return None;
        }
        let q = space.0.last()?;
        axpy(-dot(&r, q), q, &mut r);
    }
    if let Some(e) = data.quotient(&mut space) {
        return Some(e);
    }
    space.0.truncate(data.poly.len());
    if let Some(e) = data.scaled(&space) {
        return Some(e);
    }
    if dot(&r, &r) > 0.36 * energy {
        return None;
    }
    // A proposed gain should restore a quadratic component to the residual.
    // Preserve the univariate squares separately: on a narrow interval the
    // linear and squared columns can be nearly parallel after centering.
    let mut ranked = Vec::with_capacity(data.poly.len());
    for (k, (arg, v)) in data.poly.iter().enumerate().skip(1) {
        if matches!(arg, Pair(i, j) if i == j) {
            continue;
        }
        let center = mean(v);
        let w: Vector = from_fn(|i| r[i] * (v[i] - center));
        let score = space.0.iter().map(|q| dot(&w, q).powi(2)).sum::<f64>() / dot(&w, &w);
        ranked.push((k, score));
    }
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let squares = data.poly.iter().enumerate().filter_map(|(k, (arg, _))| matches!(arg, Pair(i, j) if i == j).then_some(k));
    squares.chain(ranked.iter().take(8).map(|p| p.0)).find_map(|i| data.shifted(&mut space, i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn denominator_without_intercept_and_a_veto_near_zero() {
        let mut rng = Generator::new(3197);
        let mut x = Mat::from_vec(220, 6, rng.uniform_vec(-1.5, 1.5, 220 * 6));
        x[(159, 4)] = 1e-15;
        let mut y: Vec<_> = x.row_iter().map(|u| u[4] * (u[0] - u[1]).sin() / (u[2] * u[3] + 1.8 * u[5])).collect();
        let train = x.slice_rows(0, 160);
        let e = propose(&train, &y[..160]).unwrap();
        assert!(fvu(&values(&e, &x.slice_rows(160, 220)), &y[160..]).unwrap() < 1e-20);
        y[159] = -y[159];
        assert!(propose(&train, &y[..160]).is_none());
    }

    #[test]
    fn shifted_gain_shares_axes_with_the_background() {
        let mut rng = Generator::new(1903);
        let x = Mat::from_vec(212, 7, rng.uniform_vec(-1., 1., 212 * 7));
        let y: Vec<_> = x.row_iter().map(|u| u[0] * u[1] + (u[2].powi(2) - 0.37) * (u[1] * u[3] + u[4] + (u[5] - u[6]).cos())).collect();
        let e = propose(&x.slice_rows(0, 158), &y[..158]).unwrap();
        assert!(fvu(&values(&e, &x.slice_rows(158, 212)), &y[158..]).unwrap() < 1e-20);
    }
}
