//! Recover an arithmetic tree from a multilinear relation. Give each
//! coordinate (including the response) two homogeneous components. A
//! read-once combination by +, -, * or / gives a tensor orthogonal to
//! their row products. The signature of a subtree is rank at most two
//! across its cut: only its numerator and denominator reach its parent.
//! Neither the leaves' transformations nor the tree topology are inputs.
use super::{Chart, Point, Readings};
use eqfind_core::{
    Expr, Fun, Mat,
    linalg::{QrFactor, axpy, cholesky, dot, svd},
};
use std::array::from_fn;

// Keep the full linear certificate overdetermined on the discovery rows.
const N: usize = 200;
const MAX_INPUTS: usize = 6;
const L: usize = 2 << MAX_INPUTS;
const _: () = assert!(N >= L + L / 2);
type Matrix = [f64; 4];
type Trace = [Point; N];
type Vector = [f64; N];
#[derive(Copy, Clone)]
enum Atom {
    Raw,
    Square,
    Cube,
    Unary(Fun),
    Log,
    Root,
}
impl Atom {
    fn at(self, x: f64) -> f64 {
        match self {
            Self::Raw => x,
            Self::Square => x * x,
            Self::Cube => x * x * x,
            Self::Log => x.abs().ln(),
            Self::Root => x.abs().sqrt(),
            Self::Unary(f) => f.apply(x),
        }
    }
    fn expr(self, x: Expr) -> Expr {
        match self {
            Self::Raw => x,
            Self::Square => x.powi(2),
            Self::Cube => x.powi(3),
            Self::Log => x.abs().log(),
            Self::Root => x.abs().sqrt(),
            Self::Unary(f) => x.apply(f),
        }
    }
}
const LEAVES: [Atom; 12] = [
    Atom::Raw,
    Atom::Square,
    Atom::Log,
    Atom::Root,
    Atom::Unary(Fun::Exp),
    Atom::Unary(Fun::Sin),
    Atom::Unary(Fun::Cos),
    Atom::Unary(Fun::Tanh),
    Atom::Unary(Fun::Atan),
    Atom::Unary(Fun::Tan),
    Atom::Cube,
    Atom::Unary(Fun::Abs),
];
struct Axis {
    label: Atom,
    id: usize,
    c: Chart,
    value: Trace,
}
impl Axis {
    fn new(raw: &[f64; N], id: usize, label: Atom) -> Option<Self> {
        let z = raw.map(|v| label.at(v));
        let c = Chart::new(&z)?;
        let value = z.map(|t| c.line(t));
        value.iter().all(|v| v[0].is_finite()).then_some(Self { label, id, c, value })
    }
}
const RESPONSES: [Atom; 13] = [
    Atom::Raw,
    Atom::Square,
    Atom::Cube,
    Atom::Log,
    Atom::Root,
    Atom::Unary(Fun::Exp),
    Atom::Unary(Fun::Asinh),
    Atom::Unary(Fun::Sinh),
    Atom::Unary(Fun::Tan),
    Atom::Unary(Fun::Atan),
    Atom::Unary(Fun::Tanh),
    Atom::Unary(Fun::Atanh),
    Atom::Unary(Fun::Asin),
];
impl Atom {
    fn reverse(self, t: Expr, y: &[f64]) -> Option<Expr> {
        let sign = Expr::float(y[0].signum());
        Some(match self {
            Atom::Raw => t,
            Atom::Square => sign * t.sqrt(),
            Atom::Cube => t.clone().apply(Fun::Sign) * t.abs().pow(&Expr::rat(1, 3)),
            Atom::Log => sign * t.exp(),
            Atom::Root => sign * t.powi(2),
            Atom::Unary(f) => t.apply(match f {
                Fun::Tan => Fun::Atan,
                Fun::Atan => Fun::Tan,
                Fun::Asinh => Fun::Sinh,
                Fun::Sinh => Fun::Asinh,
                Fun::Tanh => Fun::Atanh,
                Fun::Atanh => Fun::Tanh,
                Fun::Asin => Fun::Sin,
                Fun::Exp => Fun::Log,
                _ => return None,
            }),
        })
    }
    fn valid(self, t: &[f64]) -> bool {
        match self {
            Atom::Root | Atom::Log | Atom::Square => t.iter().all(|v| v.signum() == t[0].signum()),
            Atom::Unary(Fun::Tan) => t.iter().all(|v| v.abs() < std::f64::consts::FRAC_PI_2),
            _ => true,
        }
    }
}

struct Panel {
    axes: Vec<Axis>,
    groups: Vec<std::ops::Range<usize>>,
}
impl Panel {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        if x.cols() > MAX_INPUTS || y.len() < N {
            return None;
        }
        let ids = from_fn::<_, N, _>(|i| i * y.len() / N);
        let mut groups = Vec::with_capacity(x.cols() + 1);
        let mut axes: Vec<Axis> = Vec::new();
        for j in 0..=x.cols() {
            // Axis zero is the measured quantity. Input and output
            // transforms differ because only the latter need an inverse.
            let trace = if j == 0 { ids.map(|i| y[i]) } else { ids.map(|i| x[(i, j - 1)]) };
            let start = axes.len();
            let forms: &[Atom] = if j == 0 { &RESPONSES } else { &LEAVES };
            for &f in forms {
                if j == 0 && !f.valid(y) {
                    continue;
                }
                let Some(axis) = Axis::new(&trace, j.saturating_sub(1), f) else { continue };
                // Scale and offset vanish in homogeneous coordinates.
                if axes[start..].iter().any(|a| {
                    (0..8).all(|k| {
                        let h = k * N / 8;
                        let b = a.value[h];
                        let c = axis.value[h];
                        (b[0] * c[1] - b[1] * c[0]).abs() < 1e-8
                    })
                }) {
                    continue;
                }
                axes.push(axis);
            }
            if axes.len() == start {
                return None;
            }
            groups.push(start..axes.len());
        }
        Some(Self { axes, groups })
    }
    fn basis(&self, choice: &[usize], omit: Option<usize>) -> Vec<Vector> {
        let size = 1 << (choice.len() - usize::from(omit.is_some()));
        let mut frame = Vec::with_capacity(size);
        frame.push([1.; N]);
        for (j, &k) in choice.iter().enumerate() {
            if Some(j) == omit {
                continue;
            }
            let v = &self.axes[k].value;
            let n = frame.len();
            frame.resize(2 * n, [0.; N]);
            let (a, b) = frame.split_at_mut(n);
            for (u, z) in a.iter_mut().zip(b) {
                for r in 0..N {
                    z[r] = u[r] * v[r][1];
                    u[r] *= v[r][0];
                }
            }
        }
        frame
    }
}
// Whiten all the factors except the proposed one once per coordinate.
// Rank should reflect a relation, not the conditioning of other inputs.
fn orthogonalize(rows: &mut [Vector]) -> bool {
    for i in 0..rows.len() {
        let (done, next) = rows.split_at_mut(i);
        let row = &mut next[0];
        let length = dot(row, row).sqrt();
        let mut s = length;
        for _ in 0..2 {
            for q in &*done {
                let k = dot(q, row);
                axpy(-k, q, row)
            }
            s = dot(row, row).sqrt();
            if s > length * 0.25 {
                break;
            }
        }
        if !(s > 1e-10 * length && s.is_normal()) {
            return false;
        }
        let gain = s.recip();
        for a in row {
            *a *= gain
        }
    }
    true
}

// A small singular value makes the inverse Cholesky factor large. Only
// inspect its most promising rows. This ranks proposals; the certificate
// below uses an unregularized, pivoted QR of the original product columns.
fn condition(frame: &Mat, coef: &mut Mat, f: &Trace) -> f64 {
    let m = frame.cols();
    let size = 2 * m;
    for ((t, row), point) in coef.as_mut_slice().chunks_exact_mut(size).zip(frame.row_iter()).zip(f) {
        let (u, v) = t.split_at_mut(m);
        for k in 0..m {
            u[k] = row[k] * point[0];
            v[k] = row[k] * point[1]
        }
    }
    let mut gram = coef.gram();
    for j in 0..size {
        gram[(j, j)] += 1e-11
    }
    let Ok(factor) = cholesky(&gram) else { return 0. };
    let mut result = 0f64;
    const CHECK: usize = 6;
    let mut cands = [(0., 0usize); CHECK];
    for i in 0..size {
        let v = 1. / factor[(i, i)];
        if v > cands[CHECK - 1].0 {
            let pos = cands.partition_point(|p| p.0 > v);
            cands.copy_within(pos..CHECK - 1, pos + 1);
            cands[pos] = (v, i);
        }
    }
    for (_, i) in cands {
        let mut x = [0.; L];
        x[i] = 1.;
        let mut energy = 0.;
        for j in (0..=i).rev() {
            let row = factor.row(j);
            let u = x[j] / row[j];
            energy += u * u;
            for k in 0..j {
                x[k] -= u * row[k]
            }
        }
        result = result.max(energy)
    }
    result
}

// An edge carries the ratio of two linear forms. Track the 2x2 change
// of basis separately, so a sparse local expression can be substituted
// without expanding the whole tensor or losing the parent coefficients.
struct Symbol {
    expr: Expr,
    pose: Matrix,
}
fn constant(x: f64) -> Expr {
    if x == 0. {
        Expr::zero()
    } else if x == 1. {
        Expr::one()
    } else if x == -1. {
        -Expr::one()
    } else {
        Expr::float(x)
    }
}
fn transform(c: Matrix, x: Matrix, y: Matrix) -> Matrix {
    from_fn(|i| {
        let a = i / 2;
        let b = i % 2;
        let left = c[0] * x[a] + c[2] * x[a + 2];
        let right = c[1] * x[a] + c[3] * x[a + 2];
        left * y[b] + right * y[b + 2]
    })
}
fn component(q: Matrix, x: &Expr, y: &Expr) -> Expr {
    let [a, b, c, d] = q;
    if a == 0. {
        return constant(b) * x.clone() + constant(c) * y.clone() + constant(d);
    }
    if a.abs() < 1e-4 {
        return (constant(a) * y.clone() + constant(b)) * x.clone() + constant(c) * y.clone() + constant(d);
    }
    let e = d - b * (c / a);
    constant(a) * (x.clone() + constant(c / a)) * (y.clone() + constant(b / a)) + constant(e)
}
struct Line {
    a: f64,
    b: f64,
    row: Matrix,
    cost: usize,
}
impl Line {
    fn new(a: f64, b: f64, f: Matrix, g: Matrix, scale: [usize; 2], tol: f64) -> Option<Self> {
        let mut row = from_fn(|i| a * f[i] + b * g[i]);
        let k = (0..4).max_by(|&i, &j| row[i].abs().total_cmp(&row[j].abs()))?;
        let mut norm = row[k];
        if !norm.is_normal() {
            return None;
        }
        if row[0].abs() > 0.1 * norm.abs() {
            norm = row[0]
        }
        for t in &mut row {
            *t /= norm;
            if t.abs() < tol {
                *t = 0.
            }
        }
        let mut cost = 0;
        for i in 0..2 {
            if row[0] != 0. || row[i + 1] != 0. {
                cost += scale[i] + 1
            }
        }
        cost += row.iter().filter(|v| **v != 0.).count() * 2;
        Some(Self { a: a / norm, b: b / norm, row, cost })
    }
}
impl Symbol {
    fn combine(f: Matrix, g: Matrix, x: Self, y: Self, tol: f64) -> Option<Self> {
        let f = transform(f, x.pose, y.pose);
        let g = transform(g, x.pose, y.pose);
        let sizes = [x.expr.count_ops(), y.expr.count_ops()];
        let mut candidates = Vec::with_capacity(6);
        for (a, b) in [(1., 0.), (0., 1.)].into_iter().chain((0..4).map(|k| (g[k], -f[k]))) {
            if let Some(l) = Line::new(a, b, f, g, sizes, tol) {
                candidates.push(l)
            }
        }
        let mut best = None;
        let mut quality = f64::INFINITY;
        // Each candidate cancels a coefficient or keeps an original
        // direction. Prefer a sparse pair, but not nearly parallel rows.
        for i in &candidates {
            for j in &candidates {
                let det = i.a * j.b - i.b * j.a;
                let area = det.abs() / (i.a.hypot(i.b) * j.a.hypot(j.b));
                if !(area > 1e-4) {
                    continue;
                }
                let price = (i.cost + j.cost) as f64 + 0.001 * j.cost as f64 - 0.08 * area.ln();
                if price < quality {
                    quality = price;
                    best = Some((i, j))
                }
            }
        }
        let (i, j) = best?;
        let mut pose = [j.b, -i.b, -j.a, i.a];
        let u = pose.iter().map(|t| t.abs()).fold(0., f64::max);
        for t in &mut pose {
            *t /= u
        }
        let expr = component(i.row, &x.expr, &y.expr) / component(j.row, &x.expr, &y.expr);
        Some(Self { expr, pose })
    }
}
// Contract a pair only when its four product columns span a plane.
// Replacing the pair by that plane appends one new bit to the remaining
// indices. Bit zero continues to denote the response throughout.
fn factor(p: &Panel, idx: &[usize], mut coeff: Vec<f64>, y: &[f64], tol: f64) -> Option<Expr> {
    let mut axes = idx[1..]
        .iter()
        .map(|&i| {
            let a = &p.axes[i];
            Symbol { expr: a.label.expr(Expr::sym(a.id)), pose: [1., -a.c.center, 0., a.c.unit] }
        })
        .collect::<Vec<_>>();
    while axes.len() > 2 {
        let n = axes.len();
        let mut best = f64::INFINITY;
        let mut pick = None;
        for i in 0..n {
            for j in i + 1..n {
                let step1 = 1 << (i + 1);
                let step2 = 1 << (j + 1);
                let mut sub = Mat::zeros(4, coeff.len() / 4);
                let mut k = 0;
                for pos in 0..coeff.len() {
                    if pos & (step1 | step2) != 0 {
                        continue;
                    }
                    sub[(0, k)] = coeff[pos];
                    sub[(1, k)] = coeff[pos | step2];
                    sub[(2, k)] = coeff[pos | step1];
                    sub[(3, k)] = coeff[pos | step1 | step2];
                    k += 1;
                }
                let v = svd(&sub).ok()?;
                let price = v.s[2] / v.s[1];
                if price < best {
                    best = price;
                    pick = Some((i, j, v))
                }
            }
        }
        if best > 1e-5 {
            return None;
        }
        let (i, j, v) = pick?;
        let g = axes.remove(j);
        let f = axes.remove(i);
        let layer = Symbol::combine(from_fn(|r| v.u[(r, 0)]), from_fn(|r| v.u[(r, 1)]), f, g, tol)?;
        let rest = coeff.len() / 4;
        coeff.truncate(2 * rest);
        for b in 0..2 {
            for r in 0..rest {
                coeff[rest * b + r] = v.s[b] * v.vt[(b, r)]
            }
        }
        axes.push(layer)
    }
    let right = axes.pop()?;
    let left = axes.pop()?;
    let f = transform([coeff[0], coeff[4], coeff[2], coeff[6]], left.pose, right.pose);
    let g = transform([coeff[1], coeff[5], coeff[3], coeff[7]], left.pose, right.pose);
    let response = &p.axes[idx[0]];
    let c = response.c;
    let top = Line::new(c.center, -c.unit, f, g, [0; 2], tol)?;
    let bottom = Line::new(1., 0., f, g, [0; 2], tol)?;
    let gain = -c.unit * bottom.a / top.b;
    let e = constant(gain) * component(top.row, &left.expr, &right.expr) / component(bottom.row, &left.expr, &right.expr);
    response.label.reverse(e, y)
}
fn certify(p: &Panel, idx: &[usize], input: &Readings) -> Option<Expr> {
    let m = p.basis(idx, None);
    let k = m.len();
    let a = Mat::from_vec(k, N, m.into_flattened());
    let qr = QrFactor::pivoted_rows(&a);
    let rank = (0..k).find(|&j| qr.r_col(j)[j].abs() < 1e-9 * qr.r_col(0)[0].abs())?;
    let mut w = [0.; L];
    let mut rhs = qr.r_col(rank)[..rank].to_vec();
    w[qr.perm()[rank]] = 1.;
    for j in (0..rank).rev() {
        let v = qr.r_col(j);
        let s = -rhs[j] / v[j];
        w[qr.perm()[j]] = s;
        for i in 0..j {
            rhs[i] += s * v[i]
        }
    }
    // Prefer a sparse change of basis; keep small coefficients if needed.
    for tol in [1e-10, 2e-14] {
        if let Some(e) = factor(p, idx, w[..k].to_vec(), input.y, tol)
            && input.loss(&e).is_some()
        {
            return Some(e);
        }
    }
    None
}

pub(super) fn propose(input: &Readings) -> Option<Expr> {
    let p = Panel::new(input.x, input.y)?;
    let mut choice = p.groups.iter().map(|g| g.start).collect::<Vec<_>>();
    if let Some(e) = certify(&p, &choice, input) {
        return Some(e);
    }
    // Learn the leaf charts first. The response can then change gauge
    // or reveal a nonlinear observation channel.
    for phase in 0..4 {
        let mut changed = false;
        let begin = usize::from(phase < 2);
        for j in begin..choice.len() {
            let mut f = p.basis(&choice, Some(j));
            if !orthogonalize(&mut f) {
                continue;
            }
            let mut score = 0.;
            let mut pick = choice[j];
            let h = Mat::from_fn(N, f.len(), |i, j| f[j][i]);
            let mut coef = Mat::zeros(N, 2 * f.len());
            for k in p.groups[j].clone() {
                let t = condition(&h, &mut coef, &p.axes[k].value);
                if t > score {
                    score = t;
                    pick = k
                }
            }
            if choice[j] != pick {
                changed = true;
                choice[j] = pick;
                if score > 1e7
                    && let Some(e) = certify(&p, &choice, input)
                {
                    return Some(e);
                }
            }
        }
        if !changed && phase >= 2 {
            break;
        }
    }
    certify(&p, &choice, input)
}
