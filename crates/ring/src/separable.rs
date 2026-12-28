use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{self, allclose, argmin, argsort, dot, mean, ptp};
use eqfind_core::{Columns, Expr, Mat};

use crate::ring::Kind;
use crate::tower::{Diagnostic, Tower, letter};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Curve {
    Linear,
    Exp,
    Log,
    Sqrt,
    Inv,
    Sin,
    Tanh,
    Atan,
    Sat,
    Asinh,
    Norm,
    Lognorm,
    Square,
}

const CURVES: [Curve; 13] = [
    Curve::Linear,
    Curve::Exp,
    Curve::Log,
    Curve::Sqrt,
    Curve::Inv,
    Curve::Sin,
    Curve::Tanh,
    Curve::Atan,
    Curve::Sat,
    Curve::Asinh,
    Curve::Norm,
    Curve::Lognorm,
    Curve::Square,
];

impl Curve {
    fn name(self) -> &'static str {
        match self {
            Curve::Linear => "linear",
            Curve::Exp => "exp",
            Curve::Log => "log",
            Curve::Sqrt => "sqrt",
            Curve::Inv => "inv",
            Curve::Sin => "sin",
            Curve::Tanh => "tanh",
            Curve::Atan => "atan",
            Curve::Sat => "sat",
            Curve::Asinh => "asinh",
            Curve::Norm => "norm",
            Curve::Lognorm => "lognorm",
            Curve::Square => "square",
        }
    }

    fn shift(self) -> bool {
        matches!(self, Curve::Sin | Curve::Tanh | Curve::Atan | Curve::Sat | Curve::Asinh | Curve::Norm | Curve::Lognorm | Curve::Square)
    }

    fn positive(self) -> bool {
        matches!(self, Curve::Log | Curve::Sqrt | Curve::Inv)
    }

    fn letter(self) -> Option<Kind> {
        Some(match self {
            Curve::Exp => Kind::Exp,
            Curve::Log => Kind::Log,
            Curve::Sqrt => Kind::Sqrt,
            Curve::Inv => Kind::Inv,
            Curve::Sin => Kind::Sin,
            Curve::Tanh => Kind::Tanh,
            Curve::Atan => Kind::Atan,
            Curve::Asinh => Kind::Asinh,
            Curve::Norm => Kind::Norm,
            Curve::Lognorm => Kind::Lognorm,
            Curve::Linear | Curve::Sat | Curve::Square => return None,
        })
    }

    #[inline]
    fn eval(self, t: f64) -> (f64, f64) {
        match self {
            Curve::Linear => (t, 1.),
            Curve::Square => (t * t, 2. * t),
            Curve::Sat => {
                let w = 1. / (1. + t * t).sqrt();
                (t * w, w * w * w)
            }
            _ => {
                let kind = self.letter().expect("a generator of the ring");
                let f = kind.value(t);
                (f, kind.slope(t, f))
            }
        }
    }

    #[inline]
    fn value(self, t: f64) -> f64 {
        match self {
            Curve::Linear => t,
            Curve::Square => t * t,
            Curve::Sat => t * (1. / (1. + t * t).sqrt()),
            _ => self.letter().expect("a generator of the ring").value(t),
        }
    }

    fn admits(self, t: &[f64]) -> bool {
        self.letter().is_none_or(|kind| kind.admits(t))
    }

    fn symbolic(self, t: &Expr) -> Expr {
        match self {
            Curve::Linear => t.clone(),
            Curve::Square => t * t,
            Curve::Sat => saturation(t),
            _ => self.letter().expect("a generator of the ring").render(t),
        }
    }
}

fn saturation(t: &Expr) -> Expr {
    t / (1 + t * t).sqrt()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Warp {
    Square,
    Exp,
    Log,
    Reciprocal,
    Sqrt,
}

impl Warp {
    fn name(self) -> &'static str {
        match self {
            Warp::Square => "affine_square",
            Warp::Exp => "affine_exp",
            Warp::Log => "affine_log",
            Warp::Reciprocal => "affine_reciprocal",
            Warp::Sqrt => "affine_sqrt",
        }
    }

    fn inverse(self, t: &Expr, k: f64) -> Expr {
        let k = Expr::float(k);
        match self {
            Warp::Exp => t.log() / k,
            Warp::Square => 2 * t / (1 + (1 + 4 * k * t).sqrt()),
            Warp::Reciprocal => t / (1 - k * t),
            Warp::Log => (t.exp() - 1) / k,
            Warp::Sqrt => (t * t - 1) / k,
        }
    }
}

struct Warped {
    h: Vec<f64>,
    derivative: Vec<f64>,
    origin: f64,
    scale: f64,
}

fn warp(kind: Warp, z: &[f64], k: f64) -> Option<Warped> {
    let (mut h, mut derivative): (Vec<f64>, Vec<f64>) = match kind {
        Warp::Exp => {
            if k.abs() > 30. || k.abs() < 1e-8 {
                return None;
            }
            z.iter()
                .map(|&z| {
                    let h = (k * z).exp();
                    (h, z * h)
                })
                .unzip()
        }
        Warp::Square => {
            if k.abs() > 0.5 {
                return None;
            }
            z.iter().map(|&z| (z + k * z * z, z * z)).unzip()
        }
        _ if k.abs() >= 1. || k.abs() < 1e-8 => return None,
        Warp::Reciprocal => z
            .iter()
            .map(|&z| {
                let h = z / (1. + k * z);
                (h, -h * h)
            })
            .unzip(),
        Warp::Log => z.iter().map(|&z| ((k * z).ln_1p(), z / (1. + k * z))).unzip(),
        Warp::Sqrt => z
            .iter()
            .map(|&z| {
                let h = (1. + k * z).sqrt();
                (h, 0.5 * z / h)
            })
            .unzip(),
    };
    let origin = mean(&h);
    h.iter_mut().for_each(|v| *v -= origin);
    let scale = norm2(&h);
    h.iter_mut().for_each(|v| *v /= scale);
    let middle = mean(&derivative);
    derivative.iter_mut().for_each(|v| *v -= middle);
    let along = dot(&derivative, &h);
    for (d, &h) in derivative.iter_mut().zip(&h) {
        *d = (*d - along * h) / scale;
    }
    Some(Warped { h, derivative, origin, scale })
}

#[derive(Clone, Copy, Debug)]
enum Inverse {
    Identity,
    Sinh,
    Tan,
    Unsaturation,
    Atanh,
    Log,
    Asinh,
    Exp(i64),
    Square(i64),
    Sqrt(i64),
    Reciprocal,
    Atan,
    Asin,
    Sin,
    Tanh,
    Saturation,
    Logistic,
    Affine { center: f64, radius: f64, warp: Warp, k: f64 },
}

impl Inverse {
    fn apply(self, t: &Expr) -> Expr {
        match self {
            Inverse::Identity => t.clone(),
            Inverse::Sinh => t.sinh(),
            Inverse::Tan => t.tan(),
            Inverse::Unsaturation => t / (1 - t * t).sqrt(),
            Inverse::Atanh => t.atanh(),
            Inverse::Log => t.log(),
            Inverse::Asinh => t.asinh(),
            Inverse::Exp(sign) => sign * t.exp(),
            Inverse::Square(sign) => sign * t.powi(2),
            Inverse::Sqrt(sign) => sign * t.sqrt(),
            Inverse::Reciprocal => t.recip(),
            Inverse::Atan => t.atan(),
            Inverse::Asin => t.asin(),
            Inverse::Sin => t.sin(),
            Inverse::Tanh => t.tanh(),
            Inverse::Saturation => saturation(t),
            Inverse::Logistic => (1 + (-t).exp()).recip(),
            Inverse::Affine { center, radius, warp, k } => Expr::float(center) + Expr::float(radius) * warp.inverse(t, k),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Chart {
    name: &'static str,
    mean: f64,
    size: f64,
    inverse: Inverse,
}

fn norm2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn extremes(v: &[f64]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in v {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        lo = lo.min(x);
        hi = hi.max(x);
    }
    (lo, hi)
}

fn charts(y: &[f64]) -> Vec<(&'static str, Vec<f64>, Inverse)> {
    let (lo, hi) = extremes(y);
    let reach = if hi > -lo { hi } else { -lo };
    let map = |f: &dyn Fn(f64) -> f64| y.iter().map(|&v| f(v)).collect::<Vec<f64>>();
    let mut out = vec![
        ("identity", y.to_vec(), Inverse::Identity),
        ("asinh", map(&f64::asinh), Inverse::Sinh),
        ("atan", map(&f64::atan), Inverse::Tan),
        ("saturate", map(&|v| v / 1f64.hypot(v)), Inverse::Unsaturation),
    ];
    if reach < 12. {
        out.push(("tanh", map(&f64::tanh), Inverse::Atanh));
    }
    if reach < 40. {
        out.push(("exp", map(&f64::exp), Inverse::Log));
        out.push(("sinh", map(&f64::sinh), Inverse::Asinh));
    }
    if lo >= 0. || hi <= 0. {
        let sign = if lo >= 0. { 1 } else { -1 };
        let s = sign as f64;
        if lo > 0. || hi < 0. {
            out.push(("log", map(&|v| (s * v).ln()), Inverse::Exp(sign)));
        }
        out.push(("sqrt", map(&|v| (s * v).sqrt()), Inverse::Square(sign)));
        out.push(("square", map(&|v| v * v), Inverse::Sqrt(sign)));
    }
    if extremes(&map(&f64::abs)).0 > 0. {
        out.push(("reciprocal", map(&|v| 1. / v), Inverse::Reciprocal));
    }
    if reach < std::f64::consts::FRAC_PI_2 {
        out.push(("tan", map(&f64::tan), Inverse::Atan));
        out.push(("sin", map(&f64::sin), Inverse::Asin));
    }
    if reach <= 1. {
        out.push(("asin", map(&f64::asin), Inverse::Sin));
        let bound = 1. - f64::EPSILON / 2.;
        out.push(("atanh", map(&|v| v.max(-bound).min(bound).atanh()), Inverse::Tanh));
    }
    if reach < 1. {
        out.push(("unsaturate", map(&|v| v / (1. - v * v).sqrt()), Inverse::Saturation));
        if lo > 0. {
            out.push(("logit", map(&|v| (v / (1. - v)).ln()), Inverse::Logistic));
        }
    }
    out
}

#[derive(Clone, Debug)]
struct Cut {
    loss: f64,
    parts: [Vec<usize>; 2],
    directions: [Vec<f64>; 2],
}

struct Panel {
    n: usize,
    xs: Vec<Vec<f64>>,
    y: Mat,
    charts: Vec<Vec<f64>>,
}

impl Panel {
    fn project(&self, part: &[usize], a: &[f64]) -> Vec<f64> {
        let mut z = vec![0.; self.n];
        for (&v, &w) in part.iter().zip(a) {
            linalg::axpy(w, &self.xs[v], &mut z);
        }
        z
    }
}

fn powers(z: &[f64], degree: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![1.; z.len()]];
    for p in 1..=degree {
        let next = out[p - 1].iter().zip(z).map(|(a, b)| a * b).collect();
        out.push(next);
    }
    out
}

fn sketch(panel: &Panel) -> Option<Mat> {
    let (n, d) = (panel.n, panel.xs.len());
    let ones = vec![1.; n];
    let x = |i: usize| if i < d { &panel.xs[i] } else { &ones };
    let triples = combinations_with_replacement(d + 1, 3);
    let design = Mat::from_fn(n, triples.len(), |r, m| {
        let t = &triples[m];
        x(t[0])[r] * x(t[1])[r] * x(t[2])[r]
    });
    let c = linalg::lstsq_mat(&design, &panel.y, None).ok()?.x;
    let fitted = design.matmul(&c);
    let mut misses = vec![0.; panel.charts.len()];
    for r in 0..n {
        for (miss, (a, b)) in misses.iter_mut().zip(panel.y.row(r).iter().zip(fitted.row(r))) {
            *miss += (a - b) * (a - b);
        }
    }
    misses.iter_mut().for_each(|v| *v = v.sqrt());
    let col = argmin(&misses);
    let mut grad = vec![vec![0.; n]; d];
    for (m, t) in triples.iter().enumerate() {
        let weight = c[(m, col)];
        for (a, b, e) in [(t[0], t[1], t[2]), (t[1], t[0], t[2]), (t[2], t[0], t[1])] {
            if a < d {
                let (u, v) = (x(b), x(e));
                for ((g, &u), &v) in grad[a].iter_mut().zip(u).zip(v) {
                    *g += weight * u * v;
                }
            }
        }
    }
    Some(Mat::from_fn(d, d, |a, b| dot(&grad[a], &grad[b])))
}

fn direction_fit(panel: &Panel, parts: &[Vec<usize>; 2], start: &[Vec<f64>; 2], degree: usize, steps: usize) -> Option<(f64, [Vec<f64>; 2])> {
    let n = panel.n;
    let exponents: Vec<(usize, usize)> = (0..=degree).flat_map(|r| (0..=r).map(move |c| (r - c, c))).collect();
    let mut directions = start.clone();
    let mut best = f64::INFINITY;
    let mut solution = start.clone();
    for step in 0..=steps {
        let s = powers(&panel.project(&parts[0], &directions[0]), degree);
        let t = powers(&panel.project(&parts[1], &directions[1]), degree);
        let design = Mat::from_fn(n, exponents.len(), |r, m| s[exponents[m].0][r] * t[exponents[m].1][r]);
        let (q, r) = linalg::qr(&design);
        let c = q.t_matmul(&panel.y);
        let fitted = q.matmul(&c);
        let mut misses = vec![0.; panel.charts.len()];
        for row in 0..n {
            for (miss, (a, b)) in misses.iter_mut().zip(panel.y.row(row).iter().zip(fitted.row(row))) {
                *miss += (a - b) * (a - b);
            }
        }
        misses.iter_mut().for_each(|v| *v = v.sqrt());
        let col = argmin(&misses);
        if misses[col] >= best {
            break;
        }
        best = misses[col];
        solution = directions.clone();
        if step == steps || best < 1e-10 {
            break;
        }
        let coefficients = linalg::lstsq(&r, &c.col(col), None).ok()?.x;
        let (mut ds, mut dt) = (vec![0.; n], vec![0.; n]);
        for (&(i, j), &w) in exponents.iter().zip(&coefficients) {
            if i > 0 {
                let weight = w * i as f64;
                for ((d, &a), &b) in ds.iter_mut().zip(&s[i - 1]).zip(&t[j]) {
                    *d += weight * (a * b);
                }
            }
            if j > 0 {
                let weight = w * j as f64;
                for ((d, &a), &b) in dt.iter_mut().zip(&s[i]).zip(&t[j - 1]) {
                    *d += weight * (a * b);
                }
            }
        }
        let width = parts[0].len() + parts[1].len();
        let mut jt = Mat::from_fn(n, width, |row, v| {
            if v < parts[0].len() { panel.xs[parts[0][v]][row] * ds[row] } else { panel.xs[parts[1][v - parts[0].len()]][row] * dt[row] }
        });
        let inside = q.matmul(&q.t_matmul(&jt));
        for (a, b) in jt.as_mut_slice().iter_mut().zip(inside.as_slice()) {
            *a -= b;
        }
        let miss: Vec<f64> = (0..n).map(|row| panel.y[(row, col)] - fitted[(row, col)]).collect();
        let delta = linalg::lstsq(&jt, &miss, Some(1e-7)).ok()?.x;
        let (first, second) = delta.split_at(parts[0].len());
        for (direction, change) in directions.iter_mut().zip([first, second]) {
            direction.iter_mut().zip(change).for_each(|(a, b)| *a += b);
            let length = norm2(direction);
            direction.iter_mut().for_each(|a| *a /= length);
        }
    }
    Some((best, solution))
}

fn cuts(panel: &Panel) -> Option<Vec<Cut>> {
    let d = panel.xs.len();
    let gram = sketch(panel)?;
    let mut proposals = Vec::new();
    for mask in 1usize..1 << (d - 1) {
        let side = |v: usize| v > 0 && mask >> (v - 1) & 1 == 1;
        let parts = [(0..d).filter(|&v| !side(v)).collect::<Vec<_>>(), (0..d).filter(|&v| side(v)).collect::<Vec<_>>()];
        let mut directions = [Vec::new(), Vec::new()];
        for (direction, part) in directions.iter_mut().zip(&parts) {
            let block = Mat::from_fn(part.len(), part.len(), |a, b| gram[(part[a], part[b])]);
            let (_, vectors) = linalg::eigh(&block).ok()?;
            *direction = vectors.col(part.len() - 1);
        }
        let (loss, _) = direction_fit(panel, &parts, &directions, 4, 0)?;
        proposals.push(Cut { loss, parts, directions });
    }
    proposals.sort_by(|a, b| a.loss.total_cmp(&b.loss));
    let mut refined = Vec::new();
    for cut in proposals.into_iter().take(6) {
        let (loss, directions) = direction_fit(panel, &cut.parts, &cut.directions, 6, 5)?;
        refined.push(Cut { loss, parts: cut.parts, directions });
    }
    refined.sort_by(|a, b| a.loss.total_cmp(&b.loss));
    Some(refined)
}

fn basis(z: &[f64]) -> Vec<Vec<f64>> {
    let n = z.len();
    let p = powers(z, 7);
    let (q, _) = linalg::qr(&Mat::from_fn(n, 8, |r, c| p[c][r]));
    let scale = (n as f64).sqrt();
    (1..8).map(|c| (0..n).map(|r| q[(r, c)] * scale).collect()).collect()
}

fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for k in 0..3 {
        let mut pivot = k;
        for r in k + 1..3 {
            if a[r][k].abs() > a[pivot][k].abs() {
                pivot = r;
            }
        }
        a.swap(k, pivot);
        b.swap(k, pivot);
        if a[k][k] == 0. {
            return None;
        }
        for r in k + 1..3 {
            let factor = a[r][k] / a[k][k];
            for c in k..3 {
                a[r][c] -= factor * a[k][c];
            }
            b[r] -= factor * b[k];
        }
    }
    let mut x = [0.; 3];
    for k in (0..3).rev() {
        let mut s = b[k];
        for c in k + 1..3 {
            s -= a[k][c] * x[c];
        }
        x[k] = s / a[k][k];
    }
    Some(x)
}

fn score(y: &[f64], f: &[f64], g: &[f64]) -> Option<f64> {
    let n = y.len() as f64;
    let (mut cross, mut ffg, mut fgg, mut ffgg) = (0., 0., 0., 0.);
    let (mut fy, mut gy, mut fgy) = (0., 0., 0.);
    for ((&f, &g), &y) in f.iter().zip(g).zip(y) {
        let fg = f * g;
        cross += fg;
        ffg += f * fg;
        fgg += fg * g;
        ffgg += fg * fg;
        fy += f * y;
        gy += g * y;
        fgy += fg * y;
    }
    let h = [[1., cross, ffg], [cross, 1., fgg], [ffg, fgg, ffgg - cross * cross / n]];
    let rhs = [fy, gy, fgy];
    let x = solve3(h, rhs)?;
    Some(1. - (rhs[0] * x[0] + rhs[1] * x[1] + rhs[2] * x[2]))
}

fn leading_right(m: &Mat) -> Option<Vec<f64>> {
    Some(linalg::svd(m).ok()?.vt.row(0).to_vec())
}

fn combine(columns: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; columns[0].len()];
    for (column, &w) in columns.iter().zip(v) {
        linalg::axpy(w, column, &mut out);
    }
    out
}

fn condition(fixed: &[Vec<f64>], basis: &[Vec<f64>], charts: &[Vec<f64>], lstsq: bool) -> Option<Vec<Vec<f64>>> {
    let n = basis[0].len();
    let ones = vec![1.; n];
    let e = |k: usize| if k == 0 { &ones } else { &basis[k - 1] };
    let slot = |a: usize| match a {
        0 => (0, 0),
        1 => (1, 0),
        2..9 => (0, a - 1),
        _ => (1, a - 8),
    };
    let products: Vec<Vec<f64>> = if lstsq {
        Vec::new()
    } else {
        (0..8).flat_map(|k| (k..8).map(move |l| (k, l))).map(|(k, l)| e(k).iter().zip(e(l)).map(|(a, b)| a * b).collect()).collect()
    };
    let pair_index = |k: usize, l: usize| {
        let (k, l) = if k <= l { (k, l) } else { (l, k) };
        k * 8 - k * (k + 1) / 2 + l
    };
    let mut out = Vec::with_capacity(fixed.len());
    let mut weights = [vec![0.; n], vec![0.; n]];
    for (f, y) in fixed.iter().zip(charts) {
        let c = if lstsq {
            let design = Mat::from_fn(n, 16, |r, a| {
                let (p, k) = slot(a);
                if p == 0 { e(k)[r] } else { f[r] * e(k)[r] }
            });
            linalg::lstsq(&design, y, Some(1e-9)).ok()?.x
        } else {
            for (i, &v) in f.iter().enumerate() {
                weights[0][i] = v;
                weights[1][i] = v * v;
            }
            let mut moments = [[0.; 36]; 3];
            for (index, product) in products.iter().enumerate() {
                moments[0][index] = product.iter().sum();
                moments[1][index] = dot(&weights[0], product);
                moments[2][index] = dot(&weights[1], product);
            }
            let gram = Mat::from_fn(16, 16, |a, b| {
                let ((p, k), (q, l)) = (slot(a), slot(b));
                moments[p + q][pair_index(k, l)]
            });
            let fy: Vec<f64> = f.iter().zip(y).map(|(a, b)| a * b).collect();
            let rhs: Vec<f64> = (0..16)
                .map(|a| {
                    let (p, k) = slot(a);
                    if p == 0 { dot(e(k), y) } else { dot(e(k), &fy) }
                })
                .collect();
            linalg::solve(&gram, &rhs).ok()?
        };
        let pair = Mat::from_fn(2, 7, |r, k| c[2 + 7 * r + k]);
        out.push(combine(basis, &leading_right(&pair)?));
    }
    Some(out)
}

fn shapes(a: &[Vec<f64>], b: &[Vec<f64>], charts: &[Vec<f64>]) -> Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let n = a[0].len();
    let design = Mat::from_fn(n, 24, |r, c| match c {
        0 => 1.,
        1..8 => a[c - 1][r],
        8..15 => b[c - 8][r],
        _ => a[(c - 15) / 3][r] * b[(c - 15) % 3][r],
    });
    let y = Mat::from_fn(n, charts.len(), |r, c| charts[c][r]);
    let c = linalg::lstsq_mat(&design, &y, None).ok()?.x;
    let mut f = Vec::with_capacity(charts.len());
    for chart in 0..charts.len() {
        let init = Mat::from_fn(7, 4, |k, l| {
            if l == 0 {
                c[(1 + k, chart)]
            } else if k < 3 {
                c[(15 + 3 * k + l - 1, chart)]
            } else {
                0.
            }
        });
        let u = linalg::svd(&init).ok()?.u.col(0);
        f.push(combine(a, &u));
    }

    let leverage = [a, b]
        .iter()
        .map(|k| (0..n).map(|r| k.iter().map(|column| column[r] * column[r]).sum::<f64>()).fold(f64::NEG_INFINITY, f64::max))
        .fold(f64::NEG_INFINITY, f64::max)
        / n as f64;
    let careful = leverage > 0.9;

    let mut g = Vec::new();
    for _ in 0..3 {
        g = condition(&f, b, charts, careful)?;
        f = condition(&g, a, charts, careful)?;
    }
    if careful {
        let both = Mat::from_fn(n, 14, |r, c| if c < 7 { a[c][r] } else { b[c - 7][r] });
        let c = linalg::lstsq_mat(&both, &y, Some(1e-10)).ok()?.x;
        let scale = (n as f64).sqrt();
        let unit = |v: &[f64]| v.iter().map(|x| x / scale).collect::<Vec<f64>>();
        for chart in 0..charts.len() {
            let additive = |columns: &[Vec<f64>], offset: usize| {
                let weights: Vec<f64> = (0..7).map(|k| c[(offset + k, chart)]).collect();
                let mut h = combine(columns, &weights);
                let factor = scale / norm2(&h).max(1e-12);
                h.iter_mut().for_each(|v| *v *= factor);
                h
            };
            let (u, v) = (additive(a, 0), additive(b, 7));
            let y = &charts[chart];
            if score(y, &unit(&u), &unit(&v))? < score(y, &unit(&f[chart]), &unit(&g[chart]))? {
                f[chart] = u;
                g[chart] = v;
            }
        }
    }
    Some((f, g))
}

fn solve_small(h: &[[f64; 2]; 2], rhs: &[f64; 2], size: usize) -> [f64; 2] {
    if size == 1 {
        return [rhs[0] / h[0][0], 0.];
    }
    let (top, bottom) = if h[1][0].abs() > h[0][0].abs() { (1, 0) } else { (0, 1) };
    let factor = h[bottom][0] / h[top][0];
    let pivot = h[bottom][1] - factor * h[top][1];
    let x1 = (rhs[bottom] - factor * rhs[top]) / pivot;
    [(rhs[top] - h[top][1] * x1) / h[top][0], x1]
}

fn seeds(kind: Curve, lo: f64, hi: f64) -> Vec<(f64, f64)> {
    let geomspace = |start: f64, stop: f64, count: usize| -> Vec<f64> {
        let (first, last) = (start.log10(), stop.log10());
        let step = (last - first) / (count - 1) as f64;
        (0..count)
            .map(|i| {
                if i == 0 {
                    start
                } else if i == count - 1 {
                    stop
                } else {
                    10f64.powf(i as f64 * step + first)
                }
            })
            .collect()
    };
    if kind.positive() {
        const F: [f64; 11] = [0.04, 0.12, 0.25, 0.4, 0.55, 0.7, 0.82, 0.92, 0.97, 0.995, 0.9999];
        F.iter().map(|f| -f / lo).chain(F.iter().map(|f| -f / hi)).map(|a| (a, 0.)).collect()
    } else if kind == Curve::Exp {
        let f = geomspace(0.04, 3., 12);
        f.iter().copied().chain(f.iter().map(|v| -v)).map(|a| (a.max(30. / lo).min(30. / hi), 0.)).collect()
    } else if kind == Curve::Square {
        const B: [f64; 8] = [0., 0.2, 0.5, 1., 2., 4., 8., 16.];
        B.iter().copied().chain(B[1..].iter().map(|b| -b)).map(|b| (1., b)).collect()
    } else if kind.shift() {
        const B: [f64; 13] = [-1.6, -1., -0.6, -0.35, -0.18, -0.08, 0., 0.08, 0.18, 0.35, 0.6, 1., 1.6];
        geomspace(0.08, 3.5, 12).into_iter().flat_map(|a| B.iter().map(move |&b| (a, b))).collect()
    } else {
        vec![(1., 0.)]
    }
}

struct Curves {
    params: Vec<[(f64, f64); 13]>,
    images: Vec<Vec<Vec<f64>>>,
}

fn curves(z: &[f64], targets: &[&[f64]]) -> Curves {
    let n = z.len();
    let (lo, hi) = extremes(z);
    let mut out = Curves { params: vec![[(0., 0.); 13]; targets.len()], images: vec![Vec::with_capacity(13); targets.len()] };
    let mut f = vec![0.; n];
    let mut df = vec![0.; n];
    let mut rows = [vec![0.; n], vec![0.; n]];
    for (at, kind) in CURVES.into_iter().enumerate() {
        let starts = seeds(kind, lo, hi);
        let mut best_seed = vec![(f64::NEG_INFINITY, 0usize); targets.len()];
        let mut poisoned = vec![false; targets.len()];
        for (s, &(a, b)) in starts.iter().enumerate() {
            for (v, &z) in f.iter_mut().zip(z) {
                *v = kind.value(a * z + b);
            }
            let middle = mean(&f);
            f.iter_mut().for_each(|v| *v -= middle);
            let length = norm2(&f);
            f.iter_mut().for_each(|v| *v /= length);
            for ((best, poisoned), target) in best_seed.iter_mut().zip(&mut poisoned).zip(targets) {
                let gain = dot(target, &f).abs();
                if !*poisoned && (gain.is_nan() || gain > best.0) {
                    *best = (gain, s);
                    *poisoned = gain.is_nan();
                }
            }
        }
        for (target_index, target) in targets.iter().enumerate() {
            let (mut a, mut b) = starts[best_seed[target_index].1];
            let mut best = f64::NEG_INFINITY;
            let mut params = (0., 0.);
            let mut image = vec![0.; n];
            for it in 0..9 {
                for ((f, df), &z) in f.iter_mut().zip(&mut df).zip(z) {
                    (*f, *df) = kind.eval(a * z + b);
                }
                let middle = mean(&f);
                f.iter_mut().for_each(|v| *v -= middle);
                let scale = norm2(&f);
                f.iter_mut().for_each(|v| *v /= scale);
                let gain = dot(target, &f);
                let keep = gain.abs() > best;
                if keep {
                    params = (a, b);
                    best = gain.abs();
                    image.copy_from_slice(&f);
                }
                if kind == Curve::Linear || it == 8 {
                    break;
                }
                let mut size = 0;
                if kind != Curve::Square {
                    for ((r, &d), &z) in rows[size].iter_mut().zip(&df).zip(z) {
                        *r = d * z;
                    }
                    size += 1;
                }
                if kind.shift() {
                    rows[size].copy_from_slice(&df);
                    size += 1;
                }
                for row in &mut rows[..size] {
                    let middle = mean(row);
                    row.iter_mut().for_each(|v| *v -= middle);
                    let along = dot(row, &f);
                    let factor = gain / scale;
                    for (r, &f) in row.iter_mut().zip(&f) {
                        *r = (*r - along * f) * factor;
                    }
                }
                let mut h = [[0.; 2]; 2];
                let mut rhs = [0.; 2];
                for i in 0..size {
                    for j in 0..size {
                        h[i][j] = dot(&rows[i], &rows[j]);
                    }
                    rhs[i] = dot(&rows[i], target);
                }
                let trace: f64 = (0..size).map(|i| h[i][i]).sum();
                let ridge = f64::max(1e-10, f64::EPSILON * n as f64 * trace);
                for (i, row) in h.iter_mut().enumerate().take(size) {
                    row[i] += ridge;
                }
                let mut delta = solve_small(&h, &rhs, size);
                let last = size - 1;
                if kind != Curve::Square {
                    let limit = f64::max(1., (delta[0] / a).abs() / 0.6);
                    delta.iter_mut().for_each(|v| *v /= limit);
                }
                if kind.shift() {
                    let limit = f64::max(1., delta[last].abs());
                    delta.iter_mut().for_each(|v| *v /= limit);
                    b += if keep { delta[last] } else { 0.5 * (params.1 - b) };
                }
                if kind != Curve::Square {
                    a += if keep { delta[0] } else { 0.5 * (params.0 - a) };
                    if kind.positive() {
                        a = a.max(-0.999999 / hi).min(-0.999999 / lo);
                    } else if kind == Curve::Exp {
                        a = a.max(30. / lo).min(30. / hi);
                    }
                }
            }
            out.params[target_index][at] = params;
            out.images[target_index].push(image);
        }
    }
    out
}

struct Proposal {
    chart: usize,
    kinds: [Curve; 2],
    p: Vec<f64>,
}

fn proposals(panel: &Panel, cut: &Cut, charts: &[Vec<f64>]) -> Option<Vec<Proposal>> {
    let n = panel.n;
    let z = [panel.project(&cut.parts[0], &cut.directions[0]), panel.project(&cut.parts[1], &cut.directions[1])];
    let (f, g) = shapes(&basis(&z[0]), &basis(&z[1]), charts)?;
    let scale = (n as f64).sqrt();
    let unit = |v: &[f64]| v.iter().map(|x| x / scale).collect::<Vec<f64>>();
    let mut quality = Vec::with_capacity(charts.len());
    for (y, (f, g)) in charts.iter().zip(f.iter().zip(&g)) {
        quality.push(score(y, &unit(f), &unit(g))?);
    }
    let least = extremes(&quality).0;
    let bound = if least * 4. > 0.015 { least * 4. } else { 0.015 };
    let selected: Vec<usize> = (0..charts.len()).filter(|&c| quality[c] < bound).collect();
    if least > 0.04 {
        return Some(Vec::new());
    }
    let left = curves(&z[0], &selected.iter().map(|&c| f[c].as_slice()).collect::<Vec<_>>());
    let right = curves(&z[1], &selected.iter().map(|&c| g[c].as_slice()).collect::<Vec<_>>());
    let mut scores = Vec::with_capacity(selected.len() * 169);
    for (i, &c) in selected.iter().enumerate() {
        for first in &left.images[i] {
            for second in &right.images[i] {
                scores.push(score(&charts[c], first, second)?);
            }
        }
    }
    let mut out = Vec::new();
    for &flat in argsort(&scores).iter().take(48) {
        let (i, j, k) = (flat / 169, flat / 13 % 13, flat % 13);
        let kinds = [CURVES[j], CURVES[k]];
        let mut p = Vec::new();
        for ((kind, direction), (s, b)) in kinds.iter().zip(&cut.directions).zip([left.params[i][j], right.params[i][k]]) {
            p.extend(direction.iter().map(|a| a * s));
            if kind.shift() {
                p.push(b);
            }
        }
        out.push(Proposal { chart: selected[i], kinds, p });
    }
    Some(out)
}

#[derive(Clone, Debug)]
struct Fit {
    p: Vec<f64>,
    c: [f64; 4],
}

struct Readout {
    q: Vec<f64>,
    columns: Vec<f64>,
    r: [[f64; 4]; 4],
}

impl Readout {
    fn new(n: usize) -> Readout {
        Readout { q: vec![0.; 4 * n], columns: vec![0.; 4 * n], r: [[0.; 4]; 4] }
    }

    fn factor(&mut self, f: &[f64], g: &[f64], weights: Option<&[f64]>) {
        let n = f.len();
        let (one, rest) = self.columns.split_at_mut(n);
        let (first, rest) = rest.split_at_mut(n);
        let (second, both) = rest.split_at_mut(n);
        for r in 0..n {
            let w = weights.map_or(1., |w| w[r]);
            (one[r], first[r], second[r], both[r]) = (w, w * f[r], w * g[r], w * (f[r] * g[r]));
        }
        let mut tau = [0f64; 4];
        for k in 0..4 {
            let (done, open) = self.columns.split_at_mut((k + 1) * n);
            let x = &mut done[k * n + k..];
            let (alpha, below) = (x[0], norm2(&x[1..]));
            if below == 0. {
                tau[k] = 0.;
            } else {
                let beta = -alpha.hypot(below).copysign(alpha);
                tau[k] = (beta - alpha) / beta;
                let scale = 1. / (alpha - beta);
                x[1..].iter_mut().for_each(|v| *v *= scale);
                x[0] = beta;
            }
            let v = &x[1..];
            for column in open.chunks_exact_mut(n) {
                let tail = &mut column[k..];
                let w = tau[k] * (tail[0] + dot(v, &tail[1..]));
                tail[0] -= w;
                linalg::axpy(-w, v, &mut tail[1..]);
            }
        }
        for (i, row) in self.r.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = if j >= i { self.columns[j * n + i] } else { 0. };
            }
        }
        self.q.fill(0.);
        for k in (0..4).rev() {
            let v = &self.columns[k * n + k + 1..(k + 1) * n];
            let (before, after) = self.q.split_at_mut((k + 1) * n);
            let own = &mut before[k * n + k..];
            own[0] = 1. - tau[k];
            for (o, x) in own[1..].iter_mut().zip(v) {
                *o = -tau[k] * x;
            }
            for column in after.chunks_exact_mut(n) {
                let tail = &mut column[k..];
                let w = tau[k] * (tail[0] + dot(v, &tail[1..]));
                tail[0] -= w;
                linalg::axpy(-w, v, &mut tail[1..]);
            }
        }
    }

    fn basis(&self) -> impl Iterator<Item = &[f64]> {
        self.q.chunks_exact(self.q.len() / 4)
    }

    fn solve(&self, target: &[f64]) -> Option<[f64; 4]> {
        let mut b = [0f64; 4];
        for (value, q) in b.iter_mut().zip(self.basis()) {
            *value = dot(q, target);
        }
        if !self.r.iter().flatten().chain(&b).all(|v| v.is_finite()) {
            return None;
        }
        let mut w = self.r;
        let mut v = [[0f64; 4]; 4];
        for (i, row) in v.iter_mut().enumerate() {
            row[i] = 1.;
        }
        let column = |m: &[[f64; 4]; 4], j: usize| [m[0][j], m[1][j], m[2][j], m[3][j]];
        let inner = |a: [f64; 4], b: [f64; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        for _ in 0..60 {
            let mut turned = false;
            for p in 0..3 {
                for q in p + 1..4 {
                    let (a, c) = (column(&w, p), column(&w, q));
                    let (alpha, beta, gamma) = (inner(a, a), inner(c, c), inner(a, c));
                    if gamma == 0. || gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt() {
                        continue;
                    }
                    turned = true;
                    let zeta = (beta - alpha) / (2. * gamma);
                    let t = 1f64.copysign(zeta) / (zeta.abs() + 1f64.hypot(zeta));
                    let cs = 1. / 1f64.hypot(t);
                    let sn = cs * t;
                    for m in [&mut w, &mut v] {
                        for row in m.iter_mut() {
                            (row[p], row[q]) = (cs * row[p] - sn * row[q], sn * row[p] + cs * row[q]);
                        }
                    }
                }
            }
            if !turned {
                break;
            }
        }
        let squares: [f64; 4] = std::array::from_fn(|j| inner(column(&w, j), column(&w, j)));
        let top = squares.iter().fold(0f64, |m, &v| m.max(v)).sqrt();
        let mut c = [0f64; 4];
        for j in 0..4 {
            if squares[j].sqrt() > 1e-13 * top {
                let share = inner(column(&w, j), b) / squares[j];
                for (value, row) in c.iter_mut().zip(&v) {
                    *value += share * row[j];
                }
            }
        }
        Some(c)
    }
}

#[allow(clippy::too_many_arguments)]
fn fit(
    panel: &Panel,
    parts: &[Vec<usize>; 2],
    kinds: [Curve; 2],
    y: &[f64],
    start: &[f64],
    steps: usize,
    weights: Option<&[f64]>,
    calibration: Option<(Warp, &[f64])>,
) -> (f64, Option<Fit>) {
    let n = panel.n;
    let ones = vec![1.; n];
    let rows = |side: usize| -> Vec<&[f64]> {
        let mut rows: Vec<&[f64]> = parts[side].iter().map(|&v| panel.xs[v].as_slice()).collect();
        if kinds[side].shift() {
            rows.push(&ones);
        }
        rows
    };
    let (a, b) = (rows(0), rows(1));
    let m = a.len();
    let count = m + b.len() + usize::from(calibration.is_some());
    let weighted: Vec<f64>;
    let y = match weights {
        Some(w) => {
            weighted = y.iter().zip(w).map(|(a, b)| a * b).collect();
            &weighted
        }
        None => y,
    };
    let mut p = start.to_vec();
    let mut ridge = 1e-5;
    let mut best = f64::INFINITY;
    let mut answer: Option<Fit> = None;
    let mut h = Mat::zeros(count, count);
    let mut rhs = vec![0.; count];
    let (mut s, mut t) = (vec![0.; n], vec![0.; n]);
    let (mut f, mut df, mut g, mut dg) = (vec![0.; n], vec![0.; n], vec![0.; n], vec![0.; n]);
    let mut readout = Readout::new(n);
    let mut miss = vec![0.; n];
    let mut jac = vec![0.; count * n];
    for it in 0..=steps {
        s.fill(0.);
        for (row, &w) in a.iter().zip(&p[..m]) {
            linalg::axpy(w, row, &mut s);
        }
        t.fill(0.);
        for (row, &w) in b.iter().zip(&p[m..m + b.len()]) {
            linalg::axpy(w, row, &mut t);
        }
        let warped = calibration.map(|(kind, z)| warp(kind, z, p[count - 1]));
        let valid = kinds[0].admits(&s) && kinds[1].admits(&t) && warped.as_ref().is_none_or(Option::is_some);
        let mut improved = false;
        if valid {
            for ((f, df), &s) in f.iter_mut().zip(&mut df).zip(&s) {
                (*f, *df) = kinds[0].eval(s);
            }
            for ((g, dg), &t) in g.iter_mut().zip(&mut dg).zip(&t) {
                (*g, *dg) = kinds[1].eval(t);
            }
            let warped = warped.flatten();
            let target: &[f64] = warped.as_ref().map_or(y, |w| &w.h);
            let weight = |r: usize| weights.map_or(1., |w| w[r]);
            readout.factor(&f, &g, weights);
            let Some(c) = readout.solve(target) else { break };
            for r in 0..n {
                miss[r] = target[r] - weight(r) * (c[0] + c[1] * f[r] + c[2] * g[r] + c[3] * (f[r] * g[r]));
            }
            let loss = norm2(&miss);
            if loss < best {
                improved = true;
                best = loss;
                answer = Some(Fit { p: p.clone(), c });
                if best < 1e-13 || it == steps {
                    break;
                }
                for (k, column) in jac.chunks_exact_mut(n).enumerate() {
                    if k < m {
                        for r in 0..n {
                            column[r] = a[k][r] * (df[r] * (c[1] + c[3] * g[r])) * weight(r);
                        }
                    } else if k < m + b.len() {
                        for r in 0..n {
                            column[r] = b[k - m][r] * (dg[r] * (c[2] + c[3] * f[r])) * weight(r);
                        }
                    } else if let Some(warped) = &warped {
                        for r in 0..n {
                            column[r] = -warped.derivative[r] * weight(r);
                        }
                    }
                    let shares: [f64; 4] = {
                        let mut shares = [0.; 4];
                        for (share, q) in shares.iter_mut().zip(readout.basis()) {
                            *share = dot(q, column);
                        }
                        shares
                    };
                    for (share, q) in shares.iter().zip(readout.basis()) {
                        linalg::axpy(-share, q, column);
                    }
                }
                for i in 0..count {
                    let left = &jac[i * n..(i + 1) * n];
                    rhs[i] = dot(left, &miss);
                    for j in i..count {
                        let value = dot(left, &jac[j * n..(j + 1) * n]);
                        h[(i, j)] = value;
                        h[(j, i)] = value;
                    }
                }
                ridge = f64::max(1e-12, ridge * 0.2);
            }
        }
        if !improved {
            if answer.is_none() {
                break;
            }
            ridge *= 20.;
        }
        let Some(current) = &answer else { break };
        let damped = Mat::from_fn(count, count, |i, j| h[(i, j)] + if i == j { ridge * h[(i, i)].max(1e-16) } else { 0. });
        let Ok(step) = linalg::solve(&damped, &rhs) else { break };
        p = current.p.iter().zip(&step).map(|(a, b)| a + b).collect();
    }
    (best, answer)
}

fn candidates(
    panel: &Panel,
    cut: &Cut,
    charts: &[Vec<f64>],
    weights: &dyn Fn(usize) -> Option<Vec<f64>>,
    calibration: Option<(&[(Warp, f64)], &[f64])>,
    emit: &mut dyn FnMut(usize, [Curve; 2], &Fit, f64) -> bool,
) -> Option<bool> {
    let mut queue = proposals(panel, cut, charts)?;
    for (stage, steps) in [4, 20].into_iter().enumerate() {
        let mut finalists: Vec<(f64, Proposal)> = Vec::new();
        for proposal in queue {
            let Proposal { chart, kinds, mut p } = proposal;
            let link = calibration.map(|(seeds, z)| {
                if stage == 0 {
                    p.push(seeds[chart].1);
                }
                (seeds[chart].0, z)
            });
            let w = weights(chart);
            let (loss, fitted) = fit(panel, &cut.parts, kinds, &charts[chart], &p, steps, w.as_deref(), link);
            let Some(fitted) = fitted else { continue };
            if loss < 1e-10 {
                if emit(chart, kinds, &fitted, loss) {
                    return Some(true);
                }
            } else if stage == 0 && loss < 0.05 {
                finalists.push((loss, Proposal { chart, kinds, p: fitted.p }));
            }
        }
        if finalists.is_empty() {
            return Some(false);
        }
        finalists.sort_by(|a, b| a.0.total_cmp(&b.0));
        queue = finalists.into_iter().take(12).map(|(_, proposal)| proposal).collect();
    }
    Some(false)
}

struct Table<'a> {
    y: &'a [f64],
    columns: Columns,
    center: Vec<f64>,
    scale: Vec<f64>,
    spread: f64,
}

impl Table<'_> {
    fn tower(&self, cut: &Cut, kinds: [Curve; 2], chart: &Chart, fit: &Fit, loss: f64) -> Option<Tower> {
        let u = [letter(0), letter(1)];
        let mut p = fit.p.as_slice();
        let mut coordinates = Vec::new();
        for (part, kind) in cut.parts.iter().zip(kinds) {
            let a: Vec<f64> = part.iter().zip(p).map(|(&v, w)| w / self.scale[v]).collect();
            p = &p[part.len()..];
            let mut b = -part.iter().zip(&a).map(|(&v, a)| a * self.center[v]).sum::<f64>();
            if kind.shift() {
                b += p[0];
                p = &p[1..];
            }
            let t = Expr::float(b) + Expr::sum(part.iter().zip(&a).map(|(&v, &a)| Expr::float(a) * Expr::sym(v)));
            coordinates.push(kind.symbolic(&t));
        }
        let c = fit.c.map(|v| chart.size * v);
        let readout = Expr::float(chart.mean + c[0]) + Expr::float(c[1]) * &u[0] + Expr::float(c[2]) * &u[1] + Expr::float(c[3]) * &u[0] * &u[1];
        let output = chart.inverse.apply(&readout);
        let symbols = [u[0].as_sym(), u[1].as_sym()];
        let expression = output.transform(&|e| {
            let s = e.as_sym()?;
            symbols.iter().position(|&l| l == Some(s)).map(|k| coordinates[k].clone())
        });
        if expression.has_special() {
            return None;
        }
        let pred = self.columns.eval(&expression);
        let miss: Vec<f64> = pred.iter().zip(self.y).map(|(a, b)| a - b).collect();
        let err = norm2(&miss) / self.spread;
        if !(err <= 1e-9) || !allclose(&pred, self.y, 1e-8, 1e-11) {
            return None;
        }
        let mut definitions = coordinates.clone();
        definitions.push(output);
        Some(Tower {
            expression,
            coordinates,
            definitions,
            diagnostics: vec![
                ("split", Diagnostic::List(cut.parts.iter().map(|part| Diagnostic::ints(part.iter().copied())).collect())),
                ("generators", Diagnostic::texts(kinds.iter().map(|k| k.name()))),
                ("pullback", Diagnostic::Text(chart.name.to_owned())),
                ("residual", Diagnostic::Real(err)),
                ("chart_residual", Diagnostic::Real(loss)),
            ],
        })
    }
}

fn calibration_step(a: &[Vec<f64>], b: &[Vec<f64>], f: &[f64], g: &[f64], h: &[f64], dh: &[f64]) -> Option<f64> {
    let n = h.len();
    let design = Mat::from_fn(n, 4, |r, c| match c {
        0 => 1.,
        1 => f[r],
        2 => g[r],
        _ => f[r] * g[r],
    });
    let c = linalg::lstsq(&design, h, None).ok()?.x;
    let tangent = Mat::from_fn(n, 19, |r, col| match col {
        0..4 => design[(r, col)],
        4..11 => a[col - 4][r] * (c[1] + c[3] * g[r]),
        11..18 => b[col - 11][r] * (c[2] + c[3] * f[r]),
        _ => dh[r],
    });
    Some(-linalg::lstsq(&tangent, h, None).ok()?.x[18])
}

fn calibrations(panel: &Panel, cut: &Cut, y: &[f64], emit: &mut dyn FnMut([Curve; 2], &Chart, &Fit, f64) -> bool) -> Option<bool> {
    let (lo, _) = extremes(y);
    let radius = ptp(y) / 2.;
    let center = lo + radius;
    let z: Vec<f64> = y.iter().map(|v| (v - center) / radius).collect();
    let a = basis(&panel.project(&cut.parts[0], &cut.directions[0]));
    let b = basis(&panel.project(&cut.parts[1], &cut.directions[1]));
    let (f, g) = shapes(&a, &b, std::slice::from_ref(&z))?;
    let squares: Vec<f64> = z.iter().map(|v| v * v).collect();
    let q = calibration_step(&a, &b, &f[0], &g[0], &z, &squares)?;
    if q.abs() < 1e-6 {
        return Some(false);
    }
    let clip = |v: f64, bound: f64| v.max(-bound).min(bound);
    let mut seeds = [
        (Warp::Square, clip(q, 0.48)),
        (Warp::Exp, clip(2. * q, 2.)),
        (Warp::Log, clip(-2. * q, 0.95)),
        (Warp::Reciprocal, clip(-q, 0.95)),
        (Warp::Sqrt, clip(-4. * q, 0.95)),
    ];
    for _ in 0..3 {
        let images: Vec<Warped> = seeds.iter().map(|&(kind, k)| warp(kind, &z, k)).collect::<Option<_>>()?;
        let columns: Vec<Vec<f64>> = images.iter().map(|w| w.h.clone()).collect();
        let (f, g) = shapes(&a, &b, &columns)?;
        for (i, image) in images.iter().enumerate() {
            let (kind, k) = seeds[i];
            let limit = match kind {
                Warp::Square => 0.5,
                Warp::Exp => 3.,
                _ => 1.,
            };
            let moved = k + calibration_step(&a, &b, &f[i], &g[i], &image.h, &image.derivative)?;
            let trial = moved.max(0.25 * k - 0.75 * limit).min(0.25 * k + 0.75 * limit);
            if trial.abs() > 1e-8 {
                seeds[i].1 = trial;
            }
        }
    }
    let charts: Vec<Vec<f64>> = seeds.iter().map(|&(kind, k)| warp(kind, &z, k).map(|w| w.h)).collect::<Option<_>>()?;
    candidates(panel, cut, &charts, &|_| None, Some((&seeds, &z)), &mut |i, kinds, fit, loss| {
        let (kind, k) = (seeds[i].0, fit.p[fit.p.len() - 1]);
        let Some(warped) = warp(kind, &z, k) else { return false };
        let chart = Chart { name: kind.name(), mean: warped.origin, size: warped.scale, inverse: Inverse::Affine { center, radius, warp: kind, k } };
        emit(kinds, &chart, fit, loss)
    })
}

pub fn recover(x: &Mat, y: &[f64]) -> Option<Tower> {
    let (n, d) = x.shape();
    if d < 2 || n < 48 || y.len() != n {
        return None;
    }
    let mut center = vec![0.; d];
    for row in x.row_iter() {
        center.iter_mut().zip(row).for_each(|(c, v)| *c += v);
    }
    center.iter_mut().for_each(|c| *c /= n as f64);
    let mut scale = vec![0.; d];
    for row in x.row_iter() {
        for ((s, v), c) in scale.iter_mut().zip(row).zip(&center) {
            *s += (v - c) * (v - c);
        }
    }
    scale.iter_mut().for_each(|s| *s = (*s / n as f64).sqrt());
    if scale.contains(&0.) || ptp(y) == 0. {
        return None;
    }
    let mut pullbacks = Vec::new();
    let mut columns = Vec::new();
    for (name, h, inverse) in charts(y) {
        let middle = mean(&h);
        let centered: Vec<f64> = h.iter().map(|v| v - middle).collect();
        let size = norm2(&centered);
        if size.is_finite() && size > 0. {
            pullbacks.push(Chart { name, mean: middle, size, inverse });
            columns.push(centered.iter().map(|v| v / size).collect::<Vec<f64>>());
        }
    }
    if columns.is_empty() {
        return None;
    }
    let xs: Vec<Vec<f64>> = (0..d).map(|j| x.col_iter(j).map(|v| (v - center[j]) / scale[j]).collect()).collect();
    let panel = Panel { n, xs, y: Mat::from_fn(n, columns.len(), |r, c| columns[c][r]), charts: columns };
    let cuts = cuts(&panel)?;
    let peak = extremes(&y.iter().map(|v| v.abs()).collect::<Vec<f64>>()).1;
    let mut weight: Option<Vec<f64>> = None;
    if 0.99 < peak && peak <= 1. {
        let w: Vec<f64> = y.iter().map(|v| 1. - v * v).collect();
        let top = extremes(&w).1;
        if top > 0. {
            weight = Some(w.iter().map(|v| v / top).collect());
        }
    }
    let middle = mean(y);
    let spread = norm2(&y.iter().map(|v| v - middle).collect::<Vec<f64>>());
    let table = Table { y, columns: Columns::new(x), center, scale, spread };

    let mut found = None;
    for cut in cuts.iter().take(3) {
        if cut.loss > f64::min(0.32, 1.8 * cuts[0].loss + 1e-5) {
            break;
        }
        let weights = |chart: usize| if pullbacks[chart].name == "atanh" { weight.clone() } else { None };
        candidates(&panel, cut, &panel.charts, &weights, None, &mut |i, kinds, fit, loss| {
            found = table.tower(cut, kinds, &pullbacks[i], fit, loss);
            found.is_some()
        })?;
        if found.is_some() {
            return found;
        }
    }
    let cut = &cuts[0];
    if cut.loss < 0.1 {
        calibrations(&panel, cut, y, &mut |kinds, chart, fit, loss| {
            found = table.tower(cut, kinds, chart, fit, loss);
            found.is_some()
        })?;
    }
    found
}
