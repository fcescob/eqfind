use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{lstsq_gelsy, qr_r, std};
use eqfind_core::{Expr, Mat, Num};

use crate::support::{max, maximum};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Term {
    One,
    Id(usize),
    Product(usize, usize),
    Wave(usize, usize),
    Beat(usize, usize),
    Phase(usize, usize),
    Radius(usize, usize),
    Mod(usize, usize),
    Amplitude(usize, usize),
}

impl Term {
    fn uses(self, axis: usize) -> bool {
        match self {
            Term::One => false,
            Term::Id(i) => i == axis,
            Term::Product(i, j) | Term::Wave(i, j) | Term::Beat(i, j) | Term::Phase(i, j) | Term::Radius(i, j) | Term::Mod(i, j) | Term::Amplitude(i, j) => {
                i == axis || j == axis
            }
        }
    }

    fn column(self, x: &[&[f64]], out: &mut [f64]) {
        macro_rules! zip {
            ($i:expr, $j:expr, $f:expr) => {
                for ((o, &a), &b) in out.iter_mut().zip(x[$i]).zip(x[$j]) {
                    *o = $f(a, b);
                }
            };
        }
        match self {
            Term::One => out.fill(1.),
            Term::Id(i) => out.copy_from_slice(&x[i][..out.len()]),
            Term::Product(i, j) => zip!(i, j, |a: f64, b: f64| a * b),
            Term::Wave(i, j) => zip!(i, j, |a: f64, b: f64| (a + b).sin()),
            Term::Beat(i, j) => zip!(i, j, |a: f64, b: f64| (a * b).cos()),
            Term::Phase(i, j) => zip!(i, j, |a: f64, b: f64| (a * b).sin()),
            Term::Radius(i, j) => zip!(i, j, |a: f64, b: f64| a / (1. + b * b)),
            Term::Mod(i, j) => zip!(i, j, |a: f64, b: f64| a * b.sin()),
            Term::Amplitude(i, j) => zip!(i, j, |a: f64, b: f64| b * a.cos()),
        }
    }

    fn expression(self, x: &[Expr]) -> Expr {
        match self {
            Term::One => Expr::one(),
            Term::Id(i) => x[i].clone(),
            Term::Product(i, j) => &x[i] * &x[j],
            Term::Wave(i, j) => (&x[i] + &x[j]).sin(),
            Term::Beat(i, j) => (&x[i] * &x[j]).cos(),
            Term::Phase(i, j) => (&x[i] * &x[j]).sin(),
            Term::Radius(i, j) => &x[i] / &(1 + &(&x[j] * &x[j])),
            Term::Mod(i, j) => &x[i] * &x[j].sin(),
            Term::Amplitude(i, j) => &x[j] * &x[i].cos(),
        }
    }
}

fn terms(d: usize, linked: bool) -> Vec<Term> {
    let z = d - 1;
    let mut out = vec![Term::One];
    out.extend((0..d).map(Term::Id));
    for i in 0..d {
        for j in i..d {
            out.push(Term::Product(i, j));
        }
    }
    if linked {
        let links: [fn(usize, usize) -> Term; 6] = [Term::Wave, Term::Beat, Term::Phase, Term::Radius, Term::Mod, Term::Amplitude];
        for link in links {
            out.extend((0..z).map(|i| link(z, i)));
        }
    }
    out
}

fn coefficient(c: f64) -> Expr {
    match limit_denominator(c, 128) {
        Some(q) if (c - q.to_f64()).abs() < 1e-12 * c.abs() => Expr::num(Num::Rat(q)),
        _ => Expr::float(c),
    }
}

fn peak_error(fitted: &[f64], target: &[f64]) -> f64 {
    let mut best = (fitted[0] - target[0]).abs();
    for (a, b) in fitted.iter().zip(target).skip(1) {
        let v = (a - b).abs();
        if v > best {
            best = v;
        }
    }
    best
}

fn subsample(n: usize, width: usize) -> Option<Vec<usize>> {
    let rows = width + 24;
    (4 * rows <= 3 * n).then(|| (0..rows).map(|k| k * n / rows).collect())
}

pub(crate) fn close(x: &[&[f64]], y: &[f64]) -> Option<Expr> {
    let n = y.len();
    let d = x.len();
    let mut terms_ = terms(d, true);
    if terms_.len() + 8 >= n {
        terms_ = terms(d, false);
    }
    if terms_.len() + 8 >= n {
        return None;
    }
    let width = terms_.len();
    let mag = max(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if mag == 0. {
        return None;
    }
    let t: Vec<f64> = y.iter().map(|v| v / mag).collect();
    let spread = std(&t);
    if spread == 0. {
        return None;
    }
    let mut columns = vec![0.; n * width];
    let mut scales = vec![0.; width];
    for (j, term) in terms_.iter().enumerate() {
        let column = &mut columns[j * n..(j + 1) * n];
        term.column(x, column);
        let mut peak = 0f64;
        for v in column.iter() {
            peak = maximum(peak, v.abs());
        }
        scales[j] = if peak == 0. { 1. } else { peak };
    }
    if !scales.iter().all(|s| s.is_finite()) {
        return None;
    }
    for (column, &s) in columns.chunks_exact_mut(n).zip(&scales) {
        column.iter_mut().for_each(|v| *v /= s);
    }
    if let Some(rows) = subsample(n, width) {
        let panel = Mat::from_fn(rows.len(), width + 1, |i, j| if j < width { columns[j * n + rows[i]] } else { t[rows[i]] });
        let distance = qr_r(&panel)[(width, width)].abs();
        if distance > 10. * 1e-7 * spread * (rows.len() as f64).sqrt() {
            return None;
        }
    }
    let a = Mat::from_fn(n, width, |i, j| columns[j * n + i]);
    let beta = lstsq_gelsy(&a, &t, Some(1e-11)).ok()?.x;
    if peak_error(&a.matvec(&beta), &t) > 1e-7 * spread {
        return None;
    }
    let ids: Vec<usize> = (0..width).filter(|&k| beta[k].abs() > 2e-10 * spread).collect();
    if ids.is_empty() || ids.len() > 18.min(n / 5) || !ids.iter().any(|&k| terms_[k].uses(d - 1)) {
        return None;
    }
    let h = Mat::from_fn(n, ids.len(), |i, j| columns[ids[j] * n + i]);
    let c = lstsq_gelsy(&h, &t, Some(1e-11)).ok()?.x;
    if peak_error(&h.matvec(&c), &t) > 1e-8 * spread {
        return None;
    }
    let c: Vec<f64> = c.iter().zip(&ids).map(|(v, &k)| v * mag / scales[k]).collect();
    if !c.iter().all(|v| v.is_finite()) {
        return None;
    }
    let symbols = Expr::inputs(d);
    let mut total = Expr::zero();
    for (&v, &k) in c.iter().zip(&ids) {
        total = &total + &(&coefficient(v) * &terms_[k].expression(&symbols));
    }
    Some(total)
}
