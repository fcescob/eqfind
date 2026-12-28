use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, argmax, lstsq, mean, median, pairwise_sum};
use eqfind_core::{Expr, Mat, Num, Rat};

use crate::library::{Library, Table, real_cbrt};
use crate::numpy::{atanh, tanh};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Outer {
    Recip,
    Log,
    Sin,
    CosRoot,
    Tanh,
    Atan,
    Asin,
    Acos,
    Tan,
    Atanh,
    Sinh,
    Cbrt,
    Cube,
    Sqrt,
    Exp,
    Square,
}

impl Outer {
    #[inline]
    fn apply(self, t: f64) -> f64 {
        match self {
            Outer::Recip => 1. / t,
            Outer::Log => t.ln(),
            Outer::Sin => t.sin(),
            Outer::CosRoot => t.sqrt().cos(),
            Outer::Tanh => tanh(t),
            Outer::Atan => t.atan(),
            Outer::Asin => t.asin(),
            Outer::Acos => t.acos(),
            Outer::Tan => t.tan(),
            Outer::Atanh => atanh(t),
            Outer::Sinh => t.sinh(),
            Outer::Cbrt => t.cbrt(),
            Outer::Cube => t * t * t,
            Outer::Sqrt => t.sqrt(),
            Outer::Exp => t.exp(),
            Outer::Square => t * t,
        }
    }

    fn symbolic(self, e: &Expr) -> Expr {
        match self {
            Outer::Recip => e.recip(),
            Outer::Log => e.log(),
            Outer::Sin => e.sin(),
            Outer::CosRoot => e.sqrt().cos(),
            Outer::Tanh => e.tanh(),
            Outer::Atan => e.atan(),
            Outer::Asin => e.asin(),
            Outer::Acos => e.acos(),
            Outer::Tan => e.tan(),
            Outer::Atanh => e.atanh(),
            Outer::Sinh => e.sinh(),
            Outer::Cbrt => real_cbrt(e),
            Outer::Cube => e.powi(3),
            Outer::Sqrt => e.sqrt(),
            Outer::Exp => e.exp(),
            Outer::Square => e.powi(2),
        }
    }
}

pub(crate) struct Chart {
    pub t: Vec<f64>,
    pub outer: Option<Outer>,
    pub sign: f64,
}

pub(crate) fn charts(y: &[f64]) -> Vec<Chart> {
    let mut out = Vec::new();
    let mut offer = |f: &dyn Fn(f64) -> f64, outer: Option<Outer>, sign: f64| {
        let t: Vec<f64> = y.iter().map(|&v| f(v)).collect();
        if all_finite(&t) {
            out.push(Chart { t, outer, sign });
        }
    };
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let half_pi = std::f64::consts::FRAC_PI_2;
    offer(&|v| v, None, 1.);
    offer(&|v| 1. / v, Some(Outer::Recip), 1.);
    offer(&f64::exp, Some(Outer::Log), 1.);
    if lo >= -1. && hi <= 1. {
        offer(&f64::asin, Some(Outer::Sin), 1.);
        offer(&|v| v.acos() * v.acos(), Some(Outer::CosRoot), 1.);
        offer(&atanh, Some(Outer::Tanh), 1.);
    }
    if lo >= -half_pi && hi <= half_pi {
        offer(&f64::tan, Some(Outer::Atan), 1.);
        offer(&f64::sin, Some(Outer::Asin), 1.);
    }
    if lo >= 0. && hi <= std::f64::consts::PI {
        offer(&f64::cos, Some(Outer::Acos), 1.);
    }
    offer(&f64::atan, Some(Outer::Tan), 1.);
    offer(&tanh, Some(Outer::Atanh), 1.);
    offer(&f64::asinh, Some(Outer::Sinh), 1.);
    offer(&|v| v * v * v, Some(Outer::Cbrt), 1.);
    offer(&f64::cbrt, Some(Outer::Cube), 1.);
    if hi <= 0. || lo >= 0. {
        let sign = if hi <= 0. { -1. } else { 1. };
        offer(&|v| v * v, Some(Outer::Sqrt), sign);
        offer(&|v| (sign * v).ln(), Some(Outer::Exp), sign);
        offer(&|v| (sign * v).sqrt(), Some(Outer::Square), sign);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Number {
    Rat(Rat),
    Float(f64),
}

impl Number {
    pub fn snap(v: f64) -> Number {
        match limit_denominator(v, 1000) {
            Some(f) if (f.to_f64() - v).abs() <= 1e-11 * v.abs() => Number::Rat(f),
            _ => Number::Float(v),
        }
    }

    fn value(self) -> f64 {
        match self {
            Number::Rat(r) => r.to_f64(),
            Number::Float(v) => v,
        }
    }

    pub fn expr(self) -> Expr {
        match self {
            Number::Rat(r) => Expr::num(Num::Rat(r)),
            Number::Float(v) => Expr::float(v),
        }
    }
}

fn norm(v: &[f64], squares: &mut Vec<f64>) -> f64 {
    squares.clear();
    squares.extend(v.iter().map(|x| x * x));
    pairwise_sum(squares).sqrt()
}

pub(crate) struct Fitter<'a> {
    lib: &'a Library,
    y: &'a [f64],
    table: Table<'a>,
    tolerance: Vec<f64>,
    cols: Vec<f64>,
    squares: Vec<f64>,
}

impl<'a> Fitter<'a> {
    pub fn new(lib: &'a Library, x: &Mat, y: &'a [f64]) -> Fitter<'a> {
        let center = median(y);
        let deviation: Vec<f64> = y.iter().map(|v| (v - center).abs()).collect();
        let spread = median(&deviation);
        let tolerance = y.iter().zip(&deviation).map(|(v, dev)| 2e-10 * (dev + spread) + 8e-15 * v.abs()).collect();
        Fitter { lib, y, table: Table::new(lib, x), tolerance, cols: Vec::new(), squares: Vec::new() }
    }

    pub fn fit(&mut self, num: &[usize], den: &[usize], chart: Option<&Chart>) -> Option<Expr> {
        let y = self.y;
        let n = y.len();
        let (t, outer, sign) = match chart {
            Some(c) => (&c.t[..], c.outer, c.sign),
            None => (y, None, 1.),
        };
        let total = num.len() + den.len();
        let last = total - 1;
        let id = |r: usize| if r < num.len() { num[r] } else { den[r - num.len()] };
        for r in 0..total {
            self.table.ensure(id(r));
        }
        let offset = if den == [0] { mean(t) } else { 0. };
        self.cols.clear();
        self.cols.resize(total * n, 0.);
        let mut norms = vec![0.; total];
        for r in 0..total {
            let raw = self.table.col(id(r));
            let out = &mut self.cols[r * n..(r + 1) * n];
            if r < num.len() {
                out.copy_from_slice(raw);
            } else {
                for ((o, &v), &ti) in out.iter_mut().zip(raw).zip(t) {
                    *o = v * -ti;
                }
            }
            if r == last {
                out.iter_mut().for_each(|o| *o += offset);
            }
            norms[r] = norm(out, &mut self.squares);
        }
        let usable = |r: usize| norms[r].is_finite() && norms[r] > 0.;
        if !usable(last) {
            return None;
        }
        let mut active: Vec<usize> = (0..last).filter(|&r| usable(r)).collect();
        for &r in active.iter().chain([&last]) {
            let scale = norms[r];
            self.cols[r * n..(r + 1) * n].iter_mut().for_each(|v| *v /= scale);
        }
        let rhs: Vec<f64> = self.cols[last * n..].iter().map(|v| -v).collect();
        let mut c: Vec<f64> = Vec::new();
        for _ in 0..2 {
            if active.is_empty() {
                return None;
            }
            let width = active.len();
            let mut design = Mat::zeros(n, width);
            for (j, &r) in active.iter().enumerate() {
                let column = &self.cols[r * n..(r + 1) * n];
                for (row, &v) in design.as_mut_slice().chunks_exact_mut(width).zip(column) {
                    row[j] = v;
                }
            }
            c = lstsq(&design, &rhs, Some(1e-12)).ok()?.x;
            let mut keep: Vec<bool> = c.iter().map(|v| v.abs() > 2e-10).collect();
            if offset != 0. {
                keep[0] = true;
            }
            if keep.iter().all(|&k| k) {
                break;
            }
            let mut flags = keep.iter();
            active.retain(|_| *flags.next().unwrap());
            let mut flags = keep.iter();
            c.retain(|_| *flags.next().unwrap());
        }
        if active.len() > 12 || active.is_empty() {
            return None;
        }
        let cut = active.iter().filter(|&&r| r < num.len()).count();
        if cut == 0 || (active.len() == 1 && id(active[0]) == 0 && id(last) == 0) {
            return None;
        }
        let mut coeff: Vec<f64> = c.iter().zip(&active).map(|(v, &r)| v / norms[r]).collect();
        coeff.push(1. / norms[last]);
        let magnitude: Vec<f64> = coeff[cut..].iter().map(|v| v.abs()).collect();
        let pivot = coeff[cut + argmax(&magnitude)];
        coeff.iter_mut().for_each(|v| *v /= pivot);
        if offset != 0. {
            coeff[0] += offset;
            if coeff[0].abs() < 1e-12 * norms[last] / norms[0] {
                coeff[0] = 0.;
            }
        }
        if !all_finite(&coeff) {
            return None;
        }
        active.push(last);
        let terms: Vec<&[f64]> = active.iter().map(|&r| self.table.col(id(r))).collect();
        let mut numbers: Vec<Number> = coeff.iter().map(|&v| Number::snap(v)).collect();
        let mut tried: Option<Vec<f64>> = None;
        for attempt in 0..2 {
            let weights: Vec<f64> = numbers.iter().map(|w| w.value()).collect();
            let repeated = tried.as_ref().is_some_and(|w| w.iter().zip(&weights).all(|(a, b)| a.to_bits() == b.to_bits()));
            if !repeated && self.reproduces(&weights, &terms, cut, outer, sign) {
                let ids: Vec<usize> = active.iter().map(|&r| id(r)).collect();
                let atoms = self.lib.symbolic(&ids);
                let mut products = atoms.iter().zip(&numbers).map(|(a, w)| a * w.expr());
                let top = Expr::sum(products.by_ref().take(cut));
                let expr = top / Expr::sum(products);
                return Some(match outer {
                    None => expr,
                    Some(f) if sign < 0. => -f.symbolic(&expr),
                    Some(f) => f.symbolic(&expr),
                });
            }
            if attempt == 0 {
                numbers = coeff.iter().map(|&v| if v != 1. { Number::Float(v) } else { Number::Rat(Rat::ONE) }).collect();
                tried = Some(weights);
            }
        }
        None
    }

    fn reproduces(&self, weights: &[f64], terms: &[&[f64]], cut: usize, outer: Option<Outer>, sign: f64) -> bool {
        let combine = |w: &[f64], cols: &[&[f64]], i: usize| w.iter().zip(cols).fold(0., |s, (w, col)| s + w * col[i]);
        self.y.iter().zip(&self.tolerance).enumerate().all(|(i, (&target, &tolerance))| {
            let ratio = combine(&weights[..cut], &terms[..cut], i) / combine(&weights[cut..], &terms[cut..], i);
            let pred = match outer {
                Some(f) => sign * f.apply(ratio),
                None => ratio,
            };
            (pred - target).abs() <= tolerance
        })
    }
}
