use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::argmax;
use eqfind_core::{Expr, Num};

use crate::flow::{Flow, Word};

pub fn number(x: f64) -> Option<Expr> {
    if !x.is_finite() {
        return None;
    }
    if let Some(r) = limit_denominator(x, 96)
        && (r.to_f64() - x).abs() <= 3e-10 * x.abs().max(1.)
    {
        return Some(Expr::num(Num::Rat(r)));
    }
    let printed = format!("{x:.15e}");
    Some(Expr::float(printed.parse().expect("a float printed by the standard library")))
}

pub(crate) fn sum(terms: &[Expr], coefficients: impl IntoIterator<Item = f64>) -> Option<Expr> {
    let mut parts = Vec::new();
    for (v, term) in coefficients.into_iter().zip(terms) {
        if v.abs() > 1e-12 {
            parts.push(number(v)? * term);
        }
    }
    Some(Expr::sum(parts))
}

fn dominant(v: &[f64]) -> f64 {
    v[argmax(&v.iter().map(|x| x.abs()).collect::<Vec<f64>>())]
}

fn larger(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

fn exp(x: f64) -> Option<f64> {
    let value = x.exp();
    (!value.is_infinite() || x.is_infinite()).then_some(value)
}

pub(crate) fn symbolic(p: &[f64], q: &[f64], terms: &[Expr], word: Word, ts: &[f64], mid: f64, half: f64) -> Option<(Expr, Vec<Expr>)> {
    let t = ts[ts.len() - 1];
    let (g, mut h, mut a, mut b);
    if word.last == Flow::L {
        let j = argmax(&q.iter().map(|x| x.abs()).collect::<Vec<f64>>());
        let r = q[j];
        a = -1. / t.tanh();
        b = exp(t * p[j] / r)? / t.sinh();
        let top = sum(terms, p.iter().zip(q).map(|(&pi, &qi)| (t / r) * (pi - (p[j] / r) * qi)))?;
        g = top / sum(terms, q.iter().map(|&qi| qi / r))?;
        h = g.exp();
    } else {
        let num: Vec<f64> = q.iter().zip(p).map(|(q, p)| q + p).collect();
        let den: Vec<f64> = q.iter().zip(p).map(|(q, p)| q - p).collect();
        let (r, s) = (dominant(&num), dominant(&den));
        let ratio = (r / s).abs();
        if ratio == 0. {
            return None;
        }
        (a, b) = (ratio.ln() / t, 1. / t);
        let quotient = sum(terms, num.iter().map(|v| v / r))? / sum(terms, den.iter().map(|v| v / s))?;
        g = if r * s < 0. { -quotient } else { quotient };
        h = g.log();
    }
    let mut coordinates = vec![g];
    if let Some(first) = word.first {
        let t = ts[0];
        match first {
            Flow::L => {
                let outer = exp(t * a)? / t.sinh();
                let inner = number(t * b)? * &h;
                coordinates.push(inner.clone());
                (h, a, b) = (inner.exp(), -1. / t.tanh(), outer);
            }
            Flow::E => {
                let (constant, slope) = (t.cosh() + t.sinh() * a, t.sinh() * b);
                let scale = larger(constant.abs(), slope.abs());
                let inner = number(constant / scale)? + number(slope / scale)? * &h;
                coordinates.push(inner.clone());
                (h, a, b) = (inner.log(), scale.ln() / t, 1. / t);
            }
            Flow::M => {
                let c = t.tanh();
                let (n0, n1) = (mid * (1. - c * a) + half * (a - c), b * (half - mid * c));
                let (d0, d1) = (1. - c * a, -c * b);
                let scale = if d0.abs() >= d1.abs() { d0 } else { d1 };
                coordinates.push(h.clone());
                let result = (number(n0 / scale)? + number(n1 / scale)? * &h) / (number(d0 / scale)? + number(d1 / scale)? * &h);
                return Some((result, coordinates));
            }
        }
    }
    Some((number(mid + half * a)? + number(half * b)? * h, coordinates))
}

pub(crate) struct Chart {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub coordinates: Vec<Expr>,
}

pub(crate) fn forward_chart(symbol: &Expr, mid: f64, half: f64, word: Word, ts: &[f64]) -> Option<Chart> {
    let mut h = symbol.clone();
    let (mut a, mut b, mut c, mut d) = (-mid, 1., half, 0.);
    let mut coordinates = Vec::new();
    let flows = word.first.into_iter().chain([word.last]);
    for (i, (kind, &t)) in flows.zip(ts).enumerate() {
        if kind == Flow::M {
            let u = t.tanh();
            (a, b, c, d) = (a + u * c, b + u * d, c + u * a, d + u * b);
            continue;
        }
        let scale = larger(c.abs(), d.abs());
        let den = number(c / scale)? + number(d / scale)? * &h;
        if kind == Flow::L {
            let r = t.cosh() * c + t.sinh() * a;
            let s = t.cosh() * d + t.sinh() * b;
            let size = larger(r.abs(), s.abs());
            h = ((number(r / size)? + number(s / size)? * &h) / den).log();
            if size / scale == 0. {
                return None;
            }
            (a, b, c, d) = ((size / scale).ln() / t, 1. / t, 1., 0.);
        } else {
            let mut shift = t * if c.abs() >= d.abs() { a / c } else { b / d };
            if shift.abs() > 30. {
                shift = 0.;
            }
            let (r, s) = ((t * a - shift * c) / scale, (t * b - shift * d) / scale);
            h = ((number(r)? + number(s)? * &h) / den).exp();
            let factor = shift.exp();
            (a, b, c, d) = if i == ts.len() - 1 { (-1., factor, 1., factor) } else { (-1. / t.tanh(), factor / t.sinh(), 1., 0.) };
        }
        coordinates.push(h.clone());
    }
    Some(Chart { a, b, c, d, coordinates })
}
