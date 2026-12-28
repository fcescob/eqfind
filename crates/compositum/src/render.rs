use std::f64::consts::PI;

use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::dot;
use eqfind_core::{Columns, Expr, Fun, Node, Num};
use rustc_hash::FxHashSet;

use crate::Witness;
use crate::base::{Base, Fit};
use crate::chart::{Op, Word, arity, map_into, unit};
use crate::support::{max_left, nan_max, sign};

pub(crate) struct Panel<'a> {
    pub columns: Columns,
    pub y: &'a [f64],
    pub train: &'a [usize],
    pub spread: f64,
}

fn number(x: f64, snap: bool) -> Option<Expr> {
    if !x.is_finite() {
        return None;
    }
    if snap
        && let Some(q) = limit_denominator(x, 96)
        && (x - q.to_f64()).abs() <= 2e-9 * max_left(1., x.abs())
    {
        return Some(Expr::num(Num::Rat(q)));
    }
    Some(Expr::float(x))
}

fn remainder(x: f64, y: f64) -> f64 {
    let (ax, ay) = (x.abs(), y.abs());
    let m = ax % ay;
    let c = ay - m;
    let r = if m < c {
        m
    } else if m > c {
        -c
    } else {
        m - 2. * ((0.5 * (ax - m)) % ay)
    };
    1f64.copysign(x) * r
}

fn symbolic(h: Expr, a: f64, b: f64, u: &mut [f64], op: Op, p: &[f64], snap: bool) -> Option<(Expr, f64, f64)> {
    let n = |v: f64| number(v, snap);
    let k = p[0];
    let (h, a, b) = match op {
        b'E' => {
            let h = (n(k * b)? * h).exp();
            let scale = (k * a).exp();
            if scale.is_infinite() && (k * a).is_finite() {
                return None;
            }
            (h, 0., scale)
        }
        b'L' | b'R' => {
            let (shift, slope) = (1. + k * a, k * b);
            let scale = max_left(shift.abs(), slope.abs());
            let arg = n(shift / scale)? + n(slope / scale)? * h;
            if op == b'L' { (arg.log(), scale.ln(), 1.) } else { (arg.recip(), 0., 1. / scale) }
        }
        b'Q' | b'P' | b'U' => {
            let (exponent, shift) = if op == b'Q' { (2., k) } else { (k, p[1]) };
            let v = h + n((a + shift) / b)?;
            let power = number(exponent, snap)?;
            let odd = op == b'P';
            let orientation = if odd {
                if b.is_nan() {
                    return None;
                }
                sign(b)
            } else {
                1.
            };
            let scale = orientation * b.abs().powf(exponent);
            let parity = power.as_rat().filter(|r| r.is_integer()).map(|r| r.numer().rem_euclid(2) != 0);
            let h = if parity == Some(odd) {
                v.pow(&power)
            } else if odd {
                v.abs().pow(&power) * v.sign()
            } else {
                v.abs().pow(&power)
            };
            (h, 0., scale)
        }
        _ => {
            let mut phase = k * a + p[1];
            let c = if op == b'S' {
                if phase.is_infinite() {
                    return None;
                }
                phase = remainder(phase, 2. * PI);
                let angle = number(phase / PI, snap)?;
                if angle.as_rat().is_some() {
                    angle * Expr::pi()
                } else {
                    let quadrant = (phase / (PI / 2.)).round_ties_even();
                    let residual = n(phase - quadrant * (PI / 2.))?;
                    if residual.as_rat().is_some() { residual + Expr::rat(quadrant as i128, 2) * Expr::pi() } else { n(phase)? }
                }
            } else {
                n(phase)?
            };
            let arg = n(k * b)? * h + c;
            let h = match op {
                b'S' => arg.sin(),
                b'T' => arg.tanh(),
                _ => arg.atan(),
            };
            (h, 0., 1.)
        }
    };
    let raw = u.to_vec();
    map_into(&raw, op, k, if arity(op) == 2 { p[1] } else { 0. }, u);
    let (mid, half) = unit(u);
    Some((h, (a - mid) / half, b / half))
}

fn largest(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x.abs() > v[best].abs() {
            best = i;
        }
    }
    best
}

fn render(base: &Base, word: &[Op], p: &[f64], intercept: f64, slope: f64, snap: bool) -> Option<Expr> {
    let n = |v: f64| number(v, snap);
    let (m, rows) = base.features.shape();
    let weight = |i: usize| if i == 0 { 1. } else { p[i - 1] };
    let monomial = |key: &[usize]| Expr::product(key.iter().map(|&axis| Expr::sym(axis)));
    let mut j = if base.product { m } else { m - 1 };
    let mut parts: Vec<(f64, Expr)> = Vec::with_capacity(m);
    let mut center = 0.;
    let mut total = vec![if base.product { 1. } else { 0. }; rows];
    let mut u = vec![0.; rows];
    for (i, key) in base.terms.iter().enumerate() {
        u.copy_from_slice(base.features.row(i));
        let mut h = monomial(key);
        let (mut a, mut b) = (-base.offset[i] / base.radius[i], 1. / base.radius[i]);
        if let Some(&op) = base.branches.get(i)
            && op != b'I'
        {
            (h, a, b) = symbolic(h, a, b, &mut u, op, &p[j..], snap)?;
            j += arity(op);
        }
        if base.product {
            total.iter_mut().zip(&u).for_each(|(t, u)| *t *= u + p[i]);
            parts.push((b, h + n((a + p[i]) / b)?));
            continue;
        }
        let w = weight(i);
        total.iter_mut().zip(&u).for_each(|(t, u)| *t += w * u);
        center += w * a;
        parts.push((w * b, h));
    }
    let (scale, mut h) = if base.quotient {
        let q = &p[j..j + m];
        j += m;
        let mut below = vec![0.; rows];
        for (feature, weight) in base.features.row_iter().zip(q) {
            below.iter_mut().zip(feature).for_each(|(b, f)| *b += weight * f);
        }
        total.iter_mut().zip(&below).for_each(|(t, b)| *t /= 1. + b);
        let r: Vec<f64> = q.iter().zip(&base.radius).map(|(q, radius)| q / radius).collect();
        let mut den = vec![1. - dot(&r, &base.offset)];
        den.extend_from_slice(&r);
        let mut num = vec![center];
        num.extend((0..m).map(|i| weight(i) / base.radius[i]));
        let at = largest(&den);
        let pivot = den[at];
        center = num[at] / pivot;
        num.iter_mut().zip(&den).for_each(|(n, d)| *n = (*n - center * d) / pivot);
        den.iter_mut().for_each(|d| *d /= pivot);
        let scale = num[largest(&num)];
        let term = |i: usize| if i == 0 { Expr::one() } else { monomial(&base.terms[i - 1]) };
        let mut above = Vec::with_capacity(m + 1);
        let mut below = Vec::with_capacity(m + 1);
        for i in 0..=m {
            above.push(n(num[i] / scale)? * term(i));
            below.push(n(den[i])? * term(i));
        }
        (scale, Expr::sum(above) / Expr::sum(below))
    } else if base.product {
        let second = parts.pop()?;
        let first = parts.pop()?;
        (first.0 * second.0, first.1 * second.1)
    } else {
        let scale = parts[0].0;
        let mut terms = Vec::with_capacity(m);
        for (k, t) in parts {
            terms.push(n(k / scale)? * t);
        }
        (scale, Expr::sum(terms))
    };
    let (mid, half) = unit(&mut total);
    let (mut a, mut b) = ((center - mid) / half, scale / half);
    for &op in word {
        (h, a, b) = symbolic(h, a, b, &mut total, op, &p[j..], snap)?;
        j += arity(op);
    }
    let (c, d) = (intercept + slope * a, slope * b);
    if snap
        && d != 0.
        && (c / d).abs() < 6.
        && let Node::Fun(Fun::Log, arg) = h.node()
        && let Some(inside) = number((c / d).exp(), true)
        && inside.as_rat().is_some()
    {
        return Some(n(d)? * (inside * arg).log());
    }
    Some(n(c)? + n(d)? * h)
}

fn coordinates(expr: &Expr) -> Vec<Expr> {
    fn visit(node: &Expr, root: &Expr, seen: &mut FxHashSet<Expr>, out: &mut Vec<Expr>) {
        for child in node.children() {
            visit(child, root, seen, out);
        }
        if node != root && !node.is_atom() && !node.is_constant() && seen.insert(node.clone()) {
            out.push(node.clone());
        }
    }
    let mut out = Vec::new();
    visit(expr, expr, &mut FxHashSet::default(), &mut out);
    out
}

fn check(panel: &Panel, expression: Expr, method: &str) -> Option<Vec<Witness>> {
    if expression.is_constant() || expression.has_special() {
        return None;
    }
    let values = panel.columns.eval(&expression);
    let error = |row: usize| (values[row] - panel.y[row]).abs() / panel.spread;
    let worst = panel.train.iter().fold(f64::NEG_INFINITY, |m, &row| nan_max(m, error(row)));
    let trained = worst < 2e-9;
    if !trained {
        return None;
    }
    let overall = (0..values.len()).fold(f64::NEG_INFINITY, |m, row| nan_max(m, error(row)));
    let holds = overall < 2e-9;
    if !holds || coordinates(&expression).iter().any(|c| panel.columns.eval(c).iter().any(|x| !x.is_finite())) {
        return Some(Vec::new());
    }
    Some(vec![Witness { expression, method: method.to_owned() }])
}

pub(crate) fn recover(panel: &Panel, base: &Base, word: Word, result: Option<&Fit>, center: f64, size: f64) -> Option<Vec<Witness>> {
    let fit = result?;
    if fit.loss > 4e-19 {
        return None;
    }
    let mut method = String::from("compositum/");
    if base.quotient {
        method.push_str("quotient/");
    } else if !base.branches.is_empty() {
        let letters: Vec<String> = base.branches.iter().map(|&op| char::from(op).to_string()).collect();
        method.push_str(&letters.join(if base.product { "*" } else { "" }));
        method.push('/');
    }
    method.push_str(if word.is_empty() { "affine" } else { word.as_str() });
    for snap in [true, false] {
        let Some(expr) = render(base, word.ops(), &fit.p, center - size * fit.slope * fit.center, size * fit.slope, snap) else { continue };
        if let Some(found) = check(panel, expr, &method) {
            return Some(found);
        }
    }
    None
}
