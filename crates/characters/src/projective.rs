use eqfind_core::linalg::{LinAlgError, all_finite, argmax, median, svd};
use eqfind_core::{Expr, Fun, Mat, Node};
use eqfind_design::valid;
use eqfind_npyrand::Generator;
use eqfind_repair::numeric::power_scalar;
use eqfind_repair::{Column, Donor, Hole, Source};

use crate::support::{absolute, argsort, peak, range, short};
use crate::{Candidate, Failure, Kind, Sink};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Power {
    One,
    Cube,
    Square,
    Root,
    FourthRoot,
    Log,
    Exp,
}

struct View {
    source: usize,
    power: Power,
    values: Column,
}

fn map(v: &[f64], f: impl Fn(f64) -> f64) -> Column {
    v.iter().map(|&a| f(a)).collect()
}

fn views<'a>(entries: impl Iterator<Item = (&'a Column, bool)>, result: bool) -> Vec<View> {
    let mut out = Vec::new();
    for (source, (v, pair)) in entries.enumerate() {
        if !valid(v) {
            continue;
        }
        let mut push = |power, values: Column| out.push(View { source, power, values });
        push(Power::One, v.clone());
        if !result && pair {
            continue;
        }
        let mut cube = v.to_vec();
        power_scalar(&mut cube, 3.);
        if valid(&cube) {
            push(Power::Cube, cube.into());
        }
        let (lo, hi) = range(v);
        if !result || lo >= 0. || hi <= 0. {
            let square = map(v, |a| a * a);
            if valid(&square) {
                push(Power::Square, square);
            }
            if lo >= 0. {
                push(Power::Root, map(v, f64::sqrt));
                push(Power::FourthRoot, map(v, |a| a.sqrt().sqrt()));
            }
            if v.iter().all(|a| *a != 0.) {
                push(Power::Log, map(v, |a| a.abs().ln()));
            }
        }
        if peak(v) < 80. {
            push(Power::Exp, map(v, f64::exp));
        }
    }
    out
}

impl View {
    fn argument(&self, donors: &[Donor]) -> Expr {
        let v = donors[self.source].source.expression();
        let held = |power: Expr| Expr::raw(Node::Pow(v.clone(), power));
        match self.power {
            Power::One => v,
            Power::Log => match v.node() {
                Node::Fun(Fun::Exp, inner) => inner.clone(),
                _ => Expr::raw(Node::Fun(Fun::Log, absolute(&v))),
            },
            Power::Exp => Expr::raw(Node::Fun(Fun::Exp, v)),
            Power::Cube => held(Expr::int(3)),
            Power::Square => held(Expr::int(2)),
            Power::Root => held(Expr::half()),
            Power::FourthRoot => held(Expr::rat(1, 4)),
        }
    }

    fn root(&self, first: f64) -> (f64, i128) {
        match self.power {
            Power::Square => (0.5, if first < 0. { -1 } else { 1 }),
            Power::Root => (2., 1),
            _ => (4., 1),
        }
    }

    fn undo(&self, t: &mut [f64], first: f64) {
        match self.power {
            Power::One => {}
            Power::Log => {
                let sign = if first > 0. { 1. } else { -1. };
                t.iter_mut().for_each(|a| *a = sign * a.exp());
            }
            Power::Exp => t.iter_mut().for_each(|a| *a = a.ln()),
            Power::Cube => t.iter_mut().for_each(|a| *a = a.cbrt()),
            Power::Square | Power::Root | Power::FourthRoot => {
                let (exponent, sign) = self.root(first);
                power_scalar(t, exponent);
                if sign < 0 {
                    t.iter_mut().for_each(|a| *a = -*a);
                }
            }
        }
    }

    fn undo_expr(&self, t: Expr, first: f64) -> Expr {
        let product = |a: Expr, b: Expr| Expr::raw(Node::Mul([a, b].into()));
        let held = |f, a: Expr| Expr::raw(Node::Fun(f, a));
        match self.power {
            Power::One => t,
            Power::Log => product(Expr::int(if first > 0. { 1 } else { -1 }), held(Fun::Exp, t)),
            Power::Exp => held(Fun::Log, t),
            Power::Cube => {
                let root = Expr::raw(Node::Pow(held(Fun::Abs, t.clone()), Expr::rat(1, 3)));
                product(held(Fun::Sign, t), root)
            }
            Power::Square | Power::Root | Power::FourthRoot => {
                let (_, sign) = self.root(first);
                let power = match self.power {
                    Power::Square => Expr::int(2),
                    Power::Root => Expr::half(),
                    _ => Expr::rat(1, 4),
                };
                let exponent = Expr::raw(Node::Pow(power, Expr::int(-1)));
                product(Expr::int(sign), Expr::raw(Node::Pow(t, exponent)))
            }
        }
    }
}

fn signature(columns: &[&[f64]], probes: &[usize]) -> Mat {
    let m = probes.len() / 4;
    let mut out = Mat::zeros(columns.len(), 2 * m);
    for (values, row) in columns.iter().zip(0..) {
        let row = out.row_mut(row);
        for j in 0..m {
            let (a, b, c, d) = (values[probes[j]], values[probes[m + j]], values[probes[2 * m + j]], values[probes[3 * m + j]]);
            let (u, v) = ((a - b) * (c - d), (a - c) * (b - d));
            let r = u.hypot(v);
            let (u, v) = if r.is_finite() && r > 0. { (u / r, v / r) } else { (0., 0.) };
            row[j] = u * u - v * v;
            row[m + j] = 2. * u * v;
        }
    }
    out
}

fn homography(x: &[f64], y: &[f64]) -> Result<Vec<[f64; 4]>, LinAlgError> {
    let (ox, oy) = (median(x), median(y));
    let spread = |v: &[f64], o: f64| median(&v.iter().map(|a| (a - o).abs()).collect::<Vec<_>>());
    let (sx, sy) = (spread(x, ox), spread(y, oy));
    if !(sx > 0.) || !(sy > 0.) {
        return Ok(Vec::new());
    }
    let mut design = Mat::zeros(x.len(), 4);
    for (i, (&x, &y)) in x.iter().zip(y).enumerate() {
        let (a, b) = ((x - ox) / sx, (y - oy) / sy);
        let weight = a.hypot(1.) * b.hypot(1.);
        design.row_mut(i).copy_from_slice(&[1. / weight, a / weight, -b / weight, -a * b / weight]);
    }
    if !design.is_finite() {
        return Ok(Vec::new());
    }
    let decomposition = svd(&design)?;
    let s = &decomposition.s;
    if s[2] < 1e-10 * s[0] || s[3] > 1e-3 * s[2] {
        return Ok(Vec::new());
    }
    let r = decomposition.vt.row(3);
    let left = [sy * r[0] + oy * r[2], sy * r[1] + oy * r[3], r[2], r[3]];
    let (shift, scale) = (-ox / sx, 1. / sx);
    let b = [left[0] + left[1] * shift, left[1] * scale, left[2] + left[3] * shift, left[3] * scale];
    let lead = argmax(&b.map(f64::abs));
    let c = b.map(|v| v / b[lead]);
    let mut out = vec![c];
    let z = c.map(|v| if v.abs() < 1e-10 { 0. } else { v });
    if (0..4).any(|k| c[k] != z[k]) && (z[2] != 0. || z[3] != 0.) {
        out.push(z);
    }
    Ok(out)
}

#[inline]
fn sqeuclidean(a: &[f64], b: &[f64]) -> f64 {
    let mut total = 0.;
    for (p, q) in a.iter().zip(b) {
        let d = p - q;
        total += d * d;
    }
    total
}

pub(crate) fn projective(holes: &[Hole], donors: &[Donor], sink: Sink<'_>) -> Result<bool, Failure> {
    let targets = views(holes.iter().map(|h| (&h.target, false)), true);
    let sources = views(donors.iter().map(|d| (&d.values, matches!(d.source, Source::Pair(..)))), false);
    if targets.is_empty() || sources.is_empty() {
        return Ok(false);
    }
    let n = holes[0].target.len();
    let m = (n / 4).min(64);
    let mut probes = Generator::new(92173).permutation(n);
    probes.truncate(4 * m);
    let columns = |views: &[View]| -> Mat { signature(&views.iter().map(|v| &v.values[..]).collect::<Vec<_>>(), &probes) };
    let (left, right) = (columns(&targets), columns(&sources));
    let bound = m as f64 * 1e-5;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut distances: Vec<f64> = Vec::new();
    for i in 0..targets.len() {
        let row = left.row(i);
        for j in 0..sources.len() {
            let d = sqeuclidean(row, right.row(j));
            if d < bound {
                pairs.push((i, j));
                distances.push(d);
            }
        }
    }
    for &k in argsort(&distances).iter().take(96) {
        let (target, source) = (&targets[pairs[k].0], &sources[pairs[k].1]);
        let first = holes[target.source].target[0];
        for c in homography(&source.values, &target.values)? {
            let [a, b, d, e] = c;
            let mut z: Vec<f64> = source.values.iter().map(|&x| (a + b * x) / (d + e * x)).collect();
            target.undo(&mut z, first);
            if !all_finite(&z) {
                continue;
            }
            let render = || -> Option<Expr> {
                let u = source.argument(donors);
                let (a, b, d, e) = (short(a)?, short(b)?, short(d)?, short(e)?);
                let affine = |constant: Expr, slope: Expr| Expr::raw(Node::Add([constant, Expr::raw(Node::Mul([slope, u.clone()].into()))].into()));
                let denominator = Expr::raw(Node::Pow(affine(d, e), Expr::int(-1)));
                Some(target.undo_expr(Expr::raw(Node::Mul([affine(a, b), denominator].into())), first))
            };
            if sink(Candidate { hole: target.source, values: z, render: &render, kind: Kind::Projective }) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
