use eqfind_core::check::predict;
use eqfind_core::linalg::{axpy, dot, lstsq, max_abs, mean, norm, qr};
use eqfind_core::{Columns, Expr, Mat};

use crate::descent::screen::directions;

#[derive(Clone, Copy)]
enum Atom {
    One,
    Axis(usize),
    Sum(usize, usize, i64),
    Product(usize, usize),
    Reciprocal(usize),
    Ratio(usize, usize),
    Root(usize, Option<usize>),
}

impl Atom {
    fn value(self, x: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Axis(i) => x[i],
            Self::Sum(i, j, s) => x[i] + s as f64 * x[j],
            Self::Product(i, j) => x[i] * x[j],
            Self::Reciprocal(i) => x[i].recip(),
            Self::Ratio(i, j) => x[i] / x[j],
            Self::Root(i, j) => (x[i] * j.map_or(1., |k| x[k])).sqrt(),
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::One => Expr::one(),
            Self::Axis(i) => x(i),
            Self::Sum(i, j, s) => x(i) + s * &x(j),
            Self::Product(i, j) => x(i) * x(j),
            Self::Reciprocal(i) => x(i).powi(-1),
            Self::Ratio(i, j) => x(i) / x(j),
            Self::Root(i, j) => (x(i) * j.map_or_else(Expr::one, x)).sqrt(),
        }
    }
}

struct Bank {
    terms: Vec<Atom>,
    values: Mat,
    linear: usize,
    roots: usize,
}

impl Bank {
    fn new(x: &Mat) -> Self {
        let d = x.cols();
        let mut terms = vec![Atom::One];
        terms.extend((0..d).map(Atom::Axis));
        for i in 0..d {
            for j in 0..i {
                terms.extend([1, -1].map(|s| Atom::Sum(i, j, s)));
            }
        }
        let linear = terms.len();
        for i in 0..d {
            for j in (0..i).map(Some).chain([None]) {
                let a = Atom::Root(i, j);
                if x.row_iter().all(|r| a.value(r).is_finite()) {
                    terms.push(a);
                }
            }
        }
        let roots = terms.len();
        for i in 0..d {
            terms.extend((0..=i).map(|j| Atom::Product(i, j)));
            if !x.col_iter(i).any(|t| t == 0.) {
                terms.push(Atom::Reciprocal(i));
                terms.extend((0..d).filter(|&j| j != i).map(|j| Atom::Ratio(j, i)));
            }
        }
        let values = Mat::from_fn(terms.len(), x.rows(), |j, i| terms[j].value(x.row(i)));
        Self { terms, values, linear, roots }
    }
}

#[derive(Clone, Copy)]
enum Op {
    Times,
    Over,
    Plus,
    Minus,
}

#[derive(Clone, Copy)]
enum Shape {
    Sin,
    Cos,
    Root,
    Exp,
}

#[derive(Clone, Copy)]
struct Feature {
    a: usize,
    b: usize,
    op: Op,
    shape: Shape,
}

impl Op {
    fn value(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Times => a * b,
            Self::Over => a / b,
            Self::Plus => a + b,
            Self::Minus => a - b,
        }
    }
}

impl Feature {
    fn values(self, bank: &Bank) -> Vec<f64> {
        let a = bank.values.row(self.a);
        let b = bank.values.row(self.b);
        a.iter()
            .zip(b)
            .map(|(&u, &v)| {
                let t = self.op.value(u, v);
                match self.shape {
                    Shape::Sin => t.sin(),
                    Shape::Cos => t.cos(),
                    Shape::Root => t.sqrt(),
                    Shape::Exp => t.exp(),
                }
            })
            .collect()
    }

    fn expr(self, bank: &Bank) -> Expr {
        let a = bank.terms[self.a].expr();
        let b = bank.terms[self.b].expr();
        let t = match self.op {
            Op::Times => a * b,
            Op::Over => a / b,
            Op::Plus => a + b,
            Op::Minus => a - b,
        };
        match self.shape {
            Shape::Sin => t.sin(),
            Shape::Cos => t.cos(),
            Shape::Root => t.sqrt(),
            Shape::Exp => t.exp(),
        }
    }
}

fn reject(q: &Mat, v: &mut [f64]) {
    for u in q.row_iter() {
        axpy(-dot(u, v), u, v);
    }
}

fn features(bank: &Bank, basis: &Mat, d: usize, y: &[f64]) -> Vec<(f64, Feature, Vec<f64>)> {
    let n = y.len().min(match d {
        2..=4 => 128,
        5..=6 => 72,
        _ => 40,
    });
    let q = qr(&basis.slice_rows(0, n)).0.t();
    let mut r = y[..n].to_vec();
    reject(&q, &mut r);
    if dot(&r, &r) <= 1e-24 * dot(&y[..n], &y[..n]) {
        return vec![];
    }
    let mut scores = Vec::with_capacity(256);
    let mut w = vec![0.; n];
    let mut v = vec![0.; n];
    let mut score = |f, z: &[f64]| {
        let energy = dot(z, z);
        let removed = q.row_iter().take(if d <= 5 { q.rows() } else { 1 }).map(|u| dot(u, z).powi(2)).sum::<f64>();
        if energy - removed > 1e-12 * energy {
            let gain = dot(&r, z).powi(2) / (energy - removed);
            if gain.is_finite() {
                scores.push((gain, f));
                if scores.len() == 256 {
                    scores.select_nth_unstable_by(24, |a, b| b.0.total_cmp(&a.0));
                    scores.truncate(24);
                }
            }
        }
    };
    let mut phase = |a, b, op: Op| {
        let left = bank.values.row(a);
        let right = bank.values.row(b);
        let feature = |shape| Feature { a, b, op, shape };
        for i in 0..n {
            (w[i], v[i]) = op.value(left[i], right[i]).sin_cos();
        }
        score(feature(Shape::Sin), &w);
        score(feature(Shape::Cos), &v);
        if b == 0 && a < bank.linear {
            for i in 0..n {
                w[i] = left[i].sqrt();
                v[i] = left[i].exp();
            }
            score(feature(Shape::Root), &w);
            score(feature(Shape::Exp), &v);
        }
    };
    for a in 1..bank.terms.len() {
        phase(a, 0, Op::Times);
    }
    for a in 1..bank.linear {
        for b in bank.linear..bank.roots {
            for op in [Op::Times, Op::Over, Op::Plus, Op::Minus] {
                phase(a, b, op);
            }
            phase(b, a, Op::Over);
        }
        if a > d {
            for b in 1..=d {
                phase(a, b, Op::Times);
                phase(a, b, Op::Over);
            }
        }
    }
    if scores.len() > 24 {
        scores.select_nth_unstable_by(24, |a, b| b.0.total_cmp(&a.0));
        scores.truncate(24);
    }
    let q = if n == y.len() {
        q
    } else {
        let q = qr(basis).0.t();
        r = y.to_vec();
        reject(&q, &mut r);
        q
    };
    let energy = dot(&r, &r);
    if energy < 1e-24 * dot(y, y) {
        return vec![];
    }
    let mut u = vec![0.; y.len()];
    let mut out = Vec::new();
    for (_, f) in scores {
        let w = f.values(bank);
        u.copy_from_slice(&w);
        reject(&q, &mut u);
        let score = dot(&r, &u).powi(2) / (energy * dot(&u, &u));
        if score > 0.16 {
            out.push((score, f, w));
        }
    }
    out.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    out.truncate(3);
    out
}

#[derive(Clone, Copy)]
enum Link {
    Log,
    Exp,
}

impl Link {
    fn invert(self, t: f64) -> f64 {
        match self {
            Self::Log => t.exp(),
            Self::Exp => t.ln(),
        }
    }
}

#[derive(Clone, Copy)]
struct Map {
    link: Link,
    gain: f64,
    shift: (i64, usize),
    carrier: usize,
    power: i64,
}

fn number(x: f64) -> Expr {
    if (x - x.round()).abs() < 5e-14 && x.abs() < 1e6 { Expr::int(x.round() as i128) } else { Expr::float(x) }
}

struct Search<'a> {
    x: &'a Mat,
    y: &'a [f64],
    cols: Columns,
    bank: Bank,
    logs: Vec<usize>,
    basis: Mat,
    nulls: Mat,
    probes: Mat,
}

impl Search<'_> {
    fn admits(&self, map: Map, r: &[f64], size: &[f64]) -> bool {
        let c = self.bank.values.row(map.shift.1);
        let m = self.bank.values.row(map.carrier);
        let (mut v, mut error) = (Vec::with_capacity(r.len()), Vec::with_capacity(r.len()));
        for (i, (&t, &size)) in r.iter().zip(size).enumerate() {
            let z = map.link.invert(map.gain * t);
            let blur = 1e-10
                * size
                * match map.link {
                    Link::Log => z,
                    Link::Exp => t.abs().recip(),
                };
            let delta = z - map.shift.0 as f64 * c[i];
            if map.power > 0 {
                v.push(delta / m[i]);
                error.push(blur / m[i].abs());
            } else {
                let relative = blur / delta.abs();
                v.push(m[i] / delta);
                error.push(if relative < 0.1 { 1.2 * relative * (m[i] / delta).abs() } else { f64::INFINITY });
            }
        }
        self.nulls.row_iter().all(|null| {
            let (mut leak, mut bound) = (0., 0.);
            for ((n, v), e) in null.iter().zip(&v).zip(&error) {
                leak += n * v;
                bound += n.abs() * (e + 1e-13 * v.abs());
            }
            !(leak.abs() > bound)
        })
    }

    fn decode(&self, feature: Feature, slopes: &[f64], map: Map, inner: &[f64], design: &Mat) -> Option<Expr> {
        if !inner.iter().all(|t| t.is_finite()) {
            return None;
        }
        let solved = lstsq(design, inner, Some(1e-12)).ok()?;
        if solved.residual_ss.is_some_and(|s| s > 1e-18 * dot(inner, inner)) {
            return None;
        }
        let mut fit = solved.x;
        let floor = 1e-10 * max_abs(&fit);
        let support: Vec<_> = (0..fit.len()).filter(|&j| fit[j].abs() > floor).collect();
        if support.is_empty() {
            return None;
        }
        if support.len() < fit.len() {
            let sparse = lstsq(&design.select_cols(&support), inner, Some(1e-12)).ok()?;
            fit.fill(0.);
            for (&j, c) in support.iter().zip(sparse.x) {
                fit[j] = c;
            }
        }
        if !fit[1..=self.logs.len()].iter().any(|a| a.abs() > floor) {
            return None;
        }
        let term = |j| {
            if j == 0 {
                Expr::one()
            } else if j <= self.logs.len() {
                let k = self.logs[j - 1];
                let x = Expr::sym(k);
                if self.cols.col(k).iter().any(|&a| a < 0.) { x.abs().log() } else { x.log() }
            } else {
                Expr::sym(j - 1 - self.logs.len())
            }
        };
        let v = Expr::sum(fit.iter().enumerate().filter(|(_, c)| c.abs() > floor).map(|(j, &c)| number(c) * term(j)));
        let z = map.shift.0 * &self.bank.terms[map.shift.1].expr() + self.bank.terms[map.carrier].expr() * v.powi(map.power);
        let linked = match map.link {
            Link::Log => z.log(),
            Link::Exp => z.exp(),
        };
        let d = self.x.cols();
        let trend = Expr::sum((0..d).filter(|&j| slopes[j].abs() > 1e-12).map(|j| number(slopes[j]) * Expr::sym(j)));
        let law = trend + number(slopes[d]) * feature.expr(&self.bank) + number(map.gain) * linked;
        predict(&law, &self.cols)?.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 3e-12 * (1. + t.abs())).then_some(law)
    }

    fn residual(&self, slopes: &[f64], w: &[f64], r: &mut [f64]) {
        let d = self.x.cols();
        for (i, t) in r.iter_mut().enumerate() {
            *t = self.y[i] - dot(self.x.row(i), &slopes[..d]) - slopes[d] * w[i];
        }
    }

    fn probe(&self, feature: Feature, slopes: &[f64], r: &[f64]) -> Option<Expr> {
        if r.iter().all(|t| (t - r[0]).abs() <= 1e-12 * (1. + r[0].abs())) {
            return None;
        }
        let size: Vec<_> = (self.x.row_iter().zip(self.y).zip(r))
            .map(|((x, y), r)| 1. + y.abs() + (y - r).abs() + x.iter().zip(slopes).map(|(x, s)| x.abs() * (1. + s.abs())).sum::<f64>())
            .collect();
        let n = self.probes.cols();
        let mut z = vec![0.; n];
        let mut shifted = vec![0.; n];
        for gain in [1., -1.] {
            for link in [Link::Log, Link::Exp] {
                let invert = |t: f64| link.invert(gain * t);
                for (u, &t) in z.iter_mut().zip(r) {
                    *u = invert(t);
                }
                if z.iter().any(|v| !v.is_finite()) {
                    continue;
                }
                for shift in std::iter::once((0, 0)).chain((0..=self.x.cols()).flat_map(|j| [(1, j), (-1, j)])) {
                    let c = self.bank.values.row(shift.1);
                    if matches!(link, Link::Log) && shift.0 != 0 && z.iter().zip(c).any(|(z, c)| *z < 5e-17 * c.abs()) {
                        continue;
                    }
                    for (dst, (&v, &a)) in shifted.iter_mut().zip(z.iter().zip(c)) {
                        *dst = v - shift.0 as f64 * a;
                    }
                    for power in [1, -1] {
                        if power < 0 {
                            for v in &mut shifted {
                                *v = v.recip();
                            }
                        }
                        let threshold = 1e-9 * norm(&shifted);
                        if !threshold.is_finite() || threshold == 0. {
                            continue;
                        }
                        let start = if power > 0 { 0 } else { self.bank.terms.len() };
                        for carrier in 0..self.bank.terms.len() {
                            if !(dot(self.probes.row(start + carrier), &shifted).abs() <= threshold) {
                                continue;
                            }
                            let map = Map { link, gain, shift, carrier, power };
                            if !self.admits(map, r, &size) {
                                continue;
                            }
                            let m = self.bank.values.row(carrier);
                            let delta: Vec<_> = r.iter().zip(c).map(|(&t, b)| invert(t) - shift.0 as f64 * b).collect();
                            let (factor, rhs) = if power > 0 { (m, delta.as_slice()) } else { (delta.as_slice(), m) };
                            let design = Mat::from_fn(r.len(), self.basis.cols(), |i, j| factor[i] * self.basis[(i, j)]);
                            if !design.is_finite() {
                                continue;
                            }
                            if let Some(law) = self.decode(feature, slopes, map, rhs, &design) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn refine(&self, feature: Feature, w: &[f64], init: &[f64]) -> Option<Expr> {
        let k = 1 + self.logs.len();
        let n = self.x.rows();
        let space = self.basis.select_cols(&(0..k).collect::<Vec<_>>());
        let q = qr(&space).0.t();
        let mut r = vec![0.; n];
        let mut v = vec![0.; n];
        self.residual(init, w, &mut r);
        let mut candidates = Vec::new();
        for lambda in [1., -1.] {
            let z: Vec<_> = r.iter().map(|t| (lambda * t).exp()).collect();
            for (carrier, m) in self.bank.values.row_iter().enumerate() {
                for power in [1, -1] {
                    if matches!(self.bank.terms[carrier], Atom::Reciprocal(_)) || power < 0 && matches!(self.bank.terms[carrier], Atom::One | Atom::Ratio(_, _))
                    {
                        continue;
                    }
                    for i in 0..n {
                        v[i] = if power > 0 { z[i] / m[i] } else { z[i] * m[i] };
                    }
                    let size = dot(&v, &v);
                    reject(&q, &mut v);
                    let loss = dot(&v, &v) / size;
                    if loss < 0.04 {
                        candidates.push((loss, carrier, power, lambda));
                    }
                }
            }
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let d = self.x.cols();
        let means: Vec<_> = (0..d).map(|j| mean(self.cols.col(j))).chain([mean(w)]).collect();
        for (_, carrier, power, mut lambda) in candidates.into_iter().take(6) {
            let m = self.bank.values.row(carrier);
            let mut slopes = init.to_vec();
            let free_gain = carrier != 0;
            let mut design = Mat::zeros(n, k + d + 1 + usize::from(free_gain));
            let mut previous = f64::INFINITY;
            for _ in 0..9 {
                self.residual(&slopes, w, &mut r);
                let center = mean(&r);
                for i in 0..n {
                    let z = (lambda * r[i]).exp();
                    v[i] = if power > 0 { z / m[i] } else { z * m[i] };
                    let row = design.row_mut(i);
                    row[..k].copy_from_slice(space.row(i));
                    for j in 0..=d {
                        let a = if j == d { w[i] } else { self.x[(i, j)] };
                        row[k + j] = v[i] * (a - means[j]);
                    }
                    if free_gain {
                        row[k + d + 1] = v[i] * (r[i] - center);
                    }
                }
                if !design.is_finite() {
                    break;
                }
                r.copy_from_slice(&v);
                reject(&q, &mut r);
                let loss = dot(&r, &r) / dot(&v, &v);
                if loss < 1e-24 {
                    let map = Map { link: Link::Log, gain: power as f64 / lambda, shift: (0, 0), carrier, power };
                    if let Some(law) = self.decode(feature, &slopes, map, &v, &space) {
                        return Some(law);
                    }
                }
                if !(loss < previous) {
                    break;
                }
                previous = loss;
                let Ok(step) = lstsq(&design, &v, Some(1e-12)) else { break };
                if free_gain {
                    lambda -= step.x[k + d + 1];
                    if !(0.1..=10.).contains(&lambda.abs()) {
                        break;
                    }
                }
                for j in 0..=d {
                    slopes[j] += step.x[k + j] / lambda;
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(2..=8).contains(&d) || n < 4 * d + 12 || !(1e-10..1e12).contains(&max_abs(y)) {
        return None;
    }
    let logs: Vec<_> = (0..d).filter(|&j| x.col_iter(j).all(|a| a != 0.)).collect();
    if logs.is_empty() {
        return None;
    }
    let k = logs.len() + 1;
    let basis = Mat::from_fn(n, k + d, |i, j| {
        if j == 0 {
            1.
        } else if j < k {
            x[(i, logs[j - 1])].abs().ln()
        } else {
            x[(i, j - k)]
        }
    });
    let bank = Bank::new(x);
    let ranked = features(&bank, &basis, d, y);
    let best = ranked.first()?.0;
    let rows = basis.cols() + 3;
    let contrast = directions(&basis.slice_rows(0, rows), rows - 1..rows).into_vec();
    let count = bank.terms.len();
    let mut probes = Mat::from_fn(2 * count, rows, |j, i| {
        let m = bank.values[(j % count, i)];
        if j < count { contrast[i] / m } else { contrast[i] * m }
    });
    for row in probes.as_mut_slice().chunks_exact_mut(rows) {
        let size = norm(row);
        row.iter_mut().for_each(|t| *t /= size);
    }
    let nulls = directions(&basis, k + d..k + d + 8);
    let search = Search { x, y, cols: Columns::new(x), bank, logs, basis, nulls, probes };
    let mut r = vec![0.; n];
    for (score, feature, wave) in ranked {
        if score < 0.5 * best {
            break;
        }
        let design = Mat::from_fn(n, k + d + 1, |i, j| if j == k + d { wave[i] } else { search.basis[(i, j)] });
        let Ok(fit) = lstsq(&design, y, Some(1e-12)) else { continue };
        let init = &fit.x[k..];
        let gain = init[d].signum();
        let mut rounded = [0.; 9];
        for (c, a) in rounded.iter_mut().zip(init) {
            *c = a.round();
        }
        if rounded[d] == 0. {
            rounded[d] = gain;
        }
        let mut starts = vec![rounded];
        let mut unit = [0.; 9];
        unit[d] = gain;
        starts.push(unit);
        let mut nearby = Vec::new();
        for &term in &search.bank.terms[1..search.bank.linear] {
            for sign in [1., -1.] {
                let mut c = unit;
                match term {
                    Atom::Axis(i) => c[i] = sign,
                    Atom::Sum(i, j, s) => {
                        c[i] = sign;
                        c[j] = sign * s as f64;
                    }
                    _ => unreachable!(),
                }
                let distance = c.iter().zip(init).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
                nearby.push((distance, c));
            }
        }
        nearby.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        starts.extend(nearby.into_iter().take(4).map(|(_, c)| c));
        for (i, slopes) in starts.iter().enumerate() {
            if starts[..i].contains(slopes) {
                continue;
            }
            search.residual(slopes, &wave, &mut r);
            if let Some(law) = search.probe(feature, slopes, &r) {
                return Some(law);
            }
        }
        if score > 0.45
            && let Some(law) = search.refine(feature, &wave, init)
        {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64) -> Mat {
        Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(1.2, 4.7, 640))
    }

    #[test]
    fn crossed_links_extrapolate_with_unseen_gains() {
        let x = panel(8821);
        let test = Columns::new(&panel(372));
        for formula in [
            "x1-x4+sin((x0+x3)*sqrt(x1*x4))+log(x3*x4/log(2.73183*x0*x1**2))",
            "x0-cos(x1-x3+sqrt(x0*x4))-log(1+x1*log(1.39171*x3*x4)/x2)",
            "x2+sin(x0*x1)-exp(-log(3.01873*x2*x4)/x1)",
            "x1-x0-cos((x4+x3)*sqrt(x0*x2))+log(x3+x1/(x2+log(2.83157*x1*x3)))",
            "0.73183*x2-1.39741*cos((x1-x2)*sqrt(x2*x4))+log(x0*log(6.71937*x1*x3)/x4)",
        ] {
            let truth = parse(formula).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let law = propose(&x, &y).unwrap_or_else(|| panic!("lost {formula}"));
            let expected = test.eval(&truth);
            assert!(test.eval(&law).iter().zip(expected).all(|(p, t)| (p - t).abs() < 1e-10 * (1. + t.abs())), "{law}");
        }
    }

    #[test]
    fn signed_and_domain_rows_cannot_be_dropped() {
        let mut x = panel(649);
        for i in (0..x.rows()).step_by(2) {
            x[(i, 1)] *= -1.;
            x[(i, 3)] *= -1.;
        }
        let truth = parse("x1+cos(x0*x3)-log(x2/log(2.39271*x1*x3))").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        assert!(propose(&x, &y).is_some());
        y[127] *= -1.;
        assert!(propose(&x, &y).is_none());
        y[127] *= -1.;
        x[(127, 3)] = 0.;
        assert!(propose(&x, &y).is_none());
    }
}
