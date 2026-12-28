use std::sync::LazyLock;

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{all_finite, allclose, axpy, dot, lstsq_gelsy, max_abs, mean, median, norm, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npz::Npz;

use crate::blocks::Network;

struct Decoder {
    shape: Network<41, 9>,
    power: Network<9, 6>,
    powers: [f64; 6],
}

static DECODER: LazyLock<Decoder> = LazyLock::new(|| {
    let npz = Npz::from_bytes(include_bytes!("../factors.npz")).expect("embedded factor decoder");
    Decoder { shape: Network::load(&npz, "shape"), power: Network::load(&npz, "power"), powers: npz.f64("powers").unwrap().1.try_into().unwrap() }
});

struct Probe {
    log: Vec<f64>,
    center: f64,
    spread: f64,
    negative: u128,
}

impl Probe {
    fn new(mut values: Vec<f64>) -> Self {
        let mut negative = 0;
        for (i, v) in values.iter_mut().enumerate() {
            if *v < 0. {
                negative |= 1 << i;
            }
            *v = v.abs().ln();
        }
        let center = mean(&values);
        for v in &mut values {
            *v -= center;
        }
        let spread = (dot(&values, &values) / values.len() as f64).sqrt();
        Self { log: values, center, spread, negative }
    }
}

struct Axis {
    j: usize,
    k: Option<usize>,
    probes: [Probe; 8],
}

impl Axis {
    fn new(cols: &Columns, j: usize, k: Option<usize>) -> Self {
        let mut values: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::with_capacity(cols.rows()));
        for (i, &v) in cols.col(j).iter().enumerate() {
            let x = v + k.map_or(0., |l| cols.col(l)[i]);
            let (s, c) = x.sin_cos();
            let (a, b) = (x * x).sin_cos();
            let (r, t) = x.abs().sqrt().sin_cos();
            for (dest, z) in values.iter_mut().zip([x, x.abs().ln(), s, c, a, b, r, t]) {
                dest.push(z);
            }
        }
        Self { j, k, probes: values.map(Probe::new) }
    }

    fn expr(&self, op: usize) -> Expr {
        let mut x = Expr::sym(self.j);
        if let Some(k) = self.k {
            x = x + Expr::sym(k);
        }
        match op {
            0 => x,
            1 => x.abs().log(),
            2 => x.sin(),
            3 => x.cos(),
            4 => x.powi(2).sin(),
            5 => x.powi(2).cos(),
            6 => x.abs().sqrt().sin(),
            _ => x.abs().sqrt().cos(),
        }
    }
}

#[derive(Clone, Copy)]
struct Token {
    axis: usize,
    op: usize,
    power: f64,
}

fn nearest(slope: f64) -> f64 {
    let dist = |p: &f64| (slope.abs() - p).abs();
    *DECODER.powers.iter().min_by(|a, b| dist(a).total_cmp(&dist(b))).unwrap()
}

fn next(axes: &[Axis], prefix: &[(usize, usize)], r: &[f64], learned: bool, rank: usize) -> Option<(usize, usize)> {
    let n = r.len() as f64;
    let scale = (dot(r, r) / n).sqrt();
    if !(1e-10..1e3).contains(&scale) {
        return None;
    }
    let mut best = [(0., 0, 0); 2];
    for (axis, a) in axes.iter().enumerate() {
        let mut profile = [0.; 41];
        profile[0] = scale;
        let mut high: f64 = 0.;
        for (op, u) in a.probes.iter().enumerate() {
            if !(1e-10..1e3).contains(&u.spread) || prefix.contains(&(axis, op)) {
                continue;
            }
            let corr = dot(&u.log, r) / (n * scale * u.spread);
            let slope = corr * scale / u.spread;
            let gap = slope.abs() - nearest(slope);
            let loss = 1.0001 - corr * corr;
            let grid = loss + (gap * u.spread / scale).powi(2);
            profile[5 * op + 1..5 * op + 6].copy_from_slice(&[corr.abs(), slope.abs().min(5.), u.spread, loss.ln(), grid.min(10.).ln()]);
            high = high.max(corr.abs());
        }
        if high < 0.25 {
            continue;
        }
        let shape = learned.then(|| DECODER.shape.probabilities(&profile));
        for op in 0..8 {
            let corr = profile[5 * op + 1];
            if corr < 0.25 || corr < 0.65 * high {
                continue;
            }
            let score = corr * corr * shape.as_ref().map_or(1., |p| 0.85 + 0.15 * p[op + 1]);
            if score > best[1].0 {
                best[1] = (score, axis, op);
                if score > best[0].0 {
                    best.swap(0, 1);
                }
            }
        }
    }
    let (score, axis, op) = best[rank];
    (score > 0.).then_some((axis, op))
}

fn power(slope: f64, spread: f64, noise: f64, n: usize, learned: bool) -> f64 {
    if !learned {
        return nearest(slope).copysign(slope);
    }
    let signal = slope.abs() * spread;
    let corr = signal / signal.hypot(noise).max(1e-15);
    let sigma = noise / (spread * (n as f64).sqrt());
    let mut x = [0.; 9];
    x[..3].copy_from_slice(&[corr, slope.abs().min(5.), sigma.min(2.)]);
    for (v, p) in x[3..].iter_mut().zip(DECODER.powers) {
        *v = ((slope.abs() - p).abs() / (0.04 + sigma)).min(5.);
    }
    let p = DECODER.power.probabilities(&x);
    DECODER.powers[(0..6).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap()].copysign(slope)
}

fn probe<'a>(axes: &'a [Axis], token: &Token) -> &'a Probe {
    &axes[token.axis].probes[token.op]
}

fn half(p: f64) -> f64 {
    let h = (p * 2.).round() * 0.5;
    if (h - p).abs() < 1e-12 { h } else { p }
}

fn product(axes: &[Axis], tokens: &[Token], unsigned: usize, gain: f64) -> Expr {
    let mut center = 0.;
    let mut factors = Vec::with_capacity(tokens.len() + 1);
    for (i, t) in tokens.iter().enumerate() {
        let p = half(t.power);
        if p == 0. {
            continue;
        }
        let mut x = axes[t.axis].expr(t.op);
        if unsigned & (1 << i) != 0 || p.fract() != 0. {
            x = x.abs();
        }
        center += p * probe(axes, t).center;
        factors.push(if (2. * p).fract() == 0. { x.powr((2. * p) as i128, 2) } else { x.pow(&Expr::float(p)) });
    }
    factors.push(Expr::float(gain * (-center).exp()));
    Expr::product(factors)
}

fn negative(axes: &[Axis], tokens: &[Token], unsigned: usize) -> u128 {
    let mut bits = 0;
    for (i, t) in tokens.iter().enumerate() {
        if unsigned & (1 << i) == 0 && half(t.power).abs() % 2. == 1. {
            bits ^= probe(axes, t).negative;
        }
    }
    bits
}

fn values(axes: &[Axis], tokens: &[Token], signs: u128, n: usize) -> Vec<f64> {
    let mut v = vec![0.; n];
    for t in tokens {
        axpy(t.power, &probe(axes, t).log, &mut v);
    }
    for (i, a) in v.iter_mut().enumerate() {
        *a = if signs & (1 << i) == 0 { a.exp() } else { -a.exp() };
    }
    v
}

fn project(v: &mut [f64], basis: &[Vec<f64>]) {
    for q in basis {
        axpy(-dot(v, q), q, v);
    }
}

fn extend(basis: &mut Vec<Vec<f64>>, mut v: Vec<f64>) -> bool {
    let scale = norm(&v);
    project(&mut v, basis);
    let length = norm(&v);
    if !length.is_finite() || length <= 1e-10 * scale {
        return false;
    }
    for x in &mut v {
        *x /= length;
    }
    basis.push(v);
    true
}

const CHECKS: usize = 6;

struct Quotient {
    letters: Vec<Vec<f64>>,
    names: Vec<(usize, i64)>,
    tests: Mat,
    basis: Vec<Vec<f64>>,
}

impl Quotient {
    fn new(cols: &Columns) -> Self {
        let n = cols.rows();
        let mut letters = vec![vec![1.; n]];
        let mut names = vec![(0, 0)];
        let mut basis = Vec::new();
        extend(&mut basis, letters[0].clone());
        for p in [1, 2] {
            for j in 0..cols.dimension() {
                let a = cols.col(j).iter().map(|x| x.powi(p)).collect::<Vec<_>>();
                if extend(&mut basis, a.clone()) {
                    letters.push(a);
                    names.push((j, i64::from(p)));
                }
            }
        }
        let mut tests = Mat::zeros(CHECKS * letters.len(), n);
        for j in 0..CHECKS {
            let mut q = vec![0.; n];
            q[j] = 1.;
            project(&mut q, &basis);
            for (k, a) in letters.iter().enumerate() {
                for i in 0..n {
                    tests[(k * CHECKS + j, i)] = q[i] * a[i];
                }
            }
        }
        Self { letters, names, tests, basis }
    }

    fn ratio(&self, z: &[f64]) -> Option<Expr> {
        let mut signatures = [[0.; CHECKS]; 17];
        let mut energies = [0.; 17];
        let letter = |i: usize| Expr::sym(self.names[i].0).powi(self.names[i].1);
        let threshold = 1e-18 * dot(z, z);
        for k in 0..self.letters.len() {
            let sig = std::array::from_fn(|j| dot(self.tests.row(k * CHECKS + j), z));
            let energy = dot(&sig, &sig);
            signatures[k] = sig;
            energies[k] = energy;
            let other = if energy < threshold {
                None
            } else {
                let Some(j) = (0..k).find(|&j| dot(&sig, &signatures[j]).powi(2) >= (1. - 1e-12) * energy * energies[j]) else { continue };
                Some(j)
            };
            let size = self.letters.len();
            let a = Mat::from_fn(z.len(), size + usize::from(other.is_some()), |i, j| {
                if j == size { -z[i] * self.letters[other.unwrap()][i] } else { self.letters[j][i] }
            });
            let rhs: Vec<_> = z.iter().zip(&self.letters[k]).map(|(x, d)| x * d).collect();
            let fit = lstsq_gelsy(&a, &rhs, Some(1e-12)).ok()?;
            let min = max_abs(&fit.x[..size]) * 1e-11;
            let terms = (0..size).filter(|&j| fit.x[j].abs() > min).collect::<Vec<_>>();
            if !(1..=4).contains(&terms.len()) {
                return None;
            }
            let num = Expr::sum(terms.into_iter().map(|j| Expr::float(fit.x[j]) * letter(j)));
            let mut den = letter(k);
            if let Some(j) = other {
                den = den + Expr::float(fit.x[size]) * letter(j);
            }
            return Some(num / den);
        }
        None
    }
}

struct Search<'a> {
    axes: Vec<Axis>,
    cols: Columns,
    y: &'a [f64],
    quotient: Quotient,
    weight: Vec<f64>,
    affine: Vec<Vec<f64>>,
    residual: Vec<f64>,
}

impl Search<'_> {
    fn accepts(&self, e: &Expr) -> bool {
        predict(e, &self.cols).is_some_and(|v| allclose(&v, self.y, 1e-10, 1e-12 * std(self.y)) && fvu(&v, self.y).is_some_and(|x| x <= 1e-22))
    }

    fn additive(&self, initial: &[Token], unsigned: usize, signs: u128, mut v: Vec<f64>) -> Option<Expr> {
        let mut tokens = initial.to_vec();
        let n = v.len();
        let total = dot(&self.residual, &self.residual);
        let mut limit = 0.32 * total;
        for _ in 0..9 {
            for (x, w) in v.iter_mut().zip(&self.weight) {
                *x *= w;
            }
            let mut z = v.clone();
            project(&mut z, &self.affine);
            let gain = dot(&z, &self.residual) / dot(&z, &z);
            let mut error = self.residual.clone();
            axpy(-gain, &z, &mut error);
            let ss = dot(&error, &error);
            if !ss.is_finite() || ss >= limit {
                return None;
            }
            if ss < 1e-24 * total {
                let d = self.cols.dimension();
                let a = Mat::from_fn(n, d + 2, |i, j| match j {
                    0 => self.weight[i],
                    j if j > d => v[i],
                    j => self.weight[i] * self.cols.col(j - 1)[i],
                });
                let b = self.y.iter().zip(&self.weight).map(|(y, w)| y * w).collect::<Vec<_>>();
                let c = lstsq_gelsy(&a, &b, Some(1e-13)).ok()?.x;
                let mut e = product(&self.axes, &tokens, unsigned, c[d + 1]);
                let min = 1e-13 * norm(&b);
                for (j, &coef) in c[..=d].iter().enumerate() {
                    if coef.abs() * a.col_iter(j).map(|t| t * t).sum::<f64>().sqrt() > min {
                        e = e + Expr::float(coef) * if j == 0 { Expr::one() } else { Expr::sym(j - 1) };
                    }
                }
                return self.accepts(&e).then_some(e);
            }
            limit = 0.95 * ss;
            let mut jacobian = vec![z];
            for t in &tokens {
                let mut col = v.iter().zip(&probe(&self.axes, t).log).map(|(x, u)| x * u).collect::<Vec<_>>();
                project(&mut col, &self.affine);
                jacobian.push(col);
            }
            let jac = Mat::from_fn(n, jacobian.len(), |i, j| jacobian[j][i]);
            let step = lstsq_gelsy(&jac, &error, Some(1e-12)).ok()?.x;
            for (t, delta) in tokens.iter_mut().zip(&step[1..]) {
                t.power += (delta / gain).clamp(-1., 1.);
            }
            v = values(&self.axes, &tokens, signs, n);
        }
        None
    }

    fn refine(&self, carrier: &[Token], unsigned: usize, k: i64, mut q: Vec<f64>, budget: &mut usize) -> Option<Expr> {
        let basis = &self.quotient.basis;
        let mut tokens = carrier.to_vec();
        let mut limit = 0.28;
        for iter in 0..10 {
            let mut r = q.clone();
            project(&mut r, basis);
            let variance = dot(&q, &q) - dot(&q, &basis[0]).powi(2);
            let err = dot(&r, &r) / variance;
            if !(0.0..limit).contains(&err) {
                return None;
            }
            if iter == 0 {
                *budget -= 1;
            }
            if err < 1e-26 {
                let ratio = self.quotient.ratio(&q)?;
                let e = product(&self.axes, &tokens, unsigned, 1.) * ratio.powi(k);
                return self.accepts(&e).then_some(e);
            }
            limit = 0.8 * err;
            let mut jac = Mat::zeros(tokens.len(), q.len());
            for (j, t) in tokens.iter().enumerate() {
                let col = jac.row_mut(j);
                for ((v, x), l) in col.iter_mut().zip(&q).zip(&probe(&self.axes, t).log) {
                    *v = x * l;
                }
                project(col, basis);
            }
            let step = lstsq_gelsy(&jac.t(), &r, Some(1e-11)).ok()?.x;
            if max_abs(&step) > 1.5 {
                return None;
            }
            r.fill(0.);
            for (t, u) in tokens.iter_mut().zip(step) {
                t.power += u * k as f64;
                axpy(-u, &probe(&self.axes, t).log, &mut r);
            }
            for (x, delta) in q.iter_mut().zip(r) {
                *x *= delta.exp();
            }
        }
        None
    }

    fn quotient(&self, tokens: &[Token], budget: &mut usize) -> Option<Expr> {
        let last = tokens.len() - 1;
        let mut carrier = Vec::with_capacity(tokens.len());
        for omit in 0usize..1 << last {
            if omit != (1 << last) - 1 && (omit.count_ones() > 2 || (0..last).any(|i| omit & (1 << i) != 0 && tokens[i].op != 0)) {
                continue;
            }
            carrier.clear();
            for (i, &t) in tokens.iter().enumerate() {
                if omit & (1 << i) == 0 {
                    carrier.push(t);
                }
            }
            let signs = negative(&self.axes, &carrier, 0);
            let n = self.y.len();
            let mut z = values(&self.axes, &carrier, 0, n);
            for (v, t) in z.iter_mut().zip(self.y) {
                *v = t / *v;
            }
            if !all_finite(&z) {
                continue;
            }
            for unsigned in [usize::MAX, 0] {
                if unsigned == 0 && (signs == 0 || signs == u128::MAX >> (128 - n)) {
                    break;
                }
                let mut q = z.clone();
                if unsigned == 0 {
                    for (i, v) in q.iter_mut().enumerate() {
                        if signs & (1 << i) != 0 {
                            *v = -*v;
                        }
                    }
                }
                for k in [1, 2, 4] {
                    if k > 1 {
                        if q.iter().any(|&a| a < 0.) {
                            break;
                        }
                        for a in &mut q {
                            *a = a.sqrt();
                        }
                    }
                    if let Some(ratio) = self.quotient.ratio(&q) {
                        let e = product(&self.axes, &carrier, unsigned, 1.) * ratio.powi(k);
                        if self.accepts(&e) {
                            return Some(e);
                        }
                    }
                    if *budget > 0
                        && carrier.len() <= 5
                        && (omit.count_ones() <= 1 || carrier.len() == 1)
                        && (k == 1 || carrier.iter().any(|t| t.power.abs() >= 0.75 * k as f64))
                    {
                        if let Some(e) = self.refine(&carrier, unsigned, k, q.clone(), budget) {
                            return Some(e);
                        }
                        if *budget > 0
                            && let Some(e) = self.refine(&carrier, unsigned, -k, q.iter().map(|x| x.recip()).collect(), budget)
                        {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }

    fn decode(&self, y: &[f64], direct: bool, learned: bool, full: bool) -> Option<Expr> {
        let target = Probe::new(y.to_vec());
        let n = y.len();
        let all = u128::MAX >> (128 - n);
        let single = &self.axes[..self.cols.dimension()];
        for (axes, rank) in [(&self.axes[..], 0), (single, 0), (&self.axes[..], 1)].into_iter().take(if full { 3 } else { 2 }) {
            let Some(first) = next(axes, &[], &target.log, learned, rank) else { continue };
            let mut support = vec![first];
            let mut tokens = Vec::with_capacity(8);
            let mut budget = 24;
            loop {
                let logs = Mat::from_fn(n, support.len(), |i, j| {
                    let (axis, op) = support[j];
                    axes[axis].probes[op].log[i]
                });
                let Ok(fit) = lstsq_gelsy(&logs, &target.log, Some(1e-11)) else { break };
                let mut r = target.log.clone();
                tokens.clear();
                for (&(axis, op), &p) in support.iter().zip(&fit.x) {
                    tokens.push(Token { axis, op, power: p });
                    axpy(-p, &axes[axis].probes[op].log, &mut r);
                }
                let noise = (dot(&r, &r) / n as f64).sqrt();
                if direct && noise < 1e-10 && max_abs(&fit.x) < 128. {
                    for mask in 0..1 << tokens.len() {
                        let diff = negative(axes, &tokens, mask) ^ target.negative;
                        if diff == 0 || diff == all {
                            let gain = if diff == 0 { target.center.exp() } else { -target.center.exp() };
                            let e = product(axes, &tokens, mask, gain);
                            if self.accepts(&e) {
                                return Some(e);
                            }
                            break;
                        }
                    }
                }
                for t in &mut tokens {
                    t.power = power(t.power, probe(axes, t).spread, noise, n, learned);
                }
                if direct && let Some(e) = self.quotient(&tokens, &mut budget) {
                    return Some(e);
                }
                let signs = negative(axes, &tokens, 0);
                let odd = tokens.iter().filter(|t| t.power.fract() != 0.).fold(signs, |s, t| s ^ probe(axes, t).negative);
                for (i, bits) in [signs, 0, odd].into_iter().enumerate() {
                    if i > 0 && (bits == signs || bits == (signs ^ all)) || i == 2 && (bits == 0 || bits == all) {
                        continue;
                    }
                    let v = values(axes, &tokens, bits, n);
                    if let Some(e) = self.additive(&tokens, if i == 1 { usize::MAX } else { 0 }, bits, v) {
                        return Some(e);
                    }
                }
                if tokens.len() == if full { 8 } else { 6 } || noise > 0.94 * target.spread {
                    break;
                }
                let Some(t) = next(axes, &support, &r, learned, 0) else { break };
                support.push(t);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64], full: bool, learned: bool) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || !(80..=128).contains(&y.len()) || x.rows() != y.len() || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !(1e-30..1e40).contains(&scale) {
        return None;
    }
    let cols = Columns::new(x);
    let mut axes: Vec<_> = (0..x.cols()).map(|j| Axis::new(&cols, j, None)).collect();
    let weight = y.iter().map(|t| 1. / (scale + t.abs())).collect::<Vec<_>>();
    let mut affine = Vec::new();
    extend(&mut affine, weight.clone());
    for j in 0..x.cols() {
        for k in 0..j {
            axes.push(Axis::new(&cols, j, Some(k)));
        }
        extend(&mut affine, cols.col(j).iter().zip(&weight).map(|(a, w)| a * w).collect());
    }
    let mut residual = y.iter().zip(&weight).map(|(a, w)| a * w).collect::<Vec<_>>();
    project(&mut residual, &affine);
    let quotient = Quotient::new(&cols);
    let search = Search { axes, cols, y, quotient, weight, affine, residual };
    search.decode(y, true, learned, full).or_else(|| {
        let seed = search.residual.iter().zip(&search.weight).map(|(a, w)| a / w).collect::<Vec<_>>();
        search.decode(&seed, false, learned, full)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64) -> Mat {
        Mat::from_vec(112, 5, Generator::new(seed).uniform_vec(0.17, 5.63, 560))
    }

    #[test]
    fn composed_factors_extrapolate_to_fresh_rows() {
        let x = panel(45011);
        let train = Columns::new(&x);
        let test = Columns::new(&panel(38127));
        for law in [
            "(x0+x2)**1.318*abs(sin(x3**2))**2.632/(x1**0.339*abs(log(x4))**1.45)",
            "(sin(sqrt(x1))*(1.383*x0+0.669*x3)/(1.215+0.448*x2))**4",
            "0.319*x2-0.157*x4+1.847*sin(x0**2)*x1**1.5/x3",
        ] {
            let truth = parse(law).unwrap();
            let e = propose(&x, &train.eval(&truth), true, true).unwrap_or_else(|| panic!("missed {law}"));
            let pred = test.eval(&e);
            let actual = test.eval(&truth);
            assert!(allclose(&pred, &actual, 1e-10, 1e-12 * std(&actual)), "{e}");
            assert!(fvu(&pred, &actual).unwrap() <= 1e-22, "{e}");
        }
    }

    #[test]
    fn a_single_sign_change_vetoes_a_perfect_magnitude_fit() {
        let x = panel(71021);
        let mut y = Columns::new(&x).eval(&parse("0.863*abs(sin(x1))*cos(x0)*x2**2*log(x4)/sqrt(x3)").unwrap());
        for learned in [true, false] {
            assert!(propose(&x, &y, true, learned).is_some());
            y[75] = -y[75];
            assert!(propose(&x, &y, true, learned).is_none());
            y[75] = -y[75];
        }
    }
}
