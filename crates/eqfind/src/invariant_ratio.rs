use eqfind_core::check::predict;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{QrFactor, all_finite, axpy, dot, lstsq, max_abs, median};
use eqfind_core::{Columns, Expr, Mat, Num};

use crate::descent::screen::columns_of;

const DIM: usize = 8;
const CHECKS: usize = 10;
const PAIR_WINDOW: f64 = 2e-6;

#[derive(Clone, Copy)]
enum Atom {
    One,
    Power(usize, i32),
    Product(usize, usize),
    Carrier([u8; DIM]),
    Wave(usize, Option<usize>, bool, bool),
    Exp(usize, i32),
    Log(usize, Option<usize>),
    Root(Option<usize>, usize, Option<usize>),
}

impl Atom {
    fn expr(self) -> Expr {
        let x = Expr::sym;
        let sum = |i, j: Option<usize>| j.map_or_else(|| x(i), |j| x(i) + x(j));
        match self {
            Self::One => Expr::one(),
            Self::Power(i, p) => x(i).powi(p.into()),
            Self::Product(i, j) => x(i) * x(j),
            Self::Carrier(p) => p.into_iter().enumerate().filter(|&(_, a)| a > 0).fold(Expr::one(), |v, (i, a)| v * x(i).powi(a.into())),
            Self::Wave(i, j, ratio, cosine) => {
                let a = j.map_or_else(|| x(i), |j| if ratio { x(i) / x(j) } else { x(i) * x(j) });
                if cosine { a.cos() } else { a.sin() }
            }
            Self::Exp(i, p) => (Expr::int(p.into()) * x(i)).exp(),
            Self::Log(i, j) => sum(i, j).abs().log(),
            Self::Root(k, i, j) => (k.map_or_else(Expr::one, x) * sum(i, j)).sqrt(),
        }
    }
}

fn carriers(cols: &Columns, z: &[f64]) -> Vec<[u8; DIM]> {
    let y: Vec<_> = z.iter().map(|t| t.abs().ln()).collect();
    let a = Mat::from_fn(z.len(), cols.dimension() + 1, |i, j| if j == 0 { 1. } else { cols.col(j - 1)[i].abs().ln() });
    if !all_finite(&y) || !a.is_finite() {
        return vec![];
    }
    let Ok(fit) = lstsq(&a, &y, None) else { return vec![] };
    let mut out = Vec::new();
    for scale in [1., -1., 2., -2.] {
        let mut p = [0; DIM];
        for (u, &b) in p.iter_mut().zip(&fit.x[1..]) {
            *u = (scale * b).round().clamp(0., 8.) as u8;
        }
        let degree = p.iter().sum::<u8>();
        if (degree > 6 || (degree >= 5 && p.iter().all(|&a| a < degree - 2))) && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

struct Bank {
    names: Vec<Atom>,
    scales: Vec<f64>,
    poly: Mat,
    gates: Mat,
    quad: [[usize; DIM]; DIM],
    width: usize,
    waves: usize,
}

impl Bank {
    fn new(cols: &Columns, z: &[f64]) -> Option<Self> {
        let n = cols.rows();
        let d = cols.dimension();
        let mut names = Vec::new();
        let mut scales = Vec::new();
        let mut data = Vec::new();
        let mut row = vec![1.; n];
        let mut push = |data: &mut Vec<f64>, name, row: &[f64]| {
            let s = dot(row, row).sqrt();
            if !(1e-65..1e65).contains(&s) {
                return None;
            }
            let id = names.len();
            names.push(name);
            scales.push(s);
            data.extend(row.iter().map(|v| v / s));
            Some(id)
        };
        push(&mut data, Atom::One, &row)?;
        for i in 0..d {
            push(&mut data, Atom::Power(i, 1), cols.col(i))?;
        }
        let mut quad = [[0; DIM]; DIM];
        for i in 0..d {
            for j in i..d {
                for ((v, a), b) in row.iter_mut().zip(cols.col(i)).zip(cols.col(j)) {
                    *v = a * b;
                }
                quad[i][j] = push(&mut data, Atom::Product(i, j), &row)?;
                quad[j][i] = quad[i][j];
            }
        }
        let width = 1 + d + d * (d + 1) / 2;
        for i in 0..d {
            for p in [3, 4] {
                for (v, a) in row.iter_mut().zip(cols.col(i)) {
                    *v = a.powi(p);
                }
                push(&mut data, Atom::Power(i, p), &row);
            }
        }
        for p in carriers(cols, z) {
            row.fill(1.);
            for (i, &power) in p.iter().enumerate().filter(|&(_, &power)| power != 0) {
                for (v, a) in row.iter_mut().zip(cols.col(i)) {
                    *v *= a.powi(power.into());
                }
            }
            push(&mut data, Atom::Carrier(p), &row);
        }
        for i in 0..d {
            for cosine in [false, true] {
                for (v, a) in row.iter_mut().zip(cols.col(i)) {
                    *v = if cosine { a.cos() } else { a.sin() };
                }
                push(&mut data, Atom::Wave(i, None, false, cosine), &row)?;
            }
        }
        let split = data.len() / n;
        let waves = split - 2 * d;
        let poly = Mat::from_vec(split, n, data);
        let mut data = Vec::new();
        let mut add = |name, row: &[f64]| push(&mut data, name, row);
        let mut arg = vec![0.; n];
        for i in 0..d {
            for rate in [-1, 1] {
                for (v, &a) in row.iter_mut().zip(cols.col(i)) {
                    *v = (a * f64::from(rate)).exp();
                }
                add(Atom::Exp(i, rate), &row);
            }
            for j in std::iter::once(None).chain((i + 1..d).map(Some)) {
                for (k, v) in arg.iter_mut().enumerate() {
                    *v = cols.col(i)[k] + j.map_or(0., |j| cols.col(j)[k]);
                }
                for (v, a) in row.iter_mut().zip(&arg) {
                    *v = a.abs().ln();
                }
                add(Atom::Log(i, j), &row);
                for k in std::iter::once(None).chain((0..d).map(Some)) {
                    if j.is_none() && k.is_some_and(|k| k <= i) {
                        continue;
                    }
                    for (t, v) in row.iter_mut().enumerate() {
                        *v = (arg[t] * k.map_or(1., |k| cols.col(k)[t])).sqrt();
                    }
                    add(Atom::Root(k, i, j), &row);
                }
            }
            for j in 0..d {
                for ratio in [false, true] {
                    if (ratio && i == j) || (!ratio && i > j) {
                        continue;
                    }
                    for ((v, a), b) in arg.iter_mut().zip(cols.col(i)).zip(cols.col(j)) {
                        *v = if ratio { a / b } else { a * b };
                    }
                    for cosine in [false, true] {
                        for (v, a) in row.iter_mut().zip(&arg) {
                            *v = if cosine { a.cos() } else { a.sin() };
                        }
                        add(Atom::Wave(i, Some(j), ratio, cosine), &row);
                    }
                }
            }
        }
        let gates = Mat::from_vec(names.len() - split, n, data);
        Some(Self { names, scales, poly, gates, quad, width, waves })
    }

    fn row(&self, id: usize) -> &[f64] {
        if id < self.poly.rows() { self.poly.row(id) } else { self.gates.row(id - self.poly.rows()) }
    }
}

#[derive(Clone, Copy)]
struct Term {
    gate: usize,
    carrier: usize,
    den: bool,
}

impl Term {
    fn scale(self, bank: &Bank) -> f64 {
        bank.scales[self.gate] * bank.scales[self.carrier]
    }
    fn expr(self, bank: &Bank) -> Expr {
        bank.names[self.gate].expr() * bank.names[self.carrier].expr()
    }
}

type ScoredTerm = (f64, f64, Term);

// A negative result skips sorting. Keep the original unstable sort for every
// possible match: ties affect both recovery order and threshold rounding.
fn may_have_pair(pairs: &[ScoredTerm], aligned: impl Fn(&ScoredTerm, &ScoredTerm) -> bool) -> bool {
    // Leave room for rounding: positions inside the window differ by at most
    // half a bin before rounding, so they are in the same or adjacent bins.
    let bins = (8 * pairs.len()).min((0.5 / PAIR_WINDOW) as usize);
    // Even counting all projected columns at DIM, the indices fit in u16.
    let mut links = vec![u16::MAX; bins + 3 + pairs.len()];
    let (heads, next) = links.split_at_mut(bins + 3);
    for (i, p) in pairs.iter().enumerate() {
        if !(0.0..=1.0).contains(&p.0) {
            return true;
        }
        let slot = (p.0 * bins as f64) as usize;
        for &head in &heads[slot..slot + 3] {
            let mut j = head;
            while j != u16::MAX {
                let other = &pairs[usize::from(j)];
                if (p.0 - other.0).abs() <= PAIR_WINDOW && (aligned(p, other) || aligned(other, p)) {
                    return true;
                }
                j = next[usize::from(j)];
            }
        }
        next[i] = std::mem::replace(&mut heads[slot + 1], u16::try_from(i).unwrap());
    }
    false
}

struct Chart<'a> {
    cols: &'a Columns,
    z: &'a [f64],
    size: f64,
    bank: &'a Bank,
    root: Option<f64>,
    weights: [Vec<f64>; 2],
}

impl Chart<'_> {
    fn design(&self, terms: &[Term]) -> (Mat, Vec<f64>) {
        let mut a = Mat::from_fn(self.z.len(), terms.len(), |i, j| {
            let t = terms[j];
            self.weights[t.den as usize][i] * self.bank.row(t.gate)[i] * self.bank.row(t.carrier)[i]
        });
        let scales = a.col_norms();
        for row in a.as_mut_slice().chunks_exact_mut(terms.len()) {
            for (v, s) in row.iter_mut().zip(&scales) {
                *v /= s;
            }
        }
        (a, scales)
    }

    fn recover(&self, base: &[Term], extra: &[Term]) -> Option<Expr> {
        let mut terms: Vec<_> = base.iter().chain(extra).copied().collect();
        let mut coefficients = Vec::new();
        for pass in 0..3 {
            let pivot = terms.pop()?;
            let (a, scales) = self.design(&terms);
            let (rhs, pivot_scale) = self.design(&[pivot]);
            let fit = lstsq(&a, rhs.as_slice(), Some(1e-11)).ok()?;
            if fit.rank != terms.len() {
                return None;
            }
            coefficients.clear();
            for ((t, c), s) in terms.iter().copied().zip(fit.x).zip(scales) {
                coefficients.push((t, c, s));
            }
            coefficients.push((pivot, -1., pivot_scale[0]));
            coefficients.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            let peak = coefficients[0].1.abs();
            let count = coefficients.iter().take_while(|c| c.1.abs() > peak * 1e-9).count().min(16);
            if count < 2 {
                return None;
            }
            if pass > 0 && count == coefficients.len() {
                break;
            }
            if pass == 2 {
                return None;
            }
            terms.clear();
            terms.extend(coefficients[..count].iter().rev().map(|t| t.0));
        }
        let ordinary = self.render(&coefficients);
        if ordinary.as_ref().is_some_and(|(_, e)| *e < 1e-13) {
            return ordinary.map(|(expr, _)| expr);
        }
        let angular = self.balance(&mut coefficients).and_then(|_| self.render(&coefficients));
        ordinary.into_iter().chain(angular).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(expr, _)| expr)
    }

    fn balance(&self, coeffs: &mut [(Term, f64, f64)]) -> Option<()> {
        let mut a = Mat::zeros(self.z.len(), coeffs.len() - 1);
        let mut rhs = vec![0.; self.z.len()];
        for (i, b) in rhs.iter_mut().enumerate() {
            let mut pair = [0.; 2];
            for (j, &(t, c, s)) in coeffs.iter().enumerate() {
                let part = usize::from(t.den);
                let x = self.bank.row(t.gate)[i] * self.bank.row(t.carrier)[i] / s;
                pair[part] += c * x;
                let v = self.weights[part][i] * x;
                if j == 0 {
                    *b = v;
                } else {
                    a[(i, j - 1)] = v;
                }
            }
            let length = pair[0].hypot(pair[1]) * self.weights[0][i].hypot(self.weights[1][i]);
            if !length.is_normal() {
                return None;
            }
            *b /= length;
            for z in a.row_mut(i) {
                *z /= length;
            }
        }
        if !a.is_finite() || !all_finite(&rhs) {
            return None;
        }
        let fit = lstsq(&a, &rhs, Some(1e-12)).ok()?;
        if fit.rank != a.cols() || !all_finite(&fit.x) {
            return None;
        }
        coeffs[0].1 = -1.;
        for (term, c) in coeffs[1..].iter_mut().zip(fit.x) {
            term.1 = c;
        }
        Some(())
    }

    fn render(&self, coefficients: &[(Term, f64, f64)]) -> Option<(Expr, f64)> {
        let bank = self.bank;
        let scale = if self.root.is_some() { self.size * self.size } else { self.size };
        let physical = |&(t, c, s): &(Term, f64, f64)| {
            let value = c / (s * t.scale(bank));
            if t.den { value } else { value * scale }
        };
        let pivot = physical(coefficients.iter().find(|t| t.0.den)?);
        if coefficients.iter().all(|t| t.0.den) {
            return None;
        }
        for snap in [true, false] {
            let part = |den| {
                Expr::sum(coefficients.iter().filter(|v| v.0.den == den).map(|entry| {
                    let a = physical(entry) / pivot;
                    let gain = if snap
                        && let Some(q) = limit_denominator(a, 1024)
                        && (q.to_f64() - a).abs() <= 1e-10 * a.abs()
                    {
                        Expr::num(Num::Rat(q))
                    } else {
                        Expr::float(a)
                    };
                    gain * entry.0.expr(bank)
                }))
            };
            let ratio = part(false) / part(true);
            let expr = match self.root {
                None => ratio,
                Some(sign) if sign > 0. => ratio.sqrt(),
                Some(_) => -ratio.sqrt(),
            };
            if let Some(pred) = predict(&expr, self.cols)
                && pred.iter().zip(self.z).all(|(p, y)| (p - y).abs() <= 1e-8 * y.abs() + 2e-11 * self.size)
            {
                let error = pred.iter().zip(self.z).map(|(p, y)| (p - y).abs() / (y.abs() + self.size)).fold(0., f64::max);
                return Some((expr, error));
            }
        }
        None
    }

    fn signatures<const K: usize>(&self, nulls: &Mat, data: &Mat, carriers: usize) -> Mat {
        // All carriers use the same weighted null columns. Keep the two
        // multiplications in their original order and write one contiguous block per carrier.
        let mut tests = Mat::zeros(nulls.cols(), 2 * carriers * K);
        for (i, row) in tests.as_mut_slice().chunks_exact_mut(2 * carriers * K).enumerate() {
            let mut weighted = [[0.; K]; 2];
            for k in 0..K {
                let q = nulls[(k, i)];
                weighted[0][k] = q * self.weights[0][i];
                weighted[1][k] = q * self.weights[1][i];
            }
            for (dst, poly) in row.chunks_exact_mut(2 * K).zip(self.bank.poly.row_iter()) {
                let x = poly[i];
                for k in 0..K {
                    dst[k] = weighted[0][k] * x;
                    dst[K + k] = weighted[1][k] * x;
                }
            }
        }
        data.matmul(&tests)
    }

    fn search<const K: usize>(&self, with_waves: bool) -> Option<Expr> {
        let b = self.bank;
        let d = self.cols.dimension();
        let n = self.z.len();
        let mut base = Vec::new();
        let all_pairs = !with_waves || 2 * b.width + 2 * d + K <= n;
        for gate in 0..b.width {
            if all_pairs || gate <= d || (0..d).any(|i| b.quad[i][i] == gate) {
                base.push(Term { gate, carrier: 0, den: false });
            }
            base.push(Term { gate, carrier: 0, den: true });
        }
        if with_waves {
            base.extend((b.waves..b.poly.rows()).map(|gate| Term { gate, carrier: 0, den: false }));
        }
        let powers = with_waves && base.len() + 2 * d + K <= n;
        if powers {
            base.extend((b.width..b.waves).filter(|&gate| matches!(b.names[gate], Atom::Power(..))).map(|gate| Term { gate, carrier: 0, den: false }));
        }
        let width = base.len();
        if width + K > n {
            return None;
        }
        let (a, _) = self.design(&base);
        if !a.is_finite() {
            return None;
        }
        let qr = QrFactor::new(&a);
        for j in 1..width {
            if qr.r_col(j)[j].abs() < 1e-9 {
                return self.recover(&base[..j], &base[j..=j]);
            }
        }
        let nulls = columns_of(&qr, width..width + K);
        let poly = self.signatures::<K>(&nulls, &b.poly, b.width);
        let gates = self.signatures::<K>(&nulls, &b.gates, d + 1);
        let signature = |t: Term| {
            let row = if t.gate < b.poly.rows() { poly.row(t.gate) } else { gates.row(t.gate - b.poly.rows()) };
            let j = (2 * t.carrier + t.den as usize) * K;
            row[j..].first_chunk::<K>().unwrap()
        };
        let mut singles = Vec::new();
        let mut pairs = Vec::with_capacity((poly.as_slice().len() + gates.as_slice().len()) / K);
        let mut add = |t| {
            let s = signature(t);
            let length = dot(s, s).sqrt();
            if length < 1e-10 {
                singles.push(t);
            } else {
                pairs.push((s[0].abs() / length, length, t));
            }
        };
        for den in [false, true] {
            for gate in d + 1..b.poly.rows() {
                if gate < b.width {
                    let Atom::Product(i, j) = b.names[gate] else { unreachable!() };
                    if !den && !all_pairs && i != j {
                        add(Term { gate, carrier: 0, den });
                    }
                    for (k, row) in b.quad[..=i].iter().enumerate() {
                        if powers && !den && k == j {
                            continue;
                        }
                        add(Term { gate, carrier: k + 1, den });
                        for &carrier in &row[k..=i] {
                            add(Term { gate, carrier, den });
                        }
                    }
                } else if gate < b.waves {
                    let first = if matches!(b.names[gate], Atom::Power(..)) { d + 1 } else { 0 };
                    for carrier in first..b.width {
                        add(Term { gate, carrier, den });
                    }
                } else {
                    for carrier in usize::from(!den && with_waves)..=d {
                        add(Term { gate, carrier, den });
                    }
                }
            }
            for gate in b.poly.rows()..b.names.len() {
                for carrier in 0..=d {
                    add(Term { gate, carrier, den });
                }
            }
        }
        for &t in singles.iter().take(4) {
            if let Some(expr) = self.recover(&base, &[t]) {
                return Some(expr);
            }
        }
        let aligned = |&(_, size, t): &ScoredTerm, &(_, s, u): &ScoredTerm| dot(signature(t), signature(u)).abs() >= (1. - 2e-12) * size * s;
        let mut attempts = 0;
        if may_have_pair(&pairs, aligned) {
            pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for (i, p) in pairs.iter().enumerate() {
                for other in &pairs[i + 1..] {
                    if other.0 - p.0 > PAIR_WINDOW {
                        break;
                    }
                    if aligned(p, other) {
                        if let Some(expr) = self.recover(&base, &[p.2, other.2]) {
                            return Some(expr);
                        }
                        attempts += 1;
                        if attempts >= 4 {
                            return None;
                        }
                    }
                }
            }
        }
        // Keep each residual norm with its vector for all later projections.
        let mut work = [([0.; K], 0.); 6];
        let mut group = |terms: &[Term]| {
            for (k, &t) in terms.iter().enumerate() {
                let mut v = *signature(t);
                let size = dot(&v, &v);
                for (q, norm) in &work[..k] {
                    axpy(-dot(&v, q) / norm, q, &mut v);
                }
                let residual = if k == 0 { size } else { dot(&v, &v) };
                if residual <= 1e-16 * size {
                    if k < 2 || attempts >= 4 {
                        return None;
                    }
                    attempts += 1;
                    return self.recover(&base, &terms[..=k]);
                }
                work[k] = (v, residual);
            }
            None
        };
        let den = |gate, carrier| Term { gate, carrier, den: true };
        for i in 0..d {
            for j in i + 1..d {
                let carriers = [0, i + 1, j + 1, b.quad[i][i], b.quad[i][j], b.quad[j][j]];
                for gate in 1..b.waves {
                    let skip = if gate <= d { 3 } else { usize::from(gate < b.width) };
                    let terms = carriers.map(|c| den(gate, c));
                    if let Some(expr) = group(&terms[skip..]) {
                        return Some(expr);
                    }
                }
                for a in 1..=d {
                    for h in a + 1..=d {
                        let [u, v, w] = [b.quad[i][i], b.quad[i][j], b.quad[j][j]];
                        let terms = [den(a, u), den(a, v), den(a, w), den(h, w), den(h, u), den(h, v)];
                        let count = if a == i + 1 && h == j + 1 { 4 } else { 6 };
                        if K > count
                            && let Some(expr) = group(&terms[..count])
                        {
                            return Some(expr);
                        }
                    }
                }
            }
            for a in d + 1..b.width {
                for h in a + 1..b.width {
                    let u = i + 1;
                    let v = b.quad[i][i];
                    if let Some(expr) = group(&[den(a, u), den(a, v), den(h, u), den(h, v)]) {
                        return Some(expr);
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, z: &[f64]) -> Option<Expr> {
    if !(2..=DIM).contains(&x.cols()) || x.rows() != z.len() || z.len() < 80 || !x.is_finite() || !all_finite(z) {
        return None;
    }
    let size = median(&z.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !(1e-40..1e40).contains(&size) || max_abs(z) > 1e60 {
        return None;
    }
    let cols = Columns::new(x);
    let bank = Bank::new(&cols, z)?;
    let sign = z.iter().find(|t| t.abs() >= size)?.signum();
    for root in [None, Some(sign)] {
        if root.is_some() && z.iter().any(|t| t * sign < -2e-11 * size) {
            break;
        }
        let mut weights = [Vec::with_capacity(z.len()), Vec::with_capacity(z.len())];
        for t in z {
            let a = t / size;
            let b = if root.is_some() { a * a } else { a };
            let w = 1. / b.abs().max(1.);
            weights[0].push(w);
            weights[1].push(-w * b);
        }
        let chart = Chart { cols: &cols, z, size, bank: &bank, root, weights };
        if let Some(expr) = chart.search::<CHECKS>(true) {
            return Some(expr);
        }
        if 2 * bank.width + 2 * x.cols() + CHECKS > x.rows()
            && let Some(expr) = chart.search::<6>(false)
        {
            return Some(expr);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::agrees;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64, lo: f64, hi: f64) -> Mat {
        Mat::from_vec(112, 6, Generator::new(seed).uniform_vec(lo, hi, 672))
    }

    #[test]
    fn sparse_identities_extrapolate_in_signed_units() {
        let x = draw(843, 0.5, 4.7);
        let train = Columns::new(&x);
        let test = Columns::new(&draw(235, 0.17, 8.3));
        for law in [
            "1.28671*x3/(x4+(0.98263*x2+x1)/(x0*x4+1.32917*x0))",
            "x1/(x2+(0.73917*x4-x0)*sqrt(x3*(x2+x5)))",
            "sin(x3+0.39174)/(1.49127*log(x0+x5)+0.13791*exp(x2)+0.23847*x2)",
            "-sqrt((x4**2+1.26179*x3)/(x3*x0*(0.42715*x5+x2+1.18749)**2+x1+0.47291))",
            "1/sqrt(x1**4*x0**2+0.13129*x3*cos(x2/x4)+1.79319*x5+2)",
            "(0.14879*sin(x3)+x2**2)/(x5*x1*x0**3+0.29174*x4*exp(-x3)+x0)",
            "x0**3/(x0+(x2*x4+0.49177*x3*x5)*(x1+0.73183)**2)",
            "(x0**4+cos(x1))/(x2*x4+(x5+x1)*(x4+0.25917*x3+0.82731)**2)",
            "x0**4*x2**2*x4**3/(2.61391+0.12937*x5)",
        ] {
            let truth = parse(law).unwrap();
            let z = train.eval(&truth);
            let got = propose(&x, &z).unwrap_or_else(|| panic!("no law: {law}"));
            assert!(agrees(&got, &test, &test.eval(&truth), 1e-9, 1e-12), "{law}: {got}");
        }
    }

    #[test]
    fn clearing_a_nested_denominator_survives_subtraction_on_a_short_panel() {
        let x = Mat::from_vec(96, 8, Generator::new(319).uniform_vec(0.31, 6.1, 768));
        let truth = parse("x7/(x1+(x2+0.84237*x4)/(x5*x1+0.92391*x5))").unwrap();
        let z: Vec<_> = Columns::new(&x).eval(&truth).iter().map(|t| (31. + t) - 31.).collect();
        let got = propose(&x, &z).unwrap();
        let test = Columns::new(&Mat::from_vec(96, 8, Generator::new(506).uniform_vec(0.19, 9.3, 768)));
        assert!(agrees(&got, &test, &test.eval(&truth), 1e-9, 1e-12), "{got}");
    }

    #[test]
    fn squaring_cannot_hide_a_sign_error_or_a_bad_row() {
        let x = draw(712, 0.65, 5.);
        let mut z = Columns::new(&x).eval(&parse("1/sqrt(1+x1*x4+x2**3*x3)").unwrap());
        z[97] *= -1.;
        assert!(propose(&x, &z).is_none());
        z[97] *= -1.0003;
        assert!(propose(&x, &z).is_none());
    }
}
