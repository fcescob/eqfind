use std::f64::consts::PI;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{allclose, axpy, dot, lstsq, max_abs, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

fn coefficient(a: f64, snap: bool) -> Expr {
    if snap
        && let Some(q) = limit_denominator(a, 1024)
        && (q.to_f64() - a).abs() <= 1e-10 * a.abs()
    {
        return Expr::num(Num::Rat(q));
    }
    if snap { constant(a) } else { Expr::float(a) }
}

fn refit(x: &Mat, y: &[f64], terms: &[(Expr, bool)], first_wave: usize) -> Option<Expr> {
    let columns = Columns::new(x);
    let mut a = Mat::zeros(y.len(), terms.len());
    let mut scales = Vec::with_capacity(terms.len());
    for (j, (expr, den)) in terms.iter().enumerate() {
        let mut v = columns.eval(expr);
        if *den {
            for (p, t) in v.iter_mut().zip(y) {
                *p *= -t;
            }
        }
        let scale = norm(&v);
        if !(1e-120..1e120).contains(&scale) {
            return None;
        }
        scales.push(scale);
        for (i, p) in v.into_iter().enumerate() {
            a[(i, j)] = p / scale;
        }
    }
    let dense = lstsq(&a, y, Some(1e-12)).ok()?;
    if dense.rank != terms.len() {
        return None;
    }
    let peak = max_abs(&dense.x);
    let atol = 1e-12 * median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
    let mut previous = 0;
    for cutoff in [1e-8, 1e-12] {
        let keep: Vec<_> = (0..terms.len()).filter(|&j| dense.x[j].abs() > cutoff * peak).collect();
        if keep.len() == previous || keep.len() > 24 || *keep.last()? < first_wave {
            continue;
        }
        previous = keep.len();
        let sparse;
        let fit = if keep.len() == terms.len() {
            &dense
        } else {
            sparse = lstsq(&a.select_cols(&keep), y, Some(1e-8)).ok()?;
            &sparse
        };
        if fit.rank != keep.len() || *fit.sv.last()? < 1e-8 * fit.sv[0] {
            return None;
        }
        for snap in [true, false] {
            let part = |den: bool| {
                Expr::sum(keep.iter().zip(&fit.x).filter(|&(j, _)| terms[*j].1 == den).map(|(&j, c)| coefficient(c / scales[j], snap) * &terms[j].0))
            };
            let law = part(false) / (Expr::int(1) + part(true));
            if let Some(pred) = predict(&law, &columns)
                && allclose(&pred, y, 1e-10, atol)
                && fvu(&pred, y).is_some_and(|v| v <= 1e-22)
            {
                return Some(law);
            }
        }
    }
    None
}

fn center(v: &mut [f64]) {
    let m = mean(v);
    for x in v {
        *x -= m;
    }
}

fn extend(q: &[f64], v: &mut [f64]) -> bool {
    let size = dot(v, v);
    for z in q.chunks_exact(v.len()) {
        axpy(-dot(z, v), z, v);
    }
    let tail = dot(v, v);
    if !tail.is_finite() || tail <= 1e-24 * size {
        return false;
    }
    let inv = 1. / tail.sqrt();
    for a in v {
        *a *= inv;
    }
    true
}

fn balance(x: &Mat, bank: Vec<f64>, residual: &mut [f64]) -> Vec<f64> {
    let (n, d) = x.shape();
    let width = ((0..d)
        .map(|j| {
            let m = x.col_iter(j).sum::<f64>() / n as f64;
            x.col_iter(j).map(|v| (v - m).powi(2)).sum::<f64>()
        })
        .sum::<f64>()
        / (n * d) as f64)
        .sqrt();
    let p = d + d * (d + 1) / 2;
    if !(1e-4..0.55).contains(&width) || n <= p + 8 {
        return bank;
    }
    let mut q = Mat::zeros(p, n);
    for j in 0..d {
        let z = q.row_mut(j);
        for (v, u) in z.iter_mut().zip(x.col_iter(j)) {
            *v = u;
        }
        center(z);
        for v in z {
            *v = v.sin();
        }
    }
    let mut k = d;
    for j in 0..d {
        for l in 0..=j {
            for i in 0..n {
                q[(k, i)] = q[(j, i)] * q[(l, i)];
            }
            k += 1;
        }
    }
    for k in 0..p {
        let (prev, rest) = q.as_mut_slice().split_at_mut(k * n);
        let v = &mut rest[..n];
        center(v);
        if !extend(prev, v) {
            return bank;
        }
    }
    let mut b = Mat::from_vec(bank.len() / n, n, bank);
    let coeff = b.matmul(&q.t());
    for (j, v) in q.as_mut_slice().chunks_exact_mut(n).enumerate() {
        let scale = if j < d { width * width } else { width };
        axpy((scale - 1.) * dot(v, residual), v, residual);
        for a in v {
            *a *= scale - 1.;
        }
    }
    let correction = coeff.matmul(&q);
    axpy(1., correction.as_slice(), b.as_mut_slice());
    b.into_vec()
}

struct Gram {
    cc: f64,
    ss: f64,
    cs: f64,
}

impl Gram {
    fn new(c: &[f64], s: &[f64]) -> Self {
        Self { cc: dot(c, c), ss: dot(s, s), cs: dot(c, s) }
    }

    fn remove(&mut self, c: f64, s: f64) {
        self.cc -= c * c;
        self.ss -= s * s;
        self.cs -= c * s;
    }

    fn gain(&self, c: &[f64], s: &[f64], r: &[f64]) -> f64 {
        let (mut cc, mut ss) = (self.cc, self.ss);
        let (mut a, mut b) = (dot(c, r), dot(s, r));
        if cc < ss {
            std::mem::swap(&mut cc, &mut ss);
            std::mem::swap(&mut a, &mut b);
        }
        if cc < 1e-24 {
            return 0.;
        }
        let slope = self.cs / cc;
        let tail = ss - slope * self.cs;
        a * a / cc + if tail > 1e-13 * cc { (b - slope * a).powi(2) / tail } else { 0. }
    }
}

#[derive(Clone, Copy)]
struct Mode {
    plus: u8,
    minus: u8,
    order: u8,
}

impl Mode {
    fn angle(self) -> Expr {
        let sum = |mask| Expr::sum((0..8).filter(|j| mask & (1 << j) != 0).map(Expr::sym));
        Expr::int(self.order.into()) * (sum(self.plus) - sum(self.minus))
    }
}

fn closure(x: &Mat) -> (Vec<Mode>, Vec<f64>) {
    let (n, d) = x.shape();
    let count = (3usize.pow(d as u32) - 1) / 2;
    let orders = if d <= 5 { 2 } else { 1 };
    let mut modes = Vec::with_capacity(count * orders);
    let mut bank = vec![0.; count * orders * 2 * n];
    for j in 0..d {
        let bit = 1 << j;
        let k = modes.len();
        modes.push(Mode { plus: bit, minus: 0, order: 1 });
        let (old, rest) = bank.split_at_mut(2 * n * k);
        let (axis, out) = rest.split_at_mut(2 * n);
        let (c, s) = axis.split_at_mut(n);
        for i in 0..n {
            (s[i], c[i]) = x[(i, j)].sin_cos();
        }
        for (l, (src, dst)) in old.chunks_exact(2 * n).zip(out.chunks_exact_mut(4 * n)).enumerate() {
            let m = modes[l];
            modes.extend([Mode { plus: m.plus | bit, ..m }, Mode { minus: m.minus | bit, ..m }]);
            let (a, b) = src.split_at(n);
            let (plus, minus) = dst.split_at_mut(2 * n);
            for i in 0..n {
                let (ac, bs, bc, as_) = (a[i] * c[i], b[i] * s[i], b[i] * c[i], a[i] * s[i]);
                plus[i] = ac - bs;
                plus[i + n] = bc + as_;
                minus[i] = ac + bs;
                minus[i + n] = bc - as_;
            }
        }
    }
    let (base, harmonics) = bank.split_at_mut(2 * n * count);
    for (k, (src, dst)) in base.chunks_exact(2 * n).zip(harmonics.chunks_exact_mut(2 * n)).enumerate() {
        modes.push(Mode { order: 2, ..modes[k] });
        let (c, s) = src.split_at(n);
        for i in 0..n {
            dst[i] = c[i] * c[i] - s[i] * s[i];
            dst[n + i] = 2. * c[i] * s[i];
        }
    }
    (modes, bank)
}

fn pursue(x: &Mat, y: &[f64], residual: &mut [f64]) -> Option<Expr> {
    let n = y.len();
    let (mut modes, mut bank) = closure(x);
    for col in bank.chunks_exact_mut(n) {
        center(col);
    }
    let mut bank = balance(x, bank, residual);
    let energy = dot(residual, residual);
    let mut gram: Vec<_> = bank.chunks_exact(2 * n).map(|p| Gram::new(&p[..n], &p[n..])).collect();
    let mut chosen = Vec::new();
    let mut left = energy;
    for _ in 0..12.min(n / 6) {
        let mut best = 0;
        let mut score = 0.;
        for (k, (g, pair)) in gram.iter().zip(bank.chunks_exact(2 * n)).enumerate() {
            let (c, s) = pair.split_at(n);
            let g = g.gain(c, s, residual);
            if g > score {
                score = g;
                best = k;
            }
        }
        if score < 0.09 * left {
            break;
        }
        chosen.push(modes.swap_remove(best));
        gram.swap_remove(best);
        let len = 2 * n * modes.len();
        let (others, tail) = bank.split_at_mut(len);
        let (selected, basis) = tail.split_at_mut(2 * n);
        if best < modes.len() {
            selected.swap_with_slice(&mut others[2 * n * best..2 * n * (best + 1)]);
        }
        let (mut c, mut s) = selected.split_at_mut(n);
        for q in basis.chunks_exact(n) {
            axpy(-dot(q, c), q, c);
            axpy(-dot(q, s), q, s);
        }
        let (cc, ss) = (dot(c, c), dot(s, s));
        if cc < ss {
            std::mem::swap(&mut c, &mut s);
        }
        let pivot = cc.max(ss);
        if pivot < 1e-24 {
            return None;
        }
        axpy(-dot(c, s) / pivot, c, s);
        for q in [c, s] {
            let size = dot(q, q).sqrt();
            if size < 1e-12 {
                continue;
            }
            for a in q.iter_mut() {
                *a /= size;
            }
            axpy(-dot(q, residual), q, residual);
        }
        left = dot(residual, residual);
        if left <= 1e-18 * energy {
            let mut terms = vec![(Expr::int(1), false)];
            for m in chosen {
                let angle = m.angle();
                terms.extend([(angle.cos(), false), (angle.sin(), false)]);
            }
            return refit(x, y, &terms, 1);
        }
        if chosen.len() >= 4 && left > 0.5 * energy {
            break;
        }
        for (g, pair) in gram.iter_mut().zip(others.chunks_exact(2 * n)) {
            let (a, b) = pair.split_at(n);
            for q in selected.chunks_exact(n) {
                g.remove(dot(q, a), dot(q, b));
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Feature {
    mask: usize,
    square: bool,
    den: bool,
    wave: Option<usize>,
}

impl Feature {
    fn fill(self, x: &Mat, waves: &Mat, y: &[f64], v: &mut [f64]) {
        v.fill(1.);
        for axis in (0..x.cols()).filter(|i| self.mask & (1 << i) != 0) {
            for (a, z) in v.iter_mut().zip(x.col_iter(axis)) {
                *a *= if self.square { z * z } else { z };
            }
        }
        if let Some(w) = self.wave {
            for (a, b) in v.iter_mut().zip(waves.row(w)) {
                *a *= b;
            }
        }
        if self.den {
            for (a, b) in v.iter_mut().zip(y) {
                *a *= -b;
            }
        }
    }

    fn name(self, d: usize, phase: &Expr) -> (Expr, bool) {
        let mut e = Expr::product((0..d).filter(|i| self.mask & (1 << i) != 0).map(Expr::sym));
        if self.square {
            e = e.powi(2);
        }
        if let Some(w) = self.wave {
            let angle = if w < 2 { phase.clone() } else { Expr::int(2) * phase };
            e = e * if w % 2 == 0 { angle.cos() } else { angle.sin() };
        }
        (e, self.den)
    }
}

fn envelopes(x: &Mat, y: &[f64], residual: &[f64], energy: f64) -> Option<Expr> {
    let d = x.cols();
    let mut waves = Mat::zeros(4, y.len());
    let mut terms = Vec::new();
    let mut scratch = Vec::new();
    for j in 0..d {
        for rate in [1., PI] {
            for i in 0..y.len() {
                let (s, c) = (rate * x[(i, j)]).sin_cos();
                waves[(0, i)] = c;
                waves[(1, i)] = s;
                waves[(2, i)] = c * c - s * s;
                waves[(3, i)] = 2. * c * s;
            }
            if [0, 2].into_iter().all(|k| {
                let (c, s) = (waves.row(k), waves.row(k + 1));
                let mut g = Gram::new(c, s);
                let n = (y.len() as f64).sqrt();
                g.remove(n * mean(c), n * mean(s));
                g.gain(c, s, residual) < 0.12 * energy
            }) {
                continue;
            }
            terms.clear();
            let one = Feature { mask: 0, square: false, den: false, wave: None };
            for mask in 0usize..1 << d {
                if mask & (1 << j) != 0 {
                    continue;
                }
                terms.push(Feature { mask, ..one });
                if mask.is_power_of_two() {
                    terms.push(Feature { mask, square: true, ..one });
                }
            }
            let base = terms.len();
            for k in 0..base {
                let term = terms[k];
                if term.mask.is_power_of_two() {
                    terms.push(Feature { den: true, ..term });
                }
            }
            let first_wave = terms.len();
            for wave in 0..4 {
                for k in 0..base {
                    if terms[k].mask.count_ones() <= 1 {
                        terms.push(Feature { wave: Some(wave), ..terms[k] });
                    }
                }
                terms.push(Feature { den: true, wave: Some(wave), ..one });
            }
            let n = terms.len() + 10;
            if n > y.len() {
                continue;
            }
            scratch.resize(n * terms.len(), 0.);
            let mut r = y[..n].to_vec();
            for (k, t) in terms.iter().enumerate() {
                let (prev, dst) = scratch.split_at_mut(k * n);
                let v = &mut dst[..n];
                t.fill(x, &waves, y, v);
                if !extend(prev, v) {
                    break;
                }
                axpy(-dot(v, &r), v, &mut r);
                let left = dot(&r, &r);
                if k < first_wave && left < 1e-25 * energy {
                    break;
                }
                if k >= first_wave && left < 1e-18 * energy {
                    let phase = if rate == 1. { Expr::sym(j) } else { Expr::pi() * Expr::sym(j) };
                    let names: Vec<_> = terms[..=k].iter().map(|t| t.name(d, &phase)).collect();
                    if let Some(law) = refit(x, y, &names, first_wave) {
                        return Some(law);
                    }
                    break;
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=7).contains(&x.cols()) || y.len() < 28 {
        return None;
    }
    let m = mean(y);
    let mut residual: Vec<_> = y.iter().map(|t| t - m).collect();
    let energy = dot(&residual, &residual);
    if !(1e-160..1e160).contains(&energy) || max_abs(&residual).powi(2) > 0.6 * energy {
        return None;
    }
    let proposal = pursue(x, y, &mut residual);
    if proposal.is_some() || x.cols() > 5 {
        return proposal;
    }
    for (r, t) in residual.iter_mut().zip(y) {
        *r = t - m;
    }
    envelopes(x, y, &residual, energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::agrees;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(law: &str, d: usize, seed: u64, radius: f64) {
        let truth = parse(law).unwrap();
        let mut rng = Generator::new(seed);
        let mut draw = |width: f64| {
            let axes: Vec<_> = (0..d)
                .map(|j| {
                    let shift = j as f64 * 0.47 - 1.21;
                    let span = width * (1. - 0.33 * (j % 2) as f64);
                    rng.uniform_vec(shift - span, shift + span, 128)
                })
                .collect();
            Mat::from_fn(128, d, |i, j| axes[j][i])
        };
        let x = draw(radius);
        let y = Columns::new(&x).eval(&truth);
        let found = propose(&x, &y).unwrap_or_else(|| panic!("no law for {law}"));
        let test = Columns::new(&draw(6.));
        assert!(agrees(&found, &test, &test.eval(&truth), 1e-10, 1e-12), "{law}: {found}");
    }

    #[test]
    fn signed_and_rotated_subsets_with_unused_axis() {
        transfer("0.41-0.7*cos(x4+0.32)+1.62*sin(x1-x4+x0-0.63)-0.58*cos(x1-x4+x0+x5+0.7)+1.19*sin(x1-x4+x0+x5-x2)", 6, 404, 1.5);
        transfer("-0.87*sin(x2+x1-x0+x3-0.41)+0.29*cos(2*(x1-x2+x0)+0.64)+1.34*sin(x2-x3+x0)+0.015", 4, 514, 2.2);
    }

    #[test]
    fn superposed_frequencies_with_overlapping_support() {
        transfer(
            concat!(
                "0.66*sin(x0-x1+x4-x5)+1.2*cos(x4-x2+x1-0.8)-0.58*sin(x3-x1+0.12)",
                "+0.29*cos(x0+x1-x2-x3+x4+x5)+1.54*sin(x2+x0-0.31)-0.76*cos(x4+x5)",
                "-0.55*sin(x3-x4+x0+x1+x2)+1.12*cos(x1-x5)-0.83*sin(x2+x3-x0+x5)"
            ),
            6,
            571,
            3.8,
        );
    }

    #[test]
    fn independent_nonuniform_inputs_and_permuted_axes() {
        let truth = parse("0.29+0.8*sin(x1+x3-x0+x5-x2+0.66)-1.21*cos(x0+x1-x2+x3-x4-x5+x6)+0.4*sin(x4+x0+x6-x1)-0.07*cos(x6-x1)").unwrap();
        let mut rng = Generator::new(379);
        let mut draw = |radius| {
            let a = rng.uniform_vec(-1., 1., 7 * 128);
            Mat::from_fn(128, 7, |i, j| {
                let t = a[7 * i + j];
                radius * t * (0.5 + 0.5 * t.abs()) + 0.37 * (j as f64)
            })
        };
        let x = draw(2.4);
        let v = draw(7.5);
        let y = Columns::new(&x).eval(&truth);
        let z = Columns::new(&v).eval(&truth);
        for perm in [[0, 1, 2, 3, 4, 5, 6], [1, 6, 3, 4, 5, 0, 2]] {
            let law = propose(&x.select_cols(&perm), &y).unwrap();
            assert!(agrees(&law, &Columns::new(&v.select_cols(&perm)), &z, 1e-10, 1e-12), "{law}");
        }
    }

    #[test]
    fn shifted_short_arc_and_unknown_length_ratios() {
        transfer("0.17+1.31*cos(x1+0.29)-0.71*sin(x1-x3+0.91)+0.95*cos(x1-x3+x0-x2-0.81)", 4, 8, 0.22);
        transfer("0.92*sin(x4+0.12)-1.44*cos(x4+x2-0.8)+0.41*sin(x5-x1+x4+x2)+1.2*cos(x4+x2-x1+x0+x5-x3+0.77)", 6, 214, 0.13);
    }

    #[test]
    fn rational_laurent_modes_and_nonconstant_amplitudes() {
        transfer("(0.52*x3-0.73*x0*cos(x2)+1.1*x1**2*sin(2*x2-0.2))/(1.0+0.21*sin(2*x2)+0.1*cos(x2))", 4, 114, 2.1);
        transfer("0.17*x2*x1*x0-1.11*sin(pi*x3)+0.31*x0*cos(2*pi*x3-0.29)", 4, 221, 1.4);
    }

    #[test]
    fn rejects_an_unresolved_pair_of_angles() {
        let mut rng = Generator::new(514);
        let base = rng.uniform_vec(-1.5, 1.5, 128);
        let diff = rng.uniform_vec(-1e-9, 1e-9, 128);
        let x = Mat::from_fn(128, 2, |i, j| base[i] + j as f64 * diff[i]);
        let truth = parse("cos(x0)+0.37*cos(x1)").unwrap();
        assert!(propose(&x, &Columns::new(&x).eval(&truth)).is_none());
    }
}
