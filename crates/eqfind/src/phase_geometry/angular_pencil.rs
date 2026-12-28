use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, max_abs, norm};
use eqfind_core::{Columns, Expr, Mat, Num};
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Copy)]
enum Atom {
    One,
    Power(usize, i32),
    Product(usize, usize),
    Ratio(usize, usize),
    Sum(usize, usize, i64),
}

impl Atom {
    fn divisible_by(self, axis: usize) -> bool {
        match self {
            Self::One | Self::Sum(..) => false,
            Self::Power(i, _) | Self::Ratio(i, _) => i == axis,
            Self::Product(i, j) => i == axis || j == axis,
        }
    }

    fn value(self, row: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Power(i, p) => row[i].powi(p),
            Self::Product(i, j) => row[i] * row[j],
            Self::Ratio(i, j) => row[i] / row[j],
            Self::Sum(i, j, s) => row[i] + s as f64 * row[j],
        }
    }

    fn expr(self) -> Expr {
        match self {
            Self::One => Expr::one(),
            Self::Power(i, p) => Expr::sym(i).powi(p.into()),
            Self::Product(i, j) => Expr::sym(i) * Expr::sym(j),
            Self::Ratio(i, j) => Expr::sym(i) / Expr::sym(j),
            Self::Sum(i, j, s) => Expr::sym(i) + s * &Expr::sym(j),
        }
    }
}

#[derive(Clone, Copy)]
enum Chart {
    Input { arg: Atom, cosine: bool },
    Output { numerator: Atom, tangent: bool },
}

impl Chart {
    fn sample(self, row: &[f64], y: f64, rate: f64) -> (f64, f64) {
        match self {
            Self::Input { arg, cosine } => {
                let t = arg.value(row);
                let (s, c) = (rate * t).sin_cos();
                if cosine { (c, -t * s) } else { (s, t * c) }
            }
            Self::Output { numerator, tangent } => {
                let m = numerator.value(row);
                let t = rate * y;
                if t == 0. {
                    return (m, 0.);
                }
                let (s, c) = t.sin_cos();
                if tangent { (m * t * c / s, m * y * (s * c - t) / (s * s)) } else { (m * t / s, m * y * (s - t * c) / (s * s)) }
            }
        }
    }
}

fn number(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 128)
        && (q.to_f64() - x).abs() <= 16. * f64::EPSILON * x.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(x)
    }
}

fn unit(v: &mut [f64]) -> f64 {
    let size = norm(v);
    if size > 0. {
        let scale = size.recip();
        v.iter_mut().for_each(|t| *t *= scale);
    }
    size
}

fn remove(v: &mut [f64], q: &[f64]) -> f64 {
    let c = dot(v, q);
    axpy(-c, q, v);
    c
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    atoms: Vec<Atom>,
    mono: Mat,
}

impl Panel<'_> {
    fn fit(&self, chart: Chart, mut rate: f64, inverse: Option<&[f64]>, i: usize, j: usize) -> Option<Expr> {
        let z = inverse.unwrap_or(self.y);
        let n = self.y.len();
        let p = self.atoms[i];
        let q = self.atoms[j % self.atoms.len()];
        let plain = j >= self.atoms.len();
        let mut u: Vec<_> = self.x.row_iter().zip(z).map(|(row, t)| p.value(row) * t).collect();
        let mut v: Vec<_> = self.x.row_iter().zip(z).map(|(row, &t)| q.value(row) * if plain && (inverse.is_none() || t != 0.) { 1. } else { t }).collect();
        let a = unit(&mut u);
        let b = remove(&mut v, &u);
        let c = unit(&mut v);
        if !(a > 0. && c > 1e-12 * b.abs()) {
            return None;
        }
        let mut f = vec![0.; n];
        let mut df = vec![0.; n];
        let mut best = 1e-20;
        let mut solution = None;
        for _ in 0..12 {
            if !(rate > 0. && rate.is_finite()) {
                break;
            }
            for k in 0..n {
                if inverse.is_none() || z[k] != 0. {
                    (f[k], df[k]) = chart.sample(self.x.row(k), self.y[k], rate);
                }
            }
            let energy = dot(&f, &f);
            let h = remove(&mut f, &u);
            let beta = remove(&mut f, &v) / c;
            let alpha = (h - b * beta) / a;
            let loss = dot(&f, &f) / energy;
            if loss < best {
                best = loss;
                solution = Some((rate, alpha, beta));
            }
            remove(&mut df, &u);
            remove(&mut df, &v);
            let next = rate - dot(&df, &f) / dot(&df, &df);
            if rate == next {
                break;
            }
            rate = next;
        }
        let (rate, alpha, beta) = solution?;
        let beta = if beta.abs() * b.hypot(c) < 16. * f64::EPSILON * (a * alpha).abs() { 0. } else { beta };
        let expr = match chart {
            Chart::Output { numerator, tangent } => {
                if rate * max_abs(self.y) > FRAC_PI_2 + 1e-12 {
                    return None;
                }
                let den = number(alpha / rate) * p.expr() + number(beta / rate) * q.expr();
                let arg = numerator.expr() / den;
                let angle = if tangent { arg.atan() } else { arg.asin() };
                angle / number(rate)
            }
            Chart::Input { arg, cosine } => {
                let angle = number(rate) * arg.expr();
                let wave = if cosine { angle.cos() } else { angle.sin() };
                let left = number(alpha) * p.expr();
                let right = number(beta) * q.expr();
                let (num, den) = if plain { (wave - right, left) } else { (wave, left + right) };
                if inverse.is_some() { den / num } else { num / den }
            }
        };
        let pred = predict(&expr, &Columns::new(self.x))?;
        let floor = 1e-10 * max_abs(self.y);
        (fvu(&pred, self.y)? < 1e-21
            && pred.iter().zip(self.y).all(|(p, t)| (*t == 0. || p.signum() == t.signum()) && (p - t).abs() <= 1e-10 * (floor + t.abs())))
        .then_some(expr)
    }

    fn weighted(&self, z: &[f64]) -> Mat {
        let mut w = Mat::from_fn(self.mono.rows(), self.mono.cols(), |j, i| self.mono[(j, i)] * z[i]);
        for j in 0..w.rows() {
            unit(w.row_mut(j));
        }
        w
    }

    fn output(&self, w: &Mat) -> Option<Expr> {
        let limit = max_abs(self.y);
        let scale: Vec<_> = self.y[..w.cols()].iter().map(|t| (t / limit).powi(2)).collect();
        let wt = w.t();
        let gram = w.matmul(&wt);
        let linear = self.mono.matmul(&wt);
        let curve = Mat::from_fn(w.rows(), w.cols(), |j, i| self.mono[(j, i)] * scale[i]);
        let quadratic = curve.matmul(&wt);
        let mut best = 0.04_f64.powi(2);
        let mut choice = None;
        for i in 0..w.rows() {
            let l = linear.row(i);
            let r = quadratic.row(i);
            let cross = dot(self.mono.row(i), curve.row(i));
            let energy = dot(curve.row(i), curve.row(i));
            for j in 0..w.rows() {
                if l[j].abs() < 0.35 {
                    continue;
                }
                for (k, &g) in gram.row(j).iter().enumerate() {
                    let det = 1. - g * g;
                    if det < 1e-12 {
                        continue;
                    }
                    let a = l[k] - g * l[j];
                    let b = r[k] - g * r[j];
                    let xx = 1. - l[j] * l[j] - a * a / det;
                    let xy = cross - l[j] * r[j] - a * b / det;
                    let yy = energy - r[j] * r[j] - b * b / det;
                    if xx < 1e-14 || yy <= 0. || xy * xy < 0.94 * xx * yy {
                        continue;
                    }
                    let q = -xy / yy;
                    let loss = (xx + q * xy).abs();
                    if loss < best && (-1.4..0.8).contains(&q) {
                        if (0..self.x.cols()).any(|axis| [i, j, k].iter().all(|&h| self.atoms[h].divisible_by(axis))) {
                            continue;
                        }
                        best = loss;
                        choice = Some((i, j, k, q));
                    }
                }
            }
        }
        let (i, j, k, q) = choice?;
        let chart = Chart::Output { numerator: self.atoms[i], tangent: q < 0. };
        let angle = if q < 0. { -3. * q } else { 6. * q };
        self.fit(chart, angle.sqrt().min(FRAC_PI_2) / limit, None, j, k)
    }

    fn trace(&self, w: &Mat) -> Option<(usize, Vec<f64>)> {
        let mut best = 0.29;
        let mut choice = None;
        let n = w.cols() as f64;
        for (i, u) in w.row_iter().enumerate() {
            for (j, v) in w.row_iter().chain(self.mono.row_iter()).enumerate() {
                let corr = if i == j { 0. } else { dot(u, v) };
                if i != j && !(0.2..1. - 1e-12).contains(&corr.abs()) {
                    continue;
                }
                let balanced = j > i && j < w.rows() && corr.abs() < 0.9;
                'direction: for &slope in &[corr, -corr.signum()][..1 + usize::from(balanced)] {
                    let size = 1. + slope * (slope - 2. * corr);
                    let cap = (1.5 + best) * size * size / n;
                    let (mut moment, mut sum) = (0., 0.);
                    for (&a, &b) in u.iter().zip(v) {
                        let r = a - slope * b;
                        moment += r.powi(4);
                        if moment > cap {
                            continue 'direction;
                        }
                        sum += r;
                    }
                    let cost = (n * moment / size.powi(2) - 1.5).abs() + sum * sum / (n * size);
                    if cost < best {
                        best = cost;
                        choice = Some((i, slope, v));
                    }
                }
            }
        }
        let (i, corr, v) = choice?;
        let mut r = w.row(i).to_vec();
        axpy(-corr, v, &mut r);
        Some((i, r))
    }

    fn input(&self, inverse: Option<&[f64]>, w: &Mat) -> Option<Expr> {
        let (i, trace) = self.trace(w)?;
        let (chart, rate) = self.phase(&trace)?;
        self.complete(inverse, w, i, chart, rate)
    }

    fn complete(&self, inverse: Option<&[f64]>, w: &Mat, i: usize, chart: Chart, mut rate: f64) -> Option<Expr> {
        let u = w.row(i);
        let mut f = vec![0.; u.len()];
        let mut df = vec![0.; u.len()];
        let mut second = None;
        for _ in 0..4 {
            for k in 0..u.len() {
                (f[k], df[k]) = chart.sample(self.x.row(k), self.y[k], rate);
            }
            remove(&mut f, u);
            remove(&mut df, u);
            let size = unit(&mut df);
            let slope = remove(&mut f, &df);
            let mut best = -1.;
            let mut correction = 0.;
            for (j, v) in w.row_iter().chain(self.mono.row_iter()).enumerate() {
                let dv = dot(v, &df);
                let det = 1. - dot(u, v).powi(2) - dv * dv;
                if det > 1e-12 {
                    let weight = dot(&f, v);
                    let gain = weight * weight / det;
                    if gain > best {
                        best = gain;
                        second = Some(j);
                        correction = weight * dv / det;
                    }
                }
            }
            rate += (correction - slope) / size;
        }
        self.fit(chart, rate, inverse, i, second?)
    }

    fn flank(&self, w: &Mat) -> Option<Expr> {
        let peak = max_abs(self.y);
        if self.y.iter().filter(|v| v.abs() < peak * 1e-3).count() * 2 < self.y.len() {
            return None;
        }
        let mut rows = Vec::new();
        let mut best = (0., 0, 0, 0., false);
        for (i, &atom) in self.atoms.iter().enumerate() {
            let Atom::Power(j, 3..=8) = atom else { continue };
            let radius = self.x.col_iter(j).map(f64::abs).fold(0., f64::max);
            rows.clear();
            for (p, r) in self.x.row_iter().enumerate() {
                if r[j].abs() > 0.5 * radius {
                    rows.push((p, self.y[p] * atom.value(r)));
                }
            }
            if rows.len() < 48 {
                continue;
            }
            let n = rows.len() as f64;
            let energy = rows.iter().map(|p| p.1 * p.1).sum::<f64>();
            let moment = rows.iter().map(|p| p.1.powi(4)).sum::<f64>() * n / energy.powi(2);
            if !(1.18..1.94).contains(&moment) {
                continue;
            }
            for k in 0..self.x.cols() {
                let max = self.x.col_iter(k).map(f64::abs).fold(0., f64::max);
                let samples = rows.iter().map(|&(p, v)| (self.x[(p, k)], v));
                let Some(line) = super::spectrum::strongest_real::<129>(FRAC_PI_2 / max, 1, samples) else { continue };
                let power = line.strength.powi(2) * n / energy;
                if power > 0.25 && power > best.0 {
                    best = (power, i, k, line.rate.abs(), line.phase.cos().abs() > 0.7);
                }
            }
        }
        let (score, i, k, rate, cosine) = best;
        if score <= 0. {
            return None;
        }
        self.complete(None, w, i, Chart::Input { arg: Atom::Power(k, 1), cosine }, rate)
    }

    fn phase(&self, trace: &[f64]) -> Option<(Chart, f64)> {
        let d = self.x.cols();
        let ratios = (0..d).flat_map(|i| (0..d).filter(move |&j| i != j).map(move |j| Atom::Ratio(i, j)));
        let sums = (0..d).flat_map(|i| (0..i).flat_map(move |j| [Atom::Sum(i, j, 1), Atom::Sum(i, j, -1)]));
        let phases = self.atoms.iter().copied().filter(|a| matches!(a, Atom::Power(_, 1 | 2) | Atom::Product(..)));
        const N: usize = 40;
        let mut best = 0.78_f64.powi(2) * dot(&trace[..N], &trace[..N]);
        let mut choice = None;
        for arg in phases.chain(ratios).chain(sums) {
            let t: [f64; N] = std::array::from_fn(|i| arg.value(self.x.row(i)));
            let span = max_abs(&t);
            if !(span > 0. && span.is_finite()) {
                continue;
            }
            let step = FRAC_PI_2 / span;
            let rotations = t.map(|a| (a * step).sin_cos());
            let mut wave = rotations;
            for k in 1..=640 {
                let (mut fs, mut fc, mut ss) = (0., 0., 0.);
                for i in 0..N {
                    let (s, c) = wave[i];
                    fs += trace[i] * s;
                    fc += trace[i] * c;
                    ss += s * s;
                    let (a, b) = rotations[i];
                    wave[i] = (s * b + c * a, c * b - s * a);
                }
                for (cosine, energy, cross) in [(false, ss, fs), (true, N as f64 - ss, fc)] {
                    if energy > 1e-8 && cross * cross > best * energy {
                        best = cross * cross / energy;
                        choice = Some((Chart::Input { arg, cosine }, step * k as f64));
                    }
                }
            }
        }
        choice
    }
}

fn rotated_output(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    let p = (d + 1) * (d + 2) / 2;
    let n = y.len().min(160);
    if n < 2 * (p + 2 * d + 2) || !(0.1..=std::f64::consts::PI).contains(&eqfind_core::linalg::ptp(y)) {
        return None;
    }
    let center = eqfind_core::linalg::mean(&y[..n]);
    let mut basis = Mat::filled(n, p, 1.);
    let mut phase = Mat::zeros(n, 2 * (d + 1));
    for (i, &value) in y[..n].iter().enumerate() {
        let row = basis.row_mut(i);
        row[1..=d].copy_from_slice(x.row(i));
        let mut next = d + 1;
        for j in 1..=d {
            for k in 1..=j {
                row[next] = row[j] * row[k];
                next += 1;
            }
        }
        let (s, c) = (value - center).sin_cos();
        for j in 0..=d {
            phase[(i, 2 * j)] = s * row[j];
            phase[(i, 2 * j + 1)] = c * row[j];
        }
    }
    let scales = phase.col_norms();
    if scales.iter().any(|v| !v.is_normal()) {
        return None;
    }
    for r in phase.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (z, w) in r.iter_mut().zip(&scales) {
            *z /= w;
        }
    }
    let q = super::qr(&basis).0;
    let projection = q.matmul(&q.t_matmul(&phase));
    for (z, t) in phase.as_mut_slice().iter_mut().zip(projection.as_slice()) {
        *z -= t;
    }
    let qr = eqfind_core::linalg::qr_r(&phase);
    let last = scales.len() - 1;
    if (0..=last).all(|i| qr[(i, i)].abs() > 1e-8) {
        return None;
    }
    let sv = eqfind_core::linalg::svd(&qr).ok()?;
    if sv.s[last] > 1e-11 || sv.s[last - 1] < 1e-9 {
        return None;
    }
    let pairs: Vec<_> = sv.vt.row(last).as_chunks::<2>().0.iter().zip(scales.as_chunks::<2>().0).map(|(z, w)| (z[0] / w[0], z[1] / w[1])).collect();
    let &(mut a, mut b) = pairs.iter().max_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)))?;
    if a < 0. {
        a = -a;
        b = -b;
    }
    let norm = a * a + b * b;
    if pairs.iter().any(|&(s, c)| (a * c - b * s).abs() > 1e-9 * norm) {
        return None;
    }
    let angle = b.atan2(a);
    let den: Vec<_> = pairs.iter().map(|(s, c)| (a * s + b * c) / norm).collect();
    let target: Vec<_> = basis.row_iter().zip(y).map(|(r, t)| dot(&r[..=d], &den) * (t - center + angle).sin()).collect();
    let sizes = basis.col_norms();
    let coef = super::solve(&mut basis, &target)?;
    let size = super::norm(&target);
    let ids: Vec<_> = (0..p).filter(|&j| coef[j].abs() * sizes[j] > 1e-11 * size).collect();
    if ids.is_empty() || ids.len() > n / 4 {
        return None;
    }
    let compact = super::solve(&mut basis.select_cols(&ids), &target)?;
    let mut terms = vec![Expr::one()];
    terms.extend(Expr::inputs(d));
    for j in 1..=d {
        for k in 1..=j {
            terms.push(&terms[j] * &terms[k]);
        }
    }
    let numerator = Expr::sum(ids.iter().zip(compact).map(|(&i, v)| number(v / sizes[i]) * &terms[i]));
    let divisor = Expr::sum(den.iter().zip(&terms).filter(|(v, _)| v.abs() > 1e-12).map(|(&v, t)| number(v) * t));
    let expr = number(center - angle) + (numerator / divisor).asin();
    let pred = predict(&expr, &Columns::new(x))?;
    (fvu(&pred, y)? < 1e-22).then_some(expr)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=9).contains(&x.cols()) || y.len() != x.rows() || y.len() < 64 || max_abs(y) == 0. {
        return None;
    }
    if let Some(law) = rotated_output(x, y) {
        return Some(law);
    }
    let mut atoms = vec![Atom::One];
    for i in 0..x.cols() {
        atoms.extend((1..=8).map(|p| Atom::Power(i, p)));
        atoms.extend((0..i).map(|j| Atom::Product(j, i)));
    }
    let mut mono = Mat::from_fn(atoms.len(), y.len().min(128), |j, i| atoms[j].value(x.row(i)));
    for j in 0..mono.rows() {
        unit(mono.row_mut(j));
    }
    let panel = Panel { x, y, atoms, mono };
    let w = panel.weighted(y);
    panel
        .output(&w)
        .or_else(|| panel.input(None, &w))
        .or_else(|| {
            let z: Vec<_> = y.iter().map(|t| if *t == 0. { 0. } else { t.recip() }).collect();
            panel.input(Some(&z), &panel.weighted(&z))
        })
        .or_else(|| panel.flank(&w))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(mut seed: u64) -> Mat {
        Mat::from_fn(320, 4, |_, _| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64 / (1_u64 << 52) as f64 - 1.) * 4.
        })
    }

    fn transfer(f: fn(&[f64]) -> f64) {
        let mut x = inputs(0);
        x[(200, 3)] = 0.;
        let y: Vec<_> = x.row_iter().map(f).collect();
        let e = propose(&x, &y).unwrap();
        let mut fresh = inputs(71);
        fresh[(0, 2)] = 0.;
        let p = predict(&e, &Columns::new(&fresh)).unwrap();
        for (v, row) in p.iter().zip(fresh.row_iter()) {
            let t = f(row);
            assert!((v - t).abs() <= 1e-9 * t.abs(), "{e}: {v} != {t}");
        }
    }

    #[test]
    fn signed_harmonics_on_both_sides_of_the_quotient() {
        transfer(|x| -0.82 * x[3].powi(2) / ((3.71 * x[1] * x[2]).cos() - 1.7 * x[3].powi(2)));
        transfer(|x| (5.2 * x[3] / x[1]).sin() / (-12. * x[2].powi(4) + 0.07 * x[0]));
        transfer(|x| (1.3 * x[2]).sin() / (2. * x[0].powi(2) + x[1].powi(2)));
    }

    #[test]
    fn rotation_shares_the_divisor_and_preserves_the_branch() {
        transfer(|x| 4.1 + ((0.2 * x[2] * x[3] - x[0] + 0.43) / (17. - x[1] + 0.4 * x[3])).asin());
        let x = inputs(714);
        let mut y: Vec<_> = x.row_iter().map(|r| 1.7 + ((r[0] * r[2] - r[1]) / (25. + r[3])).asin()).collect();
        assert!(rotated_output(&x, &y).is_some());
        y[255] = 3.4 + std::f64::consts::PI - y[255];
        assert!(rotated_output(&x, &y).is_none());
    }

    #[test]
    fn principal_angles_and_a_folded_alias() {
        transfer(|x| (0.8 * x[1].powi(2) / (16. + x[2].powi(2))).asin() / 0.3);
        transfer(|x| (1.3 * x[1].powi(4) / (16. + x[2].powi(2))).atan() / 0.3);
        transfer(|x| (x[1] / (5. + x[2].powi(2))).asin());
        let x = inputs(0);
        let mut y: Vec<_> = x.row_iter().map(|x| (x[1] / (5. + x[2].powi(2))).asin()).collect();
        let last = y.last_mut().unwrap();
        *last = std::f64::consts::PI - *last;
        assert!(propose(&x, &y).is_none());
    }
}
