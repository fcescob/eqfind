//! Sparse Fourier regression on scattered rows. A product can have zero
//! marginal spectrum: its sum and difference frequencies are ordinary
//! oblique lines. Search planes for these lines without pairing them up
//! or imposing any relationship between their amplitudes or frequencies.

use crate::fourier::{Complex, pass, reverse};
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{axpy, dot, norm};
use eqfind_core::{Columns, Expr, Mat};
use std::f64::consts::{PI, TAU};

// The constant and the independent linear and quadratic coordinates. The
// same columns serve as a smooth nuisance space and as phase coordinates.
struct Coordinate {
    values: Vec<f64>,
    axes: Option<(usize, Option<usize>)>,
    center: f64,
    span: f64,
}

impl Coordinate {
    fn expr(&self) -> Expr {
        match self.axes {
            None => Expr::one(),
            Some((i, None)) => Expr::sym(i),
            Some((i, Some(j))) => Expr::sym(i) * Expr::sym(j),
        }
    }
}

// Incremental QR, storing R by column. The smooth prefix is factored
// once; the wave and Jacobian columns reuse the same storage on each fit.
#[derive(Default)]
struct Qr {
    q: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
    rank: usize,
}

impl Qr {
    fn push(&mut self, n: usize, value: impl Fn(usize) -> f64) -> bool {
        let k = self.rank;
        if self.q.len() == k {
            self.q.push(vec![0.; n]);
            self.r.push(vec![0.; k + 1]);
        }
        let (basis, tail) = self.q.split_at_mut(k);
        let v = &mut tail[0];
        for (i, z) in v.iter_mut().enumerate() {
            *z = value(i);
        }
        let raw = norm(v);
        let r = &mut self.r[k];
        for (a, q) in r.iter_mut().zip(&*basis) {
            *a = dot(q, v);
            axpy(-*a, q, v);
        }
        let mut size = norm(v);
        if size < 0.1 * raw {
            for (a, q) in r.iter_mut().zip(&*basis) {
                let c = dot(q, v);
                *a += c;
                axpy(-c, q, v);
            }
            size = norm(v);
        }
        if !(size > 1e-10 * raw) {
            return false;
        }
        for z in v {
            *z /= size;
        }
        r[k] = size;
        self.rank += 1;
        true
    }

    fn project(&self, rhs: &[f64], residual: &mut [f64]) {
        residual.copy_from_slice(rhs);
        for q in &self.q[..self.rank] {
            axpy(-dot(q, residual), q, residual);
        }
    }

    fn solve(&self, rhs: &[f64], start: usize, c: &mut Vec<f64>) {
        c.clear();
        c.extend(self.q[start..self.rank].iter().map(|q| dot(q, rhs)));
        for k in (start..self.rank).rev() {
            c[k - start] /= self.r[k][k];
            axpy(-c[k - start], &self.r[k][start..k], &mut c[..k - start]);
        }
    }
}

struct Sample {
    coords: Vec<Coordinate>,
    affine: usize,
    target: Vec<f64>,
    origin: f64,
}

impl Sample {
    fn new(x: &Mat, y: &[f64], qr: &mut Qr) -> Option<Self> {
        let n = y.len().min(256);
        let d = x.cols();
        if x.rows() != y.len() || n < 24 || d == 0 || (d + 1) * (d + 2) / 2 > n / 3 {
            return None;
        }
        // Stratified sampling avoids a short, possibly constant prefix on
        // ordered tables and avoids a fixed decimation period on a lattice.
        let row = |i: usize| {
            let lo = i * y.len() / n;
            let width = (i + 1) * y.len() / n - lo;
            lo + ((i as f64 * std::f64::consts::SQRT_2).fract() * width as f64) as usize
        };
        let rows: Vec<_> = (0..n).map(row).collect();
        let origin = y[rows[0]];
        let target = rows.iter().map(|&i| y[i] - origin).collect();
        let mut coords = vec![Coordinate { values: vec![1.; n], axes: None, center: 0., span: 1. }];
        qr.push(n, |_| 1.);
        let linear = (0..d).map(|i| (i, None));
        let products = (0..d).flat_map(|i| (i..d).map(move |j| (i, Some(j))));
        let mut affine = 1;
        for (i, j) in linear.chain(products) {
            let mut values: Vec<_> = rows.iter().map(|&r| x[(r, i)] * j.map_or(1., |k| x[(r, k)])).collect();
            let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
            let span = values.iter().copied().fold(f64::NEG_INFINITY, f64::max) - lo;
            if !span.is_normal() {
                continue;
            }
            let center = lo + values.iter().map(|v| v - lo).sum::<f64>() / n as f64;
            for v in &mut values {
                *v = (*v - center) / span;
            }
            if qr.push(n, |r| values[r]) {
                affine += usize::from(j.is_none());
                coords.push(Coordinate { values, axes: Some((i, j)), center, span });
            }
        }
        (affine > 1).then_some(Self { coords, affine, target, origin })
    }

    fn form(&self, terms: impl Iterator<Item = (usize, f64)>, mut bias: f64, tol: f64, phase: bool) -> Expr {
        let mut sum = Vec::new();
        for (j, weight) in terms {
            if weight.abs() <= tol {
                continue;
            }
            let z = &self.coords[j];
            let a = weight / z.span;
            if j == 0 {
                bias += a;
            } else {
                bias -= a * z.center;
                sum.push(Expr::float(a) * z.expr());
            }
        }
        if phase {
            bias -= TAU * (bias / TAU).round();
        }
        if bias.abs() > tol {
            sum.push(Expr::float(bias));
        }
        Expr::sum(sum)
    }
}

#[derive(Default)]
struct Peak {
    power: f64,
    axes: [usize; 2],
    rate: [f64; 2],
    gain: usize,
}

// Linear splatting onto a twice-padded, bit-reversed grid. Dividing by
// sinc^4 removes the triangular window from power in the interior bins.
fn taps(t: f64, width: usize) -> [(usize, f64); 2] {
    let x = t * (width / 2) as f64;
    let left = x.floor();
    let a = left as isize as usize;
    [(reverse(a, width), 1. - (x - left)), (reverse(a.wrapping_add(1), width), x - left)]
}

fn scan(sample: &Sample, residual: &[f64]) -> Option<Peak> {
    let mut peak = Peak::default();
    let mut grid = Vec::new();
    let mut signal = vec![0.; residual.len()];
    let energy = dot(residual, residual);
    let coords = &sample.coords;
    let mut trials = 0;
    // Probe each polynomial coordinate and each linear coordinate plane.
    // Weighting a second time by a signed gain uncovers carriers that
    // vanished from the unweighted spectrum.
    for (width, height) in [(256, 1), (64, 64)] {
        let planes = height > 1;
        let end = if planes { sample.affine } else { coords.len() };
        grid.resize(width * height, Complex::default());
        let grid = grid.as_mut_slice();
        let bins = 3 * width / 8;
        let window: Vec<_> = (0..=bins)
            .map(|i| {
                let a = PI * i as f64 / width as f64;
                if i == 0 { 1. } else { (a / a.sin()).powi(4) }
            })
            .collect();
        for (gain, g) in coords[..sample.affine].iter().enumerate() {
            let scale = energy * dot(&g.values, &g.values);
            for ((s, &r), &v) in signal.iter_mut().zip(residual).zip(&g.values) {
                *s = r * v;
            }
            for i in 1..end {
                for j in if planes { 1..i } else { 0..1 } {
                    trials += if planes { 2 * bins * bins } else { bins };
                    grid.fill(Complex::default());
                    for (r, &v) in signal.iter().enumerate() {
                        let y = if planes { taps(coords[j].values[r], height) } else { [(0, 1.), (0, 0.)] };
                        for (a, u) in taps(coords[i].values[r], width) {
                            for &(b, t) in y.iter().take(height) {
                                grid[a * height + b].0 += u * t * v;
                            }
                        }
                    }
                    if planes {
                        pass(grid, height, 1);
                    }
                    pass(grid, width, height);
                    for a in 1..=bins {
                        let band = &grid[a * height..][..height];
                        for (b, z) in band.iter().enumerate() {
                            let k = b.min(height - b);
                            if k > bins || (planes && b == 0) {
                                continue;
                            }
                            let power = z.power() * window[a] * window[k] / scale;
                            if power > peak.power {
                                let b = if b * 2 > height { b as f64 - height as f64 } else { b as f64 };
                                peak = Peak { power, axes: [i, j], rate: [a as f64 * PI, b * PI], gain };
                            }
                        }
                    }
                }
            }
            // A well-resolved real sinusoid has power 1/2 in each
            // conjugate bin. Stop once a single line dominates.
            if peak.power > 1. / 3. {
                return Some(peak);
            }
        }
    }
    // White-noise Fourier power has mean 1/n. Account for the number of
    // frequencies searched rather than fitting every largest noise peak.
    (peak.power > (((10 * trials) as f64).ln() / residual.len() as f64).min(0.2)).then_some(peak)
}

struct Line {
    rates: Vec<(usize, f64)>,
    gains: Vec<usize>,
    wave: Vec<(f64, f64)>,
}

impl Line {
    fn new(sample: &Sample, peak: Peak) -> Self {
        let mut rates: Vec<_> = (1..sample.affine).map(|i| (i, 0.)).collect();
        for (j, w) in peak.axes.into_iter().zip(peak.rate) {
            if j >= sample.affine {
                rates.push((j, w));
            } else if j > 0 {
                rates[j - 1].1 = w;
            }
        }
        let mut gains = vec![0];
        if peak.gain != 0 {
            gains.push(peak.gain);
        }
        Self { rates, gains, wave: vec![(0., 0.); sample.target.len()] }
    }

    fn columns(&mut self, sample: &Sample, qr: &mut Qr) -> Option<()> {
        for (i, pair) in self.wave.iter_mut().enumerate() {
            *pair = self.rates.iter().map(|&(j, a)| a * sample.coords[j].values[i]).sum::<f64>().sin_cos();
        }
        for &g in &self.gains {
            let v = &sample.coords[g].values;
            if !qr.push(v.len(), |i| v[i] * self.wave[i].0) || !qr.push(v.len(), |i| v[i] * self.wave[i].1) {
                return None;
            }
        }
        Some(())
    }

    fn expression(&self, sample: &Sample, c: &[f64], tol: f64) -> Expr {
        // Rotate the quadratures into the phase of the strongest gain.
        // Proportional sine and cosine envelopes then need only one wave.
        let pairs = c[..2 * self.gains.len()].chunks_exact(2);
        let power = |a: &[f64]| a[0] * a[0] + a[1] * a[1];
        let pivot = pairs.clone().max_by(|a, b| power(a).total_cmp(&power(b))).unwrap();
        let offset = pivot[1].atan2(pivot[0]);
        let phase = sample.form(self.rates.iter().copied(), offset, 1e-12, true);
        let (s, t) = offset.sin_cos();
        let amplitude = |u: f64, v: f64| {
            let terms = self.gains.iter().zip(pairs.clone()).map(|(&j, c)| (j, u * c[0] + v * c[1]));
            sample.form(terms, 0., tol, false)
        };
        amplitude(t, s) * phase.sin() + amplitude(-s, t) * phase.cos()
    }
}

// Test for more gain components at the fitted frequencies before searching
// the grid again. This avoids representing a changing envelope by a cluster
// of almost coincident lines. A gain may couple to either quadrature.
fn extend_gain(sample: &Sample, lines: &mut [Line], qr: &mut Qr, residual: &[f64]) -> bool {
    let n = residual.len();
    let linear = sample.coords.len() + lines.iter().map(|line| 2 * line.gains.len()).sum::<usize>();
    let trials = sample.coords.len() * lines.len();
    let mut best = 2. * ((100 * trials) as f64).ln() * dot(residual, residual) / (n - linear) as f64;
    // Measure the extra energy in the complement of the current span.
    // Try lower degrees first: on a shifted axis a square may have most
    // of its power in its linear part.
    for level in [1..sample.affine, sample.affine..sample.coords.len()] {
        let mut winner = None;
        for (i, line) in lines.iter().enumerate() {
            for g in level.clone() {
                if line.gains.contains(&g) {
                    continue;
                }
                let v = &sample.coords[g].values;
                qr.rank = linear;
                if !qr.push(n, |r| v[r] * line.wave[r].0) || !qr.push(n, |r| v[r] * line.wave[r].1) {
                    continue;
                }
                let power = dot(&qr.q[linear], residual).powi(2) + dot(&qr.q[linear + 1], residual).powi(2);
                if power > best {
                    best = power;
                    winner = Some((i, g));
                }
            }
        }
        if let Some((i, gain)) = winner {
            lines[i].gains.push(gain);
            return true;
        }
    }
    false
}

// Variable projection: append derivatives after the whole linear span,
// then solve only the trailing triangular system for the frequency step.
fn refine(sample: &Sample, lines: &mut [Line], qr: &mut Qr, residual: &mut [f64]) -> Option<Vec<f64>> {
    let n = sample.target.len();
    let mut previous = f64::INFINITY;
    let mut derivative = vec![0.; n];
    let (mut c, mut step, mut active) = (Vec::new(), Vec::new(), Vec::new());
    const STEPS: usize = 16;
    for iter in 0..STEPS {
        qr.rank = sample.coords.len();
        for line in &mut *lines {
            line.columns(sample, qr)?;
        }
        let linear = qr.rank;
        qr.solve(&sample.target, 0, &mut c);
        qr.project(&sample.target, residual);
        let error = norm(residual);
        if iter + 1 == STEPS || error >= 0.99999 * previous {
            return Some(c);
        }
        previous = error;
        let mut k = sample.coords.len();
        active.clear();
        for line in &*lines {
            derivative.fill(0.);
            for &g in &line.gains {
                for (i, &(s, t)) in line.wave.iter().enumerate() {
                    derivative[i] += (c[k] * t - c[k + 1] * s) * sample.coords[g].values[i];
                }
                k += 2;
            }
            for &(j, _) in &line.rates {
                active.push(qr.push(n, |i| derivative[i] * sample.coords[j].values[i]));
            }
        }
        if qr.rank > n / 2 {
            return None;
        }
        qr.solve(residual, linear, &mut step);
        let largest = step.iter().fold(0f64, |a, b| a.max(b.abs()));
        if largest < 1e-13 {
            return Some(c);
        }
        let mut change = step.iter();
        let damping = (PI / largest).min(1.);
        for ((_, w), &ok) in lines.iter_mut().flat_map(|l| &mut l.rates).zip(&active) {
            if ok {
                *w += change.next()? * damping;
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut qr = Qr::default();
    let sample = Sample::new(x, y, &mut qr)?;
    let scale = norm(&sample.target);
    let mut residual = vec![0.; sample.target.len()];
    let mut lines = Vec::new();
    qr.project(&sample.target, &mut residual);
    let mut error = norm(&residual);
    if !(error > 1e-12 * scale) {
        return None;
    }
    for _ in 0..6 {
        if lines.is_empty() || !extend_gain(&sample, &mut lines, &mut qr, &residual) {
            let peak = scan(&sample, &residual)?;
            lines.push(Line::new(&sample, peak));
        }
        let c = refine(&sample, &mut lines, &mut qr, &mut residual)?;
        let next = norm(&residual);
        if next < 1e-11 * scale {
            let tol = 1e-12 * scale / (residual.len() as f64).sqrt();
            let mut k = sample.coords.len();
            let trend = sample.form(c[..k].iter().copied().enumerate(), sample.origin, tol, false);
            let law = trend + Expr::sum(lines.iter().map(|line| {
                let term = line.expression(&sample, &c[k..], tol);
                k += 2 * line.gains.len();
                term
            }));
            let p = predict(&law, &Columns::new(x))?;
            return (fvu(&p, y)? < 1e-20 && p.iter().zip(y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + 10. * tol)).then_some(law);
        }
        if next > 0.95 * error {
            return None;
        }
        error = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(257, 4, Generator::new(seed).uniform_vec(-3.4, 3.4, 257 * 4))
    }

    #[test]
    fn signed_load_with_redundant_coordinates() {
        let problem = |seed| {
            let mut x = draw(seed);
            for i in 0..x.rows() {
                x[(i, 3)] = x[(i, 1)] - x[(i, 0)];
            }
            let y: Vec<_> = x.row_iter().map(|r| r[0] * r[2] + r[1] * (2.9 * r[2] - 4.1 * r[0]).sin()).collect();
            (x, y)
        };
        let (x, y) = problem(416);
        let law = propose(&x, &y).unwrap();
        let (test, observed) = problem(819);
        assert!(fvu(&Columns::new(&test).eval(&law), &observed).unwrap() < 1e-20);
    }

    #[test]
    fn hidden_carriers_and_a_late_contradiction() {
        let x = draw(1791);
        let truth = |r: &[f64]| r[1] + 1.7 * (3.95657 * r[0] + 0.231).sin() * (2.47314 * r[2] - 0.82).cos();
        let mut y: Vec<_> = x.row_iter().map(truth).collect();
        let law = propose(&x, &y).unwrap();
        let test = draw(869);
        let observed: Vec<_> = test.row_iter().map(truth).collect();
        assert!(fvu(&Columns::new(&test).eval(&law), &observed).unwrap() < 1e-20);
        y[255] += 1e-6;
        assert!(propose(&x, &y).is_none());
    }
}
