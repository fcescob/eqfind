//! A transverse scale reversal can cancel an entire spectral line. Locate it
//! in moments of the residual sign and spread, then demodulate to separate
//! a second phase coordinate from a scale factor.
use super::spectrum::{EMPTY, Real, strongest};
use super::trial::Normal;
use super::{Atom, Expr, Mat, dot, finish, lstsq_gelsy, median, norm};

fn contrast(x: &Mat, y: &[f64], size: f64) -> Option<([Vec<f64>; 2], Vec<f64>)> {
    let mut a = Mat::zeros(y.len(), 1 + x.cols());
    let mut r = y.to_vec();
    let mut rhs = vec![0.; y.len()];
    let mut scale = size;
    let mut c = Vec::new();
    for _ in 0..5 {
        for (i, b) in rhs.iter_mut().enumerate() {
            let w = 1. / (1. + (r[i] / scale).powi(2)).sqrt();
            *b = y[i] * w;
            let row = a.row_mut(i);
            row[0] = w;
            for (p, t) in row[1..].iter_mut().zip(x.row(i)) {
                *p = t * w;
            }
        }
        c = Normal::new(&a).ok()?.fit(&a, &rhs);
        for (i, z) in r.iter_mut().enumerate() {
            *z = y[i] - c[0] - dot(x.row(i), &c[1..]);
            rhs[i] = z.abs();
        }
        scale = median(&rhs);
        if scale < 1e-12 * size {
            return None;
        }
    }
    if scale > 0.8 * size {
        r.copy_from_slice(y);
    }
    let mut mean = 0.;
    for (s, u) in r.iter_mut().zip(&mut rhs) {
        *u = scale / (scale + s.abs());
        mean += *u;
        *s = s.signum();
    }
    mean /= y.len() as f64;
    for u in &mut rhs {
        *u -= mean;
    }
    let gain = (y.len() as f64).sqrt() / norm(&rhs);
    if gain.is_finite() {
        for u in &mut rhs {
            *u *= gain;
        }
    }
    for v in &mut c {
        *v /= scale;
    }
    Some(([r, rhs], c))
}

struct Line {
    axes: [usize; 2],
    rates: [f64; 2],
    scale: Option<usize>,
}

// Grid only the first sweep. The transverse correction and the pencil use
// the original unrounded coordinates.
const GRID: usize = 256;
const CELL: f64 = std::f64::consts::TAU / GRID as f64;

fn peak(cells: &[usize], v: &[f64]) -> (f64, usize) {
    const BINS: usize = 96;
    let mut mass = [0.; GRID];
    for (&cell, &u) in cells.iter().zip(v) {
        mass[cell] += u;
    }
    let rows = mass.iter().enumerate().filter(|&(_, &u)| u != 0.).map(|(i, &u)| (i as f64 * CELL, u));
    let trace = Real::new([EMPTY; BINS / 2 + 1], BINS, rows);
    let mut best = (0., 0);
    for m in 10..BINS {
        let (a, b) = trace.bin(m);
        let energy = a * a + b * b;
        if energy > best.0 {
            best = (energy, m);
        }
    }
    best
}

fn locate(x: &Mat, signals: &[Vec<f64>; 2], trend: &[f64]) -> Option<Line> {
    let sign = &signals[0];
    let d = x.cols();
    let n = sign.len() as f64;
    let mut z = vec![vec![1.; sign.len()]; d + 1];
    let mut step = Vec::with_capacity(d);
    for (j, v) in z[..d].iter_mut().enumerate() {
        let mu = x.col_iter(j).take(sign.len()).sum::<f64>() / n;
        for (u, t) in v.iter_mut().zip(x.col_iter(j)) {
            *u = t - mu;
        }
        let s = n.sqrt() / norm(v);
        if !s.is_normal() {
            return None;
        }
        for u in v {
            *u *= s;
        }
        step.push(0.5 * s);
    }
    let bins: Vec<Vec<_>> = z[..d].iter().map(|t| t.iter().map(|&u| ((0.5 / CELL * u).round() as i32).rem_euclid(GRID as i32) as usize).collect()).collect();
    // Clearing an unknown denominator also multiplies any additive drift.
    let mut drift = None;
    let mut largest = 1.;
    for (j, &s) in step.iter().enumerate() {
        let amplitude = 0.5 * trend[j + 1].abs() / s;
        if amplitude > largest {
            largest = amplitude;
            drift = Some(j);
        }
    }
    let mut v = vec![0.; sign.len()];
    let mut best = 0.25_f64.max(4.5 / n.sqrt());
    let mut line = None;
    for (channel, signal) in signals.iter().enumerate() {
        let mut power = 0.18_f64.powi(2).max(15. / n);
        let mut pick = None;
        for h in 0..=d {
            for k in h..=d {
                if channel > 0 && k != d && h != k {
                    continue;
                }
                let center = if h == k && k < d { 1. } else { 0. };
                for (i, u) in v.iter_mut().enumerate() {
                    *u = signal[i] * (z[h][i] * z[k][i] - center);
                }
                let scale = dot(&v, &v) * n;
                for (j, cells) in bins.iter().enumerate() {
                    if j == h || j == k {
                        continue;
                    }
                    let (energy, m) = peak(cells, &v);
                    if energy > power * scale {
                        power = energy / scale;
                        pick = Some((j, m as f64 * step[j], h, k));
                    }
                }
            }
        }
        let Some((a, f, h, k)) = pick else { continue };
        let phases: Vec<_> = x
            .col_iter(a)
            .zip(signal)
            .map(|(u, &v)| {
                let (s, c) = (u * f).sin_cos();
                (c * v, -s * v)
            })
            .collect();
        for (b, &s) in step.iter().enumerate() {
            if b == a {
                continue;
            }
            for l in [d, h, k].into_iter().take(1 + usize::from(h < d) + usize::from(k < d && h != k)) {
                if l == b {
                    continue;
                }
                let rows = x.col_iter(b).zip(&phases).zip(&z[l]).map(|((u, &(r, i)), &w)| (u, r * w, i * w));
                if let Some(p) = strongest::<64>(s, 1, rows)
                    && p.strength > best
                {
                    best = p.strength;
                    let scale = drift.or((h < d).then_some(if l < d { l } else { h }));
                    line = Some(Line { axes: [a, b], rates: [f, p.rate], scale });
                }
            }
        }
    }
    line
}

#[derive(Clone, Copy)]
struct Term {
    atom: Option<Atom>,
    den: bool,
    mode: usize,
    coef: f64,
}

// In the span of 1, cos(phase), sin(phase), solve P(x) - y Q(x) = 0.
// The only nonlinear updates are the two phase gradients.
fn pencil(x: &Mat, y: &[f64], size: f64, mut line: Line) -> Option<Expr> {
    let mut terms = Vec::new();
    for mode in 0..3 {
        for den in [false, true] {
            let mut add = |atom| terms.push(Term { atom, den, mode, coef: 0. });
            add(None);
            for j in 0..x.cols() {
                add(Some(Atom::Axis(j)));
                if !den && let Some(h) = line.scale {
                    add(Some(Atom::Product(h, j)));
                }
            }
        }
    }
    let rows = y.len().min(128.max(3 * terms.len()));
    let [a, b] = line.axes;
    let w: Vec<_> = y[..rows].iter().map(|t| (0.4 * size + t.abs()).recip()).collect();
    let rhs: Vec<_> = y.iter().zip(&w).map(|(t, s)| t * s).collect();
    let mut r = vec![0.; rows + 1];
    let mut previous = f64::INFINITY;
    let length = norm(&rhs);
    let mut clean = false;
    let anchor = (0..rows).min_by(|&i, &j| (y[i].abs() - size).abs().total_cmp(&(y[j].abs() - size).abs()))?;
    let point = x.row(anchor);
    let (s, c) = (line.rates[0] * point[a] + line.rates[1] * point[b]).sin_cos();
    let mut jac = Mat::zeros(rows + 1, terms.len());
    for iter in 0..15 {
        let m = terms.len();
        if iter > 0 && jac.cols() != m + 2 {
            jac = Mat::zeros(rows + 1, m + 2);
        }
        for i in 0..rows {
            let row = x.row(i);
            let (s, c) = (line.rates[0] * row[a] + line.rates[1] * row[b]).sin_cos();
            let mut angle = 0.;
            r[i] = 0.;
            let z = jac.row_mut(i);
            for (t, p) in terms.iter().zip(&mut *z) {
                let v = t.atom.map_or(1., |h| h.value(row)) * if t.den { -rhs[i] } else { size * w[i] };
                *p = v * [1., c, s][t.mode];
                angle += v * t.coef * [0., -s, c][t.mode];
                r[i] -= t.coef * *p;
            }
            if iter > 0 {
                z[m] = angle * row[a];
                z[m + 1] = angle * row[b];
            }
        }
        // Fix the homogeneous scale by evaluating the denominator once,
        // without requiring a constant term or a particular waveform.
        let mut target = length;
        for (t, v) in terms.iter().zip(jac.row_mut(rows)) {
            if t.den {
                *v = length * t.atom.map_or(1., |h| h.value(point)) * [1., c, s][t.mode];
                target -= *v * t.coef;
            }
        }
        r[rows] = target;
        let loss = norm(&r) / length;
        if !loss.is_finite() || (iter > 4 && loss > 0.03 && loss > previous * 0.85) {
            return None;
        }
        previous = loss;
        if clean && loss < 1e-14 {
            break;
        }
        let delta = if let Ok(factor) = Normal::new(&jac) { factor.fit(&jac, &r) } else { lstsq_gelsy(&jac, &r, Some(1e-11)).ok()?.x };
        for (t, dc) in terms.iter_mut().zip(&delta) {
            t.coef += dc;
        }
        for (f, df) in line.rates.iter_mut().zip(&delta[m..]) {
            *f += df;
        }
        // A frequency error is linearly indistinguishable from an amplitude
        // on the quadrature channel. Its remaining error is second order.
        if loss < 1e-6 && !clean {
            let norms = jac.col_norms();
            let cutoff = length * 3. * loss.sqrt().max(1e-12);
            let mut columns = norms.into_iter();
            terms.retain(|t| t.coef.abs() * columns.next().unwrap() > cutoff);
            clean = true;
        }
    }
    if previous > 1e-12 {
        return None;
    }
    let gauge = terms.iter().find(|t| t.den && t.mode == 0 && t.atom.is_none()).or_else(|| terms.iter().find(|t| t.den))?.coef;
    if !gauge.is_normal() {
        return None;
    }
    finish(x, y, size, |number| {
        let phase = number(line.rates[0]) * Expr::sym(a) + number(line.rates[1]) * Expr::sym(b);
        let modes = [Expr::one(), phase.clone().cos(), phase.sin()];
        let part = |den| {
            let scale = if den { 1. } else { size } / gauge;
            Expr::sum(modes.iter().enumerate().map(|(j, mode)| {
                let support = terms.iter().filter(|t| t.den == den && t.mode == j);
                mode * Expr::sum(support.map(|t| number(scale * t.coef) * t.atom.map_or_else(Expr::one, Atom::expr)))
            }))
        };
        part(false) / part(true)
    })
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=6).contains(&x.cols()) || y.len() < 144 {
        return None;
    }
    let sample = &y[..y.len().min(384)];
    let size = median(&sample.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !size.is_normal() {
        return None;
    }
    let (signals, trend) = contrast(x, sample, size)?;
    let line = locate(x, &signals, &trend)?;
    pencil(x, y, size, line)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, expr::parse, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn transverse_reversals_and_a_moving_pole() {
        let draw = |seed, width: f64| Mat::from_vec(384, 5, Generator::new(seed).uniform_vec(-width, width, 384 * 5));
        let train = draw(93, 1.9);
        let test = draw(131, 3.2);
        for law in [
            "(1.7+x3)/(x4+0.45)/(0.8+cos(12.81*x0-1.1*x1))",
            "(x3+0.27)*(sin(10.21*x0+1.11*x2)-0.25)+0.4*x4",
            "x2+0.57+(x4-0.75)/(x4+1.3*x4*cos(11.13*x1-1.17*x0)+1)",
        ] {
            let truth = parse(law).unwrap();
            let mut y = values(&truth, &train);
            let recovered = propose(&train, &y).unwrap_or_else(|| panic!("lost {law}"));
            let error = fvu(&values(&recovered, &test), &values(&truth, &test)).unwrap();
            assert!(error < 1e-18, "{recovered} extrapolation error {error}");
            y[373] += 0.01;
            assert!(propose(&train, &y).is_none());
        }
    }
}
