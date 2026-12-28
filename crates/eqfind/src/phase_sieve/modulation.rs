//! A variable envelope need not be a single feature. Project the detrended
//! readings onto both quadratures and their products with the coordinates.
//! Each frequency test is a rotation recurrence; only the strongest peaks
//! get a joint solve for the carrier, drift and two envelope polynomials.

use super::{Atom, Expr, Mat, Normal, fvu, number, values};

const AXES: usize = 4;
const SIZE: usize = (AXES + 1) * (AXES + 2) / 2 + 2 * (AXES + 1) + 1;
const BINS: usize = 96;

fn peak(x: &Mat, residual: &[f64], basis: &[Atom], clock: Atom) -> (f64, f64) {
    let mut moments = [[0.; 2 * (AXES + 1)]; BINS];
    let mut norms = [0.; AXES + 1];
    let mut energy = 0.;
    let n = residual.len().min(96);
    for i in 0..n {
        let j = i * residual.len() / n;
        let row = x.row(j);
        let r = residual[j];
        energy += r * r;
        let mut a = [0.; AXES + 1];
        a[0] = 1.;
        for (k, &atom) in basis.iter().enumerate() {
            a[k + 1] = atom.value(row) / atom.span;
        }
        for k in 0..=basis.len() {
            norms[k] += a[k] * a[k];
            a[k] *= r;
        }
        let (ds, dc) = (clock.value(row) / clock.span).sin_cos();
        let (mut s, mut c) = (ds, dc);
        for bin in &mut moments {
            for k in 0..=basis.len() {
                bin[2 * k] += a[k] * s;
                bin[2 * k + 1] += a[k] * c;
            }
            (s, c) = (s * dc + c * ds, c * dc - s * ds);
        }
    }
    let mut best = (0., 0.);
    for (i, bin) in moments.iter().enumerate().skip(2) {
        let mut power = 0.;
        for k in 0..=basis.len() {
            power += (bin[2 * k].powi(2) + bin[2 * k + 1].powi(2)) / norms[k];
        }
        if power > best.0 {
            best = (power, (i + 1) as f64);
        }
    }
    (best.0 / energy, best.1)
}

fn fit(x: &Mat, y: &[f64], drift: &[Atom], axes: usize, clock: Atom, rate: f64, rms: f64) -> Option<Expr> {
    let h = drift.len() + 1;
    let w = axes + 1;
    let speed = h + 2 * w;
    let mut p = [0.; SIZE];
    p[speed] = rate;
    for n in [y.len().min(80), y.len()] {
        let mut last = f64::INFINITY;
        for _ in 0..10 {
            let mut gram = Normal::<SIZE>::new();
            let mut loss = 0.;
            for i in 0..n {
                let j = i * y.len() / n;
                let row = x.row(j);
                let v = clock.value(row) / clock.span;
                let (s, c) = (p[speed] * v).sin_cos();
                let mut g = [0.; SIZE];
                g[0] = 1.;
                for (k, &a) in drift.iter().enumerate() {
                    g[k + 1] = a.value(row) / a.span;
                }
                for k in 0..w {
                    g[h + k] = g[k] * s;
                    g[h + w + k] = g[k] * c;
                    g[speed] += g[k] * (p[h + k] * c - p[h + w + k] * s) * v;
                }
                let mut r = y[j];
                for k in 0..speed {
                    r -= g[k] * p[k];
                }
                loss += r * r;
                gram.add(g, r, 1.);
            }
            let relative = loss / (n as f64 * rms * rms);
            if !relative.is_finite() || relative > 1.2 * last + 1e-18 {
                return None;
            }
            gram.update(&mut p)?;
            last = relative;
            if relative < 1e-24 {
                break;
            }
        }
        if last > 1e-17 {
            return None;
        }
    }
    let polynomial = |coef: &[f64]| {
        let mut out = Expr::zero();
        for (j, &t) in coef.iter().enumerate() {
            if t.abs() < 1e-11 * rms {
                continue;
            }
            out = out
                + if j == 0 {
                    number(t)
                } else {
                    let a = drift[j - 1];
                    number(t / a.span) * a.expr()
                };
        }
        out
    };
    let theta = number(p[speed] / clock.span) * clock.expr();
    let expr = polynomial(&p[..h]) + polynomial(&p[h..h + w]) * theta.clone().sin() + polynomial(&p[h + w..speed]) * theta.cos();
    let pred = values(&expr, x);
    if fvu(&pred, y)? > 1e-18 {
        return None;
    }
    pred.iter()
        .zip(y)
        .all(|(&v, &t)| v.is_finite() && (t == 0. || (v != 0. && v.signum() == t.signum())) && (v - t).abs() <= 1e-9 * t.abs() + 1e-11 * rms)
        .then_some(expr)
}

pub(super) fn project(x: &Mat, y: &[f64], atoms: &[Atom], residual: &[f64], rms: f64) -> Option<Expr> {
    let axes = atoms.iter().take_while(|a| a.degree == 1).count();
    if axes > AXES {
        return None;
    }
    let drift = &atoms[..atoms.iter().take_while(|a| a.degree <= 2).count()];
    let mut best = [(0., Atom::ONE, 0.); 2];
    for &clock in drift {
        let (score, rate) = peak(x, residual, &drift[..axes], clock);
        if score > best[1].0 {
            best[1] = (score, clock, rate);
            if score > best[0].0 {
                best.swap(0, 1);
            }
        }
    }
    for (score, clock, rate) in best {
        if score < 0.24 {
            break;
        }
        // With constant amplitude a clock derivative can lie exactly in
        // the linear-envelope span. Fit the smaller rank first.
        for width in [0, axes] {
            if let Some(law) = fit(x, y, drift, width, clock, rate, rms) {
                return Some(law);
            }
        }
    }
    None
}
