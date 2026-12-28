//! A second carrier can look like noise when its frequency diverges on a
//! pole plane. Identify it on the wide side of an observed coordinate,
//! then let the whole plane move. Both quadratures of both waves and the
//! affine trend are eliminated afresh at every step.
use super::{Bank, Columns, Expr, Mat, PILOT, Peak, axpy, dot, fvu, norm, predict};
use eqfind_core::{constants::constant, linalg::lstsq_gelsy};

const BAND: f64 = 0.55;

#[derive(Clone, Copy)]
struct Mode {
    numerator: usize,
    pivot: usize,
    rate: f64,
    score: f64,
}

impl Mode {
    fn fit(self, b: &Bank, peak: Peak) -> Option<Expr> {
        let d = b.x.cols();
        let mut shift = [0.; 5];
        shift[self.pivot] = 1.;
        let mut rate = self.rate;
        let mut first = peak.w;
        let mut linear = Mat::zeros(b.n, d + 5);
        let mut design = Mat::zeros(b.n, 2 * d + 7);
        let mut y = vec![0.; b.n];
        let mut q = vec![0.; b.n];
        let mut jac = vec![0.; b.n];
        let mut coef = Vec::new();
        let mut band = BAND;
        for iteration in 0..18 {
            let mut active = 0;
            for i in 0..b.n {
                let row = b.x.row(i);
                let u = dot(&shift[..d], row) + shift[d];
                if u.abs() < band * b.widths[self.pivot] {
                    if linear[(i, 4)] != 0. {
                        linear.row_mut(i).fill(0.);
                        design.row_mut(i).fill(0.);
                        y[i] = 0.;
                    }
                    continue;
                }
                active += 1;
                y[i] = b.y[i];
                let v = if self.numerator == d { 1. } else { row[self.numerator] };
                q[i] = v / u;
                jac[i] = -rate * q[i] / u;
                let (s, c) = (first * row[peak.axis]).sin_cos();
                let (a, t) = (rate * q[i]).sin_cos();
                let l = linear.row_mut(i);
                l[..5].copy_from_slice(&[s, c, a, t, 1.]);
                l[5..].copy_from_slice(row);
            }
            if active < 40 {
                return None;
            }
            let weights = lstsq_gelsy(&linear, &y, Some(1e-12)).ok()?;
            if weights.rank != linear.cols() {
                return None;
            }
            coef = weights.x;
            let mut norm = 0.;
            let energy = dot(&y, &y);
            for i in 0..b.n {
                let z = linear.row(i);
                if z[4] == 0. {
                    continue;
                }
                let r = b.x.row(i);
                let a = coef[0] * z[1] - coef[1] * z[0];
                let b = coef[2] * z[3] - coef[3] * z[2];
                let residual = y[i] - dot(&coef, z);
                norm += residual * residual;
                y[i] = residual;
                let h = design.row_mut(i);
                h[0] = a * r[peak.axis];
                h[1] = b * q[i];
                for j in 0..d {
                    h[2 + j] = b * jac[i] * if j == self.pivot { 1. } else { r[j] };
                }
                h[d + 2..].copy_from_slice(z);
            }
            let loss = norm / energy;
            if loss < 1e-27 {
                if band < 0.1 {
                    break;
                }
                band *= 0.25;
            }
            if iteration >= 9 && loss > 1e-4 {
                return None;
            }
            let delta = lstsq_gelsy(&design, &y, Some(1e-12)).ok()?;
            if delta.rank != design.cols() {
                return None;
            }
            let delta = &delta.x;
            let fraction = 1f64.min(0.65 * (rate / delta[1]).abs());
            first += fraction * delta[0];
            rate += fraction * delta[1];
            for j in 0..d {
                shift[if j == self.pivot { d } else { j }] += fraction * delta[2 + j];
            }
        }
        let clean = |c: f64, scale: f64| if c.abs() * scale < 1e-11 { Expr::zero() } else { constant(c) };
        let affine = |terms: &[f64], offset: f64, level: f64| {
            let mut u = clean(offset, 1. / level);
            for (j, &v) in terms.iter().enumerate() {
                u = u + clean(v, b.widths[j] / level) * Expr::sym(j);
            }
            u
        };
        let wave = |x: Expr, i: usize| clean(coef[i], 1. / b.scale) * x.clone().sin() + clean(coef[i + 1], 1. / b.scale) * x.cos();
        let den = affine(&shift[..d], shift[d], b.widths[self.pivot]);
        let num = if self.numerator == d { Expr::one() } else { Expr::sym(self.numerator) };
        let law = affine(&coef[5..], coef[4], b.scale) + wave(constant(first) * Expr::sym(peak.axis), 0) + wave(constant(rate) * num / den, 2);
        let pred = predict(&law, &Columns::new(b.x))?;
        (fvu(&pred, b.y)? < 1e-22
            && pred.iter().zip(b.y).all(|(&x, &t)| x == t || x.signum() == t.signum() && (x - t).abs() <= 1e-10 * t.abs() + 1e-13 * b.scale))
        .then_some(law)
    }
}

pub(super) fn project(b: &Bank, peak: Peak) -> Option<Expr> {
    if peak.score < 0.24 || peak.w < 3. * peak.step {
        return None;
    }
    let mut basis = [[0.; PILOT]; 9];
    let mut s = [0.; PILOT];
    let mut c = [0.; PILOT];
    let mut y = [0.; PILOT];
    let d = b.x.cols();
    let mut best = None;
    let mut high = 0.45;
    for pivot in 0..d {
        let mut rows = [0; PILOT];
        let mut n = 0;
        for (i, &v) in b.axes[pivot].iter().enumerate() {
            if v.abs() >= BAND * b.widths[pivot] {
                rows[n] = i;
                n += 1;
            }
        }
        if n < 40 {
            continue;
        }
        // Remove the first carrier *and its tangent space*. An error in
        // the first frequency would otherwise look like a second mode.
        for (i, &j) in rows[..n].iter().enumerate() {
            let t = b.axes[peak.axis][j];
            let (sn, cs) = (peak.w * t).sin_cos();
            basis[0][i] = 1.;
            basis[1][i] = sn;
            basis[2][i] = cs;
            basis[3][i] = t * sn;
            basis[4][i] = t * cs;
            for k in 0..d {
                basis[5 + k][i] = b.axes[k][j];
            }
            y[i] = b.y[j];
        }
        let mut rank = 0;
        for j in 0..5 + d {
            let (head, tail) = basis.split_at_mut(j);
            let v = &mut tail[0][..n];
            let size = norm(v);
            for u in &head[..rank] {
                axpy(-dot(&u[..n], v), &u[..n], v);
            }
            let length = norm(v);
            if length < 1e-9 * size || !length.is_normal() {
                continue;
            }
            for v in &mut *v {
                *v /= length;
            }
            axpy(-dot(v, &y[..n]), v, &mut y[..n]);
            if rank != j {
                basis.swap(j, rank);
            }
            rank += 1;
        }
        let yy = dot(&y[..n], &y[..n]);
        if yy < 1e-10 * b.scale * b.scale * n as f64 {
            continue;
        }
        for numerator in 0..=d {
            if numerator == pivot {
                continue;
            }
            let scale = b.widths[pivot] / b.widths.get(numerator).copied().unwrap_or(1.);
            let mut candidate = Mode { numerator, pivot, rate: 0., score: high };
            for speed in [0.3, 0.55, 0.95, 1.7, 3., 5., 8.] {
                let rate = speed * scale;
                for (j, &i) in rows[..n].iter().enumerate() {
                    let v = if numerator == d { 1. } else { b.axes[numerator][i] };
                    (s[j], c[j]) = (rate * v / b.axes[pivot][i]).sin_cos();
                }
                let (s, c) = (&s[..n], &c[..n]);
                let (sy, cy) = (dot(s, &y[..n]), dot(c, &y[..n]));
                let (mut ss, mut sc) = (dot(s, s), dot(s, c));
                let mut cc = n as f64 - ss;
                for q in &basis[..rank] {
                    let (u, v) = (dot(s, &q[..n]), dot(c, &q[..n]));
                    ss -= u * u;
                    cc -= v * v;
                    sc -= u * v;
                }
                if ss * cc - sc * sc < 1e-10 {
                    continue;
                }
                let score = (sy * sy * cc + cy * cy * ss - 2. * sy * cy * sc) / ((ss * cc - sc * sc) * yy);
                if score > candidate.score {
                    candidate.score = score;
                    candidate.rate = rate;
                }
            }
            if candidate.score > high {
                high = candidate.score;
                best = Some(candidate);
            }
        }
    }
    best?.fit(b, peak)
}
