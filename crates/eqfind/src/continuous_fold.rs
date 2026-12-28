use std::f64::consts::{FRAC_PI_2, PI};

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{axpy, dot, eigh_generalized, max_abs, mean, median, norm, solve_pos, std};
use eqfind_core::{Columns, Expr, Mat};

mod plane;

#[derive(Clone, Copy)]
enum Wave {
    Sin,
    NegCos,
}

impl Wave {
    fn crest(self) -> f64 {
        match self {
            Self::Sin => FRAC_PI_2,
            Self::NegCos => PI,
        }
    }

    fn jet(self, phase: f64) -> (f64, f64) {
        let (s, c) = phase.sin_cos();
        match self {
            Self::Sin => (s, phase * c),
            Self::NegCos => (-c, phase * s),
        }
    }

    fn cells(self, z: f64) -> Option<(f64, f64)> {
        if z.abs() >= 0.998 {
            return None;
        }
        let (first, sum) = match self {
            Self::Sin if z > 0.05 => (z.asin(), PI),
            Self::Sin if z < -0.05 => (PI - z.asin(), 3. * PI),
            Self::Sin => return None,
            Self::NegCos => ((-z).acos(), 2. * PI),
        };
        Some((first.ln(), (sum - first).ln()))
    }
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    center: Vec<f64>,
    scale: Vec<f64>,
    affine: Mat,
    design: Mat,
    trend: Vec<f64>,
    signal: Vec<f64>,
    size: f64,
}

struct Seed {
    wave: Wave,
    coef: Vec<f64>,
    score: f64,
    local: bool,
}

fn regress(a: &Mat, b: &[f64]) -> Option<Vec<f64>> {
    solve_pos(&a.gram(), &a.tmatvec(b)).ok()
}

fn envelope(b: &Mat, signal: &[f64], sign: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let weight = |gap: f64| if gap < 0. { 1. } else { 1e-5 };
    let loss = |gap: &[f64]| gap.iter().map(|&g| weight(g) * g * g).sum::<f64>();
    let mut beta = vec![0.; b.cols()];
    let mut gap: Vec<_> = signal.iter().map(|s| -sign * s).collect();
    let mut lhs = Mat::zeros(b.rows(), b.cols());
    let mut rhs = vec![0.; b.rows()];
    for _ in 0..18 {
        for (i, &g) in gap.iter().enumerate() {
            let w = f64::sqrt(weight(g));
            rhs[i] = -w * g;
            for (dst, x) in lhs.row_mut(i).iter_mut().zip(b.row(i)) {
                *dst = w * x;
            }
        }
        let step = regress(&lhs, &rhs)?;
        let delta = b.matvec(&step);
        let cost = loss(&gap);
        let mut rate = 1.;
        loop {
            for ((g, d), next) in gap.iter().zip(&delta).zip(&mut rhs) {
                *next = g + rate * d;
            }
            if loss(&rhs) < cost {
                break;
            }
            rate *= 0.5;
            if rate < 1e-4 {
                return Some((beta, gap));
            }
        }
        axpy(rate, &step, &mut beta);
        let stable = gap.iter().zip(&rhs).all(|(&a, &b)| (a < 0.) == (b < 0.));
        std::mem::swap(&mut gap, &mut rhs);
        if stable {
            break;
        }
    }
    Some((beta, gap))
}

impl<'a> Panel<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let (n, d) = x.shape();
        let m = (d + 1) * (d + 2) / 2;
        if d == 0 || m > 45 || n < 3 * (m + d + 2) {
            return None;
        }
        let mut center = Vec::with_capacity(d);
        let mut scale = Vec::with_capacity(d);
        for j in 0..d {
            let v = x.col(j);
            center.push(mean(&v));
            let s = std(&v);
            if !(s > 0.) {
                return None;
            }
            scale.push(s);
        }
        let affine = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { (x[(i, j - 1)] - center[j - 1]) / scale[j - 1] });
        let trend = regress(&affine, y)?;
        let mut signal = y.to_vec();
        axpy(-1., &affine.matvec(&trend), &mut signal);
        let size = norm(&signal) / (n as f64).sqrt();
        if !(size > 1e-11 * max_abs(y)) {
            return None;
        }
        signal.iter_mut().for_each(|s| *s /= size);
        let mut design = Mat::zeros(n, m);
        for (i, row) in affine.row_iter().enumerate() {
            let dest = design.row_mut(i);
            dest[..=d].copy_from_slice(row);
            let mut k = d + 1;
            for j in 1..=d {
                for h in 1..=j {
                    dest[k] = row[j] * row[h];
                    k += 1;
                }
            }
        }
        Some(Self { x, y, center, scale, affine, design, trend, signal, size })
    }

    fn inverse(&self, wave: Wave, gap: &[f64], amp: f64) -> Option<Vec<f64>> {
        let cells: Vec<_> = gap
            .iter()
            .enumerate()
            .filter_map(|(i, g)| {
                let (first, next) = wave.cells(amp.signum() - g / amp)?;
                Some((i, first, next))
            })
            .collect();
        let m = self.design.cols();
        if cells.len() < 2 * m {
            return None;
        }
        let mut a = Mat::zeros(cells.len(), m);
        let mut b = vec![0.; cells.len()];
        let mut c = vec![0.; m];
        for step in 0..15 {
            for (i, &(j, first, next)) in cells.iter().enumerate() {
                let row = self.design.row(j);
                let p = dot(row, &c);
                let target = if step >= 7 && p > 0.5 * (first + next) { next } else { first };
                let err = p - target;
                let w = match step {
                    0 => 1.,
                    1..=6 => ((if err < 0. { 9. } else { 1. }) / err.abs().max(0.015)).sqrt(),
                    _ if p >= next => 0.,
                    _ => 1. / err.abs().max(0.05).sqrt(),
                };
                for (v, x) in a.row_mut(i).iter_mut().zip(row) {
                    *v = w * x;
                }
                b[i] = w * target;
            }
            let next = regress(&a, &b)?;
            if step >= 8 && c.iter().zip(&next).all(|(a, b)| (a - b).abs() < 1e-8) {
                return Some(next);
            }
            c = next;
        }
        Some(c)
    }

    fn folded(&self, sign: f64, out: &mut Vec<Seed>) -> Option<Expr> {
        let (beta, gap) = envelope(&self.affine, &self.signal, sign)?;
        let width = max_abs(&gap);
        if gap.iter().filter(|&&g| g < 0.05 * width).count() * 14 < gap.len() || median(&gap) < 0.005 * width {
            return None;
        }
        for (wave, amp) in [(Wave::Sin, 0.5 * width), (Wave::Sin, width), (Wave::NegCos, 0.5 * width), (Wave::NegCos, -0.5 * width), (Wave::NegCos, width)] {
            let Some(c) = self.inverse(wave, &gap, amp) else { continue };
            let errors: Vec<_> = self
                .design
                .row_iter()
                .zip(&gap)
                .map(|(row, g)| {
                    let h = wave.jet(dot(row, &c).exp()).0;
                    (amp.abs() - amp * h - g).abs()
                })
                .collect();
            let score = median(&errors);
            if score < 0.45 {
                let mut coef = Vec::with_capacity(beta.len() + 1 + c.len());
                coef.extend(beta.iter().map(|v| sign * v));
                coef[0] -= sign * amp.abs();
                coef.push(sign * amp);
                coef.extend(c);
                let seed = Seed { wave, coef, score, local: true };
                if score < 0.08 {
                    if let Some(law) = self.fit(seed) {
                        return Some(law);
                    }
                } else {
                    out.push(seed);
                }
            }
        }
        self.crest(&self.affine, &gap, sign, out);
        self.crest(&self.design, &gap, sign, out);
        None
    }

    fn crest(&self, frame: &Mat, gap: &[f64], sign: f64, out: &mut Vec<Seed>) {
        let eps = 0.04 * median(gap);
        let w: Vec<_> = gap.iter().map(|g| 1. / (eps + g.max(0.)).sqrt()).collect();
        let a = Mat::from_fn(gap.len(), frame.cols(), |i, j| frame[(i, j)] * w[i]);
        let Ok((eig, vecs)) = eigh_generalized(&a.gram(), &frame.gram()) else { return };
        if eig[0] > 0.93 * eig[1] {
            return;
        }
        let mut ray = vecs.col(0);
        let n = gap.len() as f64;
        ray.iter_mut().for_each(|v| *v *= n.sqrt());
        let q = frame.matvec(&ray);
        let mut h = vec![0.; gap.len()];
        let Ok(projection) = eqfind_core::linalg::cho_factor(&self.affine.gram(), false) else { return };
        for wave in [Wave::Sin, Wave::NegCos] {
            let mut best = 0.75;
            let mut seed = None;
            for rate in [-2., -1., -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1., 2.] {
                let slope = rate / wave.crest();
                for (t, u) in h.iter_mut().zip(&q) {
                    *t = wave.jet(wave.crest() * (slope * u).exp()).0;
                }
                let Ok(mut beta) = eqfind_core::linalg::cho_solve(&projection, &self.affine.tmatvec(&h)) else { continue };
                axpy(-1., &self.affine.matvec(&beta), &mut h);
                let prod = dot(&h, &self.signal);
                let energy = dot(&h, &h);
                let corr = sign * prod / (energy * n).sqrt();
                if corr > best {
                    best = corr;
                    let gain = prod / energy;
                    beta.iter_mut().for_each(|v| *v *= -gain);
                    beta.push(gain);
                    let start = beta.len();
                    beta.extend(ray.iter().map(|u| slope * u));
                    beta.resize(start + self.design.cols(), 0.);
                    beta[start] += wave.crest().ln();
                    seed = Some(Seed { wave, coef: beta, score: (1. - corr * corr).max(0.).sqrt(), local: false });
                }
            }
            out.extend(seed);
        }
    }

    fn fit(&self, mut seed: Seed) -> Option<Expr> {
        let k = self.affine.cols();
        let p = seed.coef.len();
        let n = self.signal.len();
        let mut jac = Mat::zeros(n, p);
        let mut err = vec![0.; n];
        let mut phase = vec![0.; n];
        let mut weights = vec![1.; n];
        let mut scratch = Vec::with_capacity(n);
        let mut damping = 1e-3;
        let mut trial = vec![0.; p];
        let mut full = !seed.local;
        let mut best = f64::INFINITY;
        for step in 0..24 {
            let b = &seed.coef;
            scratch.clear();
            for (i, row) in self.design.row_iter().enumerate() {
                let t = dot(row, &b[k + 1..]).exp();
                let (h, dh) = seed.wave.jet(t);
                phase[i] = t;
                err[i] = self.signal[i] - dot(&b[..k], &row[..k]) - b[k] * h;
                if t < 2. * seed.wave.crest() {
                    scratch.push(err[i].abs());
                }
                let j = jac.row_mut(i);
                j[..k].copy_from_slice(&row[..k]);
                j[k] = h;
                for (entry, &x) in j[k + 1..].iter_mut().zip(row) {
                    *entry = b[k] * dh * x;
                }
            }
            let rms = norm(&err) / (n as f64).sqrt();
            if rms < 3e-15 || (rms < 1e-12 && step >= 20) {
                return self.decode(&seed);
            }
            if !full {
                if scratch.len() < p {
                    return None;
                }
                let radius = 1.4 * median(&scratch);
                full = radius < 1e-6;
                if !full {
                    for i in 0..n {
                        let r = phase[i] / seed.wave.crest();
                        weights[i] = (radius / err[i].abs()).min(1.) / (1. + r.powi(4)).sqrt();
                    }
                }
            }
            if !full {
                for (i, &w) in weights.iter().enumerate() {
                    jac.row_mut(i).iter_mut().for_each(|v| *v *= w);
                    err[i] *= w;
                }
            }
            let loss = dot(&err, &err);
            if step >= 6 && rms > 0.02 && loss > 0.998 * best {
                return None;
            }
            best = best.min(loss);
            let mut gram = jac.gram();
            let rhs = jac.tmatvec(&err);
            let diag: Vec<_> = (0..p).map(|i| gram[(i, i)]).collect();
            loop {
                for i in 0..p {
                    gram[(i, i)] = diag[i] * (1. + damping);
                }
                let delta = solve_pos(&gram, &rhs).ok()?;
                for ((v, x), dx) in trial.iter_mut().zip(b).zip(delta) {
                    *v = x + dx;
                }
                let mut cost = 0.;
                for (i, row) in self.design.row_iter().enumerate() {
                    let h = seed.wave.jet(dot(row, &trial[k + 1..]).exp()).0;
                    let e = self.signal[i] - dot(&trial[..k], &row[..k]) - trial[k] * h;
                    cost += (if full { e } else { e * weights[i] }).powi(2);
                    if cost >= loss {
                        break;
                    }
                }
                if cost < loss {
                    std::mem::swap(&mut trial, &mut seed.coef);
                    damping = (0.2 * damping).max(1e-13);
                    break;
                }
                damping *= 10.;
                if damping > 1e4 {
                    return if rms < 1e-12 { self.decode(&seed) } else { None };
                }
            }
        }
        None
    }

    fn polynomial(&self, c: &[f64]) -> Expr {
        let d = self.x.cols();
        let mut terms = Vec::new();
        let mut linear = c[1..=d].to_vec();
        let mut bias = c[0];
        let cutoff = 2e-13 * max_abs(c);
        if c.len() > d + 1 {
            let mut k = d + 1;
            for j in 0..d {
                for h in 0..=j {
                    let a = c[k];
                    k += 1;
                    if a.abs() <= cutoff {
                        continue;
                    }
                    let w = a / self.scale[j] / self.scale[h];
                    terms.push(Expr::float(w) * Expr::sym(j) * Expr::sym(h));
                    linear[j] -= a * self.center[h] / self.scale[h];
                    linear[h] -= a * self.center[j] / self.scale[j];
                    bias -= w * self.center[h] * self.center[j];
                }
            }
        }
        for (j, a) in linear.into_iter().enumerate() {
            if a.abs() > cutoff {
                let w = a / self.scale[j];
                terms.push(Expr::float(w) * Expr::sym(j));
                bias -= w * self.center[j];
            }
        }
        if bias.abs() > cutoff {
            terms.push(Expr::float(bias));
        }
        Expr::sum(terms)
    }

    fn decode(&self, seed: &Seed) -> Option<Expr> {
        let k = self.affine.cols();
        let mut trend = self.trend.clone();
        axpy(self.size, &seed.coef[..k], &mut trend);
        let p = self.polynomial(&seed.coef[k + 1..]).exp();
        let gain = self.size * seed.coef[k];
        let law = self.polynomial(&trend)
            + match seed.wave {
                Wave::Sin => Expr::float(gain) * p.sin(),
                Wave::NegCos => Expr::float(-gain) * p.cos(),
            };
        self.checked(law)
    }

    fn checked(&self, law: Expr) -> Option<Expr> {
        let pred = predict(&law, &Columns::new(self.x))?;
        let floor = 1e-12 * median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        (fvu(&pred, self.y)? < 1e-22 && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + floor)).then_some(law)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let panel = Panel::new(x, y)?;
    let mut seeds = Vec::new();
    for sign in [1., -1.] {
        if let Some(law) = panel.folded(sign, &mut seeds) {
            return Some(law);
        }
    }
    seeds.sort_by(|a, b| a.score.total_cmp(&b.score));
    seeds.into_iter().find_map(|s| panel.fit(s)).or_else(|| panel.plane())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn signed_folds_continue_on_new_ranges() {
        for (d, law) in [
            (1, "1.5*x0+0.12-0.61*sin(exp(-0.15+2.25*x0))"),
            (3, "0.91*x2+1.12*cos(exp(0.78+2.42*x0*x1-1.08*x2+0.36*x1*x1))"),
            (3, "0.76*x1-1.6*x0+0.29-1.82*sin(exp(0.21+2.7*x2*x0-1.18*x1+0.73*x0*x0))"),
            (5, "-0.18+0.64*x4+0.57*sin(exp(0.32-0.48*x4*x2+0.76*x0*x3-0.39*x2+0.25*x1*x1))"),
            (2, "2.03*x0+0.85-0.46*cos(exp(0.74-0.51*x1+0.42*x0*x1))"),
            (4, "0.68*x0-0.8*x3+0.93+1.29*sin(1.42*x2+0.37*x1-0.29*x0*x3-0.35)-0.94*exp(0.82*x3-0.32*x0+0.19*x1*x2)"),
        ] {
            let truth = parse(law).unwrap();
            let x = Mat::from_vec(128, d, Generator::new(634).uniform_vec(-1.1, 0.97, 128 * d));
            let y = Columns::new(&x).eval(&truth);
            let recovered = propose(&x, &y).unwrap_or_else(|| panic!("missed {law}"));
            let fresh = Columns::new(&Mat::from_vec(96, d, Generator::new(945).uniform_vec(-1.17, 1.21, 96 * d)));
            assert!(fvu(&fresh.eval(&recovered), &fresh.eval(&truth)).unwrap() < 1e-20, "{recovered}");
        }
    }

    #[test]
    fn permuting_and_rescaling_axes_preserves_the_fast_tail() {
        let x = Mat::from_vec(128, 3, Generator::new(709).uniform_vec(-1., 1., 384));
        let truth = parse("0.29-0.66*x1+1.38*sin(exp(-0.06+2.35*x0*x1-1.42*x2+0.39*x0))").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let shifted = |m: &Mat| {
            Mat::from_fn(m.rows(), 3, |i, j| match j {
                0 => 2. * m[(i, 2)] + 1.3,
                1 => 0.1 * m[(i, 0)] - 0.09,
                _ => -5. * m[(i, 1)],
            })
        };
        let law = propose(&shifted(&x), &y).expect("permuted clock");
        let fresh = Mat::from_vec(96, 3, Generator::new(387).uniform_vec(-1.07, 1.15, 288));
        let pred = Columns::new(&shifted(&fresh)).eval(&law);
        assert!(fvu(&pred, &Columns::new(&fresh).eval(&truth)).unwrap() < 1e-20, "{law}");
    }

    #[test]
    fn one_wrong_winding_cannot_be_trimmed_from_the_final_fit() {
        let x = Mat::from_vec(128, 2, Generator::new(33).uniform_vec(-1., 1., 256));
        let truth = parse("0.24*x0-0.7*sin(exp(1.1*x1-1.3*x0+0.65*x1*x1))").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        y[51] += 1e-4;
        assert!(propose(&x, &y).is_none());
    }
}
