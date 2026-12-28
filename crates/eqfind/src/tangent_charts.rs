use std::f64::consts::PI;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, max_abs, mean, median, norm, ptp, qr};
use eqfind_core::{Columns, Expr, Mat};

struct Panel<'a> {
    cols: Columns,
    y: &'a [f64],
    size: f64,
}

fn scale(y: &[f64]) -> f64 {
    median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>())
}

fn wrap(a: f64) -> f64 {
    a - PI * (a / PI).round()
}

impl Panel<'_> {
    fn accept(&self, law: Expr) -> Option<Expr> {
        let pred = predict(&law, &self.cols)?;
        (fvu(&pred, self.y)? <= 1e-22 && pred.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * self.size.min(1.))).then_some(law)
    }

    fn logarithms(&self) -> Option<Expr> {
        let n = self.y.len();
        let d = self.cols.dimension();
        for i in 0..d {
            let x = self.cols.col(i);
            if x.contains(&0.) {
                continue;
            }
            for j in 0..d {
                if i == j {
                    continue;
                }
                let z = self.cols.col(j);
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for (&u, &v) in x.iter().zip(z) {
                    let k = usize::from(u > 0.);
                    lo[k] = lo[k].min(v);
                    hi[k] = hi[k].max(v);
                }
                for k in 0..2 {
                    let (l, h) = (hi[k], lo[1 - k]);
                    if !(l.is_finite() && h.is_finite() && l < h) {
                        continue;
                    }
                    let mut root = (l + h) * 0.5;
                    let t: Vec<_> = x.iter().zip(z).map(|(&u, &v)| (u * (v - root)).abs().ln()).collect();
                    let phasor: Vec<_> = self.y.iter().map(|&y| (2. * (y / self.size).atan()).sin_cos()).collect();
                    let mut best = (0.45 * n as f64).powi(2);
                    let (mut w, mut b) = (0., 0.);
                    let step = 1. / ptp(&t);
                    for m in -96..=96 {
                        if m == 0 {
                            continue;
                        }
                        let rate = step * f64::from(m);
                        let (mut re, mut im) = (0., 0.);
                        for (&u, &(s, c)) in t.iter().zip(&phasor) {
                            let (p, q) = (2. * rate * u).sin_cos();
                            re += c * q + s * p;
                            im += s * q - c * p;
                        }
                        if re * re + im * im > best {
                            best = re * re + im * im;
                            (w, b) = (rate, 0.5 * im.atan2(re));
                        }
                    }
                    if w == 0. {
                        continue;
                    }
                    let margin = (h - l) * (1. + w.abs());
                    let rows: Vec<_> = (0..n).filter(|&r| (z[r] - root).abs() > margin).collect();
                    if rows.len() < 8 {
                        continue;
                    }
                    let mut amp = self.size;
                    let mut jac = Mat::zeros(rows.len(), 4);
                    let mut rhs = vec![0.; rows.len()];
                    for _ in 0..16 {
                        for (row, &r) in rows.iter().enumerate() {
                            let a = z[r] - root;
                            let v = (x[r] * a).abs().ln();
                            let y = self.y[r] / amp;
                            rhs[row] = wrap(y.atan() - (w * v + b));
                            jac.row_mut(row).copy_from_slice(&[y / (1. + y * y), v, 1., -w / a]);
                        }
                        if max_abs(&rhs) < 1e-13 {
                            let arg = Expr::sym(i) * (Expr::sym(j) - constant(root));
                            let arg = if k == 0 { arg } else { -arg };
                            let bias = if wrap(b).abs() < 1e-13 { 0. } else { wrap(b) };
                            let wave = (constant(w) * arg.log() + constant(bias)).tan();
                            if let Some(law) = self.accept(constant(amp) * wave) {
                                return Some(law);
                            }
                            break;
                        }
                        let Ok(fit) = lstsq_gelsy(&jac, &rhs, Some(1e-13)) else { break };
                        let s = &fit.x;
                        amp *= s[0].exp();
                        w += s[1];
                        b += s[2];
                        root += s[3].clamp(0.8 * (l - root), 0.8 * (h - root));
                    }
                }
            }
        }
        None
    }
}

struct Chart {
    numerator: Option<usize>,
    z: Vec<f64>,
    weight: Vec<f64>,
    signature: Vec<f64>,
}

impl Chart {
    fn new(numerator: Option<usize>, z: Vec<f64>, q: &Mat) -> Option<Self> {
        let floor = 1e-14 * max_abs(&z);
        let mut r = z.clone();
        let mut clipped = vec![0.; z.len()];
        let mut s = 0.;
        for iter in 0..=7 {
            for (p, t) in clipped.iter_mut().zip(&r) {
                *p = t.abs();
            }
            s = *clipped.select_nth_unstable_by(r.len() / 2, f64::total_cmp).1;
            if !(s > floor && s.is_finite()) {
                return None;
            }
            if iter == 7 {
                break;
            }
            let cap = if iter == 0 { 5. * s } else { 2. * s };
            for (p, t) in clipped.iter_mut().zip(&r) {
                *p = t.clamp(-cap, cap);
            }
            for v in q.row_iter() {
                axpy(-dot(v, &clipped), v, &mut r);
            }
        }
        let weight: Vec<_> = r.into_iter().map(|t| (1. + (t / s).powi(2)).sqrt().recip()).collect();
        let mut signature: Vec<_> = weight.iter().map(|t| t * t).collect();
        let center = mean(&signature);
        signature.iter_mut().for_each(|t| *t -= center);
        let size = norm(&signature);
        if size < 1e-6 {
            return None;
        }
        signature.iter_mut().for_each(|t| *t /= size);
        Some(Self { numerator, z, weight, signature })
    }
}

struct Space<'a> {
    panel: Panel<'a>,
    poly: Mat,
    terms: Vec<Expr>,
    charts: Vec<Chart>,
}

#[derive(Clone, Copy)]
struct Seed {
    rate: f64,
    bias: f64,
    chart: usize,
    score: f64,
}

impl Space<'_> {
    fn peaks(&self, t: &[f64]) -> Vec<Seed> {
        let n = t.len();
        let span = ptp(t);
        if !(span > 0. && span.is_finite()) {
            return Vec::new();
        }
        let mut s = vec![0.; n];
        let mut c = vec![1.; n];
        let mut seeds: Vec<Seed> = Vec::new();
        let step = span.recip();
        const BINS: i32 = 120;
        let floor = |count: usize| (2. * (f64::from(BINS) * count as f64 / 0.001).ln() / n as f64).max(0.15);
        let direct = floor(1);
        let inverse = floor(self.charts.len());
        let delta: Vec<_> = t.iter().map(|u| (2. * step * u).sin_cos()).collect();
        for k in 1..=BINS {
            for (i, &(p, q)) in delta.iter().enumerate() {
                (s[i], c[i]) = (s[i] * q + c[i] * p, c[i] * q - s[i] * p);
            }
            if k < 3 {
                continue;
            }
            for (chart, z) in self.charts.iter().enumerate() {
                let a = dot(&z.signature, &c);
                let b = dot(&z.signature, &s);
                let score = (a * a + b * b) * (2. / n as f64);
                let threshold = if k < 7 {
                    0.52
                } else if z.numerator.is_none() {
                    direct
                } else {
                    inverse
                };
                if score > threshold {
                    let seed = Seed { chart, rate: f64::from(k) * step, bias: 0.5 * (-b).atan2(a), score };
                    if let Some(old) = seeds.iter_mut().find(|p| p.chart == chart) {
                        if score > old.score {
                            *old = seed;
                        }
                    } else {
                        seeds.push(seed);
                    }
                }
            }
        }
        seeds.sort_unstable_by(|a, b| {
            let reciprocal = |s: &Seed| self.charts[s.chart].numerator.is_some();
            reciprocal(a).cmp(&reciprocal(b)).then_with(|| b.score.total_cmp(&a.score))
        });
        seeds
    }

    fn fit(&self, rows: &[usize], t: &[f64], seed: &mut Seed, support: &[usize], shift: bool, polish: bool) -> Option<Vec<f64>> {
        let z = &self.charts[seed.chart];
        let n = rows.len();
        let p = self.poly.cols();
        let k = support.len();
        let mut jac = Mat::zeros(n, k + 1 + usize::from(shift));
        let mut beta = vec![0.; k];
        let mut rhs = vec![0.; n];
        let mut scale = 0.;
        let mut initial = 0.;
        for iter in 0..16 {
            let mut error = 0.;
            for (r, &i) in rows.iter().enumerate() {
                let (s, c) = (seed.rate * t[i] + seed.bias).sin_cos();
                let wt = if polish { 1. } else { z.weight[i] };
                let row = jac.row_mut(r);
                let mut diff = z.z[i];
                let mut amp = 0.;
                for (j, &h) in support.iter().enumerate() {
                    let x = self.poly[(i, h % p)];
                    if h < p {
                        row[j] = wt * c * x;
                        diff -= beta[j] * x;
                    } else {
                        row[j] = wt * s * x;
                        amp += beta[j] * x;
                    }
                }
                let d = if iter == 0 { 0. } else { wt * (diff * s + amp * c) };
                row[k] = d * t[i];
                if shift {
                    row[k + 1] = d;
                }
                rhs[r] = wt * (diff * c - amp * s);
                error += rhs[r] * rhs[r];
            }
            if iter == 0 {
                scale = error;
            } else if iter == 1 {
                initial = error;
            } else if n == t.len() && iter == 4 && error > 0.2 * initial && error > 1e-20 * scale {
                return None;
            }
            let fit = lstsq_gelsy(&jac, &rhs, Some(1e-14)).ok()?;
            axpy(1., &fit.x[..k], &mut beta);
            if iter > 0 {
                let dw = fit.x[k];
                let db = if shift { fit.x[k + 1] } else { 0. };
                seed.rate += dw;
                seed.bias += db;
                if dw.abs() < 5e-16 * seed.rate.abs() && db.abs() < 5e-16 {
                    return (error < 1e-18 * scale).then_some(beta);
                }
            }
        }
        (dot(&rhs, &rhs) < 1e-20 * scale).then_some(beta)
    }

    fn recover(&self, rows: &[usize], t: &[f64], phase: &Expr, mut seed: Seed) -> Option<Expr> {
        let p = self.poly.cols();
        let smooth = rows.len() < t.len();
        let amplitude = if smooth {
            1
        } else if rows.len() >= 4 * p {
            p
        } else {
            self.panel.cols.dimension() + 1
        };
        let mut support: Vec<_> = (0..p + amplitude).collect();
        let beta = self.fit(rows, t, &mut seed, &support, true, false)?;
        let scales = self.poly.col_norms();
        let size: Vec<_> = beta.iter().enumerate().map(|(j, b)| b.abs() * scales[j % p]).collect();
        let cut = 1e-9 * max_abs(&size);
        support.retain(|&j| size[j] > cut);
        if *support.last()? < p {
            return None;
        }
        seed.bias = wrap(seed.bias);
        let shift = seed.bias.abs() > 1e-10;
        if !shift {
            seed.bias = 0.;
        }
        let all;
        let rows = if smooth {
            all = (0..t.len()).collect::<Vec<_>>();
            &all
        } else {
            rows
        };
        let beta = self.fit(rows, t, &mut seed, &support, shift, true)?;
        let z = &self.charts[seed.chart];
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let wave = (number(seed.rate) * phase + number(seed.bias)).tan();
            let part = |amp| Expr::sum(support.iter().zip(&beta).filter(|(j, _)| (**j >= p) == amp).map(|(&j, &b)| number(b) * &self.terms[j % p]));
            let value = part(false) + part(true) * wave;
            let law = if let Some(j) = z.numerator { &self.terms[j] / value } else { value };
            if let Some(answer) = self.panel.accept(law) {
                return Some(answer);
            }
        }
        None
    }

    fn central(&self, phase: &Expr) -> Option<Expr> {
        let t = predict(phase, &self.panel.cols)?;
        let p = self.poly.cols();
        let mut rows: Vec<_> = (0..t.len()).collect();
        let m = 2 * t.len() / 3;
        rows.select_nth_unstable_by(m, |&i, &j| t[i].abs().total_cmp(&t[j].abs()));
        let width = t[rows[m]].abs();
        if width == 0. {
            return None;
        }
        rows.truncate(m);
        let axis = self.terms[1..=self.panel.cols.dimension()].contains(phase);
        let a = Mat::from_fn(m, p + 1, |r, j| {
            let i = rows[r];
            if j < p {
                self.poly[(i, j)]
            } else if axis {
                t[i].powi(3)
            } else {
                t[i]
            }
        });
        let q = qr(&a).0.t();
        let mut r = vec![0.; m];
        for (chart, z) in self.charts.iter().enumerate() {
            for (v, &i) in r.iter_mut().zip(&rows) {
                *v = z.z[i];
            }
            for u in q.row_iter().take(p) {
                axpy(-dot(u, &r), u, &mut r);
            }
            if dot(q.row(p), &r).powi(2) > 0.99 * dot(&r, &r) {
                let seed = Seed { rate: 0.6 / width, bias: 0., chart, score: 0. };
                if let Some(law) = self.recover(&rows, &t, phase, seed) {
                    return Some(law);
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(1..=5).contains(&d) || n < 48 || y.len() != n || !x.is_finite() {
        return None;
    }
    let panel = Panel { cols: Columns::new(x), y, size: scale(y) };
    if !(panel.size > 0. && panel.size.is_finite()) {
        return None;
    }
    if y.contains(&0.) {
        let rows: Vec<_> = (0..n).filter(|&i| y[i] != 0.).collect();
        let fit = propose(&x.select_rows(&rows), &rows.iter().map(|&i| y[i]).collect::<Vec<_>>())?;
        return panel.accept(fit);
    }
    if let Some(law) = panel.logarithms() {
        return Some(law);
    }
    let axes = Expr::inputs(d);
    let mut terms = vec![Expr::one()];
    terms.extend(axes.iter().cloned());
    for (i, u) in axes.iter().enumerate() {
        for v in &axes[..=i] {
            terms.push(u * v);
        }
    }
    let mut poly = Mat::zeros(n, terms.len());
    for (j, term) in terms.iter().enumerate() {
        poly.set_col(j, &predict(term, &panel.cols)?);
    }
    let q = qr(&poly).0.t();
    let mut charts = Vec::new();
    if let Some(chart) = Chart::new(None, y.to_vec(), &q) {
        charts.push(chart);
    }
    for j in 0..terms.len() {
        let z = y.iter().enumerate().map(|(i, v)| poly[(i, j)] / v).collect();
        if let Some(chart) = Chart::new(Some(j), z, &q) {
            charts.push(chart);
        }
    }
    let space = Space { panel, poly, terms, charts };
    let rows: Vec<_> = (0..n).collect();
    for (j, phase) in axes.iter().enumerate() {
        let t = space.panel.cols.col(j);
        for seed in space.peaks(t).into_iter().take(2) {
            if let Some(law) = space.recover(&rows, t, phase, seed) {
                return Some(law);
            }
        }
    }
    for (j, denominator) in axes.iter().enumerate() {
        if let Some(law) = space.central(denominator).or_else(|| space.central(&denominator.powi(-1))) {
            return Some(law);
        }
        for (i, numerator) in axes.iter().enumerate() {
            if i == j {
                continue;
            }
            let t = numerator / denominator;
            if let Some(law) = space.central(&t) {
                return Some(law);
            }
            for (k, factor) in axes[..j].iter().enumerate() {
                if i != k
                    && let Some(law) = space.central(&(&t / factor))
                {
                    return Some(law);
                }
            }
        }
    }
    for j in (d + 1)..space.terms.len() {
        let t: Vec<_> = space.poly.col_iter(j).collect();
        for seed in space.peaks(&t).into_iter().take(2) {
            if let Some(law) = space.recover(&rows, &t, &space.terms[j], seed) {
                return Some(law);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(d: usize, seed: u64) -> Mat {
        Mat::from_vec(128, d, Generator::new(seed).uniform_vec(-7., 7., 128 * d))
    }

    fn extrapolate(train: &Mat, test: &Mat, law: &str) {
        let truth = parse(law).unwrap();
        let y = Columns::new(train).eval(&truth);
        let e = propose(train, &y).unwrap_or_else(|| panic!("lost {law}"));
        let c = Columns::new(test);
        let error = fvu(&c.eval(&e), &c.eval(&truth)).unwrap();
        assert!(error < 1e-21, "{law} -> {e}, FVU {error}");
    }

    #[test]
    fn modulated_and_reciprocal_charts_share_a_frequency_search() {
        for (d, law) in [
            (1, "-1.42+3.68*tan(2.837*x0-0.8)"),
            (2, "2*x1+0.3*tan(0.0543*x0+0.143)"),
            (3, "0.97*x1*x2+0.86*x0-11.2*tan(4.971*x0+0.57)"),
            (3, "-2.37*x2*x1/(x2**2-3*x1+0.807*tan(1.957*x0-0.19))"),
            (4, "x3/((x1+2.76*tan(2.432*x0+0.4))*(x2-0.45*x3))"),
            (3, "(3.2*x0-0.85*x1*x2)*tan(0.527*x0*x1-1.15)+1.08*x2"),
            (3, "3.56*x0-0.74*tan(0.24*x1/(x2*x0))"),
            (3, "1.96*x2-0.893*tan(0.278*x0/(x1*x2)+0.4)"),
        ] {
            extrapolate(&draw(d, 573), &draw(d, 7749), law);
        }
    }

    #[test]
    fn log_phase_recovers_an_unknown_root_and_both_orientations() {
        for sign in [-1., 1.] {
            let sample = |seed| {
                let mut x = draw(3, seed);
                for i in 0..x.rows() {
                    x[(i, 2)] = sign * x[(i, 2)].abs().copysign(x[(i, 0)] + 1.417);
                }
                x
            };
            let law = format!("-2.74*tan(3.721*log({sign}*x2*(x0+1.417))+0.324)");
            extrapolate(&sample(841), &sample(847), &law);
        }
    }

    #[test]
    fn numerator_zeros_are_checked_in_original_units() {
        let mut x = draw(2, 954);
        x[(0, 0)] = 0.;
        let law = "x0/(2.91*x0-0.815*tan(3.42*x1))";
        extrapolate(&x, &draw(2, 181), law);
        let mut y = Columns::new(&x).eval(&parse(law).unwrap());
        y[127] = -y[127];
        assert!(propose(&x, &y).is_none());
    }
}
