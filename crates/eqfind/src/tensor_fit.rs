use std::f64::consts::PI;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, lstsq, lstsq_gelsy, max_abs, norm, ptp, qr};
use eqfind_core::{Columns, Expr, Mat};

use crate::descent::screen::misses;

#[derive(Clone, Copy)]
enum Arg {
    Axis(usize),
    Product(usize, usize),
    Sum(usize, usize, i64),
}

impl Arg {
    fn expr(self) -> Expr {
        match self {
            Self::Axis(i) => Expr::sym(i),
            Self::Product(i, j) => Expr::sym(i) * Expr::sym(j),
            Self::Sum(i, j, s) => Expr::sym(i) + s * &Expr::sym(j),
        }
    }

    fn eval(self, row: &[f64]) -> f64 {
        match self {
            Self::Axis(i) => row[i],
            Self::Product(i, j) => row[i] * row[j],
            Self::Sum(i, j, s) => row[i] + s as f64 * row[j],
        }
    }
}

struct Factor {
    arg: Arg,
    peak: f64,
    t: Vec<f64>,
    wave: bool,
    rate: f64,
    merit: f64,
}

impl Factor {
    fn width(&self) -> usize {
        if self.wave { 3 } else { 2 }
    }

    fn eval(&self, i: usize, rate: f64) -> ([f64; 3], [f64; 3]) {
        let t = self.t[i];
        if self.wave {
            let (s, c) = (rate * t).sin_cos();
            ([1., s, c], [0., t * c, -t * s])
        } else {
            let e = (rate * t).exp();
            ([1., e, 0.], [0., t * e, 0.])
        }
    }

    fn terms(&self, rate: f64) -> Vec<Expr> {
        let u = constant(rate / self.peak) * self.arg.expr();
        if self.wave { vec![Expr::one(), u.sin(), u.cos()] } else { vec![Expr::one(), u.exp()] }
    }
}

fn reject(v: &mut [f64], q: &Mat) {
    for row in q.row_iter() {
        axpy(-dot(v, row), row, v);
    }
}

fn candidates(x: &Mat, signal: &[f64], q: &Mat) -> Vec<Factor> {
    let mut args = Vec::new();
    for i in 0..x.cols() {
        args.push(Arg::Axis(i));
        args.push(Arg::Product(i, i));
        for j in 0..i {
            args.extend([Arg::Product(i, j), Arg::Sum(i, j, 1), Arg::Sum(i, j, -1)]);
        }
    }
    let mut energy: Vec<_> = signal.iter().map(|t| t * t).collect();
    reject(&mut energy, q);
    let amplitude = norm(&energy);
    if amplitude > 1e-14 {
        for t in &mut energy {
            *t /= amplitude;
        }
    }
    let mut out = Vec::new();
    let (mut f, mut g) = (vec![0.; x.rows()], vec![0.; x.rows()]);
    for arg in args {
        let mut t: Vec<_> = x.row_iter().map(|row| arg.eval(row)).collect();
        let peak = max_abs(&t);
        if !peak.is_finite() || peak < 1e-12 {
            continue;
        }
        t.iter_mut().for_each(|v| *v /= peak);
        let span = ptp(&t);
        if span < 0.05 {
            continue;
        }
        for wave in [true, false] {
            let mut merit = 0.;
            let mut rate = 0.;
            let steps = if wave { 20 } else { 8 };
            let turn: Vec<_> = if wave { t.iter().map(|u| (PI / span * u).sin_cos()).collect() } else { Vec::new() };
            let mut phase = vec![(0., 1.); turn.len()];
            for k in 0..steps {
                let a = if wave { (k + 1) as f64 * PI / span } else { [-8., -3.5, -1.5, -0.5, 0.5, 1.5, 3.5, 8.][k] };
                if wave {
                    for (((s, c), (sin, cos)), (f, g)) in phase.iter_mut().zip(&turn).zip(f.iter_mut().zip(&mut g)) {
                        (*s, *c) = (*s * cos + *c * sin, *c * cos - *s * sin);
                        (*f, *g) = (*s, *c);
                    }
                } else {
                    f.iter_mut().zip(&t).for_each(|(f, u)| *f = (a * u).exp());
                }
                reject(&mut f, q);
                let ff = dot(&f, &f);
                if ff < 1e-18 {
                    continue;
                }
                let mut score = dot(&f, signal).powi(2) / ff;
                if wave {
                    let mut harmonic = dot(&f, &energy).powi(2) / ff;
                    reject(&mut g, q);
                    axpy(-dot(&g, &f) / ff, &f, &mut g);
                    let gg = dot(&g, &g);
                    if gg > 1e-18 {
                        score += dot(&g, signal).powi(2) / gg;
                        harmonic += dot(&g, &energy).powi(2) / gg;
                    }
                    if harmonic * 0.8 > merit + 1e-12 {
                        (merit, rate) = (harmonic * 0.8, a / 2.);
                    }
                }
                if score > merit + 1e-12 {
                    (merit, rate) = (score, a);
                }
            }
            if merit > 0.035 {
                out.push(Factor { arg, peak, t: t.clone(), wave, rate, merit });
            }
        }
    }
    out.sort_by(|a, b| b.merit.total_cmp(&a.merit));
    out.truncate(12);
    out
}

struct Product<'a> {
    x: &'a Mat,
    y: &'a [f64],
    f: &'a Factor,
    g: &'a Factor,
}

impl Product<'_> {
    fn design(&self, rates: [f64; 2], rows: usize) -> Mat {
        let (m, n) = (self.f.width(), self.g.width());
        let mut a = Mat::zeros(rows, m * n + self.x.cols());
        for i in 0..rows {
            let (f, g) = (self.f.eval(i, rates[0]).0, self.g.eval(i, rates[1]).0);
            let row = a.row_mut(i);
            for j in 0..m {
                for k in 0..n {
                    row[j * n + k] = f[j] * g[k];
                }
            }
            row[m * n..].copy_from_slice(self.x.row(i));
        }
        a
    }

    fn slopes(&self, rates: [f64; 2], weights: &[f64], jac: &mut Mat) {
        let (m, n) = (self.f.width(), self.g.width());
        for i in 0..jac.rows() {
            let (f, df) = self.f.eval(i, rates[0]);
            let (g, dg) = self.g.eval(i, rates[1]);
            let (mut u, mut v) = (0., 0.);
            for j in 0..m {
                for k in 0..n {
                    let b = weights[j * n + k];
                    u += b * df[j] * g[k];
                    v += b * f[j] * dg[k];
                }
            }
            let p = jac.cols() - 2;
            jac[(i, p)] = u;
            jac[(i, p + 1)] = v;
        }
    }

    fn decode(&self, rates: [f64; 2], weights: &[f64], norms: &[f64]) -> Option<Expr> {
        let (f, g) = (self.f.terms(rates[0]), self.g.terms(rates[1]));
        let threshold = norm(self.y) * 1e-12;
        let mut active = [false; 2];
        let mut terms = Vec::new();
        for (i, (&b, &size)) in weights.iter().zip(norms).enumerate() {
            if b.abs() * size <= threshold {
                continue;
            }
            let atom = if i < f.len() * g.len() {
                let (j, k) = (i / g.len(), i % g.len());
                active[0] |= j > 0;
                active[1] |= k > 0;
                &f[j] * &g[k]
            } else {
                Expr::sym(i - f.len() * g.len())
            };
            terms.push(constant(b) * atom);
        }
        if !active.iter().all(|v| *v) {
            return None;
        }
        let expr = Expr::sum(terms);
        let pred = predict(&expr, &Columns::new(self.x))?;
        (fvu(&pred, self.y)? < 1e-22).then_some(expr)
    }

    fn fit(&self, initial: [f64; 2], size: f64) -> Option<Expr> {
        let mut rates = initial;
        let mut bound = f64::INFINITY;
        let mut center = rates;
        let mut radius = 1.5;
        for _ in 0..18 {
            let design = self.design(rates, self.y.len());
            let mut retreat = || {
                for j in 0..2 {
                    rates[j] = 0.5 * (center[j] + rates[j]);
                }
                radius *= 0.5;
            };
            if bound.is_finite() && misses(&design, self.y, bound.max(1e-12 * size)) {
                retreat();
                continue;
            }
            let fit = lstsq(&design, self.y, Some(1e-12)).ok()?;
            if fit.rank < design.cols() {
                return None;
            }
            let mut residual = design.matvec(&fit.x);
            for (p, t) in residual.iter_mut().zip(self.y) {
                *p = t - *p;
            }
            let loss = norm(&residual);
            if loss <= 1e-12 * size {
                return self.decode(rates, &fit.x, &design.col_norms());
            }
            if loss >= bound {
                retreat();
                continue;
            }
            if loss > 0.99999 * bound && loss > 1e-5 * size {
                return None;
            }
            bound = loss;
            center = rates;
            let p = design.cols();
            let mut jac = Mat::zeros(design.rows(), p + 2);
            for (i, row) in design.row_iter().enumerate() {
                jac.row_mut(i)[..p].copy_from_slice(row);
            }
            self.slopes(rates, &fit.x, &mut jac);
            let step = lstsq_gelsy(&jac, &residual, Some(1e-11)).ok()?;
            if step.rank < p + 2 {
                return None;
            }
            let divisor = (max_abs(&step.x[p..]) / radius).max(1.);
            for j in 0..2 {
                rates[j] += step.x[p + j] / divisor;
            }
            if rates.iter().any(|a| !a.is_finite() || a.abs() > 1000.) {
                return None;
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let q = qr(&Mat::from_fn(x.rows(), x.cols() + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] })).0.t();
    let mut signal = y.to_vec();
    reject(&mut signal, &q);
    let size = norm(&signal);
    if !(size > 1e-10 * norm(y)) {
        return None;
    }
    signal.iter_mut().for_each(|t| *t /= size);
    let args = candidates(x, &signal, &q);
    if args.len() < 2 || args[0].merit < 0.2 {
        return None;
    }
    let mut shortlist = Vec::new();
    let score = |model: &Product<'_>, rates, n, bound| {
        let a = model.design(rates, n);
        if misses(&a, &y[..n], bound) {
            return f64::INFINITY;
        }
        let Ok(fit) = lstsq_gelsy(&a, &y[..n], Some(1e-11)) else { return f64::INFINITY };
        a.row_iter().zip(y).map(|(row, t)| (dot(row, &fit.x) - t).powi(2)).sum::<f64>().sqrt()
    };
    let n = 64.min(y.len());
    let threshold = 0.46 * norm(&signal[..n]) * size;
    for (i, f) in args.iter().take(4).enumerate() {
        for g in &args[i + 1..] {
            let model = Product { x, y, f, g };
            let rates = [f.rate, g.rate];
            let loss = score(&model, rates, n, threshold);
            if loss < threshold {
                shortlist.push((loss, model, rates));
            }
        }
    }
    shortlist.sort_by(|a, b| a.0.total_cmp(&b.0));
    shortlist.truncate(4);
    for (loss, model, rates) in &mut shortlist {
        for (j, arg) in [model.f, model.g].into_iter().enumerate() {
            if !arg.wave {
                continue;
            }
            let step = PI / ptp(&arg.t);
            for offset in [-step, step] {
                let mut trial = *rates;
                trial[j] = arg.rate + offset;
                if trial[j] <= 0. {
                    continue;
                }
                let next = score(model, trial, n, *loss);
                if next < *loss {
                    *loss = next;
                    *rates = trial;
                }
            }
        }
    }
    shortlist.sort_by(|a, b| a.0.total_cmp(&b.0));
    shortlist.iter().find_map(|(_, m, r)| m.fit(*r, size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(128, 3, Generator::new(seed).uniform_vec(-1.9, 1.9, 384))
    }

    #[test]
    fn no_marginal_signal_on_a_balanced_grid() {
        let x = Mat::from_fn(121, 2, |i, j| ((if j == 0 { i / 11 } else { i % 11 }) as f64 - 5.) / 3.);
        let truth = parse("sin(2.816*x0)*sin(4.35*x1)").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let got = propose(&x, &y).expect("the product survives even though each marginal vanishes");
        let test = Columns::new(&Mat::from_vec(80, 2, Generator::new(192).uniform_vec(-2.2, 2.2, 160)));
        assert!(fvu(&test.eval(&got), &test.eval(&truth)).unwrap() < 1e-18, "{got}");
    }

    #[test]
    fn shared_rates_extrapolate_in_products_and_main_effects() {
        let x = draw(123);
        let fresh = Columns::new(&draw(321));
        for law in [
            "0.4*x2+1.73*sin(2.31*x0)+0.87*exp(-0.74*x0*x1)+0.51*sin(2.31*x0)*exp(-0.74*x0*x1)",
            "1.28*cos(3.76*x1*x2)-0.93*sin(2.26*(x0+x1))+0.61*cos(3.76*x1*x2)*sin(2.26*(x0+x1))",
        ] {
            let truth = parse(law).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let result = propose(&x, &y).unwrap_or_else(|| panic!("missed {law}"));
            assert!(fvu(&fresh.eval(&result), &fresh.eval(&truth)).unwrap() < 1e-18, "{result}");
        }
    }
}
