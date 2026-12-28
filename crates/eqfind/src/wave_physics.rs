use std::f64::consts::PI;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

use crate::descent::screen::misses;

mod envelope;

struct Field {
    values: Vec<f64>,
    expr: Expr,
}

impl Field {
    fn map(&self, f: impl Fn(f64) -> f64, expr: Expr) -> Self {
        Self { values: self.values.iter().copied().map(f).collect(), expr }
    }

    fn square(&self) -> Self {
        self.map(|x| x * x, self.expr.clone().powi(2))
    }

    fn wave(&self, cosine: bool) -> Self {
        if cosine { self.map(f64::cos, self.expr.clone().cos()) } else { self.map(f64::sin, self.expr.clone().sin()) }
    }
}

#[derive(Clone, Copy)]
struct Term<'a> {
    den: bool,
    factors: [Option<&'a Field>; 4],
}

fn num<'a>(fields: &[&'a Field]) -> Term<'a> {
    debug_assert!(fields.len() <= 4);
    let mut factors = [None; 4];
    for (f, &field) in factors.iter_mut().zip(fields) {
        *f = Some(field);
    }
    Term { den: false, factors }
}

fn den<'a>(fields: &[&'a Field]) -> Term<'a> {
    Term { den: true, ..num(fields) }
}

impl Term<'_> {
    fn fill(self, weights: &[Vec<f64>; 2], col: &mut [f64]) {
        col.copy_from_slice(&weights[self.den as usize][..col.len()]);
        for f in self.factors.into_iter().flatten() {
            for (p, x) in col.iter_mut().zip(&f.values) {
                *p *= x;
            }
        }
    }

    fn expr(self) -> Expr {
        Expr::product(self.factors.into_iter().flatten().map(|f| f.expr.clone()))
    }
}

fn coefficient(c: f64, snap: bool) -> Expr {
    if snap
        && let Some(q) = limit_denominator(c, 1024)
        && (q.to_f64() - c).abs() <= 1e-9 * c.abs()
    {
        Expr::num(Num::Rat(q))
    } else if snap {
        constant(c)
    } else {
        Expr::float(c)
    }
}

struct Panel<'a> {
    cols: Columns,
    y: &'a [f64],
    size: f64,
    axes: Vec<Field>,
    squares: Vec<Field>,
    slopes: Vec<f64>,
}

impl Panel<'_> {
    fn accepts(&self, expr: &Expr) -> bool {
        predict(expr, &self.cols).is_some_and(|p| {
            p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * self.size.min(1.)) && fvu(&p, self.y).is_some_and(|v| v <= 1e-22)
        })
    }

    fn monomial(&self, powers: &[i32]) -> Field {
        let mut values = vec![1.; self.y.len()];
        let expr = Expr::product(powers.iter().copied().enumerate().filter(|&(_, p)| p != 0).map(|(i, p)| {
            for (v, x) in values.iter_mut().zip(&self.axes[i].values) {
                *v *= x.powi(p);
            }
            Expr::sym(i).powi(p.into())
        }));
        Field { values, expr }
    }

    fn products(&self, log_y: &[f64]) -> Option<Expr> {
        let d = self.axes.len();
        let m = 1 + 4 * d + d * (d - 1) / 2;
        if m + 6 > self.y.len() || d > 6 {
            return None;
        }
        let mut basis = Vec::with_capacity(m - d - 1);
        for (i, a) in self.axes.iter().enumerate() {
            basis.extend([a.wave(false), a.wave(true), a.map(|t| (0.5 * t).sin(), (&a.expr / Expr::int(2)).sin())]);
            for b in &self.axes[..i] {
                let values = a.values.iter().zip(&b.values).map(|(x, y)| (0.5 * x * y).sin()).collect();
                basis.push(Field { values, expr: (&a.expr * &b.expr / Expr::int(2)).sin() });
            }
        }
        let mut fields: Vec<_> = self.axes.iter().chain(&basis).collect();
        if let Some(expr) = self.log_fit(&fields, log_y) {
            return Some(expr);
        }
        for i in 0..d {
            let start = 3 * i + i * i.saturating_sub(1) / 2;
            fields.truncate(d);
            fields.extend(&basis[start..start + 2]);
            if let Some(expr) = self.log_fit(&fields, log_y) {
                return Some(expr);
            }
        }
        None
    }

    fn log_fit(&self, fields: &[&Field], log_y: &[f64]) -> Option<Expr> {
        let m = fields.len() + 1;
        let a = Mat::from_fn(self.y.len(), m, |i, j| if j == 0 { 1. } else { fields[j - 1].values[i].abs().ln() });
        if !a.is_finite() {
            return None;
        }
        let blur = |t: &f64| 1.1e-10 + 1.1e-12 * self.size.min(1.) / t.abs();
        let allowed = self.y.iter().map(|t| if blur(t) < 0.5 { 2. * blur(t) } else { f64::INFINITY }).map(|e| e * e).sum::<f64>().sqrt();
        if misses(&a, log_y, allowed) {
            return None;
        }
        let fit = lstsq(&a, log_y, Some(1e-12)).ok()?;
        if fit.rank != m || fit.x[1..].iter().any(|b| (b - b.round()).abs() > 1e-5 || b.abs() > 6.) {
            return None;
        }
        let carrier = Expr::product(fields.iter().zip(&fit.x[1..]).filter(|(_, b)| b.abs() > 0.5).map(|(f, b)| f.expr.clone().powi(b.round() as i64)));
        self.scale(carrier)
    }

    fn scale(&self, carrier: Expr) -> Option<Expr> {
        let values = predict(&carrier, &self.cols)?;
        let gain = median(&values.iter().zip(self.y).map(|(a, y)| y / a).collect::<Vec<_>>());
        if !gain.is_finite() {
            return None;
        }
        let expr = coefficient(gain, true) * carrier;
        self.accepts(&expr).then_some(expr)
    }
}

struct Chart<'a> {
    panel: &'a Panel<'a>,
    root: Option<f64>,
    weights: [Vec<f64>; 2],
    scratch: Vec<f64>,
}

impl<'a> Chart<'a> {
    fn new(panel: &'a Panel<'a>) -> Self {
        let weights = std::array::from_fn(|_| Vec::with_capacity(panel.y.len()));
        let mut chart = Self { panel, root: None, weights, scratch: Vec::new() };
        chart.target(None);
        chart
    }

    fn target(&mut self, root: Option<f64>) {
        self.root = root;
        self.weights[0].clear();
        self.weights[1].clear();
        let size = self.panel.size;
        let scale = if root.is_some() { size * size } else { size };
        for &t in self.panel.y {
            let v = if root.is_some() { t * t } else { t };
            let w = 1. / (v.abs() / scale).max(1.);
            self.weights[0].push(w);
            self.weights[1].push(-v * w);
        }
    }

    fn relation(&mut self, terms: &[Term]) -> Option<Vec<(usize, f64)>> {
        let n = (terms.len() + 10).min(self.panel.y.len());
        if terms.len() + 4 > n {
            return None;
        }
        self.scratch.resize(n * terms.len(), 0.);
        for (k, t) in terms.iter().enumerate() {
            let (prev, rest) = self.scratch.split_at_mut(n * k);
            let col = &mut rest[..n];
            t.fill(&self.weights, col);
            let size = norm(col);
            if !(1e-120..1e120).contains(&size) {
                return None;
            }
            for q in prev.chunks_exact(n) {
                axpy(-dot(col, q), q, col);
            }
            let tail = norm(col);
            if tail <= 2e-9 * size {
                if k > 0
                    && let Some(support) = self.recover(&terms[..=k])
                {
                    return Some(support);
                }
                if tail <= 1e-14 * size {
                    return None;
                }
            }
            let scale = 1. / tail;
            for x in &mut self.scratch[k * n..(k + 1) * n] {
                *x *= scale;
            }
        }
        None
    }

    fn recover(&self, terms: &[Term]) -> Option<Vec<(usize, f64)>> {
        let n = self.panel.y.len();
        let mut active: Vec<_> = (0..terms.len()).collect();
        let mut coefficients = Vec::new();
        let mut col = vec![0.; n];
        for pass in 0..2 {
            let m = active.len() - 1;
            let mut a = Mat::zeros(n, m);
            let mut scales = Vec::with_capacity(m + 1);
            for (k, &t) in active.iter().enumerate() {
                terms[t].fill(&self.weights, &mut col);
                let size = norm(&col);
                scales.push(size);
                for x in &mut col {
                    *x /= size;
                }
                if k < m {
                    for (i, &v) in col.iter().enumerate() {
                        a[(i, k)] = v;
                    }
                }
            }
            if !a.is_finite() || !all_finite(&col) {
                return None;
            }
            let fit = lstsq(&a, &col, Some(1e-14)).ok()?;
            if fit.rank != m {
                return None;
            }
            coefficients.clear();
            for ((&t, s), c) in active.iter().zip(scales).zip(fit.x.into_iter().chain([-1.])) {
                coefficients.push((t, c, s));
            }
            coefficients.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            let cutoff = coefficients[0].1.abs() * 1e-8;
            coefficients.retain(|a| a.1.abs() > cutoff);
            if !(2..=12).contains(&coefficients.len()) {
                return None;
            }
            if pass == 1 || coefficients.len() == active.len() {
                break;
            }
            active.clear();
            active.extend(coefficients.iter().rev().map(|a| a.0));
        }
        Some(coefficients.into_iter().map(|(j, c, s)| (j, c / s)).collect())
    }

    fn response(&self, ratio: Expr) -> Expr {
        match self.root {
            Some(sign) if sign < 0. => -ratio.sqrt(),
            Some(_) => ratio.sqrt(),
            None => ratio,
        }
    }

    fn fit(&mut self, terms: &[Term]) -> Option<Expr> {
        let coefficients = self.relation(terms)?;
        let base = |den| coefficients.iter().find(|t| terms[t.0].den == den).map(|t| t.1);
        let scales = [base(false)?, base(true)?];
        for snap in [true, false] {
            let part = |den: bool| {
                Expr::sum(coefficients.iter().filter(|t| terms[t.0].den == den).map(|&(j, c)| coefficient(c / scales[den as usize], snap) * terms[j].expr()))
            };
            let gain = coefficient(scales[0] / scales[1], snap);
            let expr = self.response(gain * part(false) / part(true));
            if self.panel.accepts(&expr) {
                return Some(expr);
            }
        }
        None
    }

    fn short_arc(&self, carrier: &Field, wave: &Field, t: &Field, inverse: bool) -> Option<Expr> {
        let mut z = Vec::with_capacity(self.panel.y.len());
        for (i, &v) in self.panel.y.iter().enumerate() {
            let y = if self.root.is_some() { v * v } else { v };
            let w = wave.values[i];
            let a = y / carrier.values[i] * if inverse { w } else { 1. / w };
            if !a.is_finite() || a == 0. || z.first().is_some_and(|&u: &f64| (a - u).abs() > 0.2 * u.abs()) {
                return None;
            }
            z.push(a);
        }
        let scale = z[0];
        for v in &mut z {
            *v /= scale;
        }
        let a = Mat::from_fn(z.len(), 4, |i, j| {
            let u = t.values[i];
            [1., u, u * u, -z[i] * u * u][j]
        });
        let rhs: Vec<_> = z.iter().zip(&t.values).map(|(a, b)| a * b).collect();
        let f = lstsq(&a, &z, Some(1e-14)).ok()?;
        let g = lstsq(&a, &rhs, Some(1e-14)).ok()?;
        if f.rank < 4 {
            return None;
        }
        let mut best = None;
        let mut error = 1e-24 * z.len() as f64;
        for h in 1..=16 {
            let d = h as f64;
            for k in -4 * h..=4 * h {
                let q = k as f64 / d;
                let b = |i: usize| f.x[i] + q * g.x[i];
                let linear = b(1) / b(0);
                let quad = b(2) / b(0);
                let r = (b(3) * d * d).round() / (d * d);
                if linear.abs().max(quad.abs()).max(r.abs()) > 64. {
                    continue;
                }
                let mut consider = |linear: f64, quad: f64| {
                    let shape = |u| (1. + u * (linear + u * quad)) / (1. + u * (q + u * r));
                    let gain = 1. / shape(t.values[0]);
                    if !z.iter().take(6).zip(&t.values).all(|(&y, &u)| (y - gain * shape(u)).abs() < 1e-11) {
                        return;
                    }
                    let loss = z.iter().zip(&t.values).map(|(&y, &u)| (y - gain * shape(u)).powi(2)).sum::<f64>();
                    if loss < error {
                        best = Some((gain, linear, quad, q, r));
                        error = loss;
                    }
                };
                consider((linear * d).round() / d, (quad * d * d).round() / (d * d));
                if (b(3) - r).abs() < 1e-6
                    && let Some(slope) = limit_denominator(linear, 64)
                    && let Some(square) = limit_denominator(quad, 256)
                {
                    consider(slope.to_f64(), square.to_f64());
                }
            }
        }
        let (gain, linear, quad, q, r) = best?;
        let poly = |a, b| Expr::one() + &t.expr * (coefficient(a, true) + &t.expr * coefficient(b, true));
        let amplitude = &carrier.expr * wave.expr.clone().powi(if inverse { -1 } else { 1 });
        let expr = self.response(coefficient(gain * scale, true) * amplitude * poly(linear, quad) / poly(q, r));
        self.panel.accepts(&expr).then_some(expr)
    }

    fn envelopes(&mut self) -> Option<Expr> {
        let p = self.panel;
        let power = if self.root.is_some() { 2. } else { 1. };
        for (i, x) in p.axes.iter().enumerate() {
            let powers: Vec<_> = p.slopes.iter().enumerate().map(|(j, b)| if i == j { 0 } else { (power * b).round() as i32 }).collect();
            if powers.iter().any(|a| a.unsigned_abs() > 5) || (p.axes.len() > 3 && powers.iter().all(|&a| a == 0)) {
                continue;
            }
            let carrier = p.monomial(&powers);
            for inverse in [false, true] {
                let reciprocal;
                let phase = if inverse {
                    reciprocal = x.map(|v| PI / v, Expr::pi() / &x.expr);
                    &reciprocal
                } else {
                    x
                };
                for cosine in [false, true] {
                    let w = phase.wave(cosine);
                    let u = w.square();
                    if u.values.iter().all(|v| (v - u.values[0]).abs() < 0.1) {
                        for reciprocal in [true, false] {
                            if let Some(expr) = self.short_arc(&carrier, &w, &u, reciprocal) {
                                return Some(expr);
                            }
                        }
                    }
                    let v = u.square();
                    let even = [num(&[&carrier]), den(&[]), num(&[&carrier, &w]), den(&[&w]), num(&[&carrier, &u]), den(&[&u])];
                    let odd_n = [num(&[&carrier, &w]), den(&[]), num(&[&carrier, &w, &u]), den(&[&u]), num(&[&carrier, &w, &v]), den(&[&v])];
                    let odd_d = [num(&[&carrier]), den(&[&w]), num(&[&carrier, &u]), den(&[&w, &u]), num(&[&carrier, &v]), den(&[&w, &v])];
                    for terms in [&even, &odd_n, &odd_d] {
                        if let Some(expr) = self.fit(terms) {
                            return Some(expr);
                        }
                    }
                }
            }
        }
        None
    }

    fn ratios(&mut self) -> Option<Expr> {
        let p = self.panel;
        if !p.slopes.iter().any(|b| b.abs() > 1.) {
            return None;
        }
        let x = &p.axes;
        let inv: Vec<_> = x.iter().map(|u| u.map(f64::recip, u.expr.clone().powi(-1))).collect();
        for step in [1., 2.] {
            let powers: Vec<_> = p.slopes.iter().map(|b| (step * (b / step).round()) as i32).collect();
            if powers.iter().any(|a| a.unsigned_abs() > 5) {
                continue;
            }
            let carrier = p.monomial(&powers);
            for (i, phase) in x.iter().enumerate() {
                let sine = phase.wave(false);
                let u = sine.square();
                let mut terms = vec![den(&[]), num(&[&carrier]), num(&[&carrier, &sine]), num(&[&carrier, &u])];
                for (j, a) in x.iter().enumerate().filter(|&(j, _)| j != i) {
                    for (k, b) in inv.iter().enumerate() {
                        if k != j && k != i {
                            terms.push(num(&[&carrier, a, b]));
                        }
                    }
                }
                if let Some(expr) = self.fit(&terms) {
                    return Some(expr);
                }
            }
        }
        None
    }

    fn quadratics(&mut self) -> Option<Expr> {
        let p = self.panel;
        let x = &p.axes;
        let sq = &p.squares;
        if x.len() > 6 {
            return None;
        }
        for (i, angle) in x.iter().enumerate() {
            let others: Vec<_> = (0..x.len()).filter(|&j| j != i).collect();
            let s = angle.wave(false);
            for wave in [&s, &s.square(), &angle.wave(true)] {
                let mut terms = vec![num(&[]), den(&[]), num(&[wave])];
                for (a, &j) in others.iter().enumerate() {
                    terms.extend([num(&[&x[j]]), den(&[&x[j]]), num(&[&x[j], wave]), num(&[&sq[j], wave])]);
                    for &k in &others[..=a] {
                        terms.extend([num(&[&x[j], &x[k]]), den(&[&x[j], &x[k]])]);
                    }
                }
                if let Some(expr) = self.fit(&terms) {
                    return Some(expr);
                }
            }
        }
        None
    }
}

fn prepare<'a>(x: &Mat, y: &'a [f64]) -> Option<(Panel<'a>, Vec<f64>)> {
    let d = x.cols();
    if !(2..=8).contains(&d) || x.rows() != y.len() || y.len() < 32 || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if size == 0. || y.iter().all(|t| *t == y[0]) {
        return None;
    }
    let log = |u: f64| u.abs().max(1e-300).ln();
    let a = Mat::from_fn(y.len(), d + 1, |i, j| if j == d { 1. } else { log(x[(i, j)]) });
    let log_y: Vec<_> = y.iter().copied().map(log).collect();
    let mut slopes = lstsq(&a, &log_y, Some(1e-10)).ok()?.x;
    slopes.truncate(d);
    let axes: Vec<_> = (0..d).map(|i| Field { values: x.col_iter(i).collect(), expr: Expr::sym(i) }).collect();
    let squares = axes.iter().map(Field::square).collect();
    Some((Panel { cols: Columns::new(x), y, size, axes, squares, slopes }, log_y))
}

pub(super) fn harmonic(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() > 4 {
        return None;
    }
    let (panel, _) = prepare(x, y)?;
    if !(1e-40..1e40).contains(&panel.size) {
        return None;
    }
    Chart::new(&panel).envelopes()
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (panel, log_y) = prepare(x, y)?;
    if !(1e-40..1e40).contains(&panel.size) {
        return None;
    }
    if let Some(expr) = panel.products(&log_y) {
        return Some(expr);
    }
    let sign = y.iter().find(|t| t.abs() >= panel.size)?.signum();
    let mut chart = Chart::new(&panel);
    for root in [None, Some(sign)] {
        if root.is_some() {
            if y.iter().any(|t| t * sign < 0.) {
                break;
            }
            chart.target(root);
        }
        if let Some(expr) = chart.envelopes().or_else(|| chart.quadratics()) {
            return Some(expr);
        }
        if root.is_none()
            && let Some(expr) = chart.ratios()
        {
            return Some(expr);
        }
    }
    envelope::recover(&panel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::agrees;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draws(n: usize, units: &[(f64, f64)], seed: u64) -> Mat {
        let mut rng = Generator::new(seed);
        let cols: Vec<_> = units.iter().map(|&(lo, hi)| rng.uniform_vec(lo, hi, n)).collect();
        Mat::from_fn(n, units.len(), |i, j| cols[j][i])
    }

    fn transfer(fit: &Mat, test: &Mat, law: &str) {
        let truth = parse(law).unwrap();
        let target = Columns::new(fit).eval(&truth);
        let expr = crate::implicit_basis::propose(fit, &target).or_else(|| propose(fit, &target)).unwrap_or_else(|| panic!("no law: {law}"));
        let cols = Columns::new(test);
        assert!(agrees(&expr, &cols, &cols.eval(&truth), 1e-10, 1e-12), "{law}: {expr}");
    }

    #[test]
    fn shared_modes_transfer_with_extra_axes_and_independent_weights() {
        let arc = [(0.96, 1.03), (0.25, 4.7), (0.13, 3.1)];
        let panel = draws(112, &arc, 805);
        let law = parse("x2*sin(x0)*(3.25+0.625*sin(x0)**2)/(1+0.5*sin(x0)**2+0.0625*sin(x0)**4)").unwrap();
        let expr = harmonic(&panel, &Columns::new(&panel).eval(&law)).unwrap();
        let extrapolate = Columns::new(&draws(112, &[(0.17, 4.3); 3], 117));
        assert!(agrees(&expr, &extrapolate, &extrapolate.eval(&law), 1e-10, 1e-12), "{expr}");
        let x = draws(112, &[(0.42, 3.8); 7], 809);
        let test = draws(112, &[(0.16, 5.2); 7], 217);
        transfer(&x, &test, "sin(x1+x5)*(3.417*x2*x4**2+0.0061*x0*x6**2*cos(x1+x5)+0.037*cos(x1))/(x3*(1.71+0.93*sin(x1+x5)**2))");
        let x = draws(39, &[(0.51, 3.5); 4], 822);
        let test = draws(39, &[(0.15, 5.2); 4], 230);
        transfer(&x, &test, "1.751*x2**2*sin(x0*x3/2)/(x1*sin(x1/2)**2)");
    }

    #[test]
    fn signed_root_on_different_scales_rejects_an_inverted_reading() {
        let units = [(1e-6, 4e-6), (0.32, 1.8), (2e5, 6e5), (1e-6, 5e-6), (0.1, 0.8)];
        let x = draws(96, &units, 628);
        let law = "-sqrt((0.89*x3*x0+1.376*x0**2*sin(x1)**2)/(x2*x0+0.341*x2*x3))";
        transfer(&x, &draws(96, &units, 201), law);
        let mut y = Columns::new(&x).eval(&parse(law).unwrap());
        y[91] *= -1.;
        assert!(propose(&x, &y).or_else(|| crate::implicit_basis::propose(&x, &y)).is_none());
    }

    #[test]
    fn independent_pole_orders_over_many_decades() {
        let units = [(3e4, 9e4), (-2.5, 3.1), (12., 375.), (1.1, 3.5)];
        let law = "-2.85*x3**2*exp(-x2/3)*(1+x0/124513)**3/((1-x0/124513)*(1-x0*sin(x1)/124513)**2)";
        transfer(&draws(112, &units, 695), &draws(112, &units, 297), law);
    }
}
