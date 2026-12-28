use crate::{profiled, reduction};
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{all_finite, dot, max_abs, mean, norm};
use eqfind_core::{Columns, Expr, Mat};

const MAX: usize = 128;
struct Feature {
    expr: Expr,
    values: Vec<f64>,
    unit: f64,
}

impl Feature {
    fn new(expr: Expr, cols: &Columns) -> Option<Self> {
        let mut values = predict(&expr, cols)?;
        let unit = max_abs(&values);
        if !unit.is_normal() {
            return None;
        }
        for v in &mut values {
            *v /= unit;
        }
        Some(Self { expr, values, unit })
    }
}

struct Span {
    center: f64,
    norm: f64,
    alignment: f64,
    unit: [f64; MAX],
}

impl Span {
    fn new(mut col: [f64; MAX], y: &[f64]) -> Self {
        let vals = &mut col[..y.len()];
        let center = mean(vals);
        for t in &mut *vals {
            *t -= center;
        }
        let norm = norm(vals);
        if norm > 0. {
            for t in &mut *vals {
                *t /= norm;
            }
        }
        let alignment = dot(vals, y);
        Self { center, norm, alignment, unit: col }
    }
}

struct Fit<'a> {
    y: &'a [f64],
    cols: Columns,
    target: Vec<f64>,
    center: f64,
    spread: f64,
    best: f64,
    budget: f64,
    law: Option<Expr>,
}

impl Fit<'_> {
    fn evaluate(&mut self, law: Expr) {
        let Some(p) = predict(&law, &self.cols) else { return };
        let Some(loss) = fvu(&p, self.y) else { return };
        if !(loss < 0.08) {
            return;
        }
        let n = self.y.len() as f64;
        let score = 0.5 * n * loss.max(1e-24).ln() + (0.5 * n.ln() + 1.) * law.floats().len() as f64 + (law.count_ops() as f64) * std::f64::consts::LN_2;
        if score < self.best {
            self.best = score;
            self.budget = (2. * score / n).exp().min(0.08);
            self.law = Some(law);
        }
    }

    fn offer(&mut self, m: &Feature, [u, v]: [&Feature; 2], [square, cross, other]: [&Span; 3], t: f64) {
        let a = t * u.unit / v.unit;
        let gain_scale = self.spread / (m.unit * u.unit * u.unit);
        if !a.is_finite() || !gain_scale.is_normal() {
            return;
        }
        let mut term = [0.; MAX];
        let z = &mut term[..self.y.len()];
        let mut bias = square.center + t * (2. * cross.center + t * other.center);
        for (i, p) in z.iter_mut().enumerate() {
            *p = square.norm * square.unit[i] + t * (2. * cross.norm * cross.unit[i] + t * other.norm * other.unit[i]);
        }
        let gain = dot(z, &self.target) / dot(z, z);
        bias = self.center - self.spread * gain * bias;
        if !all_finite(&[gain * gain_scale, bias]) {
            return;
        }
        let law = Expr::float(bias) + Expr::float(gain * gain_scale) * &m.expr * (&u.expr + Expr::float(a) * &v.expr).powi(2);
        self.evaluate(law.clone());
        for candidate in reduction::rational_path(&law, 6) {
            self.evaluate(candidate);
        }
    }

    fn search(&mut self, m: &Feature, atoms: &[Feature]) {
        let n = self.y.len();
        let mut col = [0.; MAX];
        let mut sections = Vec::with_capacity(atoms.len());
        for a in atoms {
            for (i, p) in col[..n].iter_mut().enumerate() {
                *p = m.values[i] * a.values[i] * a.values[i];
            }
            sections.push(Span::new(col, &self.target));
        }
        for (i, u) in atoms.iter().enumerate() {
            let a = &sections[i];
            for (j, v) in atoms[..i].iter().enumerate() {
                let c = &sections[j];
                let ac = dot(&a.unit[..n], &c.unit[..n]);
                let cc = 1. - ac * ac;
                if cc < 1e-10 {
                    continue;
                }
                let cy = c.alignment - ac * a.alignment;
                let main = a.alignment * a.alignment + cy * cy / cc;
                for (k, z) in col[..n].iter_mut().enumerate() {
                    *z = m.values[k] * u.values[k] * v.values[k];
                }
                let b = Span::new(col, &self.target);
                let ab = dot(&a.unit[..n], &b.unit[..n]);
                let bc = dot(&b.unit[..n], &c.unit[..n]) - ac * ab;
                let size = 1. - ab * ab - bc * bc / cc;
                let alignment = b.alignment - ab * a.alignment - cy * bc / cc;
                let budget = self.budget;
                if size > 1e-12 && 1. - main - alignment * alignment / size > budget + 1e-10 {
                    continue;
                }
                let rhs = [a.norm * a.alignment, 2. * b.norm * b.alignment, c.norm * c.alignment];
                let gram = [
                    a.norm * a.norm,
                    4. * ab * a.norm * b.norm,
                    2. * ac * a.norm * c.norm + 4. * b.norm * b.norm,
                    4. * (bc + ac * ab) * b.norm * c.norm,
                    c.norm * c.norm,
                ];
                let critical = profiled::stationary(&rhs, &gram, 2);
                for t in profiled::real_roots(&critical) {
                    let den = gram.iter().rev().fold(0_f64, |z, &g| z.mul_add(t, g));
                    let corr = rhs[0] + t * (rhs[1] + t * rhs[2]);
                    if den > 0. && corr * corr >= (1. - budget - 1e-8) * den {
                        if t.abs() > 1. {
                            self.offer(m, [v, u], [c, &b, a], 1. / t);
                        } else {
                            self.offer(m, [u, v], [a, &b, c], t);
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(24..=MAX).contains(&y.len()) || !(1..=6).contains(&x.cols()) || x.rows() != y.len() {
        return None;
    }
    let center = mean(y);
    let mut target: Vec<_> = y.iter().map(|t| t - center).collect();
    let spread = norm(&target);
    if !spread.is_normal() {
        return None;
    }
    for t in &mut target {
        *t /= spread;
    }
    let cols = Columns::new(x);
    let mut alternatives = vec![Expr::one()];
    let axes = Expr::inputs(x.cols());
    for (j, axis) in axes.iter().enumerate() {
        alternatives.extend([axis.clone(), axis.powi(2), axis.sin(), axis.cos()]);
        if x.col_iter(j).all(|v| v > 0.) {
            alternatives.extend([axis.sqrt(), axis.log(), axis.recip()]);
        }
        if x.col_iter(j).all(|v| v.abs() < 16.) {
            alternatives.push(axis.exp());
        }
    }
    let atoms: Vec<_> = alternatives.into_iter().filter_map(|e| Feature::new(e, &cols)).collect();
    let mut fit = Fit { y, cols, target, center, spread, best: 0., budget: 0.08, law: None };
    fit.search(&atoms[0], &atoms);
    for (i, u) in axes.iter().enumerate() {
        for v in std::iter::once(Expr::one()).chain(axes[..i].iter().cloned()) {
            if let Some(carrier) = Feature::new((u * v).powi(2), &fit.cols) {
                fit.search(&carrier, &atoms);
            }
        }
    }
    fit.law
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    #[test]
    fn unknown_carriers_and_cancelling_axes_under_noise() {
        let mut rng = Generator::new(415);
        let x = Mat::from_vec(120, 4, rng.uniform_vec(0.34, 1.81, 480));
        for f in [(|r: &[f64]| -0.8 + 1.23 * (r[0] * r[2] * (r[1] - 0.537 * r[3])).powi(2)) as fn(&[f64]) -> f64, |r: &[f64]| {
            -0.4 * (r[2] * (r[1].ln() + 0.75 * r[0].ln())).powi(2)
        }] {
            let mut y = x.row_iter().map(f).collect::<Vec<_>>();
            let noise = 0.03 * eqfind_core::linalg::std(&y);
            for (i, z) in y[..48].iter_mut().enumerate() {
                *z += noise * (i as f64 * 1.521).sin();
            }
            let e = propose(&x.slice_rows(0, 48), &y[..48]).unwrap();
            assert!(fvu(&values(&e, &x.slice_rows(48, 120)), &y[48..]).unwrap() < 0.004, "{e}");
        }
    }
}
