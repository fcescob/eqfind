use eqfind_core::Expr;
use eqfind_core::linalg::{Mat, all_finite, argmax, max_abs, norm};

use crate::Failure;
use crate::panel::Panel;
use crate::radical::Test;
use crate::support::{Layout, divide, linear, ls, scale, scale_column, slice_max, slice_min, sparse};

#[derive(Clone, Copy)]
enum Base {
    Sum,
    Difference,
    Product,
    Ratio,
}

#[derive(Clone, Copy)]
enum Link {
    Log,
    Root,
    Sin,
    Cos,
    Exp,
    Inverse,
}

const BASES: [Base; 4] = [Base::Sum, Base::Difference, Base::Product, Base::Ratio];
const LINKS: [Link; 6] = [Link::Log, Link::Root, Link::Sin, Link::Cos, Link::Exp, Link::Inverse];

impl Base {
    fn value(self, a: f64, b: f64) -> f64 {
        match self {
            Base::Sum => a + b,
            Base::Difference => a - b,
            Base::Product => a * b,
            Base::Ratio => a / b,
        }
    }

    fn expr(self, a: &Expr, b: &Expr) -> Expr {
        match self {
            Base::Sum => a + b,
            Base::Difference => a - b,
            Base::Product => a * b,
            Base::Ratio => a / b,
        }
    }
}

impl Link {
    fn value(self, v: f64) -> f64 {
        match self {
            Link::Log => v.ln(),
            Link::Root => v.sqrt(),
            Link::Sin => v.sin(),
            Link::Cos => v.cos(),
            Link::Exp => v.exp(),
            Link::Inverse => 1. / v,
        }
    }

    fn expr(self, e: &Expr) -> Expr {
        match self {
            Link::Log => e.log(),
            Link::Root => e.sqrt(),
            Link::Sin => e.sin(),
            Link::Cos => e.cos(),
            Link::Exp => e.exp(),
            Link::Inverse => e.recip(),
        }
    }
}

pub(crate) fn gate_tests(panel: &mut Panel, tests: &[Test]) -> Result<(), Failure> {
    if tests.is_empty() {
        return Ok(());
    }
    let n = panel.y.len();
    let (lin, quad, simple) = (panel.linear, panel.quad, panel.simple);
    let probes = tests[0].c.cols();
    let contrasts = Mat::from_fn(n, probes * tests.len(), |row, col| tests[col / probes].c[(row, col % probes)]);
    let v_terms = panel.leading(lin);
    let p = panel.leading(quad);
    let mut gate = vec![0.; n];
    for base in BASES {
        let combined = Mat::from_fn(lin * simple, n, |m, row| base.value(panel.a[m / simple][row], panel.a[m % simple][row]));
        for link in LINKS {
            let mut ids: Vec<usize> = Vec::new();
            let mut values: Vec<f64> = Vec::new();
            for m in 0..lin * simple {
                for (g, &b) in gate.iter_mut().zip(combined.row(m)) {
                    *g = link.value(b);
                }
                if max_abs(&gate) < 1e45 {
                    ids.push(m);
                    values.extend_from_slice(&gate);
                }
            }
            if ids.is_empty() {
                continue;
            }
            let gates = Mat::from_vec(ids.len(), n, values);
            let shadow = gates.matmul(&contrasts);
            for (k, &m) in ids.iter().enumerate() {
                let g = gates.row(k);
                let size = scale_column(g);
                for (r, test) in tests.iter().enumerate() {
                    let seen = &shadow.row(k)[probes * r..probes * (r + 1)];
                    let score = max_abs(&seen[1..]);
                    let visible = seen[0].abs();
                    if !(score < visible * 1e-5 && visible > size * 1e-8) {
                        continue;
                    }
                    let render = || link.expr(&base.expr(&panel.terms[m / simple], &panel.terms[m % simple]));
                    if let Some(formula) = fit(panel, test, g, &v_terms, &p, &render)? {
                        panel.offer(formula);
                        if panel.limit < 1e-11 {
                            return Ok(());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn fit(panel: &Panel, test: &Test, g: &[f64], v_terms: &Mat, p: &Mat, render: &dyn Fn() -> Expr) -> Result<Option<Expr>, Failure> {
    let f = test.reading;
    let t = &f.t;
    let n = t.len();
    let quad = p.cols();
    let weighted: Vec<f64> = test.w.iter().zip(g).map(|(w, g)| w * g).collect();
    let mut den = test.inverse.matvec(&weighted);
    if !all_finite(&den) || den.iter().all(|&v| v == 0.) {
        return Ok(None);
    }
    let lead = den[argmax(&den.iter().map(|v| v.abs()).collect::<Vec<_>>())];
    for v in &mut den {
        *v /= lead;
        if v.abs() < 1e-8 {
            *v = 0.;
        }
    }
    let d = v_terms.matvec(&den);
    let ids = &test.ids;
    let nb = test.b.cols();
    let mut design = Mat::zeros(n, nb + quad + 1);
    for row in 0..n {
        let out = design.row_mut(row);
        for (o, &value) in out[..nb].iter_mut().zip(test.b.row(row)) {
            *o = d[row] * value;
        }
        out[nb..nb + quad].copy_from_slice(p.row(row));
        out[nb + quad] = g[row];
    }
    let units = scale(&design, Layout::Rows);
    divide(&mut design, &units);
    let target: Vec<f64> = (0..n).map(|row| d[row] * t[row] * t[row]).collect();
    let coef = ls(&design, &target)?;
    let mut beta: Vec<f64> = (0..ids.len()).map(|j| coef[j] / units[j] / 2.).collect();
    let size_t = norm(t);
    for (value, size) in beta.iter_mut().zip(panel.sizes(ids)) {
        if value.abs() * size < size_t * 1e-10 {
            *value = 0.;
        }
    }
    let u: Vec<f64> = t.iter().zip(panel.select(ids).matvec(&beta)).map(|(t, bypass)| t - bypass).collect();
    let (low, high) = (slice_min(&u), slice_max(&u));
    if low < 0. && 0. < high {
        return Ok(None);
    }
    let numerator = Mat::from_fn(n, quad + 1, |row, col| if col < quad { p[(row, col)] } else { g[row] });
    let target: Vec<f64> = (0..n).map(|row| d[row] * u[row] * u[row]).collect();
    let Some(alpha) = sparse(&numerator, Layout::Rows, &target, 1e-8)? else { return Ok(None) };
    let residual: Vec<f64> = numerator.matvec(&alpha).iter().zip(&target).map(|(fit, target)| fit - target).collect();
    if norm(&residual) > 1e-6 * norm(&target) {
        return Ok(None);
    }
    let gate = render();
    let top = linear(panel.terms[..quad].iter().chain(std::iter::once(&gate)), &alpha)?;
    let bottom = linear(&panel.terms[..den.len()], &den)?;
    let bypass = linear(ids.iter().map(|&j| &panel.terms[j]), &beta)?;
    let sign: i64 = if high > 0. { 1 } else { -1 };
    Ok(Some(f.lift(&(bypass + sign * (top / bottom).sqrt()))))
}
