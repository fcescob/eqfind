use super::{Columns, Expr, Mat, dot, fvu, max_abs, median, norm, predict, qr, solve};
use eqfind_core::linalg::qr_r;

struct Term {
    expr: Expr,
    v: Vec<f64>,
    length: f64,
}

impl Term {
    fn new(cols: &Columns, expr: Expr) -> Option<Self> {
        let v = predict(&expr, cols)?;
        let length = norm(&v);
        (1e-40..1e40).contains(&length).then_some(Self { expr, v, length })
    }
}

struct Section<'a> {
    y: &'a [f64],
    size: f64,
    numerator: Vec<Term>,
    simple: usize,
    denominator: Vec<Term>,
}

struct Background {
    terms: Vec<Term>,
    residual: Vec<f64>,
    error: f64,
}

struct Divisor<'a> {
    terms: Vec<&'a Term>,
    coef: Vec<f64>,
    error: f64,
}

fn background(cols: &Columns, axes: &[Expr], gate: &Expr, y: &[f64], size: f64, balance: Option<&(Vec<f64>, Vec<f64>, f64)>) -> Option<Background> {
    let mut terms: Vec<_> = axes.iter().filter_map(|x| Term::new(cols, x * gate)).collect();
    if terms.is_empty() {
        return None;
    }
    let mut a = Mat::from_fn(y.len(), terms.len(), |i, j| terms[j].v[i]);
    let c = if let Some((w, target, _)) = balance {
        for (row, &s) in a.as_mut_slice().chunks_exact_mut(terms.len()).zip(w) {
            for v in row {
                *v *= s;
            }
        }
        solve(&mut a, target)?
    } else {
        solve(&mut a, y)?
    };
    let mut residual = y.to_vec();
    let mut k = 0;
    terms.retain(|t| {
        let weight = c[k];
        k += 1;
        if weight.abs() * t.length <= 1e-5 * size {
            return false;
        }
        super::axpy(-weight, &t.v, &mut residual);
        true
    });
    let (error, limit) = if let Some((w, _, length)) = balance {
        (w.iter().zip(&residual).map(|(s, v)| (s * v).powi(2)).sum::<f64>().sqrt() / length, 0.7)
    } else {
        (norm(&residual) / size, 0.35)
    };
    (!terms.is_empty() && (1e-13..limit).contains(&error)).then_some(Background { terms, residual, error })
}

impl Section<'_> {
    fn borders(&self, background: &[Term], residual: &[f64]) -> Vec<Divisor<'_>> {
        let num = if background.is_empty() { &self.numerator[..] } else { &self.numerator[..self.simple] };
        let den = &self.denominator;
        let (n, d) = (self.y.len(), den.len());
        let width = num.len() + d * background.len();
        if 5 * width > 4 * n {
            return Vec::new();
        }
        let span = Mat::from_fn(n, width, |i, j| {
            if j < num.len() {
                return num[j].v[i] / num[j].length;
            }
            let j = j - num.len();
            let (h, t) = (&background[j / d], &den[j % d]);
            (h.v[i] / h.length) * (t.v[i] / t.length)
        });
        let (q, _) = qr(&span);
        let mut r = Mat::from_fn(n, d, |i, j| residual[i] * den[j].v[i] / den[j].length);
        let shadow = q.matmul(&q.t_matmul(&r));
        for (v, t) in r.as_mut_slice().iter_mut().zip(shadow.as_slice()) {
            *v -= t;
        }
        let mut f = r.t();
        let mut out = Vec::new();
        let offset = f.row(0);
        let sq = dot(offset, offset);
        let slopes: Vec<_> = f.row_iter().map(|z| dot(z, offset) / sq).collect();
        let mut work = vec![0.; n];
        for shift in [false, true] {
            if shift {
                if !sq.is_normal() {
                    break;
                }
                let offset = f.row(0).to_vec();
                for (j, &k) in slopes.iter().enumerate().skip(1) {
                    super::axpy(-k, &offset, f.row_mut(j));
                }
            }
            let lengths: Vec<_> = f.row_iter().map(norm).collect();
            for i in 1..d {
                for j in usize::from(shift)..i {
                    let (u, v) = if lengths[i] < lengths[j] { (i, j) } else { (j, i) };
                    let (a, b) = (lengths[u], lengths[v]);
                    let cross = dot(f.row(u), f.row(v));
                    if !a.is_normal() || cross.abs() < (1. - 3e-4) * a * b {
                        continue;
                    }
                    let k = -cross / (b * b);
                    for ((z, l), r) in work.iter_mut().zip(f.row(u)).zip(f.row(v)) {
                        *z = l + k * r;
                    }
                    let error = norm(&work) * (n as f64).sqrt() / self.size;
                    if error > 2e-10 {
                        continue;
                    }
                    let mut terms = vec![&den[u], &den[v]];
                    let mut coef = vec![1. / den[u].length, k / den[v].length];
                    if shift {
                        terms.push(&den[0]);
                        coef.push(-(slopes[u] + k * slopes[v]) / den[0].length);
                    }
                    out.push(Divisor { terms, coef, error: if shift { error * 8. } else { error } });
                }
            }
        }
        out.sort_unstable_by(|a, b| a.error.total_cmp(&b.error));
        out
    }

    fn reconstruct(&self, background: &[Term], mut d: Divisor<'_>, cols: &Columns) -> Option<Expr> {
        let n = self.y.len();
        let num = if background.is_empty() { &self.numerator[..] } else { &self.numerator[..self.simple] };
        let mut ids: Vec<_> = background.iter().map(|u| (true, u)).chain(num.iter().map(|u| (false, u))).collect();
        let denom = |i: usize, b: &[f64]| d.terms.iter().zip(b).map(|(t, c)| t.v[i] * c).sum::<f64>();
        let q: Vec<_> = (0..n).map(|i| denom(i, &d.coef)).collect();
        let mut c = solve(
            &mut Mat::from_fn(n, ids.len(), |i, j| {
                let (outside, t) = ids[j];
                if outside { t.v[i] } else { t.v[i] / q[i] }
            }),
            self.y,
        )?;
        let mut err = vec![0.; n];
        let mut work = vec![0.; ids.len() + d.coef.len() - 1];
        for step in 0..6 {
            let mut jac = Mat::zeros(n, ids.len() + d.coef.len() - 1);
            for (i, row) in jac.as_mut_slice().chunks_exact_mut(ids.len() + d.coef.len() - 1).enumerate() {
                let z = denom(i, &d.coef);
                let (linear, divisor) = row.split_at_mut(ids.len());
                let mut signal = self.y[i];
                for ((t, &(outside, u)), v) in linear.iter_mut().zip(&ids).zip(&c) {
                    if outside {
                        *t = u.v[i];
                        signal -= *t * v;
                    } else {
                        *t = u.v[i] / z;
                    }
                }
                err[i] = self.y[i] - dot(linear, &c);
                for (t, u) in divisor.iter_mut().zip(&d.terms[1..]) {
                    *t = -signal * u.v[i] / z;
                }
            }
            let norms = jac.col_norms();
            let fit = solve(&mut jac, &err)?;
            for (v, change) in c.iter_mut().chain(&mut d.coef[1..]).zip(&fit) {
                *v += change;
            }
            if step < 3 {
                let r = qr_r(&jac);
                let tol = (1e-3 * norm(&err)).max(3e-13 * self.size);
                for j in (0..ids.len()).rev() {
                    let price = c[j].abs() * norms[j] / super::dual_norm(&r, j, &mut work[..fit.len()]);
                    if price < tol {
                        ids.remove(j);
                        c.remove(j);
                    }
                }
                if ids.is_empty() || step == 2 && ids.len() > 12 {
                    return None;
                }
            }
        }
        let floor = 1e-12 * median(&self.y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
        for &g in d.coef.iter().chain([&0.]) {
            let gain = if g == 0. { 1. } else { g };
            let number =
                |v: f64| if g != 0. && v.abs() < 1e6 && (v - v.round()).abs() < 2e-6 * v.abs() { Expr::int(v.round() as i128) } else { Expr::float(v) };
            let sum = |outside: bool| {
                Expr::sum(ids.iter().zip(&c).filter(|((side, _), _)| *side == outside).map(|((_, u), v)| number(if outside { *v } else { v / gain }) * &u.expr))
            };
            let bottom = Expr::sum(d.terms.iter().zip(&d.coef).map(|(t, c)| number(c / gain) * &t.expr));
            let law = sum(true) + sum(false) / bottom;
            if let Some(p) = predict(&law, cols)
                && fvu(&p, self.y).is_some_and(|v| v <= 1e-22)
                && p.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + floor)
            {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(2..=4).contains(&d) || y.len() < 144 || !(1e-40..1e40).contains(&max_abs(y)) || max_abs(x.as_slice()) > 1e6 {
        return None;
    }
    let cols = Columns::new(x);
    if !(0..d).any(|j| cols.col(j).iter().all(|&z| z > 0.)) {
        return None;
    }
    let axes = Expr::inputs(d);
    let size = norm(y);
    let balance = if max_abs(y) > 0.4 * size {
        let body = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if body == 0. {
            return None;
        }
        let weights: Vec<_> = y.iter().map(|v| body / v.abs().max(body)).collect();
        let scaled: Vec<_> = y.iter().zip(&weights).map(|(v, s)| v * s).collect();
        let length = norm(&scaled);
        Some((weights, scaled, length))
    } else {
        None
    };
    let mut common = vec![Expr::one()];
    common.extend(axes.iter().cloned());
    let mut den = Vec::new();
    let mut extra = Vec::new();
    let mut num = Vec::new();
    let mut backgrounds = Vec::new();
    for (j, u) in axes.iter().enumerate() {
        let log = u.abs().log();
        common.extend([u.sin(), u.cos(), log.clone()]);
        let mut gates = vec![log.clone(), u.powi(-1)];
        den.extend(axes[..=j].iter().map(|v| u * v));
        if cols.col(j).iter().all(|&z| z > 0.) {
            let root = u.sqrt();
            common.push(root.clone());
            gates.extend([Expr::one() / &root, Expr::one() / (u * &root)]);
            for (k, v) in axes.iter().enumerate() {
                den.push(v * &root);
                extra.push(v / (u * &root));
                if k != j {
                    num.push(v.abs().log().sin() * &root);
                }
            }
        }
        for gate in gates {
            if let Some(h) = background(&cols, &axes, &gate, y, size, balance.as_ref()) {
                backgrounds.push(h);
            }
        }
    }
    let usable = |e| Term::new(&cols, e);
    let denominator = common.iter().cloned().chain(den).filter_map(usable).collect();
    let mut numerator: Vec<_> = common.into_iter().chain(num).filter_map(usable).collect();
    let simple = numerator.len();
    numerator.extend(extra.into_iter().filter_map(usable));
    let section = Section { y, size, numerator, simple, denominator };
    backgrounds.sort_unstable_by(|a, b| a.error.total_cmp(&b.error));
    std::iter::once((&[][..], y))
        .chain(backgrounds.iter().take(2).map(|b| (&b.terms[..], &b.residual[..])))
        .find_map(|(h, r)| section.borders(h, r).into_iter().take(3).find_map(|divisor| section.reconstruct(h, divisor, &cols)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_moving_divisor_and_a_shared_background_transfer() {
        let mut rng = Generator::new(3117);
        for nonlinear in [false, true] {
            let mut draw = |n, low: f64, width: f64| {
                let mut x = Mat::from_vec(n, 3, rng.uniform_vec(-1., 1., n * 3));
                for i in 0..n {
                    x[(i, 1)] = low + width * x[(i, 1)];
                    x[(i, 2)] = 10. + 8. * x[(i, 2)];
                }
                let y = x
                    .row_iter()
                    .map(|r| {
                        let (a, t, b) = (r[2], r[1], r[0]);
                        if nonlinear {
                            2.4 * a * t.ln() + (1.84 - 0.63 * a.sqrt() * t.ln().sin()) / (a * t - 0.53 * t.ln())
                        } else {
                            (0.61 * a - 0.9 * b) / t.sqrt() + (2.2 * b.sin() + 0.53 * a.ln() - 1.07) / (b - 0.87 * t.cos() + 1.31)
                        }
                    })
                    .collect::<Vec<_>>();
                (x, y)
            };
            let (x, mut y) = draw(310, 73., 36.);
            let law = propose(&x, &y).expect("missing denominator");
            let (u, z) = draw(120, 4., 2.);
            let p = Columns::new(&u).eval(&law);
            assert!(fvu(&p, &z).unwrap() < 1e-14, "{law}");
            y[249] *= -1.;
            assert!(propose(&x, &y).is_none());
        }
    }
}
