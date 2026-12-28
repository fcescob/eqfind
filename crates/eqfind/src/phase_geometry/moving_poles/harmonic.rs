use super::super::{Columns, Expr, Mat, dot, fvu, max_abs, median, norm, predict, solve};
use super::nominate;
use eqfind_linalg::{QrFactor, solve_triangular};

fn jet(t: f64, z: f64, order: usize) -> (f64, f64) {
    let mut term = if order == 2 { t * t } else { t * t * t };
    let mut value = term;
    let mut slope = 0.;
    let mut grad = 0.;
    for i in 1..=18 {
        let n = order + 2 * i;
        let factor = -t * t / (n * (n - 1)) as f64;
        grad = factor * (term + z * grad);
        term *= factor * z;
        value += term;
        slope += grad;
        if term.abs() + grad.abs() < 1e-18 {
            break;
        }
    }
    (value, slope)
}

struct Section<'a> {
    x: &'a Mat,
    y: &'a [f64],
    vars: Vec<Expr>,
    data: Mat,
    signal: Vec<f64>,
    offset: f64,
    scale: f64,
}

impl Section<'_> {
    fn fit(&self, poles: &[usize], clock: usize, degree: usize) -> Option<Expr> {
        let [a, b] = [poles[0], *poles.get(1).unwrap_or(&self.data.cols())];
        let n = self.data.rows();
        let double = poles.len() == 2;
        let powers: Vec<_> = (0..=degree).flat_map(|i| (0..=if double { degree - i } else { 0 }).map(move |j| (i, j))).collect();
        let p = powers.len();
        let k = 4 * p + if double { 3 } else { 1 };
        if 3 * k > n {
            return None;
        }
        let features = Mat::from_fn(n, p, |i, j| {
            let (h, l) = powers[j];
            self.data[(i, a)].powi(h as i32) * if l > 0 { self.data[(i, b)].powi(l as i32) } else { 1. }
        });
        let rhs: Vec<_> = self.data.row_iter().zip(&self.signal).map(|(r, y)| y * r[a] * if double { r[b] } else { 1. }).collect();
        let mut matrix = Mat::zeros(n, k);
        let mut tangent = vec![0.; n];
        let mut jac = vec![[0.; 2]; n];
        let mut z = 0.;
        for step in 0..7 {
            for (i, derivatives) in jac.iter_mut().enumerate() {
                let t = self.data[(i, clock)];
                let (c, dc) = jet(t, z, 2);
                let (s, ds) = jet(t, z, 3);
                *derivatives = [dc, ds];
                let row = matrix.row_mut(i);
                for (block, v) in row.chunks_exact_mut(p).zip([1., t, c, s]) {
                    for (dst, m) in block.iter_mut().zip(features.row(i)) {
                        *dst = m * v;
                    }
                }
                row[4 * p] = -self.signal[i];
                if double {
                    row[4 * p + 1] = row[4 * p] * self.data[(i, a)];
                    row[4 * p + 2] = row[4 * p] * self.data[(i, b)];
                }
            }
            let factor = QrFactor::new(&matrix);
            let mut residual = rhs.clone();
            factor.apply_qt(&mut residual);
            let r = factor.r();
            if (0..k).any(|i| r[(i, i)].abs() < 1e-12) {
                return None;
            }
            let c = solve_triangular(&r, &residual[..k], false, false).ok()?;
            for (i, u) in tangent.iter_mut().enumerate() {
                let f = features.row(i);
                *u = jac[i][0] * dot(f, &c[2 * p..3 * p]) + jac[i][1] * dot(f, &c[3 * p..4 * p]);
            }
            factor.apply_qt(&mut tangent);
            let (e, h) = (&residual[k..], &tangent[k..]);
            let size = dot(h, h);
            if !size.is_normal() {
                return None;
            }
            let change = dot(e, h) / size;
            if step > 0 && change.abs() < 1e-7 && z.abs() > 1e-5 {
                let defect = norm(e) / norm(&rhs);
                if defect > 1e-8 {
                    return None;
                }
                if change.abs() > 1e-12 && defect > 1e-14 {
                    z += change;
                    continue;
                }
                let mut target = rhs.clone();
                for (i, t) in target.iter_mut().enumerate() {
                    let row = self.data.row(i);
                    let q = if double { row[a] * row[b] + c[4 * p] + c[4 * p + 1] * row[a] + c[4 * p + 2] * row[b] } else { row[a] + c[4 * p] };
                    let w = 1. / q.abs().max(1e-8);
                    for v in matrix.row_mut(i) {
                        *v *= w;
                    }
                    *t *= w;
                }
                let full = solve(&mut matrix.clone(), &target)?;
                let center = self.vars[clock].clone();
                let rate = Expr::float(z.abs().sqrt());
                let phase = &center * &rate;
                let (cos, sin) = if z > 0. {
                    (phase.cos(), phase.sin())
                } else {
                    ((phase.exp() + (-&phase).exp()) / Expr::int(2), (phase.exp() - (-phase).exp()) / Expr::int(2))
                };
                let basis = [Expr::one(), center.clone(), Expr::float(2. / z) * (Expr::one() - cos), Expr::float(6. / z) * (center - sin / rate)];
                let (u, v) = (&self.vars[a], self.vars.get(b));
                let cols = Columns::new(self.x);
                for tol in [1e-10, 1e-13, 0.] {
                    let limit = tol * max_abs(&full[..4 * p]);
                    let support: Vec<_> = (0..k).filter(|&j| j >= 4 * p || full[j].abs() > limit).collect();
                    let mut coeff = vec![0.; k];
                    if support.len() == k {
                        coeff.copy_from_slice(&full);
                    } else {
                        let Some(fit) = solve(&mut matrix.select_cols(&support), &target) else { continue };
                        for (&idx, w) in support.iter().zip(fit) {
                            coeff[idx] = w;
                        }
                    }
                    let numerator = Expr::sum(coeff[..4 * p].chunks_exact(p).zip(&basis).map(|(block, weight)| {
                        let poly = Expr::sum(powers.iter().zip(block).filter(|(_, t)| **t != 0.).map(|(&(i, j), &c)| {
                            let mut m = Expr::float(c) * u.powi(i as i64);
                            if j > 0 {
                                m = m * v.unwrap().powi(j as i64);
                            }
                            m
                        }));
                        weight * poly
                    }));
                    let denominator = if let Some(v) = v {
                        u * v + Expr::float(coeff[4 * p]) + Expr::float(coeff[4 * p + 1]) * u + Expr::float(coeff[4 * p + 2]) * v
                    } else {
                        u + Expr::float(coeff[4 * p])
                    };
                    let law = Expr::float(self.offset) + Expr::float(self.scale) * numerator / denominator;
                    if let Some(pred) = predict(&law, &cols)
                        && fvu(&pred, self.y).is_some_and(|v| v < 1e-23)
                        && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() < 2e-11 * (y.abs() + 1.))
                    {
                        return Some(law);
                    }
                    if support.len() == k {
                        break;
                    }
                }
                return None;
            }
            z += change;
            if !(z.abs() <= 16.) {
                return None;
            }
        }
        None
    }
}

pub(in super::super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(2..=6).contains(&d) || n < 192 {
        return None;
    }
    let offset = median(y);
    let spread: Vec<_> = y.iter().map(|t| (t - offset).abs()).collect();
    let scale = max_abs(&spread);
    if !scale.is_normal() || scale < 6. * median(&spread) {
        return None;
    }
    let signal: Vec<_> = y.iter().map(|t| (t - offset) / scale).collect();
    let mut data = Mat::zeros(n, d);
    let mut vars = Vec::with_capacity(d);
    for j in 0..d {
        let unit = x.col_iter(j).map(f64::abs).fold(0., f64::max);
        if !unit.is_normal() {
            return None;
        }
        for i in 0..n {
            data[(i, j)] = x[(i, j)] / unit;
        }
        vars.push(Expr::sym(j) / Expr::float(unit));
    }
    let seed = nominate(&data, &signal)?;
    if seed.error > 0.015 {
        return None;
    }
    let section = Section { x, y, vars, data, signal, offset, scale };
    for poles in seed.axis[..seed.count].iter().map(std::slice::from_ref).chain((seed.count == 2).then_some(&seed.axis[..])) {
        for degree in [3, 5] {
            for clock in 0..d {
                if !poles.contains(&clock)
                    && let Some(law) = section.fit(poles, clock, degree)
                {
                    return Some(law);
                }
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

    #[test]
    fn resolves_short_oscillatory_and_exponential_arcs_through_poles() {
        for (d, text) in
            [(4, "(1.7+x1+x3*x1+0.74*x2+(x3**2-1.6*x1)*sin(0.315*x2+0.92))/((x3-0.42)*(x1+0.63))"), (3, "(x0-0.8+x2+1.73*x0*exp(0.245*x2))/(x0+0.1)")]
        {
            let draw = |seed, r: f64| Mat::from_vec(400, d, Generator::new(seed).uniform_vec(-r, r, 400 * d));
            let x = draw(815, 2.);
            let test = Columns::new(&draw(2901, 6.));
            let f = parse(text).unwrap();
            let mut y = Columns::new(&x).eval(&f);
            let q = propose(&x, &y).unwrap_or_else(|| panic!("lost {f}"));
            let e = fvu(&test.eval(&q), &test.eval(&f)).unwrap();
            assert!(e < 1e-16, "{q}: {e}");
            y[74] += 1.;
            assert!(propose(&x, &y).is_none());
        }
    }
}
