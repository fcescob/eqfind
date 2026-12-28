use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{allclose, argmax, dot, lstsq, max_abs, norm, ptp, std};
use eqfind_core::{Columns, Expr, Mat};

use crate::descent::screen::directions;

const CHECKS: usize = 16;

struct Panel<'a> {
    cols: Columns,
    y: &'a [f64],
    powers: Vec<Vec<usize>>,
    poly: Mat,
}

impl Panel<'_> {
    fn monomial(&self, j: usize) -> Expr {
        Expr::product(self.powers[j].iter().copied().map(Expr::sym))
    }

    fn fit(&self, carrier: Option<Expr>, extra: &[Expr]) -> Option<Expr> {
        self.fit_response(carrier, extra, self.y)
    }

    fn fit_response(&self, carrier: Option<Expr>, extra: &[Expr], response: &[f64]) -> Option<Expr> {
        let weight = match &carrier {
            Some(term) => Some(predict(term, &self.cols)?),
            None => None,
        };
        let tail = extra.iter().map(|term| predict(term, &self.cols)).collect::<Option<Vec<_>>>()?;
        let width = self.poly.cols();
        let mut a = Mat::from_fn(response.len(), width + tail.len(), |i, j| {
            if j < width { self.poly[(i, j)] * weight.as_ref().map_or(1., |w| w[i]) } else { tail[j - width][i] }
        });
        let scales = a.col_norms();
        if scales.iter().any(|s| !s.is_finite() || *s == 0.) {
            return None;
        }
        for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
            row.iter_mut().zip(&scales).for_each(|(v, s)| *v /= s);
        }
        let dense = lstsq(&a, response, None).ok()?.x;
        let peak = max_abs(&dense);
        for floor in [1e-6, 1e-10] {
            let keep: Vec<_> = (0..dense.len()).filter(|&j| dense[j].abs() > floor * peak).collect();
            if keep.is_empty() || keep.len() > 12 || (!extra.is_empty() && *keep.last()? < width) {
                continue;
            }
            let beta = lstsq(&a.select_cols(&keep), response, None).ok()?.x;
            let split = keep.partition_point(|&j| j < width);
            for number in [constant as fn(f64) -> Expr, Expr::float] {
                let coefficient = |k: usize| number(beta[k] / scales[keep[k]]);
                let poly = Expr::sum((0..split).map(|k| coefficient(k) * self.monomial(keep[k])));
                let law =
                    if let Some(w) = &carrier { poly * w } else { poly + Expr::sum((split..keep.len()).map(|k| coefficient(k) * &extra[keep[k] - width])) };
                if let Some(pred) = predict(&law, &self.cols)
                    && fvu(&pred, response).is_some_and(|e| e <= 1e-22)
                    && allclose(&pred, response, 1e-10, 1e-12 * std(response))
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn logarithms(&self, rows: &[usize], q: &Mat) -> Option<Expr> {
        let axes = Expr::inputs(self.cols.dimension());
        let squared = self.y.iter().all(|v| *v >= 0.) || self.y.iter().all(|v| *v <= 0.);
        let mut sample = vec![0.; rows.len()];
        for z in &axes {
            let decay = (-z).exp();
            let growth = z.exp();
            for v in [z.clone(), z.powi(2), z.sin(), z.cos(), z * &decay, z * &growth, decay, growth] {
                let Some(b) = predict(&v, &self.cols) else { continue };
                for (j, a) in axes.iter().enumerate() {
                    for sign in [1., -1.] {
                        for square in [false, true] {
                            if square && !squared {
                                continue;
                            }
                            let inverse = |i: usize| {
                                let t = self.y[i];
                                ((if square { t * t } else { t }) / (self.cols.col(j)[i] + sign * b[i])).exp()
                            };
                            for (s, &i) in sample.iter_mut().zip(rows) {
                                *s = inverse(i);
                            }
                            let size = norm(&sample);
                            if !size.is_finite() || ptp(&sample) < 1e-8 * size || !q.row_iter().all(|row| dot(row, &sample).abs() <= 1e-10 * size) {
                                continue;
                            }
                            let response: Vec<_> = (0..self.y.len()).map(inverse).collect();
                            if !response.iter().all(|t| t.is_finite() && *t > 0.) {
                                continue;
                            }
                            let Some(p) = self.fit_response(None, &[], &response) else { continue };
                            let h = if sign < 0. { a - &v } else { a + &v };
                            let product = h * p.log();
                            let expr = if !square {
                                product
                            } else if self.y.iter().any(|t| *t > 0.) {
                                product.sqrt()
                            } else {
                                -product.sqrt()
                            };
                            if predict(&expr, &self.cols).and_then(|values| fvu(&values, self.y)).is_some_and(|e| e <= 1e-22) {
                                return Some(expr);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn envelopes(&self, rows: &[usize], q: &Mat, target: &[f64], pivot: usize) -> Option<Expr> {
        let next = (pivot + 1) % CHECKS;
        let count = self.powers.partition_point(|p| p.len() <= 2);
        let mut tests = Mat::from_fn(count, rows.len(), |d, i| self.poly[(rows[i], d)] * (q[(next, i)] - target[next] / target[pivot] * q[(pivot, i)]));
        for test in tests.as_mut_slice().chunks_exact_mut(rows.len()) {
            let size = norm(test);
            test.iter_mut().for_each(|v| *v /= size);
        }
        let axes: Vec<Vec<_>> = Expr::inputs(self.cols.dimension())
            .into_iter()
            .map(|x| {
                let mut atoms = vec![x.clone(), x.sqrt(), x.powi(2), x.exp(), x.log(), x.powi(-1)];
                if self.cols.dimension() == 2 {
                    for k in [-3i64, -2, -1, 1, 2, 3] {
                        let term = Expr::int(k.into()) * &x;
                        atoms.push(&term + &x.sqrt());
                        atoms.push(&term + &x.powi(2));
                        atoms.push(term);
                    }
                }
                atoms
                    .into_iter()
                    .enumerate()
                    .filter_map(|(k, expr)| {
                        let values = predict(&expr, &self.cols)?;
                        Some(Atom { expr, simple: k < 2, values: rows.iter().map(|&i| values[i]).collect() })
                    })
                    .collect()
            })
            .collect();
        let mut waves = Mat::zeros(4, rows.len());
        let mut ratio = vec![0.; rows.len()];
        let mut cleared = vec![0.; rows.len()];
        phases(&axes, &mut Vec::with_capacity(axes.len()), &mut |path| {
            for i in 0..rows.len() {
                let angle: f64 = path.iter().map(|(atom, sign)| sign * atom.values[i]).sum();
                let (s, c) = angle.sin_cos();
                waves[(0, i)] = s;
                waves[(1, i)] = c;
                waves[(2, i)] = s * s;
                waves[(3, i)] = c * c;
            }
            for (kind, wave) in waves.row_iter().enumerate() {
                for (i, &r) in rows.iter().enumerate() {
                    ratio[i] = self.y[r] / wave[i];
                }
                for (z, additive) in [(ratio.as_slice(), false), (wave, true)] {
                    let tol = 1e-9 * dot(z, z).sqrt();
                    if !(tol.is_finite() && tol > 0.) {
                        continue;
                    }
                    for (d, test) in tests.row_iter().enumerate() {
                        if !(dot(test, z).abs() <= tol) {
                            continue;
                        }
                        for (i, &r) in rows.iter().enumerate() {
                            cleared[i] = self.poly[(r, d)] * z[i];
                        }
                        let bound = 1e-10 * norm(&cleared);
                        let component = if additive { dot(q.row(pivot), &cleared) } else { 0. };
                        if (additive && component.abs() <= bound)
                            || !(0..CHECKS).all(|k| (dot(q.row(k), &cleared) - component * (target[k] / target[pivot])).abs() <= bound)
                        {
                            continue;
                        }
                        let angle = Expr::sum(path.iter().map(|(a, sign)| if *sign > 0. { a.expr.clone() } else { -&a.expr }));
                        let w = if kind % 2 == 0 { angle.sin() } else { angle.cos() };
                        let w = if kind >= 2 { w.powi(2) } else { w };
                        let m = self.monomial(d);
                        let found = if additive { self.fit(None, &[m * w]) } else { self.fit(Some(w / m), &[]) };
                        if found.is_some() {
                            return found;
                        }
                    }
                }
            }
            None
        })
    }
}

struct Atom {
    expr: Expr,
    simple: bool,
    values: Vec<f64>,
}

fn phases<'a>(axes: &'a [Vec<Atom>], path: &mut Vec<(&'a Atom, f64)>, visit: &mut impl FnMut(&[(&Atom, f64)]) -> Option<Expr>) -> Option<Expr> {
    if path.len() >= 2 && path.iter().any(|(a, _)| !a.simple) {
        return None;
    }
    for (i, axis) in axes.iter().enumerate() {
        for atom in axis {
            if path.len() >= 2 && !atom.simple {
                break;
            }
            for sign in [1., -1.] {
                if sign < 0. && path.is_empty() {
                    break;
                }
                path.push((atom, sign));
                if let Some(law) = visit(path).or_else(|| phases(&axes[i + 1..], path, visit)) {
                    return Some(law);
                }
                path.pop();
            }
        }
    }
    None
}

type Trace = [f64; CHECKS];

fn quadratures(u: &Trace, v: &Trace, z: &Trace) -> Option<(f64, f64, Trace)> {
    let (uu, uv, vv) = (dot(u, u), dot(u, v), dot(v, v));
    let det = uu * vv - uv * uv;
    if !(det > 1e-12 * uu * vv) {
        return None;
    }
    let (uz, vz) = (dot(u, z), dot(v, z));
    let a = (vv * uz - uv * vz) / det;
    let b = (uu * vz - uv * uz) / det;
    Some((a, b, std::array::from_fn(|i| z[i] - a * u[i] - b * v[i])))
}

const TRIALS: usize = 256;
const SPACING: f64 = 1.5;

fn sweep(t: &[f64]) -> Mat {
    let mut waves = Mat::zeros(t.len(), 2 * TRIALS);
    for (row, &x) in waves.as_mut_slice().as_chunks_mut::<{ 2 * TRIALS }>().0.iter_mut().zip(t) {
        let (sin, cos) = (SPACING * x).sin_cos();
        let (mut s, mut c) = (sin, cos);
        for pair in row.as_chunks_mut().0 {
            *pair = [s, c];
            (s, c) = (s * cos + c * sin, c * cos - s * sin);
        }
    }
    waves
}

fn frequency(q: &Mat, t: &[f64], waves: &Mat, target: &Trace) -> Option<f64> {
    let energy = dot(target, target);
    let mut best = 0.2 * energy;
    let mut rate = 0.;
    let traces = q.matmul(waves);
    for k in 0..TRIALS {
        let [u, v] = [0, 1].map(|j| std::array::from_fn(|i| traces[(i, 2 * k + j)]));
        let Some((_, _, error)) = quadratures(&u, &v, target) else { continue };
        let score = dot(&error, &error);
        if score < best {
            (best, rate) = (score, (k + 1) as f64 * SPACING);
        }
    }
    if rate == 0. {
        return None;
    }
    let mut s = vec![0.; t.len()];
    let mut c = vec![0.; t.len()];
    let project = |v: &[f64]| -> Trace { std::array::from_fn(|i| dot(q.row(i), v)) };
    for _ in 0..12 {
        for (i, &x) in t.iter().enumerate() {
            (s[i], c[i]) = (x * rate).sin_cos();
        }
        let (u, v) = (project(&s), project(&c));
        let (a, b, error) = quadratures(&u, &v, target)?;
        for i in 0..t.len() {
            s[i] = t[i] * (a * c[i] - b * s[i]);
        }
        let tangent = quadratures(&u, &v, &project(&s))?.2;
        let score = dot(&error, &error);
        let step = dot(&error, &tangent) / dot(&tangent, &tangent);
        if score < 1e-27 * energy || step.abs() < 1e-13 {
            return (score < 1e-16 * energy).then_some(rate.abs());
        }
        rate += step.clamp(-2., 2.);
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let degree = match x.cols() {
        2 => 6,
        3 => 5,
        4 => 4,
        _ => return None,
    };
    let powers: Vec<_> = (0..=degree).flat_map(|k| combinations_with_replacement(x.cols(), k)).collect();
    let n = powers.len() + CHECKS;
    let rows: Vec<_> = (0..y.len()).filter(|&i| y[i] != 0.).take(n).collect();
    if rows.len() < n {
        return None;
    }
    let poly = Mat::from_fn(x.rows(), powers.len(), |i, j| powers[j].iter().map(|&k| x[(i, k)]).product());
    if !poly.is_finite() {
        return None;
    }
    let q = directions(&poly.select_rows(&rows), powers.len()..n);
    let sample: Vec<_> = rows.iter().map(|&i| y[i]).collect();
    let target = q.matvec(&sample);
    let pivot = argmax(&target.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !(target[pivot].abs() > 1e-12 * norm(&sample)) {
        return None;
    }
    let panel = Panel { cols: Columns::new(x), y, powers, poly };
    if x.cols() <= 3
        && let Some(law) = panel.logarithms(&rows, &q)
    {
        return Some(law);
    }
    if let Some(law) = panel.envelopes(&rows, &q, &target, pivot) {
        return Some(law);
    }
    let trace = std::array::from_fn(|i| target[i]);
    for j in 0..x.cols() {
        let mut t: Vec<_> = rows.iter().map(|&i| x[(i, j)].powi(2)).collect();
        let span = ptp(&t);
        if span > 0. {
            let origin = t[0];
            t.iter_mut().for_each(|v| *v = (*v - origin) / span);
            let waves = sweep(&t);
            for envelope in 0..=x.cols() {
                let weighted;
                let projection = if envelope == 0 {
                    &q
                } else {
                    weighted = Mat::from_fn(CHECKS, n, |r, i| q[(r, i)] * x[(rows[i], envelope - 1)]);
                    &weighted
                };
                if let Some(rate) = frequency(projection, &t, &waves, &trace) {
                    let angle = constant(rate / span) * Expr::sym(j).powi(2);
                    let amp = panel.monomial(envelope);
                    if let Some(law) = panel.fit(None, &[&amp * &angle.sin(), &amp * &angle.cos()]) {
                        return Some(law);
                    }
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

    fn draw(d: usize, seed: u64) -> Mat {
        Mat::from_vec(128, d, Generator::new(seed).uniform_vec(0.15, 3.8, 128 * d))
    }

    #[test]
    fn sparse_envelopes_and_off_grid_chirps_extrapolate() {
        for (d, law) in [
            (4, "(3*x1*x2-x0**3+2*x3)*cos(sqrt(x0)-x2+sqrt(x3))/(x1*x3)"),
            (2, "(x0**4-1.25*x0*x1+3)*sin(exp(x1))**2/x0**2"),
            (3, "2*x0**3*x2-x1+0.75*x0*x1*sin(log(x1)+x2**2)"),
            (3, "0.7*x0*x2**2-1.8*x1+2.25*cos(3.14729*x2**2-0.31)"),
            (3, "x2**2-x1+2*x2*cos(2.783*x0**2-0.42)"),
            (2, "(2*x1+3*x0*x1**2)*cos(3*x1+sqrt(x1)+x0)/x0"),
            (2, "(x1+x0*exp(-x0))*log(1.34*x0**2+3.26*x1**3+1)"),
        ] {
            let x = draw(d, 197);
            let truth = parse(law).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let answer = propose(&x, &y).unwrap_or_else(|| panic!("no law for {law}"));
            let test = Columns::new(&draw(d, 538));
            assert!(fvu(&test.eval(&answer), &test.eval(&truth)).unwrap() < 1e-21, "{law}: {answer}");
        }
    }

    #[test]
    fn singular_ratios_and_late_contradictions_are_checked_forward() {
        let mut x = draw(2, 682);
        x[(0, 0)] = x[(0, 1)];
        let mut y = Columns::new(&x).eval(&parse("(2*x0+x1**3)*sin(x0-x1)/x1").unwrap());
        assert!(propose(&x, &y).is_some());
        y[127] = -y[127];
        assert!(propose(&x, &y).is_none());
    }
}
