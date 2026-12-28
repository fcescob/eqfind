use super::trial::Normal;
use super::{Columns, Expr, Mat, dot, fvu, max_abs, norm, predict, solve};
use eqfind_core::linalg::mean;

const ORDER: usize = 7;

struct Carrier {
    expr: Expr,
    angle: Vec<f64>,
    wave: Vec<(f64, f64)>,
}

struct Slice<'a> {
    first: &'a Carrier,
    second: &'a Carrier,
    u: usize,
    v: usize,
    coef: Vec<f64>,
    span: f64,
}

fn map(t: f64) -> [f64; 4] {
    [t, t * t, t.sin(), t.cos()]
}

fn drift(c: &[f64], low: f64, high: f64, span: f64) -> impl Iterator<Item = (usize, f64)> {
    let (mut size, mut cross, mut length) = (0., [0.; 4], [0.; 4]);
    for i in 0..25 {
        let t = 0.5 * (low + high) + (i as f64 - 12.) * 0.0375 * (high - low);
        let (mut z, mut power) = (0., 0.);
        for pair in c.as_chunks::<{ 2 * ORDER }>().0 {
            let jet = |co: &[f64]| {
                let (p, g) = co.iter().rev().fold((0., 0.), |(p, g), v| (p * (t / span) + v, g * (t / span) + p));
                (p, g / span)
            };
            let (a, da) = jet(&pair[..ORDER]);
            let (b, db) = jet(&pair[ORDER..]);
            z += a * db - b * da;
            power += a * a + b * b;
        }
        size += z * z;
        for (j, h) in [1., 2. * t, t.cos(), -t.sin()].into_iter().enumerate() {
            let d = power * h;
            cross[j] += z * d;
            length[j] += d * d;
        }
    }
    let mut order = [0, 1, 2, 3];
    let merit = |j: usize| cross[j] * cross[j] / length[j];
    order.sort_unstable_by(|&a, &b| merit(b).total_cmp(&merit(a)));
    let floor = (0.7 * size).max(0.94 * merit(order[0]));
    let mut pairs = [None; 2];
    for (dst, j) in pairs.iter_mut().zip(order) {
        if merit(j) > floor {
            *dst = Some((j, cross[j] / length[j]));
        }
    }
    pairs.into_iter().flatten()
}

fn identify<'a>(x: &Mat, y: &[f64], bank: &'a [Vec<Carrier>], axes: &[usize]) -> Option<Slice<'a>> {
    let n = 168;
    let target = &y[..n];
    let avg = mean(target);
    let mut best = 0.11 * target.iter().map(|t| (t - avg).powi(2)).sum::<f64>().sqrt();
    let mut pick = None;
    let mut a = Mat::zeros(n, 6 * ORDER + 1);
    for &u in axes {
        let span = x.col_iter(u).map(f64::abs).fold(0., f64::max);
        if !(0.1..=8.).contains(&span) {
            continue;
        }
        let powers: Vec<[f64; ORDER]> = (0..n)
            .map(|i| {
                let mut powers = [1.; ORDER];
                for k in 1..ORDER {
                    powers[k] = powers[k - 1] * (x[(i, u)] / span);
                }
                powers
            })
            .collect();
        for &v in axes {
            if v == u {
                continue;
            }
            let axis = *axes.iter().find(|&&j| j != v && j != u)?;
            for first in &bank[axis] {
                for second in &bank[v] {
                    for (i, p) in powers.iter().enumerate() {
                        let (s, c) = first.wave[i];
                        let (b, d) = second.wave[i];
                        let t = x[(i, v)];
                        let row = a.row_mut(i);
                        row[6 * ORDER] = 1.;
                        for (dst, h) in row.as_chunks_mut::<ORDER>().0.iter_mut().zip([s, c, s * t, c * t, b, d]) {
                            for k in 0..ORDER {
                                dst[k] = p[k] * h;
                            }
                        }
                    }
                    let error = |b: &[f64]| a.row_iter().zip(target).map(|(r, t)| (dot(r, b) - t).powi(2)).sum::<f64>().sqrt();
                    if Normal::new(&a).is_ok_and(|normal| error(&normal.fit(&a, target)) > best * (1. + 1e-6)) {
                        continue;
                    }
                    let Ok(fit) = super::lstsq_gelsy(&a, target, Some(1e-11)) else { continue };
                    if fit.rank != a.cols() {
                        continue;
                    }
                    let error = error(&fit.x);
                    if error < best {
                        best = error;
                        pick = Some(Slice { first, second, u, v, coef: fit.x, span });
                    }
                }
            }
        }
    }
    pick
}

impl Slice<'_> {
    fn decode(&self, x: &Mat, y: &[f64], cols: &Columns) -> Option<Expr> {
        let low = x.col_iter(self.u).fold(f64::INFINITY, f64::min);
        let high = x.col_iter(self.u).fold(f64::NEG_INFINITY, f64::max);
        for first in drift(&self.coef[..4 * ORDER], low, high, self.span) {
            for second in drift(&self.coef[4 * ORDER..6 * ORDER], low, high, self.span) {
                if let Some(law) = self.refine(x, y, cols, first, second) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn refine(&self, x: &Mat, y: &[f64], cols: &Columns, (j, r): (usize, f64), (k, s): (usize, f64)) -> Option<Expr> {
        let mut rates = [1., r, 1., s];
        let mut design = Mat::zeros(y.len(), 11);
        let mut jac = Mat::zeros(y.len(), 15);
        let mut err = vec![0.; y.len()];
        let scale = norm(y);
        let warps: Vec<_> = x
            .col_iter(self.u)
            .map(|v| {
                let h = map(v);
                (h[j], h[k])
            })
            .collect();
        for _ in 0..14 {
            for (i, &(l, h)) in warps.iter().enumerate() {
                let (p, q) = (rates[0] * self.first.angle[i] + rates[1] * l).sin_cos();
                let (a, b) = (rates[2] * self.second.angle[i] + rates[3] * h).sin_cos();
                let u = x[(i, self.u)];
                let v = x[(i, self.v)];
                let row = design.row_mut(i);
                row.copy_from_slice(&[p, p * u, p * v, p * u * v, q, q * u, q * v, q * u * v, a, b, 1.]);
                jac.row_mut(i)[4..].copy_from_slice(row);
            }
            let c = solve(&mut design, y)?;
            for (i, &(l, h)) in warps.iter().enumerate() {
                let (g, w) = jac.row_mut(i).split_at_mut(4);
                err[i] = y[i] - dot(w, &c);
                let a = dot(&w[4..8], &c[..4]) - dot(&w[..4], &c[4..8]);
                let b = w[9] * c[8] - w[8] * c[9];
                g.copy_from_slice(&[a * self.first.angle[i], a * l, b * self.second.angle[i], b * h]);
            }
            if norm(&err) < 1e-13 * scale {
                let u = Expr::sym(self.u);
                let v = Expr::sym(self.v);
                let args = [u.clone(), u.powi(2), u.sin(), u.cos()];
                for snap in [true, false] {
                    let number = |x: f64| if snap && x.abs() < 1e6 && (x - x.round()).abs() < 1e-12 { Expr::int(x.round() as i128) } else { Expr::float(x) };
                    let tilt = |b: &[f64]| number(b[0]) + number(b[1]) * &u + &v * (number(b[2]) + number(b[3]) * &u);
                    let a = number(rates[0]) * &self.first.expr + number(rates[1]) * &args[j];
                    let b = number(rates[2]) * &self.second.expr + number(rates[3]) * &args[k];
                    let law = tilt(&c) * a.sin() + tilt(&c[4..]) * a.cos() + number(c[8]) * b.sin() + number(c[9]) * b.cos() + number(c[10]);
                    if let Some(pred) = predict(&law, cols)
                        && fvu(&pred, y).is_some_and(|e| e <= 1e-22)
                    {
                        return Some(law);
                    }
                }
                return None;
            }
            let shift = solve(&mut jac, &err)?;
            for (v, t) in rates.iter_mut().zip(shift) {
                *v += t;
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    if !(3..=6).contains(&x.cols()) || n < 192 || max_abs(x.as_slice()) > 12. || !(1e-20..1e20).contains(&max_abs(y)) {
        return None;
    }
    let center = mean(y);
    let z: Vec<_> = y.iter().map(|v| v - center).collect();
    if max_abs(&z) > 0.42 * norm(&z) {
        return None;
    }
    let cols = Columns::new(x);
    let mut score = Vec::new();
    let bank: Vec<Vec<_>> = Expr::inputs(x.cols())
        .into_iter()
        .enumerate()
        .map(|(j, u)| {
            let mut peak = 0f64;
            let mut forms = vec![u.clone(), u.powi(2)];
            if cols.col(j).iter().all(|&v| v > 0.) {
                forms.extend([&u * u.log(), u.log()]);
            }
            let entries = forms
                .into_iter()
                .filter_map(|expr| {
                    let angle = predict(&expr, &cols)?;
                    let wave: Vec<_> = angle.iter().map(|v| v.sin_cos()).collect();
                    let (mut s, mut c) = (0., 0.);
                    for (&(a, b), r) in wave.iter().zip(&z) {
                        s += a * r;
                        c += b * r;
                    }
                    peak = peak.max(s * s + c * c);
                    Some(Carrier { expr, angle, wave })
                })
                .collect();
            score.push((peak, j));
            entries
        })
        .collect();
    score.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let axes = [score[0].1, score[1].1, score[2].1];
    identify(x, y, &bank, &axes)?.decode(x, y, &cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn warps_survive_crossings_of_the_affine_load() {
        let mut rng = Generator::new(434);
        let mut draw = |n, r: f64| {
            let mut x = Mat::from_vec(n, 3, rng.uniform_vec(-r, r, 3 * n));
            for i in 0..n {
                x[(i, 2)] = 1.7 + 0.76 * x[(i, 2)];
                x[(i, 0)] = 1.3 * x[(i, 0)] - 0.34;
            }
            let y = x
                .row_iter()
                .map(|w| {
                    let (z, u, a) = (w[0], w[1], w[2]);
                    (0.36 + 1.3 * u - 1.8 * z - 0.25 * u * z) * (1.08 * a * a.ln() - 0.9 * u.sin() + 0.7).cos()
                        + 0.62 * (1.04 * z * z + 1.4 * u * u - 0.2).cos()
                        + 0.18
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(375, 1.3);
        let e = propose(&x, &y).expect("missing interaction");
        let (out, truth) = draw(147, 1.94);
        assert!(fvu(&Columns::new(&out).eval(&e), &truth).unwrap() < 1e-21, "{e}");
        y[339] += 0.4;
        assert!(propose(&x, &y).is_none());
    }
}
