use super::{Columns, Expr, Mat, dot, fvu, max_abs, norm, predict as evaluate, qr, solve, spectrum};
use eqfind_core::linalg::std;

struct Resonance {
    axis: usize,
    pole: usize,
    rate: f64,
    distant: bool,
}

fn locate(x: &Mat, target: &[f64], approximate: bool) -> Option<Expr> {
    let y = target;
    let n = 168;
    if !(1..=10).contains(&x.cols()) || y.len() < n || max_abs(x.as_slice()) > 1e4 || !(1e-40..1e40).contains(&max_abs(y)) {
        return None;
    }
    let y = &y[..n];
    let d = x.cols();
    let mut m = Mat::filled(n, (d + 1) * (d + 2) / 2, 1.);
    for (i, row) in m.as_mut_slice().chunks_exact_mut((d + 1) * (d + 2) / 2).enumerate() {
        let t = x.row(i);
        let mut start = 1;
        for (j, &z) in t.iter().enumerate() {
            row[start] = z;
            for k in 0..=j {
                row[start + 1 + k] = z * t[k];
            }
            start += j + 2;
        }
    }
    let (q, _) = qr(&m);
    let yz = Mat::from_fn(n, d + 1, |i, j| if j == 0 { y[i] } else { y[i] * x[(i, j - 1)] });
    let mut r = yz.t();
    let proj = q.matmul(&q.t_matmul(&yz));
    for i in 0..n {
        for j in 0..=d {
            r[(j, i)] -= proj[(i, j)];
        }
    }
    let size = norm(r.row(0));
    if size <= 1e-10 * norm(y) {
        return None;
    }
    let mut pick = None;
    let mut best = 0.25;
    let widths: Vec<_> = (0..d).map(|j| std(&x.col_iter(j).take(n).collect::<Vec<_>>())).collect();
    for j in 0..d {
        let shift = dot(r.row(j + 1), r.row(0)) / (size * size);
        for i in 0..n {
            r[(j + 1, i)] -= shift * r[(0, i)];
        }
        let score = norm(r.row(j + 1)) / (size * widths[j]);
        if score < best {
            best = score;
            pick = Some((j, shift));
        }
    }
    let (pole, shift) = pick?;
    let residue = r.row(pole + 1);
    let rms = norm(residue) / (n as f64).sqrt();
    let mut strength = 0.275 * rms;
    let mut result = None;
    for (j, &width) in widths.iter().enumerate() {
        if !(1e-5..1e4).contains(&width) {
            continue;
        }
        let samples = residue.iter().enumerate().map(|(i, &r)| (x[(i, j)], r));
        if let Some(peak) = spectrum::strongest_real::<1536>(0.6 / width, 6, samples)
            && peak.strength > strength
        {
            strength = peak.strength;
            result = Some(Resonance { pole, axis: j, rate: peak.rate, distant: false });
        }
    }
    result
        .and_then(|mode| mode.fit(x, target, approximate))
        .or_else(|| if approximate { None } else { super::gauge_residues::loaded::separated(x, target, pole, shift) })
}

fn slow(x: &Mat, y: &[f64]) -> Option<Resonance> {
    if !(2..=4).contains(&x.cols()) || y.len() < 144 || max_abs(x.as_slice()) > 12. {
        return None;
    }
    let n = 128;
    let scale = max_abs(&y[..n]);
    if !scale.is_normal() {
        return None;
    }
    let scaled: [f64; 128] = std::array::from_fn(|i| y[i] / scale);
    let target = &scaled[..];
    let size = std(target) * (n as f64).sqrt();
    let mut best = 0.005 * size;
    let mut pick = None;
    let mut a = Mat::zeros(n, 33);
    for pole in 0..x.cols() {
        for axis in 0..x.cols() {
            if axis == pole {
                continue;
            }
            for (i, &v) in target.iter().enumerate() {
                let row = a.row_mut(i);
                let mut gain = 1.;
                for block in row.as_chunks_mut::<8>().0 {
                    block[0] = gain;
                    for k in 1..8 {
                        block[k] = block[k - 1] * x[(i, axis)];
                    }
                    gain *= x[(i, pole)];
                }
                row[32] = v * x[(i, pole)];
            }
            let Ok(fit) = super::lstsq_gelsy(&a, target, Some(1e-12)) else { continue };
            let err = a.row_iter().zip(target).map(|(r, t)| (dot(r, &fit.x) - t).powi(2)).sum::<f64>().sqrt();
            if err >= best {
                continue;
            }
            let (mut h, mut k) = (0., 0.);
            for c in fit.x.as_chunks::<8>().0 {
                h -= 6. * c[1] * c[3] + 12. * c[2] * c[4];
                k += c[1] * c[1] + c[2] * c[2];
            }
            let rate = (h / k).sqrt();
            if (0.01..20.).contains(&rate) {
                best = err;
                pick = Some(Resonance { axis, pole, rate, distant: true });
            }
        }
    }
    pick
}

impl Resonance {
    fn fit(&self, x: &Mat, y: &[f64], approximate: bool) -> Option<Expr> {
        let d = x.cols();
        let n = y.len();
        let order = if self.distant { 4 } else { 2 };
        let head = 2 * d + 1 + usize::from(self.distant);
        let width = head + 2 * order + 1;
        let mut design = Mat::zeros(n, width);
        let mut jac = Mat::zeros(n, width + 1);
        let mut rhs = vec![0.; n];
        let mut omega = self.rate;
        let mut shift = 0.;
        for step in 0..12 {
            for (i, row) in design.as_mut_slice().chunks_exact_mut(width).enumerate() {
                let a = x.row(i);
                let z = a[self.pole];
                let (s, c) = (a[self.axis] * omega).sin_cos();
                let w = if step < 6 {
                    1.
                } else if self.distant {
                    1. / (1. - shift * z)
                } else {
                    1. / (z - shift)
                };
                row[0] = 1.;
                for j in 0..d {
                    row[1 + j] = a[j];
                    row[1 + d + j] = z * a[j];
                }
                if self.distant {
                    row[head - 1] = z * z * z;
                }
                let mut power = 1.;
                for pair in row[head..].as_chunks_mut::<2>().0 {
                    pair[0] = power * s;
                    pair[1] = power * c;
                    power *= z;
                }
                row[width - 1] = if self.distant { y[i] * z } else { y[i] };
                row.iter_mut().for_each(|t| *t *= w);
                rhs[i] = if self.distant { y[i] * w } else { y[i] * z * w };
                jac.row_mut(i)[..width].copy_from_slice(row);
            }
            let co = solve(&mut design, &rhs)?;
            shift = co[width - 1];
            let mut size = 0.;
            for (i, r) in jac.as_mut_slice().chunks_exact_mut(width + 1).enumerate() {
                rhs[i] -= dot(&r[..width], &co);
                size += rhs[i] * rhs[i];
                let slope =
                    r[head..width - 1].as_chunks::<2>().0.iter().zip(co[head..].as_chunks::<2>().0).map(|(v, c)| v[1] * c[0] - v[0] * c[1]).sum::<f64>();
                r[width] = x[(i, self.axis)] * slope;
            }
            if step >= 6 && (step == 11 || size < 1e-28 * dot(y, y)) {
                let z = Expr::sym(self.pole);
                let a = Expr::float(omega) * Expr::sym(self.axis);
                let linear = |c: &[f64]| Expr::sum(c.iter().take(d).enumerate().map(|(j, &b)| Expr::float(b) * Expr::sym(j)));
                let wave = |j| (0..order).rev().fold(Expr::zero(), |t, k| t * &z + Expr::float(co[head + 2 * k + j]));
                let mut trend = Expr::float(co[0]) + linear(&co[1..]) + &z * linear(&co[1 + d..]);
                let divisor = if self.distant {
                    trend = trend + Expr::float(co[head - 1]) * z.powi(3);
                    Expr::one() - Expr::float(shift) * &z
                } else {
                    &z - Expr::float(shift)
                };
                let law = (trend + wave(0) * a.sin() + wave(1) * a.cos()) / divisor;
                let p = evaluate(&law, &Columns::new(x))?;
                return (fvu(&p, y)? <= if approximate { 5e-8 } else { 1e-22 }).then_some(law);
            }
            omega += solve(&mut jac, &rhs)?[width];
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    locate(x, y, false).or_else(|| slow(x, y)?.fit(x, y, false))
}
pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    locate(x, y, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_separate_regular_divisor_must_survive_the_dominant_pole() {
        let mut rng = Generator::new(854);
        let law = |r: &[f64]| {
            let (s, c) = (0.68 * r[1]).sin_cos();
            4.7 / (r[0] + 0.22) + (0.3 + 0.07 * r[2] * r[2] + (2.4 + r[2]) * c + 0.12 * r[2] * s) / (1. + 0.19 * r[2])
        };
        let mut x = Mat::from_vec(370, 3, rng.uniform_vec(-1.6, 1.6, 370 * 3));
        x[(0, 0)] = -0.218;
        let y: Vec<_> = x.row_iter().map(law).collect();
        let fitted = propose(&x, &y).unwrap();
        let test = Mat::from_vec(168, 3, rng.uniform_vec(-3., 3., 168 * 3));
        let target: Vec<_> = test.row_iter().map(law).collect();
        assert!(fvu(&Columns::new(&test).eval(&fitted), &target).unwrap() < 1e-20, "{fitted}");
    }

    #[test]
    fn a_partial_turn_across_a_distant_divisor() {
        let mut rng = Generator::new(3197);
        let mut draw = |n, r: f64| {
            let x = Mat::from_vec(n, 2, rng.uniform_vec(-r, r, 2 * n));
            let y = x
                .row_iter()
                .map(|a| {
                    let (t, z) = (a[0], a[1]);
                    let (s, c) = (0.89 * t).sin_cos();
                    (0.81 + 1.3 * z + 0.12 * z.powi(3) + (2.4 - 0.31 * z) * s + (1. + 0.7 * z * z) * c) / (1. + 0.097 * z)
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, y) = draw(344, 1.9);
        let e = propose(&x, &y).expect("a near arc must identify the rate");
        let (u, z) = draw(191, 3.8);
        assert!(fvu(&Columns::new(&u).eval(&e), &z).unwrap() < 1e-20, "{e}");
    }

    #[test]
    fn off_axis_rate_and_loads_on_both_sides_of_the_pole() {
        let mut rng = Generator::new(9436);
        let mut draw = |n, r: f64| {
            let x = Mat::from_vec(n, 4, rng.uniform_vec(-r, r, 4 * n));
            let y = x
                .row_iter()
                .map(|a| {
                    let (s, c) = (79.34 * a[2]).sin_cos();
                    (9.13 + 0.38 * s + 0.13 * c + 0.05 * a[3]) / (a[1] + 0.43) + 0.29 * c - 0.09 * s + 0.3 * a[0]
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(360, 1.3);
        let e = propose(&x, &y).expect("lost frequency under pole");
        let (u, z) = draw(182, 1.9);
        assert!(fvu(&Columns::new(&u).eval(&e), &z).unwrap() < 1e-20, "{e}");
        y[243] += 1.;
        assert!(propose(&x, &y).is_none());
    }
}
