use super::{Columns, Expr, Mat, dot, fit, fvu, max_abs, median, norm, predict, ptp, solve};

mod folds;
mod hinge;
mod powers;

struct Pair<'a> {
    x: &'a Mat,
    y: &'a [f64],
    a: &'a [f64],
    b: &'a [f64],
    axis: usize,
    scale: f64,
}

impl Pair<'_> {
    fn vars(&self) -> (Expr, Expr) {
        (Expr::sym(self.axis), Expr::sym(1 - self.axis))
    }

    fn replay(&self, law: Expr) -> Option<Expr> {
        replay(self.x, self.y, self.scale, law)
    }
}

fn replay(x: &Mat, y: &[f64], scale: f64, law: Expr) -> Option<Expr> {
    let z = predict(&law, &Columns::new(x))?;
    let floor = 1e-12 * scale.min(1.);
    (fvu(&z, y)? <= 1e-22 && z.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + floor)).then_some(law)
}

fn num(v: f64) -> Expr {
    if v.abs() < 1e4 && (v - v.round()).abs() < 5e-14 { Expr::int(v.round() as i128) } else { Expr::float(v) }
}

fn project<const N: usize>(n: usize, row: impl Fn(usize) -> (f64, [f64; N])) -> Option<([f64; N], f64)> {
    let mut m = Mat::zeros(n, N);
    let mut z = Vec::with_capacity(n);
    for i in 0..n {
        let (t, a) = row(i);
        z.push(t);
        m.row_mut(i).copy_from_slice(&a);
    }
    let coeff: [f64; N] = solve(&mut m, &z)?.try_into().ok()?;
    let err = z.iter().enumerate().map(|(i, t)| (t - dot(&coeff, &row(i).1)).powi(2)).sum::<f64>();
    let loss = err / dot(&z, &z);
    loss.is_finite().then_some((coeff, loss))
}

fn fractional(p: &Pair<'_>) -> Option<Expr> {
    if !p.b.iter().all(|&b| b > 0. && b != 1.) {
        return None;
    }
    let log: Vec<_> = p.b.iter().map(|b| b.ln()).collect();
    let mut t = p.a.to_vec();
    for depth in 1..=2 {
        for v in &mut t {
            *v = v.tan();
        }
        let Some((c, loss)) = project(p.y.len(), |i| {
            let (t, b, l, y) = (t[i], p.b[i], log[i], p.y[i]);
            let w = 1. / (1. + t.abs());
            (w * y, [w, w * b, w * l, w / l, w * t, w * t * b, w * t * l, w * t / l, -w * t * y])
        }) else {
            continue;
        };
        if loss > 1e-20 {
            continue;
        }
        let (a, b) = p.vars();
        let t = if depth == 1 { a.tan() } else { a.tan().tan() };
        let basis = [Expr::one(), b.clone(), b.log(), b.log().recip()];
        let regular = Expr::sum((0..4).map(|j| num(c[j]) * basis[j].clone()));
        let residue = Expr::sum((0..4).map(|j| num(c[4 + j] - c[8] * c[j]) * basis[j].clone()));
        let law = regular + t.clone() * residue / (Expr::one() + num(c[8]) * t);
        if let Some(e) = p.replay(law) {
            return Some(e);
        }
    }
    None
}

fn moving_zero(p: &Pair<'_>) -> Option<Expr> {
    for factor in [false, true] {
        let h: Vec<_> = p.y.iter().zip(p.b).map(|(&y, &b)| if factor { y / b } else { y }).collect();
        let peak = h.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?.0;
        if !h[peak].is_finite() || norm(&h) > 5. * h[peak].abs() {
            continue;
        }
        let s = p.a[peak];
        let Some(([u, v, w, r, t, z], loss)) = project(h.len(), |i| {
            let (a, b) = (p.a[i], p.b[i]);
            let k = (a - s).atan();
            (h[i] * k, [k, a * k, b * k, 1., a, b])
        }) else {
            continue;
        };
        if loss > 0.04 {
            continue;
        }
        let Some([u, v, w, r, t, z, s]) = fit(h.len(), 7, [u, v, w, r, t, z, s], |i, [u, v, w, r, t, z, s]| {
            let (a, b) = (p.a[i], p.b[i]);
            let d = a - s;
            let k = d.atan();
            let rem = h[i] - u - v * a - w * b;
            (rem * k - r - t * a - z * b, [k, a * k, b * k, 1., a, b, rem / (1. + d * d)])
        }) else {
            continue;
        };
        let (a, b) = p.vars();
        let trend = num(u) + num(v) * a.clone() + num(w) * b.clone();
        let rem = num(r) + num(t) * a.clone() + num(z) * b.clone();
        let law = trend + rem / (a - num(s)).atan();
        if let Some(e) = p.replay(if factor { b * law } else { law }) {
            return Some(e);
        }
    }
    None
}

fn logarithmic(p: &Pair<'_>, order: &[usize]) -> Option<Expr> {
    let n = p.y.len();
    let span = ptp(p.y);
    let center = median(p.y);
    let distance = ptp(p.a) / n as f64;
    for direction in [1., -1.] {
        let lower = direction * p.a[if direction > 0. { order[0] } else { order[n - 1] }];
        let l: Vec<_> = p.a.iter().map(|&a| (direction * a - lower + distance).ln()).collect();
        for mult in [12., -12., 6., -6., 3., -3.] {
            let k = mult / span;
            let g: Vec<_> = p.y.iter().map(|y| (k * (y - center)).exp()).collect();
            let Some(([s, ..], loss)) = project(n, |i| {
                let a = direction * p.a[i];
                (g[i] * a, [g[i], l[i], a * l[i], 1., a])
            }) else {
                continue;
            };
            if loss > 0.001 {
                continue;
            }
            let Some(([u, v, w], loss)) = project(n, |i| {
                let t = direction * p.a[i] - s;
                (t * g[i], [t * l[i], t, 1.])
            }) else {
                continue;
            };
            if loss > 0.01 {
                continue;
            }
            let Some([h, s, k, u, v, w]) = fit(n, 12, [distance.ln(), s, k, u, v, w], |i, [h, s, k, u, v, w]| {
                let a = direction * p.a[i];
                let d = a - lower + h.exp();
                let t = a - s;
                let l = d.ln();
                let y = p.y[i] - center;
                let g = (k * y).exp();
                let r = g - u * l - v;
                (w - t * r, [-t * u * h.exp() / d, -r, t * y * g, -t * l, -t, -1.])
            }) else {
                continue;
            };
            let q = lower - h.exp();
            if k.abs() * span < 0.01 || q >= lower {
                continue;
            }
            let a = num(direction) * Expr::sym(p.axis);
            let g = num(u) * (a.clone() - num(q)).log() + num(v) + num(w) / (a - num(s));
            if let Some(e) = p.replay(num(center) + g.log() / num(k)) {
                return Some(e);
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=10).contains(&x.cols()) || y.len() < 80 {
        return None;
    }
    if x.cols() > 2 {
        return hinge::propose(x, y);
    }
    let span = ptp(y);
    if !span.is_normal() {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    let peak = max_abs(y);
    let pole = peak > 4. * scale;
    let cols = [x.col(0), x.col(1)];
    for axis in 0..2 {
        let p = Pair { x, y, a: &cols[axis], b: &cols[1 - axis], axis, scale };
        let mut order: Vec<_> = (0..y.len()).collect();
        order.sort_unstable_by(|&i, &j| p.a[i].total_cmp(&p.a[j]));
        let variation = order.windows(2).map(|w| (y[w[0]] - y[w[1]]).abs()).sum::<f64>();
        let smooth = variation < 10. * span && peak < 20. * scale;
        let found = powers::propose(&p, smooth)
            .or_else(|| if pole { fractional(&p).or_else(|| moving_zero(&p)) } else { None })
            .or_else(|| if smooth { logarithmic(&p, &order) } else { None })
            .or_else(|| if !pole { folds::propose(&p, &mut order) } else { None });
        if found.is_some() {
            return found;
        }
    }
    hinge::propose(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transfer(f: impl Fn(f64, f64) -> (f64, f64, f64)) {
        let sample = |n: usize, offset: f64| {
            let mut x = Mat::zeros(n, 2);
            let mut y = Vec::with_capacity(n);
            for i in 0..n {
                let t = (i as f64 + offset) / n as f64;
                let s = ((i as f64 + offset) * 0.6180339887498949).fract();
                let (a, b, z) = f(t, s);
                x[(i, 0)] = a;
                x[(i, 1)] = b;
                y.push(z);
            }
            (x, y)
        };
        let (x, mut y) = sample(347, 0.41);
        let law = propose(&x, &y).expect("no continuation");
        let (fresh, z) = sample(79, 0.93);
        let prediction = predict(&law, &Columns::new(&fresh)).unwrap();
        for (u, v) in prediction.into_iter().zip(z) {
            assert!((u - v).abs() <= 1e-10 * (1. + v.abs()), "{law}");
        }
        y[11] += 0.03 * ptp(&y);
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn confluent_generator_on_either_side_of_a_division() {
        for reciprocal in [true, false] {
            transfer(|t, s| {
                let (a, b) = (6. * s - 2.7, 0.3 + 2.2 * t);
                let z = 0.8 - 0.31 * a + 0.65 * b + (0.9 * (a + 1.4).powi(3) + 0.011) * b.powf(a);
                (b, a, if reciprocal { z.recip() } else { z / b })
            });
        }
    }

    #[test]
    fn opposite_radical_sheet_and_log_sidebands() {
        transfer(|t, s| {
            let (a, b) = (0.25 + 3.4 * t, 0.2 + 2.9 * s);
            (b, a, a.powf(1. / (0.7 + (0.9 * a.powi(4) / b.powi(2) + 0.3 * a / b.powi(3)).sqrt())))
        });
        transfer(|t, s| {
            let a = 0.3 + 2.4 * t;
            let h = 1.03 * a.powi(3);
            let z = (0.25 + 0.34 * h.cos() + (0.43 - 0.8 * h.sin()) * a.ln()).exp();
            (a, s, z - 0.96 * a)
        });
    }

    #[test]
    fn moving_and_composed_divisors() {
        transfer(|t, s| {
            let (a, b) = (6. * s - 3., 2. * t - 1.);
            (b, a, 1.1 * b - 0.2 + (1.4 + 0.37 * b) / (a + 0.8).atan())
        });
        transfer(|t, s| {
            let (a, b) = (3.4 * s - 1.6, 0.4 + 2. * t);
            (b, a, 0.27 * b.ln() + (1. - 0.4 * b) / (1. + 0.7 * a.tan().tan()))
        });
    }

    #[test]
    fn doubly_logarithmic_branch_with_external_pole() {
        transfer(|t, s| {
            let a = 5. * t - 2.;
            (s, a, 1.6 * (-0.7 * (a + 2.).ln() + 1.2 / (3. - a) + 0.4).ln())
        });
    }

    #[test]
    fn high_order_and_singular_modulated_carriers() {
        transfer(|t, s| {
            let (a, b) = (7. * t - 3.5, 2. * s - 0.3);
            (a, b, 0.3 - 1.5 * b + 0.8 * (3.6 + 0.75 * a.powi(6)).cos())
        });
        transfer(|t, s| {
            let (a, b) = (5. * t - 2.5, 3. * s - 1.5);
            let phase = 0.16 + 1.28 * (0.29 * a).sin() - 0.25 * (0.29 * a).cos() + (-1.6 + 0.28 * b) / a;
            (b, a, -0.61 + 2.3 * phase.sin())
        });
    }
}
