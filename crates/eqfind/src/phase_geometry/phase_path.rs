use std::f64::consts::{FRAC_PI_2, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::median;
use eqfind_core::{Columns, Expr, Mat};
use eqfind_linalg::lstsq_gelsy;

const PATCH: usize = 12;

#[derive(Clone, Copy)]
struct Row {
    i: usize,
    y: f64,
    w: f64,
    u: f64,
    v: f64,
}

fn band(rows: &[Row]) -> Option<(f64, f64)> {
    let mut a = 0.;
    for _ in 0..16 {
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        let (mut left, mut right) = (&rows[0], &rows[0]);
        for r in rows {
            let width = a * r.w.abs();
            if r.y - width > lo {
                lo = r.y - width;
                left = r;
            }
            if r.y + width < hi {
                hi = r.y + width;
                right = r;
            }
        }
        let next = (left.y - right.y) / (left.w.abs() + right.w.abs());
        if next > a {
            a = next;
            continue;
        }
        if a == 0. || !a.is_finite() {
            return None;
        }
        let b = 0.5 * (lo + hi);
        let (mut mean, mut energy, mut edges) = (0., 0., 0);
        for r in rows {
            let z = (r.y - b) / (a * r.w);
            mean += z;
            energy += z * z;
            edges += usize::from(z.abs() > 0.95);
        }
        let n = rows.len() as f64;
        return (mean.abs() < 0.22 * n && (0.38..0.62).contains(&(energy / n)) && (0.11..0.32).contains(&(edges as f64 / n))).then_some((b, a));
    }
    None
}

fn wrap(t: f64) -> f64 {
    t - TAU * (t / TAU).round()
}

type Params = [f64; 7];

fn lift(rows: &[Row], b: f64, a: f64, mut visit: impl FnMut(Params) -> Option<Expr>) -> Option<Expr> {
    let angle: [f64; PATCH] = std::array::from_fn(|i| ((rows[i].y - b) / (a * rows[i].w)).clamp(-1., 1.).acos());
    let weight = angle.map(|t| t.sin() + 0.05);
    let mut best = 0.;
    let mut anchors = None;
    for i in 0..PATCH {
        for j in i + 1..PATCH {
            for k in j + 1..PATCH {
                let (r, s, t) = (rows[i], rows[j], rows[k]);
                let det = (s.u - r.u) * (t.v - r.v) - (t.u - r.u) * (s.v - r.v);
                let score = det.abs() * weight[i] * weight[j] * weight[k];
                if score > best {
                    anchors = Some((i, j, k, det));
                    best = score;
                }
            }
        }
    }
    let (i, j, k, det) = anchors?;
    let (r, s, t) = (rows[i], rows[j], rows[k]);
    let plane = |x: f64, y: f64, z: f64| {
        let p = ((y - x) * (t.v - r.v) - (z - x) * (s.v - r.v)) / det;
        let q = ((z - x) * (s.u - r.u) - (y - x) * (t.u - r.u)) / det;
        (x - p * r.u - q * r.v, p, q)
    };
    let (h, p, q) = plane(r.u.powi(3), s.u.powi(3), t.u.powi(3));
    let residual = |r: Row| r.u.powi(3) - h - p * r.u - q * r.v;
    let strength = |l: usize| residual(rows[l]).abs() * weight[l];
    let l = (0..PATCH).filter(|m| ![i, j, k].contains(m)).max_by(|&m, &n| strength(m).total_cmp(&strength(n)))?;
    let delta = residual(rows[l]);
    if delta == 0. {
        return None;
    }
    let sheets = |angle: f64| {
        (0..=16).flat_map(move |n| {
            let turn = TAU * if n % 2 == 0 { n / 2 } else { -(n + 1) / 2 } as f64;
            [turn + angle, turn - angle]
        })
    };
    for y in sheets(angle[j]) {
        for z in sheets(angle[k]) {
            let (origin, u, v) = plane(angle[i], y, z);
            let estimate = origin + u * rows[l].u + v * rows[l].v;
            for target in [angle[l], -angle[l]] {
                let c = wrap(target - estimate) / delta;
                let (o, du, dv) = (origin - h * c, u - p * c, v - q * c);
                if (0..PATCH).all(|m| {
                    let r = rows[m];
                    let phase = o + du * r.u + dv * r.v + c * r.u.powi(3);
                    (wrap(phase).abs() - angle[m]).abs() < 0.09
                }) && let Some(law) = visit([b, a, wrap(o), du, dv, c, 0.])
                {
                    return Some(law);
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq)]
enum Curve {
    Cubic,
    Quintic,
    Sine,
}

fn refine(rows: &[Row], p: &mut Params, curve: Curve, steps: usize) -> Option<f64> {
    let n = if curve == Curve::Cubic { 6 } else { 7 };
    let mut jac = Mat::zeros(rows.len(), n);
    let mut residual = vec![0.; rows.len()];
    for step in 0..=steps {
        let [b, a, o, du, dv, c, k] = *p;
        let (mut loss, mut energy) = (0., 0.);
        for (i, r) in rows.iter().enumerate() {
            let (g, dk) = if curve == Curve::Sine {
                let (s, t) = (k * r.u).sin_cos();
                (s, c * r.u * t)
            } else {
                (r.u.powi(3), r.u.powi(5))
            };
            let mut phase = o + du * r.u + dv * r.v + c * g;
            if curve == Curve::Quintic {
                phase += k * dk;
            }
            let (s, t) = phase.sin_cos();
            let d = -a * r.w * s;
            let e = r.y - (b + a * r.w * t);
            loss += e * e;
            energy += (a * r.w).powi(2);
            if step < steps {
                let w = 1. / (1. + phase.abs());
                let d = w * d;
                residual[i] = w * e;
                jac.row_mut(i).copy_from_slice(&[w, w * r.w * t, d, d * r.u, d * r.v, d * g, d * dk][..n]);
            }
        }
        let err = (loss / energy).sqrt();
        if !err.is_finite() || err > 0.2 {
            return None;
        }
        if step == steps || err == 0. {
            return Some(err);
        }
        let fit = lstsq_gelsy(&jac, &residual, Some(1e-14)).ok()?;
        if fit.rank != n {
            return None;
        }
        for (v, d) in p.iter_mut().zip(fit.x) {
            *v += d;
        }
    }
    unreachable!()
}

struct Path {
    common: Option<usize>,
    scale: Option<usize>,
    u: usize,
    v: usize,
    product: bool,
}

impl Path {
    fn expr(&self, p: Params, curve: Curve, real_power: bool) -> Expr {
        let [b, a, o, du, dv, c, k] = p;
        let number = |x: f64| {
            if x.abs() < 1e-12 {
                Expr::zero()
            } else if (x - 1.).abs() < 1e-14 {
                Expr::one()
            } else {
                Expr::float(x)
            }
        };
        let u = Expr::sym(self.u);
        let mut v = Expr::sym(self.v);
        if self.product {
            v = u.clone() * v;
        }
        let mut phase = number(du) * &u + number(dv) * v;
        if c.abs() >= 1e-12 {
            let child = if curve == Curve::Sine {
                (number(k) * u).sin()
            } else if real_power {
                u.pow(&Expr::float(3.))
            } else {
                u.powi(3)
            };
            phase = phase + number(c) * child;
        }
        let quadrant = (o / FRAC_PI_2).round();
        phase = phase + number(o - quadrant * FRAC_PI_2);
        let wave = match (quadrant as i32).rem_euclid(4) {
            0 => phase.cos(),
            1 => -phase.sin(),
            2 => -phase.cos(),
            _ => phase.sin(),
        };
        let factor = |i: Option<usize>| i.map_or_else(Expr::one, Expr::sym);
        factor(self.common) * (number(b) + number(a) * factor(self.scale) * wave)
    }

    fn continue_path(&self, x: &Mat, y: &[f64], rows: &[Row], mut p: Params) -> Option<Expr> {
        let patch = &rows[..PATCH];
        let mut curve = Curve::Cubic;
        if refine(patch, &mut p, curve, 5)? > 1e-11 {
            refine(patch, &mut p, Curve::Quintic, 3)?;
            let k = (-20. * p[6] / p[5]).sqrt();
            if !(k > 0. && k.is_finite()) {
                return None;
            }
            p[5] *= -6. / k.powi(3);
            p[3] -= p[5] * k;
            p[6] = k;
            curve = Curve::Sine;
            if refine(patch, &mut p, curve, 7)? > 1e-9 {
                return None;
            }
        }
        if refine(&rows[..2 * PATCH], &mut p, curve, 3)? > 1e-9 {
            return None;
        }
        if refine(rows, &mut p, curve, 3)? > 1e-9 {
            return None;
        }
        let cols = Columns::new(x);
        let floor = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        let mut best = None;
        let mut loss = 1e-22;
        let chirp = curve == Curve::Cubic && p[5].abs() >= 1e-12;
        for &real in if chirp { &[false, true][..] } else { &[false][..] } {
            let law = self.expr(p, curve, real);
            let Some(pred) = predict(&law, &cols) else { continue };
            if let Some(err) = fvu(&pred, y)
                && err < loss
                && pred.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor)
            {
                best = Some(law);
                loss = err;
            }
        }
        best
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 64 || n != y.len() || !(1..=9).contains(&d) {
        return None;
    }
    let mut rows = Vec::with_capacity(n);
    let factors = || std::iter::once(None).chain((0..d).map(Some));
    for common in factors() {
        for scale in factors() {
            rows.clear();
            let mut max_w = 0_f64;
            for (i, &t) in y.iter().enumerate() {
                let m = common.map_or(1., |j| x[(i, j)]);
                let w = scale.map_or(1., |j| x[(i, j)]);
                if m != 0. && w != 0. {
                    max_w = max_w.max(w.abs());
                    rows.push(Row { i, y: t / m, w, u: 0., v: 0. });
                }
            }
            if rows.len() < 2 * PATCH {
                continue;
            }
            let Some((b, a)) = band(&rows) else { continue };
            rows.retain(|r| r.w.abs() > 0.05 * max_w);
            if rows.len() < 2 * PATCH {
                continue;
            }
            for u in 0..d {
                for r in &mut rows {
                    r.u = x[(r.i, u)];
                }
                rows.sort_unstable_by(|s, t| s.u.abs().total_cmp(&t.u.abs()));
                for v in 0..d {
                    for product in [false, true] {
                        if !product && u == v {
                            continue;
                        }
                        for r in &mut rows {
                            r.v = x[(r.i, v)] * if product { r.u } else { 1. };
                        }
                        let path = Path { common, scale, u, v, product };
                        if let Some(law) = lift(&rows, b, a, |p| path.continue_path(x, y, &rows, p)) {
                            return Some(law);
                        }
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

    fn transfer(text: &str, d: usize) {
        let mut rng = Generator::new(17963);
        let x = Mat::from_vec(384, d, rng.uniform_vec(-6., 6., 384 * d));
        let truth = parse(text).unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap_or_else(|| panic!("missed {text}"));
        let fresh = Columns::new(&Mat::from_vec(81, d, rng.uniform_vec(-10., 10., 81 * d)));
        assert!(fvu(&fresh.eval(&law), &fresh.eval(&truth)).unwrap() < 1e-22, "{text} -> {law}");
        y[76] = -y[76];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn signed_bypass_and_independent_slopes() {
        transfer("x3*(0.62-1.34*x0*sin(2.71*x2+3.41*x1-1.08))", 4);
    }

    #[test]
    fn odd_modulation_and_unrelated_amplitude() {
        transfer("0.3-1.4*x1*cos(0.72+8.3*x2*x0-1.67*x2-2.45*sin(2.4*x2))", 3);
    }

    #[test]
    fn distant_turns_and_even_drift() {
        transfer("1.81*sin(37.15*x0**3-2.37*x0**2+1.635*x0+0.32)", 1);
    }
}
