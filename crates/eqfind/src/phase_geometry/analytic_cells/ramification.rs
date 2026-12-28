use super::{Cell, Expr, Mat, N, Trace, all_finite, constant, dot, norm, peel};
use crate::phase_geometry::solve;

fn short(v: f64, relative: f64) -> f64 {
    let mut unit = 1.;
    for _ in 0..=10 {
        let c = (v * unit).round() / unit;
        if (c - v).abs() <= relative * v.abs().max(1.) {
            return c;
        }
        unit *= 10.;
    }
    v
}

fn centered(cell: &Cell, i: usize, j: usize) -> Option<Expr> {
    let u = cell.axis(i);
    let v = cell.axis(j);
    if u.contains(&0.) || v.contains(&0.) {
        return None;
    }
    let plane = Mat::from_fn(N, 4, |r, k| [1., u[r], v[r], u[r] * v[r]][k]);
    let z: Trace = std::array::from_fn(|r| u[r] * v[r] * cell.target[r]);
    let offset = solve(&mut plane.clone(), &z)?;
    let rem: Trace = std::array::from_fn(|r| z[r] - dot(plane.row(r), &offset));
    if !(1e-10..0.1).contains(&(norm(&rem) / norm(&z))) {
        return None;
    }
    let square = rem.map(|r| r * r);
    for k in 0..cell.x.cols() {
        if k == i || k == j {
            continue;
        }
        let w = cell.axis(k);
        for inv in [true, false] {
            let t = if inv { w.map(f64::recip) } else { w };
            if !all_finite(&t) {
                continue;
            }
            let mut lifted = Mat::from_fn(N, 25, |r, h| match h {
                0..4 => 2. * rem[r] * plane[(r, h)],
                4..13 => u[r].powi(((h - 4) / 3) as i32) * v[r].powi(((h - 4) % 3) as i32),
                _ => t[r] * t[r] * u[r].powi(((h - 13) / 4) as i32 - 1) * v[r].powi(((h - 13) % 4) as i32),
            });
            let Some(beta) = solve(&mut lifted, &square) else { continue };
            let center: [f64; 4] = std::array::from_fn(|m| offset[m] + beta[m]);
            for h in [1, 0] {
                let root = center[h] / center[h + 2];
                if !root.is_finite() {
                    continue;
                }
                for shift in [short(root, 1e-9), root] {
                    let g: Trace = std::array::from_fn(|r| t[r] * ((v[r] + shift) / u[r]).sqrt());
                    if !all_finite(&g) {
                        continue;
                    }
                    let mut a = Mat::from_fn(N, 8, |r, h| plane[(r, h % 4)] * if h < 4 { 1. } else { g[r] });
                    let Some(c) = solve(&mut a, &z) else { continue };
                    if !(0..N).all(|r| (z[r] - dot(plane.row(r), &c[..4]) - g[r] * dot(plane.row(r), &c[4..])).abs() < 1e-10 * z[r].abs()) {
                        continue;
                    }
                    let x = Expr::sym(i);
                    let y = Expr::sym(j);
                    let load = Expr::sym(k).powi(if inv { -1 } else { 1 }) * ((y.clone() + constant(shift)) / x.clone()).sqrt();
                    for precision in [1e-7, 1e-10, 0.] {
                        let poly = |p: &[f64]| {
                            let b = |j: usize| constant(short(p[j], precision));
                            b(0) + b(1) * &x + b(2) * &y + b(3) * &x * &y
                        };
                        let law = (poly(&c[..4]) + &load * poly(&c[4..])) / (&x * &y);
                        if let Some(law) = cell.replay(law) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

fn log_sections(cell: &Cell, i: usize, j: usize) -> Option<Expr> {
    let a = cell.axis(i);
    let b = cell.axis(j);
    if a.iter().any(|&v| v <= 0.) || b.contains(&0.) || cell.target.contains(&0.) {
        return None;
    }
    let l = b.map(|v| v.abs().ln());
    let mut words = vec![[1.; N], a.map(f64::ln), l, std::array::from_fn(|r| (a[r] + b[r]).abs().ln())];
    for m in 0..cell.x.cols() {
        if m == j {
            continue;
        }
        let x = cell.axis(m);
        words.push(std::array::from_fn(|r| x[r] * l[r] / b[r]));
    }
    if !words.iter().all(|w| all_finite(w)) {
        return None;
    }
    let root = a.map(|x| x.sqrt().sqrt());
    for p in [0, 4, 2, 1, -1, -2, -4] {
        let y = std::array::from_fn(|r| root[r].powi(p) / cell.target[r]);
        let Some(weights) = peel::recover(&words, &y) else { continue };
        let u = Expr::sym(i);
        let v = Expr::sym(j);
        let l = v.abs().log();
        let mut basis = vec![Expr::one(), u.log(), l.clone(), (&u + &v).abs().log()];
        basis.extend((0..cell.x.cols()).filter(|&m| m != j).map(|m| Expr::sym(m) * &l / &v));
        let denom = Expr::sum(weights.into_iter().map(|(h, c, _)| constant(c) * &basis[h]));
        if let Some(law) = cell.replay(u.sqrt().sqrt().powi(i64::from(p)) / denom) {
            return Some(law);
        }
    }
    None
}

pub(super) fn recover(cell: &Cell) -> Option<Expr> {
    for i in 0..cell.x.cols() {
        for j in 0..cell.x.cols() {
            if i == j {
                continue;
            }
            if let Some(law) = log_sections(cell, i, j).or_else(|| if cell.x.cols() >= 3 { centered(cell, i, j) } else { None }) {
                return Some(law);
            }
        }
    }
    None
}
