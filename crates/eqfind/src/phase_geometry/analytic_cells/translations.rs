use super::{Cell, Expr, Mat, N, Trace, all_finite, constant, dot, max_abs, norm, peel};
use crate::phase_geometry::solve;
use eqfind_core::linalg::QrFactor;

fn oblique(cell: &Cell, a: usize, b: usize) -> Option<Expr> {
    let x = cell.axis(a);
    let y = cell.axis(b);
    let log = y.map(|v| v.abs().ln());
    if !all_finite(&log) || log.contains(&0.) {
        return None;
    }
    for sign in [1, -1] {
        let t: Trace = std::array::from_fn(|r| x[r] + sign as f64 * y[r]);
        if t.iter().any(|&v| v < 0.) {
            continue;
        }
        let root = t.map(f64::sqrt);
        let mut basis = Vec::with_capacity(24);
        for p in 0..4 {
            for k in -1..=1 {
                let c: Trace = std::array::from_fn(|r| root[r].powi(p) * log[r].powi(k));
                basis.push(c);
                basis.push(std::array::from_fn(|r| c[r] * y[r]));
            }
        }
        let Some(terms) = peel::recover(&basis, &cell.target) else { continue };
        if !terms.iter().any(|t| t.0 / 6 % 2 != 0) {
            continue;
        }
        let v = Expr::sym(b);
        let u = (Expr::sym(a) + sign * &v).sqrt();
        let l = v.abs().log();
        let law = Expr::sum(terms.into_iter().map(|(i, c, _)| constant(c) * u.powi((i / 6) as i64) * l.powi((i / 2 % 3) as i64 - 1) * v.powi((i % 2) as i64)));
        if let Some(law) = cell.replay(law) {
            return Some(law);
        }
    }
    None
}

struct Profile<'a> {
    cell: &'a Cell<'a>,
    axis: usize,
    u: Trace,
    smoother: QrFactor,
    y: [f64; N],
    uy: [f64; N],
}

const ORDER: usize = 16;

impl<'a> Profile<'a> {
    fn new(cell: &'a Cell<'a>, axis: usize) -> Option<Self> {
        let u = cell.axis(axis);
        let lo = u.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = u.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if hi <= lo || (hi - lo) > 3. * lo.max(-hi) {
            return None;
        }
        let mut basis = Mat::zeros(N, ORDER);
        for (i, &x) in u.iter().enumerate() {
            let t = 2. * (x - lo) / (hi - lo) - 1.;
            let row = basis.row_mut(i);
            row[0] = 1.;
            row[1] = t;
            for j in 2..ORDER {
                row[j] = 2. * t * row[j - 1] - row[j - 2];
            }
        }
        let smoother = QrFactor::new(&basis);
        let mut y = cell.target;
        let mut uy = std::array::from_fn(|i| u[i] * y[i]);
        smoother.apply_qt(&mut y);
        smoother.apply_qt(&mut uy);
        if norm(&y[ORDER..]) < 1e-12 * norm(&y) {
            return None;
        }
        Some(Self { cell, axis, u, smoother, y, uy })
    }

    fn locate(&self, mut g: Trace) -> Option<f64> {
        if !all_finite(&g) {
            return None;
        }
        self.smoother.apply_qt(&mut g);
        let (y, z, v) = (&self.y[ORDER..], &self.uy[ORDER..], &g[ORDER..]);
        let (a, b, c) = (dot(y, y), dot(y, v), dot(v, v));
        let det = a * c - b * b;
        if det <= 1e-10 * a * c {
            return None;
        }
        let (p, q) = (dot(y, z), dot(v, z));
        let (s, k) = ((p * c - q * b) / det, (q * a - p * b) / det);
        let error: f64 = (0..v.len()).map(|i| (z[i] - s * y[i] - k * v[i]).powi(2)).sum();
        (error <= 1e-10 * dot(z, z) && s.abs() <= 8. * max_abs(&self.u)).then_some(s)
    }

    fn reconstruct(&self, shift: f64, g: &Trace, expr: impl Fn() -> Expr) -> Option<Expr> {
        let mut law = Mat::zeros(N, 4);
        for (i, row) in law.as_mut_slice().as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let u = self.u[i];
            let d = u - shift;
            if d == 0. {
                return None;
            }
            let l = d.abs().ln();
            row.copy_from_slice(&[u * l, g[i] / d, l, 1.]);
        }
        for width in [2, 4] {
            let mut s = shift;
            let mut value = [0.; 4];
            let mut a = Mat::from_fn(N, width, |i, j| law[(i, j)]);
            let Some(beta) = solve(&mut a, &self.cell.target) else { continue };
            value[..width].copy_from_slice(&beta);
            let mut jac = Mat::zeros(N, width + 1);
            for _ in 0..6 {
                let mut err = [0.; N];
                for (i, r) in err.iter_mut().enumerate() {
                    let u = self.u[i];
                    let d = u - s;
                    let l = d.abs().ln();
                    let features = [u * l, g[i] / d, l, 1.];
                    *r = self.cell.target[i] - dot(&features, &value);
                    jac.row_mut(i)[..width].copy_from_slice(&features[..width]);
                    jac[(i, width)] = (value[1] * g[i] / d - value[0] * u - value[2]) / d;
                }
                let Some(step) = solve(&mut jac, &err) else { break };
                for (v, t) in value.iter_mut().zip(&step[..width]) {
                    *v += t;
                }
                s += step[width];
            }
            if !s.is_finite() || !all_finite(&value) || value[1] == 0. {
                continue;
            }
            for number in [constant as fn(f64) -> Expr, Expr::float] {
                let x = Expr::sym(self.axis);
                let d = &x - number(s);
                let result = (number(value[0]) * x + number(value[2])) * d.abs().log() + number(value[1]) * expr() / d + number(value[3]);
                if let Some(law) = self.cell.replay(result) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn carriers(&self, b: usize) -> Option<Expr> {
        let x = self.cell.axis(b);
        for sine in [true, false] {
            let wave = if sine { x.map(f64::sin) } else { x.map(f64::cos) };
            for log in [false, true] {
                let base = if log { x.map(|v| v.abs().ln()) } else { x };
                for sign in [1, -1] {
                    let g: Trace = std::array::from_fn(|i| (base[i] + sign as f64 * wave[i]).sqrt());
                    if let Some(s) = self.locate(g)
                        && let Some(law) = self.reconstruct(s, &g, || {
                            let v = Expr::sym(b);
                            let carrier = if sine { v.sin() } else { v.cos() };
                            let t = if log { v.abs().log() } else { v };
                            (t + sign * carrier).sqrt()
                        })
                    {
                        return Some(law);
                    }
                }
            }
            if let Some(s) = self.locate(wave)
                && let Some(law) = self.reconstruct(s, &wave, || if sine { Expr::sym(b).sin() } else { Expr::sym(b).cos() })
            {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn recover(cell: &Cell) -> Option<Expr> {
    if cell.x.cols() < 2 {
        return None;
    }
    for i in 0..cell.x.cols() {
        let profile = Profile::new(cell, i);
        for j in 0..cell.x.cols() {
            if i == j {
                continue;
            }
            if let Some(law) = profile.as_ref().and_then(|p| p.carriers(j)).or_else(|| oblique(cell, i, j)) {
                return Some(law);
            }
        }
    }
    None
}
