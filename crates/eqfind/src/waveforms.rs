use eqfind_core::linalg::{lstsq_gelsy, max_abs, median, ptp};
use eqfind_core::{Columns, Expr, Mat};

use crate::imitation::matched;
use crate::{angles, winding};

const EPS: f64 = 1e-8;

struct Wave {
    values: Vec<f64>,
    trend: Expr,
    amplitude: Expr,
    root: bool,
}

impl Wave {
    fn restore(&self, wave: Expr) -> Expr {
        if self.root { &self.amplitude * (&self.trend + wave).sqrt() } else { &self.trend + &self.amplitude * wave }
    }
}

#[derive(Copy, Clone)]
enum Envelope {
    Unit,
    Power(usize, i64),
    Ratio(usize, usize, i64, i64),
}

impl Envelope {
    fn fill(self, cols: &Columns, out: &mut [f64]) {
        match self {
            Self::Unit => out.fill(1.),
            Self::Power(i, p) => {
                for (v, &x) in out.iter_mut().zip(cols.col(i)) {
                    *v = match p {
                        1 => x.sqrt(),
                        -1 => 1. / x.sqrt(),
                        2 => x,
                        _ => 1. / x,
                    };
                }
            }
            Self::Ratio(i, j, p, q) => {
                for ((v, &x), &z) in out.iter_mut().zip(cols.col(i)).zip(cols.col(j)) {
                    let a = if p == 1 { x.sqrt() } else { x };
                    *v = a / if q == 1 { z } else { z * z };
                }
            }
        }
    }

    fn expr(self) -> Expr {
        match self {
            Self::Unit => Expr::one(),
            Self::Power(i, p) => Expr::sym(i).powr(p.into(), 2),
            Self::Ratio(i, j, p, q) => Expr::sym(i).powr(p.into(), 2) / Expr::sym(j).powi(q),
        }
    }
}

fn envelopes(d: usize) -> Vec<Envelope> {
    let mut list = vec![Envelope::Unit];
    for i in 0..d {
        list.extend([2, -2, 1, -1].map(|p| Envelope::Power(i, p)));
        for j in 0..d {
            if i != j {
                list.extend([(2, 1), (2, 2), (1, 1)].map(|(p, q)| Envelope::Ratio(i, j, p, q)));
            }
        }
    }
    list
}

fn plausible(z: &[f64]) -> bool {
    let mut edges = 0;
    for v in z {
        if !v.is_finite() || v.abs() > 1. + EPS {
            return false;
        }
        if v.abs() > 0.93 {
            edges += 1;
        }
    }
    edges >= z.len() / 20 && ptp(z) > 0.91 && z.iter().any(|v| v.abs() < 0.2)
}

fn slope(t: &[f64], v: &[f64]) -> Option<f64> {
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for (&a, &b) in t.iter().zip(v) {
        if b == 0. {
            if a.abs() > 1. + EPS {
                return None;
            }
            continue;
        }
        let u = (a - 1. - EPS) / b;
        let w = (a + 1. + EPS) / b;
        lo = lo.max(u.min(w));
        hi = hi.min(u.max(w));
        if lo > hi {
            return None;
        }
    }
    let c = lo * 0.5 + hi * 0.5;
    if !(c.is_finite() && hi - lo < 0.1 * c.abs()) {
        return None;
    }
    (0..=5).find_map(|k| {
        let scale = 10f64.powi(k);
        let gain = (c * scale).round() / scale;
        (gain != 0. && gain >= lo && gain <= hi).then_some(gain)
    })
}

fn backgrounds(x: &Mat, y: &[f64], names: &[(usize, usize)], bank: &[Vec<f64>]) -> Vec<(Expr, Vec<f64>)> {
    let d = x.cols();
    let mut out = Vec::new();
    let intercept = vec![1.; y.len()];
    for count in [d, bank.len()] {
        let mut weights = vec![1.; y.len()];
        let mut terms = Vec::new();
        for _ in 0..4 {
            let design = Mat::from_fn(y.len(), count + 1, |i, j| if j == 0 { weights[i] } else { weights[i] * bank[j - 1][i] });
            let rhs: Vec<_> = y.iter().zip(&weights).map(|(t, w)| t * w).collect();
            let Ok(fit) = lstsq_gelsy(&design, &rhs, Some(1e-10)) else { break };
            let mut r: Vec<_> = y.iter().map(|t| t - fit.x[0]).collect();
            for (v, c) in bank.iter().zip(&fit.x[1..]) {
                for (t, a) in r.iter_mut().zip(v) {
                    *t -= a * c;
                }
            }
            let floor = (0.05 * median(&r.iter().map(|a| a.abs()).collect::<Vec<_>>())).max(1e-12);
            for (w, a) in weights.iter_mut().zip(&r) {
                *w = a.abs().max(floor).sqrt().recip();
            }
            terms = fit.x;
        }
        if terms.is_empty() {
            continue;
        }
        let mut residual = y.to_vec();
        let mut pieces = Vec::new();
        for (k, c) in terms.iter().skip(1).enumerate() {
            let n = c.round();
            if n == 0. || n.abs() > 8. {
                continue;
            }
            let (i, j) = names[k];
            let atom = if j == d { Expr::sym(i) } else { Expr::sym(i) * Expr::sym(j) };
            pieces.push(Expr::int(n as i128) * atom);
            for (t, a) in residual.iter_mut().zip(&bank[k]) {
                *t -= a * n;
            }
        }
        if pieces.is_empty() || pieces.len() > 6 {
            continue;
        }
        let expr = Expr::sum(pieces);
        if let Some(b) = slope(&residual, &intercept) {
            out.push((&expr + &eqfind_core::constants::constant(b), residual.iter().map(|t| t - b).collect()));
        }
        out.push((expr, residual));
    }
    out
}

fn isolate(x: &Mat, y: &[f64]) -> Option<Wave> {
    let (n, d) = x.shape();
    let cols = Columns::new(x);
    let mut names: Vec<_> = (0..d).map(|i| (i, d)).collect();
    names.extend((0..d).flat_map(|i| (i..d).map(move |j| (i, j))));
    let bank: Vec<Vec<_>> =
        names.iter().map(|&(i, j)| if j == d { x.col(i) } else { x.col_iter(i).zip(x.col_iter(j)).map(|(a, b)| a * b).collect() }).collect();
    if bank.iter().flatten().any(|a| !a.is_finite()) {
        return None;
    }
    let list = envelopes(d);
    let mut amp = vec![0.; n];
    let mut scaled = vec![0.; n];
    let mut z = vec![0.; n];
    for &mask in &list {
        mask.fill(&cols, &mut amp);
        for ((v, a), b) in scaled.iter_mut().zip(y).zip(&amp) {
            *v = a / b;
        }
        if !scaled.iter().all(|v| v.is_finite()) {
            continue;
        }
        if plausible(&scaled) {
            return Some(Wave { values: scaled, trend: Expr::zero(), amplitude: mask.expr(), root: false });
        }
        for (v, &(i, j)) in bank.iter().zip(&names) {
            let Some(c) = slope(&scaled, v) else { continue };
            for ((q, a), b) in z.iter_mut().zip(&scaled).zip(v) {
                *q = a - c * b;
            }
            if plausible(&z) {
                let m = mask.expr();
                let atom = if j == d { Expr::sym(i) } else { Expr::sym(i) * Expr::sym(j) };
                return Some(Wave { values: z, trend: &m * &(eqfind_core::constants::constant(c) * atom), amplitude: m, root: false });
            }
        }
        if matches!(mask, Envelope::Unit | Envelope::Power(_, 2)) && scaled.iter().all(|t| *t >= 0.) {
            for t in &mut scaled {
                *t *= *t;
            }
            for (i, u) in bank.iter().enumerate() {
                for (j, v) in bank[..i].iter().enumerate() {
                    for (a, b) in [(1., 1.), (1., -1.), (-1., 1.)] {
                        if !(0..n).all(|k| {
                            z[k] = scaled[k] - a * u[k] - b * v[k];
                            z[k].abs() <= 1. + EPS
                        }) || !plausible(&z)
                        {
                            continue;
                        }
                        let term = |id: usize| {
                            let (l, r) = names[id];
                            if r == d { Expr::sym(l) } else { Expr::sym(l) * Expr::sym(r) }
                        };
                        let trend = Expr::int(a as i128) * term(i) + Expr::int(b as i128) * term(j);
                        return Some(Wave { values: z, trend, amplitude: mask.expr(), root: true });
                    }
                }
            }
        }
    }
    for (trend, r) in backgrounds(x, y, &names, &bank) {
        for &mask in &list {
            mask.fill(&cols, &mut amp);
            for ((v, a), b) in z.iter_mut().zip(&r).zip(&amp) {
                *v = a / b;
            }
            if plausible(&z) {
                return Some(Wave { values: z, trend, amplitude: mask.expr(), root: false });
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(0.05..1e12).contains(&max_abs(y)) {
        return None;
    }
    let mask = isolate(x, y)?;
    let wave = &mask.values;
    let signed = wave.iter().any(|v| *v < -EPS) && wave.iter().any(|v| *v > EPS);
    if signed && let Some(expr) = winding::propose(x, wave) {
        let model = mask.restore(expr);
        if matched(&model, "winding", x, y).is_some() {
            return Some(model);
        }
    }
    let expr = angles::propose(x, wave, signed)?;
    let model = mask.restore(expr);
    matched(&model, "angles", x, y).map(|f| f.expression)
}

pub(super) fn compose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(0.05..1e12).contains(&max_abs(y)) {
        return None;
    }
    let mask = isolate(x, y)?;
    let phase = crate::phase_tree::propose(x, &mask.values)?;
    Some(mask.restore(phase))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::fvu;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(128, 6, Generator::new(seed).uniform_vec(1.1, 5., 768))
    }

    #[test]
    fn coupled_masks_and_hidden_roots_generalize() {
        let x = draw(318);
        let test = Columns::new(&draw(62));
        for formula in [
            "x2*sqrt(x0+x1**2+sin((x4*exp(-x3)+x5*(x0-x1**2))/(x2+x3)))",
            "x1*(x2+cos(x0*x4*(x3+0.731*x5**2)))/x4",
            "x2*x4-x0*x3+x5*cos(x4-x3+x2/(x1*x0)+1.23)**4/x1**2",
        ] {
            let truth = parse(formula).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let recovered = propose(&x, &y).unwrap_or_else(|| panic!("no law: {formula}"));
            assert!(fvu(&test.eval(&recovered), &test.eval(&truth)).unwrap() < 1e-17, "{recovered}");
        }
    }

    #[test]
    fn a_spurious_phase_collision_cannot_explain_corrupt_readings() {
        let x = draw(794);
        let mut y = Columns::new(&x).eval(&parse("cos(x3-x1+x2/(x0*x4)+0.4)**2").unwrap());
        assert!(propose(&x, &y).is_some());
        y.swap(24, 113);
        assert!(propose(&x, &y).is_none());
    }
}
