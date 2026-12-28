use super::{Curve, fit};
use eqfind_core::linalg::{eigh, norm};
use eqfind_core::{Expr, Mat};

fn jet(x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    const MID: usize = 5;
    let mut weights = [1.; 11];
    for (i, w) in weights.iter_mut().enumerate() {
        for (j, &b) in x.iter().enumerate() {
            if i != j {
                *w /= (x[i] - b) / (x[10] - x[0]);
            }
        }
    }
    let mut a = [0.; 11];
    for i in 0..11 {
        if i != MID {
            a[i] = weights[i] / (weights[MID] * (x[MID] - x[i]));
        }
    }
    let center = -a.iter().sum::<f64>();
    let (mut first, mut second) = (0., 0.);
    let mut b = [0.; 11];
    for i in 0..11 {
        if i == MID {
            continue;
        }
        b[i] = 2. * a[i] * (center - 1. / (x[MID] - x[i]));
        first += a[i] * (y[i] - y[MID]);
        second += b[i] * (y[i] - y[MID]);
    }
    (norm(&b) * (x[10] - x[0]).powi(2) < 1e5).then_some((first, second))
}

fn beta(h: f64, i: usize) -> f64 {
    let k = i as f64;
    if i == 1 { 1. / (h + 1.) } else { k * (k + h - 2.) / ((2. * k + h - 1.) * (2. * k + h - 3.)) }
}

fn rule(h: f64, span: f64) -> Option<Vec<(f64, f64)>> {
    let mut err = 1.;
    for m in 1..=128 {
        err *= span * span * beta(h, m) / ((2 * m) * (2 * m - 1)) as f64;
        if m % 2 != 0 || err > 1e-16 {
            continue;
        }
        let mut tri = Mat::zeros(m, m);
        for i in 1..m {
            let b = beta(h, i).sqrt();
            tri[(i - 1, i)] = b;
            tri[(i, i - 1)] = b;
        }
        let (s, u) = eigh(&tri).ok()?;
        return Some(
            (0..m / 2)
                .map(|i| {
                    let j = m - i - 1;
                    (0.5 * (s[j] - s[i]), u[(0, i)].powi(2) + u[(0, j)].powi(2))
                })
                .collect(),
        );
    }
    None
}

impl Curve {
    fn mode(&self) -> Option<(f64, f64, f64)> {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (x, y) in self.z.windows(11).zip(self.y.windows(11)).step_by(2) {
            let Some((first, second)) = jet(x, y) else { continue };
            let z = x[5];
            a.push([second, -first, -z * y[5], y[5], z, 1.]);
            b.push(z * second);
        }
        if a.len() < 18 {
            return None;
        }
        let c = fit(&mut Mat::from_rows(&a), &b)?;
        let h = c[1].round();
        if !(1.0..=12.).contains(&h) || (c[1] - h).abs() > 0.05 || !(4.0..1e4).contains(&c[2]) || c[0].abs() > 1.1 || (c[0] - c[3] / c[2]).abs() > 0.02 {
            return None;
        }
        let w = c[2].sqrt();
        Some((h, w, -w * c[0]))
    }

    pub(super) fn spherical(&self) -> Option<Expr> {
        let (h, mut w, mut phase) = self.mode()?;
        let span = 1.6 * (w + phase.abs());
        let nodes = rule(h, span)?;
        let mut jac = Mat::zeros(self.y.len(), 4);
        for _ in 0..8 {
            for (row, &z) in jac.as_mut_slice().as_chunks_mut::<4>().0.iter_mut().zip(&self.z) {
                let t = w * z + phase;
                let (mut y, mut d) = (0., 0.);
                for &(k, a) in &nodes {
                    let (s, c) = (k * t).sin_cos();
                    y += a * c;
                    d -= k * a * s;
                }
                *row = [1., y, d, d * z];
            }
            let c = fit(&mut jac, &self.y)?;
            let (dp, dw) = (c[2] / c[1], c[3] / c[1]);
            phase += dp;
            w += dw;
            if !(w > 0. && w + phase.abs() < span) {
                return None;
            }
            if dp.abs() + dw.abs() < 1e-13 {
                let t = Expr::float(w) * &self.axis + Expr::float(phase);
                let model = Expr::sum(nodes.iter().map(|&(k, a)| Expr::float(c[1] * self.unit * a) * (Expr::float(k) * &t).cos()));
                return Some(Expr::float(self.unit * c[0]) + model);
            }
        }
        None
    }
}
