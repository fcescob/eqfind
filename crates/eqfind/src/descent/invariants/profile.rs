use std::sync::LazyLock;

use eqfind_core::Mat;
use eqfind_core::linalg::{dot, mean, norm};
use eqfind_npz::Npz;

use crate::blocks::Network;

static NET: LazyLock<(Network<42, 5>, [f64; 4])> = LazyLock::new(|| {
    let npz = Npz::from_bytes(include_bytes!("../../../invariants.npz")).expect("embedded inverse map ranker");
    let (_, blend) = npz.f64("blend").expect("inverse rank calibration");
    (Network::load(&npz, "inverse"), blend.try_into().expect("one calibration per inverse"))
});

fn center(v: &mut [f64]) {
    let c = mean(v);
    for t in &mut *v {
        *t -= c;
    }
    let size = norm(v).max(1e-14);
    for t in v {
        *t /= size;
    }
}

pub(super) struct Profile {
    basis: Mat,
    groups: [usize; 6],
    logs: Vec<f64>,
    values: Vec<f64>,
    sorted: Vec<f64>,
}

impl Profile {
    pub(super) fn new(x: &Mat) -> Self {
        let (n, d) = x.shape();
        let groups = [0, d, 2 * d, 3 * d, 4 * d, 4 * d + d * (d - 1) / 2];
        let mut basis = Mat::zeros(groups[5], n);
        let mut pair = 4 * d;
        for j in 0..d {
            for i in 0..n {
                let a = x[(i, j)];
                basis[(j, i)] = a;
                basis[(j + d, i)] = a * a;
                basis[(j + 2 * d, i)] = a.abs().max(1e-30).ln();
                basis[(j + 3 * d, i)] = a.sin();
                for k in 0..j {
                    basis[(pair + k, i)] = a * x[(i, k)];
                }
            }
            pair += j;
        }
        for row in basis.as_mut_slice().chunks_exact_mut(n) {
            center(row);
        }
        Self { basis, groups, logs: vec![0.; n], values: vec![0.; n], sorted: vec![0.; n] }
    }

    fn features(&mut self, parent: &[f64], z: &[f64]) -> [f64; 36] {
        let n = z.len();
        let count = n as f64;
        let mut f = [0.; 36];
        for (t, &a) in self.logs.iter_mut().zip(z) {
            *t = a.abs().max(1e-300).ln();
        }
        self.sorted.copy_from_slice(&self.logs);
        self.sorted.sort_unstable_by(f64::total_cmp);
        let l = &self.sorted;
        let (lo, left, mid, right, tail, hi) = (l[0], l[n / 10], l[n / 2], l[9 * n / 10], l[98 * n / 100], l[n - 1]);
        for (x, a) in f.iter_mut().zip([hi, mid, hi - mid, right - left, mid - lo, tail - right]) {
            *x = a.clamp(-24., 24.);
        }
        let peak = eqfind_core::linalg::max_abs(z).max(1e-300);
        for (&v, &t) in z.iter().zip(parent) {
            let (a, b) = (v.abs(), t.abs());
            f[6] += f64::from(a < 1e-12);
            f[7] += f64::from(a <= 1. + 1e-8);
            f[8] += f64::from(a > 0.93);
            f[9] += f64::from(a < 0.15);
            if v != 0. {
                f[10] += v.signum();
            }
            f[11] += v / peak;
            f[12] += f64::from(a < 1e-9 * b);
            f[13] += f64::from(a < 0.5 * b);
            f[14] += (a - b) / (a + b).max(1e-300);
            f[15] += (v / peak).powi(2);
        }
        for t in &mut f[6..16] {
            *t /= count;
        }
        f[10] = f[10].abs();
        f[15] = f[15].sqrt().max(1e-15);
        f[11] = f[11].abs() / f[15];
        for chart in 0..4 {
            for ((v, &a), &log) in self.values.iter_mut().zip(z).zip(&self.logs) {
                *v = match chart {
                    0 => a / peak,
                    1 if a == 0. => 0.,
                    1 => a.signum() * (left - log).clamp(-60., 0.).exp(),
                    2 => log.max(mid - 36.),
                    _ => (a / peak).powi(2),
                };
            }
            center(&mut self.values);
            for (j, range) in self.groups.windows(2).enumerate() {
                f[16 + chart * 5 + j] = (range[0]..range[1]).map(|k| dot(self.basis.row(k), &self.values).abs()).fold(0., f64::max);
            }
        }
        f
    }
    fn describe(&mut self, parent: &[f64], chart: &super::Chart, raw: bool) -> [f64; 42] {
        let mut v = [0.; 42];
        v[..36].copy_from_slice(&self.features(parent, &chart.values));
        v[36] = chart.merit;
        v[37] = f64::from(raw);
        v[38] = f64::from(chart.folded);
        v[39] = f64::from(chart.outer != eqfind_core::Expr::one());
        v[40] = f64::from(chart.scale != eqfind_core::Expr::one());
        v[41] = chart.values.iter().filter(|t| (t.abs() - 1.).abs() < 0.1).count() as f64 / chart.values.len() as f64;
        v
    }

    pub(super) fn scores(&mut self, parent: &[f64], chart: &super::Chart, raw: bool) -> [f64; 4] {
        let f = self.describe(parent, chart, raw);
        let [_, wave, log, ratio, sparse] = NET.0.probabilities(&f);
        [wave, log, ratio, sparse]
    }
}

pub(super) fn calibration() -> [f64; 4] {
    NET.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn renumbering_axes_and_rows_preserves_inverse_rank() {
        let x = Mat::from_vec(128, 4, Generator::new(521).uniform_vec(-3., 3., 512));
        let z: Vec<_> = x.row_iter().map(|r| (r[0] * r[2] + 2.7 * r[3] / r[1]).cos()).collect();
        let y: Vec<_> = x.row_iter().zip(&z).map(|(r, t)| r[0] * r[1] + r[3] * t).collect();
        let signal = |values| super::super::Chart {
            values,
            outer: eqfind_core::Expr::one(),
            trend: eqfind_core::Expr::zero(),
            scale: eqfind_core::Expr::one(),
            folded: false,
            reliable: vec![],
            merit: 0.5,
        };
        let a = Profile::new(&x).scores(&y, &signal(z.clone()), false);
        let rev = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
        let b = Profile::new(&Mat::from_fn(128, 4, |i, j| x[(127 - i, 3 - j)])).scores(&rev(&y), &signal(rev(&z)), false);
        assert!(a[0] > a[1..].iter().copied().fold(0., f64::max));
        assert!(a.iter().zip(b).all(|(p, q)| (p - q).abs() < 1e-10));
    }
}
