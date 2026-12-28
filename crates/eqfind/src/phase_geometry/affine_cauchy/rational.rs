use super::super::{finish, solve, wrap};
use super::{Axis, Expr, Mat, PI, Phasor, Trend, axpy, max_abs, median, ptp, strongest};

struct Clock {
    trend: Trend,
    rate: f64,
    offset: f64,
    residue: f64,
    pole: f64,
}

impl Clock {
    fn refine(&mut self, x: &Mat, y: &[f64], axis: &Axis, rows: &[usize]) -> Option<()> {
        let d = x.cols();
        let mut a = Mat::zeros(rows.len(), d + 6);
        let mut rhs = vec![0.; rows.len()];
        let mut prev = f64::INFINITY;
        for step in 0..12 {
            let gain = self.trend.gain;
            if !gain.is_normal() {
                return None;
            }
            for (j, &i) in rows.iter().enumerate() {
                let u = axis.v[i];
                let inv = (u - self.pole).recip();
                let v = (y[i] - self.trend.at(x.row(i))) / gain;
                let t = self.rate * u + self.offset + self.residue * inv;
                let c = 1. / (1. + v * v);
                rhs[j] = wrap(v.atan() - t);
                let r = a.row_mut(j);
                for (p, q) in r.iter_mut().zip(x.row(i)) {
                    *p = c * q;
                }
                r[d..].copy_from_slice(&[c, c * v, u, 1., inv, self.residue * inv * inv]);
            }
            let err = max_abs(&rhs);
            if err < 2e-14 || err >= prev || step == 11 {
                self.offset = wrap(self.offset);
                return (err < 1e-7).then_some(());
            }
            prev = err;
            let h = solve(&mut a, &rhs)?;
            axpy(gain, &h[..=d], &mut self.trend.beta);
            self.trend.gain += gain * h[d + 1];
            self.rate += h[d + 2];
            self.offset += h[d + 3];
            self.residue += h[d + 4];
            self.pole += h[d + 5];
        }
        None
    }

    fn signed(&self, x: &Mat, y: &[f64], axis: &Axis) -> Option<Expr> {
        let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        finish(x, y, size, |number| {
            let h = if self.pole.abs() <= 1e-13 * max_abs(&axis.v) { Expr::zero() } else { number(self.pole) };
            let mut phase = number(self.rate) * axis.expr() + number(self.residue) / (axis.expr() - h);
            if self.offset.abs() > 1e-12 {
                phase = phase + number(self.offset);
            }
            super::super::with_trend(number(self.trend.gain) * phase.tan(), x, &self.trend.beta, size, number)
        })
    }
}

fn arcs(x: &Mat, y: &[f64], axis: &Axis, trend: &Trend, phase: &[Phasor]) -> Option<Expr> {
    let n = y.len();
    let m = n.min(160);
    let line = strongest::<257>(
        2. * axis.step,
        1,
        (0..m).map(|k| {
            let i = k * n / m;
            (axis.v[i], phase[i].0, phase[i].1)
        }),
    )?;
    if line.strength < 0.48 {
        return None;
    }
    let span = ptp(&axis.v);
    let mid = axis.v.iter().copied().fold(f64::INFINITY, f64::min) + 0.5 * span;
    let mut outer: Vec<_> = (0..n).filter(|&i| (axis.v[i] - mid).abs() > 0.25 * span).collect();
    if outer.len() < 3 * (x.cols() + 6) {
        return None;
    }
    outer.sort_unstable_by(|&i, &j| axis.v[i].total_cmp(&axis.v[j]));
    let r = outer.partition_point(|&i| axis.v[i] < mid);
    if r.min(outer.len() - r) < 6 {
        return None;
    }
    let mut z = Vec::with_capacity(outer.len());
    let mut last = 0.;
    for (j, &i) in outer.iter().enumerate() {
        if j == r {
            last = 0.;
        }
        let a = 0.5 * (phase[i].1.atan2(phase[i].0) - line.rate * axis.v[i] - line.phase);
        last += wrap(a - last);
        z.push(last);
    }
    let a = Mat::from_fn(outer.len(), 3, |i, j| {
        let u = axis.v[outer[i]];
        [u, 1., (u - mid).recip()][j]
    });
    let p = super::lstsq_gelsy(&a, &z, Some(1e-13)).ok()?.x;
    z[..r].fill(0.);
    z[r..].fill(PI);
    let q = super::lstsq_gelsy(&a, &z, Some(1e-13)).ok()?.x;
    for k in [0., -1., 1., -2., 2.] {
        let mut clock = Clock {
            trend: trend.clone(),
            rate: 0.5 * line.rate + p[0] + k * q[0],
            offset: 0.5 * line.phase + p[1] + k * q[1],
            residue: p[2] + k * q[2],
            pole: mid,
        };
        if clock.refine(x, y, axis, &outer).is_none() || clock.residue.abs() < 1e-12 * span {
            continue;
        }
        let all: Vec<_> = (0..n).collect();
        if clock.refine(x, y, axis, &all).is_some()
            && let Some(law) = clock.signed(x, y, axis)
        {
            return Some(law);
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64], trend: &Trend, phase: &[Phasor], bank: &[Axis]) -> Option<Expr> {
    bank.iter().filter(|axis| axis.j.is_none()).find_map(|axis| arcs(x, y, axis, trend, phase))
}
