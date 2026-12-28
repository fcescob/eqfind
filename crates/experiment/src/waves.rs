use std::borrow::Cow;
use std::f64::consts::FRAC_PI_2;

use eqfind_core::Expr;
use eqfind_core::iter::combinations;
use eqfind_core::linalg::{argmax, max_abs, mean};
use eqfind_native::libm::np_power;

use crate::Failure;
use crate::kernel::{Branch, Clock, Op, VISITS, intervention};
use crate::panel::{Panel, Reading};
use crate::support::{argsort, number, slice_max, slice_min};

pub(crate) struct Wave {
    pub score: f64,
    reading: Reading,
    carrier: Expr,
    power: i64,
    angle: Vec<f64>,
}

pub(crate) fn waves(panel: &Panel, readings: &[Reading]) -> Option<Wave> {
    let n = panel.y.len();
    let step = FRAC_PI_2 / (n - 1) as f64;
    let mut ideal: Vec<f64> = (0..n).map(|i| i as f64 * step + 0.).collect();
    ideal[n - 1] = FRAC_PI_2;
    let mut best: Option<Wave> = None;
    let mut z = vec![0.; n];
    let mut magnitude = Vec::with_capacity(n);
    let mut root = Vec::with_capacity(n);
    for f in readings {
        let t = &f.t;
        let mut probes: Vec<Cow<Reading>> = vec![Cow::Borrowed(f)];
        let peak = max_abs(t);
        if 1. < peak && peak < 1e12 {
            let i = argmax(&t.iter().map(|v| v.abs()).collect::<Vec<_>>());
            for j in 1..panel.a.len() {
                let column = &panel.a[j];
                let c = t[i] / column[i];
                let m = c.round_ties_even();
                if m.abs() >= 1.
                    && m.abs() <= 10.
                    && (c - m).abs() < 0.03 + 1. / column[i].abs()
                    && max_abs(&t.iter().zip(column).map(|(t, a)| t - m * a).collect::<Vec<_>>()) <= 1. + 1e-7
                {
                    probes.push(Cow::Owned(f.shift(column.iter().map(|a| m * a), &(m as i64 * &panel.terms[j]))));
                }
            }
        }
        for g in probes {
            for (j, column) in panel.a.iter().enumerate() {
                if !column.iter().zip(&g.t).all(|(a, t)| a.abs() >= t.abs() - 1e-8) {
                    continue;
                }
                for ((z, t), a) in z.iter_mut().zip(&g.t).zip(column) {
                    *z = t / a;
                }
                let top = max_abs(&z);
                if !(0.96 < top && top < 1. + 1e-7) {
                    continue;
                }
                let (low, high) = (slice_min(&z), slice_max(&z));
                magnitude.clear();
                magnitude.extend(z.iter().map(|v| v.abs()));
                let (powers, sign): ([i64; 3], i64) = if low < -0.93 && high > 0.93 {
                    ([1, 3, 5], 1)
                } else if slice_min(&magnitude) < 0.025 && (low >= -1e-7 || high <= 1e-7) {
                    ([2, 4, 6], if high > 0.96 { 1 } else { -1 })
                } else {
                    continue;
                };
                for power in powers {
                    np_power(&magnitude, 1. / power as f64, &mut root);
                    let angle: Vec<f64> = root.iter().map(|&v| v.clamp(0., 1.).acos()).collect();
                    let mut sorted = angle.clone();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())));
                    let distance: Vec<f64> = sorted.iter().zip(&ideal).map(|(a, i)| (a - i).abs()).collect();
                    let score = mean(&distance) + 0.0015 * (power - 1) as f64;
                    if best.as_ref().is_none_or(|b| score < b.score) {
                        let folded = angle.iter().map(|&a| minimum(a, FRAC_PI_2 - a)).collect();
                        best = Some(Wave { score, reading: g.as_ref().clone(), carrier: sign * &panel.terms[j], power, angle: folded });
                    }
                }
            }
        }
    }
    best
}

fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

pub(crate) fn periodic(panel: &mut Panel, wave: &Wave) -> Result<(), Failure> {
    let x = panel.x;
    let (n, d) = x.shape();
    let mut peaks = vec![0f64; d];
    for row in x.row_iter() {
        for (peak, v) in peaks.iter_mut().zip(row) {
            *peak = peak.max(v.abs());
        }
    }
    let strength: Vec<f64> = (0..n)
        .map(|r| {
            let row = x.row(r);
            let mut sum = 0.;
            for (v, peak) in row.iter().zip(&peaks) {
                let unit = v / peak;
                sum += unit * unit;
            }
            let quiet = wave.angle[r] < 0.03 || row.contains(&0.);
            sum.sqrt() + if quiet { 10. } else { 0. }
        })
        .collect();
    let order = argsort(&strength);
    let ix = &order[..VISITS];
    let visits = |column: &[f64]| -> [f64; VISITS] { std::array::from_fn(|r| column[ix[r]]) };
    let mut programs: Vec<[f64; VISITS]> = panel.a.iter().map(|column| visits(column)).collect();
    let pairs = combinations(d, 2);
    for pair in &pairs {
        let (a, b) = (visits(&x.col(pair[0])), visits(&x.col(pair[1])));
        programs.push(std::array::from_fn(|r| a[r] + b[r]));
        programs.push(std::array::from_fn(|r| a[r] - b[r]));
    }
    let angle = visits(&wave.angle);
    let Some(phase) = intervention(&programs, &angle, panel.linear) else { return Ok(()) };
    let name = |index: usize| -> Expr {
        match index.checked_sub(panel.terms.len()) {
            None => panel.terms[index].clone(),
            Some(extra) => {
                let (i, j) = (&panel.s[pairs[extra / 2][0]], &panel.s[pairs[extra / 2][1]]);
                if extra % 2 == 0 { i + j } else { i - j }
            }
        }
    };
    let term = |branch: &Branch| -> Result<Expr, Failure> {
        let (x, y) = (name(branch.a), name(branch.b));
        let z = match branch.op {
            Op::Program => x,
            Op::Product => x * y,
            Op::Ratio => x / y,
            Op::Sum => x + y,
            Op::Difference => x - y,
            Op::Sin => x.sin(),
            Op::Cos => x.cos(),
            Op::SinProduct => (x * y).sin(),
            Op::CosProduct => (x * y).cos(),
        };
        Ok(number(branch.gain)? * z)
    };
    let sum = term(&phase.left)? + term(&phase.right)?;
    let phase = match phase.clock {
        Clock::Direct => sum,
        Clock::Reciprocal => sum.recip(),
        Clock::Root => sum.sqrt(),
        Clock::Exponential => sum.exp(),
    };
    let f = &wave.reading;
    for wave_form in [phase.sin(), phase.cos()] {
        let v = &wave.carrier * wave_form.powi(wave.power);
        panel.offer(f.lift(&v));
        if wave.power % 2 == 1 {
            panel.offer(f.lift(&-v));
        }
    }
    Ok(())
}
