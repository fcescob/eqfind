use std::sync::LazyLock;

use eqfind_core::linalg::{LinAlgError, lstsq, mean};
use eqfind_core::{Expr, Fun, Mat, Node};
use eqfind_native::libm::np_sign;

use crate::numeric::{arange, clip, cos, geomspace, matvec_entry, pow, power_scalar, row_product, sin, tanh};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Op {
    Linear,
    Square,
    Cube,
    Abs,
    Inv,
    Inv2,
    Sqrt,
    Rsqrt,
    Log,
    Exp,
    Atan,
    Tanh,
    Wave,
    Tan,
    Power,
}

impl Op {
    pub(crate) const ALL: [Op; 15] =
        [Op::Linear, Op::Square, Op::Cube, Op::Abs, Op::Inv, Op::Inv2, Op::Sqrt, Op::Rsqrt, Op::Log, Op::Exp, Op::Atan, Op::Tanh, Op::Wave, Op::Tan, Op::Power];

    pub(crate) fn width(self) -> usize {
        match self {
            Op::Linear => 0,
            Op::Atan | Op::Tanh | Op::Tan | Op::Power => 2,
            _ => 1,
        }
    }
}

struct Grids {
    tan_phases: Vec<f64>,
    poles_inside: Vec<f64>,
    poles_outside: Vec<f64>,
    edges_outside: Vec<f64>,
    rates: Vec<f64>,
    centers: Vec<f64>,
}

static GRIDS: LazyLock<Grids> = LazyLock::new(|| {
    let beyond = |low: f64, high: f64, count: usize| -> Vec<f64> { geomspace(low, high, count).into_iter().map(|v| 1. + v).collect() };
    Grids {
        tan_phases: arange(-1.5, 1.6, 0.25),
        poles_inside: arange(-0.95, 1., 0.05),
        poles_outside: beyond(0.0001, 5., 10),
        edges_outside: beyond(1e-6, 8., 18),
        rates: geomspace(0.15, 32., 16),
        centers: arange(-1.6, 1.61, 0.1),
    }
});

fn pole(op: Op, x: &[f64], z: &[f64]) -> Result<f64, LinAlgError> {
    let n = x.len();
    let (design, rhs): (Mat, Vec<f64>) = if op == Op::Inv {
        (Mat::from_fn(n, 3, |i, j| [z[i], x[i], 1.][j]), (0..n).map(|i| x[i] * z[i]).collect())
    } else {
        (Mat::from_fn(n, 5, |i, j| [x[i] * z[i], x[i] * x[i], z[i], x[i], 1.][j]), (0..n).map(|i| x[i] * x[i] * z[i]).collect())
    };
    Ok(lstsq(&design, &rhs, Some(1e-13))?.x[0])
}

fn grid(op: Op, p: f64, radius: f64, pole: f64) -> Vec<[f64; 2]> {
    let grids = &*GRIDS;
    let single = |values: &mut dyn Iterator<Item = f64>| -> Vec<[f64; 2]> { values.map(|v| [v, 0.]).collect() };
    let mirrored = |outside: &[f64]| -> Vec<f64> { outside.iter().copied().chain(outside.iter().map(|v| -v)).collect() };
    match op {
        Op::Linear => vec![[0., 0.]],
        Op::Atan | Op::Tanh => [p, -0.8, -0.4, 0., 0.4, 0.8].iter().flat_map(|&a| [0.7, 1.5, 3., 6., 12.].map(|b| [a, b])).collect(),
        Op::Power => {
            [1.001, 1.05, 1.5, 2.5, 5.].iter().flat_map(|&a| [-1., 1.].map(|s| a * s)).flat_map(|a| [p, 0.35, 1.5, 2.5, -0.8, -2.5].map(|b| [a, b])).collect()
        }
        Op::Tan => [p.exp(), 0.4, 0.8, 1.2, 1.6, 2., 3., 4.].iter().flat_map(|&a| grids.tan_phases.iter().map(move |&b| [a, b])).collect(),
        Op::Wave => {
            let rate = (if p < 6. { p } else { 6. }).exp();
            let scan = arange(0.4, clip(2. * rate, 24., 180.), 0.9);
            single(&mut std::iter::once(rate).chain([0.5, 1., 2., 3., 4.].map(|m| radius * m)).chain(scan))
        }
        Op::Inv | Op::Inv2 => {
            let pole = if op == Op::Inv2 { pole / 2. } else { pole };
            single(&mut [pole, p].into_iter().chain(grids.poles_inside.iter().copied()).chain(mirrored(&grids.poles_outside)))
        }
        Op::Sqrt | Op::Rsqrt | Op::Log => {
            let first = if p.abs() >= 1. { p } else { np_sign(p) * 1.01 };
            single(&mut std::iter::once(first).chain(mirrored(&grids.edges_outside)))
        }
        Op::Exp => single(&mut std::iter::once(p).chain(mirrored(&grids.rates))),
        Op::Square | Op::Cube | Op::Abs => single(&mut std::iter::once(p).chain(grids.centers.iter().copied())),
    }
}

pub(crate) fn basis(op: Op, u: &[f64], p: [f64; 2], exact_power: bool, out: &mut [f64]) {
    #[inline(always)]
    fn each(out: &mut [f64], u: &[f64], f: impl Fn(f64) -> f64) {
        out.iter_mut().zip(u).for_each(|(o, &u)| *o = f(u));
    }
    let [a, b] = p;
    match op {
        Op::Linear => out.copy_from_slice(u),
        Op::Exp => each(out, u, |u| (a * u).exp()),
        Op::Wave => each(out, u, |u| sin(a * u)),
        Op::Tan => each(out, u, |u| (a * u + b).tan()),
        Op::Square => each(out, u, |u| (u - a) * (u - a)),
        Op::Cube => each(out, u, |u| pow(u - a, 3.)),
        Op::Abs => each(out, u, |u| (u - a).abs()),
        Op::Inv => each(out, u, |u| 1. / (u - a)),
        Op::Inv2 => each(out, u, |u| 1. / ((u - a) * (u - a))),
        Op::Atan => each(out, u, |u| (b * (u - a)).atan()),
        Op::Tanh => each(out, u, |u| tanh(b * (u - a))),
        Op::Sqrt | Op::Rsqrt | Op::Log | Op::Power => {
            if a > 0. {
                each(out, u, |u| -(u - a));
            } else {
                each(out, u, |u| u - a);
            }
            match op {
                Op::Log => out.iter_mut().for_each(|h| *h = h.ln()),
                Op::Sqrt => out.iter_mut().for_each(|h| *h = h.sqrt()),
                Op::Rsqrt => out.iter_mut().for_each(|h| *h = 1. / h.sqrt()),
                _ if exact_power => power_scalar(out, b),
                _ => out.iter_mut().for_each(|h| *h = pow(*h, b)),
            }
        }
    }
}

pub(crate) fn basis_expr(op: Op, u: &Expr, p: &[f64]) -> Expr {
    if op == Op::Linear {
        return u.clone();
    }
    let number = |k: usize| Expr::float(p[k]);
    let held = |f: Fun, argument: Expr| Expr::raw(Node::Fun(f, argument));
    let a = p[0];
    match op {
        Op::Exp => return held(Fun::Exp, &number(0) * u),
        Op::Wave => return held(Fun::Sin, &number(0) * u),
        Op::Tan => return held(Fun::Tan, &(&number(0) * u) + &number(1)),
        _ => {}
    }
    let t = u - &number(0);
    match op {
        Op::Square => &t * &t,
        Op::Cube => t.powi(3),
        Op::Abs => {
            if a >= 1. {
                -&t
            } else if a <= -1. {
                t
            } else {
                held(Fun::Abs, t)
            }
        }
        Op::Inv => 1 / &t,
        Op::Inv2 => 1 / &t.powi(2),
        Op::Atan => held(Fun::Atan, &number(1) * &t),
        Op::Tanh => held(Fun::Tanh, &number(1) * &t),
        _ => {
            let h = if a > 0. { -&t } else { t };
            match op {
                Op::Log => held(Fun::Log, h),
                Op::Power => h.pow(&number(1)),
                Op::Sqrt => h.sqrt(),
                _ => 1 / &h.sqrt(),
            }
        }
    }
}

pub(crate) fn start(op: Op, u: &[f64], z: &[f64], guess: f64, radius: f64) -> Result<Option<Vec<f64>>, LinAlgError> {
    let pole_estimate = if matches!(op, Op::Inv | Op::Inv2) { pole(op, u, z)? } else { 0. };
    let rows = grid(op, guess, radius, pole_estimate);
    let n = u.len();
    let count = rows.len();
    let mut f = vec![0f64; n];
    let mut g = vec![0f64; if op == Op::Wave { n } else { 0 }];
    let mut best: Option<(f64, [f64; 3], [f64; 2])> = None;
    for p in &rows {
        basis(op, u, *p, false, &mut f);
        let mf = mean(&f);
        f.iter_mut().for_each(|v| *v -= mf);
        let ff = row_product(&f, &f);
        let fz = matvec_entry(&f, z, count);
        let (gain, found) = if op == Op::Wave {
            g.iter_mut().zip(u).for_each(|(g, &u)| *g = cos(p[0] * u));
            let mg = mean(&g);
            g.iter_mut().for_each(|v| *v -= mg);
            let (gg, fg, gz) = (row_product(&g, &g), row_product(&f, &g), matvec_entry(&g, z, count));
            let det = ff * gg - fg * fg;
            let a = (gg * fz - fg * gz) / det;
            let b = (ff * gz - fg * fz) / det;
            let c = -(a * mf + b * mg);
            (a * fz + b * gz, [c, a, b])
        } else {
            let a = fz / ff;
            (a * fz, [-a * mf, a, 0.])
        };
        if gain.is_finite() && best.as_ref().is_none_or(|(top, ..)| gain > *top) {
            best = Some((gain, found, *p));
        }
    }
    Ok(best.map(|(_, outer, inner)| {
        let amplitudes = if op == Op::Wave { 3 } else { 2 };
        outer[..amplitudes].iter().chain(&inner[..op.width()]).copied().collect()
    }))
}
