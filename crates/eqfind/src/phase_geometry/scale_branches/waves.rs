use super::{Expr, Mat, Primitive, nominate, relation, replay, solve, sum};

fn perturbations() -> impl Iterator<Item = (Primitive, i32)> {
    [Primitive::Sin, Primitive::Cos].into_iter().flat_map(|op| [-1, 1].map(|s| (op, s)))
}

// Polynomial closure of a clock's quadratures and slow coordinates. Reduce
// by sin^2+cos^2=1 and (sqrt t)^2=t before asking for independent columns.
fn harmonics(x: &Mat, y: &[f64], i: usize, phase: Primitive, sign: f64, inverse: bool) -> Option<Expr> {
    let root = phase == Primitive::Root;
    let n = y.len().min(64);
    let trend = if root { 3 } else { 2 };
    let mut products = Vec::new();
    for a in 0..trend + 2 {
        for b in 0..=a {
            if a == b && (a == trend + 1 || root && a == trend - 1) {
                continue;
            }
            products.push((a, b));
        }
    }
    // Slow background coordinates can be observed directly, through a
    // nonlinear map, or as perturbations of the original coordinate.
    let mut background = Vec::new();
    if !root {
        background.push((Primitive::Raw, 0, Primitive::Log));
        for op in [Primitive::Sin, Primitive::Cos] {
            for outer in [Primitive::Raw, Primitive::Log] {
                background.push((op, 0, outer));
            }
        }
        for (op, s) in perturbations() {
            for outer in [Primitive::Root, Primitive::Log] {
                background.push((op, s, outer));
            }
        }
    }
    let width = products.len() + background.len();
    // A one-ulp perturbation of a fast argument can ruin a whole panel's
    // linear fit. Alternative panels may propose, but every row must witness
    // its phase discrepancy at replay.
    let panels = if root { 1 } else { 1 + y.len() / 100 };
    for (p, chunk) in y.chunks_exact(n).take(panels).enumerate() {
        let inv;
        let z = if inverse {
            inv = chunk.iter().map(|t| 1. / t).collect::<Vec<_>>();
            &inv[..]
        } else {
            chunk
        };
        let mut h = Mat::zeros(n, width);
        for r in 0..n {
            let t = sign * x[(p * n + r, i)];
            let u = phase.eval(t);
            let (s, c) = u.sin_cos();
            let mut vars = [1., t, u, s, c];
            vars[trend] = s;
            vars[trend + 1] = c;
            let row = h.row_mut(r);
            for (v, &(a, b)) in row.iter_mut().zip(&products) {
                *v = vars[a] * vars[b];
            }
            for (v, &(op, shift, outer)) in row[products.len()..].iter_mut().zip(&background) {
                let m = op.eval(t);
                *v = outer.eval(if shift == 0 { m } else { t + f64::from(shift) * m });
            }
        }
        let Some(beta) = relation(&h, z) else { continue };
        let t = if sign < 0. { -Expr::sym(i) } else { Expr::sym(i) };
        let u = phase.expr(&t);
        let component = |k| match k {
            0 => Expr::one(),
            1 => t.clone(),
            k if k == trend => u.sin(),
            k if k == trend + 1 => u.cos(),
            _ => u.clone(),
        };
        let law = sum(&beta, |k| {
            if k < products.len() {
                let (a, b) = products[k];
                return component(a) * component(b);
            }
            let (op, shift, outer) = background[k - products.len()];
            let m = op.expr(&t);
            if shift == 0 { outer.expr(&m) } else { outer.expr(&(&t + Expr::int(i128::from(shift)) * m)) }
        });
        let fast = !root && products.iter().zip(&beta).any(|(&(a, _), &v)| a >= trend && v != 0.);
        if let Some(e) = nominate(x, y, if inverse { law.powi(-1) } else { law }, fast.then_some(&u)) {
            return Some(e);
        }
    }
    None
}

// Resolve smooth trends independently of the clock. On a short interval
// far from zero, angular harmonics can approximate a trend locally but have
// very different continuations. Refine the active coefficients on all rows
// with the dominant term subtracted first, using a single rounding per term.
fn trend(x: &Mat, y: &[f64], i: usize) -> Option<Expr> {
    let value = |r: usize, j: usize| if j == 0 { 1. } else { Primitive::PROFILE[j - 1].eval(x[(r, i)]) };
    let n = y.len().min(64);
    let h = Mat::from_fn(n, Primitive::PROFILE.len() + 1, value);
    let mut beta = relation(&h, &y[..n])?;
    let mut support: Vec<_> = (0..beta.len()).filter(|&j| beta[j] != 0.).collect();
    support.sort_unstable_by(|&a, &b| (value(0, b) * beta[b]).abs().total_cmp(&(value(0, a) * beta[a]).abs()));
    let mut table = Mat::from_fn(y.len(), support.len(), |r, j| value(r, support[j]));
    let residual: Vec<_> = table.row_iter().zip(y).map(|(row, &t)| row.iter().zip(&support).fold(t, |s, (&v, &j)| (-beta[j]).mul_add(v, s))).collect();
    for (&j, delta) in support.iter().zip(solve(&mut table, &residual)?) {
        beta[j] += delta;
    }
    let law = sum(&beta, |j| if j == 0 { Expr::one() } else { Primitive::PROFILE[j - 1].expr(&Expr::sym(i)) });
    replay(x, y, law)
}

pub(super) fn clocks(x: &Mat, y: &[f64], i: usize, peak: f64) -> Option<Expr> {
    if let Some(e) = trend(x, y, i) {
        return Some(e);
    }
    let sign = x[(0, i)].signum();
    if x.col_iter(i).all(|t| (1.0..709.).contains(&(sign * t)))
        && let Some(e) = harmonics(x, y, i, Primitive::Exp, sign, peak < 0.1 && !y.contains(&0.))
    {
        return Some(e);
    }
    if peak > 1e3
        && x.col_iter(i).all(|t| t > 0.)
        && let Some(e) = harmonics(x, y, i, Primitive::Root, 1., false)
    {
        return Some(e);
    }
    if peak > 10. || !y.iter().any(|v| *v < 0.) || !y.iter().any(|v| *v > 0.) {
        return None;
    }
    let n = y.len().min(64);
    let shifts: Vec<_> = std::iter::once((Primitive::Raw, 0)).chain(perturbations()).collect();
    let mut h = Mat::zeros(n, 2 * shifts.len());
    for r in 0..n {
        let t = x[(r, i)];
        for (pair, &(op, s)) in h.row_mut(r).chunks_exact_mut(2).zip(&shifts) {
            let (u, v) = (t + f64::from(s) * op.eval(t)).sin_cos();
            pair.copy_from_slice(&[u, v]);
        }
    }
    let mut z = vec![0.; n];
    for j in 0..x.cols() {
        for (r, t) in z.iter_mut().enumerate() {
            *t = if i == j { y[r] } else { y[r] * x[(r, i)] / x[(r, j)] };
        }
        let Some(beta) = relation(&h, &z) else { continue };
        let t = Expr::sym(i);
        let law = sum(&beta, |k| {
            let (op, s) = shifts[k / 2];
            let arg = &t + Expr::int(i128::from(s)) * op.expr(&t);
            if k % 2 == 0 { arg.sin() } else { arg.cos() }
        });
        if let Some(e) = replay(x, y, if i == j { law } else { Expr::sym(j) * law / t }) {
            return Some(e);
        }
    }
    None
}

// Fractional elasticities identify sums of competing scale factors. Each
// such factor gets independent Fourier coefficients, with single-axis and
// pairwise angles. Both quadratures of the second harmonic are represented.
pub(super) fn projections(x: &Mat, y: &[f64], peak: f64) -> Option<Expr> {
    if y.len() < 8 * x.cols() || y.iter().any(|v| *v == 0. || v.signum() != y[0].signum()) || !y.iter().any(|v| v.abs() < peak * 1e-6) {
        return None;
    }
    let axes: Vec<_> = (0..x.cols()).filter(|&j| x.col_iter(j).any(|t| t != x[(0, j)])).collect();
    let d = axes.len();
    let mut h = Mat::from_fn(y.len(), d + 1, |r, j| if j == d { 1. } else { x[(r, axes[j])].abs().ln() });
    let z: Vec<_> = y.iter().map(|v| v.abs().ln()).collect();
    let slope = solve(&mut h, &z)?;
    let mut angles = Vec::new();
    let mut powers = Vec::new();
    let mut weights = Vec::new();
    for (&axis, &k) in axes.iter().zip(&slope) {
        if k.abs() < 0.25 {
            angles.push(axis);
        } else if k.abs() < 0.75 {
            weights.push((axis, k.signum()));
        } else if k.abs() <= 8.5 {
            powers.push((axis, k.round() as i32));
        } else {
            return None;
        }
    }
    let &(_, sign) = weights.first()?;
    if angles.is_empty() || weights.iter().any(|(_, s)| *s != sign) {
        return None;
    }
    let m = 1 + 2 * angles.len().pow(2);
    let n = y.len().min(192);
    if m * weights.len() + 8 > n {
        return None;
    }
    let mut phases = Vec::with_capacity(angles.len().pow(2));
    for (j, &i) in angles.iter().enumerate() {
        phases.push((i, None));
        for &k in &angles[..j] {
            for s in [-1, 1] {
                phases.push((i, Some((k, s))));
            }
        }
    }
    let mut matrix = Mat::zeros(n, m * weights.len());
    let mut target = Vec::with_capacity(n);
    for (r, &v) in y[..n].iter().enumerate() {
        let t = x.row(r);
        let scale = powers.iter().map(|&(i, k)| t[i].powi(k)).product::<f64>();
        target.push(if sign < 0. { scale / v } else { v / scale });
        let row = matrix.row_mut(r);
        for (block, &(axis, _)) in row.chunks_exact_mut(m).zip(&weights) {
            block[0] = t[axis];
        }
        for (p, &(i, shift)) in phases.iter().enumerate() {
            let (s, c) = (t[i] + shift.map_or(0., |(j, q)| f64::from(q) * t[j])).sin_cos();
            for block in row.chunks_exact_mut(m) {
                block[2 * p + 1] = block[0] * c * c;
                block[2 * p + 2] = block[0] * c * s;
            }
        }
    }
    let beta = relation(&matrix, &target)?;
    let scale = powers.iter().fold(Expr::one(), |e, &(i, k)| e * Expr::sym(i).powi(i64::from(k)));
    let factor = sum(&beta, |k| {
        let w = Expr::sym(weights[k / m].0);
        let p = k % m;
        if p == 0 {
            return w;
        }
        let (i, shift) = phases[(p - 1) / 2];
        let phase = shift.map_or_else(|| Expr::sym(i), |(j, s)| Expr::sym(i) + Expr::int(i128::from(s)) * Expr::sym(j));
        w * phase.cos() * if p % 2 == 1 { phase.cos() } else { phase.sin() }
    });
    replay(x, y, if sign < 0. { scale / factor } else { scale * factor })
}
