use super::{Cell, Expr, Mat, N, Trace, all_finite, constant, dot, max_abs, norm};
use crate::phase_geometry::solve;
use eqfind_core::linalg::QrFactor;

struct Factor {
    values: Trace,
    expr: Expr,
}

fn log(v: &Trace) -> Trace {
    v.map(|u| u.abs().ln())
}

fn generate(cell: &Cell) -> (Vec<Factor>, usize, Vec<Factor>) {
    let mut logs = Vec::new();
    let mut basis = Vec::new();
    let mut carriers = Vec::new();
    for i in 0..cell.x.cols() {
        let u = cell.axis(i);
        let x = Expr::sym(i);
        let l = log(&u);
        if u.contains(&0.) {
            continue;
        }
        basis.push(Factor { values: u, expr: x.clone() });
        if !l.contains(&0.) {
            logs.push(Factor { values: l, expr: x.abs().log() });
        }
        let mut add = |values: Trace, expr: Expr| {
            if !all_finite(&values) {
                return;
            }
            for f in [Factor { values: values.map(f64::sin), expr: expr.sin() }, Factor { values: values.map(f64::cos), expr: expr.cos() }] {
                if !f.values.contains(&0.) {
                    carriers.push(f);
                }
            }
        };
        add(u, x.clone());
        add(l, x.abs().log());
        if u.iter().all(|&t| t > 0.) {
            add(u.map(f64::sqrt), x.sqrt());
        }
        for j in 0..cell.x.cols() {
            if j == i {
                continue;
            }
            let v = cell.axis(j);
            let y = Expr::sym(j);
            add(std::array::from_fn(|r| v[r] / u[r]), &y / &x);
            if j < i {
                for sign in [1, -1] {
                    let values = std::array::from_fn(|r| u[r] + sign as f64 * v[r]);
                    if !values.contains(&0.) {
                        basis.push(Factor { values, expr: &x + sign * &y });
                    }
                }
            }
        }
    }
    let linear = basis.len();
    basis.extend(logs);
    (basis, linear, carriers)
}

fn decode(cell: &Cell, basis: &[Factor], a: &Factor, b: &Factor, inv: bool, z: &Trace, design: &Mat) -> Option<Expr> {
    let rhs: Trace = std::array::from_fn(|i| z[i] - a.values[i].abs().ln() - (if inv { -1. } else { 1. }) * b.values[i].abs().ln());
    let beta = solve(&mut design.clone(), &rhs)?;
    let orders: Vec<_> = beta[1..].iter().map(|p| (2. * p).round()).collect();
    if orders.iter().zip(&beta[1..]).any(|(m, p)| m.abs() > 12. || (m - 2. * p).abs() > 1e-4) {
        return None;
    }
    let mut value = if inv { &a.expr / &b.expr } else { &a.expr * &b.expr };
    let mut trace: Trace = std::array::from_fn(|i| if inv { a.values[i] / b.values[i] } else { a.values[i] * b.values[i] });
    for (column, &order) in basis.iter().zip(&orders) {
        if order == 0. {
            continue;
        }
        let m = order as i64;
        let factor = if m % 2 == 0 { column.expr.powi(m / 2) } else { column.expr.sqrt().powi(m) };
        value = value * factor;
        for (g, t) in trace.iter_mut().zip(column.values) {
            *g *= if m % 2 == 0 { t.powi((m / 2) as i32) } else { t.sqrt().powi(m as i32) };
        }
    }
    let gain = dot(&trace, &cell.target) / dot(&trace, &trace);
    if !gain.is_normal() {
        return None;
    }
    cell.replay(constant(gain) * value)
}

pub(super) fn recover(cell: &Cell) -> Option<Expr> {
    if cell.target.contains(&0.) || cell.x.cols() < 2 {
        return None;
    }
    let z = log(&cell.target);
    let (basis, linear, carriers) = generate(cell);
    if carriers.len() < 2 {
        return None;
    }
    let n = 1 + basis.len();
    let mut design = Mat::from_fn(N, n, |_, _| 1.);
    for (j, f) in basis.iter().enumerate() {
        design.set_col(j + 1, &log(&f.values));
    }
    let short = design.select_cols(&(0..=linear).collect::<Vec<_>>());
    let qr = QrFactor::new(&short);
    let mut t = z;
    qr.apply_qt(&mut t);
    let margin = 1e-11 * max_abs(&z).max(1.);
    let unit = Factor { values: [1.; N], expr: Expr::one() };
    for f in std::iter::once(&unit).chain(&carriers) {
        let mut v = log(&f.values);
        qr.apply_qt(&mut v);
        for inv in [false, true] {
            let sign = if inv { -1. } else { 1. };
            if (linear + 1..N).all(|i| (t[i] - sign * v[i]).abs() <= margin)
                && let Some(law) = decode(cell, &basis[..linear], &unit, f, inv, &z, &short)
            {
                return Some(law);
            }
        }
    }
    let qr = QrFactor::new(&design);
    let mut t = z;
    qr.apply_qt(&mut t);
    if norm(&t[n..]) < margin {
        return None;
    }
    let traces: Vec<_> = carriers
        .iter()
        .map(|f| {
            let mut r = log(&f.values);
            qr.apply_qt(&mut r);
            r
        })
        .collect();
    for (i, u) in traces.iter().enumerate() {
        for (j, v) in traces.iter().enumerate() {
            for sign in [1, -1] {
                if (sign == 1 && j > i || sign == -1 && i == j) || !(n..N).all(|k| (t[k] - u[k] - sign as f64 * v[k]).abs() <= margin) {
                    continue;
                }
                if let Some(law) = decode(cell, &basis, &carriers[i], &carriers[j], sign < 0, &z, &design) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn bypass(cell: &Cell) -> Option<Expr> {
    if !(1..=3).contains(&cell.x.cols()) || max_abs(&cell.target) > 32. || max_abs(cell.x.as_slice()) > 16. {
        return None;
    }
    let mut words = vec![Expr::one()];
    let axes = Expr::inputs(cell.x.cols());
    for (j, u) in axes.iter().enumerate() {
        words.extend([u.clone(), u.sin(), u.cos(), u.powi(2)]);
        words.extend(axes[..j].iter().map(|t| t * u));
        if cell.axis(j).iter().all(|&v| v > 0.) {
            words.extend([u.sqrt(), u.log()]);
            words.extend(axes.iter().map(|t| t * u.sqrt()));
        }
    }
    let cols = super::Columns::new(&cell.x.select_rows(&cell.rows));
    let traces: Vec<Trace> = words.iter().map(|e| cols.eval(e).try_into().unwrap()).collect();
    let k = traces.len();
    let span = Mat::from_fn(N, k + 1, |i, j| if j == k { ((i * 41) % 73) as f64 } else { traces[j][i] });
    let contrast = super::super::qr(&span).0.col(k);
    let mut loads = vec![(0, 0)];
    for (j, t) in traces.iter().enumerate().skip(1) {
        if max_abs(t) < 16. {
            loads.extend([(j, 1), (j, -1)]);
        }
    }
    let atoms = Mat::from_fn(loads.len(), N, |i, r| (loads[i].1 as f64 * traces[loads[i].0][r]).exp());
    let peak: Vec<_> = atoms.row_iter().map(max_abs).collect();
    for s in [1, -1] {
        let weights: Trace = std::array::from_fn(|r| contrast[r] * (s as f64 * cell.target[r]).exp());
        let mut left = [0.; N];
        for (i, &(u, p)) in loads.iter().enumerate() {
            for r in 0..N {
                left[r] = atoms[(i, r)] * weights[r];
            }
            let size = norm(&left);
            for (j, &(v, q)) in loads[..=i].iter().enumerate() {
                if dot(&left, atoms.row(j)).abs() > 1e-12 * size * peak[j] {
                    continue;
                }
                let target: Trace = std::array::from_fn(|r| (s as f64 * cell.target[r] + p as f64 * traces[u][r] + q as f64 * traces[v][r]).exp());
                let Some(terms) = super::peel::recover(&traces, &target) else { continue };
                let inner = Expr::sum(terms.into_iter().map(|(i, c, _)| constant(c) * &words[i]));
                let candidate = s * (inner.log() - p * &words[u] - q * &words[v]);
                if let Some(law) = cell.replay(candidate) {
                    return Some(law);
                }
            }
        }
    }
    None
}
