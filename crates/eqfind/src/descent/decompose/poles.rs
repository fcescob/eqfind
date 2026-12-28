use super::*;
use eqfind_core::linalg::{dot, norm};

fn scale(x: &Mat, y: &[f64]) -> Option<Vec<i64>> {
    if y.contains(&0.) || x.as_slice().contains(&0.) {
        return None;
    }
    let t: Vec<_> = y.iter().map(|v| -v.abs().ln()).collect();
    let d = x.cols();
    let a = Mat::from_fn(x.rows(), d + 1, |i, j| if j == d { 1. } else { x[(i, j)].abs().ln() });
    let fit = lstsq_gelsy(&a, &t, Some(1e-10)).ok()?;
    if fit.rank <= d || !(1.55..4.5).contains(&max_abs(&fit.x[..d])) {
        return None;
    }
    let powers: Vec<_> = fit.x[..d].iter().map(|v| v.round() as i64).collect();
    let degree: i64 = powers.iter().map(|p| p.abs()).sum();
    (3..=9).contains(&degree).then_some(powers)
}

fn waves(cols: &Columns, axes: &[Expr]) -> Vec<(Expr, Vec<f64>)> {
    let mut out = Vec::new();
    let mut add = |arg: Expr| {
        let values = cols.eval(&arg);
        for sine in [false, true] {
            let v: Vec<_> = values.iter().map(|t| if sine { t.sin() } else { t.cos() }.abs().ln()).collect();
            if v.iter().all(|t| t.is_finite()) {
                let w = if sine { arg.sin() } else { arg.cos() };
                out.push((w.abs().log(), v));
            }
        }
    };
    for (i, u) in axes.iter().enumerate() {
        add(u.clone());
        add(u.powi(2));
        for (j, v) in axes.iter().enumerate() {
            if i == j {
                continue;
            }
            if i > j {
                add(u - v);
                add(u + v);
                add(u * v);
            }
            for k in [-2i64, -1, 1, 2] {
                let phase = u.powi(2) + k * v;
                add(phase.clone());
                for (p, w) in axes.iter().enumerate() {
                    if p != i && p != j && (k.abs() > 1 || j > p) {
                        add(&phase + w);
                        add(&phase - w);
                    }
                }
            }
        }
    }
    out
}

fn product(x: &Mat, cols: &Columns, y: &[f64]) -> Option<Expr> {
    let powers = scale(x, y)?;
    let axes = Expr::inputs(x.cols());
    let factor = Expr::product(axes.iter().zip(&powers).map(|(x, &k)| x.powi(k)));
    let z: Vec<_> = y.iter().zip(cols.eval(&factor)).map(|(a, b)| (a * b).recip()).collect();
    if !z.iter().all(|v| v.is_finite()) || max_abs(&z) > 1e24 {
        return None;
    }
    let mut background = vec![Expr::one()];
    for u in &axes {
        background.extend([u.clone(), u.abs().log()]);
    }
    let p = background.len();
    if x.rows() < 2 * p + 10 {
        return None;
    }
    let h: Vec<_> = background.iter().map(|v| cols.eval(v)).collect();
    let mut bank = None;
    for (i, a) in axes.iter().enumerate() {
        if powers[i] < 2 {
            continue;
        }
        for (j, b) in axes.iter().enumerate() {
            if i == j || powers[j] < 1 || (powers[j] >= 2 && j < i) {
                continue;
            }
            for m in [2, 1] {
                if powers[j] < m - 1 {
                    continue;
                }
                let g = (a * b).powi(m);
                for u in &axes {
                    let ratio = u / &g;
                    let r = cols.eval(&ratio);
                    if !r.iter().all(|v| v.is_finite()) {
                        continue;
                    }
                    let weights: Vec<_> = r.iter().map(|v| 1. / (1. + v.abs())).collect();
                    let n = 2 * p + 7;
                    let basis = Mat::from_fn(n, 2 * p + 1, |t, j| {
                        weights[t]
                            * if j == 2 * p {
                                z[t]
                            } else if j >= p {
                                r[t] * h[j - p][t]
                            } else {
                                h[j][t]
                            }
                    });
                    let q = directions(&basis, 2 * p + 1..n);
                    let tests = Mat::from_fn(12, n, |j, t| q[(j % 6, t)] * weights[t] * if j < 6 { 1. } else { r[t] });
                    for (wave, v) in bank.get_or_insert_with(|| waves(cols, &axes)).iter() {
                        let probe = |i: usize| dot(tests.row(i), &v[..n]);
                        let a = probe(0);
                        let b = probe(6);
                        if (a * probe(7) - b * probe(1)).abs() > 1e-8 * (a.abs() + b.abs()) {
                            continue;
                        }
                        let s = std::array::from_fn::<_, 6, _>(probe);
                        let t = std::array::from_fn::<_, 6, _>(|i| probe(i + 6));
                        let det = dot(&s, &s) * dot(&t, &t);
                        if !(det > 1e-30 && dot(&s, &t).powi(2) > (1. - 1e-10) * det) {
                            continue;
                        }
                        let design = Mat::from_fn(x.rows(), 2 * (p + 1), |t, j| {
                            let v = if j % (p + 1) == p { v[t] } else { h[j % (p + 1)][t] };
                            v * weights[t] * if j > p { r[t] } else { 1. }
                        });
                        let rhs: Vec<_> = z.iter().zip(&weights).map(|(a, b)| a * b).collect();
                        let Ok(fit) = lstsq_gelsy(&design, &rhs, Some(1e-12)) else {
                            continue;
                        };
                        let (left, right) = fit.x.split_at(p + 1);
                        let slope = dot(left, right) / dot(left, left);
                        if !(1e-9..1e9).contains(&slope.abs()) || left[p].abs() < 1e-9 * norm(left) {
                            continue;
                        }
                        let cutoff = norm(left) * 1e-9;
                        let second = Expr::sum(background.iter().chain([wave]).zip(left).filter(|&(_, &c)| c.abs() > cutoff).map(|(h, &c)| rational(c) * h));
                        let law = Expr::one() / (&factor * (Expr::one() + rational(slope) * &ratio) * second);
                        if accepts(cols, y, &law) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

fn trends(cols: &Columns, y: &[f64], axes: &[Expr]) -> Vec<Expr> {
    let mut out = Vec::new();
    let mut trial = |b: Expr| {
        let v = cols.eval(&b);
        if v.contains(&0.) || !v.iter().all(|t| t.is_finite()) {
            return;
        }
        let mut ratios: Vec<_> = y.iter().zip(&v).map(|(a, b)| a / b).collect();
        let center = *ratios.select_nth_unstable_by(y.len() / 2, f64::total_cmp).1;
        if !(1e-6..1e5).contains(&center.abs()) {
            return;
        }
        for r in &mut ratios {
            *r = (*r - center).abs();
        }
        let spread = *ratios.select_nth_unstable_by(y.len() / 2, f64::total_cmp).1;
        if spread > 0.035 * center.abs() {
            return;
        }
        let mut k = 0.;
        for grid in [1., 10., 100., 1000.] {
            k = (center * grid).round() / grid;
            if (k - center).abs() <= spread.max(1e-11) {
                break;
            }
        }
        if k != 0. {
            out.push((spread / center.abs(), rational(k) * b));
        }
    };
    for (i, a) in axes.iter().enumerate() {
        for b in &axes[..=i] {
            trial(a * b);
        }
        if cols.col(i).iter().all(|&x| x > 0.) {
            for b in axes {
                let sum = a.sqrt() + b;
                if cols.eval(&sum).iter().all(|&t| t > 0.) {
                    let gate = sum.log();
                    for c in axes {
                        trial(c * &gate);
                    }
                }
            }
        }
    }
    out.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    out.into_iter().take(2).map(|(_, b)| b).collect()
}

fn quotient(x: &Mat, cols: &Columns, y: &[f64]) -> Option<Expr> {
    let axes = Expr::inputs(x.cols());
    let trends = trends(cols, y, &axes);
    if trends.is_empty() {
        return None;
    }
    let mut basis = vec![Expr::one()];
    let mut extra = Vec::new();
    for (i, u) in axes.iter().enumerate() {
        basis.push(u.clone());
        for (j, v) in axes[..=i].iter().enumerate() {
            basis.push(u * v);
            for t in &axes[..=j] {
                extra.push(u * v * t);
            }
            for t in &axes {
                extra.push((t * (u + v)).powi(2));
            }
        }
    }
    if x.rows() < basis.len() + 10 {
        return None;
    }
    let mut gates = Vec::new();
    for (i, u) in axes.iter().enumerate() {
        let mut phases = vec![u.clone()];
        for (j, v) in axes.iter().enumerate() {
            if j < i {
                phases.extend([u + v, u - v]);
            }
            if i != j && cols.col(j).iter().all(|v| *v > 0.) {
                phases.extend([u + v.log(), u - v.log()]);
            }
        }
        gates.extend(phases.into_iter().flat_map(|p| [p.cos(), p.sin()]));
    }
    let design = Mat::from_cols(&basis.iter().map(|e| cols.eval(e)).collect::<Vec<_>>());
    let contrasts = directions(&design, basis.len()..basis.len() + 6);
    let sig = |v: &[f64]| std::array::from_fn::<_, 6, _>(|i| dot(contrasts.row(i), v));
    let mut rays: Vec<_> = extra
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            let v = sig(&cols.eval(e));
            let len = norm(&v);
            (len > 1e-14).then(|| (v[0].abs() / len, v.map(|t| t / len), i))
        })
        .collect();
    rays.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut carriers: Vec<_> = axes.clone();
    for a in &axes {
        for b in &axes {
            if a != b {
                carriers.push(a / b);
            }
        }
    }
    carriers.push(Expr::one());
    let carriers: Vec<_> = carriers.into_iter().map(|c| (cols.eval(&c), c)).collect();
    let mut z = vec![0.; x.rows()];
    for base in trends {
        let inv: Vec<_> = y.iter().zip(cols.eval(&base)).map(|(a, b)| (a - b).recip()).collect();
        if !inv.iter().all(|v| v.is_finite()) {
            continue;
        }
        for gate in &gates {
            let w = cols.eval(gate);
            if w.contains(&0.) {
                continue;
            }
            for divide in [false, true] {
                let p: Vec<_> = w.iter().zip(&inv).map(|(g, t)| if divide { t / g } else { t * g }).collect();
                for (m, carrier) in &carriers {
                    for ((z, m), p) in z.iter_mut().zip(m).zip(&p) {
                        *z = m * p;
                    }
                    let s = sig(&z);
                    let len = norm(&s);
                    if !(1e-24..1e50).contains(&len) {
                        continue;
                    }
                    let extra = if len < 1e-8 * norm(&z) {
                        None
                    } else {
                        let key = s[0].abs() / len;
                        let start = rays.partition_point(|a| a.0 < key - 1e-6);
                        let Some((_, _, i)) = rays[start..].iter().take_while(|r| r.0 < key + 1e-6).find(|r| dot(&r.1, &s).abs() > (1. - 1e-10) * len) else {
                            continue;
                        };
                        Some(&extra[*i])
                    };
                    let mut terms = basis.clone();
                    terms.extend(extra.cloned());
                    let Some(den) = linear(cols, &z, &terms) else {
                        continue;
                    };
                    if den.is_zero() {
                        continue;
                    }
                    let term = if divide { carrier / (gate * den) } else { carrier * gate / den };
                    let law = &base + term;
                    if accepts(cols, y, &law) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, cols: &Columns, y: &[f64]) -> Option<Expr> {
    quotient(x, cols, y).or_else(|| product(x, cols, y))
}
