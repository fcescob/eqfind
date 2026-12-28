use super::*;

// A signed exchange symmetry identifies the pair, but not its order.
// Rank powers by the additive variation left after taking out the zero.
pub(super) fn differences(bank: &mut Bank) -> Option<Expr> {
    let (n, d) = bank.x.shape();
    let neg = bank.y.iter().filter(|v| **v < 0.).count();
    if neg.min(n - neg) < 3 || bank.y.contains(&0.) {
        return None;
    }
    for a in 0..d {
        for b in 0..a {
            let u = bank.row(a + 1);
            let v = bank.row(b + 1);
            let sign = (u[0] - v[0]) * bank.y[0];
            if u.iter().zip(v).zip(bank.y).any(|((&x, &z), &y)| (x - z) * y * sign <= 0.) {
                continue;
            }
            let mut axes: Vec<_> = (0..d).filter(|&j| j != a && j != b).collect();
            if axes.len() > 5 {
                rank_axes(bank, &mut axes);
                axes.truncate(5);
            }
            let basis = polynomials(&axes, 2);
            if 4 * basis.len() + 16 > n {
                continue;
            }
            let mut qr = Span::new(n.min(4 * basis.len() + 64), 4 * basis.len(), false);
            for t in polynomials(&axes, 1) {
                qr.push(bank, t);
            }
            let mut best = (f64::INFINITY, 0);
            for power in 1..=6 {
                for (i, z) in qr.v.iter_mut().enumerate() {
                    *z = (bank.y[i] / (u[i].powi(power) - v[i].powi(power))).abs().ln();
                }
                project(&qr.q, &mut qr.v, &mut qr.coeff);
                let score = dot(&qr.v, &qr.v);
                if score < best.0 {
                    best = (score, power);
                }
            }
            if best.1 == 0 {
                continue;
            }
            let power = best.1;
            let id = bank.atoms.len();
            bank.atoms.push(Atom::Difference { a, b, power });
            bank.data.extend(bank.x.row_iter().map(|r| r[a].powi(power) - r[b].powi(power)));
            qr.truncate(0);
            for &t in &basis {
                for term in [t.times(id), t.other()] {
                    if let Some(e) = qr.push(bank, term) {
                        return Some(e);
                    }
                }
            }
            let rank = qr.terms.len();
            for &j in &axes {
                for cosine in [true, false] {
                    let wave = bank.wave(j, None, 1., cosine);
                    for &t in &basis {
                        for term in [t.times(id), t.other()] {
                            if let Some(e) = qr.push(bank, term.times(wave)) {
                                return Some(e);
                            }
                        }
                    }
                    qr.truncate(rank);
                    bank.rewind(wave);
                }
            }
            bank.rewind(id);
        }
    }
    None
}

// A shared radial warp gives odd features x/r and even features
// (1-1/r)/s where r²=1+s*x². Rationalizing the latter is essential as
// s -> 0: at zero the dictionary is just a graded polynomial basis.
fn warp(bank: &mut Bank, axes: &[usize], slope: f64, start: usize) {
    bank.rewind(start);
    for even in [false, true] {
        for &axis in axes {
            bank.atoms.push(Atom::Radial { axis, slope, even });
            bank.data.extend(bank.x.col_iter(axis).map(|x| {
                let r = (1. + slope * x * x).sqrt();
                if even { x * x / (r * (1. + r)) } else { x / r }
            }));
        }
    }
}

fn radial_span(qr: &mut Span, bank: &Bank, terms: &[Term]) {
    qr.truncate(0);
    for &t in terms {
        qr.add(bank, t, false);
        qr.add(bank, t.other(), false);
    }
}

pub(super) fn radial(bank: &mut Bank, axes: &[usize]) -> Option<Expr> {
    let axes = &axes[..axes.len().min(4)];
    let n = bank.y.len().min(80);
    let mut qr = Span::new(n, 28, true);
    let mut terms = Vec::with_capacity(14);
    // Each radial subset shares its QR across all remaining phase axes.
    let start = bank.atoms.len();
    for mask in 1usize..(1 << axes.len()) {
        let count = mask.count_ones() as usize;
        if count < 2 || count >= axes.len() {
            continue;
        }
        let mut active = [0; 3];
        let mut slots = active.iter_mut();
        for (i, &j) in axes.iter().enumerate() {
            if mask & (1 << i) != 0 {
                *slots.next().unwrap() = j;
            }
        }
        let radial = &active[..count];
        let scale = radial.iter().flat_map(|&j| bank.row(j + 1)).fold(0f64, |m, z| m.max(z.abs()));
        if !scale.powi(4).is_normal() {
            continue;
        }
        terms.clear();
        terms.push(ONE);
        for first in [start, start + count] {
            for i in first..first + count {
                for j in first..=i {
                    terms.push(ONE.times(i).times(j));
                }
            }
        }
        warp(bank, radial, 0., start);
        radial_span(&mut qr, bank, &terms);
        if qr.terms.len() != 2 * terms.len() {
            bank.rewind(start);
            continue;
        }
        let mut best = (1e-7, ONE, 0, false);
        for &j in axes {
            if radial.contains(&j) {
                continue;
            }
            for cos in [true, false] {
                let wave = bank.wave(j, None, 1., cos);
                for &t in &terms {
                    for z in [t, t.other()] {
                        if qr.residual(bank, z.times(wave)).is_some() {
                            let ss = dot(&qr.v, &qr.v);
                            if ss < best.0 {
                                best = (ss, z, j, cos);
                            }
                        }
                    }
                }
                bank.rewind(wave);
            }
        }
        bank.rewind(start);
        let (score, pivot, axis, cosine) = best;
        if score >= 1e-7 {
            continue;
        }
        let mut loss = |h: f64| {
            warp(bank, radial, h / (scale * scale), start);
            radial_span(&mut qr, bank, &terms);
            if qr.terms.len() != 2 * terms.len() {
                return f64::INFINITY;
            }
            let wave = bank.wave(axis, None, 1., cosine);
            if qr.residual(bank, pivot.times(wave)).is_none() {
                return f64::INFINITY;
            }
            dot(&qr.v, &qr.v)
        };
        let (h, error) = minimize(-0.75, 0.75, &mut loss);
        if error < 1e-21 {
            loss(h);
            let term = pivot.times(bank.atoms.len() - 1);
            if let Some(e) = qr.dependence(bank, term) {
                return Some(e);
            }
        }
        bank.rewind(start);
    }
    None
}

// Rounding an almost-rational relation can expose the original nonlinear
// scale much more precisely. Take one Gauss-Newton step on that relation,
// differentiating through every warped factor. The emitter rechecks it.
pub(super) fn polish(bank: &Bank, terms: &[Term], beta: &[f64]) -> Option<Vec<Atom>> {
    if !bank.atoms.iter().any(|a| matches!(a, Atom::Radial { .. })) {
        return None;
    }
    let mut weights = [0.; 12];
    for (w, &c) in weights.iter_mut().zip(beta) {
        *w = limit_denominator(c, 64)?.to_f64();
        if (*w - c).abs() > 5e-8 * c.abs() {
            return None;
        }
    }
    let (mut gg, mut gr) = (0., 0.);
    for (i, &y) in bank.y.iter().enumerate() {
        let (mut r, mut g) = (0., 0.);
        for (t, &weight) in terms.iter().zip(&weights) {
            let mut value = if t.response { weight * y * y } else { weight };
            let mut derivative = 0.;
            for id in t.ids.into_iter().take_while(|&j| j != 0) {
                value *= bank.row(id as usize)[i];
                if let Atom::Radial { axis, slope, even } = bank.atoms[id as usize] {
                    let xx = bank.x[(i, axis)].powi(2);
                    let z = (1. + slope * xx).sqrt();
                    derivative -= 0.5 * xx / (z * z);
                    if even {
                        derivative -= 0.5 * xx / (z * (z + 1.));
                    }
                }
            }
            r += value;
            g += value * derivative;
        }
        gr += g * r;
        gg += g * g;
    }
    let step = gr / gg;
    if !step.is_finite() {
        return None;
    }
    let mut adjusted = bank.atoms.clone();
    for a in &mut adjusted {
        if let Atom::Radial { slope, .. } = a {
            *slope -= step;
        }
    }
    Some(adjusted)
}

// Orthogonal projection in log space estimates the elasticities, including
// the zeroes of dummy variables. Half-integer rounding is only a proposal:
// both the remaining multiplier and the final signed equation must fit.
pub(super) fn envelope(bank: &Bank) -> Option<Expr> {
    let (n, d) = bank.x.shape();
    if bank.y.contains(&0.) || bank.x.as_slice().contains(&0.) {
        return None;
    }
    let logs: Vec<_> = bank.y.iter().map(|y| y.abs().ln()).collect();
    let z = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { bank.x[(i, j)].abs().ln() });
    let fit = lstsq_gelsy(&z, &logs, Some(1e-10)).ok()?;
    if fit.rank != d + 1 {
        return None;
    }
    if bank.y.iter().any(|&v| v < 0.)
        && bank.y.iter().any(|&v| v > 0.)
        && let Some(e) = sign_cone(bank, &z, &logs)
    {
        return Some(e);
    }
    let mut power = [0i32; 12];
    for (p, b) in power.iter_mut().zip(&fit.x[..d]) {
        *p = (2. * b).round() as i32;
        if !(-12..=12).contains(p) {
            return exponential(bank, &logs, &z);
        }
    }
    let power = &mut power[..d];
    let error = z.row_iter().zip(&logs).map(|(r, y)| (dot(r, &fit.x) - y).powi(2)).sum::<f64>();
    if error > 0.01 * n as f64 {
        let avg = mean(&logs);
        let total = logs.iter().map(|z| (z - avg).powi(2)).sum::<f64>();
        if error < 0.8 * total
            && let Some(law) = phase_products(bank, &z, &logs)
        {
            return Some(law);
        }
    }
    if power.iter().filter(|p| **p != 0).count() < 2 {
        return None;
    }
    if error > 0.25 * n as f64 {
        return None;
    }
    let mut residual = vec![0.; n];
    let apply = |power: &[i32], out: &mut [f64]| {
        out.copy_from_slice(bank.y);
        for (j, &p) in power.iter().enumerate() {
            if p != 0 {
                for (y, &x) in out.iter_mut().zip(bank.row(j + 1)) {
                    *y /= if p % 2 == 0 { x.powi(p / 2) } else { x.sqrt().powi(p) };
                }
            }
        }
    };
    let product = |p: &[i32]| Expr::product(p.iter().enumerate().filter(|(_, k)| **k != 0).map(|(j, &k)| Expr::sym(j).powr(k.into(), 2)));
    apply(power, &mut residual);
    if residual.iter().any(|z| !z.is_finite() || *z == 0.) {
        return None;
    }
    let center = mean(&residual);
    let variance = residual.iter().map(|z| (z - center).powi(2)).sum::<f64>();
    if variance <= 1e-22 * n as f64 * center.powi(2) {
        return verified(bank.x, bank.y, number(center) * product(power));
    }
    if error < 0.001 * n as f64 {
        let mut best = (variance * 0.9, 0);
        for j in 0..d {
            let x = bank.row(j + 1);
            let x0 = mean(x);
            let (mut xx, mut xy) = (0., 0.);
            for (u, y) in x.iter().zip(&residual) {
                xx += (u - x0).powi(2);
                xy += (u - x0) * (y - center);
            }
            let score = xy * xy / xx;
            if score > best.0 {
                best = (score, j);
            }
        }
        if best.0 > variance * 0.9 && smooth(bank.row(best.1 + 1), &residual, variance) {
            let j = best.1;
            // A reciprocal Taylor series is preferable to a poorly
            // identified frequency on a very short arc. Fit the smallest
            // order that reaches the precision of the deflated data.
            if residual.iter().all(|v| v.signum() == residual[0].signum()) {
                let mut reduced = Bank::new(bank.x, &residual);
                let inv = reduced.atoms.len();
                reduced.atoms.push(Atom::Inverse(j));
                reduced.data.extend(bank.row(j + 1).iter().map(|x| x.recip()));
                let mut qr = Span::new(48.min(n), 8, true);
                for degree in (0..=ONE.ids.len()).step_by(2) {
                    qr.add(&reduced, Term::powers(inv, degree, 0, 0), false);
                    let rank = qr.terms.len();
                    if let Some(f) = qr.push(&reduced, Y) {
                        return verified(bank.x, bank.y, product(power) * f);
                    }
                    qr.truncate(rank);
                }
            }
            let initial = power[j];
            for p in [initial, initial + 1, initial - 1] {
                power[j] = p;
                apply(power, &mut residual);
                if let Some(f) = periodic_gain(bank.row(j + 1), &residual, j)
                    && let Some(law) = verified(bank.x, bank.y, product(power) * f)
                {
                    return Some(law);
                }
            }
            power[j] = initial;
            apply(power, &mut residual);
        }
    }
    let mut reduced = Bank::new(bank.x, &residual);
    let width = 2 * d + d * (d - 1) + 4;
    if width + 16 > n {
        return None;
    }
    let mut qr = Span::new(n.min(width + 56), width, false);
    qr.push(&reduced, ONE);
    for j in 0..d {
        qr.push(&reduced, ONE.times(j + 1));
        let inv = reduced.atoms.len();
        reduced.atoms.push(Atom::Inverse(j));
        reduced.data.extend(bank.row(j + 1).iter().map(|x| x.recip()));
        qr.push(&reduced, ONE.times(inv));
        for k in 0..d {
            if j != k {
                qr.push(&reduced, ONE.times(inv).times(k + 1));
            }
        }
    }
    if let Some(f) = oscillation(&mut reduced, &mut qr) {
        return verified(bank.x, bank.y, product(power) * f);
    }
    None
}

// Multiplicative harmonics become sparse *additive* directions after
// quotienting log magnitudes by all coordinate elasticities. Use a short
// sketch to select directions, then identify the exponents on all rows.
fn phase_products(bank: &Bank, logs: &Mat, target: &[f64]) -> Option<Expr> {
    let (n, d) = bank.x.shape();
    let rows = n.min(80);
    let mut basis = Vec::with_capacity(rows * (d + 5));
    basis.resize(rows, (rows as f64).sqrt().recip());
    let mut col = vec![0.; rows];
    let mut work = [0.; 17];
    for j in 0..d {
        for (z, v) in col.iter_mut().zip(logs.col_iter(j)) {
            *z = v;
        }
        project(&basis, &mut col, &mut work);
        let s = norm(&col);
        if s < 1e-10 {
            return None;
        }
        basis.extend(col.iter().map(|v| v / s));
    }
    let mut residual = target[..rows].to_vec();
    project(&basis, &mut residual, &mut work);
    let initial = dot(&residual, &residual);
    let mut energy = initial;
    let mut chosen = Vec::with_capacity(4);
    let mut best = vec![0.; rows];
    let mut trig = vec![0.; 2 * rows];
    let (sine, cosine) = trig.split_at_mut(rows);
    for _ in 0..4 {
        let mut high = 0.25 * energy;
        let mut candidate = None;
        for j in 1..=d {
            for k in 0..=j {
                let a = bank.row(j);
                let b = bank.row(k);
                for i in 0..rows {
                    (sine[i], cosine[i]) = (0.5 * a[i] * b[i]).sin_cos();
                }
                for freq in [0.5, 1., 2.] {
                    if freq > 0.5 {
                        for (s, c) in sine.iter_mut().zip(&mut *cosine) {
                            (*s, *c) = (2. * *s * *c, *c * *c - *s * *s);
                        }
                    }
                    for cos in [false, true] {
                        let wave = if cos { &*cosine } else { &*sine };
                        for (v, t) in col.iter_mut().zip(wave) {
                            *v = t.abs().ln();
                        }
                        if chosen.is_empty() {
                            let avg = mean(&col);
                            let ss = col.iter().map(|v| (v - avg).powi(2)).sum::<f64>();
                            if dot(&col, &residual).powi(2) < 0.16 * ss * energy {
                                continue;
                            }
                        }
                        project(&basis, &mut col, &mut work);
                        let ss = dot(&col, &col);
                        let gain = dot(&col, &residual).powi(2);
                        if ss > 1e-14 && gain > high * ss {
                            high = gain / ss;
                            candidate = Some((j, k, freq, cos));
                            for (v, u) in best.iter_mut().zip(&col) {
                                *v = u / ss.sqrt();
                            }
                        }
                    }
                }
            }
        }
        chosen.push(candidate?);
        axpy(-dot(&best, &residual), &best, &mut residual);
        basis.extend_from_slice(&best);
        energy = dot(&residual, &residual);
        if energy <= 1e-16 * initial {
            break;
        }
    }
    if energy > 1e-16 * initial {
        return None;
    }
    let mut features = Expr::inputs(d);
    for (a, b, w, cos) in chosen {
        let phase = number(w) * bank.atoms[a].expr() * bank.atoms[b].expr();
        features.push(if cos { phase.cos() } else { phase.sin() });
    }
    let columns = Columns::new(bank.x);
    let vals: Vec<_> = features[d..].iter().map(|f| columns.eval(f)).collect();
    let design = Mat::from_fn(n, features.len() + 1, |i, j| if j <= d { logs[(i, j)] } else { vals[j - d - 1][i].abs().ln() });
    if !design.is_finite() {
        return None;
    }
    let fit = lstsq_gelsy(&design, target, Some(1e-10)).ok()?;
    if fit.rank != design.cols() {
        return None;
    }
    let mut gain = fit.x[d].exp();
    let mut factors = Vec::new();
    for (j, f) in features.into_iter().enumerate() {
        let beta = fit.x[j + usize::from(j >= d)];
        if beta.abs() < 1e-8 {
            continue;
        }
        let power = beta.round();
        if (power - beta).abs() > 1e-8 || power.abs() > 12. {
            return None;
        }
        let x0 = if j < d { bank.x[(0, j)] } else { vals[j - d][0] };
        if x0 < 0. && power as i64 % 2 != 0 {
            gain = -gain;
        }
        factors.push(f.powi(power as i64));
    }
    factors.push(number(bank.y[0].signum() * gain));
    verified(bank.x, bank.y, Expr::product(factors))
}

fn smooth(x: &[f64], y: &[f64], variance: f64) -> bool {
    let center = mean(x);
    let span = x.iter().fold(0f64, |m, z| m.max((z - center).abs()));
    let design = Mat::from_fn(x.len(), 4, |i, j| ((x[i] - center) / span).powi(j as i32));
    let Ok(fit) = lstsq_gelsy(&design, y, Some(1e-10)) else { return false };
    let err = design.row_iter().zip(y).map(|(r, v)| (dot(r, &fit.x) - v).powi(2)).sum::<f64>();
    err < 0.001 * variance
}

// Compete low-degree monomials against a cardinal sine of unknown
// frequency in the reciprocal coordinate. Its normalization keeps the
// small-frequency limit continuous. Use a short sketch for the search.
fn periodic_gain(x: &[f64], y: &[f64], j: usize) -> Option<Expr> {
    let y = &y[..y.len().min(64)];
    let mut v = vec![0.; y.len()];
    let t: Vec<_> = x[..y.len()].iter().map(|x| x.recip()).collect();
    let peak = t.iter().fold(0f64, |m, x| m.max(x.abs()));
    let mut u = vec![1.; y.len()];
    let mut g = vec![0.; y.len()];
    let mut best = (1e-25, 0., 0., 0., 0, 0, 0);
    for degree in 0..=2 {
        if degree > 0 {
            for (v, x) in u.iter_mut().zip(&t) {
                *v *= x;
            }
        }
        let uu = dot(&u, &u);
        for (p, h) in [1, -1, 2, -2].into_iter().flat_map(|p| [1, -1, 2, -2].map(|h| (p, h))) {
            for (a, b) in g.iter_mut().zip(y) {
                *a = b.powi(p);
            }
            let gg = dot(&g, &g);
            let gu = dot(&g, &u) / uu;
            axpy(-gu, &u, &mut g);
            let mut fit = |w: f64| {
                for (z, b) in v.iter_mut().zip(&t) {
                    let a = w * b;
                    *z = (a.sin() / a).powi(h);
                }
                let vu = dot(&v, &u) / uu;
                axpy(-vu, &u, &mut v);
                let c = dot(&g, &v) / dot(&v, &v);
                // Work in the preconditioned two-column span.
                let error = v.iter().zip(&g).map(|(v, y)| (c * v - y).powi(2)).sum::<f64>();
                (error / gg, c, gu - c * vu)
            };
            let (w, error) = minimize(0.01 / peak, 1.5 / peak, |w| fit(w).0);
            if error < best.0 {
                let (_, c, b) = fit(w);
                best = (error, w, c, b, p, h, degree);
            }
        }
    }
    let (_, w, a, b, p, h, degree) = best;
    if p == 0 {
        return None;
    }
    let z = Expr::sym(j).recip();
    let phase = number(w) * &z;
    let f = number(a) * (phase.sin() / phase).powi(h.into()) + number(b) * z.powi(degree);
    let m = if p.abs() == 1 {
        f
    } else if y[0] < 0. {
        -f.sqrt()
    } else {
        f.sqrt()
    };
    Some(if p < 0 { m.recip() } else { m })
}

// For large log ranges, first project out a single exponential and the
// power laws. Curvature in the residual identifies a two-axis module.
// The polynomial here estimates nuisance functions only; it is never
// returned. A second fit must recover a sparse algebraic identity.
fn exponential(bank: &Bank, logs: &[f64], z: &Mat) -> Option<Expr> {
    let (n, d) = bank.x.shape();
    let avg = mean(logs);
    let energy = logs.iter().map(|v| (v - avg).powi(2)).sum::<f64>();
    let mut best = (0.95 * energy, 0, 0.);
    for j in 0..d {
        let x = bank.row(j + 1);
        let m = mean(x);
        let (mut xx, mut xy) = (0., 0.);
        for (&u, &v) in x.iter().zip(logs) {
            xx += (u - m).powi(2);
            xy += (u - m) * (v - avg);
        }
        let score = xy * xy / xx;
        if score > best.0 {
            best = (score, j, xx.sqrt());
        }
    }
    let (_, axis, scale) = best;
    if scale == 0. {
        return None;
    }
    let x = bank.row(axis + 1);
    let design = Mat::from_fn(n, d + 2, |i, j| if j <= d { z[(i, j)] } else { x[i] / scale });
    let fit = lstsq_gelsy(&design, logs, Some(1e-11)).ok()?;
    let residual: Vec<_> = design.row_iter().zip(logs).map(|(r, v)| v - dot(r, &fit.x)).collect();
    let mut score = [0.; 12];
    let mut center = [0.; 12];
    let mut size = [0.; 12];
    let mut active = Vec::new();
    for j in 0..d {
        let col = bank.row(j + 1);
        center[j] = mean(col);
        let (mut s, mut t, mut v) = (0., 0., 0.);
        for (&u, &r) in col.iter().zip(&residual) {
            let a = (u - center[j]).powi(2);
            s += a;
            t += a * r;
            v += a * a;
        }
        size[j] = (s / n as f64).sqrt();
        if j != axis && v.is_normal() {
            score[j] = t.powi(2) / v;
            active.push(j);
        }
    }
    active.sort_unstable_by(|&a, &b| score[b].total_cmp(&score[a]));
    let &[a, b, ..] = active.as_slice() else { return None };
    let mut powers = Vec::new();
    for total in 0..=5 {
        powers.extend((0..=total).map(|k| (k, total - k)));
    }
    let rest: Vec<_> = (0..d).filter(|&j| j != a && j != b).collect();
    let k = powers.len();
    let design = Mat::from_fn(n, k + rest.len() + 1, |i, j| {
        if j < k {
            let (p, q) = powers[j];
            let std = |h: usize| (bank.x[(i, h)] - center[h]) / size[h];
            std(a).powi(p) * std(b).powi(q)
        } else if j - k < rest.len() {
            z[(i, rest[j - k])]
        } else {
            x[i] / scale
        }
    });
    let mut trend = design;
    let mut best = None;
    let mut loss = f64::INFINITY;
    let mut angular = vec![0.; n];
    for chart in 0..5 {
        if chart > 0 {
            let (i, j) = if chart <= 2 { (a, b) } else { (b, a) };
            for (p, z) in angular.iter_mut().zip(bank.row(j + 1)) {
                *p = if chart % 2 == 0 { z.cos() } else { z.sin() };
            }
            for row in 0..n {
                let u = (bank.x[(row, i)] - center[i]) / size[i];
                for (col, &(p, q)) in powers.iter().enumerate() {
                    trend[(row, col)] = u.powi(p) * angular[row].powi(q);
                }
            }
        }
        let fit = lstsq_gelsy(&trend, logs, Some(1e-11)).ok()?;
        if fit.rank != trend.cols() {
            continue;
        }
        let ss = trend.row_iter().zip(logs).map(|(r, v)| (dot(r, &fit.x) - v).powi(2)).sum::<f64>();
        if ss < loss {
            loss = ss;
            best = Some(fit);
            if loss < 1e-7 * n as f64 {
                break;
            }
        }
    }
    let fit = best?;
    let slope = fit.x.last()? / scale;
    let rate = limit_denominator(slope, 64)?.to_f64();
    if (slope - rate).abs() * scale > 0.02 * (n as f64).sqrt() {
        return None;
    }
    let mut y: Vec<_> = bank.y.iter().zip(x).map(|(&v, x)| v / (rate * x).exp()).collect();
    let mut factors = vec![(number(rate) * Expr::sym(axis)).exp()];
    for (&j, &c) in rest.iter().zip(&fit.x[k..]) {
        let p = c.round() as i32;
        if (c - p as f64).abs() > 0.03 || !(-8..=8).contains(&p) {
            return None;
        }
        if p != 0 {
            for (v, x) in y.iter_mut().zip(bank.row(j + 1)) {
                *v /= x.powi(p);
            }
            factors.push(Expr::sym(j).powi(p.into()));
        }
    }
    if !y.iter().all(|v| v.is_normal()) {
        return None;
    }
    let mut reduced = Bank::new(bank.x, &y);
    let mut qr = Span::new(n.min(88), 32, false);
    for (i, j) in [(a, b), (b, a)] {
        for cos in [true, false] {
            let wave = reduced.wave(j, None, 1., cos);
            // Grade by polynomial degree, allowing independent powers
            // of the angular variable up to that degree. Also test the
            // joint even-parity subspace (no odd-degree nuisance terms).
            for parity in [false, true] {
                qr.truncate(0);
                for order in 0..=ONE.ids.len() {
                    if parity && order % 2 == 1 {
                        continue;
                    }
                    let bound = if parity { order } else { order.min(ONE.ids.len() - order) };
                    for angle in 0..=bound {
                        let poly = if parity { order - angle } else { order };
                        let t = Term::powers(i + 1, poly, wave, angle);
                        for term in [t, t.other()] {
                            if let Some(e) = qr.push(&reduced, term) {
                                return verified(bank.x, bank.y, Expr::product(factors) * e);
                            }
                        }
                    }
                }
            }
            reduced.rewind(wave);
        }
    }
    None
}

// For y = M(x) * (u + b*v), a fixed sign of M bounds b by half-spaces.
// On the resulting interval log|y| - log|u+b*v| must be log-affine.
// Project both this residual and its derivative before the scalar step.
fn sign_cone(bank: &Bank, logs: &Mat, target: &[f64]) -> Option<Expr> {
    let (n, d) = bank.x.shape();
    let terms = polynomials(&(0..d).collect::<Vec<_>>(), 2);
    let mut v = vec![0.; n];
    let mut best = (0.65 * dot(bank.y, bank.y), ONE);
    for &t in &terms[1..] {
        bank.column(t, false, &mut v);
        let gain = dot(&v, bank.y).powi(2) / dot(&v, &v);
        if gain > best.0 {
            best = (gain, t);
        }
    }
    let first = best.1;
    if first.ids[0] == 0 {
        return None;
    }
    let mut u = vec![0.; n];
    bank.column(first, false, &mut u);
    let sign = dot(&u, bank.y).signum();
    let flips = u.iter().zip(bank.y).filter(|(x, y)| **x * **y * sign < 0.).count();
    if flips < 2 || flips > n / 4 {
        return None;
    }
    let base = Bank::new(logs, target);
    let mut qr = Span::new(n, d + 1, false);
    qr.push(&base, ONE);
    for j in 0..d {
        qr.push(&base, ONE.times(j + 1));
    }
    let mut grad = vec![0.; n];
    let mut tried = 0;
    for &second in &terms {
        bank.column(second, false, &mut v);
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        for i in 0..n {
            if bank.y[i] * sign * v[i] > 0. {
                lo = lo.max(-u[i] / v[i]);
            } else {
                hi = hi.min(-u[i] / v[i]);
            }
            if lo >= hi {
                break;
            }
        }
        if lo >= hi || !lo.is_finite() || !hi.is_finite() {
            continue;
        }
        tried += 1;
        if tried > 10 {
            break;
        }
        let mut b = 0.5 * lo + 0.5 * hi;
        for _ in 0..14 {
            for i in 0..n {
                let mix = u[i] + b * v[i];
                qr.v[i] = target[i] - mix.abs().ln();
                grad[i] = v[i] / mix;
            }
            project(&qr.q, &mut qr.v, &mut qr.coeff);
            if dot(&qr.v, &qr.v) < 1e-22 * n as f64 {
                for i in 0..n {
                    qr.v[i] = target[i] - (u[i] + b * v[i]).abs().ln();
                }
                let fit = lstsq_gelsy(logs, &qr.v, Some(1e-11)).ok()?;
                let mut factors = vec![number(sign * fit.x[d].exp())];
                for (j, &p) in fit.x[..d].iter().enumerate() {
                    if p.abs() > 1e-8 {
                        factors.push(Expr::sym(j).pow(&number(p)));
                    }
                }
                let term = |t: Term| Expr::product(t.ids.into_iter().filter(|&j| j != 0).map(|id| bank.atoms[id as usize].expr()));
                let law = Expr::product(factors) * (term(first) + number(b) * term(second));
                if let Some(law) = verified(bank.x, bank.y, law) {
                    return Some(law);
                }
                break;
            }
            project(&qr.q, &mut grad, &mut qr.coeff);
            let step = dot(&grad, &qr.v) / dot(&grad, &grad);
            if !step.is_finite() || step.abs() <= 1e-13 * b.abs() {
                break;
            }
            b += step.clamp((lo - b) * 0.8, (hi - b) * 0.8);
        }
    }
    None
}
