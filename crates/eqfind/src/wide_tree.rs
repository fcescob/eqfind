use eqfind_core::check::fvu;
use eqfind_core::constants::constant;
use eqfind_core::linalg::{allclose, axpy, dot, lstsq_gelsy, mean, median};
use eqfind_core::{Expr, Mat, values};

fn indices(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Form {
    Sum(u64, u64),
    Pair(usize, usize),
    Mix(usize, usize, usize, i8),
}
use Form::*;

impl Form {
    fn mask(self) -> u64 {
        match self {
            Sum(m, _) => m,
            Pair(i, j) => (1 << i) | (1 << j),
            Mix(i, j, k, _) => (1 << i) | (1 << j) | (1 << k),
        }
    }

    fn expr(self) -> Expr {
        match self {
            Sum(m, neg) => Expr::sum(indices(m).map(|i| if neg & (1 << i) == 0 { Expr::sym(i) } else { -Expr::sym(i) })),
            Pair(i, j) => Expr::sym(i) * Expr::sym(j),
            Mix(i, j, k, s) => Expr::sym(i) + i64::from(s) * &(Expr::sym(j) * Expr::sym(k)),
        }
    }

    fn column(self, x: &Mat) -> Vec<f64> {
        match self {
            Sum(m, neg) => {
                let mut v = vec![0.; x.rows()];
                for i in indices(m) {
                    let sign = if neg & (1 << i) == 0 { 1. } else { -1. };
                    for (t, u) in v.iter_mut().zip(x.col_iter(i)) {
                        *t += sign * u;
                    }
                }
                v
            }
            Pair(i, j) => x.row_iter().map(|r| r[i] * r[j]).collect(),
            Mix(i, j, k, s) => x.row_iter().map(|r| r[i] + f64::from(s) * r[j] * r[k]).collect(),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Plain,
    Sin,
    Cos,
}
use Op::*;

#[derive(Clone, Copy, PartialEq)]
struct Atom(Form, Op);

impl Atom {
    fn expr(self) -> Expr {
        let t = self.0.expr();
        match self.1 {
            Plain => t,
            Sin => t.sin(),
            Cos => t.cos(),
        }
    }
}

fn center(v: &mut [f64]) -> f64 {
    let bias = mean(v);
    for t in v {
        *t -= bias;
    }
    bias
}

fn groups(x: &Mat, axes: u64, z: &[f64], log: bool) -> Vec<Form> {
    let d = x.cols();
    let mut target = z.to_vec();
    center(&mut target);
    let scale = dot(&target, &target).sqrt();
    let mut marginal = Vec::new();
    let mut squares = Vec::new();
    let mut edges = Vec::new();
    let mut cross = Mat::zeros(d, d);
    let mut columns = vec![Vec::new(); d];
    for i in indices(axes) {
        let mut u = x.col(i);
        center(&mut u);
        let size = dot(&u, &u).sqrt();
        if !(1e-40..1e40).contains(&size) {
            continue;
        }
        for v in &mut u {
            *v /= size;
        }
        marginal.push((dot(&target, &u) / scale, i));
        let weighted: Vec<_> = u.iter().zip(&target).map(|(a, b)| a * b).collect();
        squares.push((dot(&u, &weighted).abs(), i));
        for j in indices(axes & ((1 << i) - 1)) {
            if columns[j].is_empty() {
                continue;
            }
            let t = dot(&weighted, &columns[j]) * (z.len() as f64).sqrt() / scale;
            cross[(i, j)] = t;
            cross[(j, i)] = t;
            edges.push((t.abs(), i, j));
        }
        columns[i] = u;
    }
    let noise = 1. / (z.len() as f64).sqrt();
    let mut out = Vec::new();
    if log {
        squares.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut v = vec![0.; z.len()];
        for (size, i) in squares.into_iter().take(4) {
            if size < 2. * scale * noise * noise {
                break;
            }
            for j in indices(axes & !(1 << i)) {
                if columns[j].is_empty() {
                    continue;
                }
                for (n, t) in v.iter_mut().enumerate() {
                    *t = target[n] * columns[i][n] * columns[j][n];
                }
                for k in indices(axes & !(1 << i) & ((1 << j) - 1)) {
                    if columns[k].is_empty() {
                        continue;
                    }
                    let c = dot(&v, &columns[k]);
                    if c.abs() > 2.7 * scale * noise.powi(3) {
                        out.push(Mix(i, j, k, c.signum() as i8));
                    }
                }
            }
        }
    }
    let mut record = |m: u64, neg: u64| {
        let first = m.isolate_lowest_one();
        out.push(Sum(m, if neg & first == 0 { neg } else { m ^ neg }));
    };
    marginal.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    let (mut m, mut neg) = (0u64, 0u64);
    let mut strong = 0u64;
    for (t, i) in marginal {
        if t.abs() < 1.8 * noise {
            break;
        }
        m |= 1 << i;
        if t < 0. {
            neg |= 1 << i;
        }
        if !log && t.abs() > 2.5 * noise && strong.count_ones() < 7 {
            strong |= 1 << i;
        }
        if m.count_ones() > 1 {
            record(m, neg);
        }
    }
    let mut s = strong;
    while s != 0 {
        if s.count_ones() > 1 {
            record(s, s & neg);
        }
        s = (s - 1) & strong;
    }
    let threshold = (2. * (axes.count_ones() as f64).ln() - 2.).max(3.).sqrt();
    edges.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (strength, i, j) in edges.into_iter().take(24) {
        if strength < 2. * noise {
            break;
        }
        for polarity in [1., -1.] {
            let mut m = (1 << i) | (1 << j);
            let mut neg = if polarity * cross[(i, j)] < 0. { 1 << j } else { 0 };
            loop {
                record(m, neg);
                let mut best = 0_f64;
                let mut bit = 0;
                for k in indices(axes & !m) {
                    let link: f64 = indices(m).map(|l| if neg & (1 << l) == 0 { cross[(k, l)] } else { -cross[(k, l)] }).sum();
                    if link.abs() > best.abs() {
                        best = link;
                        bit = 1 << k;
                    }
                }
                if best.abs() < threshold * noise * (m.count_ones() as f64).sqrt() {
                    break;
                }
                m |= bit;
                if polarity * best < 0. {
                    neg |= bit;
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

struct Column {
    atom: Atom,
    v: Vec<f64>,
    bias: f64,
    size: f64,
}

fn add(bank: &mut Vec<Column>, atom: Atom, mut v: Vec<f64>, log: bool) {
    if log {
        for t in &mut v {
            *t = t.abs().ln();
        }
    }
    let bias = center(&mut v);
    let size = dot(&v, &v).sqrt();
    if (1e-40..1e40).contains(&size) {
        for t in &mut v {
            *t /= size;
        }
        bank.push(Column { atom, v, bias, size });
    }
}

fn waves(x: &Mat, bank: &mut Vec<Column>, form: Form, log: bool) {
    let mut v = form.column(x);
    let mut sine = Vec::with_capacity(v.len());
    for t in &mut v {
        let (s, c) = t.sin_cos();
        sine.push(s);
        *t = c;
    }
    add(bank, Atom(form, Sin), sine, log);
    add(bank, Atom(form, Cos), v, log);
}

struct Fit {
    bias: f64,
    terms: Vec<(Atom, f64)>,
    exact: bool,
}

fn fit(bank: &mut Vec<Column>, z: &[f64], dense: bool, mut enrich: impl FnMut(&mut Vec<Column>, &[f64])) -> Option<Fit> {
    let n = z.len();
    let mut r = z.to_vec();
    let mut bias = center(&mut r);
    let energy = dot(&r, &r);
    if !(1e-80..1e80).contains(&energy) {
        return None;
    }
    let cutoff = (2. * (bank.len() as f64).ln()).max(10.) / n as f64;
    let mut support = Vec::new();
    let steps = if dense {
        support.extend(0..bank.len());
        0
    } else {
        (n / 5).min(72)
    };
    let mut lengths = if dense { Vec::new() } else { vec![1.; bank.len()] };
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut exact = false;
    for _ in 0..steps {
        let energy_left = dot(&r, &r);
        let mut gain = cutoff * energy_left;
        let mut best = None;
        for (i, c) in bank.iter().enumerate() {
            if lengths[i] < 1e-10 {
                continue;
            }
            let a = dot(&r, &c.v).powi(2);
            if a > gain * lengths[i] {
                best = Some(i);
                gain = a / lengths[i];
            }
        }
        let Some(i) = best else { break };
        let mut u = bank[i].v.clone();
        for q in &basis {
            axpy(-dot(&u, q), q, &mut u);
        }
        let size = dot(&u, &u).sqrt();
        if size < 1e-6 {
            break;
        }
        for t in &mut u {
            *t /= size;
        }
        axpy(-dot(&r, &u), &u, &mut r);
        support.push(i);
        if dot(&r, &r) < energy * 1e-17 {
            exact = true;
            break;
        }
        if basis.len() < 6 && gain > 0.08 * energy_left {
            let old = bank.len();
            enrich(bank, &r);
            for c in &bank[old..] {
                lengths.push(1. - basis.iter().map(|q| dot(&c.v, q).powi(2)).sum::<f64>());
            }
        }
        for (l, c) in lengths.iter_mut().zip(bank.iter()) {
            *l -= dot(&u, &c.v).powi(2);
        }
        basis.push(u);
    }
    if support.is_empty() {
        return None;
    }
    let a = Mat::from_fn(n, support.len(), |i, j| bank[support[j]].v[i]);
    let mut rhs = z.to_vec();
    center(&mut rhs);
    let result = lstsq_gelsy(&a, &rhs, Some(1e-11)).ok()?;
    if dense {
        if a.row_iter().zip(&rhs).map(|(r, t)| (dot(r, &result.x) - t).powi(2)).sum::<f64>() > energy * 1e-17 {
            return None;
        }
        exact = true;
    }
    let mut terms = Vec::new();
    for (i, b) in support.into_iter().zip(result.x) {
        let c = &bank[i];
        if b.abs() < 1e-9 * energy.sqrt() {
            continue;
        }
        let w = b / c.size;
        bias -= w * c.bias;
        if exact {
            terms.push((c.atom, w));
        } else if (w - w.round()).abs() < 0.24 && (1.0..=8.).contains(&w.round().abs()) {
            terms.push((c.atom, w.round()));
        }
    }
    if bias.abs() < 1e-9 * (energy / n as f64).sqrt() {
        bias = 0.;
    }
    (!terms.is_empty()).then_some(Fit { bias, terms, exact })
}

fn sum(terms: &[(Atom, f64)]) -> Expr {
    let mut counts = [0; 64];
    for &(Atom(form, op), _) in terms {
        if let (Pair(i, j), Plain) = (form, op) {
            counts[i] += 1;
            counts[j] += 1;
        }
    }
    let mut pieces = Vec::new();
    let mut buckets: [Vec<Expr>; 64] = std::array::from_fn(|_| Vec::new());
    for &(t, w) in terms {
        if let Atom(Pair(i, j), Plain) = t {
            let (a, b) = if counts[i] >= counts[j] { (i, j) } else { (j, i) };
            buckets[a].push(constant(w) * Expr::sym(b));
        } else {
            pieces.push(constant(w) * t.expr());
        }
    }
    for (i, v) in buckets.into_iter().enumerate() {
        if !v.is_empty() {
            pieces.push(Expr::sym(i) * Expr::sum(v));
        }
    }
    Expr::sum(pieces)
}

fn available(axes: u64, terms: &[(Atom, f64)]) -> u64 {
    terms.iter().fold(axes, |m, (t, _)| m & !t.0.mask())
}

fn solve(x: &Mat, y: &[f64], axes: u64, log: bool, split: bool) -> Option<Expr> {
    let mut z = Vec::new();
    let target = if log {
        if y.contains(&0.) {
            let rows: Vec<_> = (0..y.len()).filter(|&i| y[i] != 0.).collect();
            if rows.len() < 64 {
                return None;
            }
            let nonzero: Vec<_> = rows.iter().map(|&i| y[i]).collect();
            return solve(&x.select_rows(&rows), &nonzero, axes, log, split);
        }
        z.extend(y.iter().map(|t| t.abs().ln()));
        &z[..]
    } else {
        y
    };
    let mut forms: Vec<_> = indices(axes).map(|i| Sum(1 << i, 0)).collect();
    let mut bank = Vec::new();
    for &form in &forms {
        add(&mut bank, Atom(form, Plain), form.column(x), log);
    }
    let mut previous = Vec::new();
    for stage in 0..3 {
        if stage == 0 && (forms.len() < 20 || 2 * forms.len() >= y.len()) {
            continue;
        }
        if stage == 1 {
            let n = forms.len();
            if log {
                forms.extend(groups(x, axes, target, true));
            } else {
                for i in indices(axes) {
                    for j in indices(axes).take_while(|&j| j <= i) {
                        forms.push(Pair(i, j));
                    }
                }
            }
            for &form in &forms[n..] {
                add(&mut bank, Atom(form, Plain), form.column(x), log);
            }
        }
        if stage == 2 {
            if !log {
                forms.extend(groups(x, axes, target, false));
            }
            for &form in &forms {
                if matches!(form, Pair(..)) && axes.count_ones() > 20 {
                    continue;
                }
                waves(x, &mut bank, form, log);
            }
        }
        let Some(fit) = fit(&mut bank, target, stage == 0, |bank, r| {
            if (stage == 1 && log && axes.count_ones() > 16) || (stage == 2 && axes.count_ones() <= 32) {
                for form in groups(x, axes, r, log) {
                    if !forms.contains(&form) {
                        forms.push(form);
                        if log {
                            add(bank, Atom(form, Plain), form.column(x), true);
                        }
                        if stage == 2 {
                            waves(x, bank, form, log);
                        }
                    }
                }
            }
        }) else {
            continue;
        };
        if !log && fit.exact {
            return Some(constant(fit.bias) + sum(&fit.terms));
        }
        if !split || fit.terms == previous {
            continue;
        }
        if log {
            if fit.terms.iter().any(|(_, w)| (w - w.round()).abs() > 1e-7 || w.abs() > 16.) {
                continue;
            }
            let mut product = Expr::one();
            for &(t, w) in &fit.terms {
                product = product * t.expr().powi(w.round() as i64);
            }
            if fit.exact {
                let magnitude = fit.bias.exp();
                if magnitude.is_finite() {
                    let k = magnitude.copysign(y[0] / values(&product, &x.select_rows(&[0]))[0]);
                    return Some(constant(k) * product);
                }
            } else {
                for n in (1..=fit.terms.len()).rev().take(3) {
                    let rest = available(axes, &fit.terms[..n]);
                    if rest != 0 {
                        let r: Vec<_> = values(&product, x).iter().zip(y).map(|(p, y)| y / p).collect();
                        if let Some(tail) = solve(x, &r, rest, false, false) {
                            return Some(product * tail);
                        }
                    }
                    if n > 1 {
                        let (last, w) = fit.terms[n - 1];
                        product = product / last.expr().powi(w as i64);
                    }
                }
            }
        } else {
            let rest = available(axes, &fit.terms);
            if rest != 0 {
                let offset = sum(&fit.terms);
                let r: Vec<_> = values(&offset, x).iter().zip(y).map(|(p, y)| y - p).collect();
                if let Some(tail) = solve(x, &r, rest, true, true) {
                    return Some(offset + tail);
                }
            }
        }
        previous = fit.terms;
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 64 || !(1..=64).contains(&x.cols()) {
        return None;
    }
    let axes = u64::MAX >> (64 - x.cols());
    for log in [false, true] {
        if let Some(e) = solve(x, y, axes, log, true) {
            let p = values(&e, x);
            if fvu(&p, y).is_some_and(|v| v <= 1e-22) && allclose(&p, y, 1e-10, 1e-12 * median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>())) {
                return Some(e);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, f: impl Fn(&[f64]) -> f64) {
        let mut rng = Generator::new(7235);
        let order = rng.permutation(d);
        let mut sample = |n| {
            let x = Mat::from_vec(n, d, rng.uniform_vec(-1., 1., n * d));
            let y = x.row_iter().map(&f).collect::<Vec<_>>();
            (x.select_cols(&order), y)
        };
        let (x, y) = sample(409);
        let e = propose(&x, &y).unwrap();
        let (test, truth) = sample(117);
        assert!(fvu(&values(&e, &test), &truth).unwrap() < 1e-22, "{e}");
    }

    #[test]
    fn shuffled_product_of_signed_groups() {
        transfer(19, |x| (x[0] - x[1] + x[2] + x[3] - x[4]) * (x[5] + x[6] - x[7]) * (x[8] * x[9] - x[10] + 2. * x[11]));
    }

    #[test]
    fn shuffled_waves_behind_a_sum() {
        transfer(16, |x| x[0] - x[1] + x[2] * x[3] + (x[4] + x[5] - x[6]).sin() * (x[7] - x[8]).cos() * x[9]);
    }

    #[test]
    fn overlapping_marginals_of_odd_groups() {
        transfer(15, |x| (x[0] - x[1] + x[2]).sin() + (x[3] - x[4] + x[5]).sin());
    }

    #[test]
    fn sparse_scaled_interactions() {
        transfer(64, |x| 0.125 + x[0] * (x[1] + x[2] - x[3]) + x[4] * x[5] - 3. * x[6] * x[6] + 1.5 * x[7]);
    }

    #[test]
    fn log_identity_does_not_authorize_the_wrong_sign() {
        let x = Mat::from_vec(213, 12, Generator::new(815).uniform_vec(-1., 1., 213 * 12));
        let mut y = x.row_iter().map(|r| (r[3] + r[5]) * r[8] * r[9]).collect::<Vec<_>>();
        y[12] = -y[12];
        assert!(propose(&x, &y).is_none());
    }
}
