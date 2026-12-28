use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, lstsq, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

fn number(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 1000)
        && !q.is_zero()
        && (q.to_f64() - x).abs() <= 2e-10 * x.abs().max(1.)
    {
        return Expr::num(Num::Rat(q));
    }
    Expr::float(x)
}

fn bypass(x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut ratios = Vec::with_capacity(y.len());
    let mut best = 3;
    let mut found = None;
    let mut consider = |shape: &dyn Fn(usize) -> f64, name: &dyn Fn() -> Expr| {
        ratios.clear();
        for (i, &v) in y.iter().enumerate() {
            let a = v / shape(i);
            if a != 0. && a.is_finite() {
                ratios.push(a);
            }
        }
        ratios.sort_unstable_by(f64::total_cmp);
        let mut start = 0;
        let mut mode = None;
        for (i, &a) in ratios.iter().enumerate() {
            while a - ratios[start] > 4e-13 * a.abs() {
                start += 1;
            }
            let count = i + 1 - start;
            if count > best {
                best = count;
                mode = Some(ratios[(i + start) / 2]);
            }
        }
        if let Some(a) = mode {
            found = Some(number(a) * name());
        }
    };
    consider(&|_| 1., &Expr::one);
    for j in 0..x.cols() {
        consider(&|i| x[(i, j)], &|| Expr::sym(j));
        consider(&|i| x[(i, j)].abs().sqrt(), &|| magnitude(x, j).sqrt());
        for k in 0..=j {
            consider(&|i| x[(i, j)] * x[(i, k)], &|| Expr::sym(j) * Expr::sym(k));
        }
    }
    found.or_else(|| {
        let lo = y.iter().map(|v| v.abs()).filter(|v| *v > 0.).fold(f64::INFINITY, f64::min);
        y.iter().any(|v| v.abs() > 1e20 * lo).then(Expr::zero)
    })
}

fn magnitude(x: &Mat, j: usize) -> Expr {
    if x.col_iter(j).any(|v| v < 0.) { Expr::sym(j).abs() } else { Expr::sym(j) }
}

type Powers = [i8; 8];

fn monomials(d: usize) -> Vec<Powers> {
    fn extend(out: &mut Vec<Powers>, p: Powers, start: usize, d: usize, left: usize) {
        out.push(p);
        if left > 0 {
            for j in start..d {
                if p[j] >= 0 {
                    let mut q = p;
                    q[j] += 1;
                    extend(out, q, j, d, left - 1);
                }
            }
        }
    }
    let mut out = Vec::new();
    extend(&mut out, [0; 8], 0, d, 6);
    for j in 0..d {
        let mut p = [0; 8];
        p[j] = -1;
        extend(&mut out, p, 0, d, 3);
        for k in 0..=j {
            let mut q = p;
            q[k] -= 1;
            out.push(q);
        }
    }
    out
}

fn monomial(p: &Powers) -> Expr {
    p.iter().enumerate().filter(|&(_, &e)| e != 0).fold(Expr::one(), |a, (j, &e)| a * Expr::sym(j).powi(e.into()))
}

struct Bank {
    gates: Mat,
    poly: Mat,
}

impl Bank {
    fn moments(&self, v: &[f64]) -> Mat {
        Mat::from_fn(self.gates.rows(), v.len(), |g, i| self.gates[(g, i)] * v[i]).matmul(&self.poly)
    }

    fn column(&self, id: usize) -> Vec<f64> {
        let (g, k) = (id / self.poly.cols(), id % self.poly.cols());
        self.gates.row(g).iter().zip(self.poly.col_iter(k)).map(|(a, b)| a * b).collect()
    }

    fn reject(&self, lengths: &mut Mat, q: &[f64]) {
        let dots = self.moments(q);
        for (l, a) in lengths.as_mut_slice().iter_mut().zip(dots.as_slice()) {
            let left = *l - a * a;
            *l = if left > 1e-10 * *l { left } else { 0. };
        }
    }
}

fn project(mut a: Vec<f64>, basis: &[Vec<f64>], residual: &mut [f64]) -> Option<Vec<f64>> {
    let size = norm(&a);
    for q in basis {
        axpy(-dot(q, &a), q, &mut a);
    }
    let len = norm(&a);
    if !(len > 1e-8 * size && len.is_finite()) {
        return None;
    }
    for v in &mut a {
        *v /= len;
    }
    axpy(-dot(&a, residual), &a, residual);
    Some(a)
}

fn alignment(cross: f64, length: f64) -> f64 {
    if length > 0. { cross * cross / length } else { 0. }
}

fn pair(bank: &Bank, basis: &mut Vec<Vec<f64>>, z: &[f64], dots: &Mat) -> Option<Vec<usize>> {
    let energy = dot(z, z);
    let measure = |frequency: f64| {
        let step = frequency * std::f64::consts::PI / z.len() as f64;
        let mut v: Vec<_> = (0..z.len()).map(|i| (step * (i as f64 + 0.5)).cos()).collect();
        for q in basis.iter() {
            axpy(-dot(&v, q), q, &mut v);
        }
        axpy(-dot(&v, z) / energy, z, &mut v);
        bank.moments(&v)
    };
    let (a, b) = (measure(1.), measure(2.));
    let mut keys = Vec::with_capacity(a.as_slice().len());
    for (id, (&u, &v)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
        let mag = u.abs() + v.abs();
        if mag * mag * energy < 1e-16 * dots.as_slice()[id].powi(2) {
            let mut r = z.to_vec();
            if project(bank.column(id), basis, &mut r).is_some() && dot(&r, &r) < 1e-20 * energy {
                return Some(vec![id]);
            }
        }
        if mag > 0. && mag.is_finite() {
            keys.push((u * v.signum() / mag, id));
        }
    }
    keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    for window in keys.windows(2) {
        let [(u, i), (v, j)] = [window[0], window[1]];
        if v - u > 1e-8 {
            continue;
        }
        let mut r = z.to_vec();
        let Some(q) = project(bank.column(i), basis, &mut r) else { continue };
        basis.push(q);
        let independent = project(bank.column(j), basis, &mut r).is_some();
        basis.pop();
        if independent && dot(&r, &r) < 1e-20 * energy {
            return Some(vec![i, j]);
        }
    }
    None
}

fn support(bank: &Bank, mut lengths: Mat, mut dots: Mat, mut basis: Vec<Vec<f64>>, mut residual: Vec<f64>) -> Option<Vec<usize>> {
    for q in &basis {
        bank.reject(&mut lengths, q);
    }
    let mut selected = Vec::new();
    let energy = dot(&residual, &residual);
    for _ in 0..3 {
        let mut gain = 0.;
        let mut id = 0;
        for (j, (&a, &l)) in dots.as_slice().iter().zip(lengths.as_slice()).enumerate() {
            let score = alignment(a, l);
            if score > gain {
                gain = score;
                id = j;
            }
        }
        if gain < 0.12 * dot(&residual, &residual) {
            break;
        }
        let q = project(bank.column(id), &basis, &mut residual)?;
        selected.push(id);
        if dot(&residual, &residual) < 1e-20 * energy {
            return Some(selected);
        }
        bank.reject(&mut lengths, &q);
        basis.push(q);
        dots = bank.moments(&residual);
        if let Some(tail) = pair(bank, &mut basis, &residual, &dots) {
            selected.extend(tail);
            return Some(selected);
        }
    }
    None
}

fn polynomial(terms: &[(usize, Powers, f64)], names: &[Expr]) -> Expr {
    let (gate, mut common, _) = terms[0];
    for (_, powers, _) in terms {
        for (k, &p) in common.iter_mut().zip(powers) {
            *k = if *k > 0 { p.clamp(0, *k) } else { p.clamp(*k, 0) };
        }
    }
    let shared = terms.iter().all(|&(g, _, _)| g == gate);
    let mut sum = Expr::zero();
    for &(g, mut p, c) in terms {
        for (e, k) in p.iter_mut().zip(common) {
            *e -= k;
        }
        let a = number(c) * monomial(&p);
        sum = sum + if shared { a } else { a * names[g].clone() };
    }
    let factor = monomial(&common);
    if shared { factor * names[gate].clone() * sum } else { factor * sum }
}

fn invert(x: &Mat, z: &[f64], negative: bool) -> Option<Expr> {
    let (n, d) = x.shape();
    let mut names = vec![Expr::one()];
    names.extend((0..d).map(|j| magnitude(x, j).log()));
    for j in 0..d {
        for k in 0..=j {
            names.push(&names[1 + j] * &names[1 + k]);
        }
        let a = Expr::sym(j);
        let b = a.powi(2);
        names.extend([a.sin(), a.cos(), b.sin(), b.cos(), magnitude(x, j).sqrt()]);
    }
    let cols = Columns::new(x);
    let mut gates = Mat::zeros(names.len(), n);
    for (i, name) in names.iter().enumerate() {
        gates.row_mut(i).copy_from_slice(&cols.eval(name));
    }
    let powers = monomials(d);
    let poly =
        Mat::from_fn(n, powers.len(), |i, k| powers[k][..d].iter().enumerate().filter(|&(_, &e)| e != 0).map(|(j, &e)| x[(i, j)].powi(e.into())).product());
    let mut bank = Bank { gates, poly };
    let mut residual = z.to_vec();
    let mut basis = Vec::new();
    let mut fixed = Vec::new();
    for j in 0..=d {
        if let Some(q) = project(bank.gates.row(j).to_vec(), &basis, &mut residual) {
            basis.push(q);
            fixed.push(j);
        }
    }
    if norm(&residual) < 1e-9 * norm(z) {
        return None;
    }
    let dots = bank.moments(&residual);
    let selected = if let Some(ids) = pair(&bank, &mut basis, &residual, &dots) {
        ids
    } else {
        let g2 = Mat::from_fn(names.len(), n, |g, i| bank.gates[(g, i)].powi(2));
        let p2 = Mat::from_fn(n, powers.len(), |i, k| bank.poly[(i, k)].powi(2));
        let lengths = g2.matmul(&p2);
        let mut ranks: Vec<_> = (1 + d..names.len())
            .map(|g| {
                let score = dots.row(g).iter().zip(lengths.row(g)).map(|(&a, &l)| alignment(a, l)).fold(0., f64::max);
                (score, g)
            })
            .collect();
        ranks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let gates: Vec<_> = (0..=d).chain(ranks.iter().take(6).map(|&(_, g)| g)).collect();
        bank.gates = bank.gates.select_rows(&gates);
        names = gates.iter().map(|&g| names[g].clone()).collect();
        support(&bank, lengths.select_rows(&gates), dots.select_rows(&gates), basis, residual)?
    };

    let mut design = Mat::from_fn(n, fixed.len() + selected.len(), |i, k| {
        if k < fixed.len() {
            bank.gates[(fixed[k], i)]
        } else {
            let id = selected[k - fixed.len()];
            bank.gates[(id / powers.len(), i)] * bank.poly[(i, id % powers.len())]
        }
    });
    let scales: Vec<_> = (0..design.cols()).map(|j| design.col_iter(j).map(|v| v * v).sum::<f64>().sqrt()).collect();
    for (v, s) in design.as_mut_slice().iter_mut().zip(scales.iter().cycle()) {
        *v /= s;
    }
    let mut coeff = lstsq(&design, z, Some(1e-11)).ok()?.x;
    for (v, s) in coeff.iter_mut().zip(scales) {
        *v /= s;
        if !v.is_finite() {
            return None;
        }
    }
    let terms: Vec<_> = selected.iter().zip(&coeff[fixed.len()..]).map(|(&id, &c)| (id / powers.len(), powers[id % powers.len()], c)).collect();
    let exponent = polynomial(&terms, &names);
    let mut carrier = Expr::one();
    let mut flip = negative;
    for (&g, &c) in fixed.iter().zip(&coeff).skip(1) {
        let j = g - 1;
        let k = c.round();
        if (k - c).abs() < 2e-10 {
            if k != 0. {
                flip ^= x[(0, j)] < 0. && k % 2. != 0.;
                carrier = carrier * Expr::sym(j).powi(k as i64);
            }
        } else {
            carrier = carrier * magnitude(x, j).pow(&number(c));
        }
    }
    let scale = coeff[0].exp();
    let term = if (1e-6..1e6).contains(&scale) { number(scale) * carrier * exponent.exp() } else { carrier * (number(coeff[0]) + exponent).exp() };
    Some(if flip { -&term } else { term })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() > 8 {
        return None;
    }
    let b = bypass(x, y)?;
    let cols = Columns::new(x);
    let base = cols.eval(&b);
    let mut live = Vec::new();
    let mut z = Vec::new();
    for (i, (&t, &a)) in y.iter().zip(&base).enumerate() {
        let r = t - a;
        if r.abs() > 1e-4 * a.abs() && r.abs().is_normal() && !x.row(i).contains(&0.) {
            live.push(i);
            z.push(r.abs().ln());
        }
    }
    if live.len() < x.cols() + 12 {
        return None;
    }
    let first = live[0];
    let law = b + invert(&x.select_rows(&live), &z, y[first] < base[first])?;
    cols.eval(&law).iter().zip(y).all(|(&p, &t)| (p - t).abs() <= 2e-11 * t.abs()).then_some(law)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64) -> Mat {
        let mut x = Mat::from_vec(128, 6, Generator::new(seed).uniform_vec(-1., 1., 128 * 6));
        for i in 0..x.rows() {
            for j in 0..x.cols() {
                let u = x[(i, j)];
                x[(i, j)] = if j == 0 { (1.3 * u).exp() } else { u + u.signum() };
            }
        }
        x
    }

    #[test]
    fn recovers_on_new_rows_across_both_extremes() {
        let x = panel(92);
        let test = Columns::new(&panel(205));
        for law in [
            "sqrt(x0)-2*x1/x4*exp(12*x2*x3*(x1-x5)*cos(x4**2))",
            "x0*x1+exp(13*x2*x3+8*x4*x5*log(x0))",
            "-1.375+exp(28*x1*x2/x3-10*x4)",
            "x3+x0*exp(16*x1*x5+0.01*x2*x3-0.03*x4*log(x0))",
        ] {
            let truth = parse(law).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let model = propose(&x, &y).unwrap_or_else(|| panic!("missed {law}"));
            for (p, t) in test.eval(&model).iter().zip(test.eval(&truth)) {
                assert!((p - t).abs() < 1e-10 * t.abs().max(1.), "{law} reconstructed as {model}");
            }
        }
    }

    #[test]
    fn the_log_fit_cannot_hide_a_wrong_sign_or_a_corrupted_extinct_row() {
        let x = panel(34);
        let truth = parse("x0+exp(19*x1*x2)").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let mut wrong = y.clone();
        let i = (0..y.len()).find(|&i| y[i] > 1e10).unwrap();
        wrong[i] = 2. * x[(i, 0)] - y[i];
        assert!(propose(&x, &wrong).is_none());
        let mut wrong = y;
        let i = (0..wrong.len()).find(|&i| wrong[i] == x[(i, 0)]).unwrap();
        wrong[i] *= 1.000001;
        assert!(propose(&x, &wrong).is_none());
    }
}
