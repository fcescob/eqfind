use super::poles::fit;
use super::{Data, Expr, Mat, Term, axis, axpy, dot, exponent, horner, monomial, norm, powers, solve};

struct Section {
    a: Vec<Term>,
    b: Vec<Term>,
    q: Vec<Term>,
    trend: Vec<Term>,
    coef: Vec<f64>,
    error: f64,
    factors: Vec<std::ops::Range<usize>>,
}

impl Section {
    fn new(a: Vec<Term>, b: Vec<Term>, q: Vec<Term>, trend: Vec<Term>, seed: &[f64]) -> Self {
        let mut coef = vec![0.; b.len() + q.len() + trend.len() + a.len() - 2];
        let n = coef.len() - seed.len();
        coef[n..].copy_from_slice(seed);
        Self { a, b, q, trend, coef, error: f64::INFINITY, factors: Vec::new() }
    }

    fn amplitude(&self) -> &[f64] {
        &self.coef[self.coef.len() + 1 - self.a.len()..]
    }

    fn promotion(&self) -> Vec<f64> {
        let m = self.q.len();
        let mut v = vec![0.; self.b.len() + self.b.len() / m + m];
        let (load, q) = v.split_at_mut(self.b.len() + self.b.len() / m);
        for (src, dst) in self.coef[..self.b.len()].chunks_exact(m).zip(load.chunks_exact_mut(m + 1)) {
            dst[1..].copy_from_slice(src);
        }
        q[0] = 1.;
        q[1..].copy_from_slice(&self.coef[self.b.len()..self.b.len() + m - 1]);
        v
    }

    fn refine(&mut self, data: &Data<'_>, steps: usize, forward: bool, promotion: &[f64]) -> Option<()> {
        if self.coef.len() * 2 > data.y.len() {
            return None;
        }
        let mut residual = vec![0.; data.y.len()];
        let warm = forward && self.error.is_finite();
        let mut jac = Mat::zeros(0, 0);
        for step in 0..steps {
            let width = self.coef.len() - if step == 0 && !warm { self.a.len() - 1 } else { 0 };
            if jac.cols() != width {
                jac = Mat::zeros(data.y.len(), width);
            }
            let (b, rest) = self.coef.split_at(self.b.len());
            let (q, rest) = rest.split_at(self.q.len() - 1);
            let (trend, a) = rest.split_at(self.trend.len());
            for (i, &y) in data.y.iter().enumerate() {
                let x = data.x.row(i);
                let (db, rest) = jac.row_mut(i).split_at_mut(b.len());
                let (dq, rest) = rest.split_at_mut(q.len());
                let (dl, da) = rest.split_at_mut(trend.len());
                let fill = |out: &mut [f64], t: &[Term]| {
                    for (v, &s) in out.iter_mut().zip(t) {
                        *v = monomial(s, x);
                    }
                };
                fill(db, &self.b);
                fill(dq, &self.q[1..]);
                let amp = if self.factors.is_empty() {
                    let mut value = 0.;
                    for (i, (v, &t)) in a.iter().zip(&self.a[1..]).enumerate() {
                        let u = monomial(t, x);
                        value += v * u;
                        if !da.is_empty() {
                            da[i] = u;
                        }
                    }
                    monomial(self.a[0], x) + value
                } else {
                    let mut value = 1.;
                    for range in &self.factors {
                        let mut next = 1.;
                        for k in range.clone() {
                            let u = monomial(self.a[k + 1], x);
                            next += a[k] * u;
                            da[k] = value * u;
                        }
                        for v in &mut da[..range.start] {
                            *v *= next;
                        }
                        value *= next;
                    }
                    value
                };
                fill(dl, &self.trend);
                let load = dot(b, db);
                let den = monomial(self.q[0], x) + dot(q, dq);
                let value = y - dot(trend, dl);
                let w = if warm || forward && step >= steps / 2 { den.abs().recip() } else { (0.01 + y.abs()).recip() };
                residual[i] = (value * den - amp * load) * w;
                for (u, multiplier) in [(db, amp), (dq, -value), (dl, den)] {
                    for v in u {
                        *v *= w * multiplier;
                    }
                }
                for v in da {
                    *v *= w * load;
                }
                if !promotion.is_empty() {
                    let row = jac.row_mut(i);
                    row[promotion.len() - 1] = dot(promotion, &row[..promotion.len()]);
                }
            }
            self.error = norm(&residual) / (data.y.len() as f64).sqrt();
            let mut delta = solve(&mut jac, &residual)?;
            if !promotion.is_empty() {
                let gain = std::mem::take(&mut delta[promotion.len() - 1]);
                axpy(gain, promotion, &mut delta[..promotion.len()]);
            }
            axpy(1., &delta, &mut self.coef[..width]);
        }
        Some(())
    }

    fn expression(&self, d: usize) -> Expr {
        let vars = (0..d).map(Expr::sym).collect::<Vec<_>>();
        let poly = |terms: &[Term], co: &[f64], fixed: bool| {
            let values = fixed.then_some(1.).into_iter().chain(co.iter().copied());
            let mut t = terms.iter().copied().zip(values).collect::<Vec<_>>();
            t.sort_unstable_by_key(|&(t, _)| t);
            horner(&t, &vars)
        };
        let (b, rest) = self.coef.split_at(self.b.len());
        let (q, rest) = rest.split_at(self.q.len() - 1);
        let (trend, a) = rest.split_at(self.trend.len());
        let amplitude = if self.factors.is_empty() {
            poly(&self.a, a, true)
        } else {
            self.factors.iter().fold(Expr::one(), |s, k| s * (Expr::one() + poly(&self.a[1..][k.clone()], &a[k.clone()], false)))
        };
        poly(&self.trend, trend, false) + amplitude * poly(&self.b, b, false) / poly(&self.q, q, true)
    }
}

pub(super) fn powered(data: &Data<'_>, terms: &[Term], p: &[f64]) -> Option<Expr> {
    let d = data.x.cols();
    if d > 4 {
        return None;
    }
    let (&top, &lead) = terms.iter().zip(p).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
    let j = (0..d).find(|&j| exponent(top, j) >= 2)?;
    let k = exponent(top, j);
    let base = top - k as Term * axis(j);
    let a: Vec<_> = (0..=k).rev().map(|u| u as Term * axis(j)).collect();
    let seed: Vec<_> = a[1..].iter().map(|t| terms.iter().position(|&s| s == base + t).map_or(0., |i| p[i] / lead)).collect();
    let mut load = powers(d, 4);
    load.retain(|&t| exponent(t, j) == 0);
    let mut coarse = Section::new(a.clone(), load, vec![0], vec![0], &seed);
    coarse.refine(data, 6, false, &[])?;
    if coarse.error > 0.005 {
        return None;
    }
    let lift = |u: usize, order: Term, guess: &[f64], promotion: &[f64]| {
        let q = (0..=order).map(|k| k * axis(u)).collect::<Vec<_>>();
        let b = coarse.b.iter().filter(|&&t| exponent(t, u) == 0).flat_map(|&t| q.iter().map(move |s| s + t)).collect();
        let mut model = Section::new(a.clone(), b, q, vec![0], guess);
        model.refine(data, 6, false, promotion)?;
        Some(model)
    };
    let (u, mut best) =
        (0..d).filter(|&u| u != j).filter_map(|u| Some((u, lift(u, 2, coarse.amplitude(), &[])?))).min_by(|a, b| a.1.error.total_cmp(&b.1.error))?;
    let mut previous = coarse.error;
    for order in 2..=4 {
        if best.error < 1e-12
            && let Some(expr) = data.checked(best.expression(d))
        {
            return Some(expr);
        }
        if order == 4 || (best.error > 1e-4 && 3. * best.error > previous) {
            break;
        }
        previous = best.error;
        best = lift(u, order + 1, best.amplitude(), &best.promotion())?;
    }
    None
}

pub(super) fn oblique(data: &Data<'_>) -> Option<Expr> {
    let d = data.x.cols();
    let mut p = powers(d, 2);
    let h = data.anchor()?;
    let coarse = fit(data.x, &data.y, h, &p, &powers(d, 1))?;
    if coarse.error > 0.1 {
        return None;
    }
    let mut axes = (0..d).collect::<Vec<_>>();
    axes.sort_unstable_by(|&j, &k| coarse.q[k + 1].abs().total_cmp(&coarse.q[j + 1].abs()));
    let (j, k) = (axes[0], axes[1]);
    for &u in &axes[2..] {
        p.extend([2 * axis(u) + axis(j), 2 * axis(u) + axis(k)]);
    }
    let f = fit(data.x, &data.y, h, &p, &[0, axis(k), axis(j)])?;
    if f.error > 0.01 {
        return None;
    }
    let at = |s| p.iter().position(|&t| s == t).map_or(0., |i| f.p[i]);
    let lead = at(axis(j));
    let active =
        axes[2..].iter().copied().filter(|&u| at(axis(j) + axis(u)).abs().max(at(axis(j) + 2 * axis(u)).abs()) > 0.01 * lead.abs()).collect::<Vec<_>>();
    if active.is_empty() || active.len() > 3 {
        return None;
    }
    let mut a = powers(d, 4);
    a.retain(|&t| (0..d).all(|u| exponent(t, u) == 0 || active.contains(&u)));
    let seed = a[1..].iter().map(|t| at(axis(j) + t) / lead).collect::<Vec<_>>();
    let mut b = powers(d, 2);
    b.retain(|&t| active.iter().all(|&u| exponent(t, u) == 0));
    let mut model = Section::new(a, b, vec![axis(j), 0, axis(k)], powers(d, 1), &seed);
    model.refine(data, 10, true, &[])?;
    if model.error >= 0.001 {
        return None;
    }
    if model.error <= 1e-8 {
        return Some(Expr::float(data.scale) * model.expression(d));
    }
    let order = model.a.len();
    let original = model.coef.clone();
    let initial = model.error;
    let mut best = None;
    let mut threshold = 0.5 * initial;
    for &u in &active {
        model.a.truncate(order);
        model.a.extend([5 * axis(u), 6 * axis(u)]);
        model.a.extend(active.iter().filter(|&&k| k != u).map(|&k| 4 * axis(u) + axis(k)));
        model.coef.clone_from(&original);
        model.coef.resize(original.len() + model.a.len() - order, 0.);
        model.error = initial;
        if model.refine(data, 5, true, &[]).is_some() && model.error < threshold {
            threshold = model.error;
            best = Some((model.a.clone(), model.coef.clone()));
        }
    }
    if let Some((a, c)) = best {
        model.a = a;
        model.coef = c;
        model.error = threshold;
    } else {
        model.a.truncate(order);
        model.coef = original;
        model.error = initial;
    }
    if active.len() >= 2 {
        let weight = |j| model.a[1..].iter().zip(model.amplitude()).filter(|(t, _)| exponent(**t, j) >= 2).map(|(_, v)| v.abs()).fold(0., f64::max);
        let &bent = active.iter().max_by(|&&i, &&j| weight(i).total_cmp(&weight(j)))?;
        let mut a = vec![0];
        let mut c = model.coef[..model.coef.len() - model.amplitude().len()].to_vec();
        for &u in &active {
            let start = a.len() - 1;
            for degree in 1..=if u == bent { 6 } else { 2 } {
                let term = degree * axis(u);
                a.push(term);
                c.push(model.a[1..].iter().position(|&t| t == term).map_or(0., |i| model.amplitude()[i]));
            }
            model.factors.push(start..a.len() - 1);
        }
        std::mem::swap(&mut model.a, &mut a);
        std::mem::swap(&mut model.coef, &mut c);
        let n = data.y.len() as f64;
        let limit = model.error * n.powf((c.len() as f64 - model.coef.len() as f64) / (2. * n));
        if model.refine(data, 7, true, &[]).is_none() || !model.error.is_finite() || model.error >= limit {
            model.factors.clear();
            model.a = a;
            model.coef = c;
        }
    }
    Some(Expr::float(data.scale) * model.expression(d))
}
