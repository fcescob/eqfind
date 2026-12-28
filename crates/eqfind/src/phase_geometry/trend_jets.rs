use super::trial::Normal;
use super::{Columns, Expr, Mat, dot, fvu, max_abs, median, norm, solve};

type Term = u64;
fn axis(j: usize) -> Term {
    1 << (4 * j)
}

fn factors(mut t: Term) -> impl Iterator<Item = (usize, i32)> {
    std::iter::from_fn(move || {
        if t == 0 {
            return None;
        }
        let j = t.trailing_zeros() as usize / 4;
        let k = (t / axis(j)) & 15;
        t -= k * axis(j);
        Some((j, k as i32))
    })
}

fn value(t: Term, x: &[f64]) -> f64 {
    factors(t).map(|(j, k)| x[j].powi(k)).product()
}

fn poly(terms: &[Term], b: &[f64]) -> Expr {
    terms
        .iter()
        .zip(b)
        .filter(|(_, c)| **c != 0.)
        .map(|(&t, &c)| factors(t).fold(Expr::float(c), |e, (j, k)| e * Expr::sym(j).powi(i64::from(k))))
        .reduce(|a, b| a + b)
        .unwrap_or_else(|| Expr::float(0.))
}

fn product(left: &[Term], right: &[Term]) -> Vec<Term> {
    let mut v = Vec::new();
    for &a in left {
        for &b in right {
            if !v.contains(&(a + b)) {
                v.push(a + b);
            }
        }
    }
    v
}

fn design(x: &Mat, terms: &[Term]) -> Mat {
    let mut a = Mat::zeros(x.rows(), terms.len());
    for (i, row) in x.row_iter().enumerate() {
        for (z, &t) in a.row_mut(i).iter_mut().zip(terms) {
            *z = value(t, row);
        }
    }
    a
}

fn residual(a: &Mat, b: &[f64], y: &[f64]) -> Vec<f64> {
    a.row_iter().zip(y).map(|(u, &v)| v - dot(u, b)).collect()
}

fn estimate(a: &Mat, y: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let Ok(normal) = Normal::new(a) else { return regression(a, y) };
    let b = normal.fit(a, y);
    let r = residual(a, &b, y);
    Some((b, r))
}

fn regression(a: &Mat, y: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let b = solve(&mut a.clone(), y)?;
    let r = residual(a, &b, y);
    Some((b, r))
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    affine: Vec<Term>,
    quad: Vec<Term>,
    spread: f64,
}

fn separated(d: usize, terms: &[Term], c: &[f64]) -> Option<Expr> {
    let pivot = (0..terms.len()).max_by(|&a, &b| c[a].abs().total_cmp(&c[b].abs()))?;
    let mut e = Expr::float(c[pivot]);
    for j in 0..d {
        let t = axis(j);
        let degree = terms.iter().map(|m| (m / t) & 15).max()?;
        if degree == 0 {
            continue;
        }
        let mut f = Vec::new();
        let mut b = Vec::new();
        for i in 0..=degree {
            let m = (terms[pivot] & !(15 * t)) + i * t;
            f.push(i * t);
            b.push(c[terms.iter().position(|&a| a == m)?] / c[pivot]);
        }
        e = e * poly(&f, &b);
    }
    Some(e)
}

type Fold<'a> = (&'a [f64], &'a [Term], &'a [Term]);

impl Data<'_> {
    fn accept(&self, law: Expr) -> Option<Expr> {
        let p = Columns::new(self.x).eval(&law);
        if fvu(&p, self.y)? > 1e-22 {
            return None;
        }
        let floor = 1e-12 * median(&self.y.iter().map(|y| y.abs()).collect::<Vec<_>>()).min(1.);
        p.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + floor).then_some(law)
    }

    fn quotient(&self, t: &[Term], d: &[Term], u: &[Term], fold: Option<Fold<'_>>) -> Option<Expr> {
        let (signs, a, b) = fold.unwrap_or((&[], &[], &[]));
        let lift = |trend: &[Term], load: &[Term]| {
            let mut v = product(trend, d);
            for &k in load {
                if !v.contains(&k) {
                    v.push(k);
                }
            }
            v
        };
        let p = lift(t, u);
        let s = lift(a, b);
        let k = p.len() + s.len();
        if k + d.len() > self.y.len() / 3 {
            return None;
        }
        let (_, r) = regression(&design(self.x, t), self.y)?;
        let mut v = Mat::zeros(r.len(), k + d.len() - 1);
        for (i, row) in self.x.row_iter().enumerate() {
            let w = v.row_mut(i);
            for (z, &m) in w.iter_mut().zip(&p) {
                *z = value(m, row);
            }
            for (z, &m) in w[p.len()..].iter_mut().zip(&s) {
                *z = signs[i] * value(m, row);
            }
            for (z, &m) in w[k..].iter_mut().zip(&d[1..]) {
                *z = -r[i] * value(m, row);
            }
        }
        let (coef, err) = regression(&v, &r)?;
        if norm(&err) > 1e-8 * self.spread {
            return None;
        }
        let mut q = vec![1.];
        q.extend_from_slice(&coef[k..]);
        let regular = t.len() + u.len();
        let mut w = Mat::zeros(r.len(), regular + a.len() + b.len());
        for (i, row) in self.x.row_iter().enumerate() {
            let den: f64 = d.iter().zip(&q).map(|(&m, c)| c * value(m, row)).sum();
            let mut out = w.row_mut(i).iter_mut();
            let sign = signs.get(i).copied().unwrap_or(1.);
            for (terms, gain) in [(t, 1.), (u, 1. / den), (a, sign), (b, sign / den)] {
                for &m in terms {
                    *out.next()? = gain * value(m, row);
                }
            }
        }
        let (mut c, err) = regression(&w, self.y)?;
        for (v, dc) in c.iter_mut().zip(solve(&mut w.clone(), &err)?) {
            *v += dc;
        }
        if norm(&residual(&w, &c, self.y)) > 1e-11 * self.spread {
            return None;
        }
        let size = self.spread * 2e-15;
        for (v, sc) in c.iter_mut().zip(w.col_norms()) {
            if v.abs() * sc < size {
                *v = 0.;
            }
        }
        let denominator = poly(d, &q);
        let mut e = poly(t, &c);
        if !u.is_empty() {
            e = e + poly(u, &c[t.len()..]) / denominator.clone();
        }
        if fold.is_some() {
            let mut orientation = 0.;
            for row in w.row_iter() {
                let sign = dot(&row[regular..], &c[regular..]);
                if sign * orientation < 0. {
                    return None;
                }
                if sign.abs() > orientation.abs() {
                    orientation = sign;
                }
            }
            let mut arg = if a.len() > 8 { separated(self.x.cols(), a, &c[regular..])? } else { poly(a, &c[regular..]) };
            if !b.is_empty() {
                arg = arg + poly(b, &c[regular + a.len()..]) / denominator;
            }
            e = e + Expr::float(orientation.signum()) * arg.abs();
        }
        self.accept(e)
    }

    fn folded(&self, j: usize, l: usize) -> Option<Expr> {
        let t = axis(j);
        let base: Vec<_> = (0..self.x.cols()).filter(|&i| i != j && i != l).map(axis).collect();
        let mut load = vec![0];
        if l != j {
            load.push(axis(l));
        }
        let u = product(&[0, t, 2 * t, 3 * t], &load);
        let b = product(&[0, t, 2 * t], &load);
        self.quotient(&base, &[0, t], &u, Some((&self.signs(j), &[], &b)))
    }

    fn signs(&self, j: usize) -> Vec<f64> {
        self.x.col_iter(j).map(f64::signum).collect()
    }

    fn signed_design(&self, t: &[Term], load: &[Term], signs: &[f64]) -> Mat {
        let mut w = Mat::zeros(self.y.len(), t.len() + load.len());
        for (i, row) in self.x.row_iter().enumerate() {
            let (a, b) = w.row_mut(i).split_at_mut(t.len());
            for (z, &m) in a.iter_mut().zip(t) {
                *z = value(m, row);
            }
            for (z, &m) in b.iter_mut().zip(load) {
                *z = signs[i] * value(m, row);
            }
        }
        w
    }

    fn multi_fold(&self) -> Option<Expr> {
        let n = self.y.len();
        let side = median(self.y).signum();
        if self.y.iter().filter(|y| **y * side < 0.).count() > n / 6 || max_abs(self.y) > 4. * self.spread {
            return None;
        }
        let mut best = 0.22 * self.spread / (n as f64).sqrt();
        let mut seed = None;
        for j in 0..self.x.cols() {
            let t = axis(j);
            let axes: Vec<_> = self.affine.iter().copied().filter(|&m| m != t).collect();
            let signs = self.signs(j);
            let load = product(&axes, &[0, t, 2 * t]);
            let v = self.signed_design(&self.affine, &load, &signs);
            let Some((_, mut r)) = estimate(&v, self.y) else { continue };
            for a in &mut r {
                *a = a.abs();
            }
            let score = median(&r);
            if score < best {
                best = score;
                seed = Some((t, axes, signs));
            }
        }
        let (t, mut axes, mut signs) = seed?;
        let mut core = vec![0, t, 2 * t];
        let off = self.affine.len();
        for it in 0..7 {
            let load = product(&axes, &core);
            let v = self.signed_design(&self.affine, &load, &signs);
            let (_, r) = estimate(&v, self.y)?;
            let (b, r) = self.trimmed(&v, r)?;
            let mut changed = false;
            for (s, row) in signs.iter_mut().zip(v.row_iter()) {
                if side * dot(&row[off..], &b[off..]) < 0. {
                    *s = -*s;
                    changed = true;
                }
            }
            if it == 0 || it > 1 && changed {
                continue;
            }
            let mut scores: Vec<_> = axes.iter().copied().zip(b[off..].chunks_exact(core.len())).skip(1).map(|(m, c)| (m, max_abs(c))).collect();
            scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            if it == 1 {
                let edge = scores.first()?.0;
                core = product(&core, &[0, edge]);
                axes.retain(|&t| t != edge);
                continue;
            }
            let noise = median(&r.iter().map(|t| t.abs()).collect::<Vec<_>>());
            scores.retain(|(_, c)| *c > 5. * noise);
            let weak = scores.pop()?.0;
            let powers = [0, weak, 2 * weak, 3 * weak];
            for (m, _) in scores {
                core = product(&core, &[0, m]);
                axes.retain(|&k| k != m);
            }
            axes.retain(|&m| m != weak);
            let regular = product(&axes, &powers);
            let folded = product(&core, &powers);
            if regular.len() + folded.len() > n / 6 {
                return None;
            }
            let v = self.signed_design(&regular, &folded, &signs);
            let (_, r) = estimate(&v, self.y)?;
            let (_, r) = self.trimmed(&v, r)?;
            let mut order: Vec<_> = (0..n).collect();
            order.select_nth_unstable_by(6, |&i, &j| r[j].abs().total_cmp(&r[i].abs()));
            let score = |m: Term| {
                let j = m.trailing_zeros() as usize / 4;
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for &i in &order[..6] {
                    lo = lo.min(self.x[(i, j)]);
                    hi = hi.max(self.x[(i, j)]);
                }
                (hi - lo) / self.rms(j)
            };
            let pole = *axes[1..].iter().min_by(|&&i, &&j| score(i).total_cmp(&score(j)))?;
            if score(pole) > 0.3 {
                return None;
            }
            return self.quotient(&regular, &[0, pole], &[0], Some((&signs, &folded, &[])));
        }
        None
    }

    fn trimmed(&self, v: &Mat, mut r: Vec<f64>) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut scores = Vec::new();
        let mut rows: Vec<_> = (0..r.len()).collect();
        let n = 4 * r.len() / 5;
        let mut a = Mat::zeros(n, v.cols());
        let mut y = vec![0.; n];
        for _ in 0..4 {
            rows.select_nth_unstable_by(n, |&i, &j| r[i].abs().total_cmp(&r[j].abs()));
            for (k, &i) in rows[..n].iter().enumerate() {
                a.row_mut(k).copy_from_slice(v.row(i));
                y[k] = self.y[i];
            }
            scores = match Normal::new(&a) {
                Ok(normal) => normal.fit(&a, &y),
                Err(_) => solve(&mut a, &y)?,
            };
            r = residual(v, &scores, self.y);
        }
        Some((scores, r))
    }

    fn support(&self, v: &Mat, r: Vec<f64>) -> Option<(Vec<Term>, Vec<usize>)> {
        let (mut scores, r) = self.trimmed(v, r)?;
        let cutoff = 2. * median(&r.iter().map(|z| z.abs()).collect::<Vec<_>>()) * (r.len() as f64).sqrt();
        for (c, sc) in scores.iter_mut().zip(v.col_norms()) {
            *c = c.abs() * sc;
        }
        let mut terms = self.affine.clone();
        let mut mixed: Vec<_> = (terms.len()..scores.len()).filter(|&k| scores[k] > cutoff).collect();
        mixed.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        terms.extend(mixed.iter().take(3).map(|&k| self.quad[k]));
        let active = (0..self.x.cols()).filter(|&j| scores[j + 1] > cutoff).collect();
        Some((terms, active))
    }

    fn divisor(&self, t: &[Term], r: &[f64]) -> Option<(usize, f64)> {
        let mut best = 0.14;
        let mut out = None;
        let size = norm(r);
        for j in 0..self.x.cols() {
            let mut basis = product(t, &[0, axis(j)]);
            for &m in &self.quad {
                if !basis.contains(&m) {
                    basis.push(m);
                }
            }
            let folds: Vec<_> = (0..self.x.cols()).filter(|&k| k != j && t.contains(&(2 * axis(k)))).collect();
            let mut v = Mat::zeros(r.len(), basis.len() + 2 * folds.len() + 1);
            let mut tr = Vec::with_capacity(r.len());
            for (i, row) in self.x.row_iter().enumerate() {
                let out = v.row_mut(i);
                out[0] = r[i];
                for (u, &m) in out[1..].iter_mut().zip(&basis) {
                    *u = value(m, row);
                }
                for (pair, &k) in out[basis.len() + 1..].as_chunks_mut::<2>().0.iter_mut().zip(&folds) {
                    pair.copy_from_slice(&[row[k].abs(), row[k].abs() * row[j]]);
                }
                tr.push(row[j] * r[i]);
            }
            let Some((b, e)) = regression(&v, &tr) else { continue };
            let ratio = norm(&e) / (size * self.rms(j));
            if ratio < best {
                best = ratio;
                out = Some((j, b[0]));
            }
        }
        out
    }

    fn rms(&self, j: usize) -> f64 {
        (self.x.col_iter(j).map(|z| z * z).sum::<f64>() / self.y.len() as f64).sqrt()
    }

    fn singular(&self, v: &Mat, r: Vec<f64>) -> Option<Expr> {
        let (t, active) = self.support(v, r)?;
        let (_, r) = regression(&design(self.x, &t), self.y)?;
        let (j, h) = self.divisor(&t, &r)?;
        let z = axis(j);
        let mut trend = product(&t, &[0, z]);
        let mut w = design(self.x, &trend);
        let mut yr: Vec<_> = self.x.col_iter(j).zip(&r).map(|(a, b)| (a - h) * b).collect();
        let (_, e) = regression(&w, &yr)?;
        let mut best = 0.85 * norm(&e);
        let mut fold = None;
        for k in 0..self.x.cols() {
            if k == j {
                continue;
            }
            let a: Vec<_> = self.x.row_iter().map(|row| row[k].abs() * (row[j] - h)).collect();
            let (_, f) = regression(&w, &a)?;
            let gain = dot(&e, &f) / dot(&f, &f);
            let err = e.iter().zip(f).map(|(x, y)| (x - gain * y).powi(2)).sum::<f64>().sqrt();
            if err < best {
                best = err;
                fold = Some(k);
            }
        }
        if let Some(k) = fold {
            let signs = self.signs(k);
            for i in 0..self.x.cols() {
                if i != j
                    && i != k
                    && let Some(law) = self.quotient(&t, &[0, z, 2 * z, axis(i), z + axis(i)], &[0], Some((&signs, &[0, axis(k)], &[])))
                {
                    return Some(law);
                }
            }
        }
        let weak: Vec<_> = (0..self.x.cols()).filter(|k| !active.contains(k)).collect();
        if weak.contains(&j) && (2..=4).contains(&weak.len()) && (2..=4).contains(&active.len()) {
            for &edge in &t[self.affine.len()..] {
                for (i, _) in factors(edge).filter(|(i, _)| active.contains(i)) {
                    let mut a = vec![0];
                    a.extend(active.iter().filter(|&&k| k != i).copied().map(axis));
                    let u = product(&[0, axis(i), 2 * axis(i)], &a);
                    trend.clone_from(&u);
                    trend.extend(weak.iter().copied().map(axis));
                    for &k in weak.iter().filter(|&&k| k != j) {
                        let mut l = vec![0];
                        l.extend(weak.iter().filter(|&&m| m != k).copied().map(axis));
                        let d = product(&[0, axis(k), 2 * axis(k)], &l);
                        if let Some(e) = self.quotient(&trend, &d, &u, None) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        w = Mat::zeros(r.len(), self.quad.len() + 2);
        let mut h = h;
        let mut last = None;
        for _ in 0..4 {
            for (i, row) in self.x.row_iter().enumerate() {
                let a = 1. / (row[j] - h);
                let out = w.row_mut(i);
                out[..v.cols()].copy_from_slice(v.row(i));
                out[v.cols()] = a;
                out[v.cols() + 1] = a * a;
            }
            let (b, e) = regression(&w, self.y)?;
            let dh = b[v.cols() + 1] / b[v.cols()];
            h += dh;
            last = Some(e);
            if dh.abs() < 1e-8 * self.rms(j) {
                break;
            }
        }
        let e = last?;
        let energy = norm(&e);
        let fraction = energy / norm(&r);
        if fraction > 0.08 {
            return None;
        }
        if fraction < 0.003
            && let Some(law) = self.motion(&t[self.affine.len()..], j, h)
        {
            return Some(law);
        }
        let mut direction = None;
        let mut best = 0.65 * energy;
        for k in 0..self.x.cols() {
            if k == j {
                continue;
            }
            for (a, x) in yr.iter_mut().zip(self.x.col_iter(k)) {
                *a = x * x * x;
            }
            let (_, f) = regression(&w, &yr)?;
            let c = dot(&e, &f) / dot(&f, &f);
            let err = e.iter().zip(f).map(|(a, b)| (a - c * b).powi(2)).sum::<f64>().sqrt();
            if err < best {
                best = err;
                direction = Some(k);
            }
        }
        self.wave(direction?, Some((j, h)))
    }

    fn motion(&self, edges: &[Term], j: usize, h: f64) -> Option<Expr> {
        let z = axis(j);
        let mut edges = edges.iter().copied().filter(|m| m & (15 * z) == 0);
        let a = edges.next()?;
        let b = edges.next()?;
        let mut core = vec![0];
        let mut outside = vec![0];
        let mut motion = vec![0];
        for i in 0..self.x.cols() {
            if i == j {
                continue;
            }
            let t = axis(i);
            let degree = ((a / t) & 15).max((b / t) & 15);
            if degree == 0 {
                outside.push(t);
            } else {
                core = product(&core, &[0, t, 2 * t][..=degree as usize]);
            }
            motion.extend([t, 2 * t]);
        }
        let u = product(&core, &outside);
        let mut t = u.clone();
        for m in product(&outside, &outside) {
            if !t.contains(&m) {
                t.push(m);
            }
        }
        let p = t.len() + u.len();
        let n = self.y.len();
        if 2 * (p + motion.len()) > n {
            return None;
        }
        let mut shift = vec![0.; motion.len()];
        shift[0] = -h;
        let mut w = Mat::zeros(n, p);
        let mut jac = Mat::zeros(n, p + motion.len());
        let mut inv = vec![0.; n];
        for (i, row) in self.x.row_iter().enumerate() {
            for (v, &m) in w.row_mut(i).iter_mut().zip(&t) {
                *v = value(m, row);
            }
        }
        for _ in 0..5 {
            for (i, row) in self.x.row_iter().enumerate() {
                inv[i] = 1. / (row[j] + motion.iter().zip(&shift).map(|(&m, c)| c * value(m, row)).sum::<f64>());
                let out = w.row_mut(i);
                for k in 0..u.len() {
                    out[t.len() + k] = inv[i] * out[k];
                }
            }
            let (c, e) = regression(&w, self.y)?;
            if norm(&e) < 1e-10 * self.spread {
                let floor = 2e-13 * self.spread / (n as f64).sqrt();
                let prune = |v: &[Term], b: &[f64]| v.iter().zip(b).filter_map(|(&k, b)| (k == 0 || b.abs() > floor).then_some(k)).collect::<Vec<_>>();
                let mut d = vec![0, z];
                let shift_floor = 1e-8 * self.rms(j);
                d.extend(motion[1..].iter().zip(&shift[1..]).filter_map(|(&m, c)| (c.abs() > shift_floor).then_some(m)));
                return self.quotient(&prune(&t, &c), &d, &prune(&u, &c[t.len()..]), None);
            }
            for (i, row) in self.x.row_iter().enumerate() {
                let a = jac.row_mut(i);
                a[..p].copy_from_slice(w.row(i));
                let slope = -inv[i] * dot(&a[t.len()..p], &c[t.len()..]);
                for (v, &m) in a[p..].iter_mut().zip(&motion) {
                    *v = slope * value(m, row);
                }
            }
            let step = solve(&mut jac, &e)?;
            for (v, dc) in shift.iter_mut().zip(&step[p..]) {
                *v += dc;
            }
        }
        None
    }

    fn square(&self, j: usize, l: usize) -> Option<Expr> {
        if j == l {
            return None;
        }
        let t = axis(j);
        let v = axis(l);
        let affine: Vec<_> = self.affine.iter().copied().filter(|&m| m != t).collect();
        let base = design(self.x, &affine);
        let (_, r) = regression(&base, self.y)?;
        let mut terms = product(&affine, &[0, t]);
        for i in 2..=8 {
            terms.extend([i * t, i * t + v]);
        }
        let mut lift = Mat::zeros(r.len(), terms.len() + 1);
        let mut rhs = Vec::with_capacity(r.len());
        for (i, row) in self.x.row_iter().enumerate() {
            for (x, &m) in lift.row_mut(i).iter_mut().zip(&terms) {
                *x = value(m, row);
            }
            lift[(i, terms.len())] = r[i];
            rhs.push(r[i] * row[j]);
        }
        let h = solve(&mut lift, &rhs)?[terms.len()];
        let n = affine.len();
        let mut jet = Mat::zeros(r.len(), n + 16);
        for (i, row) in self.x.row_iter().enumerate() {
            let a = jet.row_mut(i);
            a[..n].copy_from_slice(base.row(i));
            let mut u = row[j];
            for pair in a[n..n + 14].as_chunks_mut::<2>().0 {
                pair.copy_from_slice(&[u, u * row[l]]);
                u *= row[j];
            }
            a[n + 14] = 1. / (row[j] - h);
            a[n + 15] = a[n + 14] * row[l];
        }
        let (b, e) = regression(&jet, self.y)?;
        let sign = b[n + 2].signum();
        let rate = (-3. * b[n + 6] / b[n + 2]).sqrt();
        if norm(&e) > 1e-4 * self.spread || !(0.003..1.).contains(&(rate * self.rms(j))) {
            return None;
        }
        let slope = b[n + 2].abs().sqrt();
        let offset = sign * b[n] / (2. * slope);
        let amplitude = slope / rate;
        let delta = sign * b[n + 14] / (2. * (offset + amplitude * (rate * h).sin()).powi(2));
        let mut p = [rate, h, delta, offset, amplitude, 0., b[n + 3] / b[n + 2]];
        let mut jac = Mat::zeros(r.len(), n + 7);
        let mut y = self.y.to_vec();
        for _ in 0..10 {
            let [k, h, d, a, b, c, g] = p;
            for (i, row) in self.x.row_iter().enumerate() {
                let (s, q) = (k * row[j]).sin_cos();
                let z = 1. / (row[j] - h);
                let load = sign * (1. + g * row[l]);
                let regular = a + b * s + c * q;
                let scale = 1. + d * z;
                let f = regular * scale;
                y[i] = self.y[i] - load * f * f;
                let w = 2. * load * f;
                let out = jac.row_mut(i);
                out[..n].copy_from_slice(base.row(i));
                out[n..].copy_from_slice(&[
                    w * scale * row[j] * (b * q - c * s),
                    w * regular * d * z * z,
                    w * regular * z,
                    w * scale,
                    w * scale * s,
                    w * scale * q,
                    sign * row[l] * f * f,
                ]);
            }
            let step = solve(&mut jac, &y)?;
            if norm(&residual(&base, &step[..n], &y)) < 1e-11 * self.spread {
                let num = Expr::float;
                let phase = num(k) * Expr::sym(j);
                let f = (num(a) + num(b) * phase.clone().sin() + num(c) * phase.cos()) * (Expr::one() + num(d) / (Expr::sym(j) - num(h)));
                return self.accept(poly(&affine, &step) + num(sign) * (Expr::one() + num(g) * Expr::sym(l)) * f.powi(2));
            }
            for (u, v) in p.iter_mut().zip(&step[n..]) {
                *u += v;
            }
        }
        None
    }
}

mod power;

struct Wave {
    clock: usize,
    rate: f64,
    background: Vec<Term>,
    amplitude: Vec<Term>,
    pole: Option<(usize, f64)>,
    residue: Vec<Term>,
    order: usize,
}

impl Wave {
    fn design(&self, x: &Mat) -> Mat {
        let mut a = Mat::zeros(x.rows(), self.background.len() + 2 * self.amplitude.len() + self.order * self.residue.len());
        for (i, row) in x.row_iter().enumerate() {
            let (s, c) = (self.rate * row[self.clock]).sin_cos();
            let mut out = a.row_mut(i).iter_mut();
            for (terms, gain) in [(&self.background, 1.), (&self.amplitude, s), (&self.amplitude, c)] {
                for &t in terms {
                    *out.next().unwrap() = gain * value(t, row);
                }
            }
            if let Some((j, h)) = self.pole {
                let z = 1. / (row[j] - h);
                for k in 1..=self.order {
                    for &t in &self.residue {
                        *out.next().unwrap() = z.powi(k as i32) * value(t, row);
                    }
                }
            }
        }
        a
    }

    fn emit(&self, b: &[f64]) -> Expr {
        let mut e = poly(&self.background, b);
        let k = self.background.len();
        let l = self.amplitude.len();
        let phase = Expr::float(self.rate) * Expr::sym(self.clock);
        e = e + poly(&self.amplitude, &b[k..]) * phase.clone().sin() + poly(&self.amplitude, &b[k + l..]) * phase.cos();
        if let Some((j, h)) = self.pole {
            let z = Expr::sym(j) - Expr::float(h);
            for (k, c) in b[k + 2 * l..].chunks_exact(self.residue.len()).enumerate() {
                e = e + poly(&self.residue, c) / z.powi(k as i64 + 1);
            }
        }
        e
    }

    fn profile(&mut self, data: &Data<'_>) -> Option<(Vec<f64>, Vec<f64>, Option<Expr>)> {
        let n = data.y.len();
        let k = self.background.len();
        let l = self.amplitude.len();
        let p = k + 2 * l + self.order * self.residue.len();
        let mut jac = Mat::zeros(n, p + 1 + usize::from(self.pole.is_some()));
        for step in 0..18 {
            let a = self.design(data.x);
            let (b, r) = regression(&a, data.y)?;
            let err = norm(&r) / data.spread;
            if self.order == 2
                && (err < 1e-12 || (step == 2 && err < 1e-6))
                && let Some(law) = self.power(data, &b)
            {
                return Some((b, r, Some(law)));
            }
            if err < 1e-12 {
                let floor = (8. * norm(&r)).max(3e-14 * data.spread);
                let keep: Vec<_> = a.col_norms().iter().zip(&b).enumerate().filter_map(|(i, (s, v))| (s * v.abs() > floor).then_some(i)).collect();
                if keep.len() < b.len() && !keep.is_empty() {
                    let mut small = Mat::zeros(n, keep.len());
                    for (i, row) in a.row_iter().enumerate() {
                        for (v, &j) in small.row_mut(i).iter_mut().zip(&keep) {
                            *v = row[j];
                        }
                    }
                    if let Some(c) = solve(&mut small, data.y) {
                        let mut sparse = vec![0.; b.len()];
                        for (&j, v) in keep.iter().zip(c) {
                            sparse[j] = v;
                        }
                        if let Some(e) = data.accept(self.emit(&sparse)) {
                            return Some((b, r, Some(e)));
                        }
                    }
                }
                if let Some(e) = data.accept(self.emit(&b)) {
                    return Some((b, r, Some(e)));
                }
            }
            for (i, row) in data.x.row_iter().enumerate() {
                let u = row[self.clock];
                let (s, c) = (self.rate * u).sin_cos();
                let out = jac.row_mut(i);
                out[..p].copy_from_slice(a.row(i));
                out[p] = u * self.amplitude.iter().enumerate().map(|(m, &t)| value(t, row) * (c * b[k + m] - s * b[k + l + m])).sum::<f64>();
                if let Some((j, h)) = self.pole {
                    let start = p - self.residue.len();
                    out[p + 1] = self.order as f64 * dot(&a.row(i)[start..], &b[start..]) / (row[j] - h);
                }
            }
            let delta = solve(&mut jac, &r)?;
            if step == 17 || delta[p].abs() < 1e-10 * self.rate && (self.pole.is_none() || delta[p + 1].abs() < 1e-10) {
                return Some((b, r, None));
            }
            self.rate = (self.rate + delta[p]).abs().max(0.08 * self.rate);
            if let Some((_, h)) = &mut self.pole {
                *h += delta[p + 1];
            }
        }
        None
    }
}

impl Data<'_> {
    fn wave(&self, j: usize, pole: Option<(usize, f64)>) -> Option<Expr> {
        let mut a: Vec<_> = self.affine.iter().copied().filter(|&t| t != axis(j)).collect();
        let mut background = product(&a, &a);
        background.extend(a[1..].iter().map(|m| 3 * m));
        let mut residue = Vec::new();
        if let Some((z, _)) = pole {
            residue.extend(a.iter().copied().filter(|&t| t != axis(z)));
            a.truncate(1);
        } else {
            a.extend((0..self.x.cols()).filter(|&z| z != j).map(|z| 2 * axis(z)));
        }
        let mut wave = Wave { clock: j, rate: 0.65 / self.rms(j), background, amplitude: a, pole, residue, order: 1 };
        let (b, r, law) = wave.profile(self)?;
        if law.is_some() || norm(&r) > 1e-4 * self.spread {
            return law;
        }
        if pole.is_some() {
            let c = &b[b.len() - wave.residue.len()..];
            let mut ranked: Vec<_> =
                wave.residue[1..].iter().copied().zip(&c[1..]).map(|(t, v)| (t, v.abs() * self.rms(t.trailing_zeros() as usize / 4))).collect();
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut face = vec![0];
            face.extend(ranked.iter().take(2).map(|p| p.0));
            wave.residue = product(&face, &face);
            wave.order = 2;
        } else {
            let lo = (0..r.len()).min_by(|&a, &b| r[a].total_cmp(&r[b]))?;
            let hi = (0..r.len()).max_by(|&a, &b| r[a].total_cmp(&r[b]))?;
            if r[hi] - r[lo] < 0.65 * norm(&r) {
                return None;
            }
            let mut best = 0.45;
            for z in 0..self.x.cols() {
                if z == j {
                    continue;
                }
                let h = (self.x[(hi, z)] * r[hi] - self.x[(lo, z)] * r[lo]) / (r[hi] - r[lo]);
                let err = self.x.col_iter(z).zip(&r).map(|(x, r)| ((x - h) * r).powi(2)).sum::<f64>().sqrt() / (norm(&r) * self.rms(z));
                if err < best {
                    best = err;
                    wave.pole = Some((z, h));
                }
            }
            wave.pole?;
            wave.residue.push(0);
        }
        wave.profile(self)?.2
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(3..=10).contains(&x.cols()) || y.len() < 160 || max_abs(x.as_slice()) > 1e6 {
        return None;
    }
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let spread = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>().sqrt();
    if !spread.is_normal() {
        return None;
    }
    let mut affine = vec![0];
    affine.extend((0..x.cols()).map(axis));
    let quad = product(&affine, &affine);
    let data = Data { x, y, affine, quad, spread };
    let v = design(x, &data.quad);
    let (_, r) = regression(&v, y)?;
    let size = norm(&r);
    if size >= 0.25 * spread && size < 0.85 * spread {
        return data.multi_fold();
    }
    if !(1e-12..0.25).contains(&(size / spread)) {
        return None;
    }
    let peak = max_abs(&r) / size;
    if peak > 0.55 {
        return data.singular(&v, r);
    }
    let mut lifted = Mat::zeros(y.len(), v.cols() + x.cols());
    for (i, row) in v.row_iter().enumerate() {
        lifted.row_mut(i)[..v.cols()].copy_from_slice(row);
    }
    for j in 0..x.cols() {
        for (i, row) in x.row_iter().enumerate() {
            let t = row[j] * row[j];
            for (a, b) in lifted.row_mut(i)[v.cols()..].iter_mut().zip(row) {
                *a = t * b;
            }
        }
        let (b, e) = regression(&lifted, &r)?;
        let fraction = norm(&e) / size;
        if fraction > 0.80 {
            continue;
        }
        let load = (0..x.cols()).max_by(|&a, &b1| b[v.cols() + a].abs().total_cmp(&b[v.cols() + b1].abs()))?;
        if fraction <= 0.38
            && let Some(e) = data.folded(j, load)
        {
            return Some(e);
        }
        if let Some(e) = data.square(j, load) {
            return Some(e);
        }
        if fraction <= 0.38
            && let Some(e) = data.wave(j, None)
        {
            return Some(e);
        }
    }
    if size < 0.05 * spread && peak > 0.4 { data.singular(&v, r) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, f: impl Fn(&[f64]) -> f64) {
        check(d, 380, 8421, 1.7, f);
    }

    fn check(d: usize, n: usize, seed: u64, width: f64, f: impl Fn(&[f64]) -> f64) {
        let draw = |seed, width: f64| Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-width, width, n * d));
        let train = draw(seed, width);
        let mut y: Vec<_> = train.row_iter().map(&f).collect();
        let e = propose(&train, &y).expect("no jet");
        let test = draw(313, 3.8);
        let truth: Vec<_> = test.row_iter().map(f).collect();
        let pred = Columns::new(&test).eval(&e);
        assert!(fvu(&pred, &truth).unwrap() < 1e-18, "{e}");
        let weak = y.iter_mut().min_by(|p, q| p.abs().total_cmp(&q.abs())).unwrap();
        *weak = -*weak - 1.;
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn continue_the_whole_transported_power_near_the_divisor() {
        let x = Mat::from_vec(370, 5, Generator::new(3197).uniform_vec(-1.3, 1.3, 5 * 370));
        let law = |r: &[f64]| {
            let w = (1. + 0.0045 * r[4]) * (1. + 3.2e-6 / ((1. - 0.00072 * r[2]) * (r[0] - 0.23)));
            816. * w.powi(3) + 37. * r[1] + 1.5 * (0.39 * r[3] - 0.72).sin() - 184.
        };
        let y: Vec<_> = x.row_iter().map(law).collect();
        let affine = std::iter::once(0).chain((0..5).map(axis)).collect();
        let data = Data { x: &x, y: &y, spread: norm(&y), affine, quad: vec![] };
        let mut wave = Wave {
            clock: 3,
            rate: 0.39,
            background: vec![0, axis(1), axis(4), 2 * axis(4), 3 * axis(4)],
            amplitude: vec![0],
            pole: Some((0, 0.2300032)),
            residue: vec![0, axis(2), axis(4), 2 * axis(2), 2 * axis(4), axis(2) + axis(4)],
            order: 2,
        };
        let (_, _, fit) = wave.profile(&data).expect("pole section");
        let fit = fit.expect("transported trend");
        for side in [-1., 1.] {
            let t = [0.23 + side * 7.1e-5, 0.82, 1.6, -1.7, -1.71];
            assert!((fit.eval_at(&t) - law(&t)).abs() < 1e-5, "{fit}");
        }
    }

    #[test]
    fn folded_rational_section_with_a_mixed_jet() {
        transfer(4, |r| {
            let t = r[2];
            3.2 * r[3] - 1.7 * r[0] + (1.6 * r[1] - 81.) * t * t + 0.051 * (t * (1. + 0.08 * r[1]) / (1. - 0.15 * t)).abs()
        });
    }

    #[test]
    fn pole_center_moves_independently_of_the_cusp() {
        transfer(5, |r| {
            let t = r[0];
            64. + 135. * r[3] + 1.5 * r[2] - 0.45 * r[2].abs() - 8. * t * t + 0.22 / (1. + 13. * t + 0.6 * t * t - 0.18 * r[4] - 2.3 * r[4] * t)
        });
    }

    #[test]
    fn harmonic_load_exposes_a_smaller_pole() {
        transfer(4, |r| {
            14. + 2. * r[0] * r[2] + 62. * r[1] * r[1] + (2. + 78. * r[0] - 0.4 * r[2] * r[2]) * (0.66 * r[3] + 0.15).cos() + 0.00002 / (r[1] - 0.38)
        });
    }

    #[test]
    fn quadratic_displacement_outside_the_visible_trend() {
        check(6, 400, 1125, 1.8, |r| {
            let t = r[2];
            13000. * r[1] + 126. * t * t - 92. * t * r[0] + 1.7 * r[4] + (0.7 + 0.001 * t * r[0]) / (r[3] + 0.17 + 1.6e-6 * r[5] * r[5])
        });
    }

    #[test]
    fn signed_gain_on_a_squared_carrier() {
        check(4, 400, 1125, 1.8, |r| {
            let t = r[1];
            5. - 14. * r[0] + r[2] - (1. + 0.085 * r[3]) * ((5. + 21. * (0.16 * t + 0.04).sin()) * (1. - 0.00006 / (t + 0.23))).powi(2)
        });
    }

    #[test]
    fn independent_crossings_in_a_separable_load() {
        transfer(5, |r| {
            let t = r[0];
            let u = r[4];
            let load = (t + 0.013) * (t - 2.2) * (1. + 0.72 * r[2]) * (1. - 0.032 * u + 0.002 * u * u * u);
            1.5 + 4. * r[1] + 0.005 / (r[3] + 0.34) - 124. * load.abs()
        });
    }
}
