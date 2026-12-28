use super::{Expr, Mat, Span, dot, finish, max_abs, norm, remove, solve};

pub(super) fn axis(j: usize) -> u64 {
    1 << (4 * j)
}

pub(super) fn factors(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let j = m.trailing_zeros() as usize / 4;
        m -= axis(j);
        Some(j)
    })
}
pub(super) fn value(m: u64, row: &[f64]) -> f64 {
    factors(m).map(|j| row[j]).product()
}

fn candidates(d: usize, cubic: bool) -> impl Iterator<Item = u64> {
    (0..d).flat_map(move |j| {
        (0..=j).flat_map(move |k| {
            let m = axis(j) + axis(k);
            std::iter::once(m).chain((0..if cubic { k + 1 } else { 0 }).map(move |l| m + axis(l)))
        })
    })
}

fn support(x: &Mat, y: &[f64]) -> Option<(Vec<u64>, Vec<f64>)> {
    let d = x.cols();
    let mut terms = vec![0];
    terms.extend((0..d).map(axis));
    let mut span = Span::new(y);
    for &m in &terms {
        span.include(x.row_iter().map(|row| value(m, row)).collect())?;
    }
    let floor = norm(y) * 1e-14;
    for step in 0..10 {
        let size = norm(&span.r);
        if size < floor {
            return None;
        }
        let pick = |s: &Span, w: &[f64], t| {
            s.pick(candidates(d, step > 0).filter(|m| !terms.contains(m)), t, |m, v| {
                for (i, u) in v.iter_mut().enumerate() {
                    *u = value(m, x.row(i)) * w.get(i).copied().unwrap_or(1.);
                }
            })
        };
        let m = if step == 0 {
            pick(&span, &[], 0.97)?
        } else if let Some(m) = pick(&span, &[], 0.45) {
            m
        } else {
            if max_abs(&span.r) < 3. * size / (y.len() as f64).sqrt() {
                return None;
            }
            let mut w: Vec<_> = span.r.iter().map(|v| v.abs()).collect();
            let i = w.len() * 5 / 6;
            let cutoff = *w.select_nth_unstable_by(i, f64::total_cmp).1;
            for (p, v) in w.iter_mut().zip(&span.r) {
                *p = cutoff / cutoff.max(v.abs());
            }
            let mut s = Span::new(&span.r);
            for (u, p) in s.r.iter_mut().zip(&w) {
                *u *= p;
            }
            for &m in &terms {
                s.include(x.row_iter().zip(&w).map(|(row, p)| value(m, row) * p).collect())?;
            }
            let Some(m) = pick(&s, &w, 0.4) else { break };
            m
        };
        terms.push(m);
        span.include(x.row_iter().map(|row| value(m, row)).collect())?;
    }
    if max_abs(&span.r) < 4. * norm(&span.r) / (y.len() as f64).sqrt() {
        return None;
    }
    for j in 0..d {
        if terms.contains(&(3 * axis(j))) && !terms.contains(&(2 * axis(j))) {
            terms.push(2 * axis(j));
        }
    }
    let a = Mat::from_fn(y.len(), terms.len(), |i, k| value(terms[k], x.row(i)));
    Some((terms, remove(&a, span.r)?))
}

#[derive(Clone)]
struct Plane {
    pivot: usize,
    other: Vec<usize>,
    offset: Vec<f64>,
}

pub(super) fn axial(x: &Mat, r: &[f64]) -> Option<(usize, f64)> {
    let plane = Plane::locate(x, r, false)?;
    Some((plane.pivot, -plane.offset[0]))
}

impl Plane {
    fn denominator(&self, row: &[f64]) -> f64 {
        row[self.pivot] + self.offset[0] + self.other.iter().zip(&self.offset[1..]).map(|(&j, a)| a * row[j]).sum::<f64>()
    }

    fn locate(x: &Mat, r: &[f64], oblique: bool) -> Option<Self> {
        let n = r.len();
        let energy = dot(r, r);
        if !energy.is_normal() || max_abs(r).powi(2) > 0.96 * energy {
            return None;
        }
        let spread = |j| {
            let mu = x.col_iter(j).sum::<f64>() / n as f64;
            let center = x.col_iter(j).zip(r).map(|(z, t)| z * t * t).sum::<f64>() / energy;
            let raw = x.col_iter(j).map(|z| (z - mu).powi(2)).sum::<f64>();
            let tail = x.col_iter(j).zip(r).map(|(z, t)| ((z - center) * t).powi(2)).sum::<f64>();
            tail / energy * n as f64 / raw
        };
        let (pivot, ratio) = (0..x.cols()).map(|j| (j, spread(j))).min_by(|a, b| a.1.total_cmp(&b.1))?;
        if ratio > 0.2 {
            return None;
        }
        let mut s = Span::new(r);
        s.include(r.iter().map(|v| v * v).collect())?;
        let col = |j| x.col_iter(j).zip(r).map(|(z, t)| z * t * t).collect::<Vec<_>>();
        s.include(col(pivot))?;
        let mut other = Vec::new();
        let next = |s: &Span, skip: &[usize], threshold| {
            s.pick((0..x.cols()).filter(|&j| j != pivot && !skip.contains(&j)), threshold, |j, v| {
                for (i, u) in v.iter_mut().enumerate() {
                    *u = x[(i, j)] * r[i] * r[i];
                }
            })
        };
        while oblique && other.len() < 2 {
            let Some(j) = next(&s, &other, 0.65) else { break };
            s.include(col(j))?;
            other.push(j);
        }
        if other.len() == 2 {
            let mut alt = Span::new(r);
            alt.include(r.iter().map(|v| v * v).collect())?;
            alt.include(col(pivot))?;
            alt.include(col(other[1]))?;
            other[0] = next(&alt, &other[1..], 0.)?;
            alt.include(col(other[0]))?;
            s = alt;
        }
        if norm(&s.r) > 0.42 * energy.sqrt() {
            return None;
        }
        let mut a = Mat::from_fn(n, 2 + other.len(), |i, k| {
            r[i] * r[i]
                * match k {
                    0 => x[(i, pivot)],
                    1 => 1.,
                    _ => x[(i, other[k - 2])],
                }
        });
        let c = solve(&mut a, r)?;
        let offset = c[1..].iter().map(|t| t / c[0]).collect();
        Some(Self { pivot, other, offset })
    }
}

fn peel(x: &Mat, r: &[f64], terms: &[u64], j: usize) -> Option<Vec<f64>> {
    let mut basis = terms.to_vec();
    basis.extend(terms.iter().map(|m| m + axis(j)));
    basis.sort_unstable();
    basis.dedup();
    if basis.len() * 3 > r.len() {
        return None;
    }
    let a = Mat::from_fn(r.len(), 1 + basis.len(), |i, k| if k == 0 { r[i] } else { value(basis[k - 1], x.row(i)) });
    remove(&a, x.col_iter(j).zip(r).map(|(u, t)| u * t).collect())
}

fn jet(x: &Mat, r: &[f64], terms: &mut Vec<u64>, plane: Option<&Plane>) -> Option<usize> {
    let col = |m, row: &[f64]| value(m, row) * plane.map_or(1., |p| p.denominator(row));
    let mut span = Span::new(r);
    for &m in terms.iter() {
        span.include(x.row_iter().map(|row| col(m, row)).collect())?;
    }
    let m = span.pick((0..x.cols()).flat_map(|j| [2 * axis(j), 3 * axis(j)]).filter(|m| !terms.contains(m)), 0.45, |m, v| {
        for (t, row) in v.iter_mut().zip(x.row_iter()) {
            *t = col(m, row);
        }
    })?;
    let j = factors(m).next()?;
    for n in 2..=7 {
        if !terms.contains(&(n * axis(j))) {
            terms.push(n * axis(j));
        }
    }
    Some(j)
}

#[derive(Clone, Copy)]
struct Term {
    m: u64,
    mask: u8,
}

#[derive(Clone, Copy)]
struct Wave {
    axis: usize,
    rate: f64,
    sin: f64,
    cos: f64,
}

#[derive(Clone)]
struct Model {
    terms: Vec<Term>,
    c: Vec<f64>,
    poles: Vec<Plane>,
    wave: Option<Wave>,
}

impl Model {
    fn new(x: &Mat, terms: &[u64], poles: Vec<Plane>) -> Self {
        let mut basis = terms.iter().map(|&m| Term { m, mask: 0 }).collect::<Vec<_>>();
        for mask in 1..1 << poles.len() {
            basis.push(Term { m: 0, mask });
            for j in 0..x.cols() {
                if poles.iter().enumerate().any(|(i, p)| mask & (1 << i) != 0 && j == p.pivot) {
                    continue;
                }
                basis.push(Term { m: axis(j), mask });
            }
        }
        Self { c: vec![0.; basis.len()], terms: basis, poles, wave: None }
    }

    fn row(&self, row: &[f64], y: f64, grad: &mut [f64]) -> f64 {
        let mut inv = [1.; 4];
        for (i, p) in self.poles.iter().enumerate() {
            inv[1 << i] = p.denominator(row).recip();
        }
        inv[3] = inv[1] * inv[2];
        let mut parts = [0.; 4];
        let mut r = y;
        for ((term, c), g) in self.terms.iter().zip(&self.c).zip(grad.iter_mut()) {
            let mask = term.mask as usize;
            *g = value(term.m, row) * inv[mask];
            parts[mask] += *g * c;
            r = (-*g).mul_add(*c, r);
        }
        let mut k = self.c.len();
        if let Some(w) = self.wave {
            let z = row[w.axis];
            let (s, c) = (w.rate * z).sin_cos();
            grad[k] = s;
            grad[k + 1] = c - 1.;
            grad[k + 2] = z * (w.sin * c - w.cos * s);
            r -= w.sin * s + w.cos * (c - 1.);
            k += 3;
        }
        for (i, p) in self.poles.iter().enumerate() {
            let v = -(parts[1 << i] + parts[3]) * inv[1 << i];
            grad[k] = v;
            k += 1;
            for &j in &p.other {
                grad[k] = v * row[j];
                k += 1;
            }
        }
        r
    }

    fn fit(&mut self, x: &Mat, y: &[f64]) -> Option<Vec<f64>> {
        let p = self.c.len() + 3 * usize::from(self.wave.is_some()) + self.poles.iter().map(|p| p.offset.len()).sum::<usize>();
        if p * 2 >= y.len() {
            return None;
        }
        let mut a = Mat::zeros(y.len(), p);
        let mut r = vec![0.; y.len()];
        let mut last = f64::INFINITY;
        for iter in 0..12 {
            for (i, u) in r.iter_mut().enumerate() {
                *u = self.row(x.row(i), y[i], a.row_mut(i));
            }
            let size = norm(&r);
            if iter > 1 && (size >= last * 0.99999 || iter == 11) {
                return Some(r);
            }
            last = size;
            let dc = if iter == 0 && self.wave.is_none() { solve(&mut Mat::from_fn(y.len(), self.c.len(), |i, k| a[(i, k)]), &r)? } else { solve(&mut a, &r)? };
            for (c, v) in self.c.iter_mut().zip(&dc) {
                *c += v;
            }
            let mut step = dc.into_iter().skip(self.c.len());
            if let Some(w) = &mut self.wave {
                w.sin += step.next()?;
                w.cos += step.next()?;
                w.rate += step.next()?;
            }
            for (v, t) in self.poles.iter_mut().flat_map(|p| &mut p.offset).zip(step) {
                *v += t;
            }
        }
        None
    }

    fn compact(&mut self, x: &Mat, y: &[f64]) {
        let floor = norm(y) * 2e-14;
        let mut k = 0;
        for i in 0..self.c.len() {
            let Term { m, mask } = self.terms[i];
            let size = x
                .row_iter()
                .map(|row| {
                    let mut v = self.c[i] * value(m, row);
                    for (l, p) in self.poles.iter().enumerate() {
                        if mask & (1 << l) != 0 {
                            v /= p.denominator(row);
                        }
                    }
                    v * v
                })
                .sum::<f64>();
            if size > floor * floor {
                self.terms[k] = self.terms[i];
                self.c[k] = self.c[i];
                k += 1;
            }
        }
        self.terms.truncate(k);
        self.c.truncate(k);
    }

    fn wave(&self, j: usize) -> Option<Self> {
        let coeff = |n| self.terms.iter().position(|t| t.mask == 0 && t.m == n * axis(j)).map(|k| self.c[k]);
        let rate = (-6. * coeff(3)? / coeff(1)?).sqrt();
        if !rate.is_normal() {
            return None;
        }
        let wave = Wave { axis: j, rate, sin: coeff(1)? / rate, cos: -2. * coeff(2)? / (rate * rate) };
        let mut out = Self { terms: Vec::new(), c: Vec::new(), poles: self.poles.clone(), wave: Some(wave) };
        for (&term, &a) in self.terms.iter().zip(&self.c) {
            if term.mask == 0 && term.m != 0 && factors(term.m).all(|k| k == j) {
                continue;
            }
            out.terms.push(term);
            out.c.push(a);
        }
        Some(out)
    }

    fn emit(&self, x: &Mat, y: &[f64]) -> Option<Expr> {
        finish(x, y, max_abs(y), |number| {
            let mut law = Expr::float(0.);
            for mask in 0..1 << self.poles.len() {
                let mut num = Expr::float(0.);
                for (t, &c) in self.terms.iter().zip(&self.c) {
                    if t.mask == mask {
                        num = num + factors(t.m).fold(number(c), |v, j| v * Expr::sym(j));
                    }
                }
                for (l, p) in self.poles.iter().enumerate() {
                    if mask & (1 << l) == 0 {
                        continue;
                    }
                    let mut den = Expr::sym(p.pivot) + number(p.offset[0]);
                    for (&j, &a) in p.other.iter().zip(&p.offset[1..]) {
                        den = den + number(a) * Expr::sym(j);
                    }
                    num = num / den;
                }
                law = law + num;
            }
            if let Some(w) = self.wave {
                let phase = number(w.rate) * Expr::sym(w.axis);
                law = law + number(w.sin) * phase.clone().sin() + number(w.cos) * (phase.cos() - Expr::one());
            }
            law
        })
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (mut terms, r) = support(x, y)?;
    let first = Plane::locate(x, &r, true)?;
    let mut jets = Vec::new();
    for j in 0..x.cols() {
        if j != first.pivot && terms.contains(&(3 * axis(j))) && terms.contains(&(2 * axis(j))) {
            jets.push(j);
            terms.extend((4..=7).map(|n| n * axis(j)));
        }
    }
    let mut poles = vec![first];
    if poles[0].other.is_empty()
        && let Some(h) = peel(x, &r, &terms, poles[0].pivot)
    {
        let mut next = Plane::locate(x, &h, false);
        if next.is_none()
            && jets.is_empty()
            && let Some(j) = jet(x, &h, &mut terms, Some(&poles[0]))
        {
            jets.push(j);
            next = peel(x, &r, &terms, poles[0].pivot).and_then(|h| Plane::locate(x, &h, false));
        }
        if let Some(p) = next
            && p.pivot != poles[0].pivot
        {
            poles.push(p);
        }
    }
    let mut model = Model::new(x, &terms, poles);
    let e = model.fit(x, y)?;
    if norm(&e) > 0.1 * norm(&r) {
        return None;
    }
    if jets.is_empty()
        && let Some(j) = jet(x, &e, &mut terms, None)
    {
        jets.push(j);
        model = Model::new(x, &terms, model.poles);
        model.fit(x, y)?;
    }
    if jets.len() == 1
        && let Some(mut wave) = model.wave(jets[0])
        && wave.fit(x, y).is_some()
    {
        wave.compact(x, y);
        if let Some(r) = wave.fit(x, y)
            && norm(&r) < 1e-10 * norm(y)
            && let Some(law) = wave.emit(x, y)
        {
            return Some(law);
        }
    }
    terms.retain(|m| factors(*m).count() <= 3);
    let mut poly = Model::new(x, &terms, model.poles);
    poly.fit(x, y)?;
    poly.compact(x, y);
    poly.fit(x, y)?;
    poly.emit(x, y)
}
