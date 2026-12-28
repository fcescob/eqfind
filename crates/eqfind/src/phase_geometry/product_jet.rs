use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::Cell;

use super::{Expr, Mat, axpy, dot, finish, median, norm, solve};

type Term = u64;

fn axis(j: usize) -> Term {
    1 << (4 * j)
}

fn factors(mut t: Term) -> impl Iterator<Item = Term> {
    std::iter::from_fn(move || {
        if t == 0 {
            return None;
        }
        let u = axis(t.trailing_zeros() as usize / 4);
        t -= u;
        Some(u)
    })
}

fn has(t: Term, u: Term) -> bool {
    t & (15 * u) != 0
}

fn face(s: &mut Vec<Term>, t: Term) {
    if s.contains(&t) {
        return;
    }
    let mut last = 0;
    for u in factors(t) {
        if u != last {
            face(s, t - u);
            last = u;
        }
    }
    s.push(t);
}

struct Frame {
    q: Basis,
    r: Vec<Vec<f64>>,
}

enum Basis {
    Exact(Vec<Vec<f64>>),
    Rehearsed(Mat),
}

impl Basis {
    fn len(&self) -> usize {
        match self {
            Self::Exact(q) => q.len(),
            Self::Rehearsed(q) => q.rows(),
        }
    }

    fn project(&self, v: &mut [f64], p: &mut [f64]) {
        match self {
            Self::Exact(q) => {
                for _ in 0..2 {
                    for (p, q) in p.iter_mut().zip(q) {
                        let a = dot(q, v);
                        axpy(-a, q, v);
                        *p += a;
                    }
                }
            }
            Self::Rehearsed(q) if q.rows() > 0 => {
                for _ in 0..2 {
                    let a = q.matvec(v);
                    axpy(-1., &q.tmatvec(&a), v);
                    axpy(1., &a, p);
                }
            }
            Self::Rehearsed(_) => {}
        }
    }

    fn push(&mut self, v: Vec<f64>) {
        match self {
            Self::Exact(q) => q.push(v),
            Self::Rehearsed(q) => {
                let (rows, n) = (q.rows() + 1, v.len());
                let mut flat = std::mem::replace(q, Mat::zeros(0, 0)).into_vec();
                flat.extend_from_slice(&v);
                *q = Mat::from_vec(rows, n, flat);
            }
        }
    }

    fn truncate(&mut self, rows: usize) {
        match self {
            Self::Exact(q) => q.truncate(rows),
            Self::Rehearsed(q) => {
                let n = q.cols();
                let mut flat = std::mem::replace(q, Mat::zeros(0, 0)).into_vec();
                flat.truncate(rows * n);
                *q = Mat::from_vec(rows, n, flat);
            }
        }
    }

    fn share(&self, v: &[f64]) -> f64 {
        match self {
            Self::Exact(q) => q.iter().map(|q| dot(v, q).powi(2)).sum(),
            Self::Rehearsed(q) if q.rows() > 0 => q.matvec(v).iter().map(|a| a * a).sum(),
            Self::Rehearsed(_) => 0.,
        }
    }
}

impl Frame {
    fn new(data: &Data) -> Self {
        let q = if data.rehearsal.is_some() { Basis::Rehearsed(Mat::zeros(0, data.y.len())) } else { Basis::Exact(Vec::new()) };
        Self { q, r: Vec::new() }
    }

    fn add(&mut self, mut v: Vec<f64>) -> Option<()> {
        let size = norm(&v);
        let mut col = vec![0.; self.q.len() + 1];
        self.q.project(&mut v, &mut col[..self.q.len()]);
        let scale = norm(&v);
        if !scale.is_normal() || scale <= 1e-10 * size {
            return None;
        }
        for a in &mut v {
            *a /= scale;
        }
        col[self.q.len()] = scale;
        self.q.push(v);
        self.r.push(col);
        Some(())
    }

    fn fit(&self, v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut residual = v.to_vec();
        let mut p = vec![0.; self.q.len()];
        self.q.project(&mut residual, &mut p);
        for (i, col) in self.r.iter().enumerate().rev() {
            p[i] /= col[i];
            axpy(-p[i], &col[..i], &mut p[..i]);
        }
        (p, residual)
    }

    fn extend(&mut self, data: &mut Data, s: &[Term], offset: usize) -> Option<()> {
        if s.len() > (data.y.len() / 3).min(160) {
            return None;
        }
        for &t in &s[self.q.len() - offset..] {
            self.add(data.column(t).to_vec())?;
        }
        Some(())
    }
}

struct Data<'a> {
    x: &'a Mat,
    raw: &'a [f64],
    y: Vec<f64>,
    size: f64,
    scales: Vec<f64>,
    columns: FxHashMap<Term, Vec<f64>>,
    rehearsal: Option<Cell<bool>>,
}

fn times(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

impl Data<'_> {
    fn found(&self) -> bool {
        self.rehearsal.as_ref().is_some_and(|f| {
            f.set(true);
            true
        })
    }

    fn column(&mut self, t: Term) -> &[f64] {
        if !self.columns.contains_key(&t) {
            let u = factors(t).next().unwrap();
            self.column(t - u);
            let v = times(&self.columns[&(t - u)], &self.columns[&u]);
            self.columns.insert(t, v);
        }
        &self.columns[&t]
    }

    fn value(&self, s: &[Term], p: &[f64]) -> Vec<f64> {
        if s.len() > 2 && s.iter().enumerate().all(|(k, t)| *t == k as u64 * s[1]) {
            return self.columns[&s[1]]
                .iter()
                .map(|&x| {
                    let mut a: f64 = 0.;
                    let mut error: f64 = 0.;
                    for &c in p[..s.len()].iter().rev() {
                        let product = a * x;
                        let sum = product + c;
                        let v = sum - product;
                        let rem = (product - (sum - v)) + (c - v);
                        error = error * x + (a.mul_add(x, -product) + rem);
                        a = sum;
                    }
                    a + error
                })
                .collect();
        }
        let mut v = vec![0.; self.y.len()];
        for (&t, &a) in s.iter().zip(p) {
            axpy(a, &self.columns[&t], &mut v);
        }
        v
    }

    fn expr(&self, s: &[Term], p: &[f64], scale: f64, number: fn(f64) -> Expr) -> Expr {
        fn horner(v: &mut [(Term, f64)], num: fn(f64) -> Expr) -> Expr {
            let mut freq = [0; 16];
            for &(t, _) in v.iter() {
                for u in factors(t) {
                    freq[u.trailing_zeros() as usize / 4] += 1;
                }
            }
            let Some((j, _)) = freq.iter().enumerate().filter(|(_, n)| **n > 0).max_by_key(|(_, n)| **n) else {
                return v.first().map_or_else(Expr::zero, |p| if p.1.abs() > 1e3 { Expr::float(p.1) } else { num(p.1) });
            };
            let u = axis(j);
            let mut k = 0;
            for i in 0..v.len() {
                if has(v[i].0, u) {
                    v[i].0 -= u;
                    v.swap(i, k);
                    k += 1;
                }
            }
            let (a, b) = v.split_at_mut(k);
            Expr::sym(j) * horner(a, num) + horner(b, num)
        }
        let cutoff = 2e-14 * norm(p);
        let mut v: Vec<_> = s
            .iter()
            .zip(p)
            .filter(|(_, c)| c.abs() > cutoff)
            .map(|(&t, &c)| (t, factors(t).fold(scale * c, |a, u| a / self.scales[u.trailing_zeros() as usize / 4])))
            .collect();
        horner(&mut v, number)
    }

    fn border(&mut self, s: &[Term], frame: &Frame, r: &[f64], load: Option<&[f64]>, left: bool) -> Option<(f64, Term)> {
        let mut seen: FxHashSet<_> = s.iter().copied().collect();
        let mut candidates = Vec::new();
        let d = self.scales.len();
        let mut loaded = vec![0.; load.map_or(0, <[f64]>::len)];
        let mut test = |t| {
            if !seen.insert(t) {
                return;
            }
            let v = self.column(t);
            let v = if let Some(g) = load {
                for ((t, a), b) in loaded.iter_mut().zip(v).zip(g) {
                    *t = a * b;
                }
                &loaded[..]
            } else {
                v
            };
            let size = dot(v, v);
            let mut gain = dot(v, r).powi(2) / size;
            if load.is_some() {
                gain /= outside(frame, v, size);
                if left {
                    gain *= if factors(t).all(|u| s.contains(&u)) { 0.75 } else { 0.5 };
                }
            }
            if gain.is_finite() {
                candidates.push((gain, t));
            }
        };
        if load.is_none() {
            test(0);
            for j in 0..d {
                let u = axis(j);
                test(u);
                test(4 * u);
                for k in 0..=j {
                    let v = u + axis(k);
                    test(v);
                    for h in 0..=k {
                        test(v + axis(h));
                    }
                }
            }
        }
        for &t in s {
            if factors(t).count() < 9 {
                for j in 0..d {
                    test(t + axis(j));
                }
            }
        }
        if load.is_none() && frame.q.len() != 0 {
            if candidates.len() > 20 {
                candidates.select_nth_unstable_by(20, |a, b| b.0.total_cmp(&a.0));
                candidates.truncate(20);
            }
            for (gain, t) in &mut candidates {
                let v = &self.columns[t];
                *gain /= outside(frame, v, dot(v, v));
            }
        }
        candidates.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))
    }

    fn pole(&mut self, s: &[Term], frame: &mut Frame, error: f64) -> Option<Term> {
        let mut score = (0.22 * error).min(0.04);
        let mut pole = None;
        for j in 0..self.scales.len() {
            let u = axis(j);
            let mut enlarged = s.to_vec();
            enlarged.extend(s.iter().map(|t| t + u).filter(|t| !s.contains(t)));
            if frame.extend(self, &enlarged, 0).is_some() {
                let (_, a) = frame.fit(&self.y);
                let (_, mut b) = frame.fit(&times(&self.y, &self.columns[&u]));
                let c = dot(&a, &b) / dot(&a, &a);
                axpy(-c, &a, &mut b);
                let e = norm(&b) / c.hypot(1.);
                if e < score && c.abs() < 8. {
                    score = e;
                    pole = Some(u);
                }
            }
            frame.q.truncate(s.len());
            frame.r.truncate(s.len());
        }
        pole
    }
}

fn outside(frame: &Frame, v: &[f64], size: f64) -> f64 {
    let share = frame.q.share(v) / size;
    if share < 1. - 1e-10 { 1. - share } else { f64::INFINITY }
}

struct Product {
    a: Vec<Term>,
    b: Vec<Term>,
    p: Vec<f64>,
    pivot: usize,
    pole: Option<Term>,
    second: Option<Term>,
}

impl Product {
    fn split(s: &[Term], c: &[f64], pole: Option<Term>) -> Option<Self> {
        let (k, &peak) = c.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
        let lead = s[k];
        let mut group = 0;
        let mut best = 0.2;
        for (&t, &v) in s.iter().zip(c) {
            let rel = (v / peak).abs();
            if rel < 0.1 {
                continue;
            }
            for u in factors(t).filter(|u| Some(*u) != pole) {
                if has(t - u, u) && has(lead, u) && 1. + rel > best {
                    group = u;
                    best = 1. + rel;
                }
                for w in factors(lead).filter(|w| Some(*w) != pole) {
                    if u != w && t - u == lead - w && rel > best {
                        group = u | w;
                        best = rel;
                    }
                }
            }
        }
        if group == 0 {
            return None;
        }
        let mask = group * 15;
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (&t, &v) in s.iter().zip(c) {
            if (v / peak).abs() >= 0.1 {
                face(&mut a, t & mask);
                face(&mut b, t & !mask);
            }
        }
        let pivot = a.iter().position(|&t| t == (lead & mask))?;
        let p = a.iter().map(|&u| s.iter().position(|&t| t == (lead & !mask) + u).map_or(0., |i| c[i] / peak)).collect();
        Some(Self { a, b, p, pivot, pole, second: None })
    }

    fn nuisance(&self, data: &Data) -> Vec<Vec<f64>> {
        if let Some(u) = self.pole {
            let mut extra = vec![data.y.clone()];
            if let Some(v) = self.second {
                let yv = times(&data.y, &data.columns[&v]);
                extra.push(times(&yv, &data.columns[&u]));
                extra.push(yv);
            }
            extra
        } else if self.a.iter().any(|&t| factors(t).count() >= 2) {
            std::iter::once(0).chain((0..data.scales.len()).map(axis)).map(|t| data.columns[&t].clone()).collect()
        } else {
            Vec::new()
        }
    }

    fn centered(&self, data: &Data, coeff: &[f64], tail: &[Term]) -> Option<Expr> {
        let u = self.pole?;
        if self.second.is_some() || self.a.len() < 3 || tail.is_empty() {
            return None;
        }
        let v = self.a[1];
        if !self.a.iter().enumerate().all(|(k, t)| *t == k as u64 * v) {
            return None;
        }
        let j = v.trailing_zeros() as usize / 4;
        let f = data.value(&self.a, &self.p);
        let (i, _) = f.iter().enumerate().min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
        let center = data.x[(i, j)];
        let g = data.value(&self.b, coeff);
        let mut target = data.y.clone();
        for (&t, &c) in tail.iter().zip(&coeff[self.b.len() + 1..]) {
            axpy(-c, &data.columns[&t], &mut target);
        }
        let mut design = Mat::zeros(f.len(), self.a.len());
        for (i, y) in target.iter_mut().enumerate() {
            let weight = 1. / (data.y[i].abs() + f64::EPSILON.sqrt());
            *y *= weight;
            let mut value = weight * g[i] / (data.columns[&u][i] - coeff[self.b.len()]);
            for entry in design.row_mut(i) {
                *entry = value;
                value *= data.x[(i, j)] - center;
            }
        }
        let p = solve(&mut design, &target)?;
        let h = Expr::sym(j) - Expr::float(center);
        Some(p.into_iter().rev().fold(Expr::zero(), |a, b| a * h.clone() + Expr::float(b)))
    }

    fn emit(&self, data: &Data, coeff: &[f64], tail: &[Term]) -> Option<Expr> {
        if data.found() {
            return None;
        }
        let centered = self.centered(data, coeff, tail);
        let (q, extra) = coeff.split_at(self.b.len());
        finish(data.x, data.raw, data.size, |num| {
            let a = centered.clone().unwrap_or_else(|| data.expr(&self.a, &self.p, 1., num));
            let law = a * data.expr(&self.b, q, data.size, num);
            if let Some(u) = self.pole {
                let mut denom = data.expr(&[u, 0], &[1., -extra[0]], 1., num);
                if let Some(v) = self.second {
                    denom = denom * data.expr(&[0, v], &[1., -extra[1]], 1., num);
                }
                law / denom + data.expr(tail, &extra[extra.len() - tail.len()..], data.size, num)
            } else if !extra.is_empty() {
                let terms: Vec<_> = std::iter::once(0).chain((0..data.scales.len()).map(axis)).collect();
                let trend: Vec<_> = extra.iter().map(|&v| if v.abs() < 1e-16 { 0. } else { v }).collect();
                law + data.expr(&terms, &trend, data.size, num)
            } else {
                law
            }
        })
    }

    fn complete(&mut self, data: &mut Data, mut frame: Frame, coeff: &mut Vec<f64>, r: &[f64], w: &[f64]) -> Option<Expr> {
        let mut tail = Vec::new();
        let mut dims = 0;
        let (mut step, mut residual) = frame.fit(r);
        if self.second.is_none()
            && let Some(u) = self.pole
            && norm(&residual) > 1e-10
        {
            let pole = coeff[self.b.len()];
            let load: Vec<_> = data.columns[&u].iter().zip(w).map(|(x, w)| (x - pole) * w).collect();
            let initial = norm(&residual);
            tail.push(0);
            tail.extend((0..data.scales.len()).map(axis));
            while tail.len() <= 40 && frame.q.len() + tail.len() - dims < data.y.len() / 3 {
                for &t in &tail[dims..] {
                    frame.add(times(data.column(t), &load))?;
                }
                dims = tail.len();
                (step, residual) = frame.fit(r);
                let error = norm(&residual);
                if error < 1e-4 * initial {
                    break;
                }
                let (gain, t) = data.border(&tail, &frame, &residual, Some(&load), false)?;
                if gain < 0.06 * error * error || factors(t).count() > 5 {
                    break;
                }
                face(&mut tail, t);
            }
            tail.truncate(dims);
            if norm(&residual) > 0.01 * initial {
                return None;
            }
        }
        let width = coeff.len();
        axpy(1., &step[..width], coeff);
        for ((_, p), d) in self.p.iter_mut().enumerate().filter(|(i, _)| *i != self.pivot).zip(&step[width..]) {
            *p += d;
        }
        coeff.extend_from_slice(&step[step.len() - tail.len()..]);
        self.emit(data, coeff, &tail)
    }

    fn recover(mut self, data: &mut Data, z: &[f64]) -> Option<Expr> {
        let mut last = f64::INFINITY;
        let mut stale = 0;
        for _ in 0..23 {
            let extra = self.nuisance(data);
            let width = self.b.len() + extra.len();
            if width + self.a.len() > (data.y.len() / 3).min(88) {
                return None;
            }
            for &t in self.a.iter().chain(&self.b) {
                data.column(t);
            }
            let mut coeff = vec![0.; width];
            for pass in 0..7 {
                let f = data.value(&self.a, &self.p);
                let g = data.value(&self.b, &coeff);
                let mut r = z.to_vec();
                for ((t, a), b) in r.iter_mut().zip(&f).zip(&g) {
                    *t -= a * b;
                }
                for (&c, w) in coeff[self.b.len()..].iter().zip(&extra) {
                    axpy(-c, w, &mut r);
                }
                let err = norm(&r);
                let mut weights = None;
                if err < 2e-13 && pass > 0 {
                    let floor = f64::EPSILON.sqrt();
                    weights = Some(
                        data.y
                            .iter()
                            .enumerate()
                            .map(|(i, t)| {
                                let divisor = self.pole.map_or(1., |u| (data.columns[&u][i] - coeff[self.b.len()]).abs());
                                ((t.abs() + floor) * divisor).recip()
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                let mut frame = Frame::new(data);
                let mut append = |mut col: Vec<f64>| {
                    if let Some(w) = &weights {
                        for (v, s) in col.iter_mut().zip(w) {
                            *v *= s;
                        }
                    }
                    frame.add(col)
                };
                for t in &self.b {
                    append(times(&data.columns[t], &f))?;
                }
                for w in &extra {
                    append(w.clone())?;
                }
                if pass != 0 {
                    for (i, t) in self.a.iter().enumerate() {
                        if i != self.pivot {
                            append(times(&data.columns[t], &g))?;
                        }
                    }
                }
                if let Some(w) = &weights {
                    for (t, s) in r.iter_mut().zip(w) {
                        *t *= s;
                    }
                    return self.complete(data, frame, &mut coeff, &r, w);
                }
                let (step, residual) = frame.fit(&r);
                if pass >= 3 && (pass == 6 || norm(&step) < 1e-4 * err) {
                    stale = if err > 0.9 * last { stale + 1 } else { 0 };
                    if stale >= 3 || err > 0.4 {
                        return None;
                    }
                    last = err;
                    let (left, a) = data.border(&self.a, &frame, &residual, Some(&g), true)?;
                    let (right, b) = data.border(&self.b, &frame, &residual, Some(&f), false)?;
                    if left > right {
                        face(&mut self.a, a);
                        self.p.resize(self.a.len(), 0.);
                    } else if let Some(u) = self.pole
                        && self.second.is_none()
                        && let Some(v) = factors(b).find(|&v| v != u && has(b - v, v) && has(b - v - v, v))
                    {
                        self.second = Some(v);
                        self.b.retain(|&t| !has(t, v));
                        self.b.extend_from_within(..);
                        let n = self.b.len() / 2;
                        for t in &mut self.b[n..] {
                            *t += v;
                        }
                    } else {
                        face(&mut self.b, b);
                    }
                    break;
                }
                axpy(1., &step[..width], &mut coeff);
                for ((_, p), d) in self.p.iter_mut().enumerate().filter(|(i, _)| *i != self.pivot).zip(&step[width..]) {
                    *p += d;
                }
            }
        }
        None
    }
}

fn polynomial(data: &Data, b: Vec<Term>, c: &[f64], pole: Option<Term>) -> Option<Expr> {
    Product { a: vec![0], b, p: vec![1.], pivot: 0, pole, second: None }.emit(data, c, &[])
}

fn rectangle(data: &mut Data, mut terms: Vec<Term>, mut frame: Frame, power: Term) -> Option<Expr> {
    let u = factors(power).next()?;
    for i in 0..terms.len() {
        let t = (terms[i] & !(15 * u)) + power;
        face(&mut terms, t);
    }
    frame.extend(data, &terms, 0)?;
    let (c, r) = frame.fit(&data.y);
    if norm(&r) < 2e-13 {
        return polynomial(data, terms, &c, None);
    }
    frame.add(data.y.clone())?;
    for j in 0..data.scales.len() {
        let v = axis(j);
        let (c, r) = frame.fit(&times(&data.y, &data.columns[&v]));
        if norm(&r) < 2e-13 {
            return polynomial(data, terms, &c, Some(v));
        }
    }
    None
}

fn jets(data: &mut Data) -> Option<Expr> {
    let mut terms = Vec::new();
    let mut frame = Frame::new(data);
    let mut z = data.y.clone();
    let mut pole = None;
    let mut carrier = None;
    let mut smallest = 0.24;
    for j in 0..data.scales.len() {
        let u = axis(j);
        let v = times(&data.y, &data.columns[&u]);
        let spread = (dot(&v, &v) - dot(&v, &data.y).powi(2)).max(0.).sqrt();
        if spread < smallest {
            smallest = spread;
            pole = Some(u);
            z = v;
        }
    }
    if pole.is_some() {
        frame.add(data.y.clone())?;
    }
    for step in 0..=20 {
        frame.extend(data, &terms, usize::from(pole.is_some()))?;
        let (mut c, r) = frame.fit(&z);
        let err = norm(&r);
        if err < 2e-13 {
            if pole.is_some() {
                c.rotate_left(1);
            }
            return polynomial(data, terms, &c, pole);
        }
        if step == 2 && err > 0.94 {
            return None;
        }
        if step == 4 && pole.is_none() {
            if let Some(u) = data.pole(&terms, &mut frame, err) {
                pole = Some(u);
                z = times(&data.y, &data.columns[&u]);
                let n = terms.len();
                for i in 0..n {
                    let t = terms[i] + u;
                    if !terms.contains(&t) {
                        terms.push(t);
                    }
                }
                frame = Frame::new(data);
                frame.add(data.y.clone())?;
                continue;
            }
            if err > 0.18 {
                return rectangle(data, terms, frame, carrier?);
            }
        }
        if step == 7 + usize::from(pole.is_some()) && err > 5e-5 {
            if err > 0.08 {
                return None;
            }
            return Product::split(&terms, &c[usize::from(pole.is_some())..], pole)?.recover(data, &z);
        }
        let (_, t) = data.border(&terms, &frame, &r, None, false)?;
        if step == 0
            && let Some(u) = factors(t).next()
            && t > u
            && t < 16 * u
        {
            carrier = Some(t);
        }
        face(&mut terms, t);
    }
    None
}

fn separated(data: &mut Data) -> Option<Expr> {
    let d = data.scales.len();
    let n = data.y.len();
    let floor = 0.025 * median(&data.y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !floor.is_normal() {
        return None;
    }
    let center = |v: &mut [f64]| {
        let avg = v.iter().sum::<f64>() / n as f64;
        for a in v {
            *a -= avg;
        }
    };
    let mut r: Vec<_> = data.y.iter().map(|y| (y.abs() + floor).ln()).collect();
    center(&mut r);
    let energy = dot(&r, &r);
    let shifts = (-15..=15).map(|i| i as f64 * 0.2).chain([-5., 5., -10., 10.]);
    let mut bank = Vec::with_capacity(d);
    for j in 0..d {
        let col = &data.columns[&axis(j)];
        let mut choices = Vec::new();
        for b in shifts.clone() {
            let mut v: Vec<_> = col.iter().map(|t| 0.5 * ((t + b).powi(2) + 0.0036).ln()).collect();
            center(&mut v);
            choices.push((b, dot(&v, &v), v));
        }
        bank.push(choices);
    }
    let mut chosen = vec![None::<usize>; d];
    let mut gains = vec![0.; d];
    for _ in 0..3 {
        let mut changed = false;
        for ((k, score), choices) in chosen.iter_mut().zip(&mut gains).zip(&bank) {
            if let Some(i) = *k {
                axpy(1., &choices[i].2, &mut r);
            }
            let mut high = 0.;
            let mut best = None;
            for (i, (_, size, v)) in choices.iter().enumerate() {
                let gain = 2. * dot(v, &r) - size;
                if gain > high {
                    best = Some(i);
                    high = gain;
                }
            }
            changed |= best != *k;
            *score = high;
            *k = best;
            if let Some(i) = best {
                axpy(-1., &choices[i].2, &mut r);
            }
        }
        if !changed {
            break;
        }
    }
    if dot(&r, &r) > 0.36 * energy {
        return None;
    }
    let (active, mut roots): (Vec<_>, Vec<_>) =
        chosen.into_iter().enumerate().filter(|(j, _)| gains[*j] > 0.03 * energy).filter_map(|(j, k)| Some((j, bank[j][k?].0))).unzip();
    drop(bank);
    if active.len() < 4 {
        return None;
    }
    let mut background: Vec<_> = std::iter::once(0).chain((0..d).map(axis)).collect();
    let mut load = vec![0];
    for j in (0..d).filter(|j| !active.contains(j)) {
        load.push(axis(j));
        for k in (0..=j).filter(|k| !active.contains(k)) {
            load.push(axis(j) + axis(k));
        }
    }
    if load.len() + background.len() + active.len() > (n / 3).min(60) {
        return None;
    }
    let mut deriv = vec![vec![0.; n]; active.len()];
    let mut product = vec![0.; n];
    let mut last = f64::INFINITY;
    for pass in 0..11 {
        product.fill(1.);
        for ((&j, b), grad) in active.iter().zip(&roots).zip(&mut deriv) {
            grad.copy_from_slice(&product);
            for (p, t) in product.iter_mut().zip(&data.columns[&axis(j)]) {
                *p *= t + b;
            }
        }
        let mut frame = Frame::new(data);
        for &t in &background {
            frame.add(data.columns[&t].clone())?;
        }
        for &t in &load {
            frame.add(times(data.column(t), &product))?;
        }
        let (coeff, r) = frame.fit(&data.y);
        let (trend, p) = coeff.split_at(background.len());
        let err = norm(&r);
        if err < 2e-14 {
            if data.found() {
                return None;
            }
            let trend: Vec<_> = trend.iter().map(|&v| if v.abs() < 1e-16 { 0. } else { v }).collect();
            return finish(data.x, data.raw, data.size, |num| {
                let gain = active.iter().fold(data.size, |v, &j| v / data.scales[j]);
                let product = Expr::product(active.iter().zip(&roots).map(|(&j, b)| Expr::sym(j) + num(b * data.scales[j])));
                data.expr(&load, p, gain, num) * product + data.expr(&background, &trend, data.size, num)
            });
        }
        let mut suffix = data.value(&load, p);
        for ((&j, b), grad) in active.iter().zip(&roots).zip(&deriv).rev() {
            frame.add(times(grad, &suffix))?;
            for (s, t) in suffix.iter_mut().zip(&data.columns[&axis(j)]) {
                *s *= t + b;
            }
        }
        let (delta, remainder) = frame.fit(&r);
        if pass >= 2 && err > 0.8 * last {
            let (gain, t) = data.border(&background, &frame, &remainder, None, false)?;
            if gain < 0.25 * err * err || background.len() >= d + 4 {
                return None;
            }
            background.push(t);
        }
        last = err;
        for (root, step) in roots.iter_mut().zip(delta.iter().rev()) {
            *root += step;
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    let size = norm(y);
    if !(4..=12).contains(&d) || y.len() < 96 || !size.is_normal() {
        return None;
    }
    let mut scales = x.col_norms();
    let mut columns = FxHashMap::default();
    columns.insert(0, vec![1.; y.len()]);
    for (j, scale) in scales.iter_mut().enumerate() {
        *scale /= (y.len() as f64).sqrt();
        if !scale.is_normal() {
            return None;
        }
        columns.insert(axis(j), x.col_iter(j).map(|v| v / *scale).collect());
    }
    let mut data = Data { x, raw: y, y: y.iter().map(|v| v / size).collect(), size, scales, columns, rehearsal: Some(Cell::new(false)) };
    let found = |data: &Data| data.rehearsal.as_ref().is_some_and(Cell::get);
    separated(&mut data);
    if !found(&data) {
        jets(&mut data);
    }
    if !found(&data) {
        return None;
    }
    data.rehearsal = None;
    separated(&mut data).or_else(|| jets(&mut data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, formula: &str) {
        let draw = |seed, width: f64| {
            let mut x = Mat::from_vec(347, d, Generator::new(seed).uniform_vec(-width, width, d * 347));
            for row in x.as_mut_slice().chunks_exact_mut(d) {
                for j in 1..d {
                    row[j] += 0.38 * row[0];
                }
            }
            x
        };
        let truth = parse(formula).unwrap();
        let train = draw(731, 1.8);
        let mut y = Columns::new(&train).eval(&truth);
        let found = propose(&train, &y).unwrap();
        let test = Columns::new(&draw(482, 3.2));
        assert!(fvu(&test.eval(&found), &test.eval(&truth)).unwrap() < 1e-21, "{found}");
        y[62] += 0.4;
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn shifted_face_larger_than_the_table() {
        transfer(10, "-2.37*(x6-0.8)*(x0+1.4)*(x8+0.27)*(x1-0.71)*(x5+1.06)*(x3-0.56)*(x9+0.81)*(x4-0.14)*(x7+1.33)+0.003*x2");
    }

    #[test]
    fn weak_lower_faces_and_a_pole() {
        transfer(7, "((x4+0.21)*(x2-0.3)*(x6+0.7)*(x1+1.1)+0.014*x0*x5)/(x3-0.48)");
    }

    #[test]
    fn signed_load_and_weak_interaction() {
        transfer(8, "(1.7+x4)*(1.3-x2)*(0.7+x0*x5)*(x3-0.18)*(x1+1.5)*(x6-0.7)+0.01*x4*x2");
    }

    #[test]
    fn sparse_product_tangent_and_disconnected_load() {
        transfer(8, "(3*x2*x2+1.5*x2-0.2)*(x4+0.31*x4*x6+0.06*x5+0.02*x3*x0)*(1.3+x1*0.03)+0.01*x7");
        transfer(8, "(1.2*x6**4-0.71*x6*x6+0.24*x6+1.2)*(0.7*x5+1.4*x1*x5+x2*x4*x7+1.3)/(x3+4.0)");
    }
}
