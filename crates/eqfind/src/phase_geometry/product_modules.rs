use rustc_hash::FxHashSet;

use super::{Columns, Expr, Mat, axpy, dot, fvu, median, norm, spectrum};

mod divisor;

type Term = u64;

fn axis(j: usize) -> Term {
    1 << (4 * j)
}

fn degree(t: Term, j: usize) -> usize {
    ((t >> (4 * j)) & 15) as usize
}

fn axes(mut t: Term) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if t == 0 {
            return None;
        }
        let j = t.trailing_zeros() as usize / 4;
        t -= axis(j);
        Some(j)
    })
}

#[derive(Default)]
struct Span {
    q: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
}

impl Span {
    fn add(&mut self, mut v: Vec<f64>) -> Option<()> {
        let size = norm(&v);
        let mut col = vec![0.; self.q.len() + 1];
        for _ in 0..2 {
            for (q, c) in self.q.iter().zip(&mut col) {
                let a = dot(q, &v);
                axpy(-a, q, &mut v);
                *c += a;
            }
        }
        let s = norm(&v);
        if !s.is_normal() || s < 1e-10 * size {
            return None;
        }
        col[self.q.len()] = s;
        for b in &mut v {
            *b /= s;
        }
        self.q.push(v);
        self.r.push(col);
        Some(())
    }

    fn remove(&self, v: &mut [f64]) {
        for q in &self.q {
            axpy(-dot(v, q), q, v);
        }
    }

    fn coefficients(&self, y: &[f64]) -> Vec<f64> {
        let mut c: Vec<_> = self.q.iter().map(|q| dot(y, q)).collect();
        for (i, col) in self.r.iter().enumerate().rev() {
            c[i] /= col[i];
            axpy(-c[i], &col[..i], &mut c[..i]);
        }
        c
    }
}

#[derive(Clone, Copy)]
enum Fiber {
    Power,
    Harmonic(usize, f64),
    Exponential(usize, f64),
    Turn(usize, f64, f64),
}

impl Fiber {
    fn slot(self) -> Option<usize> {
        match self {
            Self::Power => None,
            Self::Harmonic(j, _) | Self::Exponential(j, _) | Self::Turn(j, _, _) => Some(j),
        }
    }

    fn allows(self, t: Term) -> bool {
        match self {
            Self::Power => true,
            Self::Harmonic(j, _) => degree(t, j) <= 2,
            Self::Exponential(j, _) | Self::Turn(j, _, _) => degree(t, j) <= 1,
        }
    }
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scales: Vec<f64>,
    cols: Vec<Vec<f64>>,
    target: Vec<f64>,
    size: f64,
}

struct Chart<'a> {
    data: &'a Data<'a>,
    fiber: Fiber,
    first: Vec<f64>,
    second: Vec<f64>,
}

impl<'a> Chart<'a> {
    fn new(data: &'a Data<'a>, fiber: Fiber) -> Self {
        let mut first = Vec::new();
        let mut second = Vec::new();
        match fiber {
            Fiber::Harmonic(j, w) => (first, second) = data.cols[j].iter().map(|x| (w * x).sin_cos()).unzip(),
            Fiber::Exponential(j, w) => first = data.cols[j].iter().map(|x| (w * x).exp()).collect(),
            Fiber::Turn(j, w, c) => first = data.cols[j].iter().map(|x| (w * (x - c)).atan()).collect(),
            Fiber::Power => {}
        }
        Self { data, fiber, first, second }
    }

    fn column(&self, mut t: Term) -> Vec<f64> {
        let mut value = vec![1.; self.data.y.len()];
        if let Some(j) = self.fiber.slot() {
            let k = degree(t, j);
            if k != 0 {
                value.copy_from_slice(if k == 1 { &self.first } else { &self.second });
                t -= k as Term * axis(j);
            }
        }
        for j in axes(t) {
            for (v, x) in value.iter_mut().zip(&self.data.cols[j]) {
                *v *= x;
            }
        }
        value
    }

    fn fit(&self, terms: &[Term]) -> Option<(Span, Vec<f64>, Vec<f64>)> {
        let mut span = Span::default();
        for &t in terms {
            span.add(self.column(t))?;
        }
        let y = &self.data.target;
        let mut c = span.coefficients(y);
        let mut residual = y.clone();
        for (&t, &v) in terms.iter().zip(&c) {
            axpy(-v, &self.column(t), &mut residual);
        }
        let correction = span.coefficients(&residual);
        axpy(1., &correction, &mut c);
        span.remove(&mut residual);
        Some((span, c, residual))
    }

    fn tangent(&self, terms: &[Term], c: &[f64], span: &mut Span) -> Option<()> {
        let j = self.fiber.slot()?;
        let mut g = vec![0.; self.data.y.len()];
        let mut h = vec![0.; g.len()];
        for (&t, &a) in terms.iter().zip(c) {
            let k = degree(t, j);
            if k != 0 {
                axpy(a, &self.column(t - k as Term * axis(j)), if k == 1 { &mut g } else { &mut h });
            }
        }
        for (i, &x) in self.data.cols[j].iter().enumerate() {
            match self.fiber {
                Fiber::Turn(_, w, b) => {
                    let a = g[i] / (1. + (w * (x - b)).powi(2));
                    g[i] = a * (x - b);
                    h[i] = -a * w;
                }
                Fiber::Harmonic(_, _) => g[i] = x * (g[i] * self.second[i] - h[i] * self.first[i]),
                Fiber::Exponential(..) => g[i] *= x * self.first[i],
                Fiber::Power => unreachable!(),
            }
        }
        span.add(g)?;
        if matches!(self.fiber, Fiber::Turn(..)) {
            span.add(h)?;
        }
        Some(())
    }

    fn replay(&self, terms: &[Term], c: &[f64]) -> Option<Expr> {
        self.checked(|tol| self.render(terms, c, tol))
    }

    fn render(&self, terms: &[Term], c: &[f64], tol: f64) -> Expr {
        let data = self.data;
        let mut parts = [Vec::new(), Vec::new(), Vec::new()];
        for (&term, &a) in terms.iter().zip(c) {
            let mut t = term;
            let mut k = 0;
            if let Some(j) = self.fiber.slot() {
                k = degree(t, j);
                t -= k as Term * axis(j);
            }
            parts[k].push((t, axes(t).fold(a * data.size, |v, j| v / data.scales[j])));
        }
        let tol = tol * data.size;
        let base = polynomial(&parts[0], tol);
        match self.fiber {
            Fiber::Power => base,
            Fiber::Harmonic(j, w) => {
                let phase = Expr::float(w / data.scales[j]) * Expr::sym(j);
                base + polynomial(&parts[1], tol) * phase.clone().sin() + polynomial(&parts[2], tol) * phase.cos()
            }
            Fiber::Exponential(j, w) => {
                let arg = Expr::float(w / data.scales[j]) * Expr::sym(j);
                base + polynomial(&parts[1], tol) * arg.exp()
            }
            Fiber::Turn(j, w, b) => {
                let arg = Expr::float(w / data.scales[j]) * Expr::sym(j) - Expr::float(w * b);
                base + polynomial(&parts[1], tol) * arg.atan()
            }
        }
    }

    fn checked(&self, build: impl Fn(f64) -> Expr) -> Option<Expr> {
        let data = self.data;
        let cols = Columns::new(data.x);
        let floor = median(&data.y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
        for tol in [1e-15 / (data.y.len() as f64).sqrt(), 0.] {
            let law = build(tol);
            if let Some(p) = super::predict(&law, &cols)
                && fvu(&p, data.y).is_some_and(|e| e <= 1e-22)
                && p.iter().zip(data.y).all(|(a, b)| (a - b).abs() <= 1e-10 * b.abs() + 1e-12 * floor)
            {
                return Some(law);
            }
        }
        None
    }
}

fn polynomial(terms: &[(Term, f64)], tol: f64) -> Expr {
    fn horner(v: &mut [(Term, f64)], cutoff: f64) -> Expr {
        let mut count = [0; 16];
        for &(t, _) in v.iter() {
            for j in axes(t) {
                count[j] += 1;
            }
        }
        let Some((j, _)) = count.iter().enumerate().filter(|(_, n)| **n > 0).max_by_key(|(_, n)| **n) else {
            return v.first().map_or_else(Expr::zero, |p| Expr::float(p.1));
        };
        if cutoff > 0. && v.len() >= 12 {
            let &(lead, peak) = v.iter().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
            for (k, &freq) in count.iter().enumerate() {
                if 4 * freq < v.len() || degree(lead, k) != 0 || v.iter().any(|&(t, _)| degree(t, k) > 1) {
                    continue;
                }
                let Some(&(_, pair)) = v.iter().find(|p| p.0 == lead + axis(k)) else { continue };
                let ratio = pair / peak;
                let mut n = 0;
                for i in 0..v.len() {
                    if degree(v[i].0, k) == 0 {
                        v.swap(i, n);
                        n += 1;
                    }
                }
                let (base, high) = v.split_at_mut(n);
                let mut matched = 0;
                for i in 0..base.len() {
                    let (t, a) = base[i];
                    if let Some(h) = high[matched..].iter().position(|p| p.0 == t + axis(k) && (p.1 - ratio * a).abs() < 4. * cutoff) {
                        high.swap(matched + h, matched);
                        base.swap(i, matched);
                        matched += 1;
                    }
                }
                if 4 * matched >= base.len() + high.len() {
                    let (load, rest) = base.split_at_mut(matched);
                    return (Expr::one() + Expr::float(ratio) * Expr::sym(k)) * horner(load, cutoff)
                        + horner(rest, cutoff)
                        + horner(&mut high[matched..], cutoff);
                }
            }
        }
        let mut k = 0;
        for i in 0..v.len() {
            if degree(v[i].0, j) != 0 {
                v[i].0 -= axis(j);
                v.swap(i, k);
                k += 1;
            }
        }
        let (a, b) = v.split_at_mut(k);
        Expr::sym(j) * horner(a, cutoff) + horner(b, cutoff)
    }
    let mut v: Vec<_> = terms.iter().copied().filter(|(_, c)| c.abs() > tol).collect();
    horner(&mut v, tol)
}

struct Candidate {
    term: Term,
    energy: f64,
    minimum: f64,
}

#[derive(Default)]
struct Border {
    terms: FxHashSet<Term>,
    candidates: Vec<Candidate>,
    columns: Vec<f64>,
}

impl Border {
    fn insert(&mut self, chart: &Chart, span: &Span, term: Term) {
        if !chart.fiber.allows(term) || !self.terms.insert(term) {
            return;
        }
        let v = chart.column(term);
        let total = dot(&v, &v);
        let energy = span.q.iter().fold(total, |e, q| e - dot(&v, q).powi(2));
        let minimum = 1e-10 * total;
        if energy > minimum {
            self.candidates.push(Candidate { term, energy, minimum });
            self.columns.extend(v);
        }
    }

    fn project(&mut self, v: &[f64]) -> Vec<f64> {
        let columns = Mat::from_vec(self.candidates.len(), v.len(), std::mem::take(&mut self.columns));
        let p = columns.matvec(v);
        self.columns = columns.into_vec();
        p
    }

    fn extend(&mut self, chart: &Chart, span: &Span, t: Term) {
        if axes(t).count() < 10 {
            for j in 0..chart.data.cols.len() {
                self.insert(chart, span, t + axis(j));
            }
        }
        for j in axes(t) {
            self.insert(chart, span, t - axis(j));
        }
    }

    fn new(chart: &Chart, span: &Span, terms: &[Term]) -> Self {
        let mut border = Self::default();
        border.terms.extend(terms);
        border.insert(chart, span, 0);
        for j in 0..chart.data.cols.len() {
            let a = axis(j);
            border.insert(chart, span, a);
            for k in 0..=j {
                let b = a + axis(k);
                border.insert(chart, span, b);
                if terms.len() < 100 {
                    for h in 0..=k {
                        border.insert(chart, span, b + axis(h));
                    }
                }
            }
        }
        if terms.len() < 100 {
            for &t in terms {
                border.extend(chart, span, t);
            }
        }
        border
    }

    fn grow(&mut self, chart: &Chart, span: &mut Span, terms: &mut Vec<Term>, r: &mut [f64]) -> Option<()> {
        let n = r.len();
        let mut best = 0.;
        let mut index = None;
        let p = self.project(r);
        for (i, (a, p)) in self.candidates.iter().zip(p).enumerate() {
            let gain = p.powi(2) / a.energy;
            if gain > best {
                best = gain;
                index = Some(i);
            }
        }
        let index = index?;
        let a = self.candidates.swap_remove(index);
        let last = self.candidates.len() * n;
        let v = self.columns[index * n..(index + 1) * n].to_vec();
        self.columns.copy_within(last.., index * n);
        self.columns.truncate(last);
        span.add(v)?;
        let q = span.q.last()?;
        axpy(-dot(q, r), q, r);
        let p = self.project(q);
        let mut kept = 0;
        for (i, p) in p.into_iter().enumerate() {
            let a = &mut self.candidates[i];
            a.energy -= p * p;
            if a.energy > a.minimum {
                if kept != i {
                    self.candidates.swap(kept, i);
                    self.columns.copy_within(i * n..(i + 1) * n, kept * n);
                }
                kept += 1;
            }
        }
        self.candidates.truncate(kept);
        self.columns.truncate(kept * n);
        terms.push(a.term);
        self.extend(chart, span, a.term);
        Some(())
    }
}

fn tile(data: &Data, terms: &[Term], c: &[f64], error: f64) -> Option<Vec<Term>> {
    let threshold = 2. * error / (data.y.len() as f64).sqrt();
    let mut mask = 0;
    for j in 0..data.cols.len() {
        if terms.iter().any(|&t| degree(t, j) > 1) {
            continue;
        }
        let (mut aa, mut ab, mut bb) = (0., 0., 0.);
        let mut pairs = 0;
        for (&t, &v) in terms.iter().zip(c) {
            if degree(t, j) == 0 {
                aa += v * v;
            } else {
                bb += v * v;
                if let Some(i) = terms.iter().position(|&s| s == t - axis(j)) {
                    ab += v * c[i];
                    pairs += 1;
                }
            }
        }
        if pairs >= 3 && aa.min(bb) > threshold * threshold && ab * ab > 0.8 * aa * bb {
            mask |= axis(j);
        }
    }
    if mask.count_ones() < 3 {
        return None;
    }
    let mut lifted = vec![0];
    for (&t, &a) in terms.iter().zip(c) {
        if a.abs() <= threshold {
            continue;
        }
        add_face(&mut lifted, (t & !mask) | mask, data.y.len() / 2)?;
    }
    (lifted.len() > terms.len()).then_some(lifted)
}

fn analytic(chart: &Chart, terms: &[Term], c: &[f64]) -> Option<Fiber> {
    let data = chart.data;
    let j = (0..data.cols.len()).max_by_key(|&j| terms.iter().map(|&t| degree(t, j)).max())?;
    if !terms.iter().any(|&t| degree(t, j) >= 4) {
        return None;
    }
    let other: Vec<_> = terms.iter().copied().filter(|&t| degree(t, j) == 0).collect();
    let (span, _, r) = chart.fit(&other)?;
    let x = &data.cols[j];
    let tilt = x.iter().zip(&r).map(|(x, r)| x * r * r).sum::<f64>() / dot(&r, &r);
    if tilt.abs() > 1.4 {
        return Some(Fiber::Exponential(j, 2. * tilt.signum()));
    }
    let mut order: Vec<_> = (0..x.len()).collect();
    order.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut sums = vec![0.; span.q.len()];
    let mut sum = 0.;
    let mut best = 0.65 * dot(&r, &r);
    let mut center = None;
    for (k, pair) in order.windows(2).enumerate() {
        let i = pair[0];
        sum += r[i];
        for (s, q) in sums.iter_mut().zip(&span.q) {
            *s += q[i];
        }
        let size = (k + 1) as f64 - dot(&sums, &sums);
        if k >= 5 && k + 6 < x.len() && x[i] < x[pair[1]] && size > 1e-6 && sum * sum > best * size {
            best = sum * sum / size;
            center = Some(0.5 * (x[i] + x[pair[1]]));
        }
    }
    if let Some(b) = center {
        return Some(Fiber::Turn(j, 10., b));
    }
    let mut power = 0.;
    let mut cross = 0.;
    for (&t, &a) in terms.iter().zip(c) {
        if degree(t, j) == 1
            && let Some(i) = terms.iter().position(|&s| s == t + 2 * axis(j))
        {
            power += a * a;
            cross += a * c[i];
        }
    }
    let w = (-6. * cross / power).sqrt();
    (0.05..4.).contains(&w).then_some(Fiber::Harmonic(j, w))
}

fn refine(data: &Data, mut fiber: Fiber, mut terms: Vec<Term>) -> Option<Expr> {
    if let Fiber::Exponential(j, _) = fiber {
        let mut seen = FxHashSet::default();
        terms.retain_mut(|t| {
            *t -= degree(*t, j).saturating_sub(1) as Term * axis(j);
            seen.insert(*t)
        });
    } else {
        terms.retain(|&t| fiber.allows(t));
    }
    let mut last = f64::INFINITY;
    for _ in 0..8 {
        for iteration in 0..10 {
            let chart = Chart::new(data, fiber);
            let (mut span, c, mut r) = chart.fit(&terms)?;
            let err = norm(&r);
            if err < 5e-16
                && let Some(law) = chart.replay(&terms, &c)
            {
                return Some(law);
            }
            chart.tangent(&terms, &c, &mut span)?;
            let delta = span.coefficients(&r);
            let d = &delta[terms.len()..];
            if iteration < 9 && norm(d) > 2e-15 {
                fiber = match fiber {
                    Fiber::Turn(j, w, b) => Fiber::Turn(j, w + d[0].clamp(-0.5 * w, w), b + d[1]),
                    Fiber::Harmonic(j, w) => Fiber::Harmonic(j, w + d[0].clamp(-0.5 * w, w)),
                    Fiber::Exponential(j, w) => Fiber::Exponential(j, w + d[0].clamp(-0.5 * w.abs(), 0.5 * w.abs())),
                    Fiber::Power => unreachable!(),
                };
                continue;
            }
            if err > 0.8 * last || terms.len() + 14 > data.y.len() / 2 {
                return None;
            }
            last = err;
            span.remove(&mut r);
            if norm(&r) < 1e-15 {
                return chart.replay(&terms, &c);
            }
            let mut border = Border::new(&chart, &span, &terms);
            for _ in 0..12 {
                if norm(&r) < 1e-15 {
                    break;
                }
                border.grow(&chart, &mut span, &mut terms, &mut r)?;
            }
            break;
        }
    }
    None
}

fn panel<'a>(x: &'a Mat, y: &'a [f64]) -> Option<Data<'a>> {
    let n = y.len();
    let d = x.cols();
    if !(4..=12).contains(&d) || n < 128 {
        return None;
    }
    let size = norm(y);
    let mut scales = x.col_norms();
    for s in &mut scales {
        *s /= (n as f64).sqrt();
    }
    if !size.is_normal() || scales.iter().any(|s| !s.is_normal()) {
        return None;
    }
    let cols = scales.iter().enumerate().map(|(j, &s)| x.col_iter(j).map(|v| v / s).collect()).collect();
    Some(Data { x, y, scales, cols, target: y.iter().map(|v| v / size).collect(), size })
}

fn add_face(terms: &mut Vec<Term>, t: Term, limit: usize) -> Option<()> {
    if !terms.contains(&t) {
        if terms.len() >= limit {
            return None;
        }
        terms.push(t);
        for j in axes(t) {
            add_face(terms, t - axis(j), limit)?;
        }
    }
    Some(())
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    let data = panel(x, y)?;
    let chart = Chart::new(&data, Fiber::Power);
    let mut span = Span::default();
    let mut terms = Vec::new();
    let mut r = data.target.clone();
    let mut border = Border::new(&chart, &span, &terms);
    for _ in 0..6 {
        border.grow(&chart, &mut span, &mut terms, &mut r)?;
    }
    let carrier = terms[0];
    let size = norm(&r);
    if carrier == 0 || !(1e-8..=0.5).contains(&size) || !axes(carrier).all(|j| degree(terms[1], j) >= degree(carrier, j)) {
        return None;
    }
    for (v, m) in r.iter_mut().zip(chart.column(carrier)) {
        *v *= m.signum();
    }
    let (j, peak) = data
        .cols
        .iter()
        .enumerate()
        .filter(|(j, _)| degree(terms[1], *j) == 0)
        .filter_map(|(j, x)| Some((j, spectrum::strongest_real::<1024>(0.5, 6, x.iter().zip(&r).map(|(&x, &v)| (x, v)))?)))
        .max_by(|a, b| a.1.strength.total_cmp(&b.1.strength))?;
    if peak.strength < 0.25 * size / (y.len() as f64).sqrt() {
        return None;
    }
    let mut basis = Vec::new();
    add_face(&mut basis, terms[1] + 2 * axis(j), y.len() / 3)?;
    for k in 0..x.cols() {
        if !basis.contains(&axis(k)) {
            basis.push(axis(k));
        }
    }
    let mut w = peak.rate.abs();
    for pass in 0..9 {
        let harmonic = Chart::new(&data, Fiber::Harmonic(j, w));
        let (mut span, c, r) = harmonic.fit(&basis)?;
        harmonic.tangent(&basis, &c, &mut span)?;
        let step = span.coefficients(&r)[basis.len()];
        if step.abs() < 1e-11 || pass == 8 {
            return (norm(&r) < 2e-4).then(|| harmonic.render(&basis, &c, 0.));
        }
        w += step;
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    let data = panel(x, y)?;
    let chart = Chart::new(&data, Fiber::Power);
    let mut terms = Vec::new();
    let mut span = Span::default();
    let mut r = data.target.clone();
    let avg = r.iter().sum::<f64>() / n as f64;
    let variation = r.iter().map(|v| (v - avg).powi(2)).sum::<f64>().sqrt();
    if variation < 1e-12 {
        return None;
    }
    let mut border = Border::new(&chart, &span, &terms);
    let mut last = f64::INFINITY;
    for step in 1..=96 {
        if terms.len() >= n / 2 {
            return None;
        }
        border.grow(&chart, &mut span, &mut terms, &mut r)?;
        let err = norm(&r);
        if err < 2e-15 {
            let (_, c, _) = chart.fit(&terms)?;
            return chart.replay(&terms, &c);
        }
        let spike = |v: &[f64], size: f64| v.iter().any(|a| a.abs() > 0.65 * size);
        if (step == 4 && spike(&data.target, 1.) || step == 8 && spike(&r, err))
            && let Some(law) = divisor::propose(&chart, &terms, step == 4)
        {
            return Some(law);
        }
        if (step == 4 && err > 0.35 * variation) || (step == 12 && err > 0.12 * variation) || (step == 20 && err > 0.06 * variation) {
            return None;
        }
        if step == 36 {
            if err > 0.03 * variation {
                return None;
            }
            let c = span.coefficients(&data.target);
            if err <= 0.005 * variation
                && let Some(fiber) = analytic(&chart, &terms, &c)
                && let Some(law) = refine(&data, fiber, terms.clone())
            {
                return Some(law);
            }
            if let Some(lifted) = tile(&data, &terms, &c, err)
                && let Some((new_span, coeff, residual)) = chart.fit(&lifted)
                && norm(&residual) < 0.35 * err
            {
                if norm(&residual) < 2e-15 {
                    return chart.replay(&lifted, &coeff);
                }
                terms = lifted;
                span = new_span;
                r = residual;
                border = Border::new(&chart, &span, &terms);
            } else if err > 0.005 * variation {
                return None;
            }
        }
        if step >= 36 && step % 12 == 0 {
            if err > 0.65 * last {
                return None;
            }
            last = err;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, formula: &str) {
        let draw = |seed, radius: f64| {
            let mut x = Mat::from_vec(377, d, Generator::new(seed).uniform_vec(-radius, radius, 377 * d));
            for row in x.as_mut_slice().chunks_exact_mut(d) {
                for j in 1..d {
                    row[j] += 0.21 * row[0];
                }
            }
            x
        };
        let truth = parse(formula).unwrap();
        let x = draw(149, 1.65);
        let mut y = Columns::new(&x).eval(&truth);
        let found = propose(&x, &y).unwrap();
        let wider = Columns::new(&draw(529, 2.85));
        assert!(fvu(&wider.eval(&found), &wider.eval(&truth)).unwrap() < 1e-21, "{found}");
        y[85] += 0.12;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn overlapping_products_and_small_disconnected_terms() {
        transfer(9, "(x8-0.18)*(x1+0.07)*(8+x4*x7+0.82*x2*x2+0.4*x0*x6*x7)*(1-0.12*x3)+0.002*x5*(x1-3)");
    }

    #[test]
    fn rank_lift_reaches_beyond_the_sparse_term_budget() {
        transfer(10, "(1+0.12*x3)*(1-0.09*x0)*(1+0.19*x8)*(1+0.043*x9)*(x5*x1+0.22*x5-0.11*x1+0.41+0.08*x7*x2+0.07*x7+0.02*x2+0.035*x4)+0.003*x6");
    }

    #[test]
    fn shared_harmonic_channel() {
        transfer(7, "(x0-0.63)*(1+0.019*x6)*(11*x2-0.13*x3*x4+0.017*x1+0.39*sin(0.82*x5+0.37))");
    }

    #[test]
    fn saturated_turn_below_polynomial_trend() {
        transfer(8, "(3-0.053*x4)*(x0*x0-0.14*x3*x6+0.018*x2)*(2.1+0.075*x5)+0.0017*atan(21*x1+4.3)-0.000002*x7");
    }

    #[test]
    fn oblique_pole_on_a_polynomial_background() {
        transfer(6, "3*x5*x1-1.6*x4*x2+0.7*x5+0.02*x3*x4+0.013*(x0-0.8)/(x2+0.17*x4+0.2)");
    }

    #[test]
    fn directed_exponential_coefficient() {
        transfer(8, "(x3-0.18)*(9*x0+0.36*x1*x5-0.042*x2)+0.006*(x4+0.43*x6)*exp(-3.2*x7)");
    }

    #[test]
    fn prediction_recovers_modulated_frequency_beyond_the_taylor_chart() {
        let sample = |seed| Mat::from_vec(305, 7, Generator::new(seed).uniform_vec(-1.9, 1.9, 7 * 305));
        let truth = parse("x0*x5*(5+0.9*x2)*(1+0.077*cos(93.7*x3-0.8))+0.006*x4+0.00002*x1*x6").unwrap();
        let train = sample(881);
        let y = Columns::new(&train).eval(&truth);
        let law = predict(&train, &y).unwrap();
        let independent = Columns::new(&sample(103));
        assert!(fvu(&independent.eval(&law), &independent.eval(&truth)).unwrap() < 1e-8);
        assert!(propose(&train, &y).is_none());
    }
}
