use super::{Columns, Expr, Mat, axpy, dot, fvu, max_abs, median, norm, predict, qr, solve, spectrum};
use eqfind_core::linalg::mean;

#[derive(Clone, Copy)]
enum Section {
    Jet(usize),
    Growth(f64),
    Oscillation(f64),
    Pole(f64),
}

impl Section {
    fn width(self) -> usize {
        match self {
            Self::Jet(n) => n,
            Self::Oscillation(_) => 2,
            _ => 1,
        }
    }

    fn evaluate(self, x: f64, out: &mut [f64], c: &[f64]) -> Option<f64> {
        match self {
            Self::Jet(n) => {
                let mut v = x;
                for t in &mut out[..n] {
                    *t = v;
                    v *= x;
                }
                None
            }
            Self::Growth(k) => {
                out[0] = (k * x).exp();
                Some(c[0] * x * out[0])
            }
            Self::Oscillation(k) => {
                (out[0], out[1]) = (k * x).sin_cos();
                Some(x * (c[0] * out[1] - c[1] * out[0]))
            }
            Self::Pole(h) => {
                out[0] = (x - h).recip();
                Some(c[0] * out[0].powi(2))
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Angle {
    Linear(f64),
    Reciprocal(f64, f64),
    Root(f64, f64),
}

impl Angle {
    fn width(self) -> usize {
        if matches!(self, Self::Linear(_)) { 1 } else { 2 }
    }

    fn eval(self, x: f64, grad: &mut [f64]) -> f64 {
        match self {
            Self::Linear(w) => {
                grad[0] = x;
                w * x
            }
            Self::Reciprocal(w, h) => {
                grad[0] = (x - h).recip();
                grad[1] = w * grad[0].powi(2);
                w * grad[0]
            }
            Self::Root(w, h) => {
                let s = (1. + h * x).sqrt();
                grad[0] = 2. * x / (1. + s);
                grad[1] = -0.25 * w * grad[0] * grad[0] / s;
                w * grad[0]
            }
        }
    }
}

#[derive(Clone)]
struct Model {
    trend: Vec<Section>,
    phase: Vec<Angle>,
}

struct Fit {
    c: Vec<f64>,
    err: Vec<f64>,
    loss: f64,
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    spread: f64,
    widths: Vec<f64>,
}

impl Model {
    fn linear(&self) -> usize {
        3 + self.trend.iter().map(|t| t.width()).sum::<usize>()
    }

    fn row(&self, x: &[f64], c: &[f64], jac: &mut [f64]) {
        let n = c.len();
        let (a, deriv) = jac.split_at_mut(n);
        a[0] = 1.;
        let (mut j, mut k) = (1, 0);
        for (&section, &v) in self.trend.iter().zip(x) {
            if let Some(g) = section.evaluate(v, &mut a[j..], &c[j..]) {
                deriv[k] = g;
                k += 1;
            }
            j += section.width();
        }
        let start = k;
        let mut angle = 0.;
        for (&term, &v) in self.phase.iter().zip(x) {
            angle += term.eval(v, &mut deriv[k..]);
            k += term.width();
        }
        let (s, t) = angle.sin_cos();
        a[j] = s;
        a[j + 1] = t;
        for g in &mut deriv[start..] {
            *g *= c[j] * t - c[j + 1] * s;
        }
    }

    fn update(&mut self, step: &[f64]) {
        let mut k = 0;
        for section in &mut self.trend {
            match section {
                Section::Jet(_) => continue,
                Section::Growth(w) | Section::Oscillation(w) | Section::Pole(w) => *w += step[k],
            }
            k += 1;
        }
        for angle in &mut self.phase {
            match angle {
                Angle::Linear(w) => *w += step[k],
                Angle::Root(w, h) | Angle::Reciprocal(w, h) => {
                    *w += step[k];
                    *h += step[k + 1];
                }
            }
            k += angle.width();
        }
    }

    fn fit(&mut self, data: &Panel<'_>, rows: &[usize]) -> Option<Fit> {
        let n = self.linear();
        let m = self.trend.iter().filter(|t| !matches!(t, Section::Jet(_))).count() + self.phase.iter().map(|p| p.width()).sum::<usize>();
        let mut a = Mat::zeros(rows.len(), n);
        let mut jac = Mat::zeros(rows.len(), n + m);
        let y: Vec<_> = rows.iter().map(|&i| data.y[i]).collect();
        let floor = 32. * f64::EPSILON * norm(&y);
        let mut c = vec![0.; n];
        let mut err = vec![0.; rows.len()];
        let mut last = f64::INFINITY;
        for step in 0..16 {
            for (i, &r) in rows.iter().enumerate() {
                self.row(data.x.row(r), &c, jac.row_mut(i));
                a.row_mut(i).copy_from_slice(&jac.row(i)[..n]);
            }
            c = solve(&mut a, &y)?;
            for (i, &r) in rows.iter().enumerate() {
                self.row(data.x.row(r), &c, jac.row_mut(i));
                err[i] = y[i] - dot(&jac.row(i)[..n], &c);
            }
            let loss = norm(&err);
            if loss > 2. * last && loss > floor {
                return None;
            }
            if loss <= floor || step == 15 || (last - loss).abs() < 1e-10 * loss {
                return Some(Fit { c, err, loss });
            }
            last = loss;
            let delta = solve(&mut jac, &err)?;
            self.update(&delta[n..]);
        }
        None
    }

    fn offset(&self, j: usize) -> usize {
        1 + self.trend[..j].iter().map(|t| t.width()).sum::<usize>()
    }

    fn expression(&self, c: &[f64]) -> Expr {
        let x = Expr::sym;
        let num = Expr::float;
        let phase = Expr::sum(self.phase.iter().enumerate().map(|(i, &t)| match t {
            Angle::Linear(w) => {
                if w.abs() < 1e-13 {
                    Expr::zero()
                } else {
                    num(w) * x(i)
                }
            }
            Angle::Reciprocal(w, h) => num(w) / (x(i) - num(h)),
            Angle::Root(w, h) => num(2. * w) * x(i) / (Expr::one() + (Expr::one() + num(h) * x(i)).sqrt()),
        }));
        let mut law = num(c[0]);
        let mut j = 1;
        for (i, &section) in self.trend.iter().enumerate() {
            let z = x(i);
            let term = match section {
                Section::Jet(n) => Expr::sum((0..n).map(|p| num(c[j + p]) * z.powi((p + 1) as i64))),
                Section::Growth(w) => num(c[j]) * (num(w) * z).exp(),
                Section::Pole(h) => num(c[j]) / (z - num(h)),
                Section::Oscillation(w) => {
                    let t = num(w) * z;
                    num(c[j]) * t.sin() + num(c[j + 1]) * t.cos()
                }
            };
            law = law + term;
            j += section.width();
        }
        law + num(c[j]) * phase.sin() + num(c[j + 1]) * phase.cos()
    }
}

fn pole(data: &Panel<'_>, rows: &[usize], fit: &Fit) -> Option<(usize, f64)> {
    let r = &fit.err;
    let lo = (0..r.len()).min_by(|&i, &j| r[i].total_cmp(&r[j]))?;
    let hi = (0..r.len()).max_by(|&i, &j| r[i].total_cmp(&r[j]))?;
    if r[hi] - r[lo] < 0.55 * fit.loss {
        return None;
    }
    let mut best = 0.5;
    let mut pick = None;
    for (j, &width) in data.widths.iter().enumerate() {
        let h = (data.x[(rows[hi], j)] * r[hi] - data.x[(rows[lo], j)] * r[lo]) / (r[hi] - r[lo]);
        let score = rows.iter().zip(r).map(|(&i, v)| ((data.x[(i, j)] - h) * v).powi(2)).sum::<f64>().sqrt() / (fit.loss * width);
        if score < best {
            best = score;
            pick = Some((j, h));
        }
    }
    pick
}

fn rate(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.25 * a.abs()
}

impl Panel<'_> {
    fn recover(&self, mut model: Model, rows: &[usize]) -> Option<Expr> {
        let mut fit = model.fit(self, rows)?;
        if let Some((j, h)) = pole(self, rows, &fit) {
            let mut trial = model.clone();
            trial.trend[j] = Section::Pole(h);
            if let Some(f) = trial.fit(self, rows)
                && f.loss < 0.4 * fit.loss
            {
                fit = f;
                model = trial;
            }
        }
        for (j, &width) in self.widths.iter().enumerate() {
            if !matches!(model.trend[j], Section::Jet(5)) {
                continue;
            }
            let c = &fit.c[model.offset(j)..];
            let k = 2. * c[1] / c[0];
            if !rate(k, 3. * c[2] / c[1]) || !(0.001..3.).contains(&(k * width).abs()) {
                continue;
            }
            let mut trial = model.clone();
            trial.trend[j] = Section::Growth(k);
            if let Some(f) = trial.fit(self, rows)
                && f.loss < 0.5 * fit.loss
            {
                model = trial;
                fit = f;
            }
        }
        for (j, &width) in self.widths.iter().enumerate() {
            if fit.loss < 1e-12 * self.spread {
                break;
            }
            let Angle::Linear(w) = model.phase[j] else { continue };
            if w.abs() * width < 1e-5 {
                continue;
            }
            let mut trial = model.clone();
            trial.phase[j] = Angle::Root(w, 0.);
            if let Some(f) = trial.fit(self, rows)
                && f.loss < 0.45 * fit.loss
            {
                model = trial;
                fit = f;
            }
        }
        for (j, &width) in self.widths.iter().enumerate() {
            if !matches!(model.trend[j], Section::Jet(5)) {
                continue;
            }
            let c = &fit.c[model.offset(j)..];
            let k2 = -6. * c[2] / c[0];
            let other = -12. * c[3] / c[1];
            if !rate(k2, other) || !(0.001..2.).contains(&(k2.sqrt() * width)) {
                continue;
            }
            let mut trial = model.clone();
            trial.trend[j] = Section::Oscillation(k2.sqrt());
            if let Some(f) = trial.fit(self, rows)
                && f.loss < 2. * fit.loss + 1e-12 * self.spread
            {
                model = trial;
                fit = f;
            }
        }
        if fit.loss > 1e-7 * self.spread {
            return None;
        }
        let floor = (4. * fit.loss).max(5e-14 * self.spread) / (rows.len() as f64).sqrt();
        let mut start = 1;
        for (term, &width) in model.trend.iter_mut().zip(&self.widths) {
            let n = term.width();
            if let Section::Jet(deg) = term {
                while *deg > 0 && fit.c[start + *deg - 1].abs() * width.powi(*deg as i32) < floor {
                    *deg -= 1;
                }
                if *deg > 3 {
                    return None;
                }
            }
            start += n;
        }
        let all: Vec<_> = (0..self.x.rows()).collect();
        let fit = model.fit(self, &all)?;
        self.check(model.expression(&fit.c))
    }

    fn check(&self, law: Expr) -> Option<Expr> {
        let pred = predict(&law, &Columns::new(self.x))?;
        let eps = 1e-12 * median(&self.y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
        (fvu(&pred, self.y)? <= 1e-22 && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + eps)).then_some(law)
    }
}

fn project(q: &Mat, v: &mut [f64]) {
    for row in q.row_iter() {
        axpy(-dot(v, row), row, v);
    }
}

impl Panel<'_> {
    fn spectrum(&self, axes: impl Iterator<Item = usize>, r: &[f64], bins: usize, threshold: f64) -> Option<(usize, f64)> {
        let mut sums = vec![spectrum::EMPTY; bins / 2 + 2];
        let mut best = threshold * r.len() as f64 * dot(r, r);
        let mut pick = None;
        for j in axes {
            let step = 0.5 / self.widths[j];
            sums.fill(spectrum::EMPTY);
            let trace = spectrum::Real::new(&mut sums[..], bins + 1, self.x.col_iter(j).zip(r).map(|(t, &e)| (step * t, e)));
            for k in 7..=bins {
                let (c, s) = trace.bin(k);
                let score = s * s + c * c;
                if score > best {
                    best = score;
                    pick = Some((j, k as f64 * step));
                }
            }
        }
        pick
    }

    fn search(&self, j: usize, order: &[usize], r: &[f64]) -> Option<Expr> {
        let n = self.x.rows();
        let d = self.x.cols();
        let width = self.widths[j];
        let mut model = Model { trend: vec![Section::Jet(5); d], phase: vec![Angle::Linear(0.); d] };
        model.trend[j] = Section::Jet(1);
        if let Some((_, w)) = self.spectrum(std::iter::once(j), r, 512, 0.28) {
            model.phase[j] = Angle::Linear(w);
            return self.recover(model, order);
        }
        let mut jumps: Vec<_> = order.windows(2).map(|p| ((r[p[1]] - r[p[0]]).abs(), 0.5 * (self.x[(p[0], j)] + self.x[(p[1], j)]))).collect();
        jumps.select_nth_unstable_by(9, |a, b| b.0.total_cmp(&a.0));
        let h = median(&jumps[..9].iter().map(|t| t.1).collect::<Vec<_>>());
        let rows: Vec<_> = (0..n).filter(|&i| (self.x[(i, j)] - h).abs() > 0.08 * width).collect();
        if rows.len() < n / 2 {
            return None;
        }
        let mut basis = Mat::zeros(rows.len(), model.linear() - 2);
        for (i, &k) in rows.iter().enumerate() {
            let row = basis.row_mut(i);
            row[0] = 1.;
            let mut t = 1;
            for (v, term) in self.x.row(k).iter().zip(&model.trend) {
                let mut z = *v;
                for p in &mut row[t..t + term.width()] {
                    *p = z;
                    z *= v;
                }
                t += term.width();
            }
        }
        let q = qr(&basis).0.t();
        let mut y: Vec<_> = rows.iter().map(|&k| self.y[k]).collect();
        project(&q, &mut y);
        let mut s = vec![0.; rows.len()];
        let mut c = vec![0.; rows.len()];
        let mut best = 0.72 * dot(&y, &y);
        let mut rate = None;
        for k in 1..=64 {
            let w = 0.05 * k as f64 * width;
            for (i, &t) in rows.iter().enumerate() {
                (s[i], c[i]) = (w / (self.x[(t, j)] - h)).sin_cos();
            }
            project(&q, &mut s);
            project(&q, &mut c);
            let (ss, cc, sc) = (dot(&s, &s), dot(&c, &c), dot(&s, &c));
            let (a, b) = (dot(&s, &y), dot(&c, &y));
            let score = (cc * a * a + ss * b * b - 2. * sc * a * b) / (ss * cc - sc * sc);
            if score > best {
                best = score;
                rate = Some(w);
            }
        }
        model.phase[j] = Angle::Reciprocal(rate?, h);
        self.recover(model, &rows)
    }
}

#[derive(Clone, Copy)]
struct Harmonic {
    axis: usize,
    degree: i32,
    mode: usize,
    gain: f64,
}

struct Band {
    axis: usize,
    rate: f64,
    terms: Vec<Harmonic>,
}

impl Band {
    fn new(d: usize, (axis, rate): (usize, f64), load: Option<usize>) -> Self {
        let mut terms = Vec::new();
        let degree = if load.is_some() { 2 } else { 1 };
        let modes = if load.is_some() { 5 } else { 3 };
        for mode in 0..modes {
            terms.push(Harmonic { axis, degree: 0, mode, gain: 0. });
            for j in 0..d {
                if mode != 0 && load.is_some_and(|k| k != j) {
                    continue;
                }
                for k in 1..=degree {
                    terms.push(Harmonic { axis: j, degree: k, mode, gain: 0. });
                }
            }
        }
        Self { axis, rate, terms }
    }

    fn row(&self, row: &[f64], out: &mut [f64]) -> (f64, f64) {
        let t = row[self.axis];
        let (s, c) = (self.rate * t).sin_cos();
        let wave = [1., s, c, 2. * s * c, c * c - s * s];
        let grad = [0., c, -s, 2. * wave[4], -2. * wave[3]];
        let (mut value, mut slope) = (0., 0.);
        for (z, h) in out.iter_mut().zip(&self.terms) {
            let x = row[h.axis].powi(h.degree);
            *z = x * wave[h.mode];
            value += h.gain * *z;
            slope += h.gain * x * grad[h.mode];
        }
        (value, t * slope)
    }

    fn update(&mut self, step: &[f64]) {
        for (h, v) in self.terms.iter_mut().zip(step) {
            h.gain += v;
        }
        if let Some(v) = step.get(self.terms.len()) {
            self.rate += v;
        }
    }

    fn prune(&mut self) {
        let size = self.terms.iter().map(|t| t.gain.abs()).fold(0., f64::max);
        self.terms.retain(|t| t.gain.abs() > 1e-9 * size);
    }

    fn expr(&self) -> Expr {
        let q = Expr::float(self.rate) * Expr::sym(self.axis);
        let mut law = Expr::zero();
        for group in self.terms.chunk_by(|a, b| a.mode == b.mode) {
            let mode = group[0].mode;
            let wave = match mode {
                0 => Expr::one(),
                1 => q.sin(),
                2 => q.cos(),
                3 => (Expr::int(2) * &q).sin(),
                _ => (Expr::int(2) * &q).cos(),
            };
            let load = Expr::sum(group.iter().map(|t| Expr::float(t.gain) * Expr::sym(t.axis).powi(i64::from(t.degree))));
            law = law + load * wave;
        }
        law
    }
}

impl Panel<'_> {
    fn separate(&self, mut band: Band, steps: usize) -> Option<(Band, Vec<f64>, f64)> {
        let p = band.terms.len();
        let mut r = self.y.to_vec();
        let fresh = band.terms.iter().all(|h| h.gain == 0.);
        let mut jac = Mat::zeros(r.len(), p + usize::from(!fresh));
        let mut mag = vec![0.; r.len()];
        let mut rhs = vec![0.; r.len()];
        let mut scale = 1.;
        for k in 0..=steps {
            if fresh && k == 1 {
                jac = Mat::zeros(r.len(), p + 1);
            }
            let linear = fresh && k == 0;
            for (i, x) in self.x.row_iter().enumerate() {
                let row = jac.row_mut(i);
                let (v, g) = band.row(x, row);
                r[i] = self.y[i] - v;
                mag[i] = r[i].abs();
                if !linear {
                    row[p] = g;
                }
            }
            scale = median(&mag);
            if !scale.is_normal() {
                return None;
            }
            if k == steps {
                break;
            }
            for (i, &v) in r.iter().enumerate() {
                let w = if linear { 1. } else { scale / scale.hypot(v) };
                for z in jac.row_mut(i) {
                    *z *= w;
                }
                rhs[i] = v * w;
            }
            band.update(&solve(&mut jac, &rhs)?);
        }
        Some((band, r, scale))
    }

    fn dual(&self, initial: &[f64], carrier: (usize, f64)) -> Option<Expr> {
        let d = self.x.cols();
        let (band, _, _) = (0..d).filter_map(|j| self.separate(Band::new(d, carrier, Some(j)), 3)).min_by(|a, b| a.2.total_cmp(&b.2))?;
        let (mut regular, r, scale) = self.separate(band, 7)?;
        if scale > 0.15 * median(&initial.iter().map(|v| v.abs()).collect::<Vec<_>>()) {
            return None;
        }
        let mut logs: Vec<_> = r.iter().map(|t| t.abs().max(scale * 1e-5).ln()).collect();
        let center = mean(&logs);
        for v in &mut logs {
            *v -= center;
        }
        let (axis, w) = self.spectrum(0..d, &logs, 2048, 0.05)?;
        let mut divisor = Band::new(d, (axis, 0.5 * w), None);
        let n = r.len();
        let mut seed = Mat::zeros(n, divisor.terms.len());
        let mut rhs = vec![0.; n];
        for (i, x) in self.x.row_iter().enumerate() {
            let row = seed.row_mut(i);
            divisor.row(x, row);
            rhs[i] = r[i].hypot(10. * scale).recip();
            for z in row {
                *z *= r[i] * rhs[i];
            }
        }
        divisor.update(&solve(&mut seed, &rhs)?);
        for sparse in [false, true] {
            if sparse {
                regular.prune();
                divisor.prune();
            }
            let a = regular.terms.len();
            let b = divisor.terms.len();
            let mut jac = Mat::zeros(n, a + b + 2);
            for _ in 0..10 {
                for (i, x) in self.x.row_iter().enumerate() {
                    let (left, right) = jac.row_mut(i).split_at_mut(a + 1);
                    let (v, g) = regular.row(x, left);
                    let (den, h) = divisor.row(x, right);
                    let e = self.y[i] - v;
                    left[a] = g;
                    right[b] = h;
                    for z in left {
                        *z *= den;
                    }
                    for z in right {
                        *z *= -e;
                    }
                    rhs[i] = e * den - 1.;
                }
                if max_abs(&rhs) < 1e-8 {
                    break;
                }
                let delta = solve(&mut jac, &rhs)?;
                regular.update(&delta[..=a]);
                divisor.update(&delta[a + 1..]);
            }
            if max_abs(&rhs) > 1e-6 {
                return None;
            }
        }
        self.check(regular.expr() + divisor.expr().powi(-1))
    }
}

struct Switch {
    gate: usize,
    load: usize,
    steep: f64,
    center: f64,
    h: f64,
    phase: Vec<f64>,
    fold: Option<(usize, f64, f64)>,
    pole: Option<(usize, f64)>,
}

impl Switch {
    fn angle(&self, x: &[f64]) -> f64 {
        let mut q = dot(x, &self.phase);
        if let Some((j, t, side)) = self.fold
            && side * (x[j] - t) < 0.
        {
            q += 2. * self.phase[j] * (t - x[j]);
        }
        q
    }

    fn design(&self, x: &[f64], out: &mut [f64]) {
        let n = x.len() + 1;
        out[0] = 1.;
        out[1..n].copy_from_slice(x);
        let v = x[self.load];
        let w = 0.5 * (1. - (0.5 * self.steep * (x[self.gate] - self.center)).tanh()) / (1. + self.h * v);
        let (s, c) = self.angle(x).sin_cos();
        out[n..n + 10].copy_from_slice(&[w, v * w, s, v * s, s * w, v * s * w, c, v * c, w * c, v * w * c]);
        if let Some((j, t)) = self.pole {
            out[n + 10] = (x[j] - t).recip();
        }
    }

    fn profile(&mut self, data: &Panel<'_>, steps: usize, robust: bool) -> Option<Fit> {
        let d = data.x.cols();
        let n = data.y.len();
        let m = d + 11 + usize::from(self.pole.is_some());
        let k = m + d + 3 + usize::from(self.fold.is_some()) + usize::from(self.pole.is_some());
        let mut a = Mat::zeros(n, m);
        let mut jac = Mat::zeros(n, k);
        let mut err = vec![0.; n];
        let mut rhs = vec![0.; n];
        let mut wt = vec![1.; n];
        let mut mag = vec![0.; n];
        for step in 0..=steps {
            for (i, x) in data.x.row_iter().enumerate() {
                let z = jac.row_mut(i);
                self.design(x, z);
                for (u, &v) in a.row_mut(i).iter_mut().zip(z.iter()) {
                    *u = v * wt[i];
                }
                rhs[i] = data.y[i] * wt[i];
            }
            let c = solve(&mut a, &rhs)?;
            let b = &c[d + 1..];
            for (i, x) in data.x.row_iter().enumerate() {
                let (row, g) = jac.row_mut(i).split_at_mut(m);
                err[i] = data.y[i] - dot(row, &c);
                mag[i] = err[i].abs();
                let z = &row[d + 1..];
                let dq = dot(&z[6..10], &b[2..6]) - dot(&z[2..6], &b[6..10]);
                let dw = dot(&z[..2], &b[..2]) + dot(&z[4..6], &b[4..6]) + dot(&z[8..10], &b[8..10]);
                for (v, t) in g.iter_mut().zip(x) {
                    *v = dq * t;
                }
                let v = x[self.load];
                let a = dw * (1. - z[0] * (1. + self.h * v));
                g[d] = -a * (x[self.gate] - self.center);
                g[d + 1] = a * self.steep;
                g[d + 2] = -dw * v / (1. + self.h * v);
                if let Some((j, t, side)) = self.fold {
                    g[d + 3] = 0.;
                    if side * (x[j] - t) < 0. {
                        g[j] = dq * (2. * t - x[j]);
                        g[d + 3] = 2. * dq * self.phase[j];
                    }
                }
                if self.pole.is_some() {
                    *g.last_mut()? = b[10] * z[10] * z[10];
                }
            }
            let loss = norm(&err);
            if step == steps || loss < 1e-14 * data.spread {
                return Some(Fit { c, err, loss });
            }
            for i in 0..n {
                for v in jac.row_mut(i) {
                    *v *= wt[i];
                }
                rhs[i] = err[i] * wt[i];
            }
            let delta = solve(&mut jac, &rhs)?;
            let delta = &delta[m..];
            let gain = (0.8 * self.steep.abs() / delta[d].abs()).min(1.);
            axpy(gain, &delta[..d], &mut self.phase);
            self.steep += gain * delta[d];
            self.center += gain * delta[d + 1];
            self.h += gain * delta[d + 2];
            if let Some((_, t, _)) = &mut self.fold {
                *t += gain * delta[d + 3];
            }
            if let Some((_, t)) = &mut self.pole {
                *t += gain * delta.last()?;
            }
            if robust {
                let scale = *mag.select_nth_unstable_by(17 * n / 20, f64::total_cmp).1;
                for (w, r) in wt.iter_mut().zip(&err) {
                    *w = scale / scale.hypot(*r);
                }
            }
        }
        None
    }

    fn reflection(&self, data: &Panel<'_>, fit: &Fit) -> Option<(usize, f64, f64)> {
        let mut indices: Vec<_> = (0..fit.err.len()).collect();
        indices.select_nth_unstable_by(2, |&i, &j| fit.err[j].abs().total_cmp(&fit.err[i].abs()));
        let d = self.phase.len();
        let mut row = vec![0.; fit.c.len()];
        let mut turns = [[0.; 2]; 2];
        for (pair, &i) in turns.iter_mut().zip(&indices) {
            let x = data.x.row(i);
            self.design(x, &mut row);
            let z = [1., x[self.load], row[d + 1], row[d + 2]];
            let s = dot(&z, &fit.c[d + 3..d + 7]);
            let c = dot(&z, &fit.c[d + 7..d + 11]);
            let q = self.angle(x) + c.atan2(s);
            let arg = q.sin() + fit.err[i] / s.hypot(c);
            if arg.abs() > 1. {
                return None;
            }
            let a = arg.asin();
            *pair = [a - q, std::f64::consts::PI - a - q].map(|v| v.sin().atan2(v.cos()));
        }
        for (j, &w) in self.phase.iter().enumerate() {
            let width = data.widths[j];
            if !(1e-3..3.).contains(&(w * width).abs()) {
                continue;
            }
            let (x, y) = (data.x[(indices[0], j)], data.x[(indices[1], j)]);
            for a in turns[0] {
                for b in turns[1] {
                    let (u, v) = (x + 0.5 * a / w, y + 0.5 * b / w);
                    if (u - v).abs() > 1e-3 * width {
                        continue;
                    }
                    let t = 0.5 * (u + v);
                    let side = (t - x).signum();
                    if side * (y - t) >= 0. {
                        continue;
                    }
                    let count = data.x.col_iter(j).filter(|z| side * (z - t) < 0.).count();
                    if (2..=data.y.len() / 6).contains(&count) {
                        return Some((j, t, side));
                    }
                }
            }
        }
        None
    }

    fn expression(&self, c: &[f64]) -> Expr {
        let x = Expr::sym;
        let f = Expr::float;
        let d = self.phase.len();
        let mut law = f(c[0]);
        for (i, &v) in c[1..=d].iter().enumerate() {
            if v.abs() > 1e-11 {
                law = law + f(v) * x(i);
            }
        }
        let q = Expr::sum(self.phase.iter().enumerate().filter(|(_, w)| w.abs() > 1e-13).map(|(i, &w)| {
            if let Some((j, t, side)) = self.fold
                && j == i
            {
                f(w) * (f(t) + f(side) * (x(i) - f(t)).abs())
            } else {
                f(w) * x(i)
            }
        }));
        let v = x(self.load);
        let w = f(0.5) * (Expr::one() - (f(0.5 * self.steep) * (x(self.gate) - f(self.center))).tanh()) / (Expr::one() + f(self.h) * &v);
        let b = &c[d + 1..];
        let line = |j| f(b[j]) + f(b[j + 1]) * &v;
        law = law + line(0) * &w + (line(2) + line(4) * &w) * q.sin() + (line(6) + line(8) * w) * q.cos();
        if let Some((j, t)) = self.pole {
            law = law + f(b[10]) / (x(j) - f(t));
        }
        law
    }
}

impl Panel<'_> {
    fn switched(&self, carrier: (usize, f64), gate: usize, center: f64, side: f64) -> Option<Expr> {
        let d = self.x.cols();
        let mut phase = vec![0.; d];
        phase[carrier.0] = carrier.1;
        let mut best = 0.001 * self.spread / (self.y.len() as f64).sqrt();
        let mut chosen = None;
        for load in 0..d {
            if load == gate {
                continue;
            }
            let mut s = Switch { gate, load, steep: side * 30. / self.widths[gate], center, h: 0., phase: phase.clone(), fold: None, pole: None };
            let Some(fit) = s.profile(self, 7, true) else { continue };
            let score = median(&fit.err.iter().map(|t| t.abs()).collect::<Vec<_>>());
            if score < best {
                best = score;
                chosen = Some(s);
            }
        }
        let mut s = chosen?;
        let mut fit = s.profile(self, 10, true)?;
        if let Some(fold) = s.reflection(self, &fit) {
            s.fold = Some(fold);
            fit = s.profile(self, 10, true)?;
        }
        if fit.loss > 1e-12 * self.spread {
            let rows: Vec<_> = (0..self.x.rows()).collect();
            s.pole = pole(self, &rows, &fit);
            fit = s.profile(self, 10, false)?;
        }
        self.check(s.expression(&fit.c))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(3..=8).contains(&d) || y.len() < 180 || max_abs(x.as_slice()) > 1e5 || !(1e-40..1e40).contains(&max_abs(y)) {
        return None;
    }
    let center = mean(y);
    let spread = y.iter().map(|v| (v - center).powi(2)).sum::<f64>().sqrt();
    if !spread.is_normal() {
        return None;
    }
    let mut a = Mat::from_fn(x.rows(), 1 + 3 * d, |i, j| if j == 0 { 1. } else { x[(i, (j - 1) / 3)].powi(1 + (j - 1) as i32 % 3) });
    let coef = solve(&mut a, y)?;
    let widths: Vec<_> = (0..d).map(|j| x.col_iter(j).map(|t| t * t).sum::<f64>().sqrt() / (y.len() as f64).sqrt()).collect();
    let mut r = Vec::with_capacity(y.len());
    for (row, &v) in x.row_iter().zip(y) {
        let mut z = v - coef[0];
        for (&t, c) in row.iter().zip(coef[1..].as_chunks::<3>().0) {
            z -= t * (c[0] + t * (c[1] + t * c[2]));
        }
        r.push(z);
    }
    let energy = dot(&r, &r);
    if !(1e-22..0.1).contains(&(energy / spread.powi(2))) {
        return None;
    }
    let data = Panel { x, y, spread, widths };
    let mut order: Vec<_> = (0..y.len()).collect();
    let mut periodic = max_abs(&r) > 0.2 * energy.sqrt();
    let mut logs: Vec<_> = r.iter().map(|v| v.abs().max(1e-14 * spread).ln()).collect();
    let level = mean(&logs);
    for z in &mut logs {
        *z -= level;
    }
    let mut contrast = 0.45 * norm(&logs) / (y.len() as f64).sqrt();
    let mut gate = None;
    for j in 0..d {
        order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
        let lag = order.windows(2).map(|p| r[p[0]] * r[p[1]]).sum::<f64>();
        periodic |= lag > 0.12 * energy;
        if lag > 0.28 * energy
            && let Some(law) = data.search(j, &order, &r)
        {
            return Some(law);
        }
        let mut sum = 0.;
        for (i, &row) in order.iter().enumerate() {
            sum += logs[row];
            let n = i + 1;
            if n < y.len() / 6 || n > y.len() - y.len() / 6 {
                continue;
            }
            let score = sum.abs() / ((n * (y.len() - n)) as f64).sqrt();
            if score > contrast {
                contrast = score;
                gate = Some((j, 0.5 * (x[(row, j)] + x[(order[n], j)]), sum.signum()));
            }
        }
    }
    if !periodic && gate.is_none() {
        return None;
    }
    let carrier = data.spectrum(0..d, &r, 2048, 0.075)?;
    if periodic && let Some(law) = data.dual(&r, carrier) {
        return Some(law);
    }
    let (axis, center, side) = gate?;
    data.switched(carrier, axis, center, side)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64, n: usize, d: usize, width: f64) -> Mat {
        Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-width, width, n * d))
    }

    fn transfer(x: Mat, test: Mat, f: impl Fn(&[f64]) -> f64) {
        let mut y: Vec<_> = x.row_iter().map(&f).collect();
        let law = propose(&x, &y).expect("missed analytic section");
        let pred = predict(&law, &Columns::new(&test)).unwrap();
        for (r, p) in test.row_iter().zip(pred) {
            let t = f(r);
            assert!((p - t).abs() <= 1e-10 * t.abs() + 1e-12, "{law}: {p} != {t}");
        }
        let weak = y.iter_mut().min_by(|p, q| p.abs().total_cmp(&q.abs())).unwrap();
        *weak -= 0.001;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn reflected_phase_under_a_shared_smooth_switch() {
        transfer(panel(854, 490, 6, 2.), panel(112, 151, 6, 3.), |r| {
            let w = 1. / ((1. + (45. * (r[1] + 0.16)).exp()) * (1. - 0.045 * r[3]));
            let q = 385.23 * r[0] + 0.39 * (r[4] + 1.93).abs();
            512. + 55. * r[5] + (0.18 + (5.7 + 0.91 * r[3]) * w) * q.cos() + (0.08 * r[3] - 3.2 * w) * q.sin() + 0.42 * w + 0.000002 / (r[2] - 0.123)
        });
    }

    #[test]
    fn secular_exponential_and_pole_under_a_wave() {
        transfer(panel(78, 425, 5, 1.8), panel(101, 123, 5, 3.), |r| {
            410. + 2. * r[3] - 56. * r[2].powi(3) + 10. * r[2] + 0.13 * (-0.55 * r[0]).exp() + 2.9 * (83.14 * r[1] + 0.24).sin() + 0.002 / (r[1] + 0.12)
        });
    }

    #[test]
    fn reciprocal_phase_with_curvature_and_a_very_slow_wave() {
        transfer(panel(778, 476, 4, 2.), panel(101, 135, 4, 3.8), |r| {
            let q = -0.5 / (r[0] - 0.18) + 0.087 * r[3] + 1.65 * (1. + 0.025 * r[1]).sqrt();
            390. - 37. * (0.53 * r[3]).exp() + 0.21 * r[0] + 4.7 * q.cos() + 0.37 * (0.092 * r[2] - 0.51).sin()
        });
    }

    #[test]
    fn loaded_wave_with_a_second_clock_in_the_denominator() {
        let truth = |x: &[f64]| {
            let wave = 214.75 * x[0] + 0.39;
            let pole = 33.25 * x[2] - 0.8;
            let load = 2.45 + x[4] + 0.15 * x[4] * x[4];
            let divisor = (x[1] + 0.11) * pole.sin() + 0.004 * x[3] - 0.006;
            73. - 19. * x[1] + 12. * x[3].powi(2) + load * (wave.cos() + 0.12 * (2. * wave).sin()) + 0.002 / divisor
        };
        transfer(panel(537, 428, 5, 1.6), panel(54, 125, 5, 3.2), truth);
    }
}
