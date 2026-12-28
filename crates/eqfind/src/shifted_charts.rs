use eqfind_core::check::fvu;
use eqfind_core::linalg::{dot, lstsq_gelsy, max_abs, mean, norm};
use eqfind_core::{Expr, Mat, values};

type Power = u64;

fn axis(j: usize) -> Power {
    1 << (5 * j)
}

fn factor(t: Power) -> Power {
    axis(t.trailing_zeros() as usize / 5)
}

fn factors(p: &[Power]) -> impl Iterator<Item = (usize, usize)> {
    p.iter().skip(1).map(|&t| {
        let a = factor(t);
        (p.binary_search(&(t - a)).unwrap(), a.trailing_zeros() as usize / 5)
    })
}

fn extend(p: &mut Vec<Power>, a: Power) {
    p.extend_from_within(..);
    let half = p.len() / 2;
    for t in &mut p[half..] {
        *t += a;
    }
    p.sort_unstable();
    p.dedup();
}

#[derive(Clone)]
struct Chart {
    p: Vec<Power>,
    q: Vec<Power>,
}

impl Chart {
    fn width(&self) -> usize {
        self.p.len() + self.q.len() - 1
    }

    fn lift(&self, a: Power, pole: bool) -> Self {
        let mut next = self.clone();
        extend(&mut next.p, a);
        if pole {
            extend(&mut next.q, a);
        }
        next
    }

    fn background(&self, seed: &[Power], d: usize) -> Self {
        let mut extra = self.clone();
        for &t in seed.iter().filter(|&&t| t == 0 || t == factor(t)) {
            for j in 0..d {
                extra.p.extend(self.q.iter().map(|&u| t + axis(j) + u));
            }
        }
        extra.p.sort_unstable();
        extra.p.dedup();
        extra
    }
}

struct Panel {
    x: Mat,
    y: Vec<f64>,
    size: f64,
    units: Vec<(f64, f64)>,
}

fn normalize(col: &mut [f64]) -> Option<(f64, f64)> {
    let center = mean(col);
    let offset = if col.iter().all(|v| (v - center).abs() < center.abs()) { center } else { 0. };
    for v in &mut *col {
        *v -= offset;
    }
    let scale = 2f64.powi(max_abs(col).log2().floor() as i32);
    if !scale.is_normal() {
        return None;
    }
    for v in col {
        *v /= scale;
    }
    Some((offset, scale))
}

impl Panel {
    fn new(x: &Mat, target: &[f64]) -> Option<Self> {
        let mut x = Mat::from_fn(x.cols(), target.len(), |j, i| x[(i, j)]);
        let mut units = Vec::with_capacity(x.rows() + 1);
        for j in 0..x.rows() {
            units.push(normalize(x.row_mut(j))?);
        }
        let mut y = target.to_vec();
        units.push(normalize(&mut y)?);
        let center = mean(&y);
        let size = y.iter().map(|v| (v - center).powi(2)).sum::<f64>().sqrt();
        (size > 0.).then_some(Self { x, y, size, units })
    }

    fn design(&self, chart: &Chart) -> Mat {
        let mut design = Mat::filled(self.y.len(), chart.width(), 1.);
        for (k, (parent, j)) in factors(&chart.p).enumerate() {
            for (i, &v) in self.x.row(j).iter().enumerate() {
                let row = design.row_mut(i);
                row[k + 1] = row[parent] * v;
            }
        }
        for (k, t) in chart.q.iter().skip(1).enumerate() {
            let src = chart.p.binary_search(t).unwrap();
            for (i, &y) in self.y.iter().enumerate() {
                let row = design.row_mut(i);
                row[chart.p.len() + k] = -y * row[src];
            }
        }
        design
    }

    fn seed(&self, tolerance: f64) -> Option<Chart> {
        let d = self.x.rows();
        let mut terms = vec![0];
        let mut start = 0;
        for _ in 0..4 {
            let end = terms.len();
            for i in start..end {
                let t = terms[i];
                for j in 0..d {
                    if t != 0 && axis(j) > factor(t) {
                        break;
                    }
                    terms.push(t + axis(j));
                }
            }
            start = end;
        }
        terms.sort_unstable();
        let mut bank = Mat::filled(terms.len(), self.y.len(), 1.);
        for (k, (parent, j)) in factors(&terms).enumerate() {
            for (i, &v) in self.x.row(j).iter().enumerate() {
                bank[(k + 1, i)] = bank[(parent, i)] * v;
            }
        }
        for j in 1..bank.rows() {
            let row = bank.row_mut(j);
            let m = mean(row);
            for t in &mut *row {
                *t -= m;
            }
            let scale = norm(row);
            if scale > 0. {
                for t in row {
                    *t /= scale;
                }
            }
        }
        let mut chart = Chart { p: vec![0], q: vec![0] };
        let center = mean(&self.y);
        let mut residual = self.y.iter().map(|t| t - center).collect::<Vec<_>>();
        for _ in 0..7 {
            let size = norm(&residual);
            if size < tolerance * self.size {
                break;
            }
            let mut merit = 0.42 * size;
            let mut t = 0;
            for (row, &term) in bank.row_iter().zip(&terms).skip(1) {
                let corr = dot(row, &residual).abs();
                if corr > merit {
                    merit = corr;
                    t = term;
                }
            }
            if t == 0 {
                break;
            }
            let mut divisors = vec![0];
            while t > 0 {
                let a = factor(t);
                extend(&mut divisors, a);
                t -= a;
            }
            chart.p.extend(divisors);
            chart.p.sort_unstable();
            chart.p.dedup();
            let a = self.design(&chart);
            let fit = lstsq_gelsy(&a, &self.y, Some(1e-13)).ok()?;
            for ((r, &y), row) in residual.iter_mut().zip(&self.y).zip(a.row_iter()) {
                *r = y - dot(row, &fit.x);
            }
        }
        (norm(&residual) < 0.08 * self.size).then_some(chart)
    }

    fn fit(&self, chart: Chart) -> Option<Fit> {
        let width = chart.width();
        let n = self.y.len();
        if width > 160.min(n * 2 / 5) {
            return None;
        }
        let a = self.design(&chart);
        let fit = lstsq_gelsy(&a, &self.y, Some(2e-15)).ok()?;
        let error = a.row_iter().zip(&self.y).map(|(row, y)| (dot(row, &fit.x) - y).powi(2)).sum::<f64>().sqrt();
        let score = error / self.size * n as f64 / (n - width) as f64;
        score.is_finite().then_some(Fit { chart, coeff: fit.x, score })
    }

    fn promote(&self, current: &Fit, seed: &[Power], pole: bool) -> Option<Fit> {
        const GAIN: f64 = 0.85;
        let (j, mut best) =
            (0..self.x.rows()).filter_map(|j| Some((j, self.fit(current.chart.lift(axis(j), pole))?))).min_by(|a, b| a.1.score.total_cmp(&b.1.score))?;
        if !pole
            && best.score > 0.125 * current.score
            && best.score < GAIN * current.score
            && let Some(trial) = self.fit(current.chart.lift(axis(j), true))
            && trial.score < GAIN * best.score
        {
            best = trial;
        }
        if pole && best.score > 1e-13 {
            if let Some(trial) = self.fit(best.chart.lift(axis(j), false))
                && trial.score < 0.25 * best.score
            {
                best = trial;
            }
            if let Some(trial) = self.fit(best.chart.background(seed, self.x.rows()))
                && trial.score < 0.25 * best.score
            {
                best = trial;
            }
        }
        (best.score < GAIN * current.score).then_some(best)
    }

    fn polish(&self, fit: &mut Fit) {
        let mut a = self.design(&fit.chart);
        let mut rhs = vec![0.; a.rows()];
        let n = fit.chart.p.len();
        let support: Vec<_> = fit.chart.q[1..].iter().map(|t| fit.chart.p.binary_search(t).unwrap()).collect();
        let parents = factors(&fit.chart.p).collect::<Vec<_>>();
        let mut errors = vec![0.; n];
        for (i, &y) in self.y.iter().enumerate() {
            let row = a.row_mut(i);
            for (k, &(parent, j)) in parents.iter().enumerate() {
                let v = self.x[(j, i)];
                errors[k + 1] = errors[parent] * v + row[parent].mul_add(v, -row[k + 1]);
            }
            let den = 1. + support.iter().zip(&fit.coeff[n..]).map(|(&j, c)| row[j] * c).sum::<f64>();
            let w = den.abs().max(1e-6).recip();
            let (mut value, mut err) = (y, 0.);
            for (&a, &b) in row.iter().zip(&fit.coeff) {
                let prod = a * b;
                let sum = value - prod;
                let t = sum - value;
                err += (value - (sum - t)) - (prod + t) - a.mul_add(b, -prod);
                value = sum;
            }
            err -= dot(&errors, &fit.coeff[..n]);
            for (k, &j) in support.iter().enumerate() {
                err += (errors[j] * y + row[j].mul_add(y, row[n + k])) * fit.coeff[n + k];
            }
            rhs[i] = (value + err) * w;
            for u in row {
                *u *= w;
            }
        }
        if let Ok(delta) = lstsq_gelsy(&a, &rhs, Some(1e-13)) {
            for (c, d) in fit.coeff.iter_mut().zip(delta.x) {
                *c += d;
            }
        }
    }

    fn variables(&self) -> Vec<Expr> {
        self.units[..self.x.rows()].iter().enumerate().map(|(j, &(m, s))| (Expr::sym(j) - Expr::float(m)) / Expr::float(s)).collect()
    }

    fn expression(&self, fit: &Fit) -> Expr {
        let vars = self.variables();
        let (offset, scale) = self.units[self.x.rows()];
        let (p, q) = fit.coeff.split_at(fit.chart.p.len());
        let num = horner(&fit.chart.p, p, &vars);
        let den = if q.is_empty() { Expr::one() } else { Expr::one() + horner(&fit.chart.q[1..], q, &vars) };
        Expr::float(offset) + Expr::float(scale) * num / den
    }
}

impl Panel {
    fn follow(&self, mut accept: impl FnMut(&mut Fit) -> Option<Expr>) -> Option<Expr> {
        let seed = self.seed(1e-11)?;
        let mut fit = self.fit(seed.clone())?;
        for step in 0..=6 {
            if let Some(law) = accept(&mut fit) {
                return Some(law);
            }
            if step == 6 {
                break;
            }
            fit = if fit.chart.q.len() == 1
                && let Some(next) = self.promote(&fit, &seed.p, false)
            {
                next
            } else {
                self.promote(&fit, &seed.p, true)?
            };
        }
        None
    }

    fn forecast(&self, x: &Mat, y: &[f64]) -> Option<Expr> {
        let mut best = None;
        let mut score = 5e-8;
        let _ = self.follow(|fit| {
            if fit.score > 0.003 {
                return None;
            }
            if fit.chart.q.len() > 1 {
                for _ in 0..4 {
                    self.polish(fit);
                }
            }
            let law = self.expression(fit);
            let inflation = y.len() as f64 / (y.len() - fit.chart.width()) as f64;
            let error = fvu(&values(&law, x), y)? * inflation * inflation;
            if error < score {
                score = error;
                best = Some(law);
            }
            None
        });
        best
    }
}

struct Fit {
    chart: Chart,
    coeff: Vec<f64>,
    score: f64,
}

fn horner(terms: &[Power], c: &[f64], vars: &[Expr]) -> Expr {
    if vars.is_empty() {
        return Expr::float(c[0]);
    }
    let j = vars.len() - 1;
    let power = |t: Power| (t >> (5 * j)) & 31;
    let mut end = terms.len();
    let mut value = Expr::zero();
    for k in (0..=power(terms[end - 1])).rev() {
        let start = terms[..end].partition_point(|&t| power(t) < k);
        value = value * &vars[j];
        if start < end {
            value = value + horner(&terms[start..end], &c[start..end], &vars[..j]);
        }
        end = start;
    }
    value
}

fn folded(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    let rows: Vec<_> = (0..n).step_by(n.div_ceil(96)).collect();
    let subset = |ix: &[usize]| Panel::new(&x.select_rows(ix), &ix.iter().map(|&i| y[i]).collect::<Vec<_>>());
    let panel = subset(&rows)?;
    let trial = |degree: usize| Chart { p: (0..=degree as Power + 1).collect(), q: (0..=degree as Power).collect() };
    for degree in 1..=8 {
        let fit = panel.fit(trial(degree))?;
        let q = &fit.coeff[fit.chart.p.len()..];
        let energy = panel
            .x
            .as_slice()
            .iter()
            .map(|z| {
                let value = q.iter().rev().fold(0., |u, c| u * z + c);
                (1. + value * z).powi(2)
            })
            .sum::<f64>();
        if fit.score > 1e-11 * (energy / rows.len() as f64).sqrt() {
            continue;
        }
        let regular: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| {
                let z = panel.x[(0, i)];
                let (value, scale) = q.iter().rev().fold((0., 0.), |(u, v), c| (u * z + c, v * z.abs() + c.abs()));
                ((1. + value * z).abs() >= 1e-9 * (1. + scale * z.abs())).then_some(r)
            })
            .collect();
        let order = degree.checked_sub(rows.len() - regular.len())?;
        let probe = subset(&regular)?;
        let fit = probe.fit(trial(order))?;
        let prediction = values(&probe.expression(&fit), x);
        let floor = 1e-8 * max_abs(y);
        let (rare, regular): (Vec<_>, Vec<_>) = (0..n).partition(|&i| (prediction[i] - y[i]).abs() > floor);
        if rare.len() < 2 || rare.len() > n / 4 {
            return None;
        }
        let main = subset(&regular)?;
        let mut small = main.fit(trial(order))?;
        main.polish(&mut small);
        let branch = main.expression(&small);
        let predicted = values(&branch, x);
        let mid: Vec<_> = rare.iter().map(|&i| 0.5 * (predicted[i] + y[i])).collect();
        let trend = Mat::from_fn(rare.len(), 2, |i, j| if j == 0 { 1. } else { x[(rare[i], 0)] });
        let center = lstsq_gelsy(&trend, &mid, Some(1e-12)).ok()?;
        if center.rank != 2 {
            return None;
        }
        let (a, b) = (center.x[0], center.x[1]);
        let line = Expr::float(a) + Expr::float(b) * Expr::sym(0);
        let gap = |i: usize| (y[i] - a - b * x[(i, 0)]).abs();
        let &i = regular.iter().max_by(|&&i, &&j| gap(i).total_cmp(&gap(j)))?;
        let sign = if y[i] < a + b * x[(i, 0)] { -1 } else { 1 };
        let law = &line + sign * (&branch - &line).abs();
        return (fvu(&values(&law, x), y)? <= 1e-22).then_some(law);
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=12).contains(&x.cols()) || x.rows() != y.len() || y.len() < 96 {
        return None;
    }
    if x.cols() == 1 {
        return folded(x, y);
    }
    let panel = Panel::new(x, y)?;
    panel.follow(|fit| {
        if fit.score < 1e-11 {
            panel.polish(fit);
            let law = panel.expression(fit);
            let fitted = values(&law, x);
            let floor = 1e-10 * max_abs(y);
            if fvu(&fitted, y)? <= 1e-22 && fitted.iter().zip(y).all(|(p, y)| (p - y).abs() <= 1e-10 * (floor + y.abs())) {
                return Some(law);
            }
        }
        None
    })
}

impl Panel {
    fn tangent(&self) -> Option<Expr> {
        let chart = self.seed(0.03)?;
        let d = self.x.rows();
        let (active, weak): (Vec<_>, Vec<_>) = (0..d).partition(|&j| chart.p.contains(&axis(j)));
        let p = chart.p.len();
        let stride = 4 + active.len();
        let width = p + weak.len() * stride;
        if weak.is_empty() || 4 * width > self.y.len() {
            return None;
        }
        let mut basis = self.design(&chart);
        let weight = self.y.iter().map(|t| (t.abs() + f64::EPSILON.sqrt()).sqrt().recip()).collect::<Vec<_>>();
        let target = self.y.iter().zip(&weight).map(|(y, w)| y * w).collect::<Vec<_>>();
        for (i, &w) in weight.iter().enumerate() {
            for v in basis.row_mut(i) {
                *v *= w;
            }
        }
        let mut b = lstsq_gelsy(&basis, &target, Some(1e-12)).ok()?.x;
        let mut a = Mat::zeros(self.y.len(), width);
        let mut slopes = Mat::zeros(active.len(), p);
        let mut amplitude = vec![0.; self.y.len()];
        let mut anchor = vec![0.; p];
        let mut gradient = vec![0.; active.len()];
        for _ in 0..4 {
            anchor.copy_from_slice(&b[..p]);
            for (k, &j) in active.iter().enumerate() {
                for (&t, &c) in chart.p.iter().zip(&anchor) {
                    let degree = (t / axis(j)) & 31;
                    if degree > 0 {
                        slopes[(k, chart.p.binary_search(&(t - axis(j))).unwrap())] = c * degree as f64;
                    }
                }
            }
            for (i, row) in basis.row_iter().enumerate() {
                let v = a.row_mut(i);
                v[..p].copy_from_slice(row);
                amplitude[i] = dot(row, &anchor);
                for (dst, s) in gradient.iter_mut().zip(slopes.row_iter()) {
                    *dst = dot(row, s);
                }
                for (col, &j) in v[p..].chunks_exact_mut(stride).zip(&weak) {
                    let z = self.x[(j, i)];
                    col[0] = amplitude[i] * z;
                    col[1] = col[0] * z;
                    col[2] = weight[i] * z;
                    col[3] = col[2] * z;
                    for (dst, s) in col[4..].iter_mut().zip(&gradient) {
                        *dst = s * z;
                    }
                }
            }
            b = lstsq_gelsy(&a, &target, Some(1e-12)).ok()?.x;
        }
        let residual: Vec<_> = a.row_iter().enumerate().map(|(i, r)| self.y[i] - dot(r, &b) / weight[i]).collect();
        for (v, w) in amplitude.iter_mut().zip(&weight) {
            *v /= w;
        }
        if norm(&residual) > 0.001 * self.size {
            return None;
        }
        let vars = self.variables();
        let mut modulation = Expr::zero();
        if let Some((j, u, w)) = self.weak_pole(&amplitude, &residual) {
            let design = Mat::from_fn(a.rows(), width + 1, |i, k| {
                if k < width {
                    a[(i, k)]
                } else {
                    let t = self.x[(j, i)] - u;
                    weight[i] * amplitude[i] * t / (t * t + w * w)
                }
            });
            b = lstsq_gelsy(&design, &target, Some(1e-12)).ok()?.x;
            let t = &vars[j] - Expr::float(u);
            modulation = Expr::float(b[width]) * &t / (&t * &t + Expr::float(w * w));
        }
        let mut shifts = vec![Expr::zero(); active.len()];
        let mut result = horner(&chart.p, &b[..p], &vars);
        for (c, &j) in b[p..width].chunks_exact(stride).zip(&weak) {
            let z = &vars[j];
            modulation = modulation + z * (Expr::float(c[0]) + z * Expr::float(c[1]));
            result = result + z * (Expr::float(c[2]) + z * Expr::float(c[3]));
            for (s, &v) in shifts.iter_mut().zip(&c[4..]) {
                *s = &*s + z * Expr::float(v);
            }
        }
        result = result + horner(&chart.p, &anchor, &vars) * modulation;
        for (s, c) in shifts.into_iter().zip(slopes.row_iter()) {
            result = result + s * horner(&chart.p, c, &vars);
        }
        let (m, s) = self.units[d];
        Some(Expr::float(m) + Expr::float(s) * result)
    }

    fn weak_pole(&self, p: &[f64], r: &[f64]) -> Option<(usize, f64, f64)> {
        let size = norm(r);
        let mut ids: Vec<_> = (0..r.len()).collect();
        ids.select_nth_unstable_by(12, |&i, &j| r[j].abs().total_cmp(&r[i].abs()));
        let mut best = None;
        let mut score = 0.65 * size;
        let mut col = vec![0.; r.len()];
        for (j, z) in self.x.row_iter().enumerate() {
            for (k, &a) in ids[..12].iter().enumerate() {
                for &b in &ids[..k] {
                    let (ra, rb) = (r[a] * p[b], r[b] * p[a]);
                    let u = (ra * z[a] - rb * z[b]) / (ra - rb);
                    for i in 0..r.len() {
                        col[i] = p[i] / (z[i] - u);
                    }
                    let merit = dot(r, &col).abs() / norm(&col);
                    if merit > score {
                        score = merit;
                        best = Some((j, u));
                    }
                }
            }
        }
        let (j, u) = best?;
        for (dst, z) in col.iter_mut().zip(self.x.row(j)) {
            *dst = (z - u).abs();
        }
        let w = *col.select_nth_unstable_by(3, f64::total_cmp).1 / 8.;
        (w > 0.).then_some((j, u, w))
    }
}

pub(super) fn approximate(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=12).contains(&x.cols()) || x.rows() != y.len() || y.len() < 192 {
        return None;
    }
    let n = y.len() * 3 / 4;
    let panel = Panel::new(x, &y[..n])?;
    let tangent = if x.cols() > 1 { panel.tangent() } else { None };
    let train = x.slice_rows(0, n);
    let charts = crate::phase_geometry::prediction_charts(&train, &y[..n]);
    let forecast = if x.cols() > 1 { panel.forecast(&train, &y[..n]) } else { None };
    let mut lowest = f64::INFINITY;
    let mut best = None;
    for candidate in tangent.into_iter().chain(forecast).chain(charts) {
        if let Some(loss) = fvu(&values(&candidate, &train), &y[..n])
            && loss < lowest
        {
            lowest = loss;
            best = Some(candidate);
        }
    }
    let law = best?;
    let pred = values(&law, x);
    let scale = panel.size * panel.units[x.cols()].1 / (n as f64).sqrt();
    if lowest > 5e-8 || fvu(&pred[n..], &y[n..])? > 5e-8 || pred.iter().zip(y).any(|(p, y)| (p - y).abs() > 0.003 * scale) {
        return None;
    }
    Some(law)
}

pub(super) fn improve(x: &Mat, y: &[f64], base: &Expr) -> Option<Expr> {
    let prior = fvu(&values(base, x), y)?;
    if prior < 1e-12 {
        return None;
    }
    let (panel, target) = crate::blocks::calibration(x, y);
    let law = approximate(&panel, &target)?;
    let p = values(&law, x);
    let scale = eqfind_core::linalg::std(y);
    if fvu(&p, y)? > 0.1 * prior || p.iter().zip(y).any(|(a, b)| (a - b).abs() > 0.003 * scale) {
        return None;
    }
    Some(law)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn control(seed: u64, kind: usize) {
        let mut rng = Generator::new(seed);
        let axes = rng.choice(6, 6, false);
        let b = rng.uniform_vec(0.1, 0.8, 7);
        let mut sample = |n: usize, radius: f64| {
            let mut x = Mat::from_vec(n, 6, rng.uniform_vec(-radius, radius, n * 6));
            let y = x
                .row_iter()
                .map(|r| {
                    let (s, t, u, v, w) = (r[axes[0]], r[axes[1]], r[axes[2]], r[axes[3]], r[axes[4]]);
                    let response = match kind {
                        0 => {
                            (s + b[0])
                                * (t - b[1])
                                * (u + b[2] + 0.12 * u.powi(2) - 0.02 * u.powi(3) + 0.0002 * u.powi(4))
                                * (1. + 0.004 * b[3] * v)
                                * (1. - 0.006 * b[4] * w)
                        }
                        1 => (s - 0.18 * b[1] * t + 0.05 * b[0]).powi(2) * (1. + 0.002 * b[3] / (u + 1.9) + 0.00003 * b[4] / (v - 2.1)),
                        _ => (s + b[0] + 0.001 * v) * (t - b[1]).powi(2) * (1. + b[2] * u) * (1. + 0.004 * b[3] * w - 0.005 * b[4] * v.powi(2)),
                    };
                    2e13 * (response + 3. * b[6])
                })
                .collect::<Vec<_>>();
            for i in 0..n {
                x[(i, axes[0])] = x[(i, axes[0])] * 1.3 + 8.;
            }
            (x, y)
        };
        let (x, mut y) = sample(384, 1.);
        let (u, v) = sample(89, 1.4);
        if kind == 2 {
            let e = approximate(&x, &y).unwrap();
            assert!(fvu(&values(&e, &u), &v).unwrap() < 1e-8);
            for t in &mut y[288..] {
                *t += 1e12;
            }
            assert!(approximate(&x, &y).is_none());
        } else {
            let e = propose(&x, &y).unwrap();
            let fitted = values(&e, &u);
            assert!(fvu(&fitted, &v).unwrap() < 1e-22);
            assert!(fitted.iter().zip(&v).all(|(p, y)| (p - y).abs() < 1e-10 * y.abs()));
        }
    }

    #[test]
    fn rare_reflections_identify_a_shared_affine_centre() {
        let law = |t: f64| 1.6 - 0.82 * t - (0.3 / (t + 0.1) + 0.01 / (t - 0.44) - 1.).abs();
        let x = Mat::from_fn(367, 1, |i, _| (i as f64 - 201.37) / 31.);
        let mut y = x.as_slice().iter().map(|&t| law(t)).collect::<Vec<_>>();
        let fit = propose(&x, &y).expect("hidden side of the fold");
        for t in [-3.6, -0.05, 0.07, 0.445, 1.28] {
            assert!((fit.eval_at(&[t]) - law(t)).abs() < 1e-9, "{fit}");
        }
        y[105] += 0.09;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_displaced_scalar_prediction_needs_both_reserves() {
        let x = Mat::from_vec(370, 1, Generator::new(1973).uniform_vec(-4.1, 4.4, 370));
        let mut y: Vec<_> = x.as_slice().iter().map(|&u| ((u * (0.82 * u - 1.3)).powi(5)).sin()).collect();
        let fit = improve(&x, &y, &Expr::zero()).expect("lost the scalar continuation");
        assert!(fvu(&values(&fit, &x), &y).unwrap() < 1e-13);
        let (panel, mut target) = crate::blocks::calibration(&x, &y);
        let n = target.len();
        target[n - 1] += 0.4;
        assert!(approximate(&panel, &target).is_none());
        let omitted = x.as_slice().iter().position(|u| !panel.as_slice().contains(u)).unwrap();
        y[omitted] += 0.4;
        assert!(improve(&x, &y, &Expr::zero()).is_none());
    }

    #[test]
    fn extrapolate_permuted_products_and_small_poles() {
        for seed in [5021, 7191] {
            control(seed, 0);
            control(seed, 1);
        }
    }

    #[test]
    fn tangent_nomination_must_pass_frozen_reserve() {
        for seed in [5021, 7191] {
            control(seed, 2);
        }
    }
}
