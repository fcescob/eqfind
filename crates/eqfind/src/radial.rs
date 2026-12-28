use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq_gelsy, max_abs, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

mod charts;
mod response;
mod secant;
#[cfg(test)]
mod tests;

struct Panel<'a> {
    cols: Columns,
    y: &'a [f64],
    floor: f64,
}

impl Panel<'_> {
    fn accepts(&self, law: &Expr) -> bool {
        predict(law, &self.cols).is_some_and(|p| {
            p.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + 1e-12 * self.floor) && fvu(&p, self.y).is_some_and(|v| v <= 1e-22)
        })
    }

    fn carrier(&self, powers: &[i64]) -> Expr {
        powers.iter().enumerate().filter(|&(_, &p)| p != 0).fold(Expr::one(), |m, (j, &p)| {
            let x = Expr::sym(j);
            let axis = if p % 12 == 0 || self.cols.col(j).iter().all(|&x| x >= 0.) {
                x
            } else if self.cols.col(j).iter().all(|&x| x <= 0.) {
                -x
            } else {
                x.abs()
            };
            m * axis.powr(p.into(), 12)
        })
    }
}

fn number(x: f64) -> Expr {
    if x.abs() < 1e9
        && let Some(q) = limit_denominator(x, 512)
        && (q.to_f64() - x).abs() < 1e-13 * x.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(x)
    }
}

fn power(x: f64) -> Option<i64> {
    let p = (12. * x).round();
    (p.abs() <= 144. && (12. * x - p).abs() < 0.21).then_some(p as i64)
}

fn solve(a: &Mat, b: &[f64]) -> Option<Vec<f64>> {
    if !a.is_finite() || !all_finite(b) {
        return None;
    }
    let fit = lstsq_gelsy(a, b, Some(1e-12)).ok()?;
    (fit.rank == a.cols() && all_finite(&fit.x)).then_some(fit.x)
}

fn trimmed(a: &Mat, b: &[f64]) -> Option<(Vec<f64>, f64)> {
    let mut c = solve(a, b)?;
    let mut r = vec![0.; b.len()];
    let mut ids: Vec<_> = (0..b.len()).collect();
    let n = 4 * b.len() / 5;
    for pass in 0..3 {
        for ((r, row), y) in r.iter_mut().zip(a.row_iter()).zip(b) {
            *r = (dot(row, &c) - y).abs();
        }
        ids.select_nth_unstable_by(n, |&i, &j| r[i].total_cmp(&r[j]));
        if pass == 2 || r[ids[n]] < 1e-13 {
            break;
        }
        let rhs: Vec<_> = ids[..n].iter().map(|&i| b[i]).collect();
        c = solve(&a.select_rows(&ids[..n]), &rhs)?;
    }
    Some((c, r[ids[n]]))
}

struct Logs {
    x: Mat,
    scale: Vec<f64>,
    y: Vec<f64>,
}

impl Logs {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        let mut a = Mat::from_fn(x.rows(), x.cols(), |i, j| x[(i, j)].abs().ln());
        let mut b: Vec<_> = y.iter().map(|v| v.abs().ln()).collect();
        if !a.is_finite() || !all_finite(&b) {
            return None;
        }
        let mu = mean(&b);
        for z in &mut b {
            *z -= mu;
        }
        let mut scale = Vec::with_capacity(a.cols());
        for j in 0..a.cols() {
            let m = a.row_iter().map(|r| r[j]).sum::<f64>() / y.len() as f64;
            let s = (a.row_iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
            if s < 1e-13 {
                return None;
            }
            for i in 0..a.rows() {
                a[(i, j)] = (a[(i, j)] - m) / s;
            }
            scale.push(s);
        }
        Some(Self { x: a, scale, y: b })
    }
}

#[derive(Clone, Copy)]
struct Axis {
    u: usize,
    v: Option<usize>,
    degree: i32,
}

struct Trend {
    axis: Axis,
    b: Vec<f64>,
    error: f64,
    points: Vec<(f64, usize)>,
}

fn weights<const K: usize>(w: &[(f64, usize)]) -> [f64; K] {
    let span = w[K - 1].0 - w[0].0;
    std::array::from_fn(|i| {
        let mut v = 1.;
        for j in 0..K {
            if i != j {
                v *= span / (w[i].0 - w[j].0);
            }
        }
        v
    })
}

impl Axis {
    fn trend(self, panel: &Panel, logs: &Logs) -> Option<Trend> {
        let cols = &panel.cols;
        let mut points: Vec<_> = cols
            .col(self.u)
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let t = (x / self.v.map_or(1., |v| cols.col(v)[i])).powi(self.degree);
                (t, i)
            })
            .collect();
        points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        points.dedup_by(|a, b| a.0 == b.0);
        if points.len() < 36 || !points.last()?.0.is_finite() {
            return None;
        }
        let d = cols.dimension();
        if d == 1 {
            return Some(Trend { axis: self, b: vec![0.], error: 0., points });
        }
        let n = (points.len() - 6).div_ceil(2);
        let mut a = Mat::zeros(n, d - 1);
        let mut b = Vec::with_capacity(n);
        for (row, w) in a.as_mut_slice().chunks_exact_mut(d - 1).zip(points.windows(7).step_by(2)) {
            let mut h = weights::<7>(w);
            let size = norm(&h);
            let mut z = 0.;
            for (p, &(_, i)) in h.iter_mut().zip(w) {
                *p /= size;
                z += *p * logs.y[i];
                let x = logs.x.row(i);
                axpy(*p, &x[..self.u], &mut row[..self.u]);
                axpy(*p, &x[self.u + 1..], &mut row[self.u..]);
            }
            b.push(z);
        }
        let (mut b, error) = trimmed(&a, &b)?;
        b.insert(self.u, 0.);
        for (e, s) in b.iter_mut().zip(&logs.scale) {
            *e /= s;
        }
        Some(Trend { axis: self, b, error, points })
    }
}

#[derive(Clone, Copy)]
struct Pole {
    a: f64,
    p: i64,
}

impl Trend {
    fn profile(&self, panel: &Panel, logs: &Logs) -> Option<Expr> {
        let b: Vec<_> = self.b.iter().copied().map(power).collect::<Option<_>>()?;
        let f: Vec<_> = logs
            .x
            .row_iter()
            .zip(&logs.y)
            .map(|(row, y)| y - row.iter().zip(&logs.scale).zip(&b).map(|((x, s), p)| x * s * *p as f64 / 12.).sum::<f64>())
            .collect();
        let center = self.points[self.points.len() / 2].0;
        let mut data = Vec::with_capacity(self.points.len());
        for w in self.points.windows(9) {
            let c = w[4].0;
            let h = weights::<9>(w);
            let mut d = 0.;
            let mut condition = 0.;
            for (j, &(t, k)) in w.iter().enumerate() {
                if j != 4 {
                    let a = (h[j] / h[4]) / (c - t);
                    d += a * (f[k] - f[w[4].1]);
                    condition += a.abs();
                }
            }
            if condition * (w[8].0 - w[0].0) < 3e4 {
                data.push(((c - center) / center, c * d));
            }
        }
        if data.len() < 16 {
            return None;
        }
        for degree in 1..=2 {
            let Some((r, mut poles)) = poles(&data, center, degree) else { continue };
            let mut powers = b.clone();
            powers[self.axis.u] += i64::from(self.axis.degree) * r;
            if let Some(v) = self.axis.v {
                powers[v] -= i64::from(self.axis.degree) * (r + poles.iter().map(|p| p.p).sum::<i64>());
            }
            let m = panel.carrier(&powers);
            let simple: Vec<_> = poles
                .iter()
                .map(|p| {
                    let a = limit_denominator(p.a, 64)?.to_f64();
                    ((a - p.a).abs() < 5e-5 * p.a.abs()).then_some(Pole { a, p: p.p })
                })
                .collect::<Option<_>>()
                .unwrap_or_default();
            if !simple.is_empty()
                && let Some(law) = self.emit(panel, &m, &simple)
            {
                return Some(law);
            }
            if self.refine(&f, r, &mut poles).is_some()
                && let Some(law) = self.emit(panel, &m, &poles)
            {
                return Some(law);
            }
        }
        None
    }

    fn refine(&self, f: &[f64], r: i64, poles: &mut [Pole]) -> Option<()> {
        let n = self.points.len();
        let mut a = Mat::zeros(n, poles.len() + 1);
        let mut b = vec![0.; n];
        for _ in 0..6 {
            for (i, &(t, k)) in self.points.iter().enumerate() {
                a[(i, 0)] = 1.;
                b[i] = f[k] - r as f64 / 12. * t.ln();
                for (j, p) in poles.iter().enumerate() {
                    let z = p.a * t;
                    let e = p.p as f64 / 12.;
                    a[(i, j + 1)] = e * z / (1. + z);
                    b[i] -= e * (1. + z).abs().ln();
                }
            }
            let step = solve(&a, &b)?;
            for (p, delta) in poles.iter_mut().zip(&step[1..]) {
                p.a *= 1. + delta;
            }
            if max_abs(&step[1..]) < 1e-13 {
                break;
            }
        }
        Some(())
    }

    fn shape(&self, m: &Expr, poles: &[Pole]) -> Option<(Expr, Expr)> {
        let u = Expr::sym(self.axis.u).powi(self.axis.degree.into());
        let v = self.axis.v.map_or_else(Expr::one, |j| Expr::sym(j).powi(self.axis.degree.into()));
        let mut top = m.clone();
        let mut bottom = Expr::one();
        for p in poles {
            if !p.a.is_finite() || p.a == 0. {
                return None;
            }
            let mut term = &v + number(p.a) * &u;
            if p.p % 12 != 0 && 1. + p.a * self.points[0].0 < 0. {
                term = -term;
            }
            if p.p < 0 {
                bottom = bottom * term.powr((-p.p).into(), 12);
            } else {
                top = top * term.powr(p.p.into(), 12);
            }
        }
        Some((top, bottom))
    }

    fn emit(&self, panel: &Panel, m: &Expr, poles: &[Pole]) -> Option<Expr> {
        let mut pole = poles[0];
        for _ in 0..5 {
            let factors = if poles.len() == 1 { std::slice::from_ref(&pole) } else { poles };
            let (top, bottom) = self.shape(m, factors)?;
            let mut z = predict(&top, &panel.cols)?;
            let d = predict(&bottom, &panel.cols)?;
            for (z, y) in z.iter_mut().zip(panel.y) {
                *z /= y;
            }
            let ratio: Vec<_> = z.iter().zip(&d).map(|(z, d)| z / d).collect();
            if !all_finite(&ratio) {
                return None;
            }
            let gain = 1. / median(&ratio);
            if !gain.is_finite() || gain == 0. {
                return None;
            }
            if poles.len() == 1
                && let Some(w) = weak(&panel.cols, self.axis, pole, &z, &d, gain)
            {
                if w.step.abs() > 2e-15 {
                    pole.a *= 1. - w.step;
                    continue;
                }
                let law = w.law(top, bottom, pole.a);
                return panel.accepts(&law).then_some(law);
            }
            let law = number(gain) * top / bottom;
            return panel.accepts(&law).then_some(law);
        }
        None
    }
}

fn poles(data: &[(f64, f64)], center: f64, degree: usize) -> Option<(i64, Vec<Pole>)> {
    let a = Mat::from_fn(data.len(), 2 * degree + 1, |i, j| {
        let (z, d) = data[i];
        if j <= degree { z.powi(j as i32) } else { -d * z.powi((j - degree) as i32) }
    });
    let rhs: Vec<_> = data.iter().map(|v| v.1).collect();
    let (b, error) = trimmed(&a, &rhs)?;
    if error > 0.05 {
        return None;
    }
    let p = |x: f64| b[0] + x * (b[1] + x * if degree == 2 { b[2] } else { 0. });
    let c = b[degree + 1];
    let d = if degree == 2 { b[4] } else { 0. };
    let r = power(p(-1.) / (1. - c + d))?;
    let h = if degree == 1 { -c } else { -0.5 * (c + (c * c - 4. * d).sqrt().copysign(c)) };
    let mut poles = Vec::with_capacity(degree);
    for &root in &[1. / h, h / d][..degree] {
        let a = -1. / ((1. + root) * center);
        let p = power(p(root) / ((1. + root) * (c + 2. * d * root)))?;
        if p != 0 && a.is_finite() {
            poles.push(Pole { a, p });
        }
    }
    (!poles.is_empty()).then_some((r, poles))
}

struct Correction {
    step: f64,
    gain: f64,
    delta: f64,
    term: Expr,
    power: i32,
}

impl Correction {
    fn law(self, top: Expr, bottom: Expr, scale: f64) -> Expr {
        let h = self.term.powi(i64::from(self.power.abs()));
        if self.power < 0 {
            let a = if self.delta == 1. / scale { scale } else { 1. / self.delta };
            number(self.gain * a) * top * &h / (Expr::one() + number(a) * bottom * h)
        } else {
            number(self.gain) * top / (bottom + number(self.delta) * h)
        }
    }
}

fn weak(cols: &Columns, axis: Axis, pole: Pole, z: &[f64], d: &[f64], gain: f64) -> Option<Correction> {
    let mut r: Vec<_> = z.iter().zip(d).map(|(z, d)| 1. - d / (gain * z)).collect();
    let mut jac: Vec<_> = r
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let t = cols.col(axis.u)[i] / axis.v.map_or(1., |j| cols.col(j)[i]);
            let q = pole.a * t.powi(axis.degree);
            (1. - v) * (pole.p as f64 / 12.) * q / (1. + q)
        })
        .collect();
    let center = mean(&jac);
    for v in &mut jac {
        *v -= center;
    }
    let length = dot(&jac, &jac);
    let project = |v: &mut [f64]| {
        let c = dot(v, &jac) / length;
        axpy(-c, &jac, v);
        c
    };
    let mu = mean(&r);
    for v in &mut r {
        *v -= mu;
    }
    let dr = project(&mut r);
    let total = dot(&r, &r);
    if !(total > 1e-32 * r.len() as f64) {
        return None;
    }
    let roundoff = (8. * f64::EPSILON).powi(2) * r.len() as f64;
    let mut best = None;
    let mut high = 0.6 * total;
    let mut h = vec![0.; r.len()];
    for i in 0..cols.dimension() {
        for j in i..cols.dimension() {
            for p in [-2, -1, 1, 2] {
                for k in 0..r.len() {
                    let x = cols.col(i)[k] * if i == j { 1. } else { cols.col(j)[k] };
                    h[k] = x.powi(p) / (gain * z[k]);
                }
                let m = mean(&h);
                for v in &mut h {
                    *v -= m;
                }
                let dh = project(&mut h);
                let size = dot(&h, &h);
                let slope = dot(&r, &h);
                let mut delta = slope / size;
                if let Some(a) = [pole.a, 1. / pole.a].into_iter().find(|a| (a - delta).abs() < 0.2 * a.abs() && (a - delta).powi(2) * size <= roundoff) {
                    delta = a;
                } else if total < roundoff {
                    continue;
                }
                let score = delta * (2. * slope - delta * size);
                if score > high {
                    high = score;
                    let step = dr - delta * dh;
                    best = Some((i, j, p, step, delta, gain * (1. - mu + delta * m + step * center)));
                }
            }
        }
    }
    let (i, j, power, step, delta, gain) = best?;
    if !all_finite(&[gain, step, delta]) || power < 0 && !all_finite(&[gain / delta, 1. / delta]) {
        return None;
    }
    let term = if i == j { Expr::sym(i) } else { Expr::sym(i) * Expr::sym(j) };
    Some(Correction { step, gain, delta, term, power })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=8).contains(&x.cols()) || y.len() < 24 || x.rows() != y.len() || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let floor = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
    let panel = Panel { cols: Columns::new(x), y, floor };
    if y.len() < 48 {
        return Logs::new(x, y)?.near_power(&panel);
    }
    if x.cols() > 1
        && let Some(law) = charts::shifted(&panel)
    {
        return Some(law);
    }
    let varies = |j: usize| panel.cols.col(j).iter().any(|a| a.abs() != x[(0, j)].abs());
    if !(0..x.cols()).all(varies) {
        let keep: Vec<_> = (0..x.cols()).filter(|&j| varies(j)).collect();
        if keep.is_empty() {
            return None;
        }
        let law = propose(&x.select_cols(&keep), y)?.substitute_inputs(&keep.into_iter().map(Expr::sym).collect::<Vec<_>>());
        return panel.accepts(&law).then_some(law);
    }
    if y.contains(&0.) || x.as_slice().contains(&0.) {
        let keep: Vec<_> = (0..y.len()).filter(|&i| y[i] != 0. && !x.row(i).contains(&0.)).collect();
        let law = propose(&x.select_rows(&keep), &keep.iter().map(|&i| y[i]).collect::<Vec<_>>())?;
        return panel.accepts(&law).then_some(law);
    }
    let logs = Logs::new(x, y)?;
    if let Some(law) = logs.near_power(&panel) {
        return Some(law);
    }
    let mut trends = Vec::new();
    for u in 0..x.cols() {
        for v in std::iter::once(None).chain((0..x.cols()).filter(|&j| j != u && logs.scale[j] <= logs.scale[u]).map(Some)) {
            if let Some(trend) = (Axis { u, v, degree: 2 }).trend(&panel, &logs)
                && (trend.error < 1e-3 || v.is_none() && trend.error < 0.03)
            {
                trends.push(trend);
            }
        }
    }
    trends.sort_unstable_by(|a, b| a.error.total_cmp(&b.error));
    for mut t in trends {
        if t.error < 1e-3
            && let Some(law) = t.profile(&panel, &logs)
        {
            return Some(law);
        }
        if t.axis.v.is_none()
            && let Some(law) = charts::affine(&panel, &t)
        {
            return Some(law);
        }
        if t.error < 1e-3 && panel.cols.col(t.axis.u).iter().all(|v| *v > 0.) && t.axis.v.is_none_or(|j| panel.cols.col(j).iter().all(|v| *v > 0.)) {
            t.axis.degree = 1;
            for (p, i) in &mut t.points {
                *p = panel.cols.col(t.axis.u)[*i] / t.axis.v.map_or(1., |v| panel.cols.col(v)[*i]);
            }
            if let Some(law) = t.profile(&panel, &logs).or_else(|| t.secant(&panel)) {
                return Some(law);
            }
        }
    }
    charts::binomial(&panel, &logs)
}
