use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{lstsq, max_abs, mean, median};
use eqfind_core::{Columns, Expr, Mat, Node};

fn decimal(v: f64) -> Option<(u32, f64)> {
    let mut scale = 1.;
    for digits in 0..=10 {
        let q = (v * scale).round() / scale;
        if (v - q).abs() <= 1e-13 * v.abs().max(1.) {
            return Some((digits, q));
        }
        scale *= 10.;
    }
    None
}

fn short(v: f64) -> Expr {
    constant(decimal(v).map_or(v, |(_, q)| q))
}

struct Panel<'a> {
    cols: Columns,
    y: &'a [f64],
}

impl Panel<'_> {
    fn verify(&self, law: Expr) -> Option<Expr> {
        let p = predict(&law, &self.cols)?;
        let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        (p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) && fvu(&p, self.y)? <= 1e-22).then_some(law)
    }
}

#[derive(Clone, Copy)]
enum Field {
    Axis(usize),
    Sum(usize, usize),
    Difference(usize, usize),
    Product(usize, usize),
}

impl Field {
    fn value(self, cols: &Columns, i: usize) -> f64 {
        let x = |j| cols.col(j)[i];
        match self {
            Self::Axis(j) => x(j),
            Self::Sum(j, k) => x(j) + x(k),
            Self::Difference(j, k) => x(j) - x(k),
            Self::Product(j, k) => x(j) * x(k),
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::Axis(j) => x(j),
            Self::Sum(j, k) => x(j) + x(k),
            Self::Difference(j, k) => x(j) - x(k),
            Self::Product(j, k) => x(j) * x(k),
        }
    }
}

fn fields(d: usize) -> Vec<Field> {
    let mut out = Vec::new();
    for i in 0..d {
        out.extend([Field::Axis(i), Field::Product(i, i)]);
        for j in i + 1..d {
            out.extend([Field::Sum(i, j), Field::Difference(i, j), Field::Product(i, j)]);
        }
    }
    out
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let (xc, yc) = (mean(x), mean(y));
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for (&u, &v) in x.iter().zip(y) {
        let (a, b) = (u - xc, v - yc);
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    xy / (xx * yy).sqrt()
}

fn factor(d: usize, terms: &[Field], coeff: &[f64], tol: f64) -> Option<Expr> {
    let edges = || {
        terms.iter().zip(&coeff[1..]).filter_map(|(&term, &c)| match term {
            Field::Product(i, j) if c.abs() > tol => Some((i, j, c)),
            _ => None,
        })
    };
    let (a, b, scale) = edges().max_by(|u, v| u.2.abs().total_cmp(&v.2.abs()))?;
    for (j, pivot) in [(a, b), (b, a)] {
        if edges().any(|(i, k, _)| (i == j) == (k == j)) {
            continue;
        }
        let shift = coeff[1 + pivot] / scale;
        let mut line = Vec::new();
        let mut matches = (shift * coeff[1 + j] - coeff[0]).abs() <= tol;
        for i in 0..d {
            if i == j {
                continue;
            }
            let edge = edges().find(|&(u, v, _)| u == i || v == i).map_or(0., |t| t.2);
            matches &= (edge * shift - coeff[1 + i]).abs() <= tol;
            if edge != 0. {
                line.push(short(edge / scale) * Expr::sym(i));
            }
        }
        if matches {
            line.push(short(coeff[1 + j] / scale));
            return Some(short(scale) * (Expr::sym(j) + short(shift)) * Expr::sum(line));
        }
    }
    None
}

impl Panel<'_> {
    fn polynomial(&self, fields: &[Field]) -> Option<Expr> {
        let n = self.y.len();
        let ly: Vec<_> = self.y.iter().map(|t| t.abs().ln()).collect();
        let mut z = vec![0.; n];
        let mut hits = Vec::new();
        for &field in fields {
            for (i, t) in z.iter_mut().enumerate() {
                *t = field.value(&self.cols, i).tan().abs().ln();
            }
            let score = correlation(&z, &ly);
            if score.abs() > 0.38 {
                hits.push((score, field));
            }
        }
        if hits.is_empty() {
            return None;
        }
        hits.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        let d = self.cols.dimension();
        let mut terms: Vec<_> = (0..d).map(Field::Axis).collect();
        for j in 0..d {
            terms.extend((0..=j).map(|k| Field::Product(k, j)));
        }
        if n < 2 * terms.len() + 2 {
            return None;
        }
        let design = Mat::from_fn(n, terms.len() + 1, |i, j| if j == 0 { 1. } else { terms[j - 1].value(&self.cols, i) });
        for (score, field) in hits.into_iter().take(3) {
            for (i, v) in z.iter_mut().enumerate() {
                let t = field.value(&self.cols, i).tan();
                *v = if score > 0. { self.y[i] / t } else { self.y[i] * t };
            }
            if !z.iter().all(|t| t.is_finite()) {
                continue;
            }
            let fit = lstsq(&design, &z, Some(1e-12)).ok()?;
            let tol = max_abs(&fit.x) * 1e-12;
            let active: Vec<_> = fit.x.iter().enumerate().filter(|(_, c)| c.abs() > tol).collect();
            if active.is_empty() || active.len() > 12 {
                continue;
            }
            let restore = |q: Expr| if score > 0. { q * field.expr().tan() } else { q / field.expr().tan() };
            if let Some(q) = factor(d, &terms, &fit.x, tol)
                && let Some(law) = self.verify(restore(q))
            {
                return Some(law);
            }
            for snap in [true, false] {
                let q = Expr::sum(
                    active
                        .iter()
                        .map(|&(i, &v)| {
                            let c = if snap { short(v) } else { Expr::float(v) };
                            if i == 0 { c } else { c * terms[i - 1].expr() }
                        })
                        .collect::<Vec<_>>(),
                );
                if let Some(law) = self.verify(restore(q)) {
                    return Some(law);
                }
            }
        }
        None
    }
}

fn envelope(x: &[f64], z: &[f64], sorted: &[usize]) -> Option<[f64; 2]> {
    let mut hull: Vec<usize> = Vec::with_capacity(sorted.len());
    for &i in sorted {
        while hull.len() >= 2 {
            let j = hull[hull.len() - 1];
            let k = hull[hull.len() - 2];
            if (z[j] - z[k]) * (x[i] - x[j]) > (z[i] - z[j]) * (x[j] - x[k]) {
                break;
            }
            hull.pop();
        }
        hull.push(i);
    }
    let middle = x[sorted[sorted.len() / 2]];
    let pair = hull.windows(2).find(|p| x[p[0]] <= middle && middle <= x[p[1]])?;
    let (j, k) = (pair[0], pair[1]);
    let a = (z[k] - z[j]) / (x[k] - x[j]);
    Some([a, z[j] - a * x[j]])
}

struct Section<'a> {
    table: &'a Panel<'a>,
    z: &'a [f64],
    restore: &'a dyn Fn(Expr) -> Expr,
}

#[derive(Clone, Copy)]
struct Shape {
    axis: Option<usize>,
    a: f64,
    b: f64,
}

impl Shape {
    fn value(self, cols: &Columns, i: usize) -> (f64, f64) {
        match self.axis {
            Some(j) => (0., self.a * cols.col(j)[i] + self.b),
            None => (self.b, self.a),
        }
    }
}

#[derive(Clone, Copy)]
enum Carrier {
    Offset(Option<Field>),
    Modulated { field: Field, extra: Option<usize>, sine: bool },
}

impl Carrier {
    fn chart(self, cols: &Columns, i: usize) -> (f64, f64) {
        match self {
            Self::Offset(p) => (p.map_or(0., |f| f.value(cols, i)), 1.),
            Self::Modulated { field, extra, sine } => {
                let p = field.value(cols, i) * extra.map_or(1., |k| cols.col(k)[i]);
                (0., if sine { p.sin() } else { p.cos() })
            }
        }
    }

    fn wave(self, line: Expr, turn: i32) -> Expr {
        match self {
            Self::Offset(field) => {
                let arg = if let Some(p) = field { line + p.expr() } else { line };
                match turn.rem_euclid(4) {
                    0 => arg.cos(),
                    1 => -arg.sin(),
                    2 => -arg.cos(),
                    _ => arg.sin(),
                }
            }
            Self::Modulated { field, extra, sine } => {
                let p = match (field, extra) {
                    (Field::Product(_, j), Some(k)) if k < j => Expr::raw(Node::Mul(Box::new([field.expr(), Expr::sym(k)]))),
                    (_, Some(k)) => field.expr() * Expr::sym(k),
                    (_, None) => field.expr(),
                };
                (line * if sine { p.sin() } else { p.cos() }).cos()
            }
        }
    }
}

impl Section<'_> {
    fn fit(&self, mut shape: Shape, carrier: Carrier, slope: usize, mut rate: f64, mut phase: f64, patch: Option<&[usize]>) -> Option<Expr> {
        let cols = &self.table.cols;
        let x = cols.col(slope);
        let n = patch.map_or(self.z.len(), <[usize]>::len);
        let mut residual = vec![0.; n];
        let mut jac = Mat::zeros(n, if shape.axis.is_some() { 4 } else { 3 });
        for _ in 0..7 {
            for i in 0..n {
                let k = patch.map_or(i, |rows| rows[i]);
                let (p, u) = carrier.chart(cols, k);
                let (s, c) = (p + (rate * x[k] + phase) * u).sin_cos();
                let (offset, gain) = shape.value(cols, k);
                residual[i] = self.z[k] - offset - gain * c;
                jac[(i, 0)] = -gain * s * u;
                jac[(i, 1)] = jac[(i, 0)] * x[k];
                if let Some(j) = shape.axis {
                    jac[(i, 2)] = c;
                    jac[(i, 3)] = c * cols.col(j)[k];
                } else {
                    jac[(i, 2)] = 1.;
                }
            }
            let delta = lstsq(&jac, &residual, Some(1e-12)).ok()?.x;
            phase += delta[0];
            rate += delta[1];
            shape.b += delta[2];
            if shape.axis.is_some() {
                shape.a += delta[3];
            }
            if max_abs(&delta) < 1e-13 {
                break;
            }
        }
        if patch.is_some() {
            if !(0..12).all(|i| {
                let (p, u) = carrier.chart(cols, i);
                let pred = shape.b + shape.a * (p + (rate * x[i] + phase) * u).cos();
                (pred - self.z[i]).abs() < 0.01
            }) {
                return None;
            }
            if let Some(law) = self.fit(shape, carrier, slope, rate, phase, None) {
                return Some(law);
            }
            if let Carrier::Modulated { field: Field::Product(i, j), extra: Some(k), sine } = carrier {
                for (a, b) in [(i, j), (j, i)] {
                    if b == k {
                        continue;
                    }
                    let alt = Carrier::Modulated { field: Field::Product(a, k), extra: Some(b), sine };
                    if let Some(law) = self.fit(shape, alt, slope, rate, phase, None) {
                        return Some(law);
                    }
                }
            }
            return None;
        }
        let turn = if matches!(carrier, Carrier::Offset(_)) {
            (-2..=2).filter_map(|k| decimal(phase - f64::from(k) * FRAC_PI_2).map(|(digits, _)| (digits, k))).min().map_or(0, |(_, k)| k)
        } else {
            0
        };
        for snap in [true, false] {
            let number = |x| if snap { short(x) } else { Expr::float(x) };
            let quadrant = if snap { turn } else { 0 };
            let wave = carrier.wave(number(rate) * Expr::sym(slope) + number(phase - f64::from(quadrant) * FRAC_PI_2), quadrant);
            let inner = match shape.axis {
                Some(j) => (number(shape.a) * Expr::sym(j) + number(shape.b)) * wave,
                None => number(shape.b) + number(shape.a) * wave,
            };
            if let Some(law) = self.table.verify((self.restore)(inner)) {
                return Some(law);
            }
        }
        if matches!(carrier, Carrier::Modulated { .. }) && max_abs(&residual) < 1e-8 {
            for b in [phase, phase.next_down(), phase.next_up()] {
                for (i, t) in residual.iter_mut().enumerate() {
                    let (_, w) = carrier.chart(cols, i);
                    *t = self.z[i] - shape.a * ((rate * x[i] + b) * w).cos();
                }
                let center = median(&residual);
                let wave = carrier.wave(Expr::float(rate) * Expr::sym(slope) + Expr::float(b), 0);
                let inner = Expr::float(center) + short(shape.a) * wave;
                if let Some(law) = self.table.verify((self.restore)(inner)) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn wave(&self, fields: &[Field], shape: Shape) -> Option<Expr> {
        let cols = &self.table.cols;
        let unit = if shape.axis.is_none() { 1. } else { max_abs(self.z) };
        if !(unit > 0. && unit.is_finite()) {
            return None;
        }
        let mut reliable = Vec::new();
        let mut m2 = 0.;
        let mut count = 0;
        for (i, &z) in self.z.iter().enumerate() {
            let (origin, gain) = shape.value(cols, i);
            let v = z - origin;
            if !(v.abs() <= gain.abs() + 0.025 * unit) {
                return None;
            }
            if gain.abs() > 0.15 * unit {
                let w = v / gain;
                m2 += w * w;
                count += 1;
                if w.abs() < 0.8 && gain.abs() > 0.4 * unit {
                    reliable.push((i, w));
                }
            }
        }
        if reliable.len() < 10 || !(0.35..0.65).contains(&(m2 / count as f64)) {
            return None;
        }
        let mut fits = 0;
        for slope in 0..cols.dimension() {
            let x = cols.col(slope);
            let &(i, u) = reliable.iter().min_by(|a, b| x[a.0].total_cmp(&x[b.0]))?;
            let &(j, v) = reliable.iter().max_by(|a, b| x[a.0].total_cmp(&x[b.0]))?;
            let width = x[j] - x[i];
            if width <= 0. {
                continue;
            }
            let turns = (12. * width / TAU).ceil().min(64.) as i32;
            let (u, v) = (u.acos(), v.acos());
            for field in std::iter::once(None).chain(fields.iter().copied().map(Some)) {
                let p = |k| field.map_or(0., |f| f.value(cols, k));
                let base = p(i);
                for a in [u, -u] {
                    for b in [v, -v] {
                        let diff = (b - a - (p(j) - base) + PI).rem_euclid(TAU) - PI;
                        for k in -turns..=turns {
                            let rate = (diff + k as f64 * TAU) / width;
                            if !reliable.iter().take(12).all(|&(t, w)| ((p(t) - base + rate * (x[t] - x[i]) + a).cos() - w).abs() < 0.07) {
                                continue;
                            }
                            fits += 1;
                            if fits > 12 {
                                return None;
                            }
                            let phase = (a - base - rate * x[i] + PI).rem_euclid(TAU) - PI;
                            if let Some(law) = self.fit(shape, Carrier::Offset(field), slope, rate, phase, None) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn nested(&self, fields: &[Field], centre: f64, gap: f64) -> Option<Expr> {
        const M: usize = 10;
        let cols = &self.table.cols;
        let d = cols.dimension();
        let mut order: Vec<_> = (0..self.z.len()).collect();
        let angles: Vec<_> = self.z.iter().map(|z| (z - centre).clamp(-1., 1.).acos()).collect();
        let mut fits = 0;
        for slope in 0..d {
            let x = cols.col(slope);
            order.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]));
            for sign in [1., -1.] {
                let angle = |i: usize| if sign > 0. { angles[i] } else { PI - angles[i] };
                let mut best = 0.8 * M as f64;
                let mut patch = None;
                for rows in order.windows(M) {
                    let energy = rows.iter().map(|&i| angle(i).powi(2)).sum();
                    if energy < best {
                        best = energy;
                        patch = Some(rows);
                    }
                }
                let Some(rows) = patch else { continue };
                let theta: [f64; M] = std::array::from_fn(|i| angle(rows[i]));
                let tol = (2. * gap.sqrt()).clamp(0.004, 0.07).min(0.2 * max_abs(&theta));
                let at = |i: usize| x[rows[i]];
                for &field in fields {
                    let first = match field {
                        Field::Axis(_) => d,
                        Field::Product(_, j) => j,
                        _ => 0,
                    };
                    for k in first..=d {
                        for sine in [true, false] {
                            let carrier = Carrier::Modulated { field, extra: (k < d).then_some(k), sine };
                            let u: [f64; M] = std::array::from_fn(|i| carrier.chart(cols, rows[i]).1.abs());
                            let (mut pair, mut score) = (None, 0.);
                            for j in 1..M {
                                for i in 0..j {
                                    let weight = (at(j) - at(i)) * (theta[i] * u[i]).min(theta[j] * u[j]);
                                    if weight > score {
                                        score = weight;
                                        pair = Some((i, j));
                                    }
                                }
                            }
                            let Some((i, j)) = pair else { continue };
                            let a = theta[i] / u[i];
                            for b in [theta[j] / u[j], -theta[j] / u[j]] {
                                let rate = (b - a) / (at(j) - at(i));
                                let phase = a - rate * at(i);
                                if !(0..M).all(|h| ((rate * at(h) + phase).abs() * u[h] - theta[h]).abs() < tol) {
                                    continue;
                                }
                                let shape = Shape { axis: None, a: sign, b: centre };
                                if let Some(law) = self.fit(shape, carrier, slope, rate, phase, Some(rows)) {
                                    return Some(law);
                                }
                                fits += 1;
                                if fits == 12 {
                                    return None;
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn search(&self, fields: &[Field], mag: &mut [f64]) -> Option<Expr> {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (&z, a) in self.z.iter().zip(mag.iter_mut()) {
            if !z.is_finite() {
                return None;
            }
            lo = lo.min(z);
            hi = hi.max(z);
            *a = z.abs();
        }
        if (1.95..=2.00000001).contains(&(hi - lo)) {
            let centre = 0.5 * (hi + lo);
            let shape = Shape { axis: None, a: 1., b: centre };
            if let Some(law) = self.nested(fields, centre, (2. - (hi - lo)).abs()).or_else(|| self.wave(fields, shape)) {
                return Some(law);
            }
        }
        if !(lo < 0. && hi > 0. && lo.abs().min(hi) > 0.4 * lo.abs().max(hi)) {
            return None;
        }
        let avg = mean(mag);
        let ss = mag.iter().map(|t| (t - avg).powi(2)).sum::<f64>();
        for j in 0..self.table.cols.dimension() {
            let x = self.table.cols.col(j);
            let score = correlation(x, mag);
            let folded = score.abs() <= 0.45;
            if folded {
                let origin = mean(x);
                let (mut h, mut hh, mut cross) = (0., 0., 0.);
                for (&v, &m) in x.iter().zip(mag.iter()) {
                    let r = (v - origin).abs();
                    h += r;
                    hh += r * r;
                    cross += r * (m - avg);
                }
                if !(cross > 0.45 * ((hh - h * h / x.len() as f64) * ss).sqrt()) {
                    continue;
                }
            } else if !score.is_finite() {
                continue;
            }
            let mut order: Vec<_> = (0..x.len()).collect();
            order.sort_unstable_by(|&i, &k| x[i].total_cmp(&x[k]));
            let (left, right) = order.split_at(order.len() / 2);
            let (first, second) = if score < 0. { (left, right) } else { (right, left) };
            for flank in [first, second].into_iter().take(1 + usize::from(folded)) {
                if let Some([a, b]) = envelope(x, mag, flank)
                    && let Some(law) = self.wave(fields, Shape { axis: Some(j), a, b })
                {
                    return Some(law);
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(2..=9).contains(&d) || n < 48 || y.len() != n {
        return None;
    }
    let table = Panel { cols: Columns::new(x), y };
    let fields = fields(d);
    if let Some(law) = table.polynomial(&fields) {
        return Some(law);
    }
    let mut z = vec![0.; n];
    let mut mag = vec![0.; n];
    for j in 0..=d {
        for k in 0..=d {
            if j == k && j != d {
                continue;
            }
            let at = |a, i| if a == d { 1. } else { table.cols.col(a)[i] };
            let var = |a| if a == d { Expr::one() } else { Expr::sym(a) };
            for i in 0..n {
                z[i] = y[i] * at(k, i) / at(j, i);
            }
            for inverse in [false, true] {
                if inverse {
                    for t in &mut z {
                        *t = t.recip();
                    }
                }
                let restore = |wave: Expr| if inverse { var(j) / (var(k) * wave) } else { var(j) * wave / var(k) };
                let section = Section { table: &table, z: &z, restore: &restore };
                if let Some(law) = section.search(&fields, &mut mag) {
                    return Some(law);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, text: &str) {
        let mut rng = Generator::new(7183);
        let mut sample = |n| Mat::from_vec(n, d, rng.uniform_vec(-6., 6., n * d));
        let x = sample(384);
        let expected = parse(text).unwrap();
        let mut y = Columns::new(&x).eval(&expected);
        let law = propose(&x, &y).unwrap_or_else(|| panic!("missed {text}"));
        let test = Columns::new(&sample(87));
        assert!(fvu(&test.eval(&law), &test.eval(&expected)).unwrap() < 1e-22, "{text} -> {law}");
        let last = y.last_mut().unwrap();
        *last = -*last;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn polynomial_sections_in_both_orientations() {
        transfer(4, "(x2**2-x3*x1+0.71*x0-0.15)/tan(x1-x0)");
        transfer(3, "(1.27+x1)*(x0-0.38*x2+0.8)*tan(x2*x0)");
    }

    #[test]
    fn shared_phase_and_envelope_coordinates() {
        transfer(4, "(0.81*x3+2.7)*x2*sin(x0*x3-1.752*x1+0.38)");
        transfer(3, "x2/(1.274+cos(x1*x0+3.356*x2-0.28))");
        transfer(5, "x3*(0.68*x0+0.12)*cos(x1-x2-2.317*x0-0.18)/x4");
    }

    #[test]
    fn first_lobes_at_both_endpoints() {
        transfer(4, "x3/(0.42-cos((2.3*x0+1.01)*cos((x1-x2)*x3)))");
        transfer(4, "x1*(cos((x3-0.914)*sin(x0+x2))+1.16)");
    }
}
