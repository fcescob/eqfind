use std::f64::consts::{FRAC_PI_2, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, max_abs, mean, norm, std};
use eqfind_core::{Columns, Expr, Mat};

#[derive(Clone, Copy)]
enum Atom {
    One,
    Power(usize, i32),
    Product(usize, usize),
    Ratio(usize, usize),
}

impl Atom {
    fn value(self, row: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Power(j, k) if k >= 3 => row[j].powf(f64::from(k)),
            Self::Power(j, k) => row[j].powi(k),
            Self::Product(j, k) => row[j] * row[k],
            Self::Ratio(j, k) => row[j] / row[k],
        }
    }

    fn expr(self, floating: bool) -> Expr {
        match self {
            Self::One => Expr::one(),
            Self::Power(j, k) if floating && k >= 3 => Expr::sym(j).pow(&Expr::float(f64::from(k))),
            Self::Power(j, k) => Expr::sym(j).powi(i64::from(k)),
            Self::Product(j, k) => Expr::sym(j) * Expr::sym(k),
            Self::Ratio(j, k) => Expr::sym(j) / Expr::sym(k),
        }
    }
}

struct Term {
    atom: Atom,
    v: Vec<f64>,
    spread: f64,
}

fn terms(x: &Mat) -> Vec<Term> {
    let mut list = Vec::new();
    let mut add = |atom: Atom| {
        let v: Vec<_> = x.row_iter().map(|row| atom.value(row)).collect();
        let spread = std(&v) * (v.len() as f64).sqrt();
        if spread.is_finite() && (spread > 0. || matches!(atom, Atom::One | Atom::Power(_, 1))) {
            list.push(Term { atom, v, spread });
        }
    };
    add(Atom::One);
    for k in [1, 2, 3, 4, 5, -1] {
        for j in 0..x.cols() {
            add(Atom::Power(j, k));
        }
    }
    for j in 0..x.cols() {
        for k in 0..j {
            add(Atom::Product(k, j));
            add(Atom::Ratio(k, j));
            add(Atom::Ratio(j, k));
        }
    }
    let group = |a| match a {
        Atom::One => 0,
        Atom::Power(_, 1) => 1,
        _ => 2,
    };
    list.sort_unstable_by(|a, b| {
        group(a.atom).cmp(&group(b.atom)).then_with(|| a.spread.total_cmp(&b.spread)).then_with(|| a.v.partial_cmp(&b.v).unwrap_or(std::cmp::Ordering::Equal))
    });
    list
}

fn background(bank: &[Term], y: &[f64]) -> Option<(Vec<usize>, Vec<f64>)> {
    let mut keep = Vec::new();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut r = y.to_vec();
    let floor = 1e-11 * norm(y);
    let mut remaining: Vec<_> = bank.iter().map(|t| t.spread * t.spread).collect();
    let mut j = 0;
    loop {
        let mut v = bank[j].v.clone();
        for b in &basis {
            axpy(-dot(&v, b), b, &mut v);
        }
        let length = norm(&v);
        if !(length > 1e-10 * bank[j].spread) {
            return None;
        }
        v.iter_mut().for_each(|x| *x /= length);
        axpy(-dot(&r, &v), &v, &mut r);
        basis.push(v);
        keep.push(j);
        let size = norm(&r);
        if !(size > floor) {
            return None;
        }
        let mut best = 0.28 * size;
        j = 0;
        for (k, t) in bank.iter().enumerate().skip(1) {
            if keep.len() > 1 {
                remaining[k] -= dot(&t.v, basis.last()?).powi(2);
            }
            if remaining[k] <= 1e-14 * t.spread.powi(2) || keep.contains(&k) {
                continue;
            }
            let score = dot(&t.v, &r).abs() / remaining[k].sqrt();
            if score > best {
                (best, j) = (score, k);
            }
        }
        if j == 0 || keep.len() >= 6 {
            return Some((keep, r));
        }
    }
}

fn direction(bank: &[Term], r: &[f64], d: usize) -> Option<Vec<f64>> {
    let energy = dot(r, r) / r.len() as f64;
    let w: Vec<_> = r.iter().map(|v| v * v / energy - 1.).collect();
    let a = Mat::from_fn(r.len(), d + 1, |i, j| if j == 0 { 1. } else { bank[j].v[i] / bank[j].spread * (r.len() as f64).sqrt() });
    let mut v = vec![1.; d + 1];
    let mut m = vec![0.; r.len()];
    for _ in 0..10 {
        for (x, row) in m.iter_mut().zip(a.row_iter()) {
            *x = dot(&v, row);
        }
        v.fill(0.);
        for ((&x, &y), row) in m.iter().zip(&w).zip(a.row_iter()) {
            axpy(x * y, row, &mut v);
        }
        let s = norm(&v);
        v.iter_mut().for_each(|x| *x /= s);
    }
    let square: Vec<_> = m.iter().map(|x| x * x).collect();
    (dot(&square, &w) > 0.36 * std(&square) * std(&w) * r.len() as f64).then_some(m)
}

struct Band<'a> {
    bank: &'a [Term],
    y: &'a [f64],
    base: Vec<usize>,
    amps: usize,
    rows: Vec<usize>,
    edge: Vec<f64>,
    z: Vec<f64>,
}

impl Band<'_> {
    fn width(&self) -> usize {
        self.base.len() + self.amps
    }

    fn eval(&self, coef: &[f64], i: usize) -> (f64, f64) {
        let center = self.base.iter().zip(coef).map(|(&j, c)| c * self.bank[j].v[i]).sum();
        let scale = (0..self.amps).map(|j| coef[self.base.len() + j] * self.bank[j].v[i]).sum();
        (center, scale)
    }

    fn envelope(&mut self, sign: Option<&[f64]>) -> Option<()> {
        let n = self.rows.len();
        let p = self.width();
        let mut a = Mat::zeros(2 * n, p);
        let mut b = vec![0.; n * 2];
        const INSIDE: f64 = 0.001;
        let weight = |gap: f64| if gap > 0. { 1. } else { INSIDE };
        let cost = |coeff: &[f64]| {
            self.rows
                .iter()
                .map(|&i| {
                    let (mid, amp) = self.eval(coeff, i);
                    let scale = sign.map_or(1., |v| v[i].signum()) * amp;
                    let r = self.y[i] - mid;
                    let penalty = |gap: f64| (weight(gap) * gap).powi(2);
                    penalty(r - scale) + penalty(-r - scale)
                })
                .sum::<f64>()
        };
        let mut edge = vec![0.; p];
        let mut loss = f64::INFINITY;
        for _ in 0..32 {
            let mut changed = false;
            for (r, &i) in self.rows.iter().enumerate() {
                let (mid, amp) = self.eval(&edge, i);
                let s = sign.map_or(1., |v| v[i].signum());
                for (j, side) in [1., -1.].into_iter().enumerate() {
                    let k = 2 * r + j;
                    let weight = weight(side * (self.y[i] - mid) - s * amp);
                    let row = a.row_mut(k);
                    if row[0] == weight {
                        continue;
                    }
                    changed = true;
                    for (dst, &col) in row.iter_mut().zip(&self.base) {
                        *dst = self.bank[col].v[i] * weight;
                    }
                    for (l, dst) in row[self.base.len()..].iter_mut().enumerate() {
                        *dst = side * s * weight * self.bank[l].v[i];
                    }
                    b[k] = weight * self.y[i];
                }
            }
            if !changed {
                break;
            }
            let fit = lstsq_gelsy(&a, &b, Some(1e-13)).ok()?;
            if fit.rank < p {
                return None;
            }
            let mut next = fit.x;
            for _ in 0..14 {
                let value = cost(&next);
                if value <= loss {
                    loss = value;
                    break;
                }
                for (u, v) in next.iter_mut().zip(&edge) {
                    *u = 0.5 * (*u + v);
                }
            }
            edge = next;
        }
        self.edge = edge;
        self.z.resize(self.y.len(), 0.);
        for &i in &self.rows {
            let (mid, amp) = self.eval(&self.edge, i);
            let z = (self.y[i] - mid) / amp;
            if !(z.abs() < 1.08) {
                return None;
            }
            self.z[i] = z.clamp(-1., 1.);
        }
        Some(())
    }
}

fn shape(c: f64, power: i32) -> (f64, f64) {
    match power {
        1 => (c, 1.),
        4 => (0.5 * (1. + c).powi(2) - 1., 1. + c),
        p => (c.powi(p), f64::from(p) * c.powi(p - 1)),
    }
}

struct Lift<'a> {
    band: &'a Band<'a>,
    power: i32,
    sign: f64,
    turns: Vec<f64>,
    slope: Vec<f64>,
}

impl<'a> Lift<'a> {
    fn new(band: &'a Band<'a>, power: i32, sign: f64) -> Self {
        let mut turns = vec![0.; band.y.len()];
        let mut slope = turns.clone();
        for &i in &band.rows {
            let z = sign * band.z[i];
            let c = match power {
                1 => z,
                4 => (2. * (1. + z)).sqrt() - 1.,
                p => z.abs().powf(1. / f64::from(p)).copysign(z),
            };
            slope[i] = (1. - c * c).sqrt() * shape(c, power).1;
            turns[i] = c.acos() / TAU;
        }
        Self { band, power, sign, turns, slope }
    }

    fn search(&self, input: &Input<'_>, pairs: bool) -> Option<Expr> {
        let bank = self.band.bank;
        let mut rows = self.band.rows.clone();
        if self.power != 1 || self.band.amps > 1 {
            rows.retain(|&i| self.slope[i] > 0.45);
        }
        if rows.len() < 12 {
            return None;
        }
        for (t, term) in bank.iter().enumerate().skip(1) {
            let v = &term.v;
            rows.sort_unstable_by(|&i, &j| v[i].abs().total_cmp(&v[j].abs()));
            let scan = |u| {
                let model = Model { input, lift: self, t, u, rows: &rows };
                model.aliases()
            };
            if pairs {
                for u in 1..t {
                    if let Some(expr) = scan(u) {
                        return Some(expr);
                    }
                }
            } else if let Some(expr) = scan(0) {
                return Some(expr);
            }
        }
        None
    }
}

struct Input<'a> {
    cols: &'a Columns,
    y: &'a [f64],
    divisor: usize,
}

struct Model<'a> {
    input: &'a Input<'a>,
    lift: &'a Lift<'a>,
    t: usize,
    u: usize,
    rows: &'a [usize],
}

impl Model<'_> {
    fn aliases(&self) -> Option<Expr> {
        let bank = self.lift.band.bank;
        let t = &bank[self.t].v;
        let u = &bank[self.u].v;
        let two = self.u != 0;
        let slope = &self.lift.slope;
        let rows = &self.rows[..if self.lift.band.amps > 1 { 9 } else { 8 }];
        let a = *rows.iter().max_by(|&&i, &&j| slope[i].total_cmp(&slope[j]))?;
        let dx = |i: usize| t[i] - t[a];
        let dy = |i: usize| if two { u[i] - u[a] } else { 0. };
        let mut best = 0.;
        let (mut b, mut c) = (a, a);
        for &i in rows {
            for &j in if two { rows } else { &rows[..1] } {
                let det = if two { dx(i) * dy(j) - dx(j) * dy(i) } else { dx(i) };
                let score = det.abs() * (0.15 + slope[i]) * (0.15 + slope[j]);
                if score > best {
                    (best, b, c) = (score, i, if two { j } else { a });
                }
            }
        }
        if !(best > 0.) {
            return None;
        }
        let det = if two { dx(b) * dy(c) - dx(c) * dy(b) } else { dx(b) };
        let l = if two { dy(c) / det } else { 1. / det };
        let m = -dy(b) / det;
        let n = -dx(c) / det;
        let p = if two { dx(b) / det } else { 0. };
        let turns = &self.lift.turns;
        let mut strips = [(0., 0., 0., 0.); 8];
        let mut count = 0;
        for &i in rows {
            if i == a || i == b || i == c {
                continue;
            }
            let x = dx(i) * l + dy(i) * n;
            let y = dx(i) * m + dy(i) * p;
            let width = if self.lift.band.amps > 1 { 0.047 } else { 0.014 + 0.006 / (0.25 + slope[i]) };
            strips[count] = (x, y, turns[i], width);
            count += 1;
        }
        let strips = &strips[..count];
        let mut trials = 0;
        let mut visit = |w: f64, v: f64| {
            if trials == 12
                || !strips.iter().all(|&(x, y, target, width)| {
                    let angle = turns[a] + x * w + y * v;
                    ((angle - angle.round_ties_even()).abs() - target).abs() <= width
                })
            {
                return None;
            }
            trials += 1;
            let alpha = TAU * (l * w + m * v);
            let beta = TAU * (n * w + p * v);
            let offset = TAU * turns[a] - alpha * t[a] - beta * u[a];
            self.refine([offset % TAU, alpha, beta])
        };
        let shifts = |i, radius: i32| {
            (-radius..=radius).flat_map(move |k| {
                let d = f64::from(k) - turns[a];
                [d + turns[i], d - turns[i]]
            })
        };
        if !two {
            return shifts(b, 1024).find_map(|w| visit(w, 0.));
        }

        const R: i32 = 15;
        let mut masks = [[0u64; 32]; 3];
        let mut vertical = [0.; 4 * R as usize + 2];
        let bins = if strips.iter().all(|s| s.3 < 1. / 32.) { 32 } else { 16 };
        let bin = |x: f64| ((x * bins as f64).round_ties_even() as i32 as usize) & (bins - 1);
        for (k, v) in shifts(c, R).enumerate() {
            vertical[k] = v;
            for (mask, &(_, y, _, _)) in masks.iter_mut().zip(strips) {
                mask[bin(y * v)] |= 1 << k;
            }
        }
        for mask in &mut masks {
            let exact = *mask;
            for j in 0..bins {
                mask[j] |= exact[(j + 1) & (bins - 1)] | exact[(j + bins - 1) & (bins - 1)];
            }
        }
        for w in shifts(b, 20) {
            let mut hits = u64::MAX;
            for (mask, &(x, _, target, _)) in masks.iter().zip(strips) {
                let angle = -turns[a] - x * w;
                hits &= mask[bin(angle + target)] | mask[bin(angle - target)];
            }
            while hits != 0 {
                let k = hits.trailing_zeros() as usize;
                if let Some(e) = visit(w, vertical[k]) {
                    return Some(e);
                }
                hits &= hits - 1;
            }
        }
        None
    }

    fn refine(&self, mut phase: [f64; 3]) -> Option<Expr> {
        let band = self.lift.band;
        let bank = band.bank;
        let q = band.width();
        let k = q + 2 + usize::from(self.u != 0);
        let mut coef = band.edge.clone();
        for c in &mut coef[band.base.len()..] {
            *c *= self.lift.sign;
        }
        let mut best = None;
        let mut score = f64::INFINITY;
        for size in [8.max(k + 1), 24.min(self.rows.len()), self.rows.len()] {
            let rows = self.rows.get(..size)?;
            let mut jac = Mat::zeros(size, k);
            let mut err = vec![0.; size];
            let mut previous = f64::INFINITY;
            for _ in 0..12 {
                let mut energy = 0.;
                let quarter = (phase[0] / FRAC_PI_2).round();
                let delta = phase[0] - quarter * FRAC_PI_2;
                for (row, (e, &i)) in err.iter_mut().zip(rows).enumerate() {
                    let a = jac.row_mut(row);
                    let v = [1., bank[self.t].v[i], bank[self.u].v[i]];
                    let (s, c) = (phase[1] * v[1] + phase[2] * v[2] + delta).sin_cos();
                    let (s, c) = match (quarter as i32).rem_euclid(4) {
                        0 => (s, c),
                        1 => (c, -s),
                        2 => (-s, -c),
                        _ => (-c, s),
                    };
                    let (w, dw) = shape(c, self.lift.power);
                    let (mid, amp) = band.eval(&coef, i);
                    *e = (band.y[i] - mid) - amp * w;
                    energy += amp * amp;
                    for (x, &j) in a.iter_mut().zip(&band.base) {
                        *x = bank[j].v[i];
                    }
                    for (j, x) in a[band.base.len()..q].iter_mut().enumerate() {
                        *x = bank[j].v[i] * w;
                    }
                    for (x, t) in a[q..].iter_mut().zip(v) {
                        *x = -s * amp * dw * t;
                    }
                }
                let loss = dot(&err, &err) / energy;
                if !(loss < previous) {
                    break;
                }
                previous = loss;
                if loss < 1e-31 {
                    break;
                }
                let scales = jac.col_norms();
                if scales.iter().any(|&s| !(s > 0. && s.is_finite())) {
                    return best;
                }
                for row in jac.as_mut_slice().chunks_exact_mut(k) {
                    for (v, s) in row.iter_mut().zip(&scales) {
                        *v /= s;
                    }
                }
                let step = lstsq_gelsy(&jac, &err, Some(1e-11)).ok()?;
                if step.rank < k {
                    return best;
                }
                for ((p, v), s) in coef.iter_mut().chain(&mut phase).zip(&step.x).zip(scales) {
                    *p += v / s;
                }
            }
            if previous > 1e-13 {
                break;
            }
            if let Some((loss, e)) = self.decode(&coef, phase)
                && loss < score
            {
                best = Some(e);
                score = loss;
            }
        }
        best
    }

    fn decode(&self, coef: &[f64], [offset, alpha, beta]: [f64; 3]) -> Option<(f64, Expr)> {
        let band = self.lift.band;
        let bank = band.bank;
        let (base, amp) = coef.split_at(band.base.len());
        let size = norm(amp);
        let linear = |b: &[f64], keys: &[usize]| {
            Expr::sum(b.iter().zip(keys).filter(|(v, _)| v.abs() > 1e-12 * size).map(|(&v, &k)| Expr::float(v) * bank[k].atom.expr(false)))
        };
        let b = linear(base, &band.base);
        let a = linear(amp, &band.base);
        let quarter = (offset / FRAC_PI_2).round();
        let delta = offset - quarter * FRAC_PI_2;
        let high_power = [self.t, self.u].iter().any(|&j| matches!(bank[j].atom, Atom::Power(_, 3..)));
        let mut best = None;
        let mut loss = f64::INFINITY;
        for &floating in if high_power { &[false, true][..] } else { &[false][..] } {
            let mut angle = Expr::float(alpha) * bank[self.t].atom.expr(floating);
            if self.u != 0 {
                angle = angle + Expr::float(beta) * bank[self.u].atom.expr(floating);
            }
            if delta.abs() > 1e-12 {
                angle = angle + Expr::float(delta);
            }
            let c = match (quarter as i32).rem_euclid(4) {
                0 => angle.cos(),
                1 => -angle.sin(),
                2 => -angle.cos(),
                _ => angle.sin(),
            };
            let wave = if self.lift.power == 4 { (Expr::one() + c).powi(2) * Expr::float(0.5) - Expr::one() } else { c.powi(i64::from(self.lift.power)) };
            let law = (&b + &a * wave) / bank[self.input.divisor].atom.expr(false);
            let pred = predict(&law, self.input.cols)?;
            let score = fvu(&pred, self.input.y)?;
            if score < loss
                && (score <= 1e-22
                    || score < 1e-14
                        && pred.iter().zip(self.input.y).enumerate().all(|(i, (p, y))| {
                            let phi = (alpha * bank[self.t].v[i]).abs() + (beta * bank[self.u].v[i]).abs();
                            let (_, scale) = band.eval(coef, i);
                            let amp = (scale / bank[self.input.divisor].v[i]).abs();
                            (p - y).abs() <= 64. * f64::EPSILON * (y.abs() + amp * (1. + phi))
                        }))
            {
                best = Some(law);
                loss = score;
            }
        }
        best.map(|law| (loss, law))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(1..=8).contains(&d) || x.rows() != y.len() || y.len() < 40 {
        return None;
    }
    let bank = terms(x);
    if !matches!(bank.get(d)?.atom, Atom::Power(_, 1)) {
        return None;
    }
    let cols = Columns::new(x);
    for divisor in 0..=d {
        if bank[divisor].v.contains(&0.) {
            continue;
        }
        let input = Input { cols: &cols, y, divisor };
        let scaled;
        let target = if divisor == 0 {
            y
        } else {
            scaled = y.iter().zip(&bank[divisor].v).map(|(a, b)| a * b).collect::<Vec<_>>();
            &scaled
        };
        let Some((keep, residual)) = background(&bank, target) else { continue };
        let sigma = std(&residual);
        let kurtosis = residual.iter().map(|v| (v / sigma).powi(4)).sum::<f64>() / y.len() as f64;
        for varying in [false, true] {
            let mut base = keep.clone();
            let mut rows: Vec<_> = (0..y.len()).collect();
            let mut amps = 1;
            let mut sign = None;
            if varying {
                if divisor != 0 || !(1.8..6.).contains(&kurtosis) || bank[1..=d].iter().any(|t| t.spread == 0.) {
                    continue;
                }
                let Some(v) = direction(&bank, &residual, d) else { continue };
                let threshold = 0.55 * std(&v);
                rows.retain(|&i| v[i].abs() > threshold);
                amps = 1 + d;
                base = (0..amps).chain(keep.iter().copied().filter(|&j| j >= amps)).collect();
                sign = Some(v);
            } else if kurtosis > 4.5 || max_abs(&residual) > 2.85 * sigma {
                continue;
            }
            let mut band = Band { bank: &bank, y: target, base, amps, rows, edge: Vec::new(), z: Vec::new() };
            if band.rows.len() < 32 || band.envelope(sign.as_deref()).is_none() {
                continue;
            }
            let mut values: Vec<_> = band.rows.iter().map(|&i| band.z[i]).collect();
            if divisor != 0 {
                let axis = &bank[divisor].v;
                let mut moments = [0.; 5];
                for (&z, &x) in values.iter().zip(axis) {
                    let (x, z) = (x.abs(), z.abs());
                    moments[0] += x;
                    moments[1] += x * x;
                    moments[2] += z;
                    moments[3] += z * z;
                    moments[4] += x * z;
                }
                let [x, xx, z, zz, xz] = moments;
                let n = values.len() as f64;
                if n * xz - x * z > 0.3 * ((n * xx - x * x) * (n * zz - z * z)).sqrt() {
                    continue;
                }
            }
            values.sort_unstable_by(f64::total_cmp);
            let count = values.len() as f64;
            let mut profiles = [(1, 1., 0.), (3, 1., 0.), (5, 1., 0.), (4, -mean(&values).signum(), 0.)];
            for (i, &v) in values.iter().enumerate() {
                let c = -((i as f64 + 0.5) * 2. * FRAC_PI_2 / count).cos();
                for (power, sign, error) in &mut profiles {
                    *error += (v - *sign * shape(c * *sign, *power).0).powi(2);
                }
            }
            profiles.sort_by(|a, b| a.2.total_cmp(&b.2));
            let nodes = values.iter().filter(|v| v.abs() < 0.05).count() as f64 / count;
            let edges = values.iter().filter(|v| v.abs() > 0.95).count() as f64 / count;
            for pairs in [false, true] {
                for &(power, sign, error) in &profiles {
                    if error > 0.055 * count {
                        break;
                    }
                    if pairs
                        && !match power {
                            1 => edges > 0.08 && nodes < 0.17,
                            3 => nodes > 0.14 && edges > 0.04,
                            5 => nodes > 0.20,
                            _ => edges > 0.16,
                        }
                    {
                        continue;
                    }
                    if let Some(e) = Lift::new(&band, power, sign).search(&input, pairs) {
                        return Some(e);
                    }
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

    fn transfer(d: usize, law: &str) {
        let mut rng = Generator::new(1771);
        let mut draw = || Mat::from_vec(128, d, rng.uniform_vec(-5., 5., 128 * d));
        let (x, fresh) = (draw(), draw());
        let truth = parse(law).unwrap();
        let y = Columns::new(&x).eval(&truth);
        let target = Columns::new(&fresh).eval(&truth);
        for order in [(0..d).collect::<Vec<_>>(), (0..d).rev().collect()] {
            let e = propose(&x.select_cols(&order), &y).unwrap_or_else(|| panic!("missed {law}"));
            let outside = Columns::new(&fresh.select_cols(&order)).eval(&e);
            assert!(fvu(&outside, &target).unwrap() < 1e-22, "{law} -> {e}");
        }
    }

    #[test]
    fn fast_windings_with_offset_and_idle_inputs() {
        transfer(4, "-0.31*x2+0.73*sin(104211.0321*x3**5.0+0.17)");
        transfer(5, "-0.31*x4+0.73*sin(281.0321*x1**5.0-1.48*x0+0.17)");
        transfer(4, "-2.23*x1+0.93*x3+0.72*cos(3.2*x0**2-2.471*x1/x2+0.28)");
    }

    #[test]
    fn folded_carriers_and_signed_envelopes() {
        transfer(4, "-0.73+1.628*sin(5.382*x3+0.47)**2/x2");
        transfer(3, "0.47*x1+3.173*sin(4.291*x0*x2+0.38)**3");
        transfer(3, "4.02*x0-1.21*cos(2.723*x1+0.52)**4");
        transfer(4, "-0.42*x2+1.81*sin(1.283*x3**2+0.21)**5");
        transfer(3, "5.6*x0+(-1.06*x2+2.031*x1)*cos(3.615*x0-2.034*x1-0.37)");
    }

    #[test]
    fn late_sign_error_is_not_an_alias() {
        let x = Mat::from_vec(128, 4, Generator::new(951).uniform_vec(-5., 5., 512));
        let expr = parse("-0.7*x0**3+0.37*x1**2+x0-1.032*sin(1.6*x2*x3-0.24)").unwrap();
        let mut y = Columns::new(&x).eval(&expr);
        assert!(propose(&x, &y).is_some());
        y[127] = -y[127];
        assert!(propose(&x, &y).is_none());
    }
}
