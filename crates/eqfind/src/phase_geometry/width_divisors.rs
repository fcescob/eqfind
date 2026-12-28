use super::{Atom, Columns, Expr, Mat, all_finite, axpy, dot, fvu, max_abs, median, norm, predict, qr, solve};

mod radical;
#[cfg(test)]
mod tests;
mod turns;

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: f64,
}

fn snap(v: f64) -> f64 {
    let mut unit = 1.;
    for _ in 0..=8 {
        let z = (v * unit).round() / unit;
        if (z - v).abs() <= 2e-11 * v.abs().max(1.) {
            return z;
        }
        unit *= 10.;
    }
    v
}

fn num(v: f64) -> Expr {
    let v = snap(v);
    if v == v.round() && v.abs() < 1e6 { Expr::int(v as i128) } else { Expr::float(v) }
}

fn linear(coef: &[f64], basis: impl Fn(usize) -> Expr) -> Expr {
    Expr::sum(coef.iter().enumerate().filter(|(_, c)| snap(**c) != 0.).map(|(i, &c)| num(c) * basis(i)))
}

fn affine(c: &[f64]) -> Expr {
    linear(c, |i| if i == 0 { Expr::one() } else { Expr::sym(i - 1) })
}

fn plane(c: &[f64], row: &[f64]) -> f64 {
    c[0] + dot(&c[1..], row)
}

fn fill(out: &mut [f64], row: &[f64], w: f64) {
    out[0] = w;
    for (a, v) in out[1..].iter_mut().zip(row) {
        *a = w * v;
    }
}

#[derive(Clone, Copy)]
enum Term {
    One,
    Mono(Atom),
    Cube(usize, usize, usize),
    Log(usize),
    Tan(usize),
    Sin(usize),
    Cos(usize),
}

impl Term {
    fn at(self, row: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Mono(a) => a.value(row),
            Self::Cube(i, j, k) => row[i] * row[j] * row[k],
            Self::Log(i) => row[i].abs().ln(),
            Self::Tan(i) => row[i].tan(),
            Self::Sin(i) => row[i].sin(),
            Self::Cos(i) => row[i].cos(),
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::One => Expr::one(),
            Self::Mono(a) => a.expr(),
            Self::Cube(i, j, k) => x(i) * x(j) * x(k),
            Self::Log(i) => x(i).abs().log(),
            Self::Tan(i) => x(i).tan(),
            Self::Sin(i) => x(i).sin(),
            Self::Cos(i) => x(i).cos(),
        }
    }
}

fn polynomial(d: usize) -> (Vec<Term>, usize) {
    let mut terms = vec![Term::One];
    for i in 0..d {
        terms.push(Term::Mono(Atom::Axis(i)));
        terms.extend((0..=i).map(|j| Term::Mono(Atom::Product(i, j))));
    }
    let split = terms.len();
    for i in 0..d {
        for j in 0..=i {
            terms.extend((0..=j).map(|k| Term::Cube(i, j, k)));
        }
    }
    (terms, split)
}

fn divide_cubic(d: usize, basis: &[Term], coeff: &[f64]) -> Option<Expr> {
    for axis in 0..d {
        let mut fibers = std::collections::BTreeMap::<[usize; 3], [f64; 4]>::new();
        for (&term, &c) in basis.iter().zip(coeff) {
            let c = snap(c);
            if c == 0. {
                continue;
            }
            let factors = match term {
                Term::One => [d, d, d],
                Term::Mono(Atom::Axis(j)) => [j, d, d],
                Term::Mono(Atom::Product(i, j)) => [i, j, d],
                Term::Cube(i, j, k) => [i, j, k],
                _ => return None,
            };
            let mut transverse = [d; 3];
            let mut degree = 0;
            let mut n = 0;
            for i in factors {
                if i == axis {
                    degree += 1;
                } else if i != d {
                    transverse[n] = i;
                    n += 1;
                }
            }
            fibers.entry(transverse).or_default()[degree] += c;
        }
        let Some(h) = fibers.values().find_map(|&[a, b, c, e]| (b != 0. && c == 0. && e == 0.).then(|| snap(a / b))) else {
            continue;
        };
        if !h.is_finite()
            || !fibers.values().all(|&[a, b, c, e]| {
                let u = b - h * (c - h * e);
                (a - h * u).abs() <= 2e-10 * (a.abs() + (h * u).abs()).max(1.)
            })
        {
            continue;
        }
        let z = Expr::sym(axis);
        let quotient = Expr::sum(fibers.into_iter().map(|(rest, [_, b, c, e])| {
            let w = snap(c - h * e);
            let p = num(b - h * w) + &z * (num(w) + num(e) * &z);
            rest.into_iter().take_while(|&j| j != d).fold(p, |p, j| p * Expr::sym(j))
        }));
        return Some((z + num(h)) * quotient);
    }
    None
}

impl Data<'_> {
    fn check(&self, law: Expr) -> Option<Expr> {
        let p = predict(&law, &Columns::new(self.x))?;
        let floor = 1e-12 * self.scale.min(1.);
        (p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + floor) && fvu(&p, self.y)? <= 1e-22).then_some(law)
    }

    fn envelope(&self) -> Option<Expr> {
        let x = self.x;
        let d = x.cols();
        let rows: Vec<_> = (0..x.rows()).filter(|&i| self.y[i].abs() > 1e18).collect();
        let (mut terms, _) = polynomial(d);
        let split = terms.len();
        terms.extend((0..d).map(Term::Log));
        if rows.len() < terms.len() + 10 || x.as_slice().contains(&0.) {
            return None;
        }
        let z: Vec<_> = rows.iter().map(|&i| self.y[i].abs().ln()).collect();
        let mut a = Mat::from_fn(rows.len(), terms.len(), |i, j| terms[j].at(x.row(rows[i])));
        let norms = a.col_norms();
        let beta = solve(&mut a, &z)?;
        let powers: Vec<_> = beta[split..].iter().map(|v| v.round() as i32).collect();
        if powers.iter().zip(&beta[split..]).any(|(&n, &v)| !(-4..=4).contains(&n) || (n as f64 - v).abs() > 1e-7) {
            return None;
        }
        let keep: Vec<_> = (0..split).filter(|&j| j == 0 || beta[j].abs() * norms[j] > 1e-7).map(|j| terms[j]).collect();
        let log_factor = |r: &[f64]| powers.iter().zip(r).filter(|(p, _)| **p != 0).map(|(&p, t)| p as f64 * t.abs().ln()).sum::<f64>();
        let sign = |r: &[f64]| powers.iter().zip(r).filter(|(p, _)| **p % 2 != 0).map(|(_, t)| t.signum()).product::<f64>();
        let rhs: Vec<_> = rows.iter().zip(z).map(|(&i, z)| z - log_factor(x.row(i))).collect();
        let mut a = Mat::from_fn(rows.len(), keep.len(), |i, j| keep[j].at(x.row(rows[i])));
        let beta = solve(&mut a, &rhs)?;
        let exponent = |r: &[f64]| keep.iter().zip(&beta).map(|(&t, b)| t.at(r) * b).sum::<f64>();
        let polarity = self.y[rows[0]].signum() * sign(x.row(rows[0]));
        if rows.iter().zip(rhs).any(|(&i, z)| (exponent(x.row(i)) - z).abs() > 1e-8 || self.y[i].signum() * sign(x.row(i)) != polarity) {
            return None;
        }
        let quiet: Vec<_> = (0..x.rows()).filter(|&i| exponent(x.row(i)) < -36.).collect();
        if quiet.len() < 3 * (d + 1) {
            return None;
        }
        let mut a = Mat::zeros(quiet.len(), d + 1);
        let mut rhs = Vec::with_capacity(quiet.len());
        for (&i, out) in quiet.iter().zip(a.as_mut_slice().chunks_exact_mut(d + 1)) {
            let row = x.row(i);
            fill(out, row, 1.);
            let factor = powers.iter().zip(row).map(|(&p, t)| t.powi(p)).product::<f64>();
            rhs.push(self.y[i] / factor);
        }
        let floor = solve(&mut a, &rhs)?;
        let gain = polarity * beta[0].exp();
        if !gain.is_normal() {
            return None;
        }
        let factor = powers.iter().enumerate().filter(|(_, p)| **p != 0).fold(Expr::one(), |a, (i, &p)| a * Expr::sym(i).powi(i64::from(p)));
        let phase = linear(&beta[1..], |i| keep[i + 1].expr());
        self.check(factor * (affine(&floor) + num(gain) * phase.exp()))
    }

    fn odd_power(&self) -> Option<Expr> {
        let d = self.x.cols();
        let mut terms = Vec::new();
        for j in 0..d {
            terms.extend([Term::Mono(Atom::Axis(j)), Term::Tan(j), Term::Sin(j), Term::Cos(j)]);
        }
        let n = self.x.rows().min(112);
        for power in [3, 5, 7, 9] {
            let mut a = Mat::zeros(n, terms.len() + d + 1);
            let mut b = Vec::with_capacity(n);
            for i in 0..n {
                let row = self.x.row(i);
                let r = self.y[i].abs().powf(1. / power as f64).copysign(self.y[i]);
                let w = r.hypot(1.).recip();
                let (top, bot) = a.row_mut(i).split_at_mut(d + 1);
                fill(top, row, w);
                for (v, t) in bot.iter_mut().zip(&terms) {
                    *v = -r * w * t.at(row);
                }
                b.push(r * w);
            }
            let c = solve(&mut a, &b)?;
            let (top, bot) = c.split_at(d + 1);
            if (0..n).any(|i| {
                let r = self.x.row(i);
                let den = 1. + terms.iter().zip(bot).map(|(t, v)| t.at(r) * v).sum::<f64>();
                let w = self.y[i].abs().powf(1. / power as f64).hypot(1.).recip();
                (b[i] * den - plane(top, r) * w).abs() > 1e-8
            }) {
                continue;
            }
            if let Some(law) = self.check((affine(top) / (Expr::one() + linear(bot, |j| terms[j].expr()))).powi(power)) {
                return Some(law);
            }
        }
        None
    }

    fn confined(&self) -> Option<Expr> {
        if self.y.contains(&0.) {
            return None;
        }
        let x = self.x;
        let d = x.cols();
        let (mut basis, m) = polynomial(d);
        let n = x.rows().min(128);
        let width = m + d + 1;
        let mut a = Mat::zeros(n, width);
        let weights: Vec<_> = self.y.iter().take(n).map(|t| t.hypot(self.scale).recip()).collect();
        for (i, &w) in weights.iter().enumerate() {
            let r = x.row(i);
            let (p, g) = a.row_mut(i).split_at_mut(m);
            for (v, t) in p.iter_mut().zip(&basis) {
                *v = t.at(r) * (w * self.y[i]);
            }
            fill(g, r, -w);
        }
        let q = qr(&a).0.t();
        let mut rhs = vec![0.; n];
        let mut best = 0.035;
        let mut pivot = None;
        for &t in &basis[m..] {
            for (i, v) in rhs.iter_mut().enumerate() {
                *v = t.at(x.row(i)) * (weights[i] * self.y[i]);
            }
            let size = norm(&rhs);
            for u in q.row_iter() {
                axpy(-dot(u, &rhs), u, &mut rhs);
            }
            let e = norm(&rhs) / size;
            if e < best {
                best = e;
                pivot = Some(t);
            }
        }
        let t = pivot?;
        basis.truncate(m);
        basis.push(t);
        for (i, v) in rhs.iter_mut().enumerate() {
            *v = -t.at(x.row(i)) * (weights[i] * self.y[i]);
        }
        let mut p = solve(&mut a, &rhs)?;
        p.insert(m, 1.);
        let span = x.row_iter().take(n).map(|row| basis.iter().zip(&p).map(|(t, c)| t.at(row) * c).sum::<f64>().abs()).fold(0., f64::max);
        if !span.is_normal() {
            return None;
        }
        for v in &mut p {
            *v /= span;
        }
        let mut jac = Mat::zeros(n, width + 1);
        for _ in 0..10 {
            for (i, v) in rhs.iter_mut().enumerate() {
                let row = x.row(i);
                let z = plane(&p[m + 1..], row) / self.y[i];
                let (poly, line) = jac.row_mut(i).split_at_mut(m + 1);
                let w = weights[i] * self.y[i];
                for (a, t) in poly.iter_mut().zip(&basis) {
                    *a = w * t.at(row);
                }
                *v = w * z.sin() - dot(&p[..=m], poly);
                fill(line, row, -weights[i] * z.cos());
            }
            if max_abs(&rhs) < 1e-12 {
                break;
            }
            for (v, step) in p.iter_mut().zip(solve(&mut jac, &rhs)?) {
                *v += step;
            }
            if p[m].abs() < 1e-4 {
                return None;
            }
        }
        let gain = affine(&p[m + 1..]);
        if let Some(poly) = divide_cubic(d, &basis, &p)
            && let Some(law) = self.check(&gain / poly.asin())
        {
            return Some(law);
        }
        let poly = linear(&p[..=m], |i| basis[i].expr());
        self.check(gain / poly.asin())
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(3..=6).contains(&x.cols()) || y.len() < 112 || max_abs(x.as_slice()) > 1e6 || !all_finite(y) {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    let peak = max_abs(y);
    if !scale.is_normal() || peak / scale < 8. {
        return None;
    }
    let data = Data { x, y, scale };
    if peak > 1e18
        && let Some(law) = data.envelope()
    {
        return Some(law);
    }
    if peak / scale > 1e3
        && let Some(law) = data.odd_power()
    {
        return Some(law);
    }
    if peak > 1e60 || scale < 1e-60 {
        return None;
    }
    data.confined().or_else(|| radical::search(&data)).or_else(|| turns::search(&data))
}
