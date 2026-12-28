use super::super::trial::Normal;
use super::{Data, Expr, Mat, Term, axis, dot, exponent, horner, max_abs, monomial, powers, solve};

fn rectangle(d: usize, order: impl Fn(usize) -> usize) -> Vec<Term> {
    let mut terms = vec![0];
    for j in 0..d {
        let n = terms.len();
        for k in 1..=order(j) {
            for i in 0..n {
                terms.push(terms[i] + k as Term * axis(j));
            }
        }
    }
    terms
}

pub(super) struct Pencil {
    pub(super) error: f64,
    pub(super) p: Vec<f64>,
    pub(super) q: Vec<f64>,
}

pub(super) fn fit(x: &Mat, target: &[f64], h: &[f64], p: &[Term], q: &[Term]) -> Option<Pencil> {
    fit_below(x, target, h, p, q, f64::INFINITY)
}

fn fit_below(x: &Mat, target: &[f64], h: &[f64], p: &[Term], q: &[Term], bound: f64) -> Option<Pencil> {
    let width = p.len() + q.len() - 1;
    if width * 2 > target.len() {
        return None;
    }
    let anchor: Vec<_> = q[1..].iter().map(|&t| monomial(t, h)).collect();
    let mut a = Mat::zeros(target.len(), width);
    let mut rhs = Vec::with_capacity(target.len());
    for (i, (x, &y)) in x.row_iter().zip(target).enumerate() {
        let row = a.row_mut(i);
        let w = 1. / (1. + y.abs());
        rhs.push(w * y);
        let (num, den) = row.split_at_mut(p.len());
        for (u, &t) in num.iter_mut().zip(p) {
            *u = w * monomial(t, x);
        }
        for ((u, &t), b) in den.iter_mut().zip(&q[1..]).zip(&anchor) {
            *u = w * y * (b - monomial(t, x));
        }
    }
    if bound.is_finite()
        && let Ok(normal) = Normal::new(&a)
    {
        let pencil = measure(x, target, p, q, &anchor, normal.fit(&a, &rhs));
        if pencil.error > bound {
            return Some(pencil);
        }
    }
    Some(measure(x, target, p, q, &anchor, solve(&mut a, &rhs)?))
}

fn measure(x: &Mat, target: &[f64], p: &[Term], q: &[Term], anchor: &[f64], mut beta: Vec<f64>) -> Pencil {
    let (p0, q0) = beta.split_at(p.len());
    let mut den = vec![1. - dot(q0, anchor)];
    den.extend_from_slice(q0);
    let eval = |x: &[f64], terms: &[Term], c: &[f64]| terms.iter().zip(c).map(|(&t, k)| k * monomial(t, x)).sum::<f64>();
    let (mut err, mut size) = (0., 0.);
    for (x, &y) in x.row_iter().zip(target) {
        let z = y * eval(x, q, &den);
        err += ((z - eval(x, p, p0)) / (1. + y.abs())).powi(2);
        size += (z / (1. + y.abs())).powi(2);
    }
    beta.truncate(p.len());
    Pencil { error: (err / size).sqrt(), p: beta, q: den }
}

struct Pole {
    j: usize,
    order: usize,
    center: f64,
}

fn centers(d: usize, q: &[Term], co: &[f64]) -> Vec<Pole> {
    let threshold = 1e-7 * max_abs(co);
    let mut poles = vec![];
    for j in 0..d {
        let order = q.iter().zip(co).filter(|(_, c)| c.abs() > threshold).map(|(&t, _)| exponent(t, j)).max().unwrap_or(0);
        if order == 0 {
            continue;
        }
        let Some((&t, &lead)) = q.iter().zip(co).filter(|(t, _)| exponent(**t, j) == order).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) else { continue };
        let Some(prev) = q.iter().position(|&s| s == t - axis(j)) else { continue };
        poles.push(Pole { j, order, center: -co[prev] / (lead * order as f64) });
    }
    poles
}

fn laurent(data: &Data<'_>, mut terms: Vec<Term>, mut poles: Vec<Pole>) -> Option<Expr> {
    if poles.is_empty() {
        return None;
    }
    let mut c = vec![0.; terms.len()];
    let mut row = vec![0.; data.x.cols()];
    let mut r = vec![0.; data.y.len()];
    for step in 0..6 {
        let n = terms.len();
        let width = if step == 0 { n } else { n + poles.len() };
        let mut a = Mat::zeros(data.y.len(), width);
        for (i, &y) in data.y.iter().enumerate() {
            row.copy_from_slice(data.x.row(i));
            let mut weight = 1. / (0.02 + y.abs());
            for pole in &poles {
                row[pole.j] -= pole.center;
                weight /= row[pole.j].powi(pole.order as i32);
            }
            let (basis, jac) = a.row_mut(i).split_at_mut(n);
            for (v, &t) in basis.iter_mut().zip(&terms) {
                *v = weight * monomial(t, &row);
            }
            r[i] = y / (0.02 + y.abs()) - dot(basis, &c);
            for (v, b) in jac.iter_mut().zip(&poles) {
                *v = terms.iter().zip(basis.iter()).zip(&c).map(|((&t, x), z)| (b.order as f64 - exponent(t, b.j) as f64) * x * z).sum::<f64>() / row[b.j];
            }
        }
        if step == 3 && max_abs(&r) < 1e-9 {
            let scales = a.col_norms();
            let mut kept = 0;
            for k in 0..n {
                if c[k].abs() * scales[k] > 1e-11 {
                    terms[kept] = terms[k];
                    c[kept] = c[k];
                    kept += 1;
                }
            }
            terms.truncate(kept);
            c.truncate(kept);
            continue;
        }
        let update = solve(&mut a, &r)?;
        for (v, u) in c.iter_mut().zip(&update) {
            *v += u;
        }
        for (b, u) in poles.iter_mut().zip(&update[n..]) {
            b.center += u;
        }
    }
    let mut x = (0..data.x.cols()).map(Expr::sym).collect::<Vec<_>>();
    let mut den = Expr::one();
    for b in poles {
        x[b.j] = Expr::sym(b.j) - Expr::float(b.center);
        den = den * x[b.j].powi(b.order as i64);
    }
    let p: Vec<_> = terms.into_iter().zip(c).collect();
    data.checked(horner(&p, &x) / den)
}

pub(super) fn identify(data: &Data<'_>) -> Option<Expr> {
    let d = data.x.cols();
    let h = data.anchor()?;
    let mut p = powers(d, 3);
    p.extend((0..d).map(|j| 4 * axis(j)));
    let mut q = powers(d, 2);
    let seed = fit_below(data.x, &data.y, h, &p, &q, 0.26)?;
    if seed.error > 0.08 {
        return (seed.error < 0.25).then(|| super::contract::powered(data, &p, &seed.p)).flatten();
    }
    for j in 0..d {
        for k in 0..j {
            let (a, b) = (axis(j), axis(k));
            q.extend([2 * a + b, a + 2 * b, 2 * a + 2 * b]);
        }
    }
    let mut near = false;
    for raised in 0..=d {
        if raised == d && !near {
            break;
        }
        let terms = rectangle(d, |j| {
            if raised == d {
                2
            } else if raised == j {
                4
            } else {
                1
            }
        });
        let Some(f) = fit_below(data.x, &data.y, h, &terms, &q, 1.1e-4) else { continue };
        near |= f.error < 1e-4;
        if f.error < 1e-10 {
            let threshold = 1e-12 * max_abs(&f.p);
            let orders = (0..d)
                .map(|j| terms.iter().zip(&f.p).filter(|(_, c)| c.abs() > threshold).map(|(&t, _)| exponent(t, j)).max().unwrap_or(0))
                .collect::<Vec<_>>();
            let support = rectangle(d, |j| orders[j]);
            if let Some(law) = laurent(data, support, centers(d, &q, &f.q)) {
                return Some(law);
            }
        }
    }
    super::contract::powered(data, &p, &seed.p)
}
