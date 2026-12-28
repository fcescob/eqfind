use std::cell::RefCell;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{argmax, max_abs, mean, qr, solve, std};
use eqfind_core::{Expr, Mat, Node, Sym};
use eqfind_leaf::numpy::tanh;
use eqfind_optimize::{LsqMethod, LsqOptions, least_squares};

use crate::induce::Proposal;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Link {
    Id,
    Sin,
    Tanh,
    Exp,
    Sqrt,
    Log,
}

impl Link {
    fn image(self, t: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let map = |f: &dyn Fn(f64) -> (f64, f64)| -> (Vec<f64>, Vec<f64>) { t.iter().map(|&x| f(x)).unzip() };
        Some(match self {
            Link::Id => map(&|x| (x, 1.)),
            Link::Sin => map(&|x| (x.sin(), x.cos())),
            Link::Exp => {
                if t.iter().copied().fold(f64::NEG_INFINITY, f64::max) > 45. {
                    return None;
                }
                map(&|x| (x.exp(), x.exp()))
            }
            Link::Tanh => map(&|x| {
                let v = tanh(x);
                (v, 1. - v * v)
            }),
            Link::Sqrt | Link::Log => {
                if t.iter().copied().fold(f64::INFINITY, f64::min) <= 0. {
                    return None;
                }
                if self == Link::Sqrt { map(&|x| (x.sqrt(), 0.5 / x.sqrt())) } else { map(&|x| (x.ln(), 1. / x)) }
            }
        })
    }

    fn symbolic(self, reg: &Expr) -> Expr {
        match self {
            Link::Id => reg.clone(),
            Link::Sin => reg.sin(),
            Link::Tanh => reg.tanh(),
            Link::Exp => reg.exp(),
            Link::Sqrt => reg.sqrt(),
            Link::Log => reg.log(),
        }
    }
}

struct Reader {
    residual: Vec<f64>,
    beta: Vec<f64>,
    q: Mat,
    v: Vec<f64>,
    dv: Vec<f64>,
}

fn project(p: &Mat, r: &Mat, b: &Mat, y: &[f64], link: Link, seed: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = y.len();
    let mut free = vec![true; seed.len()];
    if matches!(link, Link::Id | Link::Sqrt | Link::Log) {
        free[argmax(&seed.iter().map(|v| v.abs()).collect::<Vec<_>>())] = false;
    }
    let pinned: Vec<usize> = (0..seed.len()).filter(|&k| !free[k]).collect();
    let moving: Vec<usize> = (0..seed.len()).filter(|&k| free[k]).collect();
    let origin = p.select_cols(&pinned).matvec(&pinned.iter().map(|&k| seed[k]).collect::<Vec<_>>());
    let p = p.select_cols(&moving);
    let (base, context) = (b.cols(), r.cols());
    let evaluate = |theta: &[f64]| -> Option<Reader> {
        let step = p.matvec(theta);
        let register: Vec<f64> = origin.iter().zip(&step).map(|(o, s)| o + s).collect();
        let (v, dv) = link.image(&register)?;
        let a = Mat::from_fn(n, base + context + 1, |row, c| {
            if c < base {
                b[(row, c)]
            } else if c < base + context {
                r[(row, c - base)] * v[row]
            } else {
                v[row] * v[row]
            }
        });
        if !a.is_finite() {
            return None;
        }
        let (q, s) = qr(&a);
        let diagonal: Vec<f64> = (0..s.rows()).map(|k| s[(k, k)].abs()).collect();
        let smallest = diagonal.iter().copied().fold(f64::INFINITY, f64::min);
        if smallest <= 1e-12 * max_abs(&diagonal) {
            return None;
        }
        let beta = solve(&s, &q.tmatvec(y)).ok()?;
        let fitted = a.matvec(&beta);
        let residual = fitted.iter().zip(y).map(|(f, t)| f - t).collect();
        Some(Reader { residual, beta, q, v, dv })
    };
    let last: RefCell<Option<(Vec<f64>, Reader)>> = RefCell::new(None);
    let residual = |theta: &[f64]| -> Vec<f64> {
        match evaluate(theta) {
            Some(reader) => {
                let out = reader.residual.clone();
                *last.borrow_mut() = Some((theta.to_vec(), reader));
                out
            }
            None => vec![5.; n],
        }
    };
    let jacobian = |theta: &[f64]| -> Mat {
        let mut cached = last.borrow_mut();
        if !cached.as_ref().is_some_and(|(at, _)| at == theta) {
            *cached = evaluate(theta).map(|reader| (theta.to_vec(), reader));
        }
        let Some((_, reader)) = cached.as_ref() else { return Mat::filled(n, p.cols(), f64::NAN) };
        let slope = r.matvec(&reader.beta[base..base + context]);
        let top = reader.beta[base + context];
        let weight: Vec<f64> = (0..n).map(|row| reader.dv[row] * (slope[row] + 2. * top * reader.v[row])).collect();
        let j = Mat::from_fn(n, p.cols(), |row, c| p[(row, c)] * weight[row]);
        let along = reader.q.matmul(&reader.q.t_matmul(&j));
        Mat::from_fn(n, p.cols(), |row, c| j[(row, c)] - along[(row, c)])
    };
    let start: Vec<f64> = moving.iter().map(|&k| seed[k]).collect();
    let mean_square = |v: &[f64]| mean(&v.iter().map(|x| x * x).collect::<Vec<_>>());
    let initial = evaluate(&start)?;
    let size = mean_square(&initial.residual);
    if size > 0.025 {
        return None;
    }
    if moving.is_empty() {
        return (size < 1e-18).then(|| (seed.to_vec(), initial.beta));
    }
    let options = LsqOptions {
        jac: Some(Box::new(jacobian)),
        method: LsqMethod::Lm,
        max_nfev: Some(32),
        ftol: Some(1e-13),
        gtol: Some(1e-13),
        xtol: Some(1e-13),
        ..LsqOptions::default()
    };
    let result = least_squares(residual, &start, &options).ok()?;
    let converged = result.cost < n as f64 * 1e-18;
    if !converged {
        return None;
    }
    let mut theta = seed.to_vec();
    for (&k, value) in moving.iter().zip(&result.x) {
        theta[k] = *value;
    }
    Some((theta, evaluate(&result.x)?.beta))
}

fn quadratic_weights(expr: &Expr, u: Sym, v: Sym) -> Option<[f64; 5]> {
    fn degrees(term: &Expr, u: Sym, v: Sym) -> Option<(i64, i64)> {
        match term.node() {
            Node::Num(_) => Some((0, 0)),
            Node::Sym(s) if *s == u => Some((1, 0)),
            Node::Sym(s) if *s == v => Some((0, 1)),
            Node::Pow(base, power) => {
                let (a, b) = degrees(base, u, v)?;
                let k = power.as_int().filter(|k| *k >= 0)?;
                Some((a * k, b * k))
            }
            Node::Mul(factors) => factors.iter().try_fold((0, 0), |(a, b), f| degrees(f, u, v).map(|(p, q)| (a + p, b + q))),
            _ => None,
        }
    }
    let mut weights = [0.; 5];
    let terms: &[Expr] = if expr.is_add() { expr.args() } else { std::slice::from_ref(expr) };
    for term in terms {
        let (coefficient, rest) = term.coeff_rest();
        let slot = match degrees(&rest, u, v)? {
            (1, 0) => 0,
            (0, 1) => 1,
            (1, 1) => 2,
            (2, 0) => 3,
            (0, 2) => 4,
            _ => continue,
        };
        weights[slot] = coefficient.to_f64();
    }
    Some(weights)
}

pub(crate) fn polish(x: &Mat, y: &[f64], chart: &Proposal) -> Option<(Proposal, Expr)> {
    let (n, d) = x.shape();
    let size = std(y);
    if d > 6 || size == 0. {
        return None;
    }
    let (i, j) = chart.axes;
    let weights = quadratic_weights(&chart.expression, Sym(i as u32), Sym(j as u32))?;
    let (a, b) = (x.col(i), x.col(j));
    let (u, v) = (Expr::sym(i), Expr::sym(j));
    let basis = [u.clone(), v.clone(), &u * &v, &u * &u, &v * &v];
    let active: Vec<usize> = (0..5).filter(|&k| weights[k].abs() > 1e-10).collect();
    if active.is_empty() {
        return None;
    }
    let monomial = |k: usize, row: usize| match k {
        0 => a[row],
        1 => b[row],
        2 => a[row] * b[row],
        3 => a[row] * a[row],
        _ => b[row] * b[row],
    };
    let p = Mat::from_fn(n, active.len(), |row, c| monomial(active[c], row));
    let ids: Vec<usize> = (0..d).filter(|&k| k != i && k != j).collect();
    let r = Mat::from_fn(n, 1 + ids.len(), |row, c| if c == 0 { 1. } else { x[(row, ids[c - 1])] });
    let cols = combinations_with_replacement(ids.len(), 2);
    let base = Mat::from_fn(n, r.cols() + cols.len(), |row, c| match c.checked_sub(r.cols()) {
        None => r[(row, c)],
        Some(k) => x[(row, ids[cols[k][0]])] * x[(row, ids[cols[k][1]])],
    });
    if n < 3 * (base.cols() + r.cols() + p.cols() + 2) {
        return None;
    }
    let center = mean(y);
    let target: Vec<f64> = y.iter().map(|t| (t - center) / size).collect();
    let spread = std(&chart.values);
    let span = if 1e-8 > spread { 1e-8 } else { spread };
    let lowest = chart.values.iter().copied().fold(f64::INFINITY, f64::min);
    for link in [Link::Id, Link::Sin, Link::Tanh, Link::Exp, Link::Sqrt, Link::Log] {
        let mut init: Vec<f64> = active.iter().map(|&k| weights[k]).collect();
        let shift = matches!(link, Link::Sin | Link::Tanh | Link::Sqrt | Link::Log);
        if shift {
            let offset = 0.5 * span - lowest;
            init.push(if matches!(link, Link::Sin | Link::Tanh) {
                0.
            } else if offset > 1. {
                offset
            } else {
                1.
            });
        }
        let design = if shift { Mat::from_fn(n, p.cols() + 1, |row, c| if c < p.cols() { p[(row, c)] } else { 1. }) } else { p.clone() };
        let Some((theta, mut beta)) = project(&design, &r, &base, &target, link, &init) else { continue };
        let mut register = Expr::sum(active.iter().zip(&theta).filter(|(_, c)| c.abs() > 1e-12).map(|(&k, c)| Expr::float(*c) * &basis[k]));
        if shift {
            register = register + Expr::float(theta[theta.len() - 1]);
        }
        if register.free_symbols().len() != 2 {
            continue;
        }
        let reg = Expr::sym(i);
        let w = link.symbolic(&reg);
        let rest: Vec<Expr> = ids.iter().map(|&k| Expr::sym(k - usize::from(k > j))).collect();
        let terms = std::iter::once(Expr::one())
            .chain(rest.iter().cloned())
            .chain(cols.iter().map(|c| &rest[c[0]] * &rest[c[1]]))
            .chain(std::iter::once(w.clone()))
            .chain(rest.iter().map(|t| t * &w))
            .chain(std::iter::once(&w * &w));
        beta.iter_mut().for_each(|c| *c *= size);
        beta[0] += center;
        let expr = Expr::sum(beta.iter().zip(terms).filter(|(c, _)| c.abs() > 1e-11 * size).map(|(c, t)| Expr::float(*c) * t));
        if !expr.free_symbols().contains(&Sym(i as u32)) {
            continue;
        }
        let proposal = Proposal { axes: chart.axes, expression: register, values: design.matvec(&theta), defect: chart.defect };
        return Some((proposal, expr));
    }
    None
}
