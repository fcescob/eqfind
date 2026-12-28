use std::cell::RefCell;
use std::sync::Arc;

use eqfind_core::expr::limit_denominator;
use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::{LinAlgError, dot, lstsq_mat, norm, pinv, qr, qr_pivot, solve_mat, svd};
use eqfind_core::{Columns, Expr, Mat, Node, Num, Sym};
use eqfind_npyrand::Generator;
use eqfind_optimize::{Bounds, LsqError, LsqMethod, LsqOptions, TryLsqError, XScale, try_least_squares};

use crate::orbits;
use crate::support::{
    argsort_descending, col_means, col_ptp, col_range, frobenius, greater, max_nan, min_nan, project_out, project_out_vec, spectral_norm, sub_mat,
};

#[derive(Clone, Debug)]
pub(crate) struct DecodedSpace {
    pub coordinates: Vec<Expr>,
    pub values: Mat,
    pub defect: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Abort {
    LinAlg,
    Invalid,
}

impl From<LinAlgError> for Abort {
    fn from(_: LinAlgError) -> Abort {
        Abort::LinAlg
    }
}

pub(crate) type Res<T> = Result<T, Abort>;

fn lsq_failure(error: TryLsqError<Abort>) -> Abort {
    match error {
        TryLsqError::Fun(abort) => abort,
        TryLsqError::Lsq(LsqError::SvdNotConverged) => Abort::LinAlg,
        TryLsqError::Lsq(_) => Abort::Invalid,
    }
}

fn number(x: f64, snap: f64) -> Expr {
    if snap != 0.
        && let Some(f) = limit_denominator(x, 128)
        && (x - f.to_f64()).abs() <= snap * greater(1., x.abs())
    {
        return Expr::num(Num::Rat(f));
    }
    Expr::float(x)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Op {
    Fixed,
    Sin,
    Cos,
    Exp,
    Log,
    Inv,
    Sqrt,
    Tanh,
}

pub(crate) struct Factor {
    pub symbol: Expr,
    pub data: Vec<f64>,
    pub op: Op,
    pub bounds: (f64, f64),
}

impl Factor {
    fn fixed(symbol: Expr, data: Vec<f64>) -> Arc<Factor> {
        Arc::new(Factor { symbol, data, op: Op::Fixed, bounds: (f64::NEG_INFINITY, f64::INFINITY) })
    }

    fn expression(&self, rate: f64, snap: f64) -> Expr {
        if self.op == Op::Fixed {
            return self.symbol.clone();
        }
        let u = number(rate, snap) * &self.symbol;
        match self.op {
            Op::Log => (1 + u).log(),
            Op::Inv => (1 + u).recip(),
            Op::Sqrt => (1 + u).sqrt(),
            Op::Sin => u.sin(),
            Op::Cos => u.cos(),
            Op::Exp => u.exp(),
            Op::Tanh => u.tanh(),
            Op::Fixed => unreachable!("handled above"),
        }
    }

    fn apply(&self, u: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let pair = |f: &dyn Fn(f64) -> (f64, f64)| u.iter().map(|&x| f(x)).unzip();
        match self.op {
            Op::Sin => pair(&|x| (x.sin(), x.cos())),
            Op::Cos => pair(&|x| (x.cos(), -x.sin())),
            Op::Exp => pair(&|x| {
                let y = x.exp();
                (y, y)
            }),
            Op::Log => pair(&|x| (x.ln_1p(), 1. / (1. + x))),
            Op::Inv => pair(&|x| {
                let y = 1. / (1. + x);
                (y, -y * y)
            }),
            Op::Sqrt => pair(&|x| {
                let y = (1. + x).sqrt();
                (y, 0.5 / y)
            }),
            Op::Tanh => pair(&|x| {
                let y = x.tanh();
                (y, 1. - y * y)
            }),
            Op::Fixed => unreachable!("a fixed factor has no rate"),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Atom {
    pub factors: Vec<Arc<Factor>>,
    pub rates: Vec<f64>,
    ridge: bool,
}

impl Atom {
    pub(crate) fn fixed(symbol: Expr, data: Vec<f64>) -> Atom {
        Atom { factors: vec![Factor::fixed(symbol, data)], rates: Vec::new(), ridge: false }
    }

    fn product(factors: Vec<Arc<Factor>>, rates: Vec<f64>) -> Atom {
        Atom { factors, rates, ridge: false }
    }

    fn with_rates(&self, rates: Vec<f64>) -> Atom {
        Atom { factors: self.factors.clone(), rates, ridge: self.ridge }
    }

    fn family(&self) -> Vec<usize> {
        self.factors.iter().map(|f| Arc::as_ptr(f) as usize).collect()
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        self.factors.iter().filter(|f| f.op != Op::Fixed).map(|f| f.bounds).collect()
    }

    fn expression(&self, snap: f64) -> Expr {
        if self.ridge {
            let u = Expr::sum(self.rates.iter().zip(&self.factors).map(|(t, f)| number(*t, snap) * &f.symbol));
            return match self.factors[0].op {
                Op::Sin => u.sin(),
                Op::Cos => u.cos(),
                _ => u.exp(),
            };
        }
        let mut rates = self.rates.iter();
        Expr::product(self.factors.iter().map(|f| {
            let rate = if f.op == Op::Fixed { 0. } else { *rates.next().expect("one rate per elementary factor") };
            f.expression(rate, snap)
        }))
    }

    pub(crate) fn jet(&self, rates: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
        if self.ridge {
            let n = self.factors[0].data.len();
            let mut u = vec![0.; n];
            for (t, f) in rates.iter().zip(&self.factors) {
                u.iter_mut().zip(&f.data).for_each(|(s, d)| *s += t * d);
            }
            let (y, dy) = self.factors[0].apply(&u);
            let derivatives = self.factors.iter().map(|f| dy.iter().zip(&f.data).map(|(a, b)| a * b).collect()).collect();
            return (y, derivatives);
        }
        let mut rates = rates.iter();
        let mut value: Option<Vec<f64>> = None;
        let mut derivatives: Vec<Vec<f64>> = Vec::new();
        for f in &self.factors {
            let (y, dy) = if f.op == Op::Fixed {
                (f.data.clone(), None)
            } else {
                let rate = *rates.next().expect("one rate per elementary factor");
                let u: Vec<f64> = f.data.iter().map(|d| rate * d).collect();
                let (y, mut dy) = f.apply(&u);
                dy.iter_mut().zip(&f.data).for_each(|(a, b)| *a *= b);
                (y, Some(dy))
            };
            if value.is_some() {
                for d in &mut derivatives {
                    d.iter_mut().zip(&y).for_each(|(a, b)| *a *= b);
                }
            }
            if let Some(mut dy) = dy {
                if let Some(v) = &value {
                    dy.iter_mut().zip(v).for_each(|(a, b)| *a *= b);
                }
                derivatives.push(dy);
            }
            value = Some(match value {
                None => y,
                Some(mut v) => {
                    v.iter_mut().zip(&y).for_each(|(a, b)| *a *= b);
                    v
                }
            });
        }
        (value.expect("an atom has at least one factor"), derivatives)
    }

    pub(crate) fn value(&self) -> Vec<f64> {
        self.jet(&self.rates).0
    }
}

fn columns(atoms: &[Atom]) -> Mat {
    Mat::from_cols(&atoms.iter().map(Atom::value).collect::<Vec<_>>())
}

fn unit_columns(a: &Mat) -> (Mat, Vec<f64>) {
    let mut norms = a.col_norms();
    norms.iter_mut().filter(|v| **v == 0.).for_each(|v| *v = 1.);
    (Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] / norms[j]), norms)
}

pub(crate) fn basis(a: &Mat, threshold: f64) -> Res<Mat> {
    if a.cols() == 0 {
        return Ok(Mat::zeros(a.rows(), 0));
    }
    let decomposition = svd(a)?;
    let keep = decomposition.s.iter().filter(|s| **s > threshold).count();
    Ok(col_range(&decomposition.u, 0, keep))
}

fn extend(base: &Mat, atoms: &[Atom]) -> Res<Mat> {
    if atoms.is_empty() {
        return Ok(base.clone());
    }
    let (f, _) = unit_columns(&columns(atoms));
    let u = basis(&project_out(&f, base), 1e-12)?;
    if u.cols() == 0 {
        return Ok(base.clone());
    }
    Ok(Mat::hstack(&[base, &qr(&project_out(&u, base)).0]))
}

fn residual(q: &Mat, span: &Mat) -> Mat {
    project_out(q, span)
}

fn polynomials(symbols: &[Expr], x: &Mat, max_degree: usize) -> Vec<Vec<Atom>> {
    (1..=max_degree)
        .map(|degree| {
            combinations_with_replacement(symbols.len(), degree)
                .into_iter()
                .map(|idx| {
                    let symbol = Expr::product(idx.iter().map(|&i| symbols[i].clone()));
                    let data = x.row_iter().map(|r| idx.iter().map(|&i| r[i]).product()).collect();
                    Atom::fixed(symbol, data)
                })
                .collect()
        })
        .collect()
}

fn waves(symbol: &Expr, data: &[f64], nfit: usize, simple: bool) -> Vec<(Atom, bool)> {
    let mut out = Vec::new();
    let hi = max_nan(data.iter().copied());
    let lo = min_nan(data.iter().copied());
    let size = greater(hi, -lo);
    if size == 0. {
        return out;
    }
    let fit = &data[..nfit];
    let factor = |op: Op, bounds: (f64, f64)| Arc::new(Factor { symbol: symbol.clone(), data: fit.to_vec(), op, bounds });
    let unit = if (0.65..=1.5).contains(&size) { 1. } else { 1. / size };
    for op in [Op::Sin, Op::Cos] {
        let top = 18. / size;
        let f = factor(op, (0.02 / size, top));
        for t in [0.5, 1., 2., 3., 4., 5., 6., 7., 8., 10., 12., 14., 16.] {
            if t * unit < top {
                let pair = simple && [1., 2., 3., 4., 6.].contains(&t);
                out.push((Atom::product(vec![f.clone()], vec![t * unit]), pair));
            }
        }
    }
    if simple {
        let f = factor(Op::Tanh, (0.02 / size, 12. / size));
        for t in [0.5, 1., 2., 4.] {
            out.push((Atom::product(vec![f.clone()], vec![t * unit]), false));
        }
    }
    for (sign, edge) in [(1., -lo), (-1., hi)] {
        let floor = 0.01 / size;
        let top = 12. / size;
        let bounds = if sign > 0. { (floor, top) } else { (-top, -floor) };
        let f = factor(Op::Exp, bounds);
        for t in [0.4, 1., 2., 3.5, 6., 9.] {
            if t * unit < top {
                let pair = simple && [1., 2., 3.5].contains(&t);
                out.push((Atom::product(vec![f.clone()], vec![sign * t * unit]), pair));
            }
        }
        let limit = if edge > 0. { (32. / size).min((1. - 1e-10) / edge) } else { 32. / size };
        let bounds = if sign > 0. { (floor, limit) } else { (-limit, -floor) };
        for op in [Op::Log, Op::Inv, Op::Sqrt] {
            let f = factor(op, bounds);
            let mut seeds = vec![unit, 0.5 * unit, 2. * unit, 5. * unit];
            if limit < 10. / size {
                seeds.extend([0.82 * limit, 0.985 * limit]);
            }
            for t in seeds {
                if floor < t && t < limit {
                    let pair = simple && op == Op::Log && (t == unit || t == 0.5 * unit);
                    out.push((Atom::product(vec![f.clone()], vec![sign * t]), pair));
                }
            }
        }
    }
    out
}

struct Pool {
    atoms: Vec<Atom>,
    preference: Vec<f64>,
    data: Mat,
    inputs: Vec<(Sym, Arc<Factor>)>,
}

impl Pool {
    fn new(symbols: &[Expr], x: &Mat, nfit: usize, polynomial_terms: &[Atom]) -> Pool {
        let d = symbols.len();
        let mut atoms: Vec<Atom> = Vec::new();
        let mut cols: Vec<Vec<f64>> = Vec::new();
        let mut levels: Vec<u8> = Vec::new();
        let mut add = |a: Atom, y: Vec<f64>, level: u8| {
            atoms.push(a);
            cols.push(y);
            levels.push(level);
        };
        let times = |y: &[f64], w: &[f64]| -> Vec<f64> { y.iter().zip(w).map(|(a, b)| a * b).collect() };
        for a in polynomial_terms {
            add(a.clone(), a.factors[0].data.clone(), 0);
        }
        let column = |j: usize| x.col(j);
        let raw: Vec<Arc<Factor>> = (0..d).map(|j| Factor::fixed(symbols[j].clone(), column(j)[..nfit].to_vec())).collect();
        let mut quadratics = Vec::new();
        for i in 0..d {
            for j in i..d {
                quadratics.push(Factor::fixed(&raw[i].symbol * &raw[j].symbol, times(&raw[i].data, &raw[j].data)));
            }
        }
        let mut pairs: Vec<Vec<(Atom, Vec<f64>)>> = Vec::new();
        for (j, s) in symbols.iter().enumerate() {
            let z = column(j);
            let positive: Vec<f64> = z.iter().map(|v| v.abs()).collect();
            add(Atom::fixed(s.abs(), positive[..nfit].to_vec()), positive[..nfit].to_vec(), 0);
            if min_nan(positive.iter().copied()) > 0. {
                let arg = if min_nan(z.iter().copied()) > 0. { s.clone() } else { s.abs() };
                let log: Vec<f64> = positive[..nfit].iter().map(|v| v.ln()).collect();
                add(Atom::fixed(arg.log(), log.clone()), log, 0);
            }
            let squared: Vec<f64> = z.iter().map(|v| v * v).collect();
            let mut current = Vec::new();
            for (arg, v, first) in [(s.clone(), &z, true), (s.powi(2), &squared, false)] {
                for (a, pair) in waves(&arg, v, nfit, first) {
                    let y = a.value();
                    let op = a.factors[0].op;
                    let simple = op == Op::Log || (first && matches!(op, Op::Sin | Op::Cos | Op::Exp));
                    add(a.clone(), y.clone(), if simple { 0 } else { 2 });
                    if pair {
                        current.push((a.clone(), y.clone()));
                        for b in &quadratics {
                            let mut factors = a.factors.clone();
                            factors.push(b.clone());
                            add(Atom::product(factors, a.rates.clone()), times(&y, &b.data), 3);
                        }
                    }
                    if pair || op == Op::Log {
                        for b in &raw {
                            let mut factors = a.factors.clone();
                            factors.push(b.clone());
                            add(Atom::product(factors, a.rates.clone()), times(&y, &b.data), 2);
                        }
                    }
                }
            }
            for prior in &pairs {
                for (a, y) in &current {
                    for (b, w) in prior {
                        let factors = a.factors.iter().chain(&b.factors).cloned().collect();
                        let rates = a.rates.iter().chain(&b.rates).copied().collect();
                        add(Atom::product(factors, rates), times(y, w), 3);
                    }
                }
            }
            pairs.push(current);
        }
        for pair in combinations(d, 2) {
            let (i, j) = (pair[0], pair[1]);
            let (a, b) = (&symbols[i], &symbols[j]);
            let (u, v) = (column(i), column(j));
            let zip = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> { u.iter().zip(&v).map(|(p, q)| f(*p, *q)).collect() };
            let arguments =
                [(a + b, zip(&|p, q| p + q)), (a - b, zip(&|p, q| p - q)), (a * b, zip(&|p, q| p * q)), (a.powi(2) + b.powi(2), zip(&|p, q| p * p + q * q))];
            for (s, z) in &arguments {
                for (atom, _) in waves(s, z, nfit, false) {
                    let y = atom.value();
                    add(atom.clone(), y.clone(), 1);
                    let op = atom.factors[0].op;
                    if matches!(op, Op::Sin | Op::Cos | Op::Exp | Op::Log) && atom.rates[0].abs() <= 4. {
                        for r in &raw {
                            let mut factors = atom.factors.clone();
                            factors.push(r.clone());
                            add(Atom::product(factors, atom.rates.clone()), times(&y, &r.data), 3);
                        }
                    }
                }
            }
        }
        for triple in combinations(d, 3) {
            let (a, b, c) = (&symbols[triple[0]], &symbols[triple[1]], &symbols[triple[2]]);
            let (u, v, w) = (column(triple[0]), column(triple[1]), column(triple[2]));
            let zip = |f: &dyn Fn(f64, f64, f64) -> f64| -> Vec<f64> { (0..u.len()).map(|r| f(u[r], v[r], w[r])).collect() };
            let arguments = [
                (a + b + c, zip(&|p, q, r| p + q + r)),
                (a + b - c, zip(&|p, q, r| p + q - r)),
                (a - b + c, zip(&|p, q, r| p - q + r)),
                (a - b - c, zip(&|p, q, r| p - q - r)),
                (a * b * c, zip(&|p, q, r| p * q * r)),
            ];
            for (s, z) in &arguments {
                for (atom, _) in waves(s, z, nfit, false) {
                    if matches!(atom.factors[0].op, Op::Sin | Op::Cos | Op::Exp | Op::Log) {
                        let y = atom.value();
                        add(atom, y, 2);
                    }
                }
            }
        }
        let preference = levels.iter().map(|&l| 1. - 0.012 * f64::from(l)).collect();
        let mut data = Mat::from_cols(&cols);
        let means = col_means(&data);
        for row in data.as_mut_slice().chunks_exact_mut(means.len().max(1)) {
            row.iter_mut().zip(&means).for_each(|(v, m)| *v -= m);
        }
        let (data, _) = unit_columns(&data);
        let inputs = raw.iter().map(|r| (r.symbol.as_sym().expect("the inputs are symbols"), r.clone())).collect();
        Pool { atoms, preference, data, inputs }
    }

    fn ridge(&self, atom: &Atom) -> Option<Atom> {
        let f = &atom.factors[0];
        if atom.factors.len() != 1 || !matches!(f.op, Op::Sin | Op::Cos | Op::Exp) {
            return None;
        }
        let Node::Add(terms) = f.symbol.node() else { return None };
        let mut parts = Vec::with_capacity(terms.len());
        for term in terms.iter() {
            let (sign, rest) = term.coeff_rest();
            let input = rest.as_sym().and_then(|s| self.inputs.iter().find(|(known, _)| *known == s))?;
            parts.push((sign.to_f64(), &input.1));
        }
        let (mut factors, mut rates) = (Vec::new(), Vec::new());
        for (sign, input) in parts {
            let scale = max_nan(input.data.iter().map(|v| v.abs()));
            if scale == 0. {
                return None;
            }
            let top = greater(atom.rates[0].abs(), if f.op == Op::Exp { 12. } else { 18. } / scale);
            factors.push(Arc::new(Factor { symbol: input.symbol.clone(), data: input.data.clone(), op: f.op, bounds: (-top, top) }));
            rates.push(sign * atom.rates[0]);
        }
        Some(Atom { factors, rates, ridge: true })
    }

    fn scores(&self, base: &Mat, frame: &Mat) -> Vec<f64> {
        let count = self.atoms.len();
        let z = base.t_matmul(&self.data);
        let mut norm2 = vec![0.; count];
        for row in z.row_iter() {
            norm2.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
        }
        norm2.iter_mut().for_each(|s| *s = 1. - *s);
        let small: Vec<usize> = (0..count).filter(|&j| norm2[j] < 1e-7).collect();
        if !small.is_empty() {
            let tail = sub_mat(&self.data.select_cols(&small), &base.matmul(&z.select_cols(&small)));
            let mut sums = vec![0.; small.len()];
            for row in tail.row_iter() {
                sums.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
            }
            small.iter().zip(sums).for_each(|(&j, s)| norm2[j] = s);
        }
        norm2.iter_mut().filter(|s| **s < 1e-18).for_each(|s| *s = f64::INFINITY);
        let c = residual(frame, base).t_matmul(&self.data);
        let mut gain = vec![0.; count];
        for row in c.row_iter() {
            gain.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
        }
        gain.iter().zip(&norm2).map(|(g, n)| g / n).collect()
    }
}

fn bounded<'a>(bounds: &[(f64, f64)], steps: usize, tolerances: [f64; 3], jac: &'a RefCell<Mat>) -> LsqOptions<'a> {
    LsqOptions {
        jac: Some(Box::new(move |_: &[f64]| jac.borrow().clone())),
        bounds: Some(Bounds::new(bounds.iter().map(|b| b.0).collect(), bounds.iter().map(|b| b.1).collect())),
        method: LsqMethod::Trf,
        ftol: Some(tolerances[0]),
        xtol: Some(tolerances[1]),
        gtol: Some(tolerances[2]),
        x_scale: XScale::Auto,
        max_nfev: Some(steps),
    }
}

fn optimize(base: &Mat, target: &Mat, atoms: &[Atom], steps: usize) -> Res<Vec<Atom>> {
    let varying: Vec<&Atom> = atoms.iter().filter(|a| !a.rates.is_empty()).collect();
    if varying.is_empty() {
        return Ok(atoms.to_vec());
    }
    let fixed: Vec<Atom> = atoms.iter().filter(|a| a.rates.is_empty()).cloned().collect();
    let base = extend(base, &fixed)?;
    let target = residual(target, &base);
    let start: Vec<f64> = varying.iter().flat_map(|a| a.rates.iter().copied()).collect();
    let bounds: Vec<(f64, f64)> = varying.iter().flat_map(|a| a.bounds()).collect();
    let owner: Vec<usize> = varying.iter().enumerate().flat_map(|(i, a)| std::iter::repeat_n(i, a.rates.len())).collect();
    let (n, k) = target.shape();
    let (nv, np) = (varying.len(), start.len());
    let jac = RefCell::new(Mat::zeros(n * k, np));
    let fun = |t: &[f64]| -> Res<Vec<f64>> {
        let (mut values, mut derivatives) = (Vec::with_capacity(nv), Vec::with_capacity(np));
        let mut at = 0;
        for a in &varying {
            let (y, dy) = a.jet(&t[at..at + a.rates.len()]);
            values.push(y);
            derivatives.extend(dy);
            at += a.rates.len();
        }
        values.extend(derivatives);
        let b = project_out(&Mat::from_cols(&values), &base);
        let (f, scale) = unit_columns(&col_range(&b, 0, nv));
        let df = Mat::from_fn(n, np, |i, p| b[(i, nv + p)] / scale[owner[p]]);
        let inverse = pinv(&f, Some(1e-11))?;
        let coef = inverse.matmul(&target);
        let res = sub_mat(&target, &f.matmul(&coef));
        let perp = sub_mat(&df, &f.matmul(&inverse.matmul(&df)));
        let moved = df.t_matmul(&res);
        let mut j = jac.borrow_mut();
        for i in 0..n {
            for c in 0..k {
                let row = j.row_mut(i * k + c);
                for p in 0..np {
                    row[p] = -(perp[(i, p)] * coef[(owner[p], c)] + inverse[(owner[p], i)] * moved[(p, c)]);
                }
            }
        }
        Ok(res.into_vec())
    };
    let options = bounded(&bounds, steps, [2e-13, 2e-13, 1e-14], &jac);
    let result = try_least_squares(fun, &start, &options).map_err(lsq_failure)?;
    let mut fitted = result.x.iter().copied();
    Ok(atoms.iter().map(|a| a.with_rates(fitted.by_ref().take(a.rates.len()).collect())).collect())
}

fn shortlist(pool: &Pool, scores: &[f64], threshold: f64, limit: usize) -> Vec<usize> {
    let mut tried: Vec<Vec<usize>> = Vec::new();
    let mut out = Vec::new();
    for idx in argsort_descending(scores) {
        if scores[idx] < threshold || tried.len() >= limit {
            break;
        }
        let family = pool.atoms[idx].family();
        if !tried.contains(&family) {
            tried.push(family);
            out.push(idx);
        }
    }
    out
}

fn intersection(atom: &Atom, base: &Mat, u: &Mat, tol: f64) -> Res<Option<Atom>> {
    let n = base.rows();
    let jac = RefCell::new(Mat::zeros(n, atom.rates.len()));
    let fun = |t: &[f64]| -> Res<Vec<f64>> {
        let (v, dv) = atom.jet(t);
        let mut cols = vec![v];
        cols.extend(dv);
        let a = project_out(&Mat::from_cols(&cols), base);
        let length = norm(&a.col(0));
        if length == 0. {
            *jac.borrow_mut() = Mat::zeros(n, t.len());
            return Ok(base.col(0));
        }
        let p: Vec<f64> = a.col_iter(0).map(|x| x / length).collect();
        if !t.is_empty() {
            let mut dp = Mat::from_fn(n, t.len(), |i, c| a[(i, c + 1)] / length);
            let along = dp.tmatvec(&p);
            for (row, pi) in dp.as_mut_slice().chunks_exact_mut(t.len()).zip(&p) {
                row.iter_mut().zip(&along).for_each(|(x, s)| *x -= pi * s);
            }
            *jac.borrow_mut() = project_out(&dp, u);
        }
        Ok(project_out_vec(&p, u))
    };
    if norm(&fun(&atom.rates)?) <= tol {
        return Ok(Some(atom.clone()));
    }
    if !atom.rates.is_empty() {
        let options = bounded(&atom.bounds(), 18, [1e-12, 1e-13, 1e-14], &jac);
        let result = try_least_squares(fun, &atom.rates, &options).map_err(lsq_failure)?;
        if norm(&result.fun) <= tol {
            return Ok(Some(atom.with_rates(result.x)));
        }
    }
    Ok(None)
}

fn propose(pool: &Pool, base: &Mat, frame: &Mat) -> Res<Option<Atom>> {
    let gain = pool.scores(base, frame);
    let weighted: Vec<f64> = gain.iter().zip(&pool.preference).map(|(g, p)| g * p).collect();
    let (mut best, mut largest) = (None, 0.);
    let energy = dot(frame.as_slice(), frame.as_slice());
    for idx in shortlist(pool, &weighted, 0.8 * max_nan(weighted.iter().copied()), 6) {
        let mut atom = pool.atoms[idx].clone();
        if !atom.rates.is_empty() {
            atom = optimize(base, frame, &[atom], 14)?.remove(0);
        }
        let v = project_out_vec(&atom.value(), base);
        let length = norm(&v);
        if length == 0. {
            continue;
        }
        let unit: Vec<f64> = v.iter().map(|x| x / length).collect();
        let c = frame.tmatvec(&unit);
        let score = dot(&c, &c);
        if score > largest {
            largest = score;
            best = Some(atom);
            if score >= 0.995 * energy {
                break;
            }
        }
    }
    Ok(best)
}

fn exchange(pool: &Pool, base: &Mat, q: &Mat, mut chosen: Vec<Atom>, mut span: Mat, tol: f64) -> Res<(Vec<Atom>, Mat)> {
    let mut err = frobenius(&residual(q, &span));
    for i in 0..chosen.len() {
        if err <= tol {
            break;
        }
        let old = chosen[i].clone();
        let rest: Vec<Atom> = chosen.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, a)| a.clone()).collect();
        let other = extend(base, &rest)?;
        let r = residual(q, &other);
        if err > 0.3 * frobenius(&r) {
            continue;
        }
        let gain = pool.scores(&other, &r);
        let (mut best, initial) = (old.clone(), err);
        for idx in shortlist(pool, &gain, 0.9 * max_nan(gain.iter().copied()), 9) {
            let mut a = pool.atoms[idx].clone();
            if a.family() == old.family() {
                continue;
            }
            if !a.rates.is_empty() {
                a = optimize(&other, &r, &[a], 16)?.remove(0);
            }
            let f = extend(&other, std::slice::from_ref(&a))?;
            let loss = frobenius(&residual(q, &f));
            if loss < err {
                best = a;
                err = loss;
                if err <= tol {
                    break;
                }
            }
        }
        if err < 0.999 * initial {
            chosen[i] = best;
            chosen = optimize(base, q, &chosen, 24)?;
            span = extend(base, &chosen)?;
            err = frobenius(&residual(q, &span));
        } else {
            err = initial;
        }
    }
    Ok((chosen, span))
}

pub(crate) struct Problem {
    pub symbols: Vec<Expr>,
    pub tol: f64,
    pub x: Mat,
    order: Vec<usize>,
    pub fit: Vec<usize>,
    pub n: usize,
    pub k: usize,
    pub q: Mat,
    full_q: Mat,
    pub one: Mat,
    columns: Columns,
}

impl Problem {
    fn new(x: &Mat, w: &Mat, tol: f64) -> Res<Problem> {
        let (n, d) = x.shape();
        let order = Generator::new(0).permutation(n);
        let fit = order[..n - (n / 6).max(6)].to_vec();
        let k = w.cols();
        let anchor = w.row(fit[0]).to_vec();
        let mut wc = Mat::from_fn(n, k, |i, j| w[(i, j)] - anchor[j]);
        let means = col_means(&wc.select_rows(&fit));
        for row in wc.as_mut_slice().chunks_exact_mut(k) {
            row.iter_mut().zip(&means).for_each(|(v, m)| *v -= m);
        }
        let (scaled, norms) = unit_columns(&wc.select_rows(&fit));
        let decomposition = svd(&scaled)?;
        let s = &decomposition.s;
        if s[k - 1] <= 1e-12 * s[0] {
            return Err(Abort::LinAlg);
        }
        let vt = &decomposition.vt;
        let mixing = Mat::from_fn(k, k, |j, l| vt[(l, j)] / s[l]);
        let full_q = Mat::from_fn(n, k, |i, j| wc[(i, j)] / norms[j]).matmul(&mixing);
        let rows = fit.len();
        Ok(Problem {
            symbols: Expr::inputs(d),
            tol,
            x: x.clone(),
            order,
            n: rows,
            k,
            q: decomposition.u,
            full_q,
            one: Mat::filled(rows, 1, (rows as f64).powf(-0.5)),
            columns: Columns::new(x),
            fit,
        })
    }

    fn check(&self, coordinates: Vec<Expr>) -> Res<Option<DecodedSpace>> {
        if coordinates.iter().any(|c| c.is_constant()) {
            return Ok(None);
        }
        let values = Mat::from_cols(&coordinates.iter().map(|c| self.columns.eval(c)).collect::<Vec<_>>());
        if !values.is_finite() {
            return Ok(None);
        }
        let means = col_means(&values.select_rows(&self.fit));
        let centered = Mat::from_fn(values.rows(), self.k, |i, j| values[(i, j)] - means[j]);
        let (f, scales) = unit_columns(&centered.select_rows(&self.fit));
        let solution = lstsq_mat(&f, &self.q, Some(1e-11))?;
        if solution.rank < self.k {
            return Ok(None);
        }
        let mapped = Mat::from_fn(values.rows(), self.k, |i, j| centered[(i, j)] / scales[j]).matmul(&solution.x);
        let defect = spectral_norm(&sub_mat(&mapped, &self.full_q))?;
        Ok((defect <= self.tol).then_some(DecodedSpace { coordinates, values, defect }))
    }

    pub(crate) fn decode_support(&self, atoms: &[Atom]) -> Res<Option<DecodedSpace>> {
        if atoms.len() < self.k {
            return Ok(None);
        }
        let mut f = columns(atoms);
        let means = col_means(&f);
        for row in f.as_mut_slice().chunks_exact_mut(atoms.len()) {
            row.iter_mut().zip(&means).for_each(|(v, m)| *v -= m);
        }
        let (f, scales) = unit_columns(&f);
        let coef = lstsq_mat(&f, &self.q, Some(1e-11))?.x;
        if spectral_norm(&sub_mat(&f.matmul(&coef), &self.q))? > self.tol {
            return Ok(None);
        }
        let piv: Vec<usize> = qr_pivot(&coef.t()).2[..self.k].to_vec();
        let mut c = solve_mat(&coef.select_rows(&piv).t(), &coef.t())?.t();
        for (l, &row) in piv.iter().enumerate() {
            for j in 0..self.k {
                c[(row, j)] = if j == l { 1. } else { 0. };
            }
        }
        let coeff = Mat::from_fn(atoms.len(), self.k, |i, j| c[(i, j)] * scales[piv[j]] / scales[i]);
        for snap in [(100. * self.tol).min(1e-4), 2. * self.tol, 0.] {
            let floor = if snap != 0. { snap } else { 1e-14 };
            let live = |i: usize, j: usize| c[(i, j)].abs() > floor;
            let expressions: Vec<Option<Expr>> = atoms.iter().enumerate().map(|(i, a)| (0..self.k).any(|j| live(i, j)).then(|| a.expression(snap))).collect();
            let coords = (0..self.k)
                .map(|j| {
                    Expr::sum(
                        (0..atoms.len())
                            .filter(|&i| live(i, j))
                            .map(|i| number(coeff[(i, j)], snap) * expressions[i].as_ref().expect("a live row has an expression")),
                    )
                })
                .collect();
            if let Some(result) = self.check(coords)? {
                return Ok(Some(result));
            }
        }
        Ok(None)
    }

    fn intersections(&self, pool: &Pool, block: &[Atom]) -> Res<(Vec<Atom>, Mat)> {
        let mut base = extend(&self.one, block)?;
        let mut locked: Vec<Atom> = Vec::new();
        for _ in 0..self.k {
            let rest = residual(&self.q, &base);
            if spectral_norm(&rest)? <= self.tol {
                break;
            }
            let u = basis(&rest, self.tol * 0.25)?;
            let angle = pool.scores(&base, &u);
            let limit = 0.25 * self.tol / greater(0.01, frobenius(&rest));
            let mut found = None;
            for idx in shortlist(pool, &angle, 0.65, 14) {
                let atom = &pool.atoms[idx];
                let mut hit = intersection(atom, &base, &u, limit)?;
                if hit.is_none()
                    && let Some(ridge) = pool.ridge(atom)
                {
                    hit = intersection(&ridge, &base, &u, limit)?;
                }
                if hit.is_some() {
                    found = hit;
                    break;
                }
            }
            let Some(hit) = found else { break };
            base = extend(&base, std::slice::from_ref(&hit))?;
            locked.push(hit);
        }
        Ok((block.iter().cloned().chain(locked).collect(), base))
    }

    fn search(&self, pool: &Pool, block: &[Atom], base: &Mat, budget: usize) -> Res<Option<DecodedSpace>> {
        let mut chosen: Vec<Atom> = Vec::new();
        let mut span = base.clone();
        for _ in 0..budget {
            let Some(a) = propose(pool, &span, &residual(&self.q, &span))? else { break };
            chosen.push(a);
            chosen = optimize(base, &self.q, &chosen, 28)?;
            span = extend(base, &chosen)?;
            if (2..=7).contains(&chosen.len()) && frobenius(&residual(&self.q, &span)) < 0.02 {
                for _ in 0..3 {
                    let previous: Vec<Vec<usize>> = chosen.iter().map(Atom::family).collect();
                    (chosen, span) = exchange(pool, base, &self.q, chosen, span, self.tol.min(1e-11))?;
                    if previous == chosen.iter().map(Atom::family).collect::<Vec<_>>() {
                        break;
                    }
                }
            }
            if spectral_norm(&residual(&self.q, &span))? <= self.tol {
                let support: Vec<Atom> = block.iter().chain(&chosen).cloned().collect();
                return self.decode_support(&support);
            }
        }
        Ok(None)
    }

    fn run(&self) -> Res<Option<DecodedSpace>> {
        let mut x = self.x.select_rows(&self.order);
        let mut symbols = self.symbols.clone();
        let active: Vec<bool> = col_ptp(&x.slice_rows(0, self.n)).iter().map(|p| *p > 0.).collect();
        if !active.iter().any(|a| *a) {
            return Ok(None);
        }
        if !active.iter().all(|a| *a) {
            let keep: Vec<usize> = (0..active.len()).filter(|&j| active[j]).collect();
            x = x.select_cols(&keep);
            symbols = keep.iter().map(|&j| self.symbols[j].clone()).collect();
        }
        let x_fit = x.slice_rows(0, self.n);
        let mut terms: Vec<Atom> = Vec::new();
        let mut blocks: Vec<(Vec<Atom>, usize)> = Vec::new();
        let mut provisional: Option<DecodedSpace> = None;
        let groups = polynomials(&symbols, &x_fit, 5);
        for (degree, group) in groups.iter().enumerate().map(|(i, g)| (i + 1, g)) {
            terms.extend(group.iter().cloned());
            if degree == 2 && terms.len() + self.k + 4 < self.n {
                blocks.push((terms.clone(), 6 + 2 * self.k));
            }
            if (degree == 3 || degree == 4) && ((terms.len() + self.k) as f64) < 0.75 * self.n as f64 {
                blocks.push((terms.clone(), 4 + self.k));
            }
            if self.k <= terms.len()
                && (terms.len() as f64) < 0.8 * self.n as f64
                && let Some(result) = self.decode_support(&terms)?
            {
                if degree <= 2 || result.defect < 1e-11 {
                    return Ok(Some(result));
                }
                if provisional.as_ref().is_none_or(|p| result.defect < p.defect) {
                    provisional = Some(result);
                }
            }
        }
        let pool = Pool::new(&symbols, &x, self.n, &terms);
        let mut pending = Vec::new();
        blocks.push((Vec::new(), 8 + 2 * self.k));
        for (block, budget) in &blocks {
            let (support, base) = self.intersections(&pool, block)?;
            if spectral_norm(&residual(&self.q, &base))? <= self.tol {
                if let Some(result) = self.decode_support(&support)?
                    && provisional.as_ref().is_none_or(|p| result.defect < p.defect)
                {
                    if provisional.is_none() || result.defect < 1e-11 {
                        return Ok(Some(result));
                    }
                    provisional = Some(result);
                }
            } else {
                pending.push((support, base, *budget));
            }
        }
        if provisional.is_some() {
            return Ok(provisional);
        }
        for (support, base, budget) in &pending {
            if let Some(result) = self.search(&pool, support, base, *budget)? {
                return Ok(Some(result));
            }
        }
        orbits::intersect(self, &groups[0])
    }
}

pub(crate) fn decode(x: &Mat, w: &Mat, tolerance: f64) -> Option<DecodedSpace> {
    if x.rows() != w.rows() || !(tolerance.is_finite() && tolerance > 0.) {
        return None;
    }
    if x.cols() == 0 || w.cols() == 0 || x.rows() < (w.cols() + 8).max(12) {
        return None;
    }
    if !x.is_finite() || !w.is_finite() {
        return None;
    }
    Problem::new(x, w, tolerance).and_then(|problem| problem.run()).ok().flatten()
}
