use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, allclose, axpy, dot, lstsq_gelsy, max_abs, mean, norm, std};
use eqfind_core::{Columns, Expr, Mat, Num};

mod quadratic;
pub(super) use quadratic::quadratic;

struct Factor {
    expr: Expr,
    values: Vec<f64>,
    scale: f64,
}

impl Factor {
    fn new(expr: Expr, mut values: Vec<f64>, scale: f64) -> Option<Self> {
        let length = norm(&values);
        let scale = scale * length;
        if !(1e-60..1e60).contains(&scale) {
            return None;
        }
        for v in &mut values {
            *v /= length;
        }
        Some(Self { expr, values, scale })
    }

    fn times(&self, other: &Self) -> Option<Self> {
        let values = self.values.iter().zip(&other.values).map(|(x, y)| x * y).collect();
        Self::new(&self.expr * &other.expr, values, self.scale * other.scale)
    }
}

struct Table {
    factors: Vec<Factor>,
    axes: Vec<usize>,
    atoms: Mat,
    squares: Mat,
    total: Vec<f64>,
    remaining: Vec<f64>,
    corr: Vec<f64>,
}

impl Table {
    fn new(cols: &Columns, residual: &[f64], nonlinear: bool) -> Option<Self> {
        let n = residual.len();
        let mut factors = vec![Factor::new(Expr::one(), vec![1.; n], 1.)?];
        let mut axes = vec![cols.dimension()];
        for (axis, x) in Expr::inputs(cols.dimension()).into_iter().enumerate() {
            let transforms = nonlinear.then(|| [x.sin(), x.cos(), x.powi(-1)]);
            for expr in transforms.into_iter().flatten().chain([x]) {
                if let Some(v) = predict(&expr, cols)
                    && let Some(f) = Factor::new(expr, v, 1.)
                {
                    factors.push(f);
                    axes.push(axis);
                }
            }
        }
        if factors.len() == 1 {
            return None;
        }
        let atoms = Mat::from_fn(n, factors.len(), |i, j| factors[j].values[i]);
        let squares = atoms.map(|x| x * x);
        let total = squares.gram().into_vec();
        let mut remaining = atoms.gram().into_vec();
        for (r, &s) in remaining.iter_mut().zip(&total) {
            *r = s - *r * *r / n as f64;
        }
        let corr = contract(&factors, residual, &atoms).into_vec();
        Some(Self { factors, axes, atoms, squares, total, remaining, corr })
    }

    fn complete(&self, cols: &Columns, y: &[f64], active: &[bool], support: &[usize]) -> Option<Expr> {
        let p = self.atoms.cols();
        let mut span = vec![0];
        span.extend((1..p).filter(|&j| active[self.axes[j]]));
        span.extend(support.iter().copied().filter(|&j| j >= p));
        if span.len() <= support.len() || span.len() > 96.min(y.len() / 3) {
            return None;
        }
        finish(cols, y, &self.factors, &span)
    }

    fn pivot(&self, residual: &[f64]) -> Option<(usize, usize, Option<usize>)> {
        let p = self.atoms.cols();
        let floor = (4. * (p as f64).ln() / residual.len() as f64).min(0.1);
        let mut best = floor * dot(residual, residual);
        let mut pick = None;
        for i in 1..self.factors.len() {
            for j in 0..p.min(i + 1) {
                let k = i * p + j;
                let d = self.remaining[k];
                let c = self.corr[k] * self.corr[k];
                if d > 1e-10 * self.total[k] && c > best * d {
                    best = c / d;
                    pick = Some((i, j, None));
                }
            }
        }
        pick.or_else(|| self.fold(residual, floor, best))
    }

    fn fold(&self, residual: &[f64], floor: f64, mut best: f64) -> Option<(usize, usize, Option<usize>)> {
        let p = self.atoms.cols();
        let n = residual.len();
        let mut amplitude: Vec<_> = residual.iter().map(|r| r.abs()).collect();
        let m = mean(&amplitude);
        for v in &mut amplitude {
            *v -= m;
        }
        let mut high = floor * dot(&amplitude, &amplitude);
        let mut anchor = None;
        for (j, factor) in self.factors[..p].iter().enumerate().skip(1) {
            let f = &factor.values;
            let sum = f.iter().map(|x| x.abs()).sum::<f64>();
            let d = 1. - sum * sum / n as f64;
            let c = f.iter().zip(&amplitude).map(|(x, y)| x.abs() * y).sum::<f64>();
            if d > 1e-10 && c > 0. && c * c > high * d {
                high = c * c / d;
                anchor = Some(j);
            }
        }
        let a = anchor?;
        let w = &self.factors[a].values;
        let signal: Vec<_> = residual.iter().zip(w).map(|(r, v)| r * v).collect();
        let corr = contract(&self.factors[..p], &signal, &self.atoms);
        let norms = Mat::from_fn(n, p, |i, j| w[i] * w[i] * self.squares[(i, j)]).t_matmul(&self.squares);
        let mut pick = None;
        for i in 1..p {
            for j in 1..=i {
                let c = corr[(i, j)].powi(2);
                let d = norms[(i, j)];
                if d > 0. && c > best * d {
                    best = c / d;
                    pick = Some((i, j, Some(a)));
                }
            }
        }
        pick
    }

    fn reduce(&mut self, q: &[f64], weight: f64) {
        let t = contract(&self.factors, q, &self.atoms);
        self.deflate(&t, weight);
    }

    fn deflate(&mut self, t: &Mat, weight: f64) {
        for ((d, c), &v) in self.remaining.iter_mut().zip(&mut self.corr).zip(t.as_slice()) {
            *d -= v * v;
            *c -= weight * v;
        }
    }

    fn extend(&mut self, product: Factor, basis: &[Vec<f64>], residual: &[f64]) {
        let f = &product.values;
        let size = self.squares.tmatvec(&f.iter().map(|v| v * v).collect::<Vec<_>>());
        let rhs = Mat::from_fn(f.len(), basis.len() + 1, |i, j| f[i] * if j == basis.len() { residual[i] } else { basis[j][i] });
        let proj = self.atoms.t_matmul(&rhs);
        for (row, &s) in proj.row_iter().zip(&size) {
            let (h, c) = row.split_at(basis.len());
            self.remaining.push(s - dot(h, h));
            self.corr.push(c[0]);
        }
        self.total.extend(size);
        self.factors.push(product);
    }
}

fn contract(factors: &[Factor], weights: &[f64], atoms: &Mat) -> Mat {
    let mut left = Mat::zeros(factors.len(), weights.len());
    for (row, f) in left.as_mut_slice().chunks_exact_mut(weights.len()).zip(factors) {
        for ((out, &x), &w) in row.iter_mut().zip(&f.values).zip(weights) {
            *out = x * w;
        }
    }
    left.matmul(atoms)
}

fn finish(cols: &Columns, y: &[f64], factors: &[Factor], support: &[usize]) -> Option<Expr> {
    let design = Mat::from_fn(y.len(), support.len(), |i, j| factors[support[j]].values[i]);
    let mut beta = lstsq_gelsy(&design, y, Some(1e-12)).ok()?.x;
    if !fvu(&design.matvec(&beta), y).is_some_and(|e| e <= 1e-20) {
        return None;
    }
    let floor = 1e-13 * max_abs(&beta);
    let keep: Vec<_> = (0..beta.len()).filter(|&j| beta[j].abs() > floor).collect();
    if keep.is_empty() {
        return None;
    }
    if keep.len() != beta.len() {
        beta = lstsq_gelsy(&design.select_cols(&keep), y, Some(1e-12)).ok()?.x;
    }
    for snap in [true, false] {
        let law = Expr::sum(keep.iter().zip(&beta).map(|(&j, &b)| {
            let f = &factors[support[j]];
            let c = b / f.scale;
            let coef = if snap
                && let Some(q) = limit_denominator(c, 1 << 16)
                && (q.to_f64() - c).abs() <= 2e-13 * c.abs()
            {
                Expr::num(Num::Rat(q))
            } else {
                Expr::float(c)
            };
            coef * &f.expr
        }));
        if let Some(pred) = predict(&law, cols)
            && fvu(&pred, y).is_some_and(|e| e <= 1e-22)
            && allclose(&pred, y, 1e-10, 1e-12 * std(y).min(1.))
        {
            return Some(law);
        }
    }
    None
}

fn orthogonalize(q: &mut [f64], basis: &[Vec<f64>], residual: &mut [f64]) -> Option<f64> {
    for _ in 0..2 {
        for u in basis {
            axpy(-dot(q, u), u, q);
        }
    }
    let length = norm(q);
    if length < 1e-6 {
        return None;
    }
    for t in &mut *q {
        *t /= length;
    }
    let weight = dot(residual, q);
    axpy(-weight, q, residual);
    Some(weight)
}

pub(super) fn multilinear(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(3..=10).contains(&d) || !(64..=128).contains(&n) || n != y.len() || max_abs(x.as_slice()) > 1e6 {
        return None;
    }
    let initial = dot(y, y);
    if !initial.is_normal() {
        return None;
    }
    let mut residual = y.to_vec();
    let mut bank = Mat::filled(1 << d, n, 1.);
    for mask in 1_usize..1 << d {
        let axis = mask.trailing_zeros() as usize;
        let prev = mask & (mask - 1);
        let (prefix, tail) = bank.as_mut_slice().split_at_mut(mask * n);
        for ((z, w), v) in tail.iter_mut().zip(&prefix[prev * n..][..n]).zip(x.col_iter(axis)) {
            *z = w * v;
        }
    }
    let norms: Vec<_> = bank.row_iter().map(|z| dot(z, z)).collect();
    let mut active = Vec::new();
    let mut q = vec![0.; n];
    for _ in 0..(n / 6).min(16) {
        let mut high = dot(&residual, &residual) * 0.06;
        let mut choice = None;
        for (i, column) in bank.row_iter().enumerate() {
            let size = dot(column, column);
            if size > 1e-12 * norms[i] {
                let gain = dot(column, &residual).powi(2) / size;
                if gain > high {
                    high = gain;
                    choice = Some((i, size));
                }
            }
        }
        let (mask, size) = choice?;
        active.push(mask);
        let scale = size.sqrt().recip();
        for (z, v) in q.iter_mut().zip(bank.row(mask)) {
            *z = scale * v;
        }
        axpy(-dot(&q, &residual), &q, &mut residual);
        if dot(&residual, &residual) <= 1e-22 * initial {
            let cols = Columns::new(x);
            let factors: Vec<_> = active
                .iter()
                .map(|&m| {
                    let e = Expr::product((0..d).filter(|j| m & (1 << j) != 0).map(Expr::sym));
                    let v = predict(&e, &cols)?;
                    Factor::new(e, v, 1.)
                })
                .collect::<Option<_>>()?;
            return finish(&cols, y, &factors, &(0..active.len()).collect::<Vec<_>>());
        }
        for column in bank.as_mut_slice().chunks_exact_mut(n) {
            axpy(-dot(column, &q), &q, column);
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    pursue(x, y, &mut vec![0.; x.cols()])
}

pub(super) fn influence(x: &Mat, y: &[f64]) -> Vec<usize> {
    let mut shares = vec![0.; x.cols()];
    pursue(x, y, &mut shares);
    let mut order: Vec<usize> = (0..x.cols()).filter(|&j| shares[j] > 0.).collect();
    order.sort_by(|&a, &b| shares[b].total_cmp(&shares[a]));
    order
}

fn pursue(x: &Mat, y: &[f64], shares: &mut [f64]) -> Option<Expr> {
    if !(2..=128).contains(&x.cols()) || y.len() != x.rows() || y.len() < 48 || !all_finite(y) || !x.is_finite() {
        return None;
    }
    let m = mean(y);
    let mut residual: Vec<_> = y.iter().map(|v| v - m).collect();
    let start = norm(&residual);
    if !(1e-60..1e60).contains(&start) {
        return None;
    }
    let cols = Columns::new(x);
    let mut table = Table::new(&cols, &residual, true)?;
    let mut support = vec![0];
    let mut basis = vec![table.factors[0].values.clone()];
    let mut active = vec![false; x.cols()];
    let steps = 64.min(y.len() / 4);
    for step in 0..steps {
        if step != 0
            && step % 6 == 0
            && let Some(law) = table.complete(&cols, y, &active, &support)
        {
            return Some(law);
        }
        let Some((i, j, anchor)) = table.pivot(&residual) else {
            return table.complete(&cols, y, &active, &support);
        };
        let axes = [i, j, anchor.unwrap_or(0)].map(|id| (id > 0 && id < table.atoms.cols()).then(|| table.axes[id]));
        for axis in axes.into_iter().flatten() {
            active[axis] = true;
        }
        let product = if j == 0 {
            None
        } else {
            let pair = table.factors[i].times(&table.factors[j])?;
            Some(if let Some(k) = anchor { pair.times(&table.factors[k])? } else { pair })
        };
        let mut q = product.as_ref().unwrap_or(&table.factors[i]).values.clone();
        let weight = orthogonalize(&mut q, &basis, &mut residual)?;
        for axis in axes.into_iter().flatten() {
            shares[axis] += weight * weight;
        }
        support.push(if product.is_some() { table.factors.len() } else { i });
        if norm(&residual) <= 1e-12 * start {
            table.factors.extend(product);
            return finish(&cols, y, &table.factors, &support);
        }
        table.reduce(&q, weight);
        basis.push(q);
        if let Some(product) = product {
            table.extend(product, &basis, &residual);
        }
    }
    table.complete(&cols, y, &active, &support)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_sparse_multiaffine_signature_extends_across_orthants() {
        let mut rng = eqfind_npyrand::Generator::new(539);
        let law = |x: &Mat| {
            x.row_iter()
                .map(|r| r[0] * r[2] * r[4] * r[6] * r[8] + 0.72 * r[1] * r[2] * r[3] * r[5] * r[8] - 1.53 * r[3] * r[5] * r[6] * r[7])
                .collect::<Vec<_>>()
        };
        let x = Mat::from_vec(128, 9, rng.uniform_vec(-1., 1., 128 * 9));
        let y = law(&x);
        let expr = multilinear(&x, &y).unwrap();
        let test = Mat::from_vec(231, 9, rng.uniform_vec(-2., 2., 231 * 9));
        assert!(fvu(&Columns::new(&test).eval(&expr), &law(&test)).is_some_and(|s| s < 1e-22));
    }

    fn transfer(d: usize, terms: Vec<Expr>, train: (f64, f64), test: (f64, f64)) {
        let mut rng = Generator::new(3407);
        let beta = rng.uniform_vec(-3.7, 2.8, terms.len());
        let truth = Expr::sum(terms.into_iter().zip(beta).map(|(f, c)| Expr::float(c) * f));
        let x = Mat::from_vec(409, d, rng.uniform_vec(train.0, train.1, 409 * d));
        let y = Columns::new(&x).eval(&truth);
        let check = Mat::from_vec(157, d, rng.uniform_vec(test.0, test.1, 157 * d));
        let target = Columns::new(&check).eval(&truth);
        for order in [(0..d).collect(), rng.choice(d, d, false)] {
            let law = propose(&x.select_cols(&order), &y).unwrap_or_else(|| panic!("missed {truth}"));
            let pred = Columns::new(&check.select_cols(&order)).eval(&law);
            assert!(allclose(&pred, &target, 1e-10, 1e-12) && fvu(&pred, &target).is_some_and(|e| e < 1e-22), "{law}");
        }
    }

    #[test]
    fn sparse_mixed_products_with_irrelevant_axes() {
        let x = Expr::inputs(37);
        let terms = vec![
            Expr::one(),
            x[5].sin(),
            x[18].cos(),
            x[23].powi(-1),
            x[20].powi(2),
            &x[28] * x[8].sin(),
            &x[23] / &x[5],
            x[8].cos() / &x[13],
            x[18].sin() * x[13].cos(),
            x[28].cos() * &x[20],
            &x[5] * &x[23],
            x[28].sin() * x[18].sin(),
            x[8].powi(-1) / &x[28],
        ];
        transfer(x.len(), terms, (0.25, 7.5), (0.12, 12.));
    }

    #[test]
    fn signed_product_without_pair_signal() {
        let x = Expr::inputs(21);
        let wave = x[13].cos() * x[1].sin() * x[19].sin();
        let span = std::f64::consts::TAU;
        transfer(x.len(), vec![Expr::one(), wave], (-span, span), (-14., 11.));
    }

    #[test]
    fn multiplication_frontier_beyond_cubics() {
        let x = Expr::inputs(29);
        let term = &x[3] * &x[19] * &x[12] * &x[26];
        transfer(x.len(), vec![term, x[2].sin(), &x[8] / &x[3]], (0.5, 6.), (0.21, 9.));
    }
}
