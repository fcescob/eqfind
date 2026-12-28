use std::f64::consts::PI;

use eqfind_core::constants::{constant, powers};
use eqfind_core::iter::{combinations, combinations_with_replacement};
use eqfind_core::linalg::{QrFactor, allclose, argmax, axpy, dot, lstsq, lstsq_mat, max_abs, norm, ptp, qr, std, svd};
use eqfind_core::{Columns, Expr, Mat, Num, Rat};
use rayon::prelude::*;

use crate::bank::matches;

pub type Sink<'a> = dyn FnMut(Expr) -> bool + 'a;

fn rational(r: Rat) -> Expr {
    Expr::num(Num::Rat(r))
}

pub(crate) fn monomial(symbols: &[Expr], exponents: impl IntoIterator<Item = i64>) -> Expr {
    Expr::product(symbols.iter().zip(exponents).filter(|(_, e)| *e != 0).map(|(x, e)| x.powi(e)))
}

const SPARE_ROWS: usize = 8;

pub(crate) fn sample_rows(n: usize, count: usize) -> Vec<usize> {
    let gcd = |mut a: usize, mut b: usize| {
        while b > 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let golden = (n as f64 * 0.6180339887498949) as usize;
    let stride = (golden.max(1)..).find(|&s| gcd(s, n) == 1).unwrap_or(1);
    (0..count).map(|i| i * stride % n).collect()
}

fn distances(basis: &Mat, count: usize, rhs: impl Fn(usize, usize) -> f64) -> Option<Vec<f64>> {
    let (n, width) = basis.shape();
    let rows = width + SPARE_ROWS;
    if rows > n {
        return None;
    }
    let sample = sample_rows(n, rows);
    let mut targets = Mat::from_fn(rows, count, |i, j| rhs(sample[i], j));
    QrFactor::new(&basis.select_rows(&sample)).apply_qt_mat(&mut targets);
    Some(targets.slice_rows(width, rows).col_norms())
}

pub fn product_fit(x: &Mat, y: &[f64], factors: &[(&[f64], Expr)], sink: &mut Sink) -> bool {
    let (n, d) = x.shape();
    let width = 1 + d + factors.len();
    let entry = |i: usize, j: usize| match j {
        0 => 1.,
        j if j <= d => x[(i, j - 1)].abs().ln(),
        j => factors[j - d - 1].0[i],
    };
    let rows = width + SPARE_ROWS;
    if rows < n {
        let sample = sample_rows(n, rows);
        let mut target: Vec<f64> = sample.iter().map(|&i| y[i].abs().ln()).collect();
        QrFactor::new(&Mat::from_fn(rows, width, |i, j| entry(sample[i], j))).apply_qt(&mut target);
        if norm(&target[width..]) > 2e-8 * (rows as f64).sqrt() {
            return false;
        }
    }
    let design = Mat::from_fn(n, width, entry);
    let target: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
    let Ok(fit) = lstsq(&design, &target, Some(1e-12)) else { return false };
    let beta = fit.x;
    let fitted = design.matvec(&beta);
    if fitted.iter().zip(&target).any(|(a, b)| (a - b).abs() > 1e-8) {
        return false;
    }
    let Some(exponents) = powers(&beta[1..]) else { return false };
    if beta[0].abs() > 300. {
        return false;
    }
    let intercept = (0..n).map(|i| target[i] - exponents.iter().enumerate().map(|(j, p)| p.to_f64() * design[(i, j + 1)]).sum::<f64>()).sum::<f64>() / n as f64;
    let mut terms: Vec<Expr> = Expr::inputs(d);
    terms.extend(factors.iter().map(|f| f.1.clone()));
    for i in d..terms.len() {
        if !exponents[i].is_integer() && terms[i].eval_at(x.row(0)) < 0. {
            terms[i] = -&terms[i];
        }
    }
    let base = Expr::product(terms.iter().zip(&exponents).filter(|(_, p)| !p.is_zero()).map(|(t, p)| t.pow(&rational(*p))));
    let value = base.eval_at(x.row(0));
    if !value.is_finite() || value == 0. {
        return false;
    }
    sink(constant(intercept.exp().copysign(y[0] / value)) * base)
}

fn monomial_columns(d: usize, degrees: usize) -> Vec<Vec<usize>> {
    (0..degrees).flat_map(|k| combinations_with_replacement(d, k)).collect()
}

fn monomial_matrix(x: &Mat, cols: &[Vec<usize>]) -> Mat {
    Mat::from_fn(x.rows(), cols.len(), |i, j| cols[j].iter().map(|&c| x[(i, c)]).product())
}

fn relative_fit(design: &Mat, beta: &[f64], target: &[f64], tolerance: f64) -> bool {
    let fitted = design.matvec(beta);
    let residual: Vec<f64> = fitted.iter().zip(target).map(|(a, b)| a - b).collect();
    norm(&residual) < tolerance * norm(target)
}

fn matching_columns(basis: &Mat, beta: &Mat, rhs: &Mat) -> Vec<usize> {
    let fitted = basis.matmul(beta);
    (0..rhs.cols())
        .filter(|&j| {
            let residual: Vec<f64> = (0..rhs.rows()).map(|i| fitted[(i, j)] - rhs[(i, j)]).collect();
            norm(&residual) < 1e-10 * norm(&rhs.col(j))
        })
        .collect()
}

fn no_column_matches(basis: &Mat, count: usize, rhs: impl Fn(usize, usize) -> f64) -> bool {
    distances(basis, count, &rhs).is_some_and(|distances| {
        let length = |j: usize| (0..basis.rows()).map(|i| rhs(i, j)).map(|v| v * v).sum::<f64>().sqrt();
        distances.iter().enumerate().all(|(j, d)| *d > 1e-9 * length(j))
    })
}

struct Sample {
    rows: Vec<usize>,
    values: Mat,
    factor: QrFactor,
}

struct Open {
    distances: Vec<f64>,
    rational: Vec<(usize, f64)>,
}

impl Sample {
    fn new(a: &Mat, quadratic: usize) -> Option<Self> {
        let (n, all) = a.shape();
        let numerator = if n > all + quadratic { all } else { quadratic };
        let rows = n.min(numerator + quadratic + SPARE_ROWS);
        let width = if rows > all { all } else { quadratic };
        if rows <= width + SPARE_ROWS / 2 {
            return None;
        }
        let rows = sample_rows(n, rows);
        let values = Mat::from_fn(rows.len(), width, |i, j| a[(rows[i], j)]);
        let factor = QrFactor::new(&values);
        Some(Self { rows, values, factor })
    }

    fn screen(&self, a: &Mat, lengths: &[f64], quadratic: usize, target: &[f64]) -> Open {
        let (rows, width) = self.values.shape();
        let mut lifted = Mat::from_fn(rows, quadratic, |i, j| target[self.rows[i]] * self.values[(i, j)]);
        self.factor.apply_qt_mat(&mut lifted);
        let mut distances = vec![0.; width + 1];
        for i in (0..rows).rev() {
            let tail = distances[(i + 1).min(width)];
            distances[i.min(width)] = tail + lifted[(i, 0)] * lifted[(i, 0)];
        }
        distances.iter_mut().for_each(|d| *d = d.sqrt());
        let mut squares = vec![0.; quadratic];
        for (row, t) in a.row_iter().zip(target) {
            squares.iter_mut().zip(row).for_each(|(s, v)| *s += (t * v) * (t * v));
        }
        let r = self.factor.r();
        let rational = [quadratic, width]
            .into_iter()
            .filter(|numerator| numerator + quadratic <= rows)
            .map(|numerator| {
                let below = QrFactor::new(&lifted.slice_rows(numerator, rows)).r();
                let k = numerator + quadratic;
                let triangle = Mat::from_fn(k, k, |i, j| match (i < numerator, j < numerator) {
                    (true, true) if i <= j => r[(i, j)],
                    (true, false) => lifted[(i, j - numerator)],
                    (false, false) => below[(i - numerator, j - numerator)],
                    _ => 0.,
                });
                let scale: Vec<f64> = lengths[..numerator].iter().copied().chain(squares.iter().map(|s| s.sqrt())).collect();
                (numerator, 1. / inverse_norm(&triangle, &scale))
            })
            .collect();
        Open { distances, rational }
    }
}

impl Open {
    fn misses(&self, width: usize, size: f64) -> bool {
        self.distances.get(width).is_some_and(|d| *d > 1e-8 * size)
    }

    fn independent(&self, numerator: usize, denominator: usize) -> bool {
        self.rational.iter().any(|&(terms, least)| terms >= numerator && least > 1e-12 * ((numerator + denominator) as f64).sqrt())
    }
}

fn inverse_norm(r: &Mat, scale: &[f64]) -> f64 {
    let k = r.rows();
    let mut inverse = Mat::zeros(k, k);
    let mut sum = 0.;
    for (i, scale) in scale.iter().enumerate().rev() {
        let (above, below) = inverse.as_mut_slice().split_at_mut((i + 1) * k);
        let row = &mut above[i * k..];
        row[i] = 1.;
        for (j, solved) in (i + 1..k).zip(below.chunks_exact(k)) {
            axpy(-r[(i, j)], &solved[j..], &mut row[j..]);
        }
        let pivot = r[(i, i)];
        row[i..].iter_mut().for_each(|v| *v /= pivot);
        sum += scale * scale * dot(&row[i..], &row[i..]);
    }
    sum.sqrt()
}

pub(crate) fn polynomials(x: &Mat, y: &[f64], sink: &mut Sink) -> bool {
    let (n, d) = x.shape();
    let symbols = Expr::inputs(d);
    let cols = monomial_columns(d, 4);
    let a = monomial_matrix(x, &cols);
    let quadratic = cols.iter().filter(|c| c.len() <= 2).count();
    let term = |c: &[usize]| Expr::product(c.iter().map(|&j| symbols[j].clone()));
    let poly = |beta: &[f64]| {
        let floor = max_abs(beta) * 1e-8;
        Expr::sum(beta.iter().zip(&cols).filter(|(b, _)| b.abs() > floor).map(|(b, c)| constant(*b) * term(c)))
    };
    let sample = Sample::new(&a, quadratic);
    let lengths = a.col_norms();
    let squared: Vec<f64> = y.iter().map(|v| v * v).collect();
    for (target, root) in [(y, false), (&squared[..], true)] {
        if root && y.iter().any(|v| *v < 0.) {
            continue;
        }
        let open = sample.as_ref().map(|sample| sample.screen(&a, &lengths, quadratic, target));
        let size = norm(target);
        let raise = |e: Expr| if root { e.sqrt() } else { e };
        for width in [quadratic, cols.len()] {
            if n <= width || open.as_ref().is_some_and(|open| open.misses(width, size)) {
                continue;
            }
            let design = a.select_cols(&(0..width).collect::<Vec<_>>());
            let Ok(fit) = lstsq(&design, target, None) else { continue };
            if relative_fit(&design, &fit.x, target, 1e-9) && sink(raise(poly(&fit.x))) {
                return true;
            }
        }
        for (numerator, denominator) in [(quadratic, d + 1), (quadratic, quadratic), (cols.len(), quadratic)] {
            if n <= numerator + denominator || open.as_ref().is_some_and(|open| open.independent(numerator, denominator)) {
                continue;
            }
            let mut b = Mat::from_fn(n, numerator + denominator, |i, j| if j < numerator { a[(i, j)] } else { -target[i] * a[(i, j - numerator)] });
            let scale = b.col_norms();
            if scale.contains(&0.) {
                continue;
            }
            for i in 0..n {
                for (v, s) in b.row_mut(i).iter_mut().zip(&scale) {
                    *v /= s;
                }
            }
            let Ok(decomposition) = svd(&b) else { continue };
            let s = &decomposition.s;
            if s[s.len() - 1] < s[0] * 1e-13 {
                let normalized = |mut beta: Vec<f64>| {
                    let pivot = beta[argmax(&beta.iter().map(|v| v.abs()).collect::<Vec<_>>())];
                    beta.iter_mut().for_each(|v| *v /= pivot);
                    beta
                };
                let beta = normalized(decomposition.vt.row(s.len() - 1).iter().zip(&scale).map(|(v, s)| v / s).collect());
                let mut offers: Vec<Vec<f64>> = Vec::new();
                for floor in [1e-3, 1e-5] {
                    let kept: Vec<usize> = (0..beta.len()).filter(|&j| beta[j].abs() > floor).collect();
                    if kept.len() == beta.len() {
                        continue;
                    }
                    let Ok(reduced) = svd(&b.select_cols(&kept)) else { continue };
                    let last = reduced.s.len() - 1;
                    if !(reduced.s[last] < reduced.s[0] * 1e-13) {
                        continue;
                    }
                    let mut sparse = vec![0.; beta.len()];
                    for (&j, v) in kept.iter().zip(reduced.vt.row(last)) {
                        sparse[j] = v / scale[j];
                    }
                    let sparse = normalized(sparse);
                    if !offers.contains(&sparse) {
                        offers.push(sparse);
                    }
                }
                offers.push(beta);
                for beta in offers {
                    let den = poly(&beta[numerator..]);
                    if !den.is_zero() && sink(raise(poly(&beta[..numerator]) / den)) {
                        return true;
                    }
                }
            }
        }
        let start = d + 1;
        if quadratic - start < n && n <= cols.len() + quadratic && target.iter().all(|v| *v != 0.) {
            let basis = a.select_cols(&(start..quadratic).collect::<Vec<_>>());
            let entry = |i: usize, j: usize| a[(i, j)] / target[i];
            let rhs = Mat::from_fn(n, cols.len(), entry);
            if !no_column_matches(&basis, cols.len(), entry)
                && let Ok(fit) = lstsq_mat(&basis, &rhs, None)
            {
                for j in matching_columns(&basis, &fit.x, &rhs) {
                    let mut padded = vec![0.; start];
                    padded.extend(fit.x.col(j));
                    let den = poly(&padded);
                    if !den.is_zero() && sink(raise(term(&cols[j]) / den)) {
                        return true;
                    }
                }
            }
        }
        if quadratic < n && x.as_slice().iter().all(|v| *v > 0.) {
            let entry = |i: usize, j: usize| target[i] / a[(i, j + 1)];
            let rhs = Mat::from_fn(n, cols.len() - 1, entry);
            let basis = a.select_cols(&(0..quadratic).collect::<Vec<_>>());
            if !no_column_matches(&basis, cols.len() - 1, entry)
                && let Ok(fit) = lstsq_mat(&basis, &rhs, None)
            {
                for j in matching_columns(&basis, &fit.x, &rhs) {
                    if sink(raise(term(&cols[j + 1]) * poly(&fit.x.col(j)))) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn modulated_sum(x: &Mat, y: &[f64], sink: &mut Sink) -> bool {
    let (n, d) = x.shape();
    let symbols = Expr::inputs(d);
    let cols = monomial_columns(d, 3);
    let a = monomial_matrix(x, &cols);
    let width = a.cols();
    if n <= width + 1 {
        return false;
    }
    let roots = a.map(f64::sqrt);
    let (q, _) = qr(&a);
    let qt = q.t();
    let mut waves: Vec<(Vec<f64>, Expr)> = (0..d).map(|i| (x.col(i), symbols[i].clone())).collect();
    for pair in combinations(d, 2) {
        let (i, j) = (pair[0], pair[1]);
        waves.push(((0..n).map(|r| x[(r, i)] - x[(r, j)]).collect(), &symbols[i] - &symbols[j]));
    }
    let combos: Vec<(usize, bool, bool)> =
        (0..waves.len()).flat_map(|w| [false, true].into_iter().flat_map(move |c| [false, true].map(move |h| (w, c, h)))).collect();
    let squared: Vec<f64> = y.iter().map(|v| v * v).collect();
    for (target, root) in [(y, false), (&squared[..], true)] {
        if root && y.iter().any(|v| *v < 0.) {
            continue;
        }
        let along = qt.matvec(target);
        let back = q.matvec(&along);
        let r: Vec<f64> = target.iter().zip(&back).map(|(p, b)| p - b).collect();
        let leak = qt.matvec(&r);
        let size = norm(target);
        let bank_of = |&(w, cosine, half): &(usize, bool, bool)| {
            let source = if half { &roots } else { &a };
            let mut bank = source.clone();
            for (i, t) in waves[w].0.iter().enumerate() {
                let wave = if cosine { t.cos() } else { t.sin() };
                bank.row_mut(i).iter_mut().for_each(|v| *v *= wave);
            }
            bank
        };
        let picks: Vec<Option<usize>> = combos
            .par_iter()
            .map(|combo| {
                let bank = bank_of(combo);
                let inner = qt.matmul(&bank);
                let overlap = bank.tmatvec(&r);
                let remainder = |j: usize| {
                    let coefficients = inner.col(j);
                    let shadow = q.matvec(&coefficients);
                    bank.col_iter(j).zip(&shadow).map(|(v, s)| v - s).collect::<Vec<f64>>()
                };
                let scores: Vec<f64> = (0..width)
                    .map(|j| {
                        let total: f64 = bank.col_iter(j).map(|v| v * v).sum();
                        let inside: f64 = inner.col_iter(j).map(|v| v * v).sum();
                        let outside = total - inside;
                        let length = if outside > 1e-6 * total { outside.sqrt() } else { norm(&remainder(j)) };
                        (overlap[j] - inner.col_iter(j).zip(&leak).map(|(c, l)| c * l).sum::<f64>()).abs() / length
                    })
                    .collect();
                let j = argmax(&scores);
                let rem = remainder(j);
                let gain = dot(&r, &rem) / dot(&rem, &rem);
                let left: Vec<f64> = r.iter().zip(&rem).map(|(p, v)| p - gain * v).collect();
                (norm(&left) <= 1e-8 * size).then_some(j)
            })
            .collect();
        for (combo, pick) in combos.iter().zip(picks) {
            let Some(j) = pick else { continue };
            let (w, cosine, half) = *combo;
            let design = Mat::hstack(&[&a, &Mat::from_cols(&[bank_of(combo).col(j)])]);
            let Ok(fit) = lstsq(&design, target, None) else { continue };
            if relative_fit(&design, &fit.x, target, 1e-9) {
                let mut terms: Vec<Expr> = cols.iter().map(|c| Expr::product(c.iter().map(|&i| symbols[i].clone()))).collect();
                let envelope = if half { terms[j].sqrt() } else { terms[j].clone() };
                let term = &waves[w].1;
                terms.push(envelope * if cosine { term.cos() } else { term.sin() });
                let total = Expr::sum(fit.x.iter().zip(&terms).filter(|(b, _)| b.abs() > 1e-8).map(|(b, t)| constant(*b) * t));
                if sink(if root { total.sqrt() } else { total }) {
                    return true;
                }
            }
        }
    }
    false
}

fn propose(x: &Mat, y: &[f64], sink: &mut Sink) -> bool {
    let rows = x.rows().min(40);
    let (probe, head) = (x.slice_rows(0, rows), &y[..rows]);
    let positive = x.as_slice().iter().all(|v| *v > 0.) && y.iter().all(|v| *v != 0.);
    if positive {
        if product_fit(&probe, head, &[], sink) {
            return true;
        }
        if matches(&probe, head, false, sink) {
            return true;
        }
        if max_abs(y) < PI / 2. {
            let transformed: Vec<f64> = head.iter().map(|v| v.sin()).collect();
            let mut inverse = |e: Expr| sink(e.asin());
            if product_fit(&probe, &transformed, &[], &mut inverse) || matches(&probe, &transformed, false, &mut inverse) {
                return true;
            }
        }
    }
    if polynomials(x, y, sink) {
        return true;
    }
    positive && (matches(&probe, head, true, sink) || modulated_sum(x, y, sink))
}

pub(crate) fn fit(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 24 || !(ptp(y) != 0.) {
        return None;
    }
    let cols = Columns::new(x);
    let atol = 1e-11 * std(y);
    let mut found = None;
    propose(x, y, &mut |expr| {
        if expr.is_constant() || expr.has_special() {
            return false;
        }
        let hit = allclose(&cols.eval(&expr), y, 1e-8, atol);
        if hit {
            found = Some(expr);
        }
        hit
    });
    found
}
