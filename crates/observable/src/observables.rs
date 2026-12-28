use std::collections::HashMap;
use std::f64::consts::SQRT_2;
use std::ops::Deref;
use std::sync::{Arc, LazyLock, Mutex};

use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{argmin, dot, eig, eigh, lstsq, lstsq_mat, mean, svd, svdvals};
use eqfind_npyrand::Generator;

use crate::completion::complete;
use crate::support::{Tensor3, col_max_abs, col_means, col_range, comb, greater, greater_seq, max_nan, sub_mat, svd_frame, triu_indices};

#[derive(Debug)]
pub struct Words {
    terms: Vec<Vec<usize>>,
    parent: Vec<u32>,
}

impl Deref for Words {
    type Target = [Vec<usize>];

    fn deref(&self) -> &[Vec<usize>] {
        &self.terms
    }
}

type WordCache = Mutex<HashMap<(usize, usize), Arc<Words>>>;

static WORDS: LazyLock<WordCache> = LazyLock::new(Default::default);

pub fn words(k: usize, order: usize) -> Arc<Words> {
    if let Some(found) = WORDS.lock().expect("word cache").get(&(k, order)) {
        return found.clone();
    }
    let mut terms: Vec<Vec<usize>> = Vec::new();
    let mut parent: Vec<u32> = Vec::new();
    let mut previous: HashMap<Vec<usize>, u32> = HashMap::new();
    for j in 0..=order {
        let mut current = HashMap::new();
        for w in combinations_with_replacement(k, j) {
            let at = terms.len() as u32;
            parent.push(if j == 0 { 0 } else { previous[&w[..j - 1]] });
            current.insert(w.clone(), at);
            terms.push(w);
        }
        previous = current;
    }
    let built = Arc::new(Words { terms, parent });
    WORDS.lock().expect("word cache").entry((k, order)).or_insert(built).clone()
}

impl Words {
    fn last_inputs(&self) -> Vec<usize> {
        self.terms.iter().map(|w| w.last().copied().unwrap_or(0)).collect()
    }

    pub(crate) fn for_each_row(&self, u: &Mat, mut visit: impl FnMut(usize, &[f64])) {
        let last = self.last_inputs();
        let mut row = vec![1.; self.terms.len()];
        for (r, x) in u.row_iter().enumerate() {
            for i in 1..row.len() {
                row[i] = row[self.parent[i] as usize] * x[last[i]];
            }
            visit(r, &row);
        }
    }
}

pub fn monomials(u: &Mat, degree: usize) -> Mat {
    let plan = words(u.cols(), degree);
    let width = plan.len();
    let mut h = Mat::zeros(u.rows(), width);
    if width == 0 {
        return h;
    }
    let last = plan.last_inputs();
    for (row, x) in h.as_mut_slice().chunks_exact_mut(width).zip(u.row_iter()) {
        row[0] = 1.;
        for i in 1..width {
            row[i] = row[plan.parent[i] as usize] * x[last[i]];
        }
    }
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Polynomial,
    Circle,
    Laurent,
}

#[derive(Clone, Debug)]
pub(crate) struct ObservableAlgebra {
    pub degree: usize,
    pub basis: Mat,
    pub generators: Mat,
}

impl ObservableAlgebra {
    pub(crate) fn dimension(&self) -> usize {
        self.generators.cols()
    }

    pub(crate) fn values(&self) -> Mat {
        self.basis.matmul(&self.generators)
    }
}

fn with_unit(a: &Mat) -> Mat {
    Mat::from_fn(a.rows(), a.cols() + 1, |i, j| if j == 0 { 1. } else { a[(i, j - 1)] })
}

fn fit_moments(a: &Mat, b: &Mat, fit: &[usize]) -> Mat {
    let scale = fit.len() as f64;
    a.select_rows(fit).t_matmul(&b.select_rows(fit)).map(|v| v / scale)
}

fn defect(actual: &Mat, reconstruction: &Mat, rows: &[usize]) -> f64 {
    let (mut error, mut size) = (0., 0.);
    for &i in rows {
        let (a, b) = (actual.row(i), reconstruction.row(i));
        size += dot(a, a);
        error += a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>();
    }
    error.sqrt() / size.sqrt().max(1e-30)
}

fn frame(y: &Mat, fit: &[usize], tolerance: f64) -> Option<(Mat, Mat)> {
    let n = fit.len();
    let m = y.cols();
    let y_fit = y.select_rows(fit);
    let center = col_means(&y_fit);
    let c = Mat::from_fn(y.rows(), m, |i, j| y[(i, j)] - center[j]);
    let c_fit = c.select_rows(fit);
    let mut scale = c_fit.col_norms();
    scale.iter_mut().filter(|s| **s == 0.).for_each(|s| *s = 1.);
    let scaled = Mat::from_fn(n, m, |i, j| c_fit[(i, j)] / scale[j]);
    let decomposition = svd(&scaled).ok()?;
    let s = &decomposition.s;
    if s.is_empty() || s[0] == 0. {
        return None;
    }
    let r = s.iter().filter(|v| **v > tolerance * s[0]).count();
    if !(2..=15).contains(&r) || (r < s.len() && s[r] * 8. > s[r - 1]) {
        return None;
    }
    let root = (n as f64).sqrt();
    let vt = &decomposition.vt;
    let projection = Mat::from_fn(m, r, |j, l| vt[(l, j)] / scale[j] * (root / s[l]));
    let f = with_unit(&c.matmul(&projection));
    let context = f.select_rows(fit).t_matmul(&y_fit).map(|v| v / n as f64);
    Some((f, context))
}

struct Table {
    products: Mat,
    multiplication: Tensor3,
    relations: Tensor3,
}

fn table(f: &Mat, fit: &[usize], audit: &[usize], tol: f64) -> Option<Table> {
    let (n, m) = (fit.len(), f.cols());
    let (a, b) = triu_indices(m);
    let pairs = a.len();
    let scales: Vec<f64> = a.iter().zip(&b).map(|(i, j)| if i == j { 1. } else { SQRT_2 }).collect();
    let s_all = Mat::from_fn(f.rows(), pairs, |i, c| f[(i, a[c])] * f[(i, b[c])] * scales[c]);
    let s_fit = s_all.select_rows(fit);
    let first = svd_frame(&s_fit)?;
    let s = &first.s;
    let p = s.iter().filter(|v| **v > s[0] * tol).count();
    if p <= m || p >= s.len() || p + 4 > n || s[p] * 8. > s[p - 1] {
        return None;
    }
    let r_all = sub_mat(&s_all, &f.matmul(&fit_moments(f, &s_all, fit)));
    let second = svd_frame(&r_all.select_rows(fit))?;
    let t = &second.s;
    if t[p - m - 1] < tol * s[0] {
        return None;
    }
    let root = (n as f64).sqrt();
    let h = &second.vt;
    let lift = Mat::from_fn(pairs, p - m, |c, l| h[(l, c)]);
    let mut high = r_all.matmul(&lift);
    for row in high.as_mut_slice().chunks_exact_mut(p - m) {
        row.iter_mut().zip(t).for_each(|(v, tl)| *v *= root / tl);
    }
    let g = Mat::hstack(&[f, &high]);
    let mut constants = s_fit.t_matmul(&g.select_rows(fit));
    for (row, scale) in constants.as_mut_slice().chunks_exact_mut(p).zip(&scales) {
        row.iter_mut().for_each(|v| *v = *v / n as f64 / scale);
    }
    let mut multiplication = Tensor3::zeros(m, m, p);
    for c in 0..pairs {
        multiplication.fibre_mut(a[c], b[c]).copy_from_slice(constants.row(c));
        multiplication.fibre_mut(b[c], a[c]).copy_from_slice(constants.row(c));
    }
    let mut relations = Tensor3::zeros(pairs - p, m, m);
    let v = &first.vt;
    for l in 0..pairs - p {
        for c in 0..pairs {
            let value = v[(p + l, c)] / scales[c];
            *relations.at_mut(l, a[c], b[c]) = value;
            *relations.at_mut(l, b[c], a[c]) = value;
        }
    }
    let mut actual = g.matmul(&constants.t());
    for row in actual.as_mut_slice().chunks_exact_mut(pairs) {
        row.iter_mut().zip(&scales).for_each(|(v, scale)| *v *= scale);
    }
    let error = defect(&s_all, &actual, audit);
    if !error.is_finite() || error > 30. * tol {
        return None;
    }
    Some(Table { products: g, multiplication, relations })
}

fn lie(multiplication: &Tensor3, relations: &Tensor3, tol: f64) -> Option<(Tensor3, Tensor3)> {
    let [m, _, p] = multiplication.dims();
    let count = relations.len();
    let width = m * (m - 1);
    let mut a = Mat::zeros(count * p, width);
    for l in 0..count {
        for i in 0..m {
            for c in 0..m - 1 {
                let relation = relations.fibre(l, c + 1);
                let column = i * (m - 1) + c;
                for (j, &weight) in relation.iter().enumerate() {
                    if weight == 0. {
                        continue;
                    }
                    for (q, value) in multiplication.fibre(i, j).iter().enumerate() {
                        a[(l * p + q, column)] += weight * value;
                    }
                }
            }
        }
    }
    let decomposition = svd_frame(&a)?;
    let s = &decomposition.s;
    let v = &decomposition.vt;
    let rank = s.iter().filter(|x| **x > tol * s[0]).count();
    if rank == 0 || rank == v.rows() || (rank < s.len() && s[rank] * 8. > s[rank - 1]) {
        return None;
    }
    let fields = v.rows() - rank;
    let mut d = Tensor3::zeros(fields, m, m);
    for k in 0..fields {
        for i in 0..m {
            d.fibre_mut(k, i)[1..].copy_from_slice(&v.row(rank + k)[i * (m - 1)..(i + 1) * (m - 1)]);
        }
    }
    let gram = Mat::from_fn(fields, fields, |x, y| (0..m).map(|i| (0..m).map(|j| d.at(x, i, j) * d.at(y, j, i)).sum::<f64>()).sum());
    let (values, q) = eigh(&gram).ok()?;
    let largest = values.iter().fold(0f64, |acc, e| if e.abs() > acc { e.abs() } else { acc });
    let small: Vec<usize> = (0..fields).filter(|&k| values[k].abs() < tol * largest).collect();
    let mut translations = Tensor3::zeros(small.len(), m, m);
    for (out, &column) in small.iter().enumerate() {
        for k in 0..fields {
            let weight = q[(k, column)];
            for i in 0..m {
                translations.fibre_mut(out, i).iter_mut().zip(d.fibre(k, i)).for_each(|(o, x)| *o += weight * x);
            }
        }
    }
    Some((d, translations))
}

type Flag = (Family, usize, Vec<Mat>, Mat);

fn unit_column(m: usize) -> Mat {
    Mat::from_fn(m, 1, |i, _| if i == 0 { 1. } else { 0. })
}

fn free_flag(derivations: &Tensor3, translations: &Tensor3, m: usize, p: usize, tol: f64) -> Option<Flag> {
    let k = translations.len();
    if k == 0 || derivations.len() != k * (k + 1) {
        return None;
    }
    let degree = (2..m).find(|&r| comb(k + r, k) == m && comb(k + 2 * r, k) == p)?;
    let mut layers = vec![unit_column(m)];
    for j in 1..degree {
        let old = layers.last().expect("the unit layer");
        let mut lower = Mat::zeros(k * m, m);
        for field in 0..k {
            let t = translations.slab(field);
            let reduced = sub_mat(&t, &old.matmul(&old.t_matmul(&t)));
            lower.as_mut_slice()[field * m * m..(field + 1) * m * m].copy_from_slice(reduced.as_slice());
        }
        let decomposition = svd_frame(&lower)?;
        let s = &decomposition.s;
        let size = comb(k + j, k);
        if s[m - size - 1] < tol || s[m - size] > tol || s[m - size] * 8. > s[m - size - 1] {
            return None;
        }
        let v = &decomposition.vt;
        let extras = Mat::from_fn(m - 1, size, |i, c| v[(m - size + c, i + 1)]);
        let u = svd(&extras).ok()?.u;
        let mut layer = Mat::zeros(m, size);
        layer[(0, 0)] = 1.;
        for i in 1..m {
            for c in 1..size {
                layer[(i, c)] = u[(i - 1, c - 1)];
            }
        }
        layers.push(layer);
    }
    layers.push(Mat::identity(m));
    let generators = col_range(&layers[1], 1, layers[1].cols());
    Some((Family::Polynomial, degree, layers, generators))
}

fn cyclic_flag(f: &Mat, derivations: &Tensor3, fit: &[usize], tol: f64) -> Option<Flag> {
    let m = f.cols();
    if derivations.len() != 1 || m.is_multiple_of(2) {
        return None;
    }
    let r = (m - 1) / 2;
    let (values, vectors) = eig(&derivations.slab(0)).ok()?;
    let real: Vec<f64> = values.iter().map(|e| e.re).collect();
    let imaginary: Vec<f64> = values.iter().map(|e| e.im).collect();
    let peak = |x: &[f64]| max_nan(x.iter().map(|e| e.abs()));
    let (family, spectrum) = if peak(&real) < tol {
        (Family::Circle, imaginary)
    } else if peak(&imaginary) < tol {
        (Family::Laurent, real)
    } else {
        return None;
    };
    let step = peak(&spectrum) / r as f64;
    if step < tol {
        return None;
    }
    let mut sorted = spectrum.clone();
    sorted.sort_by(f64::total_cmp);
    let rungs = sorted.iter().enumerate().map(|(i, e)| (e / step - (i as f64 - r as f64)).abs());
    if greater_seq(rungs) > 50. * tol {
        return None;
    }
    let nearest = |target: f64| argmin(&spectrum.iter().map(|e| (e - target).abs()).collect::<Vec<_>>());
    let plus = nearest(step);
    let rows = f.rows();
    let (z, check): (Mat, Vec<f64>) = if family == Family::Circle {
        let mut z = Mat::from_fn(m, 2, |i, c| if c == 0 { vectors[(i, plus)].re } else { vectors[(i, plus)].im });
        let u = f.matmul(&z);
        let radius: Vec<f64> = fit.iter().map(|&i| u[(i, 0)] * u[(i, 0)] + u[(i, 1)] * u[(i, 1)]).collect();
        let norm = mean(&radius).sqrt();
        z.as_mut_slice().iter_mut().for_each(|v| *v /= norm);
        let w = f.matmul(&z);
        let check = (0..rows).map(|i| w[(i, 0)] * w[(i, 0)] + w[(i, 1)] * w[(i, 1)]).collect();
        (z, check)
    } else {
        let minus = nearest(-step);
        let mut z = Mat::from_fn(m, 2, |i, c| vectors[(i, if c == 0 { plus } else { minus })].re);
        let u = f.matmul(&z);
        let level = mean(&fit.iter().map(|&i| u[(i, 0)] * u[(i, 1)]).collect::<Vec<_>>());
        if level.abs() < tol {
            return None;
        }
        for i in 0..m {
            z[(i, 1)] /= level;
        }
        let w = f.matmul(&z);
        let check = (0..rows).map(|i| w[(i, 0)] * w[(i, 1)]).collect();
        (z, check)
    };
    if max_nan(check.iter().map(|c| (c - 1.).abs())) > 100. * tol {
        return None;
    }
    let mut layers = vec![unit_column(m)];
    for j in 1..=r {
        let take: Vec<usize> = (0..m).filter(|&c| spectrum[c].abs() < (j as f64 + 0.5) * step).collect();
        let sub = Mat::from_fn(m, 2 * take.len(), |i, c| if c < take.len() { vectors[(i, take[c])].re } else { vectors[(i, take[c - take.len()])].im });
        let u = svd(&sub).ok()?.u;
        layers.push(col_range(&u, 0, (2 * j + 1).min(u.cols())));
    }
    Some((family, r, layers, z))
}

fn complex_power(re: f64, im: f64, n: usize) -> (f64, f64) {
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    match n {
        1 => (re, im),
        2 => mul((re, im), (re, im)),
        3 => mul((re, im), mul((re, im), (re, im))),
        _ => {
            let (mut acc, mut p, mut mask) = ((1., 0.), (re, im), 1usize);
            loop {
                if n & mask != 0 {
                    acc = mul(acc, p);
                }
                mask <<= 1;
                if n < mask {
                    break acc;
                }
                p = mul(p, p);
            }
        }
    }
}

fn powers(u: &Mat, degree: usize, family: Family) -> Mat {
    match family {
        Family::Polynomial => monomials(u, degree),
        Family::Circle => Mat::from_fn(u.rows(), 2 * degree + 1, |i, c| {
            if c == 0 {
                1.
            } else if c <= degree {
                complex_power(u[(i, 0)], u[(i, 1)], c).0
            } else {
                complex_power(u[(i, 0)], u[(i, 1)], c - degree).1
            }
        }),
        Family::Laurent => Mat::from_fn(u.rows(), 2 * degree + 1, |i, c| {
            if c == 0 {
                1.
            } else {
                let (power, side) = ((c - 1) / 2 + 1, (c - 1) % 2);
                match power {
                    1 => u[(i, side)],
                    2 => u[(i, side)] * u[(i, side)],
                    _ => u[(i, side)].powf(power as f64),
                }
            }
        }),
    }
}

fn growth(m: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut full, mut projected) = (Vec::new(), Vec::new());
    for k in 1..m {
        for r in 2..m {
            let actual = comb(k + r, k);
            let p = comb(k + 2 * r, k);
            if actual == m {
                if !full.contains(&p) {
                    full.push(p);
                }
            } else if m < actual && p <= 16.min(m * (m + 1) / 2) && !projected.contains(&p) {
                projected.push(p);
            }
        }
    }
    (full, projected)
}

fn saturate(f: &Mat, fit: &[usize], audit: &[usize], tolerance: f64, allowed: &[usize]) -> Option<Mat> {
    let (a, b) = triu_indices(f.cols());
    let pairs = a.len();
    let s_all = Mat::from_fn(f.rows(), pairs, |i, c| f[(i, a[c])] * f[(i, b[c])]);
    let s_fit = s_all.select_rows(fit);
    let s = svdvals(&s_fit).ok()?;
    let rank = s.iter().filter(|v| **v > s[0] * tolerance).count();
    if !allowed.contains(&rank) || (rank < s.len() && s[rank] * 8. > s[rank - 1]) {
        return None;
    }
    let center = col_means(&s_fit);
    let centered = Mat::from_fn(fit.len(), pairs, |i, c| s_fit[(i, c)] - center[c]);
    let decomposition = svd_frame(&centered)?;
    let s = &decomposition.s;
    if s[rank - 2] <= s[0] * tolerance {
        return None;
    }
    let root = (fit.len() as f64).sqrt();
    let v = &decomposition.vt;
    let mut change = Mat::zeros(pairs, rank);
    change[(0, 0)] = 1.;
    for c in 0..pairs {
        for l in 0..rank - 1 {
            change[(c, l + 1)] = v[(l, c)] * (root / s[l]);
        }
    }
    for l in 1..rank {
        let shift: f64 = (0..pairs).map(|c| center[c] * change[(c, l)]).sum();
        change[(0, l)] -= shift;
    }
    let w = s_all.matmul(&change);
    let reconstruction = w.matmul(&fit_moments(&w, &s_all, fit));
    if defect(&s_all, &reconstruction, audit) > 30. * tolerance {
        return None;
    }
    Some(w)
}

pub(crate) fn recover(y: &Mat, tolerance: f64) -> Option<ObservableAlgebra> {
    const MAX_RANK: usize = 16;
    if y.as_slice().iter().any(|v| v.is_infinite()) || !(0. < tolerance && tolerance < 0.01) {
        return None;
    }
    let (n, m) = y.shape();
    if n < 20 || m < 2 {
        return None;
    }
    let mut order = Generator::new(952311).permutation(n);
    let missing: Vec<bool> = y.as_slice().iter().map(|v| v.is_nan()).collect();
    let any_missing = missing.iter().any(|v| *v);
    if any_missing {
        order.sort_by_key(|&i| missing[i * m..(i + 1) * m].iter().filter(|v| **v).count());
    }
    let fit = order[..4 * n / 5].to_vec();
    let audit = order[4 * n / 5..].to_vec();
    let mut y = y.clone();
    if any_missing {
        let filled = complete(&y.select_rows(&fit), tolerance, MAX_RANK)?;
        for (row, &i) in fit.iter().enumerate() {
            y.row_mut(i).copy_from_slice(filled.row(row));
        }
        y.as_mut_slice().iter_mut().filter(|v| v.is_nan()).for_each(|v| *v = 0.);
    }
    let mut units = col_max_abs(&y.select_rows(&fit));
    units.iter_mut().filter(|u| **u == 0.).for_each(|u| *u = 1.);
    let mut scaled = Mat::from_fn(n, m, |i, j| y[(i, j)] / units[j]);
    let (mut f, channels) = frame(&scaled, &fit, tolerance)?;
    let mut dim = f.cols();
    if dim > MAX_RANK || !f.is_finite() {
        return None;
    }
    if any_missing {
        for &i in &audit {
            let seen: Vec<usize> = (0..m).filter(|&j| !missing[i * m + j]).collect();
            let design = Mat::from_fn(seen.len(), dim - 1, |r, c| channels[(c + 1, seen[r])]);
            let target: Vec<f64> = seen.iter().map(|&j| y[(i, j)] / units[j] - channels[(0, j)]).collect();
            let solution = lstsq(&design, &target, Some(1e-10)).ok()?;
            if solution.rank != dim - 1 {
                return None;
            }
            f.row_mut(i)[1..].copy_from_slice(&solution.x);
            for j in (0..m).filter(|&j| missing[i * m + j]) {
                let reading: f64 = (0..dim).map(|c| f[(i, c)] * channels[(c, j)]).sum();
                y[(i, j)] = reading * units[j];
                scaled[(i, j)] = y[(i, j)] / units[j];
            }
        }
    }
    if defect(&scaled, &f.matmul(&channels), &audit) > 15. * tolerance {
        return None;
    }
    let source = f.clone();
    let mut saturated = false;
    let (mut full, projected) = growth(dim);
    let mut product = table(&f, &fit, &audit, tolerance);
    if !product.as_ref().is_some_and(|t| full.contains(&t.products.cols())) {
        if projected.is_empty() {
            return None;
        }
        f = saturate(&f, &fit, &audit, tolerance, &projected)?;
        saturated = true;
        dim = f.cols();
        if dim > MAX_RANK {
            return None;
        }
        full = growth(dim).0;
        product = table(&f, &fit, &audit, tolerance);
    }
    let Table { products, multiplication, relations } = product?;
    let p = products.cols();
    if !full.contains(&p) {
        return None;
    }
    let tol = (20. * tolerance).min(0.005);
    let (derivations, translations) = lie(&multiplication, &relations, tol)?;
    let (family, degree, layers, generators) = free_flag(&derivations, &translations, dim, p, 5. * tol).or_else(|| cyclic_flag(&f, &derivations, &fit, tol))?;
    if saturated {
        if degree < 4 || degree % 2 == 1 || generators.cols() + 1 >= source.cols() {
            return None;
        }
        let half = f.matmul(&layers[degree / 2]);
        let reconstruction = half.matmul(&fit_moments(&half, &source, &fit));
        let worst = greater(defect(&source, &reconstruction, &fit), defect(&source, &reconstruction, &audit));
        if worst > 100. * tolerance {
            return None;
        }
    }
    let coordinates = f.matmul(&generators);
    let grades = (1..layers.len()).map(|j| (j, f.matmul(&layers[j])));
    for (j, target) in grades.chain([(2 * degree, products)]) {
        let h = powers(&coordinates, j, family);
        if h.cols() != target.cols() || !h.is_finite() {
            return None;
        }
        let solution = lstsq_mat(&h.select_rows(&fit), &target.select_rows(&fit), Some(1e-10)).ok()?;
        if solution.rank != h.cols() {
            return None;
        }
        let error = defect(&target, &h.matmul(&solution.x), &audit);
        if !error.is_finite() || error > (150. * tolerance).max(5e-8) {
            return None;
        }
    }
    Some(ObservableAlgebra { degree, basis: f, generators })
}
