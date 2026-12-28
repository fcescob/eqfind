use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use eqfind_core::iter::combinations;
use eqfind_core::linalg::{QrFactor, all_finite, dot, lstsq, mean, norm, ptp, solve_triangular, std as deviation, svd, svdvals};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;
use eqfind_optimize::{Bounds, LsqOptions, least_squares};

use crate::support::{column_means, column_ranges, max_nan};
use crate::vector::{Diagnostics, Error, VectorState, Word, integrate, polynomial, words};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Chart {
    Polynomial,
    Exp(f64),
    Log(f64),
}

impl Chart {
    fn name(self) -> &'static str {
        match self {
            Chart::Polynomial => "polynomial",
            Chart::Exp(_) => "exp",
            Chart::Log(_) => "log",
        }
    }
}

#[derive(Clone, Debug)]
struct Interpolant {
    words: Vec<Word>,
    center: Vec<f64>,
    radius: Vec<f64>,
    coefficients: Vec<f64>,
    chart: Chart,
    train: Vec<usize>,
    scale: (f64, f64),
}

#[derive(Debug)]
struct Solver {
    factor: QrFactor,
    r: Mat,
    complement: Option<Mat>,
}

impl Solver {
    fn new(factor: QrFactor) -> Solver {
        let (m, k) = (factor.rows(), factor.k());
        let complement = ((m - k) * 8 <= m).then(|| {
            let mut basis = Mat::zeros(m - k, m);
            for i in 0..m - k {
                basis[(i, k + i)] = 1.;
                factor.apply_q(basis.row_mut(i));
            }
            basis
        });
        Solver { r: factor.r(), factor, complement }
    }

    fn residual(&self, z: &[f64]) -> Vec<f64> {
        if let Some(basis) = &self.complement {
            return basis.matvec(z);
        }
        let mut rotated = z.to_vec();
        self.factor.apply_qt(&mut rotated);
        rotated.split_off(self.r.rows())
    }

    fn coefficients(&self, z: &[f64]) -> Result<Vec<f64>, Error> {
        let mut rotated = z.to_vec();
        self.factor.apply_qt(&mut rotated);
        let solved = solve_triangular(&self.r, &rotated[..self.r.rows()], false, false)?;
        let mut beta = vec![0.; solved.len()];
        for (value, &column) in solved.iter().zip(self.factor.perm()) {
            beta[column] = *value;
        }
        Ok(beta)
    }
}

impl Interpolant {
    fn undo(&self, p: &Expr) -> Expr {
        let (center, radius) = (Expr::float(self.scale.0), Expr::float(self.scale.1));
        match self.chart {
            Chart::Polynomial => center + radius * p,
            Chart::Exp(k) => center + radius * ((Expr::float(k) * p).exp() - 1) / Expr::float(k),
            Chart::Log(k) => center + radius * (1 + Expr::float(k) * p).log() / Expr::float(k),
        }
    }
}

pub(crate) fn mat(x: &Mat, words: &[Word]) -> Mat {
    let position: HashMap<&[usize], usize> = words.iter().enumerate().map(|(i, w)| (w.as_slice(), i)).collect();
    let prefix: Vec<Option<usize>> =
        words.iter().enumerate().map(|(i, w)| position.get(&w[..w.len().saturating_sub(1)]).copied().filter(|&at| at < i && !w.is_empty())).collect();
    let mut values = Mat::zeros(x.rows(), words.len());
    for i in 0..x.rows() {
        let (row, out) = (x.row(i), values.row_mut(i));
        for (k, word) in words.iter().enumerate() {
            out[k] = match prefix[k] {
                Some(at) => out[at] * row[word[word.len() - 1]],
                None => word.iter().fold(1., |product, &j| product * row[j]),
            };
        }
    }
    values
}

fn binomial(n: usize, k: usize) -> usize {
    (0..k).fold(1, |c, i| c * (n - i) / (i + 1))
}

type Charted = (Vec<f64>, Chart, (f64, f64));

type Cut = ([Vec<usize>; 2], [usize; 2]);

fn charts(y: &[f64], solver: &Solver, deep: bool) -> Result<Option<Charted>, Error> {
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    let (center, radius) = (0.5 * (hi + lo), ptp(y) / 2.);
    if radius == 0. {
        return Ok(None);
    }
    let t: Vec<f64> = y.iter().map(|v| (v - center) / radius).collect();
    let project = |z: &[f64]| solver.residual(z);
    let spread = |z: &[f64]| {
        let level = mean(z);
        norm(&z.iter().map(|v| v - level).collect::<Vec<f64>>())
    };
    let residual = norm(&project(&t));
    let size = spread(&t);
    if residual < 1e-9 * size {
        return Ok(Some((t, Chart::Polynomial, (center, radius))));
    }
    if !deep || residual > 0.45 * size {
        return Ok(None);
    }
    for (exp, cap) in [(true, 0.99999), (false, 9.)] {
        let lift = |a: f64| -> Vec<f64> { t.iter().map(|v| (if exp { (a * v).ln_1p() } else { (a * v).exp_m1() }) / a).collect() };
        for sign in [-1., 1.] {
            let bounds = if sign > 0. { Bounds::new(vec![0.0001], vec![cap]) } else { Bounds::new(vec![-cap], vec![-0.0001]) };
            let options = LsqOptions { bounds: Some(bounds), max_nfev: Some(26), gtol: Some(1e-14), ..LsqOptions::default() };
            let objective = |a: &[f64]| {
                let h = lift(a[0]);
                let size = spread(&h);
                project(&h).iter().map(|v| v / size).collect()
            };
            let result = least_squares(objective, &[sign * 0.5], &options).map_err(|_| Error::Invalid("the chart objective was rejected by least squares"))?;
            if norm(&result.fun) > 2e-8 {
                continue;
            }
            let k = result.x[0];
            return Ok(Some((lift(k), if exp { Chart::Exp(k) } else { Chart::Log(k) }, (center, radius))));
        }
    }
    Ok(None)
}

#[derive(Debug)]
struct Design {
    x: Mat,
    degree: usize,
    words: Vec<Word>,
    center: Vec<f64>,
    radius: Vec<f64>,
    monomials: Mat,
    train: Vec<usize>,
    check: Vec<usize>,
    solver: Solver,
}

enum Recent {
    Ready(Arc<Design>),
    Refused(Mat, usize),
}

thread_local! {
    static RECENT: RefCell<Option<Recent>> = const { RefCell::new(None) };
}

impl Design {
    fn new(x: &Mat, degree: usize) -> Result<Option<Design>, Error> {
        let (n, d) = x.shape();
        if !(1..=6).contains(&degree) || !(1..=10).contains(&d) {
            return Err(Error::Invalid("expected a scalar table and degree 1..6"));
        }
        let width = binomial(d + degree, degree);
        if n < width + 10 || !x.is_finite() {
            return Ok(None);
        }
        let train_count = (n - 8).min((width + 2).max(4 * n / 5));
        let order = Generator::new(5913).permutation(n);
        let (train, check) = order.split_at(train_count);
        let inputs = x.select_rows(train);
        let center = column_means(&inputs);
        let radius: Vec<f64> = column_ranges(&inputs).iter().map(|r| r / 2.).collect();
        if radius.contains(&0.) {
            return Ok(None);
        }
        let words: Vec<Word> = std::iter::once(Vec::new()).chain(words(d, degree)).collect();
        let monomials = mat(&Mat::from_fn(n, d, |i, j| (x[(i, j)] - center[j]) / radius[j]), &words);
        if !monomials.is_finite() {
            return Ok(None);
        }
        let solver = Solver::new(QrFactor::pivoted(&monomials.select_rows(train)));
        if solver.r[(width - 1, width - 1)].abs() < 1e-9 * solver.r[(0, 0)].abs() {
            return Ok(None);
        }
        Ok(Some(Design { x: x.clone(), degree, words, center, radius, monomials, train: train.to_vec(), check: check.to_vec(), solver }))
    }

    fn shared(x: &Mat, degree: usize) -> Result<Option<Arc<Design>>, Error> {
        let known = RECENT.with_borrow(|recent| match recent {
            Some(Recent::Ready(design)) if design.degree == degree && design.x == *x => Some(Some(design.clone())),
            Some(Recent::Refused(inputs, at)) if *at == degree && inputs == x => Some(None),
            _ => None,
        });
        if let Some(design) = known {
            return Ok(design);
        }
        let design = Design::new(x, degree)?.map(Arc::new);
        RECENT.set(Some(match &design {
            Some(design) => Recent::Ready(design.clone()),
            None => Recent::Refused(x.clone(), degree),
        }));
        Ok(design)
    }

    fn learning_degree(rows: usize, inputs: usize) -> Option<usize> {
        if !(4..=8).contains(&inputs) {
            return None;
        }
        (2..=4).filter(|&k| binomial(inputs + k, k) + 10 <= rows).max()
    }

    fn interpolate(&self, y: &[f64], deep: bool) -> Result<Option<Interpolant>, Error> {
        let n = self.x.rows();
        if y.len() != n {
            return Err(Error::Invalid("expected a scalar table and degree 1..6"));
        }
        if !all_finite(y) {
            return Ok(None);
        }
        let response: Vec<f64> = self.train.iter().map(|&i| y[i]).collect();
        if ptp(&response) == 0. {
            return Ok(None);
        }
        let Some((z, chart, scale)) = charts(&response, &self.solver, deep)? else { return Ok(None) };
        let curve = Interpolant {
            words: self.words.clone(),
            center: self.center.clone(),
            radius: self.radius.clone(),
            coefficients: self.solver.coefficients(&z)?,
            chart,
            train: self.train.clone(),
            scale,
        };
        let fitted = self.monomials.matvec(&curve.coefficients);
        let predicted = curve.undo(&Expr::sym(0)).eval_cols(&[&fitted], n);
        if !all_finite(&predicted) {
            return Ok(None);
        }
        if max_nan(self.check.iter().map(|&i| (predicted[i] - y[i]).abs())) > 2e-7 * deviation(&response) {
            return Ok(None);
        }
        Ok(Some(curve))
    }
}

struct Bundle<'a> {
    curve: &'a Interpolant,
    d: usize,
    powers: Vec<Vec<usize>>,
    active: Vec<bool>,
    z: Mat,
    radix: Vec<usize>,
    table: Vec<Vec<f64>>,
}

impl<'a> Bundle<'a> {
    const SETTINGS: usize = 26;

    fn new(curve: &'a Interpolant) -> Self {
        let d = curve.center.len();
        let powers: Vec<Vec<usize>> = curve
            .words
            .iter()
            .map(|w| {
                let mut count = vec![0; d];
                w.iter().for_each(|&j| count[j] += 1);
                count
            })
            .collect();
        let coef = &curve.coefficients;
        let floor = 1e-10 * max_nan(coef[1..].iter().map(|c| c.abs()));
        let active = coef.iter().map(|c| c.abs() > floor).collect();
        let mut rng = Generator::new(801);
        let size = Self::SETTINGS * d;
        let magnitudes = rng.uniform_vec(0.25, 0.95, size);
        let signs = rng.choice(2, size, true);
        let z = Mat::from_vec(Self::SETTINGS, d, magnitudes.iter().zip(&signs).map(|(m, &s)| if s == 0 { -m } else { *m }).collect());
        let top = powers.iter().flatten().copied().max().unwrap_or(0);
        let radix = (0..d).map(|j| (1 + top).pow(j as u32)).collect();
        let table = (0..=top).map(|p| z.as_slice().iter().map(|v| v.powf(p as f64)).collect()).collect();
        Bundle { curve, d, powers, active, z, radix, table }
    }

    fn fiber(&self, group: &[usize], n: usize) -> Option<Vec<Mat>> {
        let other: Vec<usize> = (0..self.d).filter(|j| !group.contains(j)).collect();
        let active: Vec<usize> = (0..self.powers.len()).filter(|&w| self.active[w] && group.iter().any(|&j| self.powers[w][j] != 0)).collect();
        if active.is_empty() {
            return None;
        }
        let keys: Vec<usize> = active.iter().map(|&w| other.iter().zip(&self.radix).map(|(&j, r)| self.powers[w][j] * r).sum()).collect();
        let mut unique = keys.clone();
        unique.sort_unstable();
        unique.dedup();
        let mut packed: Vec<Mat> = (0..n).map(|_| Mat::zeros(unique.len(), group.len())).collect();
        for (&w, key) in active.iter().zip(&keys) {
            let row = unique.binary_search(key).expect("every key was collected");
            let prefix = &self.powers[w];
            for (i, matrix) in packed.iter_mut().enumerate() {
                let term = group.iter().fold(1., |product, &j| product * self.table[prefix[j]][i * self.d + j]) * self.curve.coefficients[w];
                for (slot, &j) in matrix.row_mut(row).iter_mut().zip(group) {
                    *slot += term * prefix[j] as f64 / self.z[(i, j)];
                }
            }
        }
        Some(packed)
    }

    fn rank(&self, group: &[usize]) -> Result<usize, Error> {
        let Some(matrices) = self.fiber(group, 3) else { return Ok(0) };
        let mut best = 0;
        for matrix in &matrices {
            let s = svdvals(matrix)?;
            best = best.max(s.iter().filter(|v| **v > s[0] * 2e-7).count());
        }
        Ok(best)
    }

    fn cut(&self) -> Result<Option<Cut>, Error> {
        let d = self.d;
        let mut choices = Vec::new();
        for k in 2..d.saturating_sub(1) {
            for tail in combinations(d - 1, k - 1) {
                let a: Vec<usize> = std::iter::once(0).chain(tail.iter().map(|i| i + 1)).collect();
                let r = self.rank(&a)?;
                if !(0 < r && r < k) {
                    continue;
                }
                let b: Vec<usize> = (0..d).filter(|i| !a.contains(i)).collect();
                let s = self.rank(&b)?;
                if 0 < s && s < d - k {
                    choices.push((r + s, [a, b], [r, s]));
                }
            }
        }
        choices.sort();
        if choices.is_empty() || (choices.len() > 1 && choices[1].0 == choices[0].0) {
            return Ok(None);
        }
        let (_, axes, dims) = choices.swap_remove(0);
        Ok(Some((axes, dims)))
    }
}

pub fn learn(x: &Mat, y: &[f64], deep: bool) -> Result<Option<VectorState>, Error> {
    let (n, d) = x.shape();
    let Some(degree) = Design::learning_degree(n, d) else { return Ok(None) };
    if y.len() != n {
        return Err(Error::Invalid("expected a scalar table and degree 1..6"));
    }
    match Design::shared(x, degree)? {
        Some(design) => learn_on(&design, y, deep),
        None => Ok(None),
    }
}

fn learn_on(design: &Design, y: &[f64], deep: bool) -> Result<Option<VectorState>, Error> {
    let (x, degree) = (&design.x, design.degree);
    let d = x.cols();
    let Some(curve) = design.interpolate(y, deep)? else { return Ok(None) };
    let frame = Bundle::new(&curve);
    let Some((cut, dims)) = frame.cut()? else { return Ok(None) };
    let symbols = Expr::inputs(d);
    let normalized: Vec<Expr> = (0..d).map(|j| (&symbols[j] - Expr::float(curve.center[j])) / Expr::float(curve.radius[j])).collect();
    let mut sides = Vec::with_capacity(2);
    for (side, &r) in cut.iter().zip(&dims) {
        let Some(gradients) = frame.fiber(side, Bundle::SETTINGS) else { return Ok(None) };
        let m = side.len();
        let mut compact = Vec::with_capacity(gradients.len());
        let mut resolved = true;
        for matrix in &gradients {
            let f = svd(matrix)?;
            resolved &= !(f.s[r - 1] < 2e-7 * f.s[0]);
            compact.push(Mat::from_fn(m, m, |a, b| if a < r { f.vt[(a, b)] } else { 0. }));
        }
        if !resolved {
            return Ok(None);
        }
        let inputs: Vec<Expr> = side.iter().map(|&j| normalized[j].clone()).collect();
        let Some(chart) = integrate(&frame.z.select_cols(side), &compact, &inputs)? else { return Ok(None) };
        if chart.coordinates.len() != r {
            return Ok(None);
        }
        sides.push(chart);
    }
    let Ok([first, second]) = <[_; 2]>::try_from(sides) else { unreachable!("both sides were integrated") };
    let degrees: Vec<usize> = first.degrees.iter().chain(&second.degrees).copied().collect();
    let diagnostics = Diagnostics::Interpolated { chart: curve.chart.name(), degree, training: curve.train.len() };
    let mut state = VectorState::new(cut, dims, [first.coordinates, second.coordinates], None, diagnostics);
    let rows = x.select_rows(&curve.train);
    let latents = state.predict_latents(&rows)?;
    let z = Mat::hstack(&[&latents.0, &latents.1]);
    let values: Vec<f64> = curve.train.iter().map(|&i| dot(design.monomials.row(i), &curve.coefficients)).collect();
    let level = mean(&values);
    let size = norm(&values.iter().map(|v| v - level).collect::<Vec<f64>>());
    let coordinates: Vec<Expr> = state.coordinates.iter().flatten().cloned().collect();
    let columns = Columns::new(x);
    for k in 1..=degree {
        let readout: Vec<Word> =
            std::iter::once(Vec::new()).chain(words(z.cols(), k).into_iter().filter(|w| w.iter().map(|&i| degrees[i]).sum::<usize>() <= degree)).collect();
        let a = mat(&z, &readout);
        let mut coef = lstsq(&a, &values, Some(1e-11))?.x;
        let rest: Vec<f64> = a.matvec(&coef).iter().zip(&values).map(|(p, v)| p - v).collect();
        if norm(&rest) > 1e-7 * size {
            continue;
        }
        let floor = max_nan(coef.iter().map(|c| c.abs())) * 1e-11;
        coef.iter_mut().filter(|c| c.abs() < floor).for_each(|c| *c = 0.);
        let expression = curve.undo(&polynomial(&coordinates, &readout, &coef));
        let predicted = columns.eval(&expression);
        if all_finite(&predicted) && max_nan(predicted.iter().zip(y).map(|(p, v)| (p - v).abs())) <= 2e-7 * deviation(y) {
            state.expression = Some(expression);
            return Ok(Some(state));
        }
    }
    Ok(Some(state))
}

pub fn propose(x: &Mat, y: &[f64]) -> Result<Vec<Expr>, Error> {
    Ok(learn(x, y, false)?.and_then(|state| state.expression).into_iter().collect())
}
