use eqfind_core::constants::coefficient;
use eqfind_core::iter::{combinations, product};
use eqfind_core::linalg::{all_finite, argmax, dot, lstsq, median, pairwise_sum, qr};
use eqfind_core::{Expr, Mat};
use eqfind_npyrand::Generator;
use eqfind_optimize::{Bounds, LsqOptions, LsqResult, least_squares};

struct Word {
    inputs: Vec<usize>,
    exponents: Vec<i8>,
}

fn words(d: usize) -> Vec<Word> {
    let mut out: Vec<Word> = (0..d).map(|j| Word { inputs: vec![j], exponents: vec![1] }).collect();
    for order in [2, 3] {
        for inputs in combinations(d, order) {
            for tail in product(&[-1i8, 1], order - 1) {
                let mut exponents = vec![1];
                exponents.extend(tail);
                out.push(Word { inputs: inputs.clone(), exponents });
            }
        }
    }
    out
}

fn coordinates(x: &Mat, words: &[Word]) -> Mat {
    let n = x.rows();
    let logs: Vec<Vec<f64>> = (0..x.cols()).map(|j| x.col_iter(j).map(|v| v.abs().ln()).collect()).collect();
    let mut out = Mat::zeros(words.len(), n);
    for (r, word) in words.iter().enumerate() {
        for (i, cell) in out.row_mut(r).iter_mut().enumerate() {
            let log: f64 = word.inputs.iter().zip(&word.exponents).map(|(&j, &e)| f64::from(e) * logs[j][i]).sum();
            let negative = word.inputs.iter().filter(|&&j| x[(i, j)] < 0.).count();
            *cell = if negative % 2 == 1 { -log.exp() } else { log.exp() };
        }
    }
    out
}

impl Word {
    fn argument(&self, symbols: &[Expr]) -> Expr {
        Expr::product(self.inputs.iter().zip(&self.exponents).map(|(&j, &e)| symbols[j].powi(i64::from(e))))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Inner {
    Term,
    Square,
    Sin,
    Cos,
    Reciprocal,
}

impl Inner {
    const ALL: [Inner; 5] = [Inner::Term, Inner::Square, Inner::Sin, Inner::Cos, Inner::Reciprocal];

    fn value(self, t: f64) -> f64 {
        match self {
            Inner::Term => t,
            Inner::Square => t * t,
            Inner::Sin => t.sin(),
            Inner::Cos => t.cos(),
            Inner::Reciprocal => 1. / t,
        }
    }

    fn apply(self, term: Expr) -> Expr {
        match self {
            Inner::Term => term,
            Inner::Square => term.powi(2),
            Inner::Sin => term.sin(),
            Inner::Cos => term.cos(),
            Inner::Reciprocal => term.recip(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Activation {
    Exp,
    Affine,
    Expm1,
    Softplus,
    Sin,
    Cos,
}

impl Activation {
    #[inline]
    fn value(self, z: f64) -> f64 {
        match self {
            Activation::Exp => z.exp(),
            Activation::Affine => 1. + z,
            Activation::Expm1 => z.exp_m1(),
            Activation::Softplus => 1. + z.exp(),
            Activation::Sin => z.sin(),
            Activation::Cos => z.cos(),
        }
    }

    #[inline]
    fn feature(self, z: f64) -> f64 {
        match self {
            Activation::Exp => z,
            _ => self.value(z).abs().ln(),
        }
    }

    fn link(self, z: Expr) -> Expr {
        match self {
            Activation::Exp => z.exp(),
            Activation::Affine => 1 + z,
            Activation::Expm1 => z.exp() - 1,
            Activation::Softplus => 1 + z.exp(),
            Activation::Sin => z.sin(),
            Activation::Cos => z.cos(),
        }
    }
}

struct Chart {
    inner: Inner,
    activation: Activation,
    signs: &'static [f64],
}

const CHARTS: [Chart; 13] = {
    const BOTH: &[f64] = &[-1., 1.];
    const ONE: &[f64] = &[1.];
    [
        Chart { inner: Inner::Term, activation: Activation::Exp, signs: ONE },
        Chart { inner: Inner::Term, activation: Activation::Affine, signs: BOTH },
        Chart { inner: Inner::Square, activation: Activation::Affine, signs: BOTH },
        Chart { inner: Inner::Sin, activation: Activation::Affine, signs: BOTH },
        Chart { inner: Inner::Cos, activation: Activation::Affine, signs: BOTH },
        Chart { inner: Inner::Term, activation: Activation::Expm1, signs: BOTH },
        Chart { inner: Inner::Term, activation: Activation::Softplus, signs: ONE },
        Chart { inner: Inner::Term, activation: Activation::Sin, signs: ONE },
        Chart { inner: Inner::Term, activation: Activation::Cos, signs: ONE },
        Chart { inner: Inner::Reciprocal, activation: Activation::Expm1, signs: BOTH },
        Chart { inner: Inner::Reciprocal, activation: Activation::Softplus, signs: ONE },
        Chart { inner: Inner::Reciprocal, activation: Activation::Sin, signs: ONE },
        Chart { inner: Inner::Reciprocal, activation: Activation::Cos, signs: ONE },
    ]
};

#[derive(Clone, Copy, Debug)]
struct Seed {
    corr: f64,
    k: f64,
    chart: usize,
    word: usize,
}

impl Seed {
    fn same_branch(&self, other: &Seed) -> bool {
        let sign = |k: f64| {
            if k > 0. {
                1.
            } else if k < 0. {
                -1.
            } else {
                k
            }
        };
        self.chart == other.chart && self.word == other.word && sign(self.k) == sign(other.k)
    }

    fn searched(&self) -> bool {
        CHARTS[self.chart].activation != Activation::Exp && self.corr < 1. - 1e-14
    }
}

fn number(v: f64) -> Expr {
    coefficient(v).unwrap_or_else(|| Expr::float(v))
}

fn is_integer(e: &Expr) -> bool {
    e.as_rat().is_some_and(|r| r.is_integer())
}

struct Search<'a> {
    x: &'a Mat,
    data: Mat,
    basis: Mat,
    logy: Vec<f64>,
    target: Vec<f64>,
    size: f64,
    words: Vec<Word>,
    views: Vec<Mat>,
}

impl<'a> Search<'a> {
    fn new(x: &'a Mat, y: &[f64]) -> Option<Search<'a>> {
        let (n, d) = x.shape();
        let data = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)].abs().ln() });
        let (q, r) = qr(&data);
        let pivot = (0..r.rows().min(r.cols())).map(|i| r[(i, i)].abs()).fold(f64::INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.min(v) });
        if pivot < 1e-9 {
            return None;
        }
        let logy: Vec<f64> = y.iter().map(|v| v.abs().ln()).collect();
        let words = words(d);
        let plain = coordinates(x, &words);
        let views = Inner::ALL.iter().map(|inner| if *inner == Inner::Term { plain.clone() } else { plain.map(|t| inner.value(t)) }).collect();
        let mut search = Search { x, data, basis: q.t(), target: logy.clone(), logy, size: 0., words, views };
        let mut target = std::mem::take(&mut search.target);
        search.project(&mut target, &mut vec![0.; d + 1]);
        let size = dot(&target, &target).sqrt();
        if size < 1e-9 {
            return None;
        }
        target.iter_mut().for_each(|t| *t /= size);
        (search.target, search.size) = (target, size);
        Some(search)
    }

    fn view(&self, inner: Inner) -> &Mat {
        &self.views[inner as usize]
    }

    fn project(&self, h: &mut [f64], coefficients: &mut [f64]) {
        for (c, q) in coefficients.iter_mut().zip(self.basis.row_iter()) {
            *c = dot(q, h);
        }
        for (c, q) in coefficients.iter().zip(self.basis.row_iter()) {
            h.iter_mut().zip(q).for_each(|(v, q)| *v -= c * q);
        }
    }

    fn seeds(&self) -> Vec<Seed> {
        let n = self.x.rows();
        let mut magnitude = vec![0.; n];
        let medians: Vec<Vec<f64>> = self
            .views
            .iter()
            .map(|values| {
                values
                    .row_iter()
                    .map(|row| {
                        magnitude.iter_mut().zip(row).for_each(|(m, v)| *m = v.abs());
                        median(&magnitude)
                    })
                    .collect()
            })
            .collect();
        let mut starts: Vec<Seed> = Vec::new();
        let mut h = vec![0.; n];
        let mut coefficients = vec![0.; self.basis.rows()];
        let mut corr = vec![0.; self.words.len()];
        for (index, chart) in CHARTS.iter().enumerate() {
            let values = self.view(chart.inner);
            let medians = &medians[chart.inner as usize];
            for &sign in chart.signs {
                for variant in 0..4 {
                    let scale = |row: usize| match variant {
                        0 => sign,
                        1 => sign / medians[row],
                        2 => 0.1 * sign / medians[row],
                        _ => 10. * sign / medians[row],
                    };
                    for (row, c) in corr.iter_mut().enumerate() {
                        let k = scale(row);
                        h.iter_mut().zip(values.row(row)).for_each(|(h, v)| *h = chart.activation.feature(k * v));
                        self.project(&mut h, &mut coefficients);
                        let along = dot(&h, &self.target).abs();
                        h.iter_mut().for_each(|v| *v *= *v);
                        let norm = pairwise_sum(&h).sqrt();
                        *c = if norm.is_finite() && norm > 1e-9 { along / norm } else { 0. };
                    }
                    let best = argmax(&corr);
                    if corr[best] > 0.88 {
                        starts.push(Seed { corr: corr[best], k: scale(best), chart: index, word: best });
                    }
                }
            }
        }
        starts.sort_by(|a, b| b.corr.partial_cmp(&a.corr).unwrap_or(std::cmp::Ordering::Equal));
        let mut seeds: Vec<Seed> = Vec::with_capacity(6);
        for start in starts {
            if seeds.iter().any(|seen| seen.same_branch(&start)) {
                continue;
            }
            seeds.push(start);
            if seeds.len() > 5 {
                seeds.pop();
                break;
            }
        }
        seeds
    }

    fn feature(&self, seed: &Seed, k: f64) -> Vec<f64> {
        let chart = &CHARTS[seed.chart];
        self.view(chart.inner).row(seed.word).iter().map(|v| chart.activation.feature(k * v)).collect()
    }

    fn residual(&self, seed: &Seed, shift: f64) -> Vec<f64> {
        let mut h = self.feature(seed, seed.k * shift.exp());
        self.project(&mut h, &mut vec![0.; self.basis.rows()]);
        let den = dot(&h, &h);
        if !den.is_finite() || den < 1e-20 {
            return self.target.clone();
        }
        let along = dot(&self.target, &h) / den;
        self.target.iter().zip(&h).map(|(t, h)| t - h * along).collect()
    }

    fn refine(&self, seed: &Seed) -> LsqResult {
        let options = LsqOptions { bounds: Some(Bounds::uniform(1, -12., 12.)), max_nfev: Some(25), gtol: Some(1e-13), ..LsqOptions::default() };
        least_squares(|shift| self.residual(seed, shift[0]), &[0.], &options).expect("a feasible start and a residual of fixed length")
    }

    fn finish(&self, seed: &Seed, k: f64) -> Option<Expr> {
        let d = self.x.cols();
        let chart = &CHARTS[seed.chart];
        let v = self.view(chart.inner).row(seed.word);
        let h = self.feature(seed, k);
        if !all_finite(&h) {
            return None;
        }
        let design = Mat::hstack(&[&self.data, &Mat::from_cols(&[&h])]);
        let fit = lstsq(&design, &self.logy, Some(1e-12)).ok()?;
        let beta = &fit.x;
        let misfit: Vec<f64> = design.matvec(beta).iter().zip(&self.logy).map(|(a, b)| a - b).collect();
        if fit.rank != beta.len() || dot(&misfit, &misfit).sqrt() > 0.05 * self.size || beta[0].abs() > 120. {
            return None;
        }
        let power = beta[d + 1];
        let symbols = Expr::inputs(d);
        let argument = chart.inner.apply(self.words[seed.word].argument(&symbols));
        let branch = if chart.activation == Activation::Exp {
            (number(power * k) * argument).exp()
        } else {
            let mut base = chart.activation.link(number(k) * argument);
            let p = number(power);
            if !is_integer(&p) && v.iter().any(|v| chart.activation.value(k * v) < 0.) {
                base = base.abs();
            }
            base.pow(&p)
        };
        let mut expr = number(beta[0].exp()) * branch;
        for (j, symbol) in symbols.iter().enumerate() {
            let weight = beta[1 + j];
            if weight.abs() < 1e-10 {
                continue;
            }
            let exponent = number(weight);
            let negative = self.x.col_iter(j).any(|v| v < 0.);
            let base = if !is_integer(&exponent) && negative { symbol.abs() } else { symbol.clone() };
            expr = expr * base.pow(&exponent);
        }
        Some(expr)
    }

    fn proposals(&self) -> Vec<Expr> {
        let mut proposals = Vec::new();
        for seed in self.seeds() {
            let k = if seed.searched() { seed.k * self.refine(&seed).x[0].exp() } else { seed.k };
            if let Some(expr) = self.finish(&seed, k) {
                proposals.push(expr.clone());
                proposals.push(-expr);
            }
        }
        proposals
    }
}

fn sample(x: &Mat, y: &[f64]) -> (Mat, Vec<f64>) {
    if x.rows() > 72 {
        let rows = Generator::new(59).choice(x.rows(), 72, false);
        (x.select_rows(&rows), rows.iter().map(|&i| y[i]).collect())
    } else {
        (x.clone(), y.to_vec())
    }
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    if x.as_slice().contains(&0.) || y.contains(&0.) || y.len() <= 2 * x.cols() + 4 {
        return Vec::new();
    }
    let (x, y) = sample(x, y);
    let found = Search::new(&x, &y).map(|search| search.proposals()).unwrap_or_default();
    let mut unique: Vec<Expr> = Vec::with_capacity(found.len());
    for expr in found {
        if !unique.contains(&expr) {
            unique.push(expr);
        }
    }
    unique
}
