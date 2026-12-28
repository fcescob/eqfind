use eqfind_certify::replay;
use eqfind_core::linalg::{LinAlgError, mean, norm, ptp, svdvals};
use eqfind_core::{Columns, Expr, Mat, Sym};
use eqfind_jets::{equilibrium, jet_relation};
use eqfind_npyrand::Generator;
use eqfind_observable::fibers::flag;
use eqfind_observable::observables::{monomials, words};
use eqfind_observable::spectrum::err;
use eqfind_ring::{coefficient, ring, separable};

use crate::race::{Abandon, never, race};
use crate::support::{binomial, col_means, unique_rows};
use crate::{peel, product_fit, separator};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    Verified,
    Implicit,
    InsufficientData,
    InconsistentRows,
    InsufficientVariation,
    AliasedInputs,
    SearchExhausted,
    AuditRejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Method {
    Constant,
    Relation,
    Recursive,
    Product,
    Coefficients,
    Elimination,
    Separator,
    Separable,
    Equilibrium,
    Companion,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Constant => "constant",
            Method::Relation => "relation",
            Method::Recursive => "recursive",
            Method::Product => "product",
            Method::Coefficients => "coefficients",
            Method::Elimination => "elimination",
            Method::Separator => "separator",
            Method::Separable => "separable",
            Method::Equilibrium => "equilibrium",
            Method::Companion => "companion",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Value(&'static str),
    LinAlg(LinAlgError),
}

impl From<LinAlgError> for Error {
    fn from(e: LinAlgError) -> Self {
        Error::LinAlg(e)
    }
}

impl From<separator::Error> for Error {
    fn from(e: separator::Error) -> Self {
        match e {
            separator::Error::Value(what) => Error::Value(what),
            separator::Error::LinAlg(e) => Error::LinAlg(e),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Value(what) => f.write_str(what),
            Error::LinAlg(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

fn response() -> Expr {
    Expr::symbol("t")
}

#[derive(Clone, Debug)]
pub struct Counterfactual {
    pub status: Status,
    pub method: Option<Method>,
    pub expression: Option<Expr>,
}

impl Counterfactual {
    fn blank(status: Status) -> Counterfactual {
        Counterfactual { status, method: None, expression: None }
    }

    fn rescaled(mut self, unit: f64) -> Counterfactual {
        let factor = Expr::float(unit);
        self.expression = self.expression.map(|e| &factor * e);
        self
    }
}

struct Candidate {
    method: Method,
    expression: Option<Expr>,
    relation: Option<Expr>,
    fixed_point: Option<equilibrium::Equilibrium>,
}

fn eval_expr(expression: &Expr, x: &Mat) -> Result<Vec<f64>, Error> {
    let table = Columns::new(x);
    let v = expression.eval_cols(&table.slices(), x.rows());
    if !v.iter().all(|x| x.is_finite()) {
        return Err(Error::Value("outside the real domain of the learned algebra"));
    }
    Ok(v)
}

fn values(terms: &[Expr], columns: &[&[f64]], rows: usize) -> Result<Vec<Vec<f64>>, Error> {
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        let v = term.eval_cols(columns, rows);
        if !v.iter().all(|x| x.is_finite()) {
            return Err(Error::Value("outside the real domain of the learned algebra"));
        }
        out.push(v);
    }
    Ok(out)
}

struct Jet {
    value: Vec<f64>,
    partials: Vec<Vec<f64>>,
}

fn jet(chart: &Expr, d: usize, x: &Mat, y: &[f64]) -> Result<Jet, Error> {
    let slot = Expr::sym(d);
    let lifted = chart.subs(&response(), &slot);
    let mut terms = Vec::with_capacity(d + 2);
    terms.push(lifted.clone());
    for i in 0..=d {
        terms.push(lifted.diff(Sym(i as u32)));
    }
    let table = Columns::new(x);
    let mut columns = table.slices();
    columns.push(y);
    let mut out = values(&terms, &columns, y.len())?;
    let value = out.remove(0);
    Ok(Jet { value, partials: out })
}

fn majorant(partials: &[Vec<f64>], row: usize) -> f64 {
    let most = partials.iter().fold(0f64, |m, p| m.max(p[row].abs()));
    if most > 1e-100 { most } else { 1e-100 }
}

fn implicit_error(chart: &Expr, d: usize, x: &Mat, y: &[f64]) -> Result<f64, Error> {
    let Jet { value, partials } = jet(chart, d, x, y)?;
    let ft = &partials[d];
    if (0..y.len()).any(|row| ft[row].abs() <= 1e-10 * majorant(&partials, row)) {
        return Ok(f64::INFINITY);
    }
    let correction: Vec<f64> = value.iter().zip(ft).map(|(f, d)| f / d).collect();
    let center = mean(y);
    let centered: Vec<f64> = y.iter().map(|v| v - center).collect();
    Ok(norm(&correction) / norm(&centered))
}

fn pencil(x: &Mat, y: &[f64], sink: &mut dyn FnMut(Expr) -> Result<bool, Error>) -> Result<bool, Error> {
    let (n, d) = x.shape();
    let scales: Vec<f64> = (0..d).map(|j| x.col_iter(j).fold(0., |m: f64, v| m.max(v.abs()))).collect();
    if scales.contains(&0.) {
        return Ok(false);
    }
    let degree = if binomial(d + 3, d) * 2 + 13 <= n { 3 } else { 2 };
    let h = monomials(&Mat::from_fn(n, d, |i, j| x[(i, j)] / scales[j]), degree);
    let unit = y.iter().fold(0., |m: f64, v| m.max(v.abs()));
    let target: Vec<f64> = y.iter().map(|v| v / unit).collect();
    let names: Vec<Expr> = (0..d).map(|i| Expr::sym(i) / Expr::float(scales[i])).collect();
    for q in 2..7 {
        for k in 1..=degree {
            let m = binomial(d + k, d);
            if m * q + 13 > n {
                break;
            }
            let mut widths = vec![m; q];
            widths.push(1);
            let Some(coeff) = flag(&h, &target, &widths) else { continue };
            let terms: Vec<Expr> = words(d, k).iter().map(|w| Expr::product(w.iter().map(|&i| names[i].clone()))).collect();
            let cs: Vec<Expr> = (0..coeff.rows())
                .map(|row| Expr::sum(coeff.row(row).iter().enumerate().filter(|(_, c)| **c != 0.).map(|(i, &c)| Expr::float(c) * &terms[i])))
                .collect();
            let reading = response() / Expr::float(unit);
            let relation = Expr::sum(cs.iter().enumerate().map(|(i, v)| v * reading.powi(i as i64)));
            if sink(relation)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Chart {
    Recursive,
    Product,
    Coefficients,
    Elimination,
    Separator,
    Separable,
    Equilibrium,
}

impl Chart {
    const QUICK: [Chart; 2] = [Chart::Recursive, Chart::Product];
    const THOROUGH: [Chart; 7] =
        [Chart::Recursive, Chart::Product, Chart::Coefficients, Chart::Elimination, Chart::Separator, Chart::Separable, Chart::Equilibrium];
}

struct Panel<'a> {
    x: &'a Mat,
    t: &'a [f64],
    thorough: bool,
}

impl Panel<'_> {
    fn dimension(&self) -> usize {
        self.x.cols()
    }

    fn explicit(method: Method, expression: Expr) -> Candidate {
        Candidate { method, expression: Some(expression), relation: None, fixed_point: None }
    }

    fn relation(&self) -> Option<Candidate> {
        let jets = jet_relation::recover(self.x, self.t, self.thorough)?;
        Some(Candidate { method: Method::Relation, expression: jets.expression, relation: Some(jets.relation), fixed_point: None })
    }

    fn chart(&self, chart: Chart, abandoned: &Abandon) -> Result<Option<Candidate>, Error> {
        let (x, t) = (self.x, self.t);
        Ok(match chart {
            Chart::Recursive => ring::recover(x, t, self.thorough, 3).map(|found| Panel::explicit(Method::Recursive, found.expression)),
            Chart::Product => product_fit::recover_within(x, t, self.thorough, abandoned)?.map(|expr| Panel::explicit(Method::Product, expr)),
            Chart::Coefficients => coefficient::recover(x, t).map(|found| Panel::explicit(Method::Coefficients, found.expression)),
            Chart::Elimination => peel::recover_within(x, t, abandoned).map(|expr| Panel::explicit(Method::Elimination, expr)),
            Chart::Separator => separator::recover_within(x, t, abandoned)?.map(|expr| Panel::explicit(Method::Separator, expr)),
            Chart::Separable => separable::recover(x, t).map(|found| Panel::explicit(Method::Separable, found.expression)),
            Chart::Equilibrium => equilibrium::recover(x, t).map(|graph| Candidate {
                method: Method::Equilibrium,
                expression: None,
                relation: Some(graph.relation.clone()),
                fixed_point: Some(graph),
            }),
        })
    }

    fn admits(&self, candidate: &Candidate) -> bool {
        let (x, t) = (self.x, self.t);
        (|| -> Result<bool, Error> {
            if let Some(relation) = &candidate.relation
                && !(implicit_error(relation, self.dimension(), x, t)? <= 1e-8)
            {
                return Ok(false);
            }
            if let Some(graph) = &candidate.fixed_point {
                let pred = graph.predict(x);
                return Ok(pred.iter().all(|v| v.is_finite()) && err(&pred, t) <= 1e-8);
            }
            let Some(expression) = &candidate.expression else { return Ok(true) };
            Ok(err(&eval_expr(expression, x)?, t) <= 1e-8 && replay(expression, x, t, Some(24)) <= 1e-8)
        })()
        .unwrap_or(false)
    }

    fn select(&self) -> Result<Option<Candidate>, Error> {
        let decisive = |candidate: &Candidate| candidate.fixed_point.is_some() || candidate.expression.is_some();
        let mut reserve: Option<Candidate> = None;
        if let Some(candidate) = self.relation()
            && self.admits(&candidate)
        {
            if decisive(&candidate) {
                return Ok(Some(candidate));
            }
            reserve = Some(candidate);
        }
        let charts: &[Chart] = if self.thorough { &Chart::THOROUGH } else { &Chart::QUICK };
        let (found, decided) = race::<_, Error>(charts.len(), &never, &|i, abandoned| {
            let Some(candidate) = self.chart(charts[i], abandoned)? else { return Ok((None, false)) };
            let admitted = self.admits(&candidate);
            Ok((admitted.then_some(candidate), admitted))
        })?;
        if decided {
            return Ok(found.into_iter().last().flatten());
        }
        if !self.thorough || reserve.is_some() {
            return Ok(reserve);
        }
        pencil(self.x, self.t, &mut |relation| {
            let candidate = Candidate { method: Method::Companion, expression: None, relation: Some(relation), fixed_point: None };
            if self.admits(&candidate) {
                reserve = Some(candidate);
            }
            Ok(reserve.is_some())
        })?;
        Ok(reserve)
    }
}

fn split(n: usize) -> (Vec<usize>, Vec<usize>) {
    let order = Generator::new(81471).permutation(n);
    let cut = 448.min(4 * n / 5);
    (order[..cut].to_vec(), order[cut..].to_vec())
}

pub fn recover(x: &Mat, y: &[f64], thorough: bool) -> Result<Counterfactual, Error> {
    let (n, d) = x.shape();
    if !(1..=10).contains(&d) || y.len() != n || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return Err(Error::Value("expected finite observations with 1..10 inputs and one response"));
    }
    if n < 64 {
        return Ok(Counterfactual::blank(Status::InsufficientData));
    }
    if ptp(y) == 0. {
        return Ok(Counterfactual { status: Status::Verified, method: Some(Method::Constant), expression: Some(Expr::float(y[0])) });
    }
    let unit = y.iter().fold(0., |m: f64, v| m.max(v.abs()));
    if !(1e-60..=1e60).contains(&unit) {
        let scaled: Vec<f64> = y.iter().map(|v| v / unit).collect();
        return Ok(recover(x, &scaled, thorough)?.rescaled(unit));
    }
    let (first, group) = unique_rows(x);
    if first.len() < n {
        if (0..n).any(|row| y[first[group[row]]] != y[row]) {
            return Ok(Counterfactual::blank(Status::InconsistentRows));
        }
        let distinct: Vec<f64> = first.iter().map(|&i| y[i]).collect();
        return recover(&x.select_rows(&first), &distinct, thorough);
    }
    let (train, held) = split(n);
    let fitted = x.select_rows(&train);
    let t: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    if ptp(&t) == 0. {
        return Ok(Counterfactual::blank(Status::InsufficientVariation));
    }
    let span: Vec<f64> = (0..d).map(|j| fitted.col_iter(j).fold(0., |m: f64, v| m.max(v.abs()))).collect();
    if span.contains(&0.) {
        return Ok(Counterfactual::blank(Status::AliasedInputs));
    }
    let mut chart = Mat::from_fn(train.len(), d, |i, j| fitted[(i, j)] / span[j]);
    let center = col_means(&chart);
    for row in 0..chart.rows() {
        for (v, c) in chart.row_mut(row).iter_mut().zip(&center) {
            *v -= c;
        }
    }
    let bank = monomials(&chart, if train.len() >= binomial(d + 2, d) + 8 { 2 } else { 1 });
    let s = svdvals(&bank)?;
    if s[s.len() - 1] <= 1e-11 * s[0] {
        return Ok(Counterfactual::blank(Status::AliasedInputs));
    }
    let panel = Panel { x: &fitted, t: &t, thorough };
    let Some(selected) = panel.select()? else {
        return Ok(Counterfactual::blank(Status::SearchExhausted));
    };
    let audit_x = x.select_rows(&held);
    let audit_y: Vec<f64> = held.iter().map(|&i| y[i]).collect();
    if ptp(&audit_y) == 0. {
        return Ok(Counterfactual::blank(Status::InsufficientVariation));
    }
    let audited = (|| -> Result<bool, Error> {
        let jet_defect = match &selected.relation {
            Some(relation) => Some(implicit_error(relation, d, &audit_x, &audit_y)?),
            None => None,
        };
        let audit = if let Some(graph) = &selected.fixed_point {
            let pred = graph.predict(&audit_x);
            if !pred.iter().all(|v| v.is_finite()) {
                return Ok(false);
            }
            Some(err(&pred, &audit_y))
        } else if let Some(expression) = &selected.expression {
            Some(err(&eval_expr(expression, &audit_x)?, &audit_y))
        } else {
            None
        };
        let replayed = selected.expression.as_ref().map(|expression| replay(expression, &audit_x, &audit_y, Some(48)));
        Ok([audit, replayed, jet_defect].iter().all(|v| v.unwrap_or(0.) <= 1e-8))
    })()
    .unwrap_or(false);
    if audited {
        let status = if selected.expression.is_some() { Status::Verified } else { Status::Implicit };
        return Ok(Counterfactual { status, method: Some(selected.method), expression: selected.expression });
    }
    Ok(Counterfactual { status: Status::AuditRejected, method: Some(selected.method), expression: None })
}
