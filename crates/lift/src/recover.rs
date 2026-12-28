use std::cell::OnceCell;
use std::f64::consts::PI;
use std::fmt;

use eqfind_core::constants::coefficient;
use eqfind_core::linalg::{all_finite, lstsq, max_abs, std};
use eqfind_core::{Columns, Expr, Fun, Mat, Node};
use eqfind_npyrand::Generator;

use crate::bank::Dictionary;
use crate::search::{AxisModel, Nuisance, Search, nuisance};
use crate::support::{dots, length, reject};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Inverse {
    Identity,
    Root { negative: bool },
    Square { negative: bool },
    CubeRoot { negative: bool },
    Exp { negative: bool },
    ReciprocalRoot { negative: bool },
    Reciprocal,
    SignedProduct,
    Log,
    NegLog,
    TwoLog,
    HalfLog,
    ExpMinusOne,
    OnePlusExp,
    Tanh,
    Sin,
    Cos,
    Atan,
    Asin,
    Acos,
}

fn signed_product(t: &Expr) -> Expr {
    let product = t.exp();
    let factors = match product.node() {
        Node::Mul(factors) => factors.to_vec(),
        _ => vec![product.clone()],
    };
    Expr::product(factors.into_iter().map(|factor| {
        let (base, power) = factor.base_exp();
        match base.node() {
            Node::Fun(Fun::Abs, inside) if power.as_rat().is_some_and(|r| r.is_integer()) => inside.pow(&power),
            _ => factor,
        }
    }))
}

impl Inverse {
    fn apply(self, t: &Expr) -> Expr {
        let signed = |negative: bool, e: Expr| if negative { -e } else { e };
        match self {
            Inverse::Identity => t.clone(),
            Inverse::Root { negative } => signed(negative, t.sqrt()),
            Inverse::Square { negative } => signed(negative, t.clone()) * t,
            Inverse::CubeRoot { negative } => signed(negative, signed(negative, t.clone()).cbrt()),
            Inverse::Exp { negative } => signed(negative, t.exp()),
            Inverse::ReciprocalRoot { negative } => signed(negative, t.sqrt().recip()),
            Inverse::Reciprocal => t.recip(),
            Inverse::SignedProduct => signed_product(t),
            Inverse::Log => t.log(),
            Inverse::NegLog => -t.log(),
            Inverse::TwoLog => 2 * t.log(),
            Inverse::HalfLog => t.log() / 2,
            Inverse::ExpMinusOne => t.exp() - 1,
            Inverse::OnePlusExp => 1 + t.exp(),
            Inverse::Tanh => t.tanh(),
            Inverse::Sin => t.sin(),
            Inverse::Cos => t.cos(),
            Inverse::Atan => t.atan(),
            Inverse::Asin => t.asin(),
            Inverse::Acos => t.acos(),
        }
    }
}

fn lifts(y: &[f64], each: &mut dyn FnMut(&[f64], Inverse) -> bool) -> bool {
    let mut target = vec![0.; y.len()];
    macro_rules! lift {
        (|$v:ident| $value:expr, $inverse:expr) => {{
            for (slot, &$v) in target.iter_mut().zip(y) {
                *slot = $value;
            }
            if each(&target, $inverse) {
                return true;
            }
        }};
    }
    if each(y, Inverse::Identity) {
        return true;
    }
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let negative = hi <= 0.;
    let nonzero = y.iter().all(|&v| v != 0.);
    if lo >= 0. || hi <= 0. {
        lift!(|v| v * v, Inverse::Root { negative });
        lift!(|v| v.abs().sqrt(), Inverse::Square { negative });
        lift!(|v| v.powf(3.), Inverse::CubeRoot { negative });
        if nonzero {
            lift!(|v| v.abs().ln(), Inverse::Exp { negative });
            lift!(|v| 1. / (v * v), Inverse::ReciprocalRoot { negative });
        }
    }
    if nonzero {
        lift!(|v| 1. / v, Inverse::Reciprocal);
        if lo < 0. && 0. < hi {
            lift!(|v| v.abs().ln(), Inverse::SignedProduct);
        }
    }
    lift!(|v| v.exp(), Inverse::Log);
    lift!(|v| (-v).exp(), Inverse::NegLog);
    lift!(|v| (v / 2.).exp(), Inverse::TwoLog);
    lift!(|v| (2. * v).exp(), Inverse::HalfLog);
    if lo > -1. {
        lift!(|v| v.ln_1p(), Inverse::ExpMinusOne);
    }
    if lo > 1. {
        lift!(|v| (v - 1.).ln(), Inverse::OnePlusExp);
    }
    if -1. < lo && hi < 1. {
        lift!(|v| v.atanh(), Inverse::Tanh);
    }
    if -1. <= lo && hi <= 1. {
        lift!(|v| v.asin(), Inverse::Sin);
        lift!(|v| v.acos(), Inverse::Cos);
    }
    if -PI / 2. <= lo && hi <= PI / 2. {
        lift!(|v| v.tan(), Inverse::Atan);
        lift!(|v| v.sin(), Inverse::Asin);
    }
    if 0. <= lo && hi <= PI {
        lift!(|v| v.cos(), Inverse::Acos);
    }
    false
}

fn recover(design: &Mat, term: &dyn Fn(usize) -> Expr, target: &[f64], inverse: Inverse, limit: usize) -> Option<Expr> {
    let (n, width) = design.shape();
    let mut scale = vec![0.; width];
    for row in design.row_iter() {
        for (s, v) in scale.iter_mut().zip(row) {
            *s += v * v;
        }
    }
    scale.iter_mut().for_each(|s| *s = s.sqrt());
    let normalized = Mat::from_fn(n, width, |t, j| design[(t, j)] / scale[j]);
    let fit = lstsq(&normalized, target, Some(1e-12)).ok()?;
    let size = length(target);
    let miss: Vec<f64> = normalized.matvec(&fit.x).iter().zip(target).map(|(f, t)| f - t).collect();
    if fit.rank != width || length(&miss) > 1e-9 * size {
        return None;
    }
    let support: Vec<usize> = (0..width).filter(|&j| fit.x[j].abs() > (1e-9 * size).max(1e-5 * scale[j])).collect();
    if support.is_empty() || support.len() > limit {
        return None;
    }
    let mut beta = if support.len() < width { lstsq(&normalized.select_cols(&support), target, Some(1e-12)).ok()?.x } else { fit.x };
    for (b, &j) in beta.iter_mut().zip(&support) {
        *b /= scale[j];
    }
    let mut coeffs: Vec<Option<Expr>> = beta.iter().map(|&b| coefficient(b)).collect();
    if support[0] == 0
        && coeffs[0].is_none()
        && beta[0].abs() < 7.
        && let Some(factor) = coefficient(beta[0].exp())
    {
        coeffs[0] = Some(factor.log());
    }
    let coeffs: Vec<Expr> = coeffs.into_iter().collect::<Option<_>>()?;
    Some(inverse.apply(&Expr::sum(support.iter().zip(coeffs).map(|(&j, c)| c * term(j)))))
}

fn proposals(x: &Mat, y: &[f64], symbols: &[Expr], positive: &[bool], sink: &mut dyn FnMut(Expr) -> bool) -> bool {
    let (n, d) = x.shape();
    assert!(y.len() == n && symbols.len() == d, "one response per row and one symbol per axis");
    let Nuisance { design, terms: monomials, q } = nuisance(x);
    let dictionary = Dictionary::new(x, symbols, positive);
    let values = &dictionary.values;
    let basis = q.t();
    let probes = Mat::from_vec(3, n, Generator::new(0).standard_normal_vec(3 * n));
    let mut idx: Vec<usize> = Vec::new();
    let mut bank: Vec<f64> = Vec::new();
    let mut sketch: Vec<[f64; 3]> = Vec::new();
    let mut weights = vec![0.; basis.rows()];
    let mut shadow = vec![0.; n];
    let seen: [&[f64]; 3] = std::array::from_fn(|r| probes.row(r));
    for (i, row) in values.row_iter().enumerate() {
        let size = length(row);
        if !size.is_finite() {
            continue;
        }
        reject(&basis, row, &mut weights, &mut shadow);
        let rest = length(&shadow);
        if rest.is_finite() && rest > 1e-11 * size {
            shadow.iter_mut().for_each(|v| *v /= rest);
            idx.push(i);
            sketch.push(dots(seen, &shadow));
            bank.extend_from_slice(&shadow);
        }
    }
    let bank = Mat::from_vec(idx.len(), n, bank);
    let sketch = Mat::from_fn(3, idx.len(), |r, j| sketch[j][r]);
    let depth = if d <= 4 { 3 } else { 1 };
    let limit = 8.min(n / 4);
    let mut search = Search::new(&bank, &sketch, &probes);
    let axes: OnceCell<Option<AxisModel>> = OnceCell::new();
    let mut chosen: Vec<usize> = Vec::new();
    let mut response = vec![0.; n];
    lifts(y, &mut |target, inverse| {
        let scale = length(target);
        if !scale.is_finite() || scale == 0. {
            return false;
        }
        reject(&basis, target, &mut weights, &mut response);
        let rest = length(&response);
        let mut refit = |support: &[usize]| {
            chosen.clear();
            chosen.extend(support.iter().map(|&j| idx[j]));
            let term = |j: usize| match monomials.get(j) {
                Some(monomial) => Expr::product(monomial.iter().map(|&i| symbols[i].clone())),
                None => dictionary.atom(chosen[j - monomials.len()]),
            };
            let expr = if chosen.is_empty() {
                recover(&design, &term, target, inverse, limit)
            } else {
                let width = design.cols();
                let full = Mat::from_fn(n, width + chosen.len(), |t, j| if j < width { design[(t, j)] } else { values[(chosen[j - width], t)] });
                recover(&full, &term, target, inverse, limit)
            };
            match expr {
                Some(expr) if !expr.free_symbols().is_empty() => {
                    if inverse == Inverse::SignedProduct {
                        let flipped = -&expr;
                        sink(expr) || sink(flipped)
                    } else {
                        sink(expr)
                    }
                }
                _ => false,
            }
        };
        if rest < 1e-10 * scale {
            return refit(&[]);
        }
        if bank.rows() == 0 {
            return false;
        }
        response.iter_mut().for_each(|r| *r /= rest);
        if search.supports(&response, depth, &[], &mut refit) {
            return true;
        }
        let Some(model) = axes.get_or_init(|| AxisModel::new(&bank, &idx, dictionary.unary, d, n - q.cols())) else { return false };
        let anchors = model.anchors(&bank, &response);
        !anchors.is_empty()
            && (search.supports(&response, anchors.len(), &anchors, &mut refit)
                || (anchors.len() == 2 && search.supports(&response, 1, &anchors[1..], &mut refit)))
    })
}

fn agrees(pred: &[f64], y: &[f64]) -> bool {
    if pred.len() != y.len() || !all_finite(pred) {
        return false;
    }
    if pred.iter().zip(y).any(|(p, v)| p.is_sign_negative() != v.is_sign_negative() && *v != 0.) {
        return false;
    }
    let scale = max_abs(y);
    let actual: Vec<f64> = y.iter().map(|v| v / scale).collect();
    let spread = std(&actual);
    pred.iter().zip(&actual).all(|(p, a)| (p / scale - a).abs() <= 2e-10 * a.abs().min(spread) + 2e-12 * spread + 1e-14 * a.abs())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidTable {
    Shape,
    NonFinite,
}

impl fmt::Display for InvalidTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            InvalidTable::Shape => "expected a matrix with 1-10 inputs and one response vector",
            InvalidTable::NonFinite => "expected finite observations",
        })
    }
}

impl std::error::Error for InvalidTable {}

#[derive(Clone, Debug)]
struct Panel {
    x: Mat,
    y: Vec<f64>,
    symbols: Vec<Expr>,
    positive: Vec<bool>,
}

impl Panel {
    fn new(x: &Mat, y: &[f64]) -> Result<Option<Panel>, InvalidTable> {
        let (n, d) = x.shape();
        if !(1..=10).contains(&d) || y.len() != n {
            return Err(InvalidTable::Shape);
        }
        if !x.is_finite() || !all_finite(y) {
            return Err(InvalidTable::NonFinite);
        }
        if n < 24 || y.iter().all(|v| *v == y[0]) {
            return Ok(None);
        }
        let mut rows: Vec<usize> = if n > 80 { Generator::new(1).choice(n, 80, false) } else { (0..n).collect() };
        rows.sort_by(|&a, &b| x.row(a).partial_cmp(x.row(b)).expect("finite inputs"));
        rows.dedup_by(|later, first| x.row(*later) == x.row(*first));
        let axes: Vec<usize> = (0..d).filter(|&j| rows.iter().any(|&r| x[(r, j)] != x[(rows[0], j)])).collect();
        if rows.len() < 8 || axes.is_empty() {
            return Ok(None);
        }
        Ok(Some(Panel {
            x: Mat::from_fn(rows.len(), axes.len(), |t, j| x[(rows[t], axes[j])]),
            y: rows.iter().map(|&r| y[r]).collect(),
            symbols: axes.iter().map(|&j| Expr::sym(j)).collect(),
            positive: axes.iter().map(|&j| x.col_iter(j).all(|v| v >= 0.)).collect(),
        }))
    }
}

pub fn fit(x: &Mat, y: &[f64]) -> Result<Option<Expr>, InvalidTable> {
    let Some(panel) = Panel::new(x, y)? else { return Ok(None) };
    let columns = Columns::new(x);
    let mut found = None;
    proposals(&panel.x, &panel.y, &panel.symbols, &panel.positive, &mut |expr| {
        let hit = !expr.has_special() && agrees(&columns.eval(&expr), y);
        if hit {
            found = Some(expr);
        }
        hit
    });
    Ok(found)
}
