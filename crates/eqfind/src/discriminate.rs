mod interval;
mod master;
mod oracle;
mod purchase;
#[cfg(test)]
mod tests;

use eqfind_linalg::{Mat, all_finite, max_abs};
use interval::I;
use oracle::Response;
pub use purchase::{Budget, Counts, budget_for_error};
use serde::Serialize;
use std::borrow::Cow;
use std::fmt;

#[derive(Clone, Copy, Debug)]
pub enum Family<'a> {
    Point(&'a [f64]),
    Hull(&'a [Vec<f64>]),
    Quadratic { center: &'a [f64], linear: &'a Mat, quadratic: &'a [Mat] },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DesignError {
    Family,
    Measurements,
    Budget,
    Target,
    Options,
    Counts,
    Numerical,
}

impl fmt::Display for DesignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Family => "invalid mean family: check dimensions, finite coefficients and nonempty hulls",
            Self::Measurements => "expected aligned settings, positive finite noise and prices, and nonnegative independent costs",
            Self::Budget => "budget must be finite and nonnegative",
            Self::Target => "target error must be in (0, 0.5]",
            Self::Options => "expected positive iteration limit and finite nonnegative tolerances",
            Self::Counts => "whole measurement count or purchase price outside representable range",
            Self::Numerical => "design arithmetic out of range or factorization failed; rescale the responses or costs",
        })
    }
}

impl std::error::Error for DesignError {}
type Result<T, E = DesignError> = std::result::Result<T, E>;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub max_atoms: usize,
    pub absolute_gap: f64,
    pub relative_gap: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self { max_atoms: 64, absolute_gap: 1e-10, relative_gap: 1e-8 }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Contrast {
    pub weights: Vec<f64>,
    pub origin: Vec<f64>,
    pub threshold: f64,
    pub left_max: f64,
    pub right_min: f64,
    pub deviation: f64,
}

impl Contrast {
    pub fn score(&self, means: &[f64]) -> Result<f64> {
        if means.len() != self.weights.len() {
            return Err(DesignError::Measurements);
        }
        let mut score = -self.threshold;
        for (i, &weight) in self.weights.iter().enumerate() {
            if weight != 0. {
                score = weight.mul_add(means[i] - self.origin[i], score);
            }
        }
        score.is_finite().then_some(score).ok_or(DesignError::Measurements)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Witness {
    pub left_parameter: Option<Vec<f64>>,
    pub right_parameter: Option<Vec<f64>>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub upper: f64,
    pub risk_lower: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub effort: Vec<f64>,
    pub lower: f64,
    pub upper: f64,
    pub gap: f64,
    pub risk: f64,
    pub risk_lower: f64,
    pub contrast: Option<Contrast>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub witness: Option<Witness>,
    pub converged: bool,
    pub impossible: bool,
    pub iterations: usize,
}

pub fn two(left: &[f64], right: &[f64], noise: &[f64], cost: &[f64], budget: f64) -> Result<Plan> {
    plan(Family::Point(left), Family::Point(right), noise, cost, &[], budget)
}

pub fn plan(left: Family<'_>, right: Family<'_>, noise: &[f64], cost: &[f64], previous: &[f64], budget: f64) -> Result<Plan> {
    plan_with(left, right, noise, cost, previous, budget, Options::default())
}

pub fn plan_with(left: Family<'_>, right: Family<'_>, noise: &[f64], cost: &[f64], previous: &[f64], budget: f64, options: Options) -> Result<Plan> {
    if options.max_atoms == 0 || !nonnegative(options.absolute_gap) || !nonnegative(options.relative_gap) {
        return Err(DesignError::Options);
    }
    Problem::new(left, right, noise, cost, previous)?.run(budget, options)
}

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.
}

struct Problem<'a> {
    left: Family<'a>,
    right: Family<'a>,
    scale: Vec<I>,
    previous: Cow<'a, [f64]>,
}

struct Atom {
    left: Response,
    right: Response,
    v: Vec<f64>,
}

struct Design {
    lower: f64,
    effort: Vec<f64>,
    contrast: Option<Contrast>,
}

fn spend(shares: &[f64], budget: f64) -> Vec<f64> {
    let total: f64 = shares.iter().sum();
    let mut effort = vec![0.; shares.len()];
    if total == 0. {
        return effort;
    }
    let mut remaining = budget;
    for (out, &share) in effort.iter_mut().zip(shares) {
        if share > 0. {
            *out = (budget * (share / total)).min(remaining);
            remaining = (I::at(remaining) - I::at(*out)).lo.max(0.);
        }
    }
    effort
}

impl<'a> Problem<'a> {
    fn new(left: Family<'a>, right: Family<'a>, noise: &[f64], cost: &[f64], previous: &'a [f64]) -> Result<Self> {
        let n = noise.len();
        if n == 0
            || n != cost.len()
            || (!previous.is_empty() && n != previous.len())
            || !noise.iter().chain(cost).all(|&x| x.is_finite() && x > 0.)
            || !previous.iter().all(|&x| nonnegative(x))
        {
            return Err(DesignError::Measurements);
        }
        left.validate(n)?;
        right.validate(n)?;
        let scale: Vec<_> = noise.iter().zip(cost).map(|(&s, &c)| I::at(c).sqrt() * s).collect();
        if scale.iter().any(|d| d.lo <= 0. || !d.finite()) {
            return Err(DesignError::Numerical);
        }
        let previous = if previous.is_empty() { Cow::Owned(vec![0.; n]) } else { Cow::Borrowed(previous) };
        Ok(Self { left, right, scale, previous })
    }

    fn atom(&self, left: Response, right: Response) -> Result<Atom> {
        let v: Vec<_> = self.scale.iter().enumerate().map(|(i, &s)| (right.values[i] - left.values[i]).mid() / s.mid()).collect();
        if !all_finite(&v) || !left.values.iter().chain(&right.values).all(|v| v.finite()) {
            return Err(DesignError::Numerical);
        }
        Ok(Atom { left, right, v })
    }

    fn upper(&self, budget: f64, mut difference: impl FnMut(usize) -> I) -> Result<(f64, bool)> {
        let mut old = I::default();
        let mut peak = 0_f64;
        for (i, &scale) in self.scale.iter().enumerate() {
            let v = difference(i).div_positive(scale);
            if !v.finite() {
                return Err(DesignError::Numerical);
            }
            peak = peak.max(v.magnitude());
            if self.previous[i] > 0. {
                old = old + I::at(v.magnitude()) * v.magnitude() * self.previous[i];
            }
        }
        let distance = (old + I::at(peak) * peak * budget).sqrt().hi;
        distance.is_finite().then_some((distance, peak == 0.)).ok_or(DesignError::Numerical)
    }

    fn separate(&self, budget: f64, candidate: master::Candidate) -> Result<(Design, Atom)> {
        let effort = spend(&candidate.shares, budget);
        let mut weights = candidate.w;
        let norm = max_abs(&weights);
        let mut variance = I::default();
        for (i, w) in weights.iter_mut().enumerate() {
            let total = I::at(self.previous[i]) + I::at(effort[i]);
            if total.lo == 0. || *w == 0. {
                *w = 0.;
                continue;
            }
            *w = (*w / norm) / self.scale[i].mid();
            let a = self.scale[i] * *w;
            variance = variance + (a * a).div_positive(total);
        }
        let deviation = variance.sqrt().hi;
        if !deviation.is_finite() || !all_finite(&weights) {
            return Err(DesignError::Numerical);
        }
        let origin = self.left.origin();
        let (left, neg_left) = self.left.minimize(origin, &weights, -1.)?;
        let (right, right_min) = self.right.minimize(origin, &weights, 1.)?;
        let left_max = -neg_left;
        let threshold = left_max.midpoint(right_min);
        let margin = (I::at(threshold) - I::at(left_max)).lo.min((I::at(right_min) - I::at(threshold)).lo);
        let lower = if margin > 0. && deviation > 0. { (I::at(margin) * 2.).div_positive(I::at(deviation)).lo.max(0.) } else { 0. };
        let contrast = (lower > 0.).then(|| Contrast { weights, origin: origin.to_vec(), threshold, left_max, right_min, deviation });
        Ok((Design { lower, effort, contrast }, self.atom(left, right)?))
    }

    fn run(&self, budget: f64, options: Options) -> Result<Plan> {
        if !nonnegative(budget) {
            return Err(DesignError::Budget);
        }
        let origin = self.left.origin();
        let mut atoms = vec![self.atom(self.left.initial(origin), self.right.initial(origin))?];
        let mut best = Design { lower: 0., effort: vec![0.; origin.len()], contrast: None };
        let mut upper = f64::INFINITY;
        let mut impossible = false;
        let mut masses = Vec::new();
        let converged = |lo: f64, hi: f64| hi - lo <= options.absolute_gap + options.relative_gap * hi;
        loop {
            let mut candidate = master::solve(&atoms, &self.previous, budget);
            let total = mass_sum(&candidate.mass)?;
            let (distance, common) = self.upper(budget, |i| {
                atoms.iter().zip(&candidate.mass).fold(I::default(), |s, (a, &m)| s + (a.right.values[i] - a.left.values[i]) * m).div_positive(total)
            })?;
            if distance < upper || common {
                upper = distance;
                impossible = common;
                masses = std::mem::take(&mut candidate.mass);
            }
            if upper == 0. {
                break;
            }
            let (design, entering) = self.separate(budget, candidate)?;
            if design.lower > best.lower || atoms.len() == 1 {
                best = design;
            }
            if (best.lower > 0. && converged(best.lower, upper)) || atoms.len() >= options.max_atoms || atoms.iter().any(|a| a.v == entering.v) {
                break;
            }
            atoms.push(entering);
        }
        if best.lower > upper {
            return Err(DesignError::Numerical);
        }
        let (left, actual_l) = self.mixture(self.left, &atoms, &masses, |a| &a.left)?;
        let (right, actual_r) = self.mixture(self.right, &atoms, &masses, |a| &a.right)?;
        let witness = if actual_l.parameter.is_some() || actual_r.parameter.is_some() {
            let (distance, _) = self.upper(budget, |i| actual_r.values[i] - actual_l.values[i])?;
            if distance < best.lower {
                return Err(DesignError::Numerical);
            }
            Some(Witness {
                left_parameter: actual_l.parameter,
                right_parameter: actual_r.parameter,
                left: means(&actual_l.values, origin)?,
                right: means(&actual_r.values, origin)?,
                upper: distance,
                risk_lower: gaussian(distance, false),
            })
        } else {
            None
        };
        Ok(Plan {
            effort: best.effort,
            lower: best.lower,
            upper,
            gap: upper - best.lower,
            risk: gaussian(best.lower, true),
            risk_lower: gaussian(upper, false),
            contrast: best.contrast,
            left,
            right,
            witness,
            impossible,
            converged: converged(best.lower, upper),
            iterations: atoms.len(),
        })
    }

    fn mixture(&self, family: Family<'_>, atoms: &[Atom], mass: &[f64], side: fn(&Atom) -> &Response) -> Result<(Vec<f64>, Response)> {
        let total = mass_sum(mass)?;
        let origin = self.left.origin();
        let values: Vec<_> =
            (0..origin.len()).map(|i| atoms.iter().zip(mass).fold(I::default(), |s, (a, &m)| s + side(a).values[i] * m).div_positive(total)).collect();
        let mean = means(&values, origin)?;
        let response = if let Family::Quadratic { linear, .. } = family {
            let x = (0..linear.cols())
                .map(|j| atoms.iter().zip(mass).map(|(a, &m)| m * side(a).parameter.as_ref().unwrap()[j]).sum::<f64>() / total.mid())
                .collect();
            family.at_parameter(origin, x)?
        } else {
            Response { values, parameter: None }
        };
        Ok((mean, response))
    }
}

fn means(values: &[I], origin: &[f64]) -> Result<Vec<f64>> {
    let y: Vec<_> = values.iter().zip(origin).map(|(&v, &a)| v.mid() + a).collect();
    all_finite(&y).then_some(y).ok_or(DesignError::Numerical)
}

fn mass_sum(mass: &[f64]) -> Result<I> {
    let total = mass.iter().fold(I::default(), |s, &x| s + I::at(x));
    if total.lo > 0. && total.finite() && mass.iter().all(|&x| nonnegative(x)) { Ok(total) } else { Err(DesignError::Numerical) }
}

fn gaussian(distance: f64, upper: bool) -> f64 {
    if distance == 0. {
        return 0.5;
    }
    let x = distance * 0.5;
    let density = 0.398_942_280_401_432_7 * (-0.5 * x * x).exp();
    let tail = if x < 1.5 {
        let mut term = x;
        let mut sum = term;
        for i in 1..64 {
            term *= x * x / (2 * i + 1) as f64;
            sum += term;
            if term <= sum * f64::EPSILON {
                break;
            }
        }
        0.5 - sum * density
    } else {
        let mut ratio = 0.;
        for j in (1..=256).rev() {
            ratio = j as f64 / (x + ratio);
        }
        density / (x + ratio)
    };
    let pad = (64. + x.min(40.).powi(2)) * f64::EPSILON * tail;
    if upper { (tail + pad).next_up().min(0.5) } else { (tail - pad).next_down().max(0.) }
}
