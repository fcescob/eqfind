use super::{DesignError, Family, Options, Plan, Problem, Result, gaussian, interval::I, nonnegative};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Budget {
    pub lower: f64,
    pub upper: Option<f64>,
    pub impossible: bool,
    pub converged: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Counts {
    pub counts: Vec<u64>,
    pub cost: f64,
}

impl Plan {
    pub fn round_up(&self, cost: &[f64]) -> Result<Counts> {
        if cost.len() != self.effort.len() || !cost.iter().all(|&c| c > 0. && c.is_finite()) {
            return Err(DesignError::Measurements);
        }
        let mut counts = Vec::with_capacity(cost.len());
        let mut price = 0.;
        for (&c, &e) in cost.iter().zip(&self.effort) {
            let mut n = (e / c).ceil();
            if c.mul_add(n, -e) < 0. {
                n += 1.;
            }
            if !nonnegative(n) || n >= (1_u64 << 53) as f64 {
                return Err(DesignError::Counts);
            }
            counts.push(n as u64);
            price = c.mul_add(n, price);
        }
        if !price.is_finite() {
            return Err(DesignError::Counts);
        }
        Ok(Counts { counts, cost: price })
    }
}

fn target(p: f64, upper: bool) -> f64 {
    let (mut lo, mut hi) = (0_f64, 80_f64);
    for _ in 0..110 {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            break;
        }
        if gaussian(mid, upper) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if upper { hi } else { lo }
}

pub fn budget_for_error(left: Family<'_>, right: Family<'_>, noise: &[f64], cost: &[f64], previous: &[f64], error: f64) -> Result<Budget> {
    if !(error > 0. && error <= 0.5) {
        return Err(DesignError::Target);
    }
    let problem = Problem::new(left, right, noise, cost, previous)?;
    let zero = Budget { lower: 0., upper: Some(0.), impossible: false, converged: true };
    if error == 0.5 {
        return Ok(zero);
    }
    let options = Options { absolute_gap: 0., ..Options::default() };
    let old = previous.iter().fold(I::default(), |s, &x| s + I::at(x));
    if !old.finite() {
        return Err(DesignError::Numerical);
    }
    let existing = if old.hi > 0. {
        let first = problem.run(0., options)?;
        if first.risk <= error {
            return Ok(zero);
        }
        first.lower
    } else {
        0.
    };
    let fresh = if old.hi == 0. { problem.run(1., options)? } else { Problem::new(left, right, noise, cost, &[])?.run(1., options)? };
    if fresh.impossible {
        return Ok(Budget { lower: 0., upper: None, impossible: true, converged: true });
    }
    let required = I::at(target(error, false)).div_positive(I::at(fresh.upper));
    let mut lower = (required * required - old).lo.max(0.);
    if !lower.is_finite() {
        return Err(DesignError::Numerical);
    }
    let mut rate = fresh.lower;
    if existing > 0. && old.hi > 0. {
        rate = rate.max(I::at(existing).div_positive(old.sqrt()).lo);
    }
    if rate == 0. {
        return Ok(Budget { lower, upper: None, impossible: false, converged: false });
    }
    let d = I::at(target(error, true));
    let deficit = d * d - I::at(existing) * existing;
    let mut upper = deficit.div_positive(I::at(rate)).div_positive(I::at(rate)).hi;
    if !upper.is_finite() || lower > upper {
        return Err(DesignError::Numerical);
    }
    let close = |a: f64, b: f64| b - a <= 1e-8 * b;
    if old.hi > 0. {
        for _ in 0..64 {
            if close(lower, upper) {
                break;
            }
            let mid = lower.midpoint(upper);
            let trial = problem.run(mid, options)?;
            if trial.risk <= error {
                upper = mid;
            } else if trial.risk_lower > error {
                lower = mid;
            } else {
                break;
            }
        }
    }
    Ok(Budget { lower, upper: Some(upper), impossible: false, converged: close(lower, upper) })
}
