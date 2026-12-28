use crate::robust::{Consensus, consensus};
use eqfind_core::Mat;
use eqfind_core::linalg::all_finite;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Design,
    Prior,
    Level,
    Budget,
    Observation,
    Impossible,
    Numerical,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Design => "expected finite predictions for at least two laws, nonnegative noise and positive prices on every setting",
            Self::Prior => "expected one positive finite mass per law",
            Self::Level => "alpha must lie strictly between zero and one",
            Self::Budget => "expected a finite nonnegative budget and target FVU",
            Self::Observation => "expected a pool row and a finite reading",
            Self::Impossible => "no law can produce this noiseless reading",
            Self::Numerical => "measurement contrast out of numerical range; rescale the responses and noise",
        })
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug)]
pub struct Choice {
    pub setting: usize,
    pub cost: f64,
    pub expected_drop: f64,
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub retained: Vec<usize>,
    pub probabilities: Vec<f64>,
    pub pool: Option<Consensus>,
    pub next: Option<Choice>,
}

pub struct Session<'a> {
    means: &'a Mat,
    noise: &'a [f64],
    cost: &'a [f64],
    cutoff: Vec<f64>,
    logp: Vec<f64>,
    scratch: Vec<f64>,
    retained: Vec<bool>,
}

fn normalize(values: &mut [f64]) -> Result<(), Error> {
    let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if peak == f64::NEG_INFINITY {
        return Err(Error::Impossible);
    }
    let center = values.iter().map(|t| (t - peak).exp()).sum::<f64>().ln();
    for t in values {
        *t = (*t - peak) - center;
    }
    Ok(())
}

fn scaled(a: f64, b: f64, sigma: f64) -> f64 {
    let gap = a - b;
    if gap.is_finite() { gap / sigma } else { a / sigma - b / sigma }
}

impl<'a> Session<'a> {
    pub fn new(means: &'a Mat, noise: &'a [f64], cost: &'a [f64], prior: &[f64], alpha: f64) -> Result<Self, Error> {
        let (n, m) = means.shape();
        if n == 0
            || m < 2
            || !means.is_finite()
            || noise.len() != n
            || cost.len() != n
            || !noise.iter().all(|v| v.is_finite() && *v >= 0.)
            || !cost.iter().all(|v| v.is_finite() && *v > 0.)
        {
            return Err(Error::Design);
        }
        if !(alpha > 0. && alpha < 1.) {
            return Err(Error::Level);
        }
        let mut logp = if prior.is_empty() {
            vec![0.; m]
        } else {
            if prior.len() != m || !all_finite(prior) || prior.iter().any(|&v| v <= 0.) {
                return Err(Error::Prior);
            }
            prior.iter().map(|p| p.ln()).collect()
        };
        normalize(&mut logp)?;
        let cutoff = logp.iter().map(|v| v + alpha.ln()).collect();
        Ok(Self { means, noise, cost, cutoff, logp, scratch: vec![0.; m], retained: vec![true; m] })
    }

    pub fn observe(&mut self, setting: usize, value: f64) -> Result<(), Error> {
        if setting >= self.means.rows() || !value.is_finite() {
            return Err(Error::Observation);
        }
        let row = self.means.row(setting);
        let sd = self.noise[setting];
        let next = &mut self.scratch;
        next.copy_from_slice(&self.logp);
        if sd == 0. {
            for (p, &mu) in next.iter_mut().zip(row) {
                if mu != value {
                    *p = f64::NEG_INFINITY;
                }
            }
        } else {
            let anchor = (0..row.len())
                .filter(|&i| next[i].is_finite())
                .min_by(|&i, &j| (row[i] - value).abs().total_cmp(&(row[j] - value).abs()))
                .ok_or(Error::Impossible)?;
            let m = row[anchor];
            for (p, &mu) in next.iter_mut().zip(row) {
                if *p == f64::NEG_INFINITY || mu == m {
                    continue;
                }
                let a = scaled(mu, m, sd);
                let b = 0.5 * scaled(mu, value, sd) + 0.5 * scaled(m, value, sd);
                *p -= a * b;
                if !p.is_finite() {
                    return Err(Error::Numerical);
                }
            }
        }
        normalize(next)?;
        for ((live, &p), &limit) in self.retained.iter_mut().zip(next.iter()).zip(&self.cutoff) {
            *live &= p >= limit;
        }
        std::mem::swap(&mut self.logp, next);
        Ok(())
    }

    fn acquire(&self, live: &[usize], budget: f64) -> Option<Choice> {
        let mut lp: Vec<_> = live.iter().map(|&i| self.logp[i]).collect();
        normalize(&mut lp).ok()?;
        for p in &mut lp {
            *p = (0.5 * *p).exp();
        }
        let mut best = None;
        let mut highest = f64::NEG_INFINITY;
        for (setting, row) in self.means.row_iter().enumerate() {
            let cost = self.cost[setting];
            if cost > budget {
                continue;
            }
            let sd = self.noise[setting];
            let mut drop = 0.;
            for (i, &j) in live.iter().enumerate() {
                for (k, &l) in live[..i].iter().enumerate() {
                    if row[j] == row[l] {
                        continue;
                    }
                    let change = if sd == 0. {
                        1.
                    } else {
                        let d = scaled(row[j], row[l], sd);
                        -(-0.125 * d * d).exp_m1()
                    };
                    drop += lp[i] * lp[k] * change;
                }
            }
            let score = drop.ln() - cost.ln();
            if score > highest {
                highest = score;
                best = Some(Choice { setting, cost, expected_drop: drop });
            }
        }
        best
    }

    pub fn decide(&self, budget: f64, target_fvu: Option<f64>) -> Result<Decision, Error> {
        if !budget.is_finite() || budget < 0. || target_fvu.is_some_and(|v| !v.is_finite() || v < 0.) {
            return Err(Error::Budget);
        }
        let retained: Vec<_> = (0..self.logp.len()).filter(|&i| self.retained[i]).collect();
        let probabilities = self.logp.iter().map(|v| v.exp()).collect();
        let pool = if retained.len() == self.logp.len() {
            consensus(self.means)
        } else if retained.is_empty() {
            None
        } else {
            consensus(&self.means.select_cols(&retained)).map(|mut c| {
                c.member = retained[c.member];
                let mut weights = vec![0.; self.logp.len()];
                for (&i, &w) in retained.iter().zip(&c.weights) {
                    weights[i] = w;
                }
                c.weights = weights;
                c
            })
        };
        let stop = retained.len() < 2 || target_fvu.is_some_and(|v| pool.as_ref().is_some_and(|c| c.upper_fvu <= v));
        let next = if stop { None } else { self.acquire(&retained, budget) };
        Ok(Decision { retained, probabilities, pool, next })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pricing_replicates_and_irreversible_elimination() {
        let x = Mat::from_rows(&[[0., 1., 1.], [2., 2., -3.], [4., 5., 5.]]);
        let mut s = Session::new(&x, &[1., 0., 1.], &[1., 2., 0.25], &[], 0.05).unwrap();
        assert_eq!(s.decide(1., None).unwrap().next.unwrap().setting, 2);
        assert_eq!(s.decide(2., None).unwrap().next.unwrap().setting, 1);
        assert_eq!(s.observe(1, 42.), Err(Error::Impossible));
        assert_eq!(s.decide(2., None).unwrap().retained, [0, 1, 2]);
        s.observe(1, 2.).unwrap();
        assert_eq!(s.decide(1., None).unwrap().retained, [0, 1]);
        for _ in 0..10 {
            s.observe(0, 0.).unwrap();
        }
        let d = s.decide(1., None).unwrap();
        assert_eq!(d.retained, [0]);
        assert_eq!(d.pool.unwrap().weights, [1., 0., 0.]);
        assert!(d.next.is_none());
        s.observe(0, 20.).unwrap();
        assert!(s.decide(1., None).unwrap().retained.is_empty());
    }

    #[test]
    fn log_masses_can_recover_after_underflow_but_rejections_stand() {
        let x = Mat::from_rows(&[[0., 100.], [1., 101.]]);
        let mut s = Session::new(&x, &[1.; 2], &[1.; 2], &[1., 2.], 0.05).unwrap();
        s.observe(0, 0.).unwrap();
        assert_eq!(s.decide(1., None).unwrap().probabilities[1], 0.);
        s.observe(0, 100.).unwrap();
        let d = s.decide(1., None).unwrap();
        assert!((d.probabilities[1] - 2. / 3.).abs() < 1e-12);
        assert_eq!(d.retained, [0]);
    }

    #[test]
    fn identical_settings_and_small_contrasts_do_not_fake_a_decision() {
        let x = Mat::from_rows(&[[1., 1.], [0., 1e-10]]);
        let s = Session::new(&x, &[0., 1.], &[1., 2.], &[], 0.01).unwrap();
        assert!(s.decide(1., None).unwrap().next.is_none());
        let gain = s.decide(2., None).unwrap().next.unwrap().expected_drop;
        assert!((gain / 6.25e-22 - 1.).abs() < 1e-12);
        assert!(s.decide(2., Some(1e-15)).unwrap().next.is_none());
    }
}
