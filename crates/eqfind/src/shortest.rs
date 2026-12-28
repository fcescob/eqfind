use eqfind_certify::{enclose, input_box, replay};
use eqfind_core::check::predict;
use eqfind_core::linalg::variance;
use eqfind_core::{Columns, Expr, Formula, Hypothesis, Kind, Mat};
use eqfind_parsimony::{Effort, Found, Law, Searcher, is_noise, score};

use crate::imitation::matched;
use crate::robust;
use crate::schedule::Schedule;

const METHOD: &str = "shortest";

pub(super) struct Shortest {
    pub formula: Formula,
    score: f64,
    pub settled: bool,
    noisy: bool,
    searcher: Searcher,
}

const PLAUSIBLE: f64 = 8.;
const NOISIEST: f64 = 0.03;
const FAINTEST: f64 = 1e-8;
const SAVING: f64 = 4.;

pub(super) struct Opening {
    searcher: Searcher,
    full: bool,
}

impl Opening {
    pub fn new(x: &Mat, y: &[f64], full: bool, schedule: Schedule) -> Option<Opening> {
        let effort = if full { Effort::default() } else { Effort::brief() };
        let threads = if schedule == Schedule::Concurrent { rayon::current_num_threads() } else { 1 };
        let searcher = Searcher::new(x, y, &Effort { threads, ..effort })?;
        Some(Opening { searcher, full })
    }

    pub fn at_once(&mut self, x: &Mat, y: &[f64]) -> Option<Formula> {
        Verdict::new(&self.searcher.at_once()?, x, y).filter(|v| v.sure).map(|v| v.formula)
    }

    pub fn follow(mut self, x: &Mat, y: &[f64]) -> Option<Shortest> {
        let v = Verdict::new(&self.searcher.look(), x, y)?;
        let settled = v.sure || !self.full && v.simple && v.length <= 30.;
        let mut law = Shortest { formula: v.formula, score: v.score, settled, noisy: v.noisy, searcher: self.searcher };
        if self.full && !law.settled && law.noisy {
            law.insist(x, y);
        }
        Some(law)
    }
}

pub(super) fn find(x: &Mat, y: &[f64], full: bool, schedule: Schedule) -> Option<Shortest> {
    Opening::new(x, y, full, schedule)?.follow(x, y)
}

struct Verdict {
    formula: Formula,
    score: f64,
    sure: bool,
    length: f64,
    simple: bool,
    left: f64,
    noisy: bool,
}

impl Verdict {
    fn new(found: &Found, x: &Mat, y: &[f64]) -> Option<Verdict> {
        if found.exact {
            let law = &found.laws[0].expression;
            if let Some(formula) = matched(law, METHOD, x, y)
                && replay(law, x, y, Some(24)) <= 1e-8
            {
                return Some(Verdict { formula, score: f64::NEG_INFINITY, sure: true, length: 0., simple: true, left: 0., noisy: false });
            }
        }
        let region = input_box(&robust::stress(x));
        let leading = found.laws.first()?.score;
        let near = found.laws.iter().take_while(|l| l.score <= leading + PLAUSIBLE);
        let at = near.clone().position(|l| enclose(&l.expression, &region, 24).is_some());
        let law = &found.laws[at.unwrap_or(0)];
        let mut formula = Formula::new(law.expression.clone(), x.cols(), METHOD, y.len());
        formula.kind = Kind::Approximate;
        formula.estimated_rmse = Some(law.mse.sqrt());
        let mass: f64 = near.clone().map(|l| (leading - l.score).exp()).sum();
        formula.posterior =
            near.map(|l| Hypothesis { expression: l.expression.clone(), method: METHOD.into(), probability: (leading - l.score).exp() / mass }).collect();

        let columns = x.columns();
        let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let cols = Columns::new(x);
        let spread = variance(y);
        let leaves_noise = |law: &Law| {
            let Some(pred) = predict(&law.expression, &cols) else { return false };
            is_noise(&columns, &y.iter().zip(pred).map(|(y, p)| y - p).collect::<Vec<f64>>())
        };
        let left = law.mse / spread;
        let length = if at.is_some() && left <= NOISIEST && leaves_noise(law) { law.cost } else { f64::INFINITY };
        let simple = !law.floats && found.null - law.score >= SAVING * law.cost;
        let noisy = found.laws.iter().take(8).any(|l| l.mse >= FAINTEST * spread && leaves_noise(l));
        Some(Verdict { formula, score: law.score, sure: found.sure && at == Some(0), length, simple, left, noisy })
    }
}

impl Shortest {
    fn insist(&mut self, x: &Mat, y: &[f64]) {
        if let Some(v) = Verdict::new(&self.searcher.dig(Effort::default().width, &[]), x, y) {
            self.settled = v.sure || if v.simple { v.length <= 45. } else { v.length <= 55. && v.left >= 1e-5 };
            (self.formula, self.score, self.noisy) = (v.formula, v.score, v.noisy);
        }
    }

    pub fn dig(&mut self, x: &Mat, y: &[f64], seeds: &[Expr]) {
        const WIDTH: usize = 10;
        if self.noisy {
            return;
        }
        if let Some(verdict) = Verdict::new(&self.searcher.dig(WIDTH, seeds), x, y)
            && verdict.score < self.score
        {
            (self.formula, self.score) = (verdict.formula, verdict.score);
        }
    }

    pub fn beats(&self, rival: &Expr, x: &Mat, y: &[f64]) -> bool {
        score(rival, x, y).is_none_or(|r| self.score < r.score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_core::linalg::std;
    use eqfind_npyrand::Generator;

    fn table(law: &str, n: usize, d: usize, noise: f64, seed: u64) -> (Mat, Vec<f64>) {
        let mut rng = Generator::new(seed);
        let x = Mat::from_vec(n, d, rng.uniform_vec(0.35, 1.85, n * d));
        let mut y = Columns::new(&x).eval(&parse(law).unwrap());
        let sd = noise * std(&y);
        y.iter_mut().for_each(|v| *v += rng.normal(0., sd));
        (x, y)
    }

    #[test]
    fn a_noisy_table_settles_on_the_law_that_made_it() {
        for (seed, law) in [(5, "x0 - 2*x1**2 - x2/3"), (6, "3*x0*sqrt(x1 + x2)/2"), (7, "exp(-x0*x1) + x2")] {
            let (x, y) = table(law, 64, 3, 0.02, seed);
            let found = find(&x, &y, true, Schedule::Sequential).unwrap();
            assert!(found.settled, "{law}: {}", found.formula.expression);
            let fresh = Mat::from_vec(40, 3, Generator::new(99).uniform_vec(0.3, 2., 120));
            let (p, t) = (Columns::new(&fresh).eval(&found.formula.expression), Columns::new(&fresh).eval(&parse(law).unwrap()));
            assert!(p.iter().zip(&t).all(|(p, t)| (p - t).abs() < 1e-9), "{law}: {}", found.formula.expression);
        }
    }

    #[test]
    fn a_wave_of_any_frequency_is_found_over_many_turns() {
        let mut rng = Generator::new(41);
        let x = Mat::from_vec(300, 3, rng.uniform_vec(-10., 10., 900));
        let law = parse("4.1*x2 + 4.26*sin(4.87*x0 + 0.7)").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        y.iter_mut().for_each(|v| *v += rng.normal(0., 0.2));
        let found = find(&x, &y, true, Schedule::Sequential).unwrap();
        let fresh = Mat::from_vec(200, 3, rng.uniform_vec(-10., 10., 600));
        let (p, t) = (Columns::new(&fresh).eval(&found.formula.expression), Columns::new(&fresh).eval(&law));
        let error = p.iter().zip(&t).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / 200.;
        assert!(error < 0.05_f64.powi(2), "{} {}", error.sqrt(), found.formula.expression);
    }

    #[test]
    fn unrelated_readings_settle_nothing() {
        let (x, _) = table("x0", 60, 3, 0., 21);
        let y = Generator::new(22).standard_normal_vec(60);
        assert!(!find(&x, &y, true, Schedule::Sequential).unwrap().settled);
    }
}
