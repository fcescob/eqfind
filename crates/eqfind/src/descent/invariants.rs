mod log_phase;
mod pencil;
mod profile;
pub(crate) mod program;
mod root;
mod sparse;
mod transforms;

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{max_abs, median, ptp};
use eqfind_core::{Columns, Expr, Mat};
use profile::Profile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Inverse {
    Angle,
    Log,
    Quotient,
    Sparse,
}

struct Chart {
    values: Vec<f64>,
    outer: Expr,
    trend: Expr,
    scale: Expr,
    folded: bool,
    reliable: Vec<usize>,
    merit: f64,
}

impl Chart {
    fn restore(&self, expr: Expr) -> Expr {
        if self.folded {
            return (&self.trend + expr).powi(2);
        }
        let base = if self.trend.is_add() && self.outer != Expr::one() {
            Expr::sum(self.trend.add_args().iter().map(|t| &self.outer * t))
        } else {
            &self.outer * &self.trend
        };
        base + (&self.outer * &self.scale) * expr
    }

    fn prior(&self, raw: bool, kind: Inverse) -> f64 {
        if raw && kind == Inverse::Sparse {
            return f64::INFINITY;
        }
        if kind == Inverse::Log {
            let plateau = self.values.iter().filter(|v| (v.abs() - 1.).abs() < 0.1).count();
            return self.merit + plateau as f64 / self.values.len() as f64;
        }
        self.merit
    }
}

struct Attempt {
    kind: Inverse,
    index: usize,
    score: f64,
    confidence: f64,
}

fn eligible(chart: &Chart) -> [bool; 4] {
    let z = &chart.values;
    let size = max_abs(z);
    let bounded = size <= 1. + 1e-8 && size > 0.5 && ptp(z) > 0.2;
    let mut mags: Vec<_> = z.iter().map(|t| t.abs()).collect();
    let middle = median(&mags);
    let spread = size / middle.max(1e-300);
    let zero = mags.iter().filter(|t| **t < 1e-12).count();
    let low = *mags.select_nth_unstable_by(z.len() / 12, f64::total_cmp).1;
    let exponential =
        size > 1e4 * low || zero >= 5 || spread > 1e3 || ((0.25..=4.).contains(&middle) && (z.iter().all(|v| *v <= 1e-12) || z.iter().all(|v| *v >= -1e-12)));
    [bounded && !chart.folded, exponential && !chart.folded, zero < z.len() / 3 && size < 1e32, size < 1e32]
}

fn order(x: &Mat, y: &[f64], charts: &[Chart], learn: bool, full: bool, original: bool) -> Vec<Attempt> {
    let mut profile = (learn && (4..=7).contains(&x.cols())).then(|| Profile::new(x));
    let mut tasks = Vec::new();
    for (index, chart) in charts.iter().enumerate() {
        let possible = eligible(chart);
        let raw = original && index == 0;
        let p = profile.as_mut().map(|a| a.scores(y, chart, raw));
        for (i, kind) in [Inverse::Angle, Inverse::Log, Inverse::Quotient, Inverse::Sparse].into_iter().enumerate() {
            if !possible[i] {
                continue;
            }
            let score = chart.prior(raw, kind) + p.map_or(0., |p| profile::calibration()[i] * p[i]);
            tasks.push(Attempt { kind, index, score, confidence: p.map_or(1., |p| p[i]) });
        }
    }
    if let Some(t) = tasks
        .iter_mut()
        .filter(|t| t.kind == Inverse::Quotient)
        .max_by(|a, b| charts[a.index].merit.total_cmp(&charts[b.index].merit).then(b.index.cmp(&a.index)))
    {
        t.score = f64::INFINITY;
    }
    tasks.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut remaining = match (original, full) {
        (true, true) => [3, 4, 5, 4],
        (true, false) => [2, 2, 3, 2],
        (false, true) => [1, 2, 2, 3],
        (false, false) => [1, 1, 1, 2],
    };
    tasks.retain(|t| {
        let slots = &mut remaining[t.kind as usize];
        if *slots == 0 {
            return false;
        }
        *slots -= 1;
        t.kind != Inverse::Quotient || t.score.is_infinite() || t.confidence >= 1e-10 || profile::calibration()[t.kind as usize] == 0.
    });
    tasks
}

fn angle(x: &Mat, z: &[f64]) -> Option<Expr> {
    if let Some(law) = crate::invariant_wave::propose(x, z) {
        return Some(law);
    }
    let scale = if z.iter().all(|v| *v >= -1e-10) {
        1i64
    } else if z.iter().all(|v| *v <= 1e-10) {
        -1
    } else {
        return None;
    };
    let wave: Vec<_> = z.iter().map(|v| 1. - 2. * scale as f64 * v).collect();
    let inner = log_phase::propose(x, &wave).or_else(|| crate::invariant_wave::propose(x, &wave))?;
    Some(Expr::rat(scale.into(), 2) * (Expr::one() - inner))
}

pub(crate) fn propose(x: &Mat, y: &[f64], full: bool, learn: bool) -> Option<Expr> {
    let peak = max_abs(y);
    if !(96..=128).contains(&x.rows()) || !(2..=8).contains(&x.cols()) || !(1e-50..=1e308).contains(&peak) || max_abs(x.as_slice()) > 1e10 || ptp(y) == 0. {
        return None;
    }
    let charts = transforms::enumerate(x, y);
    decode(x, y, &charts, full, learn, true)
}

fn decode(x: &Mat, y: &[f64], charts: &[Chart], full: bool, learn: bool, original: bool) -> Option<Expr> {
    let queue = order(x, y, charts, learn, full, original);
    let cols = Columns::new(x);
    let floor = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
    let mut sparse = None;
    let mut fractions = None;
    for attempt in queue {
        let c = &charts[attempt.index];
        let panel;
        let target;
        let (input, z) = if c.reliable.is_empty() {
            (x, c.values.as_slice())
        } else {
            panel = x.select_rows(&c.reliable);
            target = c.reliable.iter().map(|&i| c.values[i]).collect::<Vec<_>>();
            (&panel, target.as_slice())
        };
        let inner = match attempt.kind {
            Inverse::Angle => angle(input, z),
            Inverse::Log => crate::invariant_exp::propose(input, z).or_else(|| sparse::inverse_log(input, z)),
            Inverse::Quotient => crate::invariant_ratio::propose(input, z).or_else(|| pencil::propose(input, z)).or_else(|| {
                if c.reliable.is_empty() {
                    fractions.get_or_insert_with(|| sparse::Fraction::new(&cols)).solve(&cols, z)
                } else {
                    let subset = Columns::new(input);
                    sparse::Fraction::new(&subset).solve(&subset, z)
                }
            }),
            Inverse::Sparse if c.reliable.is_empty() => {
                sparse.get_or_insert_with(|| sparse::Space::new(x)).solve(z).or_else(|| if original && attempt.index == 0 { root::propose(x, z) } else { None })
            }
            Inverse::Sparse => sparse::Space::new(input).solve(z),
        };
        let Some(inner) = inner else { continue };
        let expr = c.restore(inner);
        let Some(pred) = predict(&expr, &cols) else { continue };
        if pred.iter().zip(y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + 1e-12 * floor) && fvu(&pred, y).is_some_and(|e| e <= 1e-22) {
            return Some(expr);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn learns_a_useful_change_of_coordinates_not_just_the_largest_term() {
        let draw = |seed| Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(0.5, 5., 640));
        let x = draw(778);
        let test = Columns::new(&draw(392));
        for text in ["x2*x4+x1/(2.7+x0*x3+x2*exp(-x4))", "x2*x4+1.314*x2*x0**2+0.7*sin(x3)-x1", "x2+exp(1/(x0/x4+x1+exp(x3)/sqrt(x0+x3)+1.17*x2*sqrt(x0)/x4))"]
        {
            let truth = parse(text).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let law = propose(&x, &y, true, true).unwrap_or_else(|| panic!("missed {text}"));
            assert!(fvu(&test.eval(&law), &test.eval(&truth)).unwrap() < 1e-18, "{text} -> {law}");
        }
    }
}
