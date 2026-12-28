use std::cmp::Ordering;
use std::sync::{Arc, LazyLock};

use eqfind_core::Expr;
use eqfind_core::linalg::{all_finite, dot, max_abs, mean, ptp, std};

use crate::support::{all_nonzero, amax, amin, norm, py_max, round_places};

pub(crate) static HOLE: LazyLock<Expr> = LazyLock::new(|| Expr::symbol("_child"));

#[derive(Clone, Debug)]
pub(crate) struct Demand {
    pub(crate) target: Arc<[f64]>,
    pub(crate) frame: Expr,
    pub(crate) route: Vec<&'static str>,
    pub(crate) axes: Vec<usize>,
    pub(crate) score: f64,
}

impl Demand {
    pub(crate) fn lift(&self, expr: &Expr, symbols: &[Expr]) -> Expr {
        let moved = self.axes.iter().enumerate().any(|(j, &i)| i != j);
        if moved {
            let bound: Vec<Expr> = self.axes.iter().map(|&i| symbols[i].clone()).collect();
            self.frame.subs(&HOLE, &expr.substitute_inputs(&bound))
        } else {
            self.frame.subs(&HOLE, expr)
        }
    }

    pub(crate) fn child(&self, target: Vec<f64>, link: &Expr, op: &'static str, score: f64) -> Demand {
        let mut route = self.route.clone();
        route.push(op);
        Demand { target: target.into(), frame: self.frame.subs(&HOLE, link), route, axes: self.axes.clone(), score }
    }

    pub(crate) fn rescored(&self, score: f64) -> Demand {
        Demand { score, ..self.clone() }
    }

    pub(crate) fn periodic(&self) -> bool {
        let peak = max_abs(&self.target);
        (0.92..=1.00000001).contains(&peak) && std(&self.target) > 0.12
    }
}

pub(crate) fn by_score(goals: &mut [Demand]) {
    goals.sort_by(|a, b| (-a.score).partial_cmp(&(-b.score)).unwrap_or(Ordering::Equal));
}

pub(crate) fn charts(node: &Demand) -> Vec<Demand> {
    let mut out = vec![node.clone()];
    if matches!(node.route.last(), Some(&("log" | "-log" | "sqrt" | "exp" | "invroot" | "inv"))) {
        return out;
    }
    let z = &node.target;
    let (lo, hi) = (amin(z), amax(z));
    let peak = py_max(lo.abs(), hi.abs());
    let penalty = node.score - 0.35;
    let hole: &Expr = &HOLE;
    let map = |f: &dyn Fn(f64) -> f64| -> Vec<f64> { z.iter().map(|&v| f(v)).collect() };
    if peak < 36. && hi - lo > 0.12 {
        out.push(node.child(map(&f64::exp), &hole.log(), "log", penalty));
        out.push(node.child(map(&|v| (-v).exp()), &-hole.log(), "-log", penalty - 0.2));
    }
    if lo >= 0. || hi <= 0. {
        let positive = lo >= 0.;
        let sign = if positive { 1. } else { -1. };
        let signed = |e: Expr| if positive { e } else { -e };
        out.push(node.child(map(&|v| v * v), &signed(hole.sqrt()), "sqrt", penalty + 0.1));
        if all_nonzero(z) {
            out.push(node.child(map(&|v| (sign * v).ln()), &signed(hole.exp()), "exp", penalty));
            out.push(node.child(map(&|v| 1. / (v * v)), &signed(hole.powr(-1, 2)), "invroot", penalty - 0.25));
        }
    }
    if all_nonzero(z) {
        out.push(node.child(map(&|v| 1. / v), &hole.recip(), "inv", penalty - 0.25));
    }
    out
}

pub(crate) fn valid(t: &[f64]) -> bool {
    if !all_finite(t) {
        return false;
    }
    let peak = max_abs(t);
    1e-100 < peak && peak < 1e100 && ptp(t) > 1e-11 * peak
}

pub(crate) fn simple_coefficients(c: &[f64]) -> Vec<Vec<f64>> {
    let a: Vec<f64> = c.iter().map(|v| v.round_ties_even()).collect();
    let integer: Vec<bool> = a.iter().zip(c).map(|(a, c)| (a - c).abs() < 0.105 && *a != 0. && a.abs() <= 12.).collect();
    let mut out = vec![a.iter().zip(&integer).map(|(a, keep)| if *keep { *a } else { 0. }).collect::<Vec<f64>>()];
    let rounded: Vec<f64> = (0..c.len()).map(|i| if integer[i] { a[i] } else { round_places(c[i], 2) }).collect();
    if (0..c.len()).any(|i| !integer[i] && rounded[i] != 0. && c[i].abs() < 30.) {
        out.push((0..c.len()).map(|i| if c[i].abs() < 30. { rounded[i] } else { 0. }).collect());
    }
    out
}

pub(crate) fn grade(t: &[f64]) -> f64 {
    let peak = max_abs(t);
    let a: Vec<f64> = t.iter().map(|v| v / peak).collect();
    let spread = std(&a);
    let mut reward = 0.;
    if peak <= 1. + 1e-9 && peak > 0.96 && spread > 0.15 {
        reward += 3.;
    }
    if amin(&a) >= 0. || amax(&a) <= 0. {
        reward += 0.5;
    }
    reward - 2. * py_max(0., 0.16 - spread) / 0.16
}

pub(crate) fn diverse(goals: impl IntoIterator<Item = Demand>, width: usize) -> Vec<Demand> {
    let mut kept: Vec<Demand> = Vec::new();
    let mut directions: Vec<Vec<f64>> = Vec::new();
    for g in goals {
        let peak = max_abs(&g.target);
        let mut z: Vec<f64> = g.target.iter().map(|v| v / peak).collect();
        let center = mean(&z);
        z.iter_mut().for_each(|v| *v -= center);
        let size = norm(&z);
        z.iter_mut().for_each(|v| *v /= size);
        if directions.iter().any(|q| dot(q, &z).abs() > 0.99999999) {
            continue;
        }
        kept.push(g);
        directions.push(z);
        if kept.len() >= width {
            break;
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demand(target: &[f64], route: &[&'static str]) -> Demand {
        Demand { target: target.into(), frame: HOLE.clone(), route: route.to_vec(), axes: vec![0], score: 1. }
    }

    #[test]
    fn charts_follow_the_sign_and_range_of_the_target() {
        let routes =
            |t: &[f64], route: &[&'static str]| -> Vec<&'static str> { charts(&demand(t, route)).iter().skip(1).map(|c| *c.route.last().unwrap()).collect() };
        assert_eq!(routes(&[0.5, 1., 2.], &[]), ["log", "-log", "sqrt", "exp", "invroot", "inv"]);
        assert_eq!(routes(&[-0.5, 1., 2.], &[]), ["log", "-log", "inv"]);
        assert_eq!(routes(&[0., 1., 2.], &[]), ["log", "-log", "sqrt"]);
        assert_eq!(routes(&[40., 50.], &["cone"]), ["sqrt", "exp", "invroot", "inv"]);
        assert!(routes(&[0.5, 1., 2.], &["subtract", "inv"]).is_empty());
        let negative = charts(&demand(&[-4., -1.], &[]));
        assert_eq!(negative[3].frame, -HOLE.sqrt());
        assert_eq!(&negative[3].target[..], [16., 1.]);
        assert_eq!(negative[4].frame, -HOLE.exp());
        assert_eq!(&negative[4].target[..], [4f64.ln(), 0.]);
    }

    #[test]
    fn lifting_rebinds_panel_inputs_simultaneously() {
        let s = Expr::inputs(3);
        let goal = Demand { target: [1., 2.].as_slice().into(), frame: &*HOLE + &s[0], route: vec![], axes: vec![2, 0], score: 0. };
        assert_eq!(goal.lift(&(&s[0] * &s[1].powi(2)), &s), &s[2] * &s[0].powi(2) + &s[0]);
    }
}
