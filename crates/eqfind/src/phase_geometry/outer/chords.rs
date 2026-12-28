use super::super::PI;
use super::{Expr, Mat, ONE, Panel, Word, analytic::Op, axpy, finish, max_abs, median, ptp, solve};

#[derive(Clone, Copy)]
struct Term {
    word: Word,
    axis: usize,
    first: Op,
    second: Option<Op>,
}

impl Term {
    fn at(self, x: &[f64]) -> f64 {
        let t = self.first.value(x[self.axis]);
        self.word.value(x) * self.second.map_or(t, |op| op.value(t))
    }

    fn expr(self) -> Expr {
        let t = self.first.apply(Expr::sym(self.axis));
        self.word.expr()
            * match self.second {
                Some(op) => op.apply(t),
                None => t,
            }
    }
}

struct Point {
    term: Term,
    origin: f64,
    difference: [f64; 3],
}

fn dictionary(panel: &Panel<'_>, rows: [usize; 4]) -> Vec<Point> {
    use Op::*;
    let mut terms = Vec::new();
    let mut push = |term: Term| {
        let [a, b, c, d] = rows.map(|i| term.at(panel.x.row(i)));
        let difference = [b - a, c - a, d - a];
        if difference.iter().all(|u| u.is_finite()) && max_abs(&difference) > 1e-8 * a.abs() {
            terms.push(Point { term, origin: a, difference });
        }
    };
    for axis in 0..panel.x.cols() {
        for first in [Power(1), Power(2), Power(-1), Sin, Cos, Tan, Exp, Log, Root, Atan] {
            let t = Term { word: ONE, axis, first, second: None };
            for second in [Exp, Sin, Cos, Log, Root, Atan] {
                if !matches!(first, Power(1)) {
                    push(Term { second: Some(second), ..t });
                }
            }
            for &word in &panel.weights {
                if word.under.is_some() {
                    continue;
                }
                push(Term { word, ..t });
                if !matches!(first, Power(_) | Exp) {
                    push(Term { word, second: Some(Power(-1)), ..t });
                }
            }
        }
    }
    terms
}

fn refine(x: &Mat, y: &[f64], f: Term, g: Term, mut coeff: [f64; 3]) -> Option<Expr> {
    let mut a = Mat::zeros(x.rows(), 3);
    let mut e = vec![0.; x.rows()];
    for _ in 0..4 {
        for (i, r) in x.row_iter().enumerate() {
            let (u, v) = (f.at(r), g.at(r));
            let (s, c) = (coeff[0] * u + coeff[1] * v + coeff[2]).sin_cos();
            e[i] = c - y[i];
            if !e[i].is_finite() || e[i].abs() > 1e-5 {
                return None;
            }
            a.row_mut(i).copy_from_slice(&[s * u, s * v, s]);
        }
        let step = solve(&mut a, &e)?;
        axpy(1., &step, &mut coeff);
        if max_abs(&step) < 1e-15 {
            break;
        }
    }
    coeff[2] -= 2. * PI * (coeff[2] / (2. * PI)).round();
    let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    finish(x, y, size, |num| {
        let phase = num(coeff[0]) * f.expr() + num(coeff[1]) * g.expr();
        if coeff[2].abs() < 1e-13 { phase.cos() } else { (phase + num(coeff[2])).cos() }
    })
}

pub(super) fn recover(panel: &Panel<'_>, y: &[f64]) -> Option<Expr> {
    let peak = max_abs(y);
    if !(0.96..=1.).contains(&peak) || ptp(y) < 0.2 || panel.x.cols() > 6 {
        return None;
    }
    let mut order: Vec<_> = (0..y.len()).collect();
    order.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
    let rows = [1, 3, 5, 7].map(|j| order[j * order.len() / 8]);
    let dictionary = dictionary(panel, rows);
    let mut keys = Vec::with_capacity(dictionary.len());
    for shift in [0., PI] {
        let distance = rows.map(|i| y[i].acos() - shift);
        for mask in 0..8 {
            let z: [f64; 3] = std::array::from_fn(|i| distance[i + 1] * if mask & (1 << i) == 0 { 1. } else { -1. } - distance[0]);
            let k = (0..3).max_by(|&i, &j| z[i].abs().total_cmp(&z[j].abs()))?;
            if z[k] == 0. {
                continue;
            }
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            keys.clear();
            for (p, point) in dictionary.iter().enumerate() {
                let a = point.difference;
                let u = a[i] * z[k] - a[k] * z[i];
                let v = a[j] * z[k] - a[k] * z[j];
                let h = if u.abs() > v.abs() { v / u } else { 2. - u / v };
                if h.is_finite() {
                    keys.push((h, p));
                }
            }
            keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for pair in keys.windows(2) {
                if pair[1].0 - pair[0].0 > 1e-9 {
                    continue;
                }
                let (f, g) = (&dictionary[pair[0].1], &dictionary[pair[1].1]);
                let (a, b) = (f.difference, g.difference);
                let area = |i: usize, j: usize| a[i] * b[j] - a[j] * b[i];
                let (u, v) = [(0, 1), (0, 2), (1, 2)].into_iter().max_by(|&(i, j), &(k, l)| area(i, j).abs().total_cmp(&area(k, l).abs()))?;
                let det = area(u, v);
                if det.abs() < 1e-8 * max_abs(&a) * max_abs(&b) {
                    continue;
                }
                let p = (z[u] * b[v] - z[v] * b[u]) / det;
                let q = (a[u] * z[v] - a[v] * z[u]) / det;
                let c = shift + distance[0] - p * f.origin - q * g.origin;
                if (0..3).any(|l| (p * a[l] + q * b[l] - z[l]).abs() > 1e-7) {
                    continue;
                }
                if let Some(law) = refine(panel.x, y, f.term, g.term, [p, q, c]) {
                    return Some(law);
                }
            }
        }
    }
    None
}
