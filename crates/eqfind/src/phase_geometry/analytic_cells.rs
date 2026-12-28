use super::{Columns, Expr, Mat, all_finite, constant, dot, fvu, max_abs, median, norm, predict};

mod log_factors;
mod peel;
mod powers;
mod ramification;
mod sections;
#[cfg(test)]
mod tests;
mod translations;

const N: usize = 72;
type Trace = [f64; N];

#[derive(Clone, Copy)]
enum Chart {
    Direct,
    Reciprocal,
    Envelope(usize, i64),
}

impl Chart {
    fn value(self, row: &[f64], y: f64) -> f64 {
        match self {
            Self::Direct => y,
            Self::Reciprocal => y.recip(),
            Self::Envelope(j, sign) => {
                let a = sign as f64 * row[j];
                if a.abs() > 690. || !y.is_normal() { f64::NAN } else { y / a.exp() }
            }
        }
    }

    fn law(self, e: Expr) -> Expr {
        match self {
            Self::Direct => e,
            Self::Reciprocal => e.powi(-1),
            Self::Envelope(j, sign) => e * (sign * Expr::sym(j)).exp(),
        }
    }
}

struct Cell<'a> {
    x: &'a Mat,
    y: &'a [f64],
    chart: Chart,
    rows: [usize; N],
    target: Trace,
    floor: f64,
    cols: std::cell::OnceCell<Columns>,
}

impl<'a> Cell<'a> {
    fn new(x: &'a Mat, y: &'a [f64], chart: Chart) -> Option<Self> {
        let mut rows = [0; N];
        let mut target = [0.; N];
        let mut n = 0;
        let floor = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        for (i, &val) in y.iter().enumerate() {
            let z = chart.value(x.row(i), val);
            if z.is_finite() && z.abs() < 1e40 {
                rows[n] = i;
                target[n] = z;
                n += 1;
                if n == N {
                    break;
                }
            }
        }
        if n != N || max_abs(&target) < 1e-40 || target.iter().all(|&t| t == target[0]) {
            return None;
        }
        Some(Self { x, y, chart, rows, target, floor, cols: std::cell::OnceCell::new() })
    }

    fn axis(&self, j: usize) -> Trace {
        self.rows.map(|i| self.x[(i, j)])
    }

    fn replay(&self, expression: Expr) -> Option<Expr> {
        let law = self.chart.law(expression);
        let p = predict(&law, self.cols.get_or_init(|| Columns::new(self.x)))?;
        if !p.iter().zip(self.y).all(|(v, t)| (v - t).abs() <= 2e-12 * t.abs() + 2e-14 * self.floor) || fvu(&p, self.y)? > 1e-24 {
            return None;
        }
        Some(law)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=4).contains(&x.cols()) || y.len() < N || max_abs(x.as_slice()) > 1e8 {
        return None;
    }
    if !crate::ordinary_unit(y) {
        return tails(x, y);
    }
    if !(0..x.cols()).any(|j| {
        let (lo, hi) = x.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| (lo.min(t), hi.max(t)));
        hi > lo && lo.max(-hi) > 0.
    }) {
        return None;
    }
    let cell = Cell::new(x, y, Chart::Direct)?;
    powers::recover(&cell)
        .or_else(|| if y.contains(&0.) { None } else { powers::recover(&Cell::new(x, y, Chart::Reciprocal)?) })
        .or_else(|| log_factors::recover(&cell))
        .or_else(|| translations::recover(&cell))
        .or_else(|| sections::recover(&cell))
        .or_else(|| ramification::recover(&cell))
        .or_else(|| log_factors::bypass(&cell))
}

fn tails(x: &Mat, y: &[f64]) -> Option<Expr> {
    for j in 0..x.cols() {
        for sign in [1, -1] {
            let chart = Chart::Envelope(j, sign);
            let Some(cell) = Cell::new(x, y, chart) else { continue };
            let clock = cell.axis(j);
            if super::ptp(&clock) < 4. {
                continue;
            }
            if let Some(e) = powers::recover(&cell).or_else(|| sections::recover(&cell)) {
                return Some(e);
            }
        }
    }
    None
}
