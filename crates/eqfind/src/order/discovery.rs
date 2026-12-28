use std::cell::OnceCell;

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::max_abs;
use eqfind_core::{Columns, Expr, Mat};

use super::{Order, links, partners};

const PANEL: usize = 128;
const MAX_FITS: usize = 96;
const MAX_CONES: usize = 8192;

#[derive(Clone, Copy)]
enum Atom {
    Variable(usize),
    Square(usize),
    Cube(usize),
    Inverse(usize),
    Absolute(usize),
    Root(usize),
    Exp(usize),
    Product(usize, usize),
    Ratio(usize, usize),
}

impl Atom {
    fn value(self, x: &Mat, i: usize) -> f64 {
        match self {
            Self::Variable(j) => x[(i, j)],
            Self::Square(j) => x[(i, j)].powi(2),
            Self::Cube(j) => x[(i, j)].powi(3),
            Self::Inverse(j) => x[(i, j)].recip(),
            Self::Absolute(j) => x[(i, j)].abs(),
            Self::Root(j) => x[(i, j)].abs().sqrt(),
            Self::Exp(j) => x[(i, j)].exp(),
            Self::Product(j, k) => x[(i, j)] * x[(i, k)],
            Self::Ratio(j, k) => x[(i, j)] / x[(i, k)],
        }
    }

    fn expression(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::Variable(j) => x(j),
            Self::Square(j) => x(j).powi(2),
            Self::Cube(j) => x(j).powi(3),
            Self::Inverse(j) => x(j).recip(),
            Self::Absolute(j) => x(j).abs(),
            Self::Root(j) => x(j).abs().sqrt(),
            Self::Exp(j) => x(j).exp(),
            Self::Product(j, k) => x(j) * x(k),
            Self::Ratio(j, k) => x(j) / x(k),
        }
    }
}

pub(super) struct Feature {
    atom: Atom,
    pub(super) log: bool,
    positive: bool,
    pub values: Vec<f64>,
    pub min: usize,
    pub max: usize,
}

impl Feature {
    fn new(atom: Atom, log: bool, x: &Mat, rows: &[usize]) -> Option<Self> {
        let mut values = Vec::with_capacity(rows.len());
        let (mut min, mut max) = (0, 0);
        let mut positive = true;
        for (i, &row) in rows.iter().enumerate() {
            let raw = atom.value(x, row);
            positive &= raw > 0.;
            let z = if log { raw.abs().ln() } else { raw };
            if !z.is_finite() {
                return None;
            }
            values.push(z);
            if z < values[min] {
                min = i;
            }
            if z > values[max] {
                max = i;
            }
        }
        if min == max || !(values[max] - values[min]).is_finite() {
            return None;
        }
        Some(Self { atom, log, positive, values, min, max })
    }

    fn base(&self) -> Expr {
        let raw = self.atom.expression();
        if self.positive { raw } else { raw.abs() }
    }

    pub(super) fn expression(&self) -> Expr {
        if self.log { self.base().log() } else { self.atom.expression() }
    }

    pub(super) fn factor(&self, slope: Expr) -> Expr {
        if self.log { self.base().pow(&slope) } else { (slope * self.atom.expression()).exp() }
    }
}

fn bank(x: &Mat, rows: &[usize]) -> Vec<Feature> {
    use Atom::*;
    let mut bank = Vec::new();
    let mut axes = Vec::new();
    for j in 0..x.cols() {
        if let Some(raw) = Feature::new(Variable(j), false, x, rows) {
            axes.push(j);
            bank.push(raw);
        }
    }
    for &j in &axes {
        for atom in [Square(j), Inverse(j), Cube(j)] {
            bank.extend(Feature::new(atom, false, x, rows));
        }
        bank.extend(Feature::new(Variable(j), true, x, rows));
    }
    for log in [false, true] {
        for (i, &j) in axes.iter().enumerate() {
            for &k in &axes[..i] {
                bank.extend(Feature::new(Product(j, k), log, x, rows));
                bank.extend(Feature::new(Ratio(j, k), log, x, rows));
                if !log {
                    bank.extend(Feature::new(Ratio(k, j), false, x, rows));
                }
            }
        }
    }
    for &j in &axes {
        if rows.iter().any(|&i| x[(i, j)] < 0.) && rows.iter().any(|&i| x[(i, j)] > 0.) {
            bank.extend(Feature::new(Absolute(j), false, x, rows));
        }
        bank.extend(Feature::new(Root(j), false, x, rows));
        bank.extend(Feature::new(Exp(j), false, x, rows));
    }
    bank
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=10).contains(&x.cols()) || x.rows() != y.len() || y.len() < 16 || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let rows: Vec<_>;
    let sampled: Vec<_>;
    let sample = if y.len() <= PANEL {
        rows = (0..y.len()).collect();
        y
    } else {
        let lo = (0..y.len()).min_by(|&a, &b| y[a].total_cmp(&y[b]))?;
        let hi = (0..y.len()).max_by(|&a, &b| y[a].total_cmp(&y[b]))?;
        let mut indices: Vec<_> = (0..PANEL - 2).map(|i| i * (y.len() - 1) / (PANEL - 3)).collect();
        for i in [lo, hi] {
            if !indices.contains(&i) {
                indices.push(i);
            }
        }
        rows = indices;
        sampled = rows.iter().map(|&i| y[i]).collect();
        &sampled
    };
    let order = Order::new(sample, 64. * f64::EPSILON * max_abs(sample))?;
    let span = sample[order.sorted[sample.len() - 1]] - sample[order.sorted[0]];
    if order.bits == 0 || !span.is_finite() {
        return None;
    }
    let cols = OnceCell::new();
    let verify = |candidate: &Expr| {
        predict(candidate, cols.get_or_init(|| Columns::new(x)))
            .is_some_and(|p| p.iter().zip(y).all(|(p, t)| (p - t).abs() <= 2e-12 * (t.abs() + 0.01 * span)) && fvu(&p, y).is_some_and(|e| e < 1e-23))
    };
    let bank = bank(x, &rows);
    let mut masks = Vec::with_capacity(bank.len());
    let mut fits = 0;
    for f in &bank {
        let signs = order.masks(&f.values)?;
        masks.push(signs);
        if (signs[0] == 0 && order.respects(|lo, hi| f.values[lo] < f.values[hi])) || (signs[1] == 0 && order.respects(|lo, hi| f.values[lo] > f.values[hi])) {
            if let Some(e) = links::fit(&order, f, None, &verify) {
                return Some(e);
            }
            fits += 1;
            if fits == MAX_FITS {
                return None;
            }
        }
    }
    let mut tried = vec![usize::MAX; bank.len()];
    let mut cones = 0;
    let sign = |i: usize| if i.is_multiple_of(2) { 1. } else { -1. };
    partners(&masks, order.bits, |i, j| {
        let (a, b) = (i / 2, j / 2);
        if tried[b] == a {
            return None;
        }
        cones += 1;
        if cones > MAX_CONES || fits == MAX_FITS {
            return Some(None);
        }
        let (u, v) = (&bank[a], &bank[b]);
        order.oriented(&u.values, sign(i), &v.values, sign(j))?;
        tried[b] = a;
        fits += 1;
        links::fit(&order, u, Some(v), &verify).map(Some)
    })
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64) -> Mat {
        let mut rng = Generator::new(seed);
        Mat::from_vec(96, 4, rng.uniform_vec(0.5, 2., 96 * 4))
    }

    #[test]
    fn unknown_scales_offsets_and_negative_directions_extrapolate() {
        let x = panel(14);
        let test = panel(814);
        let laws: [fn(&[f64]) -> f64; 7] = [
            |r| 0.7 - 1.25 * (7. + r[0] * r[1] - 1.5 * r[2] / r[3]).ln(),
            |r| 2. - 0.75 * (0.6 * r[0] - 0.8 * r[1]).exp(),
            |r| 1.1 + (0.6 * r[0] - 0.8 * r[1]).powi(3),
            |r| 1. / (3. + r[0] - r[1]) - 0.4,
            |r| 1.5 * r[0].powf(-0.74) * r[1].powf(1.25) - 0.75,
            |r| 1.7 - (2. + r[0].powi(2) - r[1]).sqrt(),
            |r| {
                let t = r[2] - 1.2 * r[3];
                t.signum() * t.abs().sqrt() + 0.3
            },
        ];
        let cols = Columns::new(&test);
        for (i, law) in laws.into_iter().enumerate() {
            let y: Vec<_> = x.row_iter().map(law).collect();
            let model = propose(&x, &y).unwrap_or_else(|| panic!("no model for link {i}"));
            let truth: Vec<_> = test.row_iter().map(law).collect();
            let p = predict(&model, &cols).unwrap();
            assert!(fvu(&p, &truth).unwrap() < 1e-20, "link {i}: {model:?}");
        }
    }

    #[test]
    fn invalid_features_do_not_poison_survivors_and_every_row_is_checked() {
        let x = Mat::from_fn(170, 3, |i, j| match j {
            0 => 0.,
            1 => (i % 7) as f64 - 3.,
            _ => (i % 11) as f64 - 5.,
        });
        let mut y: Vec<_> = x.row_iter().map(|r| (0.25 * r[1] - 0.5 * r[2]).exp()).collect();
        let model = propose(&x, &y).unwrap();
        assert!(fvu(&Columns::new(&x).eval(&model), &y).unwrap() < 1e-24);
        y[4] += 1e-4;
        assert!(propose(&x, &y).is_none());
        assert!(propose(&x, &[1.; 170]).is_none());
    }
}
