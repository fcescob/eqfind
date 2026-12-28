use eqfind_core::check::predict;
use eqfind_core::linalg::{axpy, dot, max_abs, mean, norm, solve_pos};
use eqfind_core::{Columns, Expr, Mat};

const MAX: usize = 6;
const ROWS: usize = 128;
type Weights = [f64; MAX];

struct Feature {
    values: Vec<f64>,
    expr: Expr,
    cost: f64,
}

struct Trial {
    feature: usize,
    power: i32,
    weights: Weights,
    offset: f64,
    gain: f64,
    error: f64,
}

struct Panel {
    inputs: Mat,
    units: Weights,
    target: Vec<f64>,
    center: f64,
    scale: f64,
    bank: Vec<Feature>,
}

impl Panel {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        let (n, d) = x.shape();
        if !(24..=ROWS).contains(&n) || !(2..=MAX).contains(&d) || n != y.len() || !x.as_slice().iter().all(|v| (1e-12..=1e12).contains(v)) {
            return None;
        }
        let center = mean(y);
        let mut target: Vec<_> = y.iter().map(|t| t - center).collect();
        let scale = norm(&target);
        if !scale.is_normal() || scale < 1e-10 * center.abs() {
            return None;
        }
        for r in &mut target {
            *r /= scale;
        }
        let mut units = [1.; MAX];
        let mut atoms = Vec::new();
        let mut bank = Vec::new();
        let cols = Columns::new(x);
        for (i, s) in Expr::inputs(d).into_iter().enumerate() {
            let v = cols.col(i);
            let unit = mean(v);
            if max_abs(v) - v.iter().copied().fold(f64::INFINITY, f64::min) < 1e-8 * unit {
                return None;
            }
            units[i] = unit;
            for e in [s.clone(), s.sqrt(), s.sin(), s.cos(), s.log()] {
                let c = e.count_ops() as f64 + 1.;
                atoms.push((i, Feature { values: predict(&e, &cols)?, expr: e, cost: c }));
            }
        }
        for (i, (j, a)) in atoms.iter().enumerate() {
            for (k, b) in &atoms[..i] {
                if j != k {
                    let values = a.values.iter().zip(&b.values).map(|(x, y)| x * y).collect();
                    bank.push(Feature { values, expr: &a.expr * &b.expr, cost: a.cost + b.cost + 1. });
                }
            }
        }
        bank.extend(atoms.into_iter().map(|(_, a)| a));
        for (i, z) in Expr::inputs(d).into_iter().enumerate() {
            bank.push(Feature { values: cols.col(i).iter().map(|v| v * v).collect(), expr: z.powi(2), cost: 2. });
        }
        let inputs = Mat::from_fn(n, d, |i, j| x[(i, j)] / units[j]);
        Some(Self { inputs, units, target, center, scale, bank })
    }

    fn inverse(&self, w: &Weights, inverse: &mut [f64]) {
        for (z, row) in inverse.iter_mut().zip(self.inputs.row_iter()) {
            *z = dot(row, &w[..row.len()]).recip();
        }
    }

    fn trial(&self, feature: usize, power: i32, weights: Weights, inv: &[f64]) -> Option<Trial> {
        let mut sum = 0.;
        let mut energy = 0.;
        let mut corr = 0.;
        for ((m, d), t) in self.bank[feature].values.iter().zip(inv).zip(&self.target) {
            let a = m * d;
            let z = if power == 1 { a } else { a * a };
            sum += z;
            energy += z * z;
            corr += t * z;
        }
        let center = sum / self.target.len() as f64;
        let ss = energy - center * sum;
        if !(ss > 1e-10 * energy && corr * corr > 0.6 * ss) {
            return None;
        }
        let gain = corr / ss;
        Some(Trial { feature, power, weights, offset: -center * gain, gain, error: (1. - gain * corr).max(0.) })
    }

    fn refine(&self, mut best: Trial) -> Trial {
        let (n, d) = self.inputs.shape();
        let mut j = Mat::zeros(d, n);
        let mut pred = [0.; ROWS];
        let mut inv = [0.; ROWS];
        let mut damp = 1e-4;
        for _ in 0..15 {
            self.inverse(&best.weights, &mut inv);
            let v = &mut pred[..n];
            for (i, z) in v.iter_mut().enumerate() {
                let k = self.bank[best.feature].values[i] * inv[i];
                let raw = best.gain * if best.power == 1 { k } else { k * k };
                *z = best.offset + raw;
                let delta = -(best.power as f64) * raw * inv[i];
                for axis in 0..d {
                    j[(axis, i)] = delta * self.inputs[(i, axis)];
                }
            }
            let length = dot(v, v);
            for grad in j.as_mut_slice().chunks_exact_mut(n) {
                let center = mean(grad);
                for s in &mut *grad {
                    *s -= center;
                }
                axpy(-dot(v, grad) / length, v, grad);
            }
            let mut gram = Mat::from_fn(d, d, |i, k| dot(j.row(i), j.row(k)));
            let rhs = j.matvec(&self.target);
            let previous = best.error;
            for _ in 0..6 {
                for i in 0..d {
                    gram[(i, i)] += damp;
                }
                let Ok(change) = solve_pos(&gram, &rhs) else { break };
                let mut w = best.weights;
                for (a, t) in w.iter_mut().zip(change) {
                    *a = (*a + t).max(0.);
                }
                let sum = w.iter().sum::<f64>();
                if sum > 0. {
                    for a in &mut w {
                        *a /= sum;
                    }
                    self.inverse(&w, &mut inv);
                    if let Some(t) = self.trial(best.feature, best.power, w, &inv)
                        && t.error < best.error
                    {
                        best = t;
                        damp = (damp * 0.25).max(1e-10);
                        break;
                    }
                }
                damp *= 5.;
            }
            if previous - best.error <= 1e-7 * previous {
                break;
            }
        }
        best
    }

    fn select(&self) -> Option<Trial> {
        let mut shortlist: Vec<Option<Trial>> = (0..2 * self.bank.len()).map(|_| None).collect();
        let mut inv = [0.; ROWS];
        for mask in 1_u32..(1 << self.inputs.cols()) {
            let count = mask.count_ones();
            if count < 2 {
                continue;
            }
            let w = std::array::from_fn(|j| if mask & (1 << j) != 0 { 1. / count as f64 } else { 0. });
            self.inverse(&w, &mut inv);
            for (i, slot) in shortlist.iter_mut().enumerate() {
                if let Some(t) = self.trial(i / 2, 1 + (i % 2) as i32, w, &inv)
                    && slot.as_ref().is_none_or(|old| t.error < old.error)
                {
                    *slot = Some(t);
                }
            }
        }
        let mut seeds: Vec<_> = shortlist.into_iter().flatten().collect();
        seeds.sort_unstable_by(|a, b| a.error.total_cmp(&b.error));
        let n = self.target.len() as f64;
        let cost = |t: &Trial| {
            let k = t.weights.iter().filter(|w| **w > 0.).count();
            0.5 * n * t.error.max(1e-20).ln() + self.bank[t.feature].cost + (k as f64) * (0.5 * n.ln() + 1.) + f64::from(t.power - 1)
        };
        let mut winner = None;
        let mut best = 0.5 * n * 0.1_f64.ln();
        for t in seeds.into_iter().take(16) {
            let fit = self.refine(t);
            let price = cost(&fit);
            if price < best {
                best = price;
                winner = Some(fit);
            }
        }
        winner
    }

    fn emit(&self, fit: Trial) -> Option<Expr> {
        let w: Weights = std::array::from_fn(|j| fit.weights[j] / self.units[j]);
        let scale = max_abs(&w);
        let gain = self.scale * fit.gain / scale.powi(fit.power);
        let offset = self.center + self.scale * fit.offset;
        if !(gain.is_normal() && offset.is_finite()) {
            return None;
        }
        let den = Expr::sum(w.iter().enumerate().filter(|(_, t)| **t > 0.).map(|(j, &t)| Expr::float(t / scale) * Expr::sym(j)));
        let z = &self.bank[fit.feature].expr / den;
        Some(Expr::float(offset) + Expr::float(gain) * z.powi(i64::from(fit.power)))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let panel = Panel::new(x, y)?;
    panel.emit(panel.select()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn unequal_exposures_and_arbitrary_rescaling() {
        let mut rng = Generator::new(1091);
        let mut x = Mat::from_vec(252, 5, rng.uniform_vec(0.24, 2.1, 1260));
        for i in 0..x.rows() {
            x[(i, 3)] *= 1e5;
        }
        let law = |r: &[f64]| 0.21 - 2.7 * (r[2] * r[4].sqrt()) / (0.7 * r[0] + 1.6 * r[1] + 1e-5 * r[3]);
        let train = x.slice_rows(0, 84);
        let test = x.slice_rows(84, 252);
        let y: Vec<_> = train.row_iter().map(|r| law(r) + 0.01 * rng.standard_normal()).collect();
        let e = propose(&train, &y).unwrap();
        assert!(fvu(&values(&e, &test), &test.row_iter().map(law).collect::<Vec<_>>()).unwrap() < 1e-4, "{e}");
    }
}
