use super::{Join, Op, State, rational, signature};
use eqfind_core::Expr;
use eqfind_core::linalg::{dot, norm};

fn signs(v: &[f64]) -> u128 {
    v.iter().enumerate().fold(0, |bits, (i, x)| bits | (u128::from(*x < 0.) << i))
}

impl Join<'_> {
    pub(super) fn split_roots(&self, state: &State) -> Option<Expr> {
        let z = &state.target;
        let n = z.len();
        if n > 128 || z.iter().any(|a| *a <= 0.) {
            return None;
        }
        let d = self.cols.dimension();
        let p = &self.pool;
        let mut carriers = Vec::new();
        for &id in &p.factors {
            if !matches!(p.nodes[id].op, Op::X(_) | Op::Mul | Op::Div) {
                continue;
            }
            let bits = signs(p.row(id));
            if (6..=n - 6).contains(&(bits.count_ones() as usize)) {
                carriers.push((bits, id));
            }
        }
        if carriers.is_empty() {
            return None;
        }
        let mask = u128::MAX >> (128 - n);
        let terms: Vec<_> = p.core.iter().copied().filter(|&j| matches!(p.nodes[j].op, Op::One | Op::X(_) | Op::Pow(1, 2))).collect();
        let mut sum = vec![0.; n];
        let mut h = vec![0.; n];
        let mut scratch = vec![0.; n];
        let mut attempts = 0;
        for (i, &u) in terms.iter().enumerate() {
            for (j, &v) in terms[..i].iter().enumerate() {
                for &w in &terms[..j] {
                    for (a, b) in [(1i64, 1i64), (1, -1), (-1, 1), (-1, -1)] {
                        for ((s, &pu), (&pv, &pw)) in sum.iter_mut().zip(p.row(u)).zip(p.row(v).iter().zip(p.row(w))) {
                            *s = pu + a as f64 * pv + b as f64 * pw;
                        }
                        let bits = signs(&sum);
                        for &(wanted, id) in &carriers {
                            if wanted != bits && wanted != bits ^ mask {
                                continue;
                            }
                            let polarity = if wanted == bits { 1i64 } else { -1 };
                            for k in 0..n {
                                h[k] = (polarity as f64 * sum[k] * p.row(id)[k]).sqrt();
                            }
                            attempts += 1;
                            if attempts > 96 {
                                return None;
                            }
                            for &mult in &p.factors[..=d] {
                                let mut sketch = |x: &[f64], y: &[f64]| {
                                    for k in 0..n {
                                        scratch[k] = p.row(mult)[k] * x[k] * y[k];
                                    }
                                    signature(&self.q, &scratch)
                                };
                                let t = sketch(z, z);
                                let cross = sketch(z, &h);
                                let hh = sketch(&h, &h);
                                let aa = dot(&cross, &cross);
                                let ab = dot(&cross, &hh);
                                let bb = dot(&hh, &hh);
                                let det = aa * bb - ab * ab;
                                let gain = if det > 1e-10 * aa * bb && bb > 1e-22 * aa {
                                    0.5 * (dot(&t, &cross) * bb - dot(&t, &hh) * ab) / det
                                } else {
                                    0.5 * dot(&t, &cross) / aa
                                };
                                if !(gain > 0. && gain.is_finite()) {
                                    continue;
                                }
                                let error = t.iter().zip(cross).zip(hh).map(|((v, r), s)| (v - 2. * gain * r + gain * gain * s).powi(2)).sum::<f64>();
                                if error > 1e-15 * dot(&t, &t) {
                                    continue;
                                }
                                let scale = rational(gain);
                                let drift = scale.to_f64();
                                for k in 0..n {
                                    scratch[k] = p.row(mult)[k] * (z[k] - drift * h[k]).powi(2);
                                }
                                if norm(&scratch) == 0. {
                                    continue;
                                }
                                let arg = p.expr(u) + a * &p.expr(v) + b * &p.expr(w);
                                let first = scale * (polarity * &arg * p.expr(id)).sqrt();
                                if let Some(law) = self.reconstruct(&scratch, &[], &|v: Expr| state.restore(p, &first + (v / p.expr(mult)).sqrt())) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use eqfind_core::check::agrees;
    use eqfind_core::expr::parse;
    use eqfind_core::{Columns, Mat};
    use eqfind_npyrand::Generator;

    #[test]
    fn two_roots_with_sign_reversing_carriers() {
        let law = parse("-x0**2+1.273*sqrt(x3*(x1-sqrt(x4)+x4)/x4)+sqrt((x3*x2+x1*x4-x2)/x3)").unwrap();
        let panel = |seed| {
            let mut rng = Generator::new(seed);
            let mut rows = Vec::new();
            while rows.len() < 640 {
                let mut row = rng.uniform_vec(-5., 5., 5);
                row[4] = row[4].abs();
                if law.eval_at(&row).is_finite() {
                    rows.extend(row);
                }
            }
            Mat::from_vec(128, 5, rows)
        };
        let x = panel(71);
        let y = Columns::new(&x).eval(&law);
        let answer = super::super::propose(&x, &y).unwrap();
        let fresh = Columns::new(&panel(662));
        assert!(agrees(&answer, &fresh, &fresh.eval(&law), 1e-10, 1e-12));
    }
}
