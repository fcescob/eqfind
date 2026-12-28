//! A weak term on a narrow coordinate can have a reliable *value* but
//! unreliable first differences. Deflate the leading term in the original
//! units and look up values instead of directions. Use only short rational
//! gains: fitting a free offset here can absorb the entire correction.
use super::{Add, Axis, Columns, Cos, Div, Exp, Expr, Log, Mat, Mul, Op, Over, Root, Sin, Square, Sub, constant, from_fn, predict};

const BASES: [Op; 8] = [Axis, Log, Root, Exp, Sin, Cos, Square, Over];
const N: usize = 6;

#[derive(Clone, Copy)]
struct Pair {
    axis: usize,
    inner: Op,
    outer: Op,
    join: Op,
}

impl Pair {
    fn at(self, x: &[f64]) -> f64 {
        let u = self.inner.value(x[self.axis], 1.);
        self.join.value(u, self.outer.value(u, 1.))
    }

    fn expr(self) -> Expr {
        let t = self.inner.expr(Expr::sym(self.axis), Expr::one());
        self.join.expr(t.clone(), self.outer.expr(t, Expr::one()))
    }
}

fn dictionary(row: &[f64]) -> Vec<(f64, Pair)> {
    let mut list = Vec::with_capacity(row.len() * BASES.len() * 31);
    for (axis, &x) in row.iter().enumerate() {
        for inner in BASES {
            let u = inner.value(x, 1.);
            if !u.is_normal() {
                continue;
            }
            list.push((u, Pair { axis, inner, outer: Axis, join: Axis }));
            for outer in [Log, Root, Exp, Sin, Cos, Over] {
                let v = outer.value(u, 1.);
                if !v.is_normal() {
                    continue;
                }
                for join in [Add, Sub, Mul, Div, Over] {
                    let t = join.value(u, v);
                    if t.is_normal() {
                        list.push((t, Pair { axis, inner, outer, join }));
                    }
                }
            }
        }
    }
    list.sort_unstable_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
    list
}

#[derive(Clone, Copy)]
struct Factor {
    axis: usize,
    link: Op,
    p: i32,
    q: i32,
}

impl Factor {
    fn at(self, row: &[f64]) -> f64 {
        let x = row[self.axis];
        x.powi(self.p) * self.link.value(x, 1.).powi(self.q)
    }

    fn expr(self) -> Expr {
        let x = Expr::sym(self.axis);
        x.clone().powi(self.p.into()) * self.link.expr(x, Expr::one()).powi(self.q.into())
    }
}

struct Tail<'a> {
    x: &'a Mat,
    y: &'a [f64],
    rows: [usize; N],
    origin: Pair,
    level: f64,
    residual: [f64; N],
}

impl Tail<'_> {
    fn check(&self, pair: Pair, op: Op, factor: Factor, gain: f64, inverse: bool) -> Option<Expr> {
        for (k, &id) in self.rows.iter().enumerate() {
            let row = self.x.row(id);
            let t = op.value(pair.at(row), factor.at(row));
            let v = if inverse { gain / t } else { gain * t };
            if !((v - self.residual[k]).abs() <= 96. * f64::EPSILON * self.y[id].abs()) {
                return None;
            }
        }
        let t = op.expr(pair.expr(), factor.expr());
        let correction = if inverse { constant(gain) / t } else { constant(gain) * t };
        let law = constant(self.level) * self.origin.expr() + correction;
        let p = predict(&law, &Columns::new(self.x))?;
        p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 96. * f64::EPSILON * t.abs()).then_some(law)
    }

    fn search(&self, pairs: &[(f64, Pair)]) -> Option<Expr> {
        for gain in [1., self.level.abs()].into_iter().take(1 + usize::from(self.level.abs() != 1.)) {
            for inverse in [false, true] {
                let z = self.residual[0] / gain;
                let z = if inverse { z.recip() } else { z };
                for (axis, &x) in self.x.row(self.rows[0]).iter().enumerate() {
                    for link in [Log, Root, Sin, Cos, Exp] {
                        let v = link.value(x, 1.);
                        for q in -3i32..=3 {
                            if q == 0 && link != Log {
                                continue;
                            }
                            let m = v.powi(q);
                            for p in -3i32..=3 {
                                let degree = p.abs() + q.abs();
                                if degree > 5 {
                                    continue;
                                }
                                let t = m * x.powi(p);
                                if !t.is_normal() {
                                    continue;
                                }
                                let factor = Factor { axis, link, p, q };
                                // Seek z = u/m or z = u ± m. A negated u
                                // reverses the additive orientation as well.
                                for (op, target) in [(Div, z * t), (Add, z - t), (Sub, z + t)] {
                                    if op != Div && degree > 1 {
                                        continue;
                                    }
                                    let a = target.abs();
                                    let tol = (1e-6 * z.abs().max(a)).min(1e-4 * a);
                                    let pos = pairs.partition_point(|p| p.0.abs() < a - tol);
                                    for &(u, pair) in &pairs[pos..] {
                                        if u.abs() > a + tol {
                                            break;
                                        }
                                        let (op, sign) = if u.signum() == target.signum() {
                                            (op, 1.)
                                        } else {
                                            (
                                                match op {
                                                    Add => Sub,
                                                    Sub => Add,
                                                    _ => op,
                                                },
                                                -1.,
                                            )
                                        };
                                        if let Some(law) = self.check(pair, op, factor, gain * sign, inverse) {
                                            return Some(law);
                                        }
                                    }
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

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=4).contains(&x.cols()) || x.rows() < 48 {
        return None;
    }
    let rows = from_fn(|i| i * x.rows() / N);
    let mut pairs = None;
    for axis in 0..x.cols() {
        for inner in BASES {
            let origin = Pair { axis, inner, outer: Axis, join: Axis };
            let k = y[0] / origin.at(x.row(0));
            if !(0.1..=8.1).contains(&k.abs()) {
                continue;
            }
            for d in 1..=4 {
                let d = f64::from(d);
                let level = (d * k).round() / d;
                if (level - k).abs() > 0.03 * level.abs() {
                    continue;
                }
                let residual = rows.map(|i| y[i] - level * origin.at(x.row(i)));
                if (0..N).all(|i| (1e-13..0.05).contains(&(residual[i] / y[rows[i]]).abs())) {
                    let tail = Tail { x, y, rows, origin, level, residual };
                    if let Some(law) = tail.search(pairs.get_or_insert_with(|| dictionary(x.row(0)))) {
                        return Some(law);
                    }
                }
                break;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_confined_pole_location_transfers_to_a_different_lobe() {
        let x = Mat::from_fn(160, 2, |i, j| if j == 0 { 1.8 + 1e-7 * (29 * i % 161) as f64 } else { 300. + (73 * i % 163) as f64 });
        let f = |x: f64, y: f64| 2. * (x.sqrt() + 1. / (y + x.sqrt() - x.sqrt().sin()));
        let mut y: Vec<_> = x.row_iter().map(|r| f(r[0], r[1])).collect();
        let law = propose(&x, &y).unwrap();
        for u in [0.17, 4.5, 23., 67.] {
            assert!((law.eval_at(&[u, 3.8]) - f(u, 3.8)).abs() < 1e-12, "{law}");
        }
        y[105] += 1e-7;
        assert!(propose(&x, &y).is_none());
    }
}
