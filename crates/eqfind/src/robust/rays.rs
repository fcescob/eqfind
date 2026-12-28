use eqfind_core::check::predict;
use eqfind_core::linalg::{all_finite, dot, max_abs, mean, norm};
use eqfind_core::{Columns, Expr, Mat};

const MAX: usize = 128;

struct Atom {
    expr: Expr,
    values: Vec<f64>,
    price: f64,
}

fn dictionary(cols: &Columns, j: usize, order: &[usize]) -> Vec<Atom> {
    let x = Expr::sym(j);
    let mut terms = vec![Expr::one()];
    let raw = cols.col(j);
    let near = raw.iter().map(|t| t.abs()).fold(f64::INFINITY, f64::min);
    let peak = max_abs(raw);
    if peak > 0. {
        terms.extend([x.clone(), x.powi(2), x.powi(3), x.abs().sqrt(), x.sin(), x.cos()]);
        if raw.iter().any(|t| *t < 0.) && raw.iter().any(|t| *t > 0.) {
            terms.push((Expr::one() + x.abs()).recip());
            terms.push(x.abs());
        }
        if peak < 100. {
            terms.extend([x.exp(), (-&x).exp()]);
        }
        if near > 1e-20 {
            let t = x.powi(2) + Expr::float((near / 4096.).powi(2));
            let log = Expr::half() * t.log();
            terms.extend([&x / &t, t.recip(), &x / t.powi(2), t.sqrt().recip(), t.powr(-1, 4), log.clone()]);
            let gap = raw.iter().map(|v| v.abs().ln().abs()).fold(f64::INFINITY, f64::min);
            if gap > 1e-6 {
                terms.push(&log / (log.powi(2) + Expr::float((gap / 4096.).powi(2))));
            }
        }
    }
    terms
        .into_iter()
        .filter_map(|expr| {
            let values = predict(&expr, cols)?;
            let pivot = values[order[0]];
            if pivot == 0. || values[order[1]] == 0. || values.iter().any(|t| (t / pivot).abs() > 1e45) {
                return None;
            }
            let price = if expr.is_one() { 0. } else { 1. + (1. + expr.count_ops() as f64).ln() };
            Some(Atom { expr, values: order.iter().map(|&i| values[i]).collect(), price })
        })
        .collect()
}

struct Piece {
    slots: [usize; 3],
    anchor: f64,
    second: f64,
    price: f64,
    start: usize,
}

struct Half<'a> {
    bank: &'a [Vec<Atom>],
    pieces: Vec<Piece>,
    ratios: Vec<f64>,
}

impl<'a> Half<'a> {
    fn new(bank: &'a [Vec<Atom>], n: usize) -> Self {
        let size = bank.iter().map(Vec::len).product();
        let mut pieces = Vec::with_capacity(size);
        let mut ratios = Vec::with_capacity(n * size);
        for mut code in 0..size {
            let mut slots = [0; 3];
            let mut price = 0.;
            let mut anchor = 1.;
            let mut z = [1.; MAX];
            for (slot, axis) in slots.iter_mut().zip(bank) {
                *slot = code % axis.len();
                code /= axis.len();
                let a = &axis[*slot];
                price += a.price;
                anchor *= a.values[0];
                for (p, t) in z[..n].iter_mut().zip(&a.values) {
                    *p *= t;
                }
            }
            if !anchor.is_normal() {
                continue;
            }
            for p in &mut z[..n] {
                *p /= anchor;
            }
            if !all_finite(&z[..n]) || z[1] == 0. {
                continue;
            }
            pieces.push(Piece { slots, anchor, second: z[1].abs(), price, start: ratios.len() });
            ratios.extend_from_slice(&z[..n]);
        }
        Self { bank, pieces, ratios }
    }

    fn product(&self, piece: &Piece) -> Expr {
        Expr::product(self.bank.iter().zip(piece.slots).map(|(axis, k)| axis[k].expr.clone()))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(24..=MAX).contains(&n) || !(2..=6).contains(&d) || n != y.len() || max_abs(x.as_slice()) > 1e10 {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| y[j].abs().total_cmp(&y[i].abs()));
    if y[order[0]].powi(2) < 0.125 * dot(y, y) {
        return None;
    }
    let mu = mean(y);
    let unit = norm(&y.iter().map(|v| v - mu).collect::<Vec<_>>());
    if !unit.is_normal() {
        return None;
    }
    let target: Vec<_> = order.iter().map(|&i| y[i] / unit).collect();
    let (p, q) = (target[0].abs(), target[1].abs());
    let radius = 0.25_f64.min(0.9 * q);
    if radius < 0.01 {
        return None;
    }
    let slack = 64. * f64::EPSILON;
    let lo = (q - radius) / (p + radius) * (1. - slack);
    let hi = (q + radius) / (p - radius) * (1. + slack);
    let cols = Columns::new(x);
    let bank: Vec<_> = (0..d).map(|j| dictionary(&cols, j, &order)).collect();
    let left = Half::new(&bank[..d / 2], n);
    let mut right = Half::new(&bank[d / 2..], n);
    right.pieces.sort_unstable_by(|a, b| a.second.total_cmp(&b.second));
    let mut winner = None;
    let mut best = n as f64 * 0.25_f64.ln();
    let mut column = [0.; MAX];
    let z = &mut column[..n];
    for a in &left.pieces {
        let l = right.pieces.partition_point(|b| b.second * a.second < lo);
        let h = right.pieces.partition_point(|b| b.second * a.second <= hi);
        'join: for b in &right.pieces[l..h] {
            let first = a.anchor * b.anchor;
            if !first.is_normal() {
                continue;
            }
            for (i, t) in z.iter_mut().enumerate() {
                *t = left.ratios[a.start + i] * right.ratios[b.start + i];
                if (target[0] * *t - target[i]).abs() > (radius + slack) * (1. + t.abs()) {
                    continue 'join;
                }
            }
            let g = dot(z, &target) / dot(z, z);
            for (gain, price) in [(first.signum() * target[0].signum(), 0.), (g * unit / first, 3.5 + 0.5 * (n as f64).ln())] {
                if !gain.is_normal() {
                    continue;
                }
                let k = first * gain / unit;
                let sse = z.iter().zip(&target).map(|(t, y)| (k * t - y).powi(2)).sum::<f64>();
                if sse <= radius * radius && (price == 0. || target[2].powi(2) >= 2.25 * sse) {
                    let cost = 0.5 * n as f64 * sse.max(1e-24).ln() + a.price + b.price + price;
                    if cost < best {
                        best = cost;
                        winner = Some((a, b, gain));
                    }
                }
            }
        }
    }
    let (a, b, gain) = winner?;
    let expr = Expr::float(gain) * left.product(a) * right.product(b);
    let pred = predict(&expr, &cols)?;
    (pred.iter().zip(y).map(|(p, y)| ((p - y) / unit).powi(2)).sum::<f64>() <= radius * radius).then_some(expr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn a_concentrated_scaled_ray_survives_column_permutation() {
        let mut rng = Generator::new(864);
        let panel = Mat::from_vec(252, 5, rng.uniform_vec(1.2, 12.0, 1260));
        let truth = |x: &Mat| x.row_iter().map(|r| -2.35 * r[3].sqrt() * r[1].exp() * r[2].sin() / r[0]).collect::<Vec<_>>();
        let fit = panel.slice_rows(0, 104);
        let test = panel.slice_rows(104, 252);
        let mut y = truth(&fit);
        let sd = eqfind_core::linalg::std(&y);
        for t in &mut y {
            *t += 0.01 * sd * rng.standard_normal();
        }
        for axes in [[0, 1, 2, 3, 4], [2, 4, 0, 1, 3]] {
            let law = propose(&fit.select_cols(&axes), &y).unwrap();
            assert!(fvu(&values(&law, &test.select_cols(&axes)), &truth(&test)).unwrap() < 1e-4, "{law}");
        }
        y.fill(0.);
        y[12] = sd;
        assert!(propose(&fit, &y).is_none());
    }
}
