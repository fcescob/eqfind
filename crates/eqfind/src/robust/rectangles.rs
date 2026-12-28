use eqfind_core::linalg::{dot, mean, norm};
use eqfind_core::{Expr, Mat};
use rustc_hash::FxHashMap;

type Coeff = [f64; 4];

struct Feature {
    values: Vec<f64>,
    mean: f64,
    norm: f64,
}

impl Feature {
    fn new(mut values: Vec<f64>) -> Self {
        let avg = mean(&values);
        for x in &mut values {
            *x -= avg;
        }
        let size = norm(&values);
        if size > 0. {
            for x in &mut values {
                *x /= size;
            }
        }
        Self { values, mean: avg, norm: size }
    }
}

fn relaxed(gram: &Mat, r: Coeff, ix: [usize; 4]) -> Option<(f64, Coeff)> {
    let mut l = [[0.; 4]; 4];
    let mut w = r;
    for i in 0..4 {
        let mut size = 1.;
        for j in 0..i {
            let mut s = gram[(ix[i], ix[j])];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            let t = s * l[j][j];
            l[i][j] = t;
            w[i] -= t * w[j];
            size -= t * t;
        }
        if !(size > 1e-9) {
            return None;
        }
        l[i][i] = size.sqrt().recip();
        w[i] *= l[i][i];
    }
    let loss = (1. - dot(&w, &w)).max(0.);
    if loss > 0.08 {
        return None;
    }
    for i in (0..4).rev() {
        for j in i + 1..4 {
            w[i] -= l[j][i] * w[j];
        }
        w[i] *= l[i][i];
    }
    Some((loss, w))
}

struct Factor {
    left: [f64; 2],
    right: [f64; 2],
    gain: f64,
    loss: f64,
}

struct Span {
    gram: [Coeff; 4],
    rhs: Coeff,
    scales: Coeff,
}

impl Span {
    fn product(&self, a: [f64; 2], b: [f64; 2]) -> Coeff {
        std::array::from_fn(|i| self.scales[i] * a[i / 2] * b[i % 2])
    }

    fn pair(&self, a: Coeff, b: Coeff) -> f64 {
        self.gram.iter().zip(a).map(|(r, c)| c * dot(r, &b)).sum()
    }

    fn step(&self, a: Coeff, b: Coeff) -> Option<[f64; 2]> {
        let aa = self.pair(a, a);
        let ab = self.pair(a, b);
        let bb = self.pair(b, b);
        let x = dot(&a, &self.rhs);
        let y = dot(&b, &self.rhs);
        let u = x * bb - y * ab;
        let v = y * aa - x * ab;
        let s = u.hypot(v);
        if !(s > 0. && s.is_finite()) {
            return None;
        }
        Some([u / s, v / s])
    }

    fn factor(&self, w: Coeff) -> Option<Factor> {
        let c: Coeff = std::array::from_fn(|i| w[i] / self.scales[i]);
        let k = if c[0].hypot(c[1]) >= c[2].hypot(c[3]) { 0 } else { 2 };
        let scale = c[k].hypot(c[k + 1]);
        let mut right = [c[k] / scale, c[k + 1] / scale];
        let mut left = [0.; 2];
        let e = [1., 0.];
        let f = [0., 1.];
        for _ in 0..12 {
            left = self.step(self.product(e, right), self.product(f, right))?;
            let t = self.step(self.product(left, e), self.product(left, f))?;
            let gap = (t[0] * right[1] - t[1] * right[0]).abs();
            right = t;
            if gap < 1e-12 {
                break;
            }
        }
        let z = self.product(left, right);
        let inner = dot(&self.rhs, &z);
        let gain = inner / self.pair(z, z);
        let loss = (1. - gain * inner).max(0.);
        gain.is_normal().then_some(Factor { left, right, gain, loss })
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(24..=128).contains(&n) || !(2..=6).contains(&d) || n != y.len() {
        return None;
    }
    let mut raw = vec![vec![1.; n]];
    let mut expr = vec![Expr::one()];
    let mut codes = vec![0u32];
    for j in 0..d {
        let size = x.col_iter(j).map(f64::abs).fold(0., f64::max);
        if !(1e-12..=1e12).contains(&size) {
            return None;
        }
        let z: Vec<_> = x.col_iter(j).map(|v| v / size).collect();
        let name = Expr::sym(j) / Expr::float(size);
        let col = raw.len();
        raw.push(z);
        expr.push(name.clone());
        codes.push(1 << (3 * j));
        for i in 0..=j {
            let a = 1 + i * (i + 3) / 2;
            raw.push(raw[col].iter().zip(&raw[a]).map(|(a, b)| a * b).collect());
            expr.push(&name * &expr[a]);
            codes.push((1 << (3 * j)) + (1 << (3 * i)));
        }
    }
    let target = Feature::new(y.to_vec());
    if !target.norm.is_normal() {
        return None;
    }
    let m = raw.len();
    let mut index = vec![0; m * m];
    let mut basis = Vec::new();
    let mut map = FxHashMap::default();
    for i in 0..m {
        for j in 0..=i {
            let pos = *map.entry(codes[i] + codes[j]).or_insert_with(|| {
                let size = basis.len();
                basis.push(Feature::new(raw[i].iter().zip(&raw[j]).map(|(x, y)| x * y).collect()));
                size
            });
            index[i * m + j] = pos;
            index[j * m + i] = pos;
        }
    }
    let gram = Mat::from_cols(&basis.iter().map(|t| t.values.as_slice()).collect::<Vec<_>>()).gram();
    let corr: Vec<_> = basis.iter().map(|t| dot(&target.values, &t.values)).collect();
    let pairs: Vec<_> = (1..m).flat_map(|i| (0..i).map(move |j| [i, j])).collect();
    let mut limit = 0.05;
    let mut best = None;
    for (r, &left) in pairs.iter().enumerate() {
        for &right in &pairs[..r] {
            let ix: [usize; 4] = std::array::from_fn(|k| index[left[k / 2] * m + right[k % 2]]);
            let scales = ix.map(|i| basis[i].norm);
            if scales.contains(&0.) {
                continue;
            }
            let rhs = ix.map(|i| corr[i]);
            let Some((lower, w)) = relaxed(&gram, rhs, ix) else { continue };
            if lower >= limit {
                continue;
            }
            let span = Span { gram: ix.map(|i| ix.map(|j| gram[(i, j)])), rhs, scales };
            let Some(fit) = span.factor(w) else { continue };
            if fit.loss < limit {
                limit = fit.loss;
                best = Some((left, right, ix, fit));
            }
        }
    }
    let (left, right, ix, fit) = best?;
    let center: f64 = (0..4).map(|k| basis[ix[k]].mean * fit.left[k / 2] * fit.right[k % 2]).sum();
    let linear = |ids: [usize; 2], w: [f64; 2]| Expr::float(w[0]) * &expr[ids[0]] + Expr::float(w[1]) * &expr[ids[1]];
    let gain = target.norm * fit.gain;
    Some(Expr::float(target.mean - gain * center) + Expr::float(gain) * linear(left, fit.left) * linear(right, fit.right))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn correlated_and_overlapping_axes_without_a_marginal_signal() {
        let mut rng = Generator::new(86497);
        let x = Mat::from_vec(380, 6, rng.uniform_vec(-3., 3., 380 * 6));
        let target = |r: &[f64]| 0.18 + (0.27 * r[0] * r[2] - r[1] * r[4]) * (r[3] * r[3] - 1.71 * r[0] * r[5]);
        let y: Vec<_> = x.row_iter().map(target).collect();
        let obs: Vec<_> = y[..87].iter().map(|z| z + 0.15 * rng.standard_normal()).collect();
        let law = propose(&x.slice_rows(0, 87), &obs).unwrap();
        assert!(fvu(&values(&law, &x.slice_rows(87, 380)), &y[87..]).unwrap() < 0.0001, "{law}");
    }
}
