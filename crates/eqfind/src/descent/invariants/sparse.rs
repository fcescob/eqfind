use super::super::rational;
use super::super::screen::directions;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, lstsq, max_abs, median, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

#[derive(Default)]
pub(super) struct Space {
    values: Vec<Vec<f64>>,
    terms: Vec<Expr>,
}

impl Space {
    fn add(&mut self, c: &Columns, expr: Expr) {
        let v = c.eval(&expr);
        if (1e-40..1e40).contains(&norm(&v)) {
            self.values.push(v);
            self.terms.push(expr);
        }
    }

    fn basic(cols: &Columns) -> Self {
        let axes = Expr::inputs(cols.dimension());
        let mut a = Self::default();
        a.add(cols, Expr::one());
        for (i, u) in axes.iter().enumerate() {
            a.add(cols, u.clone());
            for v in &axes[..=i] {
                a.add(cols, u * v);
            }
            if !cols.col(i).contains(&0.) {
                a.add(cols, u.powi(-1));
                a.add(cols, u.abs().log());
                for (j, v) in axes.iter().enumerate() {
                    if i != j {
                        a.add(cols, v / u);
                    }
                }
            }
        }
        a
    }

    pub fn new(x: &Mat) -> Self {
        let c = Columns::new(x);
        let mut bank = Self::basic(&c);
        let axes = Expr::inputs(x.cols());
        for (i, u) in axes.iter().enumerate() {
            for t in [u.powi(3), u.powi(4), u.exp(), u.cos(), u.sin(), u.sqrt(), u.powi(2).sin() / u] {
                bank.add(&c, t);
            }
            for (j, v) in axes.iter().enumerate() {
                for w in [u.cos(), u.sin(), u.sqrt(), u.abs().log(), u.exp()] {
                    bank.add(&c, v * w);
                }
                if j < i {
                    for h in [u + v, u - v, v - u, u * v] {
                        if c.eval(&h).iter().all(|v| *v > 0.) {
                            bank.add(&c, h.sqrt());
                            bank.add(&c, h.log());
                        }
                    }
                }
                if i >= j {
                    for w in &axes[..=j] {
                        bank.add(&c, u * v * w);
                    }
                }
            }
        }
        bank
    }

    fn fit(&self, z: &[f64], relative: bool) -> Option<Vec<(usize, f64)>> {
        let n = z.len();
        let mut weights = vec![1.; n];
        if relative {
            let mid = median(&z.iter().map(|v| v.abs()).collect::<Vec<_>>());
            if !(1e-45..1e45).contains(&mid) {
                return None;
            }
            for (w, t) in weights.iter_mut().zip(z) {
                *w = mid / t.abs().max(mid);
            }
        }
        let rhs: Vec<_> = z.iter().zip(&weights).map(|(z, w)| z * w).collect();
        let scale = norm(&rhs);
        if !(1e-40..1e45).contains(&scale) {
            return None;
        }
        let mut r = rhs.clone();
        let lengths: Vec<f64> = self.values.iter().map(|v| v.iter().zip(&weights).map(|(a, w)| (a * w).powi(2)).sum()).collect();
        let mut remaining = lengths.clone();
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let mut support = Vec::new();
        let mut scratch = vec![0.; n];
        for _ in 0..10 {
            for i in 0..n {
                scratch[i] = r[i] * weights[i];
            }
            let mut best = None;
            let mut gain = 0.11 * dot(&r, &r);
            for (id, v) in self.values.iter().enumerate() {
                if remaining[id] <= 1e-12 * lengths[id] {
                    continue;
                }
                let a = dot(v, &scratch).powi(2);
                if a > gain * remaining[id] {
                    gain = a / remaining[id];
                    best = Some(id);
                }
            }
            let id = best?;
            let mut u: Vec<_> = self.values[id].iter().zip(&weights).map(|(v, w)| v * w).collect();
            for q in &basis {
                axpy(-dot(&u, q), q, &mut u);
            }
            let size = norm(&u);
            if !(size > 1e-7 * lengths[id].sqrt()) {
                return None;
            }
            for t in &mut u {
                *t /= size;
            }
            axpy(-dot(&r, &u), &u, &mut r);
            support.push(id);
            if norm(&r) < 1e-7 * scale {
                let a = Mat::from_fn(n, support.len(), |i, j| weights[i] * self.values[support[j]][i] / lengths[support[j]].sqrt());
                let fit = lstsq(&a, &rhs, Some(1e-11)).ok()?;
                if fit.rank < support.len() {
                    return None;
                }
                return Some(support.into_iter().zip(fit.x).filter_map(|(j, c)| (c.abs() > 1e-9 * scale).then_some((j, c / lengths[j].sqrt()))).collect());
            }
            for i in 0..n {
                scratch[i] = weights[i] * u[i];
            }
            for (e, v) in remaining.iter_mut().zip(&self.values) {
                *e -= dot(&scratch, v).powi(2);
            }
            remaining[id] = 0.;
            basis.push(u);
        }
        None
    }

    fn expression(&self, c: &[(usize, f64)]) -> Expr {
        Expr::sum(c.iter().map(|&(i, k)| rational(k) * &self.terms[i]))
    }

    pub fn solve(&self, z: &[f64]) -> Option<Expr> {
        if let Some(w) = self.fit(z, false) {
            return Some(self.expression(&w));
        }
        if !(z.iter().all(|t| *t >= 0.) || z.iter().all(|t| *t <= 0.)) {
            return None;
        }
        let square: Vec<_> = z.iter().map(|t| t * t).collect();
        let root = self.expression(&self.fit(&square, false)?).sqrt();
        Some(if z.iter().sum::<f64>() < 0. { -root } else { root })
    }
}

pub(super) struct Fraction {
    nums: Vec<Expr>,
    bank: Space,
}

impl Fraction {
    pub fn new(c: &Columns) -> Self {
        let axes = Expr::inputs(c.dimension());
        let mut nums = vec![Expr::one()];
        nums.extend(axes.iter().cloned());
        let mut bank = Space::basic(c);
        for (i, u) in axes.iter().enumerate() {
            let positive = c.col(i).iter().all(|t| *t > 0.);
            if positive {
                nums.push(u.powr(3, 2));
            }
            for v in [u.sin(), u.cos(), u.exp()] {
                bank.add(c, v);
            }
            for (j, v) in axes.iter().enumerate() {
                if j <= i {
                    for (k, w) in axes[..=j].iter().enumerate() {
                        let product = u * v * w;
                        for t in &axes[..=k] {
                            bank.add(c, &product * t);
                        }
                        bank.add(c, product);
                    }
                }
                if positive {
                    for w in &axes[..=j] {
                        bank.add(c, u.powr(3, 2) * v * w);
                    }
                }
            }
        }
        Self { bank, nums }
    }

    pub fn solve(&self, c: &Columns, z: &[f64]) -> Option<Expr> {
        if z.contains(&0.) || max_abs(z) > 1e24 {
            return None;
        }
        let bank = &self.bank;
        let simple = |a: f64| limit_denominator(a, 1024).map(|q| Expr::num(Num::Rat(q)));
        for num in &self.nums {
            let mut t = c.eval(num);
            for (a, v) in t.iter_mut().zip(z) {
                *a /= v;
            }
            let Some(coeff) = bank.fit(&t, true) else { continue };
            let candidate = |gain: Expr, den: Expr| {
                if den.is_zero() {
                    return None;
                }
                let law = gain * num / den;
                c.eval(&law).iter().zip(z).all(|(p, y)| (p - y).abs() < 2e-10 * (1. + y.abs())).then_some(law)
            };
            for scale in std::iter::once(1.).chain(coeff.iter().map(|t| t.1)) {
                let Some(g) = simple(1. / scale) else { continue };
                let Some(parts) = coeff.iter().map(|&(i, a)| Some(simple(a / scale)? * &bank.terms[i])).collect::<Option<Vec<_>>>() else { continue };
                if let Some(law) = candidate(g, Expr::sum(parts)) {
                    return Some(law);
                }
            }
            if let Some(law) = candidate(Expr::one(), bank.expression(&coeff)) {
                return Some(law);
            }
        }
        None
    }
}

fn pair(bank: &Space, width: usize, target: &[f64]) -> Option<Vec<(usize, f64)>> {
    const K: usize = 8;
    const RCOND: f64 = 1e-12;
    let n = target.len();
    if n <= width + K || width == bank.terms.len() {
        return None;
    }
    let a = Mat::from_fn(n, width + 1, |i, j| if j == width { target[i] } else { bank.values[j][i] });
    let probes = directions(&a, (n - K..n).rev());
    let mut rays: Vec<(usize, [f64; K])> = Vec::new();
    for (j, v) in bank.values.iter().enumerate().skip(width) {
        let mut ray: [f64; K] = std::array::from_fn(|k| dot(probes.row(k), v));
        let size = norm(&ray);
        if size < 1e-10 * norm(v) {
            continue;
        }
        for t in &mut ray {
            *t /= size;
        }
        for &(k, ref r) in &rays {
            if dot(&ray, r).abs() < 1. - 1e-11 {
                continue;
            }
            // A signed difference of unit columns bounds the smallest singular
            // value from above. Certify rank loss well inside the fit's cutoff
            // before factoring the entire basis for two equivalent quotients.
            let (a, b) = (&bank.values[k], &bank.values[j]);
            let (sa, sb) = (norm(a), norm(b));
            let sign = dot(a, b).signum();
            if a.iter().zip(b).map(|(x, y)| (x / sa - sign * (y / sb)).powi(2)).sum::<f64>() < (0.1 * RCOND).powi(2) {
                continue;
            }
            let ids: Vec<_> = (0..width).chain([k, j]).collect();
            let scales: Vec<_> = ids.iter().map(|&id| norm(&bank.values[id])).collect();
            let design = Mat::from_fn(n, ids.len(), |i, l| bank.values[ids[l]][i] / scales[l]);
            let fit = lstsq(&design, target, Some(RCOND)).ok()?;
            if fit.rank < ids.len() || fit.residual_ss.is_some_and(|s| s > 1e-15 * dot(target, target)) {
                continue;
            }
            let floor = 1e-7 * max_abs(&fit.x);
            let active: Vec<_> = (0..ids.len()).filter(|&i| fit.x[i].abs() > floor).collect();
            if active.is_empty() || active.len() > 12 {
                continue;
            }
            let small = lstsq(&design.select_cols(&active), target, Some(1e-12)).ok()?;
            return Some(active.into_iter().zip(small.x).map(|(i, c)| (ids[i], c / scales[i])).collect());
        }
        rays.push((j, ray));
    }
    None
}

pub(super) fn inverse_log(x: &Mat, z: &[f64]) -> Option<Expr> {
    let first = z.iter().copied().find(|t| t.abs() > 1e-8)?.signum();
    if z.iter().any(|t| t * first < -1e-10) {
        return None;
    }
    let ids: Vec<_> = (0..z.len()).filter(|&i| z[i].abs() > 1e-5 && (z[i].abs() - 1.).abs() > 1e-5).collect();
    if ids.len() < 32 {
        return None;
    }
    let c = Columns::new(&x.select_rows(&ids));
    let axes = Expr::inputs(x.cols());
    let mut bank = Space::basic(&c);
    let width = bank.terms.len();
    for (i, u) in axes.iter().enumerate() {
        for (j, v) in axes.iter().enumerate() {
            if i >= j {
                for arg in [u + v, u - v, v - u] {
                    if c.eval(&arg).iter().all(|t| *t > 0.) {
                        for w in &axes {
                            bank.add(&c, w.exp() / arg.sqrt());
                        }
                    }
                }
            }
            if c.col(i).iter().all(|v| *v > 0.) || c.col(i).iter().all(|v| *v < 0.) {
                for w in &axes {
                    bank.add(&c, v.abs() * u.abs().sqrt() / w);
                }
            }
        }
    }
    let target: Vec<_> = ids.iter().map(|&i| 1. / z[i].abs().ln()).collect();
    let coeff = bank.fit(&target, true).or_else(|| pair(&bank, width, &target))?;
    let arg = bank.expression(&coeff);
    if arg.is_zero() {
        return None;
    }
    let expr = arg.powi(-1).exp();
    Some(if first < 0. { -expr } else { expr })
}
