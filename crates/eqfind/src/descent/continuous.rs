use super::{Expr, Join, Mat, axpy, constant, dot, max_abs, norm};
use eqfind_core::linalg::{all_finite, lstsq_gelsy, mean, qr};

#[derive(Clone, Copy)]
enum Link {
    Sin,
    Cos,
    Exp,
    Tanh,
}

impl Link {
    fn pair(self, x: f64) -> (f64, f64) {
        match self {
            Self::Sin => x.sin_cos(),
            Self::Cos => {
                let (s, c) = x.sin_cos();
                (c, -s)
            }
            Self::Exp => {
                let y = x.exp();
                (y, y)
            }
            Self::Tanh => {
                let y = x.tanh();
                (y, 1. - y * y)
            }
        }
    }

    fn apply(self, x: Expr) -> Expr {
        match self {
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Exp => x.exp(),
            Self::Tanh => x.tanh(),
        }
    }
}

#[derive(Clone, Copy)]
struct Gate {
    axis: usize,
    outer: Link,
    inner: Link,
    rate: [f64; 2],
}

impl Gate {
    fn jet(self, multiplier: f64, z: f64) -> [f64; 3] {
        let [a, b] = self.rate;
        let (g, dg) = self.inner.pair(b * z);
        let (f, df) = self.outer.pair(a * multiplier * g);
        [f, df * multiplier * g, df * multiplier * a * dg * z]
    }

    fn expr(self, number: fn(f64) -> Expr, multiplier: Expr) -> Expr {
        let [a, b] = self.rate;
        self.outer.apply(number(a) * multiplier * self.inner.apply(number(b) * Expr::sym(self.axis)))
    }
}

fn reject(q: &Mat, v: &mut [f64]) {
    for r in q.row_iter() {
        axpy(-dot(v, r), r, v);
    }
}

fn normalize([z, da, db]: &mut [Vec<f64>; 3]) -> Option<()> {
    let size = norm(z);
    if !(1e-80..1e80).contains(&size) {
        return None;
    }
    for v in z.iter_mut() {
        *v /= size;
    }
    for d in [da, db] {
        axpy(-dot(d, z), z, d);
        for v in d.iter_mut() {
            *v /= size;
        }
    }
    Some(())
}

enum Target<'a> {
    Divisor { t: &'a [f64], y: &'a [f64], complement: &'a Mat },
    Addend { affine: &'a Mat, direction: &'a [f64] },
}

impl Target<'_> {
    fn step(&self, x: &[f64], gate: Gate, columns: &mut [Vec<f64>; 3], limit: f64) -> Option<(f64, [f64; 2])> {
        let n = x.len();
        let [loss, p, q, u, v, w] = match self {
            Self::Divisor { t, y, complement } => {
                for i in 0..n {
                    let [f, a, b] = gate.jet(t[i], x[i]);
                    let z = y[i] / f;
                    columns[0][i] = z;
                    columns[1][i] = -z * a / f;
                    columns[2][i] = -z * b / f;
                }
                normalize(columns)?;
                let r = complement.matvec(&columns[0]);
                let loss = dot(&r, &r);
                if loss > limit * (1. + 1e-9) {
                    return None;
                }
                let [a, b] = [1, 2].map(|k| complement.matvec(&columns[k]));
                [loss, dot(&r, &a), dot(&r, &b), dot(&a, &a), dot(&a, &b), dot(&b, &b)]
            }
            Self::Addend { affine, direction } => {
                for (i, &u) in x.iter().enumerate() {
                    let values = gate.jet(1., u);
                    for (c, v) in columns.iter_mut().zip(values) {
                        c[i] = v;
                    }
                }
                for c in columns.iter_mut() {
                    reject(affine, c);
                }
                normalize(columns)?;
                for c in columns.iter_mut() {
                    axpy(-dot(c, direction), direction, c);
                }
                let [r, a, b] = columns;
                [dot(r, r), dot(a, r), dot(b, r), dot(a, a), dot(a, b), dot(b, b)]
            }
        };
        let det = u * w - v * v;
        if !(det > 1e-10 * u * w) {
            return None;
        }
        Some((loss, [(v * q - w * p) / det, (v * p - u * q) / det]))
    }

    fn fit(&self, x: &[f64], mut gate: Gate, columns: &mut [Vec<f64>; 3]) -> Option<(f64, Gate)> {
        let scale = gate.rate;
        let mut best = None;
        let mut loss = match self {
            Self::Divisor { .. } => 0.16,
            Self::Addend { .. } => 1.,
        };
        let mut origin = gate.rate;
        let mut delta = [0.; 2];
        let mut shrinks = 0;
        for _ in 0..28 {
            let trial = self.step(x, gate, columns, loss);
            let Some((cost, step)) = trial.filter(|(v, _)| *v < loss) else {
                if best.is_none() || shrinks == 5 {
                    break;
                }
                shrinks += 1;
                delta = delta.map(|v| 0.5 * v);
                gate.rate = [origin[0] + delta[0], origin[1] + delta[1]];
                continue;
            };
            best = Some((cost, gate));
            if cost < 1e-26 || cost > loss * (1. - 1e-8) {
                break;
            }
            loss = cost;
            let gain = (2. * (step[0] / scale[0]).hypot(step[1] / scale[1])).max(1.).recip();
            origin = gate.rate;
            shrinks = 0;
            delta = step.map(|v| gain * v);
            axpy(1., &delta, &mut gate.rate);
        }
        best
    }
}

impl Join<'_> {
    fn leading_zero(&self) -> Option<(usize, i32)> {
        let n = self.y.len();
        let d = self.cols.dimension();
        let mut log = self.y.iter().map(|t| t.abs().ln()).collect::<Vec<_>>();
        if !all_finite(&log) {
            return None;
        }
        let center = mean(&log);
        log.iter_mut().for_each(|t| *t -= center);
        let floor = 0.1 * dot(&log, &log);
        let mut best = 0.1;
        let mut hit = None;
        let mut v = vec![0.; n];
        for axis in 0..d {
            for (p, t) in v.iter_mut().zip(self.cols.col(axis)) {
                *p = t.abs().ln();
            }
            let m = mean(&v);
            v.iter_mut().for_each(|t| *t -= m);
            let spread = dot(&v, &v);
            let slope = dot(&v, &log) / spread;
            let power = slope.round();
            if slope * slope * spread > floor && (1.0..=4.0).contains(&power) {
                for (i, u) in self.cols.col(axis).iter().enumerate() {
                    v[i] = self.y[i] / u.powi(power as i32);
                }
                let score = self.complement.row_iter().map(|r| dot(r, &v).powi(2)).sum::<f64>() / dot(&v, &v);
                if score < best {
                    hit = Some((axis, power as i32));
                    best = score;
                }
            }
        }
        hit
    }

    fn nonlinear_axis(&self, affine: &Mat, direction: &[f64]) -> Option<usize> {
        let mut basis = Mat::zeros(5, self.y.len());
        let mut best = 0.75;
        let mut pick = None;
        for axis in 0..self.cols.dimension() {
            let x = self.cols.col(axis);
            let scale = max_abs(x);
            let mut score = 0.;
            for j in 0..basis.rows() {
                for (i, t) in basis.row_mut(j).iter_mut().enumerate() {
                    *t = (x[i] / scale).powi(2 + j as i32);
                }
                let v = basis.row_mut(j);
                reject(affine, v);
                let (prior, current) = basis.as_mut_slice().split_at_mut(j * x.len());
                let v = &mut current[..x.len()];
                for q in prior.chunks_exact(x.len()) {
                    axpy(-dot(v, q), q, v);
                }
                let length = norm(v);
                if !(length > 1e-10) {
                    break;
                }
                for t in v.iter_mut() {
                    *t /= length;
                }
                score += dot(v, direction).powi(2);
            }
            if score > best {
                pick = Some(axis);
                best = score;
            }
        }
        pick
    }

    pub(super) fn continuous_product(&self) -> Option<Expr> {
        use Link::*;
        let d = self.cols.dimension();
        let n = self.y.len();
        if self.complement.rows() < 24 {
            return None;
        }
        let (pivot, power) = self.leading_zero()?;
        let t = self.cols.col(pivot).iter().map(|u| u.powi(power)).collect::<Vec<_>>();
        let multiplier = Expr::sym(pivot).powi(power.into());
        let target = Target::Divisor { t: &t, y: self.y, complement: &self.complement };
        let mut columns = std::array::from_fn(|_| vec![0.; n]);
        let mut carriers = vec![];
        let scale = max_abs(&t).recip();
        for axis in 0..d {
            let x = self.cols.col(axis);
            let rate = [scale, max_abs(x).recip()];
            for outer in [Sin, Tanh] {
                for inner in [Sin, Cos, Exp] {
                    if let Some((loss, gate)) = target.fit(x, Gate { axis, inner, outer, rate }, &mut columns)
                        && loss < 1e-5
                    {
                        carriers.push((loss, gate));
                    }
                }
            }
        }
        if carriers.is_empty() {
            return None;
        }
        carriers.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let affine = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { self.cols.col(j)[i] });
        let q = qr(&affine).0.t();
        for (_, u) in carriers.into_iter().take(3) {
            let mut r: Vec<_> = (0..n).map(|i| self.y[i] / u.jet(t[i], self.cols.col(u.axis)[i])[0]).collect();
            if let Some(law) = self.lookup(&r, |inside| u.expr(Expr::float, multiplier.clone()) * inside) {
                return Some(law);
            }
            reject(&q, &mut r);
            let size = norm(&r);
            if !size.is_normal() {
                continue;
            }
            r.iter_mut().for_each(|v| *v /= size);
            let target = Target::Addend { affine: &q, direction: &r };
            let mut gates = Vec::new();
            let Some(axis) = self.nonlinear_axis(&q, &r) else { continue };
            let x = self.cols.col(axis);
            let unit = max_abs(x).recip();
            for outer in [Sin, Cos, Exp, Tanh] {
                for inner in [Sin, Cos, Exp] {
                    let best = [1., std::f64::consts::FRAC_PI_4, std::f64::consts::FRAC_PI_2]
                        .into_iter()
                        .filter_map(|a| target.fit(x, Gate { axis, inner, outer, rate: [a, unit] }, &mut columns))
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    if let Some((loss, gate)) = best
                        && loss < 1e-3
                    {
                        gates.push((loss, gate));
                    }
                }
            }
            gates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for (_, v) in gates.into_iter().take(4) {
                if let Some(law) = self.refit_product(u, v, &multiplier, &t, &affine) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn refit_product(&self, mut u: Gate, mut v: Gate, multiplier: &Expr, t: &[f64], affine: &Mat) -> Option<Expr> {
        let (n, d) = affine.shape();
        let mut linear = Mat::zeros(n, d + 1);
        let mut jac = Mat::zeros(n, d + 5);
        let mut residual = vec![0.; n];
        let energy = dot(self.y, self.y);
        let mut bound = energy;
        let mut it = 0;
        let beta = loop {
            for (i, &multiplier_value) in t.iter().enumerate() {
                let [f, a, b] = u.jet(multiplier_value, self.cols.col(u.axis)[i]);
                let [g, c, h] = v.jet(1., self.cols.col(v.axis)[i]);
                let row = linear.row_mut(i);
                for (p, w) in row.iter_mut().zip(affine.row(i)) {
                    *p = f * w;
                }
                row[d] = f * g;
                jac[(i, 0)] = g;
                jac.row_mut(i)[d + 1..].copy_from_slice(&[a, b, f * c, f * h]);
            }
            let fit = lstsq_gelsy(&linear, self.y, Some(1e-13)).ok()?;
            if fit.rank != d + 1 {
                return None;
            }
            let beta = fit.x;
            for (i, r) in residual.iter_mut().enumerate() {
                let row = jac.row_mut(i);
                let z = dot(&beta[..d], affine.row(i)) + beta[d] * row[0];
                row[..=d].copy_from_slice(linear.row(i));
                *r = self.y[i] - dot(&row[..=d], &beta);
                row[d + 1] *= z;
                row[d + 2] *= z;
                row[d + 3] *= beta[d];
                row[d + 4] *= beta[d];
            }
            let loss = dot(&residual, &residual);
            if loss <= 1e-26 * energy && bound <= 1e-26 * energy {
                break beta;
            }
            if !jac.is_finite() || it == 18 || (it > 1 && loss >= bound) {
                return None;
            }
            bound = loss;
            let delta = lstsq_gelsy(&jac, &residual, Some(1e-13)).ok()?;
            if delta.rank < jac.cols() {
                return None;
            }
            axpy(1., &delta.x[d + 1..d + 3], &mut u.rate);
            axpy(1., &delta.x[d + 3..], &mut v.rate);
            it += 1;
        };
        if !all_finite(&beta) || !all_finite(&u.rate) || !all_finite(&v.rate) {
            return None;
        }
        let cut = 1e-10 * energy.sqrt();
        let lengths = linear.col_norms();
        let active: Vec<_> = (0..=d).filter(|&j| beta[j].abs() * lengths[j] > cut).collect();
        if active.last() != Some(&d) {
            return None;
        }
        let fit = lstsq_gelsy(&linear.select_cols(&active), self.y, Some(1e-13)).ok()?;
        if fit.rank != active.len() || !all_finite(&fit.x) {
            return None;
        }
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let z = Expr::sum(active.iter().zip(&fit.x).map(|(&i, &b)| {
                let coeff = number(b);
                if i == d {
                    coeff * v.expr(number, Expr::one())
                } else if i == d - 1 {
                    coeff
                } else {
                    coeff * Expr::sym(i)
                }
            }));
            let law = u.expr(number, multiplier.clone()) * z;
            if self.accepts(&law) {
                return Some(law);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    #[test]
    fn free_rates_outside_and_inside_both_factors() {
        let truth = parse("sin(1.238*x2**3*cos(0.85*x1))*(1.93*x0-0.18*x3+0.76*sin(0.95*exp(1.12*x4)))").unwrap();
        let x = Mat::from_vec(128, 5, Generator::new(837).uniform_vec(0.012, 1., 640));
        let mut y = Columns::new(&x).eval(&truth);
        let found = Join::new(&x, &y).unwrap().continuous_product().unwrap();
        let test = Columns::new(&Mat::from_vec(160, 5, Generator::new(268).uniform_vec(-1.3, 1.4, 800)));
        assert!(fvu(&test.eval(&found), &test.eval(&truth)).unwrap() < 1e-19, "{found}");
        y[25] = -y[25];
        assert!(Join::new(&x, &y).unwrap().continuous_product().is_none());
    }
}
