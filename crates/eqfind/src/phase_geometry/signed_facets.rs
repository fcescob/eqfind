use super::{Columns, Expr, Mat, all_finite, axpy, constant, dot, fvu, max_abs, predict};
use eqfind_core::linalg::{allclose, eigh, mean, solve_pos, std};

struct Panel {
    basis: Mat,
    signal: Vec<f64>,
    center: Vec<f64>,
    width: Vec<f64>,
    offset: f64,
    scale: f64,
}

fn regress(a: &Mat, y: &[f64]) -> Option<Vec<f64>> {
    solve_pos(&a.gram(), &a.tmatvec(y)).ok().filter(|v| all_finite(v))
}

fn residual(a: &Mat, beta: &[f64], y: &[f64]) -> Vec<f64> {
    a.row_iter().zip(y).map(|(r, t)| t - dot(r, beta)).collect()
}

fn curvature(beta: &[f64], d: usize) -> Option<(Vec<f64>, Mat)> {
    let mut h = Mat::zeros(d, d);
    let mut k = d + 1;
    for i in 0..d {
        for j in 0..=i {
            h[(i, j)] = beta[k] * if i == j { 1. } else { 0.5 };
            k += 1;
        }
    }
    eigh(&h).ok()
}

impl Panel {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        let d = x.cols();
        let p = (d + 1) * (d + 2) / 2;
        let n = y.len() as f64;
        let center: Vec<_> = (0..d).map(|j| x.col_iter(j).sum::<f64>() / n).collect();
        let width: Vec<_> = center.iter().enumerate().map(|(j, c)| (x.col_iter(j).map(|t| (t - c).powi(2)).sum::<f64>() / n).sqrt()).collect();
        let offset = mean(y);
        let scale = std(y);
        if !scale.is_normal() || width.iter().any(|v| !v.is_normal()) {
            return None;
        }
        let mut basis = Mat::zeros(y.len(), p);
        for (u, r) in x.row_iter().zip(basis.as_mut_slice().chunks_exact_mut(p)) {
            r[0] = 1.;
            let mut k = d + 1;
            for i in 0..d {
                r[i + 1] = (u[i] - center[i]) / width[i];
                for j in 0..=i {
                    r[k] = r[i + 1] * r[j + 1];
                    k += 1;
                }
            }
        }
        let signal = y.iter().map(|t| (t - offset) / scale).collect();
        Some(Self { basis, signal, center, width, offset, scale })
    }

    fn search(&self, x: &Mat, y: &[f64]) -> Option<Expr> {
        let d = x.cols();
        let m = d + 1;
        let beta = regress(&self.basis, &self.signal)?;
        let residual = residual(&self.basis, &beta, &self.signal);
        let loss = dot(&residual, &residual) / y.len() as f64;
        if !(1e-22..0.65).contains(&loss) {
            return None;
        }
        let (values, vectors) = curvature(&beta, d)?;
        let (a, b, neg) = if values[0].abs() > values[d - 1].abs() { (0, 1, d - 1) } else { (d - 1, d - 2, 0) };
        let noise = (loss * d as f64 / y.len() as f64).sqrt();
        let tail = values.iter().enumerate().filter(|(i, _)| ![a, b, neg].contains(i)).map(|(_, v)| v * v).sum::<f64>();
        if values[a].abs() > 1.5 * noise && tail < 4. * noise * noise {
            let mut seeds = Seeds::new(self, true);
            let mut folds = vec![0.; 2 * m];
            if values[b] * values[a] > 0. {
                for (i, j) in [(a, b), (b, a)] {
                    let size = (values[j] / values[i]).sqrt();
                    let mix = (-values[neg] / values[i]).clamp(0., 1.).sqrt();
                    for shift in [0., mix, -mix] {
                        for l in 0..d {
                            folds[l + 1] = vectors[(l, i)] + shift * vectors[(l, neg)];
                            folds[m + l + 1] = size * vectors[(l, j)];
                        }
                        seeds.orient(&mut folds);
                        if mix == 0. {
                            break;
                        }
                    }
                }
            }
            if let Some(law) = seeds.refine(x, y, 0.55) {
                return Some(law);
            }
            if values[b] * values[a].signum() < 2. * noise {
                seeds.best.clear();
                seeds.secondary(&vectors.col(a));
                if let Some(law) = seeds.refine(x, y, 0.55) {
                    return Some(law);
                }
            }
        }
        let mut single = Seeds::new(self, false);
        let mut fold = vec![0.; m];
        for j in 0..d {
            fold[j + 1] = vectors[(j, a)];
        }
        single.add(&fold);
        let weight = Mat::from_fn(y.len(), 2 * d, |i, j| {
            let u = self.basis[(i, 1 + j % d)];
            residual[i] * if j < d { u } else { u * u - 1. }
        });
        let cross = self.basis.t_matmul(&weight);
        for offset in [0, d] {
            let slices = Mat::from_fn(d * d, d, |jk, i| {
                let j = jk / d;
                let k = jk % d;
                let a = i.max(j);
                cross[(m + a * (a + 1) / 2 + i.min(j), offset + k)]
            });
            let (_, rays) = eigh(&slices.gram()).ok()?;
            for j in 0..d {
                fold[j + 1] = rays[(j, d - 1)];
            }
            single.add(&fold);
        }
        single.refine(x, y, 0.7 * loss)
    }

    fn polynomial(&self, coeff: &[f64], scale: f64, offset: f64, number: fn(f64) -> Expr) -> Expr {
        let d = self.center.len();
        let mut b = coeff[..=d].to_vec();
        let mut k = d + 1;
        let mut result = Expr::zero();
        let tolerance = 1e-13 * max_abs(coeff);
        if coeff.len() > k {
            for i in 0..d {
                for j in 0..=i {
                    if coeff[k].abs() > tolerance {
                        let v = coeff[k] / (self.width[i] * self.width[j]);
                        b[i + 1] -= v * self.width[i] * self.center[j];
                        b[j + 1] -= v * self.width[j] * self.center[i];
                        b[0] -= v * self.center[i] * self.center[j];
                        result = result + number(scale * v) * Expr::sym(i) * Expr::sym(j);
                    }
                    k += 1;
                }
            }
        }
        for i in 0..d {
            if b[i + 1].abs() > tolerance {
                let v = b[i + 1] / self.width[i];
                b[0] -= v * self.center[i];
                result = result + number(scale * v) * Expr::sym(i);
            }
        }
        let bias = offset + scale * b[0];
        if bias.abs() > 1e-13 * (offset.abs() + scale.abs() * max_abs(coeff)) {
            result = result + number(bias);
        }
        result
    }

    fn replay(&self, x: &Mat, y: &[f64], trend: &[f64], gain: &[f64], c: &[f64], d: &[f64]) -> Option<Expr> {
        let scale = c[1..].iter().zip(&self.width).map(|(v, w)| (v / w).abs()).fold(0., f64::max);
        if !scale.is_normal() {
            return None;
        }
        let cols = Columns::new(x);
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let mut g = self.polynomial(c, scale.recip(), 0., number);
            if !d.is_empty() {
                g = g + self.polynomial(d, scale.recip(), 0., number).abs();
            }
            let law = self.polynomial(trend, self.scale, self.offset, number) + self.polynomial(gain, scale * self.scale, 0., number) * g.abs();
            if let Some(predicted) = predict(&law, &cols)
                && fvu(&predicted, y).is_some_and(|v| v <= 1e-22)
                && allclose(&predicted, y, 1e-10, 1e-12 * self.scale.min(1.))
            {
                return Some(law);
            }
        }
        None
    }
}

struct Seeds<'a> {
    panel: &'a Panel,
    trend: usize,
    shape: usize,
    linear: Mat,
    best: Vec<(f64, Vec<f64>)>,
}

impl<'a> Seeds<'a> {
    fn new(panel: &'a Panel, nested: bool) -> Self {
        let m = panel.center.len() + 1;
        let trend = if nested { m } else { panel.basis.cols() };
        let mut linear = Mat::zeros(panel.signal.len(), trend + m);
        for (i, row) in panel.basis.row_iter().enumerate() {
            linear.row_mut(i)[..trend].copy_from_slice(&row[..trend]);
        }
        Self { panel, trend, shape: if nested { 2 * m } else { m }, linear, best: Vec::new() }
    }

    fn orient(&mut self, folds: &mut [f64]) {
        self.add(folds);
        for t in &mut folds[..self.shape / 2] {
            *t = -*t;
        }
        self.add(folds);
    }

    fn add(&mut self, folds: &[f64]) {
        let m = self.panel.center.len() + 1;
        let (c, d) = folds.split_at(m);
        for (i, row) in self.panel.basis.row_iter().enumerate() {
            let g = (dot(c, &row[..m]) + dot(d, &row[..d.len()]).abs()).abs();
            for (v, &u) in self.linear.row_mut(i)[self.trend..].iter_mut().zip(row) {
                *v = u * g;
            }
        }
        let Some(mut beta) = regress(&self.linear, &self.panel.signal) else { return };
        let loss = self.linear.row_iter().zip(&self.panel.signal).map(|(r, t)| (dot(r, &beta) - t).powi(2)).sum::<f64>();
        let index = self.best.partition_point(|(e, _)| *e <= loss);
        if index < 3 {
            beta.extend_from_slice(folds);
            self.best.insert(index, (loss, beta));
            self.best.truncate(3);
        }
    }

    fn secondary(&mut self, axis: &[f64]) {
        let d = axis.len();
        let m = d + 1;
        let n = self.panel.signal.len();
        let z: Vec<_> = self.panel.basis.row_iter().map(|r| dot(axis, &r[1..m])).collect();
        for (i, &v) in z.iter().enumerate() {
            let (r, a) = self.linear.row_mut(i).split_at_mut(m);
            for (dst, &x) in a.iter_mut().zip(r.iter()) {
                *dst = x * v.abs();
            }
        }
        let Some(beta) = regress(&self.linear, &self.panel.signal) else { return };
        let r = residual(&self.linear, &beta, &self.panel.signal);
        let gain = &beta[m..];
        let mut aux = Mat::zeros(n, self.panel.basis.cols());
        for (i, row) in self.panel.basis.row_iter().enumerate() {
            let w = z[i].signum() * dot(gain, &row[..m]);
            axpy(w, row, aux.row_mut(i));
        }
        let mut folds = vec![0.; 2 * m];
        if let Some((values, vectors)) = regress(&aux, &r).and_then(|b| curvature(&b, d)) {
            let hidden = if values[0].abs() > values[d - 1].abs() { 0 } else { d - 1 };
            let size = values[hidden] * (2. * std::f64::consts::PI).sqrt();
            folds[1..m].copy_from_slice(axis);
            for j in 0..d {
                folds[m + 1 + j] = vectors[(j, hidden)] * size;
            }
            self.orient(&mut folds);
        }

        let mut design = Mat::zeros(n, 2 * m - 1);
        for (i, row) in self.panel.basis.row_iter().enumerate() {
            let w = dot(&gain[1..], &row[1..m]);
            let (t, a) = design.row_mut(i).split_at_mut(m);
            t.copy_from_slice(&row[..m]);
            axpy(w, &row[1..m], a);
        }
        if let Some(b) = regress(&design, &r) {
            folds[1..m].copy_from_slice(&b[m..]);
            folds[m + 1..].copy_from_slice(axis);
            self.orient(&mut folds);
        }
    }

    fn refine(&mut self, x: &Mat, y: &[f64], threshold: f64) -> Option<Expr> {
        let m = x.cols() + 1;
        let p = self.trend;
        let n = y.len();
        if self.best.first()?.0 > threshold * n as f64 {
            return None;
        }
        let mut jac = Mat::zeros(n, p + m + self.shape);
        for (i, r) in self.panel.basis.row_iter().enumerate() {
            jac.row_mut(i)[..p].copy_from_slice(&r[..p]);
        }
        let mut rhs = vec![0.; n];
        for (loss, v) in &mut self.best {
            if *loss > threshold * n as f64 {
                break;
            }
            let mut damping = 1e-3;
            for iter in 0..12 {
                let (t, rest) = v.split_at(p);
                let (gain, folds) = rest.split_at(m);
                let (c, d) = folds.split_at(m);
                let mut outer = 0;
                let mut inner = 0;
                for (i, row) in self.panel.basis.row_iter().enumerate() {
                    let h = dot(d, &row[..d.len()]);
                    let g = dot(c, &row[..m]) + h.abs();
                    let a = dot(gain, &row[..m]);
                    outer += usize::from(g > 0.);
                    inner += usize::from(h > 0.);
                    rhs[i] = self.panel.signal[i] - dot(t, &row[..p]) - a * g.abs();
                    let grad = jac.row_mut(i);
                    let slope = a * g.signum();
                    for (dst, s) in grad[p..].chunks_exact_mut(m).zip([g.abs(), slope, slope * h.signum()]) {
                        for (v, &u) in dst.iter_mut().zip(row) {
                            *v = s * u;
                        }
                    }
                }
                if outer.min(n - outer) < m || (!d.is_empty() && inner.min(n - inner) < m) {
                    break;
                }
                let e = dot(&rhs, &rhs) / n as f64;
                if e < 1e-29 {
                    if let Some(law) = self.panel.replay(x, y, t, gain, c, d) {
                        return Some(law);
                    }
                    break;
                }
                if !e.is_finite() || iter == 4 && e > 0.1 * threshold || iter == 8 && e > 1e-6 * threshold {
                    break;
                }
                let mut gram = jac.gram();
                for j in p + m..gram.rows() {
                    gram[(j, j)] *= 1. + damping;
                }
                let Ok(step) = solve_pos(&gram, &jac.tmatvec(&rhs)) else { break };
                axpy(1., &step, v);
                damping = (damping * 0.2_f64).max(1e-9);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(2..=8).contains(&d) || y.len() < 3 * (d + 1) * (d + 6) / 2 || !x.is_finite() || !all_finite(y) {
        return None;
    }
    Panel::new(x, y)?.search(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, law: impl Fn(&[f64]) -> f64) {
        let draw = |seed, n, width: f64| Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-width, width, n * d));
        let train = draw(7322, 302, 1.4);
        let mut y: Vec<_> = train.row_iter().map(&law).collect();
        let fit = propose(&train, &y).unwrap();
        let test = draw(81, 143, 4.7);
        let expected: Vec<_> = test.row_iter().map(law).collect();
        assert!(fvu(&Columns::new(&test).eval(&fit), &expected).unwrap() < 1e-22, "{fit}");
        y[245] *= -1.;
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn overlapping_planes_and_signed_gain() {
        transfer(5, |x| {
            let a = -1.3 + 0.9 * x[1] + 0.58 * x[2] - 0.22 * x[3];
            let c = x[4] - 0.4 * x[0] + 0.25 * x[2] + 0.1;
            let d = 0.35 * x[0] + 1.4 * x[3] - 0.12;
            1.7 * x[0] - x[1] + a * (c - d.abs()).abs()
        });
    }

    #[test]
    fn weak_inner_plane_with_negative_gain() {
        transfer(5, |x| {
            let c = 2.7 * x[0] - 0.2 * x[4];
            let d = 0.65 * x[2] + 0.3 * x[3];
            x[1] - (1.42 + 0.87 * x[1] - 0.18 * x[4]) * (c + d.abs()).abs()
        });
    }

    #[test]
    fn even_hinge_below_cross_terms() {
        transfer(3, |x| {
            let c = 1.3 * x[0] - 0.49 * x[2];
            -3.2 * x[2] * x[1] + x[0] - 0.84 * c.abs()
        });
    }

    #[test]
    fn quadratic_drift_does_not_fix_hinge_orientation() {
        transfer(4, |x| {
            let a = 1.1 + 1.35 * x[0] - 0.7 * x[1];
            let c = 1.7 * x[2] + 0.74 * x[1] - 0.41 * x[3] + 0.23;
            3.2 * x[3] * x[1] - 2. * x[0] * x[0] + 3.8 + a * c.abs()
        });
    }
}
