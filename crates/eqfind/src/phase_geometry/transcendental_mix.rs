use super::{Expr, Mat, all_finite, axpy, dot, finish, max_abs, norm, qr, solve};

mod powers;

fn reject(q: &Mat, z: &mut [f64]) {
    for row in q.row_iter() {
        axpy(-dot(row, z), row, z);
    }
}

fn residual(q: &Mat, z: &[f64]) -> Vec<f64> {
    let mut r = z.to_vec();
    reject(q, &mut r);
    r
}

fn project(q: &Mat, v: &Mat, w: &[f64]) -> Mat {
    let mut out = Mat::from_fn(v.cols(), v.rows(), |j, i| w[i] * v[(i, j)]);
    for col in out.as_mut_slice().chunks_exact_mut(w.len()) {
        reject(q, col);
    }
    out.t()
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    h: Mat,
    scale: f64,
}

impl Data<'_> {
    fn term(&self, j: usize) -> Expr {
        if j == 0 {
            Expr::one()
        } else if j <= self.x.cols() {
            Expr::sym(j - 1)
        } else {
            Expr::sym(j - 1 - self.x.cols()).abs().log()
        }
    }

    fn target(&self) -> &[f64] {
        &self.y[..self.h.rows()]
    }

    fn replay(&self, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        finish(self.x, self.y, self.scale, law)
    }
}

fn linear(beta: &[f64], number: fn(f64) -> Expr, term: impl Fn(usize) -> Expr) -> Expr {
    Expr::sum(beta.iter().enumerate().filter(|&(_, b)| *b != 0.).map(|(j, &b)| number(b) * term(j)))
}

fn prune(lengths: &[f64], b: &mut [f64], tolerance: f64) {
    let peak = lengths.iter().zip(b.iter()).map(|(s, v)| s * v.abs()).fold(0., f64::max);
    for (s, v) in lengths.iter().zip(b) {
        if s * v.abs() <= tolerance * peak {
            *v = 0.;
        }
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Product,
    Fraction,
}

fn couple(y: &[f64], u: &Mat, v: &Mat, w: &[f64], mut b: Vec<f64>, mode: Mode) -> Option<(Vec<f64>, Vec<f64>)> {
    let norms = v.col_norms();
    prune(&norms, &mut b, 2e-7);
    let ids: Vec<_> = (0..b.len()).filter(|&j| b[j] != 0.).collect();
    if ids.is_empty() {
        return None;
    }
    let n = y.len();
    let mut s = Mat::zeros(n, u.cols() + ids.len());
    let mut rhs = vec![0.; n];
    let mut init = Mat::zeros(n, u.cols());
    for i in 0..n {
        let d = dot(v.row(i), &b);
        let (a, c) = match mode {
            Mode::Product => (d, w[i] * d),
            Mode::Fraction => (1., w[i] / d),
        };
        rhs[i] = y[i] - c;
        for (z, t) in init.row_mut(i).iter_mut().zip(u.row(i)) {
            *z = a * t;
        }
    }
    let mut p = solve(&mut init, &rhs)?;
    let size = norm(y);
    for step in 0..6 {
        for i in 0..n {
            let t = dot(u.row(i), &p);
            let d = dot(v.row(i), &b);
            let (z, dp, db) = match mode {
                Mode::Product => ((t + w[i]) * d, d, t + w[i]),
                Mode::Fraction => (t + w[i] / d, 1., -w[i] / d.powi(2)),
            };
            rhs[i] = y[i] - z;
            let (a, c) = s.row_mut(i).split_at_mut(p.len());
            for (g, k) in a.iter_mut().zip(u.row(i)) {
                *g = dp * k;
            }
            for (g, &j) in c.iter_mut().zip(&ids) {
                *g = db * v[(i, j)];
            }
        }
        let err = norm(&rhs);
        if err > 0.01 * size || !err.is_finite() {
            return None;
        }
        if step >= 1 && err < 2e-14 * size {
            break;
        }
        let delta = solve(&mut s, &rhs)?;
        axpy(1., &delta[..p.len()], &mut p);
        for (&j, g) in ids.iter().zip(&delta[p.len()..]) {
            b[j] += g;
        }
    }
    prune(&u.col_norms(), &mut p, 1e-10);
    prune(&norms, &mut b, 1e-8);
    Some((p, b))
}

#[derive(Clone, Copy)]
struct Clock {
    axis: usize,
    cosine: bool,
}

impl Clock {
    fn expr(self, data: &Data<'_>) -> Expr {
        let x = data.term(self.axis);
        if self.cosine { x.cos() } else { x.sin() }
    }
}

struct Poles {
    names: Vec<Clock>,
    waves: Mat,
}

impl Poles {
    fn new(h: &Mat) -> Self {
        let mut names = Vec::new();
        for axis in 1..h.cols() {
            names.extend([false, true].map(|cosine| Clock { axis, cosine }));
        }
        let waves = Mat::from_fn(names.len(), h.rows(), |j, i| {
            let clock = names[j];
            let t = h[(i, clock.axis)];
            if clock.cosine { t.cos() } else { t.sin() }
        });
        Self { names, waves }
    }

    fn divisors(&self) -> impl Iterator<Item = (usize, &[f64])> {
        self.waves.row_iter().enumerate().filter(|(_, s)| s.iter().any(|&v| v < 0.) && s.iter().any(|&v| v > 0.) && !s.contains(&0.))
    }

    fn additive(&self, data: &Data<'_>, q: &Mat, r: &[f64]) -> Option<Expr> {
        let h = &data.h;
        let y = data.target();
        let n = y.len();
        let k = h.cols();
        let mut best = 0.85 * norm(r);
        let mut first = None;
        for (j, g) in self.divisors() {
            let mut t = Mat::from_fn(k, n, |l, i| h[(i, l)] / g[i]);
            for col in t.as_mut_slice().chunks_exact_mut(n) {
                reject(q, col);
            }
            let loss = norm(&residual(&qr(&t.t()).0.t(), r));
            if loss < best {
                best = loss;
                first = Some(j);
            }
        }
        let first = first?;
        let g = self.waves.row(first);
        for (j, f) in self.divisors() {
            if j == first {
                continue;
            }
            let design = Mat::from_fn(n, 3 * k, |i, l| h[(i, l % k)] / [1., g[i], f[i]][l / k]);
            if norm(&residual(&qr(&design).0.t(), y)) > 1e-9 * norm(r) {
                continue;
            }
            let Some(mut beta) = solve(&mut design.clone(), y) else { continue };
            prune(&design.col_norms(), &mut beta, 1e-9);
            let ids: Vec<_> = (0..beta.len()).filter(|&j| beta[j] != 0.).collect();
            let mut a = design.select_cols(&ids);
            for (&l, v) in ids.iter().zip(solve(&mut a, y)?) {
                beta[l] = v;
            }
            if let Some(law) = data.replay(|number| {
                let part = |i| linear(&beta[i * k..(i + 1) * k], number, |j| data.term(j));
                part(0) + part(1) / self.names[first].expr(data) + part(2) / self.names[j].expr(data)
            }) {
                return Some(law);
            }
        }
        None
    }

    fn fraction(&self, data: &Data<'_>, trend: &[usize]) -> Option<Expr> {
        let h = &data.h;
        let y = data.target();
        let n = y.len();
        let k = h.cols();
        let u = Mat::from_fn(n, trend.len(), |i, j| h[(i, trend[j])]);
        let r = residual(&qr(&u).0.t(), y);
        let mut pairs = Vec::new();
        for &j in trend {
            for l in 0..k {
                if l >= j || !trend.contains(&l) {
                    pairs.push((j, l));
                }
            }
        }
        let width = pairs.len();
        if n < 2 * (width + k) + 10 {
            return None;
        }
        let mut z = vec![0.; n];
        for (j, g) in self.divisors() {
            let a = Mat::from_fn(n, 2 * width, |i, l| {
                let (s, t) = pairs[l % width];
                h[(i, s)] * h[(i, t)] * if l < width { g[i] } else { 1. }
            });
            let q = qr(&a).0.t();
            let mut v = Mat::from_fn(n, 2 * k, |i, l| h[(i, l % k)] * if l < k { g[i] } else { 1. });
            let m = project(&q, &v, &r);
            let span = qr(&m).0.t();
            for (i, &v0) in g.iter().enumerate() {
                for entry in v.row_mut(i) {
                    *entry /= v0;
                }
            }
            for (t, f) in self.waves.row_iter().enumerate() {
                for i in 0..n {
                    z[i] = f[i] * g[i];
                }
                reject(&q, &mut z);
                let length = norm(&z);
                if length < 1e-10 || norm(&residual(&span, &z)) > 0.025 * length {
                    continue;
                }
                let Some(b) = solve(&mut m.clone(), &z) else { continue };
                if let Some((p, b)) = couple(y, &u, &v, f, b, Mode::Fraction)
                    && let Some(law) = data.replay(|number| {
                        let base = linear(&p, number, |i| data.term(trend[i]));
                        let den = linear(&b[..k], number, |i| data.term(i)) + linear(&b[k..], number, |i| data.term(i)) / self.names[j].expr(data);
                        base + self.names[t].expr(data) / den
                    })
                {
                    return Some(law);
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
enum Join {
    Plus,
    Minus,
    Times,
}

#[derive(Clone, Copy)]
enum Wave {
    Sin,
    Cos,
    SinSin,
    SinCos,
    CosSin,
    CosCos,
}

impl Wave {
    fn value(self, s: f64, c: f64) -> f64 {
        match self {
            Self::Sin => s,
            Self::Cos => c,
            Self::SinSin => s.sin(),
            Self::SinCos => c.sin(),
            Self::CosSin => s.cos(),
            Self::CosCos => c.cos(),
        }
    }

    fn expr(self, t: Expr) -> Expr {
        match self {
            Self::Sin => t.sin(),
            Self::Cos => t.cos(),
            Self::SinSin => t.sin().sin(),
            Self::SinCos => t.cos().sin(),
            Self::CosSin => t.sin().cos(),
            Self::CosCos => t.cos().cos(),
        }
    }
}

fn sideband(data: &Data<'_>, axes: [usize; 5], u: &Mat) -> Option<Expr> {
    let y = data.target();
    let n = y.len();
    let k = u.cols();
    let v = Mat::from_fn(n, 2 * k - 1, |i, j| if j < k { u[(i, j)] } else { u[(i, 1)] * u[(i, j - k + 1)] });
    let mut pairs = Vec::new();
    for j in 0..k {
        for l in j..k {
            pairs.push((j, l, 0));
            if j > 0 {
                pairs.push((j, l, 1));
            }
        }
    }
    let smooth = Mat::from_fn(n, pairs.len(), |i, j| {
        let (a, b, c) = pairs[j];
        u[(i, a)] * u[(i, b)] * u[(i, c)]
    });
    let q = qr(&smooth).0.t();
    let mut targets = Vec::new();
    for gate in 0..k {
        let z: Vec<_> = (0..n).map(|i| y[i] * u[(i, 1)] / u[(i, gate)]).collect();
        if !all_finite(&z) {
            continue;
        }
        let r = residual(&q, &z);
        let size = norm(&r);
        let scale = norm(&z);
        if size > 1e-10 * scale && size < 0.08 * scale {
            targets.push((gate, r, size));
        }
    }
    if targets.is_empty() {
        return None;
    }
    let mut turns = vec![(0., 0.); n];
    let mut w = vec![0.; n];
    for (a, b) in [(1, 2), (1, 4), (2, 3)] {
        for join in [Join::Plus, Join::Minus, Join::Times] {
            for (i, phase) in turns.iter_mut().enumerate() {
                let (l, r) = (u[(i, a)], u[(i, b)]);
                *phase = match join {
                    Join::Plus => l + r,
                    Join::Minus => l - r,
                    Join::Times => l * r,
                }
                .sin_cos();
            }
            for wave in [Wave::Sin, Wave::Cos, Wave::SinSin, Wave::SinCos, Wave::CosSin, Wave::CosCos] {
                for (val, &(s, c)) in w.iter_mut().zip(&turns) {
                    *val = wave.value(s, c);
                }
                let mean = w.iter().sum::<f64>() / n as f64;
                let size = w.iter().map(|t| (t - mean).powi(2)).sum::<f64>().sqrt();
                if !targets.iter().any(|(_, r, length)| dot(r, &w).abs() > 0.38 * length * size) {
                    continue;
                }
                let m = project(&q, &v, &w);
                let span = qr(&m).0.t();
                for (gate, r, length) in &targets {
                    if norm(&residual(&span, r)) > 1e-7 * length {
                        continue;
                    }
                    let Some(b0) = solve(&mut m.clone(), r) else { continue };
                    let physical = Mat::from_fn(n, v.cols(), |i, j| v[(i, j)] * u[(i, *gate)] / u[(i, 1)]);
                    let Some((p, beta)) = couple(y, u, &physical, &w, b0, Mode::Product) else { continue };
                    if let Some(law) = data.replay(|number| {
                        let term = |i: usize| data.term(axes[i]);
                        let phase = match join {
                            Join::Plus => term(a) + term(b),
                            Join::Minus => term(a) - term(b),
                            Join::Times => term(a) * term(b),
                        };
                        let mix = wave.expr(phase) + linear(&p, number, term);
                        let carrier = linear(&beta[..k], number, term) / term(1) + linear(&beta[k..], number, |j| term(j + 1));
                        term(*gate) * carrier * mix
                    }) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(2..=4).contains(&d) || y.len() < 80 || x.rows() != y.len() {
        return None;
    }
    let n = y.len().min(128);
    let h = Mat::from_fn(n, 2 * d + 1, |i, j| match j {
        0 => 1.,
        _ if j <= d => x[(i, j - 1)],
        _ => x[(i, j - d - 1)].abs().ln(),
    });
    let scale = max_abs(y);
    if !h.is_finite() || !(1e-40..1e40).contains(&scale) {
        return None;
    }
    let data = Data { x, y, h, scale };
    let y = data.target();
    let mean = y.iter().sum::<f64>() / n as f64;
    let spread = y.iter().map(|t| (t - mean).powi(2)).sum::<f64>().sqrt();
    let q = qr(&data.h).0.t();
    let r = residual(&q, y);
    let length = norm(&r);
    if length <= 1e-11 * norm(y) {
        return None;
    }
    let rms = length / (n as f64).sqrt();
    if max_abs(&r) > 3.6 * rms && r.iter().filter(|v| v.abs() < 0.4 * rms).count() * 2 > n {
        let poles = Poles::new(&data.h);
        if length < 0.04 * spread {
            let mut affine = Mat::from_fn(n, d + 1, |i, j| data.h[(i, j)]);
            let norms = affine.col_norms();
            if let Some(c) = solve(&mut affine, y) {
                let threshold = 0.001 * norm(y);
                let trend: Vec<_> = (0..=d).filter(|&j| c[j].abs() * norms[j] > threshold).collect();
                if !trend.is_empty()
                    && let Some(law) = poles.fraction(&data, &trend)
                {
                    return Some(law);
                }
            }
        }
        if let Some(law) = poles.additive(&data, &q, &r) {
            return Some(law);
        }
    }
    if let Some(law) = powers::identify(&data) {
        return Some(law);
    }
    if length > 0.45 * spread {
        return None;
    }
    for a in 1..=d {
        for b in a + 1..=d {
            let mut axes = [0, a, b, d + a, d + b];
            let mut u = Mat::from_fn(n, axes.len(), |i, j| data.h[(i, axes[j])]);
            if norm(&residual(&qr(&u).0.t(), y)) > 0.45 * spread {
                continue;
            }
            if let Some(law) = sideband(&data, axes, &u) {
                return Some(law);
            }
            axes.swap(1, 2);
            axes.swap(3, 4);
            for row in u.as_mut_slice().chunks_exact_mut(axes.len()) {
                row.swap(1, 2);
                row.swap(3, 4);
            }
            if let Some(law) = sideband(&data, axes, &u) {
                return Some(law);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::{Columns, fvu};
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(sample: impl Fn(&[f64]) -> f64) {
        let draw = |seed, lo, hi| Mat::from_vec(268, 4, Generator::new(seed).uniform_vec(lo, hi, 4 * 268));
        let x = draw(36119, 9.5, 65.);
        let mut y: Vec<_> = x.row_iter().map(&sample).collect();
        let law = propose(&x, &y).expect("lost mixed coordinates");
        let test = draw(7336, 2.8, 118.);
        let expected: Vec<_> = test.row_iter().map(&sample).collect();
        let err = fvu(&Columns::new(&test).eval(&law), &expected).unwrap();
        assert!(err < 1e-18, "{law}, {err}");
        y[11] = -y[11];
        assert!(propose(&x, &y).is_none());
        y[11] = -y[11];
        y[174] += 0.25;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn nested_and_ordinary_sidebands() {
        transfer(|x| {
            let (a, b) = (x[3], x[1]);
            a.ln() * (1.3 + b.ln() - 0.31 * b / a) * (1.51 * b - 2.87 * a.ln() + (b + a.ln()).sin().sin())
        });
        transfer(|x| {
            let (a, b) = (x[2], x[0]);
            (0.32 * b + 1.6 * a.ln() / b) * (0.62 * a + 11. - 1.24 * b.ln() + (a * b).cos())
        });
        transfer(|x| {
            let (a, b) = (x[1], x[2]);
            (2.67 - a.ln() / b) * (1.3 * b + 5.2 * a.ln() - 0.91 * (a - b).cos().cos())
        });
    }

    #[test]
    fn different_inner_and_outer_clocks() {
        transfer(|x| 1.25 * x[3] - 0.73 * x[0] + x[2].ln().cos() / (2.1 * x[1] - 1.4 * x[2] + (0.5 * x[0].ln() - 0.33) / x[3].cos()));
        transfer(|x| 2.13 * x[1].ln() + (x[0] + 0.319 * x[3].ln()) / x[2].cos() + (1.3 - 0.21 * x[2]) / x[0].sin());
    }

    #[test]
    fn signed_binomials_and_reciprocal_power_drift() {
        transfer(|x| {
            let drift = -0.63 * x[1].ln() / x[2] + 0.39 * x[3].ln() / x[1];
            -1.19 * x[1].powf(1.5) * x[3].sqrt() * drift.exp() / ((1. + x[2].sqrt()) * (x[0].ln() + x[1] / x[2]))
        });
        transfer(|x| 0.83 * x[2].powi(2) * (x[1] + x[3].sqrt()) * (-2.15 * x[0].ln() / x[1]).exp() / (x[0].ln() + 1.).powi(2));
    }
}
