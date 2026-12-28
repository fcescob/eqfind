use super::super::trial::Normal;
use super::{Data, Expr, Mat, affine, dot, fill, norm, num, plane, solve};

#[derive(Clone, Copy)]
enum Phase {
    Laurent(usize, Option<usize>, Option<usize>),
    Fan(usize, usize, usize, f64, f64),
}

impl Phase {
    fn at(self, r: &[f64]) -> f64 {
        match self {
            Self::Laurent(i, factor, divisor) => r[i] * factor.map_or(1., |k| r[k]) / divisor.map_or(1., |k| r[k]),
            Self::Fan(i, j, k, a, b) => r[i] * (a * r[j] + b * r[k]),
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::Laurent(i, factor, divisor) => x(i) * factor.map_or_else(Expr::one, x) / divisor.map_or_else(Expr::one, x),
            Self::Fan(i, j, k, a, b) => x(i) * (num(a) * x(j) + num(b) * x(k)),
        }
    }
}

#[derive(Clone, Copy)]
struct Branch {
    j: usize,
    a: f64,
    b: f64,
}

struct Projection<'a, 'b> {
    data: &'a Data<'b>,
    weights: Vec<f64>,
    trig: Vec<(f64, f64)>,
    design: Mat,
    rhs: Vec<f64>,
}

impl Projection<'_, '_> {
    fn wave(&mut self, phase: Phase, rot: Option<Branch>) {
        for (pair, row) in self.trig.iter_mut().zip(self.data.x.row_iter()) {
            let q = phase.at(row) + rot.map_or(0., |r| (r.a + r.b * row[r.j]).asin());
            *pair = q.sin_cos();
        }
    }

    fn fit(&mut self, phase: Phase, divisor: Option<usize>, mut branch: Option<Branch>) -> Option<Expr> {
        let x = self.data.x;
        let m = x.cols() + 1;
        let n = self.rhs.len();
        for i in 0..n {
            let r = x.row(i);
            let (s, c) = self.trig[i];
            let w = self.weights[i];
            let dc = c * divisor.map_or(1., |j| r[j]);
            let (line, gain) = self.design.row_mut(i).split_at_mut(m);
            fill(line, r, w * dc);
            fill(gain, r, w * s);
            self.rhs[i] = self.data.y[i] * w * dc;
        }
        if let Ok(normal) = Normal::new(&self.design) {
            let mut image = self.design.tmatvec(&self.rhs);
            normal.reduce(&mut image);
            let share = 1. - dot(&image, &image) / dot(&self.rhs, &self.rhs);
            if share > if branch.is_some() { 0.18 * 0.18 * 1.001 } else { 1e-10 } {
                return None;
            }
        }
        let size = norm(&self.rhs);
        let mut beta = solve(&mut self.design, &self.rhs)?;
        let mut jac = None;
        for step in 0..12 {
            if step > 0 {
                self.wave(phase, branch);
            }
            for i in 0..n {
                let r = x.row(i);
                let (s, c) = self.trig[i];
                let d = divisor.map_or(1., |j| r[j]);
                self.rhs[i] = self.weights[i] * ((self.data.y[i] - plane(&beta[..m], r)) * d * c - plane(&beta[m..], r) * s);
            }
            let rel = norm(&self.rhs) / size;
            if rel < 1e-13 {
                let mut q = phase.expr();
                if let Some(Branch { j, a, b }) = branch {
                    q = q + (num(a) + num(b) * Expr::sym(j)).asin();
                }
                let gain = affine(&beta[m..]) / divisor.map_or_else(Expr::one, Expr::sym);
                return self.data.check(affine(&beta[..m]) + gain * q.tan());
            }
            let rot = branch.as_mut()?;
            if rel > 0.18 {
                return None;
            }
            let jac = jac.get_or_insert_with(|| Mat::zeros(n, 2 * m + 2));
            for i in 0..n {
                let r = x.row(i);
                let (s, c) = self.trig[i];
                let w = self.weights[i];
                let d = divisor.map_or(1., |j| r[j]);
                let z = rot.a + rot.b * r[rot.j];
                let (line, rest) = jac.row_mut(i).split_at_mut(m);
                fill(line, r, w * d * c);
                fill(&mut rest[..m], r, w * s);
                let g = w * ((self.data.y[i] - plane(&beta[..m], r)) * d * s + plane(&beta[m..], r) * c) / (1. - z * z).sqrt();
                rest[m] = g;
                rest[m + 1] = r[rot.j] * g;
            }
            let delta = solve(jac, &self.rhs)?;
            let (da, db) = (delta[2 * m], delta[2 * m + 1]);
            let mut gain = 1.;
            while x.col_iter(rot.j).any(|z| (rot.a + gain * da + (rot.b + gain * db) * z).abs() >= 1.) {
                gain *= 0.5;
                if gain < 1e-6 {
                    return None;
                }
            }
            rot.a += gain * da;
            rot.b += gain * db;
            for (p, step) in beta.iter_mut().zip(delta) {
                *p += gain * step;
            }
        }
        None
    }

    fn fans(&mut self) -> Option<Expr> {
        const ORDER: usize = 4;
        let d = self.data.x.cols();
        let n = self.data.x.rows().min(128);
        let score: Vec<_> = self.data.y[..n].iter().map(|y| 2. * (self.data.scale / self.data.scale.hypot(*y)).powi(2) - 1.).collect();
        let mut bank = vec![(0., 0.); d * ORDER * n];
        for i in 0..d {
            for j in 0..d {
                for (r, row) in self.data.x.row_iter().take(n).enumerate() {
                    let (s, c) = (2. * row[i] * row[j]).sin_cos();
                    let (mut u, mut v) = (s, c);
                    for p in 0..ORDER {
                        bank[(j * ORDER + p) * n + r] = (u, v);
                        (u, v) = (u * c + v * s, v * c - u * s);
                    }
                }
            }
            for j in 0..d * ORDER {
                for k in 0..j / ORDER * ORDER {
                    let (mut ss, mut cc) = (0., 0.);
                    for (r, &vote) in score.iter().enumerate() {
                        let (s, c) = bank[j * n + r];
                        let (u, v) = bank[k * n + r];
                        ss += vote * s * u;
                        cc += vote * c * v;
                    }
                    for sign in [-1., 1.] {
                        if (cc - sign * ss).abs() < 0.14 * n as f64 {
                            continue;
                        }
                        let phase = Phase::Fan(i, j / ORDER, k / ORDER, (j % ORDER + 1) as f64, sign * (k % ORDER + 1) as f64);
                        self.wave(phase, None);
                        if let Some(law) = self.fit(phase, None, None) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn search(data: &Data<'_>) -> Option<Expr> {
    let x = data.x;
    let d = x.cols();
    let n = 8 * (d + 2);
    let mut fit = Projection {
        data,
        weights: data.y[..n].iter().map(|t| t.hypot(data.scale).recip()).collect(),
        trig: vec![(0., 0.); n],
        design: Mat::zeros(n, 2 * (d + 1)),
        rhs: vec![0.; n],
    };
    for i in 0..d {
        for factor in (0..=i).map(Some).chain([None]) {
            for divisor in (0..d).map(Some).chain([None]) {
                if let Some(k) = divisor
                    && (k == i || Some(k) == factor || x.col_iter(k).any(|v| v == 0.))
                {
                    continue;
                }
                let phase = Phase::Laurent(i, factor, divisor);
                fit.wave(phase, None);
                if let Some(law) = fit.fit(phase, None, None) {
                    return Some(law);
                }
            }
        }
    }
    if let Some(law) = fit.fans() {
        return Some(law);
    }
    for j in 0..d {
        let (lo, hi) = x.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), z| (lo.min(z), hi.max(z)));
        if hi <= lo {
            continue;
        }
        for i in 0..d {
            if i == j {
                continue;
            }
            let phase = Phase::Laurent(i, None, None);
            for orient in [-1., 1.] {
                let b = orient * 1.98 / (hi - lo);
                let rot = Some(Branch { j, a: -0.5 * (hi + lo) * b, b });
                for divisor in (0..d).map(Some).chain([None]) {
                    fit.wave(phase, rot);
                    if let Some(law) = fit.fit(phase, divisor, rot) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}
