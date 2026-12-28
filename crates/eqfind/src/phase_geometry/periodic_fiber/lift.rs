use super::{Expr, Fiber, Mat, PI, affine, dot, number};
use eqfind_core::linalg::{axpy, max_abs, median, qr_pivot};
use eqfind_linalg::inv;

#[derive(Clone, Copy)]
enum Input {
    Axis(usize),
    Product(usize, usize),
    Sin(usize),
    Cos(usize),
}

impl Input {
    fn at(self, r: &[f64]) -> f64 {
        match self {
            Self::Axis(i) => r[i],
            Self::Product(i, j) => r[i] * r[j],
            Self::Sin(i) => r[i].sin(),
            Self::Cos(i) => r[i].cos(),
        }
    }
    fn expr(self) -> Expr {
        match self {
            Self::Axis(i) => Expr::sym(i),
            Self::Product(i, j) => Expr::sym(i) * Expr::sym(j),
            Self::Sin(i) => Expr::sym(i).sin(),
            Self::Cos(i) => Expr::sym(i).cos(),
        }
    }
}

struct Sections<'a> {
    table: &'a Fiber<'a>,
    rows: Vec<(usize, f64)>,
    ordering: Vec<(f64, usize)>,
}

impl Sections<'_> {
    fn discover<const K: usize>(&mut self, axes: [Input; K]) -> Option<Expr> {
        let x = self.table.x;
        let point = |i: usize| axes.map(|a| a.at(x.row(i)));
        let mut energy = [0.; K];
        for &(i, _) in &self.rows {
            for (p, t) in energy.iter_mut().zip(point(i)) {
                *p += t * t;
            }
        }
        if !energy.iter().all(|u| u.is_normal()) {
            return None;
        }
        self.ordering.clear();
        for (k, &(i, _)) in self.rows.iter().enumerate() {
            let t = point(i);
            let r = (0..K).map(|j| t[j] * t[j] / energy[j]).sum::<f64>();
            self.ordering.push((r, k));
        }
        const NEAR: usize = 18;
        self.ordering.select_nth_unstable_by(NEAR, |a, b| a.0.total_cmp(&b.0));
        let section = |i: usize| self.rows[self.ordering[i].1];
        let rays = Mat::from_fn(K + 1, NEAR, |i, j| if i == 0 { 1. } else { axes[i - 1].at(x.row(section(j).0)) });
        let (_, _, p) = qr_pivot(&rays);
        let (origin, value) = section(p[0]);
        let center = value.acos();
        let base = point(origin);
        let a = Mat::from_fn(K, K, |i, j| rays[(j + 1, p[i + 1])] - base[j]);
        let inverse = inv(&a).ok()?;
        const SHIFTS: [f64; 5] = [0., 2. * PI, -2. * PI, 4. * PI, -4. * PI];
        const ROOTS: usize = 2 * SHIFTS.len();
        let mut cosets = [[0.; ROOTS]; K];
        for i in 0..K {
            let angle = section(p[i + 1]).1.acos();
            for (j, w) in SHIFTS.iter().enumerate() {
                cosets[i][2 * j] = w + angle - center;
                cosets[i][2 * j + 1] = w - angle - center;
            }
        }
        for mut code in 0..ROOTS.pow(K as u32) {
            let diff: [f64; K] = std::array::from_fn(|i| {
                let v = cosets[i][code % ROOTS];
                code /= ROOTS;
                v
            });
            let weights: [f64; K] = std::array::from_fn(|i| dot(inverse.row(i), &diff));
            let bias = center - dot(&weights, &base);
            let mut misses = 0;
            for &(i, v) in self.rows.iter().take(24) {
                if ((dot(&weights, &point(i)) + bias).cos() - v).abs() > 0.17 {
                    misses += 1;
                    if misses > 4 {
                        break;
                    }
                }
            }
            if misses <= 4
                && let Some(law) = self.refine(axes, weights, bias)
            {
                return Some(law);
            }
        }
        None
    }

    fn refine<const K: usize>(&self, axes: [Input; K], mut weights: [f64; K], mut bias: f64) -> Option<Expr> {
        let f = self.table;
        let d = f.a.cols();
        let mut low = f.trend.clone();
        let mut amp = f.gain.clone();
        let mut jac = Mat::zeros(f.y.len(), 2 * d + K + 1);
        let mut rhs = vec![0.; f.y.len()];
        for step in 0..12 {
            for (i, u) in f.a.row_iter().enumerate() {
                let a = axes.map(|p| p.at(f.x.row(i)));
                let (s, c) = (dot(&weights, &a) + bias).sin_cos();
                let g = dot(u, &amp);
                rhs[i] = f.y[i] - dot(u, &low) - g * c;
                let row = jac.row_mut(i);
                for (j, &z) in u.iter().enumerate() {
                    row[j] = z;
                    row[d + j] = z * c;
                }
                row[2 * d] = -g * s;
                for (z, v) in row[2 * d + 1..].iter_mut().zip(a) {
                    *z = -g * s * v;
                }
            }
            if step >= 5 && max_abs(&rhs) > 1e-4 * max_abs(f.y) {
                return None;
            }
            let h = super::super::solve(&mut jac, &rhs)?;
            axpy(1., &h[..d], &mut low);
            axpy(1., &h[d..2 * d], &mut amp);
            bias += h[2 * d];
            axpy(1., &h[2 * d + 1..], &mut weights);
            if max_abs(&h) < 1e-14 {
                break;
            }
        }
        let angle = Expr::sum(axes.into_iter().zip(weights).map(|(p, r)| number(r) * p.expr()));
        let quadrant = (bias / super::FRAC_PI_2).round();
        let signal = if (bias - quadrant * super::FRAC_PI_2).abs() < 2e-13 {
            match (quadrant as i64).rem_euclid(4) {
                0 => angle.cos(),
                1 => -angle.sin(),
                2 => -angle.cos(),
                _ => angle.sin(),
            }
        } else {
            (angle + number(bias.rem_euclid(2. * PI))).cos()
        };
        let law = affine(&low) + affine(&amp) * signal;
        let scale = median(&f.y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        super::super::finish(f.x, f.y, scale, |_| law.clone())
    }
}

pub(super) fn recover(f: &Fiber<'_>) -> Option<Expr> {
    let d = f.x.cols();
    if !(2..=6).contains(&d) {
        return None;
    }
    let n = f.rows.len() as f64;
    let energy = f.rows.iter().map(|p| p.1 * p.1).sum::<f64>() / n;
    if !(0.35..0.65).contains(&energy) || f.rows.iter().map(|p| p.1).sum::<f64>().abs() > 0.23 * n {
        return None;
    }
    let threshold = 0.25 * max_abs(&f.a.matvec(&f.gain));
    let rows: Vec<_> = f.rows.iter().copied().filter(|&(i, v)| v.abs() < 0.92 && dot(f.a.row(i), &f.gain).abs() > threshold).collect();
    if rows.len() < 48 {
        return None;
    }
    let mut parts = Sections { table: f, ordering: Vec::with_capacity(rows.len()), rows };
    for i in 0..d {
        for j in 0..d {
            if j == i {
                continue;
            }
            if let Some(law) = parts.discover([Input::Axis(i), Input::Product(i, j)]) {
                return Some(law);
            }
            if i >= j {
                continue;
            }
            for k in 0..d {
                if k == i || k == j {
                    continue;
                }
                for p in [Input::Sin(k), Input::Cos(k), Input::Axis(k)] {
                    if let Some(law) = parts.discover([Input::Axis(i), Input::Axis(j), p]) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}
