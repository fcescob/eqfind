use super::super::{
    PI,
    spectrum::strongest_real,
    trial::{Null, Stop, above},
};
use super::{Expr, Mat, ONE, Word, all_finite, axpy, dot, finish, max_abs, median, norm, ptp, solve};
use eqfind_core::linalg::svd;

struct Line {
    axis: usize,
    rate: f64,
    strength: f64,
    root: bool,
    mask: Word,
}

fn lines(x: &Mat, y: &[f64], center: f64, one_sided: bool) -> Vec<Line> {
    let (n, d) = x.shape();
    let mut order: Vec<_> = (0..n).collect();
    let mut signal = vec![0.; n];
    let mut peaks = Vec::new();
    let mut masks = vec![ONE];
    for i in 0..d {
        masks.push(Word::axis(i));
        for j in 0..i {
            masks.push(Word { right: Some(j), ..Word::axis(i) });
        }
    }
    for axis in 0..d {
        let t = x.col(axis);
        let span = ptp(&t);
        if !span.is_normal() {
            continue;
        }
        order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        for &mask in &masks {
            for root in [false, true] {
                if root && (!one_sided || mask == ONE) {
                    continue;
                }
                let mut mean = 0.;
                for (i, u) in signal.iter_mut().enumerate() {
                    *u = mask.value(x.row(i)).signum() * if root { 1. } else { (y[i] - center).signum() };
                    mean += *u;
                }
                mean /= n as f64;
                if mean.abs() > 0.93 {
                    continue;
                }
                let flips = order.windows(2).filter(|p| signal[p[0]] != signal[p[1]]).count();
                if flips < 4 || flips * 5 > 2 * n {
                    continue;
                }
                let step = PI / span;
                let Some(line) = strongest_real::<161>(step, 6, t.iter().zip(&signal).map(|(&v, &b)| (v, b - mean))) else { continue };
                let strength = line.strength / (1. - mean * mean).sqrt();
                if strength > 0.28 && strength * strength * n as f64 > 12. {
                    peaks.push(Line { axis, rate: line.rate.abs(), strength, root, mask });
                }
            }
        }
    }
    peaks.sort_unstable_by(|a, b| b.strength.total_cmp(&a.strength));
    peaks
}

struct Clock<'a> {
    x: &'a Mat,
    y: &'a [f64],
    line: &'a Line,
    words: Vec<Word>,
    center: f64,
    spread: f64,
    h: Mat,
    norms: Vec<f64>,
}

impl<'a> Clock<'a> {
    fn new(x: &'a Mat, y: &'a [f64], line: &'a Line, quadratic: bool) -> Option<Self> {
        let mut words = vec![ONE];
        for i in 0..x.cols() {
            words.push(Word::axis(i));
            if !quadratic {
                continue;
            }
            let keep = |k| x.cols() <= 3 || k == line.axis || line.mask.left == Some(k) || line.mask.right == Some(k);
            if keep(i) {
                for j in (0..=i).filter(|&j| keep(j)) {
                    words.push(Word { right: Some(j), ..Word::axis(i) });
                }
            }
        }
        let m = words.len();
        if x.rows() < 6 * m + 24 {
            return None;
        }
        let mut z: Vec<_> = y.iter().map(|&v| if line.root { v * v } else { v }).collect();
        let center = median(&z);
        let spread = median(&z.iter().map(|v| (v - center).abs()).collect::<Vec<_>>());
        if !spread.is_normal() {
            return None;
        }
        for t in &mut z {
            *t = (*t - center) / spread;
        }
        let mut h = Mat::zeros(x.rows(), 2 * m);
        for (i, &v) in z.iter().enumerate() {
            let w = v.hypot(1.).recip();
            let row = h.row_mut(i);
            for (j, p) in words.iter().enumerate() {
                row[j] = w * p.value(x.row(i));
                row[m + j] = -v * row[j];
            }
        }
        let norms = h.col_norms();
        if norms.iter().any(|v| !v.is_normal()) {
            return None;
        }
        for row in h.as_mut_slice().chunks_exact_mut(2 * m) {
            for (v, w) in row.iter_mut().zip(&norms) {
                *v /= w;
            }
        }
        Some(Self { x, y, line, words, center, spread, h, norms })
    }

    fn design(&self, rate: f64, a: &mut Mat) {
        let m = self.h.cols();
        for i in 0..a.rows() {
            let (s, c) = (rate * self.x[(i, self.line.axis)]).sin_cos();
            let row = a.row_mut(i);
            for (j, &z) in self.h.row(i).iter().enumerate() {
                row[j] = z;
                row[j + m] = s * z;
                row[j + 2 * m] = c * z;
            }
        }
    }

    fn slope(&self, a: &Mat, v: &[f64], g: &mut [f64]) {
        let m = self.h.cols();
        for (i, t) in g.iter_mut().enumerate() {
            let row = a.row(i);
            *t = self.x[(i, self.line.axis)] * (dot(&row[2 * m..], &v[m..2 * m]) - dot(&row[m..2 * m], &v[2 * m..]));
        }
    }

    fn rehearse(&self, mut rate: f64, a: &mut Mat, g: &mut [f64]) -> Result<(), Stop> {
        let ones = vec![1.; a.cols()];
        let mut prev = f64::INFINITY;
        let mut old_step = 0.;
        for _ in 0..8 {
            self.design(rate, a);
            let z = Null::new(a, &ones, 0.92, 1e-9)?;
            if z.value > prev * (1. + 1e-7) {
                return Err(Stop::Reject);
            }
            if z.value > prev * (1. - 1e-7) || z.value < 1e-7 * z.next {
                return Err(Stop::Unsure);
            }
            self.slope(a, &z.vector, g);
            let size = dot(g, g);
            let last = z.release(a, &ones, g);
            let rest = dot(g, g);
            if !(rest > 1e-20 * size) {
                return Err(Stop::Unsure);
            }
            let flat = !above(rest, 0.12 * 0.12 * size)?;
            let step = -z.value * last / rest;
            if above(step.abs(), rate)? {
                return Err(Stop::Reject);
            }
            let ratio = step / old_step;
            let mut order = 1.;
            if flat && above(ratio, 0.4)? && !above(ratio, 0.75)? {
                let h = 1. / (1. - ratio);
                if (h.fract() - 0.5).abs() < 1e-4 {
                    return Err(Stop::Unsure);
                }
                order = h.round();
            }
            old_step = step;
            prev = z.value;
            rate += order * step;
        }
        Err(Stop::Reject)
    }

    fn locate(&self, mut rate: f64) -> Option<Expr> {
        let m = self.h.cols();
        let width = 3 * m;
        let n = self.h.rows().min((2 * width).max(112));
        let mut a = Mat::zeros(n, width);
        let mut g = vec![0.; n];
        if self.rehearse(rate, &mut a, &mut g) == Err(Stop::Reject) {
            return None;
        }
        let mut prev = f64::INFINITY;
        let mut old_step = 0.;
        for _ in 0..8 {
            self.design(rate, &mut a);
            let f = svd(&a).ok()?;
            let (last, gap) = (f.s[width - 1], f.s[width - 2]);
            if !(gap > 1e-9 && last < 0.92 * gap && last < prev) {
                return None;
            }
            let v = f.vt.row(width - 1);
            self.slope(&a, v, &mut g);
            let size = norm(&g);
            if !size.is_normal() {
                return None;
            }
            for j in 0..width - 1 {
                let p = f.u.col_iter(j).zip(&g).map(|(u, t)| u * t).sum::<f64>();
                for (t, u) in g.iter_mut().zip(f.u.col_iter(j)) {
                    *t -= p * u;
                }
            }
            let flat = norm(&g) < 0.12 * size;
            if last < 1e-10 * gap {
                let cut = if flat { 2. * (last / gap).cbrt() } else { 1e-9 };
                return self.polish(rate, v, cut);
            }
            let step = -last * f.u.col_iter(width - 1).zip(&g).map(|(u, t)| u * t).sum::<f64>() / dot(&g, &g);
            if !step.is_finite() || step.abs() > rate {
                return None;
            }
            let ratio = step / old_step;
            let order = if flat && (0.4..0.75).contains(&ratio) { (1. / (1. - ratio)).round() } else { 1. };
            old_step = step;
            prev = last;
            rate += order * step;
        }
        None
    }

    fn polish(&self, mut rate: f64, v: &[f64], cut: f64) -> Option<Expr> {
        let m = self.h.cols();
        let n = self.h.rows();
        let mut active: Vec<_> = (0..v.len()).filter(|&j| v[j].abs() > cut).collect();
        let h = active.len();
        if !(2..=24).contains(&h) || !active.iter().any(|&j| j >= m) {
            return None;
        }
        let pivot = (0..h).max_by(|&i, &j| v[active[i]].abs().total_cmp(&v[active[j]].abs()))?;
        active.swap(pivot, h - 1);
        let mut beta: Vec<_> = active.iter().map(|&j| v[j]).collect();
        let mut a = Mat::zeros(n, h);
        let mut e = vec![0.; n];
        let p = m / 2;
        let size = median(&self.y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        for balance in [false, true] {
            for _ in 0..if balance { 2 } else { 4 } {
                for (i, r) in e.iter_mut().enumerate() {
                    let t = self.x[(i, self.line.axis)];
                    let (s, c) = (rate * t).sin_cos();
                    let row = a.row_mut(i);
                    let mut slope = 0.;
                    let mut divisor = 0.;
                    for (l, &j) in active.iter().enumerate() {
                        let b = self.h[(i, j % m)];
                        row[l] = b * [1., s, c][j / m];
                        slope += beta[l] * b * [0., c, -s][j / m];
                        if balance && j % m >= p {
                            let col = j % m - p;
                            divisor += beta[l] * self.h[(i, col)] * (self.norms[col] / self.norms[col + p]) * [1., s, c][j / m];
                        }
                    }
                    *r = -dot(&beta, row);
                    row[h - 1] = slope * t;
                    if balance {
                        let scale = self.y[i].abs() + 0.01 * size.min(1.);
                        let w = (divisor.abs() * if self.line.root { scale * scale } else { scale }).recip();
                        if !w.is_normal() {
                            return None;
                        }
                        *r *= w;
                        for v in row {
                            *v *= w;
                        }
                    }
                }
                let error = max_abs(&e);
                if error == 0. || error < 1e-16 && !balance {
                    break;
                }
                let ds = solve(&mut a, &e)?;
                axpy(1., &ds[..h - 1], &mut beta[..h - 1]);
                rate += ds[h - 1];
            }
        }
        let mut coeff = vec![0.; v.len()];
        for (&j, b) in active.iter().zip(beta) {
            coeff[j] = b / self.norms[j % m];
        }
        for block in coeff.chunks_exact_mut(m) {
            for i in 0..p {
                let a = block[i] * self.spread;
                let b = block[i + p] * self.center;
                block[i] = if (a + b).abs() < 1e-12 * (a.abs() + b.abs()) { 0. } else { a + b };
            }
        }
        let den = (0..coeff.len()).filter(|&j| j % m >= p).map(|j| coeff[j]).max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        if !den.is_normal() || !all_finite(&coeff) {
            return None;
        }
        let tangent = coeff[..m].iter().all(|&b| b == 0.);
        finish(self.x, self.y, size, |num| {
            let t = num(rate) * Expr::sym(self.line.axis);
            let mut sides = [Expr::zero(), Expr::zero()];
            for (j, &v) in coeff.iter().enumerate() {
                if v == 0. {
                    continue;
                }
                let mut term = num(v / den) * self.words[j % p].expr();
                match j / m {
                    1 => term = term * if tangent { t.tan() } else { t.sin() },
                    2 if !tangent => term = term * t.cos(),
                    _ => {}
                }
                let side = j % m / p;
                sides[side] = &sides[side] + term;
            }
            let f = &sides[0] / &sides[1];
            if !self.line.root {
                f
            } else if self.y[0] < 0. {
                -f.sqrt()
            } else {
                f.sqrt()
            }
        })
    }
}

pub(super) fn recover(x: &Mat, y: &[f64]) -> Option<Expr> {
    let center = median(y);
    let one_sided = y.iter().all(|v| *v >= 0.) || y.iter().all(|v| *v <= 0.);
    let mut last = None;
    for line in lines(x, y, center, one_sided).into_iter().take(3) {
        if last == Some((line.axis, line.root)) {
            continue;
        }
        last = Some((line.axis, line.root));
        for quadratic in [false, true] {
            let Some(clock) = Clock::new(x, y, &line, quadratic) else { continue };
            for k in [line.rate, 0.5 * line.rate] {
                if let Some(law) = clock.locate(k) {
                    return Some(law);
                }
            }
        }
    }
    None
}
