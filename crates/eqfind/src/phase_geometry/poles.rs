use super::{Atom, Expr, Mat, PI, Panel, dot, max_abs, norm, solve, wrap};
use std::f64::consts::FRAC_PI_2;

const VOTES: usize = 12;

#[derive(Clone, Copy)]
struct Mode {
    atom: Atom,
    rate: f64,
    shift: f64,
}

impl Mode {
    fn angle(self, row: &[f64]) -> f64 {
        self.rate * self.atom.value(row) + self.shift
    }

    fn waves(self, number: fn(f64) -> Expr) -> (Expr, Expr) {
        let t = number(self.rate) * self.atom.expr();
        let q = (self.shift / FRAC_PI_2).round();
        if (self.shift - q * FRAC_PI_2).abs() < 1e-13 {
            match (q as i32).rem_euclid(4) {
                0 => (t.sin(), t.cos()),
                1 => (t.cos(), -t.sin()),
                2 => (-t.sin(), -t.cos()),
                _ => (-t.cos(), t.sin()),
            }
        } else {
            let arg = t + number(self.shift);
            (arg.sin(), arg.cos())
        }
    }
}

fn locate(d: &Panel<'_>, ids: &[usize], atom: Atom) -> Option<(f64, Mode)> {
    let t: [f64; VOTES] = std::array::from_fn(|i| atom.value(d.x.row(ids[i])));
    let lo = t[..6].iter().copied().fold(f64::INFINITY, f64::min);
    let hi = t[..6].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(hi - lo > 1e-8 * max_abs(&t)) {
        return None;
    }
    let step = PI / (hi - lo);
    let mut scores = [0.; 384];
    for u in t {
        let (s, c) = (step * (u - lo)).sin_cos();
        let (mut h, mut v) = (s, c);
        for a in &mut scores {
            *a += h * h;
            (h, v) = (h * c + v * s, v * c - h * s);
        }
    }
    let (k, &loss) = scores.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1))?;
    if !(loss < 0.06 * VOTES as f64) {
        return None;
    }
    let rate = (k + 1) as f64 * step;
    let shift = wrap(-lo * rate);
    let cap = 4. * d.y[ids[4]].abs();
    let mut a = Mat::zeros(VOTES, 2);
    let mut r = [0.; VOTES];
    for i in 0..VOTES {
        let w = d.y[ids[i]].abs().min(cap);
        a[(i, 0)] = w * t[i];
        a[(i, 1)] = w;
        r[i] = -w * wrap(rate * t[i] + shift);
    }
    let delta = solve(&mut a, &r)?;
    let mode = Mode { atom, rate: rate + delta[0], shift: shift + delta[1] };
    let ordinary = super::median(&d.x.row_iter().map(|row| mode.angle(row).sin().abs()).collect::<Vec<_>>());
    let tail = t.iter().map(|u| (mode.rate * u + mode.shift).sin().powi(2)).sum::<f64>();
    let contrast = tail / (VOTES as f64 * ordinary * ordinary);
    (contrast < 0.25).then_some((contrast, mode))
}

struct Pole<'a> {
    panel: &'a Panel<'a>,
    weights: Vec<f64>,
    axes: Mat,
}

impl Pole<'_> {
    fn sideband(&self, carrier: Mode, cot: bool) -> Option<Mode> {
        let d = self.panel;
        let n = d.y.len();
        let mut target = vec![0.; n];
        let mut basis = self.axes.t();
        for (i, row) in d.x.row_iter().enumerate() {
            let (s, c) = carrier.angle(row).sin_cos();
            target[i] = self.weights[i] * d.y[i] * s;
            for j in 0..basis.rows() {
                basis[(j, i)] *= self.weights[i] * if cot { c } else { 1. };
            }
        }
        let mut best = 0.22 * dot(&target, &target);
        let mut pick = None;
        let mut squares = Mat::zeros(basis.rows(), n);
        for (row, square) in basis.as_mut_slice().chunks_exact_mut(n).zip(squares.as_mut_slice().chunks_exact_mut(n)) {
            let length = norm(row);
            if !length.is_normal() {
                return None;
            }
            for ((v, g), y) in row.iter_mut().zip(square).zip(&target) {
                *v /= length;
                *g = *v * *v;
                *v *= y;
            }
        }
        let mut s = vec![0.; n];
        let mut c = vec![0.; n];
        let mut cc = vec![0.; n];
        let mut cs = vec![0.; n];
        for j in 0..d.x.cols() {
            let u = d.x.col(j);
            let step = 0.5 / max_abs(&u);
            if !step.is_normal() {
                continue;
            }
            let delta: Vec<_> = u.iter().map(|t| (step * t).sin_cos()).collect();
            s.fill(0.);
            c.fill(1.);
            for k in 1..=128 {
                for (i, &(h, v)) in delta.iter().enumerate() {
                    (s[i], c[i]) = (s[i] * v + c[i] * h, c[i] * v - s[i] * h);
                    cc[i] = c[i] * c[i];
                    cs[i] = c[i] * s[i];
                }
                for (q, g) in basis.row_iter().zip(squares.row_iter()) {
                    let (a, b) = (dot(q, &c), dot(q, &s));
                    let (u, v) = (dot(g, &cc), dot(g, &cs));
                    let det = u * (1. - u) - v * v;
                    if det <= 1e-10 {
                        continue;
                    }
                    let (left, right) = ((1. - u) * a - v * b, u * b - v * a);
                    let power = (a * left + b * right) / det;
                    if power > best {
                        best = power;
                        pick = Some(Mode { atom: Atom::Axis(j), rate: step * f64::from(k), shift: (-right).atan2(left) });
                    }
                }
            }
        }
        pick
    }

    fn fit(&self, mut carrier: Mode, cot: bool, mut side: Option<Mode>) -> Option<Expr> {
        let d = self.panel;
        let n = d.y.len();
        let p = self.axes.cols();
        let mut linear = Mat::zeros(n, p);
        let mut r = vec![0.; n];
        for (i, row) in d.x.row_iter().enumerate() {
            let (s, c) = carrier.angle(row).sin_cos();
            let h = side.map_or(1., |m| m.angle(row).cos());
            let scale = self.weights[i] * h * if cot { c } else { 1. };
            for (t, x) in linear.row_mut(i).iter_mut().zip(self.axes.row(i)) {
                *t = scale * x;
            }
            r[i] = self.weights[i] * d.y[i] * s;
        }
        let energy = dot(&r, &r);
        let mut beta = solve(&mut linear, &r)?;
        let mut active: Vec<_> = (0..p).collect();
        for pass in 0..2 {
            let m = active.len();
            let mut jac = Mat::zeros(n, m + if side.is_some() { 4 } else { 2 });
            for iteration in 0..12 {
                for (i, row) in d.x.row_iter().enumerate() {
                    let (s, c) = carrier.angle(row).sin_cos();
                    let (v, h) = side.map_or((0., 1.), |m| m.angle(row).sin_cos());
                    let w = self.weights[i];
                    let f = if cot { c } else { 1. };
                    let a = dot(&beta, self.axes.row(i));
                    r[i] = w * (d.y[i] * s - a * h * f);
                    let j = jac.row_mut(i);
                    for (b, &id) in j.iter_mut().zip(&active) {
                        *b = w * self.axes[(i, id)] * h * f;
                    }
                    j[m + 1] = -w * (d.y[i] * c + if cot { a * h * s } else { 0. });
                    j[m] = j[m + 1] * carrier.atom.value(row);
                    if let Some(q) = side {
                        j[m + 3] = -w * a * f * v;
                        j[m + 2] = j[m + 3] * q.atom.value(row);
                    }
                }
                let error = dot(&r, &r);
                if error < 1e-28 * energy {
                    break;
                }
                if (iteration == 0 && error > 0.48 * energy) || (iteration >= 4 && error > 1e-6 * energy) {
                    return None;
                }
                let delta = solve(&mut jac, &r)?;
                for (&j, t) in active.iter().zip(&delta) {
                    beta[j] += t;
                }
                carrier.rate += delta[m];
                carrier.shift += delta[m + 1];
                if let Some(q) = &mut side {
                    q.rate += delta[m + 2];
                    q.shift += delta[m + 3];
                }
            }
            if pass == 0 {
                let scales = self.axes.col_norms();
                let high = (0..p).map(|j| beta[j].abs() * scales[j]).fold(0., f64::max);
                active.retain(|&j| {
                    if beta[j].abs() * scales[j] < 1e-10 * high {
                        beta[j] = 0.;
                        false
                    } else {
                        true
                    }
                });
                if active.len() == p {
                    break;
                }
            }
        }
        d.finish(|number| {
            let mut amplitude = Expr::sum(active.iter().map(|&j| if j == 0 { number(beta[j]) } else { number(beta[j]) * Expr::sym(j - 1) }));
            if let Some(m) = side {
                amplitude = amplitude * m.waves(number).1;
            }
            let (s, c) = carrier.waves(number);
            if cot { amplitude * c / s } else { amplitude / s }
        })
    }
}

pub(super) fn identify(d: &Panel<'_>) -> Option<Expr> {
    let mut ids: Vec<_> = (0..d.y.len()).collect();
    ids.select_nth_unstable_by(VOTES, |&i, &j| d.y[j].abs().total_cmp(&d.y[i].abs()));
    if d.y[ids[VOTES]].abs() < 3. * d.scale {
        return None;
    }
    ids.truncate(VOTES);
    ids.sort_unstable_by(|&i, &j| d.y[j].abs().total_cmp(&d.y[i].abs()));
    let mut peaks: Vec<_> = d.axes.iter().filter_map(|&t| locate(d, &ids, t)).collect();
    if peaks.is_empty() {
        return None;
    }
    peaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let data = Pole {
        panel: d,
        weights: d.y.iter().map(|&y| d.scale.hypot(y).recip()).collect(),
        axes: Mat::from_fn(d.y.len(), d.x.cols() + 1, |i, j| if j == 0 { 1. } else { d.x[(i, j - 1)] }),
    };
    for &(_, mode) in peaks.iter().take(3) {
        for cot in [false, true] {
            if let Some(law) = data.fit(mode, cot, None) {
                return Some(law);
            }
        }
        for cot in [true, false] {
            if let Some(side) = data.sideband(mode, cot)
                && let Some(law) = data.fit(mode, cot, Some(side))
            {
                return Some(law);
            }
        }
    }
    None
}
