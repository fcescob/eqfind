use super::{Columns, Expr, Mat, PI, finish, fit, fvu, max_abs, median, solve, wrap};

mod remainder;

struct Wave<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: f64,
}

#[derive(Clone, Copy)]
struct Ray {
    s: f64,
    c: f64,
}

impl Ray {
    fn incidence(self, theta: f64, gain: f64) -> (f64, f64, f64) {
        let (s, c) = theta.sin_cos();
        (self.s * c - gain * self.c * s, self.s * s + gain * self.c * c, self.c * s)
    }
}

fn jet(u: f64, p: f64) -> (f64, f64) {
    let t = p * u;
    if t.abs() < 1e-5 {
        (u * (1. + t * (0.5 + t / 6.)), u * u * (0.5 + t * (1. / 3. + t / 8.)))
    } else {
        let g = t.exp_m1() / p;
        (g, (u * (1. + p * g) - g) / p)
    }
}

fn order(arc: &[(f64, f64)]) -> Option<[f64; 3]> {
    let (a, start) = arc[0];
    let (b, middle) = arc[arc.len() / 2];
    let (c, end) = arc[arc.len() - 1];
    let turn = end - start;
    let fraction = (middle - start) / turn;
    if turn.abs() < PI / 2. || !(fraction > 0. && fraction < 1. && a > b && b > c) {
        return None;
    }
    let (mut lo, mut hi) = (-8., 8.);
    for _ in 0..18 {
        let p = (lo + hi) / 2.;
        if jet(b - a, p).0 / jet(c - a, p).0 < fraction {
            lo = p;
        } else {
            hi = p;
        }
    }
    let p = (lo + hi) / 2.;
    let h = jet(a, p).0;
    let k = turn / (jet(c, p).0 - h);
    let bias = start - k * h;
    arc.iter().all(|&(u, angle)| (angle - bias - k * jet(u, p).0).abs() < 0.75).then_some([k, bias, p])
}

impl Wave<'_> {
    fn ray(&self, i: usize) -> Ray {
        let norm = self.scale.hypot(self.y[i]);
        Ray { s: self.y[i] / norm, c: self.scale / norm }
    }

    fn arc(&self, axis: usize, rows: &[usize], arc: &[(f64, f64)]) -> Option<Expr> {
        let [k, b, p] = order(arc)?;
        let [k, b, p, a, slope] = fit(rows.len(), 10, [k, b, p, 1., 0.], |j, [k, b, p, a, slope]| {
            let u = arc[j].0;
            let (h, dh) = jet(u, p);
            let (r, d, g) = self.ray(rows[j]).incidence(k * h + b, a + slope * u);
            (r, [d * h, d, d * k * dh, g, g * u])
        })?;
        if a.abs() + slope.abs() < 1e-5 {
            return None;
        }
        let half = (2. * p).round() * 0.5;
        let snap = (p - half).abs() < 1e-10;
        let p = if snap { half } else { p };
        let (k, b) = if p == 0. { (k, b) } else { (k / p, b - k / p) };
        let n = self.y.len();
        let eval = |i, [k, b, p, a, slope]: [f64; 5]| {
            let t = self.x[(i, axis)].abs();
            let u = t.ln();
            let h = if p == 0. { u } else { t.powf(p) };
            let (r, d, g) = self.ray(i).incidence(k * h + b, a + slope * u);
            (r, [d * h, d, d * k * h * u, g, g * u])
        };
        let seed = [k, wrap(b), p, a, slope];
        if !(0..n).all(|i| eval(i, seed).0.abs() < 0.01) {
            return None;
        }
        let [k, b, p, a, slope] = if snap {
            let [k, b, a, slope] = fit(n, 4, [k, wrap(b), a, slope], |i, [k, b, a, slope]| {
                let (r, [dk, db, _, da, ds]) = eval(i, [k, b, p, a, slope]);
                (r, [dk, db, da, ds])
            })?;
            [k, b, p, a, slope]
        } else {
            fit(n, 5, seed, eval)?
        };
        if !(0..n).all(|i| eval(i, [k, b, p, a, slope]).0.abs() < 1e-7) {
            return None;
        }
        let cols = Columns::new(self.x);
        for rate in [k, k.next_down(), k.next_up()] {
            let law = finish(self.x, self.y, self.scale, |num| {
                let t = Expr::sym(axis).abs();
                let gain = if slope.abs() < 1e-12 * a.abs() { num(a * self.scale) } else { num(a * self.scale) + num(slope * self.scale) * t.clone().log() };
                let h = if p == 0. { t.log() } else { t.pow(&num(p)) };
                gain * (num(rate) * h + num(b)).tan()
            });
            if let Some(law) = law
                && fvu(&cols.eval(&law), self.y).is_some_and(|e| e <= 1e-22)
            {
                return Some(law);
            }
        }
        None
    }

    fn exterior(&self, axis: usize, rows: &[usize]) -> Option<Expr> {
        let mut angle = 0.;
        let mut arc = Vec::with_capacity(rows.len());
        for &i in rows {
            angle += wrap(self.y[i].atan2(self.scale) - angle);
            arc.push((self.x[(i, axis)].abs().ln(), angle));
        }
        let mut n = arc.len();
        while n >= 32 {
            if let Some(law) = self.arc(axis, &rows[..n], &arc[..n]) {
                return Some(law);
            }
            n = n * 3 / 4;
        }
        None
    }

    fn plane(&self, x: usize, z: usize, anchors: &[usize]) -> Option<Expr> {
        const K: usize = 12;
        let width = self.x.col_iter(x).map(f64::abs).fold(0., f64::max);
        let point = |i| (1. / self.x[(i, z)], self.x[(i, x)] / self.x[(i, z)]);
        let mut near: Vec<_> = (0..self.y.len()).map(|i| (0., i)).collect();
        let mut basis = Mat::zeros(K, 3);
        for &anchor in anchors {
            let (u, v) = point(anchor);
            for (distance, i) in &mut near {
                let (t, q) = point(*i);
                *distance = ((t - u) * width).powi(2) + (q - v).powi(2);
            }
            near.select_nth_unstable_by(K, |a, b| a.0.total_cmp(&b.0));
            let a = self.y[anchor].atan2(self.scale);
            let angles: [f64; K] = std::array::from_fn(|r| {
                let i = near[r].1;
                let (t, q) = point(i);
                basis.row_mut(r).copy_from_slice(&[t, q, 1.]);
                a + wrap(self.y[i].atan2(self.scale) - a)
            });
            let Some(beta) = solve(&mut basis, &angles) else { continue };
            if !angles.iter().enumerate().all(|(r, angle)| {
                let (t, q) = point(near[r].1);
                (angle - beta[0] * t - beta[1] * q - beta[2]).abs() < 0.3
            }) {
                continue;
            }
            let eval = |i, [k, l, b, gain]: [f64; 4]| {
                let (t, q) = point(i);
                let (r, d, g) = self.ray(i).incidence(k * t + l * q + b, gain);
                (r, [d * t, d * q, d, g])
            };
            let Some(seed) = fit(K, 8, [beta[0], beta[1], beta[2], 1.], |j, p| eval(near[j].1, p)) else { continue };
            if seed[3].abs() < 1e-4 || !(0..self.y.len()).all(|i| eval(i, seed).0.abs() < 1e-4) {
                continue;
            }
            let [k, l, b, gain] = fit(self.y.len(), 4, seed, eval)?;
            let b = wrap(b);
            if let Some(law) = finish(self.x, self.y, self.scale, |num| {
                let phase = (num(k) + num(l) * Expr::sym(x)) / Expr::sym(z);
                let wave = if (b.abs() - PI / 2.).abs() < 1e-12 { -phase.tan().powi(-1) } else { (phase + num(b)).tan() };
                num(gain * self.scale) * wave
            }) {
                return Some(law);
            }
        }
        None
    }

    fn propose(&self) -> Option<Expr> {
        let poles = max_abs(self.y) >= 5. * self.scale && self.y.iter().any(|t| t.signum() != self.y[0].signum());
        if !poles && let Some(law) = remainder::plateau(self) {
            return Some(law);
        }
        let mut rows: Vec<_> = (0..self.y.len()).collect();
        for z in 0..self.x.cols() {
            if self.x.col_iter(z).any(|s| s == 0.) {
                continue;
            }
            rows.sort_unstable_by(|&i, &j| self.x[(j, z)].abs().total_cmp(&self.x[(i, z)].abs()));
            if !poles {
                let rising = rows.windows(2).filter(|pair| self.y[pair[0]].abs() < self.y[pair[1]].abs()).count();
                if rising.min(rows.len() - 1 - rising) < rows.len() / 16
                    && let Some(law) = remainder::identify(self, z, &rows)
                {
                    return Some(law);
                }
                continue;
            }
            if let Some(law) = self.exterior(z, &rows) {
                return Some(law);
            }
            for x in 0..self.x.cols() {
                if x != z
                    && let Some(law) = self.plane(x, z, &rows[..6])
                {
                    return Some(law);
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 64 || x.cols() == 0 {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    Wave { x, y, scale }.propose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, formula: &str, train: (f64, f64), test: (f64, f64)) {
        let draw = |seed, (a, b)| Mat::from_vec(360, d, Generator::new(seed).uniform_vec(a, b, d * 360));
        let x = draw(361, train);
        let truth = parse(formula).unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap_or_else(|| panic!("lost {formula}"));
        let outside = Columns::new(&draw(179, test));
        let expected = outside.eval(&truth);
        let got = outside.eval(&law);
        assert!(fvu(&got, &expected).is_some_and(|e| e < 1e-18), "{law}");
        assert!(got.iter().zip(expected).all(|(p, t)| (p - t).abs() <= 1e-8 * (1. + t.abs())), "{law}");
        y[139] += 0.1 * (1. + y[139].abs());
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn exterior_power_and_projective_turns() {
        transfer(2, "(1.27+0.12*log(x1))*tan(29*x1**(-1.35)-0.47)", (0.25, 4.), (0.17, 7.));
        transfer(3, "-1.53*tan((2.3*x2-5.7)/x0+0.37)", (-6., 6.), (-9., 9.));
    }

    #[test]
    fn small_signed_branch_under_a_large_head_or_plateau() {
        transfer(1, "1.7*exp(exp(x0))-sqrt(0.7*x0+1.6*exp(x0)+0.4)", (1.3, 3.), (0.8, 3.2));
        transfer(2, "0.66*log(x1)-0.42+2.7/x1", (170., 230.), (32., 118.));
        transfer(2, "1/(2.4+exp(-42*x0**2+1.2*x0+(1.6-2.7*x0)*log(Abs(x0))))", (-4., 4.), (-1., 1.));
    }
}
