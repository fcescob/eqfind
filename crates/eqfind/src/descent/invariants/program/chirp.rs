use super::super::super::rational;
use eqfind_core::{Columns, Expr, Mat};
use std::f64::consts::{FRAC_PI_2, TAU};

fn wrap(t: f64) -> f64 {
    t - TAU * (t / TAU).round()
}

fn refine(cols: &Columns, z: &[f64], u: Expr, v: &Expr, mut a: f64, sine: bool) -> Option<Expr> {
    let (b, g) = (cols.eval(&u), cols.eval(v));
    for _ in 0..4 {
        let (mut num, mut den) = (0., 0.);
        for ((&x, &y), &t) in b.iter().zip(&g).zip(z) {
            let (s, c) = (x + a * y).sin_cos();
            let (p, j) = if sine { (s, c * y) } else { (c, -s * y) };
            if (t - p).abs() > 1e-3 {
                return None;
            }
            num += (t - p) * j;
            den += j * j;
        }
        if !(den > 1e-12) {
            return None;
        }
        a += num / den;
    }
    let angle = u + rational(a) * v;
    let wave = if sine { angle.sin() } else { angle.cos() };
    cols.eval(&wave).iter().zip(z).all(|(p, y)| (p - y).abs() < 1e-9).then_some(wave)
}

pub(super) fn propose(x: &Mat, z: &[f64]) -> Option<Expr> {
    let axes = Expr::inputs(x.cols());
    let cols = Columns::new(x);
    let mut cubic = Vec::new();
    for (i, u) in axes.iter().enumerate() {
        for (j, v) in axes[..=i].iter().enumerate() {
            for w in &axes[..=j] {
                cubic.push(u * v * w);
            }
        }
    }
    let mut linear = vec![Expr::zero()];
    for u in &axes {
        linear.extend([u.clone(), -u.clone()]);
    }
    for (j, v) in axes.iter().enumerate() {
        let g = v.powi(2);
        let a = cols.col(j);
        let Some(anchor) = (0..x.rows())
            .filter(|&r| (0.01..2.).contains(&a[r].abs()) && z[r].abs() < 0.99)
            .min_by(|&r, &s| (a[r].abs() - 0.45).abs().total_cmp(&(a[s].abs() - 0.45).abs()))
        else {
            continue;
        };
        let rows = [anchor, (anchor + 17) % z.len(), (anchor + 39) % z.len(), (anchor + 75) % z.len()];
        let rate = rows.map(|i| a[i] * a[i]);
        let angle = rows.map(|i| z[i].clamp(-1., 1.).acos());
        let turns = (8. * rate[0] / TAU + 0.5).floor() as i32;
        let phases = [0., 0., FRAC_PI_2, FRAC_PI_2];
        let starts = [angle[0], -angle[0], angle[0], -angle[0]];
        let mut bases = Vec::new();
        for (i, u) in axes.iter().enumerate() {
            for w in &axes[..i] {
                bases.push(&g * (u - w));
            }
        }
        let sample = |term: &Expr| rows.map(|i| term.eval_at(x.row(i)));
        let shifts: Vec<_> = linear.iter().map(sample).collect();
        for term in cubic.iter().chain(&bases) {
            let values = sample(term);
            for (shift, offset) in linear.iter().zip(&shifts) {
                let base: [f64; 4] = std::array::from_fn(|r| values[r] + offset[r]);
                let delta: [f64; 4] = std::array::from_fn(|i| wrap(starts[i] - base[0] + phases[i]));
                let slope = |i: usize, k: i32| (delta[i] + k as f64 * TAU) / rate[0];
                let matches = |i: usize, s: f64, r: usize| (wrap(base[r] - phases[i] + s * rate[r]).abs() - angle[r]).abs() < 1e-5;
                // Screen the four phase/sign choices together, then visit hits in phase, sign, turn order.
                // The anchor has magnitude below 2, so there are at most 11 turns per lane.
                let mut hits = [0u32; 4];
                for k in -turns..=turns {
                    for i in 0..4 {
                        let s = slope(i, k);
                        hits[i] |= u32::from((s.abs() <= 8.) & matches(i, s, 1)) << (k + turns);
                    }
                }
                for i in 0..4 {
                    let mut mask = hits[i];
                    while mask != 0 {
                        let s = slope(i, mask.trailing_zeros() as i32 - turns);
                        mask &= mask - 1;
                        if (2..4).all(|r| matches(i, s, r))
                            && let Some(law) = refine(&cols, z, term + shift, &g, s, phases[i] != 0.)
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;
    #[test]
    fn estimates_continuous_chirp_rate_after_many_wraps() {
        let x = Mat::from_vec(128, 5, Generator::new(211).uniform_vec(-8., 8., 640));
        let law = parse("sin(x0*x2*x4+3.517*x1**2-x3)").unwrap();
        let z = Columns::new(&x).eval(&law);
        let found = propose(&x, &z).unwrap();
        let test = Columns::new(&Mat::from_vec(80, 5, Generator::new(2001).uniform_vec(-14., 14., 400)));
        assert!(eqfind_core::check::fvu(&test.eval(&found), &test.eval(&law)).unwrap() < 1e-20);
    }
}
