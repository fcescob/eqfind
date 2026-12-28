use super::{Atom, Expr, Mat, PI, all_finite, finish, median, solve};

struct Wave<'a> {
    x: &'a Mat,
    y: &'a [f64],
    gain: f64,
    bias: f64,
    angle: Vec<f64>,
}

struct Feature {
    atom: Atom,
    scale: f64,
    values: Vec<f64>,
}

impl Feature {
    fn new(x: &Mat, atom: Atom) -> Option<Self> {
        let mut values: Vec<_> = x.row_iter().map(|row| atom.value(row)).collect();
        let scale = median(&values.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if !scale.is_normal() {
            return None;
        }
        for v in &mut values {
            *v /= scale;
        }
        all_finite(&values).then_some(Self { atom, scale, values })
    }
}

fn direction(a: &[f64], b: &[f64]) -> Option<(usize, bool, f64)> {
    const N: usize = 64;
    let mut votes = [0; 4 * N];
    for (&u, &v) in a.iter().zip(b) {
        if u == 0. && v == 0. {
            continue;
        }
        let pos = if u.abs() <= v.abs() { 1. - u / v } else { 3. + v / u };
        votes[(pos * N as f64).round() as usize % votes.len()] += 1;
    }
    votes[N] = 0;
    votes[3 * N] = 0;
    let (i, &hits) = votes.iter().enumerate().max_by_key(|&(_, v)| v)?;
    if hits * 40 < a.len() {
        return None;
    }
    let z = i as f64 / N as f64;
    Some((hits, i > 2 * N, if i > 2 * N { 3. - z } else { z - 1. }))
}

struct Ridge<'a> {
    u: &'a Feature,
    v: Option<&'a Feature>,
}

impl Ridge<'_> {
    fn other(&self, i: usize) -> f64 {
        self.v.map_or(0., |v| v.values[i])
    }

    fn t(&self, i: usize, r: f64) -> f64 {
        self.u.values[i] + r * self.other(i)
    }

    fn align(&self, q: &[f64], mut r: f64, rows: &mut [(f64, usize)]) -> Option<f64> {
        let mut ratios = Vec::new();
        for pass in 0..=3 {
            for (t, i) in &mut *rows {
                *t = self.t(*i, r);
            }
            rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            if pass == 0 {
                let variation: f64 = rows.windows(2).map(|p| (q[p[0].1] - q[p[1].1]).abs()).sum();
                if variation > 0.5 * rows.len() as f64 {
                    return None;
                }
            }
            let Some(v) = self.v else { break };
            if pass == 3 {
                break;
            }
            ratios.clear();
            for triple in rows.windows(3) {
                let (i, j, k) = (triple[0].1, triple[1].1, triple[2].1);
                let (a, b) = (q[i] - q[j], q[k] - q[j]);
                if a.abs().max(b.abs()) > 0.8 || (a - b).abs() < 0.005 {
                    continue;
                }
                let det = |x: &[f64]| (x[i] - x[j]) * b - (x[k] - x[j]) * a;
                let ratio = -det(&self.u.values) / det(&v.values);
                if ratio.is_finite() {
                    ratios.push(ratio);
                }
            }
            if ratios.len() < rows.len() / 8 {
                return None;
            }
            r = median(&ratios);
        }
        Some(r)
    }

    fn identify(&self, wave: &Wave<'_>, r: f64, rows: &mut [(f64, usize)]) -> Option<Expr> {
        let r = self.align(&wave.angle, r, rows)?;
        let secants: Vec<_> = rows
            .windows(2)
            .filter_map(|pair| {
                let [(a, i), (b, j)] = [pair[0], pair[1]];
                let (q, s) = (wave.angle[i], wave.angle[j]);
                let delta = s - q;
                if a == b || !(0.001..1.4).contains(&delta.abs()) || (q - PI / 2.).abs().max((s - PI / 2.).abs()) > 1.36 {
                    return None;
                }
                Some(Secant { t: (a + b) / 2., speed: (delta.abs() / (b - a)).ln(), start: a, signed_q: delta.signum() * q })
            })
            .collect();
        if secants.len() < rows.len() / 6 {
            return None;
        }
        let [c, p, w] = shape(&secants, rows)?;
        let (mut sin, mut cos) = (0., 0.);
        for s in &secants {
            let x = s.start - c;
            let (a, b) = (s.signed_q * x.signum() - w * power(x, p).0).sin_cos();
            sin += a;
            cos += b;
        }
        if sin.hypot(cos) < 0.5 * secants.len() as f64 {
            return None;
        }
        let params = self.refine(wave, [wave.gain, wave.bias, sin.atan2(cos), w, p, c, r])?;
        finish(wave.x, wave.y, wave.gain, |number| self.law(params, number))
    }

    fn refine(&self, wave: &Wave<'_>, mut z: [f64; 7]) -> Option<[f64; 7]> {
        let n = wave.y.len();
        let dim = 6 + usize::from(self.v.is_some());
        let mut jac = Mat::zeros(n, dim);
        let mut err = vec![0.; n];
        for iter in 0..12 {
            let [a, b, phi, w, p, c, r] = z;
            let mut max = 0_f64;
            for (i, e) in err.iter_mut().enumerate() {
                let x = self.t(i, r) - c;
                let (g, dp) = power(x, p);
                let (s, h) = (phi + w * g).sin_cos();
                *e = wave.y[i] - (b + a * h);
                max = max.max(e.abs());
                let row = jac.row_mut(i);
                if iter < 5 && e.abs() > 0.15 * wave.gain {
                    row.fill(0.);
                    *e = 0.;
                    continue;
                }
                let d = -a * s;
                let dc = -d * w * (1. + p * g) / x;
                row.copy_from_slice(&[h, 1., d, d * g, d * w * dp, dc, -dc * self.other(i)][..dim]);
            }
            if max < 2e-14 * wave.gain {
                break;
            }
            for (u, h) in z.iter_mut().zip(solve(&mut jac, &err)?) {
                *u += h;
            }
        }
        all_finite(&z).then_some(z)
    }

    fn law(&self, [a, b, phi, w, p, c, r]: [f64; 7], num: fn(f64) -> Expr) -> Expr {
        let scale = self.u.scale;
        let mut arg = self.u.atom.expr();
        if let Some(v) = self.v {
            arg = arg + num(r * scale / v.scale) * v.atom.expr();
        }
        if c.abs() > 1e-13 {
            arg = arg - num(c * scale);
        }
        let mut signs = 0;
        for i in 0..self.u.values.len() {
            signs |= if self.t(i, r) < c { 1 } else { 2 };
        }
        arg = match signs {
            1 => -arg,
            2 => arg,
            _ => arg.abs(),
        };
        let (phase, shift) =
            if p.abs() < 1e-11 { (num(w) * arg.log(), phi - w * scale.ln()) } else { (num(w / p * scale.powf(-p)) * arg.pow(&num(p)), phi - w / p) };
        let quarter = (shift / (PI / 2.)).round();
        let residual = shift - quarter * (PI / 2.);
        let phase = if residual.abs() < 1e-12 { phase } else { phase + num(residual) };
        let (sign, sine) = match quarter.rem_euclid(4.) as i32 {
            0 => (1., false),
            1 => (-1., true),
            2 => (-1., false),
            _ => (1., true),
        };
        let wave = num(sign * a) * if sine { phase.sin() } else { phase.cos() };
        if b.abs() > 1e-13 * a.abs() { wave + num(b) } else { wave }
    }
}

fn power(x: f64, p: f64) -> (f64, f64) {
    let l = x.abs().ln();
    let z = l * p;
    if z.abs() < 1e-5 {
        (l * (1. + z * (0.5 + z / 6.)), l * l * (0.5 + z * (1. / 3. + z / 8.)))
    } else {
        let g = z.exp_m1() / p;
        (g, (l * (1. + p * g) - g) / p)
    }
}

struct Secant {
    t: f64,
    speed: f64,
    start: f64,
    signed_q: f64,
}

fn shape(data: &[Secant], rows: &[(f64, usize)]) -> Option<[f64; 3]> {
    let n = data.len();
    let at = |i: usize| rows[i * (rows.len() - 1) / 8].0;
    let width = at(7) - at(1);
    let mut x = vec![0.; n];
    let mut work = Vec::with_capacity(n);
    let mut best = 0.15;
    let mut seed = None;
    let outer = [1, 2, 4].into_iter().flat_map(|i| [2. * at(0) - at(i), 2. * at(8) - at(8 - i)]);
    for c in [0., at(1) - width, at(7) + width].into_iter().chain((0..=8).map(at)).chain(outer) {
        for (u, s) in x.iter_mut().zip(data) {
            *u = (s.t - c).abs().ln();
        }
        work.clear();
        for i in 0..n / 2 {
            let j = i + n / 2;
            let slope = (data[i].speed - data[j].speed) / (x[i] - x[j]);
            if slope.is_finite() {
                work.push(slope);
            }
        }
        if work.len() < n / 4 {
            continue;
        }
        let h = median(&work);
        work.clear();
        work.extend(data.iter().zip(&x).map(|(s, u)| s.speed - h * u));
        let k = median(&work);
        for v in &mut work {
            *v = (*v - k).abs();
        }
        let loss = median(&work);
        if loss < best {
            best = loss;
            seed = Some([c, h, k]);
        }
    }
    let [mut c, mut h, mut k] = seed?;
    work.resize(n, 0.);
    let mut jac = Mat::zeros(n, 3);
    for _ in 0..8 {
        for (i, (e, s)) in work.iter_mut().zip(data).enumerate() {
            let d = s.t - c;
            let l = d.abs().ln();
            *e = s.speed - k - h * l;
            jac.row_mut(i).copy_from_slice(&[-h / d, l, 1.]);
        }
        for (v, e) in x.iter_mut().zip(&work) {
            *v = e.abs();
        }
        let cut = (3. * median(&x)).max(0.0003);
        for (i, e) in work.iter_mut().enumerate() {
            if e.abs() > cut {
                jac.row_mut(i).fill(0.);
                *e = 0.;
            }
        }
        let step = solve(&mut jac, &work)?;
        c += step[0];
        h += step[1];
        k += step[2];
    }
    Some([c, 1. + h, k.exp()])
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 96 || !(1..=6).contains(&d) || n != y.len() || !all_finite(y) || !x.is_finite() {
        return None;
    }
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gain = (hi - lo) / 2.;
    if !gain.is_normal() {
        return None;
    }
    let bias = lo + gain;
    let angle: Vec<_> = y.iter().map(|z| ((z - bias) / gain).clamp(-1., 1.).acos()).collect();
    let mut bins = [0; 8];
    for q in &angle {
        bins[((q * 8. / PI) as usize).min(7)] += 1;
    }
    if bins[0].min(bins[7]) * 16 < n || bins.iter().any(|&count| count * 32 < n) {
        return None;
    }
    let wave = Wave { x, y, gain, bias, angle };
    let mut features = Vec::new();
    let mut add = |a| {
        if let Some(f) = Feature::new(x, a) {
            features.push(f);
        }
    };
    for i in 0..d {
        add(Atom::Axis(i));
        for j in 0..=i {
            add(Atom::Product(i, j));
        }
        if !x.col_iter(i).any(|v| v == 0.) {
            add(Atom::Inverse(i));
            for j in 0..d {
                if j != i {
                    add(Atom::Ratio(j, i));
                }
            }
        }
    }
    let mut rows: Vec<_> = (0..n).map(|i| (0., i)).collect();
    for u in &features {
        if let Some(law) = (Ridge { u, v: None }).identify(&wave, 0., &mut rows) {
            return Some(law);
        }
    }
    rows.sort_unstable_by(|a, b| wave.angle[a.1].total_cmp(&wave.angle[b.1]));
    let chords: Vec<Vec<_>> = features
        .iter()
        .map(|f| {
            let mut chords = Vec::with_capacity(3 * n - 6);
            for lag in 1..=3 {
                chords.extend(rows.iter().zip(&rows[lag..]).map(|(a, b)| f.values[a.1] - f.values[b.1]));
            }
            chords
        })
        .collect();
    let mut pairs = Vec::new();
    for (i, a) in chords.iter().enumerate() {
        for (j, b) in chords[..i].iter().enumerate() {
            if let Some((hits, swap, r)) = direction(a, b) {
                let (u, v) = if swap { (j, i) } else { (i, j) };
                pairs.push((hits, u, v, r));
            }
        }
    }
    pairs.sort_unstable_by_key(|p| std::cmp::Reverse(p.0));
    for &(_, i, j, r) in pairs.iter().take(32) {
        let ridge = Ridge { u: &features[i], v: Some(&features[j]) };
        if let Some(law) = ridge.identify(&wave, r, &mut rows) {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu};
    use eqfind_npyrand::Generator;

    fn transfer(f: impl Fn(&[f64]) -> f64) {
        let draw = |seed, width: f64| Mat::from_vec(384, 4, Generator::new(seed).uniform_vec(-width, width, 4 * 384));
        let train = draw(519, 6.);
        let mut y: Vec<_> = train.row_iter().map(&f).collect();
        let expr = propose(&train, &y).expect("lost ridge");
        let test = draw(241, 8.);
        let truth: Vec<_> = test.row_iter().map(&f).collect();
        let error = fvu(&Columns::new(&test).eval(&expr), &truth).unwrap();
        assert!(error < 1e-18, "{expr}: FVU {error}");
        y[193] += 0.12;
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn logarithm_on_both_sides_of_a_moving_zero() {
        transfer(|x| 1.63 * (5.96 * (1.5 * x[3] * x[1] - 0.71 * x[2] / x[0]).abs().ln() + 1.9).cos() - 3.);
    }

    #[test]
    fn logarithm_outside_its_singular_domain_boundary() {
        transfer(|x| 1.7 * (32.4 * (94. + 0.85 * x[1] * x[3] - 0.53 * x[0] * x[0]).ln() - 2.07).cos() + 2.1);
    }

    #[test]
    fn shifted_root_with_independent_gain_and_phase() {
        transfer(|x| -2.98 * (9.7 * (1.37 + x[2] * x[2]).sqrt() + 0.72).sin() + 0.37);
    }

    #[test]
    fn exponent_is_continuous_and_not_a_root_order() {
        transfer(|x| 4.29 + 1.6 * (2.31 * (2. * x[1] + 3. * x[3] - 0.21).abs().powf(0.732) - 0.43).cos());
    }
}
