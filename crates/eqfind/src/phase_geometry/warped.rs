use super::{Columns, Expr, Mat, PI, constant, dot, fvu, max_abs, median, norm, predict, solve};

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    axes: Vec<Vec<f64>>,
    sd: Vec<f64>,
}

impl Data<'_> {
    fn replay(&self, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        let cols = Columns::new(self.x);
        let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let expr = law(number);
            let Some(v) = predict(&expr, &cols) else { continue };
            if fvu(&v, self.y).is_some_and(|e| e <= 1e-22) && v.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) {
                return Some(expr);
            }
        }
        None
    }
}

fn refine(y: &[f64], p: &mut [f64], eval: impl Fn(usize, &[f64], &mut [f64]) -> f64) -> Option<(Vec<f64>, Mat)> {
    let mut jac = Mat::zeros(y.len(), p.len());
    let mut r = vec![0.; y.len()];
    let mut last = f64::INFINITY;
    for step in 0..=10 {
        for (i, t) in r.iter_mut().enumerate() {
            *t = y[i] - eval(i, p, jac.row_mut(i));
        }
        let loss = dot(&r, &r);
        if !loss.is_finite() || loss > 16. * last {
            return None;
        }
        if step == 10 || (loss - last).abs() <= 1e-8 * loss || loss <= 1e-28 * y.len() as f64 {
            return Some((r, jac));
        }
        last = loss;
        for (a, v) in p.iter_mut().zip(solve(&mut jac, &r)?) {
            *a += v;
        }
    }
    None
}

fn rotate(sums: &mut [[f64; 2]], angle: f64, mut a: f64, mut b: f64) {
    let (s, c) = angle.sin_cos();
    for z in sums {
        z[0] += a;
        z[1] += b;
        (a, b) = (a * c - b * s, a * s + b * c);
    }
}

fn peak(sums: &[[f64; 2]]) -> (usize, f64) {
    let mut best = (0, 0.);
    for (i, &[a, b]) in sums.iter().enumerate() {
        let power = a * a + b * b;
        if power > best.1 {
            best = (i, power);
        }
    }
    best
}

const LAGS: usize = 128;
const RADIUS: f64 = 0.32;

fn line(data: &Data, r: &[f64]) -> Option<Vec<f64>> {
    let mut order: Vec<_> = (0..r.len()).collect();
    let mut best = 0.18;
    let mut pair = None;
    let cosine: [f64; 2 * LAGS] = std::array::from_fn(|i| (PI * i as f64 / LAGS as f64).cos());
    for (slow, v) in data.axes.iter().enumerate() {
        order.sort_unstable_by(|&i, &j| v[i].total_cmp(&v[j]));
        for (fast, u) in data.axes.iter().enumerate() {
            if fast == slow {
                continue;
            }
            let mut bins = [0.; LAGS + 1];
            let mut count = 0;
            for (k, &i) in order.iter().enumerate() {
                for &j in &order[k.saturating_sub(6)..k] {
                    let lag = (u[i] - u[j]).abs();
                    if lag <= RADIUS {
                        bins[(lag * (LAGS as f64 / RADIUS)).round() as usize] += r[i] * r[j];
                        count += 1;
                    }
                }
            }
            if count < 80 {
                continue;
            }
            let cutoff = 4. / (count as f64).sqrt();
            for k in 3..LAGS {
                let power = bins.iter().enumerate().map(|(i, b)| b * cosine[i * k % (2 * LAGS)]).sum::<f64>() / count as f64;
                if power > best && power > cutoff {
                    best = power;
                    pair = Some((fast, slow, k as f64 * PI / RADIUS));
                }
            }
        }
    }
    let (fast, slow, center) = pair?;
    let mut rate = vec![0.; data.axes.len()];
    let mut strongest = (0.36 * r.len() as f64).powi(2);
    for k in -6..=6 {
        let w = center + k as f64;
        let mut sums = [[0.; 2]; 57];
        for (i, &z) in r.iter().enumerate() {
            let v = data.axes[slow][i];
            let (s, c) = (w * data.axes[fast][i] - 28. * v).sin_cos();
            rotate(&mut sums, v, z * c, z * s);
        }
        let (j, power) = peak(&sums);
        if power > strongest {
            strongest = power;
            rate[fast] = w / data.sd[fast];
            rate[slow] = (j as f64 - 28.) / data.sd[slow];
        }
    }
    (rate[fast] != 0.).then_some(rate)
}

#[derive(Clone, Copy)]
enum Load {
    Affine,
    Tilt(usize),
    Harmonic(usize),
}

#[derive(Clone, Copy)]
struct Wave {
    pole: Option<usize>,
    load: Load,
    crease: Option<usize>,
}

impl Wave {
    fn row(self, x: &[f64], p: &[f64], g: &mut [f64]) -> f64 {
        let d = x.len();
        let a = 3 + d;
        let mut k = a + d;
        let mut phase = dot(&p[3..a], x);
        if let Some(i) = self.pole {
            let inv = 1. / (x[i] - p[k + 1]);
            phase += p[k] * inv;
            g[k] = inv;
            g[k + 1] = p[k] * inv * inv;
            k += 2;
        }
        let (s, c) = phase.sin_cos();
        let carrier = p[0] + p[1] * s + p[2] * c;
        let mut linear = 1. + dot(&p[a..a + d], x);
        let mut envelope = 1.;
        match self.load {
            Load::Affine => {}
            Load::Tilt(i) => {
                linear -= p[a + i] * x[i];
                envelope = (p[a + i] * x[i]).exp();
            }
            Load::Harmonic(i) => {
                let (u, v) = (p[k + 1] * x[i]).sin_cos();
                linear += p[a + i] * (u - x[i]) + p[k] * (v - 1.);
                g[k] = carrier * (v - 1.);
                g[k + 1] = carrier * (p[a + i] * v - p[k] * u) * x[i];
                g[a + i] = carrier * u;
                k += 2;
            }
        }
        let tilt = envelope;
        if let Some(i) = self.crease {
            let t = x[i] - p[k + 1];
            envelope += p[k] * t.abs();
            g[k] = carrier * linear * t.abs();
            g[k + 1] = -carrier * linear * p[k] * t.signum();
        }
        let gain = linear * envelope;
        let slope = gain * (p[1] * c - p[2] * s);
        g[..3].copy_from_slice(&[gain, gain * s, gain * c]);
        for (j, &v) in x.iter().enumerate() {
            g[3 + j] = slope * v;
            if !matches!(self.load, Load::Harmonic(i) if i == j) {
                g[a + j] = carrier * envelope * v;
            }
        }
        if let Load::Tilt(i) = self.load {
            g[a + i] = carrier * linear * tilt * x[i];
        }
        if self.pole.is_some() {
            g[a + d] *= slope;
            g[a + d + 1] *= slope;
        }
        gain * carrier
    }

    fn expression(self, data: &Data, p: &[f64], scale: f64, number: fn(f64) -> Expr) -> Expr {
        let d = data.axes.len();
        let a = 3 + d;
        let mut k = a + d;
        let mut phase = Expr::zero();
        let mut linear = Expr::one();
        let mut envelope = Expr::one();
        for (j, sd) in data.sd.iter().enumerate() {
            if (p[3 + j] * sd).abs() > 1e-13 {
                phase = phase + number(p[3 + j]) * Expr::sym(j);
            }
            if matches!(self.load, Load::Tilt(i) | Load::Harmonic(i) if i == j) || (p[a + j] * sd).abs() <= 1e-13 {
                continue;
            }
            linear = linear + number(p[a + j]) * Expr::sym(j);
        }
        if let Some(i) = self.pole {
            phase = phase + number(p[k]) / (Expr::sym(i) - number(p[k + 1]));
            k += 2;
        }
        match self.load {
            Load::Affine => {}
            Load::Tilt(i) => envelope = (number(p[a + i]) * Expr::sym(i)).exp(),
            Load::Harmonic(i) => {
                let t = number(p[k + 1]) * Expr::sym(i);
                linear = linear + number(p[a + i]) * t.sin() + number(p[k]) * (t.cos() - Expr::one());
                k += 2;
            }
        }
        if let Some(i) = self.crease {
            envelope = envelope + number(p[k]) * (Expr::sym(i) - number(p[k + 1])).abs();
        }
        let carrier = number(p[0] * scale) + number(p[1].hypot(p[2]) * scale) * (phase + number(p[2].atan2(p[1]))).sin();
        carrier * linear * envelope
    }
}

fn pole(x: &Mat, p: &[f64], r: &[f64], jac: &Mat) -> Option<(usize, f64, f64)> {
    let mut rows: Vec<_> = (0..r.len()).collect();
    rows.select_nth_unstable_by(12, |&i, &j| r[j].abs().total_cmp(&r[i].abs()));
    let slope: Vec<_> = (0..r.len()).map(|i| p[1] * jac[(i, 2)] - p[2] * jac[(i, 1)]).collect();
    let mut best = 0.40 * dot(r, r);
    let mut pole = None;
    let i = rows[..12].iter().copied().max_by(|&i, &j| r[i].abs().total_cmp(&r[j].abs()))?;
    for &j in &rows[..12] {
        if j == i || r[j] == 0. {
            continue;
        }
        let a = slope[i] / r[i];
        let b = slope[j] / r[j];
        for axis in 0..x.cols() {
            let c = x[(i, axis)] - a * (x[(i, axis)] - x[(j, axis)]) / (a - b);
            let (mut cross, mut energy) = (0., 0.);
            for (k, &t) in r.iter().enumerate() {
                let d = slope[k] / (x[(k, axis)] - c);
                cross += d * t;
                energy += d * d;
            }
            let score = cross * cross / energy;
            if score > best {
                best = score;
                pole = Some((axis, cross / energy, c));
            }
        }
    }
    pole
}

fn tilt(data: &Data, p: &[f64], r: &[f64], jac: &Mat) -> Option<usize> {
    let a = 3 + data.x.cols();
    let gain = &p[a..a + data.x.cols()];
    let mut best = 0.5 * dot(r, r);
    let mut axis = None;
    for (j, &v) in gain.iter().enumerate() {
        if (v * data.sd[j]).abs() < 1e-5 {
            continue;
        }
        let mut loss = 0.;
        for (i, &t) in r.iter().enumerate() {
            let row = data.x.row(i);
            let u = v * row[j];
            let g = 1. + dot(row, gain);
            let change = if u == 0. { 0. } else { (g - u) * u.exp_m1() / u - 1. };
            let e = t - jac[(i, a + j)] * v * change;
            loss += e * e;
        }
        if loss < best {
            best = loss;
            axis = Some(j);
        }
    }
    axis
}

fn harmonic(data: &Data, p: &mut Vec<f64>, r: &[f64], jac: &Mat) -> Option<usize> {
    let d = data.x.cols();
    let a = 3 + d;
    let size = |i: usize| (p[a + i] * data.sd[i]).abs();
    let j = (0..d).max_by(|&i, &j| size(i).total_cmp(&size(j)))?;
    let m = p.len();
    let mut design = Mat::zeros(r.len(), m + 2);
    for i in 0..r.len() {
        let row = design.row_mut(i);
        row[..m].copy_from_slice(jac.row(i));
        let t = data.x[(i, j)];
        row[m] = jac[(i, a + j)] * t;
        row[m + 1] = row[m] * t;
    }
    let step = solve(&mut design, r)?;
    let w = (-6. * step[m + 1] / (p[a + j] + step[a + j])).sqrt();
    if !(1e-4..1.5).contains(&(w * data.sd[j])) {
        return None;
    }
    for (b, t) in p.iter_mut().zip(&step) {
        *b += t;
    }
    p[a + j] /= w;
    p.extend([-2. * step[m] / (w * w), w]);
    Some(j)
}

fn fast(data: &Data, residual: &[f64], scale: f64) -> Option<Expr> {
    let x = data.x;
    let rate = line(data, residual)?;
    let y: Vec<_> = data.y.iter().map(|t| t / scale).collect();
    let mut basis = Mat::zeros(y.len(), 3);
    for i in 0..y.len() {
        let (s, c) = dot(x.row(i), &rate).sin_cos();
        basis.row_mut(i).copy_from_slice(&[1., s, c]);
    }
    let mut p = solve(&mut basis, &y)?;
    p.extend(rate);
    p.resize(3 + 2 * x.cols(), 0.);
    let mut wave = Wave { pole: None, load: Load::Affine, crease: None };
    let fit = |wave: Wave, p: &mut [f64]| refine(&y, p, |i, p, g| wave.row(x.row(i), p, g));
    let (mut r, mut jac) = fit(wave, &mut p)?;
    let size = norm(&y);
    if norm(&r) > 0.12 * size {
        return None;
    }
    if norm(&r) > 1e-12 * size
        && let Some((j, b, c)) = pole(x, &p, &r, &jac)
    {
        wave.pole = Some(j);
        p.extend([b, c]);
        (r, jac) = fit(wave, &mut p)?;
    }
    if norm(&r) > 1e-12 * size {
        wave.load = if let Some(j) = tilt(data, &p, &r, &jac) { Load::Tilt(j) } else { Load::Harmonic(harmonic(data, &mut p, &r, &jac)?) };
        (r, _) = fit(wave, &mut p)?;
    }
    if norm(&r) > 1e-12 * size
        && let Load::Tilt(t) = wave.load
    {
        let gain = &p[3 + x.cols()..3 + 2 * x.cols()];
        let mut best = 0.1 * dot(&r, &r);
        let mut weight = 0.;
        for j in 0..x.cols() {
            let (mut cross, mut energy) = (0., 0.);
            for (i, &e) in r.iter().enumerate() {
                let slope = (y[i] - e) * (-gain[t] * x[(i, t)]).exp() * x[(i, j)].abs();
                cross += e * slope;
                energy += slope * slope;
            }
            if cross * cross > best * energy {
                best = cross * cross / energy;
                weight = cross / energy;
                wave.crease = Some(j);
            }
        }
        wave.crease?;
        p.extend([weight, 0.]);
        (r, _) = fit(wave, &mut p)?;
    }
    if norm(&r) > 1e-11 * size {
        return None;
    }
    data.replay(|number| wave.expression(data, &p, scale, number))
}

fn damped(data: &Data, axis: usize, side: f64) -> Option<Expr> {
    let x = data.x;
    let d = x.cols();
    let n = data.y.len();
    let mut rows: Vec<_> = (0..n).collect();
    let u = &data.axes[axis];
    rows.sort_unstable_by(|&i, &j| (side * u[i]).total_cmp(&(side * u[j])));
    let end = rows[n - 1];
    let t = |i| side * (u[i] - u[end]);
    let (quiet, loud) = rows.split_at(n / 4);
    let mut a = Mat::zeros(quiet.len(), d + 1);
    let mut b = Vec::with_capacity(quiet.len());
    for (k, &i) in quiet.iter().enumerate() {
        a.row_mut(k)[..d].copy_from_slice(x.row(i));
        a[(k, d)] = 1.;
        b.push(data.y[i]);
    }
    let trend = solve(&mut a, &b)?;
    let mut r: Vec<_> = (0..n).map(|i| data.y[i] - (dot(&trend[..d], x.row(i)) + trend[d])).collect();
    let scale = max_abs(&r);
    if !scale.is_normal() {
        return None;
    }
    for z in &mut r {
        *z /= scale;
    }
    let (mut sx, mut sy, mut xx, mut xy) = (0., 0., 0., 0.);
    for k in 0..5 {
        let block = &loud[k * loud.len() / 5..(k + 1) * loud.len() / 5];
        let a = block.iter().map(|&i| t(i)).sum::<f64>() / block.len() as f64;
        let b = 0.5 * (block.iter().map(|&i| r[i] * r[i]).sum::<f64>() / block.len() as f64).ln();
        sx += a;
        sy += b;
        xx += a * a;
        xy += a * b;
    }
    let h = (5. * xy - sx * sy) / (5. * xx - sx * sx);
    if !(0.3..12.).contains(&h) {
        return None;
    }
    let z: Vec<_> = loud.iter().map(|&i| r[i] * (-h * t(i)).exp()).collect();
    let mut best = 0.16 * dot(&z, &z) * z.len() as f64;
    let mut freq = None;
    for (j, v) in data.axes.iter().enumerate() {
        let mut sums = [[0.; 2]; 96];
        for (&i, &w) in loud.iter().zip(&z) {
            rotate(&mut sums, 0.25 * v[i], w, 0.);
        }
        let (k, power) = peak(&sums[2..]);
        if power > best {
            best = power;
            freq = Some((j, 0.25 * (k + 2) as f64));
        }
    }
    let (j, rate) = freq?;
    let mut basis = Mat::zeros(n, d + 3);
    let mut ratios = Vec::with_capacity(d - 1);
    if x.col_iter(axis).all(|v| v != 0.) {
        for k in 0..d {
            if k != axis {
                let values: Vec<_> = (0..n).map(|i| (x[(i, k)] / x[(i, axis)]).sin()).collect();
                ratios.push((k, values));
            }
        }
    }
    let charts = || data.axes.iter().chain(ratios.iter().map(|(_, v)| v));
    for (i, &v) in data.axes[j][..n].iter().enumerate() {
        let (s, c) = (rate * v).sin_cos();
        let w = (h * t(i)).exp();
        basis.row_mut(i)[..d].copy_from_slice(x.row(i));
        basis.row_mut(i)[d..].copy_from_slice(&[1., s * w, c * w]);
    }
    let mut p = solve(&mut basis, &r)?;
    p.push(h);
    let m = p.len();
    p.resize(m + d + ratios.len(), 0.);
    p[m + j] = rate;
    let (error, _) = refine(&r, &mut p, |i, p, g| {
        let phase = charts().zip(&p[m..]).map(|(v, a)| a * v[i]).sum::<f64>();
        let (s, c) = phase.sin_cos();
        let w = (p[d + 3] * t(i)).exp();
        let wave = w * (p[d + 1] * s + p[d + 2] * c);
        let slope = w * (p[d + 1] * c - p[d + 2] * s);
        g[..d].copy_from_slice(x.row(i));
        g[d..m].copy_from_slice(&[1., w * s, w * c, t(i) * wave]);
        for (v, a) in charts().zip(&mut g[m..]) {
            *a = v[i] * slope;
        }
        dot(&p[..d], x.row(i)) + p[d] + wave
    })?;
    if norm(&error) > 1e-7 * norm(&r) {
        return None;
    }
    let amplitude = scale * p[d + 1].hypot(p[d + 2]);
    let cutoff = 1e-14 * max_abs(data.y);
    let mut offset = p[d + 2].atan2(p[d + 1]);
    for k in 0..d {
        if p[m + k].abs() * amplitude <= cutoff {
            p[m + k] = 0.;
        } else {
            offset -= p[m + k] * (x[(0, k)] / data.sd[k] - data.axes[k][0]);
            p[m + k] /= data.sd[k];
        }
    }
    let decay = side * p[d + 3] / data.sd[axis];
    let level = amplitude.ln() - decay * x[(end, axis)];
    let level = if level.abs() * amplitude <= cutoff { 0. } else { level };
    data.replay(|number| {
        let mut phase = number(offset);
        let mut line = number(trend[d] + scale * p[d]);
        for k in 0..d {
            let u = Expr::sym(k);
            let b = trend[k] + scale * p[k];
            if b.abs() * data.sd[k] > cutoff {
                line = line + number(b) * u.clone();
            }
            if p[m + k] != 0. {
                phase = phase + number(p[m + k]) * u;
            }
        }
        for ((k, _), &b) in ratios.iter().zip(&p[m + d..]) {
            if b.abs() * amplitude > cutoff {
                phase = phase + number(b) * (Expr::sym(*k) / Expr::sym(axis)).sin();
            }
        }
        line + (number(decay) * Expr::sym(axis) + number(level)).exp() * phase.sin()
    })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    let n = y.len();
    if !(2..=10).contains(&d) || n < 96 || n < 16 * (d + 1) {
        return None;
    }
    let size = max_abs(y);
    if !(1e-60..=1e60).contains(&size) {
        return None;
    }
    let mean = y.iter().sum::<f64>() / n as f64;
    let ss = y.iter().map(|t| (t - mean).powi(2)).sum::<f64>();
    if ss <= 1e-26 * size * size {
        return None;
    }
    let kurt = y.iter().map(|t| ((t - mean).powi(2) / ss).powi(2)).sum::<f64>() * n as f64;
    let mut data = Data { x, y, axes: Vec::with_capacity(d), sd: Vec::with_capacity(d) };
    let mut correlation: f64 = 0.;
    for j in 0..d {
        let center = x.col_iter(j).sum::<f64>() / n as f64;
        let mut z: Vec<_> = x.col_iter(j).map(|v| v - center).collect();
        let sd = (dot(&z, &z) / n as f64).sqrt();
        if !sd.is_normal() {
            return None;
        }
        for t in &mut z {
            *t /= sd;
        }
        correlation = correlation.max(dot(&z, y).abs());
        data.axes.push(z);
        data.sd.push(sd);
    }
    if kurt > 2.8 && correlation < 0.9 * (ss * n as f64).sqrt() {
        return None;
    }
    let mut design = Mat::zeros(n, d + 1);
    for i in 0..n {
        design.row_mut(i)[..d].copy_from_slice(x.row(i));
        design[(i, d)] = 1.;
    }
    let p = solve(&mut design, y)?;
    let mut r: Vec<_> = (0..n).map(|i| y[i] - (dot(&p[..d], x.row(i)) + p[d])).collect();
    let energy = dot(&r, &r);
    if energy < 1e-23 * ss {
        return None;
    }
    let mut moment: f64 = 0.;
    let mut axis = 0;
    for (j, v) in data.axes.iter().enumerate() {
        let m = v.iter().zip(&r).map(|(u, e)| u * e * e).sum::<f64>() / energy;
        if m.abs() > moment.abs() {
            moment = m;
            axis = j;
        }
    }
    if energy < 0.01 * ss && moment.abs() > 0.75 {
        return damped(&data, axis, moment.signum());
    }
    if energy < 0.35 * ss || kurt > 2.8 || moment.abs() < 0.15 {
        return None;
    }
    let scale = (n as f64 / energy).sqrt();
    for e in &mut r {
        *e = (*e * scale).clamp(-1.7, 1.7);
    }
    fast(&data, &r, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, formula: &str, transform: impl Fn(&mut [f64])) {
        let truth = parse(formula).unwrap();
        let draw = |seed, width: f64| {
            let mut x = Mat::from_vec(400, d, Generator::new(seed).uniform_vec(-width, width, d * 400));
            for row in x.as_mut_slice().chunks_exact_mut(d) {
                transform(row);
            }
            x
        };
        let x = draw(157, 1.7);
        let mut y = Columns::new(&x).eval(&truth);
        let fitted = propose(&x, &y).unwrap_or_else(|| panic!("lost {formula}"));
        let cols = Columns::new(&draw(3921, 2.1));
        let obs = cols.eval(&truth);
        let pred = cols.eval(&fitted);
        assert!(fvu(&pred, &obs).unwrap() <= 1e-22, "{fitted}");
        let floor = median(&obs.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        assert!(pred.iter().zip(&obs).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor), "{fitted}");
        y[127] = -y[127];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn short_arc_modulates_an_oblique_carrier() {
        transfer(4, "(1.35+sin(319*x2-14.17*x0+0.16*x1+0.27))*(1.9+1.63*sin(0.27*x3+0.32))", |_| {});
    }

    #[test]
    fn pole_and_weak_displaced_sheet() {
        transfer(5, "(1+0.27*x1)*(exp(-0.037*x3)+0.00032*Abs(x0+0.075))*(0.39+sin(428*x2+0.0045/(x4-0.43)+0.15))", |row| {
            row[4] += 0.43 + 0.022 * row[4].signum();
        });
    }

    #[test]
    fn nuisance_trend_and_independent_decay_axis() {
        transfer(3, "1.3*x0+0.4*x1+exp(-0.89*x2)*sin(2.36*x1-1.42*sin(x0/x2)+0.21)", |row| row[2] = 11. + 2.4 * row[2]);
    }
}
