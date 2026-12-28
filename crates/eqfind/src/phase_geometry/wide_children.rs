use super::{Atom, Expr, Mat, Panel, all_finite, axpy, dot, max_abs, median, norm, solve, spectrum, with_trend};

fn profile(rows: &[usize], width: usize, mut h: f64, row: impl Fn(usize, f64, &[f64], &mut [f64]) -> (f64, f64)) -> Option<(f64, Vec<f64>)> {
    let mut b = vec![0.; width];
    let mut rhs = vec![0.; rows.len()];
    let mut design = Mat::zeros(rows.len(), width);
    for iter in 0..15 {
        if iter == 1 {
            design = Mat::zeros(rows.len(), width + 1);
        }
        let mut error = 0.;
        for (i, &r) in rows.iter().enumerate() {
            let a = design.row_mut(i);
            let (y, dh) = row(r, h, &b, &mut a[..width]);
            rhs[i] = y;
            if iter > 0 {
                error += (dot(&a[..width], &b) - y).powi(2);
                a[width] = dh;
            }
        }
        if iter > 0 {
            let loss = error.sqrt() / norm(&rhs);
            if !loss.is_finite() || (iter > 5 && loss > 0.02) {
                return None;
            }
            if loss < 8e-15 || iter == 14 {
                return (loss < 1e-10).then_some((h, b));
            }
        }
        b = solve(&mut design, &rhs)?;
        if iter > 0 {
            h += b.pop()?;
        }
    }
    None
}

struct Carrier {
    clock: Atom,
    rows: Vec<usize>,
    core: usize,
    step: f64,
}

impl Carrier {
    fn new(x: &Mat, clock: Atom) -> Option<Self> {
        let mut rows: Vec<_> = (0..x.rows()).collect();
        let speed = |&i: &usize| clock.value(x.row(i)).abs();
        rows.sort_unstable_by(|i, j| speed(i).total_cmp(&speed(j)));
        let core = rows.len() * 4 / 5;
        let span = speed(&rows[core - 1]);
        if !span.is_normal() || !speed(rows.last()?).is_finite() {
            return None;
        }
        Some(Self { clock, rows, core, step: 1.4 / span })
    }

    fn peaks(&self, x: &Mat, order: f64, signal: impl Fn(usize, f64) -> (f64, f64)) -> Vec<f64> {
        const BINS: usize = 128;
        let mut sums = [spectrum::EMPTY; BINS + 1];
        let mut energy = 0.;
        let n = self.core.min(112);
        let rows = (0..n).map(|j| {
            let i = self.rows[j * self.core / n];
            let u = self.clock.value(x.row(i));
            let (w, phase) = signal(i, u);
            energy += w * w;
            let (s, c) = phase.sin_cos();
            (u * self.step, w * c, w * s)
        });
        spectrum::transform(&mut sums, rows);
        let mut power = [0.; 2 * BINS + 1];
        for (k, bin) in sums.iter().enumerate() {
            let [a, b, c, h] = spectrum::totals(bin);
            power[BINS + k] = (a - b).powi(2) + (c + h).powi(2);
            power[BINS - k] = (a + b).powi(2) + (c - h).powi(2);
        }
        let floor = 0.43_f64.powi(2) * n as f64 * energy;
        let mut peaks: Vec<_> = (0..power.len())
            .filter(|&j| power[j] > floor && (j == 0 || power[j] > power[j - 1]) && (j + 1 == power.len() || power[j] >= power[j + 1]))
            .collect();
        peaks.sort_unstable_by(|&i, &j| power[j].total_cmp(&power[i]));
        peaks.into_iter().map(|j| (j as f64 - BINS as f64) * self.step / order).collect()
    }
}

fn bounded(panel: &Panel<'_>) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    let (n, d) = x.shape();
    let m = d + 1;
    let mut design = Mat::from_fn(n, m, |i, j| if j == d { 1. } else { x[(i, j)] });
    let trend = solve(&mut design, y)?;
    let z: Vec<_> = (0..n).map(|i| y[i] - trend[d] - dot(x.row(i), &trend[..d])).collect();
    let energy = dot(&z, &z);
    let kurtosis = z.iter().map(|v| v.powi(4)).sum::<f64>() * n as f64 / energy.powi(2);
    if !(1.15..=1.95).contains(&kurtosis) || energy < 1e-22 * dot(y, y) {
        return None;
    }
    for k in 0..d {
        let Some(carrier) = Carrier::new(x, Atom::Axis(k)) else { continue };
        for mask in 1usize..(1 << d) {
            if mask & (1 << k) != 0 || mask.count_ones() > 3 {
                continue;
            }
            let axes: Vec<_> = (0..d).filter(|&j| mask & (1 << j) != 0).collect();
            for signs in 0..(1 << (axes.len() - 1)) {
                let sign = |j| if signs & (1usize << j) == 0 { 1. } else { -1. };
                let offset = |i| axes.iter().enumerate().map(|(j, &l)| sign(j) * x[(i, l)]).sum::<f64>();
                for seed in carrier.peaks(x, 1., |i, u| (z[i], u * offset(i))) {
                    let Some((h, mut b)) = profile(&carrier.rows, m + 2, seed, |i, h, b, a| {
                        let u = x[(i, k)];
                        let (s, c) = (u * (offset(i) + h)).sin_cos();
                        a[..d].copy_from_slice(x.row(i));
                        a[d..].copy_from_slice(&[1., s, c]);
                        (z[i], u * (b[m] * c - b[m + 1] * s))
                    }) else {
                        continue;
                    };
                    axpy(1., &trend, &mut b[..m]);
                    if let Some(law) = panel.finish(|num| {
                        let v = axes.iter().enumerate().fold(num(h), |v, (j, &l)| v + num(sign(j)) * Expr::sym(l));
                        let theta = Expr::sym(k) * v;
                        let (s, c) = (b[m], b[m + 1]);
                        let wave = if s.abs() < 1e-12 * c.abs() {
                            num(c) * theta.cos()
                        } else if c.abs() < 1e-12 * s.abs() {
                            num(s) * theta.sin()
                        } else {
                            num(s) * theta.sin() + num(c) * theta.cos()
                        };
                        with_trend(wave, x, &b[..m], s.hypot(c), num)
                    }) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

struct Envelope(Vec<(usize, i32)>);

impl Envelope {
    fn slopes(x: &Mat, y: &[f64]) -> Option<Vec<f64>> {
        let rows: Vec<_> = (0..y.len()).filter(|&i| y[i].is_normal() && x.row(i).iter().all(|v| v.is_normal())).collect();
        if rows.len() < 48 {
            return None;
        }
        let mut a = Mat::from_fn(rows.len(), x.cols() + 1, |i, j| if j == x.cols() { 1. } else { x[(rows[i], j)].abs().ln() });
        let log_y: Vec<_> = rows.iter().map(|&i| y[i].abs().ln()).collect();
        let mut slopes = solve(&mut a, &log_y)?;
        slopes.pop();
        Some(slopes)
    }

    fn remove(&self, j: usize) -> Self {
        Self(self.0.iter().copied().filter(|&(i, _)| i != j).collect())
    }

    fn value(&self, row: &[f64]) -> f64 {
        self.0.iter().map(|&(j, p)| row[j].powi(p)).product()
    }

    fn expr(&self) -> Expr {
        self.0.iter().fold(Expr::one(), |v, &(j, p)| v * Expr::sym(j).powi(p as _))
    }
}

fn power(panel: &Panel<'_>, strong: &Envelope) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    let (n, d) = x.shape();
    let m = d + 1;
    let z: Vec<_> = (0..n).map(|i| y[i] / strong.value(x.row(i))).collect();
    let scale = median(&z.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !all_finite(&z) || !scale.is_normal() {
        return None;
    }
    let weight: Vec<_> = z.iter().map(|v| v.hypot(scale).recip()).collect();
    let pairs: Vec<_> = (0..m).flat_map(|j| (j..m).map(move |k| (j, k))).collect();
    let axis = |i, j| if j == d { 1. } else { x[(i, j)] };
    let rows: Vec<_> = (0..n).collect();
    for k in 0..d {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for (i, &v) in z.iter().enumerate() {
            if v != 0. {
                let s = usize::from(v < 0.);
                lo[s] = lo[s].min(x[(i, k)]);
                hi[s] = hi[s].max(x[(i, k)]);
            }
        }
        if hi[0] > lo[1] && hi[1] > lo[0] {
            continue;
        }
        for r in 1..=4usize {
            if r % 2 == 0 && hi.iter().all(|v| v.is_finite()) {
                continue;
            }
            let width = pairs.len();
            if n < width + r + 8 {
                continue;
            }
            let mut a = Mat::from_fn(n, width + r, |i, j| {
                weight[i]
                    * if j < width {
                        let (l, q) = pairs[j];
                        axis(i, l) * axis(i, q)
                    } else {
                        -z[i] * x[(i, k)].powi((j - width) as i32)
                    }
            });
            let rhs: Vec<_> = (0..n).map(|i| weight[i] * z[i] * x[(i, k)].powi(r as i32)).collect();
            let Some(beta) = solve(&mut a, &rhs) else { continue };
            let h = beta[width + r - 1] / r as f64;
            let (pivot, _) = pairs.iter().enumerate().filter(|(_, p)| p.0 == p.1).max_by(|(i, _), (j, _)| beta[*i].abs().total_cmp(&beta[*j].abs())).unwrap();
            let j = pairs[pivot].0;
            let mut line = vec![0.; m];
            for (&(l, q), &b) in pairs.iter().zip(&beta) {
                if l == j || q == j {
                    line[l + q - j] = if l == q { b } else { 0.5 * b };
                }
            }
            let root: Vec<_> = (0..n).map(|i| z[i].abs().sqrt().copysign(line[d] + dot(&line[..d], x.row(i)))).collect();
            let Some((h, b)) = profile(&rows, m, h, |i, h, _, a| {
                let t = x[(i, k)] + h;
                let u = root[i] * t.abs().powf(0.5 * r as f64);
                a[..d].copy_from_slice(x.row(i));
                a[d] = 1.;
                (u, -0.5 * r as f64 * u / t)
            }) else {
                continue;
            };
            if let Some(law) = panel.finish(|num| {
                let line = with_trend(Expr::zero(), x, &b, max_abs(&b), num);
                num(beta[pivot].signum()) * strong.expr() * line.powi(2) / (Expr::sym(k) + num(h)).powi(r as _)
            }) {
                return Some(law);
            }
        }
    }
    None
}

fn tangent_fit(panel: &Panel<'_>, carrier: &Carrier, v: usize, seed: f64, envelope: &Envelope, trend: Option<usize>) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    let d = x.cols();
    let m = if trend.is_some() { d + 1 } else { 1 };
    let mut z: Vec<_> = (0..y.len()).map(|i| y[i] / envelope.value(x.row(i))).collect();
    if !all_finite(&z) {
        return None;
    }
    let size = median(&z.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !size.is_normal() {
        return None;
    }
    let w: Vec<_> = z.iter().map(|v| v.hypot(size).recip()).collect();
    for (v, w) in z.iter_mut().zip(&w) {
        *v *= w;
    }
    let fit = |rows: &[usize], h| {
        profile(rows, 2 * m, h, |i, h, b, a| {
            let u = carrier.clock.value(x.row(i));
            let (s, c) = (u * (x[(i, v)] + h)).sin_cos();
            let p = trend.map_or(1., |j| x[(i, j)]);
            let mut derivative = z[i] * s;
            for j in 0..m {
                let f = w[i] * if j + 1 == m { 1. } else { x[(i, j)] };
                a[j] = f * p * c;
                a[m + j] = f * s;
                derivative += f * (b[m + j] * c - b[j] * p * s);
            }
            (z[i] * c, u * derivative)
        })
    };
    let (h, _) = fit(&carrier.rows[..carrier.core], seed)?;
    let (h, b) = fit(&carrier.rows, h)?;
    panel.finish(|num| {
        let theta = carrier.clock.expr() * (Expr::sym(v) + num(h));
        let amplitude = |b: &[f64]| if m == 1 { num(b[0]) } else { with_trend(Expr::zero(), x, b, size, num) };
        let wave = amplitude(&b[m..]) * theta.tan();
        let law = if let Some(j) = trend {
            amplitude(&b[..m]) * Expr::sym(j) + wave
        } else if b[0].abs() < 1e-12 * size {
            wave
        } else {
            num(b[0]) + wave
        };
        envelope.expr() * law
    })
}

fn tangent(panel: &Panel<'_>, envelope: &Envelope, offset: Option<usize>) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    if envelope.0.len() < 2 {
        return None;
    }
    let z: Vec<_> = (0..y.len()).map(|i| y[i] / envelope.value(x.row(i))).collect();
    if !all_finite(&z) {
        return None;
    }
    let center = median(&z);
    let spread = median(&z.iter().map(|v| (v - center).abs()).collect::<Vec<_>>());
    if !spread.is_normal() || max_abs(&z) < 6. * spread {
        return None;
    }
    for k in 0..x.cols() {
        let power = envelope.0.iter().find(|&&(j, _)| j == k).map(|&(_, p)| p);
        let trend = match power {
            Some(1) if center.abs() > spread => Some(k),
            None => None,
            _ => continue,
        };
        let mut ratio: Vec<_> = z.iter().enumerate().map(|(i, &r)| if trend.is_some() { (r - center) * x[(i, k)] } else { r - center }).collect();
        let amplitude = median(&ratio.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if !amplitude.is_normal() {
            continue;
        }
        for v in &mut ratio {
            *v = (*v / amplitude).atan();
        }
        let reduced = envelope.remove(k);
        for clock in [Atom::Axis(k), Atom::Inverse(k)] {
            let Some(carrier) = Carrier::new(x, clock) else { continue };
            for v in 0..x.cols() {
                if v == k || offset.is_some_and(|j| j != v) {
                    continue;
                }
                for sign in [1., -1.] {
                    for seed in carrier.peaks(x, 2., |i, u| (1., 2. * (u * x[(i, v)] - sign * ratio[i]))) {
                        if trend.is_none() {
                            if let Some(law) = tangent_fit(panel, &carrier, v, seed, &reduced, None) {
                                return Some(law);
                            }
                        } else {
                            for &(j, p) in &reduced.0 {
                                if p == 1
                                    && let Some(law) = tangent_fit(panel, &carrier, v, seed, &reduced.remove(j), trend)
                                {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.rows() != y.len() || y.len() < 80 || !(3..=9).contains(&x.cols()) {
        return None;
    }
    let scale = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let panel = Panel { x, y, scale, axes: Vec::new() };
    if let Some(law) = bounded(&panel) {
        return Some(law);
    }
    let slopes = Envelope::slopes(x, y)?;
    let envelope = Envelope(slopes.iter().enumerate().filter(|(_, v)| (0.5..4.5).contains(&v.abs())).map(|(i, v)| (i, v.round() as i32)).collect());
    if envelope.0.len() < 2 {
        return None;
    }
    let strong = Envelope(envelope.0.iter().copied().filter(|&(_, p)| p.abs() > 1).collect());
    if !strong.0.is_empty() {
        for r in 2..=4 {
            let cohort = Envelope(slopes.iter().enumerate().filter(|(_, v)| (**v - r as f64).abs() < 0.75).map(|(j, _)| (j, r)).collect());
            if cohort.0.len() >= 2
                && cohort.0 != strong.0
                && let Some(law) = power(&panel, &cohort)
            {
                return Some(law);
            }
        }
        if let Some(law) = power(&panel, &strong) {
            return Some(law);
        }
    }
    tangent(&panel, &envelope, None)
        .or_else(|| envelope.0.iter().filter(|(_, p)| p.abs() == 1).find_map(|&(j, _)| tangent(&panel, &envelope.remove(j), Some(j))))
}

#[cfg(test)]
mod tests {
    use super::super::{Columns, fvu};
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(f: impl Fn(&[f64]) -> f64) {
        let mut rng = Generator::new(319524);
        let mut draw = |n, r: f64| {
            let x = Mat::from_vec(n, 6, rng.uniform_vec(-r, r, n * 6));
            let y = x.row_iter().map(&f).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(384, 7.);
        let law = propose(&x, &y).expect("missing wide law");
        let (fresh, truth) = draw(119, 11.);
        let predicted = Columns::new(&fresh).eval(&law);
        assert!(fvu(&predicted, &truth).unwrap() < 1e-22, "{law}");
        y[311] += 0.37;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn shifted_carrier_with_independent_envelopes() {
        transfer(|x| x[3] * ((x[2] + 0.057 * x[5]) * x[0] + (0.82 * x[2] - 0.17 * x[5]) * (x[0] * (x[4] - 2.314)).tan()));
    }

    #[test]
    fn folded_reciprocal_after_removing_laurent_trend() {
        transfer(|x| -2.13 * x[4] * x[3] / x[5].powi(3) * ((x[1] + 4.291) / x[0]).tan());
        transfer(|x| 0.79 * x[4] * x[3] / x[5].powi(2) * ((x[1] - 0.36) / x[0]).tan());
    }

    #[test]
    fn moving_pole_with_a_crossing_square() {
        transfer(|x| -1.38 * (x[3] * x[0] / (x[5] - 3.743)).powi(3) * (x[4] - 0.62 * x[2] + 1.54).powi(2));
        transfer(|x| (x[3] * x[0] / (x[5] + 0.62)).powi(3) * (x[4] - 0.27 * x[2] + 0.52).powi(2));
    }

    #[test]
    fn mixed_sum_under_a_wide_carrier() {
        transfer(|x| -0.17 * x[3] + 1.47 * (x[4] * (x[0] - x[5] + x[2] - 3.821)).cos());
    }
}
