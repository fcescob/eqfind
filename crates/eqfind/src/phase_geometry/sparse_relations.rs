use super::{Atom, Expr, Mat, PI, Panel, all_finite, axpy, dot, max_abs, median, norm, ptp, solve, spectrum, trial::Normal, with_trend};

fn profile(
    n: usize,
    width: usize,
    mut t: f64,
    bounds: (f64, f64),
    gate: f64,
    work: &mut Mat,
    row: impl Fn(usize, f64, &[f64], &mut [f64]) -> (f64, f64),
) -> Option<(f64, Vec<f64>)> {
    if n < width + 4 || hopeless(t, bounds, gate, work, &row) {
        return None;
    }
    let mut b = vec![0.; width];
    let mut rhs = vec![0.; n];
    let mut a = Mat::zeros(n, width);
    for step in 0..16 {
        if step == 1 {
            a = Mat::zeros(n, width + 1);
        }
        let mut error = 0.;
        for (i, h) in rhs.iter_mut().enumerate() {
            let r = a.row_mut(i);
            let (y, derivative) = row(i, t, &b, &mut r[..width]);
            *h = y;
            if step > 0 {
                error += (dot(&r[..width], &b) - y).powi(2);
                r[width] = derivative;
            }
        }
        if step > 0 {
            let loss = error.sqrt() / norm(&rhs);
            if !loss.is_finite() || (step == 1 && loss > gate) || (step == 5 && loss > 0.02) {
                return None;
            }
            if loss < 8e-15 || step == 15 {
                return (loss < 1e-10).then_some((t, b));
            }
        }
        b = solve(&mut a, &rhs)?;
        if step > 0 {
            let delta = b.pop()?;
            t += delta.clamp(0.8 * (bounds.0 - t), 0.8 * (bounds.1 - t));
            if !t.is_finite() {
                return None;
            }
        }
    }
    None
}

fn hopeless(mut t: f64, bounds: (f64, f64), gate: f64, a: &mut Mat, row: &impl Fn(usize, f64, &[f64], &mut [f64]) -> (f64, f64)) -> bool {
    let (n, width) = (a.rows(), a.cols() - 2);
    let mut b = vec![0.; width];
    let mut sound = true;
    let mut last = f64::INFINITY;
    let mut ceiling = 0.021_f64;
    for step in 0..16 {
        for i in 0..n {
            let r = a.row_mut(i);
            let (y, derivative) = row(i, t, &b, &mut r[..width]);
            r[width] = derivative;
            r[width + 1] = y;
        }
        let gram = a.gram();
        let total = gram[(width + 1, width + 1)];
        if step > 0 {
            let error = if sound {
                (0..width).map(|i| b[i] * (dot(&gram.row(i)[..width], &b) - 2. * gram[(i, width + 1)])).sum::<f64>() + total
            } else {
                a.row_iter().map(|r| (dot(&r[..width], &b) - r[width + 1]).powi(2)).sum()
            };
            let loss = (error / total).sqrt();
            if !(loss > 1e-5) {
                return false;
            }
            if step == 1 {
                ceiling = ceiling.min(loss);
            }
            if (step == 1 && loss > 1.001 * gate) || (step == 5 && loss >= ceiling) || step == 15 {
                return true;
            }
            if step > 5 && (last - loss).abs() < 1e-7 * loss {
                return true;
            }
            last = loss;
        }
        let free = width + usize::from(step > 0);
        let Ok(normal) = Normal::from_gram(Mat::from_fn(free, free, |i, j| gram[(i, j)])) else { return false };
        b = normal.solve((0..free).map(|i| gram[(i, width + 1)]).collect());
        sound = normal.sound();
        if !sound {
            let rest: Vec<_> = a.row_iter().map(|r| r[width + 1] - dot(&r[..free], &b)).collect();
            let mut image = a.tmatvec(&rest);
            image.truncate(free);
            axpy(1., &normal.solve(image), &mut b);
        }
        if step > 0 {
            let Some(delta) = b.pop() else { return false };
            t += delta.clamp(0.8 * (bounds.0 - t), 0.8 * (bounds.1 - t));
        }
    }
    false
}

struct Lift {
    terms: Vec<Option<Atom>>,
    values: Mat,
    scales: Vec<f64>,
}

impl Lift {
    fn new(x: &Mat, exclude: Option<usize>) -> Self {
        let axes = || (0..x.cols()).filter(|&j| Some(j) != exclude);
        let mut terms: Vec<_> = axes().map(|j| Some(Atom::Axis(j))).collect();
        terms.push(None);
        for j in axes() {
            for k in axes().filter(|&k| k >= j) {
                terms.push(Some(Atom::Product(j, k)));
            }
        }
        let values = Mat::from_fn(x.rows(), terms.len(), |i, j| terms[j].map_or(1., |u| u.value(x.row(i))));
        let scales = values.col_norms();
        Self { terms, values, scales }
    }

    fn poly(&self, b: &[f64], number: fn(f64) -> Expr) -> Expr {
        let size = b.iter().zip(&self.scales).map(|(v, s)| v.abs() * s).fold(0., f64::max);
        let mut sum = Expr::zero();
        for (j, &v) in b.iter().enumerate() {
            if v.abs() * self.scales[j] > 1e-12 * size {
                sum = sum + number(v) * self.terms[j].map_or_else(Expr::one, Atom::expr);
            }
        }
        sum
    }
}

fn folded(panel: &Panel<'_>) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    let n = y.len();
    if y.iter().filter(|v| v.abs() < 1.).count() * 4 < n {
        return None;
    }
    let angle: Vec<_> = y.iter().map(|v| v.atan()).collect();
    let lift = Lift::new(x, None);
    let m = lift.terms.len();
    let d = x.cols() + 1;
    let bank = Mat::from_fn(m + d, n, |j, i| if j < m { angle[i] * lift.values[(i, j)] } else { -lift.values[(i, j - m)] });
    let mut mask: Vec<_> = (0..n).collect();
    let mut residual = vec![0.; n];
    let mut rhs = vec![0.; n / 2];
    for anchor in 0..d {
        let target = bank.row(m + anchor);
        mask.select_nth_unstable_by(n / 2, |&i, &j| angle[i].abs().total_cmp(&angle[j].abs()));
        residual.copy_from_slice(target);
        let mut support = Vec::new();
        for _ in 0..8 {
            let mut best = 0.;
            let mut next = None;
            for j in 0..if support.is_empty() { m } else { m + d } {
                if j == m + anchor || support.contains(&j) {
                    continue;
                }
                let a = bank.row(j);
                let (mut gain, mut energy) = (0., 0.);
                for &i in &mask[..n / 2] {
                    gain += a[i] * residual[i];
                    energy += a[i] * a[i];
                }
                let score = gain.abs() / energy.sqrt();
                if score > best {
                    best = score;
                    next = Some(j);
                }
            }
            let Some(j) = next else { break };
            if support.is_empty() && best.powi(2) < 0.16 * mask[..n / 2].iter().map(|&i| target[i].powi(2)).sum::<f64>() {
                break;
            }
            support.push(j);
            let mut design = Mat::zeros(n / 2, support.len());
            let mut exact = false;
            for _ in 0..2 {
                for (k, h) in rhs.iter_mut().enumerate() {
                    *h = -target[mask[k]];
                    for (t, &j) in design.row_mut(k).iter_mut().zip(&support) {
                        *t = bank[(j, mask[k])];
                    }
                }
                let Some(b) = solve(&mut design, &rhs) else { break };
                residual.copy_from_slice(target);
                for (&v, &j) in b.iter().zip(&support) {
                    axpy(v, bank.row(j), &mut residual);
                }
                mask.select_nth_unstable_by(n / 2, |&i, &j| residual[i].abs().total_cmp(&residual[j].abs()));
                if residual[mask[n / 2]].abs() > 1e-10 * max_abs(&rhs) {
                    continue;
                }
                let mut coeff = vec![0.; m + d];
                coeff[m + anchor] = 1.;
                for (&v, &j) in b.iter().zip(&support) {
                    coeff[j] = v;
                }
                if let Some(law) = panel.finish(|num| (lift.poly(&coeff[m..], num) / lift.poly(&coeff[..m], num)).tan()) {
                    return Some(law);
                }
                exact = true;
                break;
            }
            if exact {
                break;
            }
        }
    }
    None
}

fn peaks(points: impl Iterator<Item = (f64, f64)>, step: f64, bins: usize, threshold: f64) -> Vec<f64> {
    let mut energy = 0.;
    let rows = points.map(|(u, z)| {
        energy += z * z;
        (step * u, z)
    });
    let trace = spectrum::trace(bins, rows);
    let power: Vec<_> = (1..=bins).map(|k| trace.bin(k)).map(|(c, s)| c * c + s * s).collect();
    let floor = threshold * threshold * trace.count as f64 * energy;
    let mut top: Vec<_> =
        (0..bins).filter(|&i| power[i] > floor && (i == 0 || power[i] > power[i - 1]) && (i + 1 == bins || power[i] >= power[i + 1])).collect();
    top.sort_unstable_by(|&i, &j| power[j].total_cmp(&power[i]));
    top.into_iter().take(3).map(|i| (i + 1) as f64 * step).collect()
}

fn root_wave(panel: &Panel<'_>) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    let n = y.len();
    let mut tails: Vec<_> = (0..n).collect();
    let count = (n / 24).max(6);
    tails.select_nth_unstable_by(count, |&i, &j| y[j].abs().total_cmp(&y[i].abs()));
    for j in 0..x.cols() {
        if x.col_iter(j).any(|t| t < 0.) {
            continue;
        }
        let u: Vec<_> = x.col_iter(j).map(f64::sqrt).collect();
        let span = ptp(&u);
        if !span.is_normal() {
            continue;
        }
        let mut lift = Lift::new(x, Some(j));
        let m = lift.terms.len();
        let rates = peaks(tails[..count].iter().map(|&i| (2. * u[i], 1.)), PI / (4. * span), 64, 0.58);
        // Remove the static polynomial before testing a rate. This leaves
        // the rational span unchanged but measures progress on the wave.
        let mut residual = y.to_vec();
        for (i, z) in residual.iter_mut().enumerate() {
            let w = z.hypot(panel.scale).recip();
            for v in lift.values.row_mut(i) {
                *v *= w;
            }
            *z *= w;
        }
        let base = Normal::new(&lift.values).ok().map(|fit| fit.fit(&lift.values, &residual));
        if let Some(b) = &base {
            for (i, z) in residual.iter_mut().enumerate() {
                *z -= dot(lift.values.row(i), b);
            }
        }
        let mut work = Mat::zeros(n, 2 * m + 3);
        for rate in [1., PI / span].into_iter().chain(rates) {
            let fit = profile(n, 2 * m + 1, rate, (0., f64::INFINITY), 0.6, &mut work, |i, t, b, a| {
                let (s, c) = (t * u[i]).sin_cos();
                let p = lift.values.row(i);
                for k in 0..m {
                    a[k] = p[k] * c;
                    a[k + m] = p[k] * s;
                }
                a[2 * m] = residual[i] * s;
                let ds = residual[i] - dot(p, &b[..m]);
                let dc = dot(p, &b[m..2 * m]) + residual[i] * b[2 * m];
                (residual[i] * c, u[i] * (ds * s + dc * c))
            });
            let Some((rate, mut b)) = fit else { continue };
            if let Some(base) = &base {
                axpy(1., base, &mut b[..m]);
                axpy(-b[2 * m], base, &mut b[m..2 * m]);
            }
            if let Some(law) = panel.finish(|num| {
                let t = (num(rate) * Expr::sym(j).sqrt()).tan();
                let top = lift.poly(&b[..m], num) + lift.poly(&b[m..2 * m], num) * &t;
                if b[2 * m].abs() < 1e-13 { top } else { top / (Expr::one() - num(b[2 * m]) * t) }
            }) {
                return Some(law);
            }
        }
    }
    None
}

struct Radical {
    i: usize,
    j: usize,
    sign: f64,
    bounds: (f64, f64),
    seed: f64,
}

impl Radical {
    fn new(x: &Mat, i: usize, j: usize, sign: f64) -> Option<Self> {
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
        for r in x.row_iter() {
            let t = -sign * r[i];
            min = min.min(t);
            max = max.max(t);
            if r[j] > 0. {
                lo = lo.max(t);
            } else if r[j] < 0. {
                hi = hi.min(t);
            } else {
                return None;
            }
            if hi <= lo {
                return None;
            }
        }
        let seed = if lo.is_infinite() {
            hi - (max - min)
        } else if hi.is_infinite() {
            lo + (max - min)
        } else {
            (lo + hi) * 0.5
        };
        (lo < seed && seed < hi).then_some(Self { i, j, sign, bounds: (lo, hi), seed })
    }
}

fn radical(panel: &Panel<'_>) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    let d = x.cols();
    let m = d + 1;
    let n = y.len();
    let mut roots = Vec::new();
    for i in 0..d {
        for j in 0..d {
            if i == j {
                continue;
            }
            for sign in [1., -1.] {
                if let Some(g) = Radical::new(x, i, j, sign) {
                    roots.push(g);
                }
            }
        }
    }
    if roots.is_empty() {
        return None;
    }
    let w: Vec<_> = y.iter().map(|v| v.hypot(panel.scale).recip()).collect();
    let mut design = Mat::zeros(n, 2 * m);
    let mut rhs = vec![0.; n];
    let fixed = |g: &Radical| g.bounds.0.is_finite() && g.bounds.1.is_finite();
    let has_fixed = roots.iter().any(fixed);
    let mut candidates = Vec::new();
    let mut best = f64::INFINITY;
    let directions = Mat::from_fn(roots.len(), n, |j, i| {
        let g = &roots[j];
        ((g.sign * x[(i, g.i)] + g.seed) / x[(i, g.j)]).sqrt()
    });
    let squares = Mat::from_fn(roots.len(), n, |j, i| directions[(j, i)].powi(2));
    let mut moments = Mat::zeros(n, 2 * m + 1);
    let mut energy = vec![0.; n];
    for i in 0..d {
        for j in i..d {
            let p = Atom::Product(i, j);
            for (k, r) in x.row_iter().enumerate() {
                let a = p.value(r);
                rhs[k] = w[k] * y[k] * a;
                let row = design.row_mut(k);
                for l in 0..m {
                    let v = w[k] * if l == d { 1. } else { r[l] };
                    row[l] = v * a;
                    row[m + l] = v;
                }
            }
            let normal = Normal::new(&design).ok();
            let quick = normal.as_ref().map(|normal| normal.fit(&design, &rhs));
            let Some(b) = quick.or_else(|| solve(&mut design, &rhs)) else { continue };
            // At zero modulation the derivative for every root g is g*v,
            // where v is the weighted, detrended response. Project it off
            // the fitted design before measuring its gain on the residual.
            let mut sse = 0.;
            for (k, r) in x.row_iter().enumerate() {
                let v = w[k] * (y[k] - dot(&b[..d], r) - b[d]);
                let residual = v * p.value(r) - w[k] * (dot(&b[m..m + d], r) + b[2 * m - 1]);
                let row = moments.row_mut(k);
                for (u, a) in row.iter_mut().zip(design.row(k)) {
                    *u = v * a;
                }
                row[2 * m] = v * residual;
                energy[k] = v * v;
                sse += residual * residual;
            }
            let loss = sse.sqrt() / norm(&rhs);
            if !loss.is_normal() {
                continue;
            }
            best = best.min(loss);
            if loss > 0.35_f64.min(1.5 * best) && !has_fixed {
                continue;
            }
            let Some(fit) = normal else {
                candidates.extend(roots.iter().map(|g| (loss * loss, loss, p, g)));
                continue;
            };
            let mut inner = directions.matmul(&moments);
            let norms = squares.matvec(&energy);
            for (k, g) in roots.iter().enumerate() {
                let (h, target) = inner.row_mut(k).split_at_mut(2 * m);
                fit.reduce(h);
                let den = norms[k] - dot(h, h);
                let fraction = if den > 0. { target[0].powi(2) / (sse * den) } else { 0. };
                let score = loss * loss * (1. - fraction).max(0.);
                candidates.push((score, loss, p, g));
            }
        }
    }
    // Two-sided sign constraints already localize the shift. Keep these
    // regardless of the tangent ranking used for unbounded shifts.
    candidates.retain(|&(_, loss, _, g)| fixed(g) || loss <= 0.35_f64.min(1.5 * best));
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut work = Mat::zeros(n, 3 * m + 3);
    let mut remaining = 16;
    for (_, loss, p, g) in candidates {
        if !fixed(g) {
            if remaining == 0 {
                continue;
            }
            remaining -= 1;
        }
        let fit = profile(n, 3 * m + 1, g.seed, g.bounds, 0.6 * loss, &mut work, |i, h, b, a| {
            let r = x.row(i);
            let u = p.value(r);
            let v = ((g.sign * r[g.i] + h) / r[g.j]).sqrt();
            for j in 0..m {
                let t = w[i] * if j == d { 1. } else { r[j] };
                a[j] = u * t;
                a[m + j] = t;
                a[2 * m + j] = v * t;
            }
            a[3 * m] = -w[i] * y[i] * v;
            let derivative = (dot(&b[2 * m..2 * m + d], r) + b[3 * m - 1] - b[3 * m] * y[i]) / (2. * v * r[g.j]);
            (w[i] * u * y[i], w[i] * derivative)
        });
        let Some((shift, b)) = fit else { continue };
        if let Some(law) = panel.finish(|num| {
            let v = ((num(g.sign) * Expr::sym(g.i) + num(shift)) / Expr::sym(g.j)).sqrt();
            let top = with_trend(Expr::zero(), x, &b[m..2 * m], max_abs(&b[m..2 * m]), num);
            let fraction = top / (p.expr() + num(b[3 * m]) * v);
            with_trend(fraction, x, &b[..m], panel.scale, num)
        }) {
            return Some(law);
        }
    }
    None
}

fn harmonic(panel: &Panel<'_>) -> Option<Expr> {
    let (x, y) = (panel.x, panel.y);
    let (n, d) = x.shape();
    let m = d + 1;
    let mut rows = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);
    let mut phase = vec![0.; n];
    for envelope in 0..d {
        rows.clear();
        targets.clear();
        for (i, &v) in y.iter().enumerate() {
            let a = x[(i, envelope)];
            if a != 0. {
                rows.push(i);
                targets.push(v / a);
            }
        }
        if rows.len() < 48 || !all_finite(&targets) {
            continue;
        }
        let mut a = Mat::from_fn(rows.len(), m, |i, j| if j == d { 1. } else { x[(rows[i], j)] });
        let Some(trend) = solve(&mut a, &targets) else { continue };
        let mut residual = vec![0.; n];
        for (&i, &z) in rows.iter().zip(&targets) {
            residual[i] = z - trend[d] - dot(x.row(i), &trend[..d]);
        }
        let energy = dot(&residual, &residual);
        let fourth = residual.iter().map(|v| v.powi(4)).sum::<f64>();
        if energy <= 1e-24 * dot(&targets, &targets) || fourth * rows.len() as f64 > 2.25 * energy * energy {
            continue;
        }
        let core = rows.len().min(96);
        for j in 0..d {
            for k in j..d {
                let pair = Atom::Product(j, k);
                for l in k..d {
                    for &i in &rows {
                        phase[i] = pair.value(x.row(i)) * x[(i, l)];
                    }
                    rows.select_nth_unstable_by(core - 1, |&i, &j| phase[i].abs().total_cmp(&phase[j].abs()));
                    let span = phase[rows[core - 1]].abs();
                    if !span.is_normal() {
                        continue;
                    }
                    // A common phase rotation leaves spectral power unchanged.
                    // Set resolution from the occupied range while retaining
                    // the original maximum frequency.
                    let mut lo = span;
                    let mut hi = -span;
                    for &i in &rows[..core] {
                        lo = lo.min(phase[i]);
                        hi = hi.max(phase[i]);
                    }
                    let bins = (3. * core as f64 * (hi / span - lo / span)).ceil().max(1.) as usize;
                    let step = (6 * core) as f64 / bins as f64 / span;
                    let points = rows[..core].iter().map(|&i| (phase[i], residual[i]));
                    let fit = |len, rate| {
                        profile(len, m + 2, rate, (0., f64::INFINITY), 0.48, &mut Mat::zeros(len, m + 4), |a, t, b, r| {
                            let i = rows[a];
                            let (s, c) = (phase[i] * t).sin_cos();
                            r[..d].copy_from_slice(x.row(i));
                            r[d..].copy_from_slice(&[1., s, c]);
                            (residual[i], phase[i] * (b[m] * c - b[m + 1] * s))
                        })
                    };
                    for seed in peaks(points, step, bins, 0.42) {
                        let Some((rate, _)) = fit(core, seed) else { continue };
                        let Some((rate, mut b)) = fit(rows.len(), rate) else { continue };
                        axpy(1., &trend, &mut b[..m]);
                        if let Some(law) = panel.finish(|num| {
                            let angle = num(rate) * pair.expr() * Expr::sym(l);
                            let (s, c) = (b[m], b[m + 1]);
                            let wave = if s.abs() < 1e-12 * c.abs() {
                                num(c) * angle.cos()
                            } else if c.abs() < 1e-12 * s.abs() {
                                num(s) * angle.sin()
                            } else {
                                num(s) * angle.sin() + num(c) * angle.cos()
                            };
                            Expr::sym(envelope) * with_trend(wave, x, &b[..m], s.hypot(c), num)
                        }) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.rows() != y.len() || y.len() < 64 || !(2..=9).contains(&x.cols()) {
        return None;
    }
    let scale = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let panel = Panel { x, y, scale, axes: Vec::new() };
    folded(&panel).or_else(|| harmonic(&panel)).or_else(|| root_wave(&panel)).or_else(|| radical(&panel))
}

#[cfg(test)]
mod tests {
    use super::super::{Columns, fvu};
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(sample: impl Fn(&mut [f64; 6]) -> f64) {
        let mut rng = Generator::new(71823);
        let mut draw = |n, radius: f64| {
            let mut x = Mat::from_vec(n, 6, rng.uniform_vec(-radius, radius, n * 6));
            let y = x.as_mut_slice().as_chunks_mut::<6>().0.iter_mut().map(&sample).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(384, 7.);
        let law = propose(&x, &y).expect("missing relation");
        let (fresh, truth) = draw(113, 11.);
        let predicted = Columns::new(&fresh).eval(&law);
        assert!(fvu(&predicted, &truth).unwrap() < 1e-22, "{law}");
        y[311] += 0.31;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn modulated_cubic_with_offset() {
        transfer(|x| x[3] * (1.27 - 0.18 * x[2] + 2.41 * (3.8167 * x[5] * x[0] * x[1] - 0.73).sin()));
    }

    #[test]
    fn unfolded_subset_identifies_sparse_quotient() {
        transfer(|x| (x[4] / (1.71 * x[0] * x[2] - 0.43 * x[0] * x[5] + 0.62 * x[1])).tan());
    }

    #[test]
    fn independent_quadratics_and_moving_poles() {
        transfer(|x| {
            x[3] = x[3].abs();
            -0.85 * x[1] + 0.32 * x[0] * x[2] + (x[0] * x[5] - 0.7 * x[1] * x[2]) * (1.37 * x[3].sqrt() + 0.26).tan()
        });
    }

    #[test]
    fn opposite_radical_branches_with_affine_siblings() {
        transfer(|x| {
            x[4] = x[4].abs().copysign(x[2] - 1.37);
            2.71 - 0.8 * x[0] + (1.39 * x[5] - 0.82) / (x[3] * x[1] - 0.59 * ((x[2] - 1.37) / x[4]).sqrt())
        });
    }
}
