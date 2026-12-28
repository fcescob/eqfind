use super::*;
use crate::phase_geometry::fit;
use std::f64::consts::PI;

struct Feature {
    kernel: Kernel,
    weight: Atom,
    values: Vec<f64>,
    small: [[u128; 4]; 8],
    axes: u16,
    cost: usize,
    wide: bool,
}

impl Feature {
    fn expr(&self, c: f64) -> Expr {
        if self.kernel.arg == Atom::Unit {
            return Expr::float(c);
        }
        weighted(c, self.weight, self.kernel.expr())
    }
}

fn dictionary(x: &Mat, cols: &Columns, order: &[usize], weighted_terms: bool) -> Vec<Feature> {
    let mut features = Vec::new();
    let mut weights = vec![(Atom::Unit, 0)];
    let mut kernels = Kernel::bank(cols);
    kernels.push(Kernel { arg: Atom::Unit, op: None });
    for i in 0..x.cols() {
        if !weighted_terms {
            kernels.push(Kernel { arg: Atom::Product(i, i, 1), op: None });
            continue;
        }
        weights.push((Atom::Axis(i), 1));
        if !cols.col(i).contains(&0.) {
            weights.push((Atom::Inverse(i), 1));
            for j in 0..x.cols() {
                if i != j {
                    weights.push((Atom::Ratio(j, i), 2));
                }
            }
        }
    }
    for kernel in kernels {
        let t = kernel.expr();
        let core_axes = t.inputs_used().into_iter().fold(0u16, |m, i| m | (1 << i));
        let raw = cols.eval(&t);
        if raw.iter().any(|a| !a.is_finite()) {
            continue;
        }
        for &(weight, cost) in &weights {
            if kernel.arg == Atom::Unit && cost != 0 {
                break;
            }
            if let Kernel { arg: Atom::Axis(i), op: None } = kernel {
                match weight {
                    Atom::Axis(j) if j < i => continue,
                    Atom::Inverse(j) if j == i => continue,
                    Atom::Ratio(j, k) if j < i || k == i => continue,
                    _ => (),
                }
            }
            let values: Vec<_> = order.iter().map(|&i| raw[i] * weight.at(x.row(i))).collect();
            let mut small = [[0u128; 4]; 8];
            for (i, v) in values.iter().take(512).enumerate() {
                let level = ((v.abs().to_bits() >> 52) as usize).saturating_sub(1019);
                if let Some(mask) = small.get_mut(level) {
                    mask[i / 128] |= 1 << (i % 128);
                }
            }
            for j in 1..small.len() {
                for k in 0..4 {
                    small[j][k] |= small[j - 1][k];
                }
            }
            if small[7].iter().map(|m| m.count_ones()).sum::<u32>() < 4 {
                continue;
            }
            let axes = match weight {
                Atom::Axis(i) | Atom::Inverse(i) => 1 << i,
                Atom::Ratio(i, j) => (1 << i) | (1 << j),
                _ => 0,
            } | core_axes;
            let wide = values.iter().any(|a| a.abs() > 1e5);
            features.push(Feature { kernel, weight, cost, axes, values, small, wide });
        }
    }
    features.sort_by_key(|h| h.cost);
    features
}

fn cross([a, b, c]: [f64; 3], [x, y, z]: [f64; 3]) -> [f64; 3] {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}
fn dot([a, b, c]: [f64; 3], [x, y, z]: [f64; 3]) -> f64 {
    a * x + b * y + c * z
}
fn wrap(t: f64) -> f64 {
    t - t.round()
}

struct Support<'a> {
    u: &'a Feature,
    v: &'a Feature,
    w: Option<&'a Feature>,
    angles: &'a [f64],
    range: Option<[f64; 2]>,
}

impl Support<'_> {
    fn row(&self, i: usize) -> [f64; 3] {
        [self.u.values[i], self.v.values[i], self.w.map_or(0., |w| w.values[i])]
    }

    fn refine(&self, c: [f64; 3], shift: f64) -> Option<([f64; 3], f64, f64)> {
        let limit = if self.range.is_some() { 64. } else { 1e4 };
        let rows: Vec<_> = (0..self.angles.len()).filter(|&i| dot(c, self.row(i)).abs() < limit).collect();
        if rows.len() < 10 {
            return None;
        }
        if self.range.is_some() {
            // Endpoints are order statistics, not exact amplitude estimates.
            // Refine in observation space to avoid bias at turning points.
            let objective = |i: usize, [a, b, k, h, g]: [f64; 5]| {
                let j = rows[i];
                let q = self.row(j);
                let (s, t) = (dot(q, [a, b, k]) + shift * PI).sin_cos();
                let d = 2. * g * s * t;
                let z = (self.angles[j] * PI).sin().powi(2);
                (z - h - g * s * s, [d * q[0], d * q[1], d * q[2], 1., s * s])
            };
            let [a, b, k, h, g] = if self.w.is_some() {
                fit(rows.len(), 8, [c[0], c[1], c[2], 0., 1.], objective)?
            } else {
                let [a, b, h, g] = fit(rows.len(), 8, [c[0], c[1], 0., 1.], |i, [a, b, h, g]| {
                    let (t, [x, y, _, u, v]) = objective(i, [a, b, 0., h, g]);
                    (t, [x, y, u, v])
                })?;
                [a, b, 0., h, g]
            };
            return Some(([a, b, k].map(coefficient), h, g));
        }
        let objective = |i: usize, p: [f64; 3]| {
            let j = rows[i];
            let q = self.row(j);
            let t = dot(q, p) / PI;
            let r = wrap(t);
            let a = (self.angles[j] - shift).abs();
            let weight = a.min(0.5 - a).min(0.05);
            ((a.copysign(r) - r) * PI * weight, q.map(|v| v * weight))
        };
        let result = if self.w.is_some() {
            fit(rows.len(), 4, c, objective)?
        } else {
            let [a, b] = fit(rows.len(), 4, [c[0], c[1]], |i, [a, b]| {
                let (t, [x, y, _]) = objective(i, [a, b, 0.]);
                (t, [x, y])
            })?;
            [a, b, 0.]
        };
        Some((result.map(coefficient), 0., 1.))
    }

    fn replay(&self, c: [f64; 3], shift: f64, cols: &Columns, wave: &Wave) -> Option<Expr> {
        let ([a, b, k], h, g) = self.refine(c, shift)?;
        let f = if shift == 0. { Fun::Sin } else { Fun::Cos };
        let mut best = wave.z.len() / 100 + 1;
        let mut winner = None;
        for p in nearby(a) {
            for q in nearby(b) {
                let u = self.u.expr(p);
                let v = self.v.expr(q);
                let mut consider = |phase: Expr| {
                    let mut bad = 0;
                    for (t, &z) in cols.eval(&phase).into_iter().zip(&wave.z) {
                        if !t.is_finite() {
                            return;
                        }
                        if (h + g * f.apply(t).powi(2) - z).abs() > 2e-11 {
                            bad += 1;
                            if bad >= best {
                                return;
                            }
                        }
                    }
                    best = bad;
                    winner = Some(if let Some([lo, span]) = self.range {
                        let signal = scale(coefficient(span * g), function(f, phase).powi(2));
                        let base = coefficient(lo + span * h);
                        if base == 0. { signal } else { add(Expr::float(base), signal) }
                    } else {
                        wave.render(phase, f, 1.)
                    });
                };
                if let Some(w) = self.w {
                    let r = w.expr(k);
                    consider(add(add(u.clone(), r.clone()), v.clone()));
                    consider(add(add(u.clone(), v.clone()), r.clone()));
                    consider(add(add(v, r), u));
                } else {
                    consider(add(u, v));
                }
                if best == 0 {
                    return winner;
                }
            }
        }
        winner
    }

    // Four observations of a three-dimensional phase are linearly dependent.
    // Select short rows by intersecting magnitude masks, then test the fourth
    // congruence before recovering any coefficients. A zero phase coordinate
    // reduces the same construction to a two-feature fit.
    fn solve(&self, cols: &Columns, wave: &Wave) -> Option<Expr> {
        let mut selected = [0u128; 4];
        let mut index = [0; 4];
        let mut count = 0;
        let n = 3 + usize::from(self.w.is_some());
        // Approximate amplitudes require well separated pivots: near zero
        // the odd primitives all have nearly the same linearization.
        let start = if self.range.is_some() { 5 } else { 0 };
        let wide = self.range.is_none() && (self.u.wide || self.v.wide);
        for l in start..8 {
            for (block, used) in selected.iter_mut().enumerate() {
                let mut mask = self.u.small[l][block] & self.v.small[l][block] & !*used;
                // A linear drift often grows across the whole panel even
                // when the other coordinates have simultaneous contacts.
                if let Some(w) = self.w {
                    let level = if wide { (l + 2).min(7) } else { l };
                    mask &= w.small[level][block];
                }
                while mask != 0 && count < n {
                    let i = mask.trailing_zeros() as usize;
                    index[count] = 128 * block + i;
                    *used |= 1 << i;
                    count += 1;
                    mask &= mask - 1;
                }
            }
            if count == n {
                break;
            }
        }
        if count < n {
            return None;
        }
        let mut basis = [self.row(index[0]), self.row(index[1]), if n == 4 { self.row(index[2]) } else { [0., 0., 1.] }];
        let mut test = self.row(index[n - 1]);
        let cofactors = |[u, v, w]: [[f64; 3]; 3]| [cross(v, w), cross(w, u), cross(u, v)];
        let mut dual = cofactors(basis);
        if self.range.is_some() {
            // Maximum-volume interpolation bounds every extrapolation
            // coefficient by one, limiting amplification of endpoint error.
            let mut size = dot(basis[0], dual[0]).abs();
            let mut pivot = n - 1;
            for (j, &d) in dual[..n - 1].iter().enumerate() {
                let area = dot(test, d).abs();
                if area > size {
                    size = area;
                    pivot = j;
                }
            }
            if pivot != n - 1 {
                index.swap(pivot, n - 1);
                std::mem::swap(&mut basis[pivot], &mut test);
                dual = cofactors(basis);
            }
        }
        let [u, v, w] = basis;
        let det = dot(u, dual[0]);
        if !det.is_normal() {
            return None;
        }
        let [p, q, r] = dual.map(|d| dot(test, d) / det);
        if p.abs() + q.abs() + r.abs() > 1e5 {
            return None;
        }
        let radius = |row: [f64; 3]| {
            if !wide {
                ((row[0].abs() + row[1].abs() + row[2].abs()) * 0.8).round().clamp(1., 4.) as i32
            } else {
                ((row[0].abs() + row[1].abs() + 0.25 * row[2].abs()) * 1.8).round().clamp(2., 11.) as i32
            }
        };
        let m = radius(u);
        let h = radius(v);
        let b = if n == 4 { radius(w) } else { 0 };
        for shift in [0., 0.5] {
            let [a0, a1, a2, a3] = index.map(|i| (self.angles[i] - shift).abs());
            let target = if n == 4 { a3 } else { a2 };
            let mut tail = [0.; 46];
            let mut size = 0;
            for z in -b..=b {
                for t in [a2, -a2] {
                    tail[size] = z as f64 + t;
                    size += 1;
                }
            }
            if n == 3 {
                tail[0] = 0.;
                size = 1;
            }
            // Index the possible last windings on the circle. Neighboring
            // bins cover roundoff on either side of an angular boundary.
            let bin = |t: f64| ((t * 512.).round() as i64 as usize) & 511;
            let mut candidates = [0u64; 512];
            for (i, &z) in tail[..size].iter().enumerate() {
                for t in [target, -target] {
                    let k = bin(t - r * z);
                    for j in [(k + 511) & 511, k, (k + 1) & 511] {
                        candidates[j] |= 1 << i;
                    }
                }
            }
            // Opposite signs on every lift describe the same squared wave.
            for x in -m..=m {
                let x = x as f64 + a0;
                for y in -h..=h {
                    for y in [y as f64 + a1, y as f64 - a1] {
                        let head = p * x + q * y;
                        let mut hits = candidates[bin(head)];
                        while hits != 0 {
                            let z = tail[hits.trailing_zeros() as usize];
                            hits &= hits - 1;
                            let seed_error = if self.range.is_some() { 0.0015 } else { 1e-8 };
                            if (wrap(head + r * z).abs() - target).abs() > seed_error {
                                continue;
                            }
                            let c = std::array::from_fn(|j| PI * (x * dual[0][j] + y * dual[1][j] + z * dual[2][j]) / det);
                            if c.iter().any(|v| !v.is_finite() || v.abs() > 1e4) {
                                continue;
                            }
                            let mut good = 0;
                            for i in 0..self.angles.len() {
                                let t = dot(c, self.row(i)) / PI;
                                let margin = if self.range.is_some() {
                                    if t.abs() > 20. {
                                        continue;
                                    }
                                    0.0015 * (1. + t.abs())
                                } else {
                                    if t.abs() > 1e4 {
                                        continue;
                                    }
                                    2e-7
                                };
                                if (wrap(t).abs() - (self.angles[i] - shift).abs()).abs() > margin {
                                    break;
                                }
                                good += 1;
                                if good == 10 {
                                    return self.replay(c, shift, cols, wave);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

// On a single sheet both choices of link, reflection and winding change
// the observed angle only by a sign and a constant. Project these and the
// optional drift away. A feasible pair of phase features must now be
// collinear, so a circular index replaces the quadratic winding search.
fn single_sheet(wave: &Wave, cols: &Columns, angles: &[f64], features: &[Feature], linear: &[&Feature]) -> Option<Expr> {
    const N: usize = 10;
    // Disconnected samples can occupy different sheets without a single
    // observation near a fold. Derive the support on a local patch but
    // recover windings and validate on the original, unpermuted rows.
    // A patch centered on a fold mixes opposite signs even at
    // arbitrarily small radius. Start in the interior of a branch.
    let margin = |i: usize| angles[i].min(0.5 - angles[i]);
    let anchor = (0..angles.len()).max_by(|&i, &j| margin(i).total_cmp(&margin(j)))?;
    let mut distance = vec![0.; angles.len()];
    for axis in linear {
        let span = eqfind_core::linalg::ptp(&axis.values);
        if span > 0. {
            for (d, &t) in distance.iter_mut().zip(&axis.values) {
                *d += ((t - axis.values[anchor]) / span).powi(2);
            }
        }
    }
    let mut near: Vec<_> = (0..angles.len()).collect();
    near.select_nth_unstable_by(N - 1, |&i, &j| distance[i].total_cmp(&distance[j]));
    let mut rays = Rays::new(features.len());
    for w in std::iter::once(None).chain(linear.iter().copied().map(Some)) {
        let basis = Mat::from_fn(N, 2 + usize::from(w.is_some_and(|f| f.kernel.arg != Atom::Unit)), |i, j| match j {
            0 => 1.,
            1 => angles[near[i]],
            _ => w.unwrap().values[near[i]],
        });
        let Some(dual) = complement(&basis) else { continue };
        rays.clear();
        for (i, u) in features.iter().enumerate() {
            if w.is_some_and(|w| std::ptr::eq(w, u)) {
                continue;
            }
            let (v, size) = project(&dual, near.iter().map(|&j| u.values[j]));
            let norm = v.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
            let v = if norm <= 1e-8 * size { [0.; 4] } else { v.map(|t| t / norm) };
            if let Some(law) = rays.join(i, v, |j, _| {
                let v = &features[j];
                if u.cost + v.cost > 3 {
                    return None;
                }
                Support { u, v, w, angles, range: None }.solve(cols, wave)
            }) {
                return Some(law);
            }
        }
    }
    None
}

fn search(w: &Wave, x: &Mat, cols: &Columns, range: Option<[f64; 2]>) -> Option<Expr> {
    let edge = if range.is_some() { 0.03 } else { 1e-5 };
    let order: Vec<_> = w.z.iter().enumerate().filter(|(_, z)| (edge..1. - edge).contains(*z)).map(|(i, _)| i).collect();
    if order.len() < 10 {
        return None;
    }
    let angles: Vec<_> = order.iter().map(|&i| w.z[i].sqrt().asin() / PI).collect();
    let features = dictionary(x, cols, &order, range.is_none());
    let linear: Vec<_> = features.iter().filter(|h| h.cost == 0 && matches!(h.kernel, Kernel { arg: Atom::Axis(_) | Atom::Unit, op: None })).collect();
    // A uniformly wound squared phase visits each outer percentile
    // about 6% of the time. A few contacts with just one fold do not
    // justify a winding search over every triple. Fit a local sheet;
    // all rows, including those across the fold, still constrain replay.
    if range.is_none() {
        let low = w.z.iter().filter(|&&z| z < 0.01).count();
        let high = w.z.iter().filter(|&&z| z > 0.99).count();
        if low.min(high) * 64 < w.z.len() {
            return single_sheet(w, cols, &angles, &features, &linear);
        }
    }
    // Try primitive supports first. In a wide phase, common factors
    // offer unusually informative intersections at modest winding counts.
    let depth = if range.is_some() { 0 } else { 4 };
    for level in 0..=depth {
        for (i, u) in features.iter().enumerate() {
            for v in &features[..i] {
                if u.cost + v.cost > 3 {
                    break;
                }
                let cost = u.cost + v.cost;
                let shared = (u.axes & v.axes).count_ones();
                let priority = if cost == 0 {
                    0
                } else if (u.wide || v.wide) && shared >= 2 {
                    1
                } else {
                    1 + cost
                };
                if priority != level {
                    continue;
                }
                for extra in std::iter::once(None).chain(linear.iter().copied().filter(|w| !std::ptr::eq(*w, u) && !std::ptr::eq(*w, v)).map(Some)) {
                    let support = Support { u, v, w: extra, angles: &angles, range };
                    if let Some(law) = support.solve(cols, w) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(w: &Wave, x: &Mat, cols: &Columns) -> Option<Expr> {
    if !w.squared {
        return None;
    }
    search(w, x, cols, None)
}

pub(super) fn affine(x: &Mat, y: &[f64], cols: &Columns) -> Option<Expr> {
    let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
    let span = y.iter().copied().fold(f64::NEG_INFINITY, f64::max) - lo;
    if !span.is_normal() {
        return None;
    }
    // Both endpoints of an affine squared wave are stationary. A smooth
    // density without these two concentrations is a poor angular candidate.
    let low = y.iter().filter(|&&v| v - lo < 0.02 * span).count();
    let high = y.iter().filter(|&&v| lo + span - v < 0.02 * span).count();
    if low.min(high) * 25 < y.len() || low.max(high) * 4 > y.len() {
        return None;
    }
    let z = y.iter().map(|&v| (v - lo) / span).collect();
    let wave = Wave { z, base: Expr::zero(), gain: Expr::one(), squared: true };
    search(&wave, x, cols, Some([lo, span])).filter(|e| agrees(e, x, y))
}
