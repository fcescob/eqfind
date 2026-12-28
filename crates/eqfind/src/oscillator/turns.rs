use super::*;
mod predictive;

type Triple = [f64; 3];
type Params = [f64; 4];

fn inner(a: Triple, b: Triple) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(u: Triple, v: Triple) -> Triple {
    std::array::from_fn(|j| u[(j + 1) % 3] * v[(j + 2) % 3] - u[(j + 2) % 3] * v[(j + 1) % 3])
}

struct Search<'a> {
    panel: &'a Panel<'a>,
    axis: usize,
    degree: i32,
    u: Vec<f64>,
    v: &'a [f64],
    amp: f64,
    cosine: bool,
    order: Vec<usize>,
    bound: [f64; 3],
}

struct Pivot {
    ids: [usize; 3],
    normal: Triple,
    left: Triple,
    right: Triple,
    radii: [i32; 3],
    score: f64,
}

impl Pivot {
    fn lattice(&self, bounds: Triple) -> Vec<Triple> {
        let mut points = Vec::new();
        let deviations = |a: Triple| a.iter().map(|t| t.abs()).sum::<f64>() * FRAC_PI_2;
        let max_a = bounds[0] + deviations(self.left);
        let max_b = bounds[1] + deviations(self.right);
        let max_t = deviations(self.normal);
        let [a, b, c] = self.radii;
        for i in -a..=a {
            for j in -b..=b {
                for k in -c..=c {
                    let v = [i, j, k].map(|t| f64::from(t) * PI);
                    let t = -inner(v, self.normal);
                    if t.abs() > max_t {
                        continue;
                    }
                    let x = inner(v, self.left);
                    let y = inner(v, self.right);
                    if x.abs() <= max_a && y.abs() <= max_b {
                        points.push([t, x, y]);
                    }
                }
            }
        }
        points.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
        points
    }

    fn cells(&self, t: Triple, cap: f64, split: bool) -> ([f64; 8], usize) {
        let mut p = [0.; 3];
        for i in 0..3 {
            let z = t[i] * self.normal[i];
            let a = t[(i + 1) % 3].powi(2);
            let b = t[(i + 2) % 3].powi(2);
            p[0] += z;
            p[1] += z * (a + b);
            p[2] += z * a * b;
        }
        let lo = cap / 512.;
        let mut cuts = [0.; 8];
        cuts[..2].copy_from_slice(&[lo, cap]);
        let mut count = 2;
        let disc = p[1] * p[1] - 4. * p[0] * p[2];
        if disc >= 0. {
            let q = -0.5 * (p[1] + disc.sqrt().copysign(p[1]));
            for s in [q / p[0], p[2] / q] {
                if s > lo * lo && s < cap * cap {
                    cuts[count] = s.sqrt();
                    count += 1;
                }
            }
        }
        if split {
            for j in (1..9).step_by(2) {
                cuts[count] = cap / (1 << j) as f64;
                count += 1;
            }
        }
        cuts[..count].sort_unstable_by(f64::total_cmp);
        (cuts, count)
    }

    // At a root n·q=z, so n[k] d·q=(n[k] d−d[k] n)·q+d[k] z.
    // Bound the first term using the componentwise monotonicity of atan
    // inside the cell. Eliminating each coordinate in turn intersects
    // three strips, much tighter than a box for ill-conditioned pivots.
    fn cut(&self, axis: Triple, limit: f64) -> [(f64, Triple, f64); 3] {
        std::array::from_fn(|k| {
            let m = axis[k];
            let n = self.normal[k];
            let r = std::array::from_fn(|j| n * axis[j] - m * self.normal[j]);
            let uncertainty = 1e-12 * (m.abs() + n.abs() * limit + r.iter().map(|t| t.abs()).sum::<f64>());
            (m, r, limit * n.abs() + uncertainty)
        })
    }
}

// For a broadly wrapped inner phase its tangent has Cauchy density.
// Invert each sine observation to t = (m*pi + (-1)^m*asin(y))/v.
// For |t| = (a,b,c), integrate the product of the three densities
// s/(s²+t²) over the unknown scale with measure ds/s. The result is
// proportional to 1/((a+b)(b+c)(a+c)). Visit the likeliest triples first.
fn windings(angles: Triple, v: Triple, noisy: bool, cosine: bool) -> impl Iterator<Item = Triple> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let lift = move |j: usize, m: i32| (f64::from(m) * PI + if m % 2 == 0 { angles[j] } else { -angles[j] }) / v[j];
    let mut turns = [[0.; 33]; 3];
    let mut heap = BinaryHeap::new();
    if !noisy {
        heap.push(Reverse((0_u64, [0_usize; 3])));
        for (j, row) in turns.iter_mut().enumerate() {
            if cosine {
                // Fix one sign: simultaneously negating both frequencies
                // yields the same cosine. The other two signs are independent.
                for (i, t) in row.iter_mut().enumerate() {
                    let k = if j == 0 { i } else { i / 2 };
                    let delta = FRAC_PI_2 - angles[j];
                    let phase = k.div_ceil(2) as f64 * 2. * PI + if k % 2 == 0 { delta } else { -delta };
                    *t = if j == 0 || i % 2 == 0 { phase } else { -phase } / v[j];
                }
            } else {
                row[0] = lift(j, 0);
                for (k, pair) in row[1..].chunks_exact_mut(2).enumerate() {
                    let m = k as i32 + 1;
                    pair[0] = lift(j, -m);
                    pair[1] = lift(j, m);
                    if pair[0].abs() > pair[1].abs() {
                        pair.swap(0, 1);
                    }
                }
            }
        }
    }
    let ranked = std::iter::from_fn(move || {
        let Reverse((_, index)) = heap.pop()?;
        // Only increment an index if all preceding ones are zero:
        // every triple has exactly one predecessor.
        for j in 0..3 {
            let mut next = index;
            next[j] += 1;
            if next[j] < turns[j].len() {
                let [a, b, c] = std::array::from_fn(|k| turns[k][next[k]].abs());
                let cost = (a + b) * (a + c) * (b + c);
                heap.push(Reverse((cost.to_bits(), next)));
            }
            if index[j] != 0 {
                break;
            }
        }
        Some(std::array::from_fn(|j| turns[j][index[j]]))
    });
    // At noise resolution keep the original short-turn stencil.
    const SHORT: [i32; 9] = [0, -1, 1, -2, 2, -3, 3, -4, 4];
    let short = SHORT.into_iter().take(if noisy { SHORT.len() } else { 0 }).flat_map(move |a| {
        SHORT
            .into_iter()
            .flat_map(move |b| SHORT.into_iter().filter_map(move |c| (a.abs() + b.abs() + c.abs() <= 6).then(|| [lift(0, a), lift(1, b), lift(2, c)])))
    });
    short.chain(ranked)
}

impl Search<'_> {
    fn anchors(&mut self) -> Vec<Pivot> {
        let [su, sv] = if self.panel.noisy { [10_f64.powi(self.degree) / max_abs(&self.u), 3. / max_abs(self.v)] } else { [self.bound[0], self.bound[1]] };
        let radius: Vec<_> = self.u.iter().zip(self.v).map(|(x, y)| su * x.abs() + sv * y.abs()).collect();
        self.order.sort_unstable_by(|&i, &j| radius[i].total_cmp(&radius[j]));
        let mut options = Vec::new();
        for i in 0..16 {
            for j in 0..i {
                for k in 0..j {
                    let ids = [self.order[k], self.order[j], self.order[i]];
                    let u = ids.map(|j| self.u[j]);
                    let v = ids.map(|j| self.v[j]);
                    let radii: [i32; 3] = std::array::from_fn(|j| ((self.bound[0] * u[j].abs() + self.bound[1] * v[j].abs()) / PI + 0.5).floor() as i32);
                    let cells = radii.iter().map(|&r| (2 * r + 1) as u64).product::<u64>();
                    if v.contains(&0.) || cells > 65536 {
                        continue;
                    }
                    let mut normal = cross(u, v);
                    let size = inner(normal, normal);
                    if !(size > 1e-8 * inner(u, u) * inner(v, v)) {
                        continue;
                    }
                    let left = cross(v, normal).map(|t| t / size);
                    let right = cross(normal, u).map(|t| t / size);
                    for v in &mut normal {
                        *v /= size.sqrt();
                    }
                    let volume = normal.iter().product::<f64>().abs();
                    let slope = ids.iter().map(|&i| 0.08 + (1. - (self.panel.y[i] / self.panel.peak).powi(2)).sqrt()).product::<f64>();
                    let score = if self.panel.noisy {
                        let price = ids.iter().map(|&r| 0.18 + radius[r]).product::<f64>();
                        size.sqrt() * volume.powf(0.3) * slope.powf(0.45) / (price.powf(1.6) * (cells as f64 + 512.).powf(0.42))
                    } else {
                        // The number of roots in a turn cell scales with the
                        // area of the image of the frequency box, not with
                        // the volume of its axis-aligned bounding box. Folded
                        // Cauchy tails make large outer multipliers costly too.
                        let area = su * sv * size.sqrt();
                        let turns = v.iter().map(|t| 1. + 0.2 * self.bound[2] * t.abs()).product::<f64>();
                        (slope * volume).sqrt() / ((area + PI * PI) * turns)
                    };
                    if score > 0. {
                        options.push(Pivot { ids, normal, left, right, radii, score });
                    }
                }
            }
        }
        let count = if self.panel.noisy { 7 } else { 4 };
        for i in 0..options.len().min(count) {
            let j = (i..options.len()).max_by(|&a, &b| options[a].score.total_cmp(&options[b].score)).unwrap();
            options.swap(i, j);
            let chosen = options[i].ids;
            for other in &mut options[i + 1..] {
                for id in chosen {
                    if other.ids.contains(&id) {
                        other.score *= 0.37;
                    }
                }
            }
        }
        options.truncate(count);
        options
    }

    fn enumerate(&self, p: &Pivot) -> Vec<(f64, Params)> {
        let lattice = p.lattice(self.bound);
        let angles = p.ids.map(|i| (self.panel.y[i] / self.amp).clamp(-1., 1.).asin());
        let noisy = self.panel.noisy;
        let keep = if noisy { 48 } else { 1 };
        let check: Vec<_> = self.order.iter().copied().filter(|j| !p.ids.contains(j)).take(24).collect();
        let mut limit = if noisy { 15. } else { 0.35 };
        let mut result: Vec<(f64, Params)> = Vec::with_capacity(keep);
        let mut budget = if noisy { usize::MAX } else { 8192 * self.degree as usize };
        // A half turn maps to this fraction of the allowed parameter box.
        // When the map expands, clip first and spend the same root budget
        // on more outer windings instead of infeasible inner turns.
        let width = |r: Triple, b: f64| FRAC_PI_2 * r.iter().map(|t| t.abs()).sum::<f64>() / b;
        let expansion = width(p.left, self.bound[0]).max(width(p.right, self.bound[1]));
        let split = !noisy && expansion > 0.25;
        let cap = if noisy { usize::MAX } else { ((expansion * 1024.) as usize).clamp(512, 8192) };
        let cuts = [p.cut(p.left, self.bound[0]), p.cut(p.right, self.bound[1])];
        for t in windings(angles, p.ids.map(|i| self.v[i]), noisy, self.cosine).take(cap) {
            let phase = |c: f64| t.map(|v| (v / c).atan());
            let (cells, count) = p.cells(t, self.bound[2], split);
            let mut last = phase(cells[0]);
            for interval in cells[..count].windows(2) {
                let left = last;
                last = phase(interval[1]);
                let (x, y) = (inner(p.normal, left), inner(p.normal, last));
                if x == y {
                    continue;
                }
                let start = lattice.partition_point(|q| q[0] < x.min(y));
                let end = lattice.partition_point(|q| q[0] <= x.max(y));
                if start == end {
                    continue;
                }
                let constraints = split.then(|| {
                    let mid = std::array::from_fn(|i| left[i].midpoint(last[i]));
                    let half = std::array::from_fn(|i| 0.5 * (left[i] - last[i]).abs());
                    cuts.map(|cut| cut.map(|(m, r, lim)| [m, inner(r, mid), lim + inner(r.map(f64::abs), half)]))
                });
                for &[z, alpha, beta] in &lattice[start..end] {
                    if let Some([a, b]) = &constraints {
                        let outside = |slabs: &[Triple; 3], origin: f64| slabs.iter().zip(p.normal).any(|(&[m, o, r], n)| (n * origin + o + m * z).abs() > r);
                        if outside(a, alpha) || outside(b, beta) {
                            continue;
                        }
                    }
                    if budget == 0 {
                        return result;
                    }
                    budget -= 1;
                    let (mut lo, mut hi) = (interval[0], interval[1]);
                    let mut c = lo + (hi - lo) * ((z - x) / (y - x));
                    let mut q = phase(c);
                    for _ in 0..36 {
                        let residual = inner(p.normal, q) - z;
                        if residual.abs() < 1e-13 {
                            break;
                        }
                        if (residual < 0.) == (x < y) {
                            lo = c;
                        } else {
                            hi = c;
                        }
                        let next = if noisy {
                            let derivative = inner(p.normal, t.map(|v| v / (c * c + v * v)));
                            c + residual / derivative
                        } else {
                            let inv = t.map(|v| 1. / (c * c + v * v));
                            let d = std::array::from_fn(|j| t[j] * inv[j] * p.normal[j]);
                            let derivative = d[0] + d[1] + d[2];
                            c + residual * derivative / (derivative * derivative - residual * c * inner(d, inv))
                        };
                        c = if lo < next && next < hi { next } else { lo.midpoint(hi) };
                        q = phase(c);
                    }
                    let a = alpha + inner(p.left, q);
                    let b = beta + inner(p.right, q);
                    if a.abs() > self.bound[0] || b.abs() > self.bound[1] {
                        continue;
                    }
                    let mut loss = 0.;
                    let mut skip = if noisy { 0 } else { check.len() - 15 };
                    let mut used = 0;
                    for &i in &check {
                        let v = self.v[i];
                        let t = (a * self.u[i] + b * v).tan();
                        // Screen away from tangent poles, where the small
                        // uncertainty in the observed peak has least leverage.
                        if skip > 0 && t.abs() > 3. {
                            skip -= 1;
                            continue;
                        }
                        used += 1;
                        let phase = c * v * t;
                        let r = if self.cosine { phase.cos() } else { phase.sin() } - self.panel.y[i] / self.amp;
                        loss += if noisy { r * r / (0.0196 + r * r) } else { r.abs().min(0.08) };
                        if loss >= limit || !noisy && used == 15 {
                            break;
                        }
                    }
                    if loss < limit {
                        if result.len() == keep {
                            result.pop();
                        }
                        let pos = result.partition_point(|(s, _)| *s <= loss);
                        result.insert(pos, (loss, [a, b, c, self.amp]));
                        if result.len() == keep {
                            limit = result[keep - 1].0;
                        }
                        if !noisy && loss < 0.05 {
                            return result;
                        }
                    }
                }
            }
        }
        result
    }

    fn update(&self, p: &mut Params, rows: &[usize]) -> Option<()> {
        let width = rows.len();
        let mut jac = Mat::zeros(width, 4);
        let mut r = vec![0.; width];
        for _ in 0..16 {
            for (i, &j) in rows.iter().enumerate() {
                let (u, v) = (self.u[j], self.v[j]);
                let t = (p[0] * u + p[1] * v).tan();
                let (s, c) = (p[2] * v * t).sin_cos();
                let (s, c) = if self.cosine { (c, -s) } else { (s, c) };
                let error = self.panel.y[j] - p[3] * s;
                let weight =
                    if self.panel.noisy { 1. / (1. + (error / (self.amp * 0.17)).powi(2)) } else { 1. / (1. + (error / (self.amp * 0.01)).powi(2)).sqrt() };
                let gain = weight * p[3] * c * v;
                let d = gain * p[2] * (1. + t * t);
                jac.row_mut(i).copy_from_slice(&[d * u, d * v, gain * t, weight * s]);
                r[i] = weight * error;
            }
            let step = regress(&mut jac, &r)?;
            for (c, v) in p.iter_mut().zip(&step) {
                *c += v;
            }
            if max_abs(&step) < 1e-13 {
                break;
            }
        }
        Some(())
    }

    fn refine(&self, mut p: Params) -> Option<Expr> {
        if self.panel.noisy {
            return self.predict_noisy(p);
        }
        let mut rows: Vec<_> = (0..self.u.len()).collect();
        let exposure: Vec<_> = self.u.iter().zip(self.v).map(|(&u, &v)| v.abs() * (1. + u.abs()) / (p[0] * u + p[1] * v).cos().powi(2)).collect();
        rows.sort_unstable_by(|&a, &b| exposure[a].total_cmp(&exposure[b]));
        let mut width = 24;
        let mut best = None;
        let mut score = f64::INFINITY;
        loop {
            self.update(&mut p, &rows[..width])?;
            if width >= rows.len() / 4 {
                let u = Expr::sym(self.axis).pow(&Expr::float(self.degree as f64));
                let v = Expr::sym(1 - self.axis);
                for f in [constant as fn(f64) -> Expr, Expr::float] {
                    let arg = f(p[0]) * &u + f(p[1]) * &v;
                    let phase = f(p[2]) * &v * arg.tan();
                    let law = f(p[3]) * if self.cosine { phase.cos() } else { phase.sin() };
                    let loss = self.panel.error(&law);
                    if loss < score {
                        score = loss;
                        best = Some(law);
                    }
                }
            }
            if width == rows.len() {
                break;
            }
            width = (2 * width).min(rows.len());
        }
        best.filter(|_| score < 1e-16)
    }
}

impl Panel<'_> {
    // At small multipliers the cosine has a signed contact with its
    // envelope. Compare the wrapped Cauchy density there to uniform phase.
    fn contact(&self, v: &[f64], span: f64) -> Option<f64> {
        if self.noisy {
            return None;
        }
        let mut best = 2.;
        let mut sign = None;
        for scale in [4., 8., 16., 32., 64., 128., 256.] {
            let mut score = [0.; 2];
            for (&x, &y) in v.iter().zip(self.y) {
                if x == 0. || x.abs() * scale > 12. * span {
                    continue;
                }
                let r = (-scale * x.abs() / span).exp();
                for (s, t) in score.iter_mut().zip([y, -y]) {
                    *s += ((1. - r * r) / ((1. - r).powi(2) + 2. * r * (1. - t / self.peak))).ln();
                }
            }
            for (s, polarity) in score.into_iter().zip([1., -1.]) {
                if s > best {
                    best = s;
                    sign = Some(polarity);
                }
            }
        }
        sign
    }

    pub(super) fn nested(&self) -> Option<Expr> {
        let amp = if (self.peak - 1.).abs() < 0.001 { 1. } else { self.peak };
        self.nested_with(amp)
    }

    pub(super) fn nested_with(&self, amp: f64) -> Option<Expr> {
        let mut axes = [0, 1];
        let rate = |j| {
            let v = self.cols.col(j);
            let r = max_abs(v);
            v.iter().zip(self.y).map(|(t, y)| (-30. * t.abs() / r).exp() * (0.5 - (y / self.peak).powi(2))).sum::<f64>()
        };
        if rate(0) > rate(1) {
            axes.swap(0, 1);
        }
        for axis in axes {
            let x = self.cols.col(axis);
            let v = self.cols.col(1 - axis);
            let span = max_abs(v);
            if span < 1e-5 || max_abs(x) < 1e-5 || ptp(v) < span || ptp(x) < max_abs(x) {
                continue;
            }
            let contact = self.contact(v, span);
            for degree in [1, 2, 3] {
                let u: Vec<_> = x.iter().map(|t| t.powf(f64::from(degree))).collect();
                let bound = [56_f64.powi(degree) / max_abs(&u), 160. / span, 320. / span];
                let mut search = Search { panel: self, axis, degree, u, v, amp, order: (0..x.len()).collect(), bound, cosine: false };
                let pivots = search.anchors();
                if self.noisy {
                    let cost = |j: usize| v[j].abs() * (search.u[j].abs() + 0.5 * v[j].abs());
                    search.order.sort_unstable_by(|&a, &b| cost(a).total_cmp(&cost(b)));
                } else {
                    let su = 10_f64.powi(degree) / max_abs(&search.u);
                    let cost = |j: usize| v[j].abs().sqrt() * (search.u[j].abs() * su + 3. * v[j].abs() / span);
                    search.order.sort_unstable_by(|&a, &b| cost(a).total_cmp(&cost(b)));
                }
                for (cosine, polarity) in contact.map(|s| (true, s)).into_iter().chain([(false, 1.)]) {
                    search.cosine = cosine;
                    search.amp = amp * polarity;
                    for pivot in &pivots {
                        for (_, p) in search.enumerate(pivot) {
                            if let Some(law) = search.refine(p) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}
