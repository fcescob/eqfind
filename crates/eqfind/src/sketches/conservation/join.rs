//! Work on short packets of high-confidence predecessors. Eliminate
//! linear nuisances and compare images of operator compositions in
//! a projective chart. Verify hits independently of the packet.
use super::*;
struct Plane {
    axes: [usize; 2],
    inverse: [[f64; 2]; 2],
    span: [[f64; 2]; 3],
}
impl Plane {
    fn new(cols: &[[f64; TEST]], n: usize, m: usize) -> Option<Self> {
        let a = &cols[n];
        let b = &cols[m];
        let d = a[4] - a[0];
        let e = b[4] - b[0];
        let g = a[5] - a[0];
        let h = b[5] - b[0];
        let det = d * h - e * g;
        let inverse = if n == 0 {
            [[0.; 2]; 2]
        } else if m == 0 && d != 0. {
            [[1. / d, 0.], [0., 0.]]
        } else if m != 0 && det.abs() > 1e-12 * ((d * h).abs() + (e * g).abs()) {
            [[h / det, -e / det], [-g / det, d / det]]
        } else {
            return None;
        };
        let span = from_fn(|i| from_fn(|j| (a[i + 1] - a[0]) * inverse[0][j] + (b[i + 1] - b[0]) * inverse[1][j]));
        Some(Self { axes: [n, m], inverse, span })
    }
    fn recover(&self, a: f64, b: f64) -> [f64; 2] {
        self.inverse.map(|v| v[0] * a + v[1] * b)
    }
    fn transform(&self, v: &[f64; TEST]) -> [f64; 3] {
        from_fn(|k| v[k + 1] - v[0] - self.span[k][0] * (v[4] - v[0]) - self.span[k][1] * (v[5] - v[0]))
    }
}

// Batch the arithmetic separately from the irregular table accesses.
// The signed line coordinate is bounded by 5e6, leaving both extremes
// for ignored points and single-atom tests in the same visit order.
fn project(keys: &mut [i32], points: &[[f64; 3]], [a, b, c]: [f64; 3]) {
    for (key, &[p, q, r]) in keys.iter_mut().zip(points) {
        let x = q * a - p * b;
        let y = r * a - p * c;
        let mag = x.abs() + y.abs();
        let size = (a.abs() + b.abs() + c.abs()) * (p.abs() + q.abs() + r.abs());
        *key = if !(size > 0.) {
            i32::MIN
        } else if mag < 1e-9 * size {
            i32::MAX
        } else {
            (x * y.signum() / mag * 5e6).round() as i32
        };
    }
}

// A high bit marks occupancy; the other bits filter keys. Keep the
// original twelve consecutive slots, including the first-empty cutoff:
// even a collision that never fits changes which later lines are seen.
#[inline]
fn post(slots: &mut [(u32, i32)], tags: &mut [u8], key: i32, id: u32, mut hit: impl FnMut(usize) -> Option<Expr>) -> Option<Expr> {
    const HIGH: u64 = u64::from_le_bytes([0x80; 8]);
    const LOW: u64 = u64::from_le_bytes([1; 8]);
    let cap = slots.len();
    let mut pos = ((key as u32).wrapping_mul(0x9e3779b9) >> (32 - cap.ilog2())) as usize;
    let tag = (key as u8) | 0x80;
    for width in [8, 4] {
        let group = u64::from_le_bytes(tags[pos..pos + 8].try_into().unwrap());
        let gap = (!group & HIGH).trailing_zeros() as usize / 8;
        // A zero byte in the XOR sets its high bit on subtraction.
        // A borrow can flag extra bytes; always check the full key.
        let diff = group ^ (u64::from(tag) * LOW);
        let mut same = diff.wrapping_sub(LOW) & !diff & HIGH;
        while same != 0 {
            let offset = same.trailing_zeros() as usize / 8;
            if offset >= gap.min(width) {
                break;
            }
            let (j, k) = slots[(pos + offset) & (cap - 1)];
            if key == k
                && let Some(e) = hit(j as usize)
            {
                return Some(e);
            }
            same &= same - 1;
        }
        if gap < width {
            let slot = (pos + gap) & (cap - 1);
            slots[slot] = (id, key);
            tags[slot] = tag;
            // Mirror the prefix for groups crossing the table boundary.
            if slot < 8 {
                tags[cap + slot] = tag;
            }
            break;
        }
        pos = (pos + 8) & (cap - 1);
    }
    None
}

const TEST: usize = 8;
pub(super) struct Join<'a> {
    x: &'a Mat,
    y: &'a [f64],
    p: &'a Exposure,
    fun: Fun,
    rows: [usize; TEST],
    b: Dictionary<TEST>,
    angles: [f64; TEST],
    cheap: usize,
}
impl<'a> Join<'a> {
    fn basis(s: &Mat) -> (Dictionary<TEST>, usize) {
        let mut b = Dictionary::new(s);
        let d = s.cols();
        let mut ring = vec![];
        let mut powers = (1..=d).collect::<Vec<_>>();
        for i in 1..=d {
            for op in [Root, Inv, Square, Cube, Log, Exp, Sin, Cos, Tan] {
                if let Some(h) = b.unary(i, op) {
                    ring.push(h);
                }
            }
            for j in 1..=d {
                if i >= j {
                    powers.extend(b.product(i, j))
                }
                if i != j {
                    powers.extend(b.append(Div, i, j))
                }
            }
        }
        let mut inner = powers.clone();
        inner.extend_from_slice(&ring);
        for i in 1..=d {
            for j in 1..=d {
                if i > j {
                    inner.extend(b.append(Sum, i, j));
                    inner.extend(b.append(Diff, i, j));
                }
            }
        }

        for &h in &powers {
            if h > d {
                b.unary(h, Square);
                b.unary(h, Cube);
            }
        }
        for &p in &inner {
            if !matches!(b.op(p), Sum | Diff) {
                continue;
            }
            for i in 1..=d {
                b.append(Div, i, p);
                for op in [Mul, Div] {
                    if let Some(h) = b.append(op, p, i) {
                        for g in [Square, Cube, Root] {
                            b.unary(h, g);
                        }
                    }
                }
            }
        }
        let end = inner.len();
        for &i in &ring {
            for j in 1..=d {
                for op in [Sum, Diff, Mul, Div] {
                    if d <= 5 || matches!(op, Sum | Diff) && matches!(b.op(i), Inv | Square | Root | Cube | Log) {
                        inner.extend(b.append(op, j, i))
                    }
                }
            }
        }
        let mut cheap = b.len();
        let mut mixed = Vec::new();
        for (k, &v) in inner.iter().enumerate() {
            if k == end {
                cheap = b.len()
            }
            for op in [Sin, Cos, Exp, Tan, Log, Inv, Root] {
                if k >= end && !matches!(op, Sin | Cos) {
                    continue;
                }
                if let Some(q) = b.unary(v, op) {
                    if k < end && matches!(op, Sin | Cos | Exp | Inv | Root) {
                        mixed.push(q)
                    } else if k >= end && matches!(op, Sin | Cos) {
                        for j in 1..=d {
                            b.product(q, j);
                        }
                    }
                }
            }
        }
        for h in mixed {
            for &j in &powers {
                b.product(h, j);
            }
        }
        for &h in &powers {
            if h <= d {
                continue;
            }
            for j in 1..=d {
                for op in [Sum, Diff] {
                    let Some(a) = b.append(op, h, j) else { continue };
                    for link in [Sin, Cos, Exp, Inv] {
                        if let Some(v) = b.unary(a, link) {
                            for outer in [Sin, Cos] {
                                b.unary(v, outer);
                            }
                        }
                    }
                }
            }
        }

        (b, cheap)
    }

    pub(super) fn local(x: &'a Mat, y: &'a [f64], p: &'a Exposure) -> Option<Expr> {
        let t = &p.signal;
        let d = x.cols();
        let mut distance = [0.; ROWS];
        let mut map = from_fn::<_, ROWS, _>(|i| i);
        let mut pivots = map;
        let middle = if p.stack.iter().any(|q| matches!(q, Reading::Link(Fun::Cos))) { 0.56 } else { 0. };
        pivots.select_nth_unstable_by(6, |&i, &j| (t[i].abs() - middle).abs().total_cmp(&(t[j].abs() - middle).abs()));
        // Try a patch on the most coherent axis as well. A narrow
        // phase transition can disappear in the distance from nuisance
        // inputs even when its one-dimensional variation is clear.
        let mut order = map;
        let mut best = f64::INFINITY;
        let mut axis = 0;
        for j in 0..d {
            order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
            let score = order.windows(2).map(|p| (t[p[0]] - t[p[1]]).abs()).sum::<f64>();
            if score < best {
                best = score;
                axis = j
            }
        }
        order.select_nth_unstable_by(ROWS / 4, |&a, &b| t[a].total_cmp(&t[b]));
        for (i0, focal) in [(pivots[0], false), (order[ROWS / 4], true), (pivots[1], false)] {
            distance.fill(0.);
            for j in 0..d {
                if focal && j != axis {
                    continue;
                }
                let width = std(&from_fn::<_, ROWS, _>(|i| x[(i, j)]));
                if !width.is_normal() {
                    continue;
                }
                for i in 0..ROWS {
                    distance[i] += ((x[(i, j)] - x[(i0, j)]) / width).powi(2)
                }
            }
            for i in 0..ROWS {
                let w = (t[i] - t[i0]).abs();
                distance[i] += if focal { (t[i].asin() - t[i0].asin()).powi(2) } else { 0.4 * w * w };
                if t[i].abs() > 1. {
                    distance[i] = f64::INFINITY
                }
            }
            map.select_nth_unstable_by(TEST, |&i, &j| distance[i].total_cmp(&distance[j]));
            let rows = from_fn(|j| map[j]);
            let angles = from_fn(|j| t[rows[j]].asin());
            let (b, cheap) = Self::basis(&x.select_rows(&rows));
            let mut packet = Self { x, y, p, fun: Fun::Sin, rows, b, angles, cheap };
            if let Some(e) = packet.solve().or_else(|| packet.reserve()) {
                return Some(e);
            }
        }
        None
    }
    pub(super) fn identify(x: &'a Mat, y: &'a [f64], p: &'a Exposure, cells: &'a Cells) -> Option<Expr> {
        let mut hits = vec![];

        for i in 0..ROWS {
            let data = cells.row(i);
            let mut total = 0.;
            let mut high = 0.;
            let mut tag = 0.;
            for &(t, w) in data {
                // Do not truncate distant turns here. A rare large predecessor
                // can be more plausible than the principal angle.
                let z = w / (1. + (t / cells.unit).powi(2));
                total += z;
                if z > high {
                    high = z;
                    tag = t
                }
            }
            if total > 0. {
                hits.push((i, tag, high / (total + 0.001 * cells.unit)))
            }
        }

        if hits.len() < TEST {
            return None;
        }
        hits.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        let rows = from_fn(|i| hits[i].0);
        let angles = from_fn(|i| hits[i].1);
        let (b, cheap) = Self::basis(&x.select_rows(&rows));
        let mut j = Self { x, y, p, fun: cells.fun, rows, b, angles, cheap };
        j.solve()
            .or_else(|| if x.cols() <= 4 { j.single() } else { None })
            .or_else(|| if cells.fun == Fun::Sin || x.cols() < 4 { j.reserve() } else { None })
            .or_else(|| super::powers::powered(x, y, p, cells, &hits))
    }

    fn test(&self, i: usize, j: usize, drift: &Plane, t: &[f64; TEST], f: f64, g: f64) -> Option<Expr> {
        let z = &self.b.v;
        if !f.is_finite() || !g.is_finite() {
            return None;
        }
        let [n, m] = drift.axes;
        let p = usize::from(n != 0) + usize::from(m != 0);
        let rhs = |k: usize| t[k] - t[0] - f * (z[i][k] - z[i][0]) - g * (z[j][k] - z[j][0]);
        let [r, s] = drift.recover(rhs(4), rhs(5));
        let h = t[0] - f * z[i][0] - g * z[j][0] - r * z[n][0] - s * z[m][0];
        if !h.is_finite() {
            return None;
        }
        for k in 4 + p..TEST {
            let a = f * z[i][k] + g * z[j][k] + h + r * z[n][k] + s * z[m][k];
            if !a.is_finite() || (self.p.difference(self.rows[k], self.fun.apply(a))).abs() > 1e-6 * (1. + a.abs()) {
                return None;
            }
        }
        let x = self.b.expr(i);
        let y = self.b.expr(j);

        let q = |a: f64, b: f64, c: f64, d: f64, e: f64, phase: usize| {
            let left = self.b.nodes[i];
            let right = self.b.nodes[j];
            let v = if b == 0. {
                coeff(a) * x.clone()
            } else if left.0 == Mul && right.0 == Mul && left.1 == right.1 {
                self.b.expr(left.1) * (coeff(a) * self.b.expr(left.2) + coeff(b) * self.b.expr(right.2))
            } else {
                coeff(a) * x.clone() + coeff(b) * y.clone()
            };
            let v = if c == 0. { v } else { v + coeff(c) };
            let v = if d == 0. { v } else { v + coeff(d) * self.b.expr(n) };
            let v = if e == 0. { v } else { v + coeff(e) * self.b.expr(m) };
            let shift = phase + usize::from(self.fun == Fun::Cos);
            self.p.check(
                self.x,
                self.y,
                match shift % 4 {
                    0 => v.sin(),
                    1 => v.cos(),
                    2 => -v.sin(),
                    _ => -v.cos(),
                },
            )
        };
        let nice = |t: f64| if t.abs() < 1e-9 { 0. } else { short(t, 2e-13) };
        let mut phase = 0;
        let mut bias = h;
        if h.abs() < 1024. {
            let quarter = std::f64::consts::FRAC_PI_2;
            let n = (h / quarter).round();
            let rem = h - n * quarter;
            if rem.abs() < 1e-8 {
                phase = (n as i64).rem_euclid(4) as usize;
                bias = 0.;
            } else if h.abs() > std::f64::consts::PI {
                bias = h - std::f64::consts::TAU * (h / std::f64::consts::TAU).round()
            }
        }
        if let Some(e) = q(nice(f), nice(g), nice(bias), nice(r), nice(s), phase) {
            return Some(e);
        }
        let batch = Columns::new(self.x);
        let u = predict(&x, &batch)?;
        let v = predict(&y, &batch)?;
        let extra = if n > self.x.cols() { Some(predict(&self.b.expr(n), &batch)?) } else { None };
        let input = |j: usize, i: usize| {
            if j == 0 {
                1.
            } else if j > self.x.cols() {
                extra.as_ref().unwrap()[i]
            } else {
                self.x[(i, j - 1)]
            }
        };
        let mut rows = vec![];
        let mut target = vec![];
        for k in 0..ROWS {
            let z = u[k] * f + v[k] * g + h + r * input(n, k) + s * input(m, k);
            let (slope, observed) = if self.fun == Fun::Cos { (-z.sin(), z.cos()) } else { (z.cos(), z.sin()) };
            let value = self.p.oriented(k, observed);
            if slope.abs() > 0.05 && (observed - value).abs() <= 1e-6 * (1. + z.abs()) {
                target.push(z + (value - observed) / slope);
                rows.push(k)
            }
        }
        if rows.len() < ROWS / 2 {
            return None;
        }
        let size = 2 + usize::from(j != 0);
        let m = Mat::from_fn(rows.len(), size + p, |k, vv| {
            if vv >= size {
                input(drift.axes[vv - size], rows[k])
            } else if vv == 0 {
                1.
            } else if vv == 1 {
                u[rows[k]]
            } else {
                v[rows[k]]
            }
        });
        let c = lstsq_gelsy(&m, &target, Some(1e-12)).ok()?.x;
        q(c[1], if j > 0 { c[2] } else { 0. }, c[0], c.get(size).copied().unwrap_or(0.), c.get(size + 1).copied().unwrap_or(0.), 0)
    }
    fn single(&self) -> Option<Expr> {
        let t = &self.angles;
        for a in 0..4 {
            for b in a + 1..TEST {
                let other = (a + 1..a + TEST).map(|v| v % TEST).find(|&j| j != b)?;
                for sign in [1., -1.].into_iter().take(1 + usize::from(self.fun == Fun::Cos)) {
                    let diff = t[a] - sign * t[b];
                    for i in 1..self.b.len() {
                        let w = &self.b.v[i];
                        let rate = diff / (w[a] - w[b]);
                        let bias = t[a] - rate * w[a];
                        let e = rate * w[other] + bias;
                        if !e.is_finite() || (self.p.difference(self.rows[other], self.fun.apply(e))).abs() > 1e-8 * (1. + e.abs()).min(1000.) {
                            continue;
                        }
                        if !(0..TEST).filter(|&j| j != a && j != b && j != other).take(2).all(|j| {
                            let v = rate * w[j] + bias;
                            (self.p.difference(self.rows[j], self.fun.apply(v))).abs() < 1e-8 * (1. + v.abs()).min(1000.)
                        }) {
                            continue;
                        }
                        let val = self.b.expr(i);
                        let z = coeff(short(rate, 2e-13)) * val + coeff(short(bias, 2e-13));
                        if let Some(e) = self.p.check(self.x, self.y, if self.fun == Fun::Cos { z.cos() } else { z.sin() }) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }

    fn reserve(&mut self) -> Option<Expr> {
        self.rows.rotate_left(3);
        self.angles.rotate_left(3);
        for v in &mut self.b.v {
            v.rotate_left(3)
        }
        self.solve()
    }
    // After removing the intercept and an optional linear nuisance,
    // two atoms projecting onto the same line modulo the measured phase
    // span that phase. Hash the line, then solve the unnormalized system.
    fn solve(&self) -> Option<Expr> {
        let z = &self.b.v;
        let mut map = vec![(0u32, 0i32); (z.len() * 3).next_power_of_two()];
        let mut flags = vec![0u8; map.len() + 8];
        let mut keys = [0; 128];
        let mut basis = vec![];
        let d = self.x.cols();
        for (n, m) in (0..=d)
            .map(|k| (k, 0))
            .chain((d + 1..self.cheap).filter(|&j| self.b.op(j) == Inv && self.b.nodes[j].1 <= d).map(|k| (k, 0)))
            .chain((2..=d).flat_map(|i| (1..i).map(move |j| (i, j))))
        {
            let sz = if n == 0 { z.len() } else { self.cheap };
            let Some(drift) = Plane::new(z, n, m) else { continue };
            let transform = |v: &[f64; TEST]| drift.transform(v);
            basis.clear();
            basis.extend(z[..sz].iter().map(|u| transform(u)));
            let cap = (sz * 3).next_power_of_two();
            let slots = &mut map[..cap];
            let tags = &mut flags[..cap + 8];
            for flip in 0..if m == 0 && (self.fun == Fun::Cos || self.p.reflection()) { if n == 0 { 8 } else { 16 } } else { 1 } {
                tags.fill(0);
                let mut t = self.angles;
                for j in 1..5 {
                    if flip & (1 << (j - 1)) != 0 {
                        t[j] = -t[j]
                    }
                }
                let [a, b, c] = transform(&t);
                for (block, points) in basis[1..].chunks(keys.len()).enumerate() {
                    let start = 1 + block * keys.len();
                    let chunk = &mut keys[..points.len()];
                    project(chunk, points, [a, b, c]);
                    for (offset, &key) in chunk.iter().enumerate() {
                        let i = start + offset;
                        let [p, q, r] = points[offset];
                        let result = match key {
                            i32::MIN => continue,
                            i32::MAX => self.test(i, 0, &drift, &t, a / p, 0.),
                            _ => post(slots, tags, key, i as u32, |j| {
                                let [h, g, k] = basis[j];
                                let det = p * g - q * h;
                                if det.abs() > 1e-12 * ((p * g).abs() + (q * h).abs()) {
                                    let alpha = (a * g - b * h) / det;
                                    let beta = (p * b - q * a) / det;
                                    if (alpha * r + beta * k - c).abs() < 1e-8 * (1. + c.abs()) {
                                        return self.test(i, j, &drift, &t, alpha, beta);
                                    }
                                }
                                None
                            }),
                        };
                        if result.is_some() {
                            return result;
                        }
                    }
                }
            }
        }
        None
    }
}
