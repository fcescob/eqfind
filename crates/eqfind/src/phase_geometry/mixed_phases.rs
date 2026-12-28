use super::{Atom, Expr, Mat, PI, all_finite, dot, finish, fit, median, solve};

struct Coordinate {
    atom: Atom,
    t: Vec<f64>,
    radius: f64,
}

fn dictionary(x: &Mat) -> Vec<Coordinate> {
    let mut result = Vec::new();
    let mut sizes = vec![0.; x.rows()];
    let mut add = |atom: Atom| {
        let t: Vec<_> = (0..x.rows()).map(|i| atom.value(x.row(i))).collect();
        if !all_finite(&t) {
            return;
        }
        for (s, v) in sizes.iter_mut().zip(&t) {
            *s = v.abs();
        }
        let radius = *sizes.select_nth_unstable_by(4 * x.rows() / 5, f64::total_cmp).1;
        if radius.is_normal() {
            result.push(Coordinate { atom, t, radius });
        }
    };
    for i in 0..x.cols() {
        add(Atom::Axis(i));
    }
    for i in 0..x.cols() {
        for j in 0..=i {
            add(Atom::Product(i, j));
        }
    }
    for i in 0..x.cols() {
        add(Atom::Inverse(i));
        for j in 0..x.cols() {
            if i != j {
                add(Atom::Ratio(j, i));
            }
        }
        for j in 0..=i {
            add(Atom::OverPair(None, i, j));
        }
    }
    result
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    height: f64,
    z: Vec<f64>,
    coords: Vec<Coordinate>,
}

impl Data<'_> {
    fn finish(&self, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        let scale = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        finish(self.x, self.y, scale, law)
    }
}

fn fold(t: f64) -> f64 {
    let u = t + 0.5;
    (u - 2. * (0.5 * u).round()).abs() - 0.5
}

fn wave(amplitude: f64, phase: Expr, shift: f64, number: fn(f64) -> Expr) -> Expr {
    let turns = (shift / PI).round();
    let amplitude = if turns % 2. == 0. { amplitude } else { -amplitude };
    let shift = shift - turns * PI;
    let phase = if shift.abs() < 1e-12 { phase } else { phase + number(shift) };
    number(amplitude) * phase.sin()
}

fn lift(t: f64, k: i32) -> f64 {
    k as f64 + if k % 2 == 0 { t } else { -t }
}

const SECTION: usize = 20;
const CHECKS: usize = 7;

type Point = [f64; 2];

fn difference(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn det(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn size(a: Point) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

struct Section<'a> {
    carrier: &'a Coordinate,
    rows: [usize; SECTION],
    angle: [f64; SECTION],
}

impl<'a> Section<'a> {
    fn new(carrier: &'a Coordinate, z: &[f64]) -> Option<Self> {
        let mut order: Vec<_> = (0..z.len()).filter(|&i| z[i].abs() < 0.95).collect();
        if order.len() < SECTION {
            return None;
        }
        order.select_nth_unstable_by(SECTION - 1, |&i, &j| carrier.t[i].abs().total_cmp(&carrier.t[j].abs()));
        let rows = std::array::from_fn(|i| order[i]);
        let angle = rows.map(|i| z[i].asin() / PI);
        Some(Self { carrier, rows, angle })
    }

    fn search(&self, data: &Data<'_>, left: &Coordinate, right: &Coordinate, turns: i32, points: [Point; SECTION]) -> Option<Expr> {
        // Keep the winning key with its index: in particular, don't divide again
        // for the previous winner on each comparison of the angular scores.
        let mut origin = 0;
        let mut smallest = size(points[0]);
        for (i, &p) in points.iter().enumerate().skip(1) {
            let s = size(p);
            if s.total_cmp(&smallest).is_lt() {
                origin = i;
                smallest = s;
            }
        }
        let d = points.map(|p| difference(p, points[origin]));
        let mut first = origin;
        let mut near = 0.;
        for (i, &p) in d.iter().enumerate() {
            let s = size(p);
            if s > 0. && (near == 0. || s < near) {
                first = i;
                near = s;
            }
        }
        if first == origin {
            return None;
        }
        let mut last = first;
        let mut best = det(d[first], d[first]).abs() / near;
        for (i, &p) in d.iter().enumerate() {
            let s = size(p);
            let score = det(d[first], p).abs() / s;
            if s > 0. && score.total_cmp(&best).is_ge() {
                last = i;
                best = score;
            }
        }
        let area = det(d[first], d[last]);
        if !area.is_normal() {
            return None;
        }
        let mut probes = [(0., 0., 0., 0usize); SECTION];
        for (i, probe) in probes.iter_mut().enumerate() {
            let u = det(d[i], d[last]) / area;
            let v = det(d[first], d[i]) / area;
            let gain = if [origin, first, last].contains(&i) { f64::INFINITY } else { 1. + u.abs() + v.abs() + (1. - u - v).abs() };
            *probe = (gain, u, v, i);
        }
        // A minimum-gain probe must be checked unless the tie extends beyond
        // the selected prefix. Defer partitioning until a winding survives it.
        let &(gain, u, v, row) = probes.iter().min_by(|a, b| a.0.total_cmp(&b.0))?;
        let slack = 32. / (data.z.len() as f64).powi(2);
        let base = self.angle[origin];
        let tolerance = (slack * gain).min(0.04);
        let survives = (-turns..=turns).any(|k| {
            let center = base + u * (lift(self.angle[first], k) - base);
            (-turns..=turns).any(|l| (fold(center + v * (lift(self.angle[last], l) - base)) - self.angle[row]).abs() <= tolerance)
        });
        if !survives && probes.iter().filter(|p| p.0.total_cmp(&gain).is_eq()).count() <= CHECKS {
            return None;
        }
        probes.select_nth_unstable_by(CHECKS, |a, b| a.0.total_cmp(&b.0));
        probes[..CHECKS].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for k in -turns..=turns {
            let a = lift(self.angle[first], k) - base;
            for l in -turns..=turns {
                let b = lift(self.angle[last], l) - base;
                if !probes[..CHECKS].iter().all(|&(gain, u, v, i)| (fold(base + u * a + v * b) - self.angle[i]).abs() <= (slack * gain).min(0.04)) {
                    continue;
                }
                let p = PI * (a * d[last][1] - b * d[first][1]) / area;
                let q = PI * (b * d[first][0] - a * d[last][0]) / area;
                let shift = PI * base - p * points[origin][0] - q * points[origin][1];
                let mut local = [0; CHECKS + 3];
                local[..3].copy_from_slice(&[origin, first, last]);
                for (idx, probe) in local[3..].iter_mut().zip(&probes) {
                    *idx = probe.3;
                }
                let eval = |i: usize, [amp, p, q, shift]: [f64; 4]| {
                    let g = self.carrier.t[i];
                    let (u, v) = (left.t[i], right.t[i]);
                    let (s, c) = (g * (p * u + q * v) + shift).sin_cos();
                    (data.z[i] - amp * s, [s, amp * c * g * u, amp * c * g * v, amp * c])
                };
                let Some(seed) = fit(local.len(), 5, [1., p, q, shift], |i, p| eval(self.rows[local[i]], p)) else { continue };
                let Some([amp, p, q, shift]) = fit(data.z.len(), 4, seed, eval) else { continue };
                if let Some(law) = data.finish(|number| {
                    let inner = number(p) * left.atom.expr() + number(q) * right.atom.expr();
                    wave(amp * data.height, self.carrier.atom.expr() * inner, shift, number)
                }) {
                    return Some(law);
                }
            }
        }
        None
    }
}

fn sparse_phase(data: &Data<'_>) -> Option<Expr> {
    let m = data.coords.len();
    let turns = (1600. / (m as f64).powf(1.5)).clamp(2., 12.) as i32;
    let mut columns: Vec<_> = data.coords.iter().map(|coord| (coord, [0.; SECTION])).collect();
    for g in &data.coords {
        let Some(section) = Section::new(g, &data.z) else { continue };
        for (coord, column) in &mut columns {
            *column = section.rows.map(|i| g.t[i] * coord.t[i]);
        }
        for (i, (left, a)) in columns.iter().enumerate() {
            for (right, b) in &columns[..i] {
                let points = std::array::from_fn(|j| [a[j], b[j]]);
                if let Some(law) = section.search(data, left, right, turns, points) {
                    return Some(law);
                }
            }
        }
    }
    None
}

const BINS: usize = 320;

fn coherent(u: &Coordinate, z: &[f64]) -> bool {
    let mut cells = [[0.; 3]; BINS];
    let (mut signal, mut energy) = (0., 0.);
    for (&t, &y) in u.t.iter().zip(z) {
        let x = t / u.radius;
        if (-1.0..1.0).contains(&x) {
            let i = ((x + 1.) * (BINS / 2) as f64) as usize;
            let [n, sum, squares] = &mut cells[i.min(BINS - 1)];
            signal += 2. * y * *sum;
            energy += *squares + *n * y * y;
            *n += 1.;
            *sum += y;
            *squares += y * y;
        }
    }
    signal > 0.13 * energy
}

fn line(u: &Coordinate, z: &[f64]) -> [f64; 3] {
    let step = PI / (4. * u.radius);
    let trace = super::spectrum::trace(BINS, u.t.iter().zip(z).map(|(t, &y)| (step * t, y)));
    let (mut power, mut rate, mut phase) = (0., 0., 0.);
    for k in 1..=BINS {
        let (c, s) = trace.bin(k);
        let p = s * s + c * c;
        if p > power {
            (power, rate, phase) = (p, k as f64 * step, c.atan2(s));
        }
    }
    [2. * power.sqrt() / z.len() as f64, rate, phase]
}

// Advance independent cosine recurrences together, accumulating each bin in
// edge order so neither the peak nor its threshold changes with batching.
fn accumulate<const N: usize>(bins: &mut [f64; BINS], energy: &mut f64, step: f64, edges: &[(f64, f64, f64); N]) {
    let unit = edges.map(|(_, du, _)| (step * du).cos());
    let mut prev = edges.map(|(_, _, weight)| weight);
    let mut cur: [f64; N] = std::array::from_fn(|i| prev[i] * unit[i]);
    for weight in prev {
        *energy += weight * weight;
    }
    for bin in bins {
        for value in cur {
            *bin += value;
        }
        let next = std::array::from_fn(|i| 2. * unit[i] * cur[i] - prev[i]);
        prev = cur;
        cur = next;
    }
}

fn conditional(u: &Coordinate, v: &Coordinate, r: &[f64], rows: &[usize]) -> Option<f64> {
    let mut order: Vec<_> = rows.iter().copied().filter(|&i| u.t[i].abs() < 2. * u.radius).collect();
    order.sort_unstable_by(|&i, &j| v.t[i].total_cmp(&v.t[j]));
    let mut edges: Vec<_> = order
        .windows(2)
        .map(|w| {
            let (i, j) = (w[0], w[1]);
            (v.t[j] - v.t[i], u.t[j] - u.t[i], r[i] * r[j])
        })
        .collect();
    let n = 3 * edges.len() / 4;
    if n < 32 {
        return None;
    }
    edges.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0));
    let step = 0.8 / u.radius;
    let mut bins = [0.; BINS];
    let mut energy = 0.;
    let (groups, tail) = edges[..n].as_chunks::<8>();
    for group in groups {
        accumulate(&mut bins, &mut energy, step, group);
    }
    for edge in tail {
        accumulate(&mut bins, &mut energy, step, std::array::from_ref(edge));
    }
    let (i, &peak) = bins.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    (peak > 0.24 * (energy * n as f64).sqrt()).then_some((i + 1) as f64 * step)
}

struct Residual<'a> {
    data: &'a Data<'a>,
    u: &'a Coordinate,
    first: [f64; 3],
    r: Vec<f64>,
    rows: Vec<usize>,
}

impl<'a> Residual<'a> {
    fn new(data: &'a Data<'a>, u: &'a Coordinate, seed: [f64; 3]) -> Option<Self> {
        let first = fit(data.z.len(), 6, seed, |i, [a, k, h]| {
            let t = u.t[i];
            let w = 1. / (t.abs() / u.radius).max(1.);
            let (s, c) = (t * k + h).sin_cos();
            (w * (data.z[i] - a * s), [w * s, w * a * c * t, w * a * c])
        })?;
        let [a, k, h] = first;
        let r: Vec<_> = data.z.iter().zip(&u.t).map(|(z, t)| z - a * (t * k + h).sin()).collect();
        let mut rows: Vec<_> = (0..r.len()).filter(|&i| u.t[i].abs() < 2. * u.radius).collect();
        let mut energy = 0.;
        let mut fourth = 0.;
        let mut total = 0.;
        for &i in &rows {
            energy += r[i] * r[i];
            fourth += r[i].powi(4);
            total += data.z[i].powi(2);
        }
        if energy < 1e-6 * total || energy > 0.94 * total || fourth * rows.len() as f64 > 2.4 * energy * energy {
            return None;
        }
        rows.sort_unstable_by(|&i, &j| u.t[i].total_cmp(&u.t[j]));
        let roughness: f64 = rows.windows(2).map(|p| (r[p[1]] - r[p[0]]).powi(2)).sum();
        if roughness < 0.5 * energy {
            return None;
        }
        Some(Self { data, u, first, r, rows })
    }

    fn pair(&self, v: &Coordinate, w: &Coordinate) -> Option<Expr> {
        let p = conditional(v, w, &self.r, &self.rows)?;
        let q = conditional(w, v, &self.r, &self.rows)?;
        for q in [q, -q] {
            let (mut re, mut im, mut energy) = (0., 0., 0.);
            for &i in &self.rows {
                let (s, c) = (p * v.t[i] + q * w.t[i]).sin_cos();
                re += self.r[i] * s;
                im += self.r[i] * c;
                energy += self.r[i] * self.r[i];
            }
            let n = self.rows.len() as f64;
            if re * re + im * im < 0.12 * energy * n {
                continue;
            }
            let [a, k, h] = self.first;
            let seed = [a, k, h, 2. * re.hypot(im) / n, p, q, im.atan2(re)];
            let fit = fit(self.r.len(), 10, seed, |i, [a, k, h, b, p, q, j]| {
                let (t, x, y) = (self.u.t[i], v.t[i], w.t[i]);
                let weight = 1. / (t.abs() / self.u.radius).max(x.abs() / v.radius).max(y.abs() / w.radius).max(1.);
                let (s, c) = (k * t + h).sin_cos();
                let (r, d) = (p * x + q * y + j).sin_cos();
                let grad = [s, a * c * t, a * c, r, b * d * x, b * d * y, b * d];
                (weight * (self.data.z[i] - a * s - b * r), grad.map(|g| g * weight))
            });
            let Some([a, k, h, b, p, q, j]) = fit else { continue };
            if let Some(law) = self.data.finish(|number| {
                let one = number(k) * self.u.atom.expr();
                let two = number(p) * v.atom.expr() + number(q) * w.atom.expr();
                wave(a * self.data.height, one, h, number) + wave(b * self.data.height, two, j, number)
            }) {
                return Some(law);
            }
        }
        None
    }
}

fn mixed(data: &Data<'_>, rms: f64) -> Option<Expr> {
    let (n, d) = data.x.shape();
    let mut design = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { data.x[(i, j)] });
    let trend = solve(&mut design, &data.z)?;
    let residual: Vec<_> = data.x.row_iter().zip(&data.z).map(|(r, &y)| y - trend[d] - dot(r, &trend[..d])).collect();
    let min_line = 0.55 * rms;
    if 4. * dot(&residual, &residual) <= min_line * min_line * n as f64 {
        return None;
    }
    let mut lines: Vec<_> = data
        .coords
        .iter()
        .filter(|u| coherent(u, &residual))
        .filter_map(|u| {
            let seed = line(u, &residual);
            (seed[0] > min_line).then_some((u, seed))
        })
        .collect();
    lines.sort_unstable_by(|a, b| b.1[0].total_cmp(&a.1[0]));
    for (u, seed) in lines {
        let Some(residual) = Residual::new(data, u, seed) else { continue };
        for (i, v) in data.coords.iter().enumerate() {
            for w in &data.coords[..i] {
                if let Some(law) = residual.pair(v, w) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=8).contains(&x.cols()) || y.len() < 96 || y.len() != x.rows() {
        return None;
    }
    let hi = y.iter().copied().fold(0., f64::max);
    let lo = -y.iter().copied().fold(0., f64::min);
    let height = hi.max(lo);
    if !height.is_normal() || hi.min(lo) < 0.88 * height {
        return None;
    }
    let z: Vec<_> = y.iter().map(|t| t / height).collect();
    let rms = (z.iter().map(|t| t * t).sum::<f64>() / z.len() as f64).sqrt();
    if !(0.38..0.82).contains(&rms) {
        return None;
    }
    let endpoint = (256. / (y.len() as f64).powi(2)).min(0.02);
    let sampled_folds = hi.min(lo) > (1. - endpoint) * height && z.iter().filter(|t| t.abs() > 0.95).count() * 10 > z.len();
    let data = Data { x, y, height, z, coords: dictionary(x) };
    if sampled_folds && let Some(law) = sparse_phase(&data) {
        return Some(law);
    }
    mixed(&data, rms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Columns;
    use eqfind_core::check::fvu;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(law: &str) {
        let draw = |seed, width: f64| Mat::from_vec(380, 4, Generator::new(seed).uniform_vec(-width, width, 380 * 4));
        let truth = parse(law).unwrap();
        let x = draw(731, 6.7);
        let mut y = Columns::new(&x).eval(&truth);
        let fitted = propose(&x, &y).unwrap_or_else(|| panic!("lost {law}"));
        let test = Columns::new(&draw(733, 9.3));
        let error = fvu(&test.eval(&fitted), &test.eval(&truth)).unwrap();
        assert!(error < 1e-17, "{fitted}, FVU {error}");
        y[57] += 0.23;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn mixed_clocks_with_nuisance_axes() {
        transfer("2.71*sin(5.43*x3/x1-0.37)-1.83*sin(6.51*x1+3.16*x0+0.29)");
        transfer("1.6*sin(3.21*x0*x2+0.16)+1.2*sin(2.32*x3-7.12*x2-0.28)");
    }

    #[test]
    fn sparse_laurent_windings() {
        transfer("1.72*sin(x3*x0*(-7.12*x0*x1+4.31*x3)+0.31)");
        transfer("-2.23*sin(x2*x1*(8.61*x0/x3-1.42*x2))");
    }
}
