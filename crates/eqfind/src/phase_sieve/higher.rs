//! Higher-rank phase inversion by a meet-in-the-middle congruence join.
//! On K+1 pivots the unknowns are the signs and turns of K angles (the
//! phase origin fixes the global sign). Every other phase is affine in
//! those K lifts. Two such rows give a small, periodic spatial index: no
//! need to visit the Cartesian product of both sets of turns.
use super::{AMP, Atom, BIAS, Expr, FRAC_PI_2, Mat, Normal, TAU, arc_params, fvu, number, values};
use std::array::from_fn;

const K: usize = 5;
const PILOT: usize = 26;
const BINS: usize = 128;
type V = [f64; K];

fn dot(a: V, b: V) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Copy, Default)]
struct Point {
    id: usize,
    v: V,
    cost: f64,
    theta: f64,
}

#[derive(Clone, Copy, Default)]
struct Step {
    col: usize,
    theta: f64,
    turns: usize,
}

// Generate the nearest signed lifts of each pivot independently. The
// split and the radius depend on the actual volume at the sample sites.
fn lifts(steps: &[Step], origin: f64, mut q: V, f: &mut impl FnMut(V) -> bool) -> bool {
    let s = steps[0];
    for sign in [s.theta, -s.theta] {
        let z = sign - origin;
        let start = z - (z + 0.5 * (s.turns - 1) as f64).round();
        for i in 0..s.turns {
            q[s.col] = start + i as f64;
            let done = if steps.len() == 1 { f(q) } else { lifts(&steps[1..], origin, q, f) };
            if done {
                return true;
            }
        }
    }
    false
}

fn bin(t: f64) -> usize {
    ((t - t.floor()) * BINS as f64) as usize & (BINS - 1)
}

struct Join {
    head: [u16; BINS * BINS],
    entries: Vec<(V, u16)>,
}

impl Join {
    fn split(steps: &mut [Step], budget: usize) -> Option<usize> {
        // A probe may branch on the signs of both checks. Balance work
        // rather than the number of columns; uneven pivots are common.
        let mut best = u64::MAX;
        let mut split = 0;
        let mut sizes = [0; 2];
        for mask in 1_usize..(1 << steps.len()) - 1 {
            let mut size = [1_u64; 2];
            for s in steps.iter() {
                size[(mask >> s.col) & 1] *= 2 * s.turns as u64;
            }
            let work = size[0].max(2 * size[1]);
            if work < best {
                split = mask;
                best = work;
                sizes = size;
            }
        }
        let mut left = 0;
        for i in 0..steps.len() {
            if split & (1 << i) == 0 {
                steps.swap(left, i);
                left += 1;
            }
        }
        let (build, probe) = steps.split_at_mut(left);
        let [a, b] = sizes;
        for (s, mut n, cap) in [(build, a, budget as u64), (probe, b, (budget / 2) as u64)] {
            while n > cap {
                let m = s.iter_mut().max_by_key(|t| t.turns)?;
                n /= m.turns as u64;
                m.turns = (m.turns * 3 / 4).max((cap / n) as usize).max(1);
                n *= m.turns as u64;
            }
        }
        Some(left)
    }

    fn search(&mut self, steps: &mut [Step], origin: f64, checks: &[(V, f64)], budget: usize) -> Option<V> {
        let left = Self::split(steps, budget)?;
        let (build, probe) = steps.split_at(left);
        let [(u, t), (v, h), ..] = *checks else { return None };
        self.head.fill(0);
        self.entries.clear();
        self.entries.reserve(build.iter().map(|s| 2 * s.turns).product());
        lifts(build, origin, [0.; K], &mut |q| {
            let key = bin(dot(u, q)) * BINS + bin(dot(v, q));
            self.entries.push((q, self.head[key]));
            self.head[key] = self.entries.len() as u16;
            false
        });
        let mut answer = None;
        let mut remaining = budget * 4;
        // Include both cells if an inverse-angle uncertainty interval
        // straddles their boundary, including the wrap at one turn.
        let bins = |z: f64| {
            let a = bin(z - 0.002);
            let b = bin(z + 0.002);
            [a, b].into_iter().take(1 + usize::from(a != b))
        };
        lifts(probe, origin, [0.; K], &mut |q| {
            let x = origin + dot(u, q);
            let y = origin + dot(v, q);
            for i in bins(t - x).chain(bins(-t - x)) {
                for j in bins(h - y).chain(bins(-h - y)) {
                    let mut p = self.head[i * BINS + j];
                    while p != 0 {
                        if remaining == 0 {
                            return true;
                        }
                        remaining -= 1;
                        let (r, next) = self.entries[p as usize - 1];
                        p = next;
                        let z = from_fn(|k| q[k] + r[k]);
                        let mut loss = 0.;
                        for &(w, theta) in checks[2..].iter().chain(&checks[..2]) {
                            let v = origin + dot(w, z);
                            loss += ((v - v.round()).abs() - theta).powi(2);
                            if loss > 0.0007 {
                                break;
                            }
                        }
                        if loss <= 0.0007 {
                            answer = Some(z);
                            return true;
                        }
                    }
                }
            }
            false
        });
        answer
    }
}

struct Sieve<'a> {
    x: &'a Mat,
    y: &'a [f64],
    amp: f64,
    bias: f64,
    rows: Vec<Point>,
    join: Join,
}

impl Sieve<'_> {
    fn project(&mut self, basis: [Atom; K], k: usize) -> Option<Expr> {
        // On a two-axis pilot of radius r the quadratic coordinates
        // contract twice as fast as the linear ones. Balance them at the
        // radius containing an expected simplex, r² ≈ (k+1)/n.
        let radius = ((k + 1) as f64 / self.rows.len() as f64).sqrt();
        let last = basis[k - 1];
        let scale = basis.map(|a| match a.degree {
            0 => 0.,
            1 if k == K && last.degree == 2 => last.extent() * last.span * radius / a.span,
            _ => a.extent(),
        });
        for r in &mut self.rows {
            let row = self.x.row(r.id);
            r.v = from_fn(|j| {
                let a = basis[j];
                let x = scale[j] * row[a.axes[0]];
                if a.degree == 2 { x * row[a.axes[1]] } else { x }
            });
            r.cost = dot(r.v, r.v);
        }
        self.rows.select_nth_unstable_by_key(PILOT, |r| r.cost.to_bits());
        let panel = &mut self.rows[..PILOT];
        let first = panel.iter().min_by_key(|r| r.cost.to_bits())?;
        let base = first.v;
        let origin = first.theta;
        for r in panel.iter_mut() {
            r.v = from_fn(|j| r.v[j] - base[j]);
            r.cost = dot(r.v, r.v);
        }
        // Weighted row QR. w[i] maps pivot lifts to the part of row i
        // already explained. dual maps them to orthonormal coordinates.
        let mut w = [[0.; K]; PILOT];
        let mut frame = [[0.; K]; K];
        let mut dual = [[0.; K]; K];
        let mut steps = [Step::default(); K];
        for i in 0..k {
            let mut best = 0.;
            let mut pick = i;
            for (j, row) in panel.iter().enumerate().skip(i) {
                let score = dot(row.v, row.v) / (0.25 + row.cost).powi(2);
                if score > best {
                    best = score;
                    pick = j;
                }
            }
            panel.swap(i, pick);
            w.swap(i, pick);
            let r = panel[i];
            let norm = dot(r.v, r.v).sqrt();
            if norm < 1e-8 {
                return None;
            }
            frame[i] = r.v.map(|x| x / norm);
            dual[i] = from_fn(|j| (f64::from(i == j) - w[i][j]) / norm);
            steps[i] = Step { col: i, theta: r.theta, turns: (2. * r.cost.sqrt()).ceil().clamp(1., 128.) as usize };
            for (j, row) in panel.iter_mut().enumerate().skip(i + 1) {
                let t = dot(row.v, frame[i]);
                row.v = from_fn(|l| row.v[l] - t * frame[i][l]);
                w[j] = from_fn(|l| w[j][l] + t * dual[i][l]);
            }
        }
        let mut checks: [(V, f64); PILOT] = from_fn(|j| (w[j], panel[j].theta));
        let checks = &mut checks[k..];
        checks.sort_unstable_by(|a, b| dot(a.0, a.0).total_cmp(&dot(b.0, b.0)));
        // The zero vector belongs to the origin and carries no evidence.
        let checks = &checks[1..13];
        let budget = 4096 / self.x.cols().saturating_sub(3).max(1);
        let q = self.join.search(&mut steps[..k], origin, checks, budget)?;
        let mut beta = [0.; K];
        for i in 0..k {
            let t = dot(q, dual[i]);
            beta = from_fn(|j| beta[j] + t * frame[i][j]);
        }
        let mut p = [0.; K + 3];
        for j in 0..k {
            p[j] = TAU * beta[j] * scale[j];
        }
        p[K] = TAU * (origin - dot(base, beta));
        p[K + 1] = self.amp;
        p[K + 2] = self.bias;
        self.polish(&basis[..k], p)
    }

    fn polish(&self, basis: &[Atom], mut p: [f64; K + 3]) -> Option<Expr> {
        for full in [false, true] {
            let n = if full { self.y.len() } else { PILOT };
            let mut loss = f64::INFINITY;
            for _ in 0..10 {
                let mut normal = Normal::new();
                loss = 0.;
                for i in 0..n {
                    let id = if full { i } else { self.rows[i].id };
                    let row = self.x.row(id);
                    let mut g = [0.; K + 3];
                    let mut arg = p[K];
                    for (j, &a) in basis.iter().enumerate() {
                        g[j] = a.value(row);
                        arg += p[j] * g[j];
                    }
                    let (s, c) = arg.sin_cos();
                    let res = self.y[id] - p[K + 2] - p[K + 1] * c;
                    g[K] = 1.;
                    for v in &mut g[..=K] {
                        *v *= -p[K + 1] * s;
                    }
                    g[K + 1] = c;
                    g[K + 2] = 1.;
                    normal.add(g, res, 1.);
                    loss += res * res;
                }
                loss /= n as f64 * self.amp * self.amp;
                if !loss.is_finite() || loss > 0.8 {
                    return None;
                }
                normal.update(&mut p)?;
                if loss < 1e-25 {
                    break;
                }
            }
            if loss > 1e-16 {
                return None;
            }
        }
        let shift = p[K] - TAU * (p[K] / TAU).round();
        let mut phase = Expr::zero();
        for (j, &a) in basis.iter().enumerate() {
            if p[j].abs() * a.span > 1e-12 {
                phase = phase + number(p[j]) * a.expr();
            }
        }
        let q = (shift / FRAC_PI_2).round();
        let wave = if (shift - q * FRAC_PI_2).abs() > 1e-12 {
            (phase + number(shift)).cos()
        } else {
            match q as i32 {
                0 => phase.cos(),
                1 => -phase.sin(),
                -1 => phase.sin(),
                _ => -phase.cos(),
            }
        };
        let bias = if p[K + 2].abs() < 1e-14 * self.amp { Expr::zero() } else { number(p[K + 2]) };
        let e = number(p[K + 1]) * wave + bias;
        let pred = values(&e, self.x);
        (fvu(&pred, self.y)? <= 1e-13
            && pred.iter().zip(self.y).all(|(&x, &y)| (y == 0. || x.signum() == y.signum() && x != 0.) && (x - y).abs() <= 1e-8 * y.abs() + 1e-10))
        .then_some(e)
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || y.len() != x.rows() || y.len() < 128 {
        return None;
    }
    let p = arc_params(y)?;
    let axes: Vec<_> = (0..x.cols())
        .filter_map(|j| {
            let scale = x.col_iter(j).map(f64::abs).fold(0., f64::max);
            (1e-30..1e30).contains(&scale).then(|| Atom::ONE.times(j, scale))
        })
        .collect();
    let d = axes.len();
    if d < 2 {
        return None;
    }
    // Keep away from singular inverse angles. Only this pilot is thinned;
    // both the final nonlinear fit and the replay see every signed reading.
    let n = y.len().min(640);
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let id = i * y.len() / n;
        let z = (y[id] - p[BIAS]) / p[AMP];
        if z.abs() < 0.995 {
            rows.push(Point { id, theta: z.acos() / TAU, ..Point::default() });
        }
    }
    if rows.len() <= PILOT {
        return None;
    }
    let mut sieve = Sieve { x, y, rows, amp: p[AMP], bias: p[BIAS], join: Join { head: [0; BINS * BINS], entries: Vec::new() } };
    // Use complete quadratic sections instead of searching arbitrary
    // subsets of monomials. Each section includes both translations.
    let product = |a: Atom, b: Atom| a.times(b.axes[0], b.span);
    for (i, &a) in axes.iter().enumerate() {
        for &b in &axes[..i] {
            let basis = [a, b, product(a, a), product(a, b), product(b, b)];
            if let Some(e) = sieve.project(basis, K) {
                return Some(e);
            }
        }
    }
    // If more axes participate, allocate the remaining rank to curvature
    // on triples or search affine subspaces (including inactive slopes).
    if d == 3 {
        for (i, &a) in axes.iter().enumerate() {
            for &b in &axes[..=i] {
                let basis = [axes[0], axes[1], axes[2], product(a, b), Atom::ONE];
                if let Some(e) = sieve.project(basis, 4) {
                    return Some(e);
                }
            }
        }
    } else if d >= 4 {
        for mask in 0..1_usize << d {
            if mask.count_ones() as usize != d.min(K) {
                continue;
            }
            let mut basis = [Atom::ONE; K];
            let mut j = 0;
            for (i, &a) in axes.iter().enumerate() {
                if mask & (1 << i) != 0 {
                    basis[j] = a;
                    j += 1;
                }
            }
            if let Some(e) = sieve.project(basis, j) {
                return Some(e);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn sample(seed: u64, d: usize, n: usize, width: f64) -> Mat {
        Mat::from_vec(n, d, Generator::new(seed).uniform_vec(-width, width, n * d))
    }

    #[test]
    fn translated_quadratic_preserves_the_signed_zero_crossing() {
        let trace = |r: &[f64]| {
            let (x, y) = (r[0], r[1]);
            1.7 * (3.4 * x * x - 5.8 * x * y + 1.6 * y * y - 2.4 * x + 3.7 * y).sin()
        };
        let mut x = sample(8389, 2, 410, 8.);
        x[(409, 0)] = 1e-12;
        x[(409, 1)] = 0.;
        let mut y: Vec<_> = x.row_iter().map(trace).collect();
        let e = propose(&x, &y).unwrap();
        let fresh = sample(627, 2, 106, 13.);
        assert!(fvu(&values(&e, &fresh), &fresh.row_iter().map(trace).collect::<Vec<_>>()).unwrap() < 1e-14);
        // The corruption is below both aggregate and pointwise tolerances.
        y[409] = -y[409];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn sparse_affine_phase_extrapolates_past_distractors() {
        let trace = |r: &[f64]| 1.4 - 0.73 * (2.1 * r[5] - 1.8 * r[2] + 1.6 * r[0] + r[4] - 0.9 * r[6] + 0.4).cos();
        let x = sample(5523, 7, 432, 7.);
        let e = propose(&x, &x.row_iter().map(trace).collect::<Vec<_>>()).unwrap();
        let fresh = sample(993, 7, 109, 12.);
        assert!(fvu(&values(&e, &fresh), &fresh.row_iter().map(trace).collect::<Vec<_>>()).unwrap() < 1e-14);
    }
}
