//! Modulo-one least squares with an unobserved sign on each reading.
//!
//! For a coefficient vector inside the unit ball, each test row implies
//!     v_i . b + shift = ± angle_i  (mod 1).
//! Subtract one reading to remove the unknown shift. QR on the *rows* then
//! gives a triangular integer search: each choice of sign and winding consumes
//! a known fraction of the remaining squared radius. Other rows are witnesses,
//! not search dimensions. Scaling the columns sets the ellipsoid of rates.

use super::Angles;

pub(super) type Vec3 = [f64; 3];

#[derive(Clone, Copy, Default)]
pub(super) struct Row {
    pub id: usize,
    pub v: Vec3,
    pub cost: f64,
}

impl Row {
    #[inline]
    pub fn new(id: usize, v: Vec3) -> Self {
        Self { id, cost: dot(v, v), v }
    }
}

#[inline]
fn dot(x: Vec3, y: Vec3) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

#[inline]
fn add(x: Vec3, t: f64, y: Vec3) -> Vec3 {
    [x[0] + t * y[0], x[1] + t * y[1], x[2] + t * y[2]]
}

const CHECKS: usize = 12;

#[derive(Clone, Copy, Default)]
struct Cut {
    row: Vec3,
    angle: Angles,
}

struct Sieve {
    cuts: [Cut; CHECKS + 3],
    frame: [Vec3; 3],
    origin: Row,
    limit: f64,
    best: Option<(f64, Vec3)>,
}

impl Sieve {
    #[inline]
    fn verify<const K: usize>(&mut self, phase: f64, p: Vec3) {
        let mut loss = 0.;
        let error = |cut: &Cut| {
            let z = phase + dot(p, cut.row);
            let d = cut.angle.distance(z - z.round());
            d * d
        };
        // Issue two projections together, preserving both running sums
        // and vetoes rather than reassociating the witness loss.
        const { assert!(CHECKS % 2 == 0) }
        for [a, b] in self.cuts[K..K + CHECKS].as_chunks::<2>().0 {
            let first = loss + error(a);
            loss = first + error(b);
            if (first >= self.limit) | (loss >= self.limit) {
                return;
            }
        }
        self.limit = loss;
        let mut b = [0.; 3];
        for (i, &t) in p[..K].iter().enumerate() {
            b = add(b, t, self.frame[i]);
        }
        self.best = Some((phase - dot(self.origin.v, b), b));
    }

    #[inline(always)]
    fn branch<const K: usize, const I: usize>(&mut self, phase: f64, p: Vec3, radius2: f64) {
        let cut = self.cuts[I];
        let mean = phase + dot(p, cut.row);
        if !mean.is_finite() || mean.abs() > 1e10 {
            return;
        }
        let half = radius2.sqrt() * cut.row[I];
        let inv = cut.row[I].recip();
        for theta in cut.angle.values() {
            let signs = if cut.angle.signed { 1 } else { 2 };
            for &z in &[theta - mean, -theta - mean][..signs] {
                let mut turn = (-half - z).ceil();
                let end = half - z;
                while turn <= end {
                    let mut q = p;
                    q[I] = (turn + z) * inv;
                    if I + 1 == K {
                        self.verify::<K>(phase, q);
                    } else {
                        let r2 = radius2 - q[I] * q[I];
                        if I == 0 {
                            self.branch::<K, 1>(phase, q, r2);
                        } else if I == 1 {
                            self.branch::<K, 2>(phase, q, r2);
                        }
                    }
                    turn += 1.;
                }
            }
        }
    }
}

pub(super) fn project<const K: usize>(rows: &mut [Row], angles: &[Angles], limit: f64, spread: bool) -> Option<(f64, Vec3)> {
    let n = K + CHECKS + 1;
    // Costs are squared lengths; nonnegative f64 values are already
    // ordered by their unsigned bits.
    if rows.len() > n {
        rows.select_nth_unstable_by_key(n, |r| r.cost.to_bits());
    }
    let rows = &mut rows[..n];
    let first = (0..n).min_by_key(|&i| rows[i].cost.to_bits())?;
    rows.swap(0, first);
    let origin = rows[0];
    let rows = &mut rows[1..];
    let mut s = Sieve { cuts: [Cut::default(); 3 + CHECKS], frame: [[0.; 3]; 3], origin, limit, best: None };
    // Keep source coordinates intact: one orbit feeds several carrier
    // searches. The remaining squared length ranks possible pivots; only
    // the chosen one needs explicit orthogonalization.
    let mut left = [0.; CHECKS + 3];
    for (r, d) in rows.iter_mut().zip(&mut left) {
        let u = add(r.v, -1., origin.v);
        *d = dot(u, u);
        // On very sparse inverse sheets, near-origin pivots can lose
        // almost all contrast for a high-order clock. A larger-volume
        // pivot is useful there; the enumeration bound still applies.
        r.cost = if spread { 1. } else { (0.25 + *d).recip().powi(2) };
    }
    // Two-valued origins also double the number of root branches and
    // make every subsequent witness less selective.
    let max_volume = if angles[origin.id].count() > 1 { 768. } else { 7000. };
    let mut volume = 1.;
    for k in 0..K {
        let mut high = 0.;
        let mut pick = k;
        for (j, row) in rows.iter().enumerate().skip(k) {
            let score = left[j] * row.cost;
            if score > high {
                high = score;
                pick = j;
            }
        }
        let mut dir = add(rows[pick].v, -1., origin.v);
        for &e in &s.frame[..k] {
            dir = add(dir, -dot(dir, e), e);
        }
        let norm = dot(dir, dir).sqrt();
        volume *= (4. * norm + 1.) * angles[rows[pick].id].count() as f64;
        if norm < 1e-8 || volume > max_volume {
            return None;
        }
        s.frame[k] = dir.map(|x| x / norm);
        rows.swap(k, pick);
        s.cuts.swap(k, pick);
        left.swap(k, pick);
        s.cuts[k].row[k] = norm;
        for (i, row) in rows.iter().enumerate().skip(k + 1) {
            let t = dot(s.frame[k], add(row.v, -1., origin.v));
            s.cuts[i].row[k] = t;
            left[i] -= t * t;
        }
    }
    for (r, cut) in rows.iter().zip(&mut s.cuts) {
        cut.angle = angles[r.id];
    }
    for phase in angles[origin.id].values() {
        s.branch::<K, 0>(phase, [0.; 3], 1.);
    }
    s.best
}
