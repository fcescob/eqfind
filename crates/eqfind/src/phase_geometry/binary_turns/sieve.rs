//! Screen neighboring phase lifts in parallel. Use translated bit masks
//! on long stripes and fixed-point round-trip tests on short or dense ones.
//! Only the original scalar rounding and equation tests can admit a gain.
use super::{N, Rotation, SCALE, significand};

// A phase arc visits the same lattice in every translated window. At an
// anchor j, every neighbour is a translate of either the first or the
// last mantissa in the binade, according to the sign of its index delta.
// Merge those two ordered walks; only the bounds on j change as we move.
fn offsets(bin: &Rotation) -> [(i64, i128); 64] {
    let (mut i, mut j) = (0, N - 1);
    let (mut x, mut y) = (0, 0);
    bin.advance(&mut j, &mut y);
    std::array::from_fn(|_| {
        if x < y {
            let step = (i, x);
            bin.advance(&mut i, &mut x);
            step
        } else {
            let step = (j + 1 - N, y);
            bin.advance(&mut j, &mut y);
            step
        }
    })
}

const B: usize = 64;
type Table = [[u64; 4]; B];

// Round a phase in bucket units, modulo B, by rounding to the f64
// lattice of spacing one. All offsets are small compared to 2^51.
fn bucket(t: f64) -> usize {
    (t + 1.5 * N as f64).to_bits() as usize & (B - 1)
}

const LANES: usize = 32;
const WITNESSES: usize = 48;
const LIMIT: u64 = 1 << 22;

// Each branch of advance is a translation. Intersect its domains along
// a walk to get all starting indices that share the next LANES offsets.
// This lets us evaluate an ordered run without a recurrence in each lane.
struct Run {
    end: i64,
    shift: i64,
    length: i128,
    offsets: [i128; LANES],
}

fn partition(bin: &Rotation, runs: &mut Vec<Run>) {
    runs.clear();
    runs.reserve(LANES + 2);
    let mut start = 0;
    while start < N {
        let (mut j, mut r) = (start, 0);
        let mut size = N - start;
        let offsets = std::array::from_fn(|_| {
            let t = r;
            let end = if j < N - bin.p {
                N - bin.p
            } else if j < bin.q {
                bin.q
            } else {
                N
            };
            size = size.min(end - j);
            bin.advance(&mut j, &mut r);
            t
        });
        let end = start + size;
        runs.push(Run { end, shift: j - start, length: r, offsets });
        start = end;
    }
}

// As in bucket, round to the integer lattice, here in units of 2^-32.
fn fixed(t: f64) -> u32 {
    (t * 4_294_967_296. + 1.5 * N as f64).to_bits() as u32
}

pub(super) struct Sieve<'a> {
    support: &'a [f64],
    tables: Vec<Table>,
    runs: Vec<Run>,
    witnesses: usize,
    radius: usize,
    wide: bool,
    scale: f64,
}

impl<'a> Sieve<'a> {
    pub(super) fn new(support: &'a [f64], obs: f64, start: f64, end: f64) -> Option<Self> {
        // The small padding also covers the angular guard at both ends.
        let lo = significand(start) - 1e-8;
        let hi = significand(end) + 1e-8;
        if !obs.is_normal() || lo < 1.03 || hi >= 2. || hi < lo || support.is_empty() {
            return None;
        }
        // For a support significand a > g, round-trip requires N*a/g
        // within 1/(2g) of an integer. Include the linearization error
        // and three half-bucket roundings (base, offset and correction).
        let radius = ((0.5 / lo + 0.02) * B as f64 + 1.5) as usize;
        let density = (2 * radius + 1) as f64 / B as f64;
        let depth = if density <= 0.86 && obs.abs() / end >= 0.0002 {
            let count = (0.0006f64.ln() / density.ln()).ceil() as usize;
            if count <= support.len() { count } else { 0 }
        } else {
            0
        };
        // Each direct witness admits roughly 1/g of the gain lattice.
        let witnesses = ((5. / lo.ln()).ceil() as usize).min(WITNESSES).min(support.len());
        let support = &support[..depth.max(witnesses)];
        if support.iter().any(|&a| a <= hi) {
            return None;
        }
        let q = (obs / start).abs() * (1. + 1e-8);
        let spacing = q / significand(q);
        let wide = hi * (spacing / (obs / end).abs() + significand(obs).recip()) > 2.8;
        Some(Self { support, tables: vec![[[0; 4]; B]; depth], runs: Vec::new(), witnesses, radius, wide, scale: significand(start) / start })
    }

    fn prepare(&mut self, g: f64, offsets: &[f64; 64]) {
        for (row, &a) in self.tables.iter_mut().zip(self.support) {
            let slope = -a / (g * g) * B as f64;
            let mut at = [0u64; B];
            for (i, &d) in offsets.iter().enumerate() {
                at[bucket(-slope * d)] |= 1 << i;
            }
            // Circular sliding window of admissible offsets. The four
            // lanes correspond to consecutive integer gain corrections.
            let n = 2 * self.radius + 1;
            let mut mask = at[..n].iter().fold(0, |w, v| w | v);
            let mut table = [0; B];
            for i in 0..B {
                table[(i + self.radius) % B] = mask;
                mask ^= at[i] ^ at[(i + n) % B];
            }
            let shifts = [-slope, 0., slope, 2. * slope].map(bucket);
            for (i, cell) in row.iter_mut().enumerate() {
                *cell = shifts.map(|s| table[(i + s) % B]);
            }
        }
    }

    #[inline(always)]
    fn mask(&self, g: f64) -> u64 {
        let inv = g.recip();
        let units = inv * (B as f64 * N as f64);
        let mut mask = [!0; 4];
        for (row, &a) in self.tables.iter().zip(self.support) {
            let q = a * inv;
            // N*q is already integral. Only its FMA residual matters.
            let k = bucket((-q).mul_add(g, a) * units);
            for (w, m) in mask.iter_mut().zip(row[k]) {
                *w &= m;
            }
        }
        mask.into_iter().fold(0, |w, v| w | v)
    }

    fn blocked(
        &mut self,
        bin: &Rotation,
        (mut j, mut r): (i64, i128),
        end: i128,
        obs: f64,
        cosine: impl Fn(i128) -> (f64, f64),
        mut test: impl FnMut(i128) -> bool,
    ) -> bool {
        partition(bin, &mut self.runs);
        let mut coeff = [(0u32, 0u32); WITNESSES];
        let coeff = &mut coeff[..self.witnesses];
        let (mut origin, mut bound) = (0, 0);
        while r <= end {
            let run = &self.runs[self.runs.partition_point(|b| b.end <= j)];
            if r + run.length > end {
                while r <= end {
                    if test(r) {
                        return true;
                    }
                    bin.advance(&mut j, &mut r);
                }
                break;
            }
            // Same two adjacent gains as the scalar visit, lower one first.
            let mut words = [0u64; LANES];
            let mut gains = [0u32; LANES];
            let mut lower = [0u32; LANES];
            let mut upper = [0u32; LANES];
            for (i, &offset) in run.offsets.iter().enumerate() {
                let q = cosine(r + offset).0;
                let v = obs / q;
                let base = v.to_bits() - u64::from(q.mul_add(v, -obs) * q > 0.);
                words[i] = base;
                gains[i] = base as u32;
                lower[i] = if f64::from_bits(base) * q == obs { 0 } else { u32::MAX };
                upper[i] = if f64::from_bits(base + 1) * q == obs { 0 } else { u32::MAX };
            }
            // The arc is monotone. If the run spans too many gain ulps,
            // visit it unchanged rather than extrapolate the approximation.
            let lo = words[0].min(words[LANES - 1]);
            let hi = words[0].max(words[LANES - 1]) + 1;
            let mut hits = u32::MAX;
            if hi - lo <= 2 * LIMIT && lo >> 52 == hi >> 52 {
                if lo.abs_diff(origin) > LIMIT || hi.abs_diff(origin) > LIMIT {
                    origin = lo.midpoint(hi);
                    let g = significand(f64::from_bits(origin));
                    let inv = g.recip();
                    let units = N as f64 * inv;
                    // Modulo one, N*a/(g+d/N) = N*a/g - d*a/g² + R.
                    // |R| <= 2*LIMIT²/N; rounding the slope adds <= LIMIT/2^33.
                    // Together these cost < .009, including the radius drift.
                    let radius = fixed(0.5 / g + 0.009);
                    bound = 2 * radius;
                    for ((bias, step), &a) in coeff.iter_mut().zip(self.support) {
                        let q = a * inv;
                        *step = fixed(-q * inv);
                        let residual = fixed((-q).mul_add(g, a) * units);
                        *bias = residual.wrapping_add(radius).wrapping_sub(step.wrapping_mul(origin as u32));
                    }
                }
                // Bias each circular interval to [0,bound]. The maximum
                // passes iff every witness passes, separately for each gain.
                for &(bias, step) in coeff.iter() {
                    for i in 0..LANES {
                        let z = bias.wrapping_add(step.wrapping_mul(gains[i]));
                        lower[i] = lower[i].max(z);
                        upper[i] = upper[i].max(z.wrapping_add(step));
                    }
                }
                hits = (0..LANES).fold(0, |m, i| m | (u32::from(lower[i].min(upper[i]) <= bound) << i));
            }
            while hits != 0 {
                if test(r + run.offsets[hits.trailing_zeros() as usize]) {
                    return true;
                }
                hits &= hits - 1;
            }
            j += run.shift;
            r += run.length;
        }
        false
    }

    pub(super) fn sweep(
        &mut self,
        bin: &Rotation,
        range: [i128; 2],
        obs: f64,
        slope: f64,
        cosine: impl Fn(i128) -> (f64, f64),
        mut test: impl FnMut(i128) -> bool,
    ) -> bool {
        let (mut j, mut r) = bin.start(range[0]);
        let end = range[1] - range[0];
        if r > end {
            return false;
        }
        if self.tables.is_empty() {
            return self.blocked(bin, (j, r), end, obs, cosine, test);
        }
        let steps = offsets(bin);
        let ratio = cosine(0).0.abs();
        let scaled = obs * self.scale;
        let unit = N as f64 / SCALE as f64;
        let max_delta = 2.01 * unit * steps[63].1 as f64 / ratio + 4.;
        // Across a stripe of relative width w, both reciprocal-square
        // slopes change by <= 1.02*w from their midpoint. Keep the error
        // in N*a/g below .02 (a/g² < 1.2 on the screened support).
        let stripe = (0.015 * ratio * SCALE as f64 / max_delta) as i128;
        if stripe < 64 * steps[63].1 {
            return self.blocked(bin, (j, r), end, obs, cosine, test);
        }
        let mut bound = -1;
        while r <= end {
            if r > bound {
                bound = end.min(r + stripe);
                let g = scaled / cosine((r + bound) / 2).0;
                let derivative = -slope * unit * g * g / scaled;
                self.prepare(g, &steps.map(|(_, u)| (derivative * u as f64).floor()));
            }
            let (q, low) = cosine(r);
            let v = scaled / q;
            let g = v + ((-v).mul_add(q, scaled) - v * low) / q;
            // g rounds the continuous anchor to half an ulp. Rounding
            // the neighbour's cosine and its product costs <= 1.4 more
            // (<= 2 in a wide cell). Include both adjacent shifts there.
            let mut mask = if self.wide { self.mask(g.next_down()) | self.mask(g.next_up()) } else { self.mask(g) };
            while mask != 0 {
                let (dj, dr) = steps[mask.trailing_zeros() as usize];
                mask &= mask - 1;
                if (0..N).contains(&(j + dj)) && r + dr <= end && test(r + dr) {
                    return true;
                }
            }
            for &(dj, dr) in steps.iter().rev() {
                if (0..N).contains(&(j + dj)) {
                    j += dj;
                    r += dr;
                    break;
                }
            }
            bin.advance(&mut j, &mut r);
        }
        false
    }
}
