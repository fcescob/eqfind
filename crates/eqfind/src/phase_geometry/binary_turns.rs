use super::{Expr, Mat, PI, all_finite, channels};

pub(super) mod quotient;
mod sieve;

const N: i64 = 1_i64 << 52;
const SCALE: i128 = 1_i128 << 120;
const PERIOD: i128 = 8_351_785_813_007_552_717_653_752_915_327_115_495;

struct Rotation {
    first: i128,
    bits: u64,
    p: i64,
    q: i64,
    x: i128,
    y: i128,
}

fn quotient(b: i128, m: i64) -> (i64, i128) {
    let mut k = (b as f64 * m as f64 / PERIOD as f64) as i64;
    let mut r = b.wrapping_mul(m.into()).wrapping_sub(PERIOD.wrapping_mul(k.into()));
    while r < 0 {
        k -= 1;
        r += PERIOD;
    }
    while r >= PERIOD {
        k += 1;
        r -= PERIOD;
    }
    (k, r)
}

impl Rotation {
    fn new(e: u32) -> Self {
        let step = (SCALE >> 52) << e;
        let (mut x, mut y) = (step, PERIOD - step);
        let (mut p, mut q) = (1_i64, 1_i64);
        while p + q < N {
            if x < y {
                let a = ((y - 1) / x).min(i128::from((N - 1 - q) / p));
                y -= a * x;
                q += a as i64 * p;
            } else {
                let a = ((x - 1) / y).min(i128::from((N - 1 - p) / q));
                x -= a * y;
                p += a as i64 * q;
            }
        }
        let mut first = SCALE;
        for _ in 0..e {
            first *= 2;
            if first >= PERIOD {
                first -= PERIOD;
            }
        }
        Self { first, bits: (1023 + u64::from(e)) << 52, p, q, x, y }
    }
    fn start(&self, angle: i128) -> (i64, i128) {
        let Self { first, p, q, x, y, .. } = *self;
        let b = (first - angle).rem_euclid(PERIOD);
        let (u, _) = quotient(b, q);
        let (v, r) = quotient(b, p);
        let v = v + i64::from(r != 0);
        let mut j = v.wrapping_mul(q).wrapping_sub(u.wrapping_mul(p));
        let mut r = b.wrapping_sub(x.wrapping_mul(u.into())).wrapping_sub(y.wrapping_mul(v.into()));
        if j >= N {
            j -= q;
            r += y;
        } else if r < 0 {
            let n = ((x - 1 - r) / x).min(i128::from((N - 1 - j) / p));
            j += n as i64 * p;
            r += n * x;
            if r < 0 {
                self.advance(&mut j, &mut r);
            }
        } else {
            let n = (r / y).min(i128::from((N - 1 - j) / q));
            j += n as i64 * q;
            r -= n * y;
        }
        debug_assert!((0..N).contains(&j) && r >= 0);
        debug_assert!(
            r < if j >= p {
                x
            } else if j < N - q {
                y
            } else {
                x + y
            }
        );
        (j, r)
    }

    fn advance(&self, j: &mut i64, r: &mut i128) {
        let Self { p, q, x, y, .. } = *self;
        if *j < N - p {
            *j += p;
            *r += x;
        } else if *j >= q {
            *j -= q;
            *r += y;
        } else {
            *j += p - q;
            *r += x + y;
        }
    }

    fn sweep(&self, range: [i128; 2], mut apply: impl FnMut(f64, i128) -> bool) -> bool {
        let (mut j, mut r) = self.start(range[0]);
        let end = range[1] - range[0];
        while r <= end {
            if apply(f64::from_bits(self.bits + j as u64), r) {
                return true;
            }
            self.advance(&mut j, &mut r);
        }
        false
    }
}

fn angles(y: f64, m: f64, u: f64) -> [[i128; 2]; 2] {
    let a = (y / m).clamp(-1., 1.).acos();
    let b = (y / u).clamp(-1., 1.).acos();
    let w = 2e-15;
    let l = ((a.min(b) - w) * SCALE as f64) as i128;
    let h = ((a.max(b) + w) * SCALE as f64) as i128;
    [[l, h], [-h, -l]]
}

fn gains(rot: &[Rotation], sieve: &mut Option<sieve::Sieve>, obs: f64, start: f64, end: f64, mut test: impl FnMut(f64) -> bool) -> bool {
    for [lo, hi] in angles(obs, start, end) {
        let sign = lo.signum();
        let distance = PERIOD / 4 - sign * lo;
        let high = distance as f64;
        let low = (distance - high as i128) as f64 / SCALE as f64;
        let a = high / SCALE as f64;
        let t = a * a;
        let correction = low + a * t * (-1. / 6. + t * (1. / 120. + t * (-1. / 5040. + t / 362880.)));
        let slope = -(sign as f64) * a.cos();
        let cosine = |r: i128| {
            let delta = (r >> 48) as u64 as f64 / (SCALE >> 48) as f64;
            let c = (-0.5 * a * delta + slope).mul_add(delta, correction);
            let q = a + c;
            (q, (a - q) + c)
        };
        let mut visit = |r| {
            let q = cosine(r).0;
            let v = obs / q;
            if v < start || v > end || q * v != obs {
                return false;
            }
            if test(v) {
                return true;
            }
            let other = if q.mul_add(v, -obs) * q > 0. { v.next_down() } else { v.next_up() };
            other * q == obs && test(other)
        };
        for bin in rot {
            let found = match sieve.as_mut() {
                Some(s) => s.sweep(bin, [lo, hi], obs, slope, cosine, &mut visit),
                None => bin.sweep([lo, hi], |_, r| visit(r)),
            };
            if found {
                return true;
            }
        }
    }
    false
}

fn single(rot: &[Rotation], y: f64, m: f64) -> Option<f64> {
    let mut found = None;
    for arc in angles(y, m, m) {
        for bin in rot {
            if bin.sweep(arc, |t, _| t.cos() * m == y && found.replace(t).is_some()) {
                return None;
            }
        }
    }
    found
}

fn attempt(rot: &[Rotation], x: &Mat, y: &[f64], order: &[usize], m: f64) -> Option<Expr> {
    let hits: Vec<_> = order.iter().take(64).take_while(|&&i| y[i].abs() < 0.25 * m).filter_map(|&i| Some((i, single(rot, y[i], m)?))).take(32).collect();
    if hits.len() < 7 {
        return None;
    }
    channels::unwrapped(x, y, m, &hits)
}

fn significand(x: f64) -> f64 {
    f64::from_bits(1f64.to_bits() | (x.to_bits() & (N as u64 - 1)))
}

fn admissible(blocks: &[[f64; 12]], gain: f64) -> bool {
    let g = significand(gain);
    let inv = g.recip();
    blocks.iter().all(|block| {
        block.iter().fold(true, |ok, &a| {
            let q0 = a * inv;
            let q = (-q0).mul_add(g, a).mul_add(inv, q0);
            ok & (q * g == a)
        })
    })
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    if x.cols() != 2 || n < 192 || !all_finite(y) {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()));
    let peak = y[order[n - 1]].abs();
    let obs = y[order[0]];
    let ratio = obs.abs() / peak;
    if !(1e-6..0.02).contains(&ratio) || !peak.is_normal() {
        return None;
    }
    let gap = 2. / (n as f64).sqrt();
    if order.iter().enumerate().any(|(j, &i)| ((y[i].abs() / peak).asin() * (2. / PI) - (j as f64 + 0.5) / n as f64).abs() > gap) {
        return None;
    }
    let rot: Vec<_> = (0..=45).map(Rotation::new).collect();
    if (0.999..=1.).contains(&peak) {
        return attempt(&rot, x, y, &order, 1.);
    }
    let scale = significand(peak);
    let count = y.iter().filter(|&&v| significand(v) > scale).count();
    let bits = scale.log2() * count as f64;
    if bits < 24. {
        return None;
    }
    // At this information depth a second admissible gain is unlikely.
    // Prefer a short, exact scale even if no sample grazed the true peak.
    if let Some(g) = crate::winding_rank::exact_gain(y, peak) {
        return attempt(&rot, x, y, &order, g);
    }
    let width = (PI * PI / (n as f64).powi(2)).min(2f64.powi(-28) / ratio);
    let end = peak * (1. + width);
    if !end.is_finite() {
        return None;
    }
    let high = significand(end);
    let mut support = Vec::new();
    if high >= scale && scale > 1. + 64. * f64::EPSILON {
        support.reserve(count);
        support.extend(y.iter().filter(|v| v.is_normal()).map(|&v| significand(v)).filter(|&v| v > high));
    }
    let blocks = support.as_chunks::<12>().0;
    let mut law = None;
    let mut tried = 0;
    let mut sieve = sieve::Sieve::new(&support, obs, peak, end);
    for j in 0..16 {
        let at = |i: usize| peak + (end - peak) * (i as f64 / 16.);
        if gains(&rot, &mut sieve, obs, at(j), at(j + 1), |m| {
            if !admissible(blocks, m) || y.iter().any(|&v| v / m * m != v) {
                return false;
            }
            tried += 1;
            law = attempt(&rot, x, y, &order, m);
            law.is_some() || tried >= 64
        }) {
            break;
        }
    }
    law
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu};
    use eqfind_npyrand::Generator;

    #[test]
    fn free_gain_mask_retains_the_exact_product_across_binades() {
        let bins: Vec<_> = (0..=45).map(Rotation::new).collect();
        for (i, factor) in [1.357294, 1.76794, 1.425317, 1.5612837, 1.8903481].into_iter().enumerate() {
            let gain = factor * 2f64.powi(i as i32 * 8 - 16);
            let low = gain * (1. - 4e-9);
            let high = gain * (1. + 3e-9);
            let support = (1..128).map(|k| factor * (1. + k as f64 / 4096.)).collect::<Vec<_>>();
            let t = PI * (0.5 + (1u64 << (6 + 4 * i)) as f64) - 0.0024;
            let reading = gain * t.cos();
            let mut sieve = sieve::Sieve::new(&support, reading, low, high);
            assert!(sieve.is_some());
            let e = (t.to_bits() >> 52) as usize - 1023;
            assert!(gains(&bins[e..=e], &mut sieve, reading, low, high, |m| m == gain));
        }
    }

    #[test]
    fn dense_and_short_stripes_preserve_the_order_of_admissible_gains() {
        let bins = [Rotation::new(12)];
        let mut rng = Generator::new(1094);
        for (g, delta) in [(1.091649, 0.001321), (1.275361, -0.000055), (1.687319, 0.000093)] {
            let obs = g * (PI * 2048.5 + delta).cos();
            let support = rng.uniform_vec(1.001, 2. / g, 12).into_iter().map(|q| q * g).collect::<Vec<_>>();
            let (lo, hi) = (g * (1. - 4e-9), g * (1. + 3e-9));
            let scan = |mut sieve| {
                let mut valid = Vec::new();
                gains(&bins, &mut sieve, obs, lo, hi, |v| {
                    if support.iter().all(|&a| a / v * v == a) {
                        valid.push(v);
                    }
                    false
                });
                valid
            };
            let expected = scan(None);
            assert!(expected.contains(&g));
            assert_eq!(scan(Some(sieve::Sieve::new(&support, obs, lo, hi).unwrap())), expected);
        }
    }

    #[test]
    fn a_valid_product_survives_the_reciprocal_filter() {
        let mut rng = Generator::new(782);
        let readings = rng.uniform_vec(1., 2., 4096);
        for g in [1. + 128. * f64::EPSILON, 1.034, 1.17, 1.511, 1.785, 1.94] {
            let a: Vec<_> = readings.iter().map(|q| q * g).filter(|&v| v < 2. && v > g && v / g * g == v).collect();
            let (blocks, _) = a.as_chunks::<12>();
            assert!(!blocks.is_empty() && admissible(blocks, g));
            let mut corrupted = blocks[0];
            if let Some(bad) = readings.iter().copied().find(|&v| v > g && v / g * g != v) {
                corrupted[11] = bad;
                assert!(!admissible(&[corrupted], g));
            }
        }
    }

    #[test]
    fn arc_interior_and_binade_edges_survive_the_rotation() {
        for e in 0..=45 {
            let bin = Rotation::new(e);
            for k in [0, 1, N / 3, N / 2, N - 2, N - 1] {
                let value = f64::from_bits(bin.bits + k as u64);
                let y = value.cos();
                let angle = value.sin().atan2(y);
                let t = (angle * SCALE as f64) as i128;
                let tol = SCALE >> 49;
                let mut hits = 0;
                let mut seen = false;
                bin.sweep([t - tol, t + tol], |h, _| {
                    hits += 1;
                    assert!((h.cos() - y).abs() < 4e-15);
                    if h == value {
                        assert!(!seen);
                        seen = true;
                    }
                    false
                });
                assert!(seen && hits > 0, "{e} {k}");
            }
        }
    }

    #[test]
    fn unknown_gain_and_long_turns_predict_another_box() {
        let draw = |seed, r| Mat::from_vec(400, 2, Generator::new(seed).uniform_vec(1., r, 800));
        let mut x = draw(307, 15.);
        let response = |t: &Mat| {
            t.row_iter()
                .map(|r| {
                    let h = 0.382341 * r[0] + r[1] + 0.27135 / r[1];
                    2.4793 * (830.25 * h.powf(4.)).cos()
                })
                .collect::<Vec<_>>()
        };
        x[(0, 1)] = 6.;
        x[(0, 0)] = (((750000. * PI + 0.00001) / 830.25).sqrt().sqrt() - 6. - 0.27135 / 6.) / 0.382341;
        let mut y = response(&x);
        let model = propose(&x, &y).unwrap();
        let test = draw(499, 20.);
        assert!(fvu(&Columns::new(&test).eval(&model), &response(&test)).unwrap() < 1e-16, "{model}");
        y[305] += 0.12;
        let rot: Vec<_> = (0..=45).map(Rotation::new).collect();
        let mut order: Vec<_> = (0..y.len()).collect();
        order.sort_unstable_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()));
        assert!(attempt(&rot, &x, &y, &order, 2.4793).is_none());
    }
}
