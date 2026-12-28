#![allow(clippy::excessive_precision)]

#[inline(always)]
fn exp2i(e: f32) -> f32 {
    let e = if e > -300. { e } else { -300. };
    let e = if e < 254. { e } else { 254. } as i32;
    let low = e.clamp(-126, 127);
    let rest = e.wrapping_sub(low).max(-126);
    f32::from_bits((low.wrapping_add(127) as u32) << 23) * f32::from_bits((rest.wrapping_add(127) as u32) << 23)
}

#[inline(always)]
fn reduce(a: f32) -> (f32, f32) {
    let j = std::f32::consts::LOG2_E.mul_add(a, 12_582_912.) - 12_582_912.;
    let f = j.mul_add(-6.931_457_52e-1, a);
    (j, j.mul_add(-1.428_606_77e-6, f))
}

#[inline(always)]
fn expm1_tail(f: f32) -> f32 {
    let r = 1.973_509_79e-4_f32;
    let r = r.mul_add(f, 1.393_090_70e-3);
    let r = r.mul_add(f, 8.333_439_94e-3);
    let r = r.mul_add(f, 4.166_680_20e-2);
    let r = r.mul_add(f, 1.666_667_16e-1);
    r.mul_add(f, 4.999_999_70e-1)
}

#[inline(always)]
fn expm1(a: f32) -> f32 {
    let (j, f) = reduce(a);
    let s = if a == 0. { a } else { f * f };
    let r = expm1_tail(f);
    let u = if j == 1. { f + 0.5 } else { f };
    let v = r.mul_add(s, u);
    let t = exp2i(j - 1.);
    let y = t - 0.5;
    let x = (t - y) - 0.5;
    let r = v.mul_add(t, x) + y;
    let r = r + r;
    let r = if j == 0. { v } else { r };
    let r = if j == 1. { v + v } else { r };
    let far = if a < 0. { -1. } else { f32::INFINITY };
    if (a - 1.).abs() > 88. { far } else { r }
}

#[inline(always)]
fn exp_nonpositive(a: f32) -> f32 {
    let a = if a < -150. { -150. } else { a };
    let (j, f) = reduce(a);
    let v = expm1_tail(f).mul_add(f * f, f);
    (1. + v) * exp2i(j)
}

#[inline(always)]
fn erf(a: f32) -> f32 {
    let t = a.abs();
    let s = a * a;
    let r = (-1.728_534_70e-5_f32).mul_add(t, 3.831_971_26e-4);
    let u = (-3.883_964_38e-3_f32).mul_add(t, 2.425_462_19e-2);
    let r = r.mul_add(s, u);
    let r = r.mul_add(t, -1.067_778_77e-1);
    let r = r.mul_add(t, -6.348_466_87e-1);
    let r = r.mul_add(t, -1.287_175_12e-1);
    let r = r.mul_add(t, -t);
    let large = (-expm1(r)).copysign(a);
    let p = -5.967_617_03e-4_f32;
    let p = p.mul_add(s, 4.991_194_23e-3);
    let p = p.mul_add(s, -2.676_813_49e-2);
    let p = p.mul_add(s, 1.128_199_25e-1);
    let p = p.mul_add(s, -3.761_253_36e-1);
    let p = p.mul_add(s, 1.283_791_66e-1);
    let small = p.mul_add(a, a);
    if t > 0.927_734_375 { large } else { small }
}

pub fn gelu(values: &mut [f32]) {
    for value in values.iter_mut() {
        let z = *value;
        *value = (z * 0.5) * (1. + erf(z * std::f32::consts::FRAC_1_SQRT_2));
    }
}

type Quad = [f32; 4];

#[inline(always)]
fn lanes(f: impl Fn(usize) -> f32) -> Quad {
    let mut out = [0f32; 4];
    for (l, value) in out.iter_mut().enumerate() {
        *value = f(l);
    }
    out
}

#[inline(always)]
fn fold(acc: [Quad; 4]) -> f32 {
    let q = lanes(|l| (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]));
    (q[0] + q[1]) + (q[2] + q[3])
}

type Lane = [Quad; 4];

fn blocks(v: &[f32]) -> (&[Lane], &[Quad], &[f32]) {
    let (quads, tail) = v.as_chunks::<4>();
    let (lanes, rest) = quads.as_chunks::<4>();
    (lanes, rest, tail)
}

#[inline(always)]
fn fused(acc: &mut Quad, x: &Quad, y: &Quad) {
    for l in 0..4 {
        acc[l] = x[l].mul_add(y[l], acc[l]);
    }
}

#[inline(never)]
fn dot4_blocks(a: [&[Lane]; 4], b: &[Lane], acc: &mut [Lane; 4]) {
    let n = b.len();
    let [a0, a1, a2, a3] = a;
    let (a0, a1, a2, a3) = (&a0[..n], &a1[..n], &a2[..n], &a3[..n]);
    let [mut s0, mut s1, mut s2, mut s3] = *acc;
    for k in 0..n {
        let y = &b[k];
        for q in 0..4 {
            fused(&mut s0[q], &a0[k][q], &y[q]);
            fused(&mut s1[q], &a1[k][q], &y[q]);
            fused(&mut s2[q], &a2[k][q], &y[q]);
            fused(&mut s3[q], &a3[k][q], &y[q]);
        }
    }
    *acc = [s0, s1, s2, s3];
}

pub fn dot4(a: [&[f32]; 4], b: &[f32]) -> [f32; 4] {
    let (b_lanes, b_rest, b_tail) = blocks(b);
    let parts = a.map(blocks);
    let mut acc = [Lane::default(); 4];
    dot4_blocks([parts[0].0, parts[1].0, parts[2].0, parts[3].0], b_lanes, &mut acc);
    let mut out = [0f32; 4];
    for (i, (_, rest, tail)) in parts.iter().enumerate() {
        debug_assert_eq!(a[i].len(), b.len());
        for (x, y) in rest.iter().zip(b_rest) {
            fused(&mut acc[i][0], x, y);
        }
        out[i] = tail.iter().zip(b_tail).fold(fold(acc[i]), |sum, (x, y)| x.mul_add(*y, sum));
    }
    out
}

#[inline(always)]
fn sum_by(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let (body, tail) = x.as_chunks::<4>();
    let (blocks, rest) = body.as_chunks::<4>();
    let mut acc = [[0f32; 4]; 4];
    for x in blocks {
        for q in 0..4 {
            acc[q] = lanes(|l| acc[q][l] + f(x[q][l]));
        }
    }
    for x in rest {
        acc[0] = lanes(|l| acc[0][l] + f(x[l]));
    }
    let mut sum = fold(acc);
    for &x in tail {
        sum += f(x);
    }
    sum
}

pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = x.mul_add(a, *y);
    }
}

pub fn add(x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += x;
    }
}

pub fn scale(a: f32, x: &mut [f32]) {
    for x in x.iter_mut() {
        *x *= a;
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let scale = 1. / (sum_by(x, |v| v * v) / x.len() as f32 + eps).sqrt();
    for ((out, x), w) in out.iter_mut().zip(x).zip(weight) {
        *out = w * (x * scale);
    }
}

pub fn set_norm(z: &[f32], gamma: &[f32], out: &mut [f32]) {
    let total: f64 = z.iter().map(|&v| f64::from(v * v)).sum();
    let mean = (total / z.len() as f64) as f32;
    let scale = 1. / (mean + 1e-6).sqrt();
    for (out, z) in out.chunks_exact_mut(gamma.len()).zip(z.chunks_exact(gamma.len())) {
        for ((out, z), g) in out.iter_mut().zip(z).zip(gamma) {
            *out = (z * scale) * g;
        }
    }
}

pub fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for value in row.iter_mut() {
        *value = exp_nonpositive(*value - max);
    }
    let inverse = 1. / sum_by(row, |v| v);
    scale(inverse, row);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, exact: f64) -> f64 {
        let ulp = f64::from(f32::from_bits(a.abs().max(f32::MIN_POSITIVE).to_bits() + 1) - a.abs().max(f32::MIN_POSITIVE));
        (f64::from(a) - exact).abs() / ulp
    }

    fn erf64(x: f64) -> f64 {
        let t = x.abs();
        let value = if t < 2.5 {
            let (mut term, mut sum, mut n) = (t, t, 0f64);
            while term.abs() > 1e-17 * sum.abs() {
                n += 1.;
                term *= -t * t / n;
                sum += term / (2. * n + 1.);
            }
            sum * 2. / std::f64::consts::PI.sqrt()
        } else {
            let mut tail = 0f64;
            for k in (1..200).rev() {
                tail = f64::from(k) / 2. / (t + tail);
            }
            1. - (-t * t).exp() / ((t + tail) * std::f64::consts::PI.sqrt())
        };
        value.copysign(x)
    }

    #[test]
    fn error_function_is_faithful() {
        let mut worst = 0f64;
        let mut x = -6f32;
        while x < 6. {
            for input in [x, x + 1e-4, -x, 0.5 * x] {
                worst = worst.max(ulps(erf(input), erf64(f64::from(input))));
            }
            x += 0.000_37;
        }
        assert!(worst < 1.0, "erf is off by {worst} ulp");
        let edge = [0f32, -0., 40., -40., f32::INFINITY, 0.927_734_375, 0.927_734_4].map(erf);
        assert_eq!(edge[0].to_bits(), 0f32.to_bits());
        assert_eq!(edge[1].to_bits(), (-0f32).to_bits());
        assert_eq!(&edge[2..5], &[1., -1., 1.]);
        assert!((f64::from(edge[5]) - erf64(0.927_734_375)).abs() < 1e-7 && (f64::from(edge[6]) - erf64(f64::from(0.927_734_4f32))).abs() < 1e-7);
    }

    #[test]
    fn exponential_underflows_gradually() {
        let mut worst = 0f64;
        let mut x = 0f32;
        while x > -104. {
            for shift in [0f32, 0.013, 0.5, 0.77] {
                let (value, exact) = (exp_nonpositive(x - shift), f64::from(x - shift).exp());
                if exact > 1.2e-38 {
                    worst = worst.max(ulps(value, exact));
                } else {
                    assert!((f64::from(value) - exact).abs() <= 1.5e-45, "subnormal {x}: {value:e} for {exact:e}");
                }
            }
            x -= 0.003_1;
        }
        assert!(worst < 1.6, "exp is off by {worst} ulp");
        assert_eq!([0., -1e4, f32::NEG_INFINITY, -200.].map(exp_nonpositive), [1., 0., 0., 0.]);
    }

    #[test]
    fn rows_do_not_depend_on_their_neighbours() {
        let values: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin() * 3.).collect();
        let mut whole = values.clone();
        gelu(&mut whole);
        for (i, &v) in values.iter().enumerate() {
            let mut one = [v];
            gelu(&mut one);
            assert_eq!(one[0].to_bits(), whole[i].to_bits());
        }
        let mut row = values.clone();
        softmax(&mut row);
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.).abs() < 1e-6);
        let exact: Vec<f64> = values.iter().map(|&v| f64::from(v).exp()).collect();
        let total: f64 = exact.iter().sum();
        for (p, e) in row.iter().zip(&exact) {
            assert!((f64::from(*p) - e / total).abs() < 1e-7);
        }
    }

    #[test]
    fn four_inner_products_are_four_separate_sums() {
        for length in [0usize, 3, 4, 16, 23, 64, 71] {
            let vector = |seed: usize| -> Vec<f32> { (0..length).map(|i| ((i * 7 + seed * 13) as f32 * 0.37).sin() * 2.).collect() };
            let (a, b): (Vec<Vec<f32>>, Vec<f32>) = ((0..5).map(vector).collect(), vector(9));
            let alone = |a: &[f32]| {
                let mut lanes = [0f32; 16];
                let whole = length - length % 16;
                for j in 0..whole {
                    lanes[j % 16] = a[j].mul_add(b[j], lanes[j % 16]);
                }
                for j in whole..length - length % 4 {
                    lanes[j % 4] = a[j].mul_add(b[j], lanes[j % 4]);
                }
                let quad: Vec<f32> = (0..4).map(|l| (lanes[l] + lanes[4 + l]) + (lanes[8 + l] + lanes[12 + l])).collect();
                (length - length % 4..length).fold((quad[0] + quad[1]) + (quad[2] + quad[3]), |sum, j| a[j].mul_add(b[j], sum))
            };
            let expected: Vec<u32> = a.iter().map(|a| alone(a).to_bits()).collect();
            for order in [[0, 1, 2, 3], [4, 4, 0, 4], [3, 2, 1, 0], [1, 1, 1, 1]] {
                let sums = dot4(order.map(|i| a[i].as_slice()), &b);
                assert_eq!(sums.map(f32::to_bits), order.map(|i| expected[i]), "length {length}, vectors {order:?}");
            }
            let exact: f64 = a[2].iter().zip(&b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
            assert!((f64::from(alone(&a[2])) - exact).abs() < 1e-4);
        }
    }
}
