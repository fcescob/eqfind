use eqfind_native::libm;

#[inline(always)]
pub(crate) fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub(crate) fn fmadd32(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    debug_assert_eq!(n, y.len());
    if n == 0 {
        return 0.;
    }
    let pairs = n.div_ceil(2);
    let pair = |k: usize| -> ([f64; 2], [f64; 2]) {
        if 2 * k + 1 < n { ([x[2 * k], x[2 * k + 1]], [y[2 * k], y[2 * k + 1]]) } else { ([0., x[n - 1]], [0., y[n - 1]]) }
    };
    let product = |(a, b): ([f64; 2], [f64; 2])| [a[0] * b[0], a[1] * b[1]];
    let feed = |sum: &mut [f64; 2], (a, b): ([f64; 2], [f64; 2])| {
        sum[0] = fmadd(a[0], b[0], sum[0]);
        sum[1] = fmadd(a[1], b[1], sum[1]);
    };
    let mut sums = [[0f64; 2]; 4];
    sums[2] = product(pair(0));
    if pairs > 1 {
        sums[3] = product(pair(pairs - 1));
    }
    let end = pairs.saturating_sub(1);
    let mut k = 1;
    while k + 4 <= end {
        for (lane, sum) in sums.iter_mut().enumerate() {
            feed(sum, pair(k + lane));
        }
        k += 4;
    }
    let mut folded = [[sums[0][0] + sums[2][0], sums[0][1] + sums[2][1]], [sums[1][0] + sums[3][0], sums[1][1] + sums[3][1]]];
    let mut turn = 0;
    while k < end {
        feed(&mut folded[turn], pair(k));
        turn ^= 1;
        k += 1;
    }
    (folded[0][0] + folded[1][0]) + (folded[0][1] + folded[1][1])
}

pub fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn distance(a: &[f64], b: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(a.iter().zip(b).map(|(p, q)| p - q));
    norm(scratch)
}

#[inline]
pub(crate) fn matvec_entry(row: &[f64], z: &[f64], rows: usize) -> f64 {
    if rows == 1 {
        dot(row, z)
    } else if rows * row.len() >= 1024 {
        wide(row, z)
    } else {
        narrow(row, z)
    }
}

fn wide(x: &[f64], y: &[f64]) -> f64 {
    #[inline(always)]
    fn feed(sum: &mut [f64; 8], a: &[f64; 8], b: &[f64; 8]) {
        for j in 0..8 {
            sum[j] = fmadd(a[j], b[j], sum[j]);
        }
    }
    let mut sums = [[0f64; 8]; 4];
    let ((rounds_x, rest_x), (rounds_y, rest_y)) = (x.as_chunks::<32>(), y.as_chunks::<32>());
    for (a, b) in rounds_x.iter().zip(rounds_y) {
        let ((a, _), (b, _)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
        for lane in 0..4 {
            feed(&mut sums[lane], &a[lane], &b[lane]);
        }
    }
    let ((blocks_x, tail_x), (blocks_y, tail_y)) = (rest_x.as_chunks::<8>(), rest_y.as_chunks::<8>());
    for (lane, (a, b)) in blocks_x.iter().zip(blocks_y).enumerate() {
        feed(&mut sums[lane], a, b);
    }
    if !tail_x.is_empty() {
        let (mut a, mut b) = ([0f64; 8], [0f64; 8]);
        a[..tail_x.len()].copy_from_slice(tail_x);
        b[..tail_y.len()].copy_from_slice(tail_y);
        feed(&mut sums[blocks_x.len()], &a, &b);
    }
    let lane = |j: usize| (sums[0][j] + sums[2][j]) + (sums[1][j] + sums[3][j]);
    let half = |j: usize| lane(j) + lane(j + 4);
    ((half(0) + half(1)) + half(2)) + half(3)
}

fn narrow(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let pairs = n / 2;
    let fused = if n.is_multiple_of(2) { pairs.saturating_sub(1) } else { pairs };
    let (mut even, mut odd) = (0., 0.);
    for k in 0..fused {
        even = fmadd(x[2 * k], y[2 * k], even);
        odd = fmadd(x[2 * k + 1], y[2 * k + 1], odd);
    }
    if !n.is_multiple_of(2) {
        odd += x[n - 1] * y[n - 1];
    } else if pairs > 0 {
        even += x[n - 2] * y[n - 2];
        odd += x[n - 1] * y[n - 1];
    }
    even + odd
}

pub(crate) fn row_product(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut sum = [0f64; 2];
    let ((blocks_x, tail_x), (blocks_y, tail_y)) = (x.as_chunks::<8>(), y.as_chunks::<8>());
    for (a, b) in blocks_x.iter().zip(blocks_y) {
        for pair in [3, 2, 1, 0] {
            sum[0] = fmadd(a[2 * pair], b[2 * pair], sum[0]);
            sum[1] = fmadd(a[2 * pair + 1], b[2 * pair + 1], sum[1]);
        }
    }
    for (a, b) in tail_x.chunks(2).zip(tail_y.chunks(2)) {
        sum[0] = fmadd(a[0], b[0], sum[0]);
        sum[1] = if a.len() == 2 { fmadd(a[1], b[1], sum[1]) } else { sum[1] + 0. };
    }
    sum[0] + sum[1]
}

pub(crate) fn linspace_indices(n: usize, count: usize) -> Vec<usize> {
    let step = (n - 1) as f64 / (count - 1) as f64;
    let mut out: Vec<usize> = (0..count).map(|i| (i as f64 * step) as usize).collect();
    out[count - 1] = n - 1;
    out
}

pub(crate) fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let length = ((stop - start) / step).ceil();
    if !(length > 0.) {
        return Vec::new();
    }
    let second = start + step;
    let delta = second - start;
    (0..length as usize)
        .map(|i| match i {
            0 => start,
            1 => second,
            _ => fmadd(i as f64, delta, start),
        })
        .collect()
}

pub(crate) fn geomspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let (lo, hi) = (start.log10(), stop.log10());
    let step = (hi - lo) / (count - 1) as f64;
    let mut out: Vec<f64> = (0..count).map(|i| libm::pow(10., i as f64 * step + lo)).collect();
    out[0] = start;
    out[count - 1] = stop;
    out
}

#[inline(never)]
pub fn sin(x: f64) -> f64 {
    x.sin()
}

#[inline(never)]
pub fn cos(x: f64) -> f64 {
    x.cos()
}

#[inline]
pub fn tanh(x: f64) -> f64 {
    libm::np_tanh(x)
}

#[inline]
pub(crate) fn asinh(x: f64) -> f64 {
    libm::asinh(x)
}

#[inline]
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

pub fn power_scalar(x: &mut [f64], p: f64) {
    if p == 2. {
        x.iter_mut().for_each(|v| *v *= *v);
    } else if p == 0.5 {
        x.iter_mut().for_each(|v| *v = v.sqrt());
    } else if p == -1. {
        x.iter_mut().for_each(|v| *v = 1. / *v);
    } else if p == 0. {
        x.fill(1.);
    } else if p != 1. {
        x.iter_mut().for_each(|v| *v = pow(*v, p));
    }
}

#[inline]
pub(crate) fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
pub(crate) fn copysign(magnitude: f64, sign: f64) -> f64 {
    magnitude.copysign(sign)
}
