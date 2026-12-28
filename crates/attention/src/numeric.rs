#[inline(always)]
pub(crate) fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub(crate) fn fmadd32(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

macro_rules! pairwise {
    ($name:ident, $t:ty) => {
        pub(crate) fn $name(v: &[$t]) -> $t {
            let n = v.len();
            if n < 8 {
                let mut acc: $t = -0.0;
                for &x in v {
                    acc += x;
                }
                return acc;
            }
            if n <= 128 {
                let (blocks, rest) = v.as_chunks::<8>();
                let mut r = blocks[0];
                for block in &blocks[1..] {
                    for l in 0..8 {
                        r[l] += block[l];
                    }
                }
                let mut acc = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                for &x in rest {
                    acc += x;
                }
                return acc;
            }
            let mut half = n / 2;
            half -= half % 8;
            $name(&v[..half]) + $name(&v[half..])
        }
    };
}

pairwise!(pairwise_sum, f64);
pairwise!(pairwise_sum32, f32);

pub(crate) fn mean(v: &[f64]) -> f64 {
    pairwise_sum(v) / v.len() as f64
}

pub(crate) fn norm(v: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(v.iter().map(|x| x * x));
    pairwise_sum(scratch).sqrt()
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (xs, x_rest) = a.as_chunks::<16>();
    let (ys, y_rest) = b[..a.len()].as_chunks::<16>();
    let mut acc = [0f64; 16];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..16 {
            acc[l] = fmadd(x[l], y[l], acc[l]);
        }
    }
    let mut total = fold16(&acc);
    for (&x, &y) in x_rest.iter().zip(y_rest) {
        total = fmadd(x, y, total);
    }
    total
}

pub(crate) fn product_sum(a: &[f64], b: &[f64], out: &mut [f64]) -> f64 {
    let (xs, x_rest) = a.as_chunks::<16>();
    let (ys, y_rest) = b[..a.len()].as_chunks::<16>();
    let (os, o_rest) = out[..a.len()].as_chunks_mut::<16>();
    let mut acc = [0f64; 16];
    for ((x, y), o) in xs.iter().zip(ys).zip(os) {
        for l in 0..16 {
            o[l] = x[l] * y[l];
            acc[l] += o[l];
        }
    }
    let mut total = fold16(&acc);
    for ((&x, &y), o) in x_rest.iter().zip(y_rest).zip(o_rest) {
        *o = x * y;
        total += *o;
    }
    total
}

fn fold16(acc: &[f64; 16]) -> f64 {
    let mut half = [0f64; 8];
    for l in 0..8 {
        half[l] = acc[l] + acc[l + 8];
    }
    ((half[0] + half[4]) + (half[2] + half[6])) + ((half[1] + half[5]) + (half[3] + half[7]))
}

const LOG2_E: f64 = std::f64::consts::LOG2_E;
const LN_2: f64 = std::f64::consts::LN_2;

#[inline(always)]
pub(crate) fn exp32(x: f32) -> f32 {
    let z = (x as f64).clamp(-104., 89.);
    let k = (z * LOG2_E).round_ties_even();
    let r = fmadd(-k, LN_2, z);
    let mut p = 1. / 362880.;
    for c in [1. / 40320., 1. / 5040., 1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        p = fmadd(p, r, c);
    }
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    let y = (p * scale) as f32;
    if x.is_nan() { x } else { y }
}

#[inline(always)]
pub(crate) fn exp32_ulp(x: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN_2_HIGH: f32 = 0.693_145_75;
    const LN_2_LOW: f32 = 1.428_606_8e-6;
    let z = x.clamp(-104., 89.);
    let k = (z * LOG2_E).round_ties_even();
    let r = fmadd32(k, -LN_2_LOW, fmadd32(k, -LN_2_HIGH, z));
    let mut q = 0.000_198_527_62;
    for c in [0.001_393_043_6, 0.008_333_361, 0.041_666_485, 0.166_666_67, 0.5] {
        q = fmadd32(q, r, c);
    }
    let p = fmadd32(r * r, q, r) + 1.;
    let k = k as i32;
    let half = k >> 1;
    let power = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
    let y = p * power(half) * power(k - half);
    if x.is_nan() { x } else { y }
}

pub(crate) fn softmax32(v: &mut [f32]) {
    let peak = v.iter().fold(f32::NEG_INFINITY, |m, &x| if x > m || x.is_nan() { x } else { m });
    for x in v.iter_mut() {
        *x = exp32(*x - peak);
    }
    let total = pairwise_sum32(v);
    for x in v.iter_mut() {
        *x /= total;
    }
}

#[inline(always)]
fn less(a: f32, b: f32) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

pub(crate) fn argsort32(v: &[f32]) -> Vec<usize> {
    let n = v.len();
    let mut order: Vec<usize> = (0..n).collect();
    if n < 2 {
        return order;
    }
    let mut stack: Vec<(usize, usize, i32)> = Vec::new();
    let (mut lo, mut hi) = (0usize, n - 1);
    let mut depth = 2 * (usize::BITS - 1 - n.leading_zeros()) as i32;
    loop {
        if depth < 0 {
            heapsort(v, &mut order[lo..=hi]);
        } else {
            while hi - lo > 16 {
                let mid = lo + ((hi - lo) >> 1);
                if less(v[order[mid]], v[order[lo]]) {
                    order.swap(mid, lo);
                }
                if less(v[order[hi]], v[order[mid]]) {
                    order.swap(hi, mid);
                }
                if less(v[order[mid]], v[order[lo]]) {
                    order.swap(mid, lo);
                }
                let pivot = v[order[mid]];
                let (mut i, mut j) = (lo, hi - 1);
                order.swap(mid, j);
                loop {
                    i += 1;
                    while less(v[order[i]], pivot) {
                        i += 1;
                    }
                    j -= 1;
                    while less(pivot, v[order[j]]) {
                        j -= 1;
                    }
                    if i >= j {
                        break;
                    }
                    order.swap(i, j);
                }
                order.swap(i, hi - 1);
                depth -= 1;
                if i - lo < hi - i {
                    stack.push((i + 1, hi, depth));
                    hi = i - 1;
                } else {
                    stack.push((lo, i - 1, depth));
                    lo = i + 1;
                }
            }
            for i in lo + 1..=hi {
                let index = order[i];
                let key = v[index];
                let mut j = i;
                while j > lo && less(key, v[order[j - 1]]) {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = index;
            }
        }
        match stack.pop() {
            Some((l, h, d)) => (lo, hi, depth) = (l, h, d),
            None => return order,
        }
    }
}

fn heapsort(v: &[f32], order: &mut [usize]) {
    let n = order.len();
    let at = |order: &[usize], i: usize| v[order[i - 1]];
    let sift = |order: &mut [usize], mut i: usize, n: usize, index: usize| {
        let mut j = i << 1;
        while j <= n {
            if j < n && less(at(order, j), at(order, j + 1)) {
                j += 1;
            }
            if less(v[index], at(order, j)) {
                order[i - 1] = order[j - 1];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        order[i - 1] = index;
    };
    for l in (1..=n >> 1).rev() {
        let index = order[l - 1];
        sift(order, l, n, index);
    }
    for m in (2..=n).rev() {
        let index = order[m - 1];
        order[m - 1] = order[0];
        sift(order, 1, m - 1, index);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NotConverged;

const EPS: f64 = f64::EPSILON * 0.5;
const SAFMIN: f64 = f64::MIN_POSITIVE;

fn lapy2(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if y.is_nan() {
        return y;
    }
    let (w, z) = (x.abs().max(y.abs()), x.abs().min(y.abs()));
    if z == 0. || w > f64::MAX { w } else { w * (1. + (z / w) * (z / w)).sqrt() }
}

fn lae2(a: f64, b: f64, c: f64) -> (f64, f64) {
    let sm = a + c;
    let adf = (a - c).abs();
    let ab = (b + b).abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab {
        adf * (1. + (ab / adf) * (ab / adf)).sqrt()
    } else if adf < ab {
        ab * (1. + (adf / ab) * (adf / ab)).sqrt()
    } else {
        ab * std::f64::consts::SQRT_2
    };
    if sm < 0. {
        let rt1 = 0.5 * (sm - rt);
        (rt1, fmadd(acmx / rt1, acmn, -((b / rt1) * b)))
    } else if sm > 0. {
        let rt1 = 0.5 * (sm + rt);
        (rt1, fmadd(acmx / rt1, acmn, -((b / rt1) * b)))
    } else {
        (0.5 * rt, -0.5 * rt)
    }
}

fn tridiagonalize(a: &mut [[f64; 4]; 4], n: usize) -> ([f64; 4], [f64; 4]) {
    let tiny = SAFMIN / EPS;
    let (mut d, mut e) = ([0.; 4], [0.; 4]);
    for i in 0..n - 1 {
        let m = n - i - 1;
        let below = |a: &[[f64; 4]; 4]| (i + 2..n).fold(0., |sum, r| sum + a[r][i] * a[r][i]).sqrt();
        let mut alpha = a[i + 1][i];
        let mut tau = 0.;
        let mut beta = alpha;
        let mut xnorm = below(a);
        if xnorm != 0. {
            beta = -lapy2(alpha, xnorm).copysign(alpha);
            let mut rescaled = 0;
            if beta.abs() < tiny {
                loop {
                    rescaled += 1;
                    for row in a.iter_mut().take(n).skip(i + 2) {
                        row[i] *= 1. / tiny;
                    }
                    beta *= 1. / tiny;
                    alpha *= 1. / tiny;
                    if !(beta.abs() < tiny && rescaled < 20) {
                        break;
                    }
                }
                xnorm = below(a);
                beta = -lapy2(alpha, xnorm).copysign(alpha);
            }
            tau = (beta - alpha) / beta;
            let factor = 1. / (alpha - beta);
            for row in a.iter_mut().take(n).skip(i + 2) {
                row[i] *= factor;
            }
            for _ in 0..rescaled {
                beta *= tiny;
            }
        }
        e[i] = beta;
        if tau != 0. {
            let mut v = [0.; 4];
            v[0] = 1.;
            for k in 1..m {
                v[k] = a[i + 1 + k][i];
            }
            let mut x = [0.; 4];
            for (r, xr) in x.iter_mut().enumerate().take(m) {
                let mut sum = 0.;
                for (c, &vc) in v.iter().enumerate().take(m) {
                    let entry = if r >= c { a[i + 1 + r][i + 1 + c] } else { a[i + 1 + c][i + 1 + r] };
                    sum = fmadd(entry, vc, sum);
                }
                *xr = tau * sum;
            }
            let mut dot = 0.;
            for k in 0..m {
                dot += x[k] * v[k];
            }
            let half = -0.5 * tau * dot;
            for k in 0..m {
                x[k] = fmadd(half, v[k], x[k]);
            }
            for c in 0..m {
                let (t1, t2) = (-x[c], -v[c]);
                for r in c..m {
                    let entry = &mut a[i + 1 + r][i + 1 + c];
                    *entry = fmadd(x[r], t2, fmadd(v[r], t1, *entry));
                }
            }
        }
        d[i] = a[i][i];
    }
    d[n - 1] = a[n - 1][n - 1];
    (d, e)
}

fn sterf(d: &mut [f64; 4], e: &mut [f64; 4], n: usize) -> Result<(), NotConverged> {
    if n <= 1 {
        return Ok(());
    }
    let eps2 = EPS * EPS;
    let ssfmax = (1. / SAFMIN).sqrt() / 3.;
    let ssfmin = SAFMIN.sqrt() / eps2;
    let budget = 30 * n;
    let mut spent = 0;
    let mut l1 = 0;
    while l1 < n {
        if l1 > 0 {
            e[l1 - 1] = 0.;
        }
        let mut m = n - 1;
        for i in l1..n - 1 {
            if e[i].abs() <= (d[i].abs().sqrt() * d[i + 1].abs().sqrt()) * EPS {
                e[i] = 0.;
                m = i;
                break;
            }
        }
        let (first, last) = (l1, m);
        l1 = m + 1;
        if last == first {
            continue;
        }
        let mut anorm = 0f64;
        for item in &d[first..=last] {
            anorm = if item.abs() > anorm || item.is_nan() { item.abs() } else { anorm };
        }
        for item in e.iter().take(last).skip(first) {
            anorm = if item.abs() > anorm || item.is_nan() { item.abs() } else { anorm };
        }
        if anorm == 0. {
            continue;
        }
        let rescale = if anorm > ssfmax {
            Some(ssfmax)
        } else if anorm < ssfmin {
            Some(ssfmin)
        } else {
            None
        };
        if let Some(target) = rescale {
            let factor = target / anorm;
            for item in d.iter_mut().take(last + 1).skip(first) {
                *item *= factor;
            }
            for item in e.iter_mut().take(last).skip(first) {
                *item *= factor;
            }
        }
        for item in e.iter_mut().take(last).skip(first) {
            *item *= *item;
        }
        let ql = d[last].abs() >= d[first].abs();
        if ql {
            let (mut l, lend) = (first, last);
            'ql: while l <= lend {
                let mut m = lend;
                for i in l..lend {
                    if e[i].abs() <= eps2 * (d[i] * d[i + 1]).abs() {
                        m = i;
                        break;
                    }
                }
                if m < lend {
                    e[m] = 0.;
                }
                let mut p = d[l];
                if m == l {
                    l += 1;
                    continue;
                }
                if m == l + 1 {
                    let (rt1, rt2) = lae2(d[l], e[l].sqrt(), d[l + 1]);
                    d[l] = rt1;
                    d[l + 1] = rt2;
                    e[l] = 0.;
                    l += 2;
                    continue;
                }
                if spent == budget {
                    break 'ql;
                }
                spent += 1;
                let rte = e[l].sqrt();
                let mut sigma = (d[l + 1] - p) / (2. * rte);
                let r = lapy2(sigma, 1.);
                sigma = p - rte / (sigma + r.copysign(sigma));
                let (mut c, mut s) = (1., 0.);
                let mut gamma = d[m] - sigma;
                p = gamma * gamma;
                for i in (l..m).rev() {
                    let bb = e[i];
                    let r = p + bb;
                    if i != m - 1 {
                        e[i + 1] = s * r;
                    }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgam = gamma;
                    let alpha = d[i];
                    gamma = fmadd(c, alpha - sigma, -(s * oldgam));
                    d[i + 1] = oldgam + (alpha - gamma);
                    p = if c != 0. { (gamma * gamma) / c } else { oldc * bb };
                }
                e[l] = s * p;
                d[l] = sigma + gamma;
            }
        } else {
            let (mut l, lend) = (last, first);
            'qr: loop {
                let mut m = lend;
                for i in (lend + 1..=l).rev() {
                    if e[i - 1].abs() <= eps2 * (d[i] * d[i - 1]).abs() {
                        m = i;
                        break;
                    }
                }
                if m > lend {
                    e[m - 1] = 0.;
                }
                let mut p = d[l];
                if m == l {
                    if l == lend {
                        break;
                    }
                    l -= 1;
                    continue;
                }
                if m + 1 == l {
                    let (rt1, rt2) = lae2(d[l], e[l - 1].sqrt(), d[l - 1]);
                    d[l] = rt1;
                    d[l - 1] = rt2;
                    e[l - 1] = 0.;
                    if l < lend + 2 {
                        break;
                    }
                    l -= 2;
                    continue;
                }
                if spent == budget {
                    break 'qr;
                }
                spent += 1;
                let rte = e[l - 1].sqrt();
                let mut sigma = (d[l - 1] - p) / (2. * rte);
                let r = lapy2(sigma, 1.);
                sigma = p - rte / (sigma + r.copysign(sigma));
                let (mut c, mut s) = (1., 0.);
                let mut gamma = d[m] - sigma;
                p = gamma * gamma;
                for i in m..l {
                    let bb = e[i];
                    let r = p + bb;
                    if i != m {
                        e[i - 1] = s * r;
                    }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgam = gamma;
                    let alpha = d[i + 1];
                    gamma = fmadd(c, alpha - sigma, -(s * oldgam));
                    d[i] = oldgam + (alpha - gamma);
                    p = if c != 0. { (gamma * gamma) / c } else { oldc * bb };
                }
                e[l - 1] = s * p;
                d[l] = sigma + gamma;
            }
        }
        if let Some(target) = rescale {
            let factor = anorm / target;
            for item in d.iter_mut().take(last + 1).skip(first) {
                *item *= factor;
            }
        }
        if spent >= budget {
            return if e[..n - 1].iter().any(|&x| x != 0.) { Err(NotConverged) } else { Ok(()) };
        }
    }
    for i in 1..n {
        let mut j = i;
        while j > 0 && d[j - 1] > d[j] {
            d.swap(j - 1, j);
            j -= 1;
        }
    }
    Ok(())
}

pub(crate) fn eigvalsh(a: &mut [[f64; 4]; 4], n: usize) -> Result<[f64; 4], NotConverged> {
    if n == 1 {
        return Ok([a[0][0], 0., 0., 0.]);
    }
    let rmin = (SAFMIN / f64::EPSILON).sqrt();
    let rmax = (f64::EPSILON / SAFMIN).sqrt();
    let mut anorm = 0f64;
    for (i, row) in a.iter().enumerate().take(n) {
        for &x in &row[..=i] {
            anorm = if x.abs() > anorm || x.is_nan() { x.abs() } else { anorm };
        }
    }
    let sigma = if anorm > 0. && anorm < rmin {
        rmin / anorm
    } else if anorm > rmax {
        rmax / anorm
    } else {
        1.
    };
    if sigma != 1. {
        for (i, row) in a.iter_mut().enumerate().take(n) {
            for x in &mut row[..=i] {
                *x *= sigma;
            }
        }
    }
    let (mut d, mut e) = tridiagonalize(a, n);
    sterf(&mut d, &mut e, n)?;
    if sigma != 1. {
        for x in &mut d[..n] {
            *x *= 1. / sigma;
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp32_is_faithfully_rounded() {
        let mut worst = 0f64;
        let mut x = -110f32;
        while x < 92. {
            let exact = (x as f64).exp();
            let got = exp32(x);
            if exact as f32 != got {
                let ulp = (f32::from_bits(got.to_bits() + 1) - got) as f64;
                worst = worst.max(((got as f64) - exact).abs() / ulp);
            }
            x += 0.000_731;
        }
        assert!(worst < 0.5001, "{worst}");
        assert!(exp32(f32::NAN).is_nan());
        assert_eq!(exp32(f32::NEG_INFINITY), 0.);
        assert_eq!(exp32(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp32(0.), 1.);
    }

    #[test]
    fn exp32_ulp_is_within_one_unit() {
        let mut worst = 0f64;
        let mut x = -87f32;
        while x < 88.7 {
            let exact = (x as f64).exp();
            let got = exp32_ulp(x);
            let nearest = exact as f32;
            let ulp = (f32::from_bits(nearest.to_bits() + 1) - nearest) as f64;
            worst = worst.max(((got as f64) - exact).abs() / ulp);
            x += 0.000_337;
        }
        assert!(worst < 1., "{worst}");
        assert!(exp32_ulp(f32::NAN).is_nan());
        assert_eq!(exp32_ulp(f32::NEG_INFINITY), 0.);
        assert_eq!(exp32_ulp(-104.), 0.);
        assert_eq!(exp32_ulp(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp32_ulp(89.), f32::INFINITY);
        assert_eq!(exp32_ulp(0.), 1.);
        for x in [-88f32, -95., -100., -103.] {
            let exact = (x as f64).exp();
            assert!(((exp32_ulp(x) as f64) - exact).abs() <= 1.5e-45, "{x}");
        }
    }

    #[test]
    fn eigenvalues_of_degenerate_matrices() {
        let mut one = [[2.5, 0., 0., 0.], [0.; 4], [0.; 4], [0.; 4]];
        assert_eq!(eigvalsh(&mut one, 1).unwrap()[0], 2.5);
        let mut zero = [[0.; 4]; 4];
        assert_eq!(eigvalsh(&mut zero, 4).unwrap(), [0.; 4]);
        let mut nan = [[f64::NAN; 4]; 4];
        assert!(eigvalsh(&mut nan, 3).is_err());
        let mut coupled = [[1., 0., 0., 0.], [f64::NAN, 2., 0., 0.], [0.; 4], [0.; 4]];
        assert!(eigvalsh(&mut coupled, 2).unwrap()[..2].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn argsort_orders_and_keeps_ties() {
        let v: Vec<f32> = (0..200).map(|i| ((i * 37) % 23) as f32).collect();
        let order = argsort32(&v);
        assert!(order.windows(2).all(|p| v[p[0]] <= v[p[1]]));
        let mut seen = order.clone();
        seen.sort_unstable();
        assert!(seen.iter().copied().eq(0..200));
        let small = [1f32, 0., 1., 0., f32::NAN, 0.];
        assert_eq!(argsort32(&small), vec![1, 3, 5, 0, 2, 4]);
    }
}
