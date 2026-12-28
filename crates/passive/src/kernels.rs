const STEP: usize = 8;
const HALF: usize = 4;

#[inline(always)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

fn total<const N: usize>(mut lanes: [f64; N]) -> f64 {
    let mut width = N;
    while width > 1 {
        width /= 2;
        for k in 0..width {
            lanes[k] += lanes[k + width];
        }
    }
    lanes[0]
}

#[inline(always)]
fn chunked<'a, const G: usize, const N: usize>(v: &[&'a [f64]; G], count: usize) -> ([&'a [[f64; N]]; G], [&'a [f64]; G]) {
    let split = v.map(|side| side.as_chunks::<N>());
    (split.map(|(blocks, _)| &blocks[..count]), split.map(|(_, tail)| tail))
}

#[inline(always)]
pub(crate) fn dots<const G: usize>(v: &[&[f64]; G], a: &[f64]) -> [f64; G] {
    let (blocks, tail) = a.as_chunks::<STEP>();
    let (sides, tails) = chunked::<G, STEP>(v, blocks.len());
    let mut acc = [[0f64; STEP]; G];
    for (b, x) in blocks.iter().enumerate() {
        for i in 0..G {
            let y = &sides[i][b];
            for k in 0..STEP {
                acc[i][k] = fused(x[k], y[k], acc[i][k]);
            }
        }
    }
    let mut out = [0f64; G];
    for i in 0..G {
        out[i] = tail.iter().zip(tails[i]).fold(total(acc[i]), |s, (x, y)| fused(*x, *y, s));
    }
    out
}

#[inline(always)]
pub(crate) fn add<const G: usize>(v: &[&[f64]; G], w: [f64; G], a: &mut [f64]) {
    let (blocks, tail) = a.as_chunks_mut::<STEP>();
    let (sides, tails) = chunked::<G, STEP>(v, blocks.len());
    for (b, x) in blocks.iter_mut().enumerate() {
        let mut t = *x;
        for i in 0..G {
            let y = &sides[i][b];
            for k in 0..STEP {
                t[k] = fused(w[i], y[k], t[k]);
            }
        }
        *x = t;
    }
    for (k, x) in tail.iter_mut().enumerate() {
        for i in 0..G {
            *x = fused(w[i], tails[i][k], *x);
        }
    }
}

#[inline(always)]
pub(crate) fn dots_pair<const G: usize>(v: &[&[f64]; G], a: [&[f64]; 2]) -> [[f64; G]; 2] {
    let count = a[0].len() / HALF;
    let (targets, ends) = chunked::<2, HALF>(&a, count);
    let (sides, tails) = chunked::<G, HALF>(v, count);
    let mut acc = [[[0f64; HALF]; G]; 2];
    for b in 0..count {
        let x = [targets[0][b], targets[1][b]];
        for i in 0..G {
            let y = &sides[i][b];
            for k in 0..HALF {
                acc[0][i][k] = fused(x[0][k], y[k], acc[0][i][k]);
                acc[1][i][k] = fused(x[1][k], y[k], acc[1][i][k]);
            }
        }
    }
    let mut out = [[0f64; G]; 2];
    for t in 0..2 {
        for i in 0..G {
            out[t][i] = ends[t].iter().zip(tails[i]).fold(total(acc[t][i]), |s, (x, y)| fused(*x, *y, s));
        }
    }
    out
}

#[inline(always)]
pub(crate) fn add_pair<const G: usize>(v: &[&[f64]; G], w: [[f64; G]; 2], a0: &mut [f64], a1: &mut [f64]) {
    let (blocks0, tail0) = a0.as_chunks_mut::<HALF>();
    let (blocks1, tail1) = a1.as_chunks_mut::<HALF>();
    let count = blocks0.len();
    let blocks1 = &mut blocks1[..count];
    let (sides, tails) = chunked::<G, HALF>(v, count);
    for b in 0..count {
        let (mut t0, mut t1) = (blocks0[b], blocks1[b]);
        for i in 0..G {
            let y = &sides[i][b];
            for k in 0..HALF {
                t0[k] = fused(w[0][i], y[k], t0[k]);
                t1[k] = fused(w[1][i], y[k], t1[k]);
            }
        }
        blocks0[b] = t0;
        blocks1[b] = t1;
    }
    for (k, (x0, x1)) in tail0.iter_mut().zip(tail1.iter_mut()).enumerate() {
        for i in 0..G {
            *x0 = fused(w[0][i], tails[i][k], *x0);
            *x1 = fused(w[1][i], tails[i][k], *x1);
        }
    }
}

#[inline(always)]
pub(crate) fn add_measured<const G: usize>(v: &[&[f64]; G], w: [f64; G], a: &mut [f64], skip: usize) -> (f64, [f64; G]) {
    let lead = STEP.min(a.len());
    let (head, body) = a.split_at_mut(lead);
    let mut square = 0.;
    let mut along = [0f64; G];
    for (k, x) in head.iter_mut().enumerate() {
        for i in 0..G {
            *x = fused(w[i], v[i][k], *x);
        }
        if k >= skip {
            square = fused(*x, *x, square);
            for i in 0..G {
                along[i] = fused(*x, v[i][k], along[i]);
            }
        }
    }
    let rest = v.map(|side| &side[lead..]);
    let (blocks, tail) = body.as_chunks_mut::<STEP>();
    let (sides, tails) = chunked::<G, STEP>(&rest, blocks.len());
    let mut squares = [0f64; STEP];
    let mut lanes = [[0f64; STEP]; G];
    for (b, x) in blocks.iter_mut().enumerate() {
        let mut t = *x;
        for i in 0..G {
            let y = &sides[i][b];
            for k in 0..STEP {
                t[k] = fused(w[i], y[k], t[k]);
            }
        }
        *x = t;
        for k in 0..STEP {
            squares[k] = fused(t[k], t[k], squares[k]);
        }
        for i in 0..G {
            let y = &sides[i][b];
            for k in 0..STEP {
                lanes[i][k] = fused(t[k], y[k], lanes[i][k]);
            }
        }
    }
    square += total(squares);
    for i in 0..G {
        along[i] += total(lanes[i]);
    }
    for (k, x) in tail.iter_mut().enumerate() {
        for i in 0..G {
            *x = fused(w[i], tails[i][k], *x);
        }
        square = fused(*x, *x, square);
        for i in 0..G {
            along[i] = fused(*x, tails[i][k], along[i]);
        }
    }
    (square, along)
}

pub(crate) fn peak(v: &[f64]) -> Option<f64> {
    let (blocks, tail) = v.as_chunks::<STEP>();
    let mut top = [0f64; STEP];
    let mut wrong = [0f64; STEP];
    for x in blocks {
        for k in 0..STEP {
            top[k] = top[k].max(x[k].abs());
            wrong[k] += x[k] * 0.;
        }
    }
    let (mut most, mut bad) = (0f64, total(wrong));
    for x in top.iter().chain(tail) {
        most = most.max(x.abs());
        bad += x * 0.;
    }
    (bad == 0.).then_some(most)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize, phase: f64) -> Vec<f64> {
        (0..n).map(|i| (i as f64 * 0.7 + phase).sin()).collect()
    }

    #[test]
    fn fused_passes_match_plain_loops() {
        for n in [0, 1, 5, 8, 13, 16, 37] {
            let v: Vec<Vec<f64>> = (0..3).map(|i| wave(n, i as f64)).collect();
            let vs = [&v[0][..], &v[1][..], &v[2][..]];
            let (a, b) = (wave(n, 5.), wave(n, 9.));
            let plain = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
            let d = dots(&vs, &a);
            let pair = dots_pair(&vs, [&a, &b]);
            for i in 0..3 {
                assert!((d[i] - plain(&v[i], &a)).abs() < 1e-13);
                assert!((pair[0][i] - d[i]).abs() < 1e-13 && (pair[1][i] - plain(&v[i], &b)).abs() < 1e-13);
            }
            let w = [0.5, -2., 0.25];
            let expected = |x: &[f64]| (0..n).map(|r| x[r] + (0..3).map(|i| w[i] * v[i][r]).sum::<f64>()).collect::<Vec<f64>>();
            let (mut p, mut q, mut m) = (a.clone(), b.clone(), a.clone());
            add(&vs, w, &mut p);
            let (mut p2, mut q2) = (a.clone(), b.clone());
            add_pair(&vs, [w, w], &mut p2, &mut q2);
            add(&vs, w, &mut q);
            let skip = 3.min(n);
            let (square, along) = add_measured(&vs, w, &mut m, skip);
            for r in 0..n {
                assert!((p[r] - expected(&a)[r]).abs() < 1e-13 && (p2[r] - p[r]).abs() < 1e-13 && (q2[r] - q[r]).abs() < 1e-13 && (m[r] - p[r]).abs() < 1e-13);
            }
            assert!((square - plain(&p[skip..], &p[skip..])).abs() < 1e-12);
            for i in 0..3 {
                assert!((along[i] - plain(&p[skip..], &v[i][skip..])).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn peak_sees_every_entry() {
        let mut v = wave(29, 0.);
        v[17] = -3.5;
        assert_eq!(peak(&v), Some(3.5));
        v[28] = 7.;
        assert_eq!(peak(&v), Some(7.));
        assert_eq!(peak(&[]), Some(0.));
        for (at, bad) in [(3, f64::NAN), (28, f64::INFINITY), (11, f64::NEG_INFINITY)] {
            let mut w = v.clone();
            w[at] = bad;
            assert_eq!(peak(&w), None);
        }
    }
}
