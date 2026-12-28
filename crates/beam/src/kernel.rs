use eqfind_core::linalg::dot;

const ROWS: usize = 8;

type Pair = [f64; 2];

#[inline(always)]
fn fused(x: &Pair, w: &Pair, acc: Pair) -> Pair {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        [x[0].mul_add(w[0], acc[0]), x[1].mul_add(w[1], acc[1])]
    } else {
        [x[0] * w[0] + acc[0], x[1] * w[1] + acc[1]]
    }
}

#[inline(always)]
fn block<const Q: usize>(rows: [&[f64]; ROWS], vecs: [&[f64]; Q], n: usize) -> [[f64; Q]; ROWS] {
    let half = n / 2;
    let r: [&[Pair]; ROWS] = rows.map(|row| &row[..n].as_chunks::<2>().0[..half]);
    let v: [&[Pair]; Q] = vecs.map(|vec| &vec[..n].as_chunks::<2>().0[..half]);
    let mut acc = [[[0f64; 2]; Q]; ROWS];
    for i in 0..half {
        for a in 0..ROWS {
            let x = &r[a][i];
            for b in 0..Q {
                acc[a][b] = fused(x, &v[b][i], acc[a][b]);
            }
        }
    }
    let mut out = [[0f64; Q]; ROWS];
    for a in 0..ROWS {
        for b in 0..Q {
            out[a][b] = acc[a][b][0] + acc[a][b][1];
            if n % 2 == 1 {
                out[a][b] += rows[a][n - 1] * vecs[b][n - 1];
            }
        }
    }
    out
}

pub(crate) fn dots(rows: &[&[f64]], vecs: &[&[f64]], out: &mut [f64]) {
    let q = vecs.len();
    assert_eq!(out.len(), rows.len() * q, "one product per row and vector");
    if q == 0 || rows.is_empty() {
        return;
    }
    let n = vecs[0].len();
    for (group, slots) in rows.chunks(ROWS).zip(out.chunks_mut(ROWS * q)) {
        let eight: [&[f64]; ROWS] = std::array::from_fn(|a| group[a.min(group.len() - 1)]);
        let mut at = 0;
        while at + 2 <= q {
            let o = block::<2>(eight, [vecs[at], vecs[at + 1]], n);
            for a in 0..group.len() {
                slots[a * q + at..a * q + at + 2].copy_from_slice(&o[a]);
            }
            at += 2;
        }
        if at < q {
            let o = block::<1>(eight, [vecs[at]], n);
            for a in 0..group.len() {
                slots[a * q + at] = o[a][0];
            }
        }
    }
}

pub(crate) fn length(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[inline(always)]
fn lowered(x: f64, w: f64, r: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { (-w).mul_add(r, x) } else { x - w * r }
}

pub(crate) fn subtract(v: &mut [f64], weights: &[f64], rows: &[&[f64]]) {
    let n = v.len();
    let (octets, rest) = weights.as_chunks::<8>();
    for (w, group) in octets.iter().zip(rows.as_chunks::<8>().0) {
        let r: [&[f64]; 8] = group.map(|row| &row[..n]);
        for (i, x) in v.iter_mut().enumerate() {
            let mut left = *x;
            for j in 0..8 {
                left = lowered(left, w[j], r[j][i]);
            }
            *x = left;
        }
    }
    for (w, row) in rest.iter().zip(&rows[octets.len() * 8..]) {
        for (x, r) in v.iter_mut().zip(&row[..n]) {
            *x = lowered(*x, *w, *r);
        }
    }
}

pub(crate) fn reject(v: &mut [f64], rows: &[&[f64]]) -> Vec<f64> {
    let mut weights = vec![0.; rows.len()];
    dots(rows, &[v], &mut weights);
    subtract(v, &weights, rows);
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    #[test]
    fn products_match_plain_sums_for_every_grouping() {
        for n in [1, 2, 7, 33, 160] {
            let data = noise(11 * n, 3);
            let rows: Vec<&[f64]> = data.chunks_exact(n).collect();
            let probes = noise(7 * n, 5);
            for q in 1..=7 {
                let vecs: Vec<&[f64]> = probes.chunks_exact(n).take(q).collect();
                let mut out = vec![0.; rows.len() * q];
                dots(&rows, &vecs, &mut out);
                for (i, row) in rows.iter().enumerate() {
                    for (j, vec) in vecs.iter().enumerate() {
                        let plain: f64 = row.iter().zip(*vec).map(|(a, b)| a * b).sum();
                        assert!((out[i * q + j] - plain).abs() <= 1e-13, "n = {n}, q = {q}");
                    }
                }
            }
        }
    }

    #[test]
    fn equal_rows_tie_exactly_wherever_they_sit() {
        let n = 37;
        let row = noise(n, 9);
        let other = noise(n, 11);
        let probe = noise(n, 13);
        for count in 1..=9 {
            for at in 0..count {
                let rows: Vec<&[f64]> = (0..count).map(|i| if i == at { &row[..] } else { &other[..] }).collect();
                let mut out = vec![0.; count];
                dots(&rows, &[&probe], &mut out);
                let alone = {
                    let mut one = [0.];
                    dots(&[&row], &[&probe], &mut one);
                    one[0]
                };
                assert_eq!(out[at].to_bits(), alone.to_bits());
            }
        }
    }

    #[test]
    fn rejection_leaves_nothing_inside_the_span() {
        let n = 24;
        let mut basis = vec![vec![0.; n]; 3];
        for (j, b) in basis.iter_mut().enumerate() {
            b[j] = 1.;
        }
        let rows: Vec<&[f64]> = basis.iter().map(Vec::as_slice).collect();
        let mut v = noise(n, 21);
        let head = v[..3].to_vec();
        let weights = reject(&mut v, &rows);
        assert_eq!(weights, head);
        assert!(v[..3].iter().all(|x| *x == 0.));
    }
}
