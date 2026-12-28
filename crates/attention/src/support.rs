use eqfind_core::linalg::LinAlgError;

use crate::numeric::fmadd;

const PANEL: usize = 24;

#[inline(always)]
fn quad<'a>(done: &'a [f64], n: usize, k: usize, column: &mut [f64]) -> ([&'a [f64]; 4], [f64; 4]) {
    let (l0, tail) = done[k * n..(k + 4) * n].split_at(n);
    let (l1, tail) = tail.split_at(n);
    let (l2, l3) = tail.split_at(n);
    let u0 = column[k];
    column[k + 1] = fmadd(-l0[k + 1], u0, column[k + 1]);
    let u1 = column[k + 1];
    column[k + 2] = fmadd(-l1[k + 2], u1, fmadd(-l0[k + 2], u0, column[k + 2]));
    let u2 = column[k + 2];
    column[k + 3] = fmadd(-l2[k + 3], u2, fmadd(-l1[k + 3], u1, fmadd(-l0[k + 3], u0, column[k + 3])));
    ([l0, l1, l2, l3], [u0, u1, u2, column[k + 3]])
}

#[inline(always)]
fn single(done: &[f64], n: usize, k: usize, column: &mut [f64]) {
    let u = column[k];
    for (x, &l) in column[k + 1..].iter_mut().zip(&done[k * n + k + 1..(k + 1) * n]) {
        *x = fmadd(-l, u, *x);
    }
}

fn eliminate(done: &[f64], n: usize, first: usize, last: usize, x: &mut [f64]) {
    let mut k = first;
    while k + 4 <= last {
        let ([l0, l1, l2, l3], u) = quad(done, n, k, x);
        let below = k + 4;
        let rows = x[below..].iter_mut().zip(&l0[below..]).zip(&l1[below..]).zip(&l2[below..]).zip(&l3[below..]);
        for ((((x, &a0), &a1), &a2), &a3) in rows {
            *x = fmadd(-a3, u[3], fmadd(-a2, u[2], fmadd(-a1, u[1], fmadd(-a0, u[0], *x))));
        }
        k += 4;
    }
    for k in k..last {
        single(done, n, k, x);
    }
}

fn eliminate_pair(done: &[f64], n: usize, first: usize, last: usize, x: &mut [f64], y: &mut [f64]) {
    let mut k = first;
    while k + 4 <= last {
        let ([l0, l1, l2, l3], u) = quad(done, n, k, x);
        let (_, v) = quad(done, n, k, y);
        let below = k + 4;
        let rows = x[below..].iter_mut().zip(y[below..].iter_mut()).zip(&l0[below..]).zip(&l1[below..]).zip(&l2[below..]).zip(&l3[below..]);
        for (((((x, y), &a0), &a1), &a2), &a3) in rows {
            *x = fmadd(-a3, u[3], fmadd(-a2, u[2], fmadd(-a1, u[1], fmadd(-a0, u[0], *x))));
            *y = fmadd(-a3, v[3], fmadd(-a2, v[2], fmadd(-a1, v[1], fmadd(-a0, v[0], *y))));
        }
        k += 4;
    }
    for k in k..last {
        single(done, n, k, x);
        single(done, n, k, y);
    }
}

pub(crate) fn solve(a: &mut [f64], n: usize, b: &mut [f64]) -> Result<(), LinAlgError> {
    assert!(a.len() == n * n && b.len() == n, "system of order {n}");
    let mut pivots = vec![0; n];
    let mut start = 0;
    while start < n {
        let end = (start + PANEL).min(n);
        for j in start..end {
            let (done, rest) = a.split_at_mut(j * n);
            let column = &mut rest[..n];
            eliminate(done, n, start, j, column);
            let mut pivot = j;
            let mut peak = column[j].abs();
            for (i, x) in column.iter().enumerate().skip(j + 1) {
                if x.abs() > peak {
                    peak = x.abs();
                    pivot = i;
                }
            }
            if column[pivot] == 0. {
                return Err(LinAlgError::Singular);
            }
            pivots[j] = pivot;
            if pivot != j {
                for column in a.chunks_exact_mut(n) {
                    column.swap(j, pivot);
                }
            }
            let column = &mut a[j * n..(j + 1) * n];
            let head = column[j];
            if head.abs() >= f64::MIN_POSITIVE {
                let reciprocal = 1. / head;
                for x in &mut column[j + 1..] {
                    *x *= reciprocal;
                }
            } else {
                for x in &mut column[j + 1..] {
                    *x /= head;
                }
            }
        }
        let (done, right) = a.split_at_mut(end * n);
        let mut pairs = right.chunks_exact_mut(2 * n);
        for pair in &mut pairs {
            let (x, y) = pair.split_at_mut(n);
            eliminate_pair(done, n, start, end, x, y);
        }
        let last = pairs.into_remainder();
        if !last.is_empty() {
            eliminate(done, n, start, end, last);
        }
        start = end;
    }
    for (j, &pivot) in pivots.iter().enumerate() {
        b.swap(j, pivot);
    }
    for (k, column) in a.chunks_exact(n).enumerate() {
        let (head, tail) = b.split_at_mut(k + 1);
        let y = head[k];
        for (x, &l) in tail.iter_mut().zip(&column[k + 1..]) {
            *x = fmadd(-l, y, *x);
        }
    }
    for (k, column) in a.chunks_exact(n).enumerate().rev() {
        let (head, tail) = b.split_at_mut(k);
        tail[0] /= column[k];
        let y = tail[0];
        for (x, &u) in head.iter_mut().zip(&column[..k]) {
            *x = fmadd(-u, y, *x);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Mat;
    use eqfind_core::linalg;

    fn sample(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n * n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
            })
            .collect()
    }

    #[test]
    fn solves_linear_systems() {
        for n in [1, 2, 3, 4, 5, 7, 8, 9, 35, 56, 84, 120] {
            let column_major = sample(n, n as u64);
            let b: Vec<f64> = sample(n, 1000 + n as u64)[..n].to_vec();
            let mut factors = column_major.clone();
            let mut x = b.clone();
            solve(&mut factors, n, &mut x).unwrap();
            let rows = Mat::from_fn(n, n, |i, j| column_major[j * n + i]);
            let expected = linalg::solve(&rows, &b).unwrap();
            let scale = expected.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (got, want) in x.iter().zip(&expected) {
                assert!((got - want).abs() <= 1e-9 * scale, "order {n}: {got} for {want}");
            }
            let residual = rows.matvec(&x).iter().zip(&b).fold(0f64, |m, (r, b)| m.max((r - b).abs()));
            assert!(residual <= 1e-10 * scale.max(1.), "order {n}: residual {residual}");
        }
    }

    #[test]
    fn zero_pivot_is_singular() {
        let mut a = vec![1., 2., 2., 4.];
        assert_eq!(solve(&mut a, 2, &mut [1., 1.]), Err(LinAlgError::Singular));
        let mut zero = vec![0.; 9];
        assert_eq!(solve(&mut zero, 3, &mut [1., 2., 3.]), Err(LinAlgError::Singular));
    }
}
