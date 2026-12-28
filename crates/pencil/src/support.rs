use std::cmp::Ordering;

use eqfind_core::Mat;
use eqfind_core::linalg::pairwise_sum;

#[inline(always)]
pub(crate) fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f64; 8];
    let ((xs, x_tail), (ys, y_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..8 {
            acc[l] = fused(x[l], y[l], acc[l]);
        }
    }
    let mut tail = 0.;
    for (x, y) in x_tail.iter().zip(y_tail) {
        tail = fused(*x, *y, tail);
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

#[inline]
pub(crate) fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    for (y, x) in y.iter_mut().zip(x) {
        *y = fused(a, *x, *y);
    }
}

pub(crate) fn combine<'a>(columns: impl IntoIterator<Item = &'a [f64]>, coefficients: &[f64], out: &mut [f64]) {
    out.fill(0.);
    for (j, (column, &c)) in columns.into_iter().zip(coefficients).enumerate() {
        if j == 0 {
            out.iter_mut().zip(column).for_each(|(o, v)| *o = v * c);
        } else {
            axpy(c, column, out);
        }
    }
}

#[inline]
fn less(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

#[inline]
pub(crate) fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[inline]
pub(crate) fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

#[inline]
pub(crate) fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

pub(crate) fn column_norm(col: &[f64]) -> f64 {
    let mut sum = 0.;
    for &v in col {
        sum += v * v;
    }
    sum.sqrt()
}

pub(crate) fn column_norm_pairwise(col: &[f64], squares: &mut Vec<f64>) -> f64 {
    squares.clear();
    squares.extend(col.iter().map(|v| v * v));
    pairwise_sum(squares).sqrt()
}

pub(crate) fn order_statistic(v: &mut [f64], k: usize) -> f64 {
    let (_, kth, _) = v.select_nth_unstable_by(k, |a, b| match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(b).unwrap_or(Ordering::Equal),
        (x, y) => x.cmp(&y),
    });
    *kth
}

pub(crate) fn unique_rows(x: &Mat) -> Vec<usize> {
    let order = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()));
    let compare = |&i: &usize, &j: &usize| x.row(i).iter().zip(x.row(j)).map(|(a, b)| order(a, b)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal);
    let mut rows: Vec<usize> = (0..x.rows()).collect();
    rows.sort_by(compare);
    rows.dedup_by(|later, first| x.row(*later) == x.row(*first));
    rows
}

fn dumb_select(v: &[f64], t: &mut [usize], kth: usize) {
    for i in 0..=kth {
        let mut minidx = i;
        let mut minval = v[t[i]];
        for k in i + 1..t.len() {
            if less(v[t[k]], minval) {
                minidx = k;
                minval = v[t[k]];
            }
        }
        t.swap(i, minidx);
    }
}

fn median5(v: &[f64], t: &mut [usize]) -> usize {
    if less(v[t[1]], v[t[0]]) {
        t.swap(1, 0);
    }
    if less(v[t[4]], v[t[3]]) {
        t.swap(4, 3);
    }
    if less(v[t[3]], v[t[0]]) {
        t.swap(3, 0);
    }
    if less(v[t[4]], v[t[1]]) {
        t.swap(4, 1);
    }
    if less(v[t[2]], v[t[1]]) {
        t.swap(2, 1);
    }
    if less(v[t[3]], v[t[2]]) { if less(v[t[3]], v[t[1]]) { 1 } else { 3 } } else { 2 }
}

fn median_of_median5(v: &[f64], t: &mut [usize]) -> usize {
    let nmed = t.len() / 5;
    for i in 0..nmed {
        let group = 5 * i;
        let m = median5(v, &mut t[group..group + 5]);
        t.swap(group + m, i);
    }
    if nmed > 2 {
        introselect(v, &mut t[..nmed], nmed / 2);
    }
    nmed / 2
}

fn introselect(v: &[f64], t: &mut [usize], kth: usize) {
    let num = t.len();
    let mut low = 0;
    let mut high = num - 1;
    if kth < 3 {
        dumb_select(v, t, kth);
        return;
    }
    if kth == num - 1 {
        let mut maxidx = low;
        let mut maxval = v[t[low]];
        for k in low + 1..num {
            if !less(v[t[k]], maxval) {
                maxidx = k;
                maxval = v[t[k]];
            }
        }
        t.swap(kth, maxidx);
        return;
    }
    let mut depth_limit = 2 * num.ilog2() as i32;
    while low + 1 < high {
        let mut ll = low + 1;
        let mut hh = high;
        if depth_limit > 0 || hh - ll < 5 {
            let mid = low + (high - low) / 2;
            if less(v[t[high]], v[t[mid]]) {
                t.swap(high, mid);
            }
            if less(v[t[high]], v[t[low]]) {
                t.swap(high, low);
            }
            if less(v[t[low]], v[t[mid]]) {
                t.swap(low, mid);
            }
            t.swap(mid, low + 1);
        } else {
            let mid = ll + median_of_median5(v, &mut t[ll..hh]);
            t.swap(mid, low);
            ll -= 1;
            hh += 1;
        }
        depth_limit -= 1;
        let pivot = v[t[low]];
        loop {
            loop {
                ll += 1;
                if !less(v[t[ll]], pivot) {
                    break;
                }
            }
            loop {
                hh -= 1;
                if !less(pivot, v[t[hh]]) {
                    break;
                }
            }
            if hh < ll {
                break;
            }
            t.swap(hh, ll);
        }
        t.swap(low, hh);
        if hh >= kth {
            high = hh - 1;
        }
        if hh <= kth {
            low = ll;
        }
    }
    if high == low + 1 && less(v[t[high]], v[t[low]]) {
        t.swap(high, low);
    }
}

pub(crate) fn argpartition_head<'a>(v: &[f64], kth: usize, order: &'a mut Vec<usize>) -> &'a [usize] {
    order.clear();
    order.extend(0..v.len());
    introselect(v, order, kth);
    &order[..kth]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_keeps_deterministic_arrangement_of_ties() {
        let mut z = vec![0.; 50];
        (z[3], z[17], z[30]) = (-1., -1., -2.);
        let mut order = Vec::new();
        assert_eq!(argpartition_head(&z, 3, &mut order), [3, 17, 30]);
        assert_eq!(argpartition_head(&[0.; 40], 3, &mut order), [25, 26, 28]);
        assert_eq!(argpartition_head(&[0.; 40], 2, &mut order), [0, 1]);
        assert_eq!(eqfind_lift::support::argsort(&z)[..8], [30, 3, 17, 0, 28, 29, 31, 32]);
    }

    #[test]
    fn selection_finds_the_smallest_entries() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1000) as f64
        };
        let mut order = Vec::new();
        for len in [5usize, 9, 64, 257, 4000] {
            let v: Vec<f64> = (0..len).map(|_| next()).collect();
            let mut sorted = v.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            for kth in [2usize, 3] {
                let mut head: Vec<f64> = argpartition_head(&v, kth, &mut order).iter().map(|&i| v[i]).collect();
                head.sort_by(|a, b| a.partial_cmp(b).unwrap());
                assert_eq!(head, sorted[..kth], "{len} {kth}");
            }
        }
    }

    #[test]
    fn unique_rows_are_sorted_and_name_the_first_occurrence() {
        let x = Mat::from_rows(&[[1., 2.], [0., 5.], [1., 2.], [0., -0.], [-0., 0.]]);
        assert_eq!(unique_rows(&x), [3, 1, 0]);
    }

    #[test]
    fn column_norms_follow_both_summation_orders() {
        let col: Vec<f64> = (0..300).map(|i| 1. / (1. + i as f64)).collect();
        let exact = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut scratch = Vec::new();
        assert!((column_norm(&col) - exact).abs() < 1e-15);
        assert!(maximum(1., f64::NAN).is_nan() && minimum(f64::NAN, 1.).is_nan());
        assert_eq!((maximum(1., 2.), minimum(1., 2.)), (2., 1.));
        let mut out = [0.; 3];
        combine([&[1., 2., 3.][..], &[10., 20., 30.][..]], &[2., 0.5], &mut out);
        assert_eq!(out, [7., 14., 21.]);
        assert!((column_norm_pairwise(&col, &mut scratch) - exact).abs() < 1e-15);
        assert_eq!(order_statistic(&mut [3., f64::NAN, 1., 2.], 2), 3.);
    }
}
