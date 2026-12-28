trait Key: Copy {
    const INEXACT: bool;

    fn less(self, other: Self) -> bool;
}

impl Key for f64 {
    const INEXACT: bool = true;

    #[inline]
    fn less(self, other: f64) -> bool {
        self < other || (other.is_nan() && !self.is_nan())
    }
}

impl Key for i64 {
    const INEXACT: bool = false;

    #[inline]
    fn less(self, other: i64) -> bool {
        self < other
    }
}

fn median3_swap<K: Key>(keys: &[K], order: &mut [usize], low: usize, mid: usize, high: usize) {
    if keys[order[high]].less(keys[order[mid]]) {
        order.swap(high, mid);
    }
    if keys[order[high]].less(keys[order[low]]) {
        order.swap(high, low);
    }
    if keys[order[low]].less(keys[order[mid]]) {
        order.swap(low, mid);
    }
    order.swap(mid, low + 1);
}

fn median5<K: Key>(keys: &[K], order: &mut [usize]) -> usize {
    let less = |order: &[usize], a: usize, b: usize| keys[order[a]].less(keys[order[b]]);
    if less(order, 1, 0) {
        order.swap(1, 0);
    }
    if less(order, 4, 3) {
        order.swap(4, 3);
    }
    if less(order, 3, 0) {
        order.swap(3, 0);
    }
    if less(order, 4, 1) {
        order.swap(4, 1);
    }
    if less(order, 2, 1) {
        order.swap(2, 1);
    }
    if less(order, 3, 2) { if less(order, 3, 1) { 1 } else { 3 } } else { 2 }
}

fn median_of_median5<K: Key>(keys: &[K], order: &mut [usize]) -> usize {
    #[cfg(test)]
    tests::FALLBACKS.with(|count| count.set(count.get() + 1));
    let medians = order.len() / 5;
    for i in 0..medians {
        let m = median5(keys, &mut order[5 * i..5 * i + 5]);
        order.swap(5 * i + m, i);
    }
    if medians > 2 {
        introselect(keys, &mut order[..medians], medians / 2);
    }
    medians / 2
}

fn dumb_select<K: Key>(keys: &[K], order: &mut [usize], kth: usize) {
    for i in 0..=kth {
        let mut best = i;
        let mut least = keys[order[i]];
        for k in i + 1..order.len() {
            if keys[order[k]].less(least) {
                best = k;
                least = keys[order[k]];
            }
        }
        order.swap(i, best);
    }
}

fn introselect<K: Key>(keys: &[K], order: &mut [usize], kth: usize) {
    let count = order.len();
    if kth < 3 {
        dumb_select(keys, order, kth);
        return;
    }
    if K::INEXACT && kth == count - 1 {
        let mut best = 0;
        let mut most = keys[order[0]];
        for k in 1..count {
            if !keys[order[k]].less(most) {
                best = k;
                most = keys[order[k]];
            }
        }
        order.swap(kth, best);
        return;
    }
    let (mut low, mut high) = (0isize, count as isize - 1);
    let kth = kth as isize;
    let mut depth_limit = 2 * count.ilog2() as i32;
    while low + 1 < high {
        let (mut ll, mut hh) = (low + 1, high);
        if depth_limit > 0 || hh - ll < 5 {
            let mid = low + (high - low) / 2;
            median3_swap(keys, order, low as usize, mid as usize, high as usize);
        } else {
            let mid = ll + median_of_median5(keys, &mut order[ll as usize..hh as usize]) as isize;
            order.swap(mid as usize, low as usize);
            ll -= 1;
            hh += 1;
        }
        depth_limit -= 1;
        let pivot = keys[order[low as usize]];
        loop {
            loop {
                ll += 1;
                if !keys[order[ll as usize]].less(pivot) {
                    break;
                }
            }
            loop {
                hh -= 1;
                if !pivot.less(keys[order[hh as usize]]) {
                    break;
                }
            }
            if hh < ll {
                break;
            }
            order.swap(ll as usize, hh as usize);
        }
        order.swap(low as usize, hh as usize);
        if hh >= kth {
            high = hh - 1;
        }
        if hh <= kth {
            low = ll;
        }
    }
    if high == low + 1 && keys[order[high as usize]].less(keys[order[low as usize]]) {
        order.swap(high as usize, low as usize);
    }
}

fn select<K: Key>(keys: &[K], kth: usize) -> Vec<usize> {
    assert!(kth < keys.len(), "kth(={kth}) out of bounds ({})", keys.len());
    let mut order: Vec<usize> = (0..keys.len()).collect();
    introselect(keys, &mut order, kth);
    order
}

pub fn argpartition(keys: &[f64], kth: usize) -> Vec<usize> {
    select(keys, kth)
}

pub fn argpartition_i64(keys: &[i64], kth: usize) -> Vec<usize> {
    select(keys, kth)
}

pub fn partition(values: &[f64], kth: usize) -> Vec<f64> {
    select(values, kth).into_iter().map(|i| values[i]).collect()
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local! {
        pub(super) static FALLBACKS: Cell<usize> = const { Cell::new(0) };
    }

    fn fallbacks(run: impl FnOnce()) -> usize {
        FALLBACKS.with(|count| count.set(0));
        run();
        FALLBACKS.with(Cell::get)
    }

    fn rolled(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i + n - n / 2) % n) as f64).collect()
    }

    #[test]
    fn rolled_ranges_reach_the_linear_time_pivot() {
        for n in [256, 1024, 4096] {
            let keys = rolled(n);
            let integers: Vec<i64> = keys.iter().map(|&v| v as i64).collect();
            assert!(fallbacks(|| drop(argpartition(&keys, 3))) > 0, "n = {n}");
            assert!(fallbacks(|| drop(argpartition_i64(&integers, 3))) > 0, "n = {n}");
        }
        assert_eq!(fallbacks(|| drop(argpartition(&rolled(4096), 2))), 0);
    }

    #[test]
    fn output_is_a_partition() {
        let keys = [3., f64::NAN, -1., 3., 0., -0., 7., f64::NEG_INFINITY, 3., f64::NAN, 2.];
        for kth in 0..keys.len() {
            let order = argpartition(&keys, kth);
            let mut seen = order.clone();
            seen.sort_unstable();
            assert_eq!(seen, (0..keys.len()).collect::<Vec<_>>());
            let pivot = keys[order[kth]];
            assert!(order[..kth].iter().all(|&i| !pivot.less(keys[i])), "kth = {kth}");
            assert!(order[kth..].iter().all(|&i| !keys[i].less(pivot)), "kth = {kth}");
            let values = partition(&keys, kth);
            assert!(values.iter().zip(&order).all(|(v, &i)| v.to_bits() == keys[i].to_bits()));
        }
        assert_eq!(argpartition_i64(&[5, 1, 4], 0), [1, 0, 2]);
    }

    #[test]
    #[should_panic(expected = "kth(=3) out of bounds (3)")]
    fn kth_past_the_end_is_refused() {
        argpartition(&[1., 2., 3.], 3);
    }
}
