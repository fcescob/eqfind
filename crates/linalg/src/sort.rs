#[derive(Clone, Copy)]
struct Ranked {
    rank: u64,
    index: u32,
}

#[inline]
fn rank(x: f64) -> u64 {
    if x.is_nan() {
        return u64::MAX;
    }
    let bits = (x + 0.).to_bits();
    if bits >> 63 == 0 { bits | 1 << 63 } else { !bits }
}

fn ranked(v: &[f64]) -> Vec<Ranked> {
    assert!(u32::try_from(v.len()).is_ok(), "a sort of more than 2^32 keys");
    v.iter().zip(0..).map(|(&x, index)| Ranked { rank: rank(x), index }).collect()
}

fn positions(items: Vec<Ranked>) -> Vec<usize> {
    items.into_iter().map(|item| item.index as usize).collect()
}

pub fn argsort(v: &[f64]) -> Vec<usize> {
    let mut items = ranked(v);
    items.sort_by_key(|item| item.rank);
    positions(items)
}

pub fn argsort_quick(v: &[f64]) -> Vec<usize> {
    let mut items = ranked(v);
    introsort(&mut items);
    positions(items)
}

const SMALL: usize = 16;

fn introsort(a: &mut [Ranked]) {
    if a.len() < 2 {
        return;
    }
    let mut stack: Vec<(usize, usize, i32)> = Vec::new();
    let (mut lo, mut hi) = (0, a.len());
    let mut depth = 2 * a.len().ilog2() as i32;
    loop {
        if depth < 0 {
            heapsort(&mut a[lo..hi]);
        } else {
            while hi - lo > SMALL {
                let at = lo + partition(&mut a[lo..hi]);
                depth -= 1;
                if at - lo < hi - 1 - at {
                    stack.push((at + 1, hi, depth));
                    hi = at;
                } else {
                    stack.push((lo, at, depth));
                    lo = at + 1;
                }
            }
            insertion(&mut a[lo..hi]);
        }
        match stack.pop() {
            Some(range) => (lo, hi, depth) = range,
            None => return,
        }
    }
}

fn partition(a: &mut [Ranked]) -> usize {
    const BLOCK: usize = 32;
    let (mid, last) = ((a.len() - 1) >> 1, a.len() - 1);
    if a[mid].rank < a[0].rank {
        a.swap(mid, 0);
    }
    if a[last].rank < a[mid].rank {
        a.swap(last, mid);
    }
    if a[mid].rank < a[0].rank {
        a.swap(mid, 0);
    }
    let pivot = a[mid].rank;
    a.swap(mid, last - 1);
    let (mut left, mut right) = (1, last - 1);
    let (mut from_left, mut from_right) = ([0u8; BLOCK], [0u8; BLOCK]);
    let (mut l, mut r) = (0..0, 0..0);
    while right - left >= 2 * BLOCK {
        if l.is_empty() {
            l = 0..0;
            for (k, item) in (0..).zip(&a[left..left + BLOCK]) {
                from_left[l.end] = k;
                l.end += usize::from(item.rank >= pivot);
            }
        }
        if r.is_empty() {
            r = 0..0;
            for (k, item) in (0..).zip(a[right - BLOCK..right].iter().rev()) {
                from_right[r.end] = k;
                r.end += usize::from(item.rank <= pivot);
            }
        }
        for (x, y) in from_left[l.clone()].iter().zip(&from_right[r.clone()]) {
            a.swap(left + usize::from(*x), right - 1 - usize::from(*y));
        }
        let paired = l.len().min(r.len());
        l.start += paired;
        r.start += paired;
        if l.is_empty() {
            left += BLOCK;
        }
        if r.is_empty() {
            right -= BLOCK;
        }
    }
    let mut i = left + if l.is_empty() { 0 } else { usize::from(from_left[l.start]) };
    let mut j = right - 1 - if r.is_empty() { 0 } else { usize::from(from_right[r.start]) };
    loop {
        while a[i].rank < pivot {
            i += 1;
        }
        while pivot < a[j].rank {
            j -= 1;
        }
        if i >= j {
            break;
        }
        a.swap(i, j);
        i += 1;
        j -= 1;
    }
    a.swap(i, last - 1);
    i
}

fn insertion(a: &mut [Ranked]) {
    if a.len() < 2 {
        return;
    }
    let mut keys = [0u64; SMALL];
    let mut items = [Ranked { rank: 0, index: 0 }; SMALL];
    let (keys, items) = (&mut keys[..a.len()], &mut items[..a.len()]);
    items.copy_from_slice(a);
    keys.iter_mut().zip(items.iter()).for_each(|(key, item)| *key = item.rank);
    for (at, item) in items.iter().enumerate() {
        let (before, after) = keys.split_at(at);
        let place = before.iter().map(|&key| u64::from(key <= item.rank)).sum::<u64>() + after.iter().map(|&key| u64::from(key < item.rank)).sum::<u64>();
        a[place as usize] = *item;
    }
}

fn heapsort(a: &mut [Ranked]) {
    let sift = |a: &mut [Ranked], item: Ranked, start: usize, n: usize| {
        let (mut i, mut j) = (start, 2 * start);
        while j <= n {
            if j < n && a[j - 1].rank < a[j].rank {
                j += 1;
            }
            if item.rank >= a[j - 1].rank {
                break;
            }
            a[i - 1] = a[j - 1];
            i = j;
            j += j;
        }
        a[i - 1] = item;
    };
    let mut n = a.len();
    for l in (1..=n >> 1).rev() {
        sift(a, a[l - 1], l, n);
    }
    while n > 1 {
        let item = a[n - 1];
        a[n - 1] = a[0];
        n -= 1;
        sift(a, item, 1, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(v: &[f64]) -> Vec<usize> {
        let less = |a: f64, b: f64| a < b || (b.is_nan() && !a.is_nan());
        let mut t: Vec<usize> = (0..v.len()).collect();
        if v.len() < 2 {
            return t;
        }
        let (mut pl, mut pr) = (0isize, v.len() as isize - 1);
        let mut stack = Vec::new();
        let mut depth = 2 * v.len().ilog2() as i32;
        loop {
            if depth < 0 {
                let range = &mut t[pl as usize..=pr as usize];
                let mut items: Vec<Ranked> = range.iter().map(|&i| Ranked { rank: rank(v[i]), index: i as u32 }).collect();
                heapsort(&mut items);
                range.iter_mut().zip(items).for_each(|(slot, item)| *slot = item.index as usize);
            } else {
                while pr - pl > 15 {
                    let pm = pl + ((pr - pl) >> 1);
                    let key = |t: &[usize], i: isize| v[t[i as usize]];
                    if less(key(&t, pm), key(&t, pl)) {
                        t.swap(pm as usize, pl as usize);
                    }
                    if less(key(&t, pr), key(&t, pm)) {
                        t.swap(pr as usize, pm as usize);
                    }
                    if less(key(&t, pm), key(&t, pl)) {
                        t.swap(pm as usize, pl as usize);
                    }
                    let pivot = key(&t, pm);
                    let (mut pi, mut pj) = (pl, pr - 1);
                    t.swap(pm as usize, pj as usize);
                    loop {
                        pi += 1;
                        while less(key(&t, pi), pivot) {
                            pi += 1;
                        }
                        pj -= 1;
                        while less(pivot, key(&t, pj)) {
                            pj -= 1;
                        }
                        if pi >= pj {
                            break;
                        }
                        t.swap(pi as usize, pj as usize);
                    }
                    t.swap(pi as usize, pr as usize - 1);
                    depth -= 1;
                    if pi - pl < pr - pi {
                        stack.push((pi + 1, pr, depth));
                        pr = pi - 1;
                    } else {
                        stack.push((pl, pi - 1, depth));
                        pl = pi + 1;
                    }
                }
                for pi in pl + 1..=pr {
                    let item = t[pi as usize];
                    let mut pj = pi;
                    while pj > pl && less(v[item], v[t[pj as usize - 1]]) {
                        t[pj as usize] = t[pj as usize - 1];
                        pj -= 1;
                    }
                    t[pj as usize] = item;
                }
            }
            match stack.pop() {
                Some(range) => (pl, pr, depth) = range,
                None => return t,
            }
        }
    }

    #[test]
    fn quicksort_orders_ties_as_numpy_does() {
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state >> 11
        };
        for n in [0usize, 1, 2, 15, 16, 17, 18, 40, 80, 100, 131, 400, 1000, 5000] {
            for spread in [1u64, 2, 5, 40, 1000, 1 << 50] {
                for shape in 0..4 {
                    let mut v: Vec<f64> = (0..n)
                        .map(|i| match shape {
                            0 if next() % 13 == 0 => f64::NAN,
                            0 | 1 => (next() % spread) as f64 - (spread / 2) as f64,
                            2 => -((i as u64 % spread) as f64),
                            _ => ((i + n - n / 2) % n) as f64,
                        })
                        .collect();
                    v.iter_mut().filter(|x| **x == 0. && next() % 2 == 0).for_each(|x| *x = -0.);
                    assert_eq!(argsort_quick(&v), reference(&v), "n = {n}, spread {spread}, shape {shape}");
                    let mut stable: Vec<usize> = (0..n).collect();
                    stable.sort_by(|&a, &b| match (v[a].is_nan(), v[b].is_nan()) {
                        (false, false) => v[a].partial_cmp(&v[b]).expect("numbers compare"),
                        (x, y) => x.cmp(&y),
                    });
                    assert_eq!(argsort(&v), stable);
                }
            }
        }
    }

    #[test]
    fn heapsort_orders_a_slice() {
        let v = [3., 1., f64::NAN, 2., 2., -1., 9., 0., -0.];
        let mut items = ranked(&v);
        heapsort(&mut items);
        assert!(items.is_sorted_by_key(|item| item.rank));
    }
}
