const N: usize = 312;
const M: usize = N / 2;
const LOWER: u64 = (1 << 31) - 1;

#[derive(Clone)]
pub struct Mt19937_64 {
    x: [u64; N],
    ready: [u64; M],
    second: bool,
    i: usize,
}

impl Mt19937_64 {
    pub fn new(seed: u64) -> Self {
        let mut x = [0; N];
        x[0] = seed;
        for i in 1..N {
            let previous = x[i - 1];
            x[i] = 6364136223846793005u64.wrapping_mul(previous ^ (previous >> 62)).wrapping_add(i as u64);
        }
        Self { x, ready: [0; M], second: false, i: M }
    }

    // The lag is exactly half the state. Twist one half at a time so the
    // second half reads the updated first half, including the wraparound.
    // Keeping tempering in its own loop lets both passes vectorize.
    #[cold]
    fn twist(&mut self) {
        let (lo, hi) = self.x.split_at_mut(M);
        let (x, other) = if self.second { (hi, lo) } else { (lo, hi) };
        self.second = !self.second;
        let next = |a: u64, b: u64, c: u64| {
            let y = (a & !LOWER) | (b & LOWER);
            c ^ (y >> 1) ^ (0xb502_6f5a_a966_19e9 * (y & 1))
        };
        for i in 0..M - 1 {
            x[i] = next(x[i], x[i + 1], other[i]);
        }
        x[M - 1] = next(x[M - 1], other[0], other[M - 1]);
        for (out, &twisted) in self.ready.iter_mut().zip(x.iter()) {
            let mut z = twisted ^ ((twisted >> 29) & 0x5555_5555_5555_5555);
            z ^= (z << 17) & 0x71d6_7fff_eda6_0000;
            z ^= (z << 37) & 0xfff7_eeee_0000_0000;
            *out = z ^ (z >> 43);
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let Some(&v) = self.ready.get(self.i) else {
            self.twist();
            self.i = 1;
            return self.ready[0];
        };
        self.i += 1;
        v
    }
}

fn uniform_int(rng: &mut Mt19937_64, a: i64, b: i64) -> i64 {
    let range = (b as u64).wrapping_sub(a as u64).wrapping_add(1);
    if range == 1 {
        return a;
    }
    if range == 0 {
        return rng.next_u64() as i64;
    }
    let mut bits = 63 - range.leading_zeros();
    if range & (u64::MAX >> (64 - bits)) != 0 {
        bits += 1;
    }
    let mask = u64::MAX >> (64 - bits);
    loop {
        let u = rng.next_u64() & mask;
        if u < range {
            return u.wrapping_add(a as u64) as i64;
        }
    }
}

pub fn shuffle<T>(v: &mut [T], rng: &mut Mt19937_64) {
    let n = v.len();
    if n < 2 {
        return;
    }
    for first in 0..n - 1 {
        let offset = uniform_int(rng, 0, (n - 1 - first) as i64) as usize;
        if offset != 0 {
            v.swap(first, first + offset);
        }
    }
}

pub fn min_element_by<T, F>(v: &[T], mut less: F) -> Option<usize>
where
    F: FnMut(&T, &T) -> bool,
{
    if v.is_empty() { None } else { Some(min_element(v, 0, v.len(), &mut less)) }
}

pub fn minmax_element_by<T, F>(v: &[T], mut less: F) -> Option<(usize, usize)>
where
    F: FnMut(&T, &T) -> bool,
{
    let n = v.len();
    if n == 0 {
        return None;
    }
    let (mut low, mut high) = (0, 0);
    if n == 1 {
        return Some((low, high));
    }
    if less(&v[1], &v[low]) {
        low = 1;
    } else {
        high = 1;
    }
    let mut first = 2;
    while first != n {
        let i = first;
        first += 1;
        if first == n {
            if less(&v[i], &v[low]) {
                low = i;
            } else if !less(&v[i], &v[high]) {
                high = i;
            }
            break;
        }
        if less(&v[first], &v[i]) {
            if less(&v[first], &v[low]) {
                low = first;
            }
            if !less(&v[i], &v[high]) {
                high = i;
            }
        } else {
            if less(&v[i], &v[low]) {
                low = i;
            }
            if !less(&v[first], &v[high]) {
                high = first;
            }
        }
        first += 1;
    }
    Some((low, high))
}

pub fn sort_by<T, F>(v: &mut [T], mut less: F)
where
    F: FnMut(&T, &T) -> bool,
{
    let n = v.len();
    if n == 0 {
        return;
    }
    let depth = 2 * n.ilog2();
    introsort(v, 0, n, &mut less, depth, true);
}

pub fn nth_element_by<T, F>(v: &mut [T], nth: usize, mut less: F)
where
    F: FnMut(&T, &T) -> bool,
{
    assert!(nth <= v.len(), "nth_element position out of range");
    nth_element(v, nth, &mut less);
}

pub fn partial_sort_scalar_by<T, F>(v: &mut [T], middle: usize, mut less: F)
where
    F: FnMut(&T, &T) -> bool,
{
    assert!(middle <= v.len(), "partial_sort middle out of range");
    partial_sort(v, 0, middle, v.len(), &mut less, true);
}

fn min_element<T, F>(v: &[T], first: usize, last: usize, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    let mut best = first;
    for i in first + 1..last {
        if less(&v[i], &v[best]) {
            best = i;
        }
    }
    best
}

fn sort3<T, F>(v: &mut [T], x: usize, y: usize, z: usize, less: &mut F) -> bool
where
    F: FnMut(&T, &T) -> bool,
{
    if !less(&v[y], &v[x]) {
        if !less(&v[z], &v[y]) {
            return false;
        }
        v.swap(y, z);
        if less(&v[y], &v[x]) {
            v.swap(x, y);
        }
        return true;
    }
    if less(&v[z], &v[y]) {
        v.swap(x, z);
        return true;
    }
    v.swap(x, y);
    if less(&v[z], &v[y]) {
        v.swap(y, z);
    }
    true
}

fn sort4<T, F>(v: &mut [T], x: [usize; 4], less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    sort3(v, x[0], x[1], x[2], less);
    for i in (0..3).rev() {
        if !less(&v[x[i + 1]], &v[x[i]]) {
            break;
        }
        v.swap(x[i], x[i + 1]);
    }
}

fn sort5<T, F>(v: &mut [T], x: [usize; 5], less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    sort4(v, [x[0], x[1], x[2], x[3]], less);
    for i in (0..4).rev() {
        if !less(&v[x[i + 1]], &v[x[i]]) {
            break;
        }
        v.swap(x[i], x[i + 1]);
    }
}

fn sort_small<T, F>(v: &mut [T], first: usize, last: usize, less: &mut F) -> bool
where
    F: FnMut(&T, &T) -> bool,
{
    match last - first {
        0 | 1 => {}
        2 => {
            if less(&v[last - 1], &v[first]) {
                v.swap(first, last - 1);
            }
        }
        3 => {
            sort3(v, first, first + 1, last - 1, less);
        }
        4 => sort4(v, [first, first + 1, first + 2, last - 1], less),
        5 => sort5(v, [first, first + 1, first + 2, first + 3, last - 1], less),
        _ => return false,
    }
    true
}

fn selection_sort<T, F>(v: &mut [T], first: usize, last: usize, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    for i in first..last - 1 {
        let smallest = min_element(v, i, last, less);
        if smallest != i {
            v.swap(i, smallest);
        }
    }
}

fn insert<T, F>(v: &mut [T], first: usize, i: usize, guard: bool, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    let mut hole = i - 1;
    while !(guard && hole == first) && less(&v[i], &v[hole - 1]) {
        hole -= 1;
    }
    v[hole..=i].rotate_right(1);
}

fn insertion_sort<T, F>(v: &mut [T], first: usize, last: usize, guard: bool, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    for i in first + 1..last {
        if less(&v[i], &v[i - 1]) {
            insert(v, first, i, guard, less);
        }
    }
}

fn insertion_sort_incomplete<T, F>(v: &mut [T], first: usize, last: usize, less: &mut F) -> bool
where
    F: FnMut(&T, &T) -> bool,
{
    if sort_small(v, first, last, less) {
        return true;
    }
    sort3(v, first, first + 1, first + 2, less);
    let mut count = 0;
    for i in first + 3..last {
        if less(&v[i], &v[i - 1]) {
            insert(v, first, i, true, less);
            count += 1;
            if count == 8 {
                return i + 1 == last;
            }
        }
    }
    true
}

fn partition_equals_right<T, F>(v: &mut [T], begin: usize, end: usize, less: &mut F) -> (usize, bool)
where
    F: FnMut(&T, &T) -> bool,
{
    let (mut first, mut last) = (begin + 1, end);
    while less(&v[first], &v[begin]) {
        first += 1;
    }
    if first == begin + 1 {
        while first < last {
            last -= 1;
            if less(&v[last], &v[begin]) {
                break;
            }
        }
    } else {
        last -= 1;
        while !less(&v[last], &v[begin]) {
            last -= 1;
        }
    }
    let already_partitioned = first >= last;
    while first < last {
        v.swap(first, last);
        first += 1;
        while less(&v[first], &v[begin]) {
            first += 1;
        }
        last -= 1;
        while !less(&v[last], &v[begin]) {
            last -= 1;
        }
    }
    let pivot = first - 1;
    if pivot != begin {
        v.swap(begin, pivot);
    }
    (pivot, already_partitioned)
}

fn partition_equals_left<T, F>(v: &mut [T], begin: usize, end: usize, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    let (mut first, mut last) = (begin + 1, end);
    if less(&v[begin], &v[end - 1]) {
        while !less(&v[begin], &v[first]) {
            first += 1;
        }
    } else {
        while first < last && !less(&v[begin], &v[first]) {
            first += 1;
        }
    }
    if first < last {
        last -= 1;
        while less(&v[begin], &v[last]) {
            last -= 1;
        }
    }
    while first < last {
        v.swap(first, last);
        first += 1;
        while !less(&v[begin], &v[first]) {
            first += 1;
        }
        last -= 1;
        while less(&v[begin], &v[last]) {
            last -= 1;
        }
    }
    let pivot = first - 1;
    if pivot != begin {
        v.swap(begin, pivot);
    }
    first
}

fn introsort<T, F>(v: &mut [T], mut first: usize, mut last: usize, less: &mut F, mut depth: u32, mut leftmost: bool)
where
    F: FnMut(&T, &T) -> bool,
{
    const INSERTION_LIMIT: usize = 24;
    const NINTHER_THRESHOLD: usize = 128;
    loop {
        let len = last - first;
        if sort_small(v, first, last, less) {
            return;
        }
        if len < INSERTION_LIMIT {
            insertion_sort(v, first, last, leftmost, less);
            return;
        }
        if depth == 0 {
            partial_sort(v, first, last, last, less, false);
            return;
        }
        depth -= 1;
        let half = len / 2;
        if len > NINTHER_THRESHOLD {
            sort3(v, first, first + half, last - 1, less);
            sort3(v, first + 1, first + half - 1, last - 2, less);
            sort3(v, first + 2, first + half + 1, last - 3, less);
            sort3(v, first + half - 1, first + half, first + half + 1, less);
            v.swap(first, first + half);
        } else {
            sort3(v, first + half, first, last - 1, less);
        }
        if !leftmost && !less(&v[first - 1], &v[first]) {
            first = partition_equals_left(v, first, last, less);
            continue;
        }
        let (pivot, already_partitioned) = partition_equals_right(v, first, last, less);
        if already_partitioned {
            let left_sorted = insertion_sort_incomplete(v, first, pivot, less);
            if insertion_sort_incomplete(v, pivot + 1, last, less) {
                if left_sorted {
                    return;
                }
                last = pivot;
                continue;
            } else if left_sorted {
                first = pivot + 1;
                continue;
            }
        }
        introsort(v, first, pivot, less, depth, leftmost);
        leftmost = false;
        first = pivot + 1;
    }
}

fn larger_child<T, F>(v: &[T], base: usize, len: usize, parent: usize, both_children: bool, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    let child = 2 * parent + 1;
    if (both_children || child + 1 < len) && less(&v[base + child], &v[base + child + 1]) { child + 1 } else { child }
}

fn sift_down<T, F>(v: &mut [T], base: usize, len: usize, mut start: usize, both_children: bool, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    if len < 2 || (len - 2) / 2 < start {
        return;
    }
    let mut child = larger_child(v, base, len, start, both_children, less);
    if less(&v[base + child], &v[base + start]) {
        return;
    }
    loop {
        v.swap(base + start, base + child);
        start = child;
        if (len - 2) / 2 < child {
            break;
        }
        child = larger_child(v, base, len, start, both_children, less);
        if less(&v[base + child], &v[base + start]) {
            break;
        }
    }
}

fn sift_up<T, F>(v: &mut [T], base: usize, len: usize, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    if len < 2 {
        return;
    }
    let mut child = len - 1;
    let mut parent = (len - 2) / 2;
    while less(&v[base + parent], &v[base + child]) {
        v.swap(base + parent, base + child);
        child = parent;
        if child == 0 {
            break;
        }
        parent = (child - 1) / 2;
    }
}

fn make_heap<T, F>(v: &mut [T], base: usize, len: usize, both_children: bool, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    if len < 2 {
        return;
    }
    let sift_len = if both_children && len.is_multiple_of(2) { len - 1 } else { len };
    if sift_len >= 2 {
        for start in (0..=(sift_len - 2) / 2).rev() {
            sift_down(v, base, sift_len, start, both_children, less);
        }
    }
    if both_children {
        sift_up(v, base, len, less);
    }
}

fn pop_heap<T, F>(v: &mut [T], base: usize, len: usize, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    if len < 2 {
        return;
    }
    let mut hole = 0;
    loop {
        let mut child = 2 * hole + 1;
        if child + 1 < len && less(&v[base + child], &v[base + child + 1]) {
            child += 1;
        }
        v.swap(base + hole, base + child);
        hole = child;
        if hole > (len - 2) / 2 {
            break;
        }
    }
    if hole != len - 1 {
        v.swap(base + hole, base + len - 1);
        sift_up(v, base, hole + 1, less);
    }
}

fn partial_sort<T, F>(v: &mut [T], first: usize, middle: usize, last: usize, less: &mut F, scalar: bool)
where
    F: FnMut(&T, &T) -> bool,
{
    let len = middle - first;
    if len == 0 {
        return;
    }
    make_heap(v, first, len, scalar, less);
    for i in middle..last {
        if less(&v[i], &v[first]) {
            v.swap(i, first);
            sift_down(v, first, len, 0, false, less);
        }
    }
    for heap in (2..=len).rev() {
        pop_heap(v, first, heap, less);
    }
}

fn nth_element<T, F>(v: &mut [T], nth: usize, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    const SELECTION_LIMIT: usize = 7;
    let (mut first, mut last) = (0, v.len());
    loop {
        if nth == last {
            return;
        }
        let len = last - first;
        if len <= 3 {
            sort_small(v, first, last, less);
            return;
        }
        if len <= SELECTION_LIMIT {
            selection_sort(v, first, last, less);
            return;
        }
        let mut m = first + len / 2;
        let mut swapped = sort3(v, first, m, last - 1, less);
        let mut i = first;
        let mut j = last - 1;
        if !less(&v[i], &v[m]) {
            let guard = loop {
                j -= 1;
                if i == j {
                    break false;
                }
                if less(&v[j], &v[m]) {
                    break true;
                }
            };
            if guard {
                v.swap(i, j);
                swapped = true;
            } else {
                i += 1;
                j = last - 1;
                if !less(&v[first], &v[j]) {
                    loop {
                        if i == j {
                            return;
                        }
                        if less(&v[first], &v[i]) {
                            v.swap(i, j);
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                }
                if i == j {
                    return;
                }
                loop {
                    while !less(&v[first], &v[i]) {
                        i += 1;
                    }
                    j -= 1;
                    while less(&v[first], &v[j]) {
                        j -= 1;
                    }
                    if i >= j {
                        break;
                    }
                    v.swap(i, j);
                    i += 1;
                }
                if nth < i {
                    return;
                }
                first = i;
                continue;
            }
        }
        i += 1;
        if i < j {
            loop {
                while less(&v[i], &v[m]) {
                    i += 1;
                }
                j -= 1;
                while !less(&v[j], &v[m]) {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                v.swap(i, j);
                swapped = true;
                if m == i {
                    m = j;
                }
                i += 1;
            }
        }
        if i != m && less(&v[m], &v[i]) {
            v.swap(i, m);
            swapped = true;
        }
        if nth == i {
            return;
        }
        if !swapped {
            let (from, to) = if nth < i { (first, i) } else { (i, last) };
            if (from + 1..to).all(|next| !less(&v[next], &v[next - 1])) {
                return;
            }
        }
        if nth < i {
            last = i;
        } else {
            first = i + 1;
        }
    }
}
