#[inline]
fn less(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

const SMALL_QUICKSORT: usize = 15;

fn heapsort(v: &[f64], a: &mut [usize]) {
    let mut n = a.len();
    let get = |a: &[usize], i: usize| a[i - 1];
    for l in (1..=n >> 1).rev() {
        let tmp = get(a, l);
        let (mut i, mut j) = (l, l << 1);
        while j <= n {
            if j < n && less(v[get(a, j)], v[get(a, j + 1)]) {
                j += 1;
            }
            if less(v[tmp], v[get(a, j)]) {
                a[i - 1] = get(a, j);
                i = j;
                j += j;
            } else {
                break;
            }
        }
        a[i - 1] = tmp;
    }
    while n > 1 {
        let tmp = get(a, n);
        a[n - 1] = get(a, 1);
        n -= 1;
        let (mut i, mut j) = (1, 2);
        while j <= n {
            if j < n && less(v[get(a, j)], v[get(a, j + 1)]) {
                j += 1;
            }
            if less(v[tmp], v[get(a, j)]) {
                a[i - 1] = get(a, j);
                i = j;
                j += j;
            } else {
                break;
            }
        }
        a[i - 1] = tmp;
    }
}

pub(crate) fn argsort(v: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    argsort_into(v, &mut order);
    order
}

pub(crate) fn argsort_into(v: &[f64], order: &mut [usize]) {
    let num = order.len();
    if num < 2 {
        return;
    }
    let t = order;
    let mut stack: Vec<(usize, usize, i32)> = Vec::with_capacity(64);
    let (mut pl, mut pr) = (0usize, num - 1);
    let mut cdepth = (usize::BITS - 1 - num.leading_zeros()) as i32 * 2;
    loop {
        if cdepth < 0 {
            heapsort(v, &mut t[pl..=pr]);
        } else {
            while pr - pl > SMALL_QUICKSORT {
                let pm = pl + ((pr - pl) >> 1);
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                if less(v[t[pr]], v[t[pm]]) {
                    t.swap(pr, pm);
                }
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                let vp = v[t[pm]];
                let mut pi = pl;
                let mut pj = pr - 1;
                t.swap(pm, pj);
                loop {
                    loop {
                        pi += 1;
                        if !less(v[t[pi]], vp) {
                            break;
                        }
                    }
                    loop {
                        pj -= 1;
                        if !less(vp, v[t[pj]]) {
                            break;
                        }
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi, pj);
                }
                t.swap(pi, pr - 1);
                cdepth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, cdepth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, cdepth));
                    pl = pi + 1;
                }
            }
            for pi in pl + 1..=pr {
                let vi = t[pi];
                let vp = v[vi];
                let mut pj = pi;
                while pj > pl && less(vp, v[t[pj - 1]]) {
                    t[pj] = t[pj - 1];
                    pj -= 1;
                }
                t[pj] = vi;
            }
        }
        match stack.pop() {
            Some((l, r, depth)) => {
                pl = l;
                pr = r;
                cdepth = depth;
            }
            None => break,
        }
    }
}

pub(crate) fn argsort_stable(v: &[f64]) -> Vec<usize> {
    eqfind_core::linalg::argsort(v)
}

fn dumb_select(v: &[f64], t: &mut [usize], kth: usize) {
    let num = t.len();
    for i in 0..=kth {
        let mut minidx = i;
        let mut minval = v[t[i]];
        for k in i + 1..num {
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
    let num = t.len();
    let nmed = num / 5;
    let mut subleft = 0;
    for i in 0..nmed {
        let m = median5(v, &mut t[subleft..subleft + 5]);
        t.swap(subleft + m, i);
        subleft += 5;
    }
    if nmed > 2 {
        introselect(v, &mut t[..nmed], nmed / 2);
    }
    nmed / 2
}

fn introselect(v: &[f64], t: &mut [usize], kth: usize) {
    let num = t.len();
    let mut low = 0usize;
    let mut high = num - 1;
    if kth - low < 3 {
        dumb_select(v, &mut t[low..=high], kth - low);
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
    let mut depth_limit = (usize::BITS - 1 - num.leading_zeros()) as i32 * 2;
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

pub(crate) fn argpartition(v: &[f64], kth: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    if !order.is_empty() {
        introselect(v, &mut order, kth);
    }
    order
}

#[inline]
pub(crate) fn sign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        x
    }
}

#[inline]
pub(crate) fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

pub(crate) fn max(v: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.max(x);
    }
    m
}

pub(crate) fn min(v: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.min(x);
    }
    m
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
pub(crate) fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

#[inline(always)]
pub(crate) fn solve_small(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    for k in 0..n {
        let mut pivot = k;
        let mut best = a[k * n + k].abs();
        for i in k + 1..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                pivot = i;
            }
        }
        if a[pivot * n + k] == 0. {
            return false;
        }
        if pivot != k {
            let (top, bottom) = a.split_at_mut(pivot * n);
            top[k * n..(k + 1) * n].swap_with_slice(&mut bottom[..n]);
            b.swap(k, pivot);
        }
        let (top, bottom) = a.split_at_mut((k + 1) * n);
        let lead = &top[k * n..];
        let diagonal = lead[k];
        let rhs = b[k];
        for (row, value) in bottom.chunks_exact_mut(n).zip(&mut b[k + 1..n]) {
            let factor = row[k] / diagonal;
            if factor != 0. {
                for (v, &p) in row[k + 1..].iter_mut().zip(&lead[k + 1..]) {
                    *v -= factor * p;
                }
                *value -= factor * rhs;
            }
        }
    }
    for k in (0..n).rev() {
        let mut total = b[k];
        for j in k + 1..n {
            total -= a[k * n + j] * b[j];
        }
        b[k] = total / a[k * n + k];
    }
    true
}
