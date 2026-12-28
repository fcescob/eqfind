use eqfind_core::Expr;
pub(crate) use eqfind_core::linalg::argsort_quick as argsort;
use eqfind_evolve::libcxx::{min_element_by, nth_element_by};

pub(crate) fn py_round(x: f64, ndigits: i32) -> f64 {
    if !x.is_finite() || x == 0. {
        return x;
    }
    if ndigits >= 0 {
        return format!("{x:.*}", ndigits as usize).parse().unwrap();
    }
    let k = (-ndigits) as usize;
    let magnitude = x.abs();
    let whole = magnitude.trunc();
    let fraction = magnitude != whole;
    let mut digits = format!("{whole:.0}").into_bytes();
    while digits.len() <= k {
        digits.insert(0, b'0');
    }
    let split = digits.len() - k;
    let tail = &digits[split..];
    let above = tail[0] > b'5' || (tail[0] == b'5' && (fraction || tail[1..].iter().any(|d| *d != b'0')));
    let tie = tail[0] == b'5' && !fraction && tail[1..].iter().all(|d| *d == b'0');
    let odd = (digits[split - 1] - b'0') % 2 == 1;
    let mut head = digits[..split].to_vec();
    if above || (tie && odd) {
        let mut at = head.len();
        loop {
            if at == 0 {
                head.insert(0, b'1');
                break;
            }
            at -= 1;
            if head[at] == b'9' {
                head[at] = b'0';
            } else {
                head[at] += 1;
                break;
            }
        }
    }
    head.extend(std::iter::repeat_n(b'0', k));
    let value: f64 = String::from_utf8(head).unwrap().parse().unwrap();
    value.copysign(x)
}

pub(crate) fn np_round(x: f64, decimals: i32) -> f64 {
    let scale = 10f64.powi(decimals);
    (x * scale).round_ties_even() / scale
}

#[inline]
pub(crate) fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
pub(crate) fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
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

pub(crate) fn max(v: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        if x > m {
            m = x;
        }
    }
    m
}

pub(crate) fn min(v: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < m {
            m = x;
        }
    }
    m
}

pub(crate) fn rowdot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let (mut even, mut odd) = (0f64, 0f64);
    let mut i = 0;
    while n - i >= 8 {
        for pair in [6, 4, 2, 0] {
            even = a[i + pair].mul_add(b[i + pair], even);
            odd = a[i + pair + 1].mul_add(b[i + pair + 1], odd);
        }
        i += 8;
    }
    while i < n {
        even = a[i].mul_add(b[i], even);
        if i + 1 < n {
            odd = a[i + 1].mul_add(b[i + 1], odd);
        }
        i += 2;
    }
    even + odd
}

pub(crate) fn preorder_count(expr: &Expr, cap: usize) -> usize {
    fn visit(e: &Expr, cap: usize, seen: &mut usize) {
        *seen += 1;
        for child in e.children() {
            if *seen >= cap {
                return;
            }
            visit(child, cap, seen);
        }
    }
    let mut seen = 0;
    visit(expr, cap, &mut seen);
    seen
}

pub(crate) fn second_neighbours(points: &[f64], m: usize, bound: f64) -> Vec<usize> {
    let n = points.len().checked_div(m).unwrap_or(0);
    if n == 0 {
        return Vec::new();
    }
    let tree = KdTree::build(points, m, n);
    (0..n).map(|i| tree.second(&points[i * m..(i + 1) * m], bound)).collect()
}

const LEAF: usize = 16;

struct KdNode {
    split: Option<(usize, f64)>,
    start: usize,
    end: usize,
    less: usize,
    greater: usize,
}

struct KdTree<'a> {
    data: &'a [f64],
    m: usize,
    n: usize,
    indices: Vec<usize>,
    nodes: Vec<KdNode>,
    mins: Vec<f64>,
    maxes: Vec<f64>,
}

struct Heap<T: Copy> {
    items: Vec<(f64, T)>,
}

impl<T: Copy> Heap<T> {
    fn push(&mut self, priority: f64, item: T) {
        self.items.push((priority, item));
        let mut i = self.items.len() - 1;
        while i > 0 && self.items[i].0 < self.items[(i - 1) / 2].0 {
            self.items.swap(i, (i - 1) / 2);
            i = (i - 1) / 2;
        }
    }

    fn pop(&mut self) -> (f64, T) {
        let top = self.items[0];
        let last = self.items.pop().unwrap();
        let n = self.items.len();
        if n > 0 {
            self.items[0] = last;
            let (mut i, mut j, mut k) = (0, 1, 2);
            while (j < n && self.items[i].0 > self.items[j].0) || (k < n && self.items[i].0 > self.items[k].0) {
                let l = if k < n && self.items[j].0 > self.items[k].0 { k } else { j };
                self.items.swap(l, i);
                i = l;
                j = 2 * i + 1;
                k = 2 * i + 2;
            }
        }
        top
    }
}

impl<'a> KdTree<'a> {
    fn build(data: &'a [f64], m: usize, n: usize) -> KdTree<'a> {
        let mut maxes = data[..m].to_vec();
        let mut mins = maxes.clone();
        for row in data.chunks_exact(m).skip(1) {
            for i in 0..m {
                if row[i] > maxes[i] {
                    maxes[i] = row[i];
                }
                if row[i] < mins[i] {
                    mins[i] = row[i];
                }
            }
        }
        let mut tree = KdTree { data, m, n, indices: (0..n).collect(), nodes: Vec::new(), mins, maxes };
        tree.grow(0, n);
        tree
    }

    fn grow(&mut self, start: usize, end: usize) -> usize {
        let at = self.nodes.len();
        self.nodes.push(KdNode { split: None, start, end, less: 0, greater: 0 });
        if end - start <= LEAF {
            return at;
        }
        let (data, m) = (self.data, self.m);
        let first = &data[self.indices[start] * m..][..m];
        let (mut maxes, mut mins) = (first.to_vec(), first.to_vec());
        for &j in &self.indices[start + 1..end] {
            let row = &data[j * m..][..m];
            for i in 0..m {
                maxes[i] = if maxes[i] > row[i] { maxes[i] } else { row[i] };
                mins[i] = if mins[i] < row[i] { mins[i] } else { row[i] };
            }
        }
        let (mut d, mut size) = (0, 0.);
        for i in 0..m {
            if maxes[i] - mins[i] > size {
                d = i;
                size = maxes[i] - mins[i];
            }
        }
        if maxes[d] == mins[d] {
            return at;
        }
        let key = |a: usize| data[a * m + d];
        let count = end - start;
        let mid = start + count / 2;
        nth_element_by(&mut self.indices[start..end], count / 2, |a, b| key(*a) < key(*b));
        let mut split = key(self.indices[mid]);
        let mut p = start + partition(&mut self.indices[start..mid], |a| !(key(a) >= split));
        if p == start {
            let low = start + min_element_by(&self.indices[start..end], |a, b| key(*a) < key(*b)).unwrap();
            split = key(self.indices[low]).next_up();
            p = start + partition(&mut self.indices[start..end], |a| !(key(a) >= split));
        }
        let less = self.grow(start, p);
        let greater = self.grow(p, end);
        let node = &mut self.nodes[at];
        node.split = Some((d, split));
        node.less = less;
        node.greater = greater;
        at
    }

    #[inline]
    fn distance(&self, i: usize, x: &[f64]) -> f64 {
        let u = &self.data[i * self.m..][..self.m];
        let mut acc = [0f64; 4];
        let blocks = self.m / 4;
        for b in 0..blocks {
            for (lane, sum) in acc.iter_mut().enumerate() {
                let diff = u[4 * b + lane] - x[4 * b + lane];
                *sum = diff.mul_add(diff, *sum);
            }
        }
        let mut s = acc[0] + acc[1] + acc[2] + acc[3];
        for k in 4 * blocks..self.m {
            let diff = u[k] - x[k];
            s = diff.mul_add(diff, s);
        }
        s
    }

    fn second(&self, x: &[f64], bound: f64) -> usize {
        let m = self.m;
        let mut cells: Vec<(usize, f64, Vec<f64>)> = Vec::new();
        let mut sides = vec![0.; m];
        let mut min_distance = 0.;
        for i in 0..m {
            let mut s = 0.;
            let t = x[i] - self.maxes[i];
            if t > s {
                s = t;
            } else {
                let t = self.mins[i] - x[i];
                if t > s {
                    s = t;
                }
            }
            let side = s * s;
            min_distance += side - sides[i];
            sides[i] = side;
        }
        let mut upper = bound * bound;
        let mut queue: Heap<usize> = Heap { items: Vec::with_capacity(12) };
        let mut neighbours: Heap<usize> = Heap { items: Vec::with_capacity(2) };
        let mut node = 0;
        loop {
            let current = &self.nodes[node];
            match current.split {
                None => {
                    for &i in &self.indices[current.start..current.end] {
                        let d = self.distance(i, x);
                        if d < upper {
                            if neighbours.items.len() == 2 {
                                neighbours.pop();
                            }
                            neighbours.push(-d, i);
                            if neighbours.items.len() == 2 {
                                upper = -neighbours.items[0].0;
                            }
                        }
                    }
                    if queue.items.is_empty() {
                        break;
                    }
                    let (_, cell) = queue.pop();
                    node = cells[cell].0;
                    min_distance = cells[cell].1;
                    sides.clone_from(&cells[cell].2);
                }
                Some((dim, split)) => {
                    if min_distance > upper {
                        break;
                    }
                    let (near, far, side) =
                        if x[dim] < split { (current.less, current.greater, split - x[dim]) } else { (current.greater, current.less, x[dim] - split) };
                    let side = side * side;
                    let mut far_sides = sides.clone();
                    let far_distance = min_distance + (side - far_sides[dim]);
                    far_sides[dim] = side;
                    let (mut next, mut other) = ((near, min_distance, None), (far, far_distance, Some(far_sides)));
                    if next.1 > other.1 {
                        std::mem::swap(&mut next, &mut other);
                    }
                    if other.1 <= upper {
                        let kept = other.2.unwrap_or_else(|| sides.clone());
                        cells.push((other.0, other.1, kept));
                        queue.push(other.1, cells.len() - 1);
                    }
                    node = next.0;
                    min_distance = next.1;
                    if let Some(moved) = next.2 {
                        sides = moved;
                    }
                }
            }
        }
        if neighbours.items.len() == 2 { neighbours.pop().1 } else { self.n }
    }
}

fn partition(v: &mut [usize], pred: impl Fn(usize) -> bool) -> usize {
    let (mut first, mut last) = (0, v.len());
    loop {
        loop {
            if first == last {
                return first;
            }
            if !pred(v[first]) {
                break;
            }
            first += 1;
        }
        loop {
            last -= 1;
            if first == last {
                return first;
            }
            if pred(v[last]) {
                break;
            }
        }
        v.swap(first, last);
        first += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_breaks_ties_to_even() {
        assert_eq!(py_round(2.675, 2), 2.67);
        assert_eq!(py_round(0.5, 0), 0.);
        assert_eq!(py_round(2.5, 0), 2.);
        assert_eq!(py_round(1234.5, -2), 1200.);
        assert_eq!(py_round(1250., -2), 1200.);
        assert_eq!(py_round(1350., -2), 1400.);
        assert_eq!(py_round(55., -2), 100.);
        assert_eq!(py_round(50., -2), 0.);
        assert_eq!(py_round(-50.5, -2), -100.);
        assert_eq!(py_round(0.000123456, 5), 0.00012);
        assert_eq!(np_round(2.5, 0), 2.);
        assert_eq!(np_round(0.123456789, 5), 0.12346);
    }

    #[test]
    fn second_neighbour_is_the_nearest_other_point() {
        let (n, m) = (300usize, 7usize);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut points: Vec<f64> = (0..n * m).map(|_| next()).collect();
        for pair in 0..20 {
            let (a, b) = (3 * pair, 150 + 5 * pair);
            for k in 0..m {
                points[b * m + k] = points[a * m + k] + 1e-6 * (next() - 0.5);
            }
        }
        let found = second_neighbours(&points, m, 1e-4);
        for i in 0..n {
            let mut best = (f64::INFINITY, n);
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d: f64 = (0..m).map(|k| (points[i * m + k] - points[j * m + k]).powi(2)).sum();
                if d < 1e-8 && d < best.0 {
                    best = (d, j);
                }
            }
            assert_eq!(found[i], best.1, "point {i}");
        }
        assert_eq!(found.iter().filter(|j| **j < n).count(), 40);
    }
}
