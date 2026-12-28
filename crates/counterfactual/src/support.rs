use eqfind_core::Mat;

pub(crate) fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut out = 1usize;
    for i in 0..k {
        out = out * (n - i) / (i + 1);
    }
    out
}

pub(crate) fn col_means(a: &Mat) -> Vec<f64> {
    let (n, d) = a.shape();
    let mut out = vec![0.; d];
    for row in a.row_iter() {
        for (o, v) in out.iter_mut().zip(row) {
            *o += v;
        }
    }
    for o in &mut out {
        *o /= n as f64;
    }
    out
}

pub(crate) fn max_nan(v: &[f64]) -> f64 {
    let mut out = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        out = out.max(x);
    }
    out
}

pub(crate) fn min_nan(v: &[f64]) -> f64 {
    let mut out = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        out = out.min(x);
    }
    out
}

pub(crate) fn unique_rows(x: &Mat) -> (Vec<usize>, Vec<usize>) {
    let n = x.rows();
    let order = |a: &usize, b: &usize| {
        x.row(*a)
            .iter()
            .zip(x.row(*b))
            .map(|(u, v)| u.partial_cmp(v).unwrap_or(std::cmp::Ordering::Equal))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(order);
    let mut first = Vec::new();
    let mut inverse = vec![0; n];
    for (at, &row) in perm.iter().enumerate() {
        if at == 0 || order(&perm[at - 1], &row).is_ne() {
            first.push(row);
        }
        inverse[row] = first.len() - 1;
    }
    (first, inverse)
}

pub(crate) fn row_null_space(w: &[f64]) -> Mat {
    let m = w.len();
    let alpha = w[0];
    let tail = eqfind_core::linalg::norm(&w[1..]);
    let (tau, v) = if tail == 0. {
        (0., vec![0.; m])
    } else {
        let beta = -alpha.hypot(tail).copysign(alpha);
        let mut v: Vec<f64> = w.iter().map(|x| x / (alpha - beta)).collect();
        v[0] = 1.;
        ((beta - alpha) / beta, v)
    };
    Mat::from_fn(m, m.saturating_sub(1), |i, c| {
        let unit = if i == c + 1 { 1. } else { 0. };
        unit - tau * v[c + 1] * v[i]
    })
}

fn condensed(n: usize, i: usize, j: usize) -> usize {
    let (i, j) = if i < j { (i, j) } else { (j, i) };
    n * i - i * (i + 1) / 2 + (j - i - 1)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Merge {
    pub left: usize,
    pub right: usize,
    pub distance: f64,
    pub size: usize,
}

pub(crate) fn average_linkage(dists: &[f64], n: usize) -> Vec<Merge> {
    let mut d = dists.to_vec();
    let mut size = vec![1usize; n];
    let mut chain = vec![0usize; n];
    let mut length = 0usize;
    let mut raw: Vec<(usize, usize, f64)> = Vec::with_capacity(n.saturating_sub(1));
    for _ in 0..n.saturating_sub(1) {
        if length == 0 {
            length = 1;
            chain[0] = (0..n).find(|&i| size[i] > 0).expect("a cluster remains");
        }
        let (mut x, mut y, mut least);
        loop {
            x = chain[length - 1];
            if length > 1 {
                y = chain[length - 2];
                least = d[condensed(n, x, y)];
            } else {
                y = 0;
                least = f64::INFINITY;
            }
            for i in 0..n {
                if size[i] == 0 || i == x {
                    continue;
                }
                let dist = d[condensed(n, x, i)];
                if dist < least {
                    least = dist;
                    y = i;
                }
            }
            if length > 1 && y == chain[length - 2] {
                break;
            }
            chain[length] = y;
            length += 1;
        }
        length -= 2;
        if x > y {
            std::mem::swap(&mut x, &mut y);
        }
        let (nx, ny) = (size[x], size[y]);
        raw.push((x, y, least));
        size[x] = 0;
        size[y] = nx + ny;
        for i in 0..n {
            if size[i] == 0 || i == y {
                continue;
            }
            let at = condensed(n, i, y);
            d[at] = (nx as f64 * d[condensed(n, i, x)] + ny as f64 * d[at]) / (nx + ny) as f64;
        }
    }
    raw.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    let mut sizes = vec![1usize; 2 * n - 1];
    let mut next = n;
    let find = |parent: &mut Vec<usize>, mut x: usize| {
        let mut p = x;
        while parent[x] != x {
            x = parent[x];
        }
        while parent[p] != x {
            let up = parent[p];
            parent[p] = x;
            p = up;
        }
        x
    };
    let mut out = Vec::with_capacity(raw.len());
    for (x, y, distance) in raw {
        let (a, b) = (find(&mut parent, x), find(&mut parent, y));
        let (left, right) = if a < b { (a, b) } else { (b, a) };
        parent[a] = next;
        parent[b] = next;
        sizes[next] = sizes[a] + sizes[b];
        out.push(Merge { left, right, distance, size: sizes[next] });
        next += 1;
    }
    out
}

pub(crate) fn cut_tree(tree: &[Merge], n: usize, k: usize) -> Vec<usize> {
    let mut labels: Vec<usize> = (0..n).collect();
    if tree.is_empty() || k >= n {
        return labels;
    }
    let root = n + tree.len() - 1;
    let mut queue = std::collections::VecDeque::from([root]);
    let mut nodes: Vec<usize> = Vec::with_capacity(tree.len());
    while let Some(node) = queue.pop_front() {
        if node < n {
            continue;
        }
        let merge = &tree[node - n];
        let at = nodes.partition_point(|&other| tree[other - n].distance < merge.distance);
        nodes.insert(at, node);
        queue.push_back(merge.right);
        queue.push_back(merge.left);
    }
    let leaves = |node: usize| {
        let mut out = Vec::new();
        let mut stack = vec![node];
        while let Some(v) = stack.pop() {
            if v < n {
                out.push(v);
            } else {
                stack.push(tree[v - n].left);
                stack.push(tree[v - n].right);
            }
        }
        out
    };
    for &node in nodes.iter().take(n - k) {
        let members = leaves(node);
        let low = members.iter().map(|&i| labels[i]).min().expect("a cluster has members");
        let high = members.iter().map(|&i| labels[i]).max().expect("a cluster has members");
        for &i in &members {
            labels[i] = low;
        }
        for label in &mut labels {
            if *label > high {
                *label -= 1;
            }
        }
    }
    labels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_matches_math_comb() {
        assert_eq!(binomial(5, 2), 10);
        assert_eq!(binomial(13, 3), 286);
        assert_eq!(binomial(3, 5), 0);
        assert_eq!(binomial(4, 0), 1);
    }

    #[test]
    fn unique_rows_sort_and_keep_first_occurrences() {
        let x = Mat::from_rows(&[[2., 1.], [1., 5.], [2., 1.], [1., 3.], [1., 5.]]);
        let (first, inverse) = unique_rows(&x);
        assert_eq!(first, [3, 1, 0]);
        assert_eq!(inverse, [2, 1, 2, 0, 1]);
    }

    #[test]
    fn null_space_of_a_row_is_orthonormal_and_orthogonal_to_it() {
        let w = [0.5, -0.3, 0.2];
        let m = row_null_space(&w);
        assert_eq!(m.shape(), (3, 2));
        for c in 0..2 {
            let col = m.col(c);
            assert!(eqfind_core::linalg::dot(&col, &w).abs() < 1e-15);
            assert!((eqfind_core::linalg::norm(&col) - 1.).abs() < 1e-15);
        }
        assert!(eqfind_core::linalg::dot(&m.col(0), &m.col(1)).abs() < 1e-15);
        assert_eq!(row_null_space(&[1.]).shape(), (1, 0));
    }

    #[test]
    fn average_linkage_and_cut_tree() {
        let y = [0.1, 0.9, 0.8, 0.85, 0.95, 0.7, 0.75, 0.2, 0.3, 0.25];
        let tree = average_linkage(&y, 5);
        let rows: Vec<(usize, usize, usize)> = tree.iter().map(|m| (m.left, m.right, m.size)).collect();
        assert_eq!(rows, [(0, 1, 2), (2, 3, 2), (4, 6, 3), (5, 7, 5)]);
        assert!((tree[2].distance - 0.275).abs() < 1e-15);
        assert_eq!(cut_tree(&tree, 5, 3), [0, 0, 1, 1, 2]);
        assert_eq!(cut_tree(&tree, 5, 2), [0, 0, 1, 1, 1]);
    }
}
