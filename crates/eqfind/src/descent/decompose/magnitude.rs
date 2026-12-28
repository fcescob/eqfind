use super::*;

fn sums(v: &[f64]) -> Vec<(f64, usize)> {
    let mut list = Vec::with_capacity(1 << v.len());
    list.push((v.iter().sum::<f64>(), 0));
    for &w in v {
        let n = list.len();
        for i in 0..n {
            list.push((list[i].0 - 2. * w, n + i));
        }
    }
    list
}

fn unfold(s: &Solver, root: &[f64], basis: &[Expr]) -> Option<Expr> {
    let p = basis.len();
    let values: Vec<_> = basis.iter().map(|b| s.cols.eval(b)).collect();
    let a = Mat::from_fn(p + 1, p, |i, j| values[j][i]);
    let normal = directions(&a, p..p + 1).into_vec();
    let v: Vec<_> = normal.iter().zip(root).map(|(q, t)| q * t).collect();
    let tol = norm(&v) * 1e-10;
    if !(1e-28..1e30).contains(&tol) {
        return None;
    }
    let split = p / 2;
    let mut first = sums(&v[..split]);
    first.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut left = 12;
    for (b, j) in sums(&v[split..p]) {
        let key = -b - v[p];
        let pos = first.partition_point(|t| t.0 < key - tol);
        for &(_, i) in first[pos..].iter().take_while(|t| t.0 <= key + tol) {
            if left == 0 {
                return None;
            }
            left -= 1;
            let signs = i | (j << split);
            let mut r: Vec<_> = root[..=p].iter().enumerate().map(|(k, &v)| if signs & (1 << k) == 0 { v } else { -v }).collect();
            let fit = lstsq_gelsy(&a, &r, Some(1e-12)).ok()?;
            if fit.rank < p {
                return None;
            }
            for k in p + 1..root.len() {
                let pred: f64 = values.iter().zip(&fit.x).map(|(x, w)| x[k] * w).sum();
                if (pred.abs() - root[k]).abs() > 1e-6 * (1. + root[k]) {
                    break;
                }
                r.push(root[k].copysign(pred));
            }
            if r.len() == root.len()
                && let Some(law) = linear(&s.cols, &r, basis)
            {
                return Some(law);
            }
        }
    }
    None
}

fn eliminate(a: &Mat, b: &[f64]) -> Option<Vec<f64>> {
    let p = a.cols();
    let mut m = [[0.; 8]; 7];
    for (row, (a, b)) in m.iter_mut().zip(a.row_iter().zip(b)) {
        row[..p].copy_from_slice(a);
        row[p] = *b;
    }
    let (mut low, mut high) = (f64::INFINITY, 0f64);
    for k in 0..p {
        let pivot = (k..p).max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs()))?;
        m.swap(k, pivot);
        let size = m[k][k].abs();
        (low, high) = (low.min(size), high.max(size));
        if !(low > 1e-6 * high) {
            return None;
        }
        let row = m[k];
        for below in &mut m[k + 1..p] {
            let c = below[k] / row[k];
            for (v, r) in below[k..].iter_mut().zip(&row[k..]) {
                *v -= c * r;
            }
        }
    }
    let mut x = vec![0.; p];
    for k in (0..p).rev() {
        x[k] = (m[k][p] - dot(&m[k][k + 1..p], &x[k + 1..])) / m[k][k];
    }
    Some(x)
}

fn ratio(s: &Solver, z: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if d > 3 {
        return None;
    }
    let p = 2 * d + 1;
    let a = |i: usize, j: usize| if j == d { 1. } else { s.x[(i, j)] };
    for x in &s.axes {
        for freq in 1..=3i64 {
            let arg = freq * x;
            for wave in [arg.cos(), arg.sin()] {
                let w = s.cols.eval(&wave);
                for mask in 0..1 << p {
                    let rhs: Vec<_> = (0..p).map(|i| (if mask & (1 << i) == 0 { z[i] } else { -z[i] }) - w[i]).collect();
                    let system = Mat::from_fn(p, p, |i, j| if j <= d { a(i, j) } else { -rhs[i] * a(i, j - d - 1) });
                    let full = || lstsq_gelsy(&system, &rhs, Some(1e-12)).ok().filter(|fit| fit.rank == p).map(|fit| fit.x);
                    let Some(x) = eliminate(&system, &rhs).or_else(full) else {
                        continue;
                    };
                    let (num, den) = x.split_at(d + 1);
                    let mut target = rhs;
                    for i in p..z.len() {
                        let t = (num[d] + dot(&num[..d], s.x.row(i))) / (1. + dot(den, s.x.row(i))) + w[i];
                        if (t.abs() - z[i]).abs() > 1e-6 * (1. + z[i]) {
                            break;
                        }
                        target.push(z[i].copysign(t) - w[i]);
                    }
                    if target.len() != z.len() {
                        continue;
                    }
                    let design = Mat::from_fn(z.len(), p, |i, j| if j <= d { a(i, j) } else { -target[i] * a(i, j - d - 1) });
                    let fit = lstsq_gelsy(&design, &target, Some(1e-12)).ok()?;
                    let (num, den) = fit.x.split_at(d + 1);
                    let affine =
                        |v: &[f64], c: f64| Expr::sum(s.axes.iter().zip(v).filter(|&(_, &v)| v.abs() > 1e-10).map(|(u, &v)| rational(v) * u)) + rational(c);
                    let law = affine(num, num[d]) / affine(den, 1.) + &wave;
                    if s.cols.eval(&law).iter().zip(z).all(|(p, y)| (p.abs() - y).abs() <= 1e-10 * y.abs() + 1e-12) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(s: &Solver, y: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if y.iter().all(|v| *v >= 0.) && d <= 3 {
        let z: Vec<_> = y.iter().map(|v| v.sqrt()).collect();
        if let Some(inner) = ratio(s, &z) {
            let law = inner.powi(2);
            if accepts(&s.cols, y, &law) {
                return Some(law);
            }
        }
    }
    if d > 7 || !y.iter().any(|t| *t < 0.) || !y.iter().any(|t| *t > 0.) {
        return None;
    }
    for (i, u) in s.axes.iter().enumerate() {
        let x = s.cols.col(i);
        if !y.iter().zip(x).all(|(y, x)| *x != 0. && y / x >= 0.) {
            continue;
        }
        let root: Vec<_> = y.iter().zip(x).map(|(y, x)| (y / x).sqrt()).collect();
        let mut basis = vec![Expr::one()];
        for v in &s.axes {
            basis.extend([v.clone(), v.powi(2)]);
        }
        let p = basis.len();
        for v in &s.axes {
            basis.extend([v.sin(), v.cos()]);
            for a in &s.axes {
                for b in &s.axes {
                    if a == b {
                        continue;
                    }
                    basis.extend([a * b, a.powi(2) * b]);
                    if let Some(inner) = unfold(s, &root, &basis) {
                        let law = u * inner.powi(2);
                        if accepts(&s.cols, y, &law) {
                            return Some(law);
                        }
                    }
                    basis.truncate(p + 2);
                }
            }
            basis.truncate(p);
        }
    }
    None
}
