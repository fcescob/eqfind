use eqfind_core::Mat;
use eqfind_core::linalg::dot;

pub(crate) fn fsum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let mut stack = [0f64; 32];
    let mut spill: Vec<f64>;
    let mut partials: &mut [f64] = &mut stack;
    let mut n = 0;
    let (mut special, mut infinite) = (0f64, 0f64);
    for value in values {
        let mut x = value;
        let mut kept = 0;
        for j in 0..n {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0. {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        n = kept;
        if x != 0. {
            if !x.is_finite() {
                if value.is_finite() {
                    return x;
                }
                if value.is_infinite() {
                    infinite += value;
                }
                special += value;
                n = 0;
            } else {
                if n == partials.len() {
                    let mut grown = partials.to_vec();
                    grown.resize(2 * n, 0.);
                    spill = grown;
                    partials = &mut spill;
                }
                partials[n] = x;
                n += 1;
            }
        }
    }
    if special != 0. {
        return if infinite.is_nan() { f64::NAN } else { special };
    }
    if n == 0 {
        return 0.;
    }
    n -= 1;
    let mut hi = partials[n];
    let mut lo = 0.;
    while n > 0 {
        let x = hi;
        n -= 1;
        let y = partials[n];
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0. {
            break;
        }
    }
    if n > 0 && ((lo < 0. && partials[n - 1] < 0.) || (lo > 0. && partials[n - 1] > 0.)) {
        let y = lo * 2.;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    hi
}

fn reflector(alpha: f64, x: &mut [f64]) -> (f64, f64) {
    let norm = dot(x, x).sqrt();
    if norm == 0. {
        return (alpha, 0.);
    }
    let beta = -alpha.hypot(norm).copysign(alpha);
    let scale = 1. / (alpha - beta);
    x.iter_mut().for_each(|v| *v *= scale);
    (beta, (beta - alpha) / beta)
}

#[inline(always)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline]
fn add_scaled(a: f64, x: &[f64], y: &mut [f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = fused(a, *x, *y);
    }
}

#[inline(always)]
fn left_step(row: &mut [f64; 4], c: f64, w: &[f64; 4], u: &[f64; 4], acc: &mut [f64; 4]) {
    for l in 0..4 {
        let x = fused(-c, w[l], row[l]);
        row[l] = x;
        acc[l] = fused(x, u[l], acc[l]);
    }
}

#[inline(always)]
fn right_step(row: &mut [f64; 4], s: f64, u: &[f64; 4], c: f64, w: &mut [f64; 4]) {
    for l in 0..4 {
        let x = fused(-s, u[l], row[l]);
        row[l] = x;
        w[l] = fused(c, x, w[l]);
    }
}

fn left_update<const R: usize>(rows: [&mut [f64]; R], c: [f64; R], w: &[f64], u: &[f64]) -> [f64; R] {
    let n = w.len();
    let u = &u[..n];
    let mut acc = [[0f64; 4]; R];
    let mut tails = [0f64; R];
    let ((ws, w_tail), (us, u_tail)) = (w.as_chunks::<4>(), u.as_chunks::<4>());
    let parts = rows.map(|row| row[..n].as_chunks_mut::<4>());
    for (i, (w, u)) in ws.iter().zip(us).enumerate() {
        for r in 0..R {
            left_step(&mut parts[r].0[i], c[r], w, u, &mut acc[r]);
        }
    }
    for (i, (w, u)) in w_tail.iter().zip(u_tail).enumerate() {
        for r in 0..R {
            let x = fused(-c[r], *w, parts[r].1[i]);
            parts[r].1[i] = x;
            tails[r] = fused(x, *u, tails[r]);
        }
    }
    std::array::from_fn(|r| (acc[r][0] + acc[r][2]) + (acc[r][1] + acc[r][3]) + tails[r])
}

fn right_update<const R: usize>(rows: [&mut [f64]; R], s: [f64; R], u: &[f64], c: [f64; R], w: &mut [f64]) {
    let n = w.len();
    let u = &u[..n];
    let (us, u_tail) = u.as_chunks::<4>();
    let (ws, w_tail) = w.as_chunks_mut::<4>();
    let parts = rows.map(|row| row[..n].as_chunks_mut::<4>());
    for (i, (w, u)) in ws.iter_mut().zip(us).enumerate() {
        for r in 0..R {
            right_step(&mut parts[r].0[i], s[r], u, c[r], w);
        }
    }
    for (i, (w, u)) in w_tail.iter_mut().zip(u_tail).enumerate() {
        for r in 0..R {
            let x = fused(-s[r], *u, parts[r].1[i]);
            parts[r].1[i] = x;
            *w = fused(c[r], x, *w);
        }
    }
}

fn rows_from<const R: usize>(block: &mut [f64], width: usize, from: usize) -> [&mut [f64]; R] {
    let mut rows = block.chunks_exact_mut(width);
    std::array::from_fn(|_| &mut rows.next().expect("a block of R rows")[from..])
}

pub(crate) struct Bidiagonal {
    factor: Mat,
    columns: usize,
    right: Vec<f64>,
    pub(crate) diagonal: Vec<f64>,
    superdiagonal: Vec<f64>,
}

pub(crate) fn bidiagonalize(mut a: Mat, q: usize) -> Bidiagonal {
    const BLOCK: usize = 4;
    let (r, width) = a.shape();
    let steps = r.min(q);
    let mut diagonal = Vec::with_capacity(steps);
    let mut superdiagonal = Vec::with_capacity(steps);
    let mut right = Vec::with_capacity(steps);
    let (mut v, mut next_v) = (vec![0.; r], vec![0.; r]);
    let mut w = vec![0.; width];
    let mut along = vec![0.; r];
    let data = a.as_mut_slice();
    let (mut beta, mut tau) = (0., 0.);
    if steps > 0 {
        for (slot, row) in v.iter_mut().zip(data.chunks_exact(width).skip(1)) {
            *slot = row[0];
        }
        (beta, tau) = reflector(data[0], &mut v[..r - 1]);
        if tau != 0. {
            w[1..].copy_from_slice(&data[1..width]);
            for (row, &vi) in data.chunks_exact(width).skip(1).zip(&v) {
                add_scaled(vi, &row[1..], &mut w[1..]);
            }
        }
    }
    for k in 0..steps {
        diagonal.push(beta);
        let (head, rest) = data[k * width..].split_at_mut(width);
        if tau != 0. {
            add_scaled(-tau, &w[k + 1..], &mut head[k + 1..]);
        }
        let mut sigma = 0.;
        if let Some((first, tail)) = head[k + 1..q].split_first_mut() {
            let (gamma, t) = reflector(*first, tail);
            superdiagonal.push(gamma);
            sigma = t;
            *first = 1.;
        }
        right.push(sigma);
        let u = &head[k + 1..q];
        let below = r - k - 1;
        let (wide, extra) = (q - k - 1, q..width);
        let mut blocks = rest.chunks_exact_mut(BLOCK * width);
        let mut at = 0;
        for block in blocks.by_ref() {
            let c: [f64; BLOCK] = std::array::from_fn(|i| tau * v[at + i]);
            for (row, c) in block.chunks_exact_mut(width).zip(&c) {
                add_scaled(-c, &w[extra.clone()], &mut row[extra.clone()]);
            }
            let rows = rows_from::<BLOCK>(block, width, k + 1).map(|row| &mut row[..wide]);
            let dots = left_update(rows, c, &w[k + 1..q], u);
            for (s, d) in along[at..].iter_mut().zip(dots) {
                *s = sigma * d;
            }
            at += BLOCK;
        }
        for row in blocks.into_remainder().chunks_exact_mut(width) {
            let c = tau * v[at];
            add_scaled(-c, &w[extra.clone()], &mut row[extra.clone()]);
            let [dot] = left_update([&mut row[k + 1..q]], [c], &w[k + 1..q], u);
            along[at] = sigma * dot;
            at += 1;
        }
        if k + 1 == steps {
            break;
        }
        for ((slot, row), s) in next_v.iter_mut().zip(rest.chunks_exact(width).skip(1)).zip(&along[1..below]) {
            *slot = row[k + 1] - s;
        }
        (beta, tau) = reflector(rest[k + 1] - along[0], &mut next_v[..below - 1]);
        let (pivot, others) = rest.split_at_mut(width);
        pivot[k + 1] -= along[0];
        if sigma != 0. {
            add_scaled(-along[0], &u[1..], &mut pivot[k + 2..q]);
        }
        w[k + 2..].copy_from_slice(&pivot[k + 2..]);
        let (w_design, w_extra) = w[k + 2..].split_at_mut(q - k - 2);
        let mut blocks = others.chunks_exact_mut(BLOCK * width);
        let mut at = 0;
        for block in blocks.by_ref() {
            let s: [f64; BLOCK] = std::array::from_fn(|i| along[1 + at + i]);
            let c: [f64; BLOCK] = std::array::from_fn(|i| next_v[at + i]);
            for ((row, s), c) in block.chunks_exact_mut(width).zip(&s).zip(&c) {
                row[k + 1] -= s;
                add_scaled(*c, &row[extra.clone()], w_extra);
            }
            let rows = rows_from::<BLOCK>(block, width, k + 2).map(|row| &mut row[..wide - 1]);
            right_update(rows, s, &u[1..], c, w_design);
            at += BLOCK;
        }
        for row in blocks.into_remainder().chunks_exact_mut(width) {
            let (s, c) = (along[1 + at], next_v[at]);
            row[k + 1] -= s;
            add_scaled(c, &row[extra.clone()], w_extra);
            right_update([&mut row[k + 2..q]], [s], &u[1..], [c], w_design);
            at += 1;
        }
        std::mem::swap(&mut v, &mut next_v);
    }
    Bidiagonal { factor: a, columns: q, right, diagonal, superdiagonal }
}

impl Bidiagonal {
    pub(crate) fn rhs(&self, i: usize) -> &[f64] {
        &self.factor.row(i)[self.columns..]
    }

    pub(crate) fn rows(&self) -> usize {
        self.factor.rows()
    }

    pub(crate) fn restore(&self, x: &[f64]) -> Vec<f64> {
        let q = self.columns;
        let mut out = vec![0.; q];
        out[..x.len()].copy_from_slice(x);
        for (k, &sigma) in self.right.iter().enumerate().rev() {
            if sigma == 0. {
                continue;
            }
            let u = &self.factor.row(k)[k + 1..q];
            let target = &mut out[k + 1..];
            let s = sigma * dot(u, target);
            add_scaled(-s, u, target);
        }
        out
    }
}

pub(crate) struct Ridge<'a> {
    form: &'a Bidiagonal,
    root: f64,
}

impl<'a> Ridge<'a> {
    pub(crate) fn new(form: &'a Bidiagonal, strength: f64) -> Ridge<'a> {
        Ridge { form, root: strength.sqrt() }
    }

    pub(crate) fn sweep(&self, residual: &mut [f64], solution: Option<usize>) -> (f64, Vec<f64>) {
        let (d, e) = (&self.form.diagonal, &self.form.superdiagonal);
        let mut low = [0f64; 8];
        let low = &mut low[..residual.len()];
        let mut corner = 1f64;
        let (mut volume, mut product) = (0., 1f64);
        let mut factor: Vec<(f64, f64, f64)> = Vec::with_capacity(if solution.is_some() { d.len() } else { 0 });
        for (i, di) in d.iter().enumerate() {
            let alpha = self.root * di;
            let pivot = fused(alpha, alpha, corner * corner).sqrt();
            let (cs, sn) = (alpha / pivot, corner / pivot);
            product *= pivot;
            if product > 1e250 {
                volume += product.ln();
                product = 1.;
            }
            let row = self.form.rhs(i);
            if let Some(j) = solution {
                factor.push((pivot, e.get(i).map_or(0., |ei| cs * (self.root * ei)), cs * row[j] + sn * low[j]));
            }
            match e.get(i) {
                Some(ei) => {
                    let fill = -sn * (self.root * ei);
                    corner = fused(fill, fill, 1.).sqrt();
                    for ((l, t), out) in low.iter_mut().zip(row).zip(residual.iter_mut()) {
                        let rotated = (cs * *l - sn * t) / corner;
                        *out += rotated * rotated;
                        *l = fill * rotated;
                    }
                }
                None => {
                    for ((l, t), out) in low.iter_mut().zip(row).zip(residual.iter_mut()) {
                        let rotated = cs * *l - sn * t;
                        *out += rotated * rotated;
                    }
                }
            }
        }
        let wide = e.len() == d.len();
        volume += (if wide { product * corner } else { product }).ln();
        let mut x = Vec::new();
        if let Some(j) = solution {
            x = vec![0.; d.len() + usize::from(wide)];
            let mut next = if wide { low[j] / corner } else { 0. };
            if wide {
                x[d.len()] = self.root * next;
            }
            for (i, (pivot, above, value)) in factor.iter().enumerate().rev() {
                next = (value - above * next) / pivot;
                x[i] = self.root * next;
            }
        }
        (2. * volume, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsum_rounds_the_exact_sum() {
        assert_eq!(fsum([1e-16, 1., 1e16]), 1.0000000000000002e16);
        assert_eq!(fsum([0.1; 10]), 1.);
        assert_eq!(fsum([1e308, 1e308, -1e308]), f64::INFINITY);
        assert_eq!(fsum(std::iter::empty()), 0.);
        assert_eq!(fsum([f64::INFINITY, 1.]), f64::INFINITY);
        assert!(fsum([f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        let many: Vec<f64> = (0..200).map(|i| (-1f64).powi(i) * 10f64.powi(i - 100)).collect();
        assert_eq!(fsum(many.iter().copied()), fsum(many.iter().rev().copied()));
    }

    #[test]
    fn bidiagonal_ridge_matches_the_normal_equations() {
        use eqfind_core::linalg::solve;
        use eqfind_npyrand::Generator;
        let mut rng = Generator::new(7);
        for (r, q) in [(9usize, 5usize), (6, 6), (4, 7), (1, 3), (5, 1)] {
            let a = Mat::from_vec(r, q, rng.standard_normal_vec(r * q));
            let c = Mat::from_vec(r, 2, rng.standard_normal_vec(r * 2));
            let form = bidiagonalize(Mat::hstack(&[&a, &c]), q);
            for g in [1e-3, 1., 250.] {
                for j in 0..2 {
                    let mut residual = [0f64; 2];
                    for i in form.diagonal.len()..r {
                        residual.iter_mut().zip(form.rhs(i)).for_each(|(s, t)| *s += t * t);
                    }
                    let (volume, x) = Ridge::new(&form, g).sweep(&mut residual, Some(j));
                    let x = form.restore(&x);
                    let gram = a.t().matmul(&a);
                    let lhs = Mat::from_fn(q, q, |i, k| g * gram[(i, k)] + if i == k { 1. } else { 0. });
                    let rhs: Vec<f64> = a.tmatvec(&c.col(j)).iter().map(|v| g * v).collect();
                    let want = solve(&lhs, &rhs).unwrap();
                    for (got, want) in x.iter().zip(&want) {
                        assert!((got - want).abs() < 1e-10, "{r}x{q} g={g}: {x:?} vs {want:?}");
                    }
                    let fitted = a.matvec(&want);
                    let rss: f64 = fitted.iter().zip(c.col(j)).map(|(f, t)| (f - t) * (f - t)).sum::<f64>() + want.iter().map(|v| v * v).sum::<f64>() / g;
                    assert!((residual[j] - rss).abs() < 1e-10, "{r}x{q} g={g}: rss {} vs {rss}", residual[j]);
                    let (sign, logdet) = eqfind_core::linalg::slogdet(&lhs).unwrap();
                    assert!(sign > 0. && (volume - logdet).abs() < 1e-9, "{r}x{q} g={g}: volume {volume} vs {logdet}");
                }
            }
        }
    }
}
