pub(crate) const NB: usize = 8;

pub(crate) type Row = [f64; NB];
type Small = [Row; NB];

#[derive(Default)]
pub(crate) struct Ordered {
    m: usize,
    n: usize,
    v: Vec<Row>,
    r: Vec<f64>,
    top: Vec<Small>,
    fold: Vec<Small>,
}

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

#[inline(always)]
fn gather_half<const H: usize>(v: &[Row], p: &[Row], w: &mut Small) {
    let mut acc = [[0f64; 4]; NB];
    for (vr, pr) in v.iter().zip(p) {
        let x = [pr[H], pr[H + 1], pr[H + 2], pr[H + 3]];
        for l in 0..NB {
            for k in 0..4 {
                acc[l][k] = fma(vr[l], x[k], acc[l][k]);
            }
        }
    }
    for l in 0..NB {
        for k in 0..4 {
            w[l][H + k] += acc[l][k];
        }
    }
}

#[inline(always)]
fn scatter_half<const H: usize>(v: &[Row], w: &Small, p: &mut [Row]) {
    let mut c = [[0f64; 4]; NB];
    for l in 0..NB {
        for k in 0..4 {
            c[l][k] = -w[l][H + k];
        }
    }
    for (vr, pr) in v.iter().zip(p.iter_mut()) {
        let mut x = [pr[H], pr[H + 1], pr[H + 2], pr[H + 3]];
        for l in 0..NB {
            for k in 0..4 {
                x[k] = fma(vr[l], c[l][k], x[k]);
            }
        }
        pr[H..H + 4].copy_from_slice(&x);
    }
}

#[inline(never)]
fn gather(v: &[Row], p: &[Row], w: &mut Small, wide: bool) {
    gather_half::<0>(v, p, w);
    if wide {
        gather_half::<4>(v, p, w);
    }
}

#[inline(never)]
fn scatter(v: &[Row], w: &Small, p: &mut [Row], wide: bool) {
    scatter_half::<0>(v, w, p);
    if wide {
        scatter_half::<4>(v, w, p);
    }
}

#[inline(never)]
fn gather_one(rows: &[Row], i: usize) -> Row {
    let mut acc = [[0f64; NB]; 4];
    let (quads, tail) = rows.as_chunks::<4>();
    for q in quads {
        for (a, row) in acc.iter_mut().zip(q) {
            let x = row[i];
            for k in 0..NB {
                a[k] = fma(x, row[k], a[k]);
            }
        }
    }
    for row in tail {
        let x = row[i];
        for k in 0..NB {
            acc[0][k] = fma(x, row[k], acc[0][k]);
        }
    }
    let mut out = [0f64; NB];
    for k in 0..NB {
        out[k] = (acc[0][k] + acc[2][k]) + (acc[1][k] + acc[3][k]);
    }
    out
}

#[inline(never)]
fn scatter_one(rows: &mut [Row], i: usize, coef: &Row) {
    for row in rows {
        let x = -row[i];
        for k in 0..NB {
            row[k] = fma(x, coef[k], row[k]);
        }
    }
}

#[inline]
fn reflector(alpha: f64, rows: &mut [Row], i: usize) -> (f64, f64) {
    let mut acc = [0f64; 4];
    let (quads, tail) = rows.as_chunks::<4>();
    for q in quads {
        for l in 0..4 {
            acc[l] = fma(q[l][i], q[l][i], acc[l]);
        }
    }
    for row in tail {
        acc[0] = fma(row[i], row[i], acc[0]);
    }
    let xnorm = ((acc[0] + acc[2]) + (acc[1] + acc[3])).sqrt();
    if xnorm == 0. {
        return (alpha, 0.);
    }
    let beta = -alpha.hypot(xnorm).copysign(alpha);
    let tau = (beta - alpha) / beta;
    let scale = 1. / (alpha - beta);
    for row in rows {
        row[i] *= scale;
    }
    (beta, tau)
}

#[allow(clippy::needless_range_loop)]
fn block_t(tau: &Row, g: &Small, width: usize) -> Small {
    let mut t = [[0f64; NB]; NB];
    for i in 0..width {
        t[i][i] = tau[i];
        for r in 0..i {
            let mut acc = 0.;
            for l in r..i {
                acc += t[r][l] * g[l][i];
            }
            t[r][i] = -tau[i] * acc;
        }
    }
    t
}

#[inline]
fn apply_tt(t: &Small, w: &mut Small) {
    for l in (0..NB).rev() {
        let mut row = [0f64; NB];
        for (i, wi) in w.iter().enumerate().take(l + 1) {
            for k in 0..NB {
                row[k] += t[i][l] * wi[k];
            }
        }
        w[l] = row;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loss {
    None,
    At(usize),
}

impl Ordered {
    pub(crate) fn reset(&mut self, m: usize, n: usize) {
        self.m = m;
        self.n = n;
        self.v.resize(n.div_ceil(NB) * m, [0.; NB]);
        self.r.resize(n * n, 0.);
        self.top.clear();
        self.fold.clear();
    }

    #[inline]
    pub(crate) fn panel_mut(&mut self, p: usize) -> &mut [Row] {
        &mut self.v[p * self.m..(p + 1) * self.m]
    }

    #[inline]
    pub(crate) fn r(&self, i: usize, j: usize) -> f64 {
        self.r[j * self.n + i]
    }

    pub(crate) fn first_loss(&mut self, tol: f64, lead: usize, margin: f64) -> Loss {
        let (m, n) = (self.m, self.n);
        let s = lead.clamp(1, m.max(1));
        let exact = s == m;
        let cols = n.min(s);
        let mut folded = 0;
        for p in 0..cols.div_ceil(NB) {
            let j0 = p * NB;
            let width = NB.min(cols - j0);
            let wide = width > 4;
            let (done, rest) = self.v.split_at_mut(p * m);
            let panel = &mut rest[..m];
            if width < NB {
                for row in panel.iter_mut() {
                    row[width..].fill(0.);
                }
            }
            for (b, t) in self.top.iter().enumerate() {
                let vb = &done[b * m + b * NB..b * m + s];
                let pb = &mut panel[b * NB..s];
                let mut w = [[0f64; NB]; NB];
                gather(vb, pb, &mut w, wide);
                apply_tt(t, &mut w);
                scatter(vb, &w, pb, wide);
            }
            let mut tau = [0f64; NB];
            for i in 0..width {
                let pivot = j0 + i;
                let (head, below) = panel[..s].split_at_mut(pivot + 1);
                let prow = &mut head[pivot];
                let (beta, t) = reflector(prow[i], below, i);
                prow[i] = beta;
                tau[i] = t;
                if t != 0. && i + 1 < width {
                    let acc = gather_one(below, i);
                    let mut coef = [0f64; NB];
                    for k in i + 1..width {
                        coef[k] = t * (prow[k] + acc[k]);
                        prow[k] -= coef[k];
                    }
                    scatter_one(below, i, &coef);
                }
            }
            for i in 0..width {
                let col = j0 + i;
                for (dst, row) in self.r[col * n..col * n + col + 1].iter_mut().zip(panel.iter()) {
                    *dst = row[i];
                }
            }
            for i in 0..width {
                let row = &mut panel[j0 + i];
                row[i] = 1.;
                row[i + 1..].fill(0.);
            }
            let body = &panel[j0..s];
            let mut g = [[0f64; NB]; NB];
            gather(body, body, &mut g, wide);
            self.top.push(block_t(&tau, &g, width));

            let limit = if exact { tol } else { margin * tol };
            let certified = (j0..j0 + width).all(|j| !(self.r[j * n + j].abs() < limit));
            if certified {
                continue;
            }
            if exact {
                let hit = (j0..j0 + width).find(|&j| self.r[j * n + j].abs() < tol);
                return Loss::At(hit.expect("an uncertified pivot is below the tolerance"));
            }
            while folded <= p {
                if let Some(j) = self.fold_panel(folded, s, cols, tol) {
                    return Loss::At(j);
                }
                folded += 1;
            }
        }
        Loss::None
    }

    fn fold_panel(&mut self, q: usize, s: usize, cols: usize, tol: f64) -> Option<usize> {
        let (m, n) = (self.m, self.n);
        let j0 = q * NB;
        let width = NB.min(cols - j0);
        let wide = width > 4;
        let (done, rest) = self.v.split_at_mut(q * m);
        let body = &mut rest[s..m];
        for (b, t) in self.fold.iter().enumerate() {
            let vb = &done[b * m + s..(b + 1) * m];
            let mut w = [[0f64; NB]; NB];
            gather(vb, body, &mut w, wide);
            for (l, wl) in w.iter_mut().enumerate() {
                for k in 0..width {
                    wl[k] += self.r[(j0 + k) * n + b * NB + l];
                }
            }
            apply_tt(t, &mut w);
            for (l, wl) in w.iter().enumerate() {
                for k in 0..width {
                    self.r[(j0 + k) * n + b * NB + l] -= wl[k];
                }
            }
            scatter(vb, &w, body, wide);
        }
        let mut tau = [0f64; NB];
        for (i, tau) in tau.iter_mut().enumerate().take(width) {
            let col = j0 + i;
            let (beta, t) = reflector(self.r[col * n + col], body, i);
            self.r[col * n + col] = beta;
            *tau = t;
            if t != 0. && i + 1 < width {
                let acc = gather_one(body, i);
                let mut coef = [0f64; NB];
                for k in i + 1..width {
                    let top = &mut self.r[(j0 + k) * n + col];
                    coef[k] = t * (*top + acc[k]);
                    *top -= coef[k];
                }
                scatter_one(body, i, &coef);
            }
        }
        let mut g = [[0f64; NB]; NB];
        gather(body, body, &mut g, wide);
        self.fold.push(block_t(&tau, &g, width));
        (j0..j0 + width).find(|&j| self.r[j * n + j].abs() < tol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Mat;
    use eqfind_core::linalg::qr_r;
    use eqfind_npyrand::Generator;

    fn unit_columns(m: usize, n: usize, seed: u64, dependent: &[(usize, f64)]) -> Vec<f64> {
        let mut rng = Generator::new(seed);
        let mut z = vec![0.; m * n];
        rng.fill_standard_normal(&mut z);
        for &(k, eps) in dependent {
            let mut col = vec![0.; m];
            for (w, j) in [(0.7, 0usize), (-1.3, k / 2), (0.4, k - 1)] {
                for i in 0..m {
                    col[i] += w * z[j * m + i];
                }
            }
            let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
            for i in 0..m {
                z[k * m + i] = col[i] / norm + eps * z[k * m + i];
            }
        }
        for c in z.chunks_exact_mut(m) {
            let norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
            c.iter_mut().for_each(|v| *v /= norm);
        }
        z
    }

    fn load(work: &mut Ordered, z: &[f64], m: usize, n: usize) {
        work.reset(m, n);
        for j in 0..n {
            for (i, row) in work.panel_mut(j / NB).iter_mut().enumerate() {
                row[j % NB] = z[j * m + i];
            }
        }
    }

    #[test]
    fn matches_householder_diagonal_and_triangle() {
        let mut work = Ordered::default();
        for (m, n, dep, lead) in [
            (60, 40, vec![], 60),
            (60, 40, vec![], 48),
            (90, 70, vec![(33usize, 0.)], 90),
            (90, 70, vec![(33, 0.)], 78),
            (90, 70, vec![(21, 1e-6), (50, 1e-13)], 78),
            (90, 70, vec![(21, 1e-6), (50, 1e-13)], 90),
            (37, 37, vec![(36, 0.)], 37),
            (50, 23, vec![(5, 3e-10)], 31),
            (50, 23, vec![(5, 1e-10)], 31),
            (64, 5, vec![(4, 0.)], 13),
            (64, 3, vec![], 11),
        ] {
            let z = unit_columns(m, n, 7 + n as u64, &dep);
            let r = qr_r(&Mat::from_fn(m, n, |i, j| z[j * m + i]));
            let want = (0..n).find(|&j| r[(j, j)].abs() < 2e-10);
            load(&mut work, &z, m, n);
            let got = work.first_loss(2e-10, lead, 10.);
            match (want, got) {
                (None, Loss::None) => {}
                (Some(k), Loss::At(j)) => {
                    assert_eq!(k, j, "{m}x{n} lead {lead}");
                    for c in 0..=k {
                        for b in 0..=c {
                            let gram: f64 = (0..m).map(|i| z[b * m + i] * z[c * m + i]).sum();
                            let product: f64 = (0..=b).map(|i| work.r(i, b) * work.r(i, c)).sum();
                            assert!((gram - product).abs() <= 1e-13, "{m}x{n} lead {lead} gram[{b},{c}] {gram} {product}");
                        }
                        let floor = (0..c).map(|i| r[(i, i)].abs()).fold(1., f64::min);
                        let (a, b) = (work.r(c, c).abs(), r[(c, c)].abs());
                        assert!((a - b).abs() <= 1e-13 / floor, "{m}x{n} lead {lead} pivot {c}: {a} {b}");
                    }
                }
                other => panic!("{m}x{n} lead {lead}: {other:?}"),
            }
        }
    }

    #[test]
    fn columns_past_the_row_count_are_not_examined() {
        let z = unit_columns(12, 20, 3, &[]);
        let mut work = Ordered::default();
        load(&mut work, &z, 12, 20);
        assert_eq!(work.first_loss(2e-10, 12, 10.), Loss::None);
    }
}
