use crate::buffer::Buffer;
use crate::mat::Mat;
use faer::dyn_stack::{MemBuffer, StackReq};

pub(crate) const LAPACK_EPS: f64 = f64::EPSILON * 0.5;
pub(crate) const SAFE_MIN: f64 = f64::MIN_POSITIVE;
pub(crate) const LAPACK_PREC: f64 = f64::EPSILON;

pub(crate) fn scratch(req: StackReq, n: usize) -> MemBuffer {
    MemBuffer::new(req.and(StackReq::new::<f64>(32 * n + 512)))
}

#[derive(Clone, Debug)]
pub(crate) struct ColMat {
    pub m: usize,
    pub n: usize,
    pub data: Buffer,
}

impl ColMat {
    pub fn zeros(m: usize, n: usize) -> Self {
        Self { m, n, data: Buffer::zeroed(m * n) }
    }

    pub fn from_mat(a: &Mat) -> Self {
        let (m, n) = a.shape();
        let mut data = Buffer::stale(m * n);
        transpose_into(a.as_slice(), m, n, &mut data);
        Self { m, n, data }
    }

    pub fn from_mat_transposed(a: &Mat) -> Self {
        Self { m: a.cols(), n: a.rows(), data: Buffer::copy_of(a.as_slice()) }
    }

    pub fn to_mat_block(&self, rows: usize, cols: usize) -> Mat {
        debug_assert!(rows <= self.m && cols <= self.n);
        let mut out = crate::buffer::overwritten(rows * cols);
        if rows == self.m {
            transpose_into(&self.data[..rows * cols], cols, rows, &mut out);
        } else {
            for j in 0..cols {
                let col = &self.data[j * self.m..j * self.m + rows];
                for (i, &v) in col.iter().enumerate() {
                    out[i * cols + j] = v;
                }
            }
        }
        Mat::from_vec(rows, cols, out)
    }

    pub fn to_mat(&self) -> Mat {
        self.to_mat_block(self.m, self.n)
    }

    #[inline]
    pub fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.m..(j + 1) * self.m]
    }

    #[inline]
    pub fn col_mut(&mut self, j: usize) -> &mut [f64] {
        &mut self.data[j * self.m..(j + 1) * self.m]
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[j * self.m + i]
    }

    #[inline]
    pub fn col_pair_mut(&mut self, i: usize, j: usize) -> (&mut [f64], &mut [f64]) {
        debug_assert!(i < j);
        let m = self.m;
        let (head, tail) = self.data.split_at_mut(j * m);
        (&mut head[i * m..(i + 1) * m], &mut tail[..m])
    }

    pub fn swap_cols(&mut self, i: usize, j: usize) {
        if i != j {
            let (a, b) = self.col_pair_mut(i.min(j), i.max(j));
            a.swap_with_slice(b);
        }
    }

    pub fn upper(&self, rows: usize) -> Mat {
        let mut out = Mat::zeros(rows, self.n);
        let n = self.n;
        let dst = out.as_mut_slice();
        for j in 0..n {
            let col = self.col(j);
            for i in 0..rows.min(j + 1) {
                dst[i * n + j] = col[i];
            }
        }
        out
    }
}

pub(crate) fn transpose_into(src: &[f64], rows: usize, cols: usize, dst: &mut [f64]) {
    assert!(src.len() == rows * cols && dst.len() == rows * cols, "transpose buffers are not {rows}x{cols}");
    if rows == 0 || cols == 0 {
        return;
    }
    let mut strips = dst.chunks_exact_mut(8 * rows);
    let mut from = 0;
    for strip in &mut strips {
        transpose_strip::<8>(src, cols, from, strip, rows);
        from += 8;
    }
    let mut rest = strips.into_remainder();
    if rest.len() >= 4 * rows {
        transpose_strip::<4>(src, cols, from, rest.split_off_mut(..4 * rows).expect("four columns are left"), rows);
        from += 4;
    }
    if rest.len() >= 2 * rows {
        transpose_strip::<2>(src, cols, from, rest.split_off_mut(..2 * rows).expect("two columns are left"), rows);
        from += 2;
    }
    if !rest.is_empty() {
        transpose_strip::<1>(src, cols, from, rest, rows);
    }
}

#[inline(always)]
fn transpose_strip<const W: usize>(src: &[f64], cols: usize, from: usize, dst: &mut [f64], rows: usize) {
    let mut out: [&mut [f64]; W] = columns_mut(dst, rows, 0);
    let mut quads = src.chunks_exact(4 * cols);
    for (q, four) in (&mut quads).enumerate() {
        let entries: [&[f64; W]; 4] = core::array::from_fn(|r| four[r * cols + from..].first_chunk().expect("the strip lies inside the row"));
        for (w, row) in out.iter_mut().enumerate() {
            row[4 * q..4 * q + 4].copy_from_slice(&entries.map(|e| e[w]));
        }
    }
    let done = rows - rows % 4;
    for (i, r) in quads.remainder().chunks_exact(cols).enumerate() {
        for (w, row) in out.iter_mut().enumerate() {
            row[done + i] = r[from + w];
        }
    }
}

pub(crate) fn for_each_column(b: &mut Mat, mut f: impl FnMut(&mut [f64])) {
    let (n, w) = b.shape();
    if n == 0 || w == 0 {
        return;
    }
    if w == 1 {
        return f(b.as_mut_slice());
    }
    let mut cols = Buffer::stale(n * w);
    transpose_into(b.as_slice(), n, w, &mut cols);
    cols.chunks_exact_mut(n).for_each(&mut f);
    transpose_into(&cols, w, n, b.as_mut_slice());
}

#[inline]
pub(crate) fn scal(a: f64, x: &mut [f64]) {
    for v in x {
        *v *= a;
    }
}

pub(crate) const GROUP: usize = 4;

const LANES: usize = 8;

#[inline(always)]
pub fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[derive(Clone, Copy)]
struct Chunk([f64; LANES]);

impl Chunk {
    #[inline(always)]
    fn splat(value: f64) -> Self {
        Self([value; LANES])
    }

    #[inline(always)]
    fn load(src: &[f64; LANES]) -> Self {
        Self(*src)
    }

    #[inline(always)]
    fn store(self, dst: &mut [f64; LANES]) {
        *dst = self.0;
    }

    #[inline(always)]
    fn add_product(self, a: Self, b: Self) -> Self {
        Self(core::array::from_fn(|l| fused(a.0[l], b.0[l], self.0[l])))
    }

    #[inline(always)]
    fn sum(self) -> f64 {
        let a = self.0;
        ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
    }
}

#[inline(always)]
pub(crate) fn dots<const N: usize>(cols: [&[f64]; N], v: &[f64]) -> [f64; N] {
    let (chunks, rest) = v.as_chunks::<LANES>();
    let split = cols.map(|c| {
        let (head, tail) = c[..v.len()].as_chunks::<LANES>();
        (&head[..chunks.len()], tail)
    });
    let mut acc = [Chunk::splat(0.); N];
    for (i, x) in chunks.iter().enumerate() {
        let x = Chunk::load(x);
        for (a, (head, _)) in acc.iter_mut().zip(&split) {
            *a = a.add_product(x, Chunk::load(&head[i]));
        }
    }
    let mut out = [0f64; N];
    for ((o, a), (_, tail)) in out.iter_mut().zip(acc).zip(&split) {
        let mut t = 0.;
        for (x, y) in rest.iter().zip(*tail) {
            t = fused(*x, *y, t);
        }
        *o = a.sum() + t;
    }
    out
}

#[inline(always)]
pub(crate) fn axpys<const N: usize>(s: [f64; N], v: &[f64], cols: [&mut [f64]; N]) {
    let (chunks, rest) = v.as_chunks::<LANES>();
    let mut split = cols.map(|c| {
        let (head, tail) = c[..v.len()].as_chunks_mut::<LANES>();
        (&mut head[..chunks.len()], tail)
    });
    let factors = s.map(Chunk::splat);
    for (i, x) in chunks.iter().enumerate() {
        let x = Chunk::load(x);
        for ((head, _), f) in split.iter_mut().zip(factors) {
            let y = &mut head[i];
            Chunk::load(y).add_product(f, x).store(y);
        }
    }
    for ((_, tail), s) in split.iter_mut().zip(s) {
        for (y, x) in tail.iter_mut().zip(rest) {
            *y = fused(s, *x, *y);
        }
    }
}

#[inline(always)]
fn axpys_dots<const N: usize>(s: [f64; N], u: &[f64], v: &[f64], cols: [&mut [f64]; N]) -> [f64; N] {
    axpys_dots_from([Chunk::splat(0.); N], s, u, v, cols)
}

#[inline(always)]
fn axpys_dots_unit<const N: usize>(s: [f64; N], u: &[f64], v: &[f64], cols: [&mut [f64]; N]) -> [f64; N] {
    let mut lead = [1.; LANES];
    let Some((first, v_rest)) = v.split_first_chunk::<LANES>() else {
        lead[1..v.len()].copy_from_slice(&u[..v.len() - 1]);
        return axpys_dots(s, &lead[..v.len()], v, cols);
    };
    let (stored, u) = u.split_at(LANES - 1);
    lead[1..].copy_from_slice(stored);
    let mut acc = [Chunk::splat(0.); N];
    let mut factors = s.iter().zip(&mut acc);
    let cols = cols.map(|c| {
        let (head, rest) = c.split_first_chunk_mut::<LANES>().expect("columns as long as v");
        let (&s, acc) = factors.next().expect("one factor per column");
        let y = Chunk::load(head).add_product(Chunk::splat(s), Chunk::load(&lead));
        y.store(head);
        *acc = acc.add_product(Chunk::load(first), y);
        rest
    });
    axpys_dots_from(acc, s, u, v_rest, cols)
}

#[inline(always)]
fn axpys_dots_from<const N: usize>(mut acc: [Chunk; N], s: [f64; N], u: &[f64], v: &[f64], cols: [&mut [f64]; N]) -> [f64; N] {
    let (chunks, v_rest) = v.as_chunks::<LANES>();
    let (u_chunks, u_rest) = u[..v.len()].as_chunks::<LANES>();
    let mut split = cols.map(|c| {
        let (head, tail) = c[..v.len()].as_chunks_mut::<LANES>();
        (&mut head[..chunks.len()], tail)
    });
    let factors = s.map(Chunk::splat);
    for (i, (u, v)) in u_chunks.iter().zip(chunks).enumerate() {
        let (u, v) = (Chunk::load(u), Chunk::load(v));
        for (((head, _), f), a) in split.iter_mut().zip(factors).zip(&mut acc) {
            let entry = &mut head[i];
            let y = Chunk::load(entry).add_product(f, u);
            y.store(entry);
            *a = a.add_product(v, y);
        }
    }
    let mut out = [0f64; N];
    for (((o, a), (_, tail)), s) in out.iter_mut().zip(acc).zip(&mut split).zip(s) {
        let mut t = 0.;
        for ((y, u), v) in tail.iter_mut().zip(u_rest).zip(v_rest) {
            *y = fused(s, *u, *y);
            t = fused(*v, *y, t);
        }
        *o = a.sum() + t;
    }
    out
}

#[inline(always)]
pub(crate) fn reflect<const N: usize>(tail: &[f64], tau: f64, cols: [&mut [f64]; N]) {
    let mut parts = cols.map(|c| c.split_first_mut().expect("reflector on an empty column"));
    let w = dots(parts.each_ref().map(|(_, rest)| &**rest), tail);
    let mut s = [0f64; N];
    for ((s, (c0, _)), w) in s.iter_mut().zip(&mut parts).zip(w) {
        *s = -tau * (**c0 + w);
        **c0 += *s;
    }
    axpys(s, tail, parts.map(|(_, rest)| rest));
}

#[inline(always)]
pub(crate) fn group(cols: &[f64], m: usize, row: usize) -> [&[f64]; GROUP] {
    core::array::from_fn(|j| &cols[j * m + row..(j + 1) * m])
}

#[inline(always)]
pub(crate) fn columns_mut<const N: usize>(cols: &mut [f64], m: usize, row: usize) -> [&mut [f64]; N] {
    let mut columns = cols.chunks_exact_mut(m);
    core::array::from_fn(|_| &mut columns.next().expect("one chunk per column")[row..])
}

#[inline(always)]
fn array_mut<const N: usize>(slice: &mut [Option<f64>]) -> &mut [Option<f64>; N] {
    slice.try_into().expect("the caller matched the length")
}

pub(crate) fn reflect_columns(tail: &[f64], tau: f64, cols: &mut [f64], m: usize, row: usize) {
    let mut groups = cols.chunks_exact_mut(GROUP * m);
    for g in &mut groups {
        reflect::<GROUP>(tail, tau, columns_mut(g, m, row));
    }
    for c in groups.into_remainder().chunks_exact_mut(m) {
        reflect(tail, tau, [&mut c[row..]]);
    }
}

pub(crate) struct Deferred {
    few: [Option<f64>; Deferred::FEW],
    many: Vec<Option<f64>>,
}

impl Deferred {
    const FEW: usize = 32;

    pub fn new(n: usize) -> Self {
        Self { few: [None; Self::FEW], many: if n > Self::FEW { vec![None; n] } else { Vec::new() } }
    }

    #[inline(always)]
    fn owed(&mut self) -> &mut [Option<f64>] {
        if self.many.is_empty() { &mut self.few } else { &mut self.many }
    }

    pub fn settle(&mut self, j: usize, tail: &[f64], column: &mut [f64]) {
        if let Some(s) = self.owed()[j].take() {
            axpys([s], tail, [column]);
        }
    }

    pub fn eliminate(&mut self, a: &mut [f64], m: usize, i: usize, pivot: usize, end: usize) -> f64 {
        let (head, rest) = a.split_at_mut((i + 1) * m);
        let (done, column) = head.split_at_mut(i * m);
        let last: &[f64] = if i > 0 { &done[(i - 1) * m + i..] } else { &[] };
        let owed = self.owed();
        let (settled, column) = column.split_at_mut(i);
        let (alpha, tail) = column.split_first_mut().expect("pivot row inside the matrix");
        let mut other = None;
        if pivot != i {
            let (above, below) = rest[(pivot - i - 1) * m..(pivot - i) * m].split_at_mut(i);
            above.swap_with_slice(settled);
            let (entry, below) = below.split_first_mut().expect("columns of equal height");
            std::mem::swap(alpha, entry);
            owed.swap(i, pivot);
            other = Some(below);
        }
        let tau = match (owed[i].take(), other) {
            (Some(s), other) => {
                *alpha = fused(s, last[0], *alpha);
                let norm = match other {
                    Some(other) => exchange_axpy_nrm2(s, &last[1..], tail, other),
                    None => axpy_nrm2(s, &last[1..], tail),
                };
                larfg_of_norm(alpha, tail, norm)
            }
            (None, other) => {
                if let Some(other) = other {
                    tail.swap_with_slice(other);
                }
                larfg(alpha, tail)
            }
        };
        let (quads, singles) = owed[i + 1..end].as_chunks_mut::<GROUP>();
        let (grouped, single) = rest[..(end - i - 1) * m].split_at_mut(quads.len() * GROUP * m);
        for (owed, group) in quads.iter_mut().zip(grouped.chunks_exact_mut(GROUP * m)) {
            hand_over(owed, last, tail, tau, columns_mut(group, m, i));
        }
        match singles.len() {
            3 => hand_over(array_mut::<3>(singles), last, tail, tau, columns_mut(single, m, i)),
            2 => hand_over(array_mut::<2>(singles), last, tail, tau, columns_mut(single, m, i)),
            1 => hand_over(array_mut::<1>(singles), last, tail, tau, columns_mut(single, m, i)),
            _ => {}
        }
        tau
    }
}

#[inline(always)]
fn hand_over<const N: usize>(owed: &mut [Option<f64>; N], last: &[f64], tail: &[f64], tau: f64, cols: [&mut [f64]; N]) {
    let mut parts = cols.map(|c| c.split_first_mut().expect("reflector on an empty column"));
    let factors = owed.map(|s| s.unwrap_or(0.));
    let pending = owed.iter().filter(|s| s.is_some()).count();
    if pending == N {
        for ((c0, _), s) in parts.iter_mut().zip(factors) {
            **c0 = fused(s, last[0], **c0);
        }
    } else if pending > 0 {
        for ((c0, rest), s) in parts.iter_mut().zip(owed.iter_mut()) {
            if let Some(s) = s.take() {
                **c0 = fused(s, last[0], **c0);
                axpys([s], &last[1..], [&mut **rest]);
            }
        }
    }
    if tau == 0. {
        if pending == N {
            axpys(factors, &last[1..], parts.map(|(_, rest)| rest));
        }
        *owed = [None; N];
        return;
    }
    let w = if pending == N {
        axpys_dots(factors, &last[1..], tail, parts.each_mut().map(|(_, rest)| &mut **rest))
    } else {
        dots(parts.each_ref().map(|(_, rest)| &**rest), tail)
    };
    for ((owed, (c0, _)), w) in owed.iter_mut().zip(&mut parts).zip(w) {
        let s = -tau * (**c0 + w);
        **c0 += s;
        *owed = Some(s);
    }
}

#[inline(always)]
fn reflect_all<const N: usize>(a: &[f64], m: usize, taus: &[f64], backward: bool, mut cols: [&mut [f64]; N]) {
    let tail = |i: usize| &a[i * m + i + 1..(i + 1) * m];
    if !backward {
        let mut owed = [None; N];
        for (i, &tau) in taus.iter().enumerate() {
            let last = if i > 0 { tail(i - 1) } else { &[] };
            hand_over(&mut owed, last, tail(i), tau, cols.each_mut().map(|c| &mut c[i..]));
        }
        let k = taus.len();
        for (s, c) in owed.into_iter().zip(cols) {
            if let Some(s) = s {
                axpys([s], tail(k - 1), [&mut c[k..]]);
            }
        }
        return;
    }
    let mut owed: Option<[f64; N]> = None;
    let settle = |i: usize, s: [f64; N], cols: &mut [&mut [f64]; N]| {
        for (c, s) in cols.iter_mut().zip(s) {
            c[i] += s;
        }
        axpys(s, tail(i), cols.each_mut().map(|c| &mut c[i + 1..]));
    };
    for (i, &tau) in taus.iter().enumerate().rev() {
        if tau == 0. {
            if let Some(s) = owed.take() {
                settle(i + 1, s, &mut cols);
            }
            continue;
        }
        let w = match owed {
            Some(s) => axpys_dots_unit(s, tail(i + 1), tail(i), cols.each_mut().map(|c| &mut c[i + 1..])),
            None => dots(cols.each_ref().map(|c| &c[i + 1..]), tail(i)),
        };
        let mut s = [0f64; N];
        for ((s, c), w) in s.iter_mut().zip(&cols).zip(w) {
            *s = -tau * (c[i] + w);
        }
        owed = Some(s);
    }
    if let Some(s) = owed {
        settle(0, s, &mut cols);
    }
}

pub(crate) fn reflect_all_columns(a: &[f64], m: usize, taus: &[f64], backward: bool, cols: &mut [f64]) {
    for group in cols.chunks_mut(GROUP * m) {
        match group.len() / m {
            4 => reflect_all::<4>(a, m, taus, backward, columns_mut(group, m, 0)),
            3 => reflect_all::<3>(a, m, taus, backward, columns_mut(group, m, 0)),
            2 => reflect_all::<2>(a, m, taus, backward, columns_mut(group, m, 0)),
            _ => reflect_all::<1>(a, m, taus, backward, columns_mut(group, m, 0)),
        }
    }
}

pub(crate) fn scaled_products(cols: &[f64], m: usize, row: usize, v: &[f64], scale: f64, out: &mut [f64]) {
    let (quads, singles) = out.as_chunks_mut::<GROUP>();
    let (grouped, single) = cols.split_at(quads.len() * GROUP * m);
    for (dst, g) in quads.iter_mut().zip(grouped.chunks_exact(GROUP * m)) {
        *dst = dots(group(g, m, row), v).map(|p| scale * p);
    }
    for (dst, c) in singles.iter_mut().zip(single.chunks_exact(m)) {
        *dst = scale * dots([&c[row..]], v)[0];
    }
}

#[inline(always)]
fn finish_squares(mut acc: [f64; 4], tail: &[f64], prepare: impl Fn(f64) -> f64) -> f64 {
    let lanes: &[usize] = match tail.len() {
        1 => &[3],
        2 => &[2, 3],
        3 => &[0, 1, 3],
        _ => &[],
    };
    for (&lane, &v) in lanes.iter().zip(tail) {
        let v = prepare(v);
        acc[lane] = v.mul_add(v, acc[lane]);
    }
    (acc[0] + acc[2]) + (acc[1] + acc[3])
}

#[inline(always)]
fn fused_sum_of_squares(x: &[f64], prepare: impl Fn(f64) -> f64) -> f64 {
    let (chunks, tail) = x.as_chunks::<4>();
    let mut acc = [0f64; 4];
    for chunk in chunks {
        for (sum, &v) in acc.iter_mut().zip(chunk) {
            let v = prepare(v);
            *sum = v.mul_add(v, *sum);
        }
    }
    finish_squares(acc, tail, prepare)
}

pub fn nrm2(x: &[f64]) -> f64 {
    root_of_squares(fused_sum_of_squares(x, |v| v), x)
}

#[inline]
fn root_of_squares(ss: f64, x: &[f64]) -> f64 {
    const DIRECT_MIN: f64 = f64::from_bits(123 << 52);
    const UP: f64 = f64::from_bits(1623 << 52);
    const DOWN: f64 = f64::from_bits(423 << 52);
    if (DIRECT_MIN..=f64::MAX).contains(&ss) {
        return ss.sqrt();
    }
    if ss.is_nan() {
        return f64::NAN;
    }
    let largest = x.iter().fold(0f64, |m, v| m.max(v.abs()));
    if largest == 0. || largest.is_infinite() {
        return largest;
    }
    let (scale, unscale) = if ss < DIRECT_MIN { (UP, DOWN) } else { (DOWN, UP) };
    fused_sum_of_squares(x, |v| v * scale).sqrt() * unscale
}

pub(crate) fn column_nrm2s(cols: &[f64], m: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(cols.len() / m);
    let mut groups = cols.chunks_exact(GROUP * m);
    for g in &mut groups {
        let columns = group(g, m, 0);
        let split = columns.map(|c| c.as_chunks::<4>());
        let [(first, _), ..] = split;
        let mut acc = [[0f64; 4]; GROUP];
        for i in 0..first.len() {
            for (sums, (chunks, _)) in acc.iter_mut().zip(&split) {
                let chunk = &chunks[i];
                *sums = std::array::from_fn(|l| chunk[l].mul_add(chunk[l], sums[l]));
            }
        }
        for ((sums, (_, tail)), column) in acc.into_iter().zip(split).zip(columns) {
            out.push(root_of_squares(finish_squares(sums, tail, |v| v), column));
        }
    }
    out.extend(groups.remainder().chunks_exact(m).map(nrm2));
    out
}

fn axpy_nrm2(a: f64, x: &[f64], y: &mut [f64]) -> f64 {
    let (x_chunks, x_tail) = x[..y.len()].as_chunks::<4>();
    let (chunks, tail) = y.as_chunks_mut::<4>();
    let mut acc = [0f64; 4];
    for (chunk, x) in chunks.iter_mut().zip(x_chunks) {
        for l in 0..4 {
            let v = fused(a, x[l], chunk[l]);
            chunk[l] = v;
            acc[l] = v.mul_add(v, acc[l]);
        }
    }
    for (v, x) in tail.iter_mut().zip(x_tail) {
        *v = fused(a, *x, *v);
    }
    let ss = finish_squares(acc, tail, |v| v);
    root_of_squares(ss, y)
}

fn exchange_axpy_nrm2(a: f64, x: &[f64], y: &mut [f64], z: &mut [f64]) -> f64 {
    let (x_chunks, x_tail) = x[..y.len()].as_chunks::<4>();
    let (z_chunks, z_tail) = z[..y.len()].as_chunks_mut::<4>();
    let (chunks, tail) = y.as_chunks_mut::<4>();
    let mut acc = [0f64; 4];
    for ((chunk, z), x) in chunks.iter_mut().zip(z_chunks).zip(x_chunks) {
        let old = *chunk;
        for l in 0..4 {
            let v = fused(a, x[l], z[l]);
            chunk[l] = v;
            acc[l] = v.mul_add(v, acc[l]);
        }
        *z = old;
    }
    for ((v, z), x) in tail.iter_mut().zip(z_tail).zip(x_tail) {
        std::mem::swap(v, z);
        *v = fused(a, *x, *v);
    }
    let ss = finish_squares(acc, tail, |v| v);
    root_of_squares(ss, y)
}

#[inline]
pub(crate) fn lapy2(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return if y.is_nan() { y } else { x };
    }
    let (xa, ya) = (x.abs(), y.abs());
    let (w, z) = (xa.max(ya), xa.min(ya));
    if z == 0. || w > f64::MAX { w } else { w * (1. + (z / w) * (z / w)).sqrt() }
}

pub(crate) fn larfg(alpha: &mut f64, x: &mut [f64]) -> f64 {
    if x.is_empty() {
        return 0.;
    }
    let xnorm = nrm2(x);
    larfg_of_norm(alpha, x, xnorm)
}

fn larfg_of_norm(alpha: &mut f64, x: &mut [f64], mut xnorm: f64) -> f64 {
    if xnorm == 0. {
        return 0.;
    }
    const SAFMIN: f64 = SAFE_MIN / LAPACK_EPS;
    let mut beta = -lapy2(*alpha, xnorm).copysign(*alpha);
    let mut knt = 0;
    if beta.abs() < SAFMIN {
        let rsafmn = 1. / SAFMIN;
        loop {
            knt += 1;
            scal(rsafmn, x);
            beta *= rsafmn;
            *alpha *= rsafmn;
            if !(beta.abs() < SAFMIN && knt < 20) {
                break;
            }
        }
        xnorm = nrm2(x);
        beta = -lapy2(*alpha, xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    scal(1. / (*alpha - beta), x);
    for _ in 0..knt {
        beta *= SAFMIN;
    }
    *alpha = beta;
    tau
}

#[inline]
pub(crate) fn iamax(x: &[f64]) -> usize {
    let mut best = 0;
    let mut peak = match x.first() {
        Some(v) => v.abs(),
        None => return 0,
    };
    for (i, v) in x.iter().enumerate().skip(1) {
        if v.abs() > peak {
            peak = v.abs();
            best = i;
        }
    }
    best
}
