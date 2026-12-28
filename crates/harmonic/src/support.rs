use std::cell::RefCell;

use eqfind_core::Mat;
use eqfind_core::linalg::{LinAlgError, norm, svd};

const BLOCK: usize = 4;

#[inline(always)]
pub(crate) fn muladd(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f64; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            acc[k] = muladd(x[k], y[k], acc[k]);
        }
    }
    let mut tail = 0.;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + tail
}

#[inline]
pub(crate) fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = muladd(a, xi, *yi);
    }
}

#[inline]
fn norm2(v: &[f64]) -> f64 {
    let squares = dot(v, v);
    if (1e-280..1e280).contains(&squares) { squares.sqrt() } else { norm(v) }
}

#[inline]
fn dots(columns: &[&[f64]], x: &[f64], out: &mut [f64; BLOCK]) {
    if let [a, b, c, d] = *columns {
        let (xc, xt) = x.as_chunks::<4>();
        let ((ac, at), (bc, bt), (cc, ct), (dc, dt)) = (a.as_chunks::<4>(), b.as_chunks::<4>(), c.as_chunks::<4>(), d.as_chunks::<4>());
        let mut acc = [[0f64; 4]; BLOCK];
        for ((((xs, pa), pb), pc), pd) in xc.iter().zip(ac).zip(bc).zip(cc).zip(dc) {
            for lane in 0..4 {
                acc[0][lane] = muladd(pa[lane], xs[lane], acc[0][lane]);
                acc[1][lane] = muladd(pb[lane], xs[lane], acc[1][lane]);
                acc[2][lane] = muladd(pc[lane], xs[lane], acc[2][lane]);
                acc[3][lane] = muladd(pd[lane], xs[lane], acc[3][lane]);
            }
        }
        for ((o, lanes), tail) in out.iter_mut().zip(acc).zip([at, bt, ct, dt]) {
            let mut rest = 0.;
            for (v, xv) in tail.iter().zip(xt) {
                rest += v * xv;
            }
            *o = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + rest;
        }
    } else {
        for (o, column) in out.iter_mut().zip(columns) {
            *o = dot(column, x);
        }
    }
}

#[inline]
fn subtract(columns: &[&[f64]], weights: &[f64; BLOCK], x: &mut [f64]) {
    if let [a, b, c, d] = *columns {
        let n = x.len();
        let (a, b, c, d) = (&a[..n], &b[..n], &c[..n], &d[..n]);
        let [wa, wb, wc, wd] = weights.map(|w| -w);
        for i in 0..n {
            x[i] = muladd(wd, d[i], muladd(wc, c[i], muladd(wb, b[i], muladd(wa, a[i], x[i]))));
        }
    } else {
        for (column, &w) in columns.iter().zip(weights) {
            axpy(-w, column, x);
        }
    }
}

#[inline]
fn dots_pair(columns: &[&[f64]; BLOCK], xa: &[f64], xb: &[f64]) -> ([f64; BLOCK], [f64; BLOCK]) {
    let n = xa.len();
    let [a, b, c, d] = columns.map(|column| &column[..n]);
    let xb = &xb[..n];
    let mut acc = [[0f64; 4]; 2 * BLOCK];
    let whole = n - n % 4;
    for at in (0..whole).step_by(4) {
        let (pa, pb, pc, pd) = (&a[at..at + 4], &b[at..at + 4], &c[at..at + 4], &d[at..at + 4]);
        let (ya, yb) = (&xa[at..at + 4], &xb[at..at + 4]);
        for lane in 0..4 {
            acc[0][lane] = muladd(pa[lane], ya[lane], acc[0][lane]);
            acc[1][lane] = muladd(pb[lane], ya[lane], acc[1][lane]);
            acc[2][lane] = muladd(pc[lane], ya[lane], acc[2][lane]);
            acc[3][lane] = muladd(pd[lane], ya[lane], acc[3][lane]);
            acc[4][lane] = muladd(pa[lane], yb[lane], acc[4][lane]);
            acc[5][lane] = muladd(pb[lane], yb[lane], acc[5][lane]);
            acc[6][lane] = muladd(pc[lane], yb[lane], acc[6][lane]);
            acc[7][lane] = muladd(pd[lane], yb[lane], acc[7][lane]);
        }
    }
    let mut out = acc.map(|lanes| (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]));
    for at in whole..n {
        for (which, column) in [a, b, c, d].into_iter().enumerate() {
            out[which] += column[at] * xa[at];
            out[BLOCK + which] += column[at] * xb[at];
        }
    }
    ([out[0], out[1], out[2], out[3]], [out[4], out[5], out[6], out[7]])
}

#[inline]
fn subtract_pair(columns: &[&[f64]; BLOCK], wa: &[f64; BLOCK], wb: &[f64; BLOCK], xa: &mut [f64], xb: &mut [f64]) {
    let n = xa.len();
    let [a, b, c, d] = columns.map(|column| &column[..n]);
    let xb = &mut xb[..n];
    let (wa, wb) = (wa.map(|w| -w), wb.map(|w| -w));
    for i in 0..n {
        xa[i] = muladd(wa[3], d[i], muladd(wa[2], c[i], muladd(wa[1], b[i], muladd(wa[0], a[i], xa[i]))));
        xb[i] = muladd(wb[3], d[i], muladd(wb[2], c[i], muladd(wb[1], b[i], muladd(wb[0], a[i], xb[i]))));
    }
}

pub(crate) fn max_abs(v: &[f64]) -> f64 {
    let mut peak = 0f64;
    let mut nan = false;
    for &x in v {
        nan |= x.is_nan();
        peak = peak.max(x.abs());
    }
    if nan { f64::NAN } else { peak }
}

pub(crate) fn rank(s: &[f64], tol: f64) -> usize {
    s.first().map_or(0, |&top| s.iter().filter(|&&v| v > top * tol).count())
}

#[derive(Clone, Debug)]
pub(crate) struct Cols {
    rows: usize,
    data: Vec<f64>,
}

impl Cols {
    pub fn with_capacity(rows: usize, cols: usize) -> Cols {
        Cols { rows, data: Vec::with_capacity(rows * cols) }
    }

    pub fn ones(rows: usize) -> Cols {
        Cols { rows, data: vec![1.; rows] }
    }

    pub fn from_mat(x: &Mat) -> Cols {
        let (rows, cols) = x.shape();
        let mut data = Vec::with_capacity(rows * cols);
        for j in 0..cols {
            data.extend(x.col_iter(j));
        }
        Cols { rows, data }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.data.len().checked_div(self.rows).unwrap_or(0)
    }

    #[inline]
    pub fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.rows..(j + 1) * self.rows]
    }

    #[inline]
    pub fn col_mut(&mut self, j: usize) -> &mut [f64] {
        &mut self.data[j * self.rows..(j + 1) * self.rows]
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        self.data.chunks_exact(self.rows.max(1))
    }

    pub fn push(&mut self, col: &[f64]) {
        debug_assert_eq!(col.len(), self.rows);
        self.data.extend_from_slice(col);
    }

    pub fn push_iter(&mut self, col: impl IntoIterator<Item = f64>) {
        self.data.extend(col);
        debug_assert_eq!(self.data.len() % self.rows.max(1), 0);
    }

    pub fn append(&mut self, other: &Cols) {
        debug_assert_eq!(other.rows, self.rows);
        self.data.extend_from_slice(&other.data);
    }

    pub fn truncate(&mut self, cols: usize) {
        self.data.truncate(cols * self.rows);
    }

    pub fn matvec(&self, coef: &[f64]) -> Vec<f64> {
        debug_assert_eq!(coef.len(), self.cols());
        let mut out = vec![0.; self.rows];
        let columns: Vec<&[f64]> = self.iter().collect();
        for (group, weights) in columns.chunks(BLOCK).zip(coef.chunks(BLOCK)) {
            let mut negated = [0.; BLOCK];
            for (n, w) in negated.iter_mut().zip(weights) {
                *n = -w;
            }
            subtract(group, &negated, &mut out);
        }
        out
    }
}

pub(crate) fn affine(x: &Cols) -> Cols {
    let mut out = Cols::with_capacity(x.rows(), x.cols() + 1);
    out.data.resize(x.rows(), 1.);
    out.append(x);
    out
}

pub(crate) fn deflate(q: &[&[f64]], x: &mut [f64]) {
    for group in q.chunks(BLOCK) {
        let mut along = [0.; BLOCK];
        dots(group, x, &mut along);
        subtract(group, &along, x);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Qr {
    rows: usize,
    reflectors: Vec<f64>,
    tau: Vec<f64>,
    wy: Vec<[f64; BLOCK * BLOCK]>,
    r: Vec<f64>,
    extremes: Vec<(f64, f64)>,
    work: [Vec<f64>; 2],
}

#[inline]
fn mix(t: &[f64; BLOCK * BLOCK], along: &[f64; BLOCK], count: usize, transposed: bool) -> [f64; BLOCK] {
    let mut mixed = [0.; BLOCK];
    for i in 0..count {
        mixed[i] = if transposed { (0..=i).map(|l| t[l * BLOCK + i] * along[l]).sum() } else { (i..count).map(|l| t[i * BLOCK + l] * along[l]).sum() };
    }
    mixed
}

impl Qr {
    pub fn new(rows: usize) -> Qr {
        Qr { rows, reflectors: Vec::new(), tau: Vec::new(), wy: Vec::new(), r: Vec::new(), extremes: Vec::new(), work: [vec![0.; rows], vec![0.; rows]] }
    }

    pub fn len(&self) -> usize {
        self.tau.len()
    }

    fn block(&self, block: usize) -> ([&[f64]; BLOCK], usize, usize) {
        let first = block * BLOCK;
        let count = (self.len() - first).min(BLOCK);
        let mut columns: [&[f64]; BLOCK] = [&[]; BLOCK];
        for (i, column) in columns.iter_mut().enumerate().take(count) {
            *column = &self.reflectors[(first + i) * self.rows + first..(first + i + 1) * self.rows];
        }
        (columns, count, first)
    }

    fn blocks(&self) -> usize {
        self.len().div_ceil(BLOCK)
    }

    fn apply(&self, v: &mut [f64], transposed: bool, last: usize) {
        let mut step = |block: usize| {
            let (columns, count, first) = self.block(block);
            let mut along = [0.; BLOCK];
            dots(&columns[..count], &v[first..], &mut along);
            subtract(&columns[..count], &mix(&self.wy[block], &along, count, transposed), &mut v[first..]);
        };
        if transposed {
            (0..last).for_each(&mut step);
        } else {
            (0..last).rev().for_each(&mut step);
        }
    }

    pub fn apply_qt(&self, v: &mut [f64]) {
        self.apply(v, true, self.blocks());
    }

    fn apply_qt_pair(&self, a: &mut [f64], b: &mut [f64]) {
        for block in 0..self.blocks() {
            let (columns, count, first) = self.block(block);
            let t = &self.wy[block];
            if count == BLOCK {
                let (along_a, along_b) = dots_pair(&columns, &a[first..], &b[first..]);
                subtract_pair(&columns, &mix(t, &along_a, count, true), &mix(t, &along_b, count, true), &mut a[first..], &mut b[first..]);
            } else {
                for v in [&mut *a, &mut *b] {
                    let mut along = [0.; BLOCK];
                    dots(&columns[..count], &v[first..], &mut along);
                    subtract(&columns[..count], &mix(t, &along, count, true), &mut v[first..]);
                }
            }
        }
    }

    fn append(&mut self, work: &mut [f64]) {
        let j = self.len();
        let alpha = work[j];
        let below = norm2(&work[j + 1..]);
        let (beta, tau) = if below == 0. {
            work[j + 1..].fill(0.);
            (alpha, 0.)
        } else {
            let beta = -alpha.hypot(below).copysign(alpha);
            let scale = 1. / (alpha - beta);
            work[j + 1..].iter_mut().for_each(|v| *v *= scale);
            (beta, (beta - alpha) / beta)
        };
        let (mut smallest, mut largest) = self.extremes.last().copied().unwrap_or((f64::INFINITY, 0.));
        smallest = if smallest.is_nan() || beta.is_nan() { f64::NAN } else { smallest.min(beta.abs()) };
        let peak = max_abs(&work[..j]).max(beta.abs());
        largest = if largest.is_nan() || peak.is_nan() || beta.is_nan() { f64::NAN } else { largest.max(peak) };
        self.extremes.push((smallest, largest));
        self.r.extend_from_slice(&work[..j]);
        self.r.push(beta);
        work[..j].fill(0.);
        work[j] = 1.;
        let (at, first) = (j % BLOCK, j - j % BLOCK);
        if at == 0 {
            self.wy.push([0.; BLOCK * BLOCK]);
        }
        let mut overlap = [0.; BLOCK];
        for (i, o) in overlap.iter_mut().enumerate().take(at) {
            *o = dot(&self.reflectors[(first + i) * self.rows + j..(first + i + 1) * self.rows], &work[j..]);
        }
        let t = self.wy.last_mut().expect("a block was just opened");
        for l in 0..at {
            t[l * BLOCK + at] = -tau * (l..at).map(|m| t[l * BLOCK + m] * overlap[m]).sum::<f64>();
        }
        t[at * BLOCK + at] = tau;
        self.reflectors.extend_from_slice(work);
        self.tau.push(tau);
    }

    pub fn push(&mut self, col: &[f64]) {
        assert!(self.len() < self.rows, "more columns than rows");
        let mut work = std::mem::take(&mut self.work[0]);
        work.copy_from_slice(col);
        self.apply_qt(&mut work);
        self.append(&mut work);
        self.work[0] = work;
    }

    fn push_pair(&mut self, first: &[f64], second: &[f64]) {
        let j = self.len();
        assert!(j + 1 < self.rows, "more columns than rows");
        let [mut a, mut b] = std::mem::take(&mut self.work);
        a.copy_from_slice(first);
        b.copy_from_slice(second);
        self.apply_qt_pair(&mut a, &mut b);
        self.append(&mut a);
        let (reflector, tau) = (&self.reflectors[j * self.rows + j..], self.tau[j]);
        if tau != 0. {
            let w = tau * dot(reflector, &b[j..]);
            axpy(-w, reflector, &mut b[j..]);
        }
        self.append(&mut b);
        self.work = [a, b];
    }

    pub fn extend(&mut self, b: &Cols) {
        let mut j = self.len();
        while j + 1 < b.cols() {
            self.push_pair(b.col(j), b.col(j + 1));
            j += 2;
        }
        if j < b.cols() {
            self.push(b.col(j));
        }
    }

    pub fn truncate(&mut self, cols: usize) {
        self.reflectors.truncate(cols * self.rows);
        self.tau.truncate(cols);
        self.r.truncate(cols * (cols + 1) / 2);
        self.extremes.truncate(cols);
        self.wy.truncate(cols.div_ceil(BLOCK));
    }

    fn r_col(&self, j: usize) -> &[f64] {
        &self.r[j * (j + 1) / 2..(j + 1) * (j + 2) / 2]
    }

    pub fn deficient(&self) -> bool {
        self.extremes.last().is_some_and(|&(smallest, largest)| smallest <= 1e-10 * largest)
    }

    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, LinAlgError> {
        let k = self.len();
        if (0..k).any(|j| self.r_col(j)[j] == 0.) {
            return Err(LinAlgError::Singular);
        }
        let mut x = rhs[..k].to_vec();
        for j in (0..k).rev() {
            let column = self.r_col(j);
            x[j] /= column[j];
            let xj = x[j];
            axpy(-xj, &column[..j], &mut x[..j]);
        }
        Ok(x)
    }

    fn r_mat(&self) -> Mat {
        let k = self.len();
        let mut out = Mat::zeros(k, k);
        for j in 0..k {
            for (i, &v) in self.r_col(j).iter().enumerate() {
                out[(i, j)] = v;
            }
        }
        out
    }

    fn apply_q(&self, coefficients: &[f64], out: &mut [f64]) {
        let filled = coefficients.len();
        out[..filled].copy_from_slice(coefficients);
        out[filled..].fill(0.);
        self.apply(out, false, filled.div_ceil(BLOCK).min(self.blocks()));
    }

    fn q(&self) -> Cols {
        let k = self.len();
        let mut out = Cols::with_capacity(self.rows, k);
        let mut unit = vec![0.; k];
        let mut column = vec![0.; self.rows];
        for j in 0..k {
            unit[j] = 1.;
            self.apply_q(&unit[..j + 1], &mut column);
            unit[j] = 0.;
            out.push(&column);
        }
        out
    }

    pub fn space(&self) -> Result<(Cols, bool), LinAlgError> {
        if !self.deficient() {
            return Ok((self.q(), true));
        }
        let k = self.len();
        let f = svd(&self.r_mat())?;
        let p = rank(&f.s, 1e-11);
        let mut basis = Cols::with_capacity(self.rows, p);
        let mut direction = vec![0.; k];
        let mut column = vec![0.; self.rows];
        for i in 0..p {
            for (row, d) in direction.iter_mut().enumerate() {
                *d = f.u[(row, i)];
            }
            self.apply_q(&direction, &mut column);
            basis.push(&column);
        }
        Ok((basis, false))
    }

    fn r_dense(&self) -> Result<Vec<f64>, LinAlgError> {
        let k = self.len();
        let mut dense = vec![0.; k * k];
        for j in 0..k {
            dense[j * k..j * k + j + 1].copy_from_slice(self.r_col(j));
        }
        if dense.iter().all(|v| v.is_finite()) { Ok(dense) } else { Err(LinAlgError::NotConverged) }
    }

    pub fn truncated_solve(&self, qty: &[f64], tol: f64) -> Result<Vec<f64>, LinAlgError> {
        let k = self.len();
        let mut dense = self.r_dense()?;
        if let Some((x, _)) = bidiagonal_solve(&mut dense, k, &qty[..k], tol) {
            return Ok(x);
        }
        let f = svd(&self.r_mat())?;
        let mut x = vec![0.; k];
        for i in 0..rank(&f.s, tol) {
            let t = (0..k).map(|row| f.u[(row, i)] * qty[row]).sum::<f64>() / f.s[i];
            axpy(t, f.vt.row(i), &mut x);
        }
        Ok(x)
    }

    pub fn singular_values(&self) -> Result<Vec<f64>, LinAlgError> {
        let k = self.len();
        let mut dense = self.r_dense()?;
        match bidiagonal_solve(&mut dense, k, &vec![0.; k], 0.) {
            Some((_, mut s)) => {
                s.sort_by(|a, b| b.total_cmp(a));
                Ok(s)
            }
            None => Ok(svd(&self.r_mat())?.s),
        }
    }

    pub fn right_singular(&self) -> Result<(Vec<f64>, Mat), LinAlgError> {
        let f = svd(&self.r_mat())?;
        Ok((f.s, f.vt))
    }
}

#[inline]
fn rotation(f: f64, g: f64) -> (f64, f64, f64) {
    let size = f.abs().max(g.abs());
    let r = if (1e-140..1e140).contains(&size) { (f * f + g * g).sqrt() } else { f.hypot(g) };
    if r == 0. { (1., 0., 0.) } else { (f / r, g / r, r) }
}

thread_local! {
    static TURNS: RefCell<Vec<(u32, u32, f64, f64)>> = const { RefCell::new(Vec::new()) };
}

fn bidiagonal_solve(a: &mut [f64], k: usize, rhs: &[f64], tol: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    TURNS.with_borrow_mut(|turns| {
        turns.clear();
        bidiagonal_solve_with(a, k, rhs, tol, turns)
    })
}

fn bidiagonal_solve_with(a: &mut [f64], k: usize, rhs: &[f64], tol: f64, turns: &mut Vec<(u32, u32, f64, f64)>) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut g = rhs.to_vec();
    let (mut d, mut e) = (vec![0.; k], vec![0.; k]);
    let mut right = vec![0.; k * k];
    let mut right_tau = vec![0.; k];
    let mut mixed = vec![0.; k];
    for i in 0..k {
        let (head, tail) = a.split_at_mut((i + 1) * k);
        let column = &mut head[i * k + i..];
        let (alpha, below) = (column[0], norm2(&column[1..]));
        if below == 0. {
            d[i] = alpha;
        } else {
            let beta = -alpha.hypot(below).copysign(alpha);
            let (tau, scale) = ((beta - alpha) / beta, 1. / (alpha - beta));
            column[1..].iter_mut().for_each(|v| *v *= scale);
            column[0] = 1.;
            for other in tail.chunks_exact_mut(k) {
                let w = tau * dot(column, &other[i..]);
                axpy(-w, column, &mut other[i..]);
            }
            let w = tau * dot(column, &g[i..]);
            axpy(-w, column, &mut g[i..]);
            d[i] = beta;
        }
        if i + 1 >= k {
            break;
        }
        let row = &mut right[i * k + i + 1..(i + 1) * k];
        for (c, v) in row.iter_mut().enumerate() {
            *v = a[(i + 1 + c) * k + i];
        }
        let (alpha, beyond) = (row[0], norm2(&row[1..]));
        if beyond == 0. {
            e[i] = alpha;
            row.fill(0.);
            continue;
        }
        let beta = -alpha.hypot(beyond).copysign(alpha);
        let (tau, scale) = ((beta - alpha) / beta, 1. / (alpha - beta));
        row[1..].iter_mut().for_each(|v| *v *= scale);
        row[0] = 1.;
        let below = &mut mixed[..k - i - 1];
        below.fill(0.);
        for (c, &v) in row.iter().enumerate() {
            axpy(v, &a[(i + 1 + c) * k + i + 1..(i + 2 + c) * k], below);
        }
        for (c, &v) in row.iter().enumerate() {
            axpy(-tau * v, below, &mut a[(i + 1 + c) * k + i + 1..(i + 2 + c) * k]);
        }
        e[i] = beta;
        right_tau[i] = tau;
    }
    let (eps, tiny) = (f64::EPSILON, 2f64.powi(-966));
    let mut p = k;
    let mut sweeps = 0;
    while p > 0 {
        if sweeps > 75 * k {
            return None;
        }
        let mut split = p - 1;
        while split > 0 {
            if e[split - 1].abs() <= tiny + eps * (d[split - 1].abs() + d[split].abs()) {
                e[split - 1] = 0.;
                break;
            }
            split -= 1;
        }
        if split == p - 1 {
            p -= 1;
            sweeps = 0;
            continue;
        }
        let mut zero = p;
        while zero > split {
            let around = if zero < p { e[zero - 1].abs() } else { 0. } + if zero > split + 1 { e[zero - 2].abs() } else { 0. };
            if d[zero - 1].abs() <= tiny + eps * around {
                d[zero - 1] = 0.;
                break;
            }
            zero -= 1;
        }
        if zero == p {
            let mut f = e[p - 2];
            e[p - 2] = 0.;
            for j in (split..p - 1).rev() {
                let (cs, sn, r) = rotation(d[j], f);
                d[j] = r;
                if j != split {
                    f = -sn * e[j - 1];
                    e[j - 1] *= cs;
                }
                turns.push((j as u32, (p - 1) as u32, cs, sn));
            }
        } else if zero > split {
            let mut f = e[zero - 1];
            e[zero - 1] = 0.;
            for j in zero..p {
                let (cs, sn, r) = rotation(d[j], f);
                d[j] = r;
                f = -sn * e[j];
                e[j] *= cs;
                (g[j], g[zero - 1]) = (cs * g[j] + sn * g[zero - 1], -sn * g[j] + cs * g[zero - 1]);
            }
        } else {
            let scale = d[p - 1].abs().max(d[p - 2].abs()).max(e[p - 2].abs()).max(d[split].abs()).max(e[split].abs());
            let (sp, spm1, epm1, sk, ek) = (d[p - 1] / scale, d[p - 2] / scale, e[p - 2] / scale, d[split] / scale, e[split] / scale);
            let b = ((spm1 + sp) * (spm1 - sp) + epm1 * epm1) / 2.;
            let c = (sp * epm1) * (sp * epm1);
            let mut shift = 0.;
            if b != 0. || c != 0. {
                shift = (b * b + c).sqrt();
                if b < 0. {
                    shift = -shift;
                }
                shift = c / (b + shift);
            }
            let mut f = (sk + sp) * (sk - sp) + shift;
            let mut chase = sk * ek;
            for j in split..p - 1 {
                let (cs, sn, r) = rotation(f, chase);
                if j != split {
                    e[j - 1] = r;
                }
                f = cs * d[j] + sn * e[j];
                e[j] = cs * e[j] - sn * d[j];
                chase = sn * d[j + 1];
                d[j + 1] *= cs;
                turns.push((j as u32, (j + 1) as u32, cs, sn));
                let (cs, sn, r) = rotation(f, chase);
                d[j] = r;
                f = cs * e[j] + sn * d[j + 1];
                d[j + 1] = -sn * e[j] + cs * d[j + 1];
                chase = sn * e[j + 1];
                e[j + 1] *= cs;
                (g[j], g[j + 1]) = (cs * g[j] + sn * g[j + 1], -sn * g[j] + cs * g[j + 1]);
            }
            e[p - 2] = f;
            sweeps += 1;
        }
    }
    let top = d.iter().fold(0f64, |m, v| m.max(v.abs()));
    let mut x: Vec<f64> = d.iter().zip(&g).map(|(&s, &v)| if s.abs() > top * tol { v / s } else { 0. }).collect();
    for &(i, j, cs, sn) in turns.iter().rev() {
        let (i, j) = (i as usize, j as usize);
        (x[i], x[j]) = (cs * x[i] - sn * x[j], sn * x[i] + cs * x[j]);
    }
    for i in (0..k.saturating_sub(1)).rev() {
        let row = &right[i * k + i + 1..(i + 1) * k];
        let w = right_tau[i] * dot(row, &x[i + 1..]);
        axpy(-w, row, &mut x[i + 1..]);
    }
    d.iter_mut().for_each(|v| *v = v.abs());
    Some((x, d))
}

pub(crate) struct Projection {
    pub coef: Vec<f64>,
    pub residual: Vec<f64>,
}

pub(crate) fn projection(b: &Cols, y: &[f64], factor: &mut Qr) -> Result<Projection, LinAlgError> {
    factor.extend(b);
    let mut qty = y.to_vec();
    factor.apply_qt(&mut qty);
    let coef = if factor.deficient() { factor.truncated_solve(&qty, 1e-11)? } else { factor.solve(&qty)? };
    let mut residual = b.matvec(&coef);
    for (r, &v) in residual.iter_mut().zip(y) {
        *r = v - *r;
    }
    Ok(Projection { coef, residual })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::linalg::{lstsq, qr};

    fn table(rows: usize, cols: usize, seed: u64) -> Cols {
        let mut rng = eqfind_npyrand::Generator::new(seed);
        let mut out = Cols::with_capacity(rows, cols);
        for _ in 0..cols {
            out.push(&rng.standard_normal_vec(rows));
        }
        out
    }

    fn dense(b: &Cols) -> Mat {
        Mat::from_fn(b.rows(), b.cols(), |i, j| b.col(j)[i])
    }

    #[test]
    fn incremental_factor_matches_the_dense_one() {
        for cols in [1, 3, 4, 7, 13] {
            let b = table(40, cols, 3);
            let mut factor = Qr::new(40);
            factor.extend(&b);
            let (q, r) = qr(&dense(&b));
            let mine = factor.q();
            for j in 0..cols {
                for i in 0..40 {
                    assert!((mine.col(j)[i] - q[(i, j)]).abs() < 1e-13);
                }
                for (i, &v) in factor.r_col(j).iter().enumerate() {
                    assert!((v - r[(i, j)]).abs() < 1e-12);
                }
            }
            let full = factor.r.clone();
            for keep in [0, 1, cols / 2, cols - 1] {
                factor.truncate(keep);
                factor.extend(&b);
                assert!(full.iter().zip(&factor.r).all(|(p, q)| (p - q).abs() < 1e-13));
                let again = factor.q();
                assert!((0..cols).all(|j| mine.col(j).iter().zip(again.col(j)).all(|(p, q)| (p - q).abs() < 1e-13)));
            }
        }
    }

    #[test]
    fn projection_solves_full_and_deficient_designs() {
        let mut b = table(60, 5, 11);
        let y = table(60, 1, 12).col(0).to_vec();
        let mut factor = Qr::new(60);
        let fit = projection(&b, &y, &mut factor).unwrap();
        let expected = lstsq(&dense(&b), &y, Some(1e-13)).unwrap();
        for (a, e) in fit.coef.iter().zip(&expected.x) {
            assert!((a - e).abs() < 1e-12);
        }
        assert_eq!(factor.space().unwrap().0.cols(), 5);
        let copy = b.col(2).to_vec();
        b.push(&copy);
        let mut factor = Qr::new(60);
        let fit = projection(&b, &y, &mut factor).unwrap();
        let expected = lstsq(&dense(&b), &y, Some(1e-11)).unwrap();
        for (a, e) in fit.coef.iter().zip(&expected.x) {
            assert!((a - e).abs() < 1e-12);
        }
        let (space, householder) = factor.space().unwrap();
        assert!(!householder);
        assert_eq!(space.cols(), 5);
        let columns: Vec<&[f64]> = space.iter().collect();
        let mut outside = fit.residual.clone();
        deflate(&columns, &mut outside);
        assert!(fit.residual.iter().zip(&outside).all(|(r, o)| (r - o).abs() < 1e-12));
    }

    #[test]
    fn truncated_solve_matches_the_decomposition() {
        let mut rng = eqfind_npyrand::Generator::new(5);
        for (rows, cols, graded, repeated) in
            [(30, 1, false, false), (30, 2, true, false), (50, 9, false, true), (80, 24, true, false), (120, 40, true, true), (200, 97, false, false)]
        {
            let mut b = Cols::with_capacity(rows, cols);
            for j in 0..cols {
                let scale = if graded { 10f64.powf(8. * j as f64 / cols as f64 - 4.) } else { 1. };
                let column: Vec<f64> = if repeated && j % 4 == 3 {
                    b.col(j - 2).iter().map(|v| 2. * v).collect()
                } else {
                    rng.standard_normal_vec(rows).iter().map(|v| scale * v).collect()
                };
                b.push(&column);
            }
            let y = rng.standard_normal_vec(rows);
            let mut factor = Qr::new(rows);
            factor.extend(&b);
            let exact = svd(&dense(&b)).unwrap().s;
            let mine = factor.singular_values().unwrap();
            assert!(mine.iter().zip(&exact).all(|(p, q)| (p - q).abs() <= 1e-12 * exact[0]), "{rows}x{cols}: singular values differ");
            let mut qty = y.clone();
            factor.apply_qt(&mut qty);
            for tol in [1e-11, 1e-9] {
                let mine = factor.truncated_solve(&qty, tol).unwrap();
                let expected = lstsq(&dense(&b), &y, Some(tol)).unwrap();
                let (ours, theirs) = (b.matvec(&mine), b.matvec(&expected.x));
                let size = max_abs(&theirs).max(1.);
                assert!(ours.iter().zip(&theirs).all(|(p, q)| (p - q).abs() < 1e-7 * size), "{rows}x{cols} tol {tol}: fitted values differ");
                let (norm_ours, norm_theirs) = (norm(&mine), norm(&expected.x));
                assert!((norm_ours - norm_theirs).abs() <= 1e-6 * norm_theirs, "{rows}x{cols} tol {tol}: not the minimum-norm solution");
            }
        }
    }
}
