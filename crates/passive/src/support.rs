use eqfind_core::Mat;

use crate::kernels::add;

pub(crate) fn max(v: &[f64]) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        best = best.max(x);
    }
    best
}

pub(crate) fn min(v: &[f64]) -> f64 {
    let mut best = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        best = best.min(x);
    }
    best
}

pub(crate) fn min_abs(v: &[f64]) -> f64 {
    let mut best = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        best = best.min(x.abs());
    }
    best
}

pub(crate) fn column_means(a: &Mat, rows: usize) -> Vec<f64> {
    let mut out = vec![0.; a.cols()];
    for r in 0..rows {
        for (o, &x) in out.iter_mut().zip(a.row(r)) {
            *o += x;
        }
    }
    out.iter_mut().for_each(|o| *o /= rows as f64);
    out
}

pub(crate) fn column_stds(a: &Mat, rows: usize) -> Vec<f64> {
    let center = column_means(a, rows);
    let mut out = vec![0.; a.cols()];
    for r in 0..rows {
        for ((o, &x), &c) in out.iter_mut().zip(a.row(r)).zip(&center) {
            *o += (x - c) * (x - c);
        }
    }
    out.iter_mut().for_each(|o| *o = (*o / rows as f64).sqrt());
    out
}

pub(crate) fn norm(x: &[f64]) -> f64 {
    eqfind_core::linalg::dot(x, x).sqrt()
}

pub(crate) fn comb(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    (0..k.min(n - k)).fold(1, |acc, i| acc * (n - i) / (i + 1))
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Cols {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Cols {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Cols {
        Cols { rows, cols, data: vec![0.; rows * cols] }
    }

    pub(crate) fn reshape(&mut self, rows: usize, cols: usize) {
        (self.rows, self.cols) = (rows, cols);
        self.data.resize(rows * cols, 0.);
    }

    pub(crate) fn select(a: &Mat, columns: &[usize]) -> Cols {
        let mut out = Cols::zeros(a.rows(), columns.len());
        for r in 0..a.rows() {
            let row = a.row(r);
            for (j, &c) in columns.iter().enumerate() {
                out.data[j * a.rows() + r] = row[c];
            }
        }
        out
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.rows..(j + 1) * self.rows]
    }

    pub(crate) fn col_mut(&mut self, j: usize) -> &mut [f64] {
        &mut self.data[j * self.rows..(j + 1) * self.rows]
    }

    pub(crate) fn split(&mut self, j: usize) -> (&[f64], &mut [f64]) {
        let (before, rest) = self.data.split_at_mut(j * self.rows);
        (before, &mut rest[..self.rows])
    }

    pub(crate) fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub(crate) fn accumulate(&self, first: usize, c: &[f64], rows: std::ops::Range<usize>, out: &mut [f64]) {
        let column = |j: usize| &self.col(first + j)[rows.clone()];
        let (groups, rest) = c.as_chunks::<4>();
        for (g, w) in groups.iter().enumerate() {
            add(&[column(4 * g), column(4 * g + 1), column(4 * g + 2), column(4 * g + 3)], *w, out);
        }
        for (j, &w) in rest.iter().enumerate() {
            add(&[column(4 * groups.len() + j)], [w], out);
        }
    }

    pub(crate) fn combine_rows(&self, c: &[f64], rows: usize) -> Vec<f64> {
        let mut out = vec![0.; rows];
        self.accumulate(0, c, 0..rows, &mut out);
        out
    }

    pub(crate) fn combine(&self, first: usize, c: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; self.rows];
        self.accumulate(first, c, 0..self.rows, &mut out);
        out
    }
}
