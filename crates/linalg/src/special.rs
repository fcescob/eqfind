use crate::mat::Mat;

pub fn block_diag(blocks: &[&Mat]) -> Mat {
    if blocks.is_empty() {
        return Mat::zeros(1, 0);
    }
    let rows = blocks.iter().map(|b| b.rows()).sum();
    let cols: usize = blocks.iter().map(|b| b.cols()).sum();
    let mut out = Mat::zeros(rows, cols);
    let (mut r0, mut c0) = (0, 0);
    for b in blocks {
        for i in 0..b.rows() {
            out.row_mut(r0 + i)[c0..c0 + b.cols()].copy_from_slice(b.row(i));
        }
        r0 += b.rows();
        c0 += b.cols();
    }
    out
}

pub fn hankel(c: &[f64], r: Option<&[f64]>) -> Mat {
    let cols = r.map_or(c.len(), <[f64]>::len);
    let mut vals = c.to_vec();
    match r {
        Some(r) => vals.extend_from_slice(r.get(1..).unwrap_or(&[])),
        None => vals.resize(c.len() + cols.saturating_sub(1), 0.),
    }
    Mat::from_fn(c.len(), cols, |i, j| vals[i + j])
}
