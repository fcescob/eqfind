use eqfind_core::Mat;
use eqfind_core::linalg::{axpy, dot};

pub(crate) fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn bounds(y: &[f64]) -> (f64, f64) {
    let mut range = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in y {
        if v.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        range = (range.0.min(v), range.1.max(v));
    }
    range
}

pub(crate) fn reject(span: &Mat, v: &[f64], out: &mut [f64]) {
    out.copy_from_slice(v);
    for row in span.row_iter() {
        axpy(-dot(row, v), row, out);
    }
}
