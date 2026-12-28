use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use eqfind_core::Mat;
use eqfind_core::linalg::{dot, norm};
use eqfind_npyrand::Generator;

use crate::support::solve_small;

const EXTRA: usize = 6;

fn draw(n: usize, width: usize) -> Arc<Mat> {
    type Cache = Mutex<HashMap<(usize, usize), Arc<Mat>>>;
    static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut cache = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    cache
        .entry((n, width))
        .or_insert_with(|| {
            let mut rng = Generator::from_seq(&[591742, n as u64, width as u64]);
            Arc::new(Mat::from_vec(width, n, rng.normal_vec(0., 1., width * n)))
        })
        .clone()
}

pub(crate) fn screen(w: &Mat, d: usize, t: &[f64], b: &Mat, inv: &Mat) -> Vec<f64> {
    let n = t.len();
    let count = w.rows();
    let fitted = b.matvec(&inv.matvec(t));
    let mut r: Vec<f64> = t.iter().zip(&fitted).map(|(a, f)| a - f).collect();
    let size = norm(&r);
    if size < 1e-10 {
        return vec![0.; count];
    }
    r.iter_mut().for_each(|v| *v /= size);
    let width = d + 1;
    let random = draw(n, width + EXTRA);
    let projected = random.matmul(b).matmul(inv);
    let lines = 1 + random.rows();
    let mut directions = Mat::zeros(n, lines);
    for (i, &ri) in r.iter().enumerate() {
        directions[(i, 0)] = ri;
    }
    let mut row = vec![0.; n];
    for l in 0..random.rows() {
        for ((dst, &a), &p) in row.iter_mut().zip(random.row(l)).zip(projected.row(l)) {
            *dst = a - p;
        }
        let along = dot(&row, &r);
        for (dst, &ri) in row.iter_mut().zip(&r) {
            *dst -= along * ri;
        }
        let scale = norm(&row).max(1e-12);
        for (i, v) in row.iter().enumerate() {
            directions[(i, l + 1)] = v / scale;
        }
    }
    let mut probes = Mat::zeros(n, lines * width);
    for i in 0..n {
        let dst = probes.row_mut(i);
        for l in 0..lines {
            let line = directions[(i, l)];
            for u in 0..width {
                dst[l * width + u] = line * b[(i, u)];
            }
        }
    }
    let linear = w.matmul(&probes);
    let quadratic = w.map(|v| v * v).matmul(&directions);

    // Give the tiny normal equations a constant stride for each live input count.
    // Keep a dynamic path if the search grows to wider tables.
    let score = |cols| gains(&linear, &quadratic, cols);
    match width + 1 {
        3 => score(3),
        4 => score(4),
        5 => score(5),
        6 => score(6),
        7 => score(7),
        8 => score(8),
        9 => score(9),
        10 => score(10),
        11 => score(11),
        12 => score(12),
        13 => score(13),
        14 => score(14),
        cols => score(cols),
    }
}

#[inline(always)]
fn gains(linear: &Mat, quadratic: &Mat, cols: usize) -> Vec<f64> {
    let width = cols - 1;
    let lines = cols + EXTRA;
    let mut a = vec![0.; lines * cols];
    let mut scale = vec![0.; cols];
    let mut gram = vec![0.; cols * cols];
    let mut rhs = vec![0.; cols];
    let mut out = Vec::with_capacity(linear.rows());
    for (lin, quad) in linear.row_iter().zip(quadratic.row_iter()) {
        scale.fill(0.);
        for (i, dst) in a.chunks_exact_mut(cols).enumerate() {
            dst[..width].copy_from_slice(&lin[i * width..(i + 1) * width]);
            dst[width] = quad[i];
            for (s, v) in scale.iter_mut().zip(dst.iter()) {
                *s += v * v;
            }
        }
        for s in &mut scale {
            *s = 1. / s.sqrt().max(1e-7);
        }
        gram.fill(0.);
        for row in a.chunks_exact_mut(cols) {
            for (v, s) in row.iter_mut().zip(&scale) {
                *v *= s;
            }
            for i in 0..cols {
                for j in i..cols {
                    gram[i * cols + j] += row[i] * row[j];
                }
            }
        }
        for i in 0..cols {
            for j in 0..i {
                gram[i * cols + j] = gram[j * cols + i];
            }
            gram[i * cols + i] += 1e-9;
        }
        rhs.copy_from_slice(&a[..cols]);
        if !solve_small(&mut gram, &mut rhs, cols) {
            out.push(f64::NAN);
            continue;
        }
        let mut total = 0.;
        for (l, row) in a.chunks_exact(cols).enumerate() {
            let mut predicted = dot(row, &rhs);
            if l == 0 {
                predicted -= 1.;
            }
            total += predicted * predicted;
        }
        out.push(-(total + 1e-18).ln());
    }
    out
}
