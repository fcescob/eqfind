//! Recover a quotient of two unknown polynomial fields from a cloud of
//! tentative inverse readings. Differently wound readings are outliers,
//! and a reflected measurement does not determine the phase sign. Draw
//! small full-rank sets, orient by consensus, then refit the relation with
//! pivoted QR. Only the original forward observer may accept a result.
use eqfind_core::{
    Expr, Mat,
    linalg::{QrFactor, dot, median},
};
use eqfind_npyrand::Generator;

pub(crate) mod arcs;

const TERMS: usize = 24;
const WIDTH: usize = 2 * TERMS;
type Row = [f64; WIDTH];

// Eliminate m-1 equations in m unknowns without fixing a denominator
// coefficient. The final pivot is a free scale, not a fitted constant.
fn null<const N: usize>(rows: &mut [[f64; N]]) -> Option<[f64; N]> {
    let m = rows.len() + 1;
    let mut perm = std::array::from_fn::<_, N, _>(|i| i);
    for i in 0..m - 1 {
        let mut index = i;
        for j in i + 1..m {
            if rows[i][perm[j]].abs() > rows[i][perm[index]].abs() {
                index = j
            }
        }
        perm.swap(i, index);
        let p = perm[i];
        let c = rows[i][p];
        if !(c.abs() > 1e-10) {
            return None;
        }
        let (done, next) = rows.split_at_mut(i + 1);
        let top = &done[i];
        for row in next {
            let h = row[p] / c;
            for &j in &perm[i + 1..m] {
                row[j] -= h * top[j]
            }
        }
    }
    let mut answer = [0.; N];
    answer[perm[m - 1]] = 1.;
    for i in (0..m - 1).rev() {
        let p = perm[i];
        let mut rhs = 0.;
        for &j in &perm[i + 1..m] {
            rhs += answer[j] * rows[i][j]
        }
        answer[p] = -rhs / rows[i][p]
    }
    Some(answer)
}

fn estimate(rows: &[Row], width: usize, mirror: bool) -> Option<Row> {
    let m = 2 * width;
    let n = rows.len();
    if m + 8 > n {
        return None;
    }
    let mut rng = Generator::new(34097);
    let mut pick = |limit: usize| rng.integers(0, limit as i64) as usize;
    let mut a = vec![[0.; WIDTH]; m - 1];
    let mut subset = [0usize; WIDTH];
    let mut aligned = Vec::with_capacity(n);
    // Progress from the most separated labels to the full input cloud.
    // A reflected observation may belong to either orientation; the score
    // uses the nearer orientation independently for each remaining row.
    for attempt in 0..96 {
        let limit = match attempt % 4 {
            0 => n.min(2 * m),
            1 => n.min(4 * m),
            2 => n.min(8 * m),
            _ => n,
        };
        for (i, r) in a.iter_mut().enumerate() {
            let mut j = if attempt == 0 { i } else { pick(limit) };
            while subset[..i].contains(&j) {
                j = pick(limit)
            }
            subset[i] = j;
            r[..m].copy_from_slice(&rows[j][..m]);
            if !mirror || attempt % 2 == 0 || pick(2) == 0 {
                for q in &mut r[width..m] {
                    *q = -*q
                }
            }
        }
        let Some(h) = null(&mut a) else { continue };
        aligned.clear();
        for row in rows {
            let z = dot(&h[..width], &row[..width]);
            let w = dot(&h[width..m], &row[width..m]);
            let flip = mirror && (z + w).abs() < (z - w).abs();
            let err = if flip { z + w } else { z - w };
            if err.abs() < 1e-8 * (z.abs() + 1.) && w.abs() + z.abs() > 1e-10 {
                aligned.push((row, flip))
            }
        }
        if aligned.len() < m + 8 {
            continue;
        }
        let f = Mat::from_fn(m, aligned.len(), |i, j| {
            let (row, flip) = aligned[j];
            if i >= width && !flip { -row[i] } else { row[i] }
        });
        let qr = QrFactor::pivoted_rows(&f);
        let last = m - 1;
        let mut rhs = qr.r_col(last).to_vec();
        let norm = qr.r_col(0)[0].abs();
        if !(rhs[last].abs() < 1e-8 * norm && qr.r_col(last - 1)[last - 1].abs() > 1e-12 * norm) {
            continue;
        }
        let mut answer = [0.; WIDTH];
        answer[qr.perm()[last]] = 1.;
        for i in (0..last).rev() {
            let a = qr.r_col(i);
            let v = -rhs[i] / a[i];
            answer[qr.perm()[i]] = v;
            for j in 0..i {
                rhs[j] += a[j] * v
            }
        }
        return Some(answer);
    }
    None
}

pub(crate) fn fit(x: &Mat, phase: &[f64], mirror: bool, verify: &impl Fn(Expr) -> Option<Expr>) -> Option<Expr> {
    let unit = median(&phase.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !unit.is_normal() {
        return None;
    }
    let mut rows = vec![[0.; WIDTH]; phase.len()];
    let mut coordinates = Vec::with_capacity(TERMS);
    coordinates.push(Expr::one());
    let mut last = Vec::with_capacity(TERMS);
    last.push(0);
    for (row, &p) in rows.iter_mut().zip(phase) {
        row[0] = 1. / (p / unit).hypot(1.)
    }
    for j in 0..x.cols() {
        let col = x.col(j);
        let center = median(&col);
        let scale = median(&col.iter().map(|t| (t - center).abs()).collect::<Vec<_>>());
        if !scale.is_normal() {
            return None;
        }
        coordinates.push((Expr::sym(j) - Expr::float(center)) / Expr::float(scale));
        last.push(j + 1);
        for (row, &v) in rows.iter_mut().zip(&col) {
            row[j + 1] = row[0] * ((v - center) / scale)
        }
    }
    let mut start = 1;
    // Every monomial of a degree precedes the next degree. Homogeneous
    // scaling by the reading magnitude keeps near-pole witnesses usable.
    for degree in 1..=4 {
        let k = coordinates.len();
        if 2 * k + 8 > phase.len() {
            break;
        }
        for (row, &p) in rows.iter_mut().zip(phase) {
            for j in 0..k {
                row[j + k] = row[j] * (p / unit)
            }
        }
        if let Some(h) = estimate(&rows, k, mirror) {
            for tol in [1e-10, 1e-14, 0.] {
                let f = |row: &[f64]| {
                    let norm = row.iter().map(|t| t.abs()).fold(0., f64::max);
                    Expr::sum(row.iter().zip(&coordinates).filter_map(|(&t, z)| (t.abs() > tol * norm).then(|| Expr::float(t) * z.clone())))
                };
                let e = Expr::float(unit) * f(&h[..k]) / f(&h[k..2 * k]);
                if let Some(e) = verify(e) {
                    return Some(e);
                }
            }
        }
        if degree == 4 {
            break;
        }
        for i in start..k {
            for j in last[i]..=x.cols() {
                let h = coordinates.len();
                if h >= TERMS {
                    return None;
                }
                coordinates.push(coordinates[i].clone() * coordinates[j].clone());
                last.push(j);
                for row in &mut rows {
                    row[h] = row[i] * (row[j] / row[0]);
                }
            }
        }
        start = k;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{
        Columns,
        check::{fvu, predict},
    };
    #[test]
    fn orientation_and_wrong_turns_do_not_have_to_be_known() {
        let mut rng = Generator::new(96951);
        let draw = |g: &mut Generator, n: usize, r: f64| Mat::from_vec(n, 4, g.uniform_vec(-r, r, 4 * n));
        let x = draw(&mut rng, 128, 1.);
        let probe = draw(&mut rng, 116, 1.36);
        let rate = |r: &[f64]| (17. * r[0] - 91.251 * r[2] + 25. * r[3] + 7.) / (1.9 + r[1] - 0.36 * r[2] + 0.32 * r[3]);
        let y = x.row_iter().map(|r| rate(r).cos()).collect::<Vec<_>>();
        let candidates = x
            .row_iter()
            .enumerate()
            .map(|(i, r)| {
                let h = rate(r);
                if i % 9 == 0 {
                    h + std::f64::consts::TAU
                } else if i % 7 == 0 {
                    -h
                } else {
                    h
                }
            })
            .collect::<Vec<_>>();
        let cols = Columns::new(&x);
        let e = fit(&x, &candidates, true, &|v| {
            let e = v.cos();
            let pred = predict(&e, &cols)?;
            (fvu(&pred, &y)? < 1e-18).then_some(e)
        })
        .unwrap();
        let expected = probe.row_iter().map(|r| rate(r).cos()).collect::<Vec<_>>();
        let prediction = predict(&e, &Columns::new(&probe)).unwrap();
        assert!(fvu(&prediction, &expected).unwrap() < 1e-16);
    }
}
