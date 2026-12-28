use eqfind_core::Mat;
use eqfind_core::linalg::QrFactor;

use crate::support::axpy;

const RANK_FLOOR: f64 = 2e-12;

#[derive(Clone, Debug)]
pub(crate) struct Cols(Mat);

impl Cols {
    pub fn zeros(rows: usize, cols: usize) -> Cols {
        Cols(Mat::zeros(cols, rows))
    }

    pub fn rows(&self) -> usize {
        self.0.cols()
    }

    pub fn cols(&self) -> usize {
        self.0.rows()
    }

    #[inline]
    pub fn col(&self, j: usize) -> &[f64] {
        self.0.row(j)
    }

    #[inline]
    pub fn col_mut(&mut self, j: usize) -> &mut [f64] {
        self.0.row_mut(j)
    }

    pub fn columns(&self) -> impl Iterator<Item = &[f64]> {
        self.0.row_iter()
    }

    pub fn columns_mut(&mut self) -> impl Iterator<Item = &mut [f64]> {
        let (rows, cols) = (self.rows(), self.cols());
        self.0.as_mut_slice().chunks_exact_mut(rows.max(1)).take(cols)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Pivoted {
    factor: QrFactor,
    pub rank: usize,
}

impl Pivoted {
    pub fn new(a: Cols) -> Pivoted {
        let mut factor = QrFactor::pivoted_rows(&a.0);
        let rank = (0..factor.k()).filter(|&i| factor.r_col(i)[i].abs() > RANK_FLOOR).count();
        factor.truncate(rank);
        Pivoted { factor, rank }
    }

    pub fn empty(rows: usize) -> Pivoted {
        Pivoted::new(Cols::zeros(rows, 0))
    }

    pub fn cols(&self) -> usize {
        self.factor.cols()
    }

    pub fn rotate(&self, v: &mut [f64]) {
        self.factor.apply_qt(v);
    }

    pub fn restore(&self, v: &mut [f64]) {
        self.factor.apply_q(v);
    }

    pub fn remove(&self, v: &mut [f64]) {
        if self.rank > 0 {
            self.rotate(v);
            v[..self.rank].fill(0.);
            self.restore(v);
        }
    }

    pub fn remove_columns(&self, columns: &mut Cols) {
        if self.rank > 0 {
            self.factor.apply_qt_rows(&mut columns.0);
            columns.columns_mut().for_each(|c| c[..self.rank].fill(0.));
            self.factor.apply_q_rows(&mut columns.0);
        }
    }

    pub fn basis(&self) -> Cols {
        Cols(self.factor.q().t())
    }

    pub fn backsolve(&self, rhs: &mut [f64], last: f64) -> Vec<f64> {
        let k = self.rank;
        debug_assert_eq!(rhs.len(), k);
        for j in (0..k).rev() {
            if rhs[j] != 0. {
                let col = self.factor.r_col(j);
                rhs[j] /= col[j];
                let t = rhs[j];
                axpy(-t, &col[..j], &mut rhs[..j]);
            }
        }
        let perm = self.factor.perm();
        let mut v = vec![0.; self.cols()];
        for (&p, &x) in perm.iter().zip(rhs.iter()) {
            v[p] = x;
        }
        if k < self.cols() {
            v[perm[k]] = last;
        }
        v
    }

    pub fn r_column(&self, j: usize) -> Vec<f64> {
        let mut column = self.factor.r_col(j).to_vec();
        column.resize(self.rank, 0.);
        column
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::dot;
    use eqfind_core::linalg::qr_pivot;

    fn sample(m: usize, n: usize, dependent: usize) -> Cols {
        let mut seed = 0xD1B54A32D192ED03u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut a = Cols::zeros(m, n);
        for col in a.columns_mut() {
            col.iter_mut().for_each(|v| *v = next());
        }
        for j in n - dependent..n {
            let mix: Vec<f64> = (0..m).map(|t| 2. * a.col(j % 3)[t] - 0.5 * a.col(3 + j % 2)[t]).collect();
            a.col_mut(j).copy_from_slice(&mix);
        }
        a
    }

    fn as_mat(a: &Cols) -> Mat {
        Mat::from_fn(a.rows(), a.cols(), |i, j| a.col(j)[i])
    }

    #[test]
    fn factor_agrees_with_qr_pivot() {
        for (m, n, dependent) in [(40, 12, 0), (60, 20, 4), (9, 9, 2), (30, 1, 0), (64, 23, 0)] {
            let a = sample(m, n, dependent);
            let (q, r, perm) = qr_pivot(&as_mat(&a));
            let f = Pivoted::new(a);
            assert_eq!(f.rank, n - dependent);
            assert_eq!(f.factor.perm()[..f.rank], perm[..f.rank], "{m}x{n}");
            for i in 0..f.rank {
                for j in i..f.rank {
                    assert!((f.factor.r_col(j)[i] - r[(i, j)]).abs() < 1e-13, "{m}x{n} R[{i},{j}]");
                }
            }
            let basis = f.basis();
            for j in 0..f.rank {
                for i in 0..m {
                    assert!((basis.col(j)[i] - q[(i, j)]).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn projections_match_the_explicit_basis() {
        let a = sample(50, 14, 3);
        let f = Pivoted::new(a);
        let basis = f.basis();
        let v: Vec<f64> = (0..50).map(|t| ((t * t) as f64 * 0.37).sin()).collect();
        let mut removed = v.clone();
        f.remove(&mut removed);
        let mut expected = v.clone();
        for _ in 0..2 {
            for j in 0..f.rank {
                let c = dot(basis.col(j), &expected);
                axpy(-c, basis.col(j), &mut expected);
            }
        }
        for (x, y) in removed.iter().zip(&expected) {
            assert!((x - y).abs() < 1e-13);
        }
        let mut rotated = v.clone();
        f.rotate(&mut rotated);
        for (j, coordinate) in rotated[..f.rank].iter().enumerate() {
            assert!((coordinate - dot(basis.col(j), &v)).abs() < 1e-13);
        }
        let mut many = Cols::zeros(50, 7);
        for (j, col) in many.columns_mut().enumerate() {
            col.iter_mut().enumerate().for_each(|(t, x)| *x = v[t] * (1. + j as f64) + (t * j) as f64);
        }
        let mut each = many.clone();
        each.columns_mut().for_each(|col| f.remove(col));
        f.remove_columns(&mut many);
        for j in 0..7 {
            for (x, y) in many.col(j).iter().zip(each.col(j)) {
                assert!((x - y).abs() < 1e-11 * (1. + y.abs()));
            }
        }
        f.restore(&mut rotated);
        for (x, y) in rotated.iter().zip(&v) {
            assert!((x - y).abs() < 1e-13);
        }
    }

    #[test]
    fn backsolve_recovers_combinations_and_null_directions() {
        let a = sample(40, 8, 0);
        let weights = [0.5, -1., 2., 0., 3., 0.25, -0.75, 1.5];
        let mut combination = vec![0.; 40];
        for (j, w) in weights.iter().enumerate() {
            axpy(*w, a.col(j), &mut combination);
        }
        let f = Pivoted::new(a);
        f.rotate(&mut combination);
        let solved = f.backsolve(&mut combination[..8], 0.);
        for (x, y) in solved.iter().zip(&weights) {
            assert!((x - y).abs() < 1e-12);
        }
        let a = sample(40, 8, 1);
        let f = Pivoted::new(a.clone());
        assert_eq!(f.rank, 7);
        let mut rhs: Vec<f64> = f.r_column(7).iter().map(|v| -v).collect();
        let null = f.backsolve(&mut rhs, 1.);
        let mut image = vec![0.; 40];
        for (j, w) in null.iter().enumerate() {
            axpy(*w, a.col(j), &mut image);
        }
        assert!(image.iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn degenerate_shapes_have_rank_zero() {
        assert_eq!(Pivoted::new(Cols::zeros(5, 0)).rank, 0);
        assert_eq!(Pivoted::new(Cols::zeros(0, 3)).rank, 0);
        assert_eq!(Pivoted::new(Cols::zeros(6, 2)).rank, 0);
        assert_eq!(Pivoted::empty(4).cols(), 0);
    }
}
