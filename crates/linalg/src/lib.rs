macro_rules! system_blas {
    ($($body:tt)*) => {
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        {
            $($body)*
        }
    };
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
#[allow(unsafe_code)]
mod accelerate;
mod backend;
mod buffer;
mod cholesky;
mod eigen;
mod error;
mod kernels;
mod lstsq;
mod lu;
mod mat;
mod matfuncs;
mod norms;
mod qr;
mod select;
mod sort;
mod special;
mod svd;
mod triangular;

pub use backend::{SYSTEM_BLAS, with_pure_rust};

pub use cholesky::{CholeskyFactor, cho_factor, cho_solve, cho_solve_mat, cholesky, cholesky_upper, pocon, solve_pos, solve_pos_mat};
pub use eigen::{CMat, Complex64, eig, eig_generalized, eigh, eigh_generalized, eigh_upper, eigvals, eigvalsh, eigvalsh_upper};
pub use error::LinAlgError;
pub use kernels::{fused, nrm2};
pub use lstsq::{Lstsq, LstsqMat, lstsq, lstsq_gelsy, lstsq_gelsy_mat, lstsq_mat};
pub use lu::{det, inv, slogdet, solve, solve_mat, solve_structured, solve_structured_mat};
pub use mat::*;
pub use matfuncs::expm;
pub use norms::{NormOrd, matrix_norm, vector_norm};
pub use qr::{QrFactor, qr, qr_complete, qr_pivot, qr_pivot_complete, qr_pivot_r, qr_r};
pub use select::{argpartition, argpartition_i64, partition};
pub use sort::{argsort, argsort_quick};
pub use special::{block_diag, hankel};
pub use svd::{Svd, cond, matrix_rank, null_space, orth, pinv, svd, svd_full, svdvals};
pub use triangular::{solve_triangular, solve_triangular_mat, trcon};
