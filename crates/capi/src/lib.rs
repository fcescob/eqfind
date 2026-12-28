use std::ffi::{CString, c_int};
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eqfind::{FitError, Formula, Mat, Options, Schedule};
use eqfind_core::Program;

#[allow(unsafe_code)]
mod ffi;
#[cfg(test)]
#[allow(unsafe_code)]
mod tests;

// Stable codes shared with include/eqfind.h. Accept arbitrary ints in eqfind_error_string.
const OK: c_int = 0;
const NULL: c_int = 1;
const SHAPE: c_int = 2;
const NONFINITE: c_int = 3;
const OPTION: c_int = 4;
const DEGENERATE: c_int = 5;
const DOMAIN: c_int = 6;
const POOL: c_int = 7;
const INTERNAL: c_int = 8;

struct Model {
    cols: usize,
    program: Program,
    equation: CString,
}

// Even sequential searches can call Rayon internally. Join this fit's workers (including
// speculative tasks) on every exit, without waiting on other callers' global live count.
fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> Result<T, c_int> {
    let failed = Arc::new(AtomicBool::new(false));
    let worker_failed = Arc::clone(&failed);
    let result = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        // A panic in a detached spawn would otherwise abort the host process.
        .panic_handler(move |_| worker_failed.store(true, Ordering::Relaxed))
        .build_scoped(
            |worker| {
                if threads == 0 {
                    worker.run();
                } else {
                    // Do not hand work to a second, system-managed BLAS pool.
                    eqfind_core::linalg::with_pure_rust(|| worker.run());
                }
            },
            |pool| pool.install(work),
        )
        .map_err(|_| POOL)?;
    if failed.load(Ordering::Relaxed) { Err(INTERNAL) } else { Ok(result) }
}

impl Model {
    fn fit(x: &[f64], y: &[f64], cols: usize, fast: bool, threads: usize) -> Result<Model, c_int> {
        in_pool(threads, || {
            let mut options = if fast { Options::pipeline() } else { Options::default() };
            if rayon::current_num_threads() > 1 {
                options.schedule = Schedule::Concurrent;
            }
            // Mat owns its storage. The response vector can be borrowed directly.
            let table = Mat::from_vec(y.len(), cols, x.to_vec());
            let formula = eqfind::fit_with(&table, y, &options).map_err(|err| match err {
                FitError::Shape | FitError::PredictionShape => SHAPE,
                FitError::NonFinite => NONFINITE,
                FitError::Degenerate => DEGENERATE,
            })?;
            Self::compile(formula)
        })?
    }

    fn compile(formula: Formula) -> Result<Model, c_int> {
        // As in eqfind::prediction_text, numerical_source is analytic provenance.
        // The fitted expression, with its operation order intact, drives prediction.
        let program = Program::new(&formula.expression);
        let text = if formula.numerical_source.is_some() { program.numeric_text(250_000).ok_or(INTERNAL)? } else { formula.expression.to_string() };
        let equation = CString::new(text).map_err(|_| INTERNAL)?;
        Ok(Model { cols: formula.dimension, program, equation })
    }

    fn predict(&self, x: &[f64], out: &mut [MaybeUninit<f64>]) -> Result<(), c_int> {
        for (row, slot) in x.chunks_exact(self.cols).zip(out) {
            if !row.iter().all(|v| v.is_finite()) {
                return Err(NONFINITE);
            }
            let value = self.program.at(row, &[]);
            if !value.is_finite() {
                return Err(DOMAIN);
            }
            slot.write(value);
        }
        Ok(())
    }
}
