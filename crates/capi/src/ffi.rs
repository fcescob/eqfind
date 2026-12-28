use std::ffi::{c_char, c_int};
use std::panic::{UnwindSafe, catch_unwind};
use std::{ptr, slice};

use super::{DEGENERATE, DOMAIN, INTERNAL, Model, NONFINITE, NULL, OK, OPTION, POOL, SHAPE};

fn guarded(action: impl FnOnce() -> Result<(), c_int> + UnwindSafe) -> c_int {
    match catch_unwind(action) {
        Ok(Ok(())) => OK,
        Ok(Err(code)) => code,
        Err(_) => INTERNAL,
    }
}

fn matrix_len(rows: usize, cols: usize) -> Result<usize, c_int> {
    if rows == 0 || !(1..=eqfind::blackbox::MAX_INPUTS).contains(&cols) {
        return Err(SHAPE);
    }
    rows.checked_mul(cols).filter(|&n| n <= isize::MAX as usize / size_of::<f64>()).ok_or(SHAPE)
}

/// # Safety
/// Non-null inputs must be readable, aligned arrays of the declared shape for the
/// duration of the call. A non-null `out` must be a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eqfind_fit(x: *const f64, y: *const f64, rows: usize, cols: usize, fast: c_int, threads: usize, out: *mut *mut Model) -> c_int {
    if out.is_null() {
        return NULL;
    }
    // SAFETY: the caller provides a writable slot; it need not be initialized.
    unsafe { out.write(ptr::null_mut()) };
    guarded(|| {
        if x.is_null() || y.is_null() {
            return Err(NULL);
        }
        if rows < 24 {
            return Err(SHAPE);
        }
        let len = matrix_len(rows, cols)?;
        if !matches!(fast, 0 | 1) || threads > rayon::max_num_threads() {
            return Err(OPTION);
        }
        // SAFETY: lengths fit in isize bytes (rows <= len), and inputs are borrowed
        // only for this call. No pointer into either buffer is stored in Model.
        let (x, y) = unsafe { (slice::from_raw_parts(x, len), slice::from_raw_parts(y, rows)) };
        let model = Model::fit(x, y, cols, fast == 1, threads)?;
        // SAFETY: transfer ownership through the same exclusive slot, only on success.
        unsafe { out.write(Box::into_raw(Box::new(model))) };
        Ok(())
    })
}

/// # Safety
/// A non-null model must remain live during this call. Non-null buffers must be
/// separate and aligned, with `rows * cols` readable and `rows` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eqfind_predict(model: *const Model, x: *const f64, rows: usize, cols: usize, out: *mut f64) -> c_int {
    guarded(|| {
        if model.is_null() || x.is_null() || out.is_null() {
            return Err(NULL);
        }
        // SAFETY: the caller holds the model alive for this shared borrow.
        let model = unsafe { &*model };
        if cols != model.cols {
            return Err(SHAPE);
        }
        let len = matrix_len(rows, cols)?;
        // SAFETY: checked lengths, non-overlapping buffers. The caller need not
        // initialize the output, so never form a reference to uninitialized f64s.
        let x = unsafe { slice::from_raw_parts(x, len) };
        let out = unsafe { slice::from_raw_parts_mut(out.cast(), rows) };
        model.predict(x, out)
    })
}

/// # Safety
/// A non-null model must remain live for all uses of the returned read-only string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eqfind_equation(model: *const Model) -> *const c_char {
    // SAFETY: the returned pointer borrows the model's immutable CString.
    unsafe { model.as_ref() }.map_or(ptr::null(), |m| m.equation.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn eqfind_error_string(status: c_int) -> *const c_char {
    let message = match status {
        OK => c"success",
        NULL => c"a required pointer is null",
        SHAPE => c"invalid shape: fit needs at least 24 rows and 1-128 columns; predict needs at least one row and the fitted column count",
        NONFINITE => c"inputs and targets must be finite",
        OPTION => c"fast must be 0 or 1 and threads must not exceed the worker limit",
        DEGENERATE => c"the observations admit no approximation",
        DOMAIN => c"prediction outside the finite real domain of the equation",
        POOL => c"could not create the requested worker pool",
        INTERNAL => c"internal EqFind error",
        _ => c"unknown EqFind status",
    };
    message.as_ptr()
}

/// # Safety
/// A non-null pointer must be a live handle from eqfind_fit with no remaining users.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eqfind_free(model: *mut Model) {
    if !model.is_null() {
        // SAFETY: this is the unique matching reclamation of Box::into_raw.
        unsafe { drop(Box::from_raw(model)) };
    }
}
