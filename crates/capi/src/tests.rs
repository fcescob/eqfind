use std::ffi::CStr;
use std::ptr;

use eqfind_core::{Expr, Node};

use super::ffi::*;
use super::*;

#[test]
fn nulls_and_invalid_fits_never_publish_a_handle() {
    let x = [0.; 48];
    let y = [0.; 24];
    let mut invalid = y;
    invalid[23] = f64::NAN;
    // SAFETY: nulls and impossible shapes must be rejected before reading data.
    // For accepted shapes both arrays are large enough. The sentinel is only overwritten.
    unsafe {
        assert_eq!(eqfind_fit(x.as_ptr(), y.as_ptr(), 24, 2, 1, 1, ptr::null_mut()), NULL);
        assert!(eqfind_equation(ptr::null()).is_null());
        eqfind_free(ptr::null_mut());
        for (input, target, rows, cols, fast, threads, expected) in [
            (ptr::null(), y.as_ptr(), 24, 2, 1, 1, NULL),
            (x.as_ptr(), ptr::null(), 24, 2, 1, 1, NULL),
            (x.as_ptr(), y.as_ptr(), 23, 2, 1, 1, SHAPE),
            (x.as_ptr(), y.as_ptr(), 24, 0, 1, 1, SHAPE),
            (x.as_ptr(), y.as_ptr(), 24, 129, 1, 1, SHAPE),
            (x.as_ptr(), y.as_ptr(), usize::MAX, 2, 1, 1, SHAPE),
            (x.as_ptr(), y.as_ptr(), isize::MAX as usize / 8 + 1, 1, 1, 1, SHAPE),
            (x.as_ptr(), y.as_ptr(), 24, 2, -1, 1, OPTION),
            (x.as_ptr(), y.as_ptr(), 24, 2, 1, usize::MAX, OPTION),
            (x.as_ptr(), invalid.as_ptr(), 24, 2, 1, 1, NONFINITE),
        ] {
            let mut handle = ptr::dangling_mut();
            assert_eq!(eqfind_fit(input, target, rows, cols, fast, threads, &mut handle), expected);
            assert!(handle.is_null());
        }
    }
}

#[test]
fn model_predicts_new_rows_after_training_buffers_expire() {
    let mut model = ptr::null_mut();
    {
        let mut x = [0.; 128];
        let mut y = [0.; 64];
        for (i, row) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            row[0] = (i / 8) as f64 - 3.5;
            row[1] = (i % 8) as f64 - 3.5;
            y[i] = 2. * row[0] + row[1];
        }
        // SAFETY: row-major training buffers cover 64 rows; the slot is exclusive.
        assert_eq!(unsafe { eqfind_fit(x.as_ptr(), y.as_ptr(), 64, 2, 1, 1, &mut model) }, OK);
    }
    assert!(!model.is_null());
    let x = [1., 3., -2., 1.];
    let mut out = [0.; 2];
    // SAFETY: the model stays live through the last call; buffers are separate.
    unsafe {
        let equation = CStr::from_ptr(eqfind_equation(model)).to_str().unwrap();
        assert!(equation.contains("x0") && equation.contains("x1"));
        assert_eq!(eqfind_predict(ptr::null(), x.as_ptr(), 2, 2, out.as_mut_ptr()), NULL);
        assert_eq!(eqfind_predict(model, ptr::null(), 2, 2, out.as_mut_ptr()), NULL);
        assert_eq!(eqfind_predict(model, x.as_ptr(), 2, 2, ptr::null_mut()), NULL);
        assert_eq!(eqfind_predict(model, x.as_ptr(), 0, 2, out.as_mut_ptr()), SHAPE);
        assert_eq!(eqfind_predict(model, x.as_ptr(), 2, 1, out.as_mut_ptr()), SHAPE);
        assert_eq!(eqfind_predict(model, x.as_ptr(), 2, 2, out.as_mut_ptr()), OK);
        eqfind_free(model);
    }
    assert!((out[0] - 5.).abs() < 1e-8 && (out[1] + 3.).abs() < 1e-8);
}

#[test]
fn prediction_uses_fitted_operations_not_the_analytic_source() {
    let inverse = Expr::raw(Node::Pow(Expr::sym(1), Expr::int(-1)));
    let mut formula = Formula::new(inverse, 2, "numeric", 24);
    formula.numerical_source = Some(Expr::sym(0));
    let model = Model::compile(formula).unwrap();
    let mut out = 0.;
    // SAFETY: all inputs have two columns; model and result live across each call.
    unsafe {
        assert_eq!(eqfind_predict(&model, [3., 2.].as_ptr(), 1, 2, &mut out), OK);
        assert_eq!(out, 0.5);
        assert_eq!(eqfind_predict(&model, [3., 0.].as_ptr(), 1, 2, &mut out), DOMAIN);
        assert_eq!(eqfind_predict(&model, [f64::INFINITY, 2.].as_ptr(), 1, 2, &mut out), NONFINITE);
    }
}

#[test]
fn detached_worker_failure_is_reported_before_return() {
    let result = in_pool(1, || rayon::spawn_fifo(|| panic!("speculative worker failed")));
    assert_eq!(result, Err(INTERNAL));
}
