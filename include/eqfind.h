#ifndef EQFIND_H
#define EQFIND_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct eqfind_model eqfind_model;

enum eqfind_status {
    EQFIND_OK = 0,
    EQFIND_NULL = 1,
    EQFIND_SHAPE = 2,
    EQFIND_NONFINITE = 3,
    EQFIND_OPTION = 4,
    EQFIND_DEGENERATE = 5,
    EQFIND_DOMAIN = 6,
    EQFIND_POOL = 7,
    EQFIND_INTERNAL = 8
};

/* Buffers must be contiguous, aligned and valid for the duration of a call.
 * Supply finite doubles, with x[row * cols + col] in row-major order.
 * Do not modify inputs during a call or overlap outputs with inputs. */

/* Fit at least 24 rows, 1-128 columns, and one y per row.
 * fast: 0 standard, 1 shorter search. threads: 0 automatic, 1 sequential,
 * or a larger worker count for concurrent search.
 * On success, *out owns a new model. On error, *out is NULL if out is valid. */
int eqfind_fit(const double *x, const double *y, size_t rows, size_t cols,
               int fast, size_t threads, eqfind_model **out);

/* Predict at least one row with the fitted column count. Supply space for
 * rows doubles in out. Only use the output if the call returns EQFIND_OK. */
int eqfind_predict(const eqfind_model *model, const double *x, size_t rows,
                   size_t cols, double *out);

/* Borrowed NUL-terminated UTF-8; valid until eqfind_free. NULL for a NULL model. */
const char *eqfind_equation(const eqfind_model *model);

/* Borrowed, static NUL-terminated UTF-8 message for any status code. */
const char *eqfind_error_string(int status);

/* Release a model once, after all calls and borrowed string uses finish.
 * Passing NULL is safe. */
void eqfind_free(eqfind_model *model);

#ifdef __cplusplus
}
#endif

#endif
