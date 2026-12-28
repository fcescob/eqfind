#include <stdio.h>
#include <stdlib.h>

#include "eqfind.h"

int main(void) {
    enum { rows = 64, cols = 2 };
    double x[rows * cols], y[rows];
    for (size_t i = 0; i < rows; ++i) {
        double a = (double)(i / 8) - 3.5;
        double b = (double)(i % 8) - 3.5;
        x[i * cols] = a;
        x[i * cols + 1] = b;
        y[i] = 2 * a + b;
    }

    eqfind_model *model = NULL;
    int status = eqfind_fit(x, y, rows, cols, 1, 1, &model);
    if (status != EQFIND_OK) {
        fprintf(stderr, "fit: %s\n", eqfind_error_string(status));
        return EXIT_FAILURE;
    }
    printf("Equation: %s\n", eqfind_equation(model));

    const double query[] = {1, 3, -2, 1};
    double predictions[2];
    status = eqfind_predict(model, query, 2, cols, predictions);
    eqfind_free(model);
    if (status != EQFIND_OK) {
        fprintf(stderr, "predict: %s\n", eqfind_error_string(status));
        return EXIT_FAILURE;
    }
    printf("Predictions: %.10g, %.10g\n", predictions[0], predictions[1]);
    return EXIT_SUCCESS;
}
