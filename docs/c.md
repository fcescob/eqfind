# C API

EqFind ships a C header and a shared library. You can call them from C or C++ without a Python interpreter.

## Prebuilt libraries

| Platform | ARM64 | x86-64 |
|---|---|---|
| macOS 11+ | [Apple silicon](https://eqfind.pages.dev/v0.1.2/eqfind-c-aarch64-apple-darwin.tar.gz) | [Intel](https://eqfind.pages.dev/v0.1.2/eqfind-c-x86_64-apple-darwin.tar.gz) |
| Linux (glibc 2.17+) | [ARM64](https://eqfind.pages.dev/v0.1.2/eqfind-c-aarch64-unknown-linux-gnu.tar.gz) | [x86-64](https://eqfind.pages.dev/v0.1.2/eqfind-c-x86_64-unknown-linux-gnu.tar.gz) |

Extract the archive in an empty directory, then download and compile the example there:

```sh
curl -fsSLO https://eqfind.pages.dev/examples/fit.c
case "$(uname -s)" in
  Darwin) libdir='@loader_path/eqfind' ;;
  Linux)  libdir='$ORIGIN/eqfind' ;;
esac
cc -std=c11 -Ieqfind/include fit.c -Leqfind -leqfind_c -Wl,-rpath,"$libdir" -o fit
./fit
```

The example fits `2*x0 + x1` on 64 rows. It predicts 5 and −3 on two new rows. You can move `fit` and the `eqfind/` directory together.

## Build and run the example

From the source directory on macOS or Linux:

```sh
cargo build --profile ffi --locked -p eqfind-capi
cc -std=c11 -Iinclude examples/fit.c -Ltarget/ffi -leqfind_c \
  -Wl,-rpath,"$PWD/target/ffi" -o fit
./fit
```

Use the `ffi` profile so the library can return an error on a Rust panic. On macOS, add `--features accelerate` to the Cargo command to enable Accelerate for automatic threading.

To link the same example against an installed binary instead:

```sh
python -m pip install --index-url https://eqfind.pages.dev/simple eqfind
inc=$(python -c 'import eqfind; print(eqfind.get_include())')
lib=$(python -c 'import eqfind; print(eqfind.get_library())')
cc -std=c11 -I"$inc" examples/fit.c "$lib" -Wl,-rpath,"$(dirname "$lib")" -o fit
./fit
```

## Fit and predict

Include `eqfind.h`. Store finite doubles in contiguous row-major order: feature `j` of row `i` is `x[i * cols + j]`. Provide one target per training row.

```c
eqfind_model *model = NULL;
int status = eqfind_fit(x, y, rows, cols, 0, 0, &model);
if (status == EQFIND_OK) {
    puts(eqfind_equation(model));
    status = eqfind_predict(model, query, query_rows, cols, predictions);
}
if (status != EQFIND_OK) {
    fprintf(stderr, "%s\n", eqfind_error_string(status));
}
eqfind_free(model);
```

- `eqfind_fit` requires at least 24 rows and 1–128 columns. The last two options are `fast` (0 standard, 1 shorter search) and `threads` (0 automatic, 1 sequential, larger counts concurrent). Training buffers can be released when the call returns.
- `eqfind_equation` returns borrowed UTF-8 text with features named `x0`, `x1`, and so on. Use `eqfind_predict` to evaluate the fitted model directly.
- `eqfind_predict` takes one or more rows with the original column count. Supply a separate writable buffer for `query_rows` doubles. Only read it on success; a non-finite result returns `EQFIND_DOMAIN`.
- Both operations return `EQFIND_OK` (0) on success. `eqfind_error_string` returns a static message. Do not free either string.
- Call `eqfind_free` once after all uses of the model and equation. A failed fit sets the output handle to `NULL`, which is safe to free.
